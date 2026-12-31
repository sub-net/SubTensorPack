//! High-level `STN1` container encoding, full decoding, and random-access tile decoding.

use alloc::vec;
use alloc::vec::Vec;

use crate::crc32c::crc32c;
use crate::error::TensorError;
use crate::format::{
    CodecMode, StnHeader, TensorDtype, TensorSpec, TileIndexEntry, FLAG_GEMM_TILED,
    FLAG_HAS_AUX_SCALES, HEADER_BYTES, STN1_VERSION, TILE_INDEX_ENTRY_BYTES,
};
use crate::mxcode::{mxcode_flags, pack_mxcode_qblock, unpack_mxcode_qblock, MxCodeCfg};
use crate::plane::{join_planes, plane_count_for, plane_lengths, split_planes};
use crate::rans::{decode_block, encode_block, RansTable, FREQ_TABLE_BYTES};
use crate::simd;
use crate::turboquant::{
    fast_turboquant_decode, fast_turboquant_encode, fast_turboquant_encoded_len,
};

/// Options controlling `STN1` encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeOptions {
    pub codec_mode: CodecMode,
    /// Tile height in rows (`M` dimension).
    pub tile_m: u16,
    /// Tile width in elements (`K` dimension).
    pub tile_k: u16,
    /// MXCode configuration used when `codec_mode == CodecMode::MxCodeVq`.
    pub mxcode_cfg: MxCodeCfg,
    /// Enable `PreScale+` metadata flag on `PreScale` MXCode configs.
    pub prescale_plus: bool,
    /// Quantization bits (`1`, `2`, or `4`) for `CodecMode::FastTurboKv`.
    pub turbo_bits: u8,
    /// Deterministic SplitMix seed for `CodecMode::FastTurboKv`.
    pub turbo_seed: u64,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            codec_mode: CodecMode::ExpMantSplit,
            tile_m: 64,
            tile_k: 64,
            mxcode_cfg: MxCodeCfg::PreScale128,
            prescale_plus: false,
            turbo_bits: 2,
            turbo_seed: 0x517C_C1B7_2722_0A95,
        }
    }
}

/// Read and validate only the 64-byte `STN1` header.
pub fn read_header(stn: &[u8]) -> Result<StnHeader, TensorError> {
    let hdr = StnHeader::decode(stn)?;
    let total = hdr.total_bytes()?;
    if stn.len() < total {
        return Err(TensorError::Truncated);
    }
    Ok(hdr)
}

/// Read and validate one tile index entry.
pub fn read_tile_entry(
    stn: &[u8],
    hdr: &StnHeader,
    tile_idx: u32,
) -> Result<TileIndexEntry, TensorError> {
    if tile_idx >= hdr.tile_count {
        return Err(TensorError::TileOutOfRange(tile_idx));
    }
    let off = HEADER_BYTES + (tile_idx as usize) * TILE_INDEX_ENTRY_BYTES;
    TileIndexEntry::decode(&stn[off..], hdr.payload_byte_len)
}

/// Encode a tensor into a complete `STN1` container.
pub fn encode_tensor(
    spec: &TensorSpec,
    raw: &[u8],
    opts: &EncodeOptions,
) -> Result<Vec<u8>, TensorError> {
    let raw_len = spec.validate_and_raw_len()?;
    if raw.len() as u64 != raw_len {
        return Err(TensorError::LengthMismatch);
    }
    match opts.codec_mode {
        CodecMode::LosslessRansTile => encode_lossless_tiled(spec, raw, opts, false),
        CodecMode::ExpMantSplit => encode_lossless_tiled(spec, raw, opts, true),
        CodecMode::MxCodeVq => encode_mxcode_tensor(spec, raw, opts),
        CodecMode::FastTurboKv => encode_turbo_tensor(spec, raw, opts),
    }
}

/// Decode an entire `STN1` container back into raw tensor bytes.
pub fn decode_tensor(stn: &[u8]) -> Result<Vec<u8>, TensorError> {
    let hdr = read_header(stn)?;
    verify_padding_zero(stn, &hdr)?;
    match hdr.codec_mode {
        CodecMode::LosslessRansTile | CodecMode::ExpMantSplit => decode_lossless_tiled(stn, &hdr),
        CodecMode::MxCodeVq => decode_mxcode_tensor(stn, &hdr),
        CodecMode::FastTurboKv => decode_turbo_tensor(stn, &hdr),
    }
}

/// Decode one tile (`tile_idx`) from an `STN1` container into `dst`.
///
/// For lossless modes, `dst` receives the packed raw bytes of the tile (padded to
/// `[tile_m, tile_k]` only for non-multiple edges, exact byte size matching tile bounds).
/// Returns the number of bytes written to `dst`.
pub fn decode_tile_into(stn: &[u8], tile_idx: u32, dst: &mut [u8]) -> Result<usize, TensorError> {
    let hdr = read_header(stn)?;
    verify_padding_zero(stn, &hdr)?;
    let entry = read_tile_entry(stn, &hdr, tile_idx)?;
    let ps = hdr.payload_start()?;
    let t_start = ps
        .checked_add(entry.tile_offset as usize)
        .ok_or(TensorError::LimitExceeded)?;
    let t_end = t_start
        .checked_add(entry.tile_len as usize)
        .ok_or(TensorError::LimitExceeded)?;
    let tile_bytes = &stn[t_start..t_end];
    if crc32c(tile_bytes) != entry.tile_crc32c {
        return Err(TensorError::TileCrcMismatch(tile_idx));
    }

    match hdr.codec_mode {
        CodecMode::LosslessRansTile => {
            let table_start = hdr.table_start()?;
            let table = RansTable::decode_freqs(&stn[table_start..])?;
            let raw_tile_len = tile_raw_bytes(&hdr, tile_idx)?;
            if dst.len() < raw_tile_len {
                return Err(TensorError::OutputTooSmall);
            }
            let used = decode_block(tile_bytes, &table, &mut dst[..raw_tile_len])?;
            if used != tile_bytes.len() {
                return Err(TensorError::CorruptStream);
            }
            Ok(raw_tile_len)
        }
        CodecMode::ExpMantSplit => {
            let has_aux = (hdr.flags & FLAG_HAS_AUX_SCALES) != 0;
            let pcount = plane_count_for(hdr.dtype, has_aux);
            let table_start = hdr.table_start()?;
            if (hdr.table_len as usize) != pcount * FREQ_TABLE_BYTES {
                return Err(TensorError::CorruptStream);
            }
            let raw_tile_len = tile_raw_bytes(&hdr, tile_idx)?;
            if dst.len() < raw_tile_len {
                return Err(TensorError::OutputTooSmall);
            }
            let plens = plane_lengths(raw_tile_len, hdr.dtype, has_aux);
            let mut decoded_planes: Vec<Vec<u8>> = Vec::with_capacity(pcount);
            let mut cursor = 0usize;
            for (p, &plen) in plens.iter().enumerate() {
                let table = RansTable::decode_freqs(&stn[table_start + p * FREQ_TABLE_BYTES..])?;
                let mut pbuf = vec![0u8; plen];
                let used = decode_block(&tile_bytes[cursor..], &table, &mut pbuf)?;
                cursor += used;
                decoded_planes.push(pbuf);
            }
            if cursor != tile_bytes.len() {
                return Err(TensorError::CorruptStream);
            }
            let refs: Vec<&[u8]> = decoded_planes.iter().map(|v| v.as_slice()).collect();
            join_planes(&refs, hdr.dtype, has_aux, &mut dst[..raw_tile_len])?;
            Ok(raw_tile_len)
        }
        CodecMode::MxCodeVq => {
            let table_start = hdr.table_start()?;
            if hdr.table_len < 1 {
                return Err(TensorError::CorruptStream);
            }
            let cfg = MxCodeCfg::from_u8(stn[table_start])?;
            let need = cfg.data_bytes() + cfg.scale_bytes();
            if dst.len() < need {
                return Err(TensorError::OutputTooSmall);
            }
            let (out_data, out_scales) = dst[..need].split_at_mut(cfg.data_bytes());
            unpack_mxcode_qblock(tile_bytes, cfg, out_data, out_scales)?;
            Ok(need)
        }
        CodecMode::FastTurboKv => {
            let table_start = hdr.table_start()?;
            if hdr.table_len < 9 {
                return Err(TensorError::CorruptStream);
            }
            let bits = stn[table_start];
            let seed = u64::from_le_bytes([
                stn[table_start + 1],
                stn[table_start + 2],
                stn[table_start + 3],
                stn[table_start + 4],
                stn[table_start + 5],
                stn[table_start + 6],
                stn[table_start + 7],
                stn[table_start + 8],
            ]);
            let dim = hdr.dims[3] as usize;
            let need_bytes = dim.checked_mul(4).ok_or(TensorError::LimitExceeded)?;
            if dst.len() < need_bytes {
                return Err(TensorError::OutputTooSmall);
            }
            let mut tmp = vec![0.0f32; dim];
            fast_turboquant_decode(tile_bytes, dim, bits, seed, &mut tmp)?;
            for (i, &v) in tmp.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            Ok(need_bytes)
        }
    }
}

/// Extract the exact raw bytes for tile `tile_idx` in row-major `[B0*B1, M, K]` layout.
pub fn extract_tile_raw(
    spec: &TensorSpec,
    raw: &[u8],
    tile_m: u16,
    tile_k: u16,
    tile_idx: u32,
) -> Result<Vec<u8>, TensorError> {
    let rows = spec.dims[2] as usize;
    let cols = spec.dims[3] as usize;
    let tm = tile_m as usize;
    let tk = tile_k as usize;
    let tiles_m = rows.div_ceil(tm);
    let tiles_k = cols.div_ceil(tk);
    let tiles_per_batch = tiles_m * tiles_k;
    let batch = (tile_idx as usize) / tiles_per_batch;
    let rem = (tile_idx as usize) % tiles_per_batch;
    let bm = rem / tiles_k;
    let bk = rem % tiles_k;
    let r0 = bm * tm;
    let r1 = (r0 + tm).min(rows);
    let c0 = bk * tk;
    let c1 = (c0 + tk).min(cols);

    let full_row_data = spec.dtype.row_bytes(spec.dims[3])? as usize;
    let total_rows = (spec.dims[0] as usize) * (spec.dims[1] as usize) * rows;

    if spec.has_aux_scales {
        let data_region_len = total_rows * full_row_data;
        let full_row_scales = cols / 32;
        let c0_d = c0 / 2;
        let c1_d = c1 / 2;
        let c0_s = c0 / 32;
        let c1_s = c1 / 32;
        let mut out = Vec::with_capacity((r1 - r0) * ((c1_d - c0_d) + (c1_s - c0_s)));
        for r in r0..r1 {
            let gr = batch * rows + r;
            let row_off = gr * full_row_data;
            out.extend_from_slice(&raw[row_off + c0_d..row_off + c1_d]);
        }
        for r in r0..r1 {
            let gr = batch * rows + r;
            let s_off = data_region_len + gr * full_row_scales;
            out.extend_from_slice(&raw[s_off + c0_s..s_off + c1_s]);
        }
        Ok(out)
    } else {
        let (c0_b, c1_b) = byte_span_for_cols(spec.dtype, c0, c1);
        let mut out = Vec::with_capacity((r1 - r0) * (c1_b - c0_b));
        for r in r0..r1 {
            let gr = batch * rows + r;
            let row_off = gr * full_row_data;
            out.extend_from_slice(&raw[row_off + c0_b..row_off + c1_b]);
        }
        Ok(out)
    }
}

fn encode_lossless_tiled(
    spec: &TensorSpec,
    raw: &[u8],
    opts: &EncodeOptions,
    split: bool,
) -> Result<Vec<u8>, TensorError> {
    if opts.tile_m == 0 || opts.tile_k == 0 {
        return Err(TensorError::InvalidShape);
    }
    let flags = FLAG_GEMM_TILED
        | if spec.has_aux_scales {
            FLAG_HAS_AUX_SCALES
        } else {
            0
        };
    let mut hdr = StnHeader {
        version: STN1_VERSION,
        codec_mode: if split {
            CodecMode::ExpMantSplit
        } else {
            CodecMode::LosslessRansTile
        },
        dtype: spec.dtype,
        flags,
        rank: spec.rank,
        dims: spec.dims,
        tile_m: opts.tile_m,
        tile_k: opts.tile_k,
        tile_count: 0,
        table_len: 0,
        raw_byte_len: raw.len() as u64,
        payload_byte_len: 0,
    };
    hdr.tile_count = hdr.expected_tile_count()?;
    hdr.validate()?;

    let pcount = if split {
        plane_count_for(spec.dtype, spec.has_aux_scales)
    } else {
        1
    };

    // Collect tile raw payloads and build global per-plane histograms.
    let mut counts = vec![[0u64; 256]; pcount];
    let mut tiles_data: Vec<Vec<Vec<u8>>> = Vec::with_capacity(hdr.tile_count as usize);
    for t in 0..hdr.tile_count {
        let tr = extract_tile_raw(spec, raw, opts.tile_m, opts.tile_k, t)?;
        let planes = if split {
            split_planes(&tr, spec.dtype, spec.has_aux_scales)
        } else {
            vec![tr]
        };
        for (p, pbuf) in planes.iter().enumerate() {
            simd::histogram_u8(pbuf, &mut counts[p]);
        }
        tiles_data.push(planes);
    }

    let tables: Vec<RansTable> = counts.iter().map(RansTable::from_counts).collect();
    let mut table_bytes = vec![0u8; pcount * FREQ_TABLE_BYTES];
    for (p, tbl) in tables.iter().enumerate() {
        let dst: &mut [u8; FREQ_TABLE_BYTES] = (&mut table_bytes
            [p * FREQ_TABLE_BYTES..(p + 1) * FREQ_TABLE_BYTES])
            .try_into()
            .expect("exact table slice");
        tbl.encode_freqs(dst);
    }

    let mut entries = Vec::with_capacity(hdr.tile_count as usize);
    let mut payload = Vec::new();
    for planes in &tiles_data {
        let start = payload.len() as u64;
        for (p, pbuf) in planes.iter().enumerate() {
            encode_block(pbuf, &tables[p], &mut payload);
        }
        let len = (payload.len() as u64) - start;
        let crc = crc32c(&payload[start as usize..]);
        entries.push(TileIndexEntry {
            tile_offset: start,
            tile_len: len as u32,
            tile_crc32c: crc,
        });
    }

    hdr.table_len = table_bytes.len() as u32;
    hdr.payload_byte_len = payload.len() as u64;
    hdr.validate()?;
    assemble_container(&hdr, &entries, &table_bytes, &payload)
}

fn decode_lossless_tiled(stn: &[u8], hdr: &StnHeader) -> Result<Vec<u8>, TensorError> {
    let raw_len = usize::try_from(hdr.raw_byte_len).map_err(|_| TensorError::LimitExceeded)?;
    let mut out = vec![0u8; raw_len];
    let rows = hdr.dims[2] as usize;
    let cols = hdr.dims[3] as usize;
    let tm = hdr.tile_m as usize;
    let tk = hdr.tile_k as usize;
    let tiles_m = rows.div_ceil(tm);
    let tiles_k = cols.div_ceil(tk);
    let tiles_per_batch = tiles_m * tiles_k;
    let full_row_data = hdr.dtype.row_bytes(hdr.dims[3])? as usize;
    let total_rows = (hdr.dims[0] as usize) * (hdr.dims[1] as usize) * rows;
    let has_aux = (hdr.flags & FLAG_HAS_AUX_SCALES) != 0;

    let mut scratch = Vec::new();
    for t in 0..hdr.tile_count {
        let need = tile_raw_bytes(hdr, t)?;
        if scratch.len() < need {
            scratch.resize(need, 0);
        }
        decode_tile_into(stn, t, &mut scratch[..need])?;

        let batch = (t as usize) / tiles_per_batch;
        let rem = (t as usize) % tiles_per_batch;
        let bm = rem / tiles_k;
        let bk = rem % tiles_k;
        let r0 = bm * tm;
        let r1 = (r0 + tm).min(rows);
        let c0 = bk * tk;
        let c1 = (c0 + tk).min(cols);

        if has_aux {
            let data_region_len = total_rows * full_row_data;
            let full_row_scales = cols / 32;
            let row_d = (c1 - c0) / 2;
            let row_s = (c1 - c0) / 32;
            let c0_d = c0 / 2;
            let c0_s = c0 / 32;
            let n_rows = r1 - r0;
            for dr in 0..n_rows {
                let gr = batch * rows + r0 + dr;
                let dst_off = gr * full_row_data + c0_d;
                let src_off = dr * row_d;
                out[dst_off..dst_off + row_d].copy_from_slice(&scratch[src_off..src_off + row_d]);
            }
            let scale_src_base = n_rows * row_d;
            for dr in 0..n_rows {
                let gr = batch * rows + r0 + dr;
                let dst_off = data_region_len + gr * full_row_scales + c0_s;
                let src_off = scale_src_base + dr * row_s;
                out[dst_off..dst_off + row_s].copy_from_slice(&scratch[src_off..src_off + row_s]);
            }
        } else {
            let (c0_b, c1_b) = byte_span_for_cols(hdr.dtype, c0, c1);
            let row_b = c1_b - c0_b;
            for dr in 0..(r1 - r0) {
                let gr = batch * rows + r0 + dr;
                let dst_off = gr * full_row_data + c0_b;
                let src_off = dr * row_b;
                out[dst_off..dst_off + row_b].copy_from_slice(&scratch[src_off..src_off + row_b]);
            }
        }
    }
    Ok(out)
}

fn encode_mxcode_tensor(
    spec: &TensorSpec,
    raw: &[u8],
    opts: &EncodeOptions,
) -> Result<Vec<u8>, TensorError> {
    if spec.dtype != TensorDtype::Mxfp4E2M1 || !spec.has_aux_scales {
        return Err(TensorError::InvalidArgument);
    }
    let cfg = opts.mxcode_cfg;
    let rows = spec.dims[2] as usize;
    let cols = spec.dims[3] as usize;
    if !rows.is_multiple_of(cfg.qb_rows()) || !cols.is_multiple_of(128) {
        return Err(TensorError::InvalidShape);
    }
    let flags = FLAG_HAS_AUX_SCALES | FLAG_GEMM_TILED | mxcode_flags(cfg, opts.prescale_plus);
    let mut hdr = StnHeader {
        version: STN1_VERSION,
        codec_mode: CodecMode::MxCodeVq,
        dtype: spec.dtype,
        flags,
        rank: spec.rank,
        dims: spec.dims,
        tile_m: cfg.qb_rows() as u16,
        tile_k: 128,
        tile_count: 0,
        table_len: 1,
        raw_byte_len: raw.len() as u64,
        payload_byte_len: 0,
    };
    hdr.tile_count = hdr.expected_tile_count()?;
    hdr.validate()?;

    let table_bytes = [cfg as u8];
    let stride = cfg.qb_stride();
    let mut payload = vec![0u8; (hdr.tile_count as usize) * stride];
    let mut entries = Vec::with_capacity(hdr.tile_count as usize);
    for t in 0..hdr.tile_count {
        let tr = extract_tile_raw(spec, raw, hdr.tile_m, 128, t)?;
        let (data, scales) = tr.split_at(cfg.data_bytes());
        let off = (t as usize) * stride;
        pack_mxcode_qblock(data, scales, cfg, &mut payload[off..off + stride])?;
        entries.push(TileIndexEntry {
            tile_offset: off as u64,
            tile_len: stride as u32,
            tile_crc32c: crc32c(&payload[off..off + stride]),
        });
    }
    hdr.payload_byte_len = payload.len() as u64;
    hdr.validate()?;
    assemble_container(&hdr, &entries, &table_bytes, &payload)
}

fn decode_mxcode_tensor(stn: &[u8], hdr: &StnHeader) -> Result<Vec<u8>, TensorError> {
    let raw_len = usize::try_from(hdr.raw_byte_len).map_err(|_| TensorError::LimitExceeded)?;
    let mut out = vec![0u8; raw_len];
    let rows = hdr.dims[2] as usize;
    let cols = hdr.dims[3] as usize;
    let tm = hdr.tile_m as usize;
    let tk = 128usize;
    let tiles_m = rows / tm;
    let tiles_k = cols / tk;
    let tiles_per_batch = tiles_m * tiles_k;
    let full_row_data = cols / 2;
    let full_row_scales = cols / 32;
    let total_rows = (hdr.dims[0] as usize) * (hdr.dims[1] as usize) * rows;
    let data_region_len = total_rows * full_row_data;
    let row_d = tk / 2;
    let row_s = tk / 32;
    let mut scratch = vec![0u8; tm * (row_d + row_s)];

    for t in 0..hdr.tile_count {
        decode_tile_into(stn, t, &mut scratch)?;
        let batch = (t as usize) / tiles_per_batch;
        let rem = (t as usize) % tiles_per_batch;
        let bm = rem / tiles_k;
        let bk = rem % tiles_k;
        let r0 = bm * tm;
        let c0 = bk * tk;
        for dr in 0..tm {
            let gr = batch * rows + r0 + dr;
            let dst_d = gr * full_row_data + c0 / 2;
            out[dst_d..dst_d + row_d].copy_from_slice(&scratch[dr * row_d..(dr + 1) * row_d]);
            let dst_s = data_region_len + gr * full_row_scales + c0 / 32;
            let src_s = tm * row_d + dr * row_s;
            out[dst_s..dst_s + row_s].copy_from_slice(&scratch[src_s..src_s + row_s]);
        }
    }
    Ok(out)
}

fn encode_turbo_tensor(
    spec: &TensorSpec,
    raw: &[u8],
    opts: &EncodeOptions,
) -> Result<Vec<u8>, TensorError> {
    if spec.dtype != TensorDtype::Fp32 {
        return Err(TensorError::InvalidArgument);
    }
    let dim = spec.dims[3] as usize;
    let n_vecs = (spec.dims[0] as usize) * (spec.dims[1] as usize) * (spec.dims[2] as usize);
    let enc_len = fast_turboquant_encoded_len(dim, opts.turbo_bits)?;
    let mut table_bytes = vec![0u8; 9];
    table_bytes[0] = opts.turbo_bits;
    table_bytes[1..9].copy_from_slice(&opts.turbo_seed.to_le_bytes());

    let mut payload = vec![0u8; n_vecs * enc_len];
    let mut entries = Vec::with_capacity(n_vecs);
    let mut row_f32 = vec![0.0f32; dim];
    for v in 0..n_vecs {
        let base = v * dim * 4;
        for (i, slot) in row_f32.iter_mut().enumerate() {
            let o = base + i * 4;
            *slot = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        }
        let off = v * enc_len;
        fast_turboquant_encode(
            &row_f32,
            opts.turbo_bits,
            opts.turbo_seed.wrapping_add(v as u64),
            &mut payload[off..off + enc_len],
        )?;
        entries.push(TileIndexEntry {
            tile_offset: off as u64,
            tile_len: enc_len as u32,
            tile_crc32c: crc32c(&payload[off..off + enc_len]),
        });
    }

    let hdr = StnHeader {
        version: STN1_VERSION,
        codec_mode: CodecMode::FastTurboKv,
        dtype: TensorDtype::Fp32,
        flags: 0,
        rank: spec.rank,
        dims: spec.dims,
        tile_m: 1,
        tile_k: dim.min(u16::MAX as usize) as u16,
        tile_count: n_vecs as u32,
        table_len: table_bytes.len() as u32,
        raw_byte_len: raw.len() as u64,
        payload_byte_len: payload.len() as u64,
    };
    hdr.validate()?;
    assemble_container(&hdr, &entries, &table_bytes, &payload)
}

fn decode_turbo_tensor(stn: &[u8], hdr: &StnHeader) -> Result<Vec<u8>, TensorError> {
    let table_start = hdr.table_start()?;
    if hdr.table_len < 9 {
        return Err(TensorError::CorruptStream);
    }
    let bits = stn[table_start];
    let base_seed = u64::from_le_bytes([
        stn[table_start + 1],
        stn[table_start + 2],
        stn[table_start + 3],
        stn[table_start + 4],
        stn[table_start + 5],
        stn[table_start + 6],
        stn[table_start + 7],
        stn[table_start + 8],
    ]);
    let dim = hdr.dims[3] as usize;
    let n_vecs = hdr.tile_count as usize;
    let raw_len = n_vecs
        .checked_mul(dim)
        .and_then(|v| v.checked_mul(4))
        .ok_or(TensorError::LimitExceeded)?;
    let mut out = vec![0u8; raw_len];
    let mut tmp = vec![0.0f32; dim];
    let ps = hdr.payload_start()?;
    for v in 0..n_vecs {
        let entry = read_tile_entry(stn, hdr, v as u32)?;
        let t_start = ps + entry.tile_offset as usize;
        let t_end = t_start + entry.tile_len as usize;
        let slice = &stn[t_start..t_end];
        if crc32c(slice) != entry.tile_crc32c {
            return Err(TensorError::TileCrcMismatch(v as u32));
        }
        fast_turboquant_decode(slice, dim, bits, base_seed.wrapping_add(v as u64), &mut tmp)?;
        let base = v * dim * 4;
        for (i, &val) in tmp.iter().enumerate() {
            out[base + i * 4..base + i * 4 + 4].copy_from_slice(&val.to_le_bytes());
        }
    }
    Ok(out)
}

fn assemble_container(
    hdr: &StnHeader,
    entries: &[TileIndexEntry],
    table: &[u8],
    payload: &[u8],
) -> Result<Vec<u8>, TensorError> {
    let total = hdr.total_bytes()?;
    let pad = hdr.alignment_pad_len()?;
    let mut out = Vec::with_capacity(total);
    let mut hbuf = [0u8; HEADER_BYTES];
    hdr.encode(&mut hbuf);
    out.extend_from_slice(&hbuf);
    for e in entries {
        let mut ebuf = [0u8; TILE_INDEX_ENTRY_BYTES];
        e.encode(&mut ebuf);
        out.extend_from_slice(&ebuf);
    }
    out.extend_from_slice(table);
    out.resize(out.len() + pad, 0u8);
    out.extend_from_slice(payload);
    Ok(out)
}

fn verify_padding_zero(stn: &[u8], hdr: &StnHeader) -> Result<(), TensorError> {
    let te = hdr.table_end()?;
    let ps = hdr.payload_start()?;
    if stn[te..ps].iter().any(|&b| b != 0) {
        return Err(TensorError::NonZeroReserved);
    }
    Ok(())
}

fn tile_raw_bytes(hdr: &StnHeader, tile_idx: u32) -> Result<usize, TensorError> {
    let rows = hdr.dims[2] as usize;
    let cols = hdr.dims[3] as usize;
    let tm = hdr.tile_m as usize;
    let tk = hdr.tile_k as usize;
    let tiles_m = rows.div_ceil(tm);
    let tiles_k = cols.div_ceil(tk);
    let rem = (tile_idx as usize) % (tiles_m * tiles_k);
    let bm = rem / tiles_k;
    let bk = rem % tiles_k;
    let r0 = bm * tm;
    let r1 = (r0 + tm).min(rows);
    let c0 = bk * tk;
    let c1 = (c0 + tk).min(cols);
    let h = r1 - r0;
    let has_aux = (hdr.flags & FLAG_HAS_AUX_SCALES) != 0;
    if has_aux {
        Ok(h * ((c1 - c0) / 2 + (c1 - c0) / 32))
    } else {
        let (b0, b1) = byte_span_for_cols(hdr.dtype, c0, c1);
        Ok(h * (b1 - b0))
    }
}

#[inline]
fn byte_span_for_cols(dtype: TensorDtype, c0: usize, c1: usize) -> (usize, usize) {
    match dtype {
        TensorDtype::Bf16 | TensorDtype::Fp16 => (c0 * 2, c1 * 2),
        TensorDtype::Fp8E4M3 | TensorDtype::Fp8E5M2 | TensorDtype::Int8 => (c0, c1),
        TensorDtype::Fp32 => (c0 * 4, c1 * 4),
        TensorDtype::Mxfp4E2M1 | TensorDtype::Int4 => (c0 / 2, c1 / 2),
    }
}
