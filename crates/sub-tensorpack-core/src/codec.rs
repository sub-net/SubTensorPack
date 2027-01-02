//! High-level `STN1` container encoding, full decoding, and random-access tile decoding.

use alloc::vec::Vec;

use crate::crc32c::crc32c;
use crate::error::TensorError;
use crate::format::{
    CodecMode, StnHeader, TensorDtype, TensorSpec, TileIndexEntry, FLAG_GEMM_TILED,
    FLAG_HAS_AUX_SCALES, FLAG_PRESCALE_PLUS, HEADER_BYTES, MAX_TILE_PAYLOAD_BYTES, STN1_VERSION,
    TILE_INDEX_ENTRY_BYTES,
};
use crate::mxcode::{mxcode_flags, unpack_mxcode_qblock, MxCodeCfg};
use crate::plane::{join_planes, plane_count_for, plane_lengths, split_planes};
use crate::rans::{decode_block, encode_reusing, RansTable, FREQ_TABLE_BYTES};
use crate::simd;
use crate::turboquant::{decode_with_work, encode_with_work, fast_turboquant_encoded_len};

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
    /// Encode exact PreScale+ scale dictionaries on eligible MXCode tiles.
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

/// Byte budgets applied before allocating decoded tensor output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeLimits {
    pub max_tensor_bytes: u64,
    pub max_total_output_bytes: u64,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self {
            max_tensor_bytes: 1024 * 1024 * 1024,
            max_total_output_bytes: 4 * 1024 * 1024 * 1024,
        }
    }
}

impl DecodeLimits {
    fn check_tensor(self, decoded_bytes: u64, raw_byte_len: u64) -> Result<u64, TensorError> {
        if raw_byte_len > self.max_tensor_bytes {
            return Err(TensorError::OutputBudgetExceeded {
                requested: raw_byte_len,
                limit: self.max_tensor_bytes,
            });
        }
        let requested =
            decoded_bytes
                .checked_add(raw_byte_len)
                .ok_or(TensorError::OutputBudgetExceeded {
                    requested: u64::MAX,
                    limit: self.max_total_output_bytes,
                })?;
        if requested > self.max_total_output_bytes {
            return Err(TensorError::OutputBudgetExceeded {
                requested,
                limit: self.max_total_output_bytes,
            });
        }
        Ok(requested)
    }
}

/// Validate the header, container extent and mode-specific table geometry.
pub fn read_header(stn: &[u8]) -> Result<StnHeader, TensorError> {
    let hdr = StnHeader::decode(stn)?;
    let total = hdr.total_bytes()?;
    if stn.len() < total {
        return Err(TensorError::Truncated);
    }
    let table = &stn[hdr.table_start()?..hdr.table_end()?];
    match hdr.codec_mode {
        CodecMode::FastTurboKv => {
            let len = fast_turboquant_encoded_len(hdr.dims[3] as usize, table[0])?;
            if hdr.payload_byte_len != len as u64 * u64::from(hdr.tile_count) {
                return Err(TensorError::LengthMismatch);
            }
        }
        CodecMode::MxCodeVq => {
            let cfg = MxCodeCfg::from_u8(table[0])?;
            let plus = hdr.flags & FLAG_PRESCALE_PLUS != 0;
            if cfg.qb_rows() != hdr.tile_m as usize
                || hdr.flags != FLAG_HAS_AUX_SCALES | FLAG_GEMM_TILED | mxcode_flags(cfg, plus)
            {
                return Err(TensorError::InvalidShape);
            }
            let count = u64::from(hdr.tile_count);
            if hdr.payload_byte_len < count * mx_stride(cfg, plus) as u64
                || hdr.payload_byte_len > hdr.raw_byte_len
            {
                return Err(TensorError::LengthMismatch);
            }
        }
        _ => {}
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
    let off = (tile_idx as usize)
        .checked_mul(TILE_INDEX_ENTRY_BYTES)
        .and_then(|n| n.checked_add(HEADER_BYTES))
        .ok_or(TensorError::LimitExceeded)?;
    TileIndexEntry::decode(
        stn.get(off..).ok_or(TensorError::Truncated)?,
        hdr.payload_byte_len,
    )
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

/// Decode an entire `STN1` container using the default output budgets.
pub fn decode_tensor(stn: &[u8]) -> Result<Vec<u8>, TensorError> {
    decode_with_limits(stn, &DecodeLimits::default())
}

/// Decode an entire `STN1` container after checking its declared output size.
pub fn decode_with_limits(stn: &[u8], limits: &DecodeLimits) -> Result<Vec<u8>, TensorError> {
    let hdr = read_header(stn)?;
    verify_padding_zero(stn, &hdr)?;
    limits.check_tensor(0, hdr.raw_byte_len)?;
    decode_tiled(stn, &hdr)
}

/// Decode one tile without padding, including its auxiliary scales when present.
pub fn decode_tile_into(stn: &[u8], tile_idx: u32, dst: &mut [u8]) -> Result<usize, TensorError> {
    let hdr = read_header(stn)?;
    verify_padding_zero(stn, &hdr)?;
    let tile = checked_tile(stn, &hdr, tile_idx)?;
    Decoder::new(stn, &hdr)?.decode(&hdr, tile_idx, tile, dst)
}

/// Validate the index and payload before allocating exactly one tile (also on wasm32).
pub fn decode_tile(stn: &[u8], tile_idx: u32) -> Result<Vec<u8>, TensorError> {
    let hdr = read_header(stn)?;
    verify_padding_zero(stn, &hdr)?;
    let tile = checked_tile(stn, &hdr, tile_idx)?;
    let mut decoder = Decoder::new(stn, &hdr)?;
    let mut dst = zeroed(tile_raw_bytes(&hdr, tile_idx)? as u64)?;
    decoder.decode(&hdr, tile_idx, tile, &mut dst)?;
    Ok(dst)
}

fn reserved_vec<T>(capacity: usize) -> Result<Vec<T>, TensorError> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(capacity)
        .map_err(|_| TensorError::AllocationFailed)?;
    Ok(buf)
}

fn try_resize<T: Clone>(buf: &mut Vec<T>, len: usize, value: T) -> Result<(), TensorError> {
    buf.try_reserve_exact(len.saturating_sub(buf.len()))
        .map_err(|_| TensorError::AllocationFailed)?;
    buf.resize(len, value);
    Ok(())
}

fn zeroed(len: u64) -> Result<Vec<u8>, TensorError> {
    let n = usize::try_from(len).map_err(|_| TensorError::AllocationFailed)?;
    let mut buf = Vec::new();
    try_resize(&mut buf, n, 0)?;
    Ok(buf)
}

fn checked_tile<'a>(stn: &'a [u8], hdr: &StnHeader, idx: u32) -> Result<&'a [u8], TensorError> {
    let entry = read_tile_entry(stn, hdr, idx)?;
    let start = hdr.payload_start()? + entry.tile_offset as usize;
    let tile = &stn[start..start + entry.tile_len as usize];
    if tile.is_empty() {
        return Err(TensorError::Truncated);
    }
    if crc32c(tile) != entry.tile_crc32c {
        return Err(TensorError::TileCrcMismatch(idx));
    }
    Ok(tile)
}

struct Decoder<'a> {
    table: &'a [u8],
    rans: Vec<RansTable>,
    planes: Vec<Vec<u8>>,
    floats: Vec<f32>,
    work: Vec<f32>,
}

impl<'a> Decoder<'a> {
    fn new(stn: &'a [u8], hdr: &StnHeader) -> Result<Self, TensorError> {
        let table = &stn[hdr.table_start()?..hdr.table_end()?];
        let chunks = table.as_chunks::<FREQ_TABLE_BYTES>().0;
        let mut rans = reserved_vec(chunks.len())?;
        for chunk in chunks {
            rans.push(RansTable::decode_freqs(chunk)?);
        }
        let mut planes = reserved_vec(rans.len())?;
        try_resize(&mut planes, rans.len(), Vec::new())?;
        Ok(Self {
            table,
            planes,
            rans,
            floats: Vec::new(),
            work: Vec::new(),
        })
    }

    fn decode(
        &mut self,
        hdr: &StnHeader,
        idx: u32,
        tile: &[u8],
        dst: &mut [u8],
    ) -> Result<usize, TensorError> {
        let n = tile_raw_bytes(hdr, idx)?;
        let dst = dst.get_mut(..n).ok_or(TensorError::OutputTooSmall)?;
        match hdr.codec_mode {
            CodecMode::LosslessRansTile => {
                if decode_block(tile, &self.rans[0], dst)? != tile.len() {
                    return Err(TensorError::CorruptStream);
                }
            }
            CodecMode::ExpMantSplit => {
                let aux = hdr.flags & FLAG_HAS_AUX_SCALES != 0;
                let mut cursor = 0;
                for (p, len) in plane_lengths(n, hdr.dtype, aux).into_iter().enumerate() {
                    try_resize(&mut self.planes[p], len, 0)?;
                    cursor += decode_block(&tile[cursor..], &self.rans[p], &mut self.planes[p])?;
                }
                if cursor != tile.len() {
                    return Err(TensorError::CorruptStream);
                }
                let mut refs = reserved_vec(self.planes.len())?;
                refs.extend(self.planes.iter().map(Vec::as_slice));
                join_planes(&refs, hdr.dtype, aux, dst)?;
            }
            CodecMode::MxCodeVq => {
                let cfg = MxCodeCfg::from_u8(self.table[0])?;
                let plus = hdr.flags & FLAG_PRESCALE_PLUS != 0;
                if tile.len() == n {
                    dst.copy_from_slice(tile);
                } else if tile.len() == mx_stride(cfg, plus) {
                    let (data, scales) = dst.split_at_mut(cfg.data_bytes());
                    if plus {
                        let base = cfg.qb_stride() - cfg.scale_bytes();
                        let mut qb = zeroed(cfg.qb_stride() as u64)?;
                        qb[..base].copy_from_slice(&tile[..base]);
                        crate::decompress_scales_prescale_plus(&tile[base..], &mut qb[base..])?;
                        unpack_mxcode_qblock(&qb, cfg, data, scales)?;
                    } else {
                        unpack_mxcode_qblock(tile, cfg, data, scales)?;
                    }
                } else {
                    return Err(TensorError::LengthMismatch);
                }
            }
            CodecMode::FastTurboKv => {
                let bits = self.table[0];
                let seed = u64::from_le_bytes(self.table[1..].try_into().unwrap())
                    .wrapping_add(idx.into());
                let dim = n / 4;
                if tile.len() != fast_turboquant_encoded_len(dim, bits)? {
                    return Err(TensorError::LengthMismatch);
                }
                try_resize(&mut self.floats, dim, 0.0)?;
                decode_with_work(tile, dim, bits, seed, &mut self.floats, &mut self.work)?;
                for (chunk, v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(&self.floats) {
                    chunk.copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        Ok(n)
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
    if raw.len() as u64 != spec.validate_and_raw_len()? {
        return Err(TensorError::LengthMismatch);
    }
    if tile_m == 0
        || tile_k == 0
        || (spec.dtype.byte_width().is_none() && !tile_k.is_multiple_of(2))
        || (spec.has_aux_scales && !tile_k.is_multiple_of(32))
    {
        return Err(TensorError::InvalidShape);
    }
    let rows = spec.dims[2] as usize;
    let cols = spec.dims[3] as usize;
    let tm = tile_m as usize;
    let tk = tile_k as usize;
    let tiles_m = rows.div_ceil(tm);
    let tiles_k = cols.div_ceil(tk);
    let tiles_per_batch = tiles_m * tiles_k;
    let batch = (tile_idx as usize) / tiles_per_batch;
    if batch >= spec.dims[0] as usize * spec.dims[1] as usize {
        return Err(TensorError::TileOutOfRange(tile_idx));
    }
    let rem = (tile_idx as usize) % tiles_per_batch;
    let bm = rem / tiles_k;
    let bk = rem % tiles_k;
    let r0 = bm * tm;
    let r1 = r0.saturating_add(tm).min(rows);
    let c0 = bk * tk;
    let c1 = c0.saturating_add(tk).min(cols);

    let full_row_data = spec.dtype.row_bytes(spec.dims[3])? as usize;
    let total_rows = (spec.dims[0] as usize) * (spec.dims[1] as usize) * rows;

    if spec.has_aux_scales {
        let data_region_len = total_rows * full_row_data;
        let full_row_scales = cols / 32;
        let c0_d = c0 / 2;
        let c1_d = c1 / 2;
        let c0_s = c0 / 32;
        let c1_s = c1 / 32;
        let mut out = reserved_vec((r1 - r0) * ((c1_d - c0_d) + (c1_s - c0_s)))?;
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
        let mut out = reserved_vec((r1 - r0) * (c1_b - c0_b))?;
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
    let pcount = if split {
        plane_count_for(spec.dtype, spec.has_aux_scales)
    } else {
        1
    };

    hdr.table_len = (pcount * FREQ_TABLE_BYTES) as u32;
    hdr.validate()?;
    // Two bounded passes. A global histogram is equivalent to concatenating
    // tile histograms only when plane packing has no tile-local bit padding.
    let mut counts = reserved_vec(pcount)?;
    try_resize(&mut counts, pcount, [0u64; 256])?;
    let planes_for = |t| -> Result<Vec<Vec<u8>>, TensorError> {
        let tr = extract_tile_raw(spec, raw, opts.tile_m, opts.tile_k, t)?;
        Ok(if split && pcount > 1 {
            split_planes(&tr, spec.dtype, spec.has_aux_scales)
        } else {
            let mut planes = reserved_vec(1)?;
            planes.push(tr);
            planes
        })
    };
    if pcount == 1 {
        simd::histogram_u8(raw, &mut counts[0]);
    } else if spec.dtype == TensorDtype::Bf16 {
        let mut exp = [0; 4096];
        let mut sm = [0; 4096];
        for chunk in raw.chunks(8192) {
            let n = chunk.len() / 2;
            simd::split_bf16(chunk, &mut exp[..n], &mut sm[..n]);
            simd::histogram_u8(&exp[..n], &mut counts[0]);
            simd::histogram_u8(&sm[..n], &mut counts[1]);
        }
    } else {
        for t in 0..hdr.tile_count {
            for (p, plane) in planes_for(t)?.iter().enumerate() {
                simd::histogram_u8(plane, &mut counts[p]);
            }
        }
    }

    let mut tables = reserved_vec(counts.len())?;
    tables.extend(counts.iter().map(RansTable::from_counts));
    let mut table_bytes = zeroed((pcount * FREQ_TABLE_BYTES) as u64)?;
    for (p, tbl) in tables.iter().enumerate() {
        let dst: &mut [u8; FREQ_TABLE_BYTES] = (&mut table_bytes
            [p * FREQ_TABLE_BYTES..(p + 1) * FREQ_TABLE_BYTES])
            .try_into()
            .expect("exact table slice");
        tbl.encode_freqs(dst);
    }

    let mut entries = reserved_vec(hdr.tile_count as usize)?;
    let mut payload = Vec::new();
    let mut lanes = Default::default();
    for t in 0..hdr.tile_count {
        let planes = planes_for(t)?;
        let start = payload.len() as u64;
        for (p, pbuf) in planes.iter().enumerate() {
            encode_reusing(pbuf, &tables[p], &mut payload, &mut lanes);
        }
        let len = (payload.len() as u64) - start;
        if len > MAX_TILE_PAYLOAD_BYTES as u64 {
            return Err(TensorError::LimitExceeded);
        }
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

fn decode_tiled(stn: &[u8], hdr: &StnHeader) -> Result<Vec<u8>, TensorError> {
    let mut decoder = Decoder::new(stn, hdr)?;
    // Reject malformed ranges and repeated/overlapping payloads before expanding anything.
    let fixed_len = if hdr.codec_mode == CodecMode::FastTurboKv {
        Some(fast_turboquant_encoded_len(
            hdr.dims[3] as usize,
            decoder.table[0],
        )?)
    } else {
        None
    };
    let mut offset = 0;
    for t in 0..hdr.tile_count {
        let e = read_tile_entry(stn, hdr, t)?;
        if fixed_len.is_some_and(|len| e.tile_len as usize != len) {
            return Err(TensorError::LengthMismatch);
        }
        if e.tile_offset != offset || e.tile_len == 0 {
            return Err(TensorError::CorruptStream);
        }
        offset += u64::from(e.tile_len);
    }
    if offset != hdr.payload_byte_len {
        return Err(TensorError::CorruptStream);
    }
    let mut out = zeroed(hdr.raw_byte_len)?;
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
            try_resize(&mut scratch, need, 0)?;
        }
        decoder.decode(hdr, t, checked_tile(stn, hdr, t)?, &mut scratch[..need])?;

        let batch = (t as usize) / tiles_per_batch;
        let rem = (t as usize) % tiles_per_batch;
        let bm = rem / tiles_k;
        let bk = rem % tiles_k;
        let r0 = bm * tm;
        let r1 = r0.saturating_add(tm).min(rows);
        let c0 = bk * tk;
        let c1 = c0.saturating_add(tk).min(cols);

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
    if opts.prescale_plus && cfg.is_postscale() {
        return Err(TensorError::InvalidArgument);
    }
    let mut payload = Vec::new();
    let mut entries = reserved_vec(hdr.tile_count as usize)?;
    let mut qb = zeroed(cfg.qb_stride() as u64)?;
    let mut used_plus = false;
    for t in 0..hdr.tile_count {
        let tr = extract_tile_raw(spec, raw, hdr.tile_m, hdr.tile_k, t)?;
        let (data, scales) = tr.split_at(cfg.data_bytes());
        let off = payload.len();
        // Raw tiles have a distinct length for every configuration. Never
        // silently substitute a nearest centroid or median scale in a container.
        if crate::mxcode::pack_exact(data, scales, cfg, opts.prescale_plus, &mut qb)? {
            payload.extend_from_slice(&qb[..mx_stride(cfg, opts.prescale_plus)]);
            used_plus |= opts.prescale_plus;
        } else {
            payload.extend_from_slice(&tr);
        }
        entries.push(TileIndexEntry {
            tile_offset: off as u64,
            tile_len: (payload.len() - off) as u32,
            tile_crc32c: crc32c(&payload[off..]),
        });
    }
    if !used_plus {
        hdr.flags &= !FLAG_PRESCALE_PLUS;
    }
    hdr.payload_byte_len = payload.len() as u64;
    hdr.validate()?;
    assemble_container(&hdr, &entries, &table_bytes, &payload)
}

fn mx_stride(cfg: MxCodeCfg, plus: bool) -> usize {
    if plus {
        cfg.qb_stride() - cfg.scale_bytes() + crate::prescale_plus_bytes(cfg)
    } else {
        cfg.qb_stride()
    }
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
    let n_vecs_u64 = u64::from(spec.dims[0])
        .checked_mul(u64::from(spec.dims[1]))
        .and_then(|v| v.checked_mul(u64::from(spec.dims[2])))
        .ok_or(TensorError::LimitExceeded)?;
    if n_vecs_u64 > u64::from(crate::MAX_TILES) || dim > u16::MAX as usize {
        return Err(TensorError::LimitExceeded);
    }
    let n_vecs = n_vecs_u64 as usize;
    let enc_len = fast_turboquant_encoded_len(dim, opts.turbo_bits)?;
    let payload_bytes = n_vecs_u64
        .checked_mul(enc_len as u64)
        .ok_or(TensorError::LimitExceeded)?;
    if payload_bytes > crate::MAX_RAW_BYTES {
        return Err(TensorError::LimitExceeded);
    }
    let mut table_bytes = zeroed(9)?;
    table_bytes[0] = opts.turbo_bits;
    table_bytes[1..9].copy_from_slice(&opts.turbo_seed.to_le_bytes());

    let mut payload = zeroed(payload_bytes)?;
    let mut entries = reserved_vec(n_vecs)?;
    let mut work = Vec::new();
    let mut row_f32 = reserved_vec(dim)?;
    try_resize(&mut row_f32, dim, 0.0f32)?;
    for v in 0..n_vecs {
        let base = v * dim * 4;
        for (i, slot) in row_f32.iter_mut().enumerate() {
            let o = base + i * 4;
            *slot = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        }
        let off = v * enc_len;
        encode_with_work(
            &row_f32,
            opts.turbo_bits,
            opts.turbo_seed.wrapping_add(v as u64),
            &mut payload[off..off + enc_len],
            &mut work,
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
        tile_k: dim as u16,
        tile_count: n_vecs as u32,
        table_len: table_bytes.len() as u32,
        raw_byte_len: raw.len() as u64,
        payload_byte_len: payload.len() as u64,
    };
    hdr.validate()?;
    assemble_container(&hdr, &entries, &table_bytes, &payload)
}

fn assemble_container(
    hdr: &StnHeader,
    entries: &[TileIndexEntry],
    table: &[u8],
    payload: &[u8],
) -> Result<Vec<u8>, TensorError> {
    let total = hdr.total_bytes()?;
    let pad = hdr.alignment_pad_len()?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| TensorError::AllocationFailed)?;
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
    let r1 = r0.saturating_add(tm).min(rows);
    let c0 = bk * tk;
    let c1 = c0.saturating_add(tk).min(cols);
    let h = r1 - r0;
    let has_aux = (hdr.flags & FLAG_HAS_AUX_SCALES) != 0;
    if has_aux {
        Ok(h * ((c1 - c0) / 2 + (c1 - c0) / 32))
    } else {
        Ok(h * hdr.dtype.row_bytes((c1 - c0) as u32)? as usize)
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
