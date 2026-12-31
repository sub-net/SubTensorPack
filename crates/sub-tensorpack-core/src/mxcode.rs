//! MXCode vector quantization to native OCP MXFP4 QBlocks (`PreScale`, `PostScale`, `PreScale+`).
//!
//! Each `[qb_rows, 128]` QBlock stores (16-byte aligned):
//! - `codebook[256]`: 256 `u16` entries (`512 B`), each packing 4 FP4 E2M1 nibbles.
//! - `indices[qb_rows][32]`: `qb_rows * 32` bytes in MMA `t4`-interleaved column order.
//! - `scales`: `qb_rows * 4` bytes UE8M0 (`PreScale`), or `16 B` shared trailer (`PostScale`).
//!
//! Unpacking reconstructs native OCP MXFP4 (`e2m1x2` + UE8M0) via direct `u16` table
//! lookup with zero intermediate BF16 or FP32 weights.

use crate::error::TensorError;
use crate::format::{FLAG_POSTSCALE, FLAG_PRESCALE, FLAG_PRESCALE_PLUS};

/// Codebook entry count (8-bit index per 4-nibble `u16` vector).
pub const MXCODE_CODEBOOK_LEN: usize = 256;
/// Codebook byte length (`256 * 2 = 512 B`).
pub const MXCODE_CODEBOOK_BYTES: usize = MXCODE_CODEBOOK_LEN * 2;
/// Fixed column width of every MXCode QBlock (`128` FP4 elements = `64 B` data = `32` `u16` vectors).
pub const MXCODE_QB_COLS: usize = 128;
/// Bytes per row of packed `e2m1x2` nibbles (`128 / 2 = 64 B`).
pub const MXCODE_ROW_DATA_BYTES: usize = MXCODE_QB_COLS / 2;
/// Scale bytes per row (`128 / 32 = 4` UE8M0 block-32 scales).
pub const MXCODE_ROW_SCALE_BYTES: usize = MXCODE_QB_COLS / 32;
/// PostScale trailer size in bytes (byte 0 holds shared UE8M0 scale, bytes 1..16 zero).
pub const MXCODE_POSTSCALE_BYTES: usize = 16;

/// MMA `t4`-interleaved 32-byte row permutation for `u16` vector indices.
pub const MMA_T4_PERM: [u8; 32] = [
    0, 1, 8, 9, 16, 17, 24, 25, 2, 3, 10, 11, 18, 19, 26, 27, 4, 5, 12, 13, 20, 21, 28, 29, 6, 7,
    14, 15, 22, 23, 30, 31,
];

/// FP4 E2M1 nibble-to-`f32` lookup table (used only on encoder distance scoring).
const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Supported MXCode QBlock configurations.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MxCodeCfg {
    PreScale128 = 1,
    PreScale64 = 2,
    PreScale32 = 3,
    PostScale128 = 4,
    PostScale64 = 5,
}

impl MxCodeCfg {
    /// Parse a wire config code.
    pub const fn from_u8(v: u8) -> Result<Self, TensorError> {
        match v {
            1 => Ok(Self::PreScale128),
            2 => Ok(Self::PreScale64),
            3 => Ok(Self::PreScale32),
            4 => Ok(Self::PostScale128),
            5 => Ok(Self::PostScale64),
            _ => Err(TensorError::InvalidArgument),
        }
    }

    /// Number of rows in one QBlock (`32`, `64`, or `128`).
    #[inline]
    pub const fn qb_rows(self) -> usize {
        match self {
            Self::PreScale128 | Self::PostScale128 => 128,
            Self::PreScale64 | Self::PostScale64 => 64,
            Self::PreScale32 => 32,
        }
    }

    /// Whether this config uses a single shared UE8M0 scale (`PostScale`).
    #[inline]
    pub const fn is_postscale(self) -> bool {
        matches!(self, Self::PostScale128 | Self::PostScale64)
    }

    /// Exact byte stride of one 16-byte-aligned QBlock.
    #[inline]
    pub const fn qb_stride(self) -> usize {
        match self {
            Self::PreScale128 => 5_120,
            Self::PreScale64 => 2_816,
            Self::PreScale32 => 1_664,
            Self::PostScale128 => 4_624,
            Self::PostScale64 => 2_576,
        }
    }

    /// Expected raw `e2m1x2` data length (`qb_rows * 64`).
    #[inline]
    pub const fn data_bytes(self) -> usize {
        self.qb_rows() * MXCODE_ROW_DATA_BYTES
    }

    /// Expected raw UE8M0 scale length (`qb_rows * 4`).
    #[inline]
    pub const fn scale_bytes(self) -> usize {
        self.qb_rows() * MXCODE_ROW_SCALE_BYTES
    }

    /// Container header flag bits for this config.
    #[inline]
    pub const fn header_flags(self) -> u8 {
        if self.is_postscale() {
            FLAG_POSTSCALE
        } else {
            FLAG_PRESCALE
        }
    }
}

/// Optional `PreScale+` VQ-compressed scale section length (16-entry UE8M0 codebook + 4-bit indices).
#[inline]
pub const fn prescale_plus_bytes(cfg: MxCodeCfg) -> usize {
    16 + cfg.scale_bytes().div_ceil(2)
}

/// Container path. Return false when the tile needs the raw escape.
pub(crate) fn pack_exact(
    data: &[u8],
    scales: &[u8],
    cfg: MxCodeCfg,
    plus: bool,
    out: &mut [u8],
) -> Result<bool, TensorError> {
    if cfg.is_postscale() && scales.iter().any(|&s| s != scales[0]) {
        return Ok(false);
    }
    let mut seen = [0u64; 1024];
    let mut distinct = 0;
    for pair in data.as_chunks::<2>().0 {
        let v = u16::from_le_bytes([pair[0], pair[1]]) as usize;
        let bit = 1u64 << (v % 64);
        if seen[v / 64] & bit == 0 {
            seen[v / 64] |= bit;
            distinct += 1;
            if distinct > MXCODE_CODEBOOK_LEN {
                return Ok(false);
            }
        }
    }
    pack_mxcode_qblock(data, scales, cfg, out)?;
    if plus {
        let trailer = &mut out[cfg.qb_stride() - cfg.scale_bytes()..];
        trailer.fill(0);
        let (book, indices) = trailer.split_at_mut(16);
        let mut len = 0;
        for (i, &scale) in scales.iter().enumerate() {
            let code = match book[..len].iter().position(|&s| s == scale) {
                Some(k) => k,
                None if len == 16 => return Ok(false),
                None => {
                    book[len] = scale;
                    len += 1;
                    len - 1
                }
            };
            indices[i / 2] |= (code as u8) << ((i % 2) * 4);
        }
    }
    Ok(true)
}

/// Pack one `[qb_rows, 128]` OCP MXFP4 tile into a 16-byte-aligned MXCode QBlock.
///
/// This standalone quantizer is lossy above 256 distinct vectors or for varying
/// PostScale scales. Use `encode_tensor` for exact container round trips.
/// Uses deterministic farthest-first codebook seeding on unique 4-nibble `u16` vectors
/// (zero RNG drift). Returns exact byte count written (`cfg.qb_stride()`).
pub fn pack_mxcode_qblock(
    data: &[u8],
    scales: &[u8],
    cfg: MxCodeCfg,
    out: &mut [u8],
) -> Result<usize, TensorError> {
    let rows = cfg.qb_rows();
    let stride = cfg.qb_stride();
    if data.len() != cfg.data_bytes() || scales.len() != cfg.scale_bytes() {
        return Err(TensorError::LengthMismatch);
    }
    if out.len() < stride {
        return Err(TensorError::OutputTooSmall);
    }

    // First-seen order is significant for ties. A 16-bit direct index
    // also lets each distinct vector share its final centroid assignment.
    let mut index = alloc::vec![u16::MAX;1<<16];
    let mut unique = alloc::vec::Vec::with_capacity(rows * 32);
    let mut counts = [0u16; 128 * 32];
    for pair in data.as_chunks::<2>().0 {
        let v = u16::from_le_bytes([pair[0], pair[1]]);
        let id = &mut index[v as usize];
        if *id == u16::MAX {
            *id = unique.len() as u16;
            unique.push(v);
        }
        counts[*id as usize] += 1;
    }
    let n = unique.len();
    let mut codebook = [0u16; MXCODE_CODEBOOK_LEN];
    let mut labels = alloc::vec![0u8;n];
    if n <= codebook.len() {
        codebook[..n].copy_from_slice(&unique);
        for (i, label) in labels.iter_mut().enumerate() {
            *label = i as u8;
        }
    } else {
        seed_codebook(&unique, &counts[..n], &mut codebook, &mut labels);
        // Exact bit matches take precedence over equal distances (+0/-0).
        // Reverse traversal preserves the first slot on repeated centroids.
        for (slot, &word) in codebook.iter().enumerate().rev() {
            labels[index[word as usize] as usize] = slot as u8;
        }
    }
    for (dst, word) in out.as_chunks_mut::<2>().0.iter_mut().zip(codebook) {
        dst.copy_from_slice(&word.to_le_bytes());
    }
    let idx_base = MXCODE_CODEBOOK_BYTES;
    for (src, dst) in data
        .as_chunks::<64>()
        .0
        .iter()
        .zip(out[idx_base..].as_chunks_mut::<32>().0)
    {
        for (slot, &col) in MMA_T4_PERM.iter().enumerate() {
            let k = col as usize * 2;
            let v = u16::from_le_bytes([src[k], src[k + 1]]);
            dst[slot] = labels[index[v as usize] as usize];
        }
    }

    // Write scale trailer.
    let scale_base = idx_base + rows * 32;
    if cfg.is_postscale() {
        let mut sorted = [0u8; 128 * 4];
        let ns = scales.len();
        sorted[..ns].copy_from_slice(scales);
        sorted[..ns].sort_unstable();
        let shared = sorted[ns / 2];
        out[scale_base] = shared;
        for b in &mut out[scale_base + 1..scale_base + MXCODE_POSTSCALE_BYTES] {
            *b = 0;
        }
    } else {
        out[scale_base..scale_base + scales.len()].copy_from_slice(scales);
    }

    Ok(stride)
}

fn seed_codebook(unique: &[u16], counts: &[u16], codebook: &mut [u16; 256], labels: &mut [u8]) {
    let n = unique.len();
    let mut best = 0;
    for i in 1..n {
        if counts[i] > counts[best] {
            best = i;
        }
    }
    if crate::simd::seed_mx(unique, counts, codebook, labels, best, &E2M1_LUT) {
        return;
    }
    let planes: [alloc::vec::Vec<f32>; 4] =
        core::array::from_fn(|j| unique.iter().map(|&v| component(v, j)).collect());
    let refs = planes.each_ref().map(|p| p.as_slice());
    let mut nearest = alloc::vec![f32::MAX;n];
    let mut dist = alloc::vec![0.;n];
    let mut scores = alloc::vec![0u32; n];
    for (slot, word) in codebook.iter_mut().enumerate() {
        *word = unique[best];
        let center = core::array::from_fn(|j| planes[j][best]);
        crate::simd::distances(&refs, center, &mut dist);

        for i in 0..n {
            if dist[i] < nearest[i] {
                nearest[i] = dist[i];
                labels[i] = slot as u8;
            }
            // All scores are nonnegative and finite. Integer max over the
            // bit patterns vectorizes without changing the first tie.
            scores[i] = (nearest[i] * f32::from(counts[i])).to_bits();
        }
        let max = *scores.iter().max().unwrap();
        best = scores.iter().position(|&s| s == max).unwrap();
    }
}

/// Unpack one MXCode QBlock directly to native OCP MXFP4 (`e2m1x2` + UE8M0).
///
/// Zero floating-point operations or intermediate BF16/FP32 buffers are used.
pub fn unpack_mxcode_qblock(
    qblock: &[u8],
    cfg: MxCodeCfg,
    out_data: &mut [u8],
    out_scales: &mut [u8],
) -> Result<(), TensorError> {
    let rows = cfg.qb_rows();
    let stride = cfg.qb_stride();
    if qblock.len() < stride {
        return Err(TensorError::Truncated);
    }
    if out_data.len() != cfg.data_bytes() || out_scales.len() != cfg.scale_bytes() {
        return Err(TensorError::OutputTooSmall);
    }

    let idx_base = MXCODE_CODEBOOK_BYTES;
    let codebook: &[u8; MXCODE_CODEBOOK_BYTES] = qblock[..idx_base].try_into().unwrap();
    if !crate::simd::unpack_mx(codebook, &qblock[idx_base..idx_base + rows * 32], out_data) {
        for r in 0..rows {
            for (slot, &dst_col) in MMA_T4_PERM.iter().enumerate() {
                let ci = qblock[idx_base + r * 32 + slot] as usize;
                let word = &codebook[2 * ci..2 * ci + 2];
                let dst = r * MXCODE_ROW_DATA_BYTES + (dst_col as usize) * 2;
                out_data[dst] = word[0];
                out_data[dst + 1] = word[1];
            }
        }
    }
    let scale_base = idx_base + rows * 32;
    if cfg.is_postscale() {
        let shared = qblock[scale_base];
        out_scales.fill(shared);
    } else {
        out_scales.copy_from_slice(&qblock[scale_base..scale_base + out_scales.len()]);
    }
    Ok(())
}

/// Compress UE8M0 scales using a 16-entry sorted quantile codebook (`PreScale+`).
pub fn compress_scales_prescale_plus(scales: &[u8], out: &mut [u8]) -> Result<usize, TensorError> {
    let need = 16usize
        .checked_add(scales.len().div_ceil(2))
        .ok_or(TensorError::LimitExceeded)?;
    if out.len() < need {
        return Err(TensorError::OutputTooSmall);
    }
    if scales.is_empty() {
        out[..16].fill(0);
        return Ok(16);
    }
    let mut sorted = scales.to_vec();
    sorted.sort_unstable();
    let mut cb = [0u8; 16];
    for (i, slot) in cb.iter_mut().enumerate() {
        let pos = (i * (sorted.len() - 1)) / 15;
        *slot = sorted[pos];
    }
    out[..16].copy_from_slice(&cb);
    out[16..need].fill(0);
    for (i, &s) in scales.iter().enumerate() {
        let mut best_k = 0u8;
        let mut best_d = u16::MAX;
        for (k, &ck) in cb.iter().enumerate() {
            let d = (s as i16 - ck as i16).unsigned_abs();
            if d < best_d {
                best_d = d;
                best_k = k as u8;
            }
        }
        let byte_idx = 16 + (i >> 1);
        out[byte_idx] |= best_k << ((i & 1) * 4);
    }
    Ok(need)
}

/// Expand `PreScale+` compressed UE8M0 scales back to raw bytes.
pub fn decompress_scales_prescale_plus(
    src: &[u8],
    out_scales: &mut [u8],
) -> Result<(), TensorError> {
    let need = 16usize
        .checked_add(out_scales.len().div_ceil(2))
        .ok_or(TensorError::LimitExceeded)?;
    if src.len() < need {
        return Err(TensorError::Truncated);
    }
    let cb = &src[..16];
    for (i, dst) in out_scales.iter_mut().enumerate() {
        let idx = (src[16 + (i >> 1)] >> ((i & 1) * 4)) & 0x0F;
        *dst = cb[idx as usize];
    }
    Ok(())
}

/// Returns `FLAG_PRESCALE | FLAG_PRESCALE_PLUS` when `PreScale+` is active on a `PreScale` config.
#[inline]
pub const fn mxcode_flags(cfg: MxCodeCfg, prescale_plus: bool) -> u8 {
    if !cfg.is_postscale() && prescale_plus {
        FLAG_PRESCALE | FLAG_PRESCALE_PLUS
    } else {
        cfg.header_flags()
    }
}

#[inline]
fn component(v: u16, j: usize) -> f32 {
    E2M1_LUT[((v >> (4 * j)) & 15) as usize]
}
