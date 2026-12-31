//! Fast-TurboQuant multiplier-free online KV and embedding vector quantization.
//!
//! Replaces dense random rotation matrices with deterministic SplitMix Rademacher
//! sign flips and an in-place Fast Walsh-Hadamard Transform (FWHT) using only
//! additions and subtractions, followed by scalar unit-Gaussian Lloyd-Max quantization
//! (`1`, `2`, or `4` bits per coordinate).

use alloc::vec;
use alloc::vec::Vec;

use crate::error::TensorError;

/// Unit-Gaussian 1-bit Lloyd-Max centroids.
const LLOYD_1BIT: [f32; 2] = [-0.797_884_6, 0.797_884_6];

/// Unit-Gaussian 2-bit Lloyd-Max centroids and decision thresholds.
const LLOYD_2BIT: [f32; 4] = [-1.510_417_6, -0.452_78, 0.452_78, 1.510_417_6];
const THRESH_2BIT: [f32; 3] = [-0.981_598_8, 0.0, 0.981_598_8];

/// Unit-Gaussian 4-bit Lloyd-Max centroids (16 levels, symmetric around 0).
const LLOYD_4BIT: [f32; 16] = [
    -2.733, -2.069, -1.618, -1.256, -0.942_3, -0.656_8, -0.388_0, -0.128_4, 0.128_4, 0.388_0,
    0.656_8, 0.942_3, 1.256, 1.618, 2.069, 2.733,
];

/// Encoded byte size for a `dim`-element vector quantized at `bits` (`1`, `2`, or `4`).
///
/// Layout: `[0..4]` little-endian `f32` RMS scale `sigma`, followed by packed indices
/// for `D = dim.next_power_of_two()` padded coordinates.
#[inline]
pub fn fast_turboquant_encoded_len(dim: usize, bits: u8) -> Result<usize, TensorError> {
    if dim == 0 || !matches!(bits, 1 | 2 | 4) {
        return Err(TensorError::InvalidArgument);
    }
    let padded = dim
        .checked_next_power_of_two()
        .ok_or(TensorError::LimitExceeded)?;
    if padded > crate::MAX_TILE_PAYLOAD_BYTES as usize / 4 {
        return Err(TensorError::LimitExceeded);
    }
    let total_bits = padded
        .checked_mul(bits as usize)
        .ok_or(TensorError::LimitExceeded)?;
    4usize
        .checked_add(total_bits.div_ceil(8))
        .ok_or(TensorError::LimitExceeded)
}

/// Apply an in-place Fast Walsh-Hadamard Transform using additions and subtractions only.
///
/// `buf.len()` must be a power of two. Contains zero multiplications.
#[inline]
pub fn fwht_inplace(buf: &mut [f32]) {
    let n = buf.len();
    assert!(n.is_power_of_two());
    let mut h = 1;
    while h < n {
        for pair in buf.chunks_exact_mut(2 * h) {
            let (a, b) = pair.split_at_mut(h);
            crate::simd::butterfly(a, b);
        }
        h *= 2;
    }
}

/// Encode `vec_f32` using Fast-TurboQuant into `out_idx`.
pub fn fast_turboquant_encode(
    vec_f32: &[f32],
    bits: u8,
    seed: u64,
    out_idx: &mut [u8],
) -> Result<(), TensorError> {
    encode_with_work(vec_f32, bits, seed, out_idx, &mut Vec::new())
}

pub(crate) fn encode_with_work(
    vec_f32: &[f32],
    bits: u8,
    seed: u64,
    out_idx: &mut [u8],
    work: &mut Vec<f32>,
) -> Result<(), TensorError> {
    let dim = vec_f32.len();
    let need = fast_turboquant_encoded_len(dim, bits)?;
    if out_idx.len() < need {
        return Err(TensorError::OutputTooSmall);
    }
    let padded = dim.next_power_of_two();
    // Orthogonality preserves energy. Compute RMS before the transform in f64
    // and normalize first so even a coherent vector of f32::MAX cannot overflow.
    let mut energy = 0.0f64;
    for &v in vec_f32 {
        if !v.is_finite() {
            return Err(TensorError::InvalidArgument);
        }
        energy += f64::from(v) * f64::from(v);
    }
    let norm = libm::sqrt(energy);
    let sigma = (norm / libm::sqrt(padded as f64)) as f32;
    out_idx[0..4].copy_from_slice(&sigma.to_le_bytes());
    let idx_bytes = &mut out_idx[4..need];
    idx_bytes.fill(0);

    if sigma == 0.0 {
        return Ok(());
    }
    work.resize(padded, 0.0);
    work[dim..].fill(0.0);
    let mut rng = seed;
    let inv_norm = 1.0 / norm;
    for (dst, &x) in work.iter_mut().zip(vec_f32) {
        let v = (f64::from(x) * inv_norm) as f32;
        *dst = if splitmix64(&mut rng) & 1 != 0 { -v } else { v };
    }
    fwht_inplace(work);
    for (i, &val) in work.iter().enumerate() {
        let q = quantize_scalar(val, bits);
        pack_idx(idx_bytes, i, bits, q);
    }
    Ok(())
}

/// Decode a Fast-TurboQuant packed buffer back into `out_f32` of length `dim`.
pub fn fast_turboquant_decode(
    idx: &[u8],
    dim: usize,
    bits: u8,
    seed: u64,
    out_f32: &mut [f32],
) -> Result<(), TensorError> {
    decode_with_work(idx, dim, bits, seed, out_f32, &mut Vec::new())
}

pub(crate) fn decode_with_work(
    idx: &[u8],
    dim: usize,
    bits: u8,
    seed: u64,
    out_f32: &mut [f32],
    work: &mut Vec<f32>,
) -> Result<(), TensorError> {
    let need = fast_turboquant_encoded_len(dim, bits)?;
    if idx.len() < need {
        return Err(TensorError::Truncated);
    }
    if out_f32.len() < dim {
        return Err(TensorError::OutputTooSmall);
    }
    let sigma = f32::from_le_bytes([idx[0], idx[1], idx[2], idx[3]]);
    if !sigma.is_finite() || sigma < 0.0 {
        return Err(TensorError::CorruptStream);
    }
    let padded = dim.next_power_of_two();
    let idx_bytes = &idx[4..need];
    work.resize(padded, 0.0);
    for (i, slot) in work.iter_mut().enumerate() {
        let q = unpack_idx(idx_bytes, i, bits);
        *slot = dequantize_scalar(q, bits);
    }

    // Inverse FWHT uses the identical addition/subtraction butterfly.
    fwht_inplace(work);

    let inv_sqrt_d = 1.0f32 / libm::sqrtf(padded as f32);
    let mut rng = seed;
    for (i, out) in out_f32.iter_mut().take(dim).enumerate() {
        let s_neg = (splitmix64(&mut rng) & 1) != 0;
        // Quantization may overshoot the finite f32 range at the extremes.
        let val = (work[i] * inv_sqrt_d * sigma).clamp(f32::MIN, f32::MAX);
        *out = if s_neg { -val } else { val };
    }
    Ok(())
}

/// Convenience helper returning an owned Fast-TurboQuant encoded buffer.
pub fn fast_turboquant_encode_vec(
    vec_f32: &[f32],
    bits: u8,
    seed: u64,
) -> Result<Vec<u8>, TensorError> {
    let need = fast_turboquant_encoded_len(vec_f32.len(), bits)?;
    let mut out = vec![0u8; need];
    fast_turboquant_encode(vec_f32, bits, seed, &mut out)?;
    Ok(out)
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn quantize_scalar(z: f32, bits: u8) -> u8 {
    match bits {
        1 => {
            if z >= 0.0 {
                1
            } else {
                0
            }
        }
        2 => {
            if z < THRESH_2BIT[0] {
                0
            } else if z < THRESH_2BIT[1] {
                1
            } else if z < THRESH_2BIT[2] {
                2
            } else {
                3
            }
        }
        4 => {
            let mut best = 0u8;
            let mut best_d = f32::MAX;
            for (i, &c) in LLOYD_4BIT.iter().enumerate() {
                let d = (z - c) * (z - c);
                if d < best_d {
                    best_d = d;
                    best = i as u8;
                }
            }
            best
        }
        _ => 0,
    }
}

#[inline]
fn dequantize_scalar(q: u8, bits: u8) -> f32 {
    match bits {
        1 => LLOYD_1BIT[(q & 1) as usize],
        2 => LLOYD_2BIT[(q & 3) as usize],
        4 => LLOYD_4BIT[(q & 15) as usize],
        _ => 0.0,
    }
}

#[inline]
fn pack_idx(buf: &mut [u8], i: usize, bits: u8, q: u8) {
    match bits {
        1 => buf[i >> 3] |= (q & 1) << (i & 7),
        2 => buf[i >> 2] |= (q & 3) << ((i & 3) * 2),
        4 => buf[i >> 1] |= (q & 15) << ((i & 1) * 4),
        _ => {}
    }
}

#[inline]
fn unpack_idx(buf: &[u8], i: usize, bits: u8) -> u8 {
    match bits {
        1 => (buf[i >> 3] >> (i & 7)) & 1,
        2 => (buf[i >> 2] >> ((i & 3) * 2)) & 3,
        4 => (buf[i >> 1] >> ((i & 1) * 4)) & 15,
        _ => 0,
    }
}
