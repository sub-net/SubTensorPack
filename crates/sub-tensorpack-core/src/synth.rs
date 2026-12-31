//! Deterministic synthetic tensor fixtures for tests, benchmarks, and CLI smoke runs.

use alloc::vec;
use alloc::vec::Vec;

/// Generate a realistic synthetic BF16 weight matrix with tightly concentrated exponents.
pub fn synth_bf16_weights(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; rows * cols * 2];
    let mut rng = seed;
    for i in 0..(rows * cols) {
        let r = next_u64(&mut rng);
        // Exponent concentrated around 120..126 (typical small normalized LLM weights).
        let exp: u16 = match (r >> 56) & 0x0F {
            0..=4 => 124,
            5..=8 => 123,
            9..=11 => 122,
            12..=13 => 125,
            14 => 121,
            _ => 120,
        };
        let sign: u16 = (((r >> 48) & 1) as u16) << 15;
        let mant: u16 = ((r >> 8) & 0x7F) as u16;
        let bits = sign | (exp << 7) | mant;
        out[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
    }
    out
}

/// Generate a synthetic skewed `FP8_E4M3` tensor.
pub fn synth_fp8_e4m3(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; rows * cols];
    let mut rng = seed;
    for slot in &mut out {
        let r = next_u64(&mut rng);
        let exp = match (r >> 56) & 0x07 {
            0..=3 => 6u8,
            4..=5 => 7u8,
            6 => 5u8,
            _ => 4u8,
        };
        let sign = ((r >> 48) & 1) as u8;
        let mant = (r & 0x07) as u8;
        *slot = (sign << 7) | (exp << 3) | mant;
    }
    out
}

/// Generate a synthetic OCP MXFP4 matrix (`[rows, cols/2]` nibbles + `[rows, cols/32]` UE8M0 scales).
pub fn synth_mxfp4_with_scales(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    assert!(cols.is_multiple_of(32));
    let data_len = rows * (cols / 2);
    let scale_len = rows * (cols / 32);
    let mut out = vec![0u8; data_len + scale_len];
    let mut rng = seed;
    for slot in &mut out[..data_len] {
        let r = next_u64(&mut rng);
        *slot = (r & 0xFF) as u8;
    }
    for slot in &mut out[data_len..] {
        let r = next_u64(&mut rng);
        *slot = 123u8 + ((r & 0x03) as u8);
    }
    out
}

/// Generate deterministic `f32` embedding vectors formatted as little-endian bytes.
pub fn synth_f32_embeddings(n_vecs: usize, dim: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; n_vecs * dim * 4];
    let mut rng = seed;
    for i in 0..(n_vecs * dim) {
        let r = next_u64(&mut rng);
        let u = ((r >> 11) as f64) / ((1u64 << 53) as f64);
        let v = (u * 2.0 - 1.0) as f32;
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
