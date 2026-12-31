//! Bit-exact exponent-mantissa plane splitting and re-interleaving (`EXP_MANT_SPLIT`).

use alloc::vec;
use alloc::vec::Vec;

use crate::error::TensorError;
use crate::format::TensorDtype;

/// Maximum number of planes emitted by [`split_planes`].
pub const MAX_PLANES: usize = 3;

/// Number of entropy planes produced for `dtype` under `EXP_MANT_SPLIT`.
#[inline]
pub const fn plane_count_for(dtype: TensorDtype, has_aux_scales: bool) -> usize {
    match dtype {
        TensorDtype::Bf16 => 2,
        TensorDtype::Fp16 => 3,
        TensorDtype::Fp8E4M3 => 2,
        TensorDtype::Fp8E5M2 => 2,
        TensorDtype::Mxfp4E2M1 => {
            if has_aux_scales {
                2
            } else {
                1
            }
        }
        TensorDtype::Int4 => 1,
        TensorDtype::Int8 => 1,
        TensorDtype::Fp32 => 2,
    }
}

/// Split raw bytes for one tile (or tensor) into independent bit-exact planes.
///
/// When `dtype == Mxfp4E2M1` and `has_aux_scales` is true, `raw` must hold packed nibble
/// bytes followed immediately by UE8M0 scale bytes (`data_len = raw.len() * 16 / 17`).
pub fn split_planes(raw: &[u8], dtype: TensorDtype, has_aux_scales: bool) -> Vec<Vec<u8>> {
    match dtype {
        TensorDtype::Bf16 => {
            let n = raw.len() / 2;
            let mut exp = vec![0; n];
            let mut sm = vec![0; n];
            split_bf16(&raw[..2 * n], &mut exp, &mut sm);
            vec![exp, sm]
        }
        TensorDtype::Fp16 => {
            let n = raw.len() / 2;
            let mut exp = vec![0; n];
            let mut mant_lo = vec![0; n];
            crate::simd::split_u16_bytes(&raw[..2 * n], &mut exp, &mut mant_lo);
            let mut top3 = vec![0; (n * 3).div_ceil(8)];
            for (i, hi) in exp.iter_mut().enumerate() {
                write_bits(&mut top3, 3 * i, ((*hi >> 5) & 4) | (*hi & 3), 3);
                *hi = (*hi >> 2) & 31;
            }
            vec![exp, mant_lo, top3]
        }
        TensorDtype::Fp8E4M3 => {
            let n = raw.len();
            let packed_len = n.div_ceil(2);
            let mut exp = vec![0u8; packed_len];
            let mut sm = vec![0u8; packed_len];
            let start = crate::simd::split_fp8(raw, &mut exp, &mut sm);
            for (i, &b) in raw.iter().enumerate().skip(start) {
                let e = (b >> 3) & 0x0F;
                let s = ((b & 0x80) >> 4) | (b & 0x07);
                let byte_idx = i >> 1;
                let shift = (i & 1) * 4;
                exp[byte_idx] |= e << shift;
                sm[byte_idx] |= s << shift;
            }
            vec![exp, sm]
        }
        TensorDtype::Fp8E5M2 => {
            let n = raw.len();
            let mut exp = vec![0u8; (n * 5).div_ceil(8)];
            let mut sm = vec![0u8; (n * 3).div_ceil(8)];
            let mut e_pos = 0usize;
            let mut s_pos = 0usize;
            for &b in raw {
                let e = (b >> 2) & 0x1F;
                let s = ((b & 0x80) >> 5) | (b & 0x03);
                write_bits(&mut exp, e_pos, e, 5);
                write_bits(&mut sm, s_pos, s, 3);
                e_pos += 5;
                s_pos += 3;
            }
            vec![exp, sm]
        }
        TensorDtype::Mxfp4E2M1 if has_aux_scales => {
            // 16 data bytes + 1 scale byte per 32-element block.
            let data_len = (raw.len() / 17) * 16;
            let scales = raw[data_len..].to_vec();
            let nibbles = raw[..data_len].to_vec();
            vec![scales, nibbles]
        }
        TensorDtype::Mxfp4E2M1 | TensorDtype::Int4 | TensorDtype::Int8 => {
            vec![raw.to_vec()]
        }
        TensorDtype::Fp32 => {
            let n = raw.len() / 4;
            let mut exp = vec![0; n];
            let mut sm = vec![0; 3 * n];
            let start = crate::simd::split_fp32(raw, &mut exp, &mut sm);
            for (i, &word) in raw.as_chunks::<4>().0.iter().enumerate().skip(start) {
                exp[i] = (u32::from_le_bytes(word) >> 23) as u8;
                sm[3 * i..3 * i + 3].copy_from_slice(&[
                    word[0],
                    word[1],
                    (word[2] & 127) | (word[3] & 128),
                ]);
            }
            vec![exp, sm]
        }
    }
}

/// Re-interleave bit-exact planes back into the original byte representation.
pub fn join_planes(
    planes: &[&[u8]],
    dtype: TensorDtype,
    has_aux_scales: bool,
    dst: &mut [u8],
) -> Result<(), TensorError> {
    let expected = plane_count_for(dtype, has_aux_scales);
    if planes.len() != expected {
        return Err(TensorError::CorruptStream);
    }
    match dtype {
        TensorDtype::Bf16 => {
            if !dst.len().is_multiple_of(2) {
                return Err(TensorError::LengthMismatch);
            }
            let n = dst.len() / 2;
            if planes[0].len() != n || planes[1].len() != n {
                return Err(TensorError::LengthMismatch);
            }
            crate::simd::join_u16_bytes(planes[0], planes[1], dst);
            for pair in dst.as_chunks_mut::<2>().0 {
                let (sm, exp) = (pair[0], pair[1]);
                pair[0] = (exp << 7) | (sm & 127);
                pair[1] = (sm & 128) | (exp >> 1);
            }
            Ok(())
        }
        TensorDtype::Fp16 => {
            if !dst.len().is_multiple_of(2) {
                return Err(TensorError::LengthMismatch);
            }
            let n = dst.len() / 2;
            if planes[0].len() != n
                || planes[1].len() != n
                || planes[2].len() != (n * 3).div_ceil(8)
            {
                return Err(TensorError::LengthMismatch);
            }
            crate::simd::join_u16_bytes(planes[0], planes[1], dst);
            for (i, pair) in dst.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let top = read_bits(planes[2], i * 3, 3);
                pair[1] = ((pair[1] & 31) << 2) | ((top & 4) << 5) | (top & 3);
            }
            Ok(())
        }
        TensorDtype::Fp8E4M3 => {
            let n = dst.len();
            let packed_len = n.div_ceil(2);
            if planes[0].len() != packed_len || planes[1].len() != packed_len {
                return Err(TensorError::LengthMismatch);
            }
            let start = crate::simd::join_fp8(planes[0], planes[1], dst);
            for (i, out) in dst.iter_mut().enumerate().skip(start) {
                let byte_idx = i >> 1;
                let shift = (i & 1) * 4;
                let e = (planes[0][byte_idx] >> shift) & 0x0F;
                let s = (planes[1][byte_idx] >> shift) & 0x0F;
                *out = ((s & 0x08) << 4) | (e << 3) | (s & 0x07);
            }
            Ok(())
        }
        TensorDtype::Fp8E5M2 => {
            let n = dst.len();
            if planes[0].len() != (n * 5).div_ceil(8) || planes[1].len() != (n * 3).div_ceil(8) {
                return Err(TensorError::LengthMismatch);
            }
            let mut e_pos = 0usize;
            let mut s_pos = 0usize;
            for out in dst.iter_mut() {
                let e = read_bits(planes[0], e_pos, 5);
                let s = read_bits(planes[1], s_pos, 3);
                e_pos += 5;
                s_pos += 3;
                *out = ((s & 0x04) << 5) | (e << 2) | (s & 0x03);
            }
            Ok(())
        }
        TensorDtype::Mxfp4E2M1 if has_aux_scales => {
            let data_len = planes[1].len();
            let scale_len = planes[0].len();
            if data_len + scale_len != dst.len() {
                return Err(TensorError::LengthMismatch);
            }
            dst[..data_len].copy_from_slice(planes[1]);
            dst[data_len..].copy_from_slice(planes[0]);
            Ok(())
        }
        TensorDtype::Mxfp4E2M1 | TensorDtype::Int4 | TensorDtype::Int8 => {
            if planes[0].len() != dst.len() {
                return Err(TensorError::LengthMismatch);
            }
            dst.copy_from_slice(planes[0]);
            Ok(())
        }
        TensorDtype::Fp32 => {
            if !dst.len().is_multiple_of(4) {
                return Err(TensorError::LengthMismatch);
            }
            let n = dst.len() / 4;
            if planes[0].len() != n || planes[1].len() != n * 3 {
                return Err(TensorError::LengthMismatch);
            }
            let start = crate::simd::join_fp32(planes[0], planes[1], dst);
            for i in start..n {
                let exp = planes[0][i] as u32;
                let m0 = planes[1][i * 3] as u32;
                let m1 = planes[1][i * 3 + 1] as u32;
                let sm2 = planes[1][i * 3 + 2] as u32;
                let sign = (sm2 >> 7) & 1;
                let m2 = sm2 & 0x7F;
                let u = (sign << 31) | (exp << 23) | (m2 << 16) | (m1 << 8) | m0;
                dst[i * 4..i * 4 + 4].copy_from_slice(&u.to_le_bytes());
            }
            Ok(())
        }
    }
}

/// Compute exact plane byte lengths for a raw tile of `raw_len` bytes.
pub fn plane_lengths(raw_len: usize, dtype: TensorDtype, has_aux_scales: bool) -> Vec<usize> {
    match dtype {
        TensorDtype::Bf16 => vec![raw_len / 2, raw_len / 2],
        TensorDtype::Fp16 => {
            let n = raw_len / 2;
            vec![n, n, (n * 3).div_ceil(8)]
        }
        TensorDtype::Fp8E4M3 => {
            let p = raw_len.div_ceil(2);
            vec![p, p]
        }
        TensorDtype::Fp8E5M2 => vec![(raw_len * 5).div_ceil(8), (raw_len * 3).div_ceil(8)],
        TensorDtype::Mxfp4E2M1 if has_aux_scales => {
            let data_len = (raw_len / 17) * 16;
            vec![raw_len - data_len, data_len]
        }
        TensorDtype::Mxfp4E2M1 | TensorDtype::Int4 | TensorDtype::Int8 => vec![raw_len],
        TensorDtype::Fp32 => {
            let n = raw_len / 4;
            vec![n, n * 3]
        }
    }
}

#[inline]
fn write_bits(buf: &mut [u8], bit_pos: usize, val: u8, nbits: usize) {
    let idx = bit_pos / 8;
    let shift = bit_pos % 8;
    buf[idx] |= val << shift;
    if shift + nbits > 8 {
        buf[idx + 1] |= val >> (8 - shift);
    }
}

#[inline]
fn read_bits(buf: &[u8], bit_pos: usize, nbits: usize) -> u8 {
    let idx = bit_pos / 8;
    let shift = bit_pos % 8;
    let mut val = buf[idx] >> shift;
    if shift + nbits > 8 {
        val |= buf[idx + 1] << (8 - shift);
    }
    val & ((1 << nbits) - 1)
}

pub(crate) fn split_bf16(raw: &[u8], exp: &mut [u8], sm: &mut [u8]) {
    crate::simd::split_u16_bytes(raw, exp, sm);
    for (hi, lo) in exp.iter_mut().zip(sm) {
        (*hi, *lo) = ((*hi << 1) | (*lo >> 7), (*hi & 128) | (*lo & 127));
    }
}
