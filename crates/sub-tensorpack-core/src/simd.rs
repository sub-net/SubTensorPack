//! Optional SIMD acceleration hooks guaranteed bit-exact with scalar code.
//!
//! When the `simd` feature is disabled, the crate enforces `#![forbid(unsafe_code)]`.

/// Accumulate a 256-bin byte histogram into `counts`.
#[inline]
pub fn histogram_u8(data: &[u8], counts: &mut [u64; 256]) {
    #[cfg(feature = "simd")]
    {
        histogram_u8_simd(data, counts);
    }
    #[cfg(not(feature = "simd"))]
    {
        histogram_u8_scalar(data, counts);
    }
}

#[inline]
pub fn histogram_u8_scalar(data: &[u8], counts: &mut [u64; 256]) {
    let mut c0 = [0u64; 256];
    let mut c1 = [0u64; 256];
    let mut i = 0usize;
    while i + 2 <= data.len() {
        c0[data[i] as usize] += 1;
        c1[data[i + 1] as usize] += 1;
        i += 2;
    }
    if i < data.len() {
        c0[data[i] as usize] += 1;
    }
    for s in 0..256 {
        counts[s] += c0[s] + c1[s];
    }
}

#[cfg(feature = "simd")]
fn histogram_u8_simd(data: &[u8], counts: &mut [u64; 256]) {
    let mut c0 = [0u64; 256];
    let mut c1 = [0u64; 256];
    let mut c2 = [0u64; 256];
    let mut c3 = [0u64; 256];
    let mut chunks = data.chunks_exact(4);
    for ch in &mut chunks {
        c0[ch[0] as usize] += 1;
        c1[ch[1] as usize] += 1;
        c2[ch[2] as usize] += 1;
        c3[ch[3] as usize] += 1;
    }
    for &b in chunks.remainder() {
        c0[b as usize] += 1;
    }
    for s in 0..256 {
        counts[s] += c0[s] + c1[s] + c2[s] + c3[s];
    }
}

/// De-interleave 16-bit elements into high-byte and low-byte planes (bit-exact).
#[inline]
pub fn split_u16_bytes(src: &[u8], hi: &mut [u8], lo: &mut [u8]) {
    debug_assert_eq!(src.len(), hi.len() * 2);
    debug_assert_eq!(hi.len(), lo.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"))]
    {
        // Safety: guarded by cfg(target_feature = "avx2") and equal slice bounds.
        unsafe { split_u16_bytes_avx2(src, hi, lo) };
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2")))]
    {
        split_u16_bytes_scalar(src, hi, lo);
    }
}

#[inline]
pub fn split_u16_bytes_scalar(src: &[u8], hi: &mut [u8], lo: &mut [u8]) {
    for (i, pair) in src.chunks_exact(2).enumerate() {
        lo[i] = pair[0];
        hi[i] = pair[1];
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn split_u16_bytes_avx2(src: &[u8], hi: &mut [u8], lo: &mut [u8]) {
    use core::arch::x86_64::*;
    let n = hi.len();
    let mut i = 0usize;
    let shuffle = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5,
        7, 9, 11, 13, 15,
    );
    while i + 16 <= n {
        let v = _mm256_loadu_si256(src.as_ptr().add(i * 2) as *const __m256i);
        let p = _mm256_shuffle_epi8(v, shuffle);
        let lo0 = _mm256_castsi256_si128(p);
        let hi0 = _mm_unpackhi_epi64(lo0, lo0);
        let p_hi = _mm256_extracti128_si256::<1>(p);
        let lo1 = p_hi;
        let hi1 = _mm_unpackhi_epi64(p_hi, p_hi);
        let lo_out = _mm_unpacklo_epi64(lo0, lo1);
        let hi_out = _mm_unpacklo_epi64(hi0, hi1);
        _mm_storeu_si128(lo.as_mut_ptr().add(i) as *mut __m128i, lo_out);
        _mm_storeu_si128(hi.as_mut_ptr().add(i) as *mut __m128i, hi_out);
        i += 16;
    }
    if i < n {
        split_u16_bytes_scalar(&src[i * 2..], &mut hi[i..], &mut lo[i..]);
    }
}

/// Re-interleave high-byte and low-byte planes back into little-endian 16-bit elements.
#[inline]
pub fn join_u16_bytes(hi: &[u8], lo: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(hi.len(), lo.len());
    debug_assert_eq!(dst.len(), hi.len() * 2);
    for i in 0..hi.len() {
        dst[i * 2] = lo[i];
        dst[i * 2 + 1] = hi[i];
    }
}
