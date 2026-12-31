//! Runtime x86 dispatch with std. Bare-metal builds only use target features.
//! No vector code is compiled on soft-float x86 or without the simd feature.

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! available {
    ($feature:tt) => {{
        #[cfg(feature = "std")]
        {
            std::is_x86_feature_detected!($feature)
        }
        #[cfg(not(feature = "std"))]
        {
            cfg!(target_feature = $feature)
        }
    }};
}

#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
mod neon;
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod x86;

// Backends consume whole vectors and leave the tail to the same scalar code.
macro_rules! backend {
    ($name:ident $(::<$bf:literal>)? ($($arg:expr),*)) => {{
        #[cfg(all(feature="simd",target_arch="x86_64",target_feature="sse2"))]
        {x86::$name $(::<$bf>)? ($($arg),*)}
        #[cfg(all(feature="simd",target_arch="aarch64",target_feature="neon"))]
        {neon::$name $(::<$bf>)? ($($arg),*)}
        #[cfg(all(feature="simd",target_arch="wasm32",target_feature="simd128"))]
        {wasm::$name $(::<$bf>)? ($($arg),*)}
        #[cfg(not(all(feature="simd",any(
            all(target_arch="x86_64",target_feature="sse2"),
            all(target_arch="aarch64",target_feature="neon"),
            all(target_arch="wasm32",target_feature="simd128")
        ))))]
        {0usize}
    }};
}

pub fn histogram_u8_scalar(data: &[u8], counts: &mut [u64; 256]) {
    for &byte in data {
        counts[byte as usize] += 1;
    }
}

/// Stripe independent counters to break dependency chains on frequent symbols.
/// Use bounded batches so 32-bit local counters cannot overflow.
pub fn histogram_u8(data: &[u8], counts: &mut [u64; 256]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    let data = if data.len() >= 256
        && available!("avx512f")
        && available!("avx512bw")
        && available!("popcnt")
    {
        // SAFETY: features checked, input contains at least 256 bytes.
        // Shared input and exclusive counts do not overlap.
        let mut n = unsafe { x86::narrow_histogram(data, counts) };
        if n == 0 && data.len() >= 1024 {
            // SAFETY: same ISA checks, bounded batch for u32 counters.
            n = unsafe { x86::interleaved_histogram(&data[..data.len().min(1 << 28)], counts) };
        }
        &data[n..]
    } else {
        data
    };
    if data.len() < 256 {
        return histogram_u8_scalar(data, counts);
    }
    for batch in data.chunks(1 << 28) {
        let mut bins = [[0u32; 256]; 4];
        let (chunks, tail) = batch.as_chunks::<4>();
        for b in chunks {
            bins[0][b[0] as usize] += 1;
            bins[1][b[1] as usize] += 1;
            bins[2][b[2] as usize] += 1;
            bins[3][b[3] as usize] += 1;
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        let start = x86::reduce(&bins, counts);
        #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
        let start = 0;
        for (i, c) in counts.iter_mut().enumerate().skip(start) {
            *c += u64::from(bins[0][i] + bins[1][i] + bins[2][i] + bins[3][i]);
        }
        histogram_u8_scalar(tail, counts);
    }
}

pub fn split_u16_bytes(src: &[u8], hi: &mut [u8], lo: &mut [u8]) {
    assert_eq!(hi.len(), lo.len());
    assert_eq!(src.len(), hi.len() * 2);
    let i = backend!(split::<false>(src, hi, lo));
    split_u16_bytes_scalar(&src[2 * i..], &mut hi[i..], &mut lo[i..]);
}

pub fn split_u16_bytes_scalar(src: &[u8], hi: &mut [u8], lo: &mut [u8]) {
    for (i, pair) in src.as_chunks::<2>().0.iter().enumerate() {
        lo[i] = pair[0];
        hi[i] = pair[1];
    }
}

pub fn join_u16_bytes(hi: &[u8], lo: &[u8], dst: &mut [u8]) {
    assert_eq!(hi.len(), lo.len());
    assert_eq!(dst.len(), hi.len() * 2);
    let start = backend!(join::<false>(hi, lo, dst));
    for i in start..hi.len() {
        dst[i * 2] = lo[i];
        dst[i * 2 + 1] = hi[i];
    }
}

pub(crate) fn split_bf16(src: &[u8], exp: &mut [u8], sm: &mut [u8]) {
    assert_eq!(exp.len(), sm.len());
    assert_eq!(src.len(), 2 * exp.len());
    let start = backend!(split::<true>(src, exp, sm));
    for (i, &[lo, hi]) in src.as_chunks::<2>().0.iter().enumerate().skip(start) {
        exp[i] = (hi << 1) | (lo >> 7);
        sm[i] = (hi & 128) | (lo & 127);
    }
}

pub(crate) fn join_bf16(exp: &[u8], sm: &[u8], dst: &mut [u8]) {
    assert_eq!(exp.len(), sm.len());
    assert_eq!(dst.len(), 2 * exp.len());
    let start = backend!(join::<true>(exp, sm, dst));
    for (i, pair) in dst
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .enumerate()
        .skip(start)
    {
        *pair = [(exp[i] << 7) | (sm[i] & 127), (sm[i] & 128) | (exp[i] >> 1)];
    }
}

pub(crate) fn butterfly(a: &mut [f32], b: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    let start = if a.len() >= 4 {
        backend!(butterfly(a, b))
    } else {
        0
    };
    for i in start..a.len() {
        (a[i], b[i]) = (a[i] + b[i], a[i] - b[i]);
    }
}

/// Distances are sums of four exactly representable squared half-integers.
pub(crate) fn distances(coords: &[&[f32]; 4], center: [f32; 4], d: &mut [f32]) {
    assert!(coords.iter().all(|c| c.len() >= d.len()));
    let start = backend!(distances(coords, center, d));
    for (i, out) in d.iter_mut().enumerate().skip(start) {
        let mut sum = 0.;
        for j in 0..4 {
            let v = coords[j][i] - center[j];
            sum += v * v;
        }
        *out = sum;
    }
}

pub(crate) fn crc(crc: u32, data: &[u8]) -> u32 {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if available!("sse4.2") {
        // SAFETY: SSE4.2 detected, kernel uses only bounded, unaligned reads.
        return unsafe { x86::crc(crc, data) };
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        #[cfg(feature = "std")]
        let crc_supported = std::arch::is_aarch64_feature_detected!("crc");
        #[cfg(not(feature = "std"))]
        let crc_supported = cfg!(target_feature = "crc");
        if crc_supported {
            // SAFETY: CRC instructions enabled, input read via safe slices.
            return unsafe { neon::crc(crc, data) };
        }
    }
    crate::crc32c::crc32c_update_scalar(crc, data)
}

pub(crate) fn rans4(
    states: &mut [u32; 4],
    slots: &[u32; 4096],
    lanes: &[&[u8]; 4],
    cursors: &mut [usize; 4],
    dst: &mut [u8],
) -> Result<usize, crate::TensorError> {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if available!("sse4.1") {
        // SAFETY: SSE4.1 detected. Fixed-size state, table and cursor arrays
        // are disjoint from the destination. Lane accesses are bounds checked.
        return unsafe { x86::rans4(states, slots, lanes, cursors, dst) };
    }
    let _ = (states, slots, lanes, cursors, dst);
    Ok(0)
}

pub(crate) fn split_fp8(src: &[u8], exp: &mut [u8], sm: &mut [u8]) -> usize {
    assert_eq!(exp.len(), src.len().div_ceil(2));
    assert_eq!(sm.len(), exp.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if available!("avx512f")
        && available!("avx512bw")
        && available!("avx512vl")
        && available!("gfni")
    {
        // SAFETY: GFNI and AVX-512 checked. Separate planes each cover half
        // the input. The kernel handles complete groups with unaligned I/O.
        return unsafe { x86::split_fp8(src, exp, sm) };
    }
    0
}

pub(crate) fn join_fp8(exp: &[u8], sm: &[u8], dst: &mut [u8]) -> usize {
    assert_eq!(exp.len(), dst.len().div_ceil(2));
    assert_eq!(sm.len(), exp.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if available!("avx512f")
        && available!("avx512bw")
        && available!("avx512vl")
        && available!("gfni")
    {
        // SAFETY: ISA checked. Validated input lengths and exclusive output
        // guarantee enough space for each unaligned group.
        return unsafe { x86::join_fp8(exp, sm, dst) };
    }
    0
}

pub(crate) fn unpack_mx(book: &[u8; 512], indices: &[u8], dst: &mut [u8]) -> bool {
    assert_eq!(dst.len(), indices.len() * 2);
    assert!(indices.len().is_multiple_of(32));
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if available!("avx512f") && available!("avx512bw") {
        // SAFETY: AVX-512BW detected. The table covers every byte index,
        // disjoint output has 64 bytes per complete 32-index input row.
        unsafe { x86::unpack_mx(book, indices, dst) };
        return true;
    }
    let _ = book;
    false
}

pub(crate) fn split_fp32(src: &[u8], exp: &mut [u8], sm: &mut [u8]) -> usize {
    assert_eq!(exp.len(), src.len() / 4);
    assert_eq!(sm.len(), exp.len() * 3);
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if available!("avx512f") && available!("avx512bw") && available!("avx512vbmi2") {
        // SAFETY: AVX-512 features checked, separate outputs hold one and
        // three bytes respectively per input word. All accesses unaligned.
        return unsafe { x86::split_fp32(src, exp, sm) };
    }
    0
}

pub(crate) fn join_fp32(exp: &[u8], sm: &[u8], dst: &mut [u8]) -> usize {
    assert_eq!(exp.len(), dst.len() / 4);
    assert_eq!(sm.len(), exp.len() * 3);
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if available!("avx512f") && available!("avx512bw") && available!("avx512vbmi2") {
        // SAFETY: feature checks and plane lengths cover all unaligned
        // accesses to the two inputs and exclusive destination.
        return unsafe { x86::join_fp32(exp, sm, dst) };
    }
    0
}

pub(crate) fn seed_mx(
    unique: &[u16],
    counts: &[u16],
    book: &mut [u16; 256],
    labels: &mut [u8],
    best: usize,
    lut: &[f32; 16],
) -> bool {
    assert_eq!(unique.len(), counts.len());
    assert_eq!(unique.len(), labels.len());
    assert!(best < unique.len() && unique.len() <= 4096);
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if available!("avx512f") && available!("avx512bw") && available!("avx512vl") {
        // SAFETY: ISA checked. The kernel pads each input to whole vectors.
        unsafe { x86::seed_mx(unique, counts, book, labels, best, lut) };
        return true;
    }
    let _ = (book, lut);
    false
}

pub(crate) fn fwht_prefix(buf: &mut [f32]) -> usize {
    assert!(buf.len().is_power_of_two());
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if buf.len() >= 128 && available!("avx512f") {
        // SAFETY: ISA checked and each chunk contains eight disjoint vectors.
        unsafe { x86::fwht128(buf) };
        return 128;
    }
    1
}

pub(crate) fn quantize_four(src: &[f32], lut: &[f32; 16], dst: &mut [u8]) -> usize {
    assert_eq!(src.len(), dst.len() * 2);
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if src.len() >= 16 && available!("avx512f") && available!("avx512bw") {
        // SAFETY: checked ISA and two coordinates per output byte.
        return unsafe { x86::quantize_four(src, lut, dst) };
    }
    let _ = lut;
    0
}
