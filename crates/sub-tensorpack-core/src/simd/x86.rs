use core::arch::x86_64::*;

pub(super) fn split<const BF16: bool>(src: &[u8], hi: &mut [u8], lo: &mut [u8]) -> usize {
    // SAFETY: parent verifies 2:1:1 lengths, mutable planes are disjoint.
    // ISA checks cover each kernel, SSE2 is a module prerequisite.
    unsafe {
        if available!("avx512bw") && available!("avx512f") && src.len() >= 64 {
            split512::<BF16>(src, hi, lo)
        } else if available!("avx2") && src.len() >= 32 {
            split256::<BF16>(src, hi, lo)
        } else {
            split128::<BF16>(src, hi, lo)
        }
    }
}

pub(super) fn join<const BF16: bool>(hi: &[u8], lo: &[u8], dst: &mut [u8]) -> usize {
    // SAFETY: feature checks and caller's length assertions cover all kernels.
    // Exclusive dst cannot overlap either input.
    unsafe {
        if available!("avx512bw") && available!("avx512f") && hi.len() >= 32 {
            join512::<BF16>(hi, lo, dst)
        } else if available!("avx2") && hi.len() >= 16 {
            join256::<BF16>(hi, lo, dst)
        } else {
            join128::<BF16>(hi, lo, dst)
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn split512<const BF16: bool>(src: &[u8], hi: &mut [u8], lo: &mut [u8]) -> usize {
    let n = hi.len() / 32 * 32;
    for i in (0..n).step_by(32) {
        // SAFETY: AVX-512BW checked above. Each 64-byte unaligned input maps
        // to two disjoint 32-byte planes within the asserted lengths.
        unsafe {
            let v = _mm512_loadu_si512(src.as_ptr().add(2 * i).cast());
            let (l, h) = if BF16 {
                (
                    _mm512_or_si512(
                        _mm512_and_si512(v, _mm512_set1_epi16(127)),
                        _mm512_and_si512(_mm512_srli_epi16::<8>(v), _mm512_set1_epi16(128)),
                    ),
                    _mm512_srli_epi16::<7>(v),
                )
            } else {
                (v, _mm512_srli_epi16::<8>(v))
            };
            _mm256_storeu_si256(lo.as_mut_ptr().add(i).cast(), _mm512_cvtepi16_epi8(l));
            _mm256_storeu_si256(hi.as_mut_ptr().add(i).cast(), _mm512_cvtepi16_epi8(h));
        }
    }
    n
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn join512<const BF16: bool>(hi: &[u8], lo: &[u8], dst: &mut [u8]) -> usize {
    let n = hi.len() / 32 * 32;
    for i in (0..n).step_by(32) {
        // SAFETY: AVX-512BW checked, full 32-byte inputs and exclusive
        // 64-byte destination per iteration, all accesses unaligned.
        unsafe {
            let l = _mm512_cvtepu8_epi16(_mm256_loadu_si256(lo.as_ptr().add(i).cast()));
            let h = _mm512_cvtepu8_epi16(_mm256_loadu_si256(hi.as_ptr().add(i).cast()));
            let word = if BF16 {
                _mm512_or_si512(
                    _mm512_slli_epi16::<7>(h),
                    _mm512_or_si512(
                        _mm512_and_si512(l, _mm512_set1_epi16(127)),
                        _mm512_slli_epi16::<8>(_mm512_and_si512(l, _mm512_set1_epi16(128))),
                    ),
                )
            } else {
                _mm512_or_si512(l, _mm512_slli_epi16::<8>(h))
            };
            _mm512_storeu_si512(dst.as_mut_ptr().add(2 * i).cast(), word);
        }
    }
    n
}

#[target_feature(enable = "avx2")]
unsafe fn split256<const BF16: bool>(src: &[u8], hi: &mut [u8], lo: &mut [u8]) -> usize {
    let n = hi.len() / 16 * 16;
    let mask = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    ));
    for i in (0..n).step_by(16) {
        // SAFETY: AVX2 checked, unaligned 32-byte input and two exclusive
        // 16-byte outputs are in bounds for every complete group.
        unsafe {
            let v = _mm256_loadu_si256(src.as_ptr().add(2 * i).cast());
            let p = _mm256_permute4x64_epi64::<0xd8>(_mm256_shuffle_epi8(v, mask));
            let (l, h) =
                split_bytes::<BF16>(_mm256_castsi256_si128(p), _mm256_extracti128_si256::<1>(p));
            _mm_storeu_si128(lo.as_mut_ptr().add(i).cast(), l);
            _mm_storeu_si128(hi.as_mut_ptr().add(i).cast(), h);
        }
    }
    n
}

#[target_feature(enable = "avx2")]
unsafe fn join256<const BF16: bool>(hi: &[u8], lo: &[u8], dst: &mut [u8]) -> usize {
    let n = hi.len() / 16 * 16;
    for i in (0..n).step_by(16) {
        // SAFETY: AVX2 checked, unaligned 16-byte inputs and exclusive
        // 32-byte destination are in bounds for each complete group.
        unsafe {
            let l = _mm256_cvtepu8_epi16(_mm_loadu_si128(lo.as_ptr().add(i).cast()));
            let h = _mm256_cvtepu8_epi16(_mm_loadu_si128(hi.as_ptr().add(i).cast()));
            let word = if BF16 {
                _mm256_or_si256(
                    _mm256_slli_epi16::<7>(h),
                    _mm256_or_si256(
                        _mm256_and_si256(l, _mm256_set1_epi16(127)),
                        _mm256_slli_epi16::<8>(_mm256_and_si256(l, _mm256_set1_epi16(128))),
                    ),
                )
            } else {
                _mm256_or_si256(l, _mm256_slli_epi16::<8>(h))
            };
            _mm256_storeu_si256(dst.as_mut_ptr().add(2 * i).cast(), word);
        }
    }
    n
}

#[target_feature(enable = "sse2")]
fn split_bytes<const BF16: bool>(l: __m128i, h: __m128i) -> (__m128i, __m128i) {
    if !BF16 {
        return (l, h);
    }
    let sign = _mm_set1_epi8(-128);
    (
        _mm_or_si128(_mm_and_si128(h, sign), _mm_andnot_si128(sign, l)),
        _mm_or_si128(
            _mm_add_epi8(h, h),
            _mm_and_si128(_mm_srli_epi16::<7>(l), _mm_set1_epi8(1)),
        ),
    )
}

#[target_feature(enable = "sse2")]
unsafe fn split128<const BF16: bool>(src: &[u8], hi: &mut [u8], lo: &mut [u8]) -> usize {
    let n = hi.len() / 16 * 16;
    let mask = _mm_set1_epi16(255);
    for i in (0..n).step_by(16) {
        // SAFETY: SSE2 is required by cfg. Two unaligned 16-byte loads and
        // separate 16-byte stores are bounded by the validated 2:1:1 ratio.
        unsafe {
            let p = src.as_ptr().add(2 * i);
            let a = _mm_loadu_si128(p.cast());
            let b = _mm_loadu_si128(p.add(16).cast());
            let (l, h) = split_bytes::<BF16>(
                _mm_packus_epi16(_mm_and_si128(a, mask), _mm_and_si128(b, mask)),
                _mm_packus_epi16(_mm_srli_epi16::<8>(a), _mm_srli_epi16::<8>(b)),
            );
            _mm_storeu_si128(lo.as_mut_ptr().add(i).cast(), l);
            _mm_storeu_si128(hi.as_mut_ptr().add(i).cast(), h);
        }
    }
    n
}

#[target_feature(enable = "sse2")]
unsafe fn join128<const BF16: bool>(hi: &[u8], lo: &[u8], dst: &mut [u8]) -> usize {
    let n = hi.len() / 16 * 16;
    for i in (0..n).step_by(16) {
        // SAFETY: SSE2 by cfg, unaligned full 16-byte inputs, 32 bytes of
        // exclusive destination per iteration by caller's length assertion.
        unsafe {
            let l = _mm_loadu_si128(lo.as_ptr().add(i).cast());
            let h = _mm_loadu_si128(hi.as_ptr().add(i).cast());
            let (l, h) = if BF16 {
                let sign = _mm_set1_epi8(-128);
                (
                    _mm_or_si128(
                        _mm_andnot_si128(sign, l),
                        _mm_and_si128(sign, _mm_slli_epi16::<7>(h)),
                    ),
                    _mm_or_si128(
                        _mm_and_si128(sign, l),
                        _mm_andnot_si128(sign, _mm_srli_epi16::<1>(h)),
                    ),
                )
            } else {
                (l, h)
            };
            let p = dst.as_mut_ptr().add(2 * i);
            _mm_storeu_si128(p.cast(), _mm_unpacklo_epi8(l, h));
            _mm_storeu_si128(p.add(16).cast(), _mm_unpackhi_epi8(l, h));
        }
    }
    n
}

macro_rules! float_kernels {
    ($fw:ident,$dist:ident,$isa:literal,$width:literal,$load:ident,$store:ident,$add:ident,$sub:ident,$mul:ident,$splat:ident) => {
        #[target_feature(enable=$isa)]
        unsafe fn $fw(a: &mut [f32], b: &mut [f32]) -> usize {
            let n = a.len() / $width * $width;
            for i in (0..n).step_by($width) {
                // SAFETY: dispatcher checks this ISA, equal exclusive slices
                // contain a full vector each, loadu/storeu permit any alignment.
                unsafe {
                    let x = $load(a.as_ptr().add(i));
                    let y = $load(b.as_ptr().add(i));
                    $store(a.as_mut_ptr().add(i), $add(x, y));
                    $store(b.as_mut_ptr().add(i), $sub(x, y));
                }
            }
            n
        }
        #[target_feature(enable=$isa)]
        unsafe fn $dist(coords: &[&[f32]; 4], center: [f32; 4], d: &mut [f32]) -> usize {
            let n = d.len() / $width * $width;
            for i in (0..n).step_by($width) {
                let mut sum = $splat(0.0);
                // SAFETY: ISA checked at dispatch. Each input covers d.len(),
                // output is disjoint and only full unaligned vectors are used.
                unsafe {
                    for j in 0..4 {
                        let x = $sub($load(coords[j].as_ptr().add(i)), $splat(center[j]));
                        sum = $add(sum, $mul(x, x));
                    }
                    $store(d.as_mut_ptr().add(i), sum);
                }
            }
            n
        }
    };
}

float_kernels!(
    fw512,
    dist512,
    "avx512f",
    16,
    _mm512_loadu_ps,
    _mm512_storeu_ps,
    _mm512_add_ps,
    _mm512_sub_ps,
    _mm512_mul_ps,
    _mm512_set1_ps
);
float_kernels!(
    fw256,
    dist256,
    "avx2",
    8,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_add_ps,
    _mm256_sub_ps,
    _mm256_mul_ps,
    _mm256_set1_ps
);
float_kernels!(
    fw128,
    dist128,
    "sse2",
    4,
    _mm_loadu_ps,
    _mm_storeu_ps,
    _mm_add_ps,
    _mm_sub_ps,
    _mm_mul_ps,
    _mm_set1_ps
);

pub(super) fn butterfly(a: &mut [f32], b: &mut [f32]) -> usize {
    // SAFETY: ISA checks (SSE2 by cfg), disjoint equal halves checked by parent.
    unsafe {
        if a.len() >= 16 && available!("avx512f") {
            fw512(a, b)
        } else if a.len() >= 8 && available!("avx2") {
            fw256(a, b)
        } else {
            fw128(a, b)
        }
    }
}

pub(super) fn distances(coords: &[&[f32]; 4], center: [f32; 4], d: &mut [f32]) -> usize {
    // SAFETY: feature checks below, parent verifies each plane covers the
    // exclusive destination length. All kernels handle unaligned slices.
    unsafe {
        if available!("avx512f") {
            dist512(coords, center, d)
        } else if available!("avx2") {
            dist256(coords, center, d)
        } else {
            dist128(coords, center, d)
        }
    }
}

pub(super) fn reduce(bins: &[[u32; 256]; 4], counts: &mut [u64; 256]) -> usize {
    // SAFETY: runtime/compile-time feature tests cover each reduction.
    // The exclusive output and four fixed-size inputs cannot alias.
    unsafe {
        if available!("avx512f") {
            reduce512(bins, counts);
        } else if available!("avx2") {
            reduce256(bins, counts);
        } else {
            return 0;
        }
    }
    256
}

#[target_feature(enable = "avx512f")]
unsafe fn reduce512(bins: &[[u32; 256]; 4], counts: &mut [u64; 256]) {
    for i in (0..256).step_by(16) {
        // SAFETY: AVX-512F checked, 16 full bins and two groups of 8 exclusive
        // counters remain, all memory operations accept unaligned addresses.
        unsafe {
            let mut v = _mm512_setzero_si512();
            for row in bins {
                v = _mm512_add_epi32(v, _mm512_loadu_si512(row.as_ptr().add(i).cast()));
            }
            for (off, half) in [
                (0, _mm512_castsi512_si256(v)),
                (8, _mm512_extracti64x4_epi64::<1>(v)),
            ] {
                let p = counts.as_mut_ptr().add(i + off).cast();
                _mm512_storeu_si512(
                    p,
                    _mm512_add_epi64(_mm512_loadu_si512(p), _mm512_cvtepu32_epi64(half)),
                );
            }
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn reduce256(bins: &[[u32; 256]; 4], counts: &mut [u64; 256]) {
    for i in (0..256).step_by(8) {
        // SAFETY: AVX2 checked, unaligned full 8-bin loads and two groups of
        // 4 exclusive counters per step cover precisely the 256 elements.
        unsafe {
            let mut v = _mm256_setzero_si256();
            for row in bins {
                v = _mm256_add_epi32(v, _mm256_loadu_si256(row.as_ptr().add(i).cast()));
            }
            for (off, half) in [
                (0, _mm256_castsi256_si128(v)),
                (4, _mm256_extracti128_si256::<1>(v)),
            ] {
                let p = counts.as_mut_ptr().add(i + off).cast();
                _mm256_storeu_si256(
                    p,
                    _mm256_add_epi64(_mm256_loadu_si256(p), _mm256_cvtepu32_epi64(half)),
                );
            }
        }
    }
}

// Compute x^(8*n-32) modulo the normal Castagnoli polynomial. CRC32Q on
// the reversed product supplies the remaining factor x^32 and reduction.
const fn shift_factor(n: usize) -> u32 {
    power(n * 8 - 32)
}

const fn power(bits: usize) -> u32 {
    let mut x = 1u32;
    let mut i = 0;
    while i < bits {
        x = (x << 1) ^ if x >> 31 != 0 { 0x1edc6f41 } else { 0 };
        i += 1;
    }
    x
}

// A reflected 64x64 carryless product reversed over 128 bits has one
// extra factor of x. The low input word precedes the high one by 64 bits.
const fn fold_keys(bytes: usize) -> [i64; 2] {
    [
        (power(bytes * 8 + 63) as u64).reverse_bits() as i64,
        (power(bytes * 8 - 1) as u64).reverse_bits() as i64,
    ]
}

#[target_feature(enable = "avx512f,vpclmulqdq,pclmulqdq,sse4.2")]
unsafe fn wide_crc(seed: u32, data: &[[u8; 256]]) -> u32 {
    macro_rules! fold {
        ($x:expr,$y:expr,$bytes:literal) => {{
            const KEYS: [i64; 2] = fold_keys($bytes);
            let k = _mm512_set_epi64(
                KEYS[1], KEYS[0], KEYS[1], KEYS[0], KEYS[1], KEYS[0], KEYS[1], KEYS[0],
            );
            _mm512_ternarylogic_epi64::<0x96>(
                _mm512_clmulepi64_epi128::<0>($x, k),
                _mm512_clmulepi64_epi128::<0x11>($x, k),
                $y,
            )
        }};
    }
    let (first, rest) = data.split_first().unwrap();
    let load = |block: &[u8; 256]| -> [__m512i; 4] {
        core::array::from_fn(|i| {
            // SAFETY: four unaligned 64-byte reads cover exactly one block.
            unsafe { _mm512_loadu_si512(block.as_ptr().add(i * 64).cast()) }
        })
    };
    let mut v = load(first);
    v[0] = _mm512_xor_si512(v[0], _mm512_zextsi128_si512(_mm_cvtsi32_si128(seed as i32)));
    for block in rest {
        let next = load(block);
        for i in 0..4 {
            v[i] = fold!(v[i], next[i], 256);
        }
    }
    let a = fold!(v[0], v[2], 128);
    let b = fold!(v[1], v[3], 128);
    let words = fold!(a, b, 64);
    macro_rules! merge {
        ($x:expr,$y:expr,$bytes:literal) => {{
            const KEYS: [i64; 2] = fold_keys($bytes);
            let k = _mm_set_epi64x(KEYS[1], KEYS[0]);
            _mm_xor_si128(
                $y,
                _mm_xor_si128(
                    _mm_clmulepi64_si128::<0>($x, k),
                    _mm_clmulepi64_si128::<0x11>($x, k),
                ),
            )
        }};
    }
    let lo = merge!(
        _mm512_castsi512_si128(words),
        _mm512_extracti32x4_epi32::<2>(words),
        32
    );
    let hi = merge!(
        _mm512_extracti32x4_epi32::<1>(words),
        _mm512_extracti32x4_epi32::<3>(words),
        32
    );
    let last = merge!(lo, hi, 16);
    let crc = _mm_crc32_u64(0, _mm_cvtsi128_si64(last) as u64);
    _mm_crc32_u64(crc, _mm_cvtsi128_si64(_mm_srli_si128::<8>(last)) as u64) as u32
}

#[target_feature(enable = "sse4.2,pclmulqdq")]
unsafe fn parallel_crc(mut a: u32, data: &[u8]) -> u32 {
    const N: usize = 256;
    const K1: u32 = shift_factor(N);
    const K2: u32 = shift_factor(2 * N);
    for chunk in data.as_chunks::<{ 3 * N }>().0 {
        let (mut b, mut c) = (0u32, 0u32);
        for i in (0..N).step_by(8) {
            let word = |off: usize| u64::from_le_bytes(chunk[off..off + 8].try_into().unwrap());
            a = _mm_crc32_u64(a.into(), word(i)) as u32;
            b = _mm_crc32_u64(b.into(), word(i + N)) as u32;
            c = _mm_crc32_u64(c.into(), word(i + 2 * N)) as u32;
        }
        let ab = _mm_set_epi64x(b.reverse_bits().into(), a.reverse_bits().into());
        let keys = _mm_set_epi64x(K1.into(), K2.into());
        let product = _mm_xor_si128(
            _mm_clmulepi64_si128::<0>(ab, keys),
            _mm_clmulepi64_si128::<0x11>(ab, keys),
        );
        a = c ^ _mm_crc32_u64(0, (_mm_cvtsi128_si64(product) as u64).reverse_bits()) as u32;
    }
    a
}

#[target_feature(enable = "sse4.2")]
pub(super) unsafe fn crc(crc: u32, mut data: &[u8]) -> u32 {
    let mut v = !crc;
    if data.len() >= 1024
        && available!("avx512f")
        && available!("vpclmulqdq")
        && available!("pclmulqdq")
    {
        let (blocks, tail) = data.as_chunks::<256>();
        // SAFETY: all four ISAs checked, at least four whole blocks.
        v = unsafe { wide_crc(v, blocks) };
        data = tail;
    } else if data.len() >= 768 && available!("pclmulqdq") {
        // SAFETY: caller detected SSE4.2 and we checked PCLMULQDQ. Only
        // complete chunks of the shared input are read via safe byte slices.
        v = unsafe { parallel_crc(v, data) };
        data = data.as_chunks::<768>().1;
    }
    let (chunks, tail) = data.as_chunks::<8>();
    for b in chunks {
        v = _mm_crc32_u64(v.into(), u64::from_le_bytes(*b)) as u32;
    }
    for &b in tail {
        v = _mm_crc32_u8(v, b);
    }
    !v
}

#[target_feature(enable = "sse4.1")]
pub(super) unsafe fn rans4(
    states: &mut [u32; 4],
    slots: &[u32; 4096],
    lanes: &[&[u8]; 4],
    cursors: &mut [usize; 4],
    dst: &mut [u8],
) -> Result<usize, crate::TensorError> {
    let mask = _mm_set1_epi32(4095);
    for out in dst.as_chunks_mut::<4>().0 {
        let entries = states.map(|x| slots[(x & 4095) as usize]);
        // SAFETY: SSE4.1 checked by caller. Both arrays are exactly 16
        // bytes, state is exclusive and all memory operations are unaligned.
        let small = unsafe {
            let values = _mm_loadu_si128(entries.as_ptr().cast());
            let x = _mm_loadu_si128(states.as_ptr().cast());
            let high = _mm_srli_epi32::<12>(x);
            let residual = _mm_and_si128(_mm_srli_epi32::<8>(values), mask);
            let f = _mm_srli_epi32::<20>(values);
            let next = _mm_add_epi32(_mm_add_epi32(_mm_mullo_epi32(f, high), high), residual);
            _mm_storeu_si128(states.as_mut_ptr().cast(), next);
            _mm_movemask_ps(_mm_castsi128_ps(_mm_cmplt_epi32(
                next,
                _mm_set1_epi32(crate::RANS_L as i32),
            )))
        };
        out.copy_from_slice(&entries.map(|v| v as u8));
        if small != 0 {
            for l in 0..4 {
                while states[l] < crate::RANS_L {
                    let b = lanes[l]
                        .get(cursors[l])
                        .ok_or(crate::TensorError::CorruptStream)?;
                    states[l] = (states[l] << 8) | u32::from(*b);
                    cursors[l] += 1;
                }
            }
        }
    }
    Ok(dst.len() / 4 * 4)
}

// GFNI maps E4M3 bits to [sign,mantissa,exponent] before packing pairs.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
pub(super) unsafe fn split_fp8(src: &[u8], exp: &mut [u8], sm: &mut [u8]) -> usize {
    let n = src.len() / 32 * 32;
    let low = _mm256_set1_epi16(15);
    let high = _mm256_set1_epi16(240);
    for i in (0..n).step_by(32) {
        // SAFETY: ISA checked by parent. Full unaligned 32-byte input,
        // disjoint half-sized 16-byte outputs bounded by the wrapper.
        unsafe {
            let raw = _mm256_loadu_si256(src.as_ptr().add(i).cast());
            let v = _mm256_gf2p8affine_epi64_epi8::<0>(raw, _mm256_set1_epi64x(0x0810204001020480));
            let mid = _mm256_srli_epi16::<4>(v);
            let e = _mm256_or_si256(_mm256_and_si256(v, low), _mm256_and_si256(mid, high));
            let s = _mm256_or_si256(
                _mm256_and_si256(mid, low),
                _mm256_and_si256(_mm256_srli_epi16::<8>(v), high),
            );
            _mm_storeu_si128(exp.as_mut_ptr().add(i / 2).cast(), _mm256_cvtepi16_epi8(e));
            _mm_storeu_si128(sm.as_mut_ptr().add(i / 2).cast(), _mm256_cvtepi16_epi8(s));
        }
    }
    n
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
pub(super) unsafe fn join_fp8(exp: &[u8], sm: &[u8], dst: &mut [u8]) -> usize {
    let n = dst.len() / 32 * 32;
    let low = _mm256_set1_epi16(15);
    let high = _mm256_set1_epi16(240);
    for i in (0..n).step_by(32) {
        // SAFETY: ISA checked by parent. Full unaligned 16-byte inputs,
        // exclusive 32-byte destination, lengths checked by the wrapper.
        unsafe {
            let e = _mm256_cvtepu8_epi16(_mm_loadu_si128(exp.as_ptr().add(i / 2).cast()));
            let s = _mm256_cvtepu8_epi16(_mm_loadu_si128(sm.as_ptr().add(i / 2).cast()));
            let mid = _mm256_or_si256(_mm256_and_si256(e, high), _mm256_and_si256(s, low));
            let v = _mm256_or_si256(
                _mm256_and_si256(e, low),
                _mm256_or_si256(
                    _mm256_slli_epi16::<4>(mid),
                    _mm256_slli_epi16::<8>(_mm256_and_si256(s, high)),
                ),
            );
            let raw = _mm256_gf2p8affine_epi64_epi8::<0>(v, _mm256_set1_epi64x(0x1020400102040880));
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), raw);
        }
    }
    n
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn unpack_mx(book: &[u8; 512], indices: &[u8], dst: &mut [u8]) {
    const INVERSE: [u16; 32] = {
        let mut perm = [0; 32];
        let mut i = 0;
        while i < 32 {
            perm[crate::MMA_T4_PERM[i] as usize] = i as u16;
            i += 1;
        }
        perm
    };
    // SAFETY: AVX-512BW checked by wrapper. Eight unaligned table loads
    // cover the fixed 256 words. Each row owns 64 output bytes and reads
    // 32 indices, the permutation is a separate fixed 32-word array.
    unsafe {
        // A single pair of table registers suffices for small dictionaries.
        // Check the indices themselves since unused entries are unconstrained.
        let order = _mm512_loadu_si512(INVERSE.as_ptr().cast());
        let (blocks, tail) = indices.as_chunks::<64>();
        let high = _mm512_set1_epi8(-64);
        if tail.is_empty()
            && blocks.iter().all(|block| {
                let ids = _mm512_loadu_si512(block.as_ptr().cast());
                _mm512_test_epi64_mask(ids, high) == 0
            })
        {
            let a = _mm512_loadu_si512(book.as_ptr().cast());
            let b = _mm512_loadu_si512(book.as_ptr().add(64).cast());
            for (src, out) in indices
                .as_chunks::<32>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<64>().0)
            {
                let ids = _mm512_cvtepu8_epi16(_mm256_loadu_si256(src.as_ptr().cast()));
                let words = _mm512_permutex2var_epi16(a, ids, b);
                _mm512_storeu_si512(
                    out.as_mut_ptr().cast(),
                    _mm512_permutexvar_epi16(order, words),
                );
            }
            return;
        }
        let chunks: [__m512i; 8] =
            core::array::from_fn(|i| _mm512_loadu_si512(book.as_ptr().add(i * 64).cast()));
        for (src, out) in indices
            .as_chunks::<32>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<64>().0)
        {
            let ids = _mm512_cvtepu8_epi16(_mm256_loadu_si256(src.as_ptr().cast()));
            let bit6 = _mm512_test_epi16_mask(ids, _mm512_set1_epi16(64));
            let bit7 = _mm512_test_epi16_mask(ids, _mm512_set1_epi16(128));
            let a = _mm512_permutex2var_epi16(chunks[0], ids, chunks[1]);
            let b = _mm512_permutex2var_epi16(chunks[2], ids, chunks[3]);
            let c = _mm512_permutex2var_epi16(chunks[4], ids, chunks[5]);
            let d = _mm512_permutex2var_epi16(chunks[6], ids, chunks[7]);
            let words = _mm512_mask_blend_epi16(
                bit7,
                _mm512_mask_blend_epi16(bit6, a, b),
                _mm512_mask_blend_epi16(bit6, c, d),
            );
            _mm512_storeu_si512(
                out.as_mut_ptr().cast(),
                _mm512_permutexvar_epi16(order, words),
            );
        }
    }
}

const LOW_THREE_BYTES: u64 = 0x7777_7777_7777_7777;

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2")]
pub(super) unsafe fn split_fp32(src: &[u8], exp: &mut [u8], sm: &mut [u8]) -> usize {
    let n = exp.len() / 16 * 16;
    for i in (0..n).step_by(16) {
        // SAFETY: AVX-512VBMI2 detected. Each full 64-byte input yields
        // 16 exponent bytes and exactly 48 masked bytes in separate planes.
        // Unaligned addresses are valid for all three operations.
        unsafe {
            let v = _mm512_loadu_si512(src.as_ptr().add(4 * i).cast());
            let e = _mm512_cvtepi32_epi8(_mm512_srli_epi32::<23>(v));
            _mm_storeu_si128(exp.as_mut_ptr().add(i).cast(), e);
            let packed = _mm512_or_si512(
                _mm512_and_si512(v, _mm512_set1_epi32(0x7fffff)),
                _mm512_srli_epi32::<8>(_mm512_and_si512(v, _mm512_set1_epi32(i32::MIN))),
            );
            _mm512_mask_compressstoreu_epi8(
                sm.as_mut_ptr().add(3 * i).cast(),
                LOW_THREE_BYTES,
                packed,
            );
        }
    }
    n
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2")]
pub(super) unsafe fn join_fp32(exp: &[u8], sm: &[u8], dst: &mut [u8]) -> usize {
    let n = exp.len() / 16 * 16;
    for i in (0..n).step_by(16) {
        // SAFETY: AVX-512VBMI2 detected. Mask selects exactly 48 bytes.
        // Each 16-byte exponent group and its matching mantissas fit a
        // disjoint 64-byte destination. All accesses accept unaligned pointers.
        unsafe {
            let e = _mm512_cvtepu8_epi32(_mm_loadu_si128(exp.as_ptr().add(i).cast()));
            let packed =
                _mm512_maskz_expandloadu_epi8(LOW_THREE_BYTES, sm.as_ptr().add(3 * i).cast());
            let m = _mm512_and_si512(packed, _mm512_set1_epi32(0x7fffff));
            let sign =
                _mm512_and_si512(_mm512_slli_epi32::<8>(packed), _mm512_set1_epi32(i32::MIN));
            _mm512_storeu_si512(
                dst.as_mut_ptr().add(4 * i).cast(),
                _mm512_or_si512(sign, _mm512_or_si512(m, _mm512_slli_epi32::<23>(e))),
            );
        }
    }
    n
}

// BF16 exponent planes frequently occupy one group of eight adjacent
// values. Count those directly with byte masks, avoiding indexed writes.
// Stop at the first wider group and let the striped histogram take over.
#[target_feature(enable = "avx512f,avx512bw,popcnt")]
pub(super) unsafe fn narrow_histogram(data: &[u8], counts: &mut [u64; 256]) -> usize {
    let base = data[0] & 0xf8;
    let group = _mm512_set1_epi8(base as i8);
    let mask = _mm512_set1_epi8(-8);
    let mut totals = [0u64; 8];
    let mut done = 0;
    for chunk in data.as_chunks::<64>().0 {
        // SAFETY: dispatcher checks AVX-512F/BW and POPCNT. Each shared
        // chunk holds a full unaligned 64-byte vector, separate from counts.
        let v = unsafe { _mm512_loadu_si512(chunk.as_ptr().cast()) };
        if _mm512_cmpeq_epi8_mask(_mm512_and_si512(v, mask), group) != u64::MAX {
            break;
        }
        for (i, total) in totals.iter_mut().enumerate() {
            let code = _mm512_set1_epi8((base + i as u8) as i8);
            *total += u64::from(_mm512_cmpeq_epi8_mask(v, code).count_ones());
        }
        done += 64;
    }
    for (count, n) in counts[base as usize..].iter_mut().zip(totals) {
        *count += n;
    }
    done
}

// E2M1 coordinates multiplied by two are integers in [-12, 12]. Pair
// adjacent coordinates for VPMADDWD. Squared distances fit in 12 bits,
// weighted scores in 24, so all arithmetic and tie comparisons are exact.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) unsafe fn seed_mx(
    unique: &[u16],
    counts: &[u16],
    book: &mut [u16; 256],
    labels: &mut [u8],
    mut best: usize,
    lut: &[f32; 16],
) {
    let len = unique.len().next_multiple_of(16);
    let mut pairs = [alloc::vec![0i32;len], alloc::vec![0i32;len]];
    let mut weights = alloc::vec![0i32;len];
    let mut nearest = alloc::vec![i32::MAX;len];
    let mut ids = alloc::vec![0u8;len];
    let scaled = lut.map(|v| (v * 2.) as i16);
    for (i, &word) in unique.iter().enumerate() {
        weights[i] = counts[i].into();
        for (j, plane) in pairs.iter_mut().enumerate() {
            let b = usize::from((word >> (8 * j)) & 255);
            plane[i] = i32::from(scaled[b & 15] as u16) | (i32::from(scaled[b >> 4]) << 16);
        }
    }
    for (slot, word) in book.iter_mut().enumerate() {
        *word = unique[best];
        let centers = pairs.each_ref().map(|p| _mm512_set1_epi32(p[best]));
        let mut max = _mm512_set1_epi32(-1);
        let mut arg = _mm512_setzero_si512();
        let mut index = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        for i in (0..len).step_by(16) {
            // SAFETY: all five arrays have len elements, a multiple of 16.
            // Each unaligned access covers exactly 16 elements.
            unsafe {
                let mut d = _mm512_setzero_si512();
                for j in 0..2 {
                    let p = _mm512_loadu_si512(pairs[j].as_ptr().add(i).cast());
                    let x = _mm512_sub_epi16(p, centers[j]);
                    d = _mm512_add_epi32(d, _mm512_madd_epi16(x, x));
                }
                let ptr = nearest.as_mut_ptr().add(i).cast();
                let old = _mm512_loadu_si512(ptr);
                let update = _mm512_cmplt_epi32_mask(d, old);
                _mm_mask_storeu_epi8(
                    ids.as_mut_ptr().add(i).cast(),
                    update,
                    _mm_set1_epi8(slot as i8),
                );
                let next = _mm512_min_epi32(old, d);
                _mm512_storeu_si512(ptr, next);
                let score =
                    _mm512_mullo_epi32(next, _mm512_loadu_si512(weights.as_ptr().add(i).cast()));
                arg = _mm512_mask_mov_epi32(arg, _mm512_cmpgt_epi32_mask(score, max), index);
                max = _mm512_max_epi32(max, score);
                index = _mm512_add_epi32(index, _mm512_set1_epi32(16));
            }
        }
        // Zero-weight padding cannot win against the first real entry.
        let ties = _mm512_cmpeq_epi32_mask(max, _mm512_set1_epi32(_mm512_reduce_max_epi32(max)));
        best = _mm512_mask_reduce_min_epi32(ties, arg) as usize;
    }
    labels.copy_from_slice(&ids[..unique.len()]);
}

// Seven stages on eight registers. Within a vector the high member of
// each pair receives partner - self. Preserve the scalar operand order.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn fwht128(buf: &mut [f32]) {
    for block in buf.as_chunks_mut::<128>().0 {
        let mut v: [__m512; 8] = core::array::from_fn(|i| {
            // SAFETY: i < 8, each load covers 16 of the 128 floats.
            let mut x = unsafe { _mm512_loadu_ps(block.as_ptr().add(i * 16)) };
            macro_rules! stage {
                ($other:expr,$mask:expr) => {{
                    let y = $other;
                    x = _mm512_mask_sub_ps(_mm512_add_ps(x, y), $mask, y, x);
                }};
            }
            stage!(_mm512_permute_ps::<0xb1>(x), 0xaaaa);
            stage!(_mm512_permute_ps::<0x4e>(x), 0xcccc);
            stage!(_mm512_shuffle_f32x4::<0xb1>(x, x), 0xf0f0);
            stage!(_mm512_shuffle_f32x4::<0x4e>(x, x), 0xff00);
            x
        });
        macro_rules! combine {
            ($n:literal) => {
                for pair in v.as_chunks_mut::<$n>().0 {
                    for i in 0..$n / 2 {
                        let (x, y) = (pair[i], pair[i + $n / 2]);
                        pair[i] = _mm512_add_ps(x, y);
                        pair[i + $n / 2] = _mm512_sub_ps(x, y);
                    }
                }
            };
        }
        combine!(2);
        combine!(4);
        combine!(8);
        for (dst, x) in block.as_chunks_mut::<16>().0.iter_mut().zip(v) {
            // SAFETY: dst covers the full unaligned store.
            unsafe { _mm512_storeu_ps(dst.as_mut_ptr(), x) };
        }
    }
}

// For interleaved words whose high byte has a narrow magnitude and a
// separate sign, count 64 high bytes in parallel. The low bytes retain
// their full range. Stop before the first block that violates the mask.
#[target_feature(enable = "avx512f,avx512bw,popcnt")]
pub(super) unsafe fn interleaved_histogram(data: &[u8], counts: &mut [u64; 256]) -> usize {
    let base = data[1] & 0x7c;
    let codes: [u8; 8] = core::array::from_fn(|i| base | (i as u8 & 3) | ((i as u8 & 4) << 5));
    let mut totals = [0u64; 8];
    let mut bins = [[0u32; 256]; 4];
    let mut done = 0;
    for block in data.as_chunks::<128>().0 {
        // SAFETY: the two unaligned vectors exhaust one complete block.
        let high = unsafe {
            let a = _mm512_loadu_si512(block.as_ptr().cast());
            let b = _mm512_loadu_si512(block.as_ptr().add(64).cast());
            _mm512_packus_epi16(_mm512_srli_epi16::<8>(a), _mm512_srli_epi16::<8>(b))
        };
        if _mm512_cmpeq_epi8_mask(
            _mm512_and_si512(high, _mm512_set1_epi8(0x7c)),
            _mm512_set1_epi8(base as i8),
        ) != u64::MAX
        {
            break;
        }
        for (total, code) in totals.iter_mut().zip(codes) {
            *total +=
                u64::from(_mm512_cmpeq_epi8_mask(high, _mm512_set1_epi8(code as i8)).count_ones());
        }
        for b in block.as_chunks::<8>().0 {
            bins[0][b[0] as usize] += 1;
            bins[1][b[2] as usize] += 1;
            bins[2][b[4] as usize] += 1;
            bins[3][b[6] as usize] += 1;
        }
        done += 128;
    }
    if done != 0 {
        for (code, total) in codes.into_iter().zip(totals) {
            counts[code as usize] += total;
        }
        // SAFETY: AVX-512F enabled here. The fixed arrays cover all bins.
        unsafe { reduce512(&bins, counts) };
    }
    done
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn quantize_four(src: &[f32], lut: &[f32; 16], dst: &mut [u8]) -> usize {
    // SAFETY: the lookup table holds exactly one unaligned vector.
    let centers = unsafe { _mm512_loadu_ps(lut.as_ptr()) };
    for (group, out) in src
        .as_chunks::<16>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<8>().0)
    {
        // SAFETY: group has 16 elements, no alignment needed.
        let z = unsafe { _mm512_loadu_ps(group.as_ptr()) };
        let mut lo = _mm512_setzero_si512();
        for step in [8, 4, 2, 1] {
            let mid = _mm512_add_epi32(lo, _mm512_set1_epi32(step));
            let left = _mm512_sub_epi32(mid, _mm512_set1_epi32(1));
            let a = _mm512_sub_ps(z, _mm512_permutexvar_ps(left, centers));
            let b = _mm512_sub_ps(z, _mm512_permutexvar_ps(mid, centers));
            let closer = _mm512_cmplt_ps_mask(_mm512_mul_ps(b, b), _mm512_mul_ps(a, a));
            lo = _mm512_mask_mov_epi32(lo, closer, mid);
        }
        let bytes = _mm512_cvtepi32_epi8(lo);
        let packed = _mm_or_si128(bytes, _mm_srli_epi16::<4>(bytes));
        let words = _mm_and_si128(packed, _mm_set1_epi16(255));
        *out = _mm_cvtsi128_si64(_mm_packus_epi16(words, words)).to_le_bytes();
    }
    src.len() / 16 * 16
}
