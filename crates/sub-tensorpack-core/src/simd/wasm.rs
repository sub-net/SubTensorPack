use core::arch::wasm32::*;
pub(super) fn split<const BF16: bool>(src: &[u8], hi: &mut [u8], lo: &mut [u8]) -> usize {
    let n = hi.len() / 16 * 16;
    for i in (0..n).step_by(16) {
        // SAFETY: simd128 by cfg, two complete unaligned 16-byte input
        // vectors and disjoint 16-byte planes per group, checked by parent.
        unsafe {
            let p = src.as_ptr().add(i * 2);
            let a = v128_load(p.cast());
            let b = v128_load(p.add(16).cast());
            let l =
                i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(a, b);
            let h =
                i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(a, b);
            let (l, h) = if BF16 {
                (
                    v128_bitselect(h, l, u8x16_splat(128)),
                    v128_or(u8x16_shl(h, 1), u8x16_shr(l, 7)),
                )
            } else {
                (l, h)
            };
            v128_store(lo.as_mut_ptr().add(i).cast(), l);
            v128_store(hi.as_mut_ptr().add(i).cast(), h);
        }
    }
    n
}
pub(super) fn join<const BF16: bool>(hi: &[u8], lo: &[u8], dst: &mut [u8]) -> usize {
    let n = hi.len() / 16 * 16;
    for i in (0..n).step_by(16) {
        // SAFETY: simd128 by cfg, full 16-byte inputs and exclusive 32-byte
        // output per group, unaligned access permitted, lengths checked above.
        unsafe {
            let a = v128_load(lo.as_ptr().add(i).cast());
            let b = v128_load(hi.as_ptr().add(i).cast());
            let (a, b) = if BF16 {
                (
                    v128_or(v128_and(a, u8x16_splat(127)), u8x16_shl(b, 7)),
                    v128_or(v128_and(a, u8x16_splat(128)), u8x16_shr(b, 1)),
                )
            } else {
                (a, b)
            };
            let p = dst.as_mut_ptr().add(i * 2);
            v128_store(
                p.cast(),
                i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(a, b),
            );
            v128_store(
                p.add(16).cast(),
                i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(a, b),
            );
        }
    }
    n
}

pub(super) fn butterfly(a: &mut [f32], b: &mut [f32]) -> usize {
    let n = a.len() / 4 * 4;
    for i in (0..n).step_by(4) {
        // SAFETY: vector ISA by module cfg, equal disjoint slices checked
        // above. Both contain a full vector, unaligned access permitted.
        unsafe {
            let x = v128_load(a.as_ptr().add(i).cast());
            let y = v128_load(b.as_ptr().add(i).cast());
            v128_store(a.as_mut_ptr().add(i).cast(), f32x4_add(x, y));
            v128_store(b.as_mut_ptr().add(i).cast(), f32x4_sub(x, y));
        }
    }
    n
}

pub(super) fn distances(coords: &[&[f32]; 4], center: [f32; 4], d: &mut [f32]) -> usize {
    let n = d.len() / 4 * 4;
    for i in (0..n).step_by(4) {
        // SAFETY: vector ISA by cfg. Four unaligned floats per input and
        // exclusive output are in bounds by the parent length check.
        unsafe {
            let mut sum = f32x4_splat(0.);
            for j in 0..4 {
                let x = f32x4_sub(
                    v128_load(coords[j].as_ptr().add(i).cast()),
                    f32x4_splat(center[j]),
                );
                sum = f32x4_add(sum, f32x4_mul(x, x));
            }
            v128_store(d.as_mut_ptr().add(i).cast(), sum);
        }
    }
    n
}
