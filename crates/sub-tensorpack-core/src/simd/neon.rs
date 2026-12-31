use core::arch::aarch64::*;

pub(super) fn split(src: &[u8], hi: &mut [u8], lo: &mut [u8]) -> usize {
    let n = hi.len() / 16 * 16;
    for i in (0..n).step_by(16) {
        // SAFETY: NEON by cfg, unaligned 32-byte reads and two disjoint
        // 16-byte writes are in bounds by the parent's slice checks.
        unsafe {
            let pair = vld2q_u8(src.as_ptr().add(i * 2));
            vst1q_u8(lo.as_mut_ptr().add(i), pair.0);
            vst1q_u8(hi.as_mut_ptr().add(i), pair.1);
        }
    }
    n
}

pub(super) fn join(hi: &[u8], lo: &[u8], dst: &mut [u8]) -> usize {
    let n = hi.len() / 16 * 16;
    for i in (0..n).step_by(16) {
        // SAFETY: NEON by cfg, full unaligned 16-byte inputs and 32-byte
        // exclusive output per group by the caller's length checks.
        unsafe {
            let pair = uint8x16x2_t(vld1q_u8(lo.as_ptr().add(i)), vld1q_u8(hi.as_ptr().add(i)));
            vst2q_u8(dst.as_mut_ptr().add(i * 2), pair);
        }
    }
    n
}

#[cfg(target_feature = "crc")]
pub(super) fn crc(crc: u32, data: &[u8]) -> u32 {
    let mut v = !crc;
    let (chunks, tail) = data.as_chunks::<8>();
    for b in chunks {
        // SAFETY: crc is a module-level function cfg prerequisite. Register operands only.
        v = unsafe { __crc32cd(v, u64::from_le_bytes(*b)) };
    }
    for &b in tail {
        // SAFETY: crc is a module-level function cfg prerequisite. Register operands only.
        v = unsafe { __crc32cb(v, b) };
    }
    !v
}

pub(super) fn butterfly(a: &mut [f32], b: &mut [f32]) -> usize {
    let n = a.len() / 4 * 4;
    for i in (0..n).step_by(4) {
        // SAFETY: vector ISA by module cfg, equal disjoint slices checked
        // above. Both contain a full vector, unaligned access permitted.
        unsafe {
            let x = vld1q_f32(a.as_ptr().add(i).cast());
            let y = vld1q_f32(b.as_ptr().add(i).cast());
            vst1q_f32(a.as_mut_ptr().add(i).cast(), vaddq_f32(x, y));
            vst1q_f32(b.as_mut_ptr().add(i).cast(), vsubq_f32(x, y));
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
            let mut sum = vdupq_n_f32(0.);
            for j in 0..4 {
                let x = vsubq_f32(
                    vld1q_f32(coords[j].as_ptr().add(i).cast()),
                    vdupq_n_f32(center[j]),
                );
                sum = vaddq_f32(sum, vmulq_f32(x, x));
            }
            vst1q_f32(d.as_mut_ptr().add(i).cast(), sum);
        }
    }
    n
}
