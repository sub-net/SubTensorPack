use sub_tensorpack_core::simd::{
    histogram_u8, histogram_u8_scalar, split_u16_bytes, split_u16_bytes_scalar,
};

#[test]
fn simd_helpers_match_scalar_bit_for_bit() {
    for len in [0usize, 1, 2, 3, 7, 15, 16, 31, 32, 33, 255, 1025] {
        let data: Vec<u8> = (0..len).map(|i| ((i * 73) ^ (i >> 2)) as u8).collect();
        let mut h_a = [0u64; 256];
        let mut h_b = [0u64; 256];
        histogram_u8(&data, &mut h_a);
        histogram_u8_scalar(&data, &mut h_b);
        assert_eq!(h_a, h_b, "histogram mismatch at len={len}");
    }

    for n in [0usize, 1, 2, 7, 15, 16, 17, 31, 32, 65, 513] {
        let src: Vec<u8> = (0..n * 2).map(|i| (i * 29 + 11) as u8).collect();
        let mut hi_a = vec![0u8; n];
        let mut lo_a = vec![0u8; n];
        let mut hi_b = vec![0u8; n];
        let mut lo_b = vec![0u8; n];
        split_u16_bytes(&src, &mut hi_a, &mut lo_a);
        split_u16_bytes_scalar(&src, &mut hi_b, &mut lo_b);
        assert_eq!(hi_a, hi_b, "split hi mismatch at n={n}");
        assert_eq!(lo_a, lo_b, "split lo mismatch at n={n}");
    }
}

#[test]
#[should_panic]
fn safe_split_checks_release_bounds() {
    split_u16_bytes(&[0; 64], &mut [0; 32], &mut [0; 1]);
}
