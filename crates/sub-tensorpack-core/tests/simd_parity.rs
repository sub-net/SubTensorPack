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

use sub_tensorpack_core::{
    crc32c, crc32c::crc32c_update_scalar, crc32c_update, decode_block, encode_block_vec,
    fwht_inplace, join_planes, simd::join_u16_bytes, split_planes, unpack_mxcode_qblock, MxCodeCfg,
    RansTable, TensorDtype, MMA_T4_PERM, RANS_L,
};

fn fixture(n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| ((i * 37) ^ (i >> 3) ^ ((i * 19) >> 9)) as u8)
        .collect()
}

#[test]
fn crc_folding_unaligned_chunks_and_incremental_updates() {
    assert_eq!(crc32c(b"123456789"), 0xe3069283);
    let bytes = fixture(32777);
    for off in 0..8 {
        for len in [
            0, 1, 7, 8, 9, 63, 256, 767, 768, 769, 1023, 1024, 1025, 1279, 1280, 1535, 1536, 1537,
            32768,
        ] {
            let input = &bytes[off..off + len];
            let seed = 0x5bad_f00d;
            let expected = crc32c_update_scalar(seed, input);
            assert_eq!(
                crc32c_update(seed, input),
                expected,
                "offset {off}, len {len}"
            );
            let (a, b) = input.split_at(len / 3);
            assert_eq!(crc32c_update(crc32c_update(seed, a), b), expected);
        }
    }
}

#[test]
fn unaligned_planes_and_accumulating_histograms() {
    for n in (0..=129).chain([255, 256, 257, 4097, 65536]) {
        let bytes = fixture(n * 2 + 1);
        let raw = &bytes[1..];
        let (mut h, mut l) = (vec![0; n + 1], vec![0; n + 1]);
        split_u16_bytes(raw, &mut h[1..], &mut l[1..]);
        let mut dst = vec![0; n * 2 + 1];
        join_u16_bytes(&h[1..], &l[1..], &mut dst[1..]);
        assert_eq!(&dst[1..], raw);
        let mut expected = [u32::MAX as u64; 256];
        let mut actual = expected;
        histogram_u8_scalar(raw, &mut expected);
        histogram_u8(raw, &mut actual);
        assert_eq!(expected, actual);
        for dt in [
            TensorDtype::Bf16,
            TensorDtype::Fp16,
            TensorDtype::Fp8E4M3,
            TensorDtype::Fp8E5M2,
            TensorDtype::Fp32,
        ] {
            let width = dt.byte_width().unwrap();
            let input = &raw[..(raw.len() / width * width).min(n * width)];
            let planes = split_planes(input, dt, false);
            if dt == TensorDtype::Bf16 {
                for (i, pair) in input.as_chunks::<2>().0.iter().enumerate() {
                    let v = u16::from_le_bytes(*pair);
                    assert_eq!(planes[0][i], (v >> 7) as u8);
                    assert_eq!(planes[1][i], (pair[0] & 127) | (pair[1] & 128));
                }
            } else if dt == TensorDtype::Fp8E4M3 {
                for (i, &v) in input.iter().enumerate() {
                    let shift = (i % 2) * 4;
                    assert_eq!((planes[0][i / 2] >> shift) & 15, (v >> 3) & 15);
                    assert_eq!((planes[1][i / 2] >> shift) & 15, (v & 7) | ((v >> 4) & 8));
                }
            }
            let refs: Vec<_> = planes.iter().map(Vec::as_slice).collect();
            join_planes(&refs, dt, false, &mut dst[1..1 + input.len()]).unwrap();
            assert_eq!(&dst[1..1 + input.len()], input);
        }
    }
}

#[test]
fn fwht_preserves_scalar_butterfly_order() {
    for log in 0..=12 {
        let n = 1 << log;
        let mut work: Vec<f32> = fixture(n + 1)
            .into_iter()
            .map(|x| (x as f32 - 127.) / 137.)
            .collect();
        let mut expected = work[1..].to_vec();
        for stage in 0..log {
            let h = 1 << stage;
            for pair in expected.chunks_mut(2 * h) {
                for i in 0..h {
                    let (x, y) = (pair[i], pair[i + h]);
                    pair[i] = x + y;
                    pair[i + h] = x - y;
                }
            }
        }
        fwht_inplace(&mut work[1..]);
        // No reassociation or FMA. Zero tolerance for these finite inputs.
        assert_eq!(&work[1..], expected);
    }
}

fn division_reference(input: &[u8], table: &RansTable) -> Vec<u8> {
    let mut states = [RANS_L; 4];
    let mut lanes: [Vec<u8>; 4] = Default::default();
    for (i, &b) in input.iter().enumerate().rev() {
        let lane = i % 4;
        let f = u32::from(table.freqs()[b as usize]);
        let x = &mut states[lane];
        while *x >= f << 19 {
            lanes[lane].push(*x as u8);
            *x >>= 8;
        }
        *x = ((*x / f) << 12) + *x % f + u32::from(table.cum()[b as usize]);
    }
    let mut out = vec![2];
    for x in states {
        out.extend(x.to_le_bytes());
    }
    for l in &lanes {
        out.extend((l.len() as u32).to_le_bytes());
    }
    for l in lanes {
        out.extend(l.into_iter().rev());
    }
    if out.len() > input.len() {
        out.clear();
        out.push(0);
        out.extend_from_slice(input);
    }
    out
}

#[test]
fn rans_reciprocal_and_four_lane_wire_parity() {
    for n in [33, 127, 128, 129, 130, 131, 1024, 4097, 32769] {
        let mut data = fixture(n + 1);
        for (i, b) in data.iter_mut().enumerate() {
            if i % 17 != 0 {
                *b %= 5;
            }
        }
        let input = &data[1..];
        let table = RansTable::from_bytes(input);
        let encoded = encode_block_vec(input, &table);
        assert_eq!(encoded, division_reference(input, &table));
        let mut result = vec![0; n + 1];
        assert_eq!(
            decode_block(&encoded, &table, &mut result[1..]).unwrap(),
            encoded.len()
        );
        assert_eq!(&result[1..], input);
        if encoded[0] == 2 {
            assert!(decode_block(&encoded[..encoded.len() - 1], &table, &mut result[1..]).is_err());
        }
    }
}

#[test]
fn unpack_all_mx_indices_and_t4_positions() {
    let cfg = MxCodeCfg::PreScale128;
    let bytes = fixture(cfg.qb_stride() + 1);
    let mut qb = bytes[1..].to_vec();
    for max_id in [63, 64, 255] {
        for (i, v) in qb[512..4608].iter_mut().enumerate() {
            *v = (i % (max_id + 1)) as u8;
        }
        let mut data = vec![0; cfg.data_bytes() + 1];
        let mut scales = vec![0; cfg.scale_bytes()];
        unpack_mxcode_qblock(&qb, cfg, &mut data[1..], &mut scales).unwrap();
        for (r, row) in data[1..].as_chunks::<64>().0.iter().enumerate() {
            for (slot, &col) in MMA_T4_PERM.iter().enumerate() {
                let id = qb[512 + r * 32 + slot] as usize;
                let j = col as usize * 2;
                assert_eq!(row[j..j + 2], qb[2 * id..2 * id + 2]);
            }
        }
        assert_eq!(scales, qb[4608..]);
    }
}

#[test]
fn scalar_v010_golden_containers_and_diverse_mx_codebook() {
    // CRCs generated directly with the v0.1.0 scalar encoder (46e668b).
    use sub_tensorpack_core::{encode_tensor, pack_mxcode_qblock, synth, TensorSpec};
    let data = synth::synth_mxfp4_with_scales(128, 128, 123);
    let mut qb = [0; 5120];
    pack_mxcode_qblock(
        &data[..8192],
        &data[8192..],
        MxCodeCfg::PreScale128,
        &mut qb,
    )
    .unwrap();
    assert_eq!(crc32c(&qb), 0xb489e993);
    for (dtype, expected) in [
        (TensorDtype::Bf16, 0x8640f9e7),
        (TensorDtype::Fp16, 0xd14b2888),
        (TensorDtype::Fp8E4M3, 0x46c16e59),
        (TensorDtype::Fp8E5M2, 0xba120f87),
        (TensorDtype::Fp32, 0x1c5e8542),
    ] {
        let spec = TensorSpec::matrix(dtype, 93, 131);
        let mut bytes = synth::synth_bf16_weights(186, 131, 45);
        bytes.truncate(spec.validate_and_raw_len().unwrap() as usize);
        let encoded = encode_tensor(&spec, &bytes, &Default::default()).unwrap();
        assert_eq!(crc32c(&encoded), expected, "{dtype:?}");
        assert_eq!(sub_tensorpack_core::decode_tensor(&encoded).unwrap(), bytes);
    }
}

#[test]
fn narrow_histogram_falls_back_at_first_mixed_vector() {
    for base in [0, 120, 248] {
        let mut data: Vec<_> = (0..2051).map(|i| base + (i % 8) as u8).collect();
        for pos in [2050, 2000, 1023, 64, 1] {
            data[pos] ^= 128;
            let mut expected = [11; 256];
            let mut actual = expected;
            histogram_u8_scalar(&data, &mut expected);
            histogram_u8(&data, &mut actual);
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn interleaved_histogram_handles_sign_and_partial_prefix() {
    let mut data = fixture(4098);
    for (i, byte) in data[2..].iter_mut().step_by(2).enumerate() {
        *byte = 60 | (i as u8 & 3) | ((i as u8 & 4) << 5);
    }
    for mixed_at in [None, Some(4096), Some(1026), Some(128)] {
        if let Some(i) = mixed_at {
            data[i] ^= 4;
        }
        let input = &data[1..];
        let mut actual = [u64::from(u32::MAX); 256];
        let mut expected = actual;
        histogram_u8_scalar(input, &mut expected);
        histogram_u8(input, &mut actual);
        assert_eq!(actual, expected);
    }
}

#[test]
fn rans_missing_symbol_escapes_even_after_speculative_writes() {
    for rare in [1, 16] {
        let mut freqs = [0; 256];
        freqs[0] = 4096 - rare;
        freqs[1] = rare;
        let table = RansTable::from_freqs(freqs).unwrap();
        let mut data = vec![0; 4099];
        for byte in data.iter_mut().step_by(9) {
            *byte = 1;
        }
        let packed = encode_block_vec(&data, &table);
        assert_eq!(packed, division_reference(&data, &table));
        let mut decoded = vec![0; data.len()];
        decode_block(&packed, &table, &mut decoded).unwrap();
        assert_eq!(decoded, data);
        data[4097] = 2;
        let escaped = encode_block_vec(&data, &table);
        assert_eq!(escaped[0], 0);
        assert_eq!(&escaped[1..], data);
    }
}
