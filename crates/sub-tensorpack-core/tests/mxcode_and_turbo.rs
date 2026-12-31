use sub_tensorpack_core::{
    compress_scales_prescale_plus, decode_tensor, decompress_scales_prescale_plus, encode_tensor,
    fast_turboquant_decode, fast_turboquant_encode, fast_turboquant_encoded_len, fwht_inplace,
    pack_mxcode_qblock, synth::synth_f32_embeddings, unpack_mxcode_qblock, CodecMode,
    EncodeOptions, MxCodeCfg, TensorDtype, TensorSpec,
};

#[test]
fn mxcode_all_configs_strides_and_roundtrip() {
    let cases = [
        (MxCodeCfg::PreScale128, 5_120usize),
        (MxCodeCfg::PreScale64, 2_816usize),
        (MxCodeCfg::PreScale32, 1_664usize),
        (MxCodeCfg::PostScale128, 4_624usize),
        (MxCodeCfg::PostScale64, 2_576usize),
    ];
    for (cfg, expected_stride) in cases {
        assert_eq!(cfg.qb_stride(), expected_stride);
        assert_eq!(expected_stride % 16, 0);

        let data: Vec<u8> = (0..cfg.data_bytes())
            .map(|i| ((i % 16) as u8) * 0x11)
            .collect();
        let scales: Vec<u8> = (0..cfg.scale_bytes()).map(|_| 125u8).collect();
        let mut qb = vec![0u8; cfg.qb_stride()];
        let written = pack_mxcode_qblock(&data, &scales, cfg, &mut qb).unwrap();
        assert_eq!(written, expected_stride);

        let mut out_data = vec![0u8; cfg.data_bytes()];
        let mut out_scales = vec![0u8; cfg.scale_bytes()];
        unpack_mxcode_qblock(&qb, cfg, &mut out_data, &mut out_scales).unwrap();
        // Low-cardinality fixture fits exactly inside the 256-entry codebook.
        assert_eq!(out_data, data, "MXCode data mismatch for {cfg:?}");
        assert_eq!(out_scales, scales, "MXCode scales mismatch for {cfg:?}");
    }
}

#[test]
fn prescale_plus_scale_roundtrip() {
    let scales: Vec<u8> = (0..512).map(|i| 120u8 + ((i % 8) as u8)).collect();
    let mut comp = vec![0u8; 16 + 256];
    let used = compress_scales_prescale_plus(&scales, &mut comp).unwrap();
    assert_eq!(used, 16 + 256);
    let mut decomp = vec![0u8; 512];
    decompress_scales_prescale_plus(&comp[..used], &mut decomp).unwrap();
    let max_err = scales
        .iter()
        .zip(&decomp)
        .map(|(&a, &b)| (a as i16 - b as i16).unsigned_abs())
        .max()
        .unwrap();
    assert!(
        max_err <= 1,
        "unexpected scale quantization error {max_err}"
    );
}

#[test]
fn fwht_is_self_inverse_and_turboquant_non_pow2_bounds() {
    let mut buf = vec![1.0f32, -2.0, 3.5, 0.25, -1.5, 4.0, 0.0, -0.75];
    let orig = buf.clone();
    fwht_inplace(&mut buf);
    fwht_inplace(&mut buf);
    let n = buf.len() as f32;
    for (a, b) in buf.iter().zip(&orig) {
        assert!((a / n - b).abs() < 1e-5);
    }

    // Non-power-of-two vector dimension (96 -> padded 128).
    let dim = 96usize;
    let raw = synth_f32_embeddings(1, dim, 0x999);
    let vec_f32: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut mses = [0.0f64; 3];
    for (idx, &bits) in [1u8, 2u8, 4u8].iter().enumerate() {
        let len = fast_turboquant_encoded_len(dim, bits).unwrap();
        let mut enc = vec![0u8; len];
        fast_turboquant_encode(&vec_f32, bits, 42, &mut enc).unwrap();
        let mut dec = vec![0.0f32; dim];
        fast_turboquant_decode(&enc, dim, bits, 42, &mut dec).unwrap();
        let mse: f64 = vec_f32
            .iter()
            .zip(&dec)
            .map(|(&a, &b)| {
                let d = (a - b) as f64;
                d * d
            })
            .sum::<f64>()
            / (dim as f64);
        mses[idx] = mse;
    }
    assert!(
        mses[1] < mses[0] && mses[2] < mses[1],
        "expected MSE to drop with bits: {mses:?}"
    );
    assert!(mses[2] < 0.05, "4-bit MSE too high: {}", mses[2]);

    // Container round-trip for FastTurboKv.
    let spec = TensorSpec::matrix(TensorDtype::Fp32, 4, 96);
    let multi = synth_f32_embeddings(4, 96, 0x101);
    let opts = EncodeOptions {
        codec_mode: CodecMode::FastTurboKv,
        turbo_bits: 4,
        turbo_seed: 7,
        ..EncodeOptions::default()
    };
    let enc = encode_tensor(&spec, &multi, &opts).unwrap();
    let dec = decode_tensor(&enc).unwrap();
    assert_eq!(dec.len(), multi.len());
}

#[test]
fn random_access_matches_wrapping_turbo_seed() {
    let spec = TensorSpec::matrix(TensorDtype::Fp32, 4, 96);
    let opts = EncodeOptions {
        codec_mode: CodecMode::FastTurboKv,
        turbo_seed: u64::MAX,
        ..Default::default()
    };
    let enc = encode_tensor(&spec, &synth_f32_embeddings(4, 96, 7), &opts).unwrap();
    let dec = decode_tensor(&enc).unwrap();
    for (i, expected) in dec.as_chunks::<384>().0.iter().enumerate() {
        let mut tile = [0; 384];
        sub_tensorpack_core::decode_tile_into(&enc, i as u32, &mut tile).unwrap();
        assert_eq!(&tile, expected);
    }
}

#[test]
fn turbo_rejects_nonfinite_and_stabilizes_extremes() {
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(fast_turboquant_encode(&[v], 2, 5, &mut [0; 5]).is_err());
    }
    for v in [f32::MAX, -f32::MAX, 1e30, f32::from_bits(1)] {
        let mut packed = [0; 68];
        fast_turboquant_encode(&[v; 128], 4, 5, &mut packed).unwrap();
        let mut out = [0.0; 128];
        fast_turboquant_decode(&packed, 128, 4, 5, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|&v| v != 0.0));
    }
}

#[test]
fn mx_exact_scales_plus_and_raw_escape() {
    use sub_tensorpack_core::{read_header, FLAG_PRESCALE_PLUS};
    for cfg in [MxCodeCfg::PreScale64, MxCodeCfg::PostScale64] {
        let spec = TensorSpec {
            dtype: TensorDtype::Mxfp4E2M1,
            rank: 2,
            dims: [1, 1, 64, 128],
            has_aux_scales: true,
        };
        let opts = EncodeOptions {
            codec_mode: CodecMode::MxCodeVq,
            mxcode_cfg: cfg,
            prescale_plus: !cfg.is_postscale(),
            ..Default::default()
        };
        for levels in [1, 8, 17] {
            let mut raw = vec![0x23; 4352];
            for (i, v) in raw[4096..].iter_mut().enumerate() {
                *v = (i % levels) as u8;
            }
            let enc = encode_tensor(&spec, &raw, &opts).unwrap();
            let hdr = read_header(&enc).unwrap();
            assert_eq!(
                hdr.flags & FLAG_PRESCALE_PLUS != 0,
                !cfg.is_postscale() && levels <= 16
            );
            let len = match (cfg.is_postscale(), levels) {
                (true, 1) => cfg.qb_stride(),
                (false, 1 | 8) => cfg.qb_stride() - 256 + 144,
                _ => raw.len(),
            };
            assert_eq!(hdr.payload_byte_len, len as u64);
            assert_eq!(decode_tensor(&enc).unwrap(), raw);
        }
    }
}
