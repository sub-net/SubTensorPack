use sub_tensorpack_core::{
    decode_tensor, decode_tile_into, decode_with_limits, encode_tensor, extract_tile_raw,
    read_header,
    synth::{synth_bf16_weights, synth_fp8_e4m3, synth_mxfp4_with_scales},
    CodecMode, DecodeLimits, EncodeOptions, TensorDtype, TensorError, TensorSpec, HEADER_BYTES,
    MAX_RAW_BYTES, MAX_TABLE_BYTES, TILE_INDEX_ENTRY_BYTES,
};

#[test]
fn roundtrip_lossless_all_dtypes_and_special_floats() {
    // BF16 including -0.0, subnormals, Inf, quiet NaN, signaling NaN, prime shape.
    let mut bf16 = Vec::new();
    for val in [
        0x0000u16, 0x8000, 0x0001, 0x007F, 0x7F80, 0xFF80, 0x7FC1, 0x7F81, 0xFFFF, 0x3F80, 0xBF80,
    ] {
        bf16.extend_from_slice(&val.to_le_bytes());
    }
    while bf16.len() < 13 * 17 * 2 {
        let x = bf16.len() as u16;
        bf16.extend_from_slice(&((0x3F00u16) ^ (x & 0x7F)).to_le_bytes());
    }
    for mode in [CodecMode::LosslessRansTile, CodecMode::ExpMantSplit] {
        let spec = TensorSpec::matrix(TensorDtype::Bf16, 13, 17);
        let opts = EncodeOptions {
            codec_mode: mode,
            tile_m: 8,
            tile_k: 8,
            ..EncodeOptions::default()
        };
        let enc = encode_tensor(&spec, &bf16, &opts).unwrap();
        let dec = decode_tensor(&enc).unwrap();
        assert_eq!(dec, bf16, "BF16 mismatch in {mode:?}");
    }

    // FP16, FP8_E4M3, FP8_E5M2, INT8, INT4, FP32 (prime or valid odd shapes).
    let cases: Vec<(TensorDtype, u32, u32, bool)> = vec![
        (TensorDtype::Fp16, 19, 23, false),
        (TensorDtype::Fp8E4M3, 31, 17, false),
        (TensorDtype::Fp8E5M2, 29, 13, false),
        (TensorDtype::Int8, 17, 19, false),
        (TensorDtype::Int4, 15, 22, false),
        (TensorDtype::Fp32, 11, 13, false),
        (TensorDtype::Mxfp4E2M1, 16, 64, true),
        (TensorDtype::Mxfp4E2M1, 16, 64, false),
    ];
    for (dtype, rows, cols, aux) in cases {
        let spec = TensorSpec {
            dtype,
            rank: 2,
            dims: [1, 1, rows, cols],
            has_aux_scales: aux,
        };
        let raw_len = spec.validate_and_raw_len().unwrap() as usize;
        let raw: Vec<u8> = (0..raw_len)
            .map(|i| ((i.wrapping_mul(37)) ^ (i >> 3)) as u8)
            .collect();
        for mode in [CodecMode::LosslessRansTile, CodecMode::ExpMantSplit] {
            let opts = EncodeOptions {
                codec_mode: mode,
                tile_m: 8,
                tile_k: if dtype == TensorDtype::Mxfp4E2M1 {
                    32
                } else {
                    8
                },
                ..EncodeOptions::default()
            };
            let enc = encode_tensor(&spec, &raw, &opts).unwrap();
            let dec = decode_tensor(&enc).unwrap();
            assert_eq!(dec, raw, "{dtype:?} aux={aux} mismatch in {mode:?}");
        }
    }
}

#[test]
fn all_zero_and_random_access_tile_decode() {
    let spec = TensorSpec::matrix(TensorDtype::Bf16, 64, 64);
    let zeros = vec![0u8; 64 * 64 * 2];
    let opts = EncodeOptions {
        codec_mode: CodecMode::ExpMantSplit,
        tile_m: 32,
        tile_k: 32,
        ..EncodeOptions::default()
    };
    let enc = encode_tensor(&spec, &zeros, &opts).unwrap();
    assert!(enc.len() < zeros.len() / 4);
    assert_eq!(decode_tensor(&enc).unwrap(), zeros);

    let weights = synth_bf16_weights(128, 128, 0x1234_5678);
    let wspec = TensorSpec::matrix(TensorDtype::Bf16, 128, 128);
    let wopts = EncodeOptions {
        codec_mode: CodecMode::ExpMantSplit,
        tile_m: 64,
        tile_k: 64,
        ..EncodeOptions::default()
    };
    let wenc = encode_tensor(&wspec, &weights, &wopts).unwrap();
    // Synthetic BF16 weights with concentrated exponents compress well below 72%.
    assert!(
        wenc.len() * 100 <= weights.len() * 72,
        "ratio too large: {} / {}",
        wenc.len(),
        weights.len()
    );
    let mut tile_buf = vec![0u8; 64 * 64 * 2];
    for t in 0..4u32 {
        let written = decode_tile_into(&wenc, t, &mut tile_buf).unwrap();
        let expected = extract_tile_raw(&wspec, &weights, 64, 64, t).unwrap();
        assert_eq!(&tile_buf[..written], expected.as_slice());
    }

    // Skewed FP8_E4M3 achieves >= 15% savings.
    let fp8 = synth_fp8_e4m3(128, 128, 0xABCD);
    let fspec = TensorSpec::matrix(TensorDtype::Fp8E4M3, 128, 128);
    let fenc = encode_tensor(&fspec, &fp8, &wopts).unwrap();
    assert!(
        fenc.len() * 100 <= fp8.len() * 85,
        "fp8 ratio too large: {} / {}",
        fenc.len(),
        fp8.len()
    );
    assert_eq!(decode_tensor(&fenc).unwrap(), fp8);
}

#[test]
fn rank4_batch_and_mxcode_container_padding() {
    let spec = TensorSpec {
        dtype: TensorDtype::Bf16,
        rank: 4,
        dims: [2, 3, 16, 16],
        has_aux_scales: false,
    };
    let raw = synth_bf16_weights(2 * 3 * 16, 16, 99);
    let opts = EncodeOptions {
        codec_mode: CodecMode::ExpMantSplit,
        tile_m: 8,
        tile_k: 8,
        ..EncodeOptions::default()
    };
    let enc = encode_tensor(&spec, &raw, &opts).unwrap();
    assert_eq!(decode_tensor(&enc).unwrap(), raw);

    // MXCode container pads table_end (64 + 16 + 1 = 81) by 15 zero bytes to payload_start = 96.
    let mspec = TensorSpec {
        dtype: TensorDtype::Mxfp4E2M1,
        rank: 2,
        dims: [1, 1, 128, 128],
        has_aux_scales: true,
    };
    let mraw = synth_mxfp4_with_scales(128, 128, 77);
    let mopts = EncodeOptions {
        codec_mode: CodecMode::MxCodeVq,
        ..EncodeOptions::default()
    };
    let menc = encode_tensor(&mspec, &mraw, &mopts).unwrap();
    assert_eq!(decode_tensor(&menc).unwrap(), mraw);
    let hdr = read_header(&menc).unwrap();
    assert_eq!(
        hdr.table_start().unwrap(),
        HEADER_BYTES + TILE_INDEX_ENTRY_BYTES
    );
    assert_eq!(hdr.table_len, 1);
    assert_eq!(hdr.table_end().unwrap(), 81);
    assert_eq!(hdr.alignment_pad_len().unwrap(), 15);
    assert_eq!(hdr.payload_start().unwrap(), 96);
    assert!(menc[81..96].iter().all(|&b| b == 0));
    let mut bad_pad = menc.clone();
    bad_pad[85] = 1;
    assert_eq!(decode_tensor(&bad_pad), Err(TensorError::NonZeroReserved));
}

#[test]
fn adversarial_header_and_tile_rejections() {
    let spec = TensorSpec::matrix(TensorDtype::Bf16, 16, 16);
    let raw = synth_bf16_weights(16, 16, 5);
    let opts = EncodeOptions {
        tile_m: 8,
        tile_k: 8,
        ..EncodeOptions::default()
    };
    let good = encode_tensor(&spec, &raw, &opts).unwrap();

    // Corrupt header CRC32C.
    let mut bad = good.clone();
    bad[10] ^= 0xFF;
    assert_eq!(decode_tensor(&bad), Err(TensorError::HeaderCrcMismatch));

    // Corrupt tile payload CRC32C.
    let mut bad_tile = good.clone();
    let last = bad_tile.len() - 1;
    bad_tile[last] ^= 0x01;
    assert_eq!(
        decode_tensor(&bad_tile),
        Err(TensorError::TileCrcMismatch(3))
    );

    // Truncated container.
    assert_eq!(
        decode_tensor(&good[..good.len() - 1]),
        Err(TensorError::Truncated)
    );

    // Invalid rank 0 and rank 5.
    let bad_rank = TensorSpec {
        dtype: TensorDtype::Bf16,
        rank: 0,
        dims: [1, 1, 16, 16],
        has_aux_scales: false,
    };
    assert_eq!(
        bad_rank.validate_and_raw_len(),
        Err(TensorError::InvalidShape)
    );
    let bad_rank5 = TensorSpec {
        rank: 5,
        ..bad_rank
    };
    assert_eq!(
        bad_rank5.validate_and_raw_len(),
        Err(TensorError::InvalidShape)
    );

    // Allocation bomb checks (recompute CRC to test structural guard).
    let mut hdr = read_header(&good).unwrap();
    hdr.raw_byte_len = MAX_RAW_BYTES + 1;
    assert_eq!(hdr.validate(), Err(TensorError::LengthMismatch));
    hdr.table_len = MAX_TABLE_BYTES + 1;
    hdr.raw_byte_len = raw.len() as u64;
    assert_eq!(hdr.validate(), Err(TensorError::LimitExceeded));
}

fn with_header(data: &[u8], change: impl FnOnce(&mut sub_tensorpack_core::StnHeader)) -> Vec<u8> {
    let mut h = read_header(data).unwrap();
    change(&mut h);
    let mut bad = data.to_vec();
    h.encode((&mut bad[..HEADER_BYTES]).try_into().unwrap());
    bad
}

#[test]
fn turbo_checks_geometry_and_budget_before_allocating() {
    let spec = TensorSpec::matrix(TensorDtype::Fp32, 4, 96);
    let opts = EncodeOptions {
        codec_mode: CodecMode::FastTurboKv,
        ..Default::default()
    };
    let enc = encode_tensor(&spec, &[0; 1536], &opts).unwrap();
    for bad in [
        with_header(&enc, |h| h.raw_byte_len = 1),
        with_header(&enc, |h| {
            h.dtype = TensorDtype::Int8;
            h.raw_byte_len = 384;
        }),
        with_header(&enc, |h| h.tile_count = 3),
        with_header(&enc, |h| {
            h.tile_m = 2;
            h.tile_count = 2;
        }),
        with_header(&enc, |h| {
            h.tile_k = 48;
            h.tile_count = 8;
        }),
        with_header(&enc, |h| {
            h.tile_count = 4194304;
            h.dims[3] = 1048576;
        }),
        with_header(&enc, |h| {
            h.rank = 4;
            h.dims = [u32::MAX; 4];
        }),
        with_header(&enc, |h| {
            h.dims[2] = 4194304;
            h.dims[3] = 4096;
            h.tile_count = 4194304;
            h.tile_k = 4096;
            h.raw_byte_len = 1 << 36;
        }),
        with_header(&enc, |h| h.table_len = 8),
        with_header(&enc, |h| h.payload_byte_len -= 1),
    ] {
        assert!(decode_tensor(&bad).is_err());
    }
    let mut bad = enc.clone();
    bad[72..76].copy_from_slice(&1u32.to_le_bytes());
    assert!(decode_tensor(&bad).is_err());
    let mut bad = enc.clone();
    bad[128] = 4;
    assert!(decode_tensor(&bad).is_err());
}

#[test]
fn mxcode_rejects_partial_or_inconsistent_qblocks() {
    let spec = TensorSpec {
        dtype: TensorDtype::Mxfp4E2M1,
        rank: 2,
        dims: [1, 1, 128, 128],
        has_aux_scales: true,
    };
    let opts = EncodeOptions {
        codec_mode: CodecMode::MxCodeVq,
        ..Default::default()
    };
    let enc = encode_tensor(&spec, &[0; 8704], &opts).unwrap();
    for bad in [
        with_header(&enc, |h| {
            h.dims[2] = 192;
            h.tile_count = 2;
            h.raw_byte_len = 13056;
        }),
        with_header(&enc, |h| {
            h.flags &= !1;
            h.raw_byte_len = 8192;
        }),
        with_header(&enc, |h| {
            h.tile_k = 64;
            h.tile_count = 2;
        }),
        with_header(&enc, |h| {
            h.dims[3] = 64;
            h.raw_byte_len = 4352;
        }),
        with_header(&enc, |h| h.tile_m = 0),
        with_header(&enc, |h| h.tile_k = 0),
    ] {
        assert!(sub_tensorpack_core::StnHeader::decode(&bad).is_err());
    }
    let mut bad = enc.clone();
    bad[80] = 2;
    assert!(decode_tensor(&bad).is_err());
}

#[test]
fn tile_allocation_is_bounded_and_tables_are_exact() {
    use sub_tensorpack_core::decode_tile;
    let spec = TensorSpec::matrix(TensorDtype::Int8, 65, 65);
    let opts = EncodeOptions {
        codec_mode: CodecMode::LosslessRansTile,
        ..Default::default()
    };
    let enc = encode_tensor(&spec, &[9; 4225], &opts).unwrap();
    assert_eq!(decode_tile(&enc, 3).unwrap(), [9]);
    assert_eq!(decode_tile(&enc, 4), Err(TensorError::TileOutOfRange(4)));
    assert!(decode_tensor(&with_header(&enc, |h| h.table_len = 511)).is_err());
    let bad = with_header(&enc, |h| {
        h.dims = [1, 1, 65535, 65535];
        h.tile_m = 65535;
        h.tile_k = 65535;
        h.tile_count = 1;
        h.raw_byte_len = 65535 * 65535u64;
    });
    assert_eq!(decode_tile(&bad, 0), Err(TensorError::LimitExceeded));
}

#[test]
fn decode_budgets_reject_large_declared_tensor_before_allocation() {
    let spec = TensorSpec::matrix(TensorDtype::Int8, 1, 1);
    let opts = EncodeOptions {
        codec_mode: CodecMode::LosslessRansTile,
        ..EncodeOptions::default()
    };
    let enc = encode_tensor(&spec, &[9], &opts).unwrap();
    let declared = 1024 * 65535u64;
    let crafted = with_header(&enc, |h| {
        h.dims = [1, 1, 1024, 65535];
        h.tile_m = 1024;
        h.tile_k = 65535;
        h.raw_byte_len = declared;
    });
    assert!(read_header(&crafted).is_ok());

    let per_tensor = DecodeLimits {
        max_tensor_bytes: 1024,
        max_total_output_bytes: declared,
    };
    assert_eq!(
        decode_with_limits(&crafted, &per_tensor),
        Err(TensorError::OutputBudgetExceeded {
            requested: declared,
            limit: 1024,
        })
    );

    let total = DecodeLimits {
        max_tensor_bytes: declared,
        max_total_output_bytes: 1024,
    };
    assert_eq!(
        decode_with_limits(&crafted, &total),
        Err(TensorError::OutputBudgetExceeded {
            requested: declared,
            limit: 1024,
        })
    );
}
