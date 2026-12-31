//! Command-line tool for `SubTensorPack` (`pack`, `unpack`, `info`, `verify`, `bench`).

use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use sub_tensorpack_core::{
    decode_tensor, encode_tensor, pack_mxcode_qblock, read_header,
    synth::{synth_bf16_weights, synth_f32_embeddings, synth_fp8_e4m3, synth_mxfp4_with_scales},
    unpack_mxcode_qblock, CodecMode, EncodeOptions, MxCodeCfg, RansTable, TensorDtype, TensorSpec,
};

fn usage() {
    eprintln!(
        "Usage:
  sub-tensorpack pack --synthetic [--mode rans|split|mxcode|turbo] [--rows N] [--cols N] --output FILE
  sub-tensorpack pack --input RAW --dtype bf16|fp16|fp8e4m3|fp8e5m2|int8|fp32 --rows N --cols N [--mode rans|split] --output FILE
  sub-tensorpack unpack --input FILE --output RAW
  sub-tensorpack info --input FILE [--json]
  sub-tensorpack verify --input FILE
  sub-tensorpack bench [--json]"
    );
}

fn parse_flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == name {
            return Some(args[i + 1].as_str());
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn parse_mode(s: &str) -> Result<CodecMode, String> {
    match s {
        "rans" => Ok(CodecMode::LosslessRansTile),
        "split" => Ok(CodecMode::ExpMantSplit),
        "mxcode" => Ok(CodecMode::MxCodeVq),
        "turbo" => Ok(CodecMode::FastTurboKv),
        _ => Err(format!("unknown mode: {s}")),
    }
}

fn parse_dtype(s: &str) -> Result<TensorDtype, String> {
    match s {
        "bf16" => Ok(TensorDtype::Bf16),
        "fp16" => Ok(TensorDtype::Fp16),
        "fp8e4m3" => Ok(TensorDtype::Fp8E4M3),
        "fp8e5m2" => Ok(TensorDtype::Fp8E5M2),
        "int8" => Ok(TensorDtype::Int8),
        "fp32" => Ok(TensorDtype::Fp32),
        _ => Err(format!("unsupported dtype: {s}")),
    }
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    let out_path = parse_flag(args, "--output").ok_or("missing --output")?;
    let mode = parse_mode(parse_flag(args, "--mode").unwrap_or("split"))?;
    let rows: u32 = parse_flag(args, "--rows")
        .unwrap_or("128")
        .parse()
        .map_err(|_| "invalid --rows")?;
    let cols: u32 = parse_flag(args, "--cols")
        .unwrap_or("128")
        .parse()
        .map_err(|_| "invalid --cols")?;

    let (spec, raw, opts) = if has_flag(args, "--synthetic") {
        match mode {
            CodecMode::LosslessRansTile | CodecMode::ExpMantSplit => {
                let spec = TensorSpec::matrix(TensorDtype::Bf16, rows, cols);
                spec.validate_and_raw_len().map_err(|e| e.to_string())?;
                let raw = synth_bf16_weights(rows as usize, cols as usize, 0x5A17_0001);
                let opts = EncodeOptions {
                    codec_mode: mode,
                    tile_m: rows.min(64) as u16,
                    tile_k: cols.min(64) as u16,
                    ..EncodeOptions::default()
                };
                (spec, raw, opts)
            }
            CodecMode::MxCodeVq => {
                if !rows.is_multiple_of(128) || !cols.is_multiple_of(128) {
                    return Err("MXCode requires multiples of 128".into());
                }
                let (r, c) = (rows, cols);
                let spec = TensorSpec {
                    dtype: TensorDtype::Mxfp4E2M1,
                    rank: 2,
                    dims: [1, 1, r, c],
                    has_aux_scales: true,
                };
                spec.validate_and_raw_len().map_err(|e| e.to_string())?;
                let raw = synth_mxfp4_with_scales(r as usize, c as usize, 0x5A17_0002);
                let opts = EncodeOptions {
                    codec_mode: CodecMode::MxCodeVq,
                    mxcode_cfg: MxCodeCfg::PreScale128,
                    ..EncodeOptions::default()
                };
                (spec, raw, opts)
            }
            CodecMode::FastTurboKv => {
                let spec = TensorSpec::matrix(TensorDtype::Fp32, rows, cols);
                spec.validate_and_raw_len().map_err(|e| e.to_string())?;
                let raw = synth_f32_embeddings(rows as usize, cols as usize, 0x5A17_0003);
                let opts = EncodeOptions {
                    codec_mode: CodecMode::FastTurboKv,
                    turbo_bits: 2,
                    ..EncodeOptions::default()
                };
                (spec, raw, opts)
            }
        }
    } else {
        let in_path = parse_flag(args, "--input").ok_or("missing --input or --synthetic")?;
        let dtype = parse_dtype(parse_flag(args, "--dtype").unwrap_or("bf16"))?;
        let raw = fs::read(in_path).map_err(|e| format!("read {in_path}: {e}"))?;
        let spec = TensorSpec::matrix(dtype, rows, cols);
        let opts = EncodeOptions {
            codec_mode: mode,
            tile_m: rows.min(64) as u16,
            tile_k: cols.min(64) as u16,
            ..EncodeOptions::default()
        };
        (spec, raw, opts)
    };

    let encoded = encode_tensor(&spec, &raw, &opts).map_err(|e| e.to_string())?;
    fs::write(out_path, &encoded).map_err(|e| format!("write {out_path}: {e}"))?;
    println!(
        "packed {} bytes -> {} bytes ({:.2}x)",
        raw.len(),
        encoded.len(),
        (raw.len() as f64) / (encoded.len().max(1) as f64)
    );
    Ok(())
}

fn cmd_unpack(args: &[String]) -> Result<(), String> {
    let in_path = parse_flag(args, "--input").ok_or("missing --input")?;
    let out_path = parse_flag(args, "--output").ok_or("missing --output")?;
    let stn = fs::read(in_path).map_err(|e| format!("read {in_path}: {e}"))?;
    let raw = decode_tensor(&stn).map_err(|e| e.to_string())?;
    fs::write(out_path, &raw).map_err(|e| format!("write {out_path}: {e}"))?;
    println!("unpacked {} bytes -> {} bytes", stn.len(), raw.len());
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let in_path = parse_flag(args, "--input").ok_or("missing --input")?;
    let stn = fs::read(in_path).map_err(|e| format!("read {in_path}: {e}"))?;
    let hdr = read_header(&stn).map_err(|e| e.to_string())?;
    if has_flag(args, "--json") {
        println!(
            "{{\"magic\":\"STN1\",\"version\":{},\"mode\":{},\"dtype\":{},\"rank\":{},\"dims\":[{},{},{},{}],\"tile_m\":{},\"tile_k\":{},\"tile_count\":{},\"table_len\":{},\"raw_byte_len\":{},\"payload_byte_len\":{}}}",
            hdr.version,
            hdr.codec_mode as u8,
            hdr.dtype as u8,
            hdr.rank,
            hdr.dims[0],
            hdr.dims[1],
            hdr.dims[2],
            hdr.dims[3],
            hdr.tile_m,
            hdr.tile_k,
            hdr.tile_count,
            hdr.table_len,
            hdr.raw_byte_len,
            hdr.payload_byte_len
        );
    } else {
        println!("STN1 v{}", hdr.version);
        println!("  mode:             {:?}", hdr.codec_mode);
        println!("  dtype:            {:?}", hdr.dtype);
        println!("  dims:             {:?} (rank {})", hdr.dims, hdr.rank);
        println!(
            "  tiles:            {} ({}x{})",
            hdr.tile_count, hdr.tile_m, hdr.tile_k
        );
        println!("  table_len:        {} B", hdr.table_len);
        println!("  raw_byte_len:     {} B", hdr.raw_byte_len);
        println!("  payload_byte_len: {} B", hdr.payload_byte_len);
    }
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    let in_path = parse_flag(args, "--input").ok_or("missing --input")?;
    let stn = fs::read(in_path).map_err(|e| format!("read {in_path}: {e}"))?;
    let decoded = decode_tensor(&stn).map_err(|e| e.to_string())?;
    println!("verify OK: {} raw bytes verified", decoded.len());
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let rows = 512usize;
    let cols = 512usize;
    let bf16 = synth_bf16_weights(rows, cols, 0xBEEF_0001);
    let spec = TensorSpec::matrix(TensorDtype::Bf16, rows as u32, cols as u32);
    let opts = EncodeOptions {
        codec_mode: CodecMode::ExpMantSplit,
        tile_m: 64,
        tile_k: 64,
        ..EncodeOptions::default()
    };
    let mut counts = [0u64; 256];
    for &b in &bf16 {
        counts[b as usize] += 1;
    }
    let ent = RansTable::shannon_entropy_bpb(&counts);
    let t0 = Instant::now();
    let enc = encode_tensor(&spec, &bf16, &opts).map_err(|e| e.to_string())?;
    let enc_s = t0.elapsed().as_secs_f64();

    let iters = 8u32;
    let t1 = Instant::now();
    let mut acc = 0usize;
    for _ in 0..iters {
        let dec = decode_tensor(&enc).map_err(|e| e.to_string())?;
        acc ^= dec.len();
    }
    let dec_s = t1.elapsed().as_secs_f64();
    let dec_gb_s = ((bf16.len() * iters as usize) as f64) / dec_s / 1e9;
    let ratio_pct = (enc.len() as f64) * 100.0 / (bf16.len() as f64);

    let fp8 = synth_fp8_e4m3(rows, cols, 0xBEEF_0002);
    let fspec = TensorSpec::matrix(TensorDtype::Fp8E4M3, rows as u32, cols as u32);
    let fenc = encode_tensor(&fspec, &fp8, &opts).map_err(|e| e.to_string())?;
    let fp8_pct = (fenc.len() as f64) * 100.0 / (fp8.len() as f64);

    let mx_cfg = MxCodeCfg::PreScale128;
    let mx_data = vec![0x23u8; mx_cfg.data_bytes()];
    let mx_scales = vec![125u8; mx_cfg.scale_bytes()];
    let mut qb = vec![0u8; mx_cfg.qb_stride()];
    pack_mxcode_qblock(&mx_data, &mx_scales, mx_cfg, &mut qb).map_err(|e| e.to_string())?;
    let mut out_d = vec![0u8; mx_cfg.data_bytes()];
    let mut out_s = vec![0u8; mx_cfg.scale_bytes()];
    let mx_iters = 512usize;
    let t2 = Instant::now();
    for _ in 0..mx_iters {
        unpack_mxcode_qblock(&qb, mx_cfg, &mut out_d, &mut out_s).map_err(|e| e.to_string())?;
    }
    let mx_s = t2.elapsed().as_secs_f64();
    let mx_gb_s = (((out_d.len() + out_s.len()) * mx_iters) as f64) / mx_s / 1e9;

    if has_flag(args, "--json") {
        println!(
            "{{\"bf16_ratio_pct\":{ratio_pct:.2},\"bf16_entropy_bpb\":{ent:.3},\"bf16_enc_ms\":{:.2},\"bf16_dec_gb_s\":{dec_gb_s:.3},\"fp8_ratio_pct\":{fp8_pct:.2},\"mxcode_unpack_gb_s\":{mx_gb_s:.3},\"check\":{acc}}}",
            enc_s * 1000.0
        );
    } else {
        println!("bf16 split: {ratio_pct:.2}% raw (H0={ent:.3} bpb), enc {:.2} ms, dec {dec_gb_s:.3} GB/s", enc_s * 1000.0);
        println!("fp8  split: {fp8_pct:.2}% raw");
        println!("mxcode unpack (PRESCALE_128): {mx_gb_s:.3} GB/s");
        #[cfg(feature = "gpu")]
        println!(
            "gpu shaders compiled: {}",
            sub_tensorpack_wgpu::SHADER_MODULES.len()
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(|s| s.as_str()) else {
        usage();
        return ExitCode::from(2);
    };
    let rest = &args[1..];
    let res = match cmd {
        "pack" => cmd_pack(rest),
        "unpack" => cmd_unpack(rest),
        "info" => cmd_info(rest),
        "verify" => cmd_verify(rest),
        "bench" => cmd_bench(rest),
        "-h" | "--help" => {
            usage();
            return ExitCode::SUCCESS;
        }
        _ => {
            usage();
            return ExitCode::from(2);
        }
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
