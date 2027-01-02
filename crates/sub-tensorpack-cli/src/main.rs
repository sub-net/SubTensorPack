//! Command-line tool for `SubTensorPack` (`pack`, `unpack`, `info`, `verify`, `bench`).

use std::env;
use std::ffi::OsString;
use std::fs;
use std::hint::black_box;
use std::io::{Read, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const MAX_CLI_INPUT_BYTES: usize = 1024 * 1024 * 1024;

fn read_bounded(path: &str, limit: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    let max_read = (limit as u64).saturating_add(1);
    fs::File::open(path)
        .and_then(|f| f.take(max_read).read_to_end(&mut bytes))
        .map_err(|e| format!("read {path}: {e}"))?;
    if bytes.len() > limit {
        return Err(format!("input too large (exceeds {limit} bytes)"));
    }
    Ok(bytes)
}

fn write_atomic(path: &str, bytes: &[u8]) -> Result<(), String> {
    let dest = Path::new(path);
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = dest
        .file_name()
        .ok_or_else(|| format!("invalid output path: {path}"))?;
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut tmp_path = None;
    let mut file = None;
    for attempt in 0..16u32 {
        let mut tmp_name = OsString::from(".");
        tmp_name.push(name);
        tmp_name.push(format!(".{pid}.{nanos}.{attempt}.tmp"));
        let candidate = parent.join(tmp_name);
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => {
                tmp_path = Some(candidate);
                file = Some(f);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create temp file for {path}: {e}")),
        }
    }
    let tmp = tmp_path.ok_or_else(|| format!("could not create unique temp file for {path}"))?;
    let mut f = file.ok_or_else(|| format!("could not open temp file for {path}"))?;
    let io_res = f.write_all(bytes).and_then(|()| f.sync_all());
    drop(f);
    if let Err(e) = io_res.and_then(|()| fs::rename(&tmp, dest)) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write {path}: {e}"));
    }
    Ok(())
}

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
  sub-tensorpack bench [--json] [--baseline]"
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
                if cols > u16::MAX as u32 || rows > sub_tensorpack_core::MAX_TILES {
                    return Err("Turbo vector geometry exceeds STN1 limits".into());
                }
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
        let raw = read_bounded(in_path, MAX_CLI_INPUT_BYTES)?;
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
    write_atomic(out_path, &encoded)?;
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
    let stn = read_bounded(in_path, MAX_CLI_INPUT_BYTES)?;
    let raw = decode_tensor(&stn).map_err(|e| e.to_string())?;
    write_atomic(out_path, &raw)?;
    println!("unpacked {} bytes -> {} bytes", stn.len(), raw.len());
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let in_path = parse_flag(args, "--input").ok_or("missing --input")?;
    let stn = read_bounded(in_path, MAX_CLI_INPUT_BYTES)?;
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
    let stn = read_bounded(in_path, MAX_CLI_INPUT_BYTES)?;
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
        acc ^= black_box(dec.as_slice()).len();
    }
    let dec_s = t1.elapsed().as_secs_f64();
    let dec_gb_s = ((bf16.len() * iters as usize) as f64) / dec_s / 1e9;
    let ratio_pct = (enc.len() as f64) * 100.0 / (bf16.len() as f64);

    let fp8 = synth_fp8_e4m3(rows, cols, 0xBEEF_0002);
    let fspec = TensorSpec::matrix(TensorDtype::Fp8E4M3, rows as u32, cols as u32);
    let fp8_start = Instant::now();
    let fenc = encode_tensor(&fspec, &fp8, &opts).map_err(|e| e.to_string())?;
    let fp8_enc_ms = fp8_start.elapsed().as_secs_f64() * 1000.;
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
        unpack_mxcode_qblock(black_box(&qb), mx_cfg, &mut out_d, &mut out_s)
            .map_err(|e| e.to_string())?;
        black_box((&out_d, &out_s));
    }
    let mx_s = t2.elapsed().as_secs_f64();
    let mx_gb_s = (((out_d.len() + out_s.len()) * mx_iters) as f64) / mx_s / 1e9;

    let mut metrics = vec![
        ("bf16_ratio_pct", format!("{ratio_pct:.2}")),
        ("bf16_entropy_bpb", format!("{ent:.3}")),
        ("bf16_enc_ms", format!("{:.2}", enc_s * 1000.)),
        ("bf16_dec_gb_s", format!("{dec_gb_s:.3}")),
        ("fp8_ratio_pct", format!("{fp8_pct:.2}")),
        ("mxcode_unpack_gb_s", format!("{mx_gb_s:.3}")),
        ("check", acc.to_string()),
    ];
    if !has_flag(args, "--baseline") {
        let throughput = |n: usize, secs: f64| n as f64 / secs.max(1e-9) / 1e9;
        let mut record = |key: &'static str, value: f64| metrics.push((key, format!("{value:.6}")));
        record("fp8_enc_ms", fp8_enc_ms);
        let start = Instant::now();
        let decoded = decode_tensor(&fenc).map_err(|e| e.to_string())?;
        record(
            "fp8_dec_gb_s",
            throughput(fp8.len(), start.elapsed().as_secs_f64()),
        );
        if decoded != fp8 {
            return Err("FP8 round trip failed".into());
        }

        let fp16: Vec<u8> = bf16
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&pair| {
                let v = u16::from_le_bytes(pair);
                ((v & 0x8000) | ((((v >> 7) & 255) - 112) << 10) | ((v & 127) << 3)).to_le_bytes()
            })
            .collect();
        let turbo = synth_f32_embeddings(512, 128, 0xBB67);
        for (dt, mode, input, enc_key, dec_key) in [
            (
                TensorDtype::Fp16,
                CodecMode::ExpMantSplit,
                &fp16,
                "fp16_enc_ms",
                "fp16_dec_gb_s",
            ),
            (
                TensorDtype::Bf16,
                CodecMode::LosslessRansTile,
                &bf16,
                "rans_bf16_enc_ms",
                "rans_bf16_dec_gb_s",
            ),
            (
                TensorDtype::Fp32,
                CodecMode::FastTurboKv,
                &turbo,
                "turbo_enc_ms",
                "turbo_dec_gb_s",
            ),
        ] {
            let case = TensorSpec::matrix(dt, 512, if dt == TensorDtype::Fp32 { 128 } else { 512 });
            let opts = EncodeOptions {
                codec_mode: mode,
                turbo_bits: 4,
                ..opts
            };
            let start = Instant::now();
            let encoded = encode_tensor(&case, input, &opts).map_err(|e| e.to_string())?;
            record(enc_key, start.elapsed().as_secs_f64() * 1000.);
            let start = Instant::now();
            let decoded = decode_tensor(&encoded).map_err(|e| e.to_string())?;
            record(
                dec_key,
                throughput(input.len(), start.elapsed().as_secs_f64()),
            );
            if mode == CodecMode::FastTurboKv {
                let mse = input
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(decoded.as_chunks::<4>().0)
                    .map(|(&a, &b)| {
                        let delta = f64::from(f32::from_le_bytes(a) - f32::from_le_bytes(b));
                        delta * delta
                    })
                    .sum::<f64>()
                    / (input.len() / 4) as f64;
                if !mse.is_finite() || mse > 0.05 {
                    return Err("TurboQuant MSE exceeded 0.05".into());
                }
                record("turbo_mse", mse);
            } else if decoded != *input {
                return Err(format!("{mode:?} round trip failed"));
            }
        }
        let diverse = synth_mxfp4_with_scales(128, 128, 123);
        let (data, scales) = diverse.split_at(mx_cfg.data_bytes());
        let start = Instant::now();
        pack_mxcode_qblock(data, scales, mx_cfg, &mut qb).map_err(|e| e.to_string())?;
        black_box(&qb);
        record("mxcode_pack_ms", start.elapsed().as_secs_f64() * 1000.);
        let start = Instant::now();
        for _ in 0..32 {
            black_box(sub_tensorpack_core::crc32c(black_box(&bf16)));
        }
        record(
            "crc32c_gb_s",
            throughput(32 * bf16.len(), start.elapsed().as_secs_f64()),
        );
        let start = Instant::now();
        for _ in 0..32 {
            let mut bins = [0; 256];
            sub_tensorpack_core::simd::histogram_u8(black_box(&bf16), &mut bins);
            black_box(bins);
        }
        record(
            "histogram_gb_s",
            throughput(32 * bf16.len(), start.elapsed().as_secs_f64()),
        );
        let mut vector: Vec<_> = turbo[..512]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v))
            .collect();
        let start = Instant::now();
        for _ in 0..1024 {
            sub_tensorpack_core::fwht_inplace(black_box(&mut vector));
            sub_tensorpack_core::fwht_inplace(black_box(&mut vector));
            for x in &mut vector {
                *x /= 128.;
            }
        }
        record(
            "fwht_gb_s",
            throughput(2048 * 512, start.elapsed().as_secs_f64()),
        );
    }
    if has_flag(args, "--json") {
        let fields = metrics
            .iter()
            .map(|(k, v)| format!(r#""{k}":{v}"#))
            .collect::<Vec<_>>()
            .join(",");
        println!("{{{fields}}}");
    } else {
        for (k, v) in metrics {
            println!("{k}  {v}");
        }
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
