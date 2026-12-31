# SubTensorPack

Pure-Rust `#![no_std]` + `alloc` codec for neural-network weight tensors, checkpoints, and key-value (KV) caches using the `STN1` container format.

## Modes

- **Mode 0 (`LOSSLESS_RANS_TILE`):** GEMM-aligned tile-level 4-way interleaved 32-bit rANS lossless compression (`RANS_L = 1 << 23`, 12-bit normalized CDF table).
- **Mode 1 (`EXP_MANT_SPLIT`):** Bit-exact exponent-mantissa plane split for `BF16`, `FP16`, `FP8_E4M3`, `FP8_E5M2`, `MXFP4_E2M1`, `INT4`, `INT8`, and `FP32`.
- **Mode 2 (`MXCODE_VQ`):** Vector quantization to native OCP MXFP4 QBlocks (`PreScale128`, `PreScale64`, `PreScale32`, `PostScale128`, `PostScale64`, plus `PreScale+` scale compression) with direct `u16` codebook reconstruction.
- **Mode 3 (`FAST_TURBO_KV`):** Multiplier-free online KV and embedding quantization using SplitMix Rademacher signs, an addition/subtraction-only Fast Walsh-Hadamard Transform (FWHT), and scalar Lloyd-Max centroids (`1`, `2`, or `4` bits per coordinate).

## Workspace Crates

- `crates/sub-tensorpack-core`: `#![no_std]` + `alloc` core codecs (`#![forbid(unsafe_code)]` by default, optional `std` and `simd` features).
- `crates/sub-tensorpack-wgpu`: portable WGSL compute decode shaders validated under `naga::valid::Capabilities::empty()`.
- `crates/sub-tensorpack-cli`: `sub-tensorpack` CLI (`pack`, `unpack`, `info`, `verify`, `bench`).
- `crates/sub-tensorpack-ffi`: C99 FFI (`libsub_tensorpack.so.0`, `sub_tensorpack.h`, `sub-tensorpack.pc`).
- `crates/sub-tensorpack-wasm`: `wasm-bindgen` bindings for `wasm32-unknown-unknown`.

## Build and Test

```sh
cargo test --locked --workspace
cargo check --locked --no-default-features -p sub-tensorpack-core --target x86_64-unknown-none
cargo check --locked -p sub-tensorpack-wasm --target wasm32-unknown-unknown
cargo check --locked -p sub-tensorpack-wgpu --target wasm32-unknown-unknown
```

## License

Source-available under the MIT + No Capture License (`MITNC-1.1`, `SPDX-License-Identifier: LicenseRef-MITNC-1.1`). See [LICENSE](LICENSE).
