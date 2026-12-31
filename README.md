# SubTensorPack

Pure-Rust `#![no_std]` + `alloc` codec for neural-network weight tensors, checkpoints, and key-value (KV) caches using the `STN1` container format.

## Modes

- **Mode 0 (`LOSSLESS_RANS_TILE`):** GEMM-aligned tile-level 4-way interleaved 32-bit rANS lossless compression (`RANS_L = 1 << 23`, 12-bit normalized CDF table).
- **Mode 1 (`EXP_MANT_SPLIT`):** Bit-exact exponent-mantissa plane split for `BF16`, `FP16`, `FP8_E4M3`, `FP8_E5M2`, `MXFP4_E2M1`, `INT4`, `INT8`, and `FP32`.
- **Mode 2 (`MXCODE_VQ`):** Exact OCP MXFP4 storage in complete 128-column QBlocks (`PreScale128`, `PreScale64`, `PreScale32`, `PostScale128`, `PostScale64`, plus `PreScale+` scale compression) with direct `u16` codebook reconstruction. The tile length identifies a raw escape when more than 256 vectors, varying PostScale scales or more than 16 PreScale+ scales prevent exact reconstruction. PreScale+ stores 16 scale bytes followed by packed 4-bit indices for compressed tiles. The standalone `pack_mxcode_qblock` API permits lossy quantization.
- **Mode 3 (`FAST_TURBO_KV`):** Lossy FP32 online KV and embedding quantization using SplitMix Rademacher signs, an addition/subtraction-only Fast Walsh-Hadamard Transform (FWHT), and scalar Lloyd-Max centroids (`1`, `2`, or `4` bits per coordinate). Each tile holds one finite vector of up to 65535 coordinates.

## Workspace Crates

- `crates/sub-tensorpack-core`: `#![no_std]` + `alloc` core codecs (`#![forbid(unsafe_code)]` by default, optional `std` and `simd` features).
- `crates/sub-tensorpack-wgpu`: portable WGSL compute decode shaders validated under `naga::valid::Capabilities::empty()`.
- `crates/sub-tensorpack-cli`: `sub-tensorpack` CLI (`pack`, `unpack`, `info`, `verify`, `bench`).
- `crates/sub-tensorpack-ffi`: C99 FFI (`libsub_tensorpack.so.0`, `sub_tensorpack.h`, `sub-tensorpack.pc`).
- `crates/sub-tensorpack-wasm`: `wasm-bindgen` bindings for `wasm32-unknown-unknown`.

## Acceleration and benchmarks

Rust 1.89 or newer is required for stable AVX-512 intrinsics. The CLI enables
`std` and `simd` by default. On x86-64, runtime dispatch selects SSE2, SSE4.1,
SSE4.2 with optional PCLMULQDQ, AVX2, AVX-512 and GFNI per kernel. Without
`std`, the target features determine dispatch. AArch64 uses NEON with optional
CRC instructions. WASM uses SIMD128 when enabled. The scalar core forbids unsafe code.

Run `sub-tensorpack bench --json` for all workloads. Add `--baseline` for the
v0.1.0 workload and metric set. GB/s counts raw bytes. The MX unpack case
uses one repeated vector and the separate pack case uses diverse vectors.
The 4-bit Turbo case reports mean squared error per coordinate.

GPU upload verifies each tile CRC and validates entropy streams on the CPU
before asynchronous dispatch. GPU decode accepts equal-sized Mode 0 tiles.
Set `STN_TEST_VULKAN=1` to run the GPU read-back test on a fallback Vulkan adapter.

## Build and Test

```sh
cargo test --locked --workspace
cargo check --locked --no-default-features -p sub-tensorpack-core --target x86_64-unknown-none
cargo check --locked -p sub-tensorpack-wasm --target wasm32-unknown-unknown
cargo check --locked -p sub-tensorpack-wgpu --target wasm32-unknown-unknown
```

## License

Source-available under the MIT + No Capture License (`MITNC-1.1`, `SPDX-License-Identifier: LicenseRef-MITNC-1.1`). See [LICENSE](LICENSE).
