//! `sub-tensorpack-core`: `#![no_std]` + `alloc` codec for neural-network weight tensors,
//! checkpoints, and KV caches using the `STN1` container format.

#![no_std]
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]
#![cfg_attr(feature = "simd", deny(unsafe_op_in_unsafe_fn))]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod codec;
pub mod crc32c;
pub mod error;
pub mod format;
pub mod mxcode;
pub mod plane;
pub mod rans;
pub mod simd;
pub mod synth;
pub mod turboquant;

pub use codec::{
    decode_tensor, decode_tile, decode_tile_into, decode_with_limits, encode_tensor,
    extract_tile_raw, read_header, read_tile_entry, DecodeLimits, EncodeOptions,
};
pub use crc32c::{crc32c, crc32c_update};
pub use error::TensorError;
pub use format::{
    CodecMode, StnHeader, TensorDtype, TensorSpec, TileIndexEntry, FLAG_GEMM_TILED,
    FLAG_HAS_AUX_SCALES, FLAG_HAS_LUT_BLOB, FLAG_POSTSCALE, FLAG_PRESCALE, FLAG_PRESCALE_PLUS,
    HEADER_BYTES, MAX_RAW_BYTES, MAX_TABLE_BYTES, MAX_TILES, MAX_TILE_PAYLOAD_BYTES, STN1_MAGIC,
    STN1_VERSION, TILE_INDEX_ENTRY_BYTES,
};
pub use mxcode::{
    compress_scales_prescale_plus, decompress_scales_prescale_plus, mxcode_flags,
    pack_mxcode_qblock, prescale_plus_bytes, unpack_mxcode_qblock, MxCodeCfg, MMA_T4_PERM,
    MXCODE_CODEBOOK_BYTES, MXCODE_CODEBOOK_LEN, MXCODE_POSTSCALE_BYTES, MXCODE_QB_COLS,
    MXCODE_ROW_DATA_BYTES, MXCODE_ROW_SCALE_BYTES,
};
pub use plane::{join_planes, plane_count_for, plane_lengths, split_planes};
pub use rans::{
    decode_block, encode_block, encode_block_vec, RansTable, FREQ_TABLE_BYTES, PROB_SCALE, RANS_L,
    RANS_LANES, SCALE_BITS, TILE_TAG_CONST, TILE_TAG_RANS4, TILE_TAG_RAW,
};
pub use turboquant::{
    fast_turboquant_decode, fast_turboquant_encode, fast_turboquant_encode_vec,
    fast_turboquant_encoded_len, fwht_inplace,
};
