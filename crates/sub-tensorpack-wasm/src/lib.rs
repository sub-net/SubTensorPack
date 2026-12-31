//! WebAssembly (`wasm-bindgen`) bindings for `SubTensorPack`.

use sub_tensorpack_core::{
    decode_tile, fast_turboquant_decode, fast_turboquant_encode, fast_turboquant_encoded_len,
    read_header,
};
use wasm_bindgen::prelude::*;

/// Return a JSON summary of an `STN1` container header.
#[wasm_bindgen]
pub fn inspect_header_json(stn: &[u8]) -> Result<String, JsValue> {
    let hdr = read_header(stn).map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(format!(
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
    ))
}

/// Decode one tile (`tile_idx`) from an `STN1` buffer.
#[wasm_bindgen]
pub fn decode_tile_u8(stn: &[u8], tile_idx: u32) -> Result<Vec<u8>, JsValue> {
    decode_tile(stn, tile_idx).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Encode and decode an `f32` vector with multiplier-free Fast-TurboQuant.
#[wasm_bindgen]
pub fn fast_turboquant_roundtrip(vec: &[f32], bits: u8, seed: u64) -> Result<Vec<f32>, JsValue> {
    let len = fast_turboquant_encoded_len(vec.len(), bits)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut enc = vec![0u8; len];
    fast_turboquant_encode(vec, bits, seed, &mut enc)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut out = vec![0.0f32; vec.len()];
    fast_turboquant_decode(&enc, vec.len(), bits, seed, &mut out)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sub_tensorpack_core::{encode_tensor, TensorDtype, TensorSpec};
    #[test]
    fn wasm_edge_tile_has_no_full_tensor_capacity() {
        let spec = TensorSpec::matrix(TensorDtype::Int8, 129, 129);
        let encoded = encode_tensor(&spec, &[7; 129 * 129], &Default::default()).unwrap();
        let tile = decode_tile_u8(&encoded, 8).unwrap();
        assert_eq!(tile, [7]);
        assert_eq!(tile.capacity(), 1);
    }
}
