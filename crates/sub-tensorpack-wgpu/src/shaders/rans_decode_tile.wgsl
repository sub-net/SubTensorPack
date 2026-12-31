// Baseline portable WGSL (Capabilities::empty(), u32-only, <= 5 storage buffers).
// Decodes one byte stream encoded with RAW (0), CONST (1), or RANS4 (2) per workgroup thread.

struct DecodeParams {
    tile_count: u32,
    raw_tile_bytes: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: DecodeParams;
// Packed tile index: (offset_bytes, len_bytes) pairs.
@group(0) @binding(1) var<storage, read> tile_index: array<u32>;
// Packed byte payload stored as little-endian u32 words.
@group(0) @binding(2) var<storage, read> payload_words: array<u32>;
// Packed CDF tables: freqs[0..256], cum[0..256], slot_to_sym[0..4096] as u32.
@group(0) @binding(3) var<storage, read> table_data: array<u32>;
// Output uncompressed bytes packed into little-endian u32 words (1 byte per u32 slot).
@group(0) @binding(4) var<storage, read_write> out_bytes: array<u32>;

fn read_byte(byte_off: u32) -> u32 {
    let w = payload_words[byte_off >> 2u];
    return (w >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn read_u32_le(byte_off: u32) -> u32 {
    let b0 = read_byte(byte_off);
    let b1 = read_byte(byte_off + 1u);
    let b2 = read_byte(byte_off + 2u);
    let b3 = read_byte(byte_off + 3u);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tile_idx = gid.x;
    if (tile_idx >= params.tile_count) {
        return;
    }

    // Host upload verifies CRC32C and complete streams. Reserve 256 as an
    // invalid byte if a binding violates that contract during dispatch.
    if (tile_idx >= arrayLength(&tile_index) / 2u || params.raw_tile_bytes == 0u ||
        tile_idx >= arrayLength(&out_bytes) / params.raw_tile_bytes) {return;}
    let base_off = tile_index[tile_idx * 2u];
    let dst_base = tile_idx * params.raw_tile_bytes;
    out_bytes[dst_base] = 256u;
    let size = tile_index[tile_idx * 2u + 1u];
    let capacity = arrayLength(&payload_words) * 4u;
    if (base_off >= capacity || size == 0u || size > capacity - base_off) {return;}
    let end = base_off + size;
    let tag = read_byte(base_off);

    if (tag == 0u && size - 1u == params.raw_tile_bytes) {
        for (var i: u32 = 0u; i < params.raw_tile_bytes; i = i + 1u) {
            out_bytes[dst_base + i] = read_byte(base_off + 1u + i);
        }
        return;
    }

    if (tag == 1u && size == 2u) {
        let val = read_byte(base_off + 1u);
        for (var i: u32 = 0u; i < params.raw_tile_bytes; i = i + 1u) {
            out_bytes[dst_base + i] = val;
        }
        return;
    }

    // RANS4: 4 interleaved 32-bit lanes, 12-bit scale, 8-bit renorm, RANS_L = 1 << 23.
    if (tag != 2u || size < 33u || arrayLength(&table_data) < 4608u) {return;}
    let rans_l: u32 = 8388608u;
    var states: array<u32, 4>;
    var lane_pos: array<u32, 4>;
    var lane_end: array<u32, 4>;

    var pos = base_off + 33u;
    for (var l: u32 = 0u; l < 4u; l = l + 1u) {
        states[l] = read_u32_le(base_off + 1u + l * 4u);
        let len = read_u32_le(base_off + 17u + l * 4u);
        if (len > end - pos || states[l] < rans_l || states[l] >= 0x80000000u) {return;}
        lane_pos[l] = pos;
        lane_end[l] = pos + len;
        pos = pos + len;
    }

    if (pos != end) {return;}
    var first = 256u;
    for (var i: u32 = 0u; i < params.raw_tile_bytes; i = i + 1u) {
        let l = i & 3u;
        var x = states[l];
        let slot = x & 0xFFFu;
        let sym = table_data[512u + slot];
        if (sym >= 256u) {return;}
        let freq = table_data[sym];
        let cum = table_data[256u + sym];
        if (freq == 0u || freq > 4096u || slot < cum || slot - cum >= freq) {return;}
        if (i == 0u) {first = sym;} else {out_bytes[dst_base + i] = sym;}
        x = freq * (x >> 12u) + slot - cum;
        while (x < rans_l && lane_pos[l] < lane_end[l]) {
            let p = lane_pos[l];
            x = (x << 8u) | read_byte(p);
            lane_pos[l] = p + 1u;
        }
        if (x < rans_l) {return;}
        states[l] = x;
    }
    for (var l = 0u; l < 4u; l++) {
        if (states[l] != rans_l || lane_pos[l] != lane_end[l]) {return;}
    }
    out_bytes[dst_base] = first;
}
