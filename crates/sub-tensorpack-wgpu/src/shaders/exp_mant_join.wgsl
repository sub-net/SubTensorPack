// Baseline portable WGSL (Capabilities::empty(), u32-only).
// Re-interleaves BF16 exponent and sign+mantissa byte planes into little-endian BF16 elements.

struct JoinParams {
    elem_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: JoinParams;
@group(0) @binding(1) var<storage, read> exp_plane: array<u32>;
@group(0) @binding(2) var<storage, read> sm_plane: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_u16_words: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair_idx = gid.x;
    let i0 = pair_idx * 2u;
    if (i0 >= params.elem_count) {
        return;
    }

    let e0 = exp_plane[i0] & 0xFFu;
    let s0 = sm_plane[i0] & 0xFFu;
    let b0 = ((e0 & 1u) << 7u) | (s0 & 0x7Fu);
    let b1 = (s0 & 0x80u) | (e0 >> 1u);
    var word = b0 | (b1 << 8u);

    let i1 = i0 + 1u;
    if (i1 < params.elem_count) {
        let e1 = exp_plane[i1] & 0xFFu;
        let s1 = sm_plane[i1] & 0xFFu;
        let b2 = ((e1 & 1u) << 7u) | (s1 & 0x7Fu);
        let b3 = (s1 & 0x80u) | (e1 >> 1u);
        word = word | (b2 << 16u) | (b3 << 24u);
    }

    out_u16_words[pair_idx] = word;
}
