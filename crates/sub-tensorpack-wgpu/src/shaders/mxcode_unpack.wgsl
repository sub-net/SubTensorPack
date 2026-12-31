// Baseline portable WGSL (Capabilities::empty(), u32-only).
// Expands MXCode QBlocks directly to native OCP MXFP4 (e2m1x2 bytes + UE8M0 scales).

struct MxParams {
    qb_count: u32,
    qb_rows: u32,
    qb_stride_words: u32,
    is_postscale: u32,
}

@group(0) @binding(0) var<uniform> params: MxParams;
@group(0) @binding(1) var<storage, read> qblocks: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_data_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_scale_words: array<u32>;

fn read_qb_byte(word_base: u32, byte_off: u32) -> u32 {
    let w = qblocks[word_base + (byte_off >> 2u)];
    return (w >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn read_qb_u16(word_base: u32, idx: u32) -> u32 {
    let b0 = read_qb_byte(word_base, idx * 2u);
    let b1 = read_qb_byte(word_base, idx * 2u + 1u);
    return b0 | (b1 << 8u);
}

fn t4_src_col(slot: u32) -> u32 {
    let group = slot >> 3u;
    let lane = slot & 7u;
    return (group * 2u) + ((lane >> 1u) * 8u) + (lane & 1u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row_global = gid.x;
    let total_rows = params.qb_count * params.qb_rows;
    if (row_global >= total_rows) {
        return;
    }

    let qb_idx = row_global / params.qb_rows;
    let r = row_global % params.qb_rows;
    let qb_base = qb_idx * params.qb_stride_words;
    let idx_off = 512u + r * 32u;

    // Each row has 32 u16 codebook entries = 16 u32 output words.
    var row_vals: array<u32, 32>;
    for (var slot: u32 = 0u; slot < 32u; slot = slot + 1u) {
        let ci = read_qb_byte(qb_base, idx_off + slot);
        let dst_col = t4_src_col(slot);
        row_vals[dst_col] = read_qb_u16(qb_base, ci);
    }

    let data_word_base = row_global * 16u;
    for (var w: u32 = 0u; w < 16u; w = w + 1u) {
        out_data_words[data_word_base + w] = row_vals[w * 2u] | (row_vals[w * 2u + 1u] << 16u);
    }

    let scale_off = 512u + params.qb_rows * 32u;
    if (params.is_postscale != 0u) {
        let s = read_qb_byte(qb_base, scale_off);
        out_scale_words[row_global] = s | (s << 8u) | (s << 16u) | (s << 24u);
    } else {
        let rb = scale_off + r * 4u;
        let s0 = read_qb_byte(qb_base, rb);
        let s1 = read_qb_byte(qb_base, rb + 1u);
        let s2 = read_qb_byte(qb_base, rb + 2u);
        let s3 = read_qb_byte(qb_base, rb + 3u);
        out_scale_words[row_global] = s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
    }
}
