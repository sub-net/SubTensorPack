//! 4-way interleaved 32-bit rANS codec (`RANS_L = 1 << 23`, 12-bit CDF scale `4096`).
//!
//! Uses 8-bit renormalization so states stay strictly within `u32` bounds on both CPU
//! and baseline WGSL (`Capabilities::empty()` without `u64` shader support).
//! Each tile stores four independent forward-readable byte lanes for race-free parallel
//! decoding.

use alloc::vec;
use alloc::vec::Vec;

use crate::error::TensorError;
use crate::simd;

/// Frequency precision bits (`PROB_SCALE = 4096`).
pub const SCALE_BITS: u32 = 12;
/// Total sum of normalized symbol frequencies.
pub const PROB_SCALE: u32 = 1 << SCALE_BITS;
/// Lower bound of normalized 32-bit rANS state.
pub const RANS_L: u32 = 1 << 23;
/// Number of interleaved rANS lanes per stream.
pub const RANS_LANES: usize = 4;
/// Serialized byte length of a 256-symbol `u16` frequency table.
pub const FREQ_TABLE_BYTES: usize = 256 * 2;

/// Tile encoding tag: uncompressed raw bytes.
pub const TILE_TAG_RAW: u8 = 0;
/// Tile encoding tag: single repeated byte value.
pub const TILE_TAG_CONST: u8 = 1;
/// Tile encoding tag: 4-way interleaved rANS stream.
pub const TILE_TAG_RANS4: u8 = 2;

/// Normalized 256-symbol cumulative distribution table for rANS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RansTable {
    pub freqs: [u16; 256],
    pub cum: [u16; 256],
    /// Slot-to-symbol lookup table for `O(1)` decoding.
    pub slot_to_sym: [u8; PROB_SCALE as usize],
}

impl RansTable {
    /// Build a normalized frequency table from raw symbol counts.
    ///
    /// Every symbol with `count > 0` receives at least frequency `1`, and the table sums
    /// to exactly [`PROB_SCALE`] (`4096`).
    pub fn from_counts(counts: &[u64; 256]) -> Self {
        let total: u64 = counts.iter().sum();
        let mut freqs = [0u16; 256];
        if total == 0 {
            freqs[0] = PROB_SCALE as u16;
            return Self::from_freqs(freqs).expect("constant table is valid");
        }

        let mut present = 0usize;
        let mut sum = 0u32;
        for s in 0..256 {
            if counts[s] > 0 {
                present += 1;
                let scaled = ((counts[s] as u128 * PROB_SCALE as u128) / total as u128) as u32;
                let f = scaled.max(1);
                freqs[s] = f as u16;
                sum += f;
            }
        }
        debug_assert!(present <= 256 && present <= PROB_SCALE as usize);

        // Adjust largest symbol(s) so total frequency equals PROB_SCALE exactly.
        while sum > PROB_SCALE {
            let mut best = 0usize;
            for s in 1..256 {
                if freqs[s] > freqs[best] {
                    best = s;
                }
            }
            if freqs[best] <= 1 {
                break;
            }
            let diff = (sum - PROB_SCALE).min((freqs[best] - 1) as u32);
            freqs[best] -= diff as u16;
            sum -= diff;
        }
        while sum < PROB_SCALE {
            let mut best = 0usize;
            let mut best_cnt = 0u64;
            for (s, &cnt) in counts.iter().enumerate() {
                if cnt > best_cnt {
                    best_cnt = cnt;
                    best = s;
                }
            }
            let diff = PROB_SCALE - sum;
            freqs[best] += diff as u16;
            sum += diff;
        }
        Self::from_freqs(freqs).expect("normalized table sums to PROB_SCALE")
    }

    /// Build a table directly from 256 `u16` frequencies summing to [`PROB_SCALE`].
    pub fn from_freqs(freqs: [u16; 256]) -> Result<Self, TensorError> {
        let mut cum = [0u16; 256];
        let mut slot_to_sym = [0u8; PROB_SCALE as usize];
        let mut acc = 0u32;
        for s in 0..256 {
            let f = freqs[s] as u32;
            cum[s] = acc as u16;
            let end = acc.checked_add(f).ok_or(TensorError::CorruptStream)?;
            if end > PROB_SCALE {
                return Err(TensorError::CorruptStream);
            }
            for slot in acc..end {
                slot_to_sym[slot as usize] = s as u8;
            }
            acc = end;
        }
        if acc != PROB_SCALE {
            return Err(TensorError::CorruptStream);
        }
        Ok(Self {
            freqs,
            cum,
            slot_to_sym,
        })
    }

    /// Compute zero-order empirical Shannon entropy in bits per byte from `counts`.
    pub fn shannon_entropy_bpb(counts: &[u64; 256]) -> f64 {
        let total: u64 = counts.iter().sum();
        if total == 0 {
            return 0.0;
        }
        let inv = 1.0 / (total as f64);
        let mut h = 0.0f64;
        for &c in counts {
            if c > 0 {
                let p = (c as f64) * inv;
                h -= p * libm::log2(p);
            }
        }
        h
    }

    /// Build a table from a slice of bytes.
    pub fn from_bytes(data: &[u8]) -> Self {
        let mut counts = [0u64; 256];
        simd::histogram_u8(data, &mut counts);
        Self::from_counts(&counts)
    }

    /// Serialize the 256 `u16` frequencies into 512 little-endian bytes.
    pub fn encode_freqs(&self, out: &mut [u8; FREQ_TABLE_BYTES]) {
        for (i, &f) in self.freqs.iter().enumerate() {
            out[i * 2..i * 2 + 2].copy_from_slice(&f.to_le_bytes());
        }
    }

    /// Deserialize a frequency table from 512 little-endian bytes.
    pub fn decode_freqs(src: &[u8]) -> Result<Self, TensorError> {
        if src.len() < FREQ_TABLE_BYTES {
            return Err(TensorError::Truncated);
        }
        let mut freqs = [0u16; 256];
        for (i, f) in freqs.iter_mut().enumerate() {
            *f = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
        }
        Self::from_freqs(freqs)
    }
}

/// Encode `input` using [`TILE_TAG_RAW`], [`TILE_TAG_CONST`], or [`TILE_TAG_RANS4`],
/// picking whichever representation produces the fewest bytes.
pub fn encode_block(input: &[u8], table: &RansTable, out: &mut Vec<u8>) {
    if input.is_empty() {
        out.push(TILE_TAG_RAW);
        return;
    }
    let first = input[0];
    if input.iter().all(|&b| b == first) {
        out.push(TILE_TAG_CONST);
        out.push(first);
        return;
    }

    let mut states = [RANS_L; RANS_LANES];
    let mut lane_rev: [Vec<u8>; RANS_LANES] = [
        Vec::with_capacity(input.len() / 4 + 8),
        Vec::with_capacity(input.len() / 4 + 8),
        Vec::with_capacity(input.len() / 4 + 8),
        Vec::with_capacity(input.len() / 4 + 8),
    ];

    let mut valid_table = true;
    for i in (0..input.len()).rev() {
        let sym = input[i] as usize;
        let freq = table.freqs[sym] as u32;
        if freq == 0 {
            valid_table = false;
            break;
        }
        let cum = table.cum[sym] as u32;
        let lane = i & 3;
        let x_max = ((RANS_L >> SCALE_BITS) << 8) * freq;
        let mut x = states[lane];
        while x >= x_max {
            lane_rev[lane].push((x & 0xFF) as u8);
            x >>= 8;
        }
        states[lane] = ((x / freq) << SCALE_BITS) + (x % freq) + cum;
    }

    let rans_len = 1 + 16 + 16 + lane_rev.iter().map(|v| v.len()).sum::<usize>();
    let raw_len = 1 + input.len();
    if !valid_table || rans_len >= raw_len {
        out.push(TILE_TAG_RAW);
        out.extend_from_slice(input);
        return;
    }

    out.push(TILE_TAG_RANS4);
    for &st in &states {
        out.extend_from_slice(&st.to_le_bytes());
    }
    for lv in &lane_rev {
        out.extend_from_slice(&(lv.len() as u32).to_le_bytes());
    }
    for lv in &lane_rev {
        for &b in lv.iter().rev() {
            out.push(b);
        }
    }
}

/// Decode one encoded block of exact uncompressed length `dst.len()`.
pub fn decode_block(src: &[u8], table: &RansTable, dst: &mut [u8]) -> Result<usize, TensorError> {
    if src.is_empty() {
        return Err(TensorError::Truncated);
    }
    match src[0] {
        TILE_TAG_RAW => {
            let need = 1usize
                .checked_add(dst.len())
                .ok_or(TensorError::LimitExceeded)?;
            if src.len() < need {
                return Err(TensorError::Truncated);
            }
            dst.copy_from_slice(&src[1..need]);
            Ok(need)
        }
        TILE_TAG_CONST => {
            if dst.is_empty() {
                return Ok(1);
            }
            if src.len() < 2 {
                return Err(TensorError::Truncated);
            }
            dst.fill(src[1]);
            Ok(2)
        }
        TILE_TAG_RANS4 => {
            if src.len() < 33 {
                return Err(TensorError::Truncated);
            }
            let mut states = [0u32; RANS_LANES];
            for (l, st) in states.iter_mut().enumerate() {
                let o = 1 + l * 4;
                *st = u32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
                if !(RANS_L..(RANS_L << 8)).contains(st) {
                    return Err(TensorError::CorruptStream);
                }
            }
            let mut lens = [0usize; RANS_LANES];
            let mut pos = 33usize;
            let mut lane_slices: [&[u8]; RANS_LANES] = [&[]; RANS_LANES];
            for l in 0..RANS_LANES {
                let o = 17 + l * 4;
                let len = u32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]) as usize;
                let end = pos.checked_add(len).ok_or(TensorError::LimitExceeded)?;
                if end > src.len() {
                    return Err(TensorError::Truncated);
                }
                lens[l] = len;
                lane_slices[l] = &src[pos..end];
                pos = end;
            }
            let mut cursors = [0usize; RANS_LANES];
            let mask = PROB_SCALE - 1;
            let mut i = 0usize;
            let chunks = dst.len() / 4;
            for _ in 0..chunks {
                for l in 0..RANS_LANES {
                    let mut x = states[l];
                    let slot = (x & mask) as usize;
                    let sym = table.slot_to_sym[slot];
                    let freq = table.freqs[sym as usize] as u32;
                    let cum = table.cum[sym as usize] as u32;
                    if freq == 0 {
                        return Err(TensorError::CorruptStream);
                    }
                    dst[i + l] = sym;
                    x = freq * (x >> SCALE_BITS) + (slot as u32) - cum;
                    while x < RANS_L {
                        let c = cursors[l];
                        if c >= lens[l] {
                            return Err(TensorError::CorruptStream);
                        }
                        x = (x << 8) | (lane_slices[l][c] as u32);
                        cursors[l] = c + 1;
                    }
                    states[l] = x;
                }
                i += 4;
            }
            while i < dst.len() {
                let l = i & 3;
                let mut x = states[l];
                let slot = (x & mask) as usize;
                let sym = table.slot_to_sym[slot];
                let freq = table.freqs[sym as usize] as u32;
                let cum = table.cum[sym as usize] as u32;
                if freq == 0 {
                    return Err(TensorError::CorruptStream);
                }
                dst[i] = sym;
                x = freq * (x >> SCALE_BITS) + (slot as u32) - cum;
                while x < RANS_L {
                    let c = cursors[l];
                    if c >= lens[l] {
                        return Err(TensorError::CorruptStream);
                    }
                    x = (x << 8) | (lane_slices[l][c] as u32);
                    cursors[l] = c + 1;
                }
                states[l] = x;
                i += 1;
            }
            // Verify states returned to RANS_L and every lane byte was consumed cleanly.
            for l in 0..RANS_LANES {
                if states[l] != RANS_L || cursors[l] != lens[l] {
                    return Err(TensorError::CorruptStream);
                }
            }
            Ok(pos)
        }
        _ => Err(TensorError::CorruptStream),
    }
}

/// Convenience helper returning an owned encoded block.
pub fn encode_block_vec(input: &[u8], table: &RansTable) -> Vec<u8> {
    let mut out = vec![];
    encode_block(input, table, &mut out);
    out
}
