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
    freqs: [u16; 256],
    cum: [u16; 256],
    /// Slot-to-symbol lookup table for `O(1)` decoding.
    slots: alloc::boxed::Box<[u32; 4096]>,
    reciprocals: [u64; 256],
    single_byte: bool,
}

impl RansTable {
    pub fn freqs(&self) -> &[u16; 256] {
        &self.freqs
    }
    pub fn cum(&self) -> &[u16; 256] {
        &self.cum
    }
    pub fn symbols(&self) -> impl Iterator<Item = u8> + '_ {
        self.slots.iter().map(|&v| v as u8)
    }

    /// Build a normalized frequency table from raw symbol counts.
    ///
    /// Every symbol with `count > 0` receives at least frequency `1`, and the table sums
    /// to exactly [`PROB_SCALE`] (`4096`).
    pub fn from_counts(counts: &[u64; 256]) -> Self {
        let total: u128 = counts.iter().map(|&v| u128::from(v)).sum();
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
                let scaled = ((counts[s] as u128 * PROB_SCALE as u128) / total) as u32;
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
        let mut slots = alloc::boxed::Box::new([0u32; 4096]);
        let mut reciprocals = [0; 256];
        let mut acc = 0u32;
        for s in 0..256 {
            let f = freqs[s] as u32;
            cum[s] = acc as u16;
            let end = acc.checked_add(f).ok_or(TensorError::CorruptStream)?;
            if end > PROB_SCALE {
                return Err(TensorError::CorruptStream);
            }
            if f != 0 {
                reciprocals[s] = (1u64 << 43).div_ceil(f.into());
            }
            // One lookup returns frequency minus one, residual and symbol.
            for slot in acc..end {
                slots[slot as usize] = ((f - 1) << 20) | ((slot - acc) << 8) | s as u32;
            }
            acc = end;
        }
        if acc != PROB_SCALE {
            return Err(TensorError::CorruptStream);
        }
        Ok(Self {
            freqs,
            cum,
            slots,
            reciprocals,
            single_byte: freqs.iter().all(|&f| f == 0 || f >= 16),
        })
    }

    #[inline(always)]
    fn advance(&self, byte: u8, state: &mut u32, buf: &mut [u8], end: &mut usize) -> bool {
        let sym = byte as usize;
        let freq = u32::from(self.freqs[sym]);
        let mut x = *state;
        let limit = freq << 19;
        let mut n = usize::from(x >= limit);
        if self.single_byte {
            buf[*end - 1] = x as u8;
        } else {
            buf[*end - 2..*end].copy_from_slice(&(x as u16).to_be_bytes());
            n += usize::from((x >> 8) >= limit);
        }
        *end -= n;
        x >>= n * 8;
        // x < f * 2^19. Rounding the reciprocal up adds < 2^-12
        // to x/f, less than the smallest nonzero gap 1/f. Product < 2^63.
        let q = ((u64::from(x) * self.reciprocals[sym]) >> 43) as u32;
        *state = x + q * (PROB_SCALE - freq) + u32::from(self.cum[sym]);
        freq != 0
    }

    // Even the smallest next state (RANS_L >> 12) needs at most two
    // bytes. For f >= 16 one suffices. Read ahead in all four independent
    // lanes, then switch to checked refill when any lane runs short.
    #[inline]
    fn decode_groups<const N: usize>(
        &self,
        states: &mut [u32; 4],
        lanes: &[&[u8]; 4],
        cursors: &mut [usize; 4],
        dst: &mut [u8],
    ) -> usize {
        let mut done = 0;
        for group in dst.as_chunks_mut::<4>().0 {
            if (0..4).any(|l| lanes[l].len() - cursors[l] < N) {
                break;
            }
            for l in 0..4 {
                let x = states[l];
                let entry = self.slots[(x & 4095) as usize];
                group[l] = entry as u8;
                let next = ((entry >> 20) + 1) * (x >> 12) + ((entry >> 8) & 4095);
                let pos = cursors[l];
                let mut value = next;
                if N == 2 && next < (RANS_L >> 8) {
                    value = (next << 16)
                        | u32::from(u16::from_be_bytes([lanes[l][pos], lanes[l][pos + 1]]));
                    cursors[l] += 2;
                } else {
                    let byte = lanes[l][pos];
                    if next < RANS_L {
                        value = (next << 8) | u32::from(byte);
                    }
                    cursors[l] += usize::from(next < RANS_L);
                }
                states[l] = value;
            }
            done += 4;
        }
        done
    }

    /// Compute zero-order empirical Shannon entropy in bits per byte from `counts`.
    pub fn shannon_entropy_bpb(counts: &[u64; 256]) -> f64 {
        let total: u128 = counts.iter().map(|&v| u128::from(v)).sum();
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
    encode_reusing(input, table, out, &mut Default::default());
}

pub(crate) type Lanes = [Vec<u8>; RANS_LANES];

pub(crate) fn encode_reusing(
    input: &[u8],
    table: &RansTable,
    out: &mut Vec<u8>,
    lanes: &mut Lanes,
) {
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
    // A state is below 2^31 and the smallest nonzero limit is 2^19.
    // Speculatively store the low bytes, then advance only by the number
    // emitted. Writing backwards leaves each lane in wire order.
    let capacity = input.len().div_ceil(4) * 2;
    for lane in lanes.iter_mut() {
        lane.resize(capacity, 0);
    }
    let mut pos = [capacity; 4];
    let mut valid_table = true;
    let (groups, tail) = input.as_chunks::<4>();
    for (lane, &byte) in tail.iter().enumerate() {
        valid_table &= table.advance(byte, &mut states[lane], &mut lanes[lane], &mut pos[lane]);
    }
    for group in groups.iter().rev() {
        for lane in 0..4 {
            valid_table &= table.advance(
                group[lane],
                &mut states[lane],
                &mut lanes[lane],
                &mut pos[lane],
            );
        }
    }
    let lengths = pos.map(|p| capacity - p);
    let rans_len = 33 + lengths.iter().sum::<usize>();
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
    for len in lengths {
        out.extend_from_slice(&(len as u32).to_le_bytes());
    }
    for (lv, start) in lanes.iter().zip(pos) {
        out.extend_from_slice(&lv[start..]);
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
            let mut done = if table.single_byte {
                table.decode_groups::<1>(&mut states, &lane_slices, &mut cursors, dst)
            } else {
                table.decode_groups::<2>(&mut states, &lane_slices, &mut cursors, dst)
            };
            done += simd::rans4(
                &mut states,
                &table.slots,
                &lane_slices,
                &mut cursors,
                &mut dst[done..],
            )?;
            for group in dst[done..].chunks_mut(4) {
                for (lane, out) in group.iter_mut().enumerate() {
                    let x = states[lane];
                    let entry = table.slots[(x & 4095) as usize];
                    *out = entry as u8;
                    let mut next = ((entry >> 20) + 1) * (x >> 12) + ((entry >> 8) & 4095);
                    while next < RANS_L {
                        let b = lane_slices[lane]
                            .get(cursors[lane])
                            .ok_or(TensorError::CorruptStream)?;
                        next = (next << 8) | u32::from(*b);
                        cursors[lane] += 1;
                    }
                    states[lane] = next;
                }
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
