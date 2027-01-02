//! `STN1` container header, tile index, enums, and allocation-bomb guards.

use crate::crc32c::crc32c;
use crate::error::TensorError;

/// Container magic bytes (`STN1`).
pub const STN1_MAGIC: [u8; 4] = *b"STN1";
/// Container format version.
pub const STN1_VERSION: u8 = 1;
/// Fixed header size in bytes.
pub const HEADER_BYTES: usize = 64;
/// Fixed size of each tile index entry in bytes.
pub const TILE_INDEX_ENTRY_BYTES: usize = 16;

/// Default maximum uncompressed tensor bytes (`16 GiB`).
pub const MAX_RAW_BYTES: u64 = 16 * 1024 * 1024 * 1024;
/// Maximum number of tiles per `STN1` container.
pub const MAX_TILES: u32 = 4_194_304;
/// Maximum table section length in bytes (`64 MiB`).
pub const MAX_TABLE_BYTES: u32 = 64 * 1024 * 1024;
/// Maximum compressed byte size of one tile (`64 MiB`).
pub const MAX_TILE_PAYLOAD_BYTES: u32 = 64 * 1024 * 1024;

/// Header flag: auxiliary scale bytes are attached (for example, UE8M0 for MXFP4).
pub const FLAG_HAS_AUX_SCALES: u8 = 1 << 0;
/// Header flag: MXCode `PreScale` configuration.
pub const FLAG_PRESCALE: u8 = 1 << 1;
/// Header flag: MXCode `PostScale` configuration.
pub const FLAG_POSTSCALE: u8 = 1 << 2;
/// Header flag: MXCode `PreScale+` VQ-compressed scale table.
pub const FLAG_PRESCALE_PLUS: u8 = 1 << 3;
/// Header flag: optional lookup-table blob is included in the table section.
pub const FLAG_HAS_LUT_BLOB: u8 = 1 << 4;
/// Header flag: tiles follow GEMM `[tile_m, tile_k]` row-major layout.
pub const FLAG_GEMM_TILED: u8 = 1 << 5;

/// Codec backend stored in `STN1`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecMode {
    LosslessRansTile = 0,
    ExpMantSplit = 1,
    MxCodeVq = 2,
    FastTurboKv = 3,
}

impl CodecMode {
    /// Parse a wire byte into a [`CodecMode`].
    pub const fn from_u8(v: u8) -> Result<Self, TensorError> {
        match v {
            0 => Ok(Self::LosslessRansTile),
            1 => Ok(Self::ExpMantSplit),
            2 => Ok(Self::MxCodeVq),
            3 => Ok(Self::FastTurboKv),
            _ => Err(TensorError::InvalidCodecMode(v)),
        }
    }
}

/// Element numeric type stored in `STN1`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDtype {
    Bf16 = 0,
    Fp16 = 1,
    Fp8E4M3 = 2,
    Fp8E5M2 = 3,
    Mxfp4E2M1 = 4,
    Int4 = 5,
    Int8 = 6,
    Fp32 = 7,
}

impl TensorDtype {
    /// Parse a wire byte into a [`TensorDtype`].
    pub const fn from_u8(v: u8) -> Result<Self, TensorError> {
        match v {
            0 => Ok(Self::Bf16),
            1 => Ok(Self::Fp16),
            2 => Ok(Self::Fp8E4M3),
            3 => Ok(Self::Fp8E5M2),
            4 => Ok(Self::Mxfp4E2M1),
            5 => Ok(Self::Int4),
            6 => Ok(Self::Int8),
            7 => Ok(Self::Fp32),
            _ => Err(TensorError::InvalidDtype(v)),
        }
    }

    /// Number of bytes per element for byte-addressed dtypes, or `None` for 4-bit packed types.
    pub const fn byte_width(self) -> Option<usize> {
        match self {
            Self::Bf16 | Self::Fp16 => Some(2),
            Self::Fp8E4M3 | Self::Fp8E5M2 | Self::Int8 => Some(1),
            Self::Fp32 => Some(4),
            Self::Mxfp4E2M1 | Self::Int4 => None,
        }
    }

    /// Bytes required to store one row of `cols` elements (excluding auxiliary MX scales).
    pub const fn row_bytes(self, cols: u32) -> Result<u64, TensorError> {
        match self {
            Self::Bf16 | Self::Fp16 => Ok((cols as u64) * 2),
            Self::Fp8E4M3 | Self::Fp8E5M2 | Self::Int8 => Ok(cols as u64),
            Self::Fp32 => Ok((cols as u64) * 4),
            Self::Mxfp4E2M1 | Self::Int4 => {
                if !cols.is_multiple_of(2) {
                    Err(TensorError::InvalidShape)
                } else {
                    Ok((cols as u64) / 2)
                }
            }
        }
    }
}

/// Logical tensor description passed to the encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorSpec {
    pub dtype: TensorDtype,
    /// Rank in `1..=4`.
    pub rank: u32,
    /// Logical `[B0, B1, M, K]` shape. Unused leading batch dims must equal `1`.
    pub dims: [u32; 4],
    /// Attach UE8M0 block-32 scale plane when `dtype == Mxfp4E2M1`.
    pub has_aux_scales: bool,
}

impl TensorSpec {
    /// Construct a 2D `[rows, cols]` specification.
    pub const fn matrix(dtype: TensorDtype, rows: u32, cols: u32) -> Self {
        Self {
            dtype,
            rank: 2,
            dims: [1, 1, rows, cols],
            has_aux_scales: false,
        }
    }

    /// Validate shape invariants and compute exact raw byte length.
    pub fn validate_and_raw_len(&self) -> Result<u64, TensorError> {
        if self.rank == 0 || self.rank > 4 {
            return Err(TensorError::InvalidShape);
        }
        let unused_leading = (4 - self.rank) as usize;
        for &d in &self.dims[..unused_leading] {
            if d != 1 {
                return Err(TensorError::InvalidShape);
            }
        }
        for &d in &self.dims {
            if d == 0 {
                return Err(TensorError::InvalidShape);
            }
        }
        let b0 = self.dims[0] as u64;
        let b1 = self.dims[1] as u64;
        let rows = self.dims[2] as u64;
        let cols = self.dims[3];
        let total_rows = b0
            .checked_mul(b1)
            .and_then(|v| v.checked_mul(rows))
            .ok_or(TensorError::LimitExceeded)?;
        let row_data = self.dtype.row_bytes(cols)?;
        let mut raw_len = total_rows
            .checked_mul(row_data)
            .ok_or(TensorError::LimitExceeded)?;
        if self.has_aux_scales {
            if self.dtype != TensorDtype::Mxfp4E2M1 || !cols.is_multiple_of(32) {
                return Err(TensorError::InvalidShape);
            }
            let scale_bytes = total_rows
                .checked_mul((cols as u64) / 32)
                .ok_or(TensorError::LimitExceeded)?;
            raw_len = raw_len
                .checked_add(scale_bytes)
                .ok_or(TensorError::LimitExceeded)?;
        }
        if raw_len > MAX_RAW_BYTES {
            return Err(TensorError::LimitExceeded);
        }
        Ok(raw_len)
    }
}

/// Decoded 64-byte `STN1` container header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StnHeader {
    pub version: u8,
    pub codec_mode: CodecMode,
    pub dtype: TensorDtype,
    pub flags: u8,
    pub rank: u32,
    pub dims: [u32; 4],
    pub tile_m: u16,
    pub tile_k: u16,
    pub tile_count: u32,
    pub table_len: u32,
    pub raw_byte_len: u64,
    pub payload_byte_len: u64,
}

impl StnHeader {
    /// Compute alignment padding bytes inserted between `table_end` and `payload_start`.
    #[inline]
    pub fn alignment_pad_len(&self) -> Result<usize, TensorError> {
        if self.codec_mode != CodecMode::MxCodeVq {
            return Ok(0);
        }
        let table_end = self.table_end()?;
        let rem = table_end % 16;
        Ok(if rem == 0 { 0 } else { 16 - rem })
    }

    /// Byte offset where the table section starts.
    #[inline]
    pub fn table_start(&self) -> Result<usize, TensorError> {
        let idx_bytes = (self.tile_count as usize)
            .checked_mul(TILE_INDEX_ENTRY_BYTES)
            .ok_or(TensorError::LimitExceeded)?;
        HEADER_BYTES
            .checked_add(idx_bytes)
            .ok_or(TensorError::LimitExceeded)
    }

    /// Byte offset immediately after the table section (excluding alignment padding).
    #[inline]
    pub fn table_end(&self) -> Result<usize, TensorError> {
        self.table_start()?
            .checked_add(self.table_len as usize)
            .ok_or(TensorError::LimitExceeded)
    }

    /// Byte offset where the payload section begins.
    #[inline]
    pub fn payload_start(&self) -> Result<usize, TensorError> {
        let te = self.table_end()?;
        let pad = if self.codec_mode == CodecMode::MxCodeVq {
            let rem = te % 16;
            if rem == 0 {
                0
            } else {
                16 - rem
            }
        } else {
            0
        };
        te.checked_add(pad).ok_or(TensorError::LimitExceeded)
    }

    /// Expected total container byte length.
    #[inline]
    pub fn total_bytes(&self) -> Result<usize, TensorError> {
        let ps = self.payload_start()?;
        let pl = usize::try_from(self.payload_byte_len).map_err(|_| TensorError::LimitExceeded)?;
        ps.checked_add(pl).ok_or(TensorError::LimitExceeded)
    }

    /// Compute expected tile count for the header geometry.
    pub fn expected_tile_count(&self) -> Result<u32, TensorError> {
        if self.tile_m == 0 || self.tile_k == 0 {
            return Err(TensorError::InvalidShape);
        }
        let b = (self.dims[0] as u64)
            .checked_mul(self.dims[1] as u64)
            .ok_or(TensorError::LimitExceeded)?;
        let tm = (self.dims[2] as u64).div_ceil(self.tile_m as u64);
        let tk = (self.dims[3] as u64).div_ceil(self.tile_k as u64);
        let count = b
            .checked_mul(tm)
            .and_then(|v| v.checked_mul(tk))
            .ok_or(TensorError::LimitExceeded)?;
        if count == 0 || count > MAX_TILES as u64 {
            return Err(TensorError::LimitExceeded);
        }
        Ok(count as u32)
    }

    /// Validate all structural invariants on a header before allocating buffers.
    pub fn validate(&self) -> Result<(), TensorError> {
        if self.version != STN1_VERSION {
            return Err(TensorError::UnsupportedVersion(self.version));
        }
        let spec = TensorSpec {
            dtype: self.dtype,
            rank: self.rank,
            dims: self.dims,
            has_aux_scales: (self.flags & FLAG_HAS_AUX_SCALES) != 0,
        };
        let expected_raw = spec.validate_and_raw_len()?;
        if self.raw_byte_len != expected_raw {
            return Err(TensorError::LengthMismatch);
        }
        if self.raw_byte_len > MAX_RAW_BYTES {
            return Err(TensorError::LimitExceeded);
        }
        if self.tile_count > MAX_TILES || self.tile_count == 0 {
            return Err(TensorError::LimitExceeded);
        }
        if self.tile_count != self.expected_tile_count()? {
            return Err(TensorError::InvalidShape);
        }
        if self.table_len > MAX_TABLE_BYTES {
            return Err(TensorError::LimitExceeded);
        }
        let cols = self.dims[3].min(self.tile_k as u32);
        let row = self.dtype.row_bytes(cols)?
            + if spec.has_aux_scales {
                u64::from(cols / 32)
            } else {
                0
            };
        if row * u64::from(self.dims[2].min(self.tile_m as u32)) > u64::from(MAX_TILE_PAYLOAD_BYTES)
        {
            return Err(TensorError::LimitExceeded);
        }
        match self.codec_mode {
            CodecMode::FastTurboKv => {
                if self.dtype != TensorDtype::Fp32
                    || self.tile_m != 1
                    || self.tile_k as u32 != self.dims[3]
                    || self.table_len != 9
                    || self.flags != 0
                {
                    return Err(TensorError::InvalidShape);
                }
            }
            CodecMode::MxCodeVq => {
                if self.dtype != TensorDtype::Mxfp4E2M1
                    || !spec.has_aux_scales
                    || self.tile_k != 128
                    || !matches!(self.tile_m, 32 | 64 | 128)
                    || !self.dims[2].is_multiple_of(self.tile_m.into())
                    || !self.dims[3].is_multiple_of(128)
                    || self.table_len != 1
                {
                    return Err(TensorError::InvalidShape);
                }
            }
            CodecMode::LosslessRansTile | CodecMode::ExpMantSplit => {
                const MX_ONLY_FLAGS: u8 =
                    FLAG_PRESCALE | FLAG_POSTSCALE | FLAG_PRESCALE_PLUS | FLAG_HAS_LUT_BLOB;
                if (self.flags & MX_ONLY_FLAGS) != 0 {
                    return Err(TensorError::InvalidShape);
                }
                let planes = if self.codec_mode == CodecMode::ExpMantSplit {
                    crate::plane_count_for(self.dtype, spec.has_aux_scales)
                } else {
                    1
                };
                if self.table_len as usize != planes * crate::FREQ_TABLE_BYTES {
                    return Err(TensorError::CorruptStream);
                }
            }
        }

        if (self.codec_mode == CodecMode::LosslessRansTile
            || self.codec_mode == CodecMode::ExpMantSplit)
            && self.dtype == TensorDtype::Mxfp4E2M1
            && !self.tile_k.is_multiple_of(32)
        {
            return Err(TensorError::InvalidShape);
        }
        if (self.codec_mode == CodecMode::LosslessRansTile
            || self.codec_mode == CodecMode::ExpMantSplit)
            && self.dtype == TensorDtype::Int4
            && !self.tile_k.is_multiple_of(2)
        {
            return Err(TensorError::InvalidShape);
        }
        let _ = self.total_bytes()?;
        Ok(())
    }

    /// Encode this header into a 64-byte little-endian buffer with CRC32C.
    pub fn encode(&self, out: &mut [u8; HEADER_BYTES]) {
        out[0..4].copy_from_slice(&STN1_MAGIC);
        out[4] = self.version;
        out[5] = self.codec_mode as u8;
        out[6] = self.dtype as u8;
        out[7] = self.flags;
        out[8..12].copy_from_slice(&self.rank.to_le_bytes());
        out[12..16].copy_from_slice(&self.dims[0].to_le_bytes());
        out[16..20].copy_from_slice(&self.dims[1].to_le_bytes());
        out[20..24].copy_from_slice(&self.dims[2].to_le_bytes());
        out[24..28].copy_from_slice(&self.dims[3].to_le_bytes());
        out[28..30].copy_from_slice(&self.tile_m.to_le_bytes());
        out[30..32].copy_from_slice(&self.tile_k.to_le_bytes());
        out[32..36].copy_from_slice(&self.tile_count.to_le_bytes());
        out[36..40].copy_from_slice(&self.table_len.to_le_bytes());
        out[40..48].copy_from_slice(&self.raw_byte_len.to_le_bytes());
        out[48..56].copy_from_slice(&self.payload_byte_len.to_le_bytes());
        out[56..60].copy_from_slice(&0u32.to_le_bytes());
        let crc = crc32c(&out[0..60]);
        out[60..64].copy_from_slice(&crc.to_le_bytes());
    }

    /// Decode and validate a 64-byte little-endian `STN1` header.
    pub fn decode(src: &[u8]) -> Result<Self, TensorError> {
        if src.len() < HEADER_BYTES {
            return Err(TensorError::Truncated);
        }
        if src[0..4] != STN1_MAGIC {
            return Err(TensorError::BadMagic);
        }
        let stored_crc = u32::from_le_bytes([src[60], src[61], src[62], src[63]]);
        if crc32c(&src[0..60]) != stored_crc {
            return Err(TensorError::HeaderCrcMismatch);
        }
        let reserved = u32::from_le_bytes([src[56], src[57], src[58], src[59]]);
        if reserved != 0 {
            return Err(TensorError::NonZeroReserved);
        }
        let flags = src[7];
        if (flags & !0x3F) != 0 {
            return Err(TensorError::NonZeroReserved);
        }
        let hdr = Self {
            version: src[4],
            codec_mode: CodecMode::from_u8(src[5])?,
            dtype: TensorDtype::from_u8(src[6])?,
            flags,
            rank: u32::from_le_bytes([src[8], src[9], src[10], src[11]]),
            dims: [
                u32::from_le_bytes([src[12], src[13], src[14], src[15]]),
                u32::from_le_bytes([src[16], src[17], src[18], src[19]]),
                u32::from_le_bytes([src[20], src[21], src[22], src[23]]),
                u32::from_le_bytes([src[24], src[25], src[26], src[27]]),
            ],
            tile_m: u16::from_le_bytes([src[28], src[29]]),
            tile_k: u16::from_le_bytes([src[30], src[31]]),
            tile_count: u32::from_le_bytes([src[32], src[33], src[34], src[35]]),
            table_len: u32::from_le_bytes([src[36], src[37], src[38], src[39]]),
            raw_byte_len: u64::from_le_bytes([
                src[40], src[41], src[42], src[43], src[44], src[45], src[46], src[47],
            ]),
            payload_byte_len: u64::from_le_bytes([
                src[48], src[49], src[50], src[51], src[52], src[53], src[54], src[55],
            ]),
        };
        hdr.validate()?;
        Ok(hdr)
    }
}

/// One 16-byte tile index entry inside `STN1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileIndexEntry {
    pub tile_offset: u64,
    pub tile_len: u32,
    pub tile_crc32c: u32,
}

impl TileIndexEntry {
    /// Encode this index entry into 16 little-endian bytes.
    pub fn encode(&self, out: &mut [u8; TILE_INDEX_ENTRY_BYTES]) {
        out[0..8].copy_from_slice(&self.tile_offset.to_le_bytes());
        out[8..12].copy_from_slice(&self.tile_len.to_le_bytes());
        out[12..16].copy_from_slice(&self.tile_crc32c.to_le_bytes());
    }

    /// Decode a 16-byte entry and validate it against `payload_byte_len`.
    pub fn decode(src: &[u8], payload_byte_len: u64) -> Result<Self, TensorError> {
        if src.len() < TILE_INDEX_ENTRY_BYTES {
            return Err(TensorError::Truncated);
        }
        let tile_offset = u64::from_le_bytes([
            src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
        ]);
        let tile_len = u32::from_le_bytes([src[8], src[9], src[10], src[11]]);
        let tile_crc32c = u32::from_le_bytes([src[12], src[13], src[14], src[15]]);
        if tile_len > MAX_TILE_PAYLOAD_BYTES {
            return Err(TensorError::LimitExceeded);
        }
        let end = tile_offset
            .checked_add(tile_len as u64)
            .ok_or(TensorError::LimitExceeded)?;
        if end > payload_byte_len {
            return Err(TensorError::LimitExceeded);
        }
        Ok(Self {
            tile_offset,
            tile_len,
            tile_crc32c,
        })
    }
}
