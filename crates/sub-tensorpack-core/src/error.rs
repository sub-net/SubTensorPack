//! Error types for `sub-tensorpack-core`.

use core::fmt;

/// Errors returned by `STN1` encoding, decoding, and validation routines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorError {
    /// Input buffer is shorter than required for a header, index, table, or payload.
    Truncated,
    /// File magic does not match `STN1`.
    BadMagic,
    /// Header version is unsupported.
    UnsupportedVersion(u8),
    /// Unknown codec mode tag.
    InvalidCodecMode(u8),
    /// Unknown tensor element dtype tag.
    InvalidDtype(u8),
    /// Reserved field or padding byte is nonzero.
    NonZeroReserved,
    /// Header CRC32C check failed.
    HeaderCrcMismatch,
    /// Tile payload CRC32C check failed.
    TileCrcMismatch(u32),
    /// Invalid tensor rank, dimension, or tile geometry.
    InvalidShape,
    /// Declared size exceeds an allocation-bomb guard or overflows integer bounds.
    LimitExceeded,
    /// Decoded output would exceed the configured byte budget.
    OutputBudgetExceeded { requested: u64, limit: u64 },
    /// Memory for a requested buffer could not be reserved.
    AllocationFailed,
    /// Requested tile index is out of range.
    TileOutOfRange(u32),
    /// Output buffer supplied by the caller is too small.
    OutputTooSmall,
    /// Raw payload length does not match tensor shape and dtype.
    LengthMismatch,
    /// Malformed or truncated rANS stream or invalid frequency table.
    CorruptStream,
    /// Unsupported quantization bit-width or invalid parameter.
    InvalidArgument,
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "input buffer truncated"),
            Self::BadMagic => write!(f, "bad STN1 magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported STN1 version {v}"),
            Self::InvalidCodecMode(m) => write!(f, "invalid codec mode {m}"),
            Self::InvalidDtype(d) => write!(f, "invalid dtype {d}"),
            Self::NonZeroReserved => write!(f, "nonzero reserved field or padding"),
            Self::HeaderCrcMismatch => write!(f, "header CRC32C mismatch"),
            Self::TileCrcMismatch(i) => write!(f, "tile {i} CRC32C mismatch"),
            Self::InvalidShape => write!(f, "invalid tensor or tile shape"),
            Self::LimitExceeded => write!(f, "size limit exceeded or integer overflow"),
            Self::OutputBudgetExceeded { requested, limit } => write!(
                f,
                "decoded output of {requested} bytes exceeds the {limit}-byte budget"
            ),
            Self::AllocationFailed => write!(f, "buffer allocation failed"),
            Self::TileOutOfRange(i) => write!(f, "tile index {i} out of range"),
            Self::OutputTooSmall => write!(f, "output buffer too small"),
            Self::LengthMismatch => write!(f, "input byte length does not match shape"),
            Self::CorruptStream => write!(f, "corrupt entropy stream or frequency table"),
            Self::InvalidArgument => write!(f, "invalid argument"),
        }
    }
}

impl core::error::Error for TensorError {}
