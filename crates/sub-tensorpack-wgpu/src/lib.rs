//! Portable `wgpu` WGSL GPU compute decode backend for `SubTensorPack`.
//!
//! All bundled WGSL compute shaders validate under `naga::valid::Capabilities::empty()`
//! (no 64-bit integers, no subgroups, at most 5 storage buffers per dispatch).

#![forbid(unsafe_code)]

use std::fmt;

use bytemuck::{Pod, Zeroable};
use sub_tensorpack_core::{
    crc32c, decode_block, read_header, read_tile_entry, CodecMode, RansTable, StnHeader,
    TensorError, FREQ_TABLE_BYTES,
};
use wgpu::util::DeviceExt;

/// Baseline WGSL shader for batch `RAW` / `CONST` / `RANS4` tile decoding.
pub const RANS_DECODE_TILE_WGSL: &str = include_str!("shaders/rans_decode_tile.wgsl");
/// Baseline WGSL shader for BF16 exponent-mantissa plane re-interleaving.
pub const EXP_MANT_JOIN_WGSL: &str = include_str!("shaders/exp_mant_join.wgsl");
/// Baseline WGSL shader for MXCode QBlock expansion to native OCP MXFP4.
pub const MXCODE_UNPACK_WGSL: &str = include_str!("shaders/mxcode_unpack.wgsl");

/// All WGSL compute shader modules bundled in this crate (`(filename, source)`).
pub const SHADER_MODULES: &[(&str, &str)] = &[
    ("rans_decode_tile.wgsl", RANS_DECODE_TILE_WGSL),
    ("exp_mant_join.wgsl", EXP_MANT_JOIN_WGSL),
    ("mxcode_unpack.wgsl", MXCODE_UNPACK_WGSL),
];

/// Errors returned by GPU upload or dispatch operations.
#[derive(Debug)]
pub enum GpuError {
    Codec(sub_tensorpack_core::TensorError),
    UnsupportedMode(CodecMode),
    NoAdapter,
    RequestDevice(String),
    BufferMap(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Codec(e) => write!(f, "codec error: {e}"),
            Self::UnsupportedMode(m) => write!(f, "unsupported GPU decode mode: {m:?}"),
            Self::NoAdapter => write!(f, "no wgpu adapter available"),
            Self::RequestDevice(s) => write!(f, "wgpu device error: {s}"),
            Self::BufferMap(s) => write!(f, "wgpu buffer map error: {s}"),
        }
    }
}

impl std::error::Error for GpuError {}

impl From<sub_tensorpack_core::TensorError> for GpuError {
    fn from(value: sub_tensorpack_core::TensorError) -> Self {
        Self::Codec(value)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DecodeParams {
    tile_count: u32,
    raw_tile_bytes: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Reusable GPU scratch buffers to avoid per-dispatch buffer allocations.
#[derive(Default)]
pub struct GpuWorkspace {
    pub staging_buf: Option<wgpu::Buffer>,
    pub staging_bytes: u64,
}

impl GpuWorkspace {
    /// Ensure a `MAP_READ | COPY_DST` staging buffer of at least `size` bytes exists.
    pub fn ensure_staging(&mut self, device: &wgpu::Device, size: u64) -> &wgpu::Buffer {
        if self.staging_buf.is_none() || self.staging_bytes < size {
            let alloc = size.max(256);
            self.staging_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sub_tensorpack_staging"),
                size: alloc,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.staging_bytes = alloc;
        }
        self.staging_buf
            .as_ref()
            .expect("staging buffer initialized")
    }
}

/// Uploaded `STN1` archive residing in GPU storage buffers.
pub struct GpuTensorArchive {
    header: StnHeader,
    index_buf: wgpu::Buffer,
    payload_buf: wgpu::Buffer,
    table_buf: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
}

// The upload boundary is synchronous. Validate terminal states here so the
// asynchronous dispatch can never report success for a corrupt archive.
fn validate_tiles(
    bytes: &[u8],
    header: &StnHeader,
    table: &RansTable,
) -> Result<Vec<u32>, TensorError> {
    let [_, _, m, k] = header.dims;
    let tm = m.min(header.tile_m.into());
    let tk = k.min(header.tile_k.into());
    if !m.is_multiple_of(tm) || !k.is_multiple_of(tk) {
        return Err(TensorError::InvalidShape);
    }
    let n = (header.raw_byte_len / u64::from(header.tile_count)) as usize;
    let mut scratch = Vec::new();
    let mut index = Vec::with_capacity(header.tile_count as usize * 2);
    let mut offset = 0;
    for t in 0..header.tile_count {
        let e = read_tile_entry(bytes, header, t)?;
        if e.tile_offset != offset {
            return Err(TensorError::CorruptStream);
        }
        let start = header.payload_start()? + offset as usize;
        let tile = &bytes[start..start + e.tile_len as usize];
        if crc32c(tile) != e.tile_crc32c {
            return Err(TensorError::TileCrcMismatch(t));
        }
        match tile.first().copied() {
            Some(sub_tensorpack_core::TILE_TAG_RAW) if tile.len() == n + 1 => (),
            Some(sub_tensorpack_core::TILE_TAG_CONST) if tile.len() == 2 => (),
            Some(sub_tensorpack_core::TILE_TAG_RANS4) => {
                scratch.resize(n, 0);
                if decode_block(tile, table, &mut scratch)? != tile.len() {
                    return Err(TensorError::CorruptStream);
                }
            }
            _ => return Err(TensorError::CorruptStream),
        }
        index.extend([
            u32::try_from(offset).map_err(|_| TensorError::LimitExceeded)?,
            e.tile_len,
        ]);
        offset += u64::from(e.tile_len);
    }
    if offset != header.payload_byte_len {
        return Err(TensorError::CorruptStream);
    }
    Ok(index)
}

impl GpuTensorArchive {
    pub fn header(&self) -> &StnHeader {
        &self.header
    }

    /// Upload a `LOSSLESS_RANS_TILE` `STN1` archive to `device`.
    pub fn upload(
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        stn_bytes: &[u8],
    ) -> Result<Self, GpuError> {
        let header = read_header(stn_bytes)?;
        if header.codec_mode != CodecMode::LosslessRansTile {
            return Err(GpuError::UnsupportedMode(header.codec_mode));
        }
        let table_start = header.table_start()?;
        if (header.table_len as usize) != FREQ_TABLE_BYTES {
            return Err(GpuError::Codec(
                sub_tensorpack_core::TensorError::CorruptStream,
            ));
        }
        let table = RansTable::decode_freqs(&stn_bytes[table_start..])?;
        let mut table_words = Vec::with_capacity(512 + 4096);
        for &f in &table.freqs {
            table_words.push(f as u32);
        }
        for &c in &table.cum {
            table_words.push(c as u32);
        }
        for &s in &table.slot_to_sym {
            table_words.push(s as u32);
        }

        let limits = device.limits();
        let limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size.into());
        if header.payload_byte_len > limit
            || header.raw_byte_len * 4 > limit
            || u64::from(header.tile_count) * 8 > limit
            || header.tile_count.div_ceil(64) > limits.max_compute_workgroups_per_dimension
        {
            return Err(TensorError::LimitExceeded.into());
        }
        let idx_words = validate_tiles(stn_bytes, &header, &table)?;
        let ps = header.payload_start()?;
        let payload = &stn_bytes[ps..ps + header.payload_byte_len as usize];
        let mut payload_words = vec![0u32; payload.len().div_ceil(4).max(1)];
        for (i, &b) in payload.iter().enumerate() {
            payload_words[i >> 2] |= (b as u32) << ((i & 3) * 8);
        }

        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stn1_tile_index"),
            contents: bytemuck::cast_slice(&idx_words),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let payload_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stn1_payload"),
            contents: bytemuck::cast_slice(&payload_words),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let table_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stn1_table"),
            contents: bytemuck::cast_slice(&table_words),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rans_decode_tile"),
            source: wgpu::ShaderSource::Wgsl(RANS_DECODE_TILE_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("stn1_decode_bgl"),
            entries: &[
                bgl_uniform(0),
                bgl_storage_ro(1),
                bgl_storage_ro(2),
                bgl_storage_ro(3),
                bgl_storage_rw(4),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stn1_decode_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("stn1_decode_pipe"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            header,
            index_buf,
            payload_buf,
            table_buf,
            pipeline,
            bgl,
        })
    }

    /// Encode a compute pass decoding all uploaded equal-sized tiles into `dst_buf`
    /// (`tile_count * raw_tile_bytes` `u32` words, one decoded byte per word).
    pub fn decode_tiles_with(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _ws: &mut GpuWorkspace,
        raw_tile_bytes: u32,
        dst_buf: &wgpu::Buffer,
    ) -> Result<(), GpuError> {
        if u64::from(raw_tile_bytes) * u64::from(self.header.tile_count) != self.header.raw_byte_len
            || dst_buf.size() < self.header.raw_byte_len * 4
            || dst_buf.size() > u64::from(device.limits().max_storage_buffer_binding_size)
            || !dst_buf.usage().contains(wgpu::BufferUsages::STORAGE)
        {
            return Err(TensorError::InvalidArgument.into());
        }
        let params = DecodeParams {
            tile_count: self.header.tile_count,
            raw_tile_bytes,
            _pad0: 0,
            _pad1: 0,
        };
        let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stn1_decode_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stn1_decode_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.index_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.payload_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.table_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: dst_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("stn1_decode_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stn1_decode_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            let groups = self.header.tile_count.div_ceil(64);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        queue.submit(Some(enc.finish()));
        Ok(())
    }
}

fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage_ro(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage_rw(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sub_tensorpack_core::{
        encode_tensor, EncodeOptions, TensorDtype, TensorSpec, TILE_TAG_RANS4,
    };
    #[test]
    fn upload_rejects_bad_crc_lengths_and_terminal_states() {
        let raw: Vec<u8> = (0..4096).map(|i| (i % 2) as u8).collect();
        let opts = EncodeOptions {
            codec_mode: CodecMode::LosslessRansTile,
            ..Default::default()
        };
        let mut stn =
            encode_tensor(&TensorSpec::matrix(TensorDtype::Int8, 64, 64), &raw, &opts).unwrap();
        let hdr = read_header(&stn).unwrap();
        let table = RansTable::from_bytes(&raw);
        let ps = hdr.payload_start().unwrap();
        assert_eq!(stn[ps], TILE_TAG_RANS4);
        validate_tiles(&stn, &hdr, &table).unwrap();
        stn[ps + 3] ^= 1;
        assert_eq!(
            validate_tiles(&stn, &hdr, &table),
            Err(TensorError::TileCrcMismatch(0))
        );
        for (off, value) in [(1, 0), (1, 1 << 24), (17, u32::MAX), (17, 0)] {
            let mut bad = stn.clone();
            bad[ps + off..ps + off + 4].copy_from_slice(&value.to_le_bytes());
            let crc = crc32c(&bad[ps..]);
            bad[76..80].copy_from_slice(&crc.to_le_bytes());
            assert!(validate_tiles(&bad, &hdr, &table).is_err());
        }
    }
}
