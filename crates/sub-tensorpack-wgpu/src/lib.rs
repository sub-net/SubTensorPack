//! Portable `wgpu` WGSL GPU compute decode backend for `SubTensorPack`.
//!
//! All bundled WGSL compute shaders validate under `naga::valid::Capabilities::empty()`
//! (no 64-bit integers, no subgroups, at most 5 storage buffers per dispatch).

#![forbid(unsafe_code)]

use std::fmt;

use bytemuck::{Pod, Zeroable};
use sub_tensorpack_core::{
    read_header, read_tile_entry, CodecMode, RansTable, StnHeader, FREQ_TABLE_BYTES,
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
    pub header: StnHeader,
    pub index_buf: wgpu::Buffer,
    pub payload_buf: wgpu::Buffer,
    pub table_buf: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
}

impl GpuTensorArchive {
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
        if (header.table_len as usize) < FREQ_TABLE_BYTES {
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

        if header.payload_byte_len > u32::MAX as u64 {
            return Err(GpuError::Codec(
                sub_tensorpack_core::TensorError::LimitExceeded,
            ));
        }
        let mut idx_words = Vec::with_capacity((header.tile_count as usize) * 2);
        for t in 0..header.tile_count {
            let e = read_tile_entry(stn_bytes, &header, t)?;
            let off_u32 = u32::try_from(e.tile_offset)
                .map_err(|_| GpuError::Codec(sub_tensorpack_core::TensorError::LimitExceeded))?;
            idx_words.push(off_u32);
            idx_words.push(e.tile_len);
        }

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
