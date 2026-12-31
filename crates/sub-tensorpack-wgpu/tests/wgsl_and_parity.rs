use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use sub_tensorpack_wgpu::SHADER_MODULES;

#[test]
fn all_wgsl_shaders_validate_under_empty_capabilities() {
    assert!(!SHADER_MODULES.is_empty());
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    for &(name, src) in SHADER_MODULES {
        let module =
            wgsl::parse_str(src).unwrap_or_else(|e| panic!("WGSL parse failed for {name}: {e}"));
        let info = validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validation failed for {name}: {e}"));
        let _ = info;
    }
}

/// Optional live check on a software Vulkan adapter. Run with
/// STN_TEST_VULKAN=1 on hosts with a fallback ICD such as Mesa Lavapipe.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn fallback_vulkan_round_trip() {
    use std::{
        future::Future,
        sync::Arc,
        task::{Context, Poll, Wake, Waker},
        thread,
    };
    use sub_tensorpack_core::{
        encode_tensor, read_tile_entry, CodecMode, EncodeOptions, TensorDtype, TensorSpec,
    };
    use sub_tensorpack_wgpu::{GpuTensorArchive, GpuWorkspace};
    if std::env::var_os("STN_TEST_VULKAN").is_none() {
        return;
    }
    struct Notify(thread::Thread);
    impl Wake for Notify {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    fn wait<T>(f: impl Future<Output = T>) -> T {
        let waker = Waker::from(Arc::new(Notify(thread::current())));
        let mut cx = Context::from_waker(&waker);
        let mut f = std::pin::pin!(f);
        loop {
            match f.as_mut().poll(&mut cx) {
                Poll::Ready(value) => return value,
                Poll::Pending => thread::park(),
            }
        }
    }
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = wait(instance.request_adapter(&wgpu::RequestAdapterOptions {
        force_fallback_adapter: true,
        ..Default::default()
    }))
    .unwrap();
    let (device, queue) = wait(adapter.request_device(&Default::default(), None)).unwrap();
    let spec = TensorSpec::matrix(TensorDtype::Int8, 192, 64);
    let opts = EncodeOptions {
        codec_mode: CodecMode::LosslessRansTile,
        ..Default::default()
    };
    let mut raw = vec![42; 4096];
    raw.extend((0..4096).map(|i| (i % 5) as u8));
    raw.extend((0..4096).map(|i| i as u8));
    let bytes = encode_tensor(&spec, &raw, &opts).unwrap();
    let archive = GpuTensorArchive::upload(&device, &queue, &bytes).unwrap();
    for (i, tag) in [1, 2, 0].into_iter().enumerate() {
        let h = archive.header();
        let e = read_tile_entry(&bytes, h, i as u32).unwrap();
        assert_eq!(
            bytes[h.payload_start().unwrap() + e.tile_offset as usize],
            tag
        );
    }
    let mut ws = GpuWorkspace::default();
    let size = (raw.len() * 4) as u64;
    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    assert!(archive
        .decode_tiles_with(&device, &queue, &mut ws, 4097, &dst)
        .is_err());
    archive
        .decode_tiles_with(&device, &queue, &mut ws, 4096, &dst)
        .unwrap();
    let staging = ws.ensure_staging(&device, size);
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&dst, 0, staging, 0, size);
    queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| tx.send(res).unwrap());
    let _ = device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range();
    for (word, byte) in mapped.as_chunks::<4>().0.iter().zip(raw) {
        assert_eq!(u32::from_le_bytes(*word), u32::from(byte));
    }
}
