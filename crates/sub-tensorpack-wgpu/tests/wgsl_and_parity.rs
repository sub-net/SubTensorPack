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
