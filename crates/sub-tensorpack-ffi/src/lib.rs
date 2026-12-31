//! Panic-safe C99 FFI bindings for `SubTensorPack`.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_tensorpack_core::{
    decode_tensor, decode_tile_into, encode_tensor, read_header, CodecMode, EncodeOptions,
    TensorDtype, TensorSpec,
};

pub const SUB_TENSORPACK_OK: i32 = 0;
pub const SUB_TENSORPACK_ERR_NULL: i32 = 1;
pub const SUB_TENSORPACK_ERR_ARG: i32 = 2;
pub const SUB_TENSORPACK_ERR_CODEC: i32 = 3;
pub const SUB_TENSORPACK_ERR_PANIC: i32 = 4;

static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").expect("empty CString"));
}

fn set_error(msg: &str) {
    let clean = msg.replace('\0', " ");
    let cs = CString::new(clean).unwrap_or_else(|_| CString::new("error").expect("valid"));
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = cs;
    });
}

fn clear_error() {
    set_error("");
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SubStnInfo {
    pub version: u8,
    pub codec_mode: u8,
    pub dtype: u8,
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

#[no_mangle]
pub extern "C" fn sub_tensorpack_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn sub_tensorpack_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// # Safety
/// `stn` must point to `stn_len` readable bytes, and `out_info` must be valid for writes.
#[no_mangle]
pub unsafe extern "C" fn sub_tensorpack_info(
    stn: *const u8,
    stn_len: usize,
    out_info: *mut SubStnInfo,
) -> i32 {
    if stn.is_null() || out_info.is_null() {
        set_error("null pointer argument");
        return SUB_TENSORPACK_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let bytes = unsafe { slice::from_raw_parts(stn, stn_len) };
        let hdr = read_header(bytes)?;
        unsafe {
            ptr::write(
                out_info,
                SubStnInfo {
                    version: hdr.version,
                    codec_mode: hdr.codec_mode as u8,
                    dtype: hdr.dtype as u8,
                    flags: hdr.flags,
                    rank: hdr.rank,
                    dims: hdr.dims,
                    tile_m: hdr.tile_m,
                    tile_k: hdr.tile_k,
                    tile_count: hdr.tile_count,
                    table_len: hdr.table_len,
                    raw_byte_len: hdr.raw_byte_len,
                    payload_byte_len: hdr.payload_byte_len,
                },
            );
        }
        Ok::<(), sub_tensorpack_core::TensorError>(())
    }));
    match res {
        Ok(Ok(())) => {
            clear_error();
            SUB_TENSORPACK_OK
        }
        Ok(Err(e)) => {
            set_error(&e.to_string());
            SUB_TENSORPACK_ERR_CODEC
        }
        Err(_) => {
            set_error("panic caught in sub_tensorpack_info");
            SUB_TENSORPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `raw` must point to `raw_len` readable bytes; `out_ptr` and `out_len` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_tensorpack_encode(
    codec_mode: u8,
    dtype: u8,
    rows: u32,
    cols: u32,
    tile_m: u16,
    tile_k: u16,
    raw: *const u8,
    raw_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if raw.is_null() || out_ptr.is_null() || out_len.is_null() {
        set_error("null pointer argument");
        return SUB_TENSORPACK_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let mode = CodecMode::from_u8(codec_mode)?;
        let dt = TensorDtype::from_u8(dtype)?;
        let spec = TensorSpec {
            dtype: dt,
            rank: 2,
            dims: [1, 1, rows, cols],
            has_aux_scales: dt == TensorDtype::Mxfp4E2M1 && mode == CodecMode::MxCodeVq,
        };
        let opts = EncodeOptions {
            codec_mode: mode,
            tile_m,
            tile_k,
            ..EncodeOptions::default()
        };
        let input = unsafe { slice::from_raw_parts(raw, raw_len) };
        let mut encoded = encode_tensor(&spec, input, &opts)?;
        encoded.shrink_to_fit();
        let len = encoded.len();
        let ptr = encoded.as_mut_ptr();
        std::mem::forget(encoded);
        unsafe {
            *out_ptr = ptr;
            *out_len = len;
        }
        Ok::<(), sub_tensorpack_core::TensorError>(())
    }));
    match res {
        Ok(Ok(())) => {
            clear_error();
            SUB_TENSORPACK_OK
        }
        Ok(Err(e)) => {
            set_error(&e.to_string());
            SUB_TENSORPACK_ERR_ARG
        }
        Err(_) => {
            set_error("panic caught in sub_tensorpack_encode");
            SUB_TENSORPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `stn` must point to `stn_len` readable bytes; `out_ptr` and `out_len` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_tensorpack_decode(
    stn: *const u8,
    stn_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if stn.is_null() || out_ptr.is_null() || out_len.is_null() {
        set_error("null pointer argument");
        return SUB_TENSORPACK_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let input = unsafe { slice::from_raw_parts(stn, stn_len) };
        let mut decoded = decode_tensor(input)?;
        decoded.shrink_to_fit();
        let len = decoded.len();
        let ptr = decoded.as_mut_ptr();
        std::mem::forget(decoded);
        unsafe {
            *out_ptr = ptr;
            *out_len = len;
        }
        Ok::<(), sub_tensorpack_core::TensorError>(())
    }));
    match res {
        Ok(Ok(())) => {
            clear_error();
            SUB_TENSORPACK_OK
        }
        Ok(Err(e)) => {
            set_error(&e.to_string());
            SUB_TENSORPACK_ERR_CODEC
        }
        Err(_) => {
            set_error("panic caught in sub_tensorpack_decode");
            SUB_TENSORPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `stn` must be readable for `stn_len` bytes; `dst` writable for `dst_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn sub_tensorpack_decode_tile_into(
    stn: *const u8,
    stn_len: usize,
    tile_idx: u32,
    dst: *mut u8,
    dst_len: usize,
    out_written: *mut usize,
) -> i32 {
    if stn.is_null() || dst.is_null() || out_written.is_null() {
        set_error("null pointer argument");
        return SUB_TENSORPACK_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let input = unsafe { slice::from_raw_parts(stn, stn_len) };
        let output = unsafe { slice::from_raw_parts_mut(dst, dst_len) };
        let written = decode_tile_into(input, tile_idx, output)?;
        unsafe {
            *out_written = written;
        }
        Ok::<(), sub_tensorpack_core::TensorError>(())
    }));
    match res {
        Ok(Ok(())) => {
            clear_error();
            SUB_TENSORPACK_OK
        }
        Ok(Err(e)) => {
            set_error(&e.to_string());
            SUB_TENSORPACK_ERR_CODEC
        }
        Err(_) => {
            set_error("panic caught in sub_tensorpack_decode_tile_into");
            SUB_TENSORPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `ptr` and `len` must match a buffer previously returned by this library.
#[no_mangle]
pub unsafe extern "C" fn sub_tensorpack_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    unsafe {
        drop(Vec::from_raw_parts(ptr, len, len));
    }
}
