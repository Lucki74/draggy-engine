//! Device memory pool and async CUDA stream wrappers for the whole-token graph backend.
//! Loads driver entry points independently so `crates/infer-cuda/src/lib.rs` stays untouched.

use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};

pub type Res = c_int;
pub type DevPtr = u64;

pub const ALIGN: usize = 256;

/// CUDA driver entry points needed by the graph backend.
pub struct GraphApi {
    _lib: Library,
    pub init: unsafe extern "C" fn(c_uint) -> Res,
    pub device_get_count: unsafe extern "C" fn(*mut c_int) -> Res,
    pub device_get: unsafe extern "C" fn(*mut c_int, c_int) -> Res,
    pub device_get_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> Res,
    pub device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> Res,
    pub ctx_create: unsafe extern "C" fn(*mut *mut c_void, c_uint, c_int) -> Res,
    pub ctx_set_current: unsafe extern "C" fn(*mut c_void) -> Res,
    pub ctx_destroy: unsafe extern "C" fn(*mut c_void) -> Res,
    pub mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> Res,
    pub mem_alloc: unsafe extern "C" fn(*mut DevPtr, usize) -> Res,
    pub mem_free: unsafe extern "C" fn(DevPtr) -> Res,
    pub htod: unsafe extern "C" fn(DevPtr, *const c_void, usize) -> Res,
    pub dtoh: unsafe extern "C" fn(*mut c_void, DevPtr, usize) -> Res,
    pub htod_async: unsafe extern "C" fn(DevPtr, *const c_void, usize, *mut c_void) -> Res,
    pub dtoh_async: unsafe extern "C" fn(*mut c_void, DevPtr, usize, *mut c_void) -> Res,
    pub stream_create: unsafe extern "C" fn(*mut *mut c_void, c_uint) -> Res,
    pub stream_destroy: unsafe extern "C" fn(*mut c_void) -> Res,
    pub stream_sync: unsafe extern "C" fn(*mut c_void) -> Res,
    pub module_load: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> Res,
    pub module_get_function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> Res,
    pub func_set_attr: unsafe extern "C" fn(*mut c_void, c_int, c_int) -> Res,
    pub launch: unsafe extern "C" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> Res,
}

macro_rules! sym {
    ($lib:expr, $name:literal) => {
        *$lib.get($name).map_err(|e| format!("{}: {e}", String::from_utf8_lossy($name)))?
    };
}

impl GraphApi {
    pub fn load() -> Result<GraphApi, String> {
        let names: &[&str] = if cfg!(windows) { &["nvcuda.dll"] } else { &["libcuda.so.1", "libcuda.so"] };
        // SAFETY: loading the vendor driver runs its initializers, which is expected.
        let lib =
            names.iter().find_map(|n| unsafe { Library::new(n).ok() }).ok_or_else(|| "NVIDIA driver (nvcuda) not found".to_string())?;
        // SAFETY: signatures match CUDA driver API headers (`cuda.h`).
        unsafe {
            Ok(GraphApi {
                init: sym!(lib, b"cuInit\0"),
                device_get_count: sym!(lib, b"cuDeviceGetCount\0"),
                device_get: sym!(lib, b"cuDeviceGet\0"),
                device_get_name: sym!(lib, b"cuDeviceGetName\0"),
                device_get_attribute: sym!(lib, b"cuDeviceGetAttribute\0"),
                ctx_create: sym!(lib, b"cuCtxCreate_v2\0"),
                ctx_set_current: sym!(lib, b"cuCtxSetCurrent\0"),
                ctx_destroy: sym!(lib, b"cuCtxDestroy_v2\0"),
                mem_get_info: sym!(lib, b"cuMemGetInfo_v2\0"),
                mem_alloc: sym!(lib, b"cuMemAlloc_v2\0"),
                mem_free: sym!(lib, b"cuMemFree_v2\0"),
                htod: sym!(lib, b"cuMemcpyHtoD_v2\0"),
                dtoh: sym!(lib, b"cuMemcpyDtoH_v2\0"),
                htod_async: sym!(lib, b"cuMemcpyHtoDAsync_v2\0"),
                dtoh_async: sym!(lib, b"cuMemcpyDtoHAsync_v2\0"),
                stream_create: sym!(lib, b"cuStreamCreate\0"),
                stream_destroy: sym!(lib, b"cuStreamDestroy_v2\0"),
                stream_sync: sym!(lib, b"cuStreamSynchronize\0"),
                module_load: sym!(lib, b"cuModuleLoadData\0"),
                module_get_function: sym!(lib, b"cuModuleGetFunction\0"),
                func_set_attr: sym!(lib, b"cuFuncSetAttribute\0"),
                launch: sym!(lib, b"cuLaunchKernel\0"),
                _lib: lib,
            })
        }
    }

    /// Queries the display name for CUDA device ordinal `ord`.
    ///
    /// # Safety
    /// `cuInit(0)` must have succeeded.
    pub unsafe fn device_name(&self, ord: c_int) -> Option<String> {
        let mut dev = 0;
        if (self.device_get)(&mut dev, ord) != 0 {
            return None;
        }
        let mut buf = [0 as c_char; 128];
        if (self.device_get_name)(buf.as_mut_ptr(), 128, dev) != 0 {
            return None;
        }
        Some(format!("{} (cuda)", CStr::from_ptr(buf.as_ptr()).to_string_lossy()))
    }
}

/// Rounds `n` up to a multiple of `align` (must be a non-zero power of two).
pub fn align_up(n: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    n.checked_add(mask).map(|v| v & !mask)
}

/// Computes the usable VRAM budget from an optional `DRAGGY_VRAM_MB` override and driver free bytes.
pub fn vram_budget_bytes(override_mb: Option<&str>, free: usize) -> usize {
    override_mb.and_then(|v| v.parse::<usize>().ok()).map(|mb| mb.saturating_mul(1 << 20)).unwrap_or_else(|| free.saturating_sub(256 << 20))
}

/// Bump allocator backed by a single contiguous device slab (`cuMemAlloc_v2`).
pub struct DevPool {
    api: std::sync::Arc<GraphApi>,
    ctx: *mut c_void,
    base: DevPtr,
    capacity: usize,
    used: usize,
}

// SAFETY: only accessed with exclusive `&mut self` and context made current before freeing.
unsafe impl Send for DevPool {}

impl DevPool {
    /// Allocates a pool of `capacity` bytes (rounded up to [`ALIGN`]) on `ctx`.
    ///
    /// # Safety
    /// `ctx` must be valid and current on the calling thread.
    pub unsafe fn new(api: std::sync::Arc<GraphApi>, ctx: *mut c_void, capacity: usize) -> Result<DevPool, String> {
        let cap = align_up(capacity.max(ALIGN), ALIGN).ok_or("pool capacity overflow")?;
        let mut base: DevPtr = 0;
        if (api.mem_alloc)(&mut base, cap) != 0 {
            return Err(format!("cuMemAlloc_v2({cap}) failed"));
        }
        infer_core::hardware::device_took(cap as u64);
        Ok(DevPool { api, ctx, base, capacity: cap, used: 0 })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn used(&self) -> usize {
        self.used
    }

    pub fn remaining(&self) -> usize {
        self.capacity.saturating_sub(self.used)
    }

    /// Reserves a 256-byte-aligned slice inside the pool.
    pub fn alloc(&mut self, bytes: usize) -> Option<DevPtr> {
        let size = align_up(bytes.max(1), ALIGN)?;
        let next = self.used.checked_add(size)?;
        if next > self.capacity {
            return None;
        }
        let ptr = self.base + self.used as u64;
        self.used = next;
        Some(ptr)
    }

    /// Reclaims all allocations in the pool (for per-batch scratch reuse).
    pub fn reset(&mut self) {
        self.used = 0;
    }
}

impl Drop for DevPool {
    fn drop(&mut self) {
        if self.base != 0 {
            // SAFETY: `self.base` came from `cuMemAlloc_v2` on `self.ctx`.
            unsafe {
                let _ = (self.api.ctx_set_current)(self.ctx);
                let _ = (self.api.mem_free)(self.base);
            }
            infer_core::hardware::device_gave(self.capacity as u64);
        }
    }
}

/// Owned CUDA stream handle (`cuStreamCreate` / `cuStreamDestroy_v2`).
pub struct Stream {
    api: std::sync::Arc<GraphApi>,
    ctx: *mut c_void,
    raw: *mut c_void,
}

// SAFETY: stream handles are opaque driver pointers synchronized before destruction.
unsafe impl Send for Stream {}

impl Stream {
    /// Creates a new stream on `ctx`.
    ///
    /// # Safety
    /// `ctx` must be valid and current on the calling thread.
    pub unsafe fn new(api: std::sync::Arc<GraphApi>, ctx: *mut c_void) -> Result<Stream, String> {
        let mut raw = std::ptr::null_mut();
        if (api.stream_create)(&mut raw, 0) != 0 {
            return Err("cuStreamCreate failed".into());
        }
        Ok(Stream { api, ctx, raw })
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    /// # Safety
    /// `self.ctx` must be current on the calling thread.
    pub unsafe fn sync(&self) -> Result<(), String> {
        if (self.api.stream_sync)(self.raw) != 0 {
            return Err("cuStreamSynchronize failed".into());
        }
        Ok(())
    }

    /// # Safety
    /// `dst` must be valid device memory of at least `src.len()` bytes; `self.ctx` must be current.
    pub unsafe fn htod_async(&self, dst: DevPtr, src: &[u8]) -> Result<(), String> {
        if src.is_empty() {
            return Ok(());
        }
        if (self.api.htod_async)(dst, src.as_ptr().cast(), src.len(), self.raw) != 0 {
            return Err("cuMemcpyHtoDAsync_v2 failed".into());
        }
        Ok(())
    }

    /// # Safety
    /// `src` must be valid device memory of at least `dst.len()` bytes; `self.ctx` must be current.
    pub unsafe fn dtoh_async(&self, dst: &mut [u8], src: DevPtr) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        if (self.api.dtoh_async)(dst.as_mut_ptr().cast(), src, dst.len(), self.raw) != 0 {
            return Err("cuMemcpyDtoHAsync_v2 failed".into());
        }
        Ok(())
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: stream belongs to `self.ctx`.
            unsafe {
                let _ = (self.api.ctx_set_current)(self.ctx);
                let _ = (self.api.stream_sync)(self.raw);
                let _ = (self.api.stream_destroy)(self.raw);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_up_rounds_to_256_and_checks_overflow() {
        assert_eq!(align_up(0, ALIGN), Some(0));
        assert_eq!(align_up(1, ALIGN), Some(256));
        assert_eq!(align_up(256, ALIGN), Some(256));
        assert_eq!(align_up(257, ALIGN), Some(512));
        assert_eq!(align_up(usize::MAX, ALIGN), None);
    }

    #[test]
    fn vram_budget_honors_override_and_reserve() {
        let gib = 1usize << 30;
        assert_eq!(vram_budget_bytes(None, 8 * gib), 8 * gib - (256 << 20));
        assert_eq!(vram_budget_bytes(None, 128 << 20), 0);
        assert_eq!(vram_budget_bytes(Some("4096"), 8 * gib), 4096 << 20);
        assert_eq!(vram_budget_bytes(Some("invalid"), 8 * gib), 8 * gib - (256 << 20));
        assert_eq!(vram_budget_bytes(Some(&usize::MAX.to_string()), 8 * gib), usize::MAX);
    }
}
