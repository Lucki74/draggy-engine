//! CUDA matmul backend. Loads the driver at run time (`nvcuda.dll` or `libcuda.so.1`), so
//! the binary starts on machines without NVIDIA drivers. Kernels are PTX text that the
//! driver compiles; there is no NVRTC or nvcc involved.
#![allow(unsafe_code)]

mod ptx;

use infer_core::accel::Accel;
use infer_core::quant::GgmlType;
use libloading::Library;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::{Arc, Mutex};

type Res = c_int;
type DevPtr = u64;

/// Driver entry points, resolved once.
struct Api {
    _lib: Library,
    init: unsafe extern "C" fn(c_uint) -> Res,
    device_get_count: unsafe extern "C" fn(*mut c_int) -> Res,
    device_get: unsafe extern "C" fn(*mut c_int, c_int) -> Res,
    device_get_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> Res,
    device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> Res,
    ctx_create: unsafe extern "C" fn(*mut *mut c_void, c_uint, c_int) -> Res,
    ctx_set_current: unsafe extern "C" fn(*mut c_void) -> Res,
    ctx_destroy: unsafe extern "C" fn(*mut c_void) -> Res,
    stream_create: unsafe extern "C" fn(*mut *mut c_void, c_uint) -> Res,
    stream_destroy: unsafe extern "C" fn(*mut c_void) -> Res,
    stream_sync: unsafe extern "C" fn(*mut c_void) -> Res,
    mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> Res,
    mem_alloc: unsafe extern "C" fn(*mut DevPtr, usize) -> Res,
    mem_free: unsafe extern "C" fn(DevPtr) -> Res,
    mem_alloc_host: unsafe extern "C" fn(*mut *mut c_void, usize) -> Res,
    mem_free_host: unsafe extern "C" fn(*mut c_void) -> Res,
    htod: unsafe extern "C" fn(DevPtr, *const c_void, usize) -> Res,
    htod_async: unsafe extern "C" fn(DevPtr, *const c_void, usize, *mut c_void) -> Res,
    dtoh_async: unsafe extern "C" fn(*mut c_void, DevPtr, usize, *mut c_void) -> Res,
    module_load: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> Res,
    module_get_function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> Res,
    launch: unsafe extern "C" fn(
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

impl Api {
    fn load() -> Result<Api, String> {
        let names: &[&str] = if cfg!(windows) { &["nvcuda.dll"] } else { &["libcuda.so.1", "libcuda.so"] };
        // SAFETY: loading the vendor driver runs its initializers, which is the point.
        let lib =
            names.iter().find_map(|n| unsafe { Library::new(n).ok() }).ok_or_else(|| "NVIDIA driver (nvcuda) not found".to_string())?;
        // SAFETY: each symbol is a documented CUDA driver entry point and the signatures
        // above match cuda.h. The `_v2` names are the ones cuda.h maps the plain names to.
        unsafe {
            Ok(Api {
                init: sym!(lib, b"cuInit\0"),
                device_get_count: sym!(lib, b"cuDeviceGetCount\0"),
                device_get: sym!(lib, b"cuDeviceGet\0"),
                device_get_name: sym!(lib, b"cuDeviceGetName\0"),
                device_get_attribute: sym!(lib, b"cuDeviceGetAttribute\0"),
                ctx_create: sym!(lib, b"cuCtxCreate_v2\0"),
                ctx_set_current: sym!(lib, b"cuCtxSetCurrent\0"),
                ctx_destroy: sym!(lib, b"cuCtxDestroy_v2\0"),
                stream_create: sym!(lib, b"cuStreamCreate\0"),
                stream_destroy: sym!(lib, b"cuStreamDestroy_v2\0"),
                stream_sync: sym!(lib, b"cuStreamSynchronize\0"),
                mem_get_info: sym!(lib, b"cuMemGetInfo_v2\0"),
                mem_alloc: sym!(lib, b"cuMemAlloc_v2\0"),
                mem_free: sym!(lib, b"cuMemFree_v2\0"),
                mem_alloc_host: sym!(lib, b"cuMemAllocHost_v2\0"),
                mem_free_host: sym!(lib, b"cuMemFreeHost\0"),
                htod: sym!(lib, b"cuMemcpyHtoD_v2\0"),
                htod_async: sym!(lib, b"cuMemcpyHtoDAsync_v2\0"),
                dtoh_async: sym!(lib, b"cuMemcpyDtoHAsync_v2\0"),
                module_load: sym!(lib, b"cuModuleLoadData\0"),
                module_get_function: sym!(lib, b"cuModuleGetFunction\0"),
                launch: sym!(lib, b"cuLaunchKernel\0"),
                _lib: lib,
            })
        }
    }
}

struct Tensor {
    ptr: DevPtr,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

#[derive(Default)]
struct State {
    tensors: Vec<Tensor>,
    /// Compiled kernels by type and tokens per warp.
    funcs: HashMap<(GgmlType, usize), *mut c_void>,
    /// Grow-only device buffers for activations and outputs.
    x: Option<(DevPtr, usize)>,
    y: Option<(DevPtr, usize)>,
    /// Grow-only pinned host staging buffers for async copies.
    hx: Option<(*mut c_void, usize)>,
    hy: Option<(*mut c_void, usize)>,
    used: usize,
    failed: bool,
}

// SAFETY: the raw handles are only used while holding the state mutex, with the context
// made current on the calling thread first.
unsafe impl Send for State {}

pub struct Cuda {
    api: Api,
    ctx: *mut c_void,
    stream: *mut c_void,
    name: String,
    cc: u32,
    budget: usize,
    state: Mutex<State>,
}

// SAFETY: see State. The context handle is an opaque driver pointer.
unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}

impl Drop for Cuda {
    /// Synchronizes the stream, frees pinned host staging and scratch device buffers,
    /// destroys the stream, then destroys the context (which frees weights and modules).
    fn drop(&mut self) {
        // SAFETY: `ctx` and `stream` came from CUDA driver creation calls and nothing can
        // use them after Drop runs.
        unsafe {
            let _ = (self.api.ctx_set_current)(self.ctx);
            if !self.stream.is_null() {
                let _ = (self.api.stream_sync)(self.stream);
            }
            if let Ok(mut st) = self.state.lock() {
                if let Some((p, _)) = st.hx.take() {
                    let _ = (self.api.mem_free_host)(p);
                }
                if let Some((p, _)) = st.hy.take() {
                    let _ = (self.api.mem_free_host)(p);
                }
                if let Some((p, _)) = st.x.take() {
                    let _ = (self.api.mem_free)(p);
                }
                if let Some((p, _)) = st.y.take() {
                    let _ = (self.api.mem_free)(p);
                }
            }
            if !self.stream.is_null() {
                let _ = (self.api.stream_destroy)(self.stream);
            }
            (self.api.ctx_destroy)(self.ctx);
        }
    }
}

fn check(r: Res) -> Option<()> {
    (r == 0).then_some(())
}

/// Device names, in the order `open` indexes them. Empty without an NVIDIA driver.
pub fn list() -> Vec<String> {
    let Ok(api) = Api::load() else { return Vec::new() };
    // SAFETY: plain driver queries into local buffers.
    unsafe {
        if (api.init)(0) != 0 {
            return Vec::new();
        }
        let mut n = 0;
        if (api.device_get_count)(&mut n) != 0 {
            return Vec::new();
        }
        (0..n).filter_map(|i| device_name(&api, i)).collect()
    }
}

unsafe fn device_name(api: &Api, i: c_int) -> Option<String> {
    let mut dev = 0;
    check((api.device_get)(&mut dev, i))?;
    let mut buf = [0 as c_char; 128];
    check((api.device_get_name)(buf.as_mut_ptr(), 128, dev))?;
    Some(format!("{} (cuda)", CStr::from_ptr(buf.as_ptr()).to_string_lossy()))
}

/// `sel` is empty or an ordinal. Uses a quarter-GiB margin below the free memory the
/// driver reports as the weight budget.
pub fn open(sel: &str) -> Result<Arc<dyn Accel>, String> {
    let api = Api::load()?;
    let ord: c_int = match sel.trim() {
        "" | "auto" => 0,
        s => s.parse().map_err(|_| format!("no CUDA device '{s}'"))?,
    };
    // SAFETY: driver calls with valid out-pointers; `Cuda` destroys the context when dropped.
    unsafe {
        check((api.init)(0)).ok_or("cuInit failed")?;
        let mut n = 0;
        check((api.device_get_count)(&mut n)).ok_or("cuDeviceGetCount failed")?;
        if ord < 0 || ord >= n {
            return Err(format!("no CUDA device '{sel}' ({n} found)"));
        }
        let name = device_name(&api, ord).ok_or("cuDeviceGetName failed")?;
        let mut dev = 0;
        check((api.device_get)(&mut dev, ord)).ok_or("cuDeviceGet failed")?;
        // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, MINOR = 76.
        let (mut major, mut minor) = (5 as c_int, 2 as c_int);
        let cc = if (api.device_get_attribute)(&mut major, 75, dev) == 0 && (api.device_get_attribute)(&mut minor, 76, dev) == 0 {
            (major as u32) * 10 + (minor as u32)
        } else {
            52
        };
        let mut ctx = std::ptr::null_mut();
        check((api.ctx_create)(&mut ctx, 0, dev)).ok_or("cuCtxCreate failed")?;
        // Built before subsequent fallible calls so Drop always destroys the context.
        let mut cuda = Cuda { api, ctx, stream: std::ptr::null_mut(), name, cc, budget: 0, state: Mutex::new(State::default()) };
        let mut stream = std::ptr::null_mut();
        check((cuda.api.stream_create)(&mut stream, 0)).ok_or("cuStreamCreate failed")?;
        cuda.stream = stream;
        let (mut free, mut total) = (0usize, 0usize);
        check((cuda.api.mem_get_info)(&mut free, &mut total)).ok_or("cuMemGetInfo failed")?;
        cuda.budget = std::env::var("DRAGGY_VRAM_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|mb| mb << 20)
            .unwrap_or(free.saturating_sub(256 << 20));
        log::debug!("cuda: {} cc={}", cuda.name, cuda.cc);
        Ok(Arc::new(cuda))
    }
}

impl Cuda {
    unsafe fn alloc(&self, bytes: usize) -> Option<DevPtr> {
        let mut p = 0;
        check((self.api.mem_alloc)(&mut p, bytes.max(4)))?;
        Some(p)
    }

    unsafe fn func(&self, st: &mut State, ty: GgmlType, tile: usize) -> Option<*mut c_void> {
        if let Some(f) = st.funcs.get(&(ty, tile)) {
            return Some(*f);
        }
        let k = ptx::kernel(ty)?;
        let src = CString::new(ptx::module(&k, tile)).ok()?;
        let mut module = std::ptr::null_mut();
        if (self.api.module_load)(&mut module, src.as_ptr().cast()) != 0 {
            log::error!("cuda: PTX for {ty:?} was rejected by the driver");
            return None;
        }
        let mut f = std::ptr::null_mut();
        check((self.api.module_get_function)(&mut f, module, c"mm".as_ptr()))?;
        st.funcs.insert((ty, tile), f);
        Some(f)
    }

    unsafe fn grow(&self, slot: &mut Option<(DevPtr, usize)>, need: usize) -> Option<DevPtr> {
        if let Some((p, cap)) = *slot {
            if cap >= need {
                return Some(p);
            }
            (self.api.mem_free)(p);
            *slot = None;
        }
        let cap = need.max(1 << 16).next_power_of_two();
        let p = self.alloc(cap)?;
        *slot = Some((p, cap));
        Some(p)
    }

    unsafe fn grow_host(&self, slot: &mut Option<(*mut c_void, usize)>, need: usize) -> Option<*mut c_void> {
        if let Some((p, cap)) = *slot {
            if cap >= need {
                return Some(p);
            }
            (self.api.mem_free_host)(p);
            *slot = None;
        }
        let cap = need.max(1 << 16).next_power_of_two();
        let mut p = std::ptr::null_mut();
        check((self.api.mem_alloc_host)(&mut p, cap))?;
        *slot = Some((p, cap));
        Some(p)
    }
}

impl Accel for Cuda {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn upload(&self, ty: GgmlType, rows: usize, cols: usize, data: &[u8]) -> Option<u64> {
        let k = ptx::kernel(ty)?;
        if cols % k.be != 0 || rows == 0 || data.len() != rows * (cols / k.be) * k.bs {
            return None;
        }
        let mut st = self.state.lock().ok()?;
        if st.failed || st.used + data.len() > self.budget || data.len() >= u32::MAX as usize {
            return None;
        }
        // SAFETY: the context is made current, `data` outlives the synchronous copy, and the
        // allocation is at least `data.len()` bytes.
        unsafe {
            check((self.api.ctx_set_current)(self.ctx))?;
            self.func(&mut st, ty, 1)?;
            self.func(&mut st, ty, ptx::TILE)?;
            let ptr = self.alloc(data.len())?;
            if (self.api.htod)(ptr, data.as_ptr().cast(), data.len()) != 0 {
                (self.api.mem_free)(ptr);
                return None;
            }
            st.used += data.len();
            st.tensors.push(Tensor { ptr, ty, rows, cols, row_bytes: cols / k.be * k.bs });
            Some(st.tensors.len() as u64 - 1)
        }
    }

    fn matmul(&self, id: u64, row0: usize, rows: usize, x: &[f32], n: usize, out: &mut [f32]) -> bool {
        let Ok(mut st) = self.state.lock() else { return false };
        if st.failed || n == 0 {
            return false;
        }
        let Some(t) = st.tensors.get(id as usize) else { return false };
        let (ty, wptr, trows, cols, rb) = (t.ty, t.ptr, t.rows, t.cols, t.row_bytes);
        if row0 + rows > trows || x.len() < n * cols || out.len() < n * rows || n * rows >= u32::MAX as usize {
            return false;
        }
        // Nothing to compute. The driver refuses an empty grid, which would turn the backend off.
        if rows == 0 {
            return true;
        }
        let Some(k) = ptx::kernel(ty) else { return false };
        // SAFETY: the context is current; device buffers are sized for `n * cols` and
        // `n * rows` floats; kernel arguments match the PTX signature in order and width.
        unsafe {
            if check((self.api.ctx_set_current)(self.ctx)).is_none() {
                return false;
            }
            let tile = if n == 1 { 1 } else { ptx::TILE };
            let Some(f) = self.func(&mut st, ty, tile) else { return false };
            let x_bytes = n * cols * 4;
            let y_bytes = n * rows * 4;
            let mut xs = st.x.take();
            let xp = self.grow(&mut xs, x_bytes);
            st.x = xs;
            let mut ys = st.y.take();
            let yp = self.grow(&mut ys, y_bytes);
            st.y = ys;
            let mut hxs = st.hx.take();
            let hxp = self.grow_host(&mut hxs, x_bytes);
            st.hx = hxs;
            let mut hys = st.hy.take();
            let hyp = self.grow_host(&mut hys, y_bytes);
            st.hy = hys;
            let (Some(xp), Some(yp), Some(hxp), Some(hyp)) = (xp, yp, hxp, hyp) else { return false };
            std::ptr::copy_nonoverlapping(x.as_ptr(), hxp.cast::<f32>(), n * cols);
            let r = (self.api.htod_async)(xp, hxp, x_bytes, self.stream);
            if r != 0 {
                st.failed = true;
                log::error!("cuda: HtoDAsync failed ({r})");
                return false;
            }
            let mut a_w: DevPtr = wptr;
            let mut a_x: DevPtr = xp;
            let mut a_y: DevPtr = yp;
            let mut a_rows = rows as u32;
            let mut a_cols = cols as u32;
            let mut a_row0 = row0 as u32;
            let mut a_n = n as u32;
            let mut a_nblk = (cols / k.be) as u32;
            let mut a_rb = rb as u32;
            let mut args: [*mut c_void; 9] = [
                (&mut a_w as *mut DevPtr).cast(),
                (&mut a_x as *mut DevPtr).cast(),
                (&mut a_y as *mut DevPtr).cast(),
                (&mut a_rows as *mut u32).cast(),
                (&mut a_cols as *mut u32).cast(),
                (&mut a_row0 as *mut u32).cast(),
                (&mut a_n as *mut u32).cast(),
                (&mut a_nblk as *mut u32).cast(),
                (&mut a_rb as *mut u32).cast(),
            ];
            let grid = (rows * n.div_ceil(tile)) as c_uint;
            let r = (self.api.launch)(f, grid, 1, 1, 32, 1, 1, 0, self.stream, args.as_mut_ptr(), std::ptr::null_mut());
            let r = if r != 0 { r } else { (self.api.dtoh_async)(hyp, yp, y_bytes, self.stream) };
            let r = if r != 0 { r } else { (self.api.stream_sync)(self.stream) };
            if r != 0 {
                st.failed = true;
                log::error!("cuda: a matrix product failed ({r})");
                return false;
            }
            std::ptr::copy_nonoverlapping(hyp.cast::<f32>(), out.as_mut_ptr(), n * rows);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infer_core::quant::dequantize_row;

    fn lcg(s: &mut u64) -> u32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*s >> 33) as u32
    }

    fn check_product(acc: &dyn Accel, id: u64, ty: GgmlType, data: &[u8], cols: usize, n: usize, seed: &mut u64) {
        let k = ptx::kernel(ty).unwrap();
        let rb = cols / k.be * k.bs;
        let x: Vec<f32> = (0..n * cols).map(|_| (lcg(seed) % 2000) as f32 / 1000.0 - 1.0).collect();
        let (row0, take) = (5usize, 30usize);
        let mut got = vec![0f32; n * take];
        assert!(acc.matmul(id, row0, take, &x, n, &mut got), "matmul {ty:?}");
        let mut w = vec![0f32; cols];
        for t in 0..n {
            for r in 0..take {
                dequantize_row(ty, &data[(row0 + r) * rb..(row0 + r + 1) * rb], &mut w);
                let want: f64 = w.iter().zip(&x[t * cols..]).map(|(a, b)| *a as f64 * *b as f64).sum();
                let g = got[t * take + r] as f64;
                assert!((g - want).abs() < 1e-3 * (1.0 + want.abs()), "{ty:?} n{n} t{t} r{r}: gpu {g} cpu {want}");
            }
        }
    }

    /// Every supported type must match the CPU dequantizer on random blocks.
    #[test]
    fn kernels_match_cpu_dequant() {
        let Ok(acc) = open("auto") else {
            eprintln!("no CUDA device, skipping");
            return;
        };
        let cases: [(GgmlType, &[usize]); 16] = [
            (GgmlType::F32, &[]),
            (GgmlType::F16, &[0]),
            (GgmlType::Bf16, &[]),
            (GgmlType::Q8_0, &[0]),
            (GgmlType::Q4_0, &[0]),
            (GgmlType::Q4_1, &[0, 2]),
            (GgmlType::Q5_0, &[0]),
            (GgmlType::Q5_1, &[0, 2]),
            (GgmlType::Mxfp4, &[]),
            (GgmlType::Iq4Nl, &[0]),
            (GgmlType::Iq4Xs, &[0]),
            (GgmlType::Q2K, &[80, 82]),
            (GgmlType::Q3K, &[108]),
            (GgmlType::Q4K, &[0, 2]),
            (GgmlType::Q5K, &[0, 2]),
            (GgmlType::Q6K, &[208]),
        ];
        let (rows, cols) = (37usize, 512usize);
        let mut seed = 11u64;
        for (ty, scales) in cases {
            let k = ptx::kernel(ty).unwrap();
            let rb = cols / k.be * k.bs;
            let mut data: Vec<u8> = (0..rows * rb).map(|_| lcg(&mut seed) as u8).collect();
            if ty == GgmlType::F32 {
                for c in data.chunks_exact_mut(4) {
                    c.copy_from_slice(&((lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0).to_le_bytes());
                }
            }
            if ty == GgmlType::Bf16 {
                for c in data.chunks_exact_mut(2) {
                    let v = (lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0;
                    c.copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
                }
            }
            if ty == GgmlType::Mxfp4 {
                for r in 0..rows {
                    for b in 0..cols / k.be {
                        data[r * rb + b * k.bs] = 120 + (lcg(&mut seed) % 9) as u8;
                    }
                }
            }
            for r in 0..rows {
                for b in 0..cols / k.be {
                    for &o in scales {
                        let h = 0x3400u16 + (lcg(&mut seed) % 0x0400) as u16;
                        let at = r * rb + b * k.bs + o;
                        data[at..at + 2].copy_from_slice(&h.to_le_bytes());
                    }
                }
            }
            let id = acc.upload(ty, rows, cols, &data).unwrap_or_else(|| panic!("upload {ty:?}"));
            // One token, a part of a tile, a full one and several with a rest.
            for n in [1, 3, 8, 19] {
                check_product(&*acc, id, ty, &data, cols, n, &mut seed);
            }
        }
    }

    /// Exercises grow-only pinned host and device staging buffers past the 64 KiB initial cap.
    #[test]
    fn growing_buffers_match_cpu() {
        let Ok(acc) = open("auto") else {
            eprintln!("no CUDA device, skipping");
            return;
        };
        let (rows, cols) = (37usize, 512usize);
        let mut seed = 99u64;
        let k = ptx::kernel(GgmlType::Q4K).unwrap();
        let rb = cols / k.be * k.bs;
        let mut data: Vec<u8> = (0..rows * rb).map(|_| lcg(&mut seed) as u8).collect();
        for r in 0..rows {
            for b in 0..cols / k.be {
                for o in [0usize, 2] {
                    let h = 0x3400u16 + (lcg(&mut seed) % 0x0400) as u16;
                    let at = r * rb + b * k.bs + o;
                    data[at..at + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        let id = acc.upload(GgmlType::Q4K, rows, cols, &data).expect("upload Q4K");
        // n=1 -> 2 KiB, n=16 -> 32 KiB, n=64 -> 128 KiB (forces grow), n=128 -> 256 KiB (forces grow).
        for n in [1usize, 16, 64, 128] {
            check_product(&*acc, id, GgmlType::Q4K, &data, cols, n, &mut seed);
        }
    }
}
