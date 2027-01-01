//! CUDA matmul backend. Loads the driver at run time (`nvcuda.dll` or `libcuda.so.1`), so
//! the binary starts on machines without NVIDIA drivers. Kernels are PTX text that the
//! driver compiles; there is no NVRTC or nvcc involved.
#![allow(unsafe_code)]

pub mod graph;
mod ptx;

use infer_core::accel::Accel;
use infer_core::hardware::DeviceHeld;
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
    mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> Res,
    mem_alloc: unsafe extern "C" fn(*mut DevPtr, usize) -> Res,
    mem_free: unsafe extern "C" fn(DevPtr) -> Res,
    htod: unsafe extern "C" fn(DevPtr, *const c_void, usize) -> Res,
    dtoh: unsafe extern "C" fn(*mut c_void, DevPtr, usize) -> Res,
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
            names.iter().find_map(|n| unsafe { Library::new(*n).ok() }).ok_or_else(|| "NVIDIA driver (nvcuda) not found".to_string())?;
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
                mem_get_info: sym!(lib, b"cuMemGetInfo_v2\0"),
                mem_alloc: sym!(lib, b"cuMemAlloc_v2\0"),
                mem_free: sym!(lib, b"cuMemFree_v2\0"),
                htod: sym!(lib, b"cuMemcpyHtoD_v2\0"),
                dtoh: sym!(lib, b"cuMemcpyDtoH_v2\0"),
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
    /// Compiled sm_52 kernels by type and tokens per warp.
    funcs: HashMap<(GgmlType, usize), *mut c_void>,
    /// Compiled sm_61 dp4a kernels by type and tokens per warp.
    funcs_dp4a: HashMap<(GgmlType, usize), *mut c_void>,
    /// Compiled `quant_q8_1` kernel (sm_61).
    quant_fn: Option<*mut c_void>,
    x: Option<(DevPtr, usize)>,
    y: Option<(DevPtr, usize)>,
    q8: Option<(DevPtr, usize)>,
    used: usize,
    failed: bool,
    held: DeviceHeld,
}

// SAFETY: the raw handles are only used while holding the state mutex, with the context
// made current on the calling thread first.
unsafe impl Send for State {}

pub struct Cuda {
    api: Api,
    ctx: *mut c_void,
    name: String,
    cc: u32,
    use_dp4a: bool,
    budget: usize,
    state: Mutex<State>,
}

// SAFETY: see State. The context handle is an opaque driver pointer.
unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}

impl Drop for Cuda {
    /// Destroying the context frees its allocations and modules, so a program that loads
    /// another model gets the memory back.
    fn drop(&mut self) {
        // SAFETY: `ctx` came from cuCtxCreate and nothing can use it after this.
        unsafe {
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
        let use_dp4a = cc >= 61 && std::env::var_os("DRAGGY_CUDA_NO_DP4A").is_none();
        let mut ctx = std::ptr::null_mut();
        check((api.ctx_create)(&mut ctx, 0, dev)).ok_or("cuCtxCreate failed")?;
        // Built before the next call, so that an error from it destroys the context.
        let mut cuda = Cuda { api, ctx, name, cc, use_dp4a, budget: 0, state: Mutex::new(State::default()) };
        log::debug!("cuda: {} cc={} dp4a={}", cuda.name, cuda.cc, cuda.use_dp4a);
        let (mut free, mut total) = (0usize, 0usize);
        check((cuda.api.mem_get_info)(&mut free, &mut total)).ok_or("cuMemGetInfo failed")?;
        cuda.budget = std::env::var("DRAGGY_VRAM_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|mb| mb << 20)
            .unwrap_or(free.saturating_sub(256 << 20));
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

    unsafe fn func_dp4a(&self, st: &mut State, ty: GgmlType, tile: usize) -> Option<*mut c_void> {
        if let Some(f) = st.funcs_dp4a.get(&(ty, tile)) {
            return Some(*f);
        }
        let k = ptx::kernel(ty)?;
        let src = CString::new(ptx::module_dp4a(&k, tile)?).ok()?;
        let mut module = std::ptr::null_mut();
        if (self.api.module_load)(&mut module, src.as_ptr().cast()) != 0 {
            log::error!("cuda: dp4a PTX for {ty:?} was rejected by the driver");
            return None;
        }
        let mut f = std::ptr::null_mut();
        check((self.api.module_get_function)(&mut f, module, c"mm".as_ptr()))?;
        st.funcs_dp4a.insert((ty, tile), f);
        Some(f)
    }

    unsafe fn quant_fn(&self, st: &mut State) -> Option<*mut c_void> {
        if let Some(f) = st.quant_fn {
            return Some(f);
        }
        let src = CString::new(ptx::quant_q8_1_module()).ok()?;
        let mut module = std::ptr::null_mut();
        if (self.api.module_load)(&mut module, src.as_ptr().cast()) != 0 {
            log::error!("cuda: quant_q8_1 PTX was rejected by the driver");
            return None;
        }
        let mut f = std::ptr::null_mut();
        check((self.api.module_get_function)(&mut f, module, c"quant_q8_1".as_ptr()))?;
        st.quant_fn = Some(f);
        Some(f)
    }

    unsafe fn grow(&self, held: &mut DeviceHeld, slot: &mut Option<(DevPtr, usize)>, need: usize) -> Option<DevPtr> {
        if let Some((p, cap)) = *slot {
            if cap >= need {
                return Some(p);
            }
            (self.api.mem_free)(p);
            held.gave(cap as u64);
            *slot = None;
        }
        let cap = need.max(1 << 16);
        let p = self.alloc(cap)?;
        held.took(cap as u64);
        *slot = Some((p, cap));
        Some(p)
    }
}

impl Accel for Cuda {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn memory_budget(&self) -> Option<u64> {
        Some(self.budget as u64)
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
            st.held.took(data.len() as u64);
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
            // For single-token decode (n == 1), the extra `quant_q8_1` launch costs ~3% vs sm_52;
            // for multi-token prefill (n > 1), sm_61 dp4a gives +38% prompt throughput.
            let dp4a = self.use_dp4a && n > 1 && ptx::supports_dp4a(ty) && cols % 32 == 0;
            // The dp4a kernel reads quantized activations and the other one floats, so the two
            // dp4a functions are taken together or not at all.
            let fast = if dp4a { self.func_dp4a(&mut st, ty, tile).zip(self.quant_fn(&mut st)) } else { None };
            let Some(f) = fast.map(|(f, _)| f).or_else(|| self.func(&mut st, ty, tile)) else { return false };
            let mut xs = st.x.take();
            let xp = self.grow(&mut st.held, &mut xs, n * cols * 4);
            st.x = xs;
            let mut ys = st.y.take();
            let yp = self.grow(&mut st.held, &mut ys, n * rows * 4);
            st.y = ys;
            let (Some(xp), Some(yp)) = (xp, yp) else { return false };
            if (self.api.htod)(xp, x.as_ptr().cast(), n * cols * 4) != 0 {
                return false;
            }
            let act_ptr = if let Some((_, qf)) = fast {
                let qnblk = n * (cols / 32);
                let mut qs = st.q8.take();
                let qp = self.grow(&mut st.held, &mut qs, qnblk * ptx::Q8_1_BYTES);
                st.q8 = qs;
                let Some(qp) = qp else { return false };
                let mut q_x: DevPtr = xp;
                let mut q_q: DevPtr = qp;
                let mut q_n = qnblk as u32;
                let mut qargs: [*mut c_void; 3] =
                    [(&mut q_x as *mut DevPtr).cast(), (&mut q_q as *mut DevPtr).cast(), (&mut q_n as *mut u32).cast()];
                let r = (self.api.launch)(
                    qf,
                    qnblk as c_uint,
                    1,
                    1,
                    32,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    qargs.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                if r != 0 {
                    st.failed = true;
                    log::error!("cuda: quant_q8_1 failed ({r})");
                    return false;
                }
                qp
            } else {
                xp
            };
            let mut a_w: DevPtr = wptr;
            let mut a_x: DevPtr = act_ptr;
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
            let r = (self.api.launch)(f, grid, 1, 1, 32, 1, 1, 0, std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut());
            // The copy back waits for the kernel and reports its errors, so there is no
            // separate synchronize, which would be one more round trip to the driver.
            let r = if r != 0 { r } else { (self.api.dtoh)(out.as_mut_ptr().cast(), yp, n * rows * 4) };
            if r != 0 {
                st.failed = true;
                log::error!("cuda: a matrix product failed ({r})");
                return false;
            }
        }
        true
    }
}

/// Lets one test at a time use the GPU. Together they fill the memory of an 8 GB card.
#[cfg(test)]
pub(crate) fn gpu_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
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
        let use_q8 = n > 1 && ptx::supports_dp4a(ty) && std::env::var_os("DRAGGY_CUDA_NO_DP4A").is_none();
        let x_ref: Vec<f32> = if use_q8 {
            let mut q = vec![0f32; x.len()];
            for (src, dst) in x.chunks_exact(32).zip(q.chunks_exact_mut(32)) {
                let amax = src.iter().fold(0f32, |m, &v| m.max(v.abs()));
                let d = amax / 127.0;
                let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                for (s, o) in src.iter().zip(dst.iter_mut()) {
                    *o = (s * id).round_ties_even().clamp(-127.0, 127.0) * d;
                }
            }
            q
        } else {
            x
        };
        let mut w = vec![0f32; cols];
        for t in 0..n {
            for r in 0..take {
                dequantize_row(ty, &data[(row0 + r) * rb..(row0 + r + 1) * rb], &mut w);
                let want: f64 = w.iter().zip(&x_ref[t * cols..]).map(|(a, b)| *a as f64 * *b as f64).sum();
                let g = got[t * take + r] as f64;
                assert!((g - want).abs() < 1e-3 * (1.0 + want.abs()), "{ty:?} n{n} t{t} r{r}: gpu {g} cpu {want}");
            }
        }
    }

    /// Every supported type must match the CPU dequantizer on random blocks.
    #[test]
    fn kernels_match_cpu_dequant() {
        let _gpu = crate::gpu_test_lock();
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

    #[test]
    fn memory_budget_reports_positive_bytes() {
        let _gpu = crate::gpu_test_lock();
        let Ok(acc) = open("auto") else {
            eprintln!("no CUDA device, skipping");
            return;
        };
        let b = acc.memory_budget().expect("CUDA reports memory_budget");
        assert!(b > 0, "expected positive VRAM budget, got {b}");
    }

    /// A driver made of host memory that refuses the dp4a matrix modules and takes the others.
    /// Its `launch` does what the quantizer and the sm_52 Q8_0 kernel do.
    mod no_dp4a_driver {
        use super::*;

        #[cfg(windows)]
        fn this() -> Library {
            libloading::os::windows::Library::this().unwrap().into()
        }
        #[cfg(unix)]
        fn this() -> Library {
            libloading::os::unix::Library::this().into()
        }

        const MM: *mut c_void = 0x100 as *mut c_void;
        const QUANT: *mut c_void = 0x200 as *mut c_void;

        unsafe extern "C" fn init(_: c_uint) -> Res {
            0
        }
        unsafe extern "C" fn count(_: *mut c_int) -> Res {
            0
        }
        unsafe extern "C" fn device_get(_: *mut c_int, _: c_int) -> Res {
            0
        }
        unsafe extern "C" fn device_name(_: *mut c_char, _: c_int, _: c_int) -> Res {
            0
        }
        unsafe extern "C" fn attribute(_: *mut c_int, _: c_int, _: c_int) -> Res {
            0
        }
        unsafe extern "C" fn ctx_create(_: *mut *mut c_void, _: c_uint, _: c_int) -> Res {
            0
        }
        unsafe extern "C" fn ctx(_: *mut c_void) -> Res {
            0
        }
        unsafe extern "C" fn mem_info(_: *mut usize, _: *mut usize) -> Res {
            0
        }
        // Leaked, which a test can afford.
        unsafe extern "C" fn alloc(p: *mut DevPtr, bytes: usize) -> Res {
            *p = vec![0u64; bytes.div_ceil(8)].leak().as_mut_ptr() as DevPtr;
            0
        }
        unsafe extern "C" fn free(_: DevPtr) -> Res {
            0
        }
        unsafe extern "C" fn htod(dst: DevPtr, src: *const c_void, n: usize) -> Res {
            std::ptr::copy_nonoverlapping(src.cast::<u8>(), dst as *mut u8, n);
            0
        }
        unsafe extern "C" fn dtoh(dst: *mut c_void, src: DevPtr, n: usize) -> Res {
            std::ptr::copy_nonoverlapping(src as *const u8, dst.cast::<u8>(), n);
            0
        }
        unsafe extern "C" fn module_load(m: *mut *mut c_void, src: *const c_void) -> Res {
            let src = CStr::from_ptr(src.cast()).to_str().unwrap();
            *m = std::ptr::null_mut();
            c_int::from(src.contains(".target sm_61") && src.contains(".entry mm("))
        }
        unsafe extern "C" fn get_function(f: *mut *mut c_void, _: *mut c_void, name: *const c_char) -> Res {
            *f = if CStr::from_ptr(name) == c"mm" { MM } else { QUANT };
            0
        }
        #[allow(clippy::too_many_arguments)]
        unsafe extern "C" fn launch(
            f: *mut c_void,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: *mut c_void,
            args: *mut *mut c_void,
            _: *mut *mut c_void,
        ) -> Res {
            let ptr = |i: usize| *(*args.add(i)).cast::<DevPtr>();
            let int = |i: usize| *(*args.add(i)).cast::<u32>() as usize;
            if f == QUANT {
                for b in 0..int(2) {
                    let x = std::slice::from_raw_parts((ptr(0) as *const f32).add(b * 32), 32);
                    let d = x.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                    let out = (ptr(1) as *mut u8).add(b * ptx::Q8_1_BYTES);
                    *out.cast::<f32>() = d;
                    for (i, v) in x.iter().enumerate() {
                        *out.add(8 + i).cast::<i8>() = (v / d).round() as i8;
                    }
                }
                return 0;
            }
            let (rows, cols, row0, n, rb) = (int(3), int(4), int(5), int(6), int(8));
            let mut w = vec![0f32; cols];
            for r in 0..rows {
                let row = std::slice::from_raw_parts((ptr(0) as *const u8).add((row0 + r) * rb), rb);
                dequantize_row(GgmlType::Q8_0, row, &mut w);
                for t in 0..n {
                    let x = std::slice::from_raw_parts((ptr(1) as *const f32).add(t * cols), cols);
                    *(ptr(2) as *mut f32).add(t * rows + r) = w.iter().zip(x).map(|(a, b)| a * b).sum();
                }
            }
            0
        }

        pub fn open() -> Cuda {
            let api = Api {
                _lib: this(),
                init,
                device_get_count: count,
                device_get,
                device_get_name: device_name,
                device_get_attribute: attribute,
                ctx_create,
                ctx_set_current: ctx,
                ctx_destroy: ctx,
                mem_get_info: mem_info,
                mem_alloc: alloc,
                mem_free: free,
                htod,
                dtoh,
                module_load,
                module_get_function: get_function,
                launch,
            };
            let state = Mutex::new(State::default());
            Cuda { api, ctx: std::ptr::null_mut(), name: "fake".into(), cc: 61, use_dp4a: true, budget: 1 << 20, state }
        }
    }

    /// When the driver refuses the dp4a module, the float kernel has to get float activations.
    #[test]
    fn refused_dp4a_module_falls_back_to_float_activations() {
        let acc = no_dp4a_driver::open();
        let (cols, n) = (32usize, 2usize);
        let mut block = vec![0x00, 0x3C]; // A scale of 1.0, then 32 weights of 1.
        block.resize(34, 1u8);
        let id = acc.upload(GgmlType::Q8_0, 1, cols, &block).unwrap();
        let x: Vec<f32> = (0..n * cols).map(|i| if i < cols { 1.0 } else { 2.0 }).collect();
        let mut got = [0f32; 2];
        assert!(acc.matmul(id, 0, 1, &x, n, &mut got));
        assert_eq!(got, [32.0, 64.0]);
        // The weights, and the buffers of the input and the output, which have at least 64 KiB each.
        assert_eq!(acc.state.lock().unwrap().held.bytes(), block.len() as u64 + (2 << 16));
    }
}
