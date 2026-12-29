//! Device-resident quantized matmul launcher reusing `ptx::module_dp4a` (`sm_61`) and
//! `ptx::module` (`sm_52`) directly on `DevPool` pointers (zero H2D/D2H between layers).

use super::buf::{DevPtr, GraphApi, Stream};
use crate::ptx;
use infer_core::quant::GgmlType;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, Mutex};

struct CompiledMatmul {
    funcs: HashMap<(GgmlType, usize), *mut c_void>,
    funcs_dp4a: HashMap<(GgmlType, usize), *mut c_void>,
    quant_fn: Option<*mut c_void>,
}

// SAFETY: driver function handles are immutable once loaded on the context.
unsafe impl Send for CompiledMatmul {}

/// Lazily compiles and launches quantized matrix products on device pointers.
pub struct MatmulOps {
    api: Arc<GraphApi>,
    use_dp4a: bool,
    cache: Mutex<CompiledMatmul>,
}

// SAFETY: all mutable access to `cache` is guarded by `Mutex`.
unsafe impl Send for MatmulOps {}
unsafe impl Sync for MatmulOps {}

unsafe fn load_entry(api: &GraphApi, ptx_src: &str, entry: &str) -> Result<*mut c_void, String> {
    let src = CString::new(ptx_src).map_err(|e| e.to_string())?;
    let name = CString::new(entry).map_err(|e| e.to_string())?;
    let mut module = std::ptr::null_mut();
    if (api.module_load)(&mut module, src.as_ptr().cast()) != 0 {
        return Err(format!("cuModuleLoadData failed for {entry}"));
    }
    let mut func = std::ptr::null_mut();
    if (api.module_get_function)(&mut func, module, name.as_ptr()) != 0 {
        return Err(format!("cuModuleGetFunction failed for {entry}"));
    }
    Ok(func)
}

impl MatmulOps {
    pub fn new(api: Arc<GraphApi>, use_dp4a: bool) -> MatmulOps {
        MatmulOps { api, use_dp4a, cache: Mutex::new(CompiledMatmul { funcs: HashMap::new(), funcs_dp4a: HashMap::new(), quant_fn: None }) }
    }

    pub fn use_dp4a(&self) -> bool {
        self.use_dp4a
    }

    /// Returns whether this kernel uses `dp4a` + `q8_1` activation quantization for `(ty, cols, n)`.
    pub fn will_use_dp4a(&self, ty: GgmlType, cols: usize, n: usize) -> bool {
        self.use_dp4a && n > 1 && cols % 32 == 0 && ptx::supports_dp4a(ty)
    }

    /// Launches `y[t, r] = dot(w[r, :], x[t, :])` for `n` tokens directly on device pointers.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for the matrix, input, output, and (when
    /// `will_use_dp4a` is true) `n * (cols / 32) * ptx::Q8_1_BYTES` scratch bytes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: DevPtr,
        x: DevPtr,
        y: DevPtr,
        q8_scratch: DevPtr,
        rows: usize,
        cols: usize,
        n: usize,
    ) -> Result<(), String> {
        if rows == 0 || n == 0 {
            return Ok(());
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported CUDA weight type {ty:?}"))?;
        if cols % k.be != 0 {
            return Err(format!("cols {cols} not divisible by block size {}", k.be));
        }
        let tile = if n == 1 { 1 } else { ptx::TILE };
        let use_dp4a = self.will_use_dp4a(ty, cols, n);
        let (func, quant_fn) = {
            let mut st = self.cache.lock().map_err(|_| "matmul cache poisoned".to_string())?;
            let qfn = if use_dp4a {
                if let Some(f) = st.quant_fn {
                    Some(f)
                } else {
                    let f = load_entry(&self.api, ptx::quant_q8_1_module(), "quant_q8_1")?;
                    st.quant_fn = Some(f);
                    Some(f)
                }
            } else {
                None
            };
            let f = if use_dp4a {
                if let Some(f) = st.funcs_dp4a.get(&(ty, tile)) {
                    *f
                } else {
                    let ptx_src = ptx::module_dp4a(&k, tile).ok_or_else(|| format!("no dp4a kernel for {ty:?}"))?;
                    let f = load_entry(&self.api, &ptx_src, "mm")?;
                    st.funcs_dp4a.insert((ty, tile), f);
                    f
                }
            } else if let Some(f) = st.funcs.get(&(ty, tile)) {
                *f
            } else {
                let ptx_src = ptx::module(&k, tile);
                let f = load_entry(&self.api, &ptx_src, "mm")?;
                st.funcs.insert((ty, tile), f);
                f
            };
            (f, qfn)
        };

        let mut x_ptr = x;
        if let Some(qfn) = quant_fn {
            let mut nblocks = ((n * cols) / 32) as u32;
            let mut q8_ptr = q8_scratch;
            let mut qparams: [*mut c_void; 3] =
                [std::ptr::from_mut(&mut x_ptr).cast(), std::ptr::from_mut(&mut q8_ptr).cast(), std::ptr::from_mut(&mut nblocks).cast()];
            if (self.api.launch)(qfn, nblocks, 1, 1, 32, 1, 1, 0, stream.raw(), qparams.as_mut_ptr(), std::ptr::null_mut()) != 0 {
                return Err("quant_q8_1 launch failed".into());
            }
            x_ptr = q8_scratch;
        }

        let mut w_ptr = w;
        let mut y_ptr = y;
        let mut rows_u = rows as u32;
        let mut cols_u = cols as u32;
        let mut row0_u = 0u32;
        let mut n_u = n as u32;
        let mut nblk_u = if k.be == 1 { cols as u32 } else { (cols / k.be) as u32 };
        let mut rb_u = ((cols / k.be) * k.bs) as u32;
        let mut params: [*mut c_void; 9] = [
            std::ptr::from_mut(&mut w_ptr).cast(),
            std::ptr::from_mut(&mut x_ptr).cast(),
            std::ptr::from_mut(&mut y_ptr).cast(),
            std::ptr::from_mut(&mut rows_u).cast(),
            std::ptr::from_mut(&mut cols_u).cast(),
            std::ptr::from_mut(&mut row0_u).cast(),
            std::ptr::from_mut(&mut n_u).cast(),
            std::ptr::from_mut(&mut nblk_u).cast(),
            std::ptr::from_mut(&mut rb_u).cast(),
        ];
        let grid = (rows * n.div_ceil(tile)) as u32;
        if (self.api.launch)(func, grid, 1, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err(format!("mm launch failed for {ty:?} ({rows}x{cols}, n={n})"));
        }
        Ok(())
    }
}
