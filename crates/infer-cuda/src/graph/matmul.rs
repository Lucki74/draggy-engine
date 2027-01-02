//! Device-resident quantized matmul launcher routing `n >= 16` (`Q8_0`, `Q4_K`, `Q6_K`)
//! to `sm_80` INT8 Tensor Core `MmaMatmul`, `n > 1` to `sm_61` `ptx::module_dp4a`, and
//! `n == 1` / fallback types to `ptx::module` (`sm_52`). Supports shared `Q8_1` activation
//! quantization so projection groups (`Q/K/V`, `gate/up`) quantize once.

use super::buf::{DevPtr, GraphApi, Stream};
use super::gemv::{self, GemvFast};
use super::matmul_f16_mma::{self, F16MmaMatmul};
#[path = "matmul_f16_slab.rs"]
mod matmul_f16_slab;
use super::matmul_mma::{self, MmaMatmul};
use super::matmul_mma_64::{self, Mma64Matmul};
use super::matmul_mma_tiled::{self, MmaTiledMatmul};
use crate::ptx;
use infer_core::quant::GgmlType;
use matmul_f16_slab::F16SlabMatmul;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, Mutex};

const MMA_MIN_N: usize = 16;
const MMA_TILED_MIN_N: usize = 32;
const MMA_64_MIN_N: usize = 64;
const MMA_F16_MIN_N: usize = 64;
const MMA_F16_128_MIN_N: usize = 128;
const SLAB_Q6K_MIN_N: usize = 512;
const SLAB_Q8_0_MIN_N: usize = 64;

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
    use_gemv: bool,
    gemv: GemvFast,
    mma: MmaMatmul,
    mma_tiled: MmaTiledMatmul,
    mma_64: Mma64Matmul,
    f16_mma: F16MmaMatmul,
    f16_slab: F16SlabMatmul,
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

fn block_elems(ty: GgmlType) -> Option<usize> {
    ptx::kernel(ty).map(|k| k.be).or_else(|| ptx::iq_geom(ty).map(|(_, be)| be))
}

impl MatmulOps {
    pub fn new(api: Arc<GraphApi>, use_dp4a: bool) -> MatmulOps {
        MatmulOps::with_mma(api, 0, use_dp4a)
    }

    pub fn with_mma(api: Arc<GraphApi>, cc: u32, use_dp4a: bool) -> MatmulOps {
        let mma = MmaMatmul::new(api.clone(), cc);
        let mma_tiled = MmaTiledMatmul::new(api.clone(), cc);
        let mma_64 = Mma64Matmul::new(api.clone(), cc);
        let f16_mma = F16MmaMatmul::new(api.clone(), cc);
        let f16_slab = F16SlabMatmul::new(api.clone(), cc);
        let gemv = GemvFast::new(api.clone());
        let use_gemv = std::env::var_os("DRAGGY_NO_GEMV_FAST").is_none();
        MatmulOps {
            api,
            use_dp4a,
            use_gemv,
            gemv,
            mma,
            mma_tiled,
            mma_64,
            f16_mma,
            f16_slab,
            cache: Mutex::new(CompiledMatmul { funcs: HashMap::new(), funcs_dp4a: HashMap::new(), quant_fn: None }),
        }
    }

    pub fn use_dp4a(&self) -> bool {
        self.use_dp4a
    }

    pub fn use_gemv(&self) -> bool {
        self.use_gemv
    }

    pub fn use_mma(&self) -> bool {
        self.mma.is_available()
    }

    pub fn use_mma_tiled(&self) -> bool {
        self.mma_tiled.is_available()
    }

    pub fn use_mma_64(&self) -> bool {
        self.mma_64.is_available()
    }

    pub fn use_f16_mma(&self) -> bool {
        self.f16_mma.is_available()
    }

    pub fn use_f16_slab(&self) -> bool {
        self.f16_slab.is_available()
    }

    /// Returns whether `sm_80` FP16 Tensor Core `mm_f16_mma` or slab path is selected for `(ty, cols, n)`.
    pub fn will_use_f16_mma(&self, ty: GgmlType, cols: usize, n: usize) -> bool {
        if !self.f16_mma.is_available() || n < MMA_F16_MIN_N || cols == 0 {
            return false;
        }
        let Some(be) = block_elems(ty) else { return false };
        if cols % be != 0 || cols % 32 != 0 {
            return false;
        }
        if matmul_f16_mma::supports(ty) && cols % 256 == 0 {
            return true;
        }
        self.f16_slab.is_available()
            && matmul_f16_slab::supports(ty)
            && n >= SLAB_Q8_0_MIN_N
            && (!matmul_f16_slab::needs_cols_256(ty) || cols % 256 == 0)
    }

    /// Casts `n * cols` `f32` activations into `f16` at `f16_dst` once so projection
    /// groups (`Q/K/V`, `gate/up`) can reuse them.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `n * cols * 4` (`x`) and `n * cols * 2` (`f16_dst`).
    pub unsafe fn cast_f16(&self, stream: &Stream, x: DevPtr, f16_dst: DevPtr, cols: usize, n: usize) -> Result<(), String> {
        self.f16_mma.cast_f32_to_f16(stream, x, f16_dst, n * cols)
    }

    /// Launches `y[t, r] = dot(w[r, :], x_f16[t, :])` using `sm_80` FP16 Tensor Cores
    /// (`128x128x32` for `n >= 128`, `128x64x32` for `64 <= n < 128`).
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `(rows, cols)`, `x_f16` (`n * cols * 2`), and `(n, rows)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_f16(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: DevPtr,
        x_f16: DevPtr,
        y: DevPtr,
        rows: usize,
        cols: usize,
        n: usize,
    ) -> Result<(), String> {
        if rows == 0 || cols == 0 || n == 0 {
            return Ok(());
        }
        let slab_only = !matmul_f16_mma::supports_64(ty) && matmul_f16_slab::supports(ty);
        let use_slab = (matches!(ty, GgmlType::Q6K) && n >= SLAB_Q6K_MIN_N)
            || (matches!(ty, GgmlType::Q8_0) && n >= SLAB_Q8_0_MIN_N)
            || (slab_only && n >= SLAB_Q8_0_MIN_N);
        if self.f16_slab.is_available() && use_slab && self.f16_slab.try_gemm_f16(stream, ty, w, x_f16, y, rows, cols, n)? {
            return Ok(());
        }
        let use_128 = matches!(ty, GgmlType::Q6K) && n >= MMA_F16_128_MIN_N && (rows.div_ceil(128) * n.div_ceil(128) >= 36 || rows >= 2048);
        if use_128 {
            self.f16_mma.gemm_f16(stream, ty, w, x_f16, y, rows, cols, n)
        } else {
            self.f16_mma.gemm_f16_64(stream, ty, w, x_f16, y, rows, cols, n)
        }
    }

    /// Like [`Self::launch`], preferring `sm_80` FP16 Tensor Core `Q4_K` GEMM for `n >= 64`
    /// using `f16_scratch` (`n * cols * 2` bytes).
    ///
    /// # Safety
    /// Device pointers must be valid and properly sized.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_with_f16(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: DevPtr,
        x: DevPtr,
        y: DevPtr,
        q8_scratch: DevPtr,
        f16_scratch: DevPtr,
        rows: usize,
        cols: usize,
        n: usize,
    ) -> Result<(), String> {
        if rows == 0 || n == 0 {
            return Ok(());
        }
        if self.will_use_f16_mma(ty, cols, n) {
            self.cast_f16(stream, x, f16_scratch, cols, n)?;
            if !matmul_f16_mma::supports_64(ty) || (matmul_f16_mma::supports(ty) && cols % 256 != 0) {
                if self.f16_slab.try_gemm_f16(stream, ty, w, f16_scratch, y, rows, cols, n)? {
                    return Ok(());
                }
            } else {
                return self.launch_f16(stream, ty, w, f16_scratch, y, rows, cols, n);
            }
        }
        self.launch(stream, ty, w, x, y, q8_scratch, rows, cols, n)
    }

    /// Returns whether `sm_80` 4-warp `64x64` INT8 Tensor Core `mm_mma_64` is selected for `(ty, cols, n)`.
    pub fn will_use_mma_64(&self, ty: GgmlType, cols: usize, n: usize) -> bool {
        let ok_cols = cols % 256 == 0 && ptx::kernel(ty).is_some_and(|k| cols % k.be == 0);
        self.mma_64.is_available() && n >= MMA_64_MIN_N && ok_cols && matmul_mma_64::supports(ty)
    }

    /// Returns whether `sm_80` tiled `64x32` INT8 Tensor Core `mm_mma_tiled` is selected for `(ty, cols, n)`.
    pub fn will_use_mma_tiled(&self, ty: GgmlType, cols: usize, n: usize) -> bool {
        let ok_cols = cols % 256 == 0 && ptx::kernel(ty).is_some_and(|k| cols % k.be == 0);
        self.mma_tiled.is_available() && n >= MMA_TILED_MIN_N && ok_cols && matmul_mma_tiled::supports(ty)
    }

    /// Returns whether `sm_80` INT8 Tensor Core `mm_mma` is selected for `(ty, cols, n)`.
    pub fn will_use_mma(&self, ty: GgmlType, cols: usize, n: usize) -> bool {
        let ok_cols = cols % 32 == 0 && ptx::kernel(ty).is_some_and(|k| cols % k.be == 0);
        self.mma.is_available() && n >= MMA_MIN_N && ok_cols && matmul_mma::supports(ty)
    }

    /// Returns whether this kernel uses `dp4a` + `Q8_1` activation quantization for `(ty, cols, n)`.
    pub fn will_use_dp4a(&self, ty: GgmlType, cols: usize, n: usize) -> bool {
        self.use_dp4a && n > 1 && cols % 32 == 0 && ptx::supports_dp4a(ty)
    }

    /// Returns whether any `Q8_1`-quantized path (`mm_mma` or `dp4a`) handles `(ty, cols, n)`.
    pub fn will_use_q8(&self, ty: GgmlType, cols: usize, n: usize) -> bool {
        self.will_use_mma(ty, cols, n) || self.will_use_dp4a(ty, cols, n)
    }

    /// Quantizes `n * cols` `f32` activations into `Q8_1` blocks at `q8_dst` once so
    /// projection groups (`Q/K/V`, `gate/up`) can reuse them.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `n * cols * 4` (`x`) and
    /// `n * (cols / 32) * ptx::Q8_1_BYTES` (`q8_dst`).
    pub unsafe fn quantize_q8_1(&self, stream: &Stream, x: DevPtr, q8_dst: DevPtr, cols: usize, n: usize) -> Result<(), String> {
        if n == 0 || cols == 0 {
            return Ok(());
        }
        if cols % 32 != 0 {
            return Err(format!("cols {cols} not divisible by 32 for Q8_1 quantization"));
        }
        let qfn = {
            let mut st = self.cache.lock().map_err(|_| "matmul cache poisoned".to_string())?;
            if let Some(f) = st.quant_fn {
                f
            } else {
                let f = load_entry(&self.api, ptx::quant_q8_1_module(), "quant_q8_1")?;
                st.quant_fn = Some(f);
                f
            }
        };
        let mut x_ptr = x;
        let mut q8_ptr = q8_dst;
        let mut nblocks = ((n * cols) / 32) as u32;
        let mut qparams: [*mut c_void; 3] =
            [std::ptr::from_mut(&mut x_ptr).cast(), std::ptr::from_mut(&mut q8_ptr).cast(), std::ptr::from_mut(&mut nblocks).cast()];
        if (self.api.launch)(qfn, nblocks, 1, 1, 32, 1, 1, 0, stream.raw(), qparams.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("quant_q8_1 launch failed".into());
        }
        Ok(())
    }

    /// Launches `y[t, r] = dot(w[r, :], q8_src[t, :])` using a pre-quantized `Q8_1` buffer,
    /// dispatching to `mm_mma` on `sm_80+` for `n >= 16` (`Q8_0`/`Q4_K`/`Q6_K`) or `dp4a`.
    ///
    /// # Safety
    /// `q8_src` must hold `n * (cols / 32) * ptx::Q8_1_BYTES` bytes produced by [`Self::quantize_q8_1`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_q8(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: DevPtr,
        q8_src: DevPtr,
        y: DevPtr,
        rows: usize,
        cols: usize,
        n: usize,
    ) -> Result<(), String> {
        if rows == 0 || n == 0 {
            return Ok(());
        }
        if self.will_use_mma_64(ty, cols, n) {
            return self.mma_64.gemm_q8(stream, ty, w, q8_src, y, rows, cols, n);
        }
        if self.will_use_mma_tiled(ty, cols, n) {
            return self.mma_tiled.gemm_q8(stream, ty, w, q8_src, y, rows, cols, n);
        }
        if self.will_use_mma(ty, cols, n) {
            return self.mma.gemm_q8(stream, ty, w, q8_src, y, rows, cols, n);
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported CUDA weight type {ty:?}"))?;
        if cols % k.be != 0 || cols % 32 != 0 {
            return Err(format!("cols {cols} not compatible with {ty:?} Q8_1"));
        }
        let tile = if n == 1 { 1 } else { ptx::TILE };
        let func = {
            let mut st = self.cache.lock().map_err(|_| "matmul cache poisoned".to_string())?;
            if let Some(f) = st.funcs_dp4a.get(&(ty, tile)) {
                *f
            } else {
                let ptx_src = ptx::module_dp4a(&k, tile).ok_or_else(|| format!("no dp4a kernel for {ty:?}"))?;
                let f = load_entry(&self.api, &ptx_src, "mm")?;
                st.funcs_dp4a.insert((ty, tile), f);
                f
            }
        };
        let mut w_ptr = w;
        let mut x_ptr = q8_src;
        let mut y_ptr = y;
        let mut rows_u = rows as u32;
        let mut cols_u = cols as u32;
        let mut row0_u = 0u32;
        let mut n_u = n as u32;
        let mut nblk_u = (cols / k.be) as u32;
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

    /// Launches `y[t, r] = dot(w[r, :], x[t, :])` for `n` tokens directly on device pointers.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for the matrix, input, output, and (when
    /// `will_use_q8` is true) `n * (cols / 32) * ptx::Q8_1_BYTES` scratch bytes.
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
        if n == 1 && self.use_gemv && gemv::supports(ty) && block_elems(ty).is_some_and(|be| cols % be == 0) {
            return self.gemv.launch(stream, ty, w, x, y, rows, cols);
        }
        if self.will_use_q8(ty, cols, n) {
            self.quantize_q8_1(stream, x, q8_scratch, cols, n)?;
            return self.launch_q8(stream, ty, w, q8_scratch, y, rows, cols, n);
        }
        if ptx::is_iq_lut_type(ty) && self.use_gemv && gemv::supports(ty) && block_elems(ty).is_some_and(|be| cols % be == 0) {
            for t in 0..n {
                let xt = x + (t * cols * 4) as u64;
                let yt = y + (t * rows * 4) as u64;
                self.gemv.launch(stream, ty, w, xt, yt, rows, cols)?;
            }
            return Ok(());
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported CUDA weight type {ty:?}"))?;
        if cols % k.be != 0 {
            return Err(format!("cols {cols} not divisible by block size {}", k.be));
        }
        let tile = if n == 1 { 1 } else { ptx::TILE };
        let func = {
            let mut st = self.cache.lock().map_err(|_| "matmul cache poisoned".to_string())?;
            if let Some(f) = st.funcs.get(&(ty, tile)) {
                *f
            } else {
                let ptx_src = ptx::module(&k, tile);
                let f = load_entry(&self.api, &ptx_src, "mm")?;
                st.funcs.insert((ty, tile), f);
                f
            }
        };
        let mut w_ptr = w;
        let mut x_ptr = x;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_elems_covers_bf16_and_iq_types() {
        assert_eq!(block_elems(GgmlType::Bf16), Some(1));
        for ty in [GgmlType::Iq4Xs, GgmlType::Iq2Xxs, GgmlType::Iq2Xs, GgmlType::Iq2S, GgmlType::Iq3Xxs, GgmlType::Iq3S, GgmlType::Iq1M] {
            assert_eq!(block_elems(ty), Some(256), "{ty:?}");
        }
    }
}
