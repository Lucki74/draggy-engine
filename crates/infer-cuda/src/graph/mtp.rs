//! `sm_52`-safe PTX kernel and device-side helpers for Qwen4-35B-A3B `blk.40` MTP
//! speculative drafting (`nextn.{enorm,hnorm,eh_proj,hc_head_*}`) and lossless
//! DeltaNet recurrent state snapshot/restore via `cuMemcpyDtoDAsync_v2`.
//!
//! Arithmetic matches `llama.cpp` `src/models/qwen4exp.cpp::graph_mtp`.

use super::buf::{align_up, DevPool, DevPtr, GraphApi, Stream, ALIGN};
use std::ffi::{c_uint, c_void, CString};
use std::sync::Arc;

const HEADER: &str = ".version 7.0\n.target sm_52\n.address_size 64\n\n";
const BLOCK: u32 = 256;

/// PTX for `mtp_concat_eh(e_norm, h_norm, out, d, hc, n)`:
/// concatenates `[e_norm[t, :] ; h_norm[t, s, :]]` into `out[t, s, 0..2*d]`
/// for `t in [0, n)`, `s in [0, hc)`.
pub fn ptx_mtp_concat_eh() -> String {
    format!(
        "{HEADER}.visible .entry mtp_concat_eh(
    .param .u64 pe,
    .param .u64 ph,
    .param .u64 pout,
    .param .u32 pd,
    .param .u32 phc,
    .param .u32 pn
)
{{
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<9>;
    .reg .f32 %f0;

    mov.u32 %r0, %ctaid.x;   // row = t * hc + s
    ld.param.u32 %r1, [phc];
    ld.param.u32 %r2, [pn];
    mul.lo.u32 %r3, %r1, %r2;
    setp.ge.u32 %p0, %r0, %r3;
    @%p0 bra DONE;

    mov.u32 %r4, %ctaid.y;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6; // col in 0..2*d
    ld.param.u32 %r8, [pd];
    shl.b32 %r9, %r8, 1;
    setp.ge.u32 %p1, %r7, %r9;
    @%p1 bra DONE;

    ld.param.u64 %rd0, [pe];
    ld.param.u64 %rd1, [ph];
    ld.param.u64 %rd2, [pout];

    setp.lt.u32 %p2, %r7, %r8;
    @%p2 bra LOAD_E;

    // Load h_norm[(row * d) + (col - d)]
    sub.u32 %r5, %r7, %r8;
    mad.lo.u32 %r5, %r0, %r8, %r5;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f0, [%rd4];
    bra STORE;

LOAD_E:
    // Load e_norm[(row / hc) * d + col]
    div.u32 %r5, %r0, %r1;
    mad.lo.u32 %r5, %r5, %r8, %r7;
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.f32 %f0, [%rd6];

STORE:
    mad.lo.u32 %r5, %r0, %r9, %r7;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd2, %rd7;
    st.global.f32 [%rd8], %f0;
DONE:
    ret;
}}
"
    )
}

unsafe fn compile(api: &GraphApi, ptx: &str, name: &str) -> Result<*mut c_void, String> {
    let mut module = std::ptr::null_mut();
    let cstr = CString::new(ptx).map_err(|_| format!("invalid PTX for {name}"))?;
    let rc = (api.module_load)(&mut module, cstr.as_ptr().cast());
    if rc != 0 {
        return Err(format!("cuModuleLoadData failed for {name}: {rc}"));
    }
    let cname = CString::new(name).map_err(|_| "invalid kernel name".to_string())?;
    let mut func = std::ptr::null_mut();
    let rc = (api.module_get_function)(&mut func, module, cname.as_ptr());
    if rc != 0 {
        return Err(format!("cuModuleGetFunction failed for {name}: {rc}"));
    }
    Ok(func)
}

/// Compiled MTP helper kernels bound to a CUDA context.
pub struct MtpOps {
    api: Arc<GraphApi>,
    concat_eh: *mut c_void,
}

// SAFETY: CUDA function handles are immutable once loaded on the context.
unsafe impl Send for MtpOps {}
unsafe impl Sync for MtpOps {}

impl MtpOps {
    /// Compiles MTP helper kernels on the current CUDA context.
    ///
    /// # Safety
    /// A valid CUDA context must be current on the calling thread.
    pub unsafe fn new(api: Arc<GraphApi>) -> Result<MtpOps, String> {
        Ok(MtpOps { concat_eh: compile(&api, &ptx_mtp_concat_eh(), "mtp_concat_eh")?, api })
    }

    /// Concatenates `[e_norm[t, :] ; h_norm[t, s, :]]` into `out[t, s, 0..2*d]`.
    ///
    /// # Safety
    /// `e_norm` must hold `n * d`, `h_norm` `n * hc * d`, and `out` `n * hc * 2 * d` f32s.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_concat_eh(
        &self,
        stream: &Stream,
        e_norm: DevPtr,
        h_norm: DevPtr,
        out: DevPtr,
        d: u32,
        hc: u32,
        n: u32,
    ) -> Result<(), String> {
        let grid_x = hc * n;
        let width = d * 2;
        if grid_x == 0 || width == 0 {
            return Ok(());
        }
        let mut params = [
            (&e_norm as *const u64).cast::<c_void>().cast_mut(),
            (&h_norm as *const u64).cast::<c_void>().cast_mut(),
            (&out as *const u64).cast::<c_void>().cast_mut(),
            (&d as *const u32).cast::<c_void>().cast_mut(),
            (&hc as *const u32).cast::<c_void>().cast_mut(),
            (&n as *const u32).cast::<c_void>().cast_mut(),
        ];
        let grid_y: c_uint = width.div_ceil(BLOCK);
        let rc =
            (self.api.launch)(self.concat_eh, grid_x, grid_y, 1, BLOCK, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("mtp_concat_eh launch failed: {rc}"));
        }
        Ok(())
    }
}

/// Reusable device-side snapshot buffer for lossless rollback of DeltaNet / n-gram recurrent state
/// across rejected speculative draft tokens.
pub struct DeltaSnapshot {
    #[allow(dead_code)]
    pool: DevPool,
    spans: Vec<(DevPtr, DevPtr, usize)>, // (live_ptr, snap_ptr, bytes)
}

impl DeltaSnapshot {
    /// Allocates a single contiguous VRAM slab holding copies of all `(live_ptr, bytes)` spans.
    ///
    /// # Safety
    /// A valid CUDA context must be current on the calling thread.
    pub unsafe fn new(api: Arc<GraphApi>, ctx: *mut c_void, live_spans: &[(DevPtr, usize)]) -> Result<DeltaSnapshot, String> {
        let mut total = 0usize;
        for &(_, bytes) in live_spans {
            let aligned = align_up(bytes.max(1), ALIGN).ok_or("DeltaSnapshot size overflow")?;
            total = total.checked_add(aligned).ok_or("DeltaSnapshot total overflow")?;
        }
        let mut pool = DevPool::new(api, ctx, total.max(ALIGN))?;
        let mut spans = Vec::with_capacity(live_spans.len());
        for &(live_ptr, bytes) in live_spans {
            if bytes == 0 {
                continue;
            }
            let snap_ptr = pool.alloc(bytes).ok_or("out of VRAM for DeltaSnapshot")?;
            spans.push((live_ptr, snap_ptr, bytes));
        }
        Ok(DeltaSnapshot { pool, spans })
    }

    /// Saves all tracked live state spans into the snapshot slab asynchronously on `stream`.
    ///
    /// # Safety
    /// All tracked live pointers must remain valid on the context; `stream` must match the context.
    pub unsafe fn save(&self, stream: &Stream) -> Result<(), String> {
        for &(live, snap, bytes) in &self.spans {
            stream.dtod_async(snap, live, bytes)?;
        }
        Ok(())
    }

    /// Saves a single tracked span whose live pointer equals `target` (used for per-layer verify snapshots).
    ///
    /// # Safety
    /// All tracked live pointers must remain valid on the context; `stream` must match the context.
    pub unsafe fn save_for_ptr(&self, stream: &Stream, target: DevPtr) -> Result<(), String> {
        for &(live, snap, bytes) in &self.spans {
            if live == target {
                stream.dtod_async(snap, live, bytes)?;
                return Ok(());
            }
        }
        Ok(())
    }

    /// Restores all tracked live state spans from the snapshot slab asynchronously on `stream`.
    ///
    /// # Safety
    /// All tracked live pointers must remain valid on the context; `stream` must match the context.
    pub unsafe fn restore(&self, stream: &Stream) -> Result<(), String> {
        for &(live, snap, bytes) in &self.spans {
            stream.dtod_async(live, snap, bytes)?;
        }
        Ok(())
    }

    /// Total bytes held in this snapshot slab.
    pub fn total_bytes(&self) -> usize {
        self.spans.iter().map(|&(_, _, b)| b).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_mtp_well_formed() {
        let ptx = ptx_mtp_concat_eh();
        assert!(ptx.contains(".version 7.0"));
        assert!(ptx.contains(".target sm_52"));
        assert!(!ptx.contains("{{") && !ptx.contains("}}"));
    }

    #[test]
    fn cuda_mtp_concat_and_snapshot_match_cpu() {
        let Ok(api) = GraphApi::load() else { return };
        let api = Arc::new(api);
        // SAFETY: minimal test context creation; skips cleanly when no GPU is present.
        unsafe {
            if (api.init)(0) != 0 {
                return;
            }
            let mut dev = 0;
            if (api.device_get)(&mut dev, 0) != 0 {
                return;
            }
            let mut ctx = std::ptr::null_mut();
            if (api.ctx_create)(&mut ctx, 0, dev) != 0 {
                return;
            }
            let ops = MtpOps::new(api.clone()).unwrap();
            let stream = Stream::new(api.clone(), ctx).unwrap();
            let d = 128usize;
            let hc = 4usize;
            let n = 3usize;
            let e: Vec<f32> = (0..n * d).map(|i| (i as f32) * 0.01).collect();
            let h: Vec<f32> = (0..n * hc * d).map(|i| -1.0 + (i as f32) * 0.003).collect();
            let need = (n * d + n * hc * d + n * hc * 2 * d) * 4 + 8192;
            let mut pool = DevPool::new(api.clone(), ctx, need).unwrap();
            let de = pool.alloc(e.len() * 4).unwrap();
            let dh = pool.alloc(h.len() * 4).unwrap();
            let dout = pool.alloc(n * hc * 2 * d * 4).unwrap();
            assert_eq!((api.htod)(de, e.as_ptr().cast(), e.len() * 4), 0);
            assert_eq!((api.htod)(dh, h.as_ptr().cast(), h.len() * 4), 0);

            ops.launch_concat_eh(&stream, de, dh, dout, d as u32, hc as u32, n as u32).unwrap();
            stream.sync().unwrap();

            let mut got = vec![0.0f32; n * hc * 2 * d];
            assert_eq!((api.dtoh)(got.as_mut_ptr().cast(), dout, got.len() * 4), 0);
            for t in 0..n {
                for s in 0..hc {
                    let row = t * hc + s;
                    for c in 0..d {
                        assert!((got[row * 2 * d + c] - e[t * d + c]).abs() < 1e-6, "e t={t} s={s} c={c}");
                        assert!((got[row * 2 * d + d + c] - h[row * d + c]).abs() < 1e-6, "h t={t} s={s} c={c}");
                    }
                }
            }

            // Verify DeltaSnapshot save -> mutate -> restore roundtrip.
            let snap = DeltaSnapshot::new(api.clone(), ctx, &[(de, e.len() * 4), (dh, h.len() * 4)]).unwrap();
            snap.save(&stream).unwrap();
            let zeros = vec![0.0f32; h.len()];
            assert_eq!((api.htod)(de, zeros.as_ptr().cast(), e.len() * 4), 0);
            assert_eq!((api.htod)(dh, zeros.as_ptr().cast(), h.len() * 4), 0);
            snap.restore(&stream).unwrap();
            stream.sync().unwrap();
            let mut e2 = vec![0.0f32; e.len()];
            let mut h2 = vec![0.0f32; h.len()];
            assert_eq!((api.dtoh)(e2.as_mut_ptr().cast(), de, e2.len() * 4), 0);
            assert_eq!((api.dtoh)(h2.as_mut_ptr().cast(), dh, h2.len() * 4), 0);
            assert_eq!(e2, e);
            assert_eq!(h2, h);

            drop(snap);
            drop(stream);
            drop(ops);
            drop(pool);
            let _ = (api.ctx_destroy)(ctx);
        }
    }
}
