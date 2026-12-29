//! Device-resident fp32 KV cache and `sm_52`-safe causal GQA online-softmax attention.

use super::buf::{align_up, DevPool, DevPtr, GraphApi, Stream, ALIGN};
use std::ffi::{c_void, CString};
use std::sync::Arc;

fn f32_hex(v: f32) -> String {
    format!("0f{:08X}", v.to_bits())
}

/// Unaligned byte size of one K (or V) cache plane for a single layer.
pub fn kv_layer_bytes(n_ctx: usize, n_head_kv: usize, head_dim: usize) -> Option<usize> {
    n_ctx.checked_mul(n_head_kv)?.checked_mul(head_dim)?.checked_mul(size_of::<f32>())
}

/// Total aligned bytes required in [`DevPool`] for K and V caches across all layers.
pub fn kv_total_bytes(n_layer: usize, n_ctx: usize, n_head_kv: usize, head_dim: usize) -> Option<usize> {
    let plane = align_up(kv_layer_bytes(n_ctx, n_head_kv, head_dim)?.max(1), ALIGN)?;
    n_layer.checked_mul(2)?.checked_mul(plane)
}

/// Device-resident fp32 KV cache: `[n_layer][n_ctx][n_head_kv * head_dim]`.
pub struct KvCache {
    k: Vec<DevPtr>,
    v: Vec<DevPtr>,
    n_ctx: usize,
    n_head_kv: usize,
    head_dim: usize,
}

impl KvCache {
    pub fn new(pool: &mut DevPool, n_layer: usize, n_ctx: usize, n_head_kv: usize, head_dim: usize) -> Result<KvCache, String> {
        if n_layer == 0 || n_ctx == 0 || n_head_kv == 0 || head_dim == 0 {
            return Err("KV cache dimensions must be non-zero".into());
        }
        let plane = kv_layer_bytes(n_ctx, n_head_kv, head_dim).ok_or("KV cache size overflow")?;
        let mut k = Vec::with_capacity(n_layer);
        let mut v = Vec::with_capacity(n_layer);
        for _ in 0..n_layer {
            k.push(pool.alloc(plane).ok_or("out of VRAM allocating K cache")?);
            v.push(pool.alloc(plane).ok_or("out of VRAM allocating V cache")?);
        }
        Ok(KvCache { k, v, n_ctx, n_head_kv, head_dim })
    }

    pub fn layer(&self, i: usize) -> Option<(DevPtr, DevPtr)> {
        Some((*self.k.get(i)?, *self.v.get(i)?))
    }

    pub fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    pub fn n_head_kv(&self) -> usize {
        self.n_head_kv
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
}

/// PTX kernel writing `n` tokens of K and V into the cache at `pos0..pos0+n` (with `n_ctx` guard).
pub fn ptx_kv_write() -> String {
    r#".version 7.0
.target sm_52
.address_size 64

.visible .entry kv_write(
    .param .u64 pk_src,
    .param .u64 pv_src,
    .param .u64 pk_dst,
    .param .u64 pv_dst,
    .param .u32 pkvd,
    .param .u32 ppos0,
    .param .u32 pn,
    .param .u32 pn_ctx
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<9>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<3>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r8, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r8;

    ld.param.u32 %r3, [pkvd];
    ld.param.u32 %r4, [pn];
    mul.lo.u32 %r5, %r3, %r4;
    setp.ge.u32 %p1, %r1, %r5;
    @%p1 bra DONE;

    div.u32 %r6, %r1, %r3;
    mul.lo.u32 %r7, %r6, %r3;
    sub.u32 %r7, %r1, %r7;
    ld.param.u32 %r4, [ppos0];
    add.u32 %r6, %r6, %r4;
    ld.param.u32 %r4, [pn_ctx];
    setp.ge.u32 %p2, %r6, %r4;
    @%p2 bra DONE;

    mul.wide.u32 %rd5, %r1, 4;
    mul.wide.u32 %rd6, %r6, %r3;
    cvt.u64.u32 %rd7, %r7;
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;

    ld.param.u64 %rd1, [pk_src];
    add.u64 %rd1, %rd1, %rd5;
    ld.global.f32 %f1, [%rd1];
    ld.param.u64 %rd2, [pk_dst];
    add.u64 %rd2, %rd2, %rd6;
    st.global.f32 [%rd2], %f1;

    ld.param.u64 %rd3, [pv_src];
    add.u64 %rd3, %rd3, %rd5;
    ld.global.f32 %f2, [%rd3];
    ld.param.u64 %rd4, [pv_dst];
    add.u64 %rd4, %rd4, %rd6;
    st.global.f32 [%rd4], %f2;
DONE:
    ret;
}
"#
    .to_string()
}

/// PTX kernel for causal GQA online-softmax attention (1 warp per `(token, q_head)`).
/// Supports arbitrary `head_dim` via dynamic shared memory (`head_dim * 4` bytes),
/// optional `attn_softcap` (overflow-safe `ex2` tanh), optional sliding `window` (`0` = full),
/// and optional per-head query gate (`gated != 0`, matching `DecoderAttention::gated`).
pub fn ptx_causal_gqa() -> String {
    let log2e = f32_hex(std::f32::consts::LOG2_E);
    let neg_2log2e = f32_hex(-2.0_f32 * std::f32::consts::LOG2_E);
    let neg_log2e = f32_hex(-std::f32::consts::LOG2_E);
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry causal_gqa(
    .param .u64 pq,
    .param .u64 pk_cache,
    .param .u64 pv_cache,
    .param .u64 pout,
    .param .u32 pn_head,
    .param .u32 pn_head_kv,
    .param .u32 phead_dim,
    .param .u32 ppos0,
    .param .u32 pn_ctx,
    .param .f32 pattn_scale,
    .param .f32 psoftcap,
    .param .u32 pwindow,
    .param .u32 pgated
)
{{
    .extern .shared .align 16 .b8 smem[];
    .reg .pred %p<8>;
    .reg .b32 %r<26>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [pq];
    ld.param.u64 %rd2, [pk_cache];
    ld.param.u64 %rd3, [pv_cache];
    ld.param.u64 %rd4, [pout];
    ld.param.u32 %r1, [pn_head];
    ld.param.u32 %r2, [pn_head_kv];
    ld.param.u32 %r3, [phead_dim];
    ld.param.u32 %r4, [ppos0];
    ld.param.u32 %r5, [pn_ctx];
    ld.param.f32 %f1, [pattn_scale];
    ld.param.f32 %f2, [psoftcap];
    ld.param.u32 %r6, [pwindow];
    ld.param.u32 %r7, [pgated];

    mov.u32 %r8, %ctaid.x;
    mov.u32 %r9, %tid.x;
    div.u32 %r10, %r8, %r1;
    mul.lo.u32 %r11, %r10, %r1;
    sub.u32 %r11, %r8, %r11;

    add.u32 %r12, %r10, %r4;
    setp.ge.u32 %p1, %r12, %r5;
    @%p1 bra DONE;

    div.u32 %r13, %r1, %r2;
    div.u32 %r14, %r11, %r13;
    mul.lo.u32 %r15, %r2, %r3;

    // Query pointer: stride 2x when gated (`[q; gate]` per head).
    setp.ne.u32 %p2, %r7, 0;
    mul.lo.u32 %r16, %r10, %r1;
    add.u32 %r16, %r16, %r11;
    shl.b32 %r17, %r16, 1;
    selp.u32 %r17, %r17, %r16, %p2;
    mul.wide.u32 %rd5, %r17, %r3;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd1, %rd5;
    mul.wide.u32 %rd6, %r3, 4;
    add.u64 %rd6, %rd5, %rd6;

    // Output pointer.
    mul.wide.u32 %rd7, %r16, %r3;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd4, %rd7;

    // Causal + sliding window range [start_p, end_p).
    add.u32 %r18, %r12, 1;
    setp.eq.u32 %p3, %r6, 0;
    setp.le.u32 %p4, %r18, %r6;
    or.pred %p3, %p3, %p4;
    sub.u32 %r19, %r18, %r6;
    selp.u32 %r19, 0, %r19, %p3;

    // Shared memory accumulator base (in bytes).
    mov.u32 %r20, smem;
    mov.u32 %r21, %r9;
INIT_LOOP:
    setp.ge.u32 %p5, %r21, %r3;
    @%p5 bra INIT_DONE;
    shl.b32 %r22, %r21, 2;
    add.u32 %r22, %r20, %r22;
    st.shared.f32 [%r22], 0f00000000;
    add.u32 %r21, %r21, 32;
    bra INIT_LOOP;
INIT_DONE:
    setp.ne.f32 %p6, %f2, 0f00000000;
    mov.f32 %f3, 0fFF800000;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r23, %r19;

POS_LOOP:
    setp.ge.u32 %p5, %r23, %r18;
    @%p5 bra POS_DONE;

    // K/V base for (pos=%r23, kv_head=%r14).
    mul.wide.u32 %rd8, %r23, %r15;
    mul.wide.u32 %rd9, %r14, %r3;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd10, %rd2, %rd8;
    add.u64 %rd11, %rd3, %rd8;

    mov.f32 %f5, 0f00000000;
    mov.u32 %r21, %r9;
DOT_LOOP:
    setp.ge.u32 %p5, %r21, %r3;
    @%p5 bra DOT_DONE;
    mul.wide.u32 %rd12, %r21, 4;
    add.u64 %rd13, %rd5, %rd12;
    ld.global.f32 %f6, [%rd13];
    add.u64 %rd14, %rd10, %rd12;
    ld.global.f32 %f7, [%rd14];
    fma.rn.f32 %f5, %f6, %f7, %f5;
    add.u32 %r21, %r21, 32;
    bra DOT_LOOP;
DOT_DONE:
    mov.b32 %r24, %f5;
    shfl.sync.down.b32 %r25, %r24, 16, 31, -1;
    mov.b32 %f6, %r25;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r24, %f5;
    shfl.sync.down.b32 %r25, %r24, 8, 31, -1;
    mov.b32 %f6, %r25;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r24, %f5;
    shfl.sync.down.b32 %r25, %r24, 4, 31, -1;
    mov.b32 %f6, %r25;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r24, %f5;
    shfl.sync.down.b32 %r25, %r24, 2, 31, -1;
    mov.b32 %f6, %r25;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r24, %f5;
    shfl.sync.down.b32 %r25, %r24, 1, 31, -1;
    mov.b32 %f6, %r25;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r24, %f5;
    shfl.sync.idx.b32 %r25, %r24, 0, 31, -1;
    mov.b32 %f5, %r25;

    mul.f32 %f5, %f5, %f1;
    @!%p6 bra NO_CAP;
    div.rn.f32 %f8, %f5, %f2;
    abs.f32 %f9, %f8;
    mul.f32 %f9, %f9, {neg_2log2e};
    ex2.approx.f32 %f9, %f9;
    sub.f32 %f10, 0f3F800000, %f9;
    add.f32 %f11, 0f3F800000, %f9;
    div.rn.f32 %f10, %f10, %f11;
    neg.f32 %f12, %f10;
    setp.lt.f32 %p7, %f8, 0f00000000;
    selp.f32 %f10, %f12, %f10, %p7;
    mul.f32 %f5, %f2, %f10;
NO_CAP:
    max.f32 %f13, %f3, %f5;
    setp.eq.u32 %p7, %r23, %r19;
    sub.f32 %f14, %f3, %f13;
    mul.f32 %f14, %f14, {log2e};
    ex2.approx.f32 %f14, %f14;
    selp.f32 %f14, 0f00000000, %f14, %p7;

    sub.f32 %f15, %f5, %f13;
    mul.f32 %f15, %f15, {log2e};
    ex2.approx.f32 %f15, %f15;

    fma.rn.f32 %f4, %f4, %f14, %f15;
    mov.f32 %f3, %f13;

    mov.u32 %r21, %r9;
ACC_LOOP:
    setp.ge.u32 %p5, %r21, %r3;
    @%p5 bra ACC_DONE;
    shl.b32 %r22, %r21, 2;
    add.u32 %r22, %r20, %r22;
    ld.shared.f32 %f16, [%r22];
    mul.wide.u32 %rd12, %r21, 4;
    add.u64 %rd15, %rd11, %rd12;
    ld.global.f32 %f17, [%rd15];
    mul.f32 %f16, %f16, %f14;
    fma.rn.f32 %f16, %f17, %f15, %f16;
    st.shared.f32 [%r22], %f16;
    add.u32 %r21, %r21, 32;
    bra ACC_LOOP;
ACC_DONE:
    add.u32 %r23, %r23, 1;
    bra POS_LOOP;

POS_DONE:
    setp.gt.f32 %p5, %f4, 0f00000000;
    div.rn.f32 %f18, 0f3F800000, %f4;
    selp.f32 %f18, %f18, 0f00000000, %p5;

    mov.u32 %r21, %r9;
OUT_LOOP:
    setp.ge.u32 %p5, %r21, %r3;
    @%p5 bra DONE;
    shl.b32 %r22, %r21, 2;
    add.u32 %r22, %r20, %r22;
    ld.shared.f32 %f16, [%r22];
    mul.f32 %f16, %f16, %f18;
    @!%p2 bra NO_GATE;
    mul.wide.u32 %rd12, %r21, 4;
    add.u64 %rd13, %rd6, %rd12;
    ld.global.f32 %f19, [%rd13];
    mul.f32 %f19, %f19, {neg_log2e};
    ex2.approx.f32 %f19, %f19;
    add.f32 %f19, %f19, 0f3F800000;
    div.rn.f32 %f19, 0f3F800000, %f19;
    mul.f32 %f16, %f16, %f19;
NO_GATE:
    mul.wide.u32 %rd12, %r21, 4;
    add.u64 %rd13, %rd7, %rd12;
    st.global.f32 [%rd13], %f16;
    add.u32 %r21, %r21, 32;
    bra OUT_LOOP;
DONE:
    ret;
}}
"#
    )
}

/// Parameters for [`AttentionOps::launch_gqa`].
#[derive(Debug, Clone, Copy)]
pub struct AttnParams {
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim: u32,
    pub pos0: u32,
    pub n: u32,
    pub n_ctx: u32,
    pub attn_scale: f32,
    pub attn_softcap: f32,
    pub window: u32,
    pub gated: bool,
}

/// Compiled KV-write and causal GQA attention kernels.
pub struct AttentionOps {
    api: Arc<GraphApi>,
    kv_write: *mut c_void,
    causal_gqa: *mut c_void,
}

// SAFETY: driver function handles are immutable once loaded on the context.
unsafe impl Send for AttentionOps {}
unsafe impl Sync for AttentionOps {}

unsafe fn compile(api: &GraphApi, ptx: &str, entry: &str) -> Result<*mut c_void, String> {
    let src = CString::new(ptx).map_err(|e| e.to_string())?;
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

impl AttentionOps {
    /// Compiles both attention kernels on the current CUDA context.
    ///
    /// # Safety
    /// A valid CUDA context must be current on the calling thread.
    pub unsafe fn new(api: Arc<GraphApi>) -> Result<AttentionOps, String> {
        Ok(AttentionOps {
            kv_write: compile(&api, &ptx_kv_write(), "kv_write")?,
            causal_gqa: compile(&api, &ptx_causal_gqa(), "causal_gqa")?,
            api,
        })
    }

    /// Writes `n` tokens of K and V into `k_cache`/`v_cache` starting at `pos0`.
    ///
    /// # Safety
    /// Buffers must be valid and sized for `n * kvd` (`k_src`, `v_src`) and `n_ctx * kvd` (caches).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_kv_write(
        &self,
        stream: &Stream,
        k_src: DevPtr,
        v_src: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        kvd: u32,
        pos0: u32,
        n: u32,
        n_ctx: u32,
    ) -> Result<(), String> {
        let total = n.saturating_mul(kvd);
        if total == 0 {
            return Ok(());
        }
        if pos0.saturating_add(n) > n_ctx {
            return Err("kv_write position exceeds n_ctx".into());
        }
        let (mut k_src, mut v_src, mut k_cache, mut v_cache) = (k_src, v_src, k_cache, v_cache);
        let (mut kvd, mut pos0, mut n, mut n_ctx) = (kvd, pos0, n, n_ctx);
        let mut params: [*mut c_void; 8] = [
            std::ptr::from_mut(&mut k_src).cast(),
            std::ptr::from_mut(&mut v_src).cast(),
            std::ptr::from_mut(&mut k_cache).cast(),
            std::ptr::from_mut(&mut v_cache).cast(),
            std::ptr::from_mut(&mut kvd).cast(),
            std::ptr::from_mut(&mut pos0).cast(),
            std::ptr::from_mut(&mut n).cast(),
            std::ptr::from_mut(&mut n_ctx).cast(),
        ];
        let grid = total.div_ceil(256).max(1);
        if (self.api.launch)(self.kv_write, grid, 1, 1, 256, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("kv_write launch failed".into());
        }
        Ok(())
    }

    /// Launches causal GQA online-softmax attention over `p.n` tokens starting at `p.pos0`.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for the query, cache, and output dimensions.
    pub unsafe fn launch_gqa(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        out: DevPtr,
        p: AttnParams,
    ) -> Result<(), String> {
        if p.n == 0 || p.n_head == 0 || p.n_head_kv == 0 || p.head_dim == 0 || p.n_head % p.n_head_kv != 0 {
            return Err("invalid attention dimensions".into());
        }
        if p.pos0.saturating_add(p.n) > p.n_ctx {
            return Err("attention position exceeds n_ctx".into());
        }
        let (mut q, mut k_cache, mut v_cache, mut out) = (q, k_cache, v_cache, out);
        let (mut n_head, mut n_head_kv, mut head_dim, mut pos0, mut n_ctx) = (p.n_head, p.n_head_kv, p.head_dim, p.pos0, p.n_ctx);
        let (mut scale, mut softcap, mut window) = (p.attn_scale, p.attn_softcap, p.window);
        let mut gated: u32 = if p.gated { 1 } else { 0 };
        let mut params: [*mut c_void; 13] = [
            std::ptr::from_mut(&mut q).cast(),
            std::ptr::from_mut(&mut k_cache).cast(),
            std::ptr::from_mut(&mut v_cache).cast(),
            std::ptr::from_mut(&mut out).cast(),
            std::ptr::from_mut(&mut n_head).cast(),
            std::ptr::from_mut(&mut n_head_kv).cast(),
            std::ptr::from_mut(&mut head_dim).cast(),
            std::ptr::from_mut(&mut pos0).cast(),
            std::ptr::from_mut(&mut n_ctx).cast(),
            std::ptr::from_mut(&mut scale).cast(),
            std::ptr::from_mut(&mut softcap).cast(),
            std::ptr::from_mut(&mut window).cast(),
            std::ptr::from_mut(&mut gated).cast(),
        ];
        let grid = p.n.saturating_mul(p.n_head);
        let smem = p.head_dim.saturating_mul(4);
        if (self.api.launch)(self.causal_gqa, grid, 1, 1, 32, 1, 1, smem, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("causal_gqa launch failed".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_ptx(name: &str, src: &str) {
        assert!(src.contains(".version 7.0"), "{name}: missing .version 7.0");
        assert!(src.contains(".target sm_52"), "{name}: missing .target sm_52");
        assert!(src.contains(&format!(".visible .entry {name}(")), "{name}: missing entry");
        assert!(!src.contains("tanh.approx"), "{name}: tanh.approx is not sm_52-safe");
        assert!(!src.contains("bf16"), "{name}: bf16 is not sm_52-safe");
        let opens = src.bytes().filter(|&b| b == b'{').count();
        let closes = src.bytes().filter(|&b| b == b'}').count();
        assert_eq!(opens, closes, "{name}: unbalanced braces");
        for line in src.lines() {
            let t = line.trim();
            if let Some(target) = t.strip_prefix("bra ").or_else(|| t.split_once("bra ").map(|(_, r)| r)) {
                let lbl = target.trim_end_matches(';');
                assert!(src.contains(&format!("{lbl}:")), "{name}: missing label {lbl}");
            }
        }
    }

    #[test]
    fn kv_sizing_and_ptx_are_well_formed() {
        assert_eq!(kv_layer_bytes(37, 2, 17), Some(37 * 2 * 17 * 4));
        assert_eq!(kv_layer_bytes(usize::MAX, 2, 16), None);
        let total = kv_total_bytes(4, 37, 2, 17).unwrap();
        assert_eq!(total % ALIGN, 0);
        assert!(total >= 8 * kv_layer_bytes(37, 2, 17).unwrap());
        check_ptx("kv_write", &ptx_kv_write());
        check_ptx("causal_gqa", &ptx_causal_gqa());
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn cpu_gqa(q: &[f32], k_cache: &[f32], v_cache: &[f32], p: AttnParams) -> Vec<f32> {
        let (nh, nkv, hd) = (p.n_head as usize, p.n_head_kv as usize, p.head_dim as usize);
        let group = nh / nkv;
        let kvd = nkv * hd;
        let q_stride = if p.gated { 2 * nh * hd } else { nh * hd };
        let mut out = vec![0f32; p.n as usize * nh * hd];
        for t in 0..p.n as usize {
            let cur = p.pos0 as usize + t;
            let end_p = cur + 1;
            let start_p = if p.window == 0 || end_p <= p.window as usize { 0 } else { end_p - p.window as usize };
            for h in 0..nh {
                let kvh = h / group;
                let q_base = t * q_stride + if p.gated { 2 * h * hd } else { h * hd };
                let qh = &q[q_base..q_base + hd];
                let mut scores = Vec::with_capacity(end_p - start_p);
                let mut mx = f32::NEG_INFINITY;
                for pos in start_p..end_p {
                    let kb = pos * kvd + kvh * hd;
                    let mut s: f32 = (0..hd).map(|d| qh[d] * k_cache[kb + d]).sum();
                    s *= p.attn_scale;
                    if p.attn_softcap != 0.0 {
                        s = p.attn_softcap * (s / p.attn_softcap).tanh();
                    }
                    mx = mx.max(s);
                    scores.push(s);
                }
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                let ob = (t * nh + h) * hd;
                for d in 0..hd {
                    let mut acc = 0f32;
                    for (idx, pos) in (start_p..end_p).enumerate() {
                        acc += exps[idx] * v_cache[pos * kvd + kvh * hd + d];
                    }
                    let mut v = if sum > 0.0 { acc / sum } else { 0.0 };
                    if p.gated {
                        let g = q[q_base + hd + d];
                        v *= 1.0 / (1.0 + (-g).exp());
                    }
                    out[ob + d] = v;
                }
            }
        }
        out
    }

    #[test]
    fn cuda_gpu_attention_matches_cpu() {
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
        // SAFETY: driver calls on ordinal 0 with valid buffers; pool/stream dropped before ctx destroy.
        unsafe {
            if (api.init)(0) != 0 {
                eprintln!("cuInit failed, skipping");
                return;
            }
            let mut dev = 0;
            if (api.device_get)(&mut dev, 0) != 0 {
                eprintln!("no CUDA device, skipping");
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 16 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let ops = AttentionOps::new(api.clone()).unwrap();
                let (n_ctx, n_head, n_head_kv, head_dim) = (37usize, 4usize, 2usize, 37usize);
                let kv = KvCache::new(&mut pool, 1, n_ctx, n_head_kv, head_dim).unwrap();
                let (kc, vc) = kv.layer(0).unwrap();
                let kvd = n_head_kv * head_dim;
                let mut seed = 23u64;
                let mut host_k = vec![0f32; n_ctx * kvd];
                let mut host_v = vec![0f32; n_ctx * kvd];

                for (pos0, n, window, softcap, gated) in [
                    (0usize, 19usize, 0u32, 0.0f32, false),
                    (19, 1, 0, 0.0, false),
                    (10, 8, 5, 30.0, false), // overwrite from pos=10 + sliding window + softcap
                    (18, 3, 0, 0.0, true),   // gated query
                ] {
                    let k_new: Vec<f32> = (0..n * kvd).map(|_| lcg(&mut seed)).collect();
                    let v_new: Vec<f32> = (0..n * kvd).map(|_| lcg(&mut seed)).collect();
                    host_k[pos0 * kvd..(pos0 + n) * kvd].copy_from_slice(&k_new);
                    host_v[pos0 * kvd..(pos0 + n) * kvd].copy_from_slice(&v_new);
                    let q_len = n * n_head * head_dim * if gated { 2 } else { 1 };
                    let q: Vec<f32> = (0..q_len).map(|_| lcg(&mut seed)).collect();

                    let dk = pool.alloc(k_new.len() * 4).unwrap();
                    let dv = pool.alloc(v_new.len() * 4).unwrap();
                    let dq = pool.alloc(q.len() * 4).unwrap();
                    let dout = pool.alloc(n * n_head * head_dim * 4).unwrap();
                    stream.htod_async(dk, as_bytes(&k_new)).unwrap();
                    stream.htod_async(dv, as_bytes(&v_new)).unwrap();
                    stream.htod_async(dq, as_bytes(&q)).unwrap();

                    let p = AttnParams {
                        n_head: n_head as u32,
                        n_head_kv: n_head_kv as u32,
                        head_dim: head_dim as u32,
                        pos0: pos0 as u32,
                        n: n as u32,
                        n_ctx: n_ctx as u32,
                        attn_scale: 1.0 / (head_dim as f32).sqrt(),
                        attn_softcap: softcap,
                        window,
                        gated,
                    };
                    ops.launch_kv_write(&stream, dk, dv, kc, vc, kvd as u32, pos0 as u32, n as u32, n_ctx as u32).unwrap();
                    ops.launch_gqa(&stream, dq, kc, vc, dout, p).unwrap();
                    let mut got = vec![0f32; n * n_head * head_dim];
                    stream.dtoh_async(as_bytes_mut(&mut got), dout).unwrap();
                    stream.sync().unwrap();

                    let want = cpu_gqa(&q, &host_k, &host_v, p);
                    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (g - w).abs() < 1e-4 * (1.0 + w.abs()),
                            "pos0={pos0} n={n} win={window} cap={softcap} gate={gated} i={i}: {g} vs {w}"
                        );
                    }
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    fn as_bytes(s: &[f32]) -> &[u8] {
        // SAFETY: f32 slice is initialized POD bytes.
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), std::mem::size_of_val(s)) }
    }

    fn as_bytes_mut(s: &mut [f32]) -> &mut [u8] {
        // SAFETY: f32 slice is initialized POD bytes with exclusive access.
        unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), std::mem::size_of_val(s)) }
    }
}
