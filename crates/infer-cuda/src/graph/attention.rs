//! Device-resident fp32/fp16 KV cache and `sm_52`-safe causal GQA online-softmax attention.

use super::buf::{align_up, DevPool, DevPtr, GraphApi, Stream, ALIGN};
use std::ffi::{c_void, CString};
use std::sync::Arc;

#[path = "attention_fa2.rs"]
mod attention_fa2;

/// Returns true when `DRAGGY_KV_F16=1` selects half-precision KV cache storage.
pub fn use_f16_kv() -> bool {
    std::env::var("DRAGGY_KV_F16").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Returns true when `DRAGGY_KV_Q8=1` selects `Q8_0` quantized KV cache storage.
pub fn use_q8_kv() -> bool {
    std::env::var("DRAGGY_KV_Q8").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

fn kv_elem_bytes(f16: bool) -> usize {
    if f16 {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    }
}

fn f32_hex(v: f32) -> String {
    format!("0f{:08X}", v.to_bits())
}

/// Unaligned byte size of one K (or V) cache plane for a single layer.
pub fn kv_layer_bytes_for(n_ctx: usize, n_head_kv: usize, head_dim: usize, f16: bool) -> Option<usize> {
    n_ctx.checked_mul(n_head_kv)?.checked_mul(head_dim)?.checked_mul(kv_elem_bytes(f16))
}

/// Bytes per 32-element `Q8_0` KV cache block (`f16 d` + `32x i8`).
pub const KV_Q8_0_BLOCK_BYTES: usize = 34;

/// Unaligned byte size of one `Q8_0` K (or V) cache plane for a single layer (`head_dim % 32 == 0`).
pub fn kv_layer_bytes_q8_0(n_ctx: usize, n_head_kv: usize, head_dim: usize) -> Option<usize> {
    if head_dim == 0 || !head_dim.is_multiple_of(32) {
        return None;
    }
    n_ctx.checked_mul(n_head_kv)?.checked_mul(head_dim / 32)?.checked_mul(KV_Q8_0_BLOCK_BYTES)
}

/// Total aligned bytes required in [`DevPool`] for `Q8_0` K and V caches across all layers.
pub fn kv_total_bytes_q8_0(n_layer: usize, n_ctx: usize, n_head_kv: usize, head_dim: usize) -> Option<usize> {
    let plane = align_up(kv_layer_bytes_q8_0(n_ctx, n_head_kv, head_dim)?.max(1), ALIGN)?;
    n_layer.checked_mul(2)?.checked_mul(plane)
}

/// Unaligned byte size of one K (or V) cache plane for a single layer (honors `DRAGGY_KV_F16`).
pub fn kv_layer_bytes(n_ctx: usize, n_head_kv: usize, head_dim: usize) -> Option<usize> {
    kv_layer_bytes_for(n_ctx, n_head_kv, head_dim, use_f16_kv())
}

/// Total aligned bytes required in [`DevPool`] for K and V caches across all layers with explicit dtype.
pub fn kv_total_bytes_for(n_layer: usize, n_ctx: usize, n_head_kv: usize, head_dim: usize, f16: bool) -> Option<usize> {
    let plane = align_up(kv_layer_bytes_for(n_ctx, n_head_kv, head_dim, f16)?.max(1), ALIGN)?;
    n_layer.checked_mul(2)?.checked_mul(plane)
}

/// Total aligned bytes required in [`DevPool`] for K and V caches across all layers (honors `DRAGGY_KV_F16`).
pub fn kv_total_bytes(n_layer: usize, n_ctx: usize, n_head_kv: usize, head_dim: usize) -> Option<usize> {
    kv_total_bytes_for(n_layer, n_ctx, n_head_kv, head_dim, use_f16_kv())
}

/// Device-resident fp32, fp16, or `Q8_0` KV cache: `[n_layer][n_ctx][n_head_kv * head_dim]`.
pub struct KvCache {
    k: Vec<DevPtr>,
    v: Vec<DevPtr>,
    n_ctx: usize,
    n_head_kv: usize,
    head_dim: usize,
    f16: bool,
    q8_0: bool,
}

impl KvCache {
    pub fn new(pool: &mut DevPool, n_layer: usize, n_ctx: usize, n_head_kv: usize, head_dim: usize) -> Result<KvCache, String> {
        KvCache::new_with_dtype(pool, n_layer, n_ctx, n_head_kv, head_dim, use_f16_kv())
    }

    pub fn new_with_dtype(
        pool: &mut DevPool,
        n_layer: usize,
        n_ctx: usize,
        n_head_kv: usize,
        head_dim: usize,
        f16: bool,
    ) -> Result<KvCache, String> {
        if n_layer == 0 || n_ctx == 0 || n_head_kv == 0 || head_dim == 0 {
            return Err("KV cache dimensions must be non-zero".into());
        }
        let plane = kv_layer_bytes_for(n_ctx, n_head_kv, head_dim, f16).ok_or("KV cache size overflow")?;
        let mut k = Vec::with_capacity(n_layer);
        let mut v = Vec::with_capacity(n_layer);
        for _ in 0..n_layer {
            k.push(pool.alloc(plane).ok_or("out of VRAM allocating K cache")?);
            v.push(pool.alloc(plane).ok_or("out of VRAM allocating V cache")?);
        }
        Ok(KvCache { k, v, n_ctx, n_head_kv, head_dim, f16, q8_0: false })
    }

    pub fn new_q8_0(pool: &mut DevPool, n_layer: usize, n_ctx: usize, n_head_kv: usize, head_dim: usize) -> Result<KvCache, String> {
        if n_layer == 0 || n_ctx == 0 || n_head_kv == 0 || head_dim == 0 {
            return Err("KV cache dimensions must be non-zero".into());
        }
        let plane = kv_layer_bytes_q8_0(n_ctx, n_head_kv, head_dim).ok_or("Q8_0 KV cache requires head_dim % 32 == 0")?;
        let mut k = Vec::with_capacity(n_layer);
        let mut v = Vec::with_capacity(n_layer);
        for _ in 0..n_layer {
            k.push(pool.alloc(plane).ok_or("out of VRAM allocating Q8_0 K cache")?);
            v.push(pool.alloc(plane).ok_or("out of VRAM allocating Q8_0 V cache")?);
        }
        Ok(KvCache { k, v, n_ctx, n_head_kv, head_dim, f16: false, q8_0: true })
    }

    pub fn is_f16(&self) -> bool {
        self.f16
    }

    pub fn is_q8_0(&self) -> bool {
        self.q8_0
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

fn rope_kv_write_ptx(f16: bool, dpos: bool) -> String {
    let cw_inv_2pi = f32_hex(1.0f32 / std::f32::consts::TAU);
    let neg_tau = -std::f64::consts::TAU;
    let neg_tau_hi = neg_tau as f32;
    let neg_tau_lo = (neg_tau - neg_tau_hi as f64) as f32;
    let cw_neg_2pi_hi = f32_hex(neg_tau_hi);
    let cw_neg_2pi_lo = f32_hex(neg_tau_lo);
    let entry = match (f16, dpos) {
        (false, false) => "rope_kv_write",
        (true, false) => "rope_kv_write_f16",
        (false, true) => "rope_kv_write_dpos",
        (true, true) => "rope_kv_write_f16_dpos",
    };
    let pos_param = if dpos { ".param .u64 pdpos" } else { ".param .u32 ppos0" };
    let pos_load = if dpos { "ld.param.u64 %rd10, [pdpos];\n    ld.global.u32 %r4, [%rd10];" } else { "ld.param.u32 %r4, [ppos0];" };
    let dst_shift = if f16 { 1 } else { 2 };
    let h_decl = if f16 { "\n    .reg .b16 %h<3>;" } else { "" };
    let store_k0 = if f16 { "cvt.rn.f16.f32 %h1, %f11;\n    st.global.u16 [%rd11], %h1;" } else { "st.global.f32 [%rd11], %f11;" };
    let store_k1 = if f16 { "cvt.rn.f16.f32 %h2, %f12;\n    st.global.u16 [%rd12], %h2;" } else { "st.global.f32 [%rd12], %f12;" };
    let store_kt = if f16 { "cvt.rn.f16.f32 %h1, %f7;\n    st.global.u16 [%rd11], %h1;" } else { "st.global.f32 [%rd11], %f7;" };
    let store_v = if f16 { "cvt.rn.f16.f32 %h2, %f8;\n    st.global.u16 [%rd12], %h2;" } else { "st.global.f32 [%rd12], %f8;" };
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry {entry}(
    .param .u64 pk_src,
    .param .u64 pv_src,
    .param .u64 pk_dst,
    .param .u64 pv_dst,
    .param .u64 pinv,
    .param .u32 pn_head_kv,
    .param .u32 phead_dim,
    .param .u32 pn_rot,
    {pos_param},
    .param .f32 pmscale,
    .param .u32 phalves
)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<16>;{h_decl}

    ld.param.u64 %rd1, [pk_src];
    ld.param.u64 %rd2, [pv_src];
    ld.param.u64 %rd3, [pk_dst];
    ld.param.u64 %rd4, [pv_dst];
    ld.param.u64 %rd5, [pinv];
    ld.param.u32 %r1, [pn_head_kv];
    ld.param.u32 %r2, [phead_dim];
    ld.param.u32 %r3, [pn_rot];
    {pos_load}
    ld.param.f32 %f1, [pmscale];
    ld.param.u32 %r5, [phalves];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %tid.x;
    div.u32 %r8, %r6, %r1;
    add.u32 %r8, %r8, %r4;
    cvt.rn.f32.u32 %f2, %r8;
    shr.u32 %r9, %r3, 1;
    setp.ne.u32 %p2, %r5, 0;

    // src base for (tok, kv_head)
    mul.wide.u32 %rd6, %r6, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;
    add.u64 %rd6, %rd1, %rd6;

    // dst base for (pos0 + tok, kv_head) = (pos0 * n_head_kv + ctaid.x) * head_dim
    mad.lo.u32 %r8, %r4, %r1, %r6;
    mul.wide.u32 %rd8, %r8, %r2;
    shl.b64 %rd8, %rd8, {dst_shift};
    add.u64 %rd9, %rd4, %rd8;
    add.u64 %rd8, %rd3, %rd8;

    // Warp 0: K RoPE pairs; warp 1: unrotated K tail; warps 2..3: V copy in parallel.
    setp.ge.u32 %p1, %r7, 64;
    @%p1 bra V_START;
    setp.ge.u32 %p1, %r7, 32;
    @%p1 bra TAIL_START;

    mov.u32 %r10, %r7;
ROPE_LOOP:
    setp.ge.u32 %p1, %r10, %r9;
    @%p1 bra DONE;
    mul.wide.u32 %rd10, %r10, 4;
    add.u64 %rd10, %rd5, %rd10;
    ld.global.f32 %f3, [%rd10];
    mul.f32 %f4, %f2, %f3;
    abs.f32 %f13, %f4;
    setp.le.f32 %p3, %f13, 0f42800000;
    @%p3 bra ANGLE_OK;
    neg.f32 %f15, %f4;
    fma.rn.f32 %f15, %f2, %f3, %f15;
    mul.f32 %f14, %f4, {cw_inv_2pi};
    cvt.rni.f32.f32 %f14, %f14;
    fma.rn.f32 %f4, %f14, {cw_neg_2pi_hi}, %f4;
    fma.rn.f32 %f4, %f14, {cw_neg_2pi_lo}, %f4;
    add.f32 %f4, %f4, %f15;
ANGLE_OK:
    cos.approx.f32 %f5, %f4;
    sin.approx.f32 %f6, %f4;
    mul.f32 %f5, %f5, %f1;
    mul.f32 %f6, %f6, %f1;

    shl.b32 %r11, %r10, 1;
    add.u32 %r12, %r11, 1;
    add.u32 %r13, %r10, %r9;
    selp.u32 %r11, %r10, %r11, %p2;
    selp.u32 %r12, %r13, %r12, %p2;

    mul.wide.u32 %rd10, %r11, 4;
    add.u64 %rd11, %rd6, %rd10;
    ld.global.f32 %f7, [%rd11];
    mul.wide.u32 %rd10, %r12, 4;
    add.u64 %rd12, %rd6, %rd10;
    ld.global.f32 %f8, [%rd12];
    mul.f32 %f9, %f7, %f5;
    mul.f32 %f10, %f8, %f6;
    sub.f32 %f11, %f9, %f10;
    mul.f32 %f9, %f7, %f6;
    mul.f32 %f10, %f8, %f5;
    add.f32 %f12, %f9, %f10;

    mul.wide.u32 %rd10, %r11, 1;
    shl.b64 %rd10, %rd10, {dst_shift};
    add.u64 %rd11, %rd8, %rd10;
    {store_k0}
    mul.wide.u32 %rd10, %r12, 1;
    shl.b64 %rd10, %rd10, {dst_shift};
    add.u64 %rd12, %rd8, %rd10;
    {store_k1}

    add.u32 %r10, %r10, 32;
    bra ROPE_LOOP;
TAIL_START:
    sub.u32 %r10, %r7, 32;
    add.u32 %r10, %r10, %r3;
TAIL_LOOP:
    setp.ge.u32 %p1, %r10, %r2;
    @%p1 bra DONE;
    mul.wide.u32 %rd10, %r10, 4;
    add.u64 %rd11, %rd6, %rd10;
    ld.global.f32 %f7, [%rd11];
    mul.wide.u32 %rd10, %r10, 1;
    shl.b64 %rd10, %rd10, {dst_shift};
    add.u64 %rd11, %rd8, %rd10;
    {store_kt}
    add.u32 %r10, %r10, 32;
    bra TAIL_LOOP;
V_START:
    sub.u32 %r10, %r7, 64;
V_LOOP:
    setp.ge.u32 %p1, %r10, %r2;
    @%p1 bra DONE;
    mul.wide.u32 %rd10, %r10, 4;
    add.u64 %rd12, %rd7, %rd10;
    ld.global.f32 %f8, [%rd12];
    mul.wide.u32 %rd10, %r10, 1;
    shl.b64 %rd10, %rd10, {dst_shift};
    add.u64 %rd12, %rd9, %rd10;
    {store_v}
    add.u32 %r10, %r10, 64;
    bra V_LOOP;
DONE:
    ret;
}}
"#
    )
}

/// Fused Q-RoPE (in-place) + K-RoPE + KV-cache write in a single launch (`n * (n_head + n_head_kv)` CTAs x `32` threads).
/// Uses 2-float Cody-Waite `f32` angle reduction (`0` `f64` ops, `sm_52`-safe).
/// When `dpos == true`, assumes `n == 1` and skips integer division.
pub fn rope_qkv_kv_write_ptx(f16: bool, dpos: bool) -> String {
    let cw_inv_2pi = f32_hex(1.0f32 / std::f32::consts::TAU);
    let neg_tau = -std::f64::consts::TAU;
    let neg_tau_hi = neg_tau as f32;
    let neg_tau_lo = (neg_tau - neg_tau_hi as f64) as f32;
    let cw_neg_2pi_hi = f32_hex(neg_tau_hi);
    let cw_neg_2pi_lo = f32_hex(neg_tau_lo);
    let entry = match (f16, dpos) {
        (false, false) => "rope_qkv_kv_write",
        (true, false) => "rope_qkv_kv_write_f16",
        (false, true) => "rope_qkv_kv_write_dpos",
        (true, true) => "rope_qkv_kv_write_f16_dpos",
    };
    let pos_param = if dpos { ".param .u64 pdpos" } else { ".param .u32 ppos0" };
    let pos_load = if dpos { "ld.param.u64 %rd10, [pdpos];\n    ld.global.u32 %r4, [%rd10];" } else { "ld.param.u32 %r4, [ppos0];" };
    let idx_compute = if dpos {
        "    mov.u32 %r14, 0;\n    mov.u32 %r15, %r6;\n    mov.u32 %r8, %r4;".to_string()
    } else {
        "    add.u32 %r16, %r1, %r17;\n    div.u32 %r14, %r6, %r16;\n    mul.lo.u32 %r15, %r14, %r16;\n    sub.u32 %r15, %r6, %r15;\n    add.u32 %r8, %r14, %r4;".to_string()
    };
    let dst_shift = if f16 { 1 } else { 2 };
    let h_decl = if f16 { "\n    .reg .b16 %h<3>;" } else { "" };
    let store_k0 = if f16 { "cvt.rn.f16.f32 %h1, %f11;\n    st.global.u16 [%rd11], %h1;" } else { "st.global.f32 [%rd11], %f11;" };
    let store_k1 = if f16 { "cvt.rn.f16.f32 %h2, %f12;\n    st.global.u16 [%rd12], %h2;" } else { "st.global.f32 [%rd12], %f12;" };
    let store_kt = if f16 { "cvt.rn.f16.f32 %h1, %f7;\n    st.global.u16 [%rd11], %h1;" } else { "st.global.f32 [%rd11], %f7;" };
    let store_v = if f16 { "cvt.rn.f16.f32 %h2, %f8;\n    st.global.u16 [%rd12], %h2;" } else { "st.global.f32 [%rd12], %f8;" };
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry {entry}(
    .param .u64 pq,
    .param .u64 pk_src,
    .param .u64 pv_src,
    .param .u64 pk_dst,
    .param .u64 pv_dst,
    .param .u64 pinv,
    .param .u32 pn_head,
    .param .u32 pn_head_kv,
    .param .u32 phead_dim,
    .param .u32 pn_rot,
    {pos_param},
    .param .f32 pmscale,
    .param .u32 phalves
)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<18>;
    .reg .b64 %rd<15>;
    .reg .f32 %f<16>;{h_decl}

    ld.param.u64 %rd14, [pq];
    ld.param.u64 %rd1, [pk_src];
    ld.param.u64 %rd2, [pv_src];
    ld.param.u64 %rd3, [pk_dst];
    ld.param.u64 %rd4, [pv_dst];
    ld.param.u64 %rd5, [pinv];
    ld.param.u32 %r1, [pn_head];
    ld.param.u32 %r17, [pn_head_kv];
    ld.param.u32 %r2, [phead_dim];
    ld.param.u32 %r3, [pn_rot];
    {pos_load}
    ld.param.f32 %f1, [pmscale];
    ld.param.u32 %r5, [phalves];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %tid.x;
{idx_compute}
    cvt.rn.f32.u32 %f2, %r8;
    shr.u32 %r9, %r3, 1;
    setp.ne.u32 %p2, %r5, 0;

    setp.lt.u32 %p1, %r15, %r1;
    @%p1 bra DO_Q;

    // KV head: kvh = %r15 - n_head
    sub.u32 %r15, %r15, %r1;
    mad.lo.u32 %r16, %r14, %r17, %r15;
    mul.wide.u32 %rd6, %r16, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;
    add.u64 %rd6, %rd1, %rd6;

    mad.lo.u32 %r16, %r8, %r17, %r15;
    mul.wide.u32 %rd8, %r16, %r2;
    shl.b64 %rd8, %rd8, {dst_shift};
    add.u64 %rd9, %rd4, %rd8;
    add.u64 %rd8, %rd3, %rd8;

    mov.u32 %r10, %r7;
K_ROPE_LOOP:
    setp.ge.u32 %p1, %r10, %r9;
    @%p1 bra K_TAIL_INIT;
    mul.wide.u32 %rd10, %r10, 4;
    add.u64 %rd10, %rd5, %rd10;
    ld.global.f32 %f3, [%rd10];
    mul.f32 %f4, %f2, %f3;
    abs.f32 %f13, %f4;
    setp.le.f32 %p3, %f13, 0f42800000;
    @%p3 bra K_ANGLE_OK;
    neg.f32 %f15, %f4;
    fma.rn.f32 %f15, %f2, %f3, %f15;
    mul.f32 %f14, %f4, {cw_inv_2pi};
    cvt.rni.f32.f32 %f14, %f14;
    fma.rn.f32 %f4, %f14, {cw_neg_2pi_hi}, %f4;
    fma.rn.f32 %f4, %f14, {cw_neg_2pi_lo}, %f4;
    add.f32 %f4, %f4, %f15;
K_ANGLE_OK:
    cos.approx.f32 %f5, %f4;
    sin.approx.f32 %f6, %f4;
    mul.f32 %f5, %f5, %f1;
    mul.f32 %f6, %f6, %f1;

    shl.b32 %r11, %r10, 1;
    add.u32 %r12, %r11, 1;
    add.u32 %r13, %r10, %r9;
    selp.u32 %r11, %r10, %r11, %p2;
    selp.u32 %r12, %r13, %r12, %p2;

    mul.wide.u32 %rd10, %r11, 4;
    add.u64 %rd11, %rd6, %rd10;
    ld.global.f32 %f7, [%rd11];
    mul.wide.u32 %rd10, %r12, 4;
    add.u64 %rd12, %rd6, %rd10;
    ld.global.f32 %f8, [%rd12];
    mul.f32 %f9, %f7, %f5;
    mul.f32 %f10, %f8, %f6;
    sub.f32 %f11, %f9, %f10;
    mul.f32 %f9, %f7, %f6;
    mul.f32 %f10, %f8, %f5;
    add.f32 %f12, %f9, %f10;

    mul.wide.u32 %rd10, %r11, 1;
    shl.b64 %rd10, %rd10, {dst_shift};
    add.u64 %rd11, %rd8, %rd10;
    {store_k0}
    mul.wide.u32 %rd10, %r12, 1;
    shl.b64 %rd10, %rd10, {dst_shift};
    add.u64 %rd12, %rd8, %rd10;
    {store_k1}
    add.u32 %r10, %r10, 32;
    bra K_ROPE_LOOP;
K_TAIL_INIT:
    add.u32 %r10, %r7, %r3;
K_TAIL_LOOP:
    setp.ge.u32 %p1, %r10, %r2;
    @%p1 bra V_INIT;
    mul.wide.u32 %rd10, %r10, 4;
    add.u64 %rd11, %rd6, %rd10;
    ld.global.f32 %f7, [%rd11];
    mul.wide.u32 %rd10, %r10, 1;
    shl.b64 %rd10, %rd10, {dst_shift};
    add.u64 %rd11, %rd8, %rd10;
    {store_kt}
    add.u32 %r10, %r10, 32;
    bra K_TAIL_LOOP;
V_INIT:
    mov.u32 %r10, %r7;
V_LOOP:
    setp.ge.u32 %p1, %r10, %r2;
    @%p1 bra DONE;
    mul.wide.u32 %rd10, %r10, 4;
    add.u64 %rd12, %rd7, %rd10;
    ld.global.f32 %f8, [%rd12];
    mul.wide.u32 %rd10, %r10, 1;
    shl.b64 %rd10, %rd10, {dst_shift};
    add.u64 %rd12, %rd9, %rd10;
    {store_v}
    add.u32 %r10, %r10, 32;
    bra V_LOOP;

DO_Q:
    mad.lo.u32 %r16, %r14, %r1, %r15;
    mul.wide.u32 %rd6, %r16, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd14, %rd6;

    mov.u32 %r10, %r7;
Q_ROPE_LOOP:
    setp.ge.u32 %p1, %r10, %r9;
    @%p1 bra DONE;
    mul.wide.u32 %rd10, %r10, 4;
    add.u64 %rd10, %rd5, %rd10;
    ld.global.f32 %f3, [%rd10];
    mul.f32 %f4, %f2, %f3;
    abs.f32 %f13, %f4;
    setp.le.f32 %p3, %f13, 0f42800000;
    @%p3 bra Q_ANGLE_OK;
    neg.f32 %f15, %f4;
    fma.rn.f32 %f15, %f2, %f3, %f15;
    mul.f32 %f14, %f4, {cw_inv_2pi};
    cvt.rni.f32.f32 %f14, %f14;
    fma.rn.f32 %f4, %f14, {cw_neg_2pi_hi}, %f4;
    fma.rn.f32 %f4, %f14, {cw_neg_2pi_lo}, %f4;
    add.f32 %f4, %f4, %f15;
Q_ANGLE_OK:
    cos.approx.f32 %f5, %f4;
    sin.approx.f32 %f6, %f4;
    mul.f32 %f5, %f5, %f1;
    mul.f32 %f6, %f6, %f1;

    shl.b32 %r11, %r10, 1;
    add.u32 %r12, %r11, 1;
    add.u32 %r13, %r10, %r9;
    selp.u32 %r11, %r10, %r11, %p2;
    selp.u32 %r12, %r13, %r12, %p2;

    mul.wide.u32 %rd10, %r11, 4;
    add.u64 %rd11, %rd6, %rd10;
    ld.global.f32 %f7, [%rd11];
    mul.wide.u32 %rd10, %r12, 4;
    add.u64 %rd12, %rd6, %rd10;
    ld.global.f32 %f8, [%rd12];
    mul.f32 %f9, %f7, %f5;
    mul.f32 %f10, %f8, %f6;
    sub.f32 %f11, %f9, %f10;
    mul.f32 %f9, %f7, %f6;
    mul.f32 %f10, %f8, %f5;
    add.f32 %f12, %f9, %f10;

    st.global.f32 [%rd11], %f11;
    st.global.f32 [%rd12], %f12;
    add.u32 %r10, %r10, 32;
    bra Q_ROPE_LOOP;
DONE:
    ret;
}}
"#
    )
}

/// PTX kernel for fused K-RoPE + fp32 KV cache write.
pub fn ptx_rope_kv_write() -> String {
    rope_kv_write_ptx(false, false)
}

/// PTX kernel for fused K-RoPE + fp16 KV cache write.
pub fn ptx_rope_kv_write_f16() -> String {
    rope_kv_write_ptx(true, false)
}

fn kv_write_ptx(f16: bool, dpos: bool) -> String {
    let entry = match (f16, dpos) {
        (false, false) => "kv_write",
        (true, false) => "kv_write_f16",
        (false, true) => "kv_write_dpos",
        (true, true) => "kv_write_f16_dpos",
    };
    let pos_param = if dpos { ".param .u64 pdpos" } else { ".param .u32 ppos0" };
    let pos_load = if dpos { "ld.param.u64 %rd7, [pdpos];\n    ld.global.u32 %r4, [%rd7];" } else { "ld.param.u32 %r4, [ppos0];" };
    let dst_shift = if f16 { 1 } else { 2 };
    let h_decl = if f16 { "\n    .reg .b16 %h<3>;" } else { "" };
    let store_k = if f16 { "cvt.rn.f16.f32 %h1, %f1;\n    st.global.u16 [%rd2], %h1;" } else { "st.global.f32 [%rd2], %f1;" };
    let store_v = if f16 { "cvt.rn.f16.f32 %h2, %f2;\n    st.global.u16 [%rd4], %h2;" } else { "st.global.f32 [%rd4], %f2;" };
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry {entry}(
    .param .u64 pk_src,
    .param .u64 pv_src,
    .param .u64 pk_dst,
    .param .u64 pv_dst,
    .param .u32 pkvd,
    {pos_param},
    .param .u32 pn,
    .param .u32 pn_ctx
)
{{
    .reg .pred %p<3>;
    .reg .b32 %r<9>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<3>;{h_decl}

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
    {pos_load}
    add.u32 %r6, %r6, %r4;
    ld.param.u32 %r4, [pn_ctx];
    setp.ge.u32 %p2, %r6, %r4;
    @%p2 bra DONE;

    mul.wide.u32 %rd5, %r1, 4;
    mul.wide.u32 %rd6, %r6, %r3;
    cvt.u64.u32 %rd7, %r7;
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, {dst_shift};

    ld.param.u64 %rd1, [pk_src];
    add.u64 %rd1, %rd1, %rd5;
    ld.global.f32 %f1, [%rd1];
    ld.param.u64 %rd2, [pk_dst];
    add.u64 %rd2, %rd2, %rd6;
    {store_k}

    ld.param.u64 %rd3, [pv_src];
    add.u64 %rd3, %rd3, %rd5;
    ld.global.f32 %f2, [%rd3];
    ld.param.u64 %rd4, [pv_dst];
    add.u64 %rd4, %rd4, %rd6;
    {store_v}
DONE:
    ret;
}}
"#
    )
}

/// PTX kernel writing `n` tokens of fp32 K and V into the cache at `pos0..pos0+n`.
pub fn ptx_kv_write() -> String {
    kv_write_ptx(false, false)
}

/// PTX kernel writing `n` tokens of fp32 K and V as fp16 into the cache at `pos0..pos0+n`.
pub fn ptx_kv_write_f16() -> String {
    kv_write_ptx(true, false)
}

fn causal_gqa_ptx(f16: bool, dpos: bool) -> String {
    let entry = match (f16, dpos) {
        (false, false) => "causal_gqa",
        (true, false) => "causal_gqa_f16",
        (false, true) => "causal_gqa_dpos",
        (true, true) => "causal_gqa_f16_dpos",
    };
    let pos_param = if dpos { ".param .u64 pdpos" } else { ".param .u32 ppos0" };
    let pos_load = if dpos { "ld.param.u64 %rd15, [pdpos];\n    ld.global.u32 %r4, [%rd15];" } else { "ld.param.u32 %r4, [ppos0];" };
    let kv_shift = if f16 { 1 } else { 2 };
    let kv_elem = if f16 { 2 } else { 4 };
    let h_decl = if f16 { "\n    .reg .b16 %h<2>;" } else { "" };
    let load_k = if f16 { "ld.global.u16 %h0, [%rd14];\n    cvt.f32.f16 %f7, %h0;" } else { "ld.global.f32 %f7, [%rd14];" };
    let load_v = if f16 { "ld.global.u16 %h1, [%rd15];\n    cvt.f32.f16 %f17, %h1;" } else { "ld.global.f32 %f17, [%rd15];" };
    let log2e = f32_hex(std::f32::consts::LOG2_E);
    let neg_2log2e = f32_hex(-2.0_f32 * std::f32::consts::LOG2_E);
    let neg_log2e = f32_hex(-std::f32::consts::LOG2_E);
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry {entry}(
    .param .u64 pq,
    .param .u64 pk_cache,
    .param .u64 pv_cache,
    .param .u64 pout,
    .param .u32 pn_head,
    .param .u32 pn_head_kv,
    .param .u32 phead_dim,
    {pos_param},
    .param .u32 pn_ctx,
    .param .f32 pattn_scale,
    .param .f32 psoftcap,
    .param .u32 pwindow,
    .param .u32 pgated
)
{{
    .reg .pred %p<8>;
    .reg .b32 %r<26>;
    .reg .b64 %rd<19>;
    .reg .f32 %f<20>;{h_decl}

    ld.param.u64 %rd1, [pq];
    ld.param.u64 %rd2, [pk_cache];
    ld.param.u64 %rd3, [pv_cache];
    ld.param.u64 %rd4, [pout];
    ld.param.u32 %r1, [pn_head];
    ld.param.u32 %r2, [pn_head_kv];
    ld.param.u32 %r3, [phead_dim];
    {pos_load}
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

    // Shared memory accumulator base (generic 64-bit pointer via cvta.shared.u64).
    cvta.shared.u64 %rd16, smem;
    mov.u32 %r21, %r9;
INIT_LOOP:
    setp.ge.u32 %p5, %r21, %r3;
    @%p5 bra INIT_DONE;
    mul.wide.u32 %rd17, %r21, 4;
    add.u64 %rd17, %rd16, %rd17;
    st.f32 [%rd17], 0f00000000;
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
    shl.b64 %rd8, %rd8, {kv_shift};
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
    mul.wide.u32 %rd18, %r21, {kv_elem};
    add.u64 %rd14, %rd10, %rd18;
    {load_k}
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
    mul.wide.u32 %rd12, %r21, 4;
    add.u64 %rd17, %rd16, %rd12;
    ld.f32 %f16, [%rd17];
    mul.wide.u32 %rd18, %r21, {kv_elem};
    add.u64 %rd15, %rd11, %rd18;
    {load_v}
    mul.f32 %f16, %f16, %f14;
    fma.rn.f32 %f16, %f17, %f15, %f16;
    st.f32 [%rd17], %f16;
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
    mul.wide.u32 %rd12, %r21, 4;
    add.u64 %rd17, %rd16, %rd12;
    ld.f32 %f16, [%rd17];
    mul.f32 %f16, %f16, %f18;
    @!%p2 bra NO_GATE;
    add.u64 %rd13, %rd6, %rd12;
    ld.global.f32 %f19, [%rd13];
    mul.f32 %f19, %f19, {neg_log2e};
    ex2.approx.f32 %f19, %f19;
    add.f32 %f19, %f19, 0f3F800000;
    div.rn.f32 %f19, 0f3F800000, %f19;
    mul.f32 %f16, %f16, %f19;
NO_GATE:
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

/// Returns PTX 7.0 source for `Q8_0` (`34 B` / 32 elements) KV cache write (1 warp per 32-element block).
pub fn ptx_kv_write_q8_0() -> String {
    let inv_127 = f32_hex(1.0f32 / 127.0f32);
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry kv_write_q8_0(
    .param .u64 pk,
    .param .u64 pv,
    .param .u64 pkc,
    .param .u64 pvc,
    .param .u32 pkvd,
    .param .u32 ppos0,
    .param .u32 pn,
    .param .u32 pnctx
)
{{
    .reg .u32 %r<16>;
    .reg .s32 %rs<4>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<8>;
    .reg .b16 %h<2>;
    .reg .pred %p<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [pkvd];
    ld.param.u32 %r3, [ppos0];
    shr.u32 %r4, %r2, 5;          // blocks_per_row
    div.u32 %r5, %r0, %r4;        // tok
    rem.u32 %r6, %r0, %r4;        // blk_in_row
    add.u32 %r7, %r3, %r5;        // dst_pos

    mad.lo.u32 %r8, %r5, %r2, %r1;
    shl.b32 %r9, %r6, 5;
    add.u32 %r8, %r8, %r9;        // src_idx
    mul.wide.u32 %rd0, %r8, 4;

    mad.lo.u32 %r10, %r7, %r4, %r6;
    mul.wide.u32 %rd1, %r10, 34;  // dst_blk_byte_off
    cvt.u64.u32 %rd2, %r1;
    add.u64 %rd2, %rd1, %rd2;
    add.u64 %rd2, %rd2, 2;        // dst_q_byte_off

    ld.param.u64 %rd3, [pk];
    ld.param.u64 %rd4, [pv];
    ld.param.u64 %rd5, [pkc];
    ld.param.u64 %rd6, [pvc];

    mov.u32 %r11, 0;
KV_LOOP:
    setp.eq.u32 %p0, %r11, 0;
    selp.u64 %rd7, %rd3, %rd4, %p0;
    selp.u64 %rd8, %rd5, %rd6, %p0;
    add.u64 %rd9, %rd7, %rd0;
    ld.global.f32 %f0, [%rd9];
    abs.f32 %f1, %f0;

    mov.b32 %r12, %f1;
    shfl.sync.bfly.b32 %r13, %r12, 16, 31, -1;
    mov.b32 %f2, %r13;
    max.f32 %f1, %f1, %f2;
    mov.b32 %r12, %f1;
    shfl.sync.bfly.b32 %r13, %r12, 8, 31, -1;
    mov.b32 %f2, %r13;
    max.f32 %f1, %f1, %f2;
    mov.b32 %r12, %f1;
    shfl.sync.bfly.b32 %r13, %r12, 4, 31, -1;
    mov.b32 %f2, %r13;
    max.f32 %f1, %f1, %f2;
    mov.b32 %r12, %f1;
    shfl.sync.bfly.b32 %r13, %r12, 2, 31, -1;
    mov.b32 %f2, %r13;
    max.f32 %f1, %f1, %f2;
    mov.b32 %r12, %f1;
    shfl.sync.bfly.b32 %r13, %r12, 1, 31, -1;
    mov.b32 %f2, %r13;
    max.f32 %f1, %f1, %f2;

    mul.f32 %f3, %f1, {inv_127};
    cvt.rn.f16.f32 %h0, %f3;
    cvt.f32.f16 %f4, %h0;
    setp.eq.f32 %p1, %f4, 0f00000000;
    rcp.rn.f32 %f5, %f4;
    @%p1 mov.f32 %f5, 0f00000000;

    mul.f32 %f6, %f0, %f5;
    cvt.rni.s32.f32 %rs0, %f6;
    max.s32 %rs0, %rs0, -127;
    min.s32 %rs0, %rs0, 127;

    setp.eq.u32 %p2, %r1, 0;
    @!%p2 bra SKIP_D;
    add.u64 %rd10, %rd8, %rd1;
    st.global.b16 [%rd10], %h0;
SKIP_D:
    add.u64 %rd11, %rd8, %rd2;
    mov.b32 %r14, %rs0;
    and.b32 %r14, %r14, 255;
    st.global.u8 [%rd11], %r14;

    add.u32 %r11, %r11, 1;
    setp.lt.u32 %p3, %r11, 2;
    @%p3 bra KV_LOOP;
    ret;
}}
"#
    )
}

/// `d_pos` variant of [`ptx_kv_write_q8_0`] reading `pos0` from device memory (`cuGraph`-capturable).
pub fn ptx_kv_write_q8_0_dpos() -> String {
    ptx_kv_write_q8_0()
        .replace(".entry kv_write_q8_0(", ".entry kv_write_q8_0_dpos(")
        .replace(".param .u32 ppos0,", ".param .u64 ppos_ptr,")
        .replace("ld.param.u32 %r3, [ppos0];", "ld.param.u64 %rd11, [ppos_ptr];\n    ld.global.u32 %r3, [%rd11];")
}

/// Generates `sm_52`-safe 8-warp (`256`-thread) register-cached split-K causal GQA attention
/// reading `Q8_0`-quantized K/V cache planes directly (`head_dim % 32 == 0 && head_dim <= 256`).
/// Uses dynamic shared memory of `8 * (head_dim + 2) * 4` bytes once at the end to combine warps.
pub fn ptx_causal_gqa_q8_0_fast(dpos: bool) -> String {
    use std::fmt::Write as _;
    let log2e = f32_hex(std::f32::consts::LOG2_E);
    let entry = if dpos { "causal_gqa_q8_0_fast_dpos" } else { "causal_gqa_q8_0_fast" };
    let pos_param = if dpos { ".param .u64 ppos_ptr," } else { ".param .u32 ppos0," };
    let pos_load =
        if dpos { "    ld.param.u64 %rd15, [ppos_ptr];\n    ld.global.u32 %r5, [%rd15];" } else { "    ld.param.u32 %r5, [ppos0];" };
    let mut s = String::with_capacity(12_288);
    let _ = writeln!(
        s,
        r#".version 7.0
.target sm_52
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry {entry}(
    .param .u64 pq,
    .param .u64 pkc,
    .param .u64 pvc,
    .param .u64 pout,
    .param .u32 pnh,
    .param .u32 pnhkv,
    .param .u32 phd,
    {pos_param}
    .param .u32 pnctx,
    .param .f32 pscale,
    .param .f32 psoftcap,
    .param .u32 pwin
)
{{
    .reg .u32 %r<32>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>, %fq<8>, %fo<8>;
    .reg .b16 %h<2>;
    .reg .pred %p<6>;

    cvta.shared.u64 %rd16, smem;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    shr.u32 %r27, %r1, 5;         // warp (0..7)
    and.b32 %r28, %r1, 31;        // lane (0..31)

    ld.param.u32 %r2, [pnh];
    ld.param.u32 %r3, [pnhkv];
    ld.param.u32 %r4, [phd];
{pos_load}
    ld.param.u32 %r6, [pwin];
    ld.param.f32 %f0, [pscale];
    ld.param.f32 %f1, [psoftcap];

    div.u32 %r7, %r0, %r2;        // tok
    rem.u32 %r8, %r0, %r2;        // q_head
    div.u32 %r9, %r2, %r3;        // group
    div.u32 %r10, %r8, %r9;       // kv_head
    shr.u32 %r11, %r4, 5;         // n_blk = head_dim / 32 (1..8)
    mul.lo.u32 %r12, %r3, %r11;   // blocks_per_row
    mul.lo.u32 %r13, %r10, %r11;  // kv_head_blk_off
    add.u32 %r14, %r5, %r7;       // q_pos

    mov.u32 %r15, 0;              // k_start
    setp.eq.u32 %p0, %r6, 0;
    @%p0 bra WIN_DONE;
    add.u32 %r16, %r14, 1;
    setp.le.u32 %p0, %r16, %r6;
    @%p0 bra WIN_DONE;
    sub.u32 %r15, %r16, %r6;
WIN_DONE:

    ld.param.u64 %rd0, [pq];
    ld.param.u64 %rd1, [pkc];
    ld.param.u64 %rd2, [pvc];
    ld.param.u64 %rd3, [pout];

    mad.lo.u32 %r17, %r7, %r2, %r8;
    mul.lo.u32 %r17, %r17, %r4;   // q/out base elem
    mul.wide.u32 %rd4, %r17, 4;
    add.u64 %rd5, %rd0, %rd4;     // q_ptr
    add.u64 %rd6, %rd3, %rd4;     // out_ptr

    mov.f32 %fo0, 0f00000000;
    mov.f32 %fo1, 0f00000000;
    mov.f32 %fo2, 0f00000000;
    mov.f32 %fo3, 0f00000000;
    mov.f32 %fo4, 0f00000000;
    mov.f32 %fo5, 0f00000000;
    mov.f32 %fo6, 0f00000000;
    mov.f32 %fo7, 0f00000000;
"#
    );
    for b in 0..8usize {
        let elem = b * 32;
        let _ = writeln!(
            s,
            "    setp.lt.u32 %p0, {b}, %r11;\n\
    @!%p0 bra LQ_SKIP_{b};\n\
    add.u32 %r19, %r28, {elem};\n\
    mul.wide.u32 %rd7, %r19, 4;\n\
    add.u64 %rd8, %rd5, %rd7;\n\
    ld.global.f32 %fq{b}, [%rd8];\n\
    mul.f32 %fq{b}, %fq{b}, %f0;\n\
LQ_SKIP_{b}:"
        );
    }
    s.push_str(
        r#"
    mov.f32 %f3, 0fFF7FFFFF;      // m = -FLT_MAX
    mov.f32 %f4, 0f00000000;      // l = 0.0
    add.u32 %r23, %r15, %r27;     // k_pos = k_start + warp
    cvt.u64.u32 %rd10, %r28;
    add.u64 %rd10, %rd10, 2;      // lane + 2

K_LOOP:
    setp.gt.u32 %p0, %r23, %r14;
    @%p0 bra K_DONE;

    mad.lo.u32 %r24, %r23, %r12, %r13;
    mul.wide.u32 %rd9, %r24, 34;
    mov.f32 %f5, 0f00000000;
"#,
    );
    for b in 0..8usize {
        let off = b * 34;
        let _ = writeln!(
            s,
            "    setp.lt.u32 %p0, {b}, %r11;\n\
    @!%p0 bra DOT_SKIP_{b};\n\
    add.u64 %rd12, %rd1, %rd9;\n\
    add.u64 %rd12, %rd12, {off};\n\
    ld.global.b16 %h0, [%rd12];\n\
    cvt.f32.f16 %f6, %h0;\n\
    add.u64 %rd13, %rd12, %rd10;\n\
    ld.global.s8 %rs0, [%rd13];\n\
    cvt.rn.f32.s32 %f7, %rs0;\n\
    mul.f32 %f7, %f7, %f6;\n\
    fma.rn.f32 %f5, %fq{b}, %f7, %f5;\n\
DOT_SKIP_{b}:"
        );
    }
    for d in [16, 8, 4, 2, 1] {
        let _ = writeln!(
            s,
            "    mov.b32 %r25, %f5;\n\
    shfl.sync.bfly.b32 %r26, %r25, {d}, 31, -1;\n\
    mov.b32 %f6, %r26;\n\
    add.f32 %f5, %f5, %f6;"
        );
    }
    let _ = writeln!(
        s,
        r#"    setp.le.f32 %p1, %f1, 0f00000000;
    @%p1 bra NO_CAP;
    div.rn.f32 %f6, %f5, %f1;
    mul.f32 %f6, %f6, 0f40000000;
    mul.f32 %f6, %f6, {log2e};
    min.f32 %f6, %f6, 0f42800000; // 2^128 is infinite, and the division would give NaN.
    ex2.approx.f32 %f6, %f6;
    sub.f32 %f7, %f6, 0f3F800000;
    add.f32 %f8, %f6, 0f3F800000;
    div.rn.f32 %f6, %f7, %f8;
    mul.f32 %f5, %f6, %f1;
NO_CAP:
    max.f32 %f9, %f3, %f5;
    sub.f32 %f10, %f3, %f9;
    mul.f32 %f10, %f10, {log2e};
    ex2.approx.f32 %f10, %f10;
    sub.f32 %f11, %f5, %f9;
    mul.f32 %f11, %f11, {log2e};
    ex2.approx.f32 %f11, %f11;
    fma.rn.f32 %f4, %f4, %f10, %f11;
    mov.f32 %f3, %f9;
"#
    );
    for b in 0..8usize {
        let off = b * 34;
        let _ = writeln!(
            s,
            "    setp.lt.u32 %p0, {b}, %r11;\n\
    @!%p0 bra ACC_SKIP_{b};\n\
    add.u64 %rd12, %rd2, %rd9;\n\
    add.u64 %rd12, %rd12, {off};\n\
    ld.global.b16 %h0, [%rd12];\n\
    cvt.f32.f16 %f6, %h0;\n\
    add.u64 %rd13, %rd12, %rd10;\n\
    ld.global.s8 %rs0, [%rd13];\n\
    cvt.rn.f32.s32 %f7, %rs0;\n\
    mul.f32 %f7, %f7, %f6;\n\
    mul.f32 %fo{b}, %fo{b}, %f10;\n\
    fma.rn.f32 %fo{b}, %f11, %f7, %fo{b};\n\
ACC_SKIP_{b}:"
        );
    }
    let _ = writeln!(
        s,
        r#"    add.u32 %r23, %r23, 8;
    bra K_LOOP;

K_DONE:
    add.u32 %r29, %r4, 2;
    mul.lo.u32 %r30, %r27, %r29;
    mul.wide.u32 %rd14, %r30, 4;
    add.u64 %rd14, %rd16, %rd14;
    setp.eq.u32 %p0, %r28, 0;
    @!%p0 bra ST_O;
    st.f32 [%rd14], %f3;
    st.f32 [%rd14+4], %f4;
ST_O:
    add.u64 %rd14, %rd14, 8;
"#
    );
    for b in 0..8usize {
        let elem = b * 32;
        let _ = writeln!(
            s,
            "    setp.lt.u32 %p0, {b}, %r11;\n\
    @!%p0 bra STO_SKIP_{b};\n\
    add.u32 %r19, %r28, {elem};\n\
    mul.wide.u32 %rd7, %r19, 4;\n\
    add.u64 %rd8, %rd14, %rd7;\n\
    st.f32 [%rd8], %fo{b};\n\
STO_SKIP_{b}:"
        );
    }
    let _ = writeln!(
        s,
        r#"    bar.sync 0;

    setp.ne.u32 %p0, %r27, 0;
    @%p0 bra DONE;

    mov.f32 %f3, 0fFF7FFFFF;
    mov.u32 %r20, 0;
MAX_W:
    setp.ge.u32 %p0, %r20, 8;
    @%p0 bra MAX_W_DONE;
    mul.lo.u32 %r30, %r20, %r29;
    mul.wide.u32 %rd14, %r30, 4;
    add.u64 %rd14, %rd16, %rd14;
    ld.f32 %f6, [%rd14];
    max.f32 %f3, %f3, %f6;
    add.u32 %r20, %r20, 1;
    bra MAX_W;
MAX_W_DONE:

    mov.f32 %f4, 0f00000000;
    mov.f32 %fo0, 0f00000000;
    mov.f32 %fo1, 0f00000000;
    mov.f32 %fo2, 0f00000000;
    mov.f32 %fo3, 0f00000000;
    mov.f32 %fo4, 0f00000000;
    mov.f32 %fo5, 0f00000000;
    mov.f32 %fo6, 0f00000000;
    mov.f32 %fo7, 0f00000000;
    mov.u32 %r20, 0;
SUM_W:
    setp.ge.u32 %p0, %r20, 8;
    @%p0 bra SUM_W_DONE;
    mul.lo.u32 %r30, %r20, %r29;
    mul.wide.u32 %rd14, %r30, 4;
    add.u64 %rd14, %rd16, %rd14;
    ld.f32 %f6, [%rd14];
    ld.f32 %f7, [%rd14+4];
    setp.le.f32 %p0, %f7, 0f00000000;
    @%p0 bra SUM_W_NEXT;
    sub.f32 %f8, %f6, %f3;
    mul.f32 %f8, %f8, {log2e};
    ex2.approx.f32 %f8, %f8;
    fma.rn.f32 %f4, %f7, %f8, %f4;
    add.u64 %rd14, %rd14, 8;
"#
    );
    for b in 0..8usize {
        let elem = b * 32;
        let _ = writeln!(
            s,
            "    setp.lt.u32 %p0, {b}, %r11;\n\
    @!%p0 bra SWO_SKIP_{b};\n\
    add.u32 %r19, %r28, {elem};\n\
    mul.wide.u32 %rd7, %r19, 4;\n\
    add.u64 %rd8, %rd14, %rd7;\n\
    ld.f32 %f9, [%rd8];\n\
    fma.rn.f32 %fo{b}, %f9, %f8, %fo{b};\n\
SWO_SKIP_{b}:"
        );
    }
    s.push_str(
        r#"SUM_W_NEXT:
    add.u32 %r20, %r20, 1;
    bra SUM_W;
SUM_W_DONE:
    div.rn.f32 %f5, 0f3F800000, %f4;
"#,
    );
    for b in 0..8usize {
        let elem = b * 32;
        let _ = writeln!(
            s,
            "    setp.lt.u32 %p0, {b}, %r11;\n\
    @!%p0 bra OUT_SKIP_{b};\n\
    add.u32 %r19, %r28, {elem};\n\
    mul.wide.u32 %rd7, %r19, 4;\n\
    add.u64 %rd8, %rd6, %rd7;\n\
    mul.f32 %f9, %fo{b}, %f5;\n\
    st.global.f32 [%rd8], %f9;\n\
OUT_SKIP_{b}:"
        );
    }
    s.push_str("DONE:\n    ret;\n}\n");
    s
}

/// Returns PTX 7.0 source for causal GQA reading `Q8_0` KV cache planes directly (`head_dim % 32 == 0`, `<= 256`).
pub fn ptx_causal_gqa_q8_0() -> String {
    let log2e = f32_hex(std::f32::consts::LOG2_E);
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry causal_gqa_q8_0(
    .param .u64 pq,
    .param .u64 pkc,
    .param .u64 pvc,
    .param .u64 pout,
    .param .u32 pnh,
    .param .u32 pnhkv,
    .param .u32 phd,
    .param .u32 ppos0,
    .param .u32 pnctx,
    .param .f32 pscale,
    .param .f32 psoftcap,
    .param .u32 pwin
)
{{
    .shared .align 16 .f32 sm_q[256];
    .shared .align 16 .f32 sm_o[256];
    .reg .u32 %r<28>;
    .reg .s32 %rs<4>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .b16 %h<2>;
    .reg .pred %p<6>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [pnh];
    ld.param.u32 %r3, [pnhkv];
    ld.param.u32 %r4, [phd];
    ld.param.u32 %r5, [ppos0];
    ld.param.u32 %r6, [pwin];
    ld.param.f32 %f0, [pscale];
    ld.param.f32 %f1, [psoftcap];

    div.u32 %r7, %r0, %r2;        // tok
    rem.u32 %r8, %r0, %r2;        // q_head
    div.u32 %r9, %r2, %r3;        // group
    div.u32 %r10, %r8, %r9;       // kv_head
    shr.u32 %r11, %r4, 5;         // n_blk = head_dim / 32
    mul.lo.u32 %r12, %r3, %r11;   // blocks_per_row
    mul.lo.u32 %r13, %r10, %r11;  // kv_head_blk_off
    add.u32 %r14, %r5, %r7;       // q_pos

    mov.u32 %r15, 0;              // k_start
    setp.eq.u32 %p0, %r6, 0;
    @%p0 bra WIN_DONE;
    add.u32 %r16, %r14, 1;
    setp.le.u32 %p0, %r16, %r6;
    @%p0 bra WIN_DONE;
    sub.u32 %r15, %r16, %r6;
WIN_DONE:

    ld.param.u64 %rd0, [pq];
    ld.param.u64 %rd1, [pkc];
    ld.param.u64 %rd2, [pvc];
    ld.param.u64 %rd3, [pout];

    mad.lo.u32 %r17, %r7, %r2, %r8;
    mul.lo.u32 %r17, %r17, %r4;   // q/out base elem
    mul.wide.u32 %rd4, %r17, 4;
    add.u64 %rd5, %rd0, %rd4;     // q_ptr
    add.u64 %rd6, %rd3, %rd4;     // out_ptr

    mov.u32 %r18, 0;
LOAD_Q:
    setp.ge.u32 %p0, %r18, %r11;
    @%p0 bra LOAD_Q_DONE;
    shl.b32 %r19, %r18, 5;
    add.u32 %r19, %r19, %r1;      // elem = b*32 + lane
    mul.wide.u32 %rd7, %r19, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.global.f32 %f2, [%rd8];
    mul.f32 %f2, %f2, %f0;        // pre-scaled q
    shl.b32 %r20, %r19, 2;
    mov.u32 %r21, sm_q;
    add.u32 %r21, %r21, %r20;
    st.shared.f32 [%r21], %f2;
    mov.u32 %r22, sm_o;
    add.u32 %r22, %r22, %r20;
    st.shared.f32 [%r22], 0f00000000;
    add.u32 %r18, %r18, 1;
    bra LOAD_Q;
LOAD_Q_DONE:

    mov.f32 %f3, 0fFF7FFFFF;      // m = -FLT_MAX
    mov.f32 %f4, 0f00000000;      // l = 0.0
    mov.u32 %r23, %r15;           // k_pos

K_LOOP:
    setp.gt.u32 %p0, %r23, %r14;
    @%p0 bra K_DONE;

    mad.lo.u32 %r24, %r23, %r12, %r13; // base block index for (k_pos, kv_head)
    mul.wide.u32 %rd9, %r24, 34;       // byte offset in kc/vc
    cvt.u64.u32 %rd10, %r1;
    add.u64 %rd10, %rd10, 2;           // lane + 2

    mov.f32 %f5, 0f00000000;           // dot
    mov.u32 %r18, 0;
DOT_LOOP:
    setp.ge.u32 %p0, %r18, %r11;
    @%p0 bra DOT_DONE;
    mul.wide.u32 %rd11, %r18, 34;
    add.u64 %rd12, %rd1, %rd9;
    add.u64 %rd12, %rd12, %rd11;
    ld.global.b16 %h0, [%rd12];
    cvt.f32.f16 %f6, %h0;
    add.u64 %rd13, %rd12, %rd10;
    ld.global.s8 %rs0, [%rd13];
    cvt.rn.f32.s32 %f7, %rs0;
    mul.f32 %f7, %f7, %f6;

    shl.b32 %r19, %r18, 5;
    add.u32 %r19, %r19, %r1;
    shl.b32 %r20, %r19, 2;
    mov.u32 %r21, sm_q;
    add.u32 %r21, %r21, %r20;
    ld.shared.f32 %f8, [%r21];
    fma.rn.f32 %f5, %f8, %f7, %f5;
    add.u32 %r18, %r18, 1;
    bra DOT_LOOP;
DOT_DONE:

    mov.b32 %r25, %f5;
    shfl.sync.bfly.b32 %r26, %r25, 16, 31, -1;
    mov.b32 %f6, %r26;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r25, %f5;
    shfl.sync.bfly.b32 %r26, %r25, 8, 31, -1;
    mov.b32 %f6, %r26;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r25, %f5;
    shfl.sync.bfly.b32 %r26, %r25, 4, 31, -1;
    mov.b32 %f6, %r26;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r25, %f5;
    shfl.sync.bfly.b32 %r26, %r25, 2, 31, -1;
    mov.b32 %f6, %r26;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r25, %f5;
    shfl.sync.bfly.b32 %r26, %r25, 1, 31, -1;
    mov.b32 %f6, %r26;
    add.f32 %f5, %f5, %f6;

    setp.le.f32 %p1, %f1, 0f00000000;
    @%p1 bra NO_CAP;
    div.rn.f32 %f6, %f5, %f1;
    mul.f32 %f6, %f6, 0f40000000;
    mul.f32 %f6, %f6, {log2e};
    min.f32 %f6, %f6, 0f42800000; // 2^128 is infinite, and the division would give NaN.
    ex2.approx.f32 %f6, %f6;
    sub.f32 %f7, %f6, 0f3F800000;
    add.f32 %f8, %f6, 0f3F800000;
    div.rn.f32 %f6, %f7, %f8;
    mul.f32 %f5, %f6, %f1;
NO_CAP:

    max.f32 %f9, %f3, %f5;        // m_new
    sub.f32 %f10, %f3, %f9;
    mul.f32 %f10, %f10, {log2e};
    ex2.approx.f32 %f10, %f10;    // alpha
    sub.f32 %f11, %f5, %f9;
    mul.f32 %f11, %f11, {log2e};
    ex2.approx.f32 %f11, %f11;    // p
    fma.rn.f32 %f4, %f4, %f10, %f11;
    mov.f32 %f3, %f9;

    mov.u32 %r18, 0;
ACC_V:
    setp.ge.u32 %p0, %r18, %r11;
    @%p0 bra ACC_V_DONE;
    mul.wide.u32 %rd11, %r18, 34;
    add.u64 %rd12, %rd2, %rd9;
    add.u64 %rd12, %rd12, %rd11;
    ld.global.b16 %h0, [%rd12];
    cvt.f32.f16 %f6, %h0;
    add.u64 %rd13, %rd12, %rd10;
    ld.global.s8 %rs0, [%rd13];
    cvt.rn.f32.s32 %f7, %rs0;
    mul.f32 %f7, %f7, %f6;

    shl.b32 %r19, %r18, 5;
    add.u32 %r19, %r19, %r1;
    shl.b32 %r20, %r19, 2;
    mov.u32 %r22, sm_o;
    add.u32 %r22, %r22, %r20;
    ld.shared.f32 %f12, [%r22];
    mul.f32 %f12, %f12, %f10;
    fma.rn.f32 %f12, %f11, %f7, %f12;
    st.shared.f32 [%r22], %f12;
    add.u32 %r18, %r18, 1;
    bra ACC_V;
ACC_V_DONE:

    add.u32 %r23, %r23, 1;
    bra K_LOOP;
K_DONE:

    setp.le.f32 %p2, %f4, 0f00000000;
    rcp.rn.f32 %f13, %f4;
    @%p2 mov.f32 %f13, 0f00000000;

    mov.u32 %r18, 0;
ST_OUT:
    setp.ge.u32 %p0, %r18, %r11;
    @%p0 bra ST_OUT_DONE;
    shl.b32 %r19, %r18, 5;
    add.u32 %r19, %r19, %r1;
    shl.b32 %r20, %r19, 2;
    mov.u32 %r22, sm_o;
    add.u32 %r22, %r22, %r20;
    ld.shared.f32 %f12, [%r22];
    mul.f32 %f12, %f12, %f13;
    mul.wide.u32 %rd7, %r19, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.global.f32 [%rd8], %f12;
    add.u32 %r18, %r18, 1;
    bra ST_OUT;
ST_OUT_DONE:
    ret;
}}
"#
    )
}

/// PTX kernel for causal GQA online-softmax attention over fp32 KV cache.
pub fn ptx_causal_gqa() -> String {
    causal_gqa_ptx(false, false)
}

/// PTX kernel for causal GQA online-softmax attention over fp16 KV cache.
pub fn ptx_causal_gqa_f16() -> String {
    causal_gqa_ptx(true, false)
}

/// PTX kernel for Qwen4 block-indexed sparse causal GQA attention (supports `gated: true`).
/// Attends to causal positions where either `k_pos / block_size >= n_blocks` (trailing partial block)
/// or `block_mask[tok * n_blocks + (k_pos / block_size)] != 0`. Passing `block_mask = 0` disables masking.
pub fn causal_gqa_sparse_ptx(f16: bool) -> String {
    let entry = if f16 { "causal_gqa_sparse_f16" } else { "causal_gqa_sparse" };
    let kv_shift = if f16 { 1 } else { 2 };
    let kv_elem = if f16 { 2 } else { 4 };
    let h_decl = if f16 { "\n    .reg .b16 %h<2>;" } else { "" };
    let load_k = if f16 { "ld.global.u16 %h0, [%rd14];\n    cvt.f32.f16 %f7, %h0;" } else { "ld.global.f32 %f7, [%rd14];" };
    let load_v = if f16 { "ld.global.u16 %h1, [%rd15];\n    cvt.f32.f16 %f17, %h1;" } else { "ld.global.f32 %f17, [%rd15];" };
    let log2e = f32_hex(std::f32::consts::LOG2_E);
    let neg_2log2e = f32_hex(-2.0_f32 * std::f32::consts::LOG2_E);
    let neg_log2e = f32_hex(-std::f32::consts::LOG2_E);
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry {entry}(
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
    .param .u32 pgated,
    .param .u64 pmask,
    .param .u32 pblock,
    .param .u32 pn_blocks
)
{{
    .reg .pred %p<9>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<22>;
    .reg .f32 %f<20>;{h_decl}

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
    ld.param.u64 %rd19, [pmask];
    ld.param.u32 %r27, [pblock];
    ld.param.u32 %r28, [pn_blocks];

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

    // Sparse mask active iff pmask != 0 && pblock != 0 && pn_blocks != 0.
    setp.ne.u64 %p8, %rd19, 0;
    setp.ne.u32 %p5, %r27, 0;
    and.pred %p8, %p8, %p5;
    setp.ne.u32 %p5, %r28, 0;
    and.pred %p8, %p8, %p5;

    cvta.shared.u64 %rd16, smem;
    mov.u32 %r21, %r9;
INIT_LOOP:
    setp.ge.u32 %p5, %r21, %r3;
    @%p5 bra INIT_DONE;
    mul.wide.u32 %rd17, %r21, 4;
    add.u64 %rd17, %rd16, %rd17;
    st.f32 [%rd17], 0f00000000;
    add.u32 %r21, %r21, 32;
    bra INIT_LOOP;
INIT_DONE:
    setp.ne.f32 %p6, %f2, 0f00000000;
    mov.f32 %f3, 0fFF800000;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r23, %r19;
    mov.u32 %r31, 1;

POS_LOOP:
    setp.ge.u32 %p5, %r23, %r18;
    @%p5 bra POS_DONE;

    @!%p8 bra SPARSE_OK;
    div.u32 %r29, %r23, %r27;
    setp.lt.u32 %p5, %r29, %r28;
    @!%p5 bra SPARSE_OK;
    mad.lo.u32 %r30, %r10, %r28, %r29;
    cvt.u64.u32 %rd20, %r30;
    add.u64 %rd20, %rd19, %rd20;
    ld.global.u8 %r30, [%rd20];
    setp.eq.u32 %p5, %r30, 0;
    @%p5 bra POS_NEXT;
SPARSE_OK:

    mul.wide.u32 %rd8, %r23, %r15;
    mul.wide.u32 %rd9, %r14, %r3;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, {kv_shift};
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
    mul.wide.u32 %rd18, %r21, {kv_elem};
    add.u64 %rd14, %rd10, %rd18;
    {load_k}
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
    setp.ne.u32 %p7, %r31, 0;
    sub.f32 %f14, %f3, %f13;
    mul.f32 %f14, %f14, {log2e};
    ex2.approx.f32 %f14, %f14;
    selp.f32 %f14, 0f00000000, %f14, %p7;

    sub.f32 %f15, %f5, %f13;
    mul.f32 %f15, %f15, {log2e};
    ex2.approx.f32 %f15, %f15;

    fma.rn.f32 %f4, %f4, %f14, %f15;
    mov.f32 %f3, %f13;
    mov.u32 %r31, 0;

    mov.u32 %r21, %r9;
ACC_LOOP:
    setp.ge.u32 %p5, %r21, %r3;
    @%p5 bra POS_NEXT;
    mul.wide.u32 %rd12, %r21, 4;
    add.u64 %rd17, %rd16, %rd12;
    ld.f32 %f16, [%rd17];
    mul.wide.u32 %rd18, %r21, {kv_elem};
    add.u64 %rd15, %rd11, %rd18;
    {load_v}
    mul.f32 %f16, %f16, %f14;
    fma.rn.f32 %f16, %f17, %f15, %f16;
    st.f32 [%rd17], %f16;
    add.u32 %r21, %r21, 32;
    bra ACC_LOOP;
POS_NEXT:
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
    mul.wide.u32 %rd12, %r21, 4;
    add.u64 %rd17, %rd16, %rd12;
    ld.f32 %f16, [%rd17];
    mul.f32 %f16, %f16, %f18;
    @!%p2 bra NO_GATE;
    add.u64 %rd13, %rd6, %rd12;
    ld.global.f32 %f19, [%rd13];
    mul.f32 %f19, %f19, {neg_log2e};
    ex2.approx.f32 %f19, %f19;
    add.f32 %f19, %f19, 0f3F800000;
    div.rn.f32 %f19, 0f3F800000, %f19;
    mul.f32 %f16, %f16, %f19;
NO_GATE:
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

const FAST_WARPS: u32 = 8;
const PREFILL_WARPS: u32 = 8;
const PREFILL_BK: u32 = 32;
const LOG2E_HEX: &str = "0f3FB8AA3B";
const DECODE_WARPS: u32 = 4;
const DECODE_SPLIT_K_MAX: u32 = 32;

/// Chooses dynamic split-K factor (`8`, `16`, or `32`) to saturate SMs across `n_head_kv` and context length.
/// For captured `dpos` launches, `pos_or_ctx` is `n_ctx` (static at capture time).
pub(crate) fn decode_split_k(n_head_kv: u32, pos_or_ctx: u32, dpos: bool) -> u32 {
    if dpos {
        if n_head_kv <= 2 || pos_or_ctx >= 2048 {
            32
        } else if n_head_kv <= 4 || pos_or_ctx >= 512 {
            16
        } else {
            8
        }
    } else if (n_head_kv <= 2 && pos_or_ctx >= 128) || (n_head_kv <= 4 && pos_or_ctx >= 512) || pos_or_ctx >= 2048 {
        32
    } else if pos_or_ctx >= 512 || n_head_kv <= 2 {
        16
    } else {
        8
    }
}

fn use_gqa_pack_decode() -> bool {
    std::env::var_os("DRAGGY_CUDA_NO_GQA_PACK").is_none()
}

fn uses_gqa_pack_decode(p: &AttnParams) -> bool {
    p.n == 1
        && !p.gated
        && p.attn_softcap == 0.0
        && matches!(p.head_dim, 64 | 128 | 256)
        && p.n_head_kv > 0
        && p.n_head.is_multiple_of(p.n_head_kv)
        && (p.n_head / p.n_head_kv).is_multiple_of(4)
}

/// Emits an `sm_52`-safe GQA-packed + dynamic split-K `n=1` decode kernel (`4` warps/CTA,
/// `4` GQA heads sharing every vectorized `K`/`V` load, runtime `split_k` in `{8, 16, 32}`).
fn gqa_decode_split_ptx(f16: bool, dpos: bool, head_dim: u32) -> String {
    use std::fmt::Write as _;
    debug_assert!(matches!(head_dim, 64 | 128 | 256));
    let elems = (head_dim / 32) as usize; // 2, 4, or 8 contiguous elems per lane
    let rec_f32 = head_dim + 2;
    let rec_bytes = rec_f32 * 4;
    let kv_shift = if f16 { 1 } else { 2 };
    let d_shift = head_dim.trailing_zeros();
    let e_shift = (elems as u32).trailing_zeros();
    let entry = format!("gqa_decode_split_{}_{}_d{}", if f16 { "f16" } else { "f32" }, if dpos { "dpos" } else { "pos" }, head_dim);
    let pos_param = if dpos { ".param .u64 pdpos" } else { ".param .u32 ppos0" };
    let pos_load = if dpos { "ld.param.u64 %rd10, [pdpos];\n    ld.global.u32 %r4, [%rd10];" } else { "ld.param.u32 %r4, [ppos0];" };

    let q_base = 1usize;
    let o_base = q_base + 4 * elems;
    let m_base = o_base + 4 * elems;
    let l_base = m_base + 4;
    let k_base = l_base + 4;
    let v_base = k_base + elems;
    let t_scale = v_base + elems;
    let t_acc = t_scale + 1;
    let t_mnew = t_acc + 1;
    let t_diff = t_mnew + 1;
    let t_alpha = t_diff + 1;
    let t_p = t_alpha + 1;
    let f_count = t_p + 2;

    let mut s = String::with_capacity(14_336);
    let _ = writeln!(
        s,
        r#".version 7.0
.target sm_52
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry {entry}(
    .param .u64 pq,
    .param .u64 pk_cache,
    .param .u64 pv_cache,
    .param .u64 ppartial,
    .param .u32 pn_head,
    .param .u32 pn_head_kv,
    {pos_param},
    .param .f32 pscale,
    .param .u32 pwindow,
    .param .u32 psplit_k,
    .param .u32 psplit_shift
)
{{
    .reg .pred %p<6>;
    .reg .b16 %h<9>;
    .reg .b32 %r<44>;
    .reg .b64 %rd<22>;
    .reg .f32 %f<{f_count}>;

    cvta.shared.u64 %rd20, smem;

    ld.param.u64 %rd1, [pq];
    ld.param.u64 %rd2, [pk_cache];
    ld.param.u64 %rd3, [pv_cache];
    ld.param.u64 %rd4, [ppartial];
    ld.param.u32 %r1, [pn_head];
    ld.param.u32 %r2, [pn_head_kv];
    {pos_load}
    ld.param.f32 %f{t_scale}, [pscale];
    ld.param.u32 %r5, [pwindow];
    ld.param.u32 %r31, [psplit_k];
    ld.param.u32 %r32, [psplit_shift];

    mov.u32 %r6, %ctaid.x;        // kv_head
    mov.u32 %r7, %ctaid.y;        // split_id (0..split_k-1)
    mov.u32 %r8, %tid.x;          // 0..127
    shr.u32 %r9, %r8, 5;          // warp_id (0..3)
    and.b32 %r10, %r8, 31;        // lane (0..31)
    shl.b32 %r33, %r10, {e_shift}; // lane_elem = lane * elems

    div.u32 %r11, %r1, %r2;       // G = n_head / n_head_kv (multiple of 4)
    mul.lo.u32 %r12, %r6, %r11;   // h_base = kv_head * G
    shl.b32 %r13, %r2, {d_shift}; // kv_stride_elems = n_head_kv * head_dim

    // kv_len = pos + 1; k_start = (window > 0 && kv_len > window) ? kv_len - window : 0
    add.u32 %r14, %r4, 1;         // kv_len
    mov.u32 %r15, 0;              // k_start
    setp.eq.u32 %p1, %r5, 0;
    @%p1 bra KSTART_OK;
    setp.gt.u32 %p1, %r14, %r5;
    @%p1 sub.u32 %r15, %r14, %r5;
KSTART_OK:
    sub.u32 %r16, %r14, %r15;     // span
    add.u32 %r17, %r16, %r31;
    sub.u32 %r17, %r17, 1;
    shr.u32 %r17, %r17, %r32;     // chunk = ceil(span / split_k)
    mul.lo.u32 %r18, %r7, %r17;
    add.u32 %r18, %r15, %r18;     // s_lo
    add.u32 %r19, %r18, %r17;
    min.u32 %r19, %r19, %r14;     // s_hi

    // Precompute kv_head element offset for this lane's contiguous chunk.
    shl.b32 %r20, %r6, {d_shift};
    add.u32 %r20, %r20, %r33;     // kv_head * D + lane * elems

    mov.u32 %r21, 0;              // gb = 0, 4, ..., G - 4
GB_LOOP:
    setp.ge.u32 %p1, %r21, %r11;
    @%p1 bra ALL_DONE;
"#
    );

    // Initialize O=0, m=-FLT_MAX, l=0, load contiguous vectorized Q[4][elems].
    for hi in 0..4usize {
        let _ = writeln!(s, "    mov.f32 %f{}, 0fFF7FFFFF;\n    mov.f32 %f{}, 0f00000000;", m_base + hi, l_base + hi);
        for e in 0..elems {
            let _ = writeln!(s, "    mov.f32 %f{}, 0f00000000;", o_base + hi * elems + e);
        }
        let _ = writeln!(
            s,
            "    add.u32 %r22, %r12, %r21;\n\
    add.u32 %r22, %r22, {hi};\n\
    shl.b32 %r22, %r22, {d_shift};\n\
    add.u32 %r22, %r22, %r33;\n\
    cvt.u64.u32 %rd5, %r22;\n\
    shl.b64 %rd5, %rd5, 2;\n\
    add.u64 %rd5, %rd1, %rd5;"
        );
        let q0 = q_base + hi * elems;
        match elems {
            2 => {
                let _ = writeln!(s, "    ld.global.v2.f32 {{%f{q0}, %f{}}}, [%rd5];", q0 + 1);
            }
            4 => {
                let _ = writeln!(s, "    ld.global.v4.f32 {{%f{q0}, %f{}, %f{}, %f{}}}, [%rd5];", q0 + 1, q0 + 2, q0 + 3);
            }
            _ => {
                let _ = writeln!(
                    s,
                    "    ld.global.v4.f32 {{%f{q0}, %f{}, %f{}, %f{}}}, [%rd5];\n\
    ld.global.v4.f32 {{%f{}, %f{}, %f{}, %f{}}}, [%rd5+16];",
                    q0 + 1,
                    q0 + 2,
                    q0 + 3,
                    q0 + 4,
                    q0 + 5,
                    q0 + 6,
                    q0 + 7
                );
            }
        }
    }

    let _ = writeln!(
        s,
        "\n    add.u32 %r23, %r18, %r9;\n\
K_LOOP:\n\
    setp.ge.u32 %p1, %r23, %r19;\n\
    @%p1 bra K_DONE;\n\
    mad.lo.u32 %r24, %r23, %r13, %r20;\n\
    cvt.u64.u32 %rd6, %r24;\n\
    shl.b64 %rd6, %rd6, {kv_shift};\n\
    add.u64 %rd7, %rd2, %rd6;\n\
    add.u64 %rd8, %rd3, %rd6;"
    );

    // Load K and V ONCE for all 4 GQA heads with coalesced vectorized loads.
    if f16 {
        match elems {
            2 => {
                let _ = writeln!(
                    s,
                    "    ld.global.b32 %r34, [%rd7];\n\
    mov.b32 {{%h1, %h2}}, %r34;\n\
    cvt.f32.f16 %f{k_base}, %h1;\n\
    cvt.f32.f16 %f{}, %h2;\n\
    ld.global.b32 %r35, [%rd8];\n\
    mov.b32 {{%h3, %h4}}, %r35;\n\
    cvt.f32.f16 %f{v_base}, %h3;\n\
    cvt.f32.f16 %f{}, %h4;",
                    k_base + 1,
                    v_base + 1
                );
            }
            4 => {
                let _ = writeln!(
                    s,
                    "    ld.global.v2.b32 {{%r34, %r35}}, [%rd7];\n\
    mov.b32 {{%h1, %h2}}, %r34;\n\
    mov.b32 {{%h3, %h4}}, %r35;\n\
    cvt.f32.f16 %f{k_base}, %h1;\n\
    cvt.f32.f16 %f{}, %h2;\n\
    cvt.f32.f16 %f{}, %h3;\n\
    cvt.f32.f16 %f{}, %h4;\n\
    ld.global.v2.b32 {{%r36, %r37}}, [%rd8];\n\
    mov.b32 {{%h5, %h6}}, %r36;\n\
    mov.b32 {{%h7, %h8}}, %r37;\n\
    cvt.f32.f16 %f{v_base}, %h5;\n\
    cvt.f32.f16 %f{}, %h6;\n\
    cvt.f32.f16 %f{}, %h7;\n\
    cvt.f32.f16 %f{}, %h8;",
                    k_base + 1,
                    k_base + 2,
                    k_base + 3,
                    v_base + 1,
                    v_base + 2,
                    v_base + 3
                );
            }
            _ => {
                let _ = writeln!(
                    s,
                    "    ld.global.v4.b32 {{%r34, %r35, %r36, %r37}}, [%rd7];\n\
    ld.global.v4.b32 {{%r38, %r39, %r40, %r41}}, [%rd8];"
                );
                for w in 0..4usize {
                    let kr = 34 + w;
                    let vr = 38 + w;
                    let _ = writeln!(
                        s,
                        "    mov.b32 {{%h1, %h2}}, %r{kr};\n\
    cvt.f32.f16 %f{}, %h1;\n\
    cvt.f32.f16 %f{}, %h2;\n\
    mov.b32 {{%h3, %h4}}, %r{vr};\n\
    cvt.f32.f16 %f{}, %h3;\n\
    cvt.f32.f16 %f{}, %h4;",
                        k_base + w * 2,
                        k_base + w * 2 + 1,
                        v_base + w * 2,
                        v_base + w * 2 + 1
                    );
                }
            }
        }
    } else {
        match elems {
            2 => {
                let _ = writeln!(
                    s,
                    "    ld.global.v2.f32 {{%f{k_base}, %f{}}}, [%rd7];\n\
    ld.global.v2.f32 {{%f{v_base}, %f{}}}, [%rd8];",
                    k_base + 1,
                    v_base + 1
                );
            }
            4 => {
                let _ = writeln!(
                    s,
                    "    ld.global.v4.f32 {{%f{k_base}, %f{}, %f{}, %f{}}}, [%rd7];\n\
    ld.global.v4.f32 {{%f{v_base}, %f{}, %f{}, %f{}}}, [%rd8];",
                    k_base + 1,
                    k_base + 2,
                    k_base + 3,
                    v_base + 1,
                    v_base + 2,
                    v_base + 3
                );
            }
            _ => {
                let _ = writeln!(
                    s,
                    "    ld.global.v4.f32 {{%f{k_base}, %f{}, %f{}, %f{}}}, [%rd7];\n\
    ld.global.v4.f32 {{%f{}, %f{}, %f{}, %f{}}}, [%rd7+16];\n\
    ld.global.v4.f32 {{%f{v_base}, %f{}, %f{}, %f{}}}, [%rd8];\n\
    ld.global.v4.f32 {{%f{}, %f{}, %f{}, %f{}}}, [%rd8+16];",
                    k_base + 1,
                    k_base + 2,
                    k_base + 3,
                    k_base + 4,
                    k_base + 5,
                    k_base + 6,
                    k_base + 7,
                    v_base + 1,
                    v_base + 2,
                    v_base + 3,
                    v_base + 4,
                    v_base + 5,
                    v_base + 6,
                    v_base + 7
                );
            }
        }
    }

    // Update all 4 GQA heads in registers.
    for hi in 0..4usize {
        let q0 = q_base + hi * elems;
        let o0 = o_base + hi * elems;
        let mf = m_base + hi;
        let lf = l_base + hi;
        let _ = writeln!(s, "    mul.f32 %f{t_acc}, %f{q0}, %f{k_base};");
        for e in 1..elems {
            let _ = writeln!(s, "    fma.rn.f32 %f{t_acc}, %f{}, %f{}, %f{t_acc};", q0 + e, k_base + e);
        }
        for mask in [16u32, 8, 4, 2, 1] {
            let _ = writeln!(
                s,
                "    mov.b32 %r25, %f{t_acc};\n\
    shfl.sync.bfly.b32 %r26, %r25, {mask}, 31, -1;\n\
    mov.b32 %f{t_diff}, %r26;\n\
    add.f32 %f{t_acc}, %f{t_acc}, %f{t_diff};"
            );
        }
        let _ = writeln!(
            s,
            "    mul.f32 %f{t_acc}, %f{t_acc}, %f{t_scale};\n\
    max.f32 %f{t_mnew}, %f{mf}, %f{t_acc};\n\
    sub.f32 %f{t_diff}, %f{mf}, %f{t_mnew};\n\
    mul.f32 %f{t_diff}, %f{t_diff}, {LOG2E_HEX};\n\
    ex2.approx.f32 %f{t_alpha}, %f{t_diff};\n\
    sub.f32 %f{t_diff}, %f{t_acc}, %f{t_mnew};\n\
    mul.f32 %f{t_diff}, %f{t_diff}, {LOG2E_HEX};\n\
    ex2.approx.f32 %f{t_p}, %f{t_diff};\n\
    fma.rn.f32 %f{lf}, %f{lf}, %f{t_alpha}, %f{t_p};"
        );
        for e in 0..elems {
            let _ = writeln!(
                s,
                "    mul.f32 %f{t_diff}, %f{}, %f{t_alpha};\n\
    fma.rn.f32 %f{}, %f{t_p}, %f{}, %f{t_diff};",
                o0 + e,
                o0 + e,
                v_base + e
            );
        }
        let _ = writeln!(s, "    mov.f32 %f{mf}, %f{t_mnew};");
    }

    s.push_str(
        r#"    add.u32 %r23, %r23, 4;
    bra K_LOOP;
K_DONE:
"#,
    );

    // Store each warp's partial (m, l, O[lane * elems + e]) into smem[(hi * 4 + warp_id) * rec_f32].
    for hi in 0..4usize {
        let base_slot = (hi * 4) as u32;
        let o0 = o_base + hi * elems;
        let mf = m_base + hi;
        let lf = l_base + hi;
        let _ = writeln!(
            s,
            "    add.u32 %r27, %r9, {base_slot};\n\
    mul.lo.u32 %r27, %r27, {rec_bytes};\n\
    cvt.u64.u32 %rd11, %r27;\n\
    add.u64 %rd11, %rd20, %rd11;\n\
    setp.eq.u32 %p2, %r10, 0;\n\
    @%p2 st.f32 [%rd11], %f{mf};\n\
    @%p2 st.f32 [%rd11+4], %f{lf};\n\
    shl.b32 %r28, %r33, 2;\n\
    add.u32 %r28, %r28, 8;\n\
    cvt.u64.u32 %rd12, %r28;\n\
    add.u64 %rd11, %rd11, %rd12;"
        );
        for e in 0..elems {
            let off = e * 4;
            let _ = writeln!(s, "    st.f32 [%rd11+{off}], %f{};", o0 + e);
        }
    }

    s.push_str(
        r#"    bar.sync 0;

    setp.eq.u32 %p2, %r9, 0;
    @!%p2 bra REDUCE_DONE;
"#,
    );

    // Warp 0 combines the 4 warps' partials for each of the 4 heads and writes to global partial[].
    for hi in 0..4usize {
        let slot0 = (hi * 4) as u32 * rec_bytes;
        let _ = writeln!(
            s,
            "    ld.f32 %f{t_mnew}, [%rd20+{slot0}];\n\
    ld.f32 %f{t_acc}, [%rd20+{}];\n\
    max.f32 %f{t_mnew}, %f{t_mnew}, %f{t_acc};\n\
    ld.f32 %f{t_acc}, [%rd20+{}];\n\
    max.f32 %f{t_mnew}, %f{t_mnew}, %f{t_acc};\n\
    ld.f32 %f{t_acc}, [%rd20+{}];\n\
    max.f32 %f{t_mnew}, %f{t_mnew}, %f{t_acc};\n\
    // Combine l and O across w = 0..3\n\
    mov.f32 %f{t_p}, 0f00000000;",
            slot0 + rec_bytes,
            slot0 + 2 * rec_bytes,
            slot0 + 3 * rec_bytes
        );
        for e in 0..elems {
            let _ = writeln!(s, "    mov.f32 %f{}, 0f00000000;", o_base + e);
        }
        let _ = writeln!(s, "    shl.b32 %r29, %r33, 2;\n    add.u32 %r29, %r29, 8;\n    cvt.u64.u32 %rd13, %r29;");
        for w in 0..4u32 {
            let w_off = slot0 + w * rec_bytes;
            let _ = writeln!(
                s,
                "    ld.f32 %f{t_acc}, [%rd20+{w_off}];\n\
    setp.gt.f32 %p3, %f{t_acc}, 0fF149F2CA;\n\
    sub.f32 %f{t_diff}, %f{t_acc}, %f{t_mnew};\n\
    mul.f32 %f{t_diff}, %f{t_diff}, {LOG2E_HEX};\n\
    ex2.approx.f32 %f{t_alpha}, %f{t_diff};\n\
    selp.f32 %f{t_alpha}, %f{t_alpha}, 0f00000000, %p3;\n\
    ld.f32 %f{t_acc}, [%rd20+{}];\n\
    fma.rn.f32 %f{t_p}, %f{t_acc}, %f{t_alpha}, %f{t_p};\n\
    add.u64 %rd14, %rd20, %rd13;",
                w_off + 4
            );
            for e in 0..elems {
                let off = w_off + (e as u32) * 4;
                let _ = writeln!(
                    s,
                    "    ld.f32 %f{t_acc}, [%rd14+{off}];\n    fma.rn.f32 %f{}, %f{t_acc}, %f{t_alpha}, %f{};",
                    o_base + e,
                    o_base + e
                );
            }
        }
        let _ = writeln!(
            s,
            "    add.u32 %r30, %r12, %r21;\n\
    add.u32 %r30, %r30, {hi};\n\
    mad.lo.u32 %r30, %r30, %r31, %r7;\n\
    mul.wide.u32 %rd15, %r30, {rec_bytes};\n\
    add.u64 %rd15, %rd4, %rd15;\n\
    setp.eq.u32 %p3, %r10, 0;\n\
    @%p3 st.global.f32 [%rd15], %f{t_mnew};\n\
    @%p3 st.global.f32 [%rd15+4], %f{t_p};\n\
    add.u64 %rd15, %rd15, %rd13;"
        );
        for e in 0..elems {
            let off = e * 4;
            let _ = writeln!(s, "    st.global.f32 [%rd15+{off}], %f{};", o_base + e);
        }
    }

    s.push_str(
        r#"REDUCE_DONE:
    bar.sync 0;
    add.u32 %r21, %r21, 4;
    bra GB_LOOP;
ALL_DONE:
    ret;
}
"#,
    );
    s
}

/// Reduces runtime `split_k` partial `(m, l, O)` records per head into `out[n_head * head_dim]`.
fn gqa_decode_reduce_ptx(head_dim: u32) -> String {
    use std::fmt::Write as _;
    debug_assert!(matches!(head_dim, 64 | 128 | 256));
    let elems = (head_dim / 32) as usize;
    let rec_bytes = (head_dim + 2) * 4;
    let d_shift = head_dim.trailing_zeros();
    let e_shift = (elems as u32).trailing_zeros();
    let entry = format!("gqa_decode_reduce_d{head_dim}");
    let o_base = 1usize;
    let f_mmax = o_base + elems;
    let f_l = f_mmax + 1;
    let f_acc = f_l + 1;
    let f_diff = f_acc + 1;
    let f_alpha = f_diff + 1;
    let f_count = f_alpha + 2;

    let mut s = String::with_capacity(4096);
    let _ = writeln!(
        s,
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry {entry}(
    .param .u64 ppartial,
    .param .u64 pout,
    .param .u32 psplit_k
)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<{f_count}>;

    ld.param.u64 %rd1, [ppartial];
    ld.param.u64 %rd2, [pout];
    ld.param.u32 %r6, [psplit_k];
    mov.u32 %r1, %ctaid.x;        // head
    mov.u32 %r2, %tid.x;          // lane (0..31)
    shl.b32 %r7, %r2, {e_shift};  // lane_elem = lane * elems

    mul.lo.u32 %r3, %r1, %r6;     // head * split_k
    mul.wide.u32 %rd3, %r3, {rec_bytes};
    add.u64 %rd3, %rd1, %rd3;     // partial base for head

    shl.b32 %r4, %r7, 2;
    add.u32 %r4, %r4, 8;
    cvt.u64.u32 %rd4, %r4;
    add.u64 %rd4, %rd3, %rd4;     // partial O base for lane

    mov.f32 %f{f_mmax}, 0fFF7FFFFF;
    mov.f32 %f{f_l}, 0f00000000;"#
    );
    for e in 0..elems {
        let _ = writeln!(s, "    mov.f32 %f{}, 0f00000000;", o_base + e);
    }
    let _ = writeln!(
        s,
        "    mov.u32 %r8, 0;\n\
    mov.u64 %rd6, %rd3;\n\
MAX_SP:\n\
    setp.ge.u32 %p1, %r8, %r6;\n\
    @%p1 bra MAX_SP_DONE;\n\
    ld.global.f32 %f{f_acc}, [%rd6];\n\
    max.f32 %f{f_mmax}, %f{f_mmax}, %f{f_acc};\n\
    add.u64 %rd6, %rd6, {rec_bytes};\n\
    add.u32 %r8, %r8, 1;\n\
    bra MAX_SP;\n\
MAX_SP_DONE:\n\
    mov.u32 %r8, 0;\n\
    mov.u64 %rd6, %rd3;\n\
    mov.u64 %rd7, %rd4;\n\
COMB_SP:\n\
    setp.ge.u32 %p1, %r8, %r6;\n\
    @%p1 bra COMB_SP_DONE;\n\
    ld.global.f32 %f{f_acc}, [%rd6];\n\
    setp.gt.f32 %p2, %f{f_acc}, 0fF149F2CA;\n\
    sub.f32 %f{f_diff}, %f{f_acc}, %f{f_mmax};\n\
    mul.f32 %f{f_diff}, %f{f_diff}, {LOG2E_HEX};\n\
    ex2.approx.f32 %f{f_alpha}, %f{f_diff};\n\
    selp.f32 %f{f_alpha}, %f{f_alpha}, 0f00000000, %p2;\n\
    ld.global.f32 %f{f_acc}, [%rd6+4];\n\
    fma.rn.f32 %f{f_l}, %f{f_acc}, %f{f_alpha}, %f{f_l};"
    );
    for e in 0..elems {
        let o_off = (e as u32) * 4;
        let _ = writeln!(
            s,
            "    ld.global.f32 %f{f_acc}, [%rd7+{o_off}];\n    fma.rn.f32 %f{}, %f{f_acc}, %f{f_alpha}, %f{};",
            o_base + e,
            o_base + e
        );
    }
    let _ = writeln!(
        s,
        "    add.u64 %rd6, %rd6, {rec_bytes};\n\
    add.u64 %rd7, %rd7, {rec_bytes};\n\
    add.u32 %r8, %r8, 1;\n\
    bra COMB_SP;\n\
COMB_SP_DONE:\n\
    setp.gt.f32 %p2, %f{f_l}, 0f00000000;\n\
    selp.f32 %f{f_alpha}, %f{f_l}, 0f3F800000, %p2;\n\
    rcp.rn.f32 %f{f_alpha}, %f{f_alpha};\n\
    @!%p2 mov.f32 %f{f_alpha}, 0f00000000;\n\
    shl.b32 %r5, %r1, {d_shift};\n\
    add.u32 %r5, %r5, %r7;\n\
    cvt.u64.u32 %rd5, %r5;\n\
    shl.b64 %rd5, %rd5, 2;\n\
    add.u64 %rd5, %rd2, %rd5;"
    );
    for e in 0..elems {
        let off = e * 4;
        let _ = writeln!(s, "    mul.f32 %f{f_diff}, %f{}, %f{f_alpha};\n    st.global.f32 [%rd5+{off}], %f{f_diff};", o_base + e);
    }
    s.push_str("    ret;\n}\n");
    s
}

fn use_gqa_prefill() -> bool {
    std::env::var_os("DRAGGY_CUDA_NO_GQA_PREFILL").is_none()
}

fn uses_prefill_gqa(p: &AttnParams) -> bool {
    p.n >= 16 && !p.gated && p.attn_softcap == 0.0 && matches!(p.head_dim, 64 | 128 | 256) && (p.n_head / p.n_head_kv).is_multiple_of(4)
}

fn prefill_bk(head_dim: u32) -> u32 {
    if head_dim == 256 {
        16
    } else {
        PREFILL_BK
    }
}

/// Emits an `sm_52`-safe GQA-grouped FlashAttention prefill kernel (`8` query tokens x `4` GQA
/// heads per CTA = `32x` KV global reuse, `BK = 32` (`16` for `d=256`) shared-memory K/V tile).
/// Requires `head_dim == 64 || head_dim == 128 || head_dim == 256`, `G % 4 == 0`, `!gated`, and `softcap == 0.0`.
fn causal_gqa_prefill_ptx(f16: bool, head_dim: u32) -> String {
    use std::fmt::Write as _;
    debug_assert!(matches!(head_dim, 64 | 128 | 256));
    let bk = prefill_bk(head_dim);
    let elems = (head_dim / 32) as usize; // 2 (d=64), 4 (d=128), 8 (d=256)
    let kv_shift = if f16 { 1 } else { 2 };
    let v_smem_off = bk * head_dim * 4;
    let entry = format!("causal_gqa_prefill_{}_d{}", if f16 { "f16" } else { "f32" }, head_dim);
    let d_shift = head_dim.trailing_zeros();
    let (stage_iters, row_step, tid_row_shift, tid_col_mask) = match head_dim {
        64 => (2usize, 16u32, 4u32, 15u32),
        128 => (4usize, 8u32, 5u32, 31u32),
        _ => (4usize, 4u32, 6u32, 63u32),
    };

    // Register plan:
    // q[4][elems]: %f1 .. %(4*elems)
    // o[4][elems]: %(4*elems+1) .. %(8*elems)
    // m[4]:        %(8*elems+1) .. %(8*elems+4)
    // l[4]:        %(8*elems+5) .. %(8*elems+8)
    // temps:       k[elems], v[elems], scale, acc, m_new, diff, alpha, p
    let q_base = 1usize;
    let o_base = q_base + 4 * elems;
    let m_base = o_base + 4 * elems;
    let l_base = m_base + 4;
    let k_base = l_base + 4;
    let v_base = k_base + elems;
    let t_scale = v_base + elems;
    let t_acc = t_scale + 1;
    let t_mnew = t_acc + 1;
    let t_diff = t_mnew + 1;
    let t_alpha = t_diff + 1;
    let t_p = t_alpha + 1;
    let f_count = t_p + 2;

    let mut s = String::with_capacity(12_288);
    let _ = writeln!(
        s,
        r#".version 7.0
.target sm_52
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry {entry}(
    .param .u64 pq,
    .param .u64 pk_cache,
    .param .u64 pv_cache,
    .param .u64 pout,
    .param .u32 pn_head,
    .param .u32 pn_head_kv,
    .param .u32 phead_dim,
    .param .u32 ppos0,
    .param .u32 pn_ctx,
    .param .f32 pscale,
    .param .u32 pwindow,
    .param .u32 pn
)
{{
    .reg .pred %p<8>;
    .reg .b16 %h<5>;
    .reg .b32 %r<42>;
    .reg .b64 %rd<22>;
    .reg .f32 %f<{f_count}>;

    cvta.shared.u64 %rd20, smem;

    ld.param.u64 %rd1, [pq];
    ld.param.u64 %rd2, [pk_cache];
    ld.param.u64 %rd3, [pv_cache];
    ld.param.u64 %rd4, [pout];
    ld.param.u32 %r1, [pn_head];
    ld.param.u32 %r2, [pn_head_kv];
    ld.param.u32 %r3, [phead_dim];
    ld.param.u32 %r4, [ppos0];
    ld.param.u32 %r5, [pn_ctx];
    ld.param.f32 %f{t_scale}, [pscale];
    ld.param.u32 %r6, [pwindow];
    ld.param.u32 %r7, [pn];

    mov.u32 %r8, %ctaid.x;        // q_tile
    mov.u32 %r9, %ctaid.y;        // kv_head
    mov.u32 %r10, %tid.x;         // 0..255
    shr.u32 %r11, %r10, 5;        // warp_id (0..7)
    and.b32 %r12, %r10, 31;       // lane (0..31)

    div.u32 %r13, %r1, %r2;       // G = n_head / n_head_kv (multiple of 4)
    shl.b32 %r14, %r8, 3;         // q_tok0 = q_tile * 8
    add.u32 %r15, %r14, %r11;     // q_tok = q_tok0 + warp_id
    setp.lt.u32 %p1, %r15, %r7;   // active warp

    // q_max = pos0 + min(q_tok0 + 7, n - 1)
    add.u32 %r16, %r14, 7;
    sub.u32 %r17, %r7, 1;
    min.u32 %r16, %r16, %r17;
    add.u32 %r16, %r4, %r16;      // q_max (inclusive)
    add.u32 %r18, %r4, %r15;      // q_pos for this warp

    // k_start = (window > 0 && pos0 + q_tok0 + 1 > window) ? pos0 + q_tok0 + 1 - window : 0
    mov.u32 %r19, 0;
    setp.eq.u32 %p2, %r6, 0;
    @%p2 bra KSTART_DONE;
    add.u32 %r20, %r4, %r14;
    add.u32 %r20, %r20, 1;
    setp.gt.u32 %p2, %r20, %r6;
    @%p2 sub.u32 %r19, %r20, %r6;
KSTART_DONE:

    // kv row stride in elements: n_head_kv * head_dim
    shl.b32 %r21, %r2, {d_shift};
    // staging mapping: row_base = tid >> tid_row_shift, col_base = (tid & tid_col_mask) * 4
    shr.u32 %r22, %r10, {tid_row_shift};
    and.b32 %r23, %r10, {tid_col_mask};
    shl.b32 %r23, %r23, 2;        // col_base (0, 4, ..., head_dim - 4)
    // smem staging base: smem_K[row_base * head_dim + col_base]
    shl.b32 %r24, %r22, {d_shift};
    add.u32 %r24, %r24, %r23;
    shl.b32 %r24, %r24, 2;
    cvt.u64.u32 %rd5, %r24;
    add.u64 %rd5, %rd20, %rd5;    // smem_k_stage

    // smem warp load base: smem_K[lane] (stepped by head_dim * 4 per k_local)
    shl.b32 %r24, %r12, 2;
    cvt.u64.u32 %rd6, %r24;
    add.u64 %rd6, %rd20, %rd6;    // smem_k_rd0

    // Q/O base for (q_tok, kv_head * G) + lane:
    mul.lo.u32 %r25, %r9, %r13;   // h_base = kv_head * G
    mad.lo.u32 %r26, %r15, %r1, %r25;
    shl.b32 %r26, %r26, {d_shift};
    add.u32 %r26, %r26, %r12;     // q_elem_base for gb=0, g=0, e=0

    // Outer loop over G in chunks of 4 heads: gb = 0, 4, ..., G - 4
    mov.u32 %r27, 0;
GB_LOOP:
    setp.ge.u32 %p2, %r27, %r13;
    @%p2 bra ALL_DONE;

    // Initialize O=0, m=-FLT_MAX, l=0, and load Q[4][elems] for active warps.
"#
    );

    for hi in 0..4usize {
        let _ = writeln!(s, "    mov.f32 %f{}, 0fFF7FFFFF;\n    mov.f32 %f{}, 0f00000000;", m_base + hi, l_base + hi);
        for e in 0..elems {
            let _ = writeln!(s, "    mov.f32 %f{}, 0f00000000;", o_base + hi * elems + e);
            let _ = writeln!(s, "    mov.f32 %f{}, 0f00000000;", q_base + hi * elems + e);
        }
    }
    s.push_str("    @!%p1 bra Q_LOADED;\n");
    for hi in 0..4usize {
        let _ = writeln!(
            s,
            "    add.u32 %r28, %r27, {hi};\n\
    shl.b32 %r28, %r28, {d_shift};\n\
    add.u32 %r28, %r26, %r28;\n\
    cvt.u64.u32 %rd7, %r28;\n\
    shl.b64 %rd7, %rd7, 2;\n\
    add.u64 %rd7, %rd1, %rd7;"
        );
        for e in 0..elems {
            let off = e * 32 * 4;
            let _ = writeln!(s, "    ld.global.f32 %f{}, [%rd7+{off}];", q_base + hi * elems + e);
        }
    }
    let _ = writeln!(
        s,
        r#"Q_LOADED:

    mov.u32 %r29, %r19;           // k0 = k_start
K_TILE_LOOP:
    setp.gt.u32 %p2, %r29, %r16;
    @%p2 bra K_TILE_DONE;

    // Tile length = min({bk}, q_max + 1 - k0)
    sub.u32 %r30, %r16, %r29;
    add.u32 %r30, %r30, 1;
    min.u32 %r30, %r30, {bk};

    // Cooperative global -> smem load for K and V (all 256 threads participate).
"#
    );

    for it in 0..stage_iters {
        let row_add = (it as u32) * row_step;
        let smem_k_off = row_add * head_dim * 4;
        let smem_v_off = v_smem_off + smem_k_off;
        let _ = writeln!(
            s,
            "    add.u32 %r31, %r22, {row_add};\n\
    add.u32 %r32, %r29, %r31;\n\
    setp.gt.u32 %p3, %r32, %r16;\n\
    @%p3 bra ST_SKIP_{it};\n\
    mad.lo.u32 %r33, %r32, %r21, %r23;\n\
    shl.b32 %r34, %r9, {d_shift};\n\
    add.u32 %r33, %r33, %r34;\n\
    cvt.u64.u32 %rd8, %r33;\n\
    shl.b64 %rd8, %rd8, {kv_shift};\n\
    add.u64 %rd9, %rd2, %rd8;\n\
    add.u64 %rd10, %rd3, %rd8;"
        );
        if f16 {
            let _ = writeln!(
                s,
                "    ld.global.v4.u16 {{%h1, %h2, %h3, %h4}}, [%rd9];\n\
    cvt.f32.f16 %f{t_acc}, %h1;\n\
    cvt.f32.f16 %f{t_mnew}, %h2;\n\
    cvt.f32.f16 %f{t_diff}, %h3;\n\
    cvt.f32.f16 %f{t_alpha}, %h4;\n\
    st.v4.f32 [%rd5+{smem_k_off}], {{%f{t_acc}, %f{t_mnew}, %f{t_diff}, %f{t_alpha}}};\n\
    ld.global.v4.u16 {{%h1, %h2, %h3, %h4}}, [%rd10];\n\
    cvt.f32.f16 %f{t_acc}, %h1;\n\
    cvt.f32.f16 %f{t_mnew}, %h2;\n\
    cvt.f32.f16 %f{t_diff}, %h3;\n\
    cvt.f32.f16 %f{t_alpha}, %h4;\n\
    st.v4.f32 [%rd5+{smem_v_off}], {{%f{t_acc}, %f{t_mnew}, %f{t_diff}, %f{t_alpha}}};"
            );
        } else {
            let _ = writeln!(
                s,
                "    ld.global.v4.f32 {{%f{t_acc}, %f{t_mnew}, %f{t_diff}, %f{t_alpha}}}, [%rd9];\n\
    st.v4.f32 [%rd5+{smem_k_off}], {{%f{t_acc}, %f{t_mnew}, %f{t_diff}, %f{t_alpha}}};\n\
    ld.global.v4.f32 {{%f{t_acc}, %f{t_mnew}, %f{t_diff}, %f{t_alpha}}}, [%rd10];\n\
    st.v4.f32 [%rd5+{smem_v_off}], {{%f{t_acc}, %f{t_mnew}, %f{t_diff}, %f{t_alpha}}};"
            );
        }
        let _ = writeln!(s, "ST_SKIP_{it}:");
    }

    s.push_str(
        r#"
    bar.sync 0;

    @!%p1 bra WARP_TILE_DONE;

    mov.u32 %r35, 0;              // k_local = 0..tile_len
    mov.u64 %rd11, %rd6;          // smem_k_ptr
K_INNER_LOOP:
    setp.ge.u32 %p3, %r35, %r30;
    @%p3 bra WARP_TILE_DONE;

    // Causal & sliding-window check (warp-uniform).
    add.u32 %r36, %r29, %r35;     // k_pos = k0 + k_local
    setp.gt.u32 %p3, %r36, %r18;  // k_pos > q_pos
    @%p3 bra WARP_TILE_DONE;
    setp.eq.u32 %p3, %r6, 0;
    @%p3 bra K_VALID;
    add.u32 %r37, %r36, %r6;
    setp.le.u32 %p3, %r37, %r18;
    @%p3 bra K_INNER_NEXT;
K_VALID:
"#,
    );

    // Load K[k_local, lane + e*32] and V[k_local, lane + e*32] ONCE for all 4 GQA heads.
    for e in 0..elems {
        let off = e * 32 * 4;
        let _ =
            writeln!(s, "    ld.f32 %f{}, [%rd11+{off}];\n    ld.f32 %f{}, [%rd11+{}];", k_base + e, v_base + e, v_smem_off as usize + off);
    }

    // Update all 4 GQA heads in registers.
    for hi in 0..4usize {
        let q0 = q_base + hi * elems;
        let o0 = o_base + hi * elems;
        let mf = m_base + hi;
        let lf = l_base + hi;
        let _ = writeln!(s, "    mul.f32 %f{t_acc}, %f{q0}, %f{k_base};");
        for e in 1..elems {
            let _ = writeln!(s, "    fma.rn.f32 %f{t_acc}, %f{}, %f{}, %f{t_acc};", q0 + e, k_base + e);
        }
        // Warp butterfly reduction (all shfl.sync wrapped in mov.b32).
        for mask in [16u32, 8, 4, 2, 1] {
            let _ = writeln!(
                s,
                "    mov.b32 %r38, %f{t_acc};\n\
    shfl.sync.bfly.b32 %r39, %r38, {mask}, 31, -1;\n\
    mov.b32 %f{t_diff}, %r39;\n\
    add.f32 %f{t_acc}, %f{t_acc}, %f{t_diff};"
            );
        }
        let _ = writeln!(
            s,
            "    mul.f32 %f{t_acc}, %f{t_acc}, %f{t_scale};\n\
    max.f32 %f{t_mnew}, %f{mf}, %f{t_acc};\n\
    sub.f32 %f{t_diff}, %f{mf}, %f{t_mnew};\n\
    mul.f32 %f{t_diff}, %f{t_diff}, {LOG2E_HEX};\n\
    ex2.approx.f32 %f{t_alpha}, %f{t_diff};\n\
    sub.f32 %f{t_diff}, %f{t_acc}, %f{t_mnew};\n\
    mul.f32 %f{t_diff}, %f{t_diff}, {LOG2E_HEX};\n\
    ex2.approx.f32 %f{t_p}, %f{t_diff};\n\
    fma.rn.f32 %f{lf}, %f{lf}, %f{t_alpha}, %f{t_p};"
        );
        for e in 0..elems {
            let _ = writeln!(
                s,
                "    mul.f32 %f{t_diff}, %f{}, %f{t_alpha};\n\
    fma.rn.f32 %f{}, %f{t_p}, %f{}, %f{t_diff};",
                o0 + e,
                o0 + e,
                v_base + e
            );
        }
        let _ = writeln!(s, "    mov.f32 %f{mf}, %f{t_mnew};");
    }

    let step_bytes = head_dim * 4;
    let _ = writeln!(
        s,
        "K_INNER_NEXT:\n\
    add.u64 %rd11, %rd11, {step_bytes};\n\
    add.u32 %r35, %r35, 1;\n\
    bra K_INNER_LOOP;\n\
WARP_TILE_DONE:\n\
    bar.sync 0;\n\
    add.u32 %r29, %r29, {bk};\n\
    bra K_TILE_LOOP;\n\
K_TILE_DONE:\n\
    @!%p1 bra GB_NEXT;"
    );

    // Store normalized O[4][elems].
    for hi in 0..4usize {
        let o0 = o_base + hi * elems;
        let lf = l_base + hi;
        let _ = writeln!(
            s,
            "    setp.gt.f32 %p4, %f{lf}, 0f00000000;\n\
    selp.f32 %f{t_alpha}, %f{lf}, 0f3F800000, %p4;\n\
    rcp.rn.f32 %f{t_alpha}, %f{t_alpha};\n\
    @!%p4 mov.f32 %f{t_alpha}, 0f00000000;\n\
    add.u32 %r28, %r27, {hi};\n\
    shl.b32 %r28, %r28, {d_shift};\n\
    add.u32 %r28, %r26, %r28;\n\
    cvt.u64.u32 %rd7, %r28;\n\
    shl.b64 %rd7, %rd7, 2;\n\
    add.u64 %rd7, %rd4, %rd7;"
        );
        for e in 0..elems {
            let off = e * 32 * 4;
            let _ = writeln!(s, "    mul.f32 %f{t_diff}, %f{}, %f{t_alpha};\n    st.global.f32 [%rd7+{off}], %f{t_diff};", o0 + e);
        }
    }

    s.push_str(
        r#"GB_NEXT:
    add.u32 %r27, %r27, 4;
    bra GB_LOOP;
ALL_DONE:
    ret;
}
"#,
    );
    s
}

/// Returns true when `head_dim` can use the register-resident 8-warp split-K `v4.f32` attention kernel.
pub fn uses_fast_gqa(head_dim: u32) -> bool {
    head_dim > 0 && head_dim <= 128 && head_dim % 4 == 0
}

fn causal_gqa_fast_ptx(f16: bool, dpos: bool) -> String {
    let entry = match (f16, dpos) {
        (false, false) => "causal_gqa_fast",
        (true, false) => "causal_gqa_fast_f16",
        (false, true) => "causal_gqa_fast_dpos",
        (true, true) => "causal_gqa_fast_f16_dpos",
    };
    let pos_param = if dpos { ".param .u64 pdpos" } else { ".param .u32 ppos0" };
    let pos_load = if dpos { "ld.param.u64 %rd15, [pdpos];\n    ld.global.u32 %r4, [%rd15];" } else { "ld.param.u32 %r4, [ppos0];" };
    let kv_shift = if f16 { 1 } else { 2 };
    let kv_elem = if f16 { 2 } else { 4 };
    let h_decl = if f16 { "\n    .reg .b16 %h<4>;" } else { "" };
    let r_count = if f16 { 38 } else { 32 };
    let rd_count = if f16 { 20 } else { 19 };
    let p_count = if f16 { 11 } else { 10 };
    let load_kv = "@%p5 ld.global.v4.f32 {%f18, %f19, %f20, %f21}, [%rd10];";
    let load_v = "@%p5 ld.global.v4.f32 {%f18, %f19, %f20, %f21}, [%rd11];";
    let pos_loop = if f16 {
        r#"    // Hoist K/V base pointers and 8-position stride outside POS_LOOP.
    add.u32 %r23, %r19, %r21;
    setp.ge.u32 %p7, %r23, %r18;
    @%p7 bra POS_DONE;

    mul.wide.u32 %rd8, %r23, %r15;
    mul.wide.u32 %rd9, %r14, %r3;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 1;
    add.u64 %rd10, %rd2, %rd8;
    add.u64 %rd10, %rd10, %rd18;
    add.u64 %rd11, %rd3, %rd8;
    add.u64 %rd11, %rd11, %rd18;

    mul.wide.u32 %rd19, %r15, 16;

    // Zero packed K/V buffers so inactive lanes (%p5 == false) unpack to +0.0f.
    mov.b32 %r29, 0;
    mov.b32 %r30, 0;
    mov.b32 %r32, 0;
    mov.b32 %r33, 0;
    mov.b32 %r34, 0;
    mov.b32 %r35, 0;
    mov.b32 %r36, 0;
    mov.b32 %r37, 0;

    // Prologue: issue both K(pos) and V(pos) v2.u32 loads up front.
    @%p5 ld.global.v2.u32 {%r29, %r30}, [%rd10];
    @%p5 ld.global.v2.u32 {%r34, %r35}, [%rd11];
POS_LOOP:
    // Software-pipelined prefetch: issue K/V for next_pos = pos + 8 while computing pos.
    add.u32 %r31, %r23, 8;
    setp.lt.u32 %p10, %r31, %r18;
    and.pred %p9, %p5, %p10;
    add.u64 %rd10, %rd10, %rd19;
    add.u64 %rd11, %rd11, %rd19;
    @%p9 ld.global.v2.u32 {%r32, %r33}, [%rd10];
    @%p9 ld.global.v2.u32 {%r36, %r37}, [%rd11];

    mov.b32 {%h0, %h1}, %r29;
    mov.b32 {%h2, %h3}, %r30;
    cvt.f32.f16 %f18, %h0;
    cvt.f32.f16 %f19, %h1;
    cvt.f32.f16 %f20, %h2;
    cvt.f32.f16 %f21, %h3;

    mul.f32 %f5, %f10, %f18;
    fma.rn.f32 %f5, %f11, %f19, %f5;
    fma.rn.f32 %f5, %f12, %f20, %f5;
    fma.rn.f32 %f5, %f13, %f21, %f5;

    mov.b32 %r25, %f5;
    shfl.sync.down.b32 %r26, %r25, 16, 31, -1;
    mov.b32 %f6, %r26;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r25, %f5;
    shfl.sync.down.b32 %r26, %r25, 8, 31, -1;
    mov.b32 %f6, %r26;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r25, %f5;
    shfl.sync.down.b32 %r26, %r25, 4, 31, -1;
    mov.b32 %f6, %r26;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r25, %f5;
    shfl.sync.down.b32 %r26, %r25, 2, 31, -1;
    mov.b32 %f6, %r26;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r25, %f5;
    shfl.sync.down.b32 %r26, %r25, 1, 31, -1;
    mov.b32 %f6, %r26;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r25, %f5;
    shfl.sync.idx.b32 %r26, %r25, 0, 31, -1;
    mov.b32 %f5, %r26;

    mul.f32 %f5, %f5, %f1;
    @!%p6 bra NO_CAP;
    div.rn.f32 %f8, %f5, %f2;
    abs.f32 %f9, %f8;
    mul.f32 %f9, %f9, __NEG_2LOG2E__;
    ex2.approx.f32 %f9, %f9;
    sub.f32 %f22, 0f3F800000, %f9;
    add.f32 %f23, 0f3F800000, %f9;
    div.rn.f32 %f22, %f22, %f23;
    neg.f32 %f24, %f22;
    setp.lt.f32 %p8, %f8, 0f00000000;
    selp.f32 %f22, %f24, %f22, %p8;
    mul.f32 %f5, %f2, %f22;
NO_CAP:
    max.f32 %f25, %f3, %f5;
    setp.ne.u32 %p8, %r24, 0;
    sub.f32 %f26, %f3, %f25;
    mul.f32 %f26, %f26, __LOG2E__;
    ex2.approx.f32 %f26, %f26;
    selp.f32 %f26, 0f00000000, %f26, %p8;

    sub.f32 %f27, %f5, %f25;
    mul.f32 %f27, %f27, __LOG2E__;
    ex2.approx.f32 %f27, %f27;

    fma.rn.f32 %f4, %f4, %f26, %f27;
    mov.f32 %f3, %f25;
    mov.u32 %r24, 0;

    mov.b32 {%h0, %h1}, %r34;
    mov.b32 {%h2, %h3}, %r35;
    cvt.f32.f16 %f18, %h0;
    cvt.f32.f16 %f19, %h1;
    cvt.f32.f16 %f20, %h2;
    cvt.f32.f16 %f21, %h3;

    mul.f32 %f14, %f14, %f26;
    fma.rn.f32 %f14, %f18, %f27, %f14;
    mul.f32 %f15, %f15, %f26;
    fma.rn.f32 %f15, %f19, %f27, %f15;
    mul.f32 %f16, %f16, %f26;
    fma.rn.f32 %f16, %f20, %f27, %f16;
    mul.f32 %f17, %f17, %f26;
    fma.rn.f32 %f17, %f21, %f27, %f17;

    @!%p10 bra POS_DONE;
    mov.u32 %r23, %r31;
    mov.b32 %r29, %r32;
    mov.b32 %r30, %r33;
    mov.b32 %r34, %r36;
    mov.b32 %r35, %r37;
    bra POS_LOOP;"#
    } else {
        r#"    add.u32 %r23, %r19, %r21;
POS_LOOP:
    setp.ge.u32 %p7, %r23, %r18;
    @%p7 bra POS_DONE;

    // K/V vector address for (pos=%r23, kv_head=%r14, d_base=%r22).
    mul.wide.u32 %rd8, %r23, %r15;
    mul.wide.u32 %rd9, %r14, %r3;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, __KV_SHIFT__;
    add.u64 %rd10, %rd2, %rd8;
    add.u64 %rd10, %rd10, %rd18;
    add.u64 %rd11, %rd3, %rd8;
    add.u64 %rd11, %rd11, %rd18;

    mov.b32 %r29, 0;
    mov.b32 %r30, 0;
    mov.f32 %f18, 0f00000000;
    mov.f32 %f19, 0f00000000;
    mov.f32 %f20, 0f00000000;
    mov.f32 %f21, 0f00000000;
    __LOAD_KV__

    mul.f32 %f5, %f10, %f18;
    fma.rn.f32 %f5, %f11, %f19, %f5;
    fma.rn.f32 %f5, %f12, %f20, %f5;
    fma.rn.f32 %f5, %f13, %f21, %f5;

    mov.b32 %r25, %f5;
    shfl.sync.down.b32 %r26, %r25, 16, 31, -1;
    mov.b32 %f6, %r26;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r25, %f5;
    shfl.sync.down.b32 %r26, %r25, 8, 31, -1;
    mov.b32 %f6, %r26;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r25, %f5;
    shfl.sync.down.b32 %r26, %r25, 4, 31, -1;
    mov.b32 %f6, %r26;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r25, %f5;
    shfl.sync.down.b32 %r26, %r25, 2, 31, -1;
    mov.b32 %f6, %r26;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r25, %f5;
    shfl.sync.down.b32 %r26, %r25, 1, 31, -1;
    mov.b32 %f6, %r26;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r25, %f5;
    shfl.sync.idx.b32 %r26, %r25, 0, 31, -1;
    mov.b32 %f5, %r26;

    mul.f32 %f5, %f5, %f1;
    @!%p6 bra NO_CAP;
    div.rn.f32 %f8, %f5, %f2;
    abs.f32 %f9, %f8;
    mul.f32 %f9, %f9, __NEG_2LOG2E__;
    ex2.approx.f32 %f9, %f9;
    sub.f32 %f22, 0f3F800000, %f9;
    add.f32 %f23, 0f3F800000, %f9;
    div.rn.f32 %f22, %f22, %f23;
    neg.f32 %f24, %f22;
    setp.lt.f32 %p8, %f8, 0f00000000;
    selp.f32 %f22, %f24, %f22, %p8;
    mul.f32 %f5, %f2, %f22;
NO_CAP:
    max.f32 %f25, %f3, %f5;
    setp.ne.u32 %p8, %r24, 0;
    sub.f32 %f26, %f3, %f25;
    mul.f32 %f26, %f26, __LOG2E__;
    ex2.approx.f32 %f26, %f26;
    selp.f32 %f26, 0f00000000, %f26, %p8;

    sub.f32 %f27, %f5, %f25;
    mul.f32 %f27, %f27, __LOG2E__;
    ex2.approx.f32 %f27, %f27;

    fma.rn.f32 %f4, %f4, %f26, %f27;
    mov.f32 %f3, %f25;
    mov.u32 %r24, 0;

    mov.b32 %r29, 0;
    mov.b32 %r30, 0;
    mov.f32 %f18, 0f00000000;
    mov.f32 %f19, 0f00000000;
    mov.f32 %f20, 0f00000000;
    mov.f32 %f21, 0f00000000;
    __LOAD_V__

    mul.f32 %f14, %f14, %f26;
    fma.rn.f32 %f14, %f18, %f27, %f14;
    mul.f32 %f15, %f15, %f26;
    fma.rn.f32 %f15, %f19, %f27, %f15;
    mul.f32 %f16, %f16, %f26;
    fma.rn.f32 %f16, %f20, %f27, %f16;
    mul.f32 %f17, %f17, %f26;
    fma.rn.f32 %f17, %f21, %f27, %f17;

    add.u32 %r23, %r23, 8;
    bra POS_LOOP;"#
    };
    let log2e = f32_hex(std::f32::consts::LOG2_E);
    let neg_2log2e = f32_hex(-2.0_f32 * std::f32::consts::LOG2_E);
    let neg_log2e = f32_hex(-std::f32::consts::LOG2_E);
    let pos_loop = pos_loop
        .replace("__KV_SHIFT__", &kv_shift.to_string())
        .replace("__LOAD_KV__", load_kv)
        .replace("__LOAD_V__", load_v)
        .replace("__LOG2E__", &log2e)
        .replace("__NEG_2LOG2E__", &neg_2log2e);
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry {entry}(
    .param .u64 pq,
    .param .u64 pk_cache,
    .param .u64 pv_cache,
    .param .u64 pout,
    .param .u32 pn_head,
    .param .u32 pn_head_kv,
    .param .u32 phead_dim,
    {pos_param},
    .param .u32 pn_ctx,
    .param .f32 pattn_scale,
    .param .f32 psoftcap,
    .param .u32 pwindow,
    .param .u32 pgated
)
{{
    .reg .pred %p<{p_count}>;
    .reg .b32 %r<{r_count}>;
    .reg .b64 %rd<{rd_count}>;
    .reg .f32 %f<36>;{h_decl}

    ld.param.u64 %rd1, [pq];
    ld.param.u64 %rd2, [pk_cache];
    ld.param.u64 %rd3, [pv_cache];
    ld.param.u64 %rd4, [pout];
    ld.param.u32 %r1, [pn_head];
    ld.param.u32 %r2, [pn_head_kv];
    ld.param.u32 %r3, [phead_dim];
    {pos_load}
    ld.param.u32 %r5, [pn_ctx];
    ld.param.f32 %f1, [pattn_scale];
    ld.param.f32 %f2, [psoftcap];
    ld.param.u32 %r6, [pwindow];
    ld.param.u32 %r7, [pgated];

    mov.u32 %r8, %ctaid.x;
    mov.u32 %r9, %tid.x;
    and.b32 %r20, %r9, 31;
    shr.u32 %r21, %r9, 5;
    shl.b32 %r22, %r20, 2;
    setp.lt.u32 %p5, %r22, %r3;

    div.u32 %r10, %r8, %r1;
    mul.lo.u32 %r11, %r10, %r1;
    sub.u32 %r11, %r8, %r11;

    add.u32 %r12, %r10, %r4;
    setp.ge.u32 %p1, %r12, %r5;
    @%p1 bra DONE;

    div.u32 %r13, %r1, %r2;
    div.u32 %r14, %r11, %r13;
    mul.lo.u32 %r15, %r2, %r3;

    // Query and optional gate pointers (`[q; gate]` per head when gated != 0).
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

    // Output base pointer for (tok, q_head).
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

    // Load Q once into registers (%f10..%f13).
    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mul.wide.u32 %rd12, %r22, 4;
    mul.wide.u32 %rd18, %r22, {kv_elem};
    add.u64 %rd13, %rd5, %rd12;
    @%p5 ld.global.v4.f32 {{%f10, %f11, %f12, %f13}}, [%rd13];

    // Per-warp online softmax state in registers.
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;
    mov.f32 %f3, 0fFF800000;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r24, 1;
    setp.ne.f32 %p6, %f2, 0f00000000;

{pos_loop}

POS_DONE:
    // Write per-warp (acc[0..head_dim], m, l) to shared memory once.
    // w_stride = (head_dim + 4) floats (16-byte aligned since head_dim % 4 == 0).
    cvta.shared.u64 %rd16, smem;
    add.u32 %r27, %r3, 4;
    mul.wide.u32 %rd14, %r21, %r27;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd16, %rd14;
    add.u64 %rd15, %rd14, %rd12;
    @%p5 st.v4.f32 [%rd15], {{%f14, %f15, %f16, %f17}};

    setp.eq.u32 %p9, %r20, 0;
    mul.wide.u32 %rd15, %r3, 4;
    add.u64 %rd15, %rd14, %rd15;
    @%p9 st.f32 [%rd15], %f3;
    @%p9 st.f32 [%rd15+4], %f4;

    bar.sync 0;

    setp.ne.u32 %p9, %r21, 0;
    @%p9 bra DONE;

    // Warp 0 combines the 8 warps' online softmax states.
    mov.f32 %f3, 0fFF800000;
    mov.u32 %r28, 0;
MAX_LOOP:
    setp.ge.u32 %p9, %r28, 8;
    @%p9 bra MAX_DONE;
    mul.wide.u32 %rd14, %r28, %r27;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd16, %rd14;
    mul.wide.u32 %rd15, %r3, 4;
    add.u64 %rd15, %rd14, %rd15;
    ld.f32 %f28, [%rd15];
    ld.f32 %f29, [%rd15+4];
    setp.gt.f32 %p8, %f29, 0f00000000;
    @%p8 max.f32 %f3, %f3, %f28;
    add.u32 %r28, %r28, 1;
    bra MAX_LOOP;
MAX_DONE:
    mov.f32 %f4, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;
    mov.u32 %r28, 0;
COMB_LOOP:
    setp.ge.u32 %p9, %r28, 8;
    @%p9 bra COMB_DONE;
    mul.wide.u32 %rd14, %r28, %r27;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd16, %rd14;
    mul.wide.u32 %rd15, %r3, 4;
    add.u64 %rd15, %rd14, %rd15;
    ld.f32 %f28, [%rd15];
    ld.f32 %f29, [%rd15+4];
    setp.le.f32 %p8, %f29, 0f00000000;
    @%p8 bra COMB_NEXT;

    sub.f32 %f30, %f28, %f3;
    mul.f32 %f30, %f30, {log2e};
    ex2.approx.f32 %f30, %f30;
    fma.rn.f32 %f4, %f29, %f30, %f4;

    mov.f32 %f18, 0f00000000;
    mov.f32 %f19, 0f00000000;
    mov.f32 %f20, 0f00000000;
    mov.f32 %f21, 0f00000000;
    add.u64 %rd17, %rd14, %rd12;
    @%p5 ld.v4.f32 {{%f18, %f19, %f20, %f21}}, [%rd17];
    fma.rn.f32 %f14, %f18, %f30, %f14;
    fma.rn.f32 %f15, %f19, %f30, %f15;
    fma.rn.f32 %f16, %f20, %f30, %f16;
    fma.rn.f32 %f17, %f21, %f30, %f17;
COMB_NEXT:
    add.u32 %r28, %r28, 1;
    bra COMB_LOOP;
COMB_DONE:
    setp.gt.f32 %p8, %f4, 0f00000000;
    div.rn.f32 %f31, 0f3F800000, %f4;
    selp.f32 %f31, %f31, 0f00000000, %p8;
    mul.f32 %f14, %f14, %f31;
    mul.f32 %f15, %f15, %f31;
    mul.f32 %f16, %f16, %f31;
    mul.f32 %f17, %f17, %f31;

    @!%p2 bra NO_GATE_FAST;
    mov.f32 %f32, 0f00000000;
    mov.f32 %f33, 0f00000000;
    mov.f32 %f34, 0f00000000;
    mov.f32 %f35, 0f00000000;
    add.u64 %rd13, %rd6, %rd12;
    @%p5 ld.global.v4.f32 {{%f32, %f33, %f34, %f35}}, [%rd13];
    mul.f32 %f32, %f32, {neg_log2e};
    ex2.approx.f32 %f32, %f32;
    add.f32 %f32, %f32, 0f3F800000;
    div.rn.f32 %f32, 0f3F800000, %f32;
    mul.f32 %f14, %f14, %f32;
    mul.f32 %f33, %f33, {neg_log2e};
    ex2.approx.f32 %f33, %f33;
    add.f32 %f33, %f33, 0f3F800000;
    div.rn.f32 %f33, 0f3F800000, %f33;
    mul.f32 %f15, %f15, %f33;
    mul.f32 %f34, %f34, {neg_log2e};
    ex2.approx.f32 %f34, %f34;
    add.f32 %f34, %f34, 0f3F800000;
    div.rn.f32 %f34, 0f3F800000, %f34;
    mul.f32 %f16, %f16, %f34;
    mul.f32 %f35, %f35, {neg_log2e};
    ex2.approx.f32 %f35, %f35;
    add.f32 %f35, %f35, 0f3F800000;
    div.rn.f32 %f35, 0f3F800000, %f35;
    mul.f32 %f17, %f17, %f35;
NO_GATE_FAST:
    add.u64 %rd13, %rd7, %rd12;
    @%p5 st.global.v4.f32 [%rd13], {{%f14, %f15, %f16, %f17}};
DONE:
    ret;
}}
"#
    )
}

/// PTX kernel for fast causal GQA decode/prefill over fp32 KV cache (`head_dim <= 128 && head_dim % 4 == 0`).
pub fn ptx_causal_gqa_fast() -> String {
    causal_gqa_fast_ptx(false, false)
}

/// PTX kernel for fast causal GQA decode/prefill over fp16 KV cache (`head_dim <= 128 && head_dim % 4 == 0`).
pub fn ptx_causal_gqa_fast_f16() -> String {
    causal_gqa_fast_ptx(true, false)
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
    f16: bool,
    use_prefill: bool,
    use_gqa_pack: bool,
    decode_scratch: std::sync::Mutex<Option<(DevPtr, usize)>>,
    kv_write: *mut c_void,
    kv_write_f16: *mut c_void,
    kv_write_dpos: *mut c_void,
    kv_write_f16_dpos: *mut c_void,
    rope_kv_write: *mut c_void,
    rope_kv_write_f16: *mut c_void,
    rope_kv_write_dpos: *mut c_void,
    rope_kv_write_f16_dpos: *mut c_void,
    rope_qkv_kv_write: *mut c_void,
    rope_qkv_kv_write_f16: *mut c_void,
    rope_qkv_kv_write_dpos: *mut c_void,
    rope_qkv_kv_write_f16_dpos: *mut c_void,
    causal_gqa: *mut c_void,
    causal_gqa_f16: *mut c_void,
    causal_gqa_dpos: *mut c_void,
    causal_gqa_f16_dpos: *mut c_void,
    causal_gqa_fast: *mut c_void,
    causal_gqa_fast_f16: *mut c_void,
    causal_gqa_fast_dpos: *mut c_void,
    causal_gqa_fast_f16_dpos: *mut c_void,
    causal_gqa_prefill_f32_d64: *mut c_void,
    causal_gqa_prefill_f16_d64: *mut c_void,
    causal_gqa_prefill_f32_d128: *mut c_void,
    causal_gqa_prefill_f16_d128: *mut c_void,
    causal_gqa_prefill_f32_d256: *mut c_void,
    causal_gqa_prefill_f16_d256: *mut c_void,
    gqa_dec_f32_pos_d64: *mut c_void,
    gqa_dec_f16_pos_d64: *mut c_void,
    gqa_dec_f32_dpos_d64: *mut c_void,
    gqa_dec_f16_dpos_d64: *mut c_void,
    gqa_dec_f32_pos_d128: *mut c_void,
    gqa_dec_f16_pos_d128: *mut c_void,
    gqa_dec_f32_dpos_d128: *mut c_void,
    gqa_dec_f16_dpos_d128: *mut c_void,
    gqa_dec_f32_pos_d256: *mut c_void,
    gqa_dec_f16_pos_d256: *mut c_void,
    gqa_dec_f32_dpos_d256: *mut c_void,
    gqa_dec_f16_dpos_d256: *mut c_void,
    gqa_dec_reduce_d64: *mut c_void,
    gqa_dec_reduce_d128: *mut c_void,
    gqa_dec_reduce_d256: *mut c_void,
    kv_write_q8_0: *mut c_void,
    kv_write_q8_0_dpos: *mut c_void,
    causal_gqa_q8_0: *mut c_void,
    causal_gqa_q8_0_fast: *mut c_void,
    causal_gqa_q8_0_fast_dpos: *mut c_void,
    causal_gqa_sparse: *mut c_void,
    causal_gqa_sparse_f16: *mut c_void,
    fa2: Option<attention_fa2::Fa2Kernels>,
}

impl Drop for AttentionOps {
    fn drop(&mut self) {
        if let Ok(mut g) = self.decode_scratch.lock() {
            if let Some((ptr, _)) = g.take() {
                // SAFETY: `ptr` was allocated on this context by `ensure_decode_scratch`.
                unsafe {
                    let _ = (self.api.mem_free)(ptr);
                }
            }
        }
    }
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
    /// Compiles all attention kernels on the current CUDA context.
    ///
    /// # Safety
    /// A valid CUDA context must be current on the calling thread.
    pub unsafe fn new(api: Arc<GraphApi>) -> Result<AttentionOps, String> {
        Ok(AttentionOps {
            f16: use_f16_kv(),
            use_prefill: use_gqa_prefill(),
            use_gqa_pack: use_gqa_pack_decode(),
            decode_scratch: std::sync::Mutex::new(None),
            kv_write: compile(&api, &ptx_kv_write(), "kv_write")?,
            kv_write_f16: compile(&api, &ptx_kv_write_f16(), "kv_write_f16")?,
            kv_write_dpos: compile(&api, &kv_write_ptx(false, true), "kv_write_dpos")?,
            kv_write_f16_dpos: compile(&api, &kv_write_ptx(true, true), "kv_write_f16_dpos")?,
            rope_kv_write: compile(&api, &ptx_rope_kv_write(), "rope_kv_write")?,
            rope_kv_write_f16: compile(&api, &ptx_rope_kv_write_f16(), "rope_kv_write_f16")?,
            rope_kv_write_dpos: compile(&api, &rope_kv_write_ptx(false, true), "rope_kv_write_dpos")?,
            rope_kv_write_f16_dpos: compile(&api, &rope_kv_write_ptx(true, true), "rope_kv_write_f16_dpos")?,
            rope_qkv_kv_write: compile(&api, &rope_qkv_kv_write_ptx(false, false), "rope_qkv_kv_write")?,
            rope_qkv_kv_write_f16: compile(&api, &rope_qkv_kv_write_ptx(true, false), "rope_qkv_kv_write_f16")?,
            rope_qkv_kv_write_dpos: compile(&api, &rope_qkv_kv_write_ptx(false, true), "rope_qkv_kv_write_dpos")?,
            rope_qkv_kv_write_f16_dpos: compile(&api, &rope_qkv_kv_write_ptx(true, true), "rope_qkv_kv_write_f16_dpos")?,
            causal_gqa: compile(&api, &ptx_causal_gqa(), "causal_gqa")?,
            causal_gqa_f16: compile(&api, &ptx_causal_gqa_f16(), "causal_gqa_f16")?,
            causal_gqa_dpos: compile(&api, &causal_gqa_ptx(false, true), "causal_gqa_dpos")?,
            causal_gqa_f16_dpos: compile(&api, &causal_gqa_ptx(true, true), "causal_gqa_f16_dpos")?,
            causal_gqa_fast: compile(&api, &ptx_causal_gqa_fast(), "causal_gqa_fast")?,
            causal_gqa_fast_f16: compile(&api, &ptx_causal_gqa_fast_f16(), "causal_gqa_fast_f16")?,
            causal_gqa_fast_dpos: compile(&api, &causal_gqa_fast_ptx(false, true), "causal_gqa_fast_dpos")?,
            causal_gqa_fast_f16_dpos: compile(&api, &causal_gqa_fast_ptx(true, true), "causal_gqa_fast_f16_dpos")?,
            causal_gqa_prefill_f32_d64: compile(&api, &causal_gqa_prefill_ptx(false, 64), "causal_gqa_prefill_f32_d64")?,
            causal_gqa_prefill_f16_d64: compile(&api, &causal_gqa_prefill_ptx(true, 64), "causal_gqa_prefill_f16_d64")?,
            causal_gqa_prefill_f32_d128: compile(&api, &causal_gqa_prefill_ptx(false, 128), "causal_gqa_prefill_f32_d128")?,
            causal_gqa_prefill_f16_d128: compile(&api, &causal_gqa_prefill_ptx(true, 128), "causal_gqa_prefill_f16_d128")?,
            causal_gqa_prefill_f32_d256: compile(&api, &causal_gqa_prefill_ptx(false, 256), "causal_gqa_prefill_f32_d256")?,
            causal_gqa_prefill_f16_d256: compile(&api, &causal_gqa_prefill_ptx(true, 256), "causal_gqa_prefill_f16_d256")?,
            gqa_dec_f32_pos_d64: compile(&api, &gqa_decode_split_ptx(false, false, 64), "gqa_decode_split_f32_pos_d64")?,
            gqa_dec_f16_pos_d64: compile(&api, &gqa_decode_split_ptx(true, false, 64), "gqa_decode_split_f16_pos_d64")?,
            gqa_dec_f32_dpos_d64: compile(&api, &gqa_decode_split_ptx(false, true, 64), "gqa_decode_split_f32_dpos_d64")?,
            gqa_dec_f16_dpos_d64: compile(&api, &gqa_decode_split_ptx(true, true, 64), "gqa_decode_split_f16_dpos_d64")?,
            gqa_dec_f32_pos_d128: compile(&api, &gqa_decode_split_ptx(false, false, 128), "gqa_decode_split_f32_pos_d128")?,
            gqa_dec_f16_pos_d128: compile(&api, &gqa_decode_split_ptx(true, false, 128), "gqa_decode_split_f16_pos_d128")?,
            gqa_dec_f32_dpos_d128: compile(&api, &gqa_decode_split_ptx(false, true, 128), "gqa_decode_split_f32_dpos_d128")?,
            gqa_dec_f16_dpos_d128: compile(&api, &gqa_decode_split_ptx(true, true, 128), "gqa_decode_split_f16_dpos_d128")?,
            gqa_dec_f32_pos_d256: compile(&api, &gqa_decode_split_ptx(false, false, 256), "gqa_decode_split_f32_pos_d256")?,
            gqa_dec_f16_pos_d256: compile(&api, &gqa_decode_split_ptx(true, false, 256), "gqa_decode_split_f16_pos_d256")?,
            gqa_dec_f32_dpos_d256: compile(&api, &gqa_decode_split_ptx(false, true, 256), "gqa_decode_split_f32_dpos_d256")?,
            gqa_dec_f16_dpos_d256: compile(&api, &gqa_decode_split_ptx(true, true, 256), "gqa_decode_split_f16_dpos_d256")?,
            gqa_dec_reduce_d64: compile(&api, &gqa_decode_reduce_ptx(64), "gqa_decode_reduce_d64")?,
            gqa_dec_reduce_d128: compile(&api, &gqa_decode_reduce_ptx(128), "gqa_decode_reduce_d128")?,
            gqa_dec_reduce_d256: compile(&api, &gqa_decode_reduce_ptx(256), "gqa_decode_reduce_d256")?,
            kv_write_q8_0: compile(&api, &ptx_kv_write_q8_0(), "kv_write_q8_0")?,
            kv_write_q8_0_dpos: compile(&api, &ptx_kv_write_q8_0_dpos(), "kv_write_q8_0_dpos")?,
            causal_gqa_q8_0: compile(&api, &ptx_causal_gqa_q8_0(), "causal_gqa_q8_0")?,
            causal_gqa_q8_0_fast: compile(&api, &ptx_causal_gqa_q8_0_fast(false), "causal_gqa_q8_0_fast")?,
            causal_gqa_q8_0_fast_dpos: compile(&api, &ptx_causal_gqa_q8_0_fast(true), "causal_gqa_q8_0_fast_dpos")?,
            causal_gqa_sparse: compile(&api, &causal_gqa_sparse_ptx(false), "causal_gqa_sparse")?,
            causal_gqa_sparse_f16: compile(&api, &causal_gqa_sparse_ptx(true), "causal_gqa_sparse_f16")?,
            fa2: attention_fa2::Fa2Kernels::try_new(&api)?,
            api,
        })
    }

    unsafe fn ensure_decode_scratch(&self, bytes: usize) -> Result<DevPtr, String> {
        let mut g = self.decode_scratch.lock().map_err(|_| "decode scratch poisoned".to_string())?;
        if let Some((ptr, cap)) = *g {
            if cap >= bytes {
                return Ok(ptr);
            }
            let _ = (self.api.mem_free)(ptr);
            *g = None;
        }
        let mut ptr: DevPtr = 0;
        if (self.api.mem_alloc)(&mut ptr, bytes) != 0 {
            return Err("cuMemAlloc failed for gqa decode split-K scratch".into());
        }
        *g = Some((ptr, bytes));
        Ok(ptr)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_gqa_decode_pack(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        out: DevPtr,
        pos_or_dpos: u64,
        dpos: bool,
        p: AttnParams,
        f16: bool,
    ) -> Result<(), String> {
        let split_k = decode_split_k(p.n_head_kv, if dpos { p.n_ctx } else { pos_or_dpos as u32 }, dpos);
        self.launch_gqa_decode_pack_with_split(stream, q, k_cache, v_cache, out, pos_or_dpos, dpos, p, f16, split_k)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_gqa_decode_pack_with_split(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        out: DevPtr,
        pos_or_dpos: u64,
        dpos: bool,
        p: AttnParams,
        f16: bool,
        split_k: u32,
    ) -> Result<(), String> {
        let rec_bytes = (p.head_dim as usize + 2) * 4;
        let need = (p.n_head as usize).saturating_mul(DECODE_SPLIT_K_MAX as usize).saturating_mul(rec_bytes);
        let partial = self.ensure_decode_scratch(need)?;
        let (mut q, mut kc, mut vc, mut pt) = (q, k_cache, v_cache, partial);
        let (mut nh, mut nhkv, mut sc, mut win) = (p.n_head, p.n_head_kv, p.attn_scale, p.window);
        let (mut sk, mut sk_shift) = (split_k, split_k.trailing_zeros());
        let mut pos_u32 = pos_or_dpos as u32;
        let mut dpos_u64 = pos_or_dpos;
        let pos_ptr: *mut c_void = if dpos { std::ptr::from_mut(&mut dpos_u64).cast() } else { std::ptr::from_mut(&mut pos_u32).cast() };
        let mut params: [*mut c_void; 11] = [
            std::ptr::from_mut(&mut q).cast(),
            std::ptr::from_mut(&mut kc).cast(),
            std::ptr::from_mut(&mut vc).cast(),
            std::ptr::from_mut(&mut pt).cast(),
            std::ptr::from_mut(&mut nh).cast(),
            std::ptr::from_mut(&mut nhkv).cast(),
            pos_ptr,
            std::ptr::from_mut(&mut sc).cast(),
            std::ptr::from_mut(&mut win).cast(),
            std::ptr::from_mut(&mut sk).cast(),
            std::ptr::from_mut(&mut sk_shift).cast(),
        ];
        let (f_split, f_red) = match (f16, dpos, p.head_dim) {
            (false, false, 64) => (self.gqa_dec_f32_pos_d64, self.gqa_dec_reduce_d64),
            (true, false, 64) => (self.gqa_dec_f16_pos_d64, self.gqa_dec_reduce_d64),
            (false, true, 64) => (self.gqa_dec_f32_dpos_d64, self.gqa_dec_reduce_d64),
            (true, true, 64) => (self.gqa_dec_f16_dpos_d64, self.gqa_dec_reduce_d64),
            (false, false, 128) => (self.gqa_dec_f32_pos_d128, self.gqa_dec_reduce_d128),
            (true, false, 128) => (self.gqa_dec_f16_pos_d128, self.gqa_dec_reduce_d128),
            (false, true, 128) => (self.gqa_dec_f32_dpos_d128, self.gqa_dec_reduce_d128),
            (true, true, 128) => (self.gqa_dec_f16_dpos_d128, self.gqa_dec_reduce_d128),
            (false, false, 256) => (self.gqa_dec_f32_pos_d256, self.gqa_dec_reduce_d256),
            (true, false, 256) => (self.gqa_dec_f16_pos_d256, self.gqa_dec_reduce_d256),
            (false, true, 256) => (self.gqa_dec_f32_dpos_d256, self.gqa_dec_reduce_d256),
            (true, true, 256) => (self.gqa_dec_f16_dpos_d256, self.gqa_dec_reduce_d256),
            _ => return Err(format!("unsupported head_dim {} for gqa_decode_pack", p.head_dim)),
        };
        let smem = 4 * 4 * rec_bytes as u32;
        if (self.api.launch)(
            f_split,
            p.n_head_kv,
            split_k,
            1,
            DECODE_WARPS * 32,
            1,
            1,
            smem,
            stream.raw(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ) != 0
        {
            return Err("gqa_decode_split launch failed".into());
        }
        let mut out_p = out;
        let mut rparams: [*mut c_void; 3] =
            [std::ptr::from_mut(&mut pt).cast(), std::ptr::from_mut(&mut out_p).cast(), std::ptr::from_mut(&mut sk).cast()];
        if (self.api.launch)(f_red, p.n_head, 1, 1, 32, 1, 1, 0, stream.raw(), rparams.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("gqa_decode_reduce launch failed".into());
        }
        Ok(())
    }

    /// Fuses RoPE on `k_src` directly into writing K and V into the cache (honors `DRAGGY_KV_F16`).
    ///
    /// # Safety
    /// Buffers must be valid and sized for `n * n_head_kv * head_dim` (`k_src`, `v_src`),
    /// `n_ctx * n_head_kv * head_dim` (caches), and `n_rot / 2` (`inv_freq`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rope_kv_write(
        &self,
        stream: &Stream,
        k_src: DevPtr,
        v_src: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        inv_freq: DevPtr,
        n_head_kv: u32,
        head_dim: u32,
        n_rot: u32,
        pos0: u32,
        mscale: f32,
        halves: bool,
        n: u32,
        n_ctx: u32,
    ) -> Result<(), String> {
        self.launch_rope_kv_write_with(
            stream, k_src, v_src, k_cache, v_cache, inv_freq, n_head_kv, head_dim, n_rot, pos0, mscale, halves, n, n_ctx, self.f16,
        )
    }

    /// Fuses RoPE on `k_src` directly into writing K and V into an fp32 or fp16 cache.
    ///
    /// # Safety
    /// Buffers must be valid and sized for `n * n_head_kv * head_dim` (`k_src`, `v_src`),
    /// `n_ctx * n_head_kv * head_dim` (caches), and `n_rot / 2` (`inv_freq`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rope_kv_write_with(
        &self,
        stream: &Stream,
        k_src: DevPtr,
        v_src: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        inv_freq: DevPtr,
        n_head_kv: u32,
        head_dim: u32,
        n_rot: u32,
        pos0: u32,
        mscale: f32,
        halves: bool,
        n: u32,
        n_ctx: u32,
        f16: bool,
    ) -> Result<(), String> {
        if n == 0 || n_head_kv == 0 || head_dim == 0 {
            return Ok(());
        }
        if pos0.saturating_add(n) > n_ctx {
            return Err("rope_kv_write position exceeds n_ctx".into());
        }
        let (mut k_src, mut v_src, mut k_cache, mut v_cache, mut inv_freq) = (k_src, v_src, k_cache, v_cache, inv_freq);
        let (mut n_head_kv, mut head_dim, mut n_rot, mut pos0, mut mscale) = (n_head_kv, head_dim, n_rot, pos0, mscale);
        let mut halves_u: u32 = if halves { 1 } else { 0 };
        let mut params: [*mut c_void; 11] = [
            std::ptr::from_mut(&mut k_src).cast(),
            std::ptr::from_mut(&mut v_src).cast(),
            std::ptr::from_mut(&mut k_cache).cast(),
            std::ptr::from_mut(&mut v_cache).cast(),
            std::ptr::from_mut(&mut inv_freq).cast(),
            std::ptr::from_mut(&mut n_head_kv).cast(),
            std::ptr::from_mut(&mut head_dim).cast(),
            std::ptr::from_mut(&mut n_rot).cast(),
            std::ptr::from_mut(&mut pos0).cast(),
            std::ptr::from_mut(&mut mscale).cast(),
            std::ptr::from_mut(&mut halves_u).cast(),
        ];
        let grid = n.saturating_mul(n_head_kv);
        let func = if f16 { self.rope_kv_write_f16 } else { self.rope_kv_write };
        if (self.api.launch)(func, grid, 1, 1, 128, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("rope_kv_write launch failed".into());
        }
        Ok(())
    }

    /// Fuses RoPE on `k_src` directly into writing K and V reading `pos0` from device scalar `d_pos`.
    ///
    /// # Safety
    /// `d_pos` must point to a valid 4-byte `u32` in device memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rope_kv_write_dpos(
        &self,
        stream: &Stream,
        k_src: DevPtr,
        v_src: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        inv_freq: DevPtr,
        n_head_kv: u32,
        head_dim: u32,
        n_rot: u32,
        d_pos: DevPtr,
        mscale: f32,
        halves: bool,
        n: u32,
    ) -> Result<(), String> {
        self.launch_rope_kv_write_dpos_with(
            stream, k_src, v_src, k_cache, v_cache, inv_freq, n_head_kv, head_dim, n_rot, d_pos, mscale, halves, n, self.f16,
        )
    }

    /// Fuses RoPE on `k_src` directly into writing K and V reading `pos0` from `d_pos`, with explicit KV dtype.
    ///
    /// # Safety
    /// `d_pos` must point to a valid 4-byte `u32` in device memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rope_kv_write_dpos_with(
        &self,
        stream: &Stream,
        k_src: DevPtr,
        v_src: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        inv_freq: DevPtr,
        n_head_kv: u32,
        head_dim: u32,
        n_rot: u32,
        d_pos: DevPtr,
        mscale: f32,
        halves: bool,
        n: u32,
        f16: bool,
    ) -> Result<(), String> {
        if n == 0 || n_head_kv == 0 || head_dim == 0 {
            return Ok(());
        }
        let (mut k_src, mut v_src, mut k_cache, mut v_cache, mut inv_freq) = (k_src, v_src, k_cache, v_cache, inv_freq);
        let (mut n_head_kv, mut head_dim, mut n_rot, mut d_pos, mut mscale) = (n_head_kv, head_dim, n_rot, d_pos, mscale);
        let mut halves_u: u32 = if halves { 1 } else { 0 };
        let mut params: [*mut c_void; 11] = [
            std::ptr::from_mut(&mut k_src).cast(),
            std::ptr::from_mut(&mut v_src).cast(),
            std::ptr::from_mut(&mut k_cache).cast(),
            std::ptr::from_mut(&mut v_cache).cast(),
            std::ptr::from_mut(&mut inv_freq).cast(),
            std::ptr::from_mut(&mut n_head_kv).cast(),
            std::ptr::from_mut(&mut head_dim).cast(),
            std::ptr::from_mut(&mut n_rot).cast(),
            std::ptr::from_mut(&mut d_pos).cast(),
            std::ptr::from_mut(&mut mscale).cast(),
            std::ptr::from_mut(&mut halves_u).cast(),
        ];
        let grid = n.saturating_mul(n_head_kv);
        let func = if f16 { self.rope_kv_write_f16_dpos } else { self.rope_kv_write_dpos };
        if (self.api.launch)(func, grid, 1, 1, 128, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("rope_kv_write_dpos launch failed".into());
        }
        Ok(())
    }

    /// Fuses Q-RoPE (in-place) + K-RoPE + KV-cache write into one launch (`n * (n_head + n_head_kv)` CTAs x `32` threads).
    ///
    /// # Safety
    /// Buffers must be valid and properly sized for `n` tokens at `pos0`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rope_qkv_kv_write(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_src: DevPtr,
        v_src: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        inv_freq: DevPtr,
        n_head: u32,
        n_head_kv: u32,
        head_dim: u32,
        n_rot: u32,
        pos0: u32,
        mscale: f32,
        halves: bool,
        n: u32,
    ) -> Result<(), String> {
        self.launch_rope_qkv_kv_write_with(
            stream, q, k_src, v_src, k_cache, v_cache, inv_freq, n_head, n_head_kv, head_dim, n_rot, pos0, mscale, halves, n, self.f16,
        )
    }

    /// Same as [`Self::launch_rope_qkv_kv_write`] with explicit KV dtype.
    ///
    /// # Safety
    /// Buffers must be valid and properly sized for `n` tokens at `pos0`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rope_qkv_kv_write_with(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_src: DevPtr,
        v_src: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        inv_freq: DevPtr,
        n_head: u32,
        n_head_kv: u32,
        head_dim: u32,
        n_rot: u32,
        pos0: u32,
        mscale: f32,
        halves: bool,
        n: u32,
        f16: bool,
    ) -> Result<(), String> {
        if n == 0 || (n_head == 0 && n_head_kv == 0) || head_dim == 0 {
            return Ok(());
        }
        let (mut q, mut k_src, mut v_src, mut k_cache, mut v_cache, mut inv_freq) = (q, k_src, v_src, k_cache, v_cache, inv_freq);
        let (mut n_head, mut n_head_kv, mut head_dim, mut n_rot, mut pos0, mut mscale) = (n_head, n_head_kv, head_dim, n_rot, pos0, mscale);
        let mut halves_u: u32 = if halves { 1 } else { 0 };
        let mut params: [*mut c_void; 13] = [
            std::ptr::from_mut(&mut q).cast(),
            std::ptr::from_mut(&mut k_src).cast(),
            std::ptr::from_mut(&mut v_src).cast(),
            std::ptr::from_mut(&mut k_cache).cast(),
            std::ptr::from_mut(&mut v_cache).cast(),
            std::ptr::from_mut(&mut inv_freq).cast(),
            std::ptr::from_mut(&mut n_head).cast(),
            std::ptr::from_mut(&mut n_head_kv).cast(),
            std::ptr::from_mut(&mut head_dim).cast(),
            std::ptr::from_mut(&mut n_rot).cast(),
            std::ptr::from_mut(&mut pos0).cast(),
            std::ptr::from_mut(&mut mscale).cast(),
            std::ptr::from_mut(&mut halves_u).cast(),
        ];
        let grid = n.saturating_mul(n_head.saturating_add(n_head_kv));
        let func = if f16 { self.rope_qkv_kv_write_f16 } else { self.rope_qkv_kv_write };
        if (self.api.launch)(func, grid, 1, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("rope_qkv_kv_write launch failed".into());
        }
        Ok(())
    }

    /// Fuses Q-RoPE + K-RoPE + KV-cache write for `n == 1`, reading `pos0` from device scalar `d_pos`.
    ///
    /// # Safety
    /// `d_pos` must point to a valid 4-byte `u32` in device memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rope_qkv_kv_write_dpos(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_src: DevPtr,
        v_src: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        inv_freq: DevPtr,
        n_head: u32,
        n_head_kv: u32,
        head_dim: u32,
        n_rot: u32,
        d_pos: DevPtr,
        mscale: f32,
        halves: bool,
    ) -> Result<(), String> {
        self.launch_rope_qkv_kv_write_dpos_with(
            stream, q, k_src, v_src, k_cache, v_cache, inv_freq, n_head, n_head_kv, head_dim, n_rot, d_pos, mscale, halves, self.f16,
        )
    }

    /// Fuses Q-RoPE + K-RoPE + KV-cache write for `n == 1`, reading `pos0` from `d_pos`, with explicit KV dtype.
    ///
    /// # Safety
    /// `d_pos` must point to a valid 4-byte `u32` in device memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rope_qkv_kv_write_dpos_with(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_src: DevPtr,
        v_src: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        inv_freq: DevPtr,
        n_head: u32,
        n_head_kv: u32,
        head_dim: u32,
        n_rot: u32,
        d_pos: DevPtr,
        mscale: f32,
        halves: bool,
        f16: bool,
    ) -> Result<(), String> {
        if (n_head == 0 && n_head_kv == 0) || head_dim == 0 {
            return Ok(());
        }
        let (mut q, mut k_src, mut v_src, mut k_cache, mut v_cache, mut inv_freq) = (q, k_src, v_src, k_cache, v_cache, inv_freq);
        let (mut n_head, mut n_head_kv, mut head_dim, mut n_rot, mut d_pos, mut mscale) =
            (n_head, n_head_kv, head_dim, n_rot, d_pos, mscale);
        let mut halves_u: u32 = if halves { 1 } else { 0 };
        let mut params: [*mut c_void; 13] = [
            std::ptr::from_mut(&mut q).cast(),
            std::ptr::from_mut(&mut k_src).cast(),
            std::ptr::from_mut(&mut v_src).cast(),
            std::ptr::from_mut(&mut k_cache).cast(),
            std::ptr::from_mut(&mut v_cache).cast(),
            std::ptr::from_mut(&mut inv_freq).cast(),
            std::ptr::from_mut(&mut n_head).cast(),
            std::ptr::from_mut(&mut n_head_kv).cast(),
            std::ptr::from_mut(&mut head_dim).cast(),
            std::ptr::from_mut(&mut n_rot).cast(),
            std::ptr::from_mut(&mut d_pos).cast(),
            std::ptr::from_mut(&mut mscale).cast(),
            std::ptr::from_mut(&mut halves_u).cast(),
        ];
        let grid = n_head.saturating_add(n_head_kv);
        let func = if f16 { self.rope_qkv_kv_write_f16_dpos } else { self.rope_qkv_kv_write_dpos };
        if (self.api.launch)(func, grid, 1, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("rope_qkv_kv_write_dpos launch failed".into());
        }
        Ok(())
    }

    /// Writes `n` tokens of K and V into `Q8_0` KV cache planes (`kvd % 32 == 0`).
    ///
    /// # Safety
    /// Buffers must be valid and sized for `n * kvd` (`k`, `v`) and `kv_layer_bytes_q8_0` (caches).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_kv_write_q8_0(
        &self,
        stream: &Stream,
        k: DevPtr,
        v: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        kvd: u32,
        pos0: u32,
        n: u32,
        n_ctx: u32,
    ) -> Result<(), String> {
        if n == 0 || kvd == 0 {
            return Ok(());
        }
        if !kvd.is_multiple_of(32) {
            return Err(format!("q8_0 kv_write requires kvd % 32 == 0, got {kvd}"));
        }
        let blocks = kvd / 32;
        let gx = n * blocks;
        let (mut kp, mut vp, mut kcp, mut vcp) = (k, v, k_cache, v_cache);
        let (mut kvd_u, mut pos0_u, mut n_u, mut nctx_u) = (kvd, pos0, n, n_ctx);
        let mut params: [*mut c_void; 8] = [
            std::ptr::from_mut(&mut kp).cast(),
            std::ptr::from_mut(&mut vp).cast(),
            std::ptr::from_mut(&mut kcp).cast(),
            std::ptr::from_mut(&mut vcp).cast(),
            std::ptr::from_mut(&mut kvd_u).cast(),
            std::ptr::from_mut(&mut pos0_u).cast(),
            std::ptr::from_mut(&mut n_u).cast(),
            std::ptr::from_mut(&mut nctx_u).cast(),
        ];
        if (self.api.launch)(self.kv_write_q8_0, gx, 1, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("kv_write_q8_0 launch failed".into());
        }
        Ok(())
    }

    /// `d_pos` variant of [`Self::launch_kv_write_q8_0`] (`cuGraph`-capturable).
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `n * kvd` and `kv_layer_bytes_q8_0`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_kv_write_q8_0_dpos(
        &self,
        stream: &Stream,
        k: DevPtr,
        v: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        kvd: u32,
        d_pos: DevPtr,
        n: u32,
        n_ctx: u32,
    ) -> Result<(), String> {
        if n == 0 || kvd == 0 {
            return Ok(());
        }
        if !kvd.is_multiple_of(32) {
            return Err(format!("q8_0 kv_write requires kvd % 32 == 0, got {kvd}"));
        }
        let gx = n * (kvd / 32);
        let (mut kp, mut vp, mut kcp, mut vcp, mut dp) = (k, v, k_cache, v_cache, d_pos);
        let (mut kvd_u, mut n_u, mut nctx_u) = (kvd, n, n_ctx);
        let mut params: [*mut c_void; 8] = [
            std::ptr::from_mut(&mut kp).cast(),
            std::ptr::from_mut(&mut vp).cast(),
            std::ptr::from_mut(&mut kcp).cast(),
            std::ptr::from_mut(&mut vcp).cast(),
            std::ptr::from_mut(&mut kvd_u).cast(),
            std::ptr::from_mut(&mut dp).cast(),
            std::ptr::from_mut(&mut n_u).cast(),
            std::ptr::from_mut(&mut nctx_u).cast(),
        ];
        if (self.api.launch)(self.kv_write_q8_0_dpos, gx, 1, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("kv_write_q8_0_dpos launch failed".into());
        }
        Ok(())
    }

    /// Launches 8-warp register-cached causal GQA attention reading `Q8_0` KV cache planes directly.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `p` and `Q8_0` KV cache (`kv_layer_bytes_q8_0`).
    pub unsafe fn launch_causal_gqa_q8_0(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        out: DevPtr,
        p: AttnParams,
    ) -> Result<(), String> {
        if p.n == 0 || p.n_head == 0 {
            return Ok(());
        }
        if !p.head_dim.is_multiple_of(32) || p.head_dim > 256 {
            return Err(format!("causal_gqa_q8_0 requires head_dim % 32 == 0 and <= 256, got {}", p.head_dim));
        }
        let gx = p.n * p.n_head;
        let (func, block_x, smem) =
            if p.n == 1 { (self.causal_gqa_q8_0_fast, 256u32, 8 * (p.head_dim + 2) * 4) } else { (self.causal_gqa_q8_0, 32u32, 0u32) };
        let (mut qp, mut kcp, mut vcp, mut op) = (q, k_cache, v_cache, out);
        let (mut nh, mut nhkv, mut hd, mut p0, mut nc) = (p.n_head, p.n_head_kv, p.head_dim, p.pos0, p.n_ctx);
        let (mut sc, mut cap, mut win) = (p.attn_scale, p.attn_softcap, p.window);
        let mut params: [*mut c_void; 12] = [
            std::ptr::from_mut(&mut qp).cast(),
            std::ptr::from_mut(&mut kcp).cast(),
            std::ptr::from_mut(&mut vcp).cast(),
            std::ptr::from_mut(&mut op).cast(),
            std::ptr::from_mut(&mut nh).cast(),
            std::ptr::from_mut(&mut nhkv).cast(),
            std::ptr::from_mut(&mut hd).cast(),
            std::ptr::from_mut(&mut p0).cast(),
            std::ptr::from_mut(&mut nc).cast(),
            std::ptr::from_mut(&mut sc).cast(),
            std::ptr::from_mut(&mut cap).cast(),
            std::ptr::from_mut(&mut win).cast(),
        ];
        if (self.api.launch)(func, gx, 1, 1, block_x, 1, 1, smem, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("causal_gqa_q8_0 launch failed".into());
        }
        Ok(())
    }

    /// `d_pos` variant of [`Self::launch_causal_gqa_q8_0`] (`cuGraph`-capturable).
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `p` and `Q8_0` KV cache (`kv_layer_bytes_q8_0`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_causal_gqa_q8_0_dpos(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        out: DevPtr,
        d_pos: DevPtr,
        p: AttnParams,
    ) -> Result<(), String> {
        if p.n == 0 || p.n_head == 0 {
            return Ok(());
        }
        if !p.head_dim.is_multiple_of(32) || p.head_dim > 256 {
            return Err(format!("causal_gqa_q8_0_dpos requires head_dim % 32 == 0 and <= 256, got {}", p.head_dim));
        }
        let gx = p.n * p.n_head;
        let smem = 8 * (p.head_dim + 2) * 4;
        let (mut qp, mut kcp, mut vcp, mut op, mut dp) = (q, k_cache, v_cache, out, d_pos);
        let (mut nh, mut nhkv, mut hd, mut nc) = (p.n_head, p.n_head_kv, p.head_dim, p.n_ctx);
        let (mut sc, mut cap, mut win) = (p.attn_scale, p.attn_softcap, p.window);
        let mut params: [*mut c_void; 12] = [
            std::ptr::from_mut(&mut qp).cast(),
            std::ptr::from_mut(&mut kcp).cast(),
            std::ptr::from_mut(&mut vcp).cast(),
            std::ptr::from_mut(&mut op).cast(),
            std::ptr::from_mut(&mut nh).cast(),
            std::ptr::from_mut(&mut nhkv).cast(),
            std::ptr::from_mut(&mut hd).cast(),
            std::ptr::from_mut(&mut dp).cast(),
            std::ptr::from_mut(&mut nc).cast(),
            std::ptr::from_mut(&mut sc).cast(),
            std::ptr::from_mut(&mut cap).cast(),
            std::ptr::from_mut(&mut win).cast(),
        ];
        if (self.api.launch)(
            self.causal_gqa_q8_0_fast_dpos,
            gx,
            1,
            1,
            256,
            1,
            1,
            smem,
            stream.raw(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ) != 0
        {
            return Err("causal_gqa_q8_0_fast_dpos launch failed".into());
        }
        Ok(())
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
        self.launch_kv_write_with(stream, k_src, v_src, k_cache, v_cache, kvd, pos0, n, n_ctx, self.f16)
    }

    /// Writes `n` tokens of K and V into an fp32 or fp16 cache starting at `pos0`.
    ///
    /// # Safety
    /// Buffers must be valid and sized for `n * kvd` (`k_src`, `v_src`) and `n_ctx * kvd` (caches).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_kv_write_with(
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
        f16: bool,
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
        let func = if f16 { self.kv_write_f16 } else { self.kv_write };
        if (self.api.launch)(func, grid, 1, 1, 256, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("kv_write launch failed".into());
        }
        Ok(())
    }

    /// Writes `n` tokens of K and V reading `pos0` from device scalar `d_pos`.
    ///
    /// # Safety
    /// `d_pos` must point to a valid 4-byte `u32` in device memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_kv_write_dpos(
        &self,
        stream: &Stream,
        k_src: DevPtr,
        v_src: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        kvd: u32,
        d_pos: DevPtr,
        n: u32,
        n_ctx: u32,
    ) -> Result<(), String> {
        let total = n.saturating_mul(kvd);
        if total == 0 {
            return Ok(());
        }
        let (mut k_src, mut v_src, mut k_cache, mut v_cache) = (k_src, v_src, k_cache, v_cache);
        let (mut kvd, mut d_pos, mut n, mut n_ctx) = (kvd, d_pos, n, n_ctx);
        let mut params: [*mut c_void; 8] = [
            std::ptr::from_mut(&mut k_src).cast(),
            std::ptr::from_mut(&mut v_src).cast(),
            std::ptr::from_mut(&mut k_cache).cast(),
            std::ptr::from_mut(&mut v_cache).cast(),
            std::ptr::from_mut(&mut kvd).cast(),
            std::ptr::from_mut(&mut d_pos).cast(),
            std::ptr::from_mut(&mut n).cast(),
            std::ptr::from_mut(&mut n_ctx).cast(),
        ];
        let grid = total.div_ceil(256).max(1);
        let func = if self.f16 { self.kv_write_f16_dpos } else { self.kv_write_dpos };
        if (self.api.launch)(func, grid, 1, 1, 256, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("kv_write_dpos launch failed".into());
        }
        Ok(())
    }

    /// Launches causal GQA attention reading `pos0` from device scalar `d_pos`.
    ///
    /// # Safety
    /// `d_pos` must point to a valid 4-byte `u32` in device memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gqa_dpos(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        out: DevPtr,
        d_pos: DevPtr,
        p: AttnParams,
    ) -> Result<(), String> {
        self.launch_gqa_dpos_with(stream, q, k_cache, v_cache, out, d_pos, p, self.f16)
    }

    /// Launches causal GQA attention reading `pos0` from device scalar `d_pos`, with explicit KV dtype.
    ///
    /// # Safety
    /// `d_pos` must point to a valid 4-byte `u32` in device memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gqa_dpos_with(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        out: DevPtr,
        d_pos: DevPtr,
        p: AttnParams,
        f16: bool,
    ) -> Result<(), String> {
        if p.n == 0 || p.n_head == 0 || p.n_head_kv == 0 || p.head_dim == 0 || p.n_head % p.n_head_kv != 0 {
            return Err("invalid attention dimensions".into());
        }
        if self.use_gqa_pack && uses_gqa_pack_decode(&p) {
            return self.launch_gqa_decode_pack(stream, q, k_cache, v_cache, out, d_pos, true, p, f16);
        }
        let (mut q, mut k_cache, mut v_cache, mut out) = (q, k_cache, v_cache, out);
        let (mut n_head, mut n_head_kv, mut head_dim, mut d_pos, mut n_ctx) = (p.n_head, p.n_head_kv, p.head_dim, d_pos, p.n_ctx);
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
            std::ptr::from_mut(&mut d_pos).cast(),
            std::ptr::from_mut(&mut n_ctx).cast(),
            std::ptr::from_mut(&mut scale).cast(),
            std::ptr::from_mut(&mut softcap).cast(),
            std::ptr::from_mut(&mut window).cast(),
            std::ptr::from_mut(&mut gated).cast(),
        ];
        let grid = p.n.saturating_mul(p.n_head);
        let (func, block_x, smem) = if uses_fast_gqa(p.head_dim) {
            let f = if f16 { self.causal_gqa_fast_f16_dpos } else { self.causal_gqa_fast_dpos };
            (f, FAST_WARPS * 32, FAST_WARPS.saturating_mul(p.head_dim.saturating_add(4)).saturating_mul(4))
        } else {
            let f = if f16 { self.causal_gqa_f16_dpos } else { self.causal_gqa_dpos };
            (f, 32, p.head_dim.saturating_mul(4))
        };
        if (self.api.launch)(func, grid, 1, 1, block_x, 1, 1, smem, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("causal_gqa_dpos launch failed".into());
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
        self.launch_gqa_with(stream, q, k_cache, v_cache, out, p, self.f16)
    }

    /// Launches causal GQA online-softmax attention over an fp32 or fp16 cache.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for the query, cache, and output dimensions.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gqa_with(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        out: DevPtr,
        p: AttnParams,
        f16: bool,
    ) -> Result<(), String> {
        if p.n == 0 || p.n_head == 0 || p.n_head_kv == 0 || p.head_dim == 0 || p.n_head % p.n_head_kv != 0 {
            return Err("invalid attention dimensions".into());
        }
        if p.pos0.saturating_add(p.n) > p.n_ctx {
            return Err("attention position exceeds n_ctx".into());
        }
        if self.use_gqa_pack && uses_gqa_pack_decode(&p) {
            return self.launch_gqa_decode_pack(stream, q, k_cache, v_cache, out, p.pos0 as u64, false, p, f16);
        }
        if let Some(fa2) = self.fa2.as_ref().filter(|_| attention_fa2::supports(&p)) {
            return fa2.launch(&self.api, stream, q, k_cache, v_cache, out, p, f16);
        }
        if self.use_prefill && uses_prefill_gqa(&p) {
            return self.launch_gqa_prefill(stream, q, k_cache, v_cache, out, p, f16);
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
        let (func, block_x, smem) = if uses_fast_gqa(p.head_dim) {
            let f = if f16 { self.causal_gqa_fast_f16 } else { self.causal_gqa_fast };
            (f, FAST_WARPS * 32, FAST_WARPS.saturating_mul(p.head_dim.saturating_add(4)).saturating_mul(4))
        } else {
            let f = if f16 { self.causal_gqa_f16 } else { self.causal_gqa };
            (f, 32, p.head_dim.saturating_mul(4))
        };
        if (self.api.launch)(func, grid, 1, 1, block_x, 1, 1, smem, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("causal_gqa launch failed".into());
        }
        Ok(())
    }

    /// Launches the tiled shared-memory GQA prefill kernel (`8` query tokens x `4` GQA heads/CTA).
    ///
    /// # Safety
    /// Device pointers must be valid and sized for the query, cache, and output dimensions.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gqa_prefill(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        out: DevPtr,
        p: AttnParams,
        f16: bool,
    ) -> Result<(), String> {
        let (mut q, mut k_cache, mut v_cache, mut out) = (q, k_cache, v_cache, out);
        let (mut n_head, mut n_head_kv, mut head_dim, mut pos0, mut n_ctx) = (p.n_head, p.n_head_kv, p.head_dim, p.pos0, p.n_ctx);
        let (mut scale, mut window, mut n_u) = (p.attn_scale, p.window, p.n);
        let mut params: [*mut c_void; 12] = [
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
            std::ptr::from_mut(&mut window).cast(),
            std::ptr::from_mut(&mut n_u).cast(),
        ];
        let func = match (f16, p.head_dim) {
            (false, 64) => self.causal_gqa_prefill_f32_d64,
            (true, 64) => self.causal_gqa_prefill_f16_d64,
            (false, 128) => self.causal_gqa_prefill_f32_d128,
            (true, 128) => self.causal_gqa_prefill_f16_d128,
            (false, 256) => self.causal_gqa_prefill_f32_d256,
            (true, 256) => self.causal_gqa_prefill_f16_d256,
            _ => return Err(format!("unsupported head_dim {} for causal_gqa_prefill", p.head_dim)),
        };
        let gx = p.n.div_ceil(PREFILL_WARPS);
        let gy = p.n_head_kv;
        let smem = 2 * prefill_bk(p.head_dim) * p.head_dim * 4;
        if (self.api.launch)(func, gx, gy, 1, PREFILL_WARPS * 32, 1, 1, smem, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0
        {
            return Err("causal_gqa_prefill launch failed".into());
        }
        Ok(())
    }

    /// Launches Qwen4 block-indexed sparse causal GQA attention (supports `gated: true`).
    ///
    /// # Safety
    /// Device pointers must be valid and sized for the query, cache, mask (`n * n_blocks` bytes when non-null), and output.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gqa_sparse_with(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        out: DevPtr,
        block_mask: DevPtr,
        block_size: u32,
        n_blocks: u32,
        p: AttnParams,
        f16: bool,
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
        let (mut mask_p, mut blk_u, mut nblk_u) = (block_mask, block_size, n_blocks);
        let mut params: [*mut c_void; 16] = [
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
            std::ptr::from_mut(&mut mask_p).cast(),
            std::ptr::from_mut(&mut blk_u).cast(),
            std::ptr::from_mut(&mut nblk_u).cast(),
        ];
        let grid = p.n.saturating_mul(p.n_head);
        let func = if f16 { self.causal_gqa_sparse_f16 } else { self.causal_gqa_sparse };
        let smem = p.head_dim.saturating_mul(4);
        if (self.api.launch)(func, grid, 1, 1, 32, 1, 1, smem, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("causal_gqa_sparse launch failed".into());
        }
        Ok(())
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_gqa_scalar_ref(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        out: DevPtr,
        p: AttnParams,
        f16: bool,
    ) -> Result<(), String> {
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
        let f = if f16 { self.causal_gqa_f16 } else { self.causal_gqa };
        let smem = p.head_dim.saturating_mul(4);
        if (self.api.launch)(f, p.n * p.n_head, 1, 1, 32, 1, 1, smem, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("causal_gqa scalar ref launch failed".into());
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
        assert!(!src.contains("{{") && !src.contains("}}"), "{name}: doubled brace in emitted PTX");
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
        assert_eq!(kv_layer_bytes_for(37, 2, 17, false), Some(37 * 2 * 17 * 4));
        assert_eq!(kv_layer_bytes_for(37, 2, 17, true), Some(37 * 2 * 17 * 2));
        assert_eq!(kv_layer_bytes_for(usize::MAX, 2, 16, false), None);
        assert_eq!(kv_layer_bytes_for(usize::MAX, 2, 16, true), None);
        let total = kv_total_bytes(4, 37, 2, 17).unwrap();
        assert_eq!(total % ALIGN, 0);
        assert!(total >= 8 * kv_layer_bytes(37, 2, 17).unwrap());
        check_ptx("kv_write", &ptx_kv_write());
        check_ptx("kv_write_f16", &ptx_kv_write_f16());
        check_ptx("causal_gqa", &ptx_causal_gqa());
        check_ptx("causal_gqa_f16", &ptx_causal_gqa_f16());
        check_ptx("causal_gqa_fast", &ptx_causal_gqa_fast());
        check_ptx("causal_gqa_fast_f16", &ptx_causal_gqa_fast_f16());
        check_ptx("causal_gqa_fast_dpos", &causal_gqa_fast_ptx(false, true));
        check_ptx("causal_gqa_fast_f16_dpos", &causal_gqa_fast_ptx(true, true));
        assert!(uses_fast_gqa(64));
        assert!(uses_fast_gqa(128));
        assert!(!uses_fast_gqa(37));
        assert!(!uses_fast_gqa(160));
    }

    #[test]
    fn cuda_gpu_kv_f16_matches_cpu() {
        let _gpu = crate::gpu_test_lock();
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
                let mut pool = DevPool::new(api.clone(), ctx, 32 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let ops = AttentionOps::new(api.clone()).unwrap();
                let mut seed = 137u64;
                for head_dim in [64usize, 128] {
                    let (n_ctx, n_head, n_head_kv) = (1032usize, 8usize, 2usize);
                    let kv = KvCache::new_with_dtype(&mut pool, 1, n_ctx, n_head_kv, head_dim, true).unwrap();
                    assert!(kv.is_f16());
                    let (kc, vc) = kv.layer(0).unwrap();
                    let kvd = n_head_kv * head_dim;
                    let host_k: Vec<f32> = (0..n_ctx * kvd).map(|_| lcg(&mut seed)).collect();
                    let host_v: Vec<f32> = (0..n_ctx * kvd).map(|_| lcg(&mut seed)).collect();
                    let dk = pool.alloc(host_k.len() * 4).unwrap();
                    let dv = pool.alloc(host_v.len() * 4).unwrap();
                    stream.htod_async(dk, as_bytes(&host_k)).unwrap();
                    stream.htod_async(dv, as_bytes(&host_v)).unwrap();
                    ops.launch_kv_write_with(&stream, dk, dv, kc, vc, kvd as u32, 0, n_ctx as u32, n_ctx as u32, true).unwrap();

                    let k_ref = &host_k;
                    let v_ref = &host_v;

                    for (pos0, n, window, softcap, gated) in [
                        (0usize, 3usize, 0u32, 0.0f32, false),
                        (512, 1, 0, 0.0, false),
                        (1024, 1, 0, 0.0, false),
                        (200, 12, 16, 30.0, false),
                        (120, 2, 0, 0.0, true),
                    ] {
                        let q_len = n * n_head * head_dim * if gated { 2 } else { 1 };
                        let q: Vec<f32> = (0..q_len).map(|_| lcg(&mut seed)).collect();
                        let dq = pool.alloc(q.len() * 4).unwrap();
                        let dout = pool.alloc(n * n_head * head_dim * 4).unwrap();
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
                        ops.launch_gqa_with(&stream, dq, kc, vc, dout, p, true).unwrap();
                        let mut got = vec![0f32; n * n_head * head_dim];
                        stream.dtoh_async(as_bytes_mut(&mut got), dout).unwrap();
                        stream.sync().unwrap();
                        let want = cpu_gqa(&q, k_ref, v_ref, p);
                        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                            assert!(
                                (g - w).abs() < 2e-3 * (1.0 + w.abs()),
                                "f16 hd={head_dim} pos0={pos0} n={n} win={window} cap={softcap} gate={gated} i={i}: {g} vs {w}"
                            );
                        }
                    }
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn cuda_gpu_causal_gqa_fast_matches_cpu() {
        let _gpu = crate::gpu_test_lock();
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
                let mut pool = DevPool::new(api.clone(), ctx, 32 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let ops = AttentionOps::new(api.clone()).unwrap();
                let mut seed = 91u64;
                for head_dim in [64usize, 128] {
                    let (n_ctx, n_head, n_head_kv) = (520usize, 8usize, 2usize);
                    let kv = KvCache::new(&mut pool, 1, n_ctx, n_head_kv, head_dim).unwrap();
                    let (kc, vc) = kv.layer(0).unwrap();
                    let kvd = n_head_kv * head_dim;
                    let host_k: Vec<f32> = (0..n_ctx * kvd).map(|_| lcg(&mut seed)).collect();
                    let host_v: Vec<f32> = (0..n_ctx * kvd).map(|_| lcg(&mut seed)).collect();
                    stream.htod_async(kc, as_bytes(&host_k)).unwrap();
                    stream.htod_async(vc, as_bytes(&host_v)).unwrap();

                    for (pos0, n, window, softcap, gated) in [
                        (0usize, 3usize, 0u32, 0.0f32, false), // < 8 positions (empty warps)
                        (512, 1, 0, 0.0, false),               // decode at pos=512
                        (200, 12, 16, 30.0, false),            // prefill + window + softcap
                        (120, 2, 0, 0.0, true),                // gated query
                    ] {
                        let q_len = n * n_head * head_dim * if gated { 2 } else { 1 };
                        let q: Vec<f32> = (0..q_len).map(|_| lcg(&mut seed)).collect();
                        let dq = pool.alloc(q.len() * 4).unwrap();
                        let dout = pool.alloc(n * n_head * head_dim * 4).unwrap();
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
                        ops.launch_gqa(&stream, dq, kc, vc, dout, p).unwrap();
                        let mut got = vec![0f32; n * n_head * head_dim];
                        stream.dtoh_async(as_bytes_mut(&mut got), dout).unwrap();
                        stream.sync().unwrap();
                        let want = cpu_gqa(&q, &host_k, &host_v, p);
                        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                            assert!(
                                (g - w).abs() < 1e-4 * (1.0 + w.abs()),
                                "hd={head_dim} pos0={pos0} n={n} win={window} cap={softcap} gate={gated} i={i}: {g} vs {w}"
                            );
                        }
                    }
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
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
        let _gpu = crate::gpu_test_lock();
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

    #[test]
    fn rope_kv_write_ptx_is_well_formed() {
        for (f16, dpos) in [(false, false), (true, false), (false, true), (true, true)] {
            for src in [rope_kv_write_ptx(f16, dpos), rope_qkv_kv_write_ptx(f16, dpos)] {
                assert!(src.contains(".version 7.0"));
                assert!(src.contains(".target sm_52"));
                assert!(src.contains("cvt.rni.f32.f32"), "missing Cody-Waite f32 RoPE reduction");
                assert!(src.contains("fma.rn.f32"), "missing Cody-Waite fma.rn.f32");
                assert!(!src.contains(".f64"), "unexpected f64 op in RoPE kernel");
                assert!(!src.contains("{{"));
                assert!(!src.contains("}}"));
                assert_eq!(src.bytes().filter(|&b| b == b'{').count(), src.bytes().filter(|&b| b == b'}').count());
            }
        }
    }

    #[test]
    fn cuda_gpu_rope_kv_write_matches_unfused() {
        let _gpu = crate::gpu_test_lock();
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
        // SAFETY: driver calls on ordinal 0 with valid buffers; pool/stream dropped before ctx destroy.
        unsafe {
            if (api.init)(0) != 0 {
                return;
            }
            let mut dev = 0;
            if (api.device_get)(&mut dev, 0) != 0 {
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 2 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let ops = AttentionOps::new(api.clone()).unwrap();
                let eops = super::super::ops::Ops::new(api.clone()).unwrap();
                let mut seed = 12345u64;
                for (n_head_kv, head_dim, n_rot, pos0, n, halves, f16) in [
                    (4usize, 64usize, 64usize, 0usize, 8usize, false, false),
                    (4, 64, 32, 11, 3, true, false),
                    (2, 64, 64, 17, 1, false, true),
                    (4, 64, 48, 5, 6, true, true),
                ] {
                    let n_ctx = 32usize;
                    let kvd = n_head_kv * head_dim;
                    let k_in: Vec<f32> = (0..n * kvd).map(|_| lcg(&mut seed)).collect();
                    let v_in: Vec<f32> = (0..n * kvd).map(|_| lcg(&mut seed)).collect();
                    let inv: Vec<f32> = (0..n_rot / 2).map(|i| 10_000f32.powf(-((2 * i) as f32) / n_rot as f32)).collect();
                    let mscale = 1.0f32;
                    let dk_ref = pool.alloc(k_in.len() * 4).unwrap();
                    let dk_fus = pool.alloc(k_in.len() * 4).unwrap();
                    let dv = pool.alloc(v_in.len() * 4).unwrap();
                    let dinv = pool.alloc(inv.len() * 4).unwrap();
                    let kc_ref = KvCache::new_with_dtype(&mut pool, 1, n_ctx, n_head_kv, head_dim, f16).unwrap();
                    let kc_fus = KvCache::new_with_dtype(&mut pool, 1, n_ctx, n_head_kv, head_dim, f16).unwrap();
                    let (kcr, vcr) = kc_ref.layer(0).unwrap();
                    let (kcf, vcf) = kc_fus.layer(0).unwrap();
                    stream.htod_async(dk_ref, as_bytes(&k_in)).unwrap();
                    stream.htod_async(dk_fus, as_bytes(&k_in)).unwrap();
                    stream.htod_async(dv, as_bytes(&v_in)).unwrap();
                    stream.htod_async(dinv, as_bytes(&inv)).unwrap();

                    eops.launch_rope(
                        &stream,
                        dk_ref,
                        dinv,
                        n_head_kv as u32,
                        head_dim as u32,
                        n_rot as u32,
                        pos0 as u32,
                        mscale,
                        halves,
                        n as u32,
                    )
                    .unwrap();
                    ops.launch_kv_write_with(&stream, dk_ref, dv, kcr, vcr, kvd as u32, pos0 as u32, n as u32, n_ctx as u32, f16).unwrap();
                    ops.launch_rope_kv_write_with(
                        &stream,
                        dk_fus,
                        dv,
                        kcf,
                        vcf,
                        dinv,
                        n_head_kv as u32,
                        head_dim as u32,
                        n_rot as u32,
                        pos0 as u32,
                        mscale,
                        halves,
                        n as u32,
                        n_ctx as u32,
                        f16,
                    )
                    .unwrap();

                    let elem_b = if f16 { 2 } else { 4 };
                    let bytes = n_ctx * kvd * elem_b;
                    let (mut kr, mut kf, mut vr, mut vf) = (vec![0u8; bytes], vec![0u8; bytes], vec![0u8; bytes], vec![0u8; bytes]);
                    stream.dtoh_async(&mut kr, kcr).unwrap();
                    stream.dtoh_async(&mut kf, kcf).unwrap();
                    stream.dtoh_async(&mut vr, vcr).unwrap();
                    stream.dtoh_async(&mut vf, vcf).unwrap();
                    stream.sync().unwrap();

                    let tol = if f16 { 2e-3 } else { 1e-5 };
                    let start = pos0 * kvd;
                    let count = n * kvd;
                    let f16_to_f32 = |h: u16| -> f32 {
                        let s = ((h >> 15) as u32) << 31;
                        let e = ((h >> 10) & 0x1F) as i32;
                        let m = (h & 0x3FF) as u32;
                        if e == 0 {
                            f32::from_bits(s) + (m as f32) * 2f32.powi(-24)
                        } else if e == 31 {
                            f32::from_bits(s | 0x7F80_0000 | (m << 13))
                        } else {
                            f32::from_bits(s | (((e + 112) as u32) << 23) | (m << 13))
                        }
                    };
                    for idx in start..start + count {
                        let (a, b) = if f16 {
                            let to_f32 = |buf: &[u8]| f16_to_f32(u16::from_le_bytes([buf[idx * 2], buf[idx * 2 + 1]]));
                            (to_f32(&kr), to_f32(&kf))
                        } else {
                            let to_f32 = |buf: &[u8]| f32::from_le_bytes(buf[idx * 4..idx * 4 + 4].try_into().unwrap());
                            (to_f32(&kr), to_f32(&kf))
                        };
                        assert!((a - b).abs() < tol, "K f16={f16} halves={halves} n_rot={n_rot} idx={idx}: {a} vs {b}");
                    }
                    assert_eq!(&vr[start * elem_b..(start + count) * elem_b], &vf[start * elem_b..(start + count) * elem_b]);
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn gqa_prefill_ptx_is_well_formed() {
        for (f16, hd) in [(false, 64), (true, 64), (false, 128), (true, 128)] {
            let entry = format!("causal_gqa_prefill_{}_d{}", if f16 { "f16" } else { "f32" }, hd);
            check_ptx(&entry, &causal_gqa_prefill_ptx(f16, hd));
        }
    }

    #[test]
    fn cuda_gpu_gqa_prefill_matches_cpu() {
        let _gpu = crate::gpu_test_lock();
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
        // SAFETY: driver calls on ordinal 0 with valid buffers; pool/stream dropped before ctx destroy.
        unsafe {
            if (api.init)(0) != 0 {
                return;
            }
            let mut dev = 0;
            if (api.device_get)(&mut dev, 0) != 0 {
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 128 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let ops = AttentionOps::new(api.clone()).unwrap();
                let mut seed = 777u64;
                let mut rnd = || {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
                };
                for &(f16, head_dim, n_head, n_head_kv, pos0, n, n_ctx, window) in &[
                    (false, 64usize, 8usize, 2usize, 0usize, 65usize, 128usize, 0u32),
                    (true, 64, 8, 2, 0, 65, 128, 0),
                    (false, 64, 32, 8, 37, 129, 256, 0),
                    (true, 64, 32, 8, 37, 129, 256, 64),
                    (false, 128, 8, 2, 16, 48, 96, 0),
                    (true, 128, 8, 2, 16, 48, 96, 32),
                ] {
                    let qd = n_head * head_dim;
                    let kvd = n_head_kv * head_dim;
                    let kv_len = pos0 + n;
                    let q_h: Vec<f32> = (0..n * qd).map(|_| rnd() * 0.5).collect();
                    let k_h: Vec<f32> = (0..kv_len * kvd).map(|_| rnd() * 0.5).collect();
                    let v_h: Vec<f32> = (0..kv_len * kvd).map(|_| rnd() * 0.5).collect();
                    let dq = pool.alloc(q_h.len() * 4).unwrap();
                    let dk = pool.alloc(k_h.len() * 4).unwrap();
                    let dv = pool.alloc(v_h.len() * 4).unwrap();
                    let d_out = pool.alloc(q_h.len() * 4).unwrap();
                    let d_ref = pool.alloc(q_h.len() * 4).unwrap();
                    let kc = pool.alloc(kv_layer_bytes_for(n_ctx, n_head_kv, head_dim, f16).unwrap()).unwrap();
                    let vc = pool.alloc(kv_layer_bytes_for(n_ctx, n_head_kv, head_dim, f16).unwrap()).unwrap();
                    stream.htod_async(dq, as_bytes(&q_h)).unwrap();
                    stream.htod_async(dk, as_bytes(&k_h)).unwrap();
                    stream.htod_async(dv, as_bytes(&v_h)).unwrap();
                    ops.launch_kv_write_with(&stream, dk, dv, kc, vc, kvd as u32, 0, kv_len as u32, n_ctx as u32, f16).unwrap();
                    let params = AttnParams {
                        n_head: n_head as u32,
                        n_head_kv: n_head_kv as u32,
                        head_dim: head_dim as u32,
                        pos0: pos0 as u32,
                        n: n as u32,
                        n_ctx: n_ctx as u32,
                        attn_scale: (head_dim as f32).powf(-0.5),
                        attn_softcap: 0.0,
                        window,
                        gated: false,
                    };
                    // Compare prefill directly against existing causal_gqa_fast.
                    ops.launch_gqa_prefill(&stream, dq, kc, vc, d_out, params, f16).unwrap();
                    let mut got = vec![0f32; n * qd];
                    let mut want = vec![0f32; n * qd];
                    stream.dtoh_async(as_bytes_mut(&mut got), d_out).unwrap();
                    // Force reference via causal_gqa_fast directly:
                    let (mut q_p, mut kc_p, mut vc_p, mut out_p) = (dq, kc, vc, d_ref);
                    let (mut nh, mut nhkv, mut hd, mut p0, mut nc) =
                        (params.n_head, params.n_head_kv, params.head_dim, params.pos0, params.n_ctx);
                    let (mut sc, mut cap, mut win, mut gat) = (params.attn_scale, params.attn_softcap, params.window, 0u32);
                    let mut prm: [*mut c_void; 13] = [
                        std::ptr::from_mut(&mut q_p).cast(),
                        std::ptr::from_mut(&mut kc_p).cast(),
                        std::ptr::from_mut(&mut vc_p).cast(),
                        std::ptr::from_mut(&mut out_p).cast(),
                        std::ptr::from_mut(&mut nh).cast(),
                        std::ptr::from_mut(&mut nhkv).cast(),
                        std::ptr::from_mut(&mut hd).cast(),
                        std::ptr::from_mut(&mut p0).cast(),
                        std::ptr::from_mut(&mut nc).cast(),
                        std::ptr::from_mut(&mut sc).cast(),
                        std::ptr::from_mut(&mut cap).cast(),
                        std::ptr::from_mut(&mut win).cast(),
                        std::ptr::from_mut(&mut gat).cast(),
                    ];
                    let f_ref = if f16 { ops.causal_gqa_fast_f16 } else { ops.causal_gqa_fast };
                    let smem = FAST_WARPS * (params.head_dim + 4) * 4;
                    assert_eq!(
                        (api.launch)(
                            f_ref,
                            params.n * params.n_head,
                            1,
                            1,
                            FAST_WARPS * 32,
                            1,
                            1,
                            smem,
                            stream.raw(),
                            prm.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ),
                        0
                    );
                    stream.dtoh_async(as_bytes_mut(&mut want), d_ref).unwrap();
                    stream.sync().unwrap();
                    let tol = 2e-3;
                    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                        assert!((g - w).abs() <= tol, "f16={f16} hd={head_dim} n={n} pos0={pos0} win={window} i={i}: prefill={g} ref={w}");
                    }
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn gqa_decode_pack_ptx_is_well_formed() {
        for (f16, dpos, hd) in [
            (false, false, 64),
            (true, false, 64),
            (false, true, 64),
            (true, true, 64),
            (false, false, 128),
            (true, false, 128),
            (false, true, 128),
            (true, true, 128),
        ] {
            let entry = format!("gqa_decode_split_{}_{}_d{}", if f16 { "f16" } else { "f32" }, if dpos { "dpos" } else { "pos" }, hd);
            check_ptx(&entry, &gqa_decode_split_ptx(f16, dpos, hd));
        }
        for hd in [64, 128] {
            check_ptx(&format!("gqa_decode_reduce_d{hd}"), &gqa_decode_reduce_ptx(hd));
        }
    }

    #[test]
    fn cuda_gpu_gqa_decode_pack_matches_and_benches() {
        let _gpu = crate::gpu_test_lock();
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
        // SAFETY: driver calls on ordinal 0 with valid buffers.
        unsafe {
            if (api.init)(0) != 0 {
                return;
            }
            let mut dev = 0;
            if (api.device_get)(&mut dev, 0) != 0 {
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 128 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let ops = AttentionOps::new(api.clone()).unwrap();
                let mut seed = 9001u64;
                let mut rnd = || {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
                };
                assert_eq!(decode_split_k(8, 128, false), 8);
                assert_eq!(decode_split_k(8, 512, false), 16);
                assert_eq!(decode_split_k(8, 2048, false), 32);
                assert_eq!(decode_split_k(1, 128, false), 32);
                assert_eq!(decode_split_k(1, 64, true), 32);
                assert_eq!(decode_split_k(8, 2048, true), 32);
                for &(f16, d, g, n_head_kv, pos, window) in &[
                    (false, 64usize, 4usize, 8usize, 1usize, 0u32),
                    (true, 64, 4, 8, 33, 0),
                    (false, 64, 4, 8, 512, 0),
                    (true, 64, 8, 2, 1025, 128),
                    (false, 128, 4, 2, 33, 0),
                    (true, 128, 4, 2, 512, 64),
                    (false, 256, 4, 1, 1, 0),
                    (true, 256, 4, 1, 512, 0),
                    (false, 256, 4, 1, 2048, 0),
                    (true, 256, 4, 1, 4096, 512),
                ] {
                    let n_head = n_head_kv * g;
                    let (qd, kvd) = (n_head * d, n_head_kv * d);
                    let kv_len = pos + 1;
                    let n_ctx = kv_len + 16;
                    let q_h: Vec<f32> = (0..qd).map(|_| rnd() * 0.5).collect();
                    let k_h: Vec<f32> = (0..kv_len * kvd).map(|_| rnd() * 0.5).collect();
                    let v_h: Vec<f32> = (0..kv_len * kvd).map(|_| rnd() * 0.5).collect();
                    let dq = pool.alloc(q_h.len() * 4).unwrap();
                    let dk = pool.alloc(k_h.len() * 4).unwrap();
                    let dv = pool.alloc(v_h.len() * 4).unwrap();
                    let d_out = pool.alloc(qd * 4).unwrap();
                    let d_ref = pool.alloc(qd * 4).unwrap();
                    let kc = pool.alloc(kv_layer_bytes_for(n_ctx, n_head_kv, d, f16).unwrap()).unwrap();
                    let vc = pool.alloc(kv_layer_bytes_for(n_ctx, n_head_kv, d, f16).unwrap()).unwrap();
                    stream.htod_async(dq, as_bytes(&q_h)).unwrap();
                    stream.htod_async(dk, as_bytes(&k_h)).unwrap();
                    stream.htod_async(dv, as_bytes(&v_h)).unwrap();
                    ops.launch_kv_write_with(&stream, dk, dv, kc, vc, kvd as u32, 0, kv_len as u32, n_ctx as u32, f16).unwrap();
                    let params = AttnParams {
                        n_head: n_head as u32,
                        n_head_kv: n_head_kv as u32,
                        head_dim: d as u32,
                        pos0: pos as u32,
                        n: 1,
                        n_ctx: n_ctx as u32,
                        attn_scale: (d as f32).powf(-0.5),
                        attn_softcap: 0.0,
                        window,
                        gated: false,
                    };
                    ops.launch_gqa_scalar_ref(&stream, dq, kc, vc, d_ref, params, f16).unwrap();
                    let mut want = vec![0f32; qd];
                    stream.dtoh_async(as_bytes_mut(&mut want), d_ref).unwrap();
                    stream.sync().unwrap();
                    for sk in [8u32, 16, 32] {
                        ops.launch_gqa_decode_pack_with_split(&stream, dq, kc, vc, d_out, pos as u64, false, params, f16, sk).unwrap();
                        let mut got = vec![0f32; qd];
                        stream.dtoh_async(as_bytes_mut(&mut got), d_out).unwrap();
                        stream.sync().unwrap();
                        let max_err = got.iter().zip(&want).fold(0f32, |m, (&a, &b)| m.max((a - b).abs()));
                        let tol = if f16 { 2e-3 } else { 5e-4 };
                        assert!(
                            max_err < tol,
                            "decode_pack f16={f16} d={d} g={g} pos={pos} win={window} sk={sk}: max_err={max_err} (tol={tol})"
                        );
                    }
                    pool.reset();
                }

                // Micro-bench vs causal_gqa_fast (n=1, Llama 3.2 1B shape, 16x layers).
                for (f16, kv_len) in
                    [(false, 128usize), (true, 128), (false, 512), (true, 512), (false, 1024), (true, 1024), (false, 2048), (true, 2048)]
                {
                    let (n_head, n_head_kv, d) = (32usize, 8usize, 64usize);
                    let qd = n_head * d;
                    let dq = pool.alloc(qd * 4).unwrap();
                    let d_out = pool.alloc(qd * 4).unwrap();
                    let kc = pool.alloc(kv_layer_bytes_for(kv_len, n_head_kv, d, f16).unwrap()).unwrap();
                    let vc = pool.alloc(kv_layer_bytes_for(kv_len, n_head_kv, d, f16).unwrap()).unwrap();
                    let params = AttnParams {
                        n_head: n_head as u32,
                        n_head_kv: n_head_kv as u32,
                        head_dim: d as u32,
                        pos0: (kv_len - 1) as u32,
                        n: 1,
                        n_ctx: kv_len as u32,
                        attn_scale: (d as f32).powf(-0.5),
                        attn_softcap: 0.0,
                        window: 0,
                        gated: false,
                    };
                    let (mut qp, mut kcp, mut vcp, mut op) = (dq, kc, vc, d_out);
                    let (mut nh, mut nhkv, mut hd, mut p0, mut nc) =
                        (params.n_head, params.n_head_kv, params.head_dim, params.pos0, params.n_ctx);
                    let (mut sc, mut cap, mut win, mut gat) = (params.attn_scale, 0f32, 0u32, 0u32);
                    let mut prm: [*mut c_void; 13] = [
                        std::ptr::from_mut(&mut qp).cast(),
                        std::ptr::from_mut(&mut kcp).cast(),
                        std::ptr::from_mut(&mut vcp).cast(),
                        std::ptr::from_mut(&mut op).cast(),
                        std::ptr::from_mut(&mut nh).cast(),
                        std::ptr::from_mut(&mut nhkv).cast(),
                        std::ptr::from_mut(&mut hd).cast(),
                        std::ptr::from_mut(&mut p0).cast(),
                        std::ptr::from_mut(&mut nc).cast(),
                        std::ptr::from_mut(&mut sc).cast(),
                        std::ptr::from_mut(&mut cap).cast(),
                        std::ptr::from_mut(&mut win).cast(),
                        std::ptr::from_mut(&mut gat).cast(),
                    ];
                    let f_ref = if f16 { ops.causal_gqa_fast_f16 } else { ops.causal_gqa_fast };
                    let smem = FAST_WARPS * (params.head_dim + 4) * 4;
                    let iters = 100;
                    for _ in 0..5 {
                        assert_eq!(
                            (api.launch)(
                                f_ref,
                                params.n_head,
                                1,
                                1,
                                FAST_WARPS * 32,
                                1,
                                1,
                                smem,
                                stream.raw(),
                                prm.as_mut_ptr(),
                                std::ptr::null_mut()
                            ),
                            0
                        );
                    }
                    stream.sync().unwrap();
                    let t0 = std::time::Instant::now();
                    for _ in 0..iters {
                        assert_eq!(
                            (api.launch)(
                                f_ref,
                                params.n_head,
                                1,
                                1,
                                FAST_WARPS * 32,
                                1,
                                1,
                                smem,
                                stream.raw(),
                                prm.as_mut_ptr(),
                                std::ptr::null_mut()
                            ),
                            0
                        );
                    }
                    stream.sync().unwrap();
                    let base_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    for _ in 0..5 {
                        ops.launch_gqa_decode_pack(&stream, dq, kc, vc, d_out, params.pos0 as u64, false, params, f16).unwrap();
                    }
                    stream.sync().unwrap();
                    let t1 = std::time::Instant::now();
                    for _ in 0..iters {
                        ops.launch_gqa_decode_pack(&stream, dq, kc, vc, d_out, params.pos0 as u64, false, params, f16).unwrap();
                    }
                    stream.sync().unwrap();
                    let pack_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    eprintln!(
                        "bench decode gqa f16={f16} kv={kv_len} (16x): fast {:.3} ms -> pack+splitK {:.3} ms ({:.2}x)",
                        base_ms * 16.0,
                        pack_ms * 16.0,
                        base_ms / pack_ms
                    );
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn gqa_d256_ptx_is_sm52_well_formed() {
        for f16 in [false, true] {
            for dpos in [false, true] {
                let name = format!("gqa_decode_split_{}_{}_d256", if f16 { "f16" } else { "f32" }, if dpos { "dpos" } else { "pos" });
                check_ptx(&name, &gqa_decode_split_ptx(f16, dpos, 256));
            }
            let pname = format!("causal_gqa_prefill_{}_d256", if f16 { "f16" } else { "f32" });
            check_ptx(&pname, &causal_gqa_prefill_ptx(f16, 256));
        }
        check_ptx("gqa_decode_reduce_d256", &gqa_decode_reduce_ptx(256));
    }

    #[test]
    fn cuda_gpu_gqa_d256_matches_scalar() {
        let _gpu = crate::gpu_test_lock();
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
        // SAFETY: driver calls on ordinal 0 with valid buffers; pool/stream dropped before ctx destroy.
        unsafe {
            if (api.init)(0) != 0 {
                return;
            }
            let mut dev = 0;
            if (api.device_get)(&mut dev, 0) != 0 {
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 640 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let ops = AttentionOps::new(api.clone()).unwrap();
                let mut seed = 256_001u64;
                let mut next = || {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 33) % 2000) as f32 / 1000.0 - 1.0
                };
                let (head_dim, n_ctx, window) = (256usize, 640usize, 512u32);
                let scale = (head_dim as f32).sqrt().recip();

                for f16 in [false, true] {
                    // Decode n=1 across G in {1, 4} and pos in {1, 33, 512, 600}.
                    for n_head in [4u32, 1u32] {
                        let n_head_kv = 1u32;
                        let kv_elems = n_ctx * n_head_kv as usize * head_dim;
                        let k_raw: Vec<f32> = (0..kv_elems).map(|_| next()).collect();
                        let v_raw: Vec<f32> = (0..kv_elems).map(|_| next()).collect();
                        let q_raw: Vec<f32> = (0..n_head as usize * head_dim).map(|_| next()).collect();
                        let dk = pool.alloc(kv_elems * 4).unwrap();
                        let dv = pool.alloc(kv_elems * 4).unwrap();
                        let kc = pool.alloc(kv_elems * kv_elem_bytes(f16)).unwrap();
                        let vc = pool.alloc(kv_elems * kv_elem_bytes(f16)).unwrap();
                        let dq = pool.alloc(q_raw.len() * 4).unwrap();
                        let d_ref = pool.alloc(q_raw.len() * 4).unwrap();
                        let d_got = pool.alloc(q_raw.len() * 4).unwrap();
                        stream.htod_async(dk, as_bytes(&k_raw)).unwrap();
                        stream.htod_async(dv, as_bytes(&v_raw)).unwrap();
                        ops.launch_kv_write_with(&stream, dk, dv, kc, vc, n_head_kv * head_dim as u32, 0, n_ctx as u32, n_ctx as u32, f16)
                            .unwrap();
                        stream.htod_async(dq, as_bytes(&q_raw)).unwrap();
                        for pos in [1u32, 33, 512, 600] {
                            let p = AttnParams {
                                n_head,
                                n_head_kv,
                                head_dim: head_dim as u32,
                                pos0: pos,
                                n: 1,
                                n_ctx: n_ctx as u32,
                                attn_scale: scale,
                                attn_softcap: 0.0,
                                window,
                                gated: false,
                            };
                            ops.launch_gqa_scalar_ref(&stream, dq, kc, vc, d_ref, p, f16).unwrap();
                            ops.launch_gqa_with(&stream, dq, kc, vc, d_got, p, f16).unwrap();
                            let mut ref_out = vec![0f32; q_raw.len()];
                            let mut got_out = vec![0f32; q_raw.len()];
                            stream.dtoh_async(as_bytes_mut(&mut ref_out), d_ref).unwrap();
                            stream.dtoh_async(as_bytes_mut(&mut got_out), d_got).unwrap();
                            stream.sync().unwrap();
                            for (i, (&r, &g)) in ref_out.iter().zip(&got_out).enumerate() {
                                assert!((r - g).abs() < 1e-3, "d256 decode f16={f16} n_head={n_head} pos={pos} i={i}: got {g} ref {r}");
                            }
                        }
                        pool.reset();
                    }

                    // Prefill n=64, G=4, window=512, pos0=560 (straddles sliding window boundary).
                    let (n_head, n_head_kv, n_tok, pos0) = (4u32, 1u32, 64u32, 560u32);
                    let kv_elems = n_ctx * n_head_kv as usize * head_dim;
                    let q_elems = n_tok as usize * n_head as usize * head_dim;
                    let k_raw: Vec<f32> = (0..kv_elems).map(|_| next()).collect();
                    let v_raw: Vec<f32> = (0..kv_elems).map(|_| next()).collect();
                    let q_raw: Vec<f32> = (0..q_elems).map(|_| next()).collect();
                    let dk = pool.alloc(kv_elems * 4).unwrap();
                    let dv = pool.alloc(kv_elems * 4).unwrap();
                    let kc = pool.alloc(kv_elems * kv_elem_bytes(f16)).unwrap();
                    let vc = pool.alloc(kv_elems * kv_elem_bytes(f16)).unwrap();
                    let dq = pool.alloc(q_elems * 4).unwrap();
                    let d_ref = pool.alloc(q_elems * 4).unwrap();
                    let d_got = pool.alloc(q_elems * 4).unwrap();
                    stream.htod_async(dk, as_bytes(&k_raw)).unwrap();
                    stream.htod_async(dv, as_bytes(&v_raw)).unwrap();
                    ops.launch_kv_write_with(&stream, dk, dv, kc, vc, n_head_kv * head_dim as u32, 0, n_ctx as u32, n_ctx as u32, f16)
                        .unwrap();
                    stream.htod_async(dq, as_bytes(&q_raw)).unwrap();
                    let p = AttnParams {
                        n_head,
                        n_head_kv,
                        head_dim: head_dim as u32,
                        pos0,
                        n: n_tok,
                        n_ctx: n_ctx as u32,
                        attn_scale: scale,
                        attn_softcap: 0.0,
                        window,
                        gated: false,
                    };
                    ops.launch_gqa_scalar_ref(&stream, dq, kc, vc, d_ref, p, f16).unwrap();
                    ops.launch_gqa_prefill(&stream, dq, kc, vc, d_got, p, f16).unwrap();
                    let mut ref_out = vec![0f32; q_elems];
                    let mut got_out = vec![0f32; q_elems];
                    stream.dtoh_async(as_bytes_mut(&mut ref_out), d_ref).unwrap();
                    stream.dtoh_async(as_bytes_mut(&mut got_out), d_got).unwrap();
                    stream.sync().unwrap();
                    for (i, (&r, &g)) in ref_out.iter().zip(&got_out).enumerate() {
                        assert!((r - g).abs() < 1e-3, "d256 prefill f16={f16} i={i}: got {g} ref {r}");
                    }
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn cuda_gpu_rope_qkv_kv_write_and_cw_parity() {
        let _gpu = crate::gpu_test_lock();
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
        // SAFETY: driver calls on ordinal 0; pool/stream dropped before ctx destroy.
        unsafe {
            if (api.init)(0) != 0 {
                return;
            }
            let mut dev = 0;
            if (api.device_get)(&mut dev, 0) != 0 {
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 640 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let attn = AttentionOps::new(api.clone()).unwrap();
                let mut seed = 313u64;

                let cpu_rope = |x: &mut [f32],
                                inv: &[f32],
                                n_head: usize,
                                hd: usize,
                                n_rot: usize,
                                pos0: usize,
                                n: usize,
                                mscale: f32,
                                halves: bool| {
                    let half = n_rot / 2;
                    for t in 0..n {
                        let p = (pos0 + t) as f64;
                        for h in 0..n_head {
                            let base = (t * n_head + h) * hd;
                            for (i, &freq) in inv.iter().enumerate().take(half) {
                                let ang = p * (freq as f64);
                                let c = (ang.cos() as f32) * mscale;
                                let s = (ang.sin() as f32) * mscale;
                                let (i0, i1) = if halves { (i, i + half) } else { (i * 2, i * 2 + 1) };
                                let x0 = x[base + i0];
                                let x1 = x[base + i1];
                                x[base + i0] = x0 * c - x1 * s;
                                x[base + i1] = x0 * s + x1 * c;
                            }
                        }
                    }
                };

                for head_dim in [64usize, 128, 256] {
                    let n_rot = if head_dim == 128 { 96 } else { head_dim };
                    let (n_head, n_head_kv, n) = (8usize, 2usize, 3usize);
                    let inv: Vec<f32> = (0..n_rot / 2).map(|i| 10000.0f32.powf(-(2.0 * i as f32) / n_rot as f32)).collect();
                    let dinv = pool.alloc(inv.len() * 4).unwrap();
                    stream.htod_async(dinv, as_bytes(&inv)).unwrap();
                    for f16 in [false, true] {
                        for halves in [false, true] {
                            for pos0 in [0usize, 512, 4096, 32768, 131072] {
                                let n_ctx = pos0 + n + 4;
                                let q_in: Vec<f32> = (0..n * n_head * head_dim).map(|_| lcg(&mut seed)).collect();
                                let k_in: Vec<f32> = (0..n * n_head_kv * head_dim).map(|_| lcg(&mut seed)).collect();
                                let v_in: Vec<f32> = (0..n * n_head_kv * head_dim).map(|_| lcg(&mut seed)).collect();
                                let dq = pool.alloc(q_in.len() * 4).unwrap();
                                let dk = pool.alloc(k_in.len() * 4).unwrap();
                                let dv = pool.alloc(v_in.len() * 4).unwrap();
                                let elem_b = if f16 { 2 } else { 4 };
                                let kc = pool.alloc(n_ctx * n_head_kv * head_dim * elem_b).unwrap();
                                let vc = pool.alloc(n_ctx * n_head_kv * head_dim * elem_b).unwrap();
                                stream.htod_async(dq, as_bytes(&q_in)).unwrap();
                                stream.htod_async(dk, as_bytes(&k_in)).unwrap();
                                stream.htod_async(dv, as_bytes(&v_in)).unwrap();
                                attn.launch_rope_qkv_kv_write_with(
                                    &stream,
                                    dq,
                                    dk,
                                    dv,
                                    kc,
                                    vc,
                                    dinv,
                                    n_head as u32,
                                    n_head_kv as u32,
                                    head_dim as u32,
                                    n_rot as u32,
                                    pos0 as u32,
                                    1.0,
                                    halves,
                                    n as u32,
                                    f16,
                                )
                                .unwrap();
                                let mut got_q = vec![0f32; q_in.len()];
                                stream.dtoh_async(as_bytes_mut(&mut got_q), dq).unwrap();
                                let plane = n * n_head_kv * head_dim;
                                let off_b = (pos0 * n_head_kv * head_dim * elem_b) as u64;
                                let mut raw_k = vec![0u8; plane * elem_b];
                                let mut raw_v = vec![0u8; plane * elem_b];
                                stream.dtoh_async(&mut raw_k, kc + off_b).unwrap();
                                stream.dtoh_async(&mut raw_v, vc + off_b).unwrap();
                                stream.sync().unwrap();

                                let mut want_q = q_in.clone();
                                let mut want_k = k_in.clone();
                                cpu_rope(&mut want_q, &inv, n_head, head_dim, n_rot, pos0, n, 1.0, halves);
                                cpu_rope(&mut want_k, &inv, n_head_kv, head_dim, n_rot, pos0, n, 1.0, halves);

                                let mut max_q = 0.0f32;
                                for (&g, &w) in got_q.iter().zip(&want_q) {
                                    max_q = max_q.max((g - w).abs());
                                }
                                assert!(max_q < 5e-5, "cw Q hd={head_dim} f16={f16} halves={halves} pos0={pos0}: max_err={max_q}");
                                let tol_kv = if f16 { 2e-3 } else { 5e-5 };
                                let decode = |bytes: &[u8], i: usize| -> f32 {
                                    if f16 {
                                        let h = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                                        let hs = ((h >> 15) as u32) << 31;
                                        let he = ((h >> 10) & 0x1F) as i32;
                                        let hm = (h & 0x3FF) as u32;
                                        if he == 0 {
                                            f32::from_bits(hs)
                                        } else {
                                            f32::from_bits(hs | (((he + 112) as u32) << 23) | (hm << 13))
                                        }
                                    } else {
                                        f32::from_le_bytes([bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2], bytes[i * 4 + 3]])
                                    }
                                };
                                for i in 0..plane {
                                    let gk = decode(&raw_k, i);
                                    let gv = decode(&raw_v, i);
                                    assert!(
                                        (gk - want_k[i]).abs() < tol_kv * (1.0 + want_k[i].abs()),
                                        "cw K hd={head_dim} f16={f16} halves={halves} pos0={pos0} i={i}: {gk} vs {}",
                                        want_k[i]
                                    );
                                    assert!(
                                        (gv - v_in[i]).abs() < tol_kv * (1.0 + v_in[i].abs()),
                                        "cw V hd={head_dim} f16={f16} halves={halves} pos0={pos0} i={i}: {gv} vs {}",
                                        v_in[i]
                                    );
                                }
                                // Keep pool aligned & compact across iterations.
                                pool.reset();
                                let dinv_re = pool.alloc(inv.len() * 4).unwrap();
                                assert_eq!(dinv_re, dinv);
                                stream.htod_async(dinv_re, as_bytes(&inv)).unwrap();
                            }
                        }
                    }
                    pool.reset();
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

    #[test]
    fn kv_q8_0_ptx_is_sm52_well_formed() {
        check_ptx("kv_write_q8_0", &ptx_kv_write_q8_0());
        check_ptx("causal_gqa_q8_0", &ptx_causal_gqa_q8_0());
        assert_eq!(kv_layer_bytes_q8_0(128, 4, 64), Some(128 * 4 * 2 * 34));
        assert_eq!(kv_layer_bytes_q8_0(128, 4, 48), None);
    }

    #[test]
    fn cuda_gpu_kv_q8_0_roundtrip_and_attention_parity() {
        let _gpu = crate::gpu_test_lock();
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
        // SAFETY: driver calls on ordinal 0 with valid buffers; pool/stream dropped before ctx destroy.
        unsafe {
            if (api.init)(0) != 0 {
                return;
            }
            let mut dev = 0;
            if (api.device_get)(&mut dev, 0) != 0 {
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 128 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let ops = AttentionOps::new(api.clone()).unwrap();
                let mut seed = 808_001u64;
                let mut rnd = || {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
                };

                // 1) All-zero vector test (d = 0.0 must produce zero without NaN).
                {
                    let (n_ctx, n_head_kv, head_dim) = (4usize, 2usize, 64usize);
                    let kvd = n_head_kv * head_dim;
                    let zeros = vec![0f32; n_ctx * kvd];
                    let q_h: Vec<f32> = (0..n_head_kv * head_dim).map(|_| rnd()).collect();
                    let dk = pool.alloc(zeros.len() * 4).unwrap();
                    let dv = pool.alloc(zeros.len() * 4).unwrap();
                    let dq = pool.alloc(q_h.len() * 4).unwrap();
                    let kc = pool.alloc(kv_layer_bytes_q8_0(n_ctx, n_head_kv, head_dim).unwrap()).unwrap();
                    let vc = pool.alloc(kv_layer_bytes_q8_0(n_ctx, n_head_kv, head_dim).unwrap()).unwrap();
                    let dout = pool.alloc(q_h.len() * 4).unwrap();
                    stream.htod_async(dk, as_bytes(&zeros)).unwrap();
                    stream.htod_async(dv, as_bytes(&zeros)).unwrap();
                    stream.htod_async(dq, as_bytes(&q_h)).unwrap();
                    ops.launch_kv_write_q8_0(&stream, dk, dv, kc, vc, kvd as u32, 0, n_ctx as u32, n_ctx as u32).unwrap();
                    let p = AttnParams {
                        n_head: n_head_kv as u32,
                        n_head_kv: n_head_kv as u32,
                        head_dim: head_dim as u32,
                        pos0: 3,
                        n: 1,
                        n_ctx: n_ctx as u32,
                        attn_scale: (head_dim as f32).sqrt().recip(),
                        attn_softcap: 0.0,
                        window: 0,
                        gated: false,
                    };
                    ops.launch_causal_gqa_q8_0(&stream, dq, kc, vc, dout, p).unwrap();
                    let mut out = vec![0f32; q_h.len()];
                    stream.dtoh_async(as_bytes_mut(&mut out), dout).unwrap();
                    stream.sync().unwrap();
                    for (i, &val) in out.iter().enumerate() {
                        assert!(val.is_finite() && val == 0.0, "zero kv i={i}: {val}");
                    }
                    pool.reset();
                }

                // A score far above the soft cap counts as the cap, so equal tokens share the weight and give the value back.
                {
                    let (n_ctx, head_dim) = (2usize, 32usize);
                    let large = vec![100f32; n_ctx * head_dim];
                    let ones = vec![1f32; n_ctx * head_dim];
                    let [dq, dv, dout] = [(); 3].map(|()| pool.alloc(large.len() * 4).unwrap());
                    let [kc, vc] = [(); 2].map(|()| pool.alloc(kv_layer_bytes_q8_0(n_ctx, 1, head_dim).unwrap()).unwrap());
                    let d_pos = pool.alloc(4).unwrap();
                    stream.htod_async(dq, as_bytes(&large)).unwrap();
                    stream.htod_async(dv, as_bytes(&ones)).unwrap();
                    stream.htod_async(d_pos, &1u32.to_le_bytes()).unwrap();
                    ops.launch_kv_write_q8_0(&stream, dq, dv, kc, vc, head_dim as u32, 0, 2, 2).unwrap();
                    for (kernel, pos0, n) in [("batch", 0, 2), ("one token", 1, 1), ("captured", 1, 1)] {
                        let p = AttnParams {
                            n_head: 1,
                            n_head_kv: 1,
                            head_dim: head_dim as u32,
                            pos0,
                            n,
                            n_ctx: 2,
                            attn_scale: 1.0,
                            attn_softcap: 50.0,
                            window: 0,
                            gated: false,
                        };
                        if kernel == "captured" {
                            ops.launch_causal_gqa_q8_0_dpos(&stream, dq, kc, vc, dout, d_pos, p).unwrap();
                        } else {
                            ops.launch_causal_gqa_q8_0(&stream, dq, kc, vc, dout, p).unwrap();
                        }
                        let mut out = vec![0f32; n as usize * head_dim];
                        stream.dtoh_async(as_bytes_mut(&mut out), dout).unwrap();
                        stream.sync().unwrap();
                        assert!(out.iter().all(|x| (x - 1.0).abs() < 1e-3), "{kernel}: {out:?}");
                    }
                    pool.reset();
                }

                // 2) Attention parity vs f32 KV across head_dim in {64, 128, 256} and pos in {1, 128, 512, 2048}.
                for &(head_dim, n_head, n_head_kv) in &[(64usize, 8usize, 2usize), (128, 8, 2), (256, 4, 1)] {
                    let (qd, kvd) = (n_head * head_dim, n_head_kv * head_dim);
                    let max_pos = 2048usize;
                    let n_ctx = max_pos + 1;
                    let q_h: Vec<f32> = (0..qd).map(|_| rnd() * 0.5).collect();
                    let k_h: Vec<f32> = (0..n_ctx * kvd).map(|_| rnd() * 0.5).collect();
                    let v_h: Vec<f32> = (0..n_ctx * kvd).map(|_| rnd() * 0.5).collect();

                    let dq = pool.alloc(qd * 4).unwrap();
                    let dk = pool.alloc(k_h.len() * 4).unwrap();
                    let dv = pool.alloc(v_h.len() * 4).unwrap();
                    let kc_f32 = pool.alloc(kv_layer_bytes_for(n_ctx, n_head_kv, head_dim, false).unwrap()).unwrap();
                    let vc_f32 = pool.alloc(kv_layer_bytes_for(n_ctx, n_head_kv, head_dim, false).unwrap()).unwrap();
                    let kc_q8 = pool.alloc(kv_layer_bytes_q8_0(n_ctx, n_head_kv, head_dim).unwrap()).unwrap();
                    let vc_q8 = pool.alloc(kv_layer_bytes_q8_0(n_ctx, n_head_kv, head_dim).unwrap()).unwrap();
                    let d_ref = pool.alloc(qd * 4).unwrap();
                    let d_got = pool.alloc(qd * 4).unwrap();

                    stream.htod_async(dq, as_bytes(&q_h)).unwrap();
                    stream.htod_async(dk, as_bytes(&k_h)).unwrap();
                    stream.htod_async(dv, as_bytes(&v_h)).unwrap();
                    ops.launch_kv_write_with(&stream, dk, dv, kc_f32, vc_f32, kvd as u32, 0, n_ctx as u32, n_ctx as u32, false).unwrap();
                    ops.launch_kv_write_q8_0(&stream, dk, dv, kc_q8, vc_q8, kvd as u32, 0, n_ctx as u32, n_ctx as u32).unwrap();

                    for pos in [1usize, 128, 512, 2048] {
                        let p = AttnParams {
                            n_head: n_head as u32,
                            n_head_kv: n_head_kv as u32,
                            head_dim: head_dim as u32,
                            pos0: pos as u32,
                            n: 1,
                            n_ctx: n_ctx as u32,
                            attn_scale: (head_dim as f32).sqrt().recip(),
                            attn_softcap: 0.0,
                            window: 0,
                            gated: false,
                        };
                        ops.launch_gqa_scalar_ref(&stream, dq, kc_f32, vc_f32, d_ref, p, false).unwrap();
                        ops.launch_causal_gqa_q8_0(&stream, dq, kc_q8, vc_q8, d_got, p).unwrap();
                        let mut ref_out = vec![0f32; qd];
                        let mut got_out = vec![0f32; qd];
                        stream.dtoh_async(as_bytes_mut(&mut ref_out), d_ref).unwrap();
                        stream.dtoh_async(as_bytes_mut(&mut got_out), d_got).unwrap();
                        stream.sync().unwrap();
                        let max_err = ref_out.iter().zip(&got_out).fold(0f32, |m, (&a, &b)| m.max((a - b).abs()));
                        eprintln!("q8_0 kv hd={head_dim} pos={pos}: max_err={max_err:.2e}");
                        assert!(max_err < 1.5e-2, "q8_0 kv hd={head_dim} pos={pos}: max_err={max_err}");
                    }
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn gqa_sparse_ptx_is_well_formed() {
        check_ptx("causal_gqa_sparse", &causal_gqa_sparse_ptx(false));
        check_ptx("causal_gqa_sparse_f16", &causal_gqa_sparse_ptx(true));
    }

    #[test]
    fn cuda_gpu_gqa_sparse_matches_cpu() {
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
        // SAFETY: ordinal 0 test using < 16 MiB VRAM; pool/stream dropped before ctx destroy.
        unsafe {
            if (api.init)(0) != 0 {
                return;
            }
            let mut dev = 0;
            if (api.device_get)(&mut dev, 0) != 0 {
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 16 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let ops = AttentionOps::new(api.clone()).unwrap();
                let mut seed = 0x51A7_E500u64;
                let mut rnd = || {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
                };
                for &(f16, n, pos0, gated) in &[
                    (false, 1usize, 511usize, false),
                    (false, 1, 511, true),
                    (true, 1, 511, true),
                    (false, 32, 0, false),
                    (false, 32, 128, true),
                    (false, 32, 480, true),
                    (true, 32, 480, true),
                ] {
                    let (n_head, n_head_kv, head_dim) = (8usize, 2usize, 64usize);
                    let block_size = 16usize;
                    let kv_len = pos0 + n;
                    let n_ctx = kv_len;
                    let n_blocks = kv_len / block_size;
                    let kvd = n_head_kv * head_dim;
                    let q_stride = if gated { 2 * head_dim } else { head_dim };
                    let q_h: Vec<f32> = (0..n * n_head * q_stride).map(|_| rnd() * 0.5).collect();
                    let k_h: Vec<f32> = (0..kv_len * kvd).map(|_| rnd() * 0.5).collect();
                    let v_h: Vec<f32> = (0..kv_len * kvd).map(|_| rnd() * 0.5).collect();
                    // Include cases where block 0 is masked out to exercise first-unmasked initialization.
                    let mut mask_h = vec![0u8; n * n_blocks];
                    for t in 0..n {
                        let whole = (pos0 + t + 1) / block_size;
                        for b in 0..n_blocks {
                            mask_h[t * n_blocks + b] = u8::from(b < whole && ((b + t) % 3 == 1 || b + 1 == whole));
                        }
                    }
                    let dq = pool.alloc(q_h.len() * 4).unwrap();
                    let dk = pool.alloc(k_h.len() * 4).unwrap();
                    let dv = pool.alloc(v_h.len() * 4).unwrap();
                    let d_mask = pool.alloc(mask_h.len().max(1)).unwrap();
                    let d_out = pool.alloc(n * n_head * head_dim * 4).unwrap();
                    let kc = pool.alloc(kv_layer_bytes_for(n_ctx, n_head_kv, head_dim, f16).unwrap()).unwrap();
                    let vc = pool.alloc(kv_layer_bytes_for(n_ctx, n_head_kv, head_dim, f16).unwrap()).unwrap();
                    stream.htod_async(dq, as_bytes(&q_h)).unwrap();
                    stream.htod_async(dk, as_bytes(&k_h)).unwrap();
                    stream.htod_async(dv, as_bytes(&v_h)).unwrap();
                    stream.htod_async(d_mask, &mask_h).unwrap();
                    ops.launch_kv_write_with(&stream, dk, dv, kc, vc, kvd as u32, 0, kv_len as u32, n_ctx as u32, f16).unwrap();
                    let scale = (head_dim as f32).powf(-0.5);
                    let params = AttnParams {
                        n_head: n_head as u32,
                        n_head_kv: n_head_kv as u32,
                        head_dim: head_dim as u32,
                        pos0: pos0 as u32,
                        n: n as u32,
                        n_ctx: n_ctx as u32,
                        attn_scale: scale,
                        attn_softcap: 0.0,
                        window: 0,
                        gated,
                    };
                    ops.launch_gqa_sparse_with(&stream, dq, kc, vc, d_out, d_mask, block_size as u32, n_blocks as u32, params, f16)
                        .unwrap();
                    let mut got = vec![0f32; n * n_head * head_dim];
                    stream.dtoh_async(as_bytes_mut(&mut got), d_out).unwrap();
                    stream.sync().unwrap();

                    // CPU reference matching `infer-core/src/block_index.rs` + `gate.rs`.
                    let g_ratio = n_head / n_head_kv;
                    let mut max_err = 0f32;
                    for t in 0..n {
                        let q_pos = pos0 + t;
                        for h in 0..n_head {
                            let kvh = h / g_ratio;
                            let q_off = (t * n_head + h) * q_stride;
                            let q_vec = &q_h[q_off..q_off + head_dim];
                            let mut scores = Vec::new();
                            let mut k_positions = Vec::new();
                            for kp in 0..=q_pos {
                                let b = kp / block_size;
                                if b < n_blocks && mask_h[t * n_blocks + b] == 0 {
                                    continue;
                                }
                                let k_off = kp * kvd + kvh * head_dim;
                                let s: f32 = q_vec.iter().zip(&k_h[k_off..k_off + head_dim]).map(|(a, b)| a * b).sum::<f32>() * scale;
                                scores.push(s);
                                k_positions.push(kp);
                            }
                            let mmax = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let exps: Vec<f32> = scores.iter().map(|s| (s - mmax).exp()).collect();
                            let sum: f32 = exps.iter().sum();
                            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                            for d in 0..head_dim {
                                let mut acc = 0f32;
                                for (&e, &kp) in exps.iter().zip(&k_positions) {
                                    acc += e * v_h[kp * kvd + kvh * head_dim + d];
                                }
                                let mut want = acc * inv;
                                if gated {
                                    let g_val = q_h[q_off + head_dim + d];
                                    want *= 1.0 / (1.0 + (-g_val).exp());
                                }
                                max_err = max_err.max((got[(t * n_head + h) * head_dim + d] - want).abs());
                            }
                        }
                    }
                    let tol = if f16 { 2e-3 } else { 1e-4 };
                    assert!(max_err < tol, "gqa_sparse f16={f16} n={n} pos0={pos0} gated={gated}: max_err={max_err} (tol={tol})");
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }
}
