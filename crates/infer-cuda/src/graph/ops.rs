//! `sm_52`-safe PTX emitters and launchers for dense transformer elementwise ops:
//! `rmsnorm`, `rope`, `swiglu`, `geglu` (via `ex2.approx.f32`, no `tanh.approx.f32`),
//! residual `add`, and `scale`.

use super::buf::{DevPtr, GraphApi, Stream};
use std::ffi::{c_uint, c_void, CString};
use std::sync::Arc;

fn f32_hex(v: f32) -> String {
    format!("0f{:08X}", v.to_bits())
}

/// PTX for `rmsnorm(x, w, out, dim, eps)` over `n` rows (8 warps per row, 32 bytes smem).
/// Uses a `v4.f32` register-cached fast path when `dim % 4 == 0 && dim <= 2048` with a scalar fallback.
pub fn ptx_rmsnorm() -> String {
    norm_ptx_v4(false, false)
}

/// PTX for fused in-place residual add + RMSNorm: `x[i] += delta[i]; out[i] = rmsnorm(x, w, eps)`.
/// Grid is `n` blocks of 256 threads (8 warps per row of length `dim`, 32 bytes dynamic shared memory).
/// Uses a `v4.f32` register-cached fast path when `dim % 4 == 0 && dim <= 2048` (eliminates pass-2
/// global re-read of `x`) with a scalar fallback for arbitrary `dim`.
pub fn ptx_add_rmsnorm() -> String {
    norm_ptx_v4(true, false)
}

/// PTX for fused `rmsnorm` (optionally with in-place residual `x += delta`) writing
/// `f32` `out` and optionally `f16` `out_f16`. Grid is `n` blocks of 256 threads (32 bytes smem).
fn norm_ptx_v4(with_add: bool, with_f16: bool) -> String {
    let entry = match (with_add, with_f16) {
        (true, false) => "add_rmsnorm",
        (false, true) => "rmsnorm_f16",
        (true, true) => "add_rmsnorm_f16",
        (false, false) => "rmsnorm",
    };
    let delta_param = if with_add { "\n    .param .u64 pdelta," } else { "" };
    let f16_param = if with_f16 { "\n    .param .u64 pout_f16," } else { "" };
    let delta_load = if with_add { "    ld.param.u64 %rd10, [pdelta];\n    add.u64 %rd11, %rd10, %rd4;\n" } else { "" };
    let f16_load = if with_f16 {
        "    ld.param.u64 %rd13, [pout_f16];\n    mul.wide.u32 %rd4, %r2, %r1;\n    shl.b64 %rd4, %rd4, 1;\n    add.u64 %rd13, %rd13, %rd4;\n"
    } else {
        ""
    };
    let v4_load_add = |off_r: &str, fx: &str, i0: usize, i1: usize, i2: usize, i3: usize| {
        if with_add {
            format!(
                "    add.u64 %rd8, %rd5, {off_r};\n\
    add.u64 %rd9, %rd11, {off_r};\n\
    ld.global.v4.f32 {{%{fx}{i0}, %{fx}{i1}, %{fx}{i2}, %{fx}{i3}}}, [%rd8];\n\
    ld.global.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [%rd9];\n\
    add.f32 %{fx}{i0}, %{fx}{i0}, %fd0;\n\
    add.f32 %{fx}{i1}, %{fx}{i1}, %fd1;\n\
    add.f32 %{fx}{i2}, %{fx}{i2}, %fd2;\n\
    add.f32 %{fx}{i3}, %{fx}{i3}, %fd3;\n\
    st.global.v4.f32 [%rd8], {{%{fx}{i0}, %{fx}{i1}, %{fx}{i2}, %{fx}{i3}}};"
            )
        } else {
            format!(
                "    add.u64 %rd8, %rd5, {off_r};\n\
    ld.global.v4.f32 {{%{fx}{i0}, %{fx}{i1}, %{fx}{i2}, %{fx}{i3}}}, [%rd8];"
            )
        }
    };
    let v4_store_f16 = |off_idx: &str| {
        if with_f16 {
            format!(
                "    mul.wide.u32 %rd7, {off_idx}, 2;\n\
    add.u64 %rd8, %rd13, %rd7;\n\
    cvt.rn.f16.f32 %h0, %fo0;\n\
    cvt.rn.f16.f32 %h1, %fo1;\n\
    cvt.rn.f16.f32 %h2, %fo2;\n\
    cvt.rn.f16.f32 %h3, %fo3;\n\
    mov.b32 %r9, {{%h0, %h1}};\n\
    mov.b32 %r6, {{%h2, %h3}};\n\
    st.global.v2.b32 [%rd8], {{%r9, %r6}};"
            )
        } else {
            String::new()
        }
    };
    let s_sum_body = if with_add {
        "    add.u64 %rd9, %rd11, %rd7;\n    ld.global.f32 %f3, [%rd8];\n    ld.global.f32 %f8, [%rd9];\n    add.f32 %f3, %f3, %f8;\n    st.global.f32 [%rd8], %f3;"
    } else {
        "    ld.global.f32 %f3, [%rd8];"
    };
    let s_out_f16 = if with_f16 {
        "    cvt.rn.f16.f32 %h0, %f6;\n    mul.wide.u32 %rd7, %r4, 2;\n    add.u64 %rd8, %rd13, %rd7;\n    st.global.u16 [%rd8], %h0;"
    } else {
        ""
    };
    let c0_load = v4_load_add("%rd7", "fx", 0, 1, 2, 3);
    let c1_load = v4_load_add("%rd7", "fx", 4, 5, 6, 7);
    let c0_f16 = v4_store_f16("%r4");
    let c1_f16 = v4_store_f16("%r6");
    let h_decl = if with_f16 { "\n    .reg .b16 %h<4>;" } else { "" };
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry {entry}(
    .param .u64 px,{delta_param}
    .param .u64 pw,
    .param .u64 pout,{f16_param}
    .param .u32 pdim,
    .param .f32 peps
)
{{
    .reg .pred %p<5>;{h_decl}
    .reg .b32 %r<10>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<10>, %fx<8>, %fd<4>, %fw<4>, %fo<4>;

    ld.param.u64 %rd1, [px];
    ld.param.u64 %rd2, [pw];
    ld.param.u64 %rd3, [pout];
    ld.param.u32 %r1, [pdim];
    ld.param.f32 %f1, [peps];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    shr.u32 %r7, %r3, 5;
    and.b32 %r8, %r3, 31;
    mul.wide.u32 %rd4, %r2, %r1;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd3, %rd4;
{delta_load}{f16_load}
    // Fast path: dim % 4 == 0 && dim <= 2048 -> v4.f32 register-cached (no pass-2 x read).
    and.b32 %r9, %r1, 3;
    setp.eq.u32 %p3, %r9, 0;
    setp.le.u32 %p4, %r1, 2048;
    and.pred %p3, %p3, %p4;
    @!%p3 bra SCALAR_SUM;

    mov.f32 %f2, 0f00000000;
    shl.b32 %r4, %r3, 2;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra V4_C1;
    mul.wide.u32 %rd7, %r4, 4;
{c0_load}
    fma.rn.f32 %f2, %fx0, %fx0, %f2;
    fma.rn.f32 %f2, %fx1, %fx1, %f2;
    fma.rn.f32 %f2, %fx2, %fx2, %f2;
    fma.rn.f32 %f2, %fx3, %fx3, %f2;
V4_C1:
    add.u32 %r9, %r4, 1024;
    setp.ge.u32 %p2, %r9, %r1;
    @%p2 bra SUM_DONE;
    mul.wide.u32 %rd7, %r9, 4;
{c1_load}
    fma.rn.f32 %f2, %fx4, %fx4, %f2;
    fma.rn.f32 %f2, %fx5, %fx5, %f2;
    fma.rn.f32 %f2, %fx6, %fx6, %f2;
    fma.rn.f32 %f2, %fx7, %fx7, %f2;
    bra SUM_DONE;

SCALAR_SUM:
    mov.f32 %f2, 0f00000000;
    mov.u32 %r4, %r3;
SUM_LOOP:
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra SUM_DONE;
    mul.wide.u32 %rd7, %r4, 4;
    add.u64 %rd8, %rd5, %rd7;
{s_sum_body}
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r4, %r4, 256;
    bra SUM_LOOP;

SUM_DONE:
    mov.b32 %r5, %f2;
    shfl.sync.down.b32 %r6, %r5, 16, 31, -1;
    mov.b32 %f3, %r6;
    add.f32 %f2, %f2, %f3;
    mov.b32 %r5, %f2;
    shfl.sync.down.b32 %r6, %r5, 8, 31, -1;
    mov.b32 %f3, %r6;
    add.f32 %f2, %f2, %f3;
    mov.b32 %r5, %f2;
    shfl.sync.down.b32 %r6, %r5, 4, 31, -1;
    mov.b32 %f3, %r6;
    add.f32 %f2, %f2, %f3;
    mov.b32 %r5, %f2;
    shfl.sync.down.b32 %r6, %r5, 2, 31, -1;
    mov.b32 %f3, %r6;
    add.f32 %f2, %f2, %f3;
    mov.b32 %r5, %f2;
    shfl.sync.down.b32 %r6, %r5, 1, 31, -1;
    mov.b32 %f3, %r6;
    add.f32 %f2, %f2, %f3;

    cvta.shared.u64 %rd12, smem;
    setp.eq.u32 %p1, %r8, 0;
    @!%p1 bra SKIP_SMEM_ST;
    mul.wide.u32 %rd7, %r7, 4;
    add.u64 %rd8, %rd12, %rd7;
    st.f32 [%rd8], %f2;
SKIP_SMEM_ST:
    bar.sync 0;

    setp.eq.u32 %p1, %r7, 0;
    @!%p1 bra SKIP_REDUCE;
    setp.lt.u32 %p2, %r8, 8;
    mov.f32 %f2, 0f00000000;
    @!%p2 bra SKIP_SMEM_LD;
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd8, %rd12, %rd7;
    ld.f32 %f2, [%rd8];
SKIP_SMEM_LD:
    mov.b32 %r5, %f2;
    shfl.sync.down.b32 %r6, %r5, 4, 31, -1;
    mov.b32 %f3, %r6;
    add.f32 %f2, %f2, %f3;
    mov.b32 %r5, %f2;
    shfl.sync.down.b32 %r6, %r5, 2, 31, -1;
    mov.b32 %f3, %r6;
    add.f32 %f2, %f2, %f3;
    mov.b32 %r5, %f2;
    shfl.sync.down.b32 %r6, %r5, 1, 31, -1;
    mov.b32 %f3, %r6;
    add.f32 %f2, %f2, %f3;
    setp.eq.u32 %p2, %r8, 0;
    @!%p2 bra SKIP_INV;
    cvt.rn.f32.u32 %f4, %r1;
    div.rn.f32 %f4, %f2, %f4;
    add.f32 %f4, %f4, %f1;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f5, 0f3F800000, %f4;
    st.f32 [%rd12], %f5;
SKIP_INV:
SKIP_REDUCE:
    bar.sync 0;
    ld.f32 %f5, [%rd12];

    @!%p3 bra SCALAR_OUT;
    shl.b32 %r4, %r3, 2;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra DONE;
    mul.wide.u32 %rd7, %r4, 4;
    add.u64 %rd9, %rd2, %rd7;
    ld.global.v4.f32 {{%fw0, %fw1, %fw2, %fw3}}, [%rd9];
    mul.f32 %fo0, %fx0, %f5;
    mul.f32 %fo1, %fx1, %f5;
    mul.f32 %fo2, %fx2, %f5;
    mul.f32 %fo3, %fx3, %f5;
    mul.f32 %fo0, %fo0, %fw0;
    mul.f32 %fo1, %fo1, %fw1;
    mul.f32 %fo2, %fo2, %fw2;
    mul.f32 %fo3, %fo3, %fw3;
    add.u64 %rd8, %rd6, %rd7;
    st.global.v4.f32 [%rd8], {{%fo0, %fo1, %fo2, %fo3}};
{c0_f16}
    add.u32 %r6, %r4, 1024;
    setp.ge.u32 %p2, %r6, %r1;
    @%p2 bra DONE;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd9, %rd2, %rd7;
    ld.global.v4.f32 {{%fw0, %fw1, %fw2, %fw3}}, [%rd9];
    mul.f32 %fo0, %fx4, %f5;
    mul.f32 %fo1, %fx5, %f5;
    mul.f32 %fo2, %fx6, %f5;
    mul.f32 %fo3, %fx7, %f5;
    mul.f32 %fo0, %fo0, %fw0;
    mul.f32 %fo1, %fo1, %fw1;
    mul.f32 %fo2, %fo2, %fw2;
    mul.f32 %fo3, %fo3, %fw3;
    add.u64 %rd8, %rd6, %rd7;
    st.global.v4.f32 [%rd8], {{%fo0, %fo1, %fo2, %fo3}};
{c1_f16}
    bra DONE;

SCALAR_OUT:
    mov.u32 %r4, %r3;
OUT_LOOP:
    setp.ge.u32 %p2, %r4, %r1;
    @%p2 bra DONE;
    mul.wide.u32 %rd7, %r4, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.global.f32 %f6, [%rd8];
    add.u64 %rd9, %rd2, %rd7;
    ld.global.f32 %f7, [%rd9];
    mul.f32 %f6, %f6, %f5;
    mul.f32 %f6, %f6, %f7;
    add.u64 %rd8, %rd6, %rd7;
    st.global.f32 [%rd8], %f6;
{s_out_f16}
    add.u32 %r4, %r4, 256;
    bra OUT_LOOP;
DONE:
    ret;
}}
"#
    )
}

/// PTX for fused `rmsnorm` (optionally with in-place residual `x += delta`) writing both
/// `f32` `out` and `f16` `out_f16`. Grid is `n` blocks of 256 threads (32 bytes dynamic smem).
fn norm_f16_ptx(with_add: bool) -> String {
    norm_ptx_v4(with_add, true)
}

/// PTX for fused `rmsnorm` writing both `f32` `out` and `f16` `out_f16`.
pub fn ptx_rmsnorm_f16() -> String {
    norm_f16_ptx(false)
}

/// PTX for fused `add_rmsnorm` writing both `f32` `out` and `f16` `out_f16`.
pub fn ptx_add_rmsnorm_f16() -> String {
    norm_f16_ptx(true)
}

/// PTX for in-place `rope(x, inv_freq, n_heads, head_dim, n_rot, pos0, mscale, halves)`.
/// Grid is `n * n_heads` warps; `halves != 0` rotates `(i, i + n_rot/2)`, else `(2*i, 2*i+1)`.
/// Reduces `pos * inv_freq` modulo `2*pi` in `f64` before `cos.approx.f32`/`sin.approx.f32`
/// so large context positions stay accurate.
pub fn ptx_rope() -> String {
    rope_ptx(false)
}

/// PTX for in-place `rope` reading `pos0` from a 4-byte device scalar (`*pdpos`),
/// safe to capture once and replay with changing token positions.
pub fn ptx_rope_dpos() -> String {
    rope_ptx(true)
}

fn rope_ptx(dpos: bool) -> String {
    let cw_inv_2pi = f32_hex(1.0f32 / std::f32::consts::TAU);
    let neg_tau = -std::f64::consts::TAU;
    let neg_tau_hi = neg_tau as f32;
    let neg_tau_lo = (neg_tau - neg_tau_hi as f64) as f32;
    let cw_neg_2pi_hi = f32_hex(neg_tau_hi);
    let cw_neg_2pi_lo = f32_hex(neg_tau_lo);
    let entry = if dpos { "rope_dpos" } else { "rope" };
    let pos_param = if dpos { ".param .u64 pdpos" } else { ".param .u32 ppos0" };
    let pos_load = if dpos { "ld.param.u64 %rd8, [pdpos];\n    ld.global.u32 %r4, [%rd8];" } else { "ld.param.u32 %r4, [ppos0];" };
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry {entry}(
    .param .u64 px,
    .param .u64 pinv,
    .param .u32 pn_heads,
    .param .u32 phead_dim,
    .param .u32 pn_rot,
    {pos_param},
    .param .f32 pmscale,
    .param .u32 phalves
)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [px];
    ld.param.u64 %rd2, [pinv];
    ld.param.u32 %r1, [pn_heads];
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

    mul.wide.u32 %rd3, %r6, %r2;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd1, %rd3;

    mov.u32 %r10, %r7;
LOOP:
    setp.ge.u32 %p1, %r10, %r9;
    @%p1 bra DONE;
    mul.wide.u32 %rd4, %r10, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f3, [%rd5];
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

    mul.wide.u32 %rd6, %r11, 4;
    add.u64 %rd6, %rd3, %rd6;
    mul.wide.u32 %rd7, %r12, 4;
    add.u64 %rd7, %rd3, %rd7;
    ld.global.f32 %f7, [%rd6];
    ld.global.f32 %f8, [%rd7];
    mul.f32 %f9, %f7, %f5;
    mul.f32 %f10, %f8, %f6;
    sub.f32 %f11, %f9, %f10;
    mul.f32 %f9, %f7, %f6;
    mul.f32 %f10, %f8, %f5;
    add.f32 %f12, %f9, %f10;
    st.global.f32 [%rd6], %f11;
    st.global.f32 [%rd7], %f12;

    add.u32 %r10, %r10, 32;
    bra LOOP;
DONE:
    ret;
}}
"#
    )
}

/// PTX for `swiglu(gate, up, out, count)`: `silu(gate[i]) * up[i]` using `ex2.approx.f32`.
pub fn ptx_swiglu() -> String {
    let neg_log2e = f32_hex(-std::f32::consts::LOG2_E);
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry swiglu(
    .param .u64 pg,
    .param .u64 pu,
    .param .u64 pout,
    .param .u32 pcount
)
{{
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r4;
    ld.param.u32 %r3, [pcount];
    setp.ge.u32 %p1, %r1, %r3;
    @%p1 bra DONE;

    mul.wide.u32 %rd4, %r1, 4;
    ld.param.u64 %rd1, [pg];
    add.u64 %rd1, %rd1, %rd4;
    ld.global.f32 %f1, [%rd1];
    ld.param.u64 %rd2, [pu];
    add.u64 %rd2, %rd2, %rd4;
    ld.global.f32 %f2, [%rd2];

    mul.f32 %f3, %f1, {neg_log2e};
    ex2.approx.f32 %f3, %f3;
    add.f32 %f3, %f3, 0f3F800000;
    div.rn.f32 %f4, %f1, %f3;
    mul.f32 %f5, %f4, %f2;

    ld.param.u64 %rd3, [pout];
    add.u64 %rd3, %rd3, %rd4;
    st.global.f32 [%rd3], %f5;
DONE:
    ret;
}}
"#
    )
}

/// PTX for `geglu(gate, up, out, count)`: tanh-form GeLU via `x * sigmoid(2*sqrt(2/pi)*(x+0.044715*x^3))`.
/// Uses `ex2.approx.f32` only (no `tanh.approx.f32`), so it runs on `sm_52`.
pub fn ptx_geglu() -> String {
    let c3 = f32_hex(0.044_715_f32);
    let neg_k = f32_hex(-2.0_f32 * (2.0_f32 / std::f32::consts::PI).sqrt() * std::f32::consts::LOG2_E);
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry geglu(
    .param .u64 pg,
    .param .u64 pu,
    .param .u64 pout,
    .param .u32 pcount
)
{{
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<8>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r4;
    ld.param.u32 %r3, [pcount];
    setp.ge.u32 %p1, %r1, %r3;
    @%p1 bra DONE;

    mul.wide.u32 %rd4, %r1, 4;
    ld.param.u64 %rd1, [pg];
    add.u64 %rd1, %rd1, %rd4;
    ld.global.f32 %f1, [%rd1];
    ld.param.u64 %rd2, [pu];
    add.u64 %rd2, %rd2, %rd4;
    ld.global.f32 %f2, [%rd2];

    mul.f32 %f3, %f1, %f1;
    mul.f32 %f3, %f3, %f1;
    fma.rn.f32 %f4, %f3, {c3}, %f1;
    mul.f32 %f4, %f4, {neg_k};
    ex2.approx.f32 %f5, %f4;
    add.f32 %f5, %f5, 0f3F800000;
    div.rn.f32 %f6, %f1, %f5;
    mul.f32 %f7, %f6, %f2;

    ld.param.u64 %rd3, [pout];
    add.u64 %rd3, %rd3, %rd4;
    st.global.f32 [%rd3], %f7;
DONE:
    ret;
}}
"#
    )
}

/// PTX for vectorized fused `swiglu_f16(gate, up, out_f16, count)` or `geglu_f16(...)`.
/// Uses `ld.global.v4.f32`, `rcp.approx.f32`, `cvt.rn.f16.f32`, and `st.global.v2.b32`
/// (`sm_52`-safe) with a scalar tail for non-multiple-of-4 `count`.
fn glu_f16_ptx(gelu: bool) -> String {
    let entry = if gelu { "geglu_f16" } else { "swiglu_f16" };
    let neg_log2e = f32_hex(-std::f32::consts::LOG2_E);
    let c3 = f32_hex(0.044_715_f32);
    let neg_k = f32_hex(-2.0_f32 * (2.0_f32 / std::f32::consts::PI).sqrt() * std::f32::consts::LOG2_E);
    let act_elem = |g: &str, u: &str, o: &str| {
        if gelu {
            format!(
                "    mul.f32 %ft0, {g}, {g};\n\
                 mul.f32 %ft0, %ft0, {g};\n\
                 fma.rn.f32 %ft1, %ft0, {c3}, {g};\n\
                 mul.f32 %ft1, %ft1, {neg_k};\n\
                 ex2.approx.f32 %ft2, %ft1;\n\
                 add.f32 %ft2, %ft2, 0f3F800000;\n\
                 rcp.approx.f32 %ft2, %ft2;\n\
                 mul.f32 %ft2, {g}, %ft2;\n\
                 mul.f32 {o}, %ft2, {u};"
            )
        } else {
            format!(
                "    mul.f32 %ft0, {g}, {neg_log2e};\n\
                 ex2.approx.f32 %ft0, %ft0;\n\
                 add.f32 %ft0, %ft0, 0f3F800000;\n\
                 rcp.approx.f32 %ft0, %ft0;\n\
                 mul.f32 %ft0, {g}, %ft0;\n\
                 mul.f32 {o}, %ft0, {u};"
            )
        }
    };
    let a0 = act_elem("%fg0", "%fu0", "%fo0");
    let a1 = act_elem("%fg1", "%fu1", "%fo1");
    let a2 = act_elem("%fg2", "%fu2", "%fo2");
    let a3 = act_elem("%fg3", "%fu3", "%fo3");
    let at = act_elem("%fg0", "%fu0", "%fo0");
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry {entry}(
    .param .u64 pg,
    .param .u64 pu,
    .param .u64 pout,
    .param .u32 pcount
)
{{
    .reg .pred %p<3>;
    .reg .b16 %h<4>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<7>;
    .reg .f32 %fg<4>, %fu<4>, %fo<4>, %ft<3>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r4;
    shl.b32 %r1, %r1, 2;
    ld.param.u32 %r3, [pcount];
    setp.ge.u32 %p1, %r1, %r3;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [pg];
    ld.param.u64 %rd2, [pu];
    ld.param.u64 %rd3, [pout];

    add.u32 %r5, %r1, 4;
    setp.gt.u32 %p2, %r5, %r3;
    @%p2 bra TAIL;

    mul.wide.u32 %rd4, %r1, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    ld.global.cs.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd5];
    ld.global.cs.v4.f32 {{%fu0, %fu1, %fu2, %fu3}}, [%rd6];

{a0}
{a1}
{a2}
{a3}

    cvt.rn.f16.f32 %h0, %fo0;
    cvt.rn.f16.f32 %h1, %fo1;
    cvt.rn.f16.f32 %h2, %fo2;
    cvt.rn.f16.f32 %h3, %fo3;
    mov.b32 %r6, {{%h0, %h1}};
    mov.b32 %r7, {{%h2, %h3}};
    mul.wide.u32 %rd4, %r1, 2;
    add.u64 %rd5, %rd3, %rd4;
    st.global.v2.b32 [%rd5], {{%r6, %r7}};
    bra DONE;

TAIL:
    setp.ge.u32 %p1, %r1, %r3;
    @%p1 bra DONE;
    mul.wide.u32 %rd4, %r1, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    ld.global.f32 %fg0, [%rd5];
    ld.global.f32 %fu0, [%rd6];
{at}
    cvt.rn.f16.f32 %h0, %fo0;
    mul.wide.u32 %rd4, %r1, 2;
    add.u64 %rd5, %rd3, %rd4;
    st.global.u16 [%rd5], %h0;
    add.u32 %r1, %r1, 1;
    bra TAIL;

DONE:
    ret;
}}
"#
    )
}

/// PTX for vectorized fused `swiglu` writing `f16` directly.
pub fn ptx_swiglu_f16() -> String {
    glu_f16_ptx(false)
}

/// PTX for vectorized fused `geglu` writing `f16` directly.
pub fn ptx_geglu_f16() -> String {
    glu_f16_ptx(true)
}

/// PTX for elementwise residual `add(a, b, out, count)`.
pub fn ptx_add() -> String {
    r#".version 7.0
.target sm_52
.address_size 64

.visible .entry add(
    .param .u64 pa,
    .param .u64 pb,
    .param .u64 pout,
    .param .u32 pcount
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r4;
    ld.param.u32 %r3, [pcount];
    setp.ge.u32 %p1, %r1, %r3;
    @%p1 bra DONE;

    mul.wide.u32 %rd4, %r1, 4;
    ld.param.u64 %rd1, [pa];
    add.u64 %rd1, %rd1, %rd4;
    ld.global.f32 %f1, [%rd1];
    ld.param.u64 %rd2, [pb];
    add.u64 %rd2, %rd2, %rd4;
    ld.global.f32 %f2, [%rd2];
    add.f32 %f3, %f1, %f2;
    ld.param.u64 %rd3, [pout];
    add.u64 %rd3, %rd3, %rd4;
    st.global.f32 [%rd3], %f3;
DONE:
    ret;
}
"#
    .to_string()
}

/// PTX for elementwise `scale(x, out, factor, count)`.
pub fn ptx_scale() -> String {
    r#".version 7.0
.target sm_52
.address_size 64

.visible .entry scale(
    .param .u64 px,
    .param .u64 pout,
    .param .f32 pfactor,
    .param .u32 pcount
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<4>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r4;
    ld.param.u32 %r3, [pcount];
    setp.ge.u32 %p1, %r1, %r3;
    @%p1 bra DONE;

    mul.wide.u32 %rd3, %r1, 4;
    ld.param.u64 %rd1, [px];
    add.u64 %rd1, %rd1, %rd3;
    ld.global.f32 %f1, [%rd1];
    ld.param.f32 %f2, [pfactor];
    mul.f32 %f3, %f1, %f2;
    ld.param.u64 %rd2, [pout];
    add.u64 %rd2, %rd2, %rd3;
    st.global.f32 [%rd2], %f3;
DONE:
    ret;
}
"#
    .to_string()
}

/// Compiled elementwise kernels bound to a CUDA context.
pub struct Ops {
    api: Arc<GraphApi>,
    rmsnorm: *mut c_void,
    add_rmsnorm: *mut c_void,
    rmsnorm_f16: *mut c_void,
    add_rmsnorm_f16: *mut c_void,
    rope: *mut c_void,
    rope_dpos: *mut c_void,
    swiglu: *mut c_void,
    geglu: *mut c_void,
    swiglu_f16: *mut c_void,
    geglu_f16: *mut c_void,
    add: *mut c_void,
    scale: *mut c_void,
}

// SAFETY: driver function handles are immutable once loaded on the context.
unsafe impl Send for Ops {}
unsafe impl Sync for Ops {}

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

impl Ops {
    /// Compiles all elementwise kernels on the current context.
    ///
    /// # Safety
    /// A valid CUDA context must be current on the calling thread.
    pub unsafe fn new(api: Arc<GraphApi>) -> Result<Ops, String> {
        Ok(Ops {
            rmsnorm: compile(&api, &ptx_rmsnorm(), "rmsnorm")?,
            add_rmsnorm: compile(&api, &ptx_add_rmsnorm(), "add_rmsnorm")?,
            rmsnorm_f16: compile(&api, &ptx_rmsnorm_f16(), "rmsnorm_f16")?,
            add_rmsnorm_f16: compile(&api, &ptx_add_rmsnorm_f16(), "add_rmsnorm_f16")?,
            rope: compile(&api, &ptx_rope(), "rope")?,
            rope_dpos: compile(&api, &ptx_rope_dpos(), "rope_dpos")?,
            swiglu: compile(&api, &ptx_swiglu(), "swiglu")?,
            geglu: compile(&api, &ptx_geglu(), "geglu")?,
            swiglu_f16: compile(&api, &ptx_swiglu_f16(), "swiglu_f16")?,
            geglu_f16: compile(&api, &ptx_geglu_f16(), "geglu_f16")?,
            add: compile(&api, &ptx_add(), "add")?,
            scale: compile(&api, &ptx_scale(), "scale")?,
            api,
        })
    }

    /// Launches `rmsnorm` over `n` rows of length `dim`.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `n * dim` (`x`, `out`) and `dim` (`w`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rmsnorm(
        &self,
        stream: &Stream,
        x: DevPtr,
        w: DevPtr,
        out: DevPtr,
        dim: u32,
        eps: f32,
        n: u32,
    ) -> Result<(), String> {
        let (mut x, mut w, mut out, mut dim, mut eps) = (x, w, out, dim, eps);
        let mut params: [*mut c_void; 5] = [
            std::ptr::from_mut(&mut x).cast(),
            std::ptr::from_mut(&mut w).cast(),
            std::ptr::from_mut(&mut out).cast(),
            std::ptr::from_mut(&mut dim).cast(),
            std::ptr::from_mut(&mut eps).cast(),
        ];
        if (self.api.launch)(self.rmsnorm, n, 1, 1, 256, 1, 1, 32, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("rmsnorm launch failed".into());
        }
        Ok(())
    }

    /// Launches fused `x += delta; out = rmsnorm(x, w, eps)` over `n` rows of length `dim`.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `n * dim` (`x`, `delta`, `out`) and `dim` (`w`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_add_rmsnorm(
        &self,
        stream: &Stream,
        x: DevPtr,
        delta: DevPtr,
        w: DevPtr,
        out: DevPtr,
        dim: u32,
        eps: f32,
        n: u32,
    ) -> Result<(), String> {
        let (mut x, mut delta, mut w, mut out, mut dim, mut eps) = (x, delta, w, out, dim, eps);
        let mut params: [*mut c_void; 6] = [
            std::ptr::from_mut(&mut x).cast(),
            std::ptr::from_mut(&mut delta).cast(),
            std::ptr::from_mut(&mut w).cast(),
            std::ptr::from_mut(&mut out).cast(),
            std::ptr::from_mut(&mut dim).cast(),
            std::ptr::from_mut(&mut eps).cast(),
        ];
        if (self.api.launch)(self.add_rmsnorm, n, 1, 1, 256, 1, 1, 32, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("add_rmsnorm launch failed".into());
        }
        Ok(())
    }

    /// Launches fused `rmsnorm` writing both `f32` `out` and `f16` `out_f16`.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `n * dim` (`x`, `out`, `out_f16`) and `dim` (`w`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rmsnorm_f16(
        &self,
        stream: &Stream,
        x: DevPtr,
        w: DevPtr,
        out: DevPtr,
        out_f16: DevPtr,
        dim: u32,
        eps: f32,
        n: u32,
    ) -> Result<(), String> {
        let (mut x, mut w, mut out, mut out_f16, mut dim, mut eps) = (x, w, out, out_f16, dim, eps);
        let mut params: [*mut c_void; 6] = [
            std::ptr::from_mut(&mut x).cast(),
            std::ptr::from_mut(&mut w).cast(),
            std::ptr::from_mut(&mut out).cast(),
            std::ptr::from_mut(&mut out_f16).cast(),
            std::ptr::from_mut(&mut dim).cast(),
            std::ptr::from_mut(&mut eps).cast(),
        ];
        if (self.api.launch)(self.rmsnorm_f16, n, 1, 1, 256, 1, 1, 32, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("rmsnorm_f16 launch failed".into());
        }
        Ok(())
    }

    /// Launches fused `x += delta; out = rmsnorm(x, w, eps)` writing both `f32` `out` and `f16` `out_f16`.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `n * dim` (`x`, `delta`, `out`, `out_f16`) and `dim` (`w`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_add_rmsnorm_f16(
        &self,
        stream: &Stream,
        x: DevPtr,
        delta: DevPtr,
        w: DevPtr,
        out: DevPtr,
        out_f16: DevPtr,
        dim: u32,
        eps: f32,
        n: u32,
    ) -> Result<(), String> {
        let (mut x, mut delta, mut w, mut out, mut out_f16, mut dim, mut eps) = (x, delta, w, out, out_f16, dim, eps);
        let mut params: [*mut c_void; 7] = [
            std::ptr::from_mut(&mut x).cast(),
            std::ptr::from_mut(&mut delta).cast(),
            std::ptr::from_mut(&mut w).cast(),
            std::ptr::from_mut(&mut out).cast(),
            std::ptr::from_mut(&mut out_f16).cast(),
            std::ptr::from_mut(&mut dim).cast(),
            std::ptr::from_mut(&mut eps).cast(),
        ];
        if (self.api.launch)(self.add_rmsnorm_f16, n, 1, 1, 256, 1, 1, 32, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("add_rmsnorm_f16 launch failed".into());
        }
        Ok(())
    }

    /// Launches in-place `rope` over `n` tokens and `n_heads` heads.
    ///
    /// # Safety
    /// `x` must hold `n * n_heads * head_dim` floats; `inv_freq` must hold `n_rot / 2` floats.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rope(
        &self,
        stream: &Stream,
        x: DevPtr,
        inv_freq: DevPtr,
        n_heads: u32,
        head_dim: u32,
        n_rot: u32,
        pos0: u32,
        mscale: f32,
        halves: bool,
        n: u32,
    ) -> Result<(), String> {
        let (mut x, mut inv_freq, mut n_heads, mut head_dim, mut n_rot, mut pos0, mut mscale) =
            (x, inv_freq, n_heads, head_dim, n_rot, pos0, mscale);
        let mut halves: u32 = if halves { 1 } else { 0 };
        let grid = n.saturating_mul(n_heads);
        let mut params: [*mut c_void; 8] = [
            std::ptr::from_mut(&mut x).cast(),
            std::ptr::from_mut(&mut inv_freq).cast(),
            std::ptr::from_mut(&mut n_heads).cast(),
            std::ptr::from_mut(&mut head_dim).cast(),
            std::ptr::from_mut(&mut n_rot).cast(),
            std::ptr::from_mut(&mut pos0).cast(),
            std::ptr::from_mut(&mut mscale).cast(),
            std::ptr::from_mut(&mut halves).cast(),
        ];
        if (self.api.launch)(self.rope, grid, 1, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("rope launch failed".into());
        }
        Ok(())
    }

    /// Launches in-place `rope_dpos` reading `pos0` from device pointer `d_pos`.
    ///
    /// # Safety
    /// `d_pos` must point to a valid 4-byte `u32` in device memory.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rope_dpos(
        &self,
        stream: &Stream,
        x: DevPtr,
        inv_freq: DevPtr,
        n_heads: u32,
        head_dim: u32,
        n_rot: u32,
        d_pos: DevPtr,
        mscale: f32,
        halves: bool,
        n: u32,
    ) -> Result<(), String> {
        let (mut x, mut inv_freq, mut n_heads, mut head_dim, mut n_rot, mut d_pos, mut mscale) =
            (x, inv_freq, n_heads, head_dim, n_rot, d_pos, mscale);
        let mut halves: u32 = if halves { 1 } else { 0 };
        let grid = n.saturating_mul(n_heads);
        let mut params: [*mut c_void; 8] = [
            std::ptr::from_mut(&mut x).cast(),
            std::ptr::from_mut(&mut inv_freq).cast(),
            std::ptr::from_mut(&mut n_heads).cast(),
            std::ptr::from_mut(&mut head_dim).cast(),
            std::ptr::from_mut(&mut n_rot).cast(),
            std::ptr::from_mut(&mut d_pos).cast(),
            std::ptr::from_mut(&mut mscale).cast(),
            std::ptr::from_mut(&mut halves).cast(),
        ];
        if (self.api.launch)(self.rope_dpos, grid, 1, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("rope_dpos launch failed".into());
        }
        Ok(())
    }

    /// Launches `swiglu` or `geglu` over `count` floats.
    ///
    /// # Safety
    /// Device pointers must hold at least `count` floats.
    pub unsafe fn launch_glu(&self, stream: &Stream, gelu: bool, gate: DevPtr, up: DevPtr, out: DevPtr, count: u32) -> Result<(), String> {
        let func = if gelu { self.geglu } else { self.swiglu };
        let (mut gate, mut up, mut out, mut count) = (gate, up, out, count);
        let mut params: [*mut c_void; 4] = [
            std::ptr::from_mut(&mut gate).cast(),
            std::ptr::from_mut(&mut up).cast(),
            std::ptr::from_mut(&mut out).cast(),
            std::ptr::from_mut(&mut count).cast(),
        ];
        let grid: c_uint = count.div_ceil(256).max(1);
        if (self.api.launch)(func, grid, 1, 1, 256, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("glu launch failed".into());
        }
        Ok(())
    }

    /// Launches vectorized fused `swiglu_f16` or `geglu_f16`, writing `count` `f16` values directly.
    ///
    /// # Safety
    /// `gate`/`up` must hold at least `count` floats (16-byte aligned for the vectorized fast path);
    /// `out_f16` must hold at least `count` `f16` values (8-byte aligned).
    pub unsafe fn launch_glu_f16(
        &self,
        stream: &Stream,
        gelu: bool,
        gate: DevPtr,
        up: DevPtr,
        out_f16: DevPtr,
        count: u32,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let func = if gelu { self.geglu_f16 } else { self.swiglu_f16 };
        let (mut gate, mut up, mut out_f16, mut count) = (gate, up, out_f16, count);
        let mut params: [*mut c_void; 4] = [
            std::ptr::from_mut(&mut gate).cast(),
            std::ptr::from_mut(&mut up).cast(),
            std::ptr::from_mut(&mut out_f16).cast(),
            std::ptr::from_mut(&mut count).cast(),
        ];
        let grid: c_uint = count.div_ceil(4).div_ceil(256).max(1);
        if (self.api.launch)(func, grid, 1, 1, 256, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("glu_f16 launch failed".into());
        }
        Ok(())
    }

    /// Launches residual `add` over `count` floats.
    ///
    /// # Safety
    /// Device pointers must hold at least `count` floats.
    pub unsafe fn launch_add(&self, stream: &Stream, a: DevPtr, b: DevPtr, out: DevPtr, count: u32) -> Result<(), String> {
        let (mut a, mut b, mut out, mut count) = (a, b, out, count);
        let mut params: [*mut c_void; 4] = [
            std::ptr::from_mut(&mut a).cast(),
            std::ptr::from_mut(&mut b).cast(),
            std::ptr::from_mut(&mut out).cast(),
            std::ptr::from_mut(&mut count).cast(),
        ];
        let grid: c_uint = count.div_ceil(256).max(1);
        if (self.api.launch)(self.add, grid, 1, 1, 256, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("add launch failed".into());
        }
        Ok(())
    }

    /// Launches `scale` over `count` floats.
    ///
    /// # Safety
    /// Device pointers must hold at least `count` floats.
    pub unsafe fn launch_scale(&self, stream: &Stream, x: DevPtr, out: DevPtr, factor: f32, count: u32) -> Result<(), String> {
        let (mut x, mut out, mut factor, mut count) = (x, out, factor, count);
        let mut params: [*mut c_void; 4] = [
            std::ptr::from_mut(&mut x).cast(),
            std::ptr::from_mut(&mut out).cast(),
            std::ptr::from_mut(&mut factor).cast(),
            std::ptr::from_mut(&mut count).cast(),
        ];
        let grid: c_uint = count.div_ceil(256).max(1);
        if (self.api.launch)(self.scale, grid, 1, 1, 256, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("scale launch failed".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::buf::DevPool;
    use super::*;

    fn check_ptx_common(name: &str, src: &str) {
        assert!(src.contains(".version 7.0"), "{name}: missing .version 7.0");
        assert!(src.contains(".target sm_52"), "{name}: missing .target sm_52");
        assert!(src.contains(&format!(".visible .entry {name}(")), "{name}: missing entry");
        assert!(!src.contains("tanh.approx"), "{name}: tanh.approx is not sm_52-safe");
        assert!(!src.contains("bf16"), "{name}: bf16 is not sm_52-safe");
        let opens = src.bytes().filter(|&b| b == b'{').count();
        let closes = src.bytes().filter(|&b| b == b'}').count();
        assert_eq!(opens, closes, "{name}: unbalanced braces");
    }

    #[test]
    fn emitted_ptx_is_sm52_well_formed() {
        check_ptx_common("rmsnorm", &ptx_rmsnorm());
        check_ptx_common("rope", &ptx_rope());
        check_ptx_common("swiglu", &ptx_swiglu());
        check_ptx_common("geglu", &ptx_geglu());
        check_ptx_common("swiglu_f16", &ptx_swiglu_f16());
        check_ptx_common("geglu_f16", &ptx_geglu_f16());
        check_ptx_common("rmsnorm_f16", &ptx_rmsnorm_f16());
        check_ptx_common("add_rmsnorm_f16", &ptx_add_rmsnorm_f16());
        for src in [ptx_swiglu_f16(), ptx_geglu_f16(), ptx_rmsnorm_f16(), ptx_add_rmsnorm_f16()] {
            assert!(!src.contains("{{") && !src.contains("}}"));
            assert!(!src.contains("shfl.sync.down.b32 %f"));
        }
        check_ptx_common("add", &ptx_add());
        check_ptx_common("scale", &ptx_scale());
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    #[test]
    fn cuda_gpu_ops_match_cpu_reference() {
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
                let ops = Ops::new(api.clone()).unwrap();
                let mut seed = 17u64;
                for n in [1usize, 3, 8, 19] {
                    // RMSNorm with odd width 37.
                    let dim = 37usize;
                    let x: Vec<f32> = (0..n * dim).map(|_| lcg(&mut seed)).collect();
                    let w: Vec<f32> = (0..dim).map(|_| lcg(&mut seed)).collect();
                    let eps = 1e-5f32;
                    let dx = pool.alloc(x.len() * 4).unwrap();
                    let dw = pool.alloc(w.len() * 4).unwrap();
                    let dout = pool.alloc(x.len() * 4).unwrap();
                    stream.htod_async(dx, bytemuck_cast(&x)).unwrap();
                    stream.htod_async(dw, bytemuck_cast(&w)).unwrap();
                    ops.launch_rmsnorm(&stream, dx, dw, dout, dim as u32, eps, n as u32).unwrap();
                    let mut got = vec![0f32; x.len()];
                    stream.dtoh_async(bytemuck_cast_mut(&mut got), dout).unwrap();
                    stream.sync().unwrap();
                    for r in 0..n {
                        let row = &x[r * dim..(r + 1) * dim];
                        let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
                        let inv = 1.0 / (ms + eps).sqrt();
                        for i in 0..dim {
                            let want = row[i] * inv * w[i];
                            assert!((got[r * dim + i] - want).abs() < 1e-4, "rmsnorm n={n} r={r} i={i}");
                        }
                    }

                    // SwiGLU and GeGLU.
                    let cnt = n * dim;
                    let g: Vec<f32> = (0..cnt).map(|_| lcg(&mut seed)).collect();
                    let u: Vec<f32> = (0..cnt).map(|_| lcg(&mut seed)).collect();
                    let dg = pool.alloc(cnt * 4).unwrap();
                    let du = pool.alloc(cnt * 4).unwrap();
                    stream.htod_async(dg, bytemuck_cast(&g)).unwrap();
                    stream.htod_async(du, bytemuck_cast(&u)).unwrap();
                    for gelu in [false, true] {
                        ops.launch_glu(&stream, gelu, dg, du, dout, cnt as u32).unwrap();
                        stream.dtoh_async(bytemuck_cast_mut(&mut got), dout).unwrap();
                        stream.sync().unwrap();
                        for i in 0..cnt {
                            let gv = g[i];
                            let act = if gelu {
                                let k = (2.0f32 / std::f32::consts::PI).sqrt() * (gv + 0.044_715 * gv * gv * gv);
                                0.5 * gv * (1.0 + k.tanh())
                            } else {
                                gv / (1.0 + (-gv).exp())
                            };
                            let want = act * u[i];
                            assert!((got[i] - want).abs() < 1e-4, "glu({gelu}) n={n} i={i}");
                        }
                    }

                    // RoPE (interleaved and halves).
                    let (n_heads, head_dim, n_rot, pos0, mscale) = (3usize, 12usize, 8usize, 5u32, 1.1f32);
                    let rx: Vec<f32> = (0..n * n_heads * head_dim).map(|_| lcg(&mut seed)).collect();
                    let inv: Vec<f32> = (0..n_rot / 2).map(|i| 10_000f32.powf(-((2 * i) as f32) / n_rot as f32)).collect();
                    let drx = pool.alloc(rx.len() * 4).unwrap();
                    let dinv = pool.alloc(inv.len() * 4).unwrap();
                    stream.htod_async(dinv, bytemuck_cast(&inv)).unwrap();
                    for halves in [false, true] {
                        stream.htod_async(drx, bytemuck_cast(&rx)).unwrap();
                        ops.launch_rope(&stream, drx, dinv, n_heads as u32, head_dim as u32, n_rot as u32, pos0, mscale, halves, n as u32)
                            .unwrap();
                        let mut rgot = vec![0f32; rx.len()];
                        stream.dtoh_async(bytemuck_cast_mut(&mut rgot), drx).unwrap();
                        stream.sync().unwrap();
                        for t in 0..n {
                            let pos = (pos0 as usize + t) as f32;
                            for h in 0..n_heads {
                                let base = (t * n_heads + h) * head_dim;
                                for (i, &freq) in inv.iter().enumerate().take(n_rot / 2) {
                                    let (i0, i1) = if halves { (i, i + n_rot / 2) } else { (2 * i, 2 * i + 1) };
                                    let (a, b) = (rx[base + i0], rx[base + i1]);
                                    let ang = pos * freq;
                                    let (c, s) = (ang.cos() * mscale, ang.sin() * mscale);
                                    assert!((rgot[base + i0] - (a * c - b * s)).abs() < 1e-4);
                                    assert!((rgot[base + i1] - (a * s + b * c)).abs() < 1e-4);
                                }
                                for i in n_rot..head_dim {
                                    assert_eq!(rgot[base + i].to_bits(), rx[base + i].to_bits());
                                }
                            }
                        }
                    }

                    // Add and scale.
                    ops.launch_add(&stream, dg, du, dout, cnt as u32).unwrap();
                    stream.dtoh_async(bytemuck_cast_mut(&mut got), dout).unwrap();
                    stream.sync().unwrap();
                    for i in 0..cnt {
                        assert!((got[i] - (g[i] + u[i])).abs() < 1e-6);
                    }
                    ops.launch_scale(&stream, dg, dout, 0.375, cnt as u32).unwrap();
                    stream.dtoh_async(bytemuck_cast_mut(&mut got), dout).unwrap();
                    stream.sync().unwrap();
                    for i in 0..cnt {
                        assert!((got[i] - g[i] * 0.375).abs() < 1e-6);
                    }

                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn rope_large_pos_matches_cpu() {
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
                let mut pool = DevPool::new(api.clone(), ctx, 1 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let ops = Ops::new(api.clone()).unwrap();
                let mut seed = 100_000u64;
                let (n, n_heads, head_dim, n_rot, pos0, mscale) = (4usize, 2usize, 16usize, 16usize, 100_000u32, 1.0f32);
                let rx: Vec<f32> = (0..n * n_heads * head_dim).map(|_| lcg(&mut seed)).collect();
                let inv: Vec<f32> = (0..n_rot / 2).map(|i| 10_000f32.powf(-((2 * i) as f32) / n_rot as f32)).collect();
                let drx = pool.alloc(rx.len() * 4).unwrap();
                let dinv = pool.alloc(inv.len() * 4).unwrap();
                stream.htod_async(dinv, bytemuck_cast(&inv)).unwrap();
                for halves in [false, true] {
                    stream.htod_async(drx, bytemuck_cast(&rx)).unwrap();
                    ops.launch_rope(&stream, drx, dinv, n_heads as u32, head_dim as u32, n_rot as u32, pos0, mscale, halves, n as u32)
                        .unwrap();
                    let mut rgot = vec![0f32; rx.len()];
                    stream.dtoh_async(bytemuck_cast_mut(&mut rgot), drx).unwrap();
                    stream.sync().unwrap();
                    for t in 0..n {
                        let pos = (pos0 as usize + t) as f64;
                        for h in 0..n_heads {
                            let base = (t * n_heads + h) * head_dim;
                            for (i, &freq) in inv.iter().enumerate().take(n_rot / 2) {
                                let (i0, i1) = if halves { (i, i + n_rot / 2) } else { (2 * i, 2 * i + 1) };
                                let (a, b) = (rx[base + i0], rx[base + i1]);
                                let ang = pos * freq as f64;
                                let (c, s) = (ang.cos() as f32 * mscale, ang.sin() as f32 * mscale);
                                assert!((rgot[base + i0] - (a * c - b * s)).abs() < 1e-4, "halves={halves} t={t} h={h} i={i} c");
                                assert!((rgot[base + i1] - (a * s + b * c)).abs() < 1e-4, "halves={halves} t={t} h={h} i={i} s");
                            }
                        }
                    }
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn add_rmsnorm_ptx_is_well_formed() {
        let src = ptx_add_rmsnorm();
        assert!(src.contains(".version 7.0"));
        assert!(src.contains(".target sm_52"));
        assert!(src.contains(".entry add_rmsnorm("));
        assert!(!src.contains("{{"));
        assert!(!src.contains("}}"));
        assert!(!src.contains("shfl.sync.down.b32 %f"));
        assert!(!src.contains("shfl.sync.idx.b32 %f"));
        assert_eq!(src.bytes().filter(|&b| b == b'{').count(), src.bytes().filter(|&b| b == b'}').count());
    }

    #[test]
    fn cuda_gpu_add_rmsnorm_matches_unfused() {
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
                let mut pool = DevPool::new(api.clone(), ctx, 1 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let ops = Ops::new(api.clone()).unwrap();
                let mut seed = 77u64;
                for (n, dim) in [(1usize, 37usize), (8, 128), (19, 256)] {
                    let x: Vec<f32> = (0..n * dim).map(|_| lcg(&mut seed)).collect();
                    let delta: Vec<f32> = (0..n * dim).map(|_| lcg(&mut seed)).collect();
                    let w: Vec<f32> = (0..dim).map(|_| lcg(&mut seed)).collect();
                    let eps = 1e-5f32;

                    let dx_ref = pool.alloc(x.len() * 4).unwrap();
                    let dx_fus = pool.alloc(x.len() * 4).unwrap();
                    let dd = pool.alloc(delta.len() * 4).unwrap();
                    let dw = pool.alloc(w.len() * 4).unwrap();
                    let do_ref = pool.alloc(x.len() * 4).unwrap();
                    let do_fus = pool.alloc(x.len() * 4).unwrap();
                    stream.htod_async(dx_ref, bytemuck_cast(&x)).unwrap();
                    stream.htod_async(dx_fus, bytemuck_cast(&x)).unwrap();
                    stream.htod_async(dd, bytemuck_cast(&delta)).unwrap();
                    stream.htod_async(dw, bytemuck_cast(&w)).unwrap();

                    ops.launch_add(&stream, dx_ref, dd, dx_ref, (n * dim) as u32).unwrap();
                    ops.launch_rmsnorm(&stream, dx_ref, dw, do_ref, dim as u32, eps, n as u32).unwrap();
                    ops.launch_add_rmsnorm(&stream, dx_fus, dd, dw, do_fus, dim as u32, eps, n as u32).unwrap();

                    let (mut xref, mut xfus, mut oref, mut ofus) =
                        (vec![0f32; x.len()], vec![0f32; x.len()], vec![0f32; x.len()], vec![0f32; x.len()]);
                    stream.dtoh_async(bytemuck_cast_mut(&mut xref), dx_ref).unwrap();
                    stream.dtoh_async(bytemuck_cast_mut(&mut xfus), dx_fus).unwrap();
                    stream.dtoh_async(bytemuck_cast_mut(&mut oref), do_ref).unwrap();
                    stream.dtoh_async(bytemuck_cast_mut(&mut ofus), do_fus).unwrap();
                    stream.sync().unwrap();

                    for i in 0..x.len() {
                        assert!((xref[i] - xfus[i]).abs() < 1e-5, "x n={n} dim={dim} i={i}: {} vs {}", xfus[i], xref[i]);
                        assert!((oref[i] - ofus[i]).abs() < 1e-5, "out n={n} dim={dim} i={i}: {} vs {}", ofus[i], oref[i]);
                    }
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn cuda_gpu_glu_f16_matches_f32_and_handles_tails() {
        let _gpu = crate::gpu_test_lock();
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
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
                let mut pool = DevPool::new(api.clone(), ctx, 1 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let ops = Ops::new(api.clone()).unwrap();
                let mut seed = 9001u64;
                for gelu in [false, true] {
                    for count in [1usize, 3, 4, 7, 255, 1025, 8192] {
                        let g: Vec<f32> = (0..count).map(|_| lcg(&mut seed) * 4.0).collect();
                        let u: Vec<f32> = (0..count).map(|_| lcg(&mut seed) * 4.0).collect();
                        let dg = pool.alloc(count * 4).unwrap();
                        let du = pool.alloc(count * 4).unwrap();
                        let do_f32 = pool.alloc(count * 4).unwrap();
                        let do_f16 = pool.alloc(count * 2).unwrap();
                        stream.htod_async(dg, bytemuck_cast(&g)).unwrap();
                        stream.htod_async(du, bytemuck_cast(&u)).unwrap();
                        ops.launch_glu(&stream, gelu, dg, du, do_f32, count as u32).unwrap();
                        ops.launch_glu_f16(&stream, gelu, dg, du, do_f16, count as u32).unwrap();
                        let mut got_f32 = vec![0f32; count];
                        let mut got_f16_bytes = vec![0u8; count * 2];
                        stream.dtoh_async(bytemuck_cast_mut(&mut got_f32), do_f32).unwrap();
                        stream.dtoh_async(&mut got_f16_bytes, do_f16).unwrap();
                        stream.sync().unwrap();
                        for i in 0..count {
                            let h = u16::from_le_bytes([got_f16_bytes[i * 2], got_f16_bytes[i * 2 + 1]]);
                            let got = f16_to_f32(h);
                            let want = got_f32[i];
                            let tol = 1e-3 + want.abs() * 2e-3;
                            assert!((got - want).abs() <= tol, "gelu={gelu} count={count} i={i}: {got} vs {want}");
                        }
                        pool.reset();
                    }
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn cuda_gpu_norm_f16_matches_f32_and_handles_odd_dims() {
        let _gpu = crate::gpu_test_lock();
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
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
                let mut pool = DevPool::new(api.clone(), ctx, 1 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let ops = Ops::new(api.clone()).unwrap();
                let mut seed = 4242u64;
                for (n, dim) in [(1usize, 37usize), (4, 128), (7, 255), (3, 2048)] {
                    let x: Vec<f32> = (0..n * dim).map(|_| lcg(&mut seed)).collect();
                    let delta: Vec<f32> = (0..n * dim).map(|_| lcg(&mut seed)).collect();
                    let w: Vec<f32> = (0..dim).map(|_| lcg(&mut seed)).collect();
                    let eps = 1e-5f32;
                    let dx_ref = pool.alloc(x.len() * 4).unwrap();
                    let dx_fus = pool.alloc(x.len() * 4).unwrap();
                    let dd = pool.alloc(delta.len() * 4).unwrap();
                    let dw = pool.alloc(w.len() * 4).unwrap();
                    let do_ref = pool.alloc(x.len() * 4).unwrap();
                    let do_fus = pool.alloc(x.len() * 4).unwrap();
                    let do_h = pool.alloc(x.len() * 2).unwrap();

                    // rmsnorm_f16
                    stream.htod_async(dx_ref, bytemuck_cast(&x)).unwrap();
                    stream.htod_async(dx_fus, bytemuck_cast(&x)).unwrap();
                    stream.htod_async(dw, bytemuck_cast(&w)).unwrap();
                    ops.launch_rmsnorm(&stream, dx_ref, dw, do_ref, dim as u32, eps, n as u32).unwrap();
                    ops.launch_rmsnorm_f16(&stream, dx_fus, dw, do_fus, do_h, dim as u32, eps, n as u32).unwrap();
                    let (mut oref, mut ofus, mut oh) = (vec![0f32; x.len()], vec![0f32; x.len()], vec![0u8; x.len() * 2]);
                    stream.dtoh_async(bytemuck_cast_mut(&mut oref), do_ref).unwrap();
                    stream.dtoh_async(bytemuck_cast_mut(&mut ofus), do_fus).unwrap();
                    stream.dtoh_async(&mut oh, do_h).unwrap();
                    stream.sync().unwrap();
                    for i in 0..x.len() {
                        assert!((oref[i] - ofus[i]).abs() < 1e-5, "rmsnorm n={n} dim={dim} i={i}: {} vs {}", ofus[i], oref[i]);
                        let h = u16::from_le_bytes([oh[i * 2], oh[i * 2 + 1]]);
                        let tol = 1e-3 + oref[i].abs() * 2e-3;
                        assert!((f16_to_f32(h) - oref[i]).abs() <= tol, "rmsnorm_f16 n={n} dim={dim} i={i}");
                    }

                    // add_rmsnorm_f16
                    stream.htod_async(dx_ref, bytemuck_cast(&x)).unwrap();
                    stream.htod_async(dx_fus, bytemuck_cast(&x)).unwrap();
                    stream.htod_async(dd, bytemuck_cast(&delta)).unwrap();
                    ops.launch_add_rmsnorm(&stream, dx_ref, dd, dw, do_ref, dim as u32, eps, n as u32).unwrap();
                    ops.launch_add_rmsnorm_f16(&stream, dx_fus, dd, dw, do_fus, do_h, dim as u32, eps, n as u32).unwrap();
                    stream.dtoh_async(bytemuck_cast_mut(&mut oref), do_ref).unwrap();
                    stream.dtoh_async(bytemuck_cast_mut(&mut ofus), do_fus).unwrap();
                    stream.dtoh_async(&mut oh, do_h).unwrap();
                    stream.sync().unwrap();
                    for i in 0..x.len() {
                        assert!((oref[i] - ofus[i]).abs() < 1e-5, "add_rmsnorm n={n} dim={dim} i={i}: {} vs {}", ofus[i], oref[i]);
                        let h = u16::from_le_bytes([oh[i * 2], oh[i * 2 + 1]]);
                        let tol = 1e-3 + oref[i].abs() * 2e-3;
                        assert!((f16_to_f32(h) - oref[i]).abs() <= tol, "add_rmsnorm_f16 n={n} dim={dim} i={i}");
                    }
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn cuda_gpu_rmsnorm_v4_matches_and_benches() {
        let _gpu = crate::gpu_test_lock();
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
        const SCALAR_RMSNORM: &str = r#".version 7.0
.target sm_52
.address_size 64
.visible .entry rmsnorm_old(
    .param .u64 px, .param .u64 pw, .param .u64 pout, .param .u32 pdim, .param .f32 peps
) {
    .reg .pred %p<4>; .reg .b32 %r<10>; .reg .b64 %rd<10>; .reg .f32 %f<10>;
    ld.param.u64 %rd1, [px]; ld.param.u64 %rd2, [pw]; ld.param.u64 %rd3, [pout];
    ld.param.u32 %r1, [pdim]; ld.param.f32 %f1, [peps];
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %tid.x;
    mul.wide.u32 %rd4, %r2, %r1; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4; add.u64 %rd6, %rd3, %rd4;
    mov.f32 %f2, 0f00000000; mov.u32 %r4, %r3;
L1: setp.ge.u32 %p1, %r4, %r1; @%p1 bra D1;
    mul.wide.u32 %rd7, %r4, 4; add.u64 %rd8, %rd5, %rd7;
    ld.global.f32 %f3, [%rd8]; fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r4, %r4, 32; bra L1;
D1: mov.b32 %r5, %f2; shfl.sync.down.b32 %r6, %r5, 16, 31, -1; mov.b32 %f3, %r6; add.f32 %f2, %f2, %f3;
    mov.b32 %r5, %f2; shfl.sync.down.b32 %r6, %r5, 8, 31, -1; mov.b32 %f3, %r6; add.f32 %f2, %f2, %f3;
    mov.b32 %r5, %f2; shfl.sync.down.b32 %r6, %r5, 4, 31, -1; mov.b32 %f3, %r6; add.f32 %f2, %f2, %f3;
    mov.b32 %r5, %f2; shfl.sync.down.b32 %r6, %r5, 2, 31, -1; mov.b32 %f3, %r6; add.f32 %f2, %f2, %f3;
    mov.b32 %r5, %f2; shfl.sync.down.b32 %r6, %r5, 1, 31, -1; mov.b32 %f3, %r6; add.f32 %f2, %f2, %f3;
    mov.b32 %r5, %f2; shfl.sync.idx.b32 %r6, %r5, 0, 31, -1; mov.b32 %f2, %r6;
    cvt.rn.f32.u32 %f4, %r1; div.rn.f32 %f4, %f2, %f4; add.f32 %f4, %f4, %f1;
    sqrt.rn.f32 %f4, %f4; div.rn.f32 %f5, 0f3F800000, %f4;
    mov.u32 %r4, %r3;
L2: setp.ge.u32 %p2, %r4, %r1; @%p2 bra D2;
    mul.wide.u32 %rd7, %r4, 4; add.u64 %rd8, %rd5, %rd7; ld.global.f32 %f6, [%rd8];
    add.u64 %rd9, %rd2, %rd7; ld.global.f32 %f7, [%rd9];
    mul.f32 %f6, %f6, %f5; mul.f32 %f6, %f6, %f7;
    add.u64 %rd8, %rd6, %rd7; st.global.f32 [%rd8], %f6;
    add.u32 %r4, %r4, 32; bra L2;
D2: ret;
}"#;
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
                let mut pool = DevPool::new(api.clone(), ctx, 64 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let ops = Ops::new(api.clone()).unwrap();
                let old_fn = compile(&api, SCALAR_RMSNORM, "rmsnorm_old").unwrap();
                let mut seed = 0x1234_5678_9abc_def0u64;
                let eps = 1e-5f32;
                for dim in [63usize, 640, 1024, 2048, 2560] {
                    let n = 3usize;
                    let x: Vec<f32> = (0..n * dim).map(|_| lcg(&mut seed)).collect();
                    let w: Vec<f32> = (0..dim).map(|_| lcg(&mut seed)).collect();
                    let mut out = vec![0f32; n * dim];
                    let dx = pool.alloc(x.len() * 4).unwrap();
                    let dw = pool.alloc(w.len() * 4).unwrap();
                    let dout = pool.alloc(out.len() * 4).unwrap();
                    stream.htod_async(dx, bytemuck_cast(&x)).unwrap();
                    stream.htod_async(dw, bytemuck_cast(&w)).unwrap();
                    ops.launch_rmsnorm(&stream, dx, dw, dout, dim as u32, eps, n as u32).unwrap();
                    stream.dtoh_async(bytemuck_cast_mut(&mut out), dout).unwrap();
                    stream.sync().unwrap();
                    for r in 0..n {
                        let row = &x[r * dim..(r + 1) * dim];
                        let ms = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
                        let inv = 1.0 / (ms + eps).sqrt();
                        for c in 0..dim {
                            let want = row[c] * inv * w[c];
                            let got = out[r * dim + c];
                            assert!((got - want).abs() < 1e-5, "rmsnorm dim={dim} r={r} c={c}: got={got} want={want}");
                        }
                    }
                    pool.reset();
                }

                // Paired micro-bench: 32x rmsnorm at dim=2048, n=1 and n=512.
                for n in [1usize, 512usize] {
                    let dim = 2048usize;
                    let x: Vec<f32> = (0..n * dim).map(|_| lcg(&mut seed)).collect();
                    let w: Vec<f32> = (0..dim).map(|_| lcg(&mut seed)).collect();
                    let dx = pool.alloc(x.len() * 4).unwrap();
                    let dw = pool.alloc(w.len() * 4).unwrap();
                    let dout = pool.alloc(x.len() * 4).unwrap();
                    stream.htod_async(dx, bytemuck_cast(&x)).unwrap();
                    stream.htod_async(dw, bytemuck_cast(&w)).unwrap();
                    stream.sync().unwrap();
                    let iters = 100usize;
                    let (mut ax, mut aw, mut ao, mut ad, mut ae) = (dx, dw, dout, dim as u32, eps);
                    let mut p: [*mut c_void; 5] = [
                        std::ptr::from_mut(&mut ax).cast(),
                        std::ptr::from_mut(&mut aw).cast(),
                        std::ptr::from_mut(&mut ao).cast(),
                        std::ptr::from_mut(&mut ad).cast(),
                        std::ptr::from_mut(&mut ae).cast(),
                    ];
                    for _ in 0..5 {
                        for _ in 0..32 {
                            assert_eq!(
                                (api.launch)(old_fn, n as u32, 1, 1, 32, 1, 1, 0, stream.raw(), p.as_mut_ptr(), std::ptr::null_mut()),
                                0
                            );
                        }
                    }
                    stream.sync().unwrap();
                    let t0 = std::time::Instant::now();
                    for _ in 0..iters {
                        for _ in 0..32 {
                            assert_eq!(
                                (api.launch)(old_fn, n as u32, 1, 1, 32, 1, 1, 0, stream.raw(), p.as_mut_ptr(), std::ptr::null_mut()),
                                0
                            );
                        }
                    }
                    stream.sync().unwrap();
                    let old_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

                    for _ in 0..5 {
                        for _ in 0..32 {
                            ops.launch_rmsnorm(&stream, dx, dw, dout, dim as u32, eps, n as u32).unwrap();
                        }
                    }
                    stream.sync().unwrap();
                    let t1 = std::time::Instant::now();
                    for _ in 0..iters {
                        for _ in 0..32 {
                            ops.launch_rmsnorm(&stream, dx, dw, dout, dim as u32, eps, n as u32).unwrap();
                        }
                    }
                    stream.sync().unwrap();
                    let new_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    eprintln!("32x rmsnorm dim=2048 n={n}: scalar={old_ms:.4}ms v4={new_ms:.4}ms ({:.2}x)", old_ms / new_ms);
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    fn bytemuck_cast(s: &[f32]) -> &[u8] {
        // SAFETY: f32 slice is initialized POD bytes.
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), std::mem::size_of_val(s)) }
    }

    fn bytemuck_cast_mut(s: &mut [f32]) -> &mut [u8] {
        // SAFETY: f32 slice is initialized POD bytes with exclusive access.
        unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), std::mem::size_of_val(s)) }
    }
}
