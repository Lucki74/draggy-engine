//! `sm_52`-safe PTX emitters and launchers for Gated DeltaNet linear attention
//! (`delta_conv`, `delta_keep`, `gated_delta_net`, `delta_gate`).
//! Arithmetic matches `infer-vulkan/shaders/ggml/{delta_conv,delta_keep,gated_delta_net,delta_gate}.comp`.

use super::buf::{DevPtr, GraphApi, Stream};
use std::ffi::{c_uint, c_void, CString};
use std::sync::Arc;

const HEADER: &str = ".version 7.0\n.target sm_52\n.address_size 64\n\n";
const KEEP_BLOCK: u32 = 256;

/// PTX for `delta_conv(mem, rows, conv, dst, kernel, channels, qk_channels, head_dim, eps)`.
/// Grid: `(channels / head_dim, n_tokens, 1)`, block: `head_dim` (`32..=128`, multiple of 32), 16B dynamic smem.
pub fn ptx_delta_conv() -> String {
    format!(
        "{HEADER}.extern .shared .align 16 .b8 smem[];

.visible .entry delta_conv(
    .param .u64 pmem,
    .param .u64 prows,
    .param .u64 pconv,
    .param .u64 pdst,
    .param .u32 pkernel,
    .param .u32 pchannels,
    .param .u32 pqk,
    .param .u32 phead_dim,
    .param .f32 peps
)
{{
    .reg .pred %p<4>;
    .reg .b32 %b<2>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %tid.x;
    ld.param.u32 %r3, [pkernel];
    ld.param.u32 %r4, [pchannels];
    ld.param.u32 %r5, [pqk];
    ld.param.u32 %r6, [phead_dim];
    ld.param.f32 %f0, [peps];

    ld.param.u64 %rd0, [pmem];
    ld.param.u64 %rd1, [prows];
    ld.param.u64 %rd2, [pconv];
    ld.param.u64 %rd3, [pdst];

    mul.lo.u32 %r7, %r0, %r6;
    add.u32 %r8, %r7, %r2;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r9, 0;
CONV_LOOP:
    setp.ge.u32 %p0, %r9, %r3;
    @%p0 bra CONV_END;
    add.u32 %r10, %r1, %r9;
    add.u32 %r11, %r10, 1;
    setp.lt.u32 %p1, %r11, %r3;
    @%p1 bra FROM_MEM;
    sub.u32 %r12, %r11, %r3;
    mad.lo.u32 %r12, %r12, %r4, %r8;
    mul.wide.u32 %rd4, %r12, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];
    bra LOAD_W;
FROM_MEM:
    mad.lo.u32 %r12, %r10, %r4, %r8;
    mul.wide.u32 %rd4, %r12, 4;
    add.u64 %rd5, %rd0, %rd4;
    ld.global.f32 %f2, [%rd5];
LOAD_W:
    mad.lo.u32 %r13, %r8, %r3, %r9;
    mul.wide.u32 %rd6, %r13, 4;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.f32 %f3, [%rd7];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r9, %r9, 1;
    bra CONV_LOOP;
CONV_END:
    mul.f32 %f4, %f1, 0fBFB8AA3B;
    ex2.approx.f32 %f4, %f4;
    add.f32 %f4, %f4, 0f3F800000;
    div.rn.f32 %f5, %f1, %f4;

    setp.ge.u32 %p2, %r7, %r5;
    @%p2 bra STORE;

    mul.f32 %f6, %f5, %f5;
    mov.b32 %b0, %f6;
    shfl.sync.bfly.b32 %b1, %b0, 16, 0x1f, 0xffffffff;
    mov.b32 %f7, %b1;
    add.f32 %f6, %f6, %f7;
    mov.b32 %b0, %f6;
    shfl.sync.bfly.b32 %b1, %b0, 8, 0x1f, 0xffffffff;
    mov.b32 %f7, %b1;
    add.f32 %f6, %f6, %f7;
    mov.b32 %b0, %f6;
    shfl.sync.bfly.b32 %b1, %b0, 4, 0x1f, 0xffffffff;
    mov.b32 %f7, %b1;
    add.f32 %f6, %f6, %f7;
    mov.b32 %b0, %f6;
    shfl.sync.bfly.b32 %b1, %b0, 2, 0x1f, 0xffffffff;
    mov.b32 %f7, %b1;
    add.f32 %f6, %f6, %f7;
    mov.b32 %b0, %f6;
    shfl.sync.bfly.b32 %b1, %b0, 1, 0x1f, 0xffffffff;
    mov.b32 %f7, %b1;
    add.f32 %f6, %f6, %f7;

    shr.u32 %r14, %r2, 5;
    and.b32 %r15, %r2, 31;
    cvta.shared.u64 %rd8, smem;
    setp.eq.u32 %p3, %r15, 0;
    @!%p3 bra WAIT_NORM;
    mul.wide.u32 %rd9, %r14, 4;
    add.u64 %rd10, %rd8, %rd9;
    st.f32 [%rd10], %f6;
WAIT_NORM:
    bar.sync 0;
    shr.u32 %r14, %r6, 5;
    mov.f32 %f8, 0f00000000;
    mov.u32 %r9, 0;
SUM_W:
    setp.ge.u32 %p3, %r9, %r14;
    @%p3 bra SUM_W_END;
    mul.wide.u32 %rd9, %r9, 4;
    add.u64 %rd10, %rd8, %rd9;
    ld.f32 %f7, [%rd10];
    add.f32 %f8, %f8, %f7;
    add.u32 %r9, %r9, 1;
    bra SUM_W;
SUM_W_END:
    add.f32 %f8, %f8, %f0;
    sqrt.rn.f32 %f8, %f8;
    div.rn.f32 %f9, 0f3F800000, %f8;
    mul.f32 %f5, %f5, %f9;

STORE:
    mad.lo.u32 %r12, %r1, %r4, %r8;
    mul.wide.u32 %rd4, %r12, 4;
    add.u64 %rd11, %rd3, %rd4;
    st.global.f32 [%rd11], %f5;
    ret;
}}
"
    )
}

/// PTX for `delta_keep(mem, rows, dst, kernel, channels, n_tokens)`.
/// Safe when `dst == mem` because rows are written in ascending order.
pub fn ptx_delta_keep() -> String {
    format!(
        "{HEADER}.visible .entry delta_keep(
    .param .u64 pmem,
    .param .u64 prows,
    .param .u64 pdst,
    .param .u32 pkernel,
    .param .u32 pchannels,
    .param .u32 pn_tokens
)
{{
    .reg .pred %p<4>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<9>;
    .reg .f32 %f0;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [pchannels];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [pmem];
    ld.param.u64 %rd1, [prows];
    ld.param.u64 %rd2, [pdst];
    ld.param.u32 %r5, [pkernel];
    ld.param.u32 %r6, [pn_tokens];

    mov.u32 %r7, 0;
LOOP:
    add.u32 %r8, %r7, 1;
    setp.ge.u32 %p1, %r8, %r5;
    @%p1 bra DONE;
    add.u32 %r9, %r7, %r6;
    add.u32 %r10, %r9, 1;
    setp.lt.u32 %p2, %r10, %r5;
    @%p2 bra FROM_MEM;
    sub.u32 %r11, %r10, %r5;
    mad.lo.u32 %r11, %r11, %r4, %r3;
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f0, [%rd4];
    bra STORE;
FROM_MEM:
    mad.lo.u32 %r11, %r9, %r4, %r3;
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
STORE:
    mad.lo.u32 %r11, %r7, %r4, %r3;
    mul.wide.u32 %rd5, %r11, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f0;
    add.u32 %r7, %r7, 1;
    bra LOOP;
DONE:
    ret;
}}
"
    )
}

/// PTX for `gated_delta_net(qkv, alpha, beta, decay, state_in, state_out, dst, heads, key_heads, n_tokens, scale)`.
/// Grid: `(heads, head_dim, 1)`, block: `32` (one warp per `(head, col)`).
/// Supports `head_dim` in `{32, 64, 96, 128}` (`head_dim % 32 == 0`).
pub fn ptx_gated_delta_net(head_dim: usize) -> String {
    assert!(head_dim > 0 && head_dim <= 128 && head_dim % 32 == 0, "unsupported head_dim {head_dim}");
    let rpl = head_dim / 32;
    let load_state: String = (0..rpl)
        .map(|r| format!("    add.u64 %rd10, %rd7, {};\n    ld.global.f32 %fs{r}, [%rd10];", r * 128))
        .collect::<Vec<_>>()
        .join("\n");
    let store_state: String = (0..rpl)
        .map(|r| format!("    add.u64 %rd10, %rd8, {};\n    st.global.f32 [%rd10], %fs{r};", r * 128))
        .collect::<Vec<_>>()
        .join("\n");
    let decay_and_kdot: String = (0..rpl)
        .map(|r| {
            format!(
                "    add.u64 %rd10, %rd11, {};\n    ld.global.f32 %fk{r}, [%rd10];\n    mul.f32 %fs{r}, %fs{r}, %f5;\n    fma.rn.f32 %f6, %fs{r}, %fk{r}, %f6;",
                r * 128
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let update_and_qdot: String = (0..rpl)
        .map(|r| {
            format!(
                "    add.u64 %rd10, %rd12, {};\n    ld.global.f32 %fq, [%rd10];\n    fma.rn.f32 %fs{r}, %fk{r}, %f8, %fs{r};\n    fma.rn.f32 %f6, %fs{r}, %fq, %f6;",
                r * 128
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let warp_reduce = "    mov.b32 %b0, %f6;
    shfl.sync.bfly.b32 %b1, %b0, 16, 0x1f, 0xffffffff;
    mov.b32 %f7, %b1;
    add.f32 %f6, %f6, %f7;
    mov.b32 %b0, %f6;
    shfl.sync.bfly.b32 %b1, %b0, 8, 0x1f, 0xffffffff;
    mov.b32 %f7, %b1;
    add.f32 %f6, %f6, %f7;
    mov.b32 %b0, %f6;
    shfl.sync.bfly.b32 %b1, %b0, 4, 0x1f, 0xffffffff;
    mov.b32 %f7, %b1;
    add.f32 %f6, %f6, %f7;
    mov.b32 %b0, %f6;
    shfl.sync.bfly.b32 %b1, %b0, 2, 0x1f, 0xffffffff;
    mov.b32 %f7, %b1;
    add.f32 %f6, %f6, %f7;
    mov.b32 %b0, %f6;
    shfl.sync.bfly.b32 %b1, %b0, 1, 0x1f, 0xffffffff;
    mov.b32 %f7, %b1;
    add.f32 %f6, %f6, %f7;";

    format!(
        "{HEADER}.visible .entry gated_delta_net(
    .param .u64 pqkv,
    .param .u64 palpha,
    .param .u64 pbeta,
    .param .u64 pdecay,
    .param .u64 pstate_in,
    .param .u64 pstate_out,
    .param .u64 pdst,
    .param .u32 pheads,
    .param .u32 pkey_heads,
    .param .u32 pn_tokens,
    .param .f32 pscale
)
{{
    .reg .pred %p<3>;
    .reg .b32 %b<2>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<12>;
    .reg .f32 %fs<{rpl}>;
    .reg .f32 %fk<{rpl}>;
    .reg .f32 %fq;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %tid.x;
    ld.param.u32 %r3, [pheads];
    ld.param.u32 %r4, [pkey_heads];
    ld.param.u32 %r5, [pn_tokens];
    ld.param.f32 %f0, [pscale];

    ld.param.u64 %rd0, [pqkv];
    ld.param.u64 %rd1, [palpha];
    ld.param.u64 %rd2, [pbeta];
    ld.param.u64 %rd3, [pdecay];
    ld.param.u64 %rd4, [pstate_in];
    ld.param.u64 %rd5, [pstate_out];
    ld.param.u64 %rd6, [pdst];

    // state_base = (head * HEAD_DIM + col) * HEAD_DIM + lane
    mad.lo.u32 %r6, %r0, {head_dim}, %r1;
    mad.lo.u32 %r6, %r6, {head_dim}, %r2;
    mul.wide.u32 %rd9, %r6, 4;
    add.u64 %rd7, %rd4, %rd9;
    add.u64 %rd8, %rd5, %rd9;

{load_state}

    // channels = (2 * key_heads + heads) * HEAD_DIM
    shl.b32 %r7, %r4, 1;
    add.u32 %r8, %r7, %r3;
    mul.lo.u32 %r8, %r8, {head_dim};

    // q_head_off = (head % key_heads) * HEAD_DIM + lane
    rem.u32 %r9, %r0, %r4;
    mad.lo.u32 %r9, %r9, {head_dim}, %r2;
    // k_head_off = q_head_off + key_heads * HEAD_DIM
    mad.lo.u32 %r10, %r4, {head_dim}, %r9;
    // v_head_off = (2 * key_heads + head) * HEAD_DIM + col
    add.u32 %r11, %r7, %r0;
    mad.lo.u32 %r11, %r11, {head_dim}, %r1;

    // decay_bias = decay[head], decay_val = decay[heads + head]
    mul.wide.u32 %rd9, %r0, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f1, [%rd10];
    add.u32 %r12, %r3, %r0;
    mul.wide.u32 %rd9, %r12, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f2, [%rd10];

    mov.u32 %r13, 0;
TOK_LOOP:
    setp.ge.u32 %p0, %r13, %r5;
    @%p0 bra TOK_END;

    mad.lo.u32 %r14, %r13, %r8, %r11;
    mul.wide.u32 %rd9, %r14, 4;
    add.u64 %rd10, %rd0, %rd9;
    ld.global.f32 %f3, [%rd10];

    mad.lo.u32 %r15, %r13, %r3, %r0;
    mul.wide.u32 %rd9, %r15, 4;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.f32 %f4, [%rd10];
    mul.f32 %f4, %f4, 0fBFB8AA3B;
    ex2.approx.f32 %f4, %f4;
    add.f32 %f4, %f4, 0f3F800000;
    div.rn.f32 %f4, 0f3F800000, %f4;

    add.u64 %rd10, %rd1, %rd9;
    ld.global.f32 %f5, [%rd10];
    add.f32 %f5, %f5, %f1;
    setp.gt.f32 %p1, %f5, 0f41A00000;
    @%p1 bra SP_DONE;
    mul.f32 %f5, %f5, 0f3FB8AA3B;
    ex2.approx.f32 %f5, %f5;
    add.f32 %f5, %f5, 0f3F800000;
    lg2.approx.f32 %f5, %f5;
    mul.f32 %f5, %f5, 0f3F317218;
SP_DONE:
    mul.f32 %f5, %f5, %f2;
    mul.f32 %f5, %f5, 0f3FB8AA3B;
    ex2.approx.f32 %f5, %f5;

    mad.lo.u32 %r14, %r13, %r8, %r10;
    mul.wide.u32 %rd9, %r14, 4;
    add.u64 %rd11, %rd0, %rd9;
    mov.f32 %f6, 0f00000000;
{decay_and_kdot}
{warp_reduce}
    sub.f32 %f8, %f3, %f6;
    mul.f32 %f8, %f8, %f4;

    mad.lo.u32 %r14, %r13, %r8, %r9;
    mul.wide.u32 %rd9, %r14, 4;
    add.u64 %rd12, %rd0, %rd9;
    mov.f32 %f6, 0f00000000;
{update_and_qdot}
{warp_reduce}
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra SKIP_STORE;
    mul.f32 %f9, %f6, %f0;
    mad.lo.u32 %r14, %r15, {head_dim}, %r1;
    mul.wide.u32 %rd9, %r14, 4;
    add.u64 %rd13, %rd6, %rd9;
    st.global.f32 [%rd13], %f9;
SKIP_STORE:
    add.u32 %r13, %r13, 1;
    bra TOK_LOOP;
TOK_END:

{store_state}
    ret;
}}
"
    )
}

/// PTX for `delta_gate(src, norm, gate, heads, skipped, head_dim, eps, sigmoid_gate)`.
/// Grid: `(heads, m, 1)`, block: `head_dim` (`32..=128`, multiple of 32), 16B dynamic smem.
pub fn ptx_delta_gate() -> String {
    format!(
        "{HEADER}.extern .shared .align 16 .b8 smem[];

.visible .entry delta_gate(
    .param .u64 psrc,
    .param .u64 pnorm,
    .param .u64 pgate,
    .param .u32 pheads,
    .param .u32 pskipped,
    .param .u32 phead_dim,
    .param .f32 peps,
    .param .u32 psigmoid
)
{{
    .reg .pred %p<3>;
    .reg .b32 %b<2>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<11>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %tid.x;
    ld.param.u32 %r3, [pheads];
    ld.param.u32 %r4, [pskipped];
    ld.param.u32 %r5, [phead_dim];
    ld.param.f32 %f0, [peps];
    ld.param.u32 %r6, [psigmoid];

    ld.param.u64 %rd0, [psrc];
    ld.param.u64 %rd1, [pnorm];
    ld.param.u64 %rd2, [pgate];

    mad.lo.u32 %r7, %r1, %r3, %r0;
    mad.lo.u32 %r7, %r7, %r5, %r2;
    mul.lo.u32 %r8, %r4, %r3;
    mad.lo.u32 %r8, %r8, %r5, %r7;

    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f1, [%rd4];

    mul.f32 %f2, %f1, %f1;
    mov.b32 %b0, %f2;
    shfl.sync.bfly.b32 %b1, %b0, 16, 0x1f, 0xffffffff;
    mov.b32 %f3, %b1;
    add.f32 %f2, %f2, %f3;
    mov.b32 %b0, %f2;
    shfl.sync.bfly.b32 %b1, %b0, 8, 0x1f, 0xffffffff;
    mov.b32 %f3, %b1;
    add.f32 %f2, %f2, %f3;
    mov.b32 %b0, %f2;
    shfl.sync.bfly.b32 %b1, %b0, 4, 0x1f, 0xffffffff;
    mov.b32 %f3, %b1;
    add.f32 %f2, %f2, %f3;
    mov.b32 %b0, %f2;
    shfl.sync.bfly.b32 %b1, %b0, 2, 0x1f, 0xffffffff;
    mov.b32 %f3, %b1;
    add.f32 %f2, %f2, %f3;
    mov.b32 %b0, %f2;
    shfl.sync.bfly.b32 %b1, %b0, 1, 0x1f, 0xffffffff;
    mov.b32 %f3, %b1;
    add.f32 %f2, %f2, %f3;

    shr.u32 %r9, %r2, 5;
    and.b32 %r10, %r2, 31;
    cvta.shared.u64 %rd5, smem;
    setp.eq.u32 %p0, %r10, 0;
    @!%p0 bra WAIT;
    mul.wide.u32 %rd6, %r9, 4;
    add.u64 %rd7, %rd5, %rd6;
    st.f32 [%rd7], %f2;
WAIT:
    bar.sync 0;
    shr.u32 %r9, %r5, 5;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r11, 0;
SUM_W:
    setp.ge.u32 %p1, %r11, %r9;
    @%p1 bra SUM_END;
    mul.wide.u32 %rd6, %r11, 4;
    add.u64 %rd7, %rd5, %rd6;
    ld.f32 %f3, [%rd7];
    add.f32 %f4, %f4, %f3;
    add.u32 %r11, %r11, 1;
    bra SUM_W;
SUM_END:
    cvt.rn.f32.u32 %f5, %r5;
    div.rn.f32 %f4, %f4, %f5;
    add.f32 %f4, %f4, %f0;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f4, 0f3F800000, %f4;

    mul.wide.u32 %rd6, %r2, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.f32 %f6, [%rd7];

    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd9, %rd2, %rd8;
    ld.global.f32 %f7, [%rd9];
    mul.f32 %f8, %f7, 0fBFB8AA3B;
    ex2.approx.f32 %f8, %f8;
    add.f32 %f8, %f8, 0f3F800000;
    setp.ne.u32 %p2, %r6, 0;
    selp.f32 %f9, 0f3F800000, %f7, %p2;
    div.rn.f32 %f9, %f9, %f8;

    mul.f32 %f10, %f9, %f1;
    mul.f32 %f10, %f10, %f4;
    mul.f32 %f10, %f10, %f6;
    st.global.f32 [%rd9], %f10;
    ret;
}}
"
    )
}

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

/// Compiled Gated DeltaNet kernels bound to a CUDA context.
pub struct DeltaNetOps {
    api: Arc<GraphApi>,
    conv: *mut c_void,
    keep: *mut c_void,
    net: *mut c_void,
    head_dim: usize,
    gate: *mut c_void,
}

// SAFETY: CUDA function handles are immutable once loaded on the context.
unsafe impl Send for DeltaNetOps {}
unsafe impl Sync for DeltaNetOps {}

impl DeltaNetOps {
    /// Compiles Gated DeltaNet kernels for `head_dim` in `{32, 64, 96, 128}`.
    ///
    /// # Safety
    /// A valid CUDA context must be current on the calling thread.
    pub unsafe fn new(api: Arc<GraphApi>, head_dim: usize) -> Result<DeltaNetOps, String> {
        if head_dim == 0 || head_dim > 128 || head_dim % 32 != 0 {
            return Err(format!("DeltaNet head_dim must be 32/64/96/128, got {head_dim}"));
        }
        Ok(DeltaNetOps {
            conv: compile(&api, &ptx_delta_conv(), "delta_conv")?,
            keep: compile(&api, &ptx_delta_keep(), "delta_keep")?,
            net: compile(&api, &ptx_gated_delta_net(head_dim), "gated_delta_net")?,
            head_dim,
            gate: compile(&api, &ptx_delta_gate(), "delta_gate")?,
            api,
        })
    }

    /// Launches `delta_conv` for `n` tokens.
    ///
    /// # Safety
    /// Device buffers must be sized for `(kernel - 1) * channels` (`mem`), `n * channels` (`rows`, `dst`),
    /// and `channels * kernel` (`conv`). `channels` must be divisible by `self.head_dim`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_conv(
        &self,
        stream: &Stream,
        mem: DevPtr,
        rows: DevPtr,
        conv: DevPtr,
        dst: DevPtr,
        n: u32,
        kernel: u32,
        channels: u32,
        qk_channels: u32,
        eps: f32,
    ) -> Result<(), String> {
        let hd = self.head_dim as u32;
        if n == 0 || channels == 0 {
            return Ok(());
        }
        let mut params = [
            (&mem as *const u64).cast::<c_void>().cast_mut(),
            (&rows as *const u64).cast::<c_void>().cast_mut(),
            (&conv as *const u64).cast::<c_void>().cast_mut(),
            (&dst as *const u64).cast::<c_void>().cast_mut(),
            (&kernel as *const u32).cast::<c_void>().cast_mut(),
            (&channels as *const u32).cast::<c_void>().cast_mut(),
            (&qk_channels as *const u32).cast::<c_void>().cast_mut(),
            (&hd as *const u32).cast::<c_void>().cast_mut(),
            (&eps as *const f32).cast::<c_void>().cast_mut(),
        ];
        let rc = (self.api.launch)(self.conv, channels / hd, n, 1, hd, 1, 1, 16, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("delta_conv launch failed: {rc}"));
        }
        Ok(())
    }

    /// Launches `delta_keep` to update the rolling convolution memory (safe when `dst == mem`).
    ///
    /// # Safety
    /// `mem`/`dst` must hold `(kernel - 1) * channels` f32s and `rows` must hold `n * channels` f32s.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_keep(
        &self,
        stream: &Stream,
        mem: DevPtr,
        rows: DevPtr,
        dst: DevPtr,
        kernel: u32,
        channels: u32,
        n: u32,
    ) -> Result<(), String> {
        if channels == 0 || kernel <= 1 {
            return Ok(());
        }
        let mut params = [
            (&mem as *const u64).cast::<c_void>().cast_mut(),
            (&rows as *const u64).cast::<c_void>().cast_mut(),
            (&dst as *const u64).cast::<c_void>().cast_mut(),
            (&kernel as *const u32).cast::<c_void>().cast_mut(),
            (&channels as *const u32).cast::<c_void>().cast_mut(),
            (&n as *const u32).cast::<c_void>().cast_mut(),
        ];
        let grid_x: c_uint = channels.div_ceil(KEEP_BLOCK);
        let rc = (self.api.launch)(self.keep, grid_x, 1, 1, KEEP_BLOCK, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("delta_keep launch failed: {rc}"));
        }
        Ok(())
    }

    /// Launches `gated_delta_net` recurrent delta-rule update (safe when `state_out == state_in`).
    ///
    /// # Safety
    /// Buffers must be sized for `heads * head_dim * head_dim` (`state_*`), `n * (2*key_heads + heads) * head_dim` (`qkv`),
    /// `n * heads` (`alpha`, `beta`), `2 * heads` (`decay`: bias then decay), and `n * heads * head_dim` (`dst`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_net(
        &self,
        stream: &Stream,
        qkv: DevPtr,
        alpha: DevPtr,
        beta: DevPtr,
        decay: DevPtr,
        state_in: DevPtr,
        state_out: DevPtr,
        dst: DevPtr,
        heads: u32,
        key_heads: u32,
        n: u32,
        scale: f32,
    ) -> Result<(), String> {
        if heads == 0 || n == 0 {
            return Ok(());
        }
        let mut params = [
            (&qkv as *const u64).cast::<c_void>().cast_mut(),
            (&alpha as *const u64).cast::<c_void>().cast_mut(),
            (&beta as *const u64).cast::<c_void>().cast_mut(),
            (&decay as *const u64).cast::<c_void>().cast_mut(),
            (&state_in as *const u64).cast::<c_void>().cast_mut(),
            (&state_out as *const u64).cast::<c_void>().cast_mut(),
            (&dst as *const u64).cast::<c_void>().cast_mut(),
            (&heads as *const u32).cast::<c_void>().cast_mut(),
            (&key_heads as *const u32).cast::<c_void>().cast_mut(),
            (&n as *const u32).cast::<c_void>().cast_mut(),
            (&scale as *const f32).cast::<c_void>().cast_mut(),
        ];
        let rc = (self.api.launch)(
            self.net,
            heads,
            self.head_dim as u32,
            1,
            32,
            1,
            1,
            0,
            stream.raw(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        if rc != 0 {
            return Err(format!("gated_delta_net launch failed: {rc}"));
        }
        Ok(())
    }

    /// Launches in-place `delta_gate` (RMSNorm * SiLU/sigmoid gate).
    ///
    /// # Safety
    /// `src` must hold `(skipped + m) * heads * head_dim`, `norm` `head_dim`, and `gate` `m * heads * head_dim`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gate(
        &self,
        stream: &Stream,
        src: DevPtr,
        norm: DevPtr,
        gate: DevPtr,
        heads: u32,
        m: u32,
        skipped: u32,
        eps: f32,
        sigmoid_gate: bool,
    ) -> Result<(), String> {
        let hd = self.head_dim as u32;
        let sig = u32::from(sigmoid_gate);
        if heads == 0 || m == 0 {
            return Ok(());
        }
        let mut params = [
            (&src as *const u64).cast::<c_void>().cast_mut(),
            (&norm as *const u64).cast::<c_void>().cast_mut(),
            (&gate as *const u64).cast::<c_void>().cast_mut(),
            (&heads as *const u32).cast::<c_void>().cast_mut(),
            (&skipped as *const u32).cast::<c_void>().cast_mut(),
            (&hd as *const u32).cast::<c_void>().cast_mut(),
            (&eps as *const f32).cast::<c_void>().cast_mut(),
            (&sig as *const u32).cast::<c_void>().cast_mut(),
        ];
        let rc = (self.api.launch)(self.gate, heads, m, 1, hd, 1, 1, 16, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("delta_gate launch failed: {rc}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::buf::DevPool;

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }
    fn softplus(x: f32) -> f32 {
        if x > 20.0 {
            x
        } else {
            (1.0 + x.exp()).ln()
        }
    }

    #[test]
    fn ptx_deltanet_well_formed() {
        for ptx in [ptx_delta_conv(), ptx_delta_keep(), ptx_gated_delta_net(64), ptx_gated_delta_net(128), ptx_delta_gate()] {
            assert!(ptx.contains(".version 7.0"));
            assert!(ptx.contains(".target sm_52"));
            assert!(!ptx.contains("{{") && !ptx.contains("}}"));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_step(
        mem: &mut [f32],
        state: &mut [f32],
        rows: &[f32],
        conv_w: &[f32],
        alpha: &[f32],
        beta: &[f32],
        decay: &[f32],
        norm_w: &[f32],
        gate: &mut [f32],
        kernel: usize,
        heads: usize,
        key_heads: usize,
        hd: usize,
        n: usize,
        eps: f32,
        sigmoid_gate: bool,
    ) {
        let channels = (2 * key_heads + heads) * hd;
        let qk = 2 * key_heads * hd;
        let mut qkv = vec![0.0f32; n * channels];
        for t in 0..n {
            for h in 0..(channels / hd) {
                let mut sq = 0.0f32;
                for i in 0..hd {
                    let c = h * hd + i;
                    let mut sum = 0.0f32;
                    for k in 0..kernel {
                        let r = t + k;
                        let x = if r + 1 < kernel { mem[r * channels + c] } else { rows[(r + 1 - kernel) * channels + c] };
                        sum += x * conv_w[c * kernel + k];
                    }
                    let y = sum * sigmoid(sum);
                    qkv[t * channels + c] = y;
                    sq += y * y;
                }
                if h * hd < qk {
                    let inv = 1.0 / (sq + eps).sqrt();
                    for i in 0..hd {
                        qkv[t * channels + h * hd + i] *= inv;
                    }
                }
            }
        }
        for i in 0..(kernel - 1) {
            let r = i + n;
            for c in 0..channels {
                mem[i * channels + c] = if r + 1 < kernel { mem[r * channels + c] } else { rows[(r + 1 - kernel) * channels + c] };
            }
        }
        let scale = 1.0 / (hd as f32).sqrt();
        let mut seen = vec![0.0f32; n * heads * hd];
        for h in 0..heads {
            for col in 0..hd {
                let sbase = (h * hd + col) * hd;
                for t in 0..n {
                    let q_off = t * channels + (h % key_heads) * hd;
                    let k_off = q_off + key_heads * hd;
                    let v = qkv[t * channels + (2 * key_heads + h) * hd + col];
                    let b = sigmoid(beta[t * heads + h]);
                    let g = (softplus(alpha[t * heads + h] + decay[h]) * decay[heads + h]).exp();
                    let mut kv = 0.0f32;
                    for i in 0..hd {
                        state[sbase + i] *= g;
                        kv += state[sbase + i] * qkv[k_off + i];
                    }
                    let d = (v - kv) * b;
                    let mut attn = 0.0f32;
                    for i in 0..hd {
                        state[sbase + i] += qkv[k_off + i] * d;
                        attn += state[sbase + i] * qkv[q_off + i];
                    }
                    seen[(t * heads + h) * hd + col] = attn * scale;
                }
            }
        }
        for t in 0..n {
            for h in 0..heads {
                let at = (t * heads + h) * hd;
                let sq: f32 = (0..hd).map(|i| seen[at + i] * seen[at + i]).sum();
                let inv = 1.0 / (sq / hd as f32 + eps).sqrt();
                for i in 0..hd {
                    let g = gate[at + i];
                    let opens = if sigmoid_gate { sigmoid(g) } else { g * sigmoid(g) };
                    gate[at + i] = opens * seen[at + i] * inv * norm_w[i];
                }
            }
        }
    }

    #[test]
    fn cuda_deltanet_matches_cpu_multistep() {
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
            let hd = 64usize;
            let heads = 4usize;
            let key_heads = 2usize;
            let kernel = 4usize;
            let eps = 1e-6f32;
            let channels = (2 * key_heads + heads) * hd;
            let qk = 2 * key_heads * hd;

            let ops = DeltaNetOps::new(api.clone(), hd).unwrap();
            let stream = Stream::new(api.clone(), ctx).unwrap();
            let mut pool = DevPool::new(api.clone(), ctx, 4 * 1024 * 1024).unwrap();

            let d_mem = pool.alloc((kernel - 1) * channels * 4).unwrap();
            let d_state = pool.alloc(heads * hd * hd * 4).unwrap();
            let d_conv = pool.alloc(channels * kernel * 4).unwrap();
            let d_decay = pool.alloc(2 * heads * 4).unwrap();
            let d_norm = pool.alloc(hd * 4).unwrap();
            let d_rows = pool.alloc(16 * channels * 4).unwrap();
            let d_qkv = pool.alloc(16 * channels * 4).unwrap();
            let d_alpha = pool.alloc(16 * heads * 4).unwrap();
            let d_beta = pool.alloc(16 * heads * 4).unwrap();
            let d_seen = pool.alloc(16 * heads * hd * 4).unwrap();
            let d_gate = pool.alloc(16 * heads * hd * 4).unwrap();

            let conv_w: Vec<f32> = (0..channels * kernel).map(|i| ((i * 17 % 61) as f32 - 30.0) * 0.02).collect();
            let decay: Vec<f32> =
                (0..2 * heads).map(|i| if i < heads { 0.1 * i as f32 } else { -0.3 - 0.1 * (i - heads) as f32 }).collect();
            let norm_w: Vec<f32> = (0..hd).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
            let mut cpu_mem = vec![0.0f32; (kernel - 1) * channels];
            let mut cpu_state = vec![0.0f32; heads * hd * hd];

            assert_eq!((api.htod)(d_mem, cpu_mem.as_ptr().cast(), cpu_mem.len() * 4), 0);
            assert_eq!((api.htod)(d_state, cpu_state.as_ptr().cast(), cpu_state.len() * 4), 0);
            assert_eq!((api.htod)(d_conv, conv_w.as_ptr().cast(), conv_w.len() * 4), 0);
            assert_eq!((api.htod)(d_decay, decay.as_ptr().cast(), decay.len() * 4), 0);
            assert_eq!((api.htod)(d_norm, norm_w.as_ptr().cast(), norm_w.len() * 4), 0);

            // 16-token prefill followed by 16 single-token decode steps (32 total with persistent state).
            let mut steps = vec![16usize];
            steps.extend(std::iter::repeat_n(1usize, 16));
            for (step, n) in steps.into_iter().enumerate() {
                let rows: Vec<f32> = (0..n * channels).map(|i| (((i + step * 31) * 13 % 97) as f32 - 48.0) * 0.03).collect();
                let alpha: Vec<f32> = (0..n * heads).map(|i| (((i + step * 7) * 11 % 41) as f32 - 20.0) * 0.05).collect();
                let beta: Vec<f32> = (0..n * heads).map(|i| (((i + step * 5) * 19 % 43) as f32 - 21.0) * 0.06).collect();
                let mut cpu_gate: Vec<f32> = (0..n * heads * hd).map(|i| (((i + step * 17) * 7 % 59) as f32 - 29.0) * 0.04).collect();

                assert_eq!((api.htod)(d_rows, rows.as_ptr().cast(), rows.len() * 4), 0);
                assert_eq!((api.htod)(d_alpha, alpha.as_ptr().cast(), alpha.len() * 4), 0);
                assert_eq!((api.htod)(d_beta, beta.as_ptr().cast(), beta.len() * 4), 0);
                assert_eq!((api.htod)(d_gate, cpu_gate.as_ptr().cast(), cpu_gate.len() * 4), 0);

                ops.launch_conv(&stream, d_mem, d_rows, d_conv, d_qkv, n as u32, kernel as u32, channels as u32, qk as u32, eps).unwrap();
                ops.launch_keep(&stream, d_mem, d_rows, d_mem, kernel as u32, channels as u32, n as u32).unwrap();
                ops.launch_net(
                    &stream,
                    d_qkv,
                    d_alpha,
                    d_beta,
                    d_decay,
                    d_state,
                    d_state,
                    d_seen,
                    heads as u32,
                    key_heads as u32,
                    n as u32,
                    1.0 / (hd as f32).sqrt(),
                )
                .unwrap();
                ops.launch_gate(&stream, d_seen, d_norm, d_gate, heads as u32, n as u32, 0, eps, false).unwrap();
                stream.sync().unwrap();

                cpu_step(
                    &mut cpu_mem,
                    &mut cpu_state,
                    &rows,
                    &conv_w,
                    &alpha,
                    &beta,
                    &decay,
                    &norm_w,
                    &mut cpu_gate,
                    kernel,
                    heads,
                    key_heads,
                    hd,
                    n,
                    eps,
                    false,
                );

                let mut got_gate = vec![0.0f32; cpu_gate.len()];
                assert_eq!((api.dtoh)(got_gate.as_mut_ptr().cast(), d_gate, got_gate.len() * 4), 0);
                let max_err = got_gate.iter().zip(&cpu_gate).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_err < 1e-4, "step {step} (n={n}) gate max_err={max_err}");
            }

            let mut got_state = vec![0.0f32; cpu_state.len()];
            assert_eq!((api.dtoh)(got_state.as_mut_ptr().cast(), d_state, got_state.len() * 4), 0);
            let max_s_err = got_state.iter().zip(&cpu_state).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_s_err < 1e-4, "final state max_err={max_s_err}");

            drop(pool);
            drop(stream);
            drop(ops);
            let _ = (api.ctx_destroy)(ctx);
        }
    }
}
