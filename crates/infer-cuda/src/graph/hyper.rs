//! `sm_52`-safe PTX emitters and launchers for hyper-connection stream operations
//! (`hyper_repeat`, `hyper_low`, `hyper_mix`, `hyper_share`).
//! Arithmetic matches `infer-vulkan/shaders/ggml/hyper_connection.comp` and `llama.cpp`'s `qwen4exp.cpp`.

use super::buf::{DevPtr, GraphApi, Stream};
use std::ffi::{c_uint, c_void, CString};
use std::sync::Arc;

const HEADER: &str = ".version 7.0\n.target sm_52\n.address_size 64\n\n";
const BLOCK: u32 = 256;

/// PTX for `hyper_repeat(inp, out, count, embd, streams)`:
/// `out[i] = inp[(i / (streams * embd)) * embd + i % embd]`.
pub fn ptx_hyper_repeat() -> String {
    format!(
        "{HEADER}.visible .entry hyper_repeat(
    .param .u64 pinp,
    .param .u64 pout,
    .param .u32 pcount,
    .param .u32 pembd,
    .param .u32 pstreams
)
{{
    .reg .pred %p0;
    .reg .u32 %r<10>;
    .reg .u64 %rd<6>;
    .reg .f32 %f0;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [pcount];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [pinp];
    ld.param.u64 %rd1, [pout];
    ld.param.u32 %r5, [pembd];
    ld.param.u32 %r6, [pstreams];
    mul.lo.u32 %r7, %r5, %r6;
    div.u32 %r8, %r3, %r7;
    rem.u32 %r9, %r3, %r5;
    mad.lo.u32 %r8, %r8, %r5, %r9;

    mul.wide.u32 %rd2, %r8, 4;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd1, %rd4;
    st.global.f32 [%rd5], %f0;
DONE:
    ret;
}}
"
    )
}

/// PTX for in-place `hyper_low(data, count, streams)`:
/// `v = data[i] / streams; data[i] = v * sigmoid(v)`.
pub fn ptx_hyper_low() -> String {
    format!(
        "{HEADER}.visible .entry hyper_low(
    .param .u64 pdata,
    .param .u32 pcount,
    .param .u32 pstreams
)
{{
    .reg .pred %p0;
    .reg .u32 %r<6>;
    .reg .u64 %rd<3>;
    .reg .f32 %f<6>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [pcount];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [pdata];
    ld.param.u32 %r5, [pstreams];
    mul.wide.u32 %rd1, %r3, 4;
    add.u64 %rd2, %rd0, %rd1;
    ld.global.f32 %f0, [%rd2];
    cvt.rn.f32.u32 %f1, %r5;
    div.rn.f32 %f2, %f0, %f1;
    mul.f32 %f3, %f2, 0fBFB8AA3B;
    ex2.approx.f32 %f3, %f3;
    add.f32 %f3, %f3, 0f3F800000;
    div.rn.f32 %f4, 0f3F800000, %f3;
    mul.f32 %f5, %f2, %f4;
    st.global.f32 [%rd2], %f5;
DONE:
    ret;
}}
"
    )
}

/// PTX for `hyper_mix(normed, gates, out, count, embd, streams)`:
/// `first = (i / embd) * streams * embd + i % embd; out[i] = sum_s(normed[first + s*embd] * sigmoid(gates[first + s*embd])) / streams`.
pub fn ptx_hyper_mix() -> String {
    format!(
        "{HEADER}.visible .entry hyper_mix(
    .param .u64 pnormed,
    .param .u64 pgates,
    .param .u64 pout,
    .param .u32 pcount,
    .param .u32 pembd,
    .param .u32 pstreams
)
{{
    .reg .pred %p<2>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<6>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [pcount];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [pnormed];
    ld.param.u64 %rd1, [pgates];
    ld.param.u64 %rd2, [pout];
    ld.param.u32 %r5, [pembd];
    ld.param.u32 %r6, [pstreams];

    div.u32 %r7, %r3, %r5;
    rem.u32 %r8, %r3, %r5;
    mul.lo.u32 %r7, %r7, %r6;
    mad.lo.u32 %r9, %r7, %r5, %r8;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r10, 0;
LOOP:
    setp.ge.u32 %p1, %r10, %r6;
    @%p1 bra LOOP_END;
    mad.lo.u32 %r11, %r10, %r5, %r9;
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd5];
    mul.f32 %f3, %f2, 0fBFB8AA3B;
    ex2.approx.f32 %f3, %f3;
    add.f32 %f3, %f3, 0f3F800000;
    div.rn.f32 %f4, 0f3F800000, %f3;
    fma.rn.f32 %f0, %f1, %f4, %f0;
    add.u32 %r10, %r10, 1;
    bra LOOP;
LOOP_END:
    cvt.rn.f32.u32 %f5, %r6;
    div.rn.f32 %f0, %f0, %f5;
    mul.wide.u32 %rd6, %r3, 4;
    add.u64 %rd7, %rd2, %rd6;
    st.global.f32 [%rd7], %f0;
DONE:
    ret;
}}
"
    )
}

/// PTX for `hyper_share(x, block, weights, out, count, embd, streams)`:
/// `stream = i / embd; out[i] = x[i] + block[(stream / streams) * embd + i % embd] * 2.0 * sigmoid(weights[stream] / streams)`.
pub fn ptx_hyper_share() -> String {
    format!(
        "{HEADER}.visible .entry hyper_share(
    .param .u64 px,
    .param .u64 pblock,
    .param .u64 pweights,
    .param .u64 pout,
    .param .u32 pcount,
    .param .u32 pembd,
    .param .u32 pstreams
)
{{
    .reg .pred %p0;
    .reg .u32 %r<11>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<8>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [pcount];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [px];
    ld.param.u64 %rd1, [pblock];
    ld.param.u64 %rd2, [pweights];
    ld.param.u64 %rd3, [pout];
    ld.param.u32 %r5, [pembd];
    ld.param.u32 %r6, [pstreams];

    div.u32 %r7, %r3, %r5;
    rem.u32 %r8, %r3, %r5;
    div.u32 %r9, %r7, %r6;
    mad.lo.u32 %r10, %r9, %r5, %r8;

    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd0, %rd4;
    ld.global.f32 %f0, [%rd5];

    mul.wide.u32 %rd6, %r10, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.f32 %f1, [%rd7];

    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd9, %rd2, %rd8;
    ld.global.f32 %f2, [%rd9];

    cvt.rn.f32.u32 %f3, %r6;
    div.rn.f32 %f4, %f2, %f3;
    mul.f32 %f4, %f4, 0fBFB8AA3B;
    ex2.approx.f32 %f4, %f4;
    add.f32 %f4, %f4, 0f3F800000;
    div.rn.f32 %f5, 0f40000000, %f4;
    fma.rn.f32 %f6, %f1, %f5, %f0;

    add.u64 %rd10, %rd3, %rd4;
    st.global.f32 [%rd10], %f6;
DONE:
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

/// PTX for batched per-stream RMSNorm `norm_streams(x, scales, out, embd, streams, eps)`:
/// Grid `(n * streams, 1, 1)`, block `(128, 1, 1)`, 16 bytes dynamic smem (4 warps).
/// Each CTA normalizes one stream vector of length `embd` using `scales[s * embd .. (s + 1) * embd]`.
pub fn ptx_norm_streams() -> String {
    format!(
        "{HEADER}.extern .shared .align 16 .b8 smem[];

.visible .entry norm_streams(
    .param .u64 px,
    .param .u64 pscales,
    .param .u64 pout,
    .param .u32 pembd,
    .param .u32 pstreams,
    .param .f32 peps
)
{{
    .reg .pred %p<3>;
    .reg .u32 %r<14>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<8>;
    .reg .b32 %b<2>;

    mov.u32 %r0, %ctaid.x;   // row = t * streams + s
    mov.u32 %r1, %tid.x;     // 0..127
    ld.param.u64 %rd0, [px];
    ld.param.u64 %rd1, [pscales];
    ld.param.u64 %rd2, [pout];
    ld.param.u32 %r2, [pembd];
    ld.param.u32 %r3, [pstreams];
    ld.param.f32 %f6, [peps];

    rem.u32 %r4, %r0, %r3;   // s = row % streams
    mul.lo.u32 %r5, %r0, %r2;
    cvt.u64.u32 %rd3, %r5;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3; // x_row
    add.u64 %rd5, %rd2, %rd3; // out_row

    mul.lo.u32 %r6, %r4, %r2;
    cvt.u64.u32 %rd6, %r6;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd1, %rd6; // w_stream

    mov.f32 %f0, 0f00000000;
    mov.u32 %r7, %r1;
SUM_LOOP:
    setp.ge.u32 %p0, %r7, %r2;
    @%p0 bra SUM_DONE;
    cvt.u64.u32 %rd7, %r7;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd4, %rd7;
    ld.global.f32 %f1, [%rd8];
    fma.rn.f32 %f0, %f1, %f1, %f0;
    add.u32 %r7, %r7, 128;
    bra SUM_LOOP;
SUM_DONE:
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 16, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 8, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 4, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 2, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 1, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;

    shr.u32 %r8, %r1, 5;
    and.b32 %r9, %r1, 31;
    cvta.shared.u64 %rd9, smem;
    setp.eq.u32 %p1, %r9, 0;
    @!%p1 bra WAIT_S;
    cvt.u64.u32 %rd10, %r8;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd9, %rd10;
    st.f32 [%rd10], %f0;
WAIT_S:
    bar.sync 0;
    ld.f32 %f0, [%rd9];
    ld.f32 %f2, [%rd9+4];
    add.f32 %f0, %f0, %f2;
    ld.f32 %f2, [%rd9+8];
    add.f32 %f0, %f0, %f2;
    ld.f32 %f2, [%rd9+12];
    add.f32 %f0, %f0, %f2;

    cvt.rn.f32.u32 %f3, %r2;
    div.rn.f32 %f0, %f0, %f3;
    add.f32 %f0, %f0, %f6;
    sqrt.rn.f32 %f0, %f0;
    div.rn.f32 %f4, 0f3F800000, %f0;

    mov.u32 %r7, %r1;
OUT_LOOP:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra DONE;
    cvt.u64.u32 %rd7, %r7;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd4, %rd7;
    add.u64 %rd10, %rd6, %rd7;
    add.u64 %rd11, %rd5, %rd7;
    ld.global.f32 %f1, [%rd8];
    ld.global.f32 %f5, [%rd10];
    mul.f32 %f1, %f1, %f4;
    mul.f32 %f1, %f1, %f5;
    st.global.f32 [%rd11], %f1;
    add.u32 %r7, %r7, 128;
    bra OUT_LOOP;
DONE:
    ret;
}}
"
    )
}

/// PTX for `moe_gather(src, dst, idx, m, d)`:
/// `dst[i * d + col] = src[idx[i] * d + col]` for `i in [0, m)`, `col in [0, d)`.
pub fn ptx_moe_gather() -> String {
    format!(
        "{HEADER}.visible .entry moe_gather(
    .param .u64 psrc,
    .param .u64 pdst,
    .param .u64 pidx,
    .param .u32 pm,
    .param .u32 pd
)
{{
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<9>;
    .reg .f32 %f0;

    mov.u32 %r0, %ctaid.x;
    ld.param.u32 %r1, [pm];
    setp.ge.u32 %p0, %r0, %r1;
    @%p0 bra DONE;
    mov.u32 %r2, %ctaid.y;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    ld.param.u32 %r6, [pd];
    setp.ge.u32 %p1, %r5, %r6;
    @%p1 bra DONE;

    ld.param.u64 %rd0, [psrc];
    ld.param.u64 %rd1, [pdst];
    ld.param.u64 %rd2, [pidx];
    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd2, %rd3;
    ld.global.u32 %r7, [%rd4];

    mad.lo.u32 %r7, %r7, %r6, %r5;
    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.f32 %f0, [%rd6];

    mad.lo.u32 %r7, %r0, %r6, %r5;
    mul.wide.u32 %rd7, %r7, 4;
    add.u64 %rd8, %rd1, %rd7;
    st.global.f32 [%rd8], %f0;
DONE:
    ret;
}}
"
    )
}

/// PTX for `moe_scatter_add(src, dst, idx, w, m, d)`:
/// `dst[idx[i] * d + col] += w[i] * src[i * d + col]` for `i in [0, m)`, `col in [0, d)`.
/// Rows in one launch are accumulated sequentially on the stream (safe across experts when distinct per launch).
pub fn ptx_moe_scatter_add() -> String {
    format!(
        "{HEADER}.visible .entry moe_scatter_add(
    .param .u64 psrc,
    .param .u64 pdst,
    .param .u64 pidx,
    .param .u64 pw,
    .param .u32 pm,
    .param .u32 pd
)
{{
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<4>;

    mov.u32 %r0, %ctaid.x;
    ld.param.u32 %r1, [pm];
    setp.ge.u32 %p0, %r0, %r1;
    @%p0 bra DONE;
    mov.u32 %r2, %ctaid.y;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    ld.param.u32 %r6, [pd];
    setp.ge.u32 %p1, %r5, %r6;
    @%p1 bra DONE;

    ld.param.u64 %rd0, [psrc];
    ld.param.u64 %rd1, [pdst];
    ld.param.u64 %rd2, [pidx];
    ld.param.u64 %rd3, [pw];
    mul.wide.u32 %rd4, %r0, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.u32 %r7, [%rd5];
    add.u64 %rd6, %rd3, %rd4;
    ld.global.f32 %f0, [%rd6];

    mad.lo.u32 %r2, %r0, %r6, %r5;
    mul.wide.u32 %rd7, %r2, 4;
    add.u64 %rd8, %rd0, %rd7;
    ld.global.f32 %f1, [%rd8];

    mad.lo.u32 %r7, %r7, %r6, %r5;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd9, %rd1, %rd9;
    ld.global.f32 %f2, [%rd9];
    fma.rn.f32 %f3, %f0, %f1, %f2;
    st.global.f32 [%rd9], %f3;
DONE:
    ret;
}}
"
    )
}

/// PTX for fused `hyper_share_norm_streams(x, block, weights, scales, out_norm, embd, streams, eps)`:
/// updates `x[row, c] += block[row/streams, c] * 2 * sigmoid(weights[row] / streams)` in-place
/// and writes per-stream RMSNorm `out_norm[row, c] = x[row, c] * rsqrt(mean(x[row]^2) + eps) * scales[row%streams, c]`.
pub fn ptx_hyper_share_norm_streams() -> String {
    format!(
        "{HEADER}.visible .entry hyper_share_norm_streams(
    .param .u64 px,
    .param .u64 pblock,
    .param .u64 pweights,
    .param .u64 pscales,
    .param .u64 pout_norm,
    .param .u32 pembd,
    .param .u32 pstreams,
    .param .f32 peps
)
{{
    .shared .align 4 .b8 smem[16];
    .reg .pred %p<3>;
    .reg .b32 %b<2>;
    .reg .u32 %r<11>;
    .reg .u64 %rd<15>;
    .reg .f32 %f<10>;

    mov.u32 %r0, %ctaid.x;   // row = t * streams + s
    mov.u32 %r1, %tid.x;     // 0..127
    ld.param.u64 %rd0, [px];
    ld.param.u64 %rd1, [pblock];
    ld.param.u64 %rd2, [pweights];
    ld.param.u64 %rd3, [pscales];
    ld.param.u64 %rd4, [pout_norm];
    ld.param.u32 %r2, [pembd];
    ld.param.u32 %r3, [pstreams];
    ld.param.f32 %f6, [peps];

    div.u32 %r4, %r0, %r3;   // t = row / streams
    rem.u32 %r5, %r0, %r3;   // s = row % streams

    // gain = 2.0 * sigmoid(weights[row] / streams)
    cvt.u64.u32 %rd5, %r0;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd2, %rd5;
    ld.global.f32 %f7, [%rd5];
    cvt.rn.f32.u32 %f8, %r3;
    div.rn.f32 %f7, %f7, %f8;
    mul.f32 %f7, %f7, 0fBFB8AA3B;
    ex2.approx.f32 %f7, %f7;
    add.f32 %f7, %f7, 0f3F800000;
    div.rn.f32 %f7, 0f40000000, %f7;

    mul.lo.u32 %r6, %r0, %r2;
    cvt.u64.u32 %rd6, %r6;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd0, %rd6; // x_row
    add.u64 %rd8, %rd4, %rd6; // out_row

    mul.lo.u32 %r6, %r4, %r2;
    cvt.u64.u32 %rd9, %r6;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd1, %rd9; // block_row

    mul.lo.u32 %r6, %r5, %r2;
    cvt.u64.u32 %rd10, %r6;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd3, %rd10; // w_stream

    mov.f32 %f0, 0f00000000;
    mov.u32 %r7, %r1;
SUM_LOOP:
    setp.ge.u32 %p0, %r7, %r2;
    @%p0 bra SUM_DONE;
    cvt.u64.u32 %rd11, %r7;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd7, %rd11;
    add.u64 %rd13, %rd9, %rd11;
    ld.global.f32 %f1, [%rd12];
    ld.global.f32 %f9, [%rd13];
    fma.rn.f32 %f1, %f9, %f7, %f1;
    st.global.f32 [%rd12], %f1;
    fma.rn.f32 %f0, %f1, %f1, %f0;
    add.u32 %r7, %r7, 128;
    bra SUM_LOOP;
SUM_DONE:
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 16, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 8, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 4, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 2, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 1, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;

    shr.u32 %r8, %r1, 5;
    and.b32 %r9, %r1, 31;
    cvta.shared.u64 %rd14, smem;
    setp.eq.u32 %p1, %r9, 0;
    @!%p1 bra WAIT_S;
    cvt.u64.u32 %rd11, %r8;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd14, %rd11;
    st.f32 [%rd11], %f0;
WAIT_S:
    bar.sync 0;
    ld.f32 %f0, [%rd14];
    ld.f32 %f2, [%rd14+4];
    add.f32 %f0, %f0, %f2;
    ld.f32 %f2, [%rd14+8];
    add.f32 %f0, %f0, %f2;
    ld.f32 %f2, [%rd14+12];
    add.f32 %f0, %f0, %f2;

    cvt.rn.f32.u32 %f3, %r2;
    div.rn.f32 %f0, %f0, %f3;
    add.f32 %f0, %f0, %f6;
    sqrt.rn.f32 %f0, %f0;
    div.rn.f32 %f4, 0f3F800000, %f0;

    mov.u32 %r7, %r1;
OUT_LOOP:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra DONE;
    cvt.u64.u32 %rd11, %r7;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd7, %rd11;
    add.u64 %rd13, %rd10, %rd11;
    add.u64 %rd14, %rd8, %rd11;
    ld.global.f32 %f1, [%rd12];
    ld.global.f32 %f5, [%rd13];
    mul.f32 %f1, %f1, %f4;
    mul.f32 %f1, %f1, %f5;
    st.global.f32 [%rd14], %f1;
    add.u32 %r7, %r7, 128;
    bra OUT_LOOP;
DONE:
    ret;
}}
"
    )
}

/// PTX for `shared_sigmoid_gate(x_norm, gate_s, out, d)`:
/// one CTA (128 threads) per token `t` computes `factor = sigmoid(dot(x_norm[t, :], gate_s[:]))`
/// and scales `out[t, :] *= factor` in-place (eliminating `dtoh + sync` stalls per layer).
pub fn ptx_shared_sigmoid_gate() -> String {
    format!(
        "{HEADER}.visible .entry shared_sigmoid_gate(
    .param .u64 px,
    .param .u64 pg,
    .param .u64 pout,
    .param .u32 pd
)
{{
    .shared .align 4 .b8 smem[16];
    .reg .pred %p<3>;
    .reg .b32 %b<2>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<5>;

    mov.u32 %r0, %ctaid.x; // token t
    mov.u32 %r1, %tid.x;   // 0..127
    ld.param.u64 %rd0, [px];
    ld.param.u64 %rd1, [pg];
    ld.param.u64 %rd2, [pout];
    ld.param.u32 %r2, [pd];

    mul.lo.u32 %r3, %r0, %r2;
    cvt.u64.u32 %rd3, %r3;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3; // x_row
    add.u64 %rd5, %rd2, %rd3; // out_row

    mov.f32 %f0, 0f00000000;
    mov.u32 %r4, %r1;
DOT_LOOP:
    setp.ge.u32 %p0, %r4, %r2;
    @%p0 bra DOT_DONE;
    cvt.u64.u32 %rd6, %r4;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6;
    add.u64 %rd8, %rd1, %rd6;
    ld.global.f32 %f1, [%rd7];
    ld.global.f32 %f2, [%rd8];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r4, %r4, 128;
    bra DOT_LOOP;
DOT_DONE:
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 16, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 8, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 4, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 2, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 1, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;

    shr.u32 %r3, %r1, 5;
    and.b32 %r4, %r1, 31;
    cvta.shared.u64 %rd9, smem;
    setp.eq.u32 %p1, %r4, 0;
    @!%p1 bra WAIT_DOT;
    cvt.u64.u32 %rd6, %r3;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd9, %rd6;
    st.f32 [%rd6], %f0;
WAIT_DOT:
    bar.sync 0;
    ld.f32 %f0, [%rd9];
    ld.f32 %f2, [%rd9+4];
    add.f32 %f0, %f0, %f2;
    ld.f32 %f2, [%rd9+8];
    add.f32 %f0, %f0, %f2;
    ld.f32 %f2, [%rd9+12];
    add.f32 %f0, %f0, %f2;

    mul.f32 %f0, %f0, 0fBFB8AA3B;
    ex2.approx.f32 %f0, %f0;
    add.f32 %f0, %f0, 0f3F800000;
    div.rn.f32 %f4, 0f3F800000, %f0;

    mov.u32 %r4, %r1;
SCALE_LOOP:
    setp.ge.u32 %p2, %r4, %r2;
    @%p2 bra DONE;
    cvt.u64.u32 %rd6, %r4;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.f32 %f1, [%rd7];
    mul.f32 %f1, %f1, %f4;
    st.global.f32 [%rd7], %f1;
    add.u32 %r4, %r4, 128;
    bra SCALE_LOOP;
DONE:
    ret;
}}
"
    )
}

/// PTX for `moe_sum_rows(src, dst, rows, d, add)`:
/// sums `rows` contiguous `f32` vectors of length `d` in `src` and either stores (`add == 0`)
/// or accumulates (`add != 0`) into `dst[0..d]`.
pub fn ptx_moe_sum_rows() -> String {
    format!(
        "{HEADER}.visible .entry moe_sum_rows(
    .param .u64 psrc,
    .param .u64 pdst,
    .param .u32 prows,
    .param .u32 pd,
    .param .u32 padd
)
{{
    .reg .pred %p<3>;
    .reg .u32 %r<7>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<3>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [pd];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [psrc];
    ld.param.u64 %rd1, [pdst];
    ld.param.u32 %r5, [prows];
    mul.wide.u32 %rd2, %r3, 4;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd0, %rd2;
    add.u64 %rd5, %rd1, %rd2;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    ld.global.f32 %f1, [%rd4];
    add.f32 %f0, %f0, %f1;
    add.u64 %rd4, %rd4, %rd3;
    add.u32 %r6, %r6, 1;
    bra LOOP;
STORE:
    ld.param.u32 %r6, [padd];
    setp.ne.u32 %p2, %r6, 0;
    @%p2 bra ACC;
    st.global.f32 [%rd5], %f0;
    bra DONE;
ACC:
    ld.global.f32 %f2, [%rd5];
    add.f32 %f0, %f0, %f2;
    st.global.f32 [%rd5], %f0;
DONE:
    ret;
}}
"
    )
}

/// PTX for `hyper_down_inject_low_q8_0(normed, down_w, inj_w, proj_out, inj_out, wide, rank, streams)`:
/// fuses `Q8_0` `down` (`rank x wide`), optional `Q8_0` `inject` (`streams x wide`), and `hyper_low`
/// (`v = dot / streams; proj_out[row] = v * sigmoid(v)`) into a single `sm_52`-safe launch.
/// Grid `(rank + n_inj, 1, 1)`, block `(128, 1, 1)` (4 warps/CTA, 16 B shared memory).
/// Uses 2-byte-aligned `ld.global.u16` + `bfe.s32` (safe for 34 B `Q8_0` stride; no `ld.global.s8`),
/// and generic `st.f32` / `ld.f32` after `cvta.shared.u64`.
pub fn ptx_hyper_down_inject_low_q8_0() -> String {
    format!(
        "{HEADER}.visible .entry hyper_down_inject_low_q8_0(
    .param .u64 pnorm,
    .param .u64 pdown,
    .param .u64 pinj,
    .param .u64 pproj,
    .param .u64 pinj_out,
    .param .u32 pwide,
    .param .u32 prank,
    .param .u32 pstreams
)
{{
    .shared .align 4 .b8 smem_w[16];
    .reg .pred %p<5>;
    .reg .b16 %h0;
    .reg .b32 %b<2>;
    .reg .u32 %r<16>;
    .reg .s32 %s<2>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<8>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd0, [pnorm];
    ld.param.u64 %rd1, [pdown];
    ld.param.u64 %rd2, [pinj];
    ld.param.u64 %rd3, [pproj];
    ld.param.u64 %rd4, [pinj_out];
    ld.param.u32 %r2, [pwide];
    ld.param.u32 %r3, [prank];
    ld.param.u32 %r4, [pstreams];

    shr.u32 %r5, %r2, 5;
    mul.lo.u32 %r6, %r5, 34;

    setp.lt.u32 %p0, %r0, %r3;
    @%p0 bra USE_DOWN;
    sub.u32 %r7, %r0, %r3;
    setp.eq.u64 %p1, %rd2, 0;
    @%p1 bra EXIT;
    mul.wide.u32 %rd5, %r7, %r6;
    add.u64 %rd6, %rd2, %rd5;
    bra DOT_START;
USE_DOWN:
    mov.u32 %r7, %r0;
    mul.wide.u32 %rd5, %r7, %r6;
    add.u64 %rd6, %rd1, %rd5;
DOT_START:
    shr.u32 %r8, %r1, 5;
    and.b32 %r9, %r1, 31;
    shr.u32 %r10, %r9, 4;
    and.b32 %r11, %r9, 15;
    shl.b32 %r12, %r8, 1;
    add.u32 %r12, %r12, %r10;
    mov.f32 %f0, 0f00000000;
BLK_LOOP:
    setp.ge.u32 %p2, %r12, %r5;
    @%p2 bra BLK_DONE;
    mul.wide.u32 %rd7, %r12, 34;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.u16 %h0, [%rd7];
    cvt.f32.f16 %f1, %h0;
    shl.b32 %r13, %r11, 1;
    cvt.u64.u32 %rd8, %r13;
    add.u64 %rd9, %rd7, %rd8;
    add.u64 %rd9, %rd9, 2;
    ld.global.u16 %h0, [%rd9];
    cvt.u32.u16 %r14, %h0;
    bfe.s32 %s0, %r14, 0, 8;
    bfe.s32 %s1, %r14, 8, 8;
    cvt.rn.f32.s32 %f2, %s0;
    cvt.rn.f32.s32 %f3, %s1;
    shl.b32 %r15, %r12, 5;
    add.u32 %r15, %r15, %r13;
    cvt.u64.u32 %rd10, %r15;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd0, %rd10;
    ld.global.f32 %f4, [%rd10];
    ld.global.f32 %f5, [%rd10+4];
    mul.f32 %f6, %f2, %f4;
    fma.rn.f32 %f6, %f3, %f5, %f6;
    fma.rn.f32 %f0, %f1, %f6, %f0;
    add.u32 %r12, %r12, 8;
    bra BLK_LOOP;
BLK_DONE:
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 16, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 8, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 4, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 2, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 1, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;

    cvta.shared.u64 %rd11, smem_w;
    setp.eq.u32 %p3, %r9, 0;
    @!%p3 bra WAIT_W;
    cvt.u64.u32 %rd8, %r8;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd11, %rd8;
    st.f32 [%rd8], %f0;
WAIT_W:
    bar.sync 0;
    setp.eq.u32 %p4, %r1, 0;
    @!%p4 bra EXIT;
    ld.f32 %f0, [%rd11];
    ld.f32 %f1, [%rd11+4];
    add.f32 %f0, %f0, %f1;
    ld.f32 %f1, [%rd11+8];
    add.f32 %f0, %f0, %f1;
    ld.f32 %f1, [%rd11+12];
    add.f32 %f0, %f0, %f1;

    @%p0 bra STORE_DOWN;
    cvt.u64.u32 %rd8, %r7;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd4, %rd8;
    st.global.f32 [%rd8], %f0;
    bra EXIT;
STORE_DOWN:
    cvt.rn.f32.u32 %f2, %r4;
    div.rn.f32 %f3, %f0, %f2;
    mul.f32 %f4, %f3, 0fBFB8AA3B;
    ex2.approx.f32 %f4, %f4;
    add.f32 %f4, %f4, 0f3F800000;
    div.rn.f32 %f5, 0f3F800000, %f4;
    mul.f32 %f3, %f3, %f5;
    cvt.u64.u32 %rd8, %r7;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd3, %rd8;
    st.global.f32 [%rd8], %f3;
EXIT:
    ret;
}}
"
    )
}

/// PTX for `hyper_up_mix_q8_0(low_proj, up_w, normed, out, rank, embd, streams)` (`n == 1`, `streams <= 4`, `rank <= 512`, `rank % 32 == 0`):
/// fuses `Q8_0` `up` GEMV and `hyper_mix` into a single `sm_52`-safe launch.
/// Grid `(embd, 1, 1)`, block `(128, 1, 1)` (1 warp per stream `s`, 2B-aligned `ld.global.u16` + `bfe.s32`,
/// generic `st.f32` / `ld.f32` after `cvta.shared.u64`).
pub fn ptx_hyper_up_mix_q8_0() -> String {
    format!(
        "{HEADER}.visible .entry hyper_up_mix_q8_0(
    .param .u64 plow,
    .param .u64 pup,
    .param .u64 pnorm,
    .param .u64 pout,
    .param .u32 prank,
    .param .u32 pembd,
    .param .u32 pstreams
)
{{
    .shared .align 4 .b8 smem_low[2048];
    .shared .align 4 .b8 smem_s[32];
    .reg .pred %p<5>;
    .reg .b16 %h0;
    .reg .b32 %b<2>;
    .reg .u32 %r<16>;
    .reg .s32 %s<2>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<8>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd0, [plow];
    ld.param.u64 %rd1, [pup];
    ld.param.u64 %rd2, [pnorm];
    ld.param.u64 %rd3, [pout];
    ld.param.u32 %r2, [prank];
    ld.param.u32 %r3, [pembd];
    ld.param.u32 %r4, [pstreams];
    setp.ge.u32 %p0, %r0, %r3;
    @%p0 bra EXIT;

    cvta.shared.u64 %rd4, smem_low;
    mov.u32 %r5, %r1;
LOAD_LOW:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra LOW_DONE;
    cvt.u64.u32 %rd5, %r5;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd0, %rd5;
    ld.global.f32 %f0, [%rd6];
    add.u64 %rd7, %rd4, %rd5;
    st.f32 [%rd7], %f0;
    add.u32 %r5, %r5, 128;
    bra LOAD_LOW;
LOW_DONE:
    bar.sync 0;

    shr.u32 %r6, %r1, 5;
    and.b32 %r7, %r1, 31;
    setp.ge.u32 %p2, %r6, %r4;
    @%p2 bra AFTER_DOT;

    shr.u32 %r8, %r2, 5;
    mul.lo.u32 %r9, %r8, 34;
    mad.lo.u32 %r10, %r6, %r3, %r0;
    mul.wide.u32 %rd8, %r10, %r9;
    add.u64 %rd8, %rd1, %rd8;

    shr.u32 %r11, %r7, 4;
    and.b32 %r12, %r7, 15;
    shl.b32 %r13, %r12, 1;
    mov.u32 %r14, %r11;
    mov.f32 %f0, 0f00000000;
BLK_LOOP:
    setp.ge.u32 %p3, %r14, %r8;
    @%p3 bra BLK_DONE;
    mul.wide.u32 %rd9, %r14, 34;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u16 %h0, [%rd9];
    cvt.f32.f16 %f1, %h0;
    cvt.u64.u32 %rd10, %r13;
    add.u64 %rd10, %rd9, %rd10;
    add.u64 %rd10, %rd10, 2;
    ld.global.u16 %h0, [%rd10];
    cvt.u32.u16 %r15, %h0;
    bfe.s32 %s0, %r15, 0, 8;
    bfe.s32 %s1, %r15, 8, 8;
    cvt.rn.f32.s32 %f2, %s0;
    cvt.rn.f32.s32 %f3, %s1;
    shl.b32 %r15, %r14, 5;
    add.u32 %r15, %r15, %r13;
    cvt.u64.u32 %rd11, %r15;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd4, %rd11;
    ld.f32 %f4, [%rd11];
    ld.f32 %f5, [%rd11+4];
    mul.f32 %f6, %f2, %f4;
    fma.rn.f32 %f6, %f3, %f5, %f6;
    fma.rn.f32 %f0, %f1, %f6, %f0;
    add.u32 %r14, %r14, 2;
    bra BLK_LOOP;
BLK_DONE:
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 16, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 8, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 4, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 2, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 1, 31, 0xffffffff;
    mov.b32 %f2, %b1;
    add.f32 %f0, %f0, %f2;

    setp.eq.u32 %p4, %r7, 0;
    @!%p4 bra AFTER_DOT;
    mul.f32 %f2, %f0, 0fBFB8AA3B;
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3F800000;
    div.rn.f32 %f3, 0f3F800000, %f2;
    cvt.u64.u32 %rd10, %r10;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    ld.global.f32 %f7, [%rd10];
    mul.f32 %f7, %f7, %f3;
    cvta.shared.u64 %rd11, smem_s;
    cvt.u64.u32 %rd10, %r6;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd11, %rd10;
    st.f32 [%rd11], %f7;
AFTER_DOT:
    bar.sync 0;
    setp.eq.u32 %p4, %r1, 0;
    @!%p4 bra EXIT;
    cvta.shared.u64 %rd11, smem_s;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r14, 0;
SUM_S:
    setp.ge.u32 %p1, %r14, %r4;
    @%p1 bra STORE;
    cvt.u64.u32 %rd10, %r14;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd11, %rd10;
    ld.f32 %f1, [%rd10];
    add.f32 %f0, %f0, %f1;
    add.u32 %r14, %r14, 1;
    bra SUM_S;
STORE:
    cvt.rn.f32.u32 %f2, %r4;
    div.rn.f32 %f0, %f0, %f2;
    cvt.u64.u32 %rd10, %r0;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd3, %rd10;
    st.global.f32 [%rd10], %f0;
EXIT:
    ret;
}}
"
    )
}

/// Compiled hyper-connection kernels bound to a CUDA context.
pub struct HyperOps {
    api: Arc<GraphApi>,
    repeat: *mut c_void,
    low: *mut c_void,
    mix: *mut c_void,
    share: *mut c_void,
    norm_streams: *mut c_void,
    share_norm_streams: *mut c_void,
    shared_sigmoid_gate: *mut c_void,
    moe_gather: *mut c_void,
    moe_scatter_add: *mut c_void,
    moe_sum_rows: *mut c_void,
    down_inject_low_q8_0: *mut c_void,
    up_mix_q8_0: *mut c_void,
}

// SAFETY: CUDA function handles are immutable once loaded on the context.
unsafe impl Send for HyperOps {}
unsafe impl Sync for HyperOps {}

impl HyperOps {
    /// Compiles all hyper-connection kernels on the current CUDA context.
    ///
    /// # Safety
    /// A valid CUDA context must be current on the calling thread.
    pub unsafe fn new(api: Arc<GraphApi>) -> Result<HyperOps, String> {
        Ok(HyperOps {
            repeat: compile(&api, &ptx_hyper_repeat(), "hyper_repeat")?,
            low: compile(&api, &ptx_hyper_low(), "hyper_low")?,
            mix: compile(&api, &ptx_hyper_mix(), "hyper_mix")?,
            share: compile(&api, &ptx_hyper_share(), "hyper_share")?,
            norm_streams: compile(&api, &ptx_norm_streams(), "norm_streams")?,
            share_norm_streams: compile(&api, &ptx_hyper_share_norm_streams(), "hyper_share_norm_streams")?,
            shared_sigmoid_gate: compile(&api, &ptx_shared_sigmoid_gate(), "shared_sigmoid_gate")?,
            moe_gather: compile(&api, &ptx_moe_gather(), "moe_gather")?,
            moe_scatter_add: compile(&api, &ptx_moe_scatter_add(), "moe_scatter_add")?,
            moe_sum_rows: compile(&api, &ptx_moe_sum_rows(), "moe_sum_rows")?,
            down_inject_low_q8_0: compile(&api, &ptx_hyper_down_inject_low_q8_0(), "hyper_down_inject_low_q8_0")?,
            up_mix_q8_0: compile(&api, &ptx_hyper_up_mix_q8_0(), "hyper_up_mix_q8_0")?,
            api,
        })
    }

    /// Launches fused `Q8_0` `down` + optional `inject` + `hyper_low` for `n == 1` (`wide % 32 == 0`).
    ///
    /// # Safety
    /// Device pointers must be valid for the matrix and vector sizes on the current context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_down_inject_low_q8_0(
        &self,
        stream: &Stream,
        norm: DevPtr,
        down_w: DevPtr,
        inj_w: DevPtr,
        proj_out: DevPtr,
        inj_out: DevPtr,
        wide: u32,
        rank: u32,
        streams: u32,
        n_inj: u32,
    ) -> Result<(), String> {
        let grid = rank.saturating_add(n_inj);
        if grid == 0 || wide == 0 || streams == 0 {
            return Ok(());
        }
        let mut params = [
            (&norm as *const u64).cast::<c_void>().cast_mut(),
            (&down_w as *const u64).cast::<c_void>().cast_mut(),
            (&inj_w as *const u64).cast::<c_void>().cast_mut(),
            (&proj_out as *const u64).cast::<c_void>().cast_mut(),
            (&inj_out as *const u64).cast::<c_void>().cast_mut(),
            (&wide as *const u32).cast::<c_void>().cast_mut(),
            (&rank as *const u32).cast::<c_void>().cast_mut(),
            (&streams as *const u32).cast::<c_void>().cast_mut(),
        ];
        let rc =
            (self.api.launch)(self.down_inject_low_q8_0, grid, 1, 1, 128, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("hyper_down_inject_low_q8_0 launch failed: {rc}"));
        }
        Ok(())
    }

    /// Launches fused `Q8_0` `up` GEMV + `hyper_mix` for `n == 1`, `streams <= 4`, `rank <= 512`, `rank % 32 == 0`.
    ///
    /// # Safety
    /// Device pointers must be valid for the matrix and vector sizes on the current context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_up_mix_q8_0(
        &self,
        stream: &Stream,
        low_proj: DevPtr,
        up_w: DevPtr,
        norm: DevPtr,
        out: DevPtr,
        rank: u32,
        embd: u32,
        streams: u32,
    ) -> Result<(), String> {
        if embd == 0 || rank == 0 || streams == 0 {
            return Ok(());
        }
        let mut params = [
            (&low_proj as *const u64).cast::<c_void>().cast_mut(),
            (&up_w as *const u64).cast::<c_void>().cast_mut(),
            (&norm as *const u64).cast::<c_void>().cast_mut(),
            (&out as *const u64).cast::<c_void>().cast_mut(),
            (&rank as *const u32).cast::<c_void>().cast_mut(),
            (&embd as *const u32).cast::<c_void>().cast_mut(),
            (&streams as *const u32).cast::<c_void>().cast_mut(),
        ];
        let rc = (self.api.launch)(self.up_mix_q8_0, embd, 1, 1, 128, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("hyper_up_mix_q8_0 launch failed: {rc}"));
        }
        Ok(())
    }

    /// Sums `rows` contiguous `f32` vectors of length `d` in `src` into `dst` (accumulating when `add` is true).
    ///
    /// # Safety
    /// `src` must hold `rows * d` f32s and `dst` must hold `d` f32s on the current context.
    pub unsafe fn launch_moe_sum_rows(
        &self,
        stream: &Stream,
        src: DevPtr,
        dst: DevPtr,
        rows: u32,
        d: u32,
        add: bool,
    ) -> Result<(), String> {
        if rows == 0 || d == 0 {
            return Ok(());
        }
        let add_u: u32 = u32::from(add);
        let mut params = [
            (&src as *const u64).cast::<c_void>().cast_mut(),
            (&dst as *const u64).cast::<c_void>().cast_mut(),
            (&rows as *const u32).cast::<c_void>().cast_mut(),
            (&d as *const u32).cast::<c_void>().cast_mut(),
            (&add_u as *const u32).cast::<c_void>().cast_mut(),
        ];
        let grid_x: c_uint = d.div_ceil(BLOCK);
        let rc =
            (self.api.launch)(self.moe_sum_rows, grid_x, 1, 1, BLOCK, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("moe_sum_rows launch failed: {rc}"));
        }
        Ok(())
    }

    /// Gathers `m` rows of length `d` indexed by `idx` from `src` into `dst`.
    ///
    /// # Safety
    /// All pointers must be valid for the indexed spans on the current context.
    pub unsafe fn launch_moe_gather(&self, stream: &Stream, src: DevPtr, dst: DevPtr, idx: DevPtr, m: u32, d: u32) -> Result<(), String> {
        if m == 0 || d == 0 {
            return Ok(());
        }
        let mut params = [
            (&src as *const u64).cast::<c_void>().cast_mut(),
            (&dst as *const u64).cast::<c_void>().cast_mut(),
            (&idx as *const u64).cast::<c_void>().cast_mut(),
            (&m as *const u32).cast::<c_void>().cast_mut(),
            (&d as *const u32).cast::<c_void>().cast_mut(),
        ];
        let grid_y: c_uint = d.div_ceil(BLOCK);
        let rc = (self.api.launch)(self.moe_gather, m, grid_y, 1, BLOCK, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("moe_gather launch failed: {rc}"));
        }
        Ok(())
    }

    /// Accumulates `w[i] * src[i, :]` into `dst[idx[i], :]` for `i in [0, m)`.
    ///
    /// # Safety
    /// Indices in `idx[0..m]` must be distinct within a single launch, and all pointers valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_moe_scatter_add(
        &self,
        stream: &Stream,
        src: DevPtr,
        dst: DevPtr,
        idx: DevPtr,
        w: DevPtr,
        m: u32,
        d: u32,
    ) -> Result<(), String> {
        if m == 0 || d == 0 {
            return Ok(());
        }
        let mut params = [
            (&src as *const u64).cast::<c_void>().cast_mut(),
            (&dst as *const u64).cast::<c_void>().cast_mut(),
            (&idx as *const u64).cast::<c_void>().cast_mut(),
            (&w as *const u64).cast::<c_void>().cast_mut(),
            (&m as *const u32).cast::<c_void>().cast_mut(),
            (&d as *const u32).cast::<c_void>().cast_mut(),
        ];
        let grid_y: c_uint = d.div_ceil(BLOCK);
        let rc =
            (self.api.launch)(self.moe_scatter_add, m, grid_y, 1, BLOCK, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("moe_scatter_add launch failed: {rc}"));
        }
        Ok(())
    }

    /// Launches batched per-stream RMSNorm over all `n * streams` vectors in a single kernel launch.
    ///
    /// # Safety
    /// `x` and `out` must hold `n * streams * embd` f32s and `scales` must hold `streams * embd` f32s.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_norm_streams(
        &self,
        stream: &Stream,
        x: DevPtr,
        scales: DevPtr,
        out: DevPtr,
        embd: u32,
        streams: u32,
        n: u32,
        eps: f32,
    ) -> Result<(), String> {
        let grid = n * streams;
        if grid == 0 || embd == 0 {
            return Ok(());
        }
        let mut params = [
            (&x as *const u64).cast::<c_void>().cast_mut(),
            (&scales as *const u64).cast::<c_void>().cast_mut(),
            (&out as *const u64).cast::<c_void>().cast_mut(),
            (&embd as *const u32).cast::<c_void>().cast_mut(),
            (&streams as *const u32).cast::<c_void>().cast_mut(),
            (&eps as *const f32).cast::<c_void>().cast_mut(),
        ];
        let rc = (self.api.launch)(self.norm_streams, grid, 1, 1, 128, 1, 1, 16, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("norm_streams launch failed: {rc}"));
        }
        Ok(())
    }

    /// Launches fused `hyper_share_norm_streams` updating `x` in-place and writing `out_norm`.
    ///
    /// # Safety
    /// `x`/`out_norm` must hold `n * streams * embd` f32s, `block` `n * embd`, `weights` `n * streams`,
    /// and `scales` `streams * embd`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_share_norm_streams(
        &self,
        stream: &Stream,
        x: DevPtr,
        block: DevPtr,
        weights: DevPtr,
        scales: DevPtr,
        out_norm: DevPtr,
        embd: u32,
        streams: u32,
        n: u32,
        eps: f32,
    ) -> Result<(), String> {
        let grid = n * streams;
        if grid == 0 || embd == 0 {
            return Ok(());
        }
        let mut params = [
            (&x as *const u64).cast::<c_void>().cast_mut(),
            (&block as *const u64).cast::<c_void>().cast_mut(),
            (&weights as *const u64).cast::<c_void>().cast_mut(),
            (&scales as *const u64).cast::<c_void>().cast_mut(),
            (&out_norm as *const u64).cast::<c_void>().cast_mut(),
            (&embd as *const u32).cast::<c_void>().cast_mut(),
            (&streams as *const u32).cast::<c_void>().cast_mut(),
            (&eps as *const f32).cast::<c_void>().cast_mut(),
        ];
        let rc =
            (self.api.launch)(self.share_norm_streams, grid, 1, 1, 128, 1, 1, 16, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("hyper_share_norm_streams launch failed: {rc}"));
        }
        Ok(())
    }

    /// Launches `shared_sigmoid_gate` over `n` tokens in a single kernel launch (zero host sync).
    ///
    /// # Safety
    /// `x_norm` and `out` must hold `n * d` f32s and `gate_s` must hold `d` f32s.
    pub unsafe fn launch_shared_sigmoid_gate(
        &self,
        stream: &Stream,
        x_norm: DevPtr,
        gate_s: DevPtr,
        out: DevPtr,
        d: u32,
        n: u32,
    ) -> Result<(), String> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let mut params = [
            (&x_norm as *const u64).cast::<c_void>().cast_mut(),
            (&gate_s as *const u64).cast::<c_void>().cast_mut(),
            (&out as *const u64).cast::<c_void>().cast_mut(),
            (&d as *const u32).cast::<c_void>().cast_mut(),
        ];
        let rc =
            (self.api.launch)(self.shared_sigmoid_gate, n, 1, 1, 128, 1, 1, 16, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("shared_sigmoid_gate launch failed: {rc}"));
        }
        Ok(())
    }

    /// Launches `hyper_repeat` for `n` tokens with `streams` streams of length `embd`.
    ///
    /// # Safety
    /// `inp` must hold `n * embd` f32s and `out` must hold `n * streams * embd` f32s.
    pub unsafe fn launch_repeat(&self, stream: &Stream, inp: DevPtr, out: DevPtr, n: u32, embd: u32, streams: u32) -> Result<(), String> {
        let count = n * streams * embd;
        if count == 0 {
            return Ok(());
        }
        let mut params = [
            (&inp as *const u64).cast::<c_void>().cast_mut(),
            (&out as *const u64).cast::<c_void>().cast_mut(),
            (&count as *const u32).cast::<c_void>().cast_mut(),
            (&embd as *const u32).cast::<c_void>().cast_mut(),
            (&streams as *const u32).cast::<c_void>().cast_mut(),
        ];
        let grid_x: c_uint = count.div_ceil(BLOCK);
        let rc = (self.api.launch)(self.repeat, grid_x, 1, 1, BLOCK, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("hyper_repeat launch failed: {rc}"));
        }
        Ok(())
    }

    /// Launches in-place `hyper_low` over `count` elements.
    ///
    /// # Safety
    /// `data` must hold `count` f32s.
    pub unsafe fn launch_low(&self, stream: &Stream, data: DevPtr, count: u32, streams: u32) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let mut params = [
            (&data as *const u64).cast::<c_void>().cast_mut(),
            (&count as *const u32).cast::<c_void>().cast_mut(),
            (&streams as *const u32).cast::<c_void>().cast_mut(),
        ];
        let grid_x: c_uint = count.div_ceil(BLOCK);
        let rc = (self.api.launch)(self.low, grid_x, 1, 1, BLOCK, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("hyper_low launch failed: {rc}"));
        }
        Ok(())
    }

    /// Launches `hyper_mix` for `n` tokens with `streams` streams of length `embd`.
    ///
    /// # Safety
    /// `normed`/`gates` must hold `n * streams * embd` f32s and `out` must hold `n * embd` f32s.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_mix(
        &self,
        stream: &Stream,
        normed: DevPtr,
        gates: DevPtr,
        out: DevPtr,
        n: u32,
        embd: u32,
        streams: u32,
    ) -> Result<(), String> {
        let count = n * embd;
        if count == 0 {
            return Ok(());
        }
        let mut params = [
            (&normed as *const u64).cast::<c_void>().cast_mut(),
            (&gates as *const u64).cast::<c_void>().cast_mut(),
            (&out as *const u64).cast::<c_void>().cast_mut(),
            (&count as *const u32).cast::<c_void>().cast_mut(),
            (&embd as *const u32).cast::<c_void>().cast_mut(),
            (&streams as *const u32).cast::<c_void>().cast_mut(),
        ];
        let grid_x: c_uint = count.div_ceil(BLOCK);
        let rc = (self.api.launch)(self.mix, grid_x, 1, 1, BLOCK, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("hyper_mix launch failed: {rc}"));
        }
        Ok(())
    }

    /// Launches `hyper_share` for `m` tokens with `streams` streams of length `embd`.
    ///
    /// # Safety
    /// `x`/`out` must hold `m * streams * embd` f32s, `block` `m * embd`, and `weights` `m * streams`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_share(
        &self,
        stream: &Stream,
        x: DevPtr,
        block: DevPtr,
        weights: DevPtr,
        out: DevPtr,
        m: u32,
        embd: u32,
        streams: u32,
    ) -> Result<(), String> {
        let count = m * streams * embd;
        if count == 0 {
            return Ok(());
        }
        let mut params = [
            (&x as *const u64).cast::<c_void>().cast_mut(),
            (&block as *const u64).cast::<c_void>().cast_mut(),
            (&weights as *const u64).cast::<c_void>().cast_mut(),
            (&out as *const u64).cast::<c_void>().cast_mut(),
            (&count as *const u32).cast::<c_void>().cast_mut(),
            (&embd as *const u32).cast::<c_void>().cast_mut(),
            (&streams as *const u32).cast::<c_void>().cast_mut(),
        ];
        let grid_x: c_uint = count.div_ceil(BLOCK);
        let rc = (self.api.launch)(self.share, grid_x, 1, 1, BLOCK, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut());
        if rc != 0 {
            return Err(format!("hyper_share launch failed: {rc}"));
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

    #[test]
    fn ptx_hyper_well_formed() {
        for ptx in [
            ptx_hyper_repeat(),
            ptx_hyper_low(),
            ptx_hyper_mix(),
            ptx_hyper_share(),
            ptx_norm_streams(),
            ptx_hyper_share_norm_streams(),
            ptx_shared_sigmoid_gate(),
            ptx_moe_gather(),
            ptx_moe_scatter_add(),
        ] {
            assert!(ptx.contains(".version 7.0"));
            assert!(ptx.contains(".target sm_52"));
            assert!(!ptx.contains("{{") && !ptx.contains("}}"));
        }
    }

    #[test]
    fn cuda_hyper_matches_cpu_reference() {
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
            let ops = HyperOps::new(api.clone()).unwrap();
            let stream = Stream::new(api.clone(), ctx).unwrap();

            let streams = 4usize;
            let embd = 128usize;
            let rank = 256usize;
            for n in [1usize, 16usize] {
                let inp: Vec<f32> = (0..n * embd).map(|i| ((i * 17 % 101) as f32 - 50.0) * 0.03).collect();
                let gates: Vec<f32> = (0..n * streams * embd).map(|i| ((i * 13 % 97) as f32 - 48.0) * 0.05).collect();
                let low_in: Vec<f32> = (0..n * rank).map(|i| ((i * 11 % 89) as f32 - 44.0) * 0.08).collect();
                let weights: Vec<f32> = (0..n * streams).map(|i| ((i * 7 % 53) as f32 - 26.0) * 0.1).collect();
                let block: Vec<f32> = (0..n * embd).map(|i| ((i * 19 % 71) as f32 - 35.0) * 0.04).collect();

                let need = (n * (streams * embd * 7 + embd * 3 + rank + streams) + streams * embd + embd) * 4 + 24576;
                let mut pool = DevPool::new(api.clone(), ctx, need).unwrap();
                let d_inp = pool.alloc(inp.len() * 4).unwrap();
                let d_rep = pool.alloc(n * streams * embd * 4).unwrap();
                let d_low = pool.alloc(low_in.len() * 4).unwrap();
                let d_gates = pool.alloc(gates.len() * 4).unwrap();
                let d_mix = pool.alloc(n * embd * 4).unwrap();
                let d_blk = pool.alloc(block.len() * 4).unwrap();
                let d_w = pool.alloc(weights.len() * 4).unwrap();
                let d_out = pool.alloc(n * streams * embd * 4).unwrap();

                assert_eq!((api.htod)(d_inp, inp.as_ptr().cast(), inp.len() * 4), 0);
                assert_eq!((api.htod)(d_low, low_in.as_ptr().cast(), low_in.len() * 4), 0);
                assert_eq!((api.htod)(d_gates, gates.as_ptr().cast(), gates.len() * 4), 0);
                assert_eq!((api.htod)(d_blk, block.as_ptr().cast(), block.len() * 4), 0);
                assert_eq!((api.htod)(d_w, weights.as_ptr().cast(), weights.len() * 4), 0);

                ops.launch_repeat(&stream, d_inp, d_rep, n as u32, embd as u32, streams as u32).unwrap();
                ops.launch_low(&stream, d_low, (n * rank) as u32, streams as u32).unwrap();
                ops.launch_mix(&stream, d_rep, d_gates, d_mix, n as u32, embd as u32, streams as u32).unwrap();
                ops.launch_share(&stream, d_rep, d_blk, d_w, d_out, n as u32, embd as u32, streams as u32).unwrap();
                stream.sync().unwrap();

                let mut got_rep = vec![0.0f32; n * streams * embd];
                let mut got_low = vec![0.0f32; n * rank];
                let mut got_mix = vec![0.0f32; n * embd];
                let mut got_out = vec![0.0f32; n * streams * embd];
                assert_eq!((api.dtoh)(got_rep.as_mut_ptr().cast(), d_rep, got_rep.len() * 4), 0);
                assert_eq!((api.dtoh)(got_low.as_mut_ptr().cast(), d_low, got_low.len() * 4), 0);
                assert_eq!((api.dtoh)(got_mix.as_mut_ptr().cast(), d_mix, got_mix.len() * 4), 0);
                assert_eq!((api.dtoh)(got_out.as_mut_ptr().cast(), d_out, got_out.len() * 4), 0);

                for i in 0..got_rep.len() {
                    let want = inp[(i / (streams * embd)) * embd + i % embd];
                    assert!((got_rep[i] - want).abs() < 1e-6, "repeat n={n} i={i}: {} vs {want}", got_rep[i]);
                }
                for i in 0..got_low.len() {
                    let v = low_in[i] / streams as f32;
                    let want = v * sigmoid(v);
                    assert!((got_low[i] - want).abs() < 1e-5, "low n={n} i={i}: {} vs {want}", got_low[i]);
                }
                for (i, &got) in got_mix.iter().enumerate() {
                    let first = (i / embd) * streams * embd + i % embd;
                    let want =
                        (0..streams).map(|s| got_rep[first + s * embd] * sigmoid(gates[first + s * embd])).sum::<f32>() / streams as f32;
                    assert!((got - want).abs() < 1e-5, "mix n={n} i={i}: {got} vs {want}");
                }
                for i in 0..got_out.len() {
                    let st = i / embd;
                    let want = got_rep[i] + block[(st / streams) * embd + i % embd] * 2.0 * sigmoid(weights[st] / streams as f32);
                    assert!((got_out[i] - want).abs() < 1e-5, "share n={n} i={i}: {} vs {want}", got_out[i]);
                }

                // Verify fused hyper_share_norm_streams matches separate share + norm_streams.
                {
                    let scales: Vec<f32> = (0..streams * embd).map(|i| 0.5 + ((i * 3 % 29) as f32) * 0.04).collect();
                    let d_sc = pool.alloc(scales.len() * 4).unwrap();
                    let d_x2 = pool.alloc(n * streams * embd * 4).unwrap();
                    let d_ns = pool.alloc(n * streams * embd * 4).unwrap();
                    assert_eq!((api.htod)(d_sc, scales.as_ptr().cast(), scales.len() * 4), 0);
                    assert_eq!((api.htod)(d_x2, got_rep.as_ptr().cast(), got_rep.len() * 4), 0);
                    let eps = 1e-5f32;
                    ops.launch_share_norm_streams(&stream, d_x2, d_blk, d_w, d_sc, d_ns, embd as u32, streams as u32, n as u32, eps)
                        .unwrap();
                    stream.sync().unwrap();
                    let mut got_x2 = vec![0.0f32; n * streams * embd];
                    let mut got_ns = vec![0.0f32; n * streams * embd];
                    assert_eq!((api.dtoh)(got_x2.as_mut_ptr().cast(), d_x2, got_x2.len() * 4), 0);
                    assert_eq!((api.dtoh)(got_ns.as_mut_ptr().cast(), d_ns, got_ns.len() * 4), 0);
                    for i in 0..got_x2.len() {
                        assert!((got_x2[i] - got_out[i]).abs() < 1e-5, "fused share x n={n} i={i}: {} vs {}", got_x2[i], got_out[i]);
                    }
                    for row in 0..n * streams {
                        let s = row % streams;
                        let sl = &got_out[row * embd..(row + 1) * embd];
                        let mean_sq: f32 = sl.iter().map(|v| v * v).sum::<f32>() / embd as f32;
                        let inv = 1.0 / (mean_sq + eps).sqrt();
                        for c in 0..embd {
                            let want = sl[c] * inv * scales[s * embd + c];
                            assert!((got_ns[row * embd + c] - want).abs() < 1e-4, "fused norm n={n} row={row} c={c}");
                        }
                    }
                }

                // Verify shared_sigmoid_gate matches CPU sigmoid(dot(x, gate_s)) * out.
                {
                    let gs: Vec<f32> = (0..embd).map(|i| ((i * 11 % 41) as f32 - 20.0) * 0.015).collect();
                    let d_gs = pool.alloc(embd * 4).unwrap();
                    let d_sh = pool.alloc(n * embd * 4).unwrap();
                    assert_eq!((api.htod)(d_gs, gs.as_ptr().cast(), gs.len() * 4), 0);
                    assert_eq!((api.htod)(d_sh, block.as_ptr().cast(), block.len() * 4), 0);
                    ops.launch_shared_sigmoid_gate(&stream, d_inp, d_gs, d_sh, embd as u32, n as u32).unwrap();
                    stream.sync().unwrap();
                    let mut got_sh = vec![0.0f32; n * embd];
                    assert_eq!((api.dtoh)(got_sh.as_mut_ptr().cast(), d_sh, got_sh.len() * 4), 0);
                    for t in 0..n {
                        let dot: f32 = inp[t * embd..(t + 1) * embd].iter().zip(&gs).map(|(a, b)| a * b).sum();
                        let factor = sigmoid(dot);
                        for c in 0..embd {
                            let want = block[t * embd + c] * factor;
                            assert!((got_sh[t * embd + c] - want).abs() < 1e-5, "shared_gate n={n} t={t} c={c}");
                        }
                    }
                }

                // Verify moe_gather + moe_scatter_add against CPU reference.
                if n > 1 {
                    let idx: Vec<u32> = vec![3, 0, 7, 1, 5];
                    let ws: Vec<f32> = vec![0.4, -0.25, 0.7, 0.1, 0.5];
                    let m = idx.len();
                    let d_idx = pool.alloc(m * 4).unwrap();
                    let d_ws = pool.alloc(m * 4).unwrap();
                    let d_g = pool.alloc(m * embd * 4).unwrap();
                    let d_s = pool.alloc(n * embd * 4).unwrap();
                    let base: Vec<f32> = (0..n * embd).map(|i| ((i * 5 % 31) as f32 - 15.0) * 0.02).collect();
                    assert_eq!((api.htod)(d_idx, idx.as_ptr().cast(), m * 4), 0);
                    assert_eq!((api.htod)(d_ws, ws.as_ptr().cast(), m * 4), 0);
                    assert_eq!((api.htod)(d_s, base.as_ptr().cast(), base.len() * 4), 0);
                    ops.launch_moe_gather(&stream, d_inp, d_g, d_idx, m as u32, embd as u32).unwrap();
                    ops.launch_moe_scatter_add(&stream, d_g, d_s, d_idx, d_ws, m as u32, embd as u32).unwrap();
                    stream.sync().unwrap();
                    let mut got_g = vec![0.0f32; m * embd];
                    let mut got_s = vec![0.0f32; n * embd];
                    assert_eq!((api.dtoh)(got_g.as_mut_ptr().cast(), d_g, got_g.len() * 4), 0);
                    assert_eq!((api.dtoh)(got_s.as_mut_ptr().cast(), d_s, got_s.len() * 4), 0);
                    for (r, &t) in idx.iter().enumerate() {
                        for c in 0..embd {
                            let want_g = inp[t as usize * embd + c];
                            assert!((got_g[r * embd + c] - want_g).abs() < 1e-6, "gather r={r} c={c}");
                            let want_s = base[t as usize * embd + c] + ws[r] * want_g;
                            assert!((got_s[t as usize * embd + c] - want_s).abs() < 1e-5, "scatter r={r} c={c}");
                        }
                    }
                }
            }
            drop(stream);
            drop(ops);
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn cuda_hyper_fused_q8_0_matches_cpu() {
        for ptx in [ptx_hyper_down_inject_low_q8_0(), ptx_hyper_up_mix_q8_0()] {
            assert!(!ptx.contains("st.shared"), "must use generic st.f32 after cvta.shared");
            assert!(!ptx.contains("ld.shared"), "must use generic ld.f32 after cvta.shared");
            assert!(!ptx.contains("ld.global.s8"), "must use 2B-safe ld.global.u16 + bfe.s32");
        }
        let Ok(api) = GraphApi::load() else {
            return;
        };
        let api = Arc::new(api);
        let encode_q8_0 = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity((vals.len() / 32) * 34);
            let d = 1.0f32 / 32.0;
            let d16 = 0x2800u16;
            for blk in vals.chunks_exact(32) {
                out.extend_from_slice(&d16.to_le_bytes());
                for &v in blk {
                    let q = (v / d).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
            out
        };
        let decode_q8_0 = |raw: &[u8]| -> Vec<f32> {
            let mut out = Vec::with_capacity((raw.len() / 34) * 32);
            let d = 1.0f32 / 32.0;
            for blk in raw.chunks_exact(34) {
                for &b in &blk[2..] {
                    out.push((b as i8 as f32) * d);
                }
            }
            out
        };
        let sigmoid = |v: f32| 1.0f32 / (1.0 + (-v).exp());
        unsafe {
            let mut count = 0i32;
            if (api.init)(0) != 0 || (api.device_get_count)(&mut count) != 0 || count == 0 {
                return;
            }
            let mut dev = 0i32;
            if (api.device_get)(&mut dev, 0) != 0 {
                return;
            }
            let mut ctx = std::ptr::null_mut();
            if (api.ctx_create)(&mut ctx, 0, dev) != 0 {
                return;
            }
            let ops = HyperOps::new(api.clone()).unwrap();
            let stream = Stream::new(api.clone(), ctx).unwrap();
            let mut pool = super::super::buf::DevPool::new(api.clone(), ctx, 1 << 20).unwrap();

            let (streams, embd, rank) = (4usize, 32usize, 64usize);
            let wide = streams * embd;
            let norm: Vec<f32> = (0..wide).map(|i| ((i * 7 % 29) as f32 - 14.0) * 0.05).collect();
            let down_f: Vec<f32> = (0..rank * wide).map(|i| ((i * 13 % 37) as f32 - 18.0) * 0.03).collect();
            let inj_f: Vec<f32> = (0..streams * wide).map(|i| ((i * 11 % 31) as f32 - 15.0) * 0.04).collect();
            let up_f: Vec<f32> = (0..wide * rank).map(|i| ((i * 17 % 41) as f32 - 20.0) * 0.03).collect();
            let down_q = encode_q8_0(&down_f);
            let inj_q = encode_q8_0(&inj_f);
            let up_q = encode_q8_0(&up_f);
            let down_dec = decode_q8_0(&down_q);
            let inj_dec = decode_q8_0(&inj_q);
            let up_dec = decode_q8_0(&up_q);

            let d_norm = pool.alloc(norm.len() * 4).unwrap();
            let d_down = pool.alloc(down_q.len()).unwrap();
            let d_inj = pool.alloc(inj_q.len()).unwrap();
            let d_up = pool.alloc(up_q.len()).unwrap();
            let d_proj = pool.alloc(rank * 4).unwrap();
            let d_inj_out = pool.alloc(streams * 4).unwrap();
            let d_out = pool.alloc(embd * 4).unwrap();
            assert_eq!((api.htod)(d_norm, norm.as_ptr().cast(), norm.len() * 4), 0);
            assert_eq!((api.htod)(d_down, down_q.as_ptr().cast(), down_q.len()), 0);
            assert_eq!((api.htod)(d_inj, inj_q.as_ptr().cast(), inj_q.len()), 0);
            assert_eq!((api.htod)(d_up, up_q.as_ptr().cast(), up_q.len()), 0);

            ops.launch_down_inject_low_q8_0(
                &stream,
                d_norm,
                d_down,
                d_inj,
                d_proj,
                d_inj_out,
                wide as u32,
                rank as u32,
                streams as u32,
                streams as u32,
            )
            .unwrap();
            ops.launch_up_mix_q8_0(&stream, d_proj, d_up, d_norm, d_out, rank as u32, embd as u32, streams as u32).unwrap();
            stream.sync().unwrap();

            let mut got_proj = vec![0.0f32; rank];
            let mut got_inj = vec![0.0f32; streams];
            let mut got_out = vec![0.0f32; embd];
            assert_eq!((api.dtoh)(got_proj.as_mut_ptr().cast(), d_proj, rank * 4), 0);
            assert_eq!((api.dtoh)(got_inj.as_mut_ptr().cast(), d_inj_out, streams * 4), 0);
            assert_eq!((api.dtoh)(got_out.as_mut_ptr().cast(), d_out, embd * 4), 0);

            let mut want_proj = vec![0.0f32; rank];
            for r in 0..rank {
                let dot: f32 = down_dec[r * wide..(r + 1) * wide].iter().zip(&norm).map(|(a, b)| a * b).sum();
                let v = dot / streams as f32;
                want_proj[r] = v * sigmoid(v);
                assert!((got_proj[r] - want_proj[r]).abs() < 1e-4, "proj r={r} got={} want={}", got_proj[r], want_proj[r]);
            }
            for s in 0..streams {
                let dot: f32 = inj_dec[s * wide..(s + 1) * wide].iter().zip(&norm).map(|(a, b)| a * b).sum();
                assert!((got_inj[s] - dot).abs() < 1e-4, "inj s={s} got={} want={dot}", got_inj[s]);
            }
            for (c, &got_c) in got_out.iter().enumerate().take(embd) {
                let mut acc = 0.0f32;
                for s in 0..streams {
                    let row = s * embd + c;
                    let gate: f32 = up_dec[row * rank..(row + 1) * rank].iter().zip(&want_proj).map(|(a, b)| a * b).sum();
                    acc += norm[row] * sigmoid(gate);
                }
                let want = acc / streams as f32;
                assert!((got_c - want).abs() < 1e-4, "out c={c} got={got_c} want={want}");
            }
            drop(stream);
            drop(pool);
            drop(ops);
            let _ = (api.ctx_destroy)(ctx);
        }
    }
}
