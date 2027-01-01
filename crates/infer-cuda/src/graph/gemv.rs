//! Pure-PTX `sm_52`-safe multi-row vectorized `n = 1` GEMV kernels (`Q4_K`, `Q6_K`, `Q8_0`).
//! Uses `ROWS_PER_CTA = 4` warps (128 threads/CTA), zero shared memory, and zero `bar.sync`:
//! all 4 warps read the same `x` vector straight from L1/L2 cache while streaming coalesced weights.

use super::buf::{DevPtr, GraphApi, Stream};
use crate::ptx;
use infer_core::quant::GgmlType;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, Mutex};

/// Output rows computed per thread block (1 warp per row).
pub const ROWS_PER_CTA: u32 = 4;

/// Smaller CTA tiling for `rows <= 4096` to fill more SMs (`wo`, `down`).
pub const ROWS_PER_CTA_SMALL: u32 = 2;

const SMALL_ROWS_MAX: usize = 4096;

fn to_rows_per_cta_2(src: &str) -> String {
    src.replacen("shl.b32 %r7, %r3, 2;", "shl.b32 %r7, %r3, 1;", 1)
}

/// Returns `true` when `ty` has a vectorized multi-row `n = 1` GEMV kernel.
pub fn supports(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Q8_0
            | GgmlType::Bf16
            | GgmlType::Iq4Xs
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq2S
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
            | GgmlType::Iq1M
    )
}

/// Branchless `Q4_K` scale/min decode into `(%f4=dl_lo, %f5=ml_lo, %f6=dl_hi, %f7=ml_hi)`.
/// Expects `%rd4` at block start, `%f2=d`, `%f3=dmin`, `%r15=sh_lo=((c&1)<<4)`, `%p2=(c<2)`.
/// Clobbers `%r18..%r31`.
const Q4K_SCALE_BLOCK: &str = r#"    ld.global.b32 %r20, [%rd4+4];
    ld.global.b32 %r21, [%rd4+8];
    ld.global.b32 %r22, [%rd4+12];
    shr.u32 %r23, %r20, %r15;
    shr.u32 %r24, %r21, %r15;
    shr.u32 %r25, %r22, %r15;
    and.b32 %r26, %r23, 63;
    and.b32 %r27, %r24, 63;
    shr.u32 %r18, %r23, 8;
    and.b32 %r28, %r18, 63;
    shr.u32 %r18, %r24, 8;
    and.b32 %r29, %r18, 63;
    and.b32 %r30, %r25, 15;
    shr.u32 %r18, %r23, 6;
    bfi.b32 %r30, %r18, %r30, 4, 2;
    shr.u32 %r31, %r25, 4;
    and.b32 %r31, %r31, 15;
    shr.u32 %r18, %r24, 6;
    bfi.b32 %r31, %r18, %r31, 4, 2;
    selp.u32 %r26, %r26, %r30, %p2;
    selp.u32 %r27, %r27, %r31, %p2;
    shr.u32 %r30, %r25, 8;
    and.b32 %r30, %r30, 15;
    shr.u32 %r18, %r23, 14;
    bfi.b32 %r30, %r18, %r30, 4, 2;
    shr.u32 %r31, %r25, 12;
    and.b32 %r31, %r31, 15;
    shr.u32 %r18, %r24, 14;
    bfi.b32 %r31, %r18, %r31, 4, 2;
    selp.u32 %r28, %r28, %r30, %p2;
    selp.u32 %r29, %r29, %r31, %p2;
    cvt.rn.f32.u32 %f4, %r26;
    mul.f32 %f4, %f2, %f4;
    cvt.rn.f32.u32 %f5, %r27;
    mul.f32 %f5, %f3, %f5;
    cvt.rn.f32.u32 %f6, %r28;
    mul.f32 %f6, %f2, %f6;
    cvt.rn.f32.u32 %f7, %r29;
    mul.f32 %f7, %f3, %f7;
"#;

/// Returns PTX for multi-row `Q4_K` (144B / 256) GEMV with branchless hoisted `3x ld.global.b32` scales.
fn ptx_gemv_q4k() -> String {
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry gemv(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols
)
{{
    .reg .pred %p<4>;
    .reg .b16 %h<4>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [px];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp_id (0..3)
    and.b32 %r6, %r4, 31;         // lane (0..31)
    shl.b32 %r7, %r3, 2;
    add.u32 %r7, %r7, %r5;        // row = cta_x * 4 + warp_id
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra DONE;

    shr.u32 %r8, %r2, 8;          // nblk = cols / 256
    mul.lo.u32 %r9, %r8, 144;     // row_stride bytes
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd4, %rd1, %rd4;     // w_row

    shr.u32 %r10, %r6, 3;         // c (0..3)
    and.b32 %r11, %r6, 7;         // u (0..7)
    shl.b32 %r12, %r6, 2;         // lane * 4
    add.u32 %r12, %r12, 16;       // 16 + lane * 4
    cvt.u64.u32 %rd5, %r12;

    shl.b32 %r13, %r10, 6;        // c * 64
    shl.b32 %r14, %r11, 2;        // u * 4
    add.u32 %r13, %r13, %r14;     // x_lo elem
    shl.b32 %r13, %r13, 2;        // x_lo byte offset
    cvt.u64.u32 %rd6, %r13;
    add.u64 %rd7, %rd2, %rd6;     // x_lo ptr

    and.b32 %r15, %r10, 1;
    shl.b32 %r15, %r15, 4;        // sh_lo = (c & 1) * 16
    setp.lt.u32 %p2, %r10, 2;     // c < 2

    mov.f32 %f1, 0f00000000;      // acc
    mov.u32 %r17, 0;              // blk

LOOP:
    setp.ge.u32 %p3, %r17, %r8;
    @%p3 bra LOOP_DONE;

    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
{Q4K_SCALE_BLOCK}
    add.u64 %rd10, %rd4, %rd5;
    ld.global.b32 %r19, [%rd10];
    ld.global.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd7];
    ld.global.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd7+128];

    and.b32 %r20, %r19, 15;
    cvt.rn.f32.u32 %f16, %r20;
    mul.f32 %f17, %f16, %f8;
    shr.u32 %r20, %r19, 8;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f9, %f17;
    shr.u32 %r20, %r19, 16;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f10, %f17;
    shr.u32 %r20, %r19, 24;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f11, %f17;
    add.f32 %f18, %f8, %f9;
    add.f32 %f18, %f18, %f10;
    add.f32 %f18, %f18, %f11;
    fma.rn.f32 %f1, %f4, %f17, %f1;
    neg.f32 %f19, %f5;
    fma.rn.f32 %f1, %f19, %f18, %f1;

    shr.u32 %r20, %r19, 4;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    mul.f32 %f17, %f16, %f12;
    shr.u32 %r20, %r19, 12;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f13, %f17;
    shr.u32 %r20, %r19, 20;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f14, %f17;
    shr.u32 %r20, %r19, 28;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f15, %f17;
    add.f32 %f18, %f12, %f13;
    add.f32 %f18, %f18, %f14;
    add.f32 %f18, %f18, %f15;
    fma.rn.f32 %f1, %f6, %f17, %f1;
    neg.f32 %f19, %f7;
    fma.rn.f32 %f1, %f19, %f18, %f1;

    add.u64 %rd4, %rd4, 144;
    add.u64 %rd7, %rd7, 1024;
    add.u32 %r17, %r17, 1;
    bra LOOP;

LOOP_DONE:
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 16, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 8, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 4, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 2, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 1, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;

    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra DONE;
    mul.wide.u32 %rd11, %r7, 4;
    add.u64 %rd11, %rd3, %rd11;
    st.global.f32 [%rd11], %f1;
DONE:
    ret;
}}
"#
    )
}

/// Fused `Q4_K` `gate_up_glu`: computes `act(dot(w_gate[r], x)) * dot(w_up[r], x)` reading `x` once.
/// `gelu == 0` -> SiLU, `gelu != 0` -> tanh-form GeLU via `ex2.approx.f32` (`sm_52`-safe).
fn ptx_gemv_q4k_gate_up_glu() -> String {
    let neg_log2e = format!("0f{:08X}", (-std::f32::consts::LOG2_E).to_bits());
    let c3 = format!("0f{:08X}", 0.044_715_f32.to_bits());
    let neg_k = format!("0f{:08X}", (-2.0_f32 * (2.0_f32 / std::f32::consts::PI).sqrt() * std::f32::consts::LOG2_E).to_bits());
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry gemv_gate_up_glu(
    .param .u64 pw_gate,
    .param .u64 pw_up,
    .param .u64 px,
    .param .u64 pout,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u32 pgelu
)
{{
    .reg .pred %p<5>;
    .reg .b16 %h<4>;
    .reg .b32 %r<34>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<26>;

    ld.param.u64 %rd1, [pw_gate];
    ld.param.u64 %rd12, [pw_up];
    ld.param.u64 %rd2, [px];
    ld.param.u64 %rd3, [pout];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r32, [pgelu];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    shl.b32 %r7, %r3, 2;
    add.u32 %r7, %r7, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra DONE;

    shr.u32 %r8, %r2, 8;
    mul.lo.u32 %r9, %r8, 144;
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd13, %rd12, %rd4;    // up_row
    add.u64 %rd4, %rd1, %rd4;      // gate_row

    shr.u32 %r10, %r6, 3;
    and.b32 %r11, %r6, 7;
    shl.b32 %r12, %r6, 2;
    add.u32 %r12, %r12, 16;
    cvt.u64.u32 %rd5, %r12;

    shl.b32 %r13, %r10, 6;
    shl.b32 %r14, %r11, 2;
    add.u32 %r13, %r13, %r14;
    shl.b32 %r13, %r13, 2;
    cvt.u64.u32 %rd6, %r13;
    add.u64 %rd7, %rd2, %rd6;

    and.b32 %r15, %r10, 1;
    shl.b32 %r15, %r15, 4;
    setp.lt.u32 %p2, %r10, 2;

    mov.f32 %f1, 0f00000000;       // gate_acc
    mov.f32 %f20, 0f00000000;      // up_acc
    mov.u32 %r17, 0;

LOOP:
    setp.ge.u32 %p3, %r17, %r8;
    @%p3 bra LOOP_DONE;

    // Load x ONCE for both gate and up!
    ld.global.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd7];
    ld.global.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd7+128];
    add.f32 %f21, %f8, %f9;
    add.f32 %f21, %f21, %f10;
    add.f32 %f21, %f21, %f11;      // sum_x_lo
    add.f32 %f22, %f12, %f13;
    add.f32 %f22, %f22, %f14;
    add.f32 %f22, %f22, %f15;      // sum_x_hi

    // --- Gate row ---
    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
{Q4K_SCALE_BLOCK}
    add.u64 %rd10, %rd4, %rd5;
    ld.global.b32 %r19, [%rd10];
    and.b32 %r20, %r19, 15;
    cvt.rn.f32.u32 %f16, %r20;
    mul.f32 %f17, %f16, %f8;
    shr.u32 %r20, %r19, 8;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f9, %f17;
    shr.u32 %r20, %r19, 16;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f10, %f17;
    shr.u32 %r20, %r19, 24;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f11, %f17;
    fma.rn.f32 %f1, %f4, %f17, %f1;
    neg.f32 %f19, %f5;
    fma.rn.f32 %f1, %f19, %f21, %f1;

    shr.u32 %r20, %r19, 4;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    mul.f32 %f17, %f16, %f12;
    shr.u32 %r20, %r19, 12;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f13, %f17;
    shr.u32 %r20, %r19, 20;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f14, %f17;
    shr.u32 %r20, %r19, 28;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f15, %f17;
    fma.rn.f32 %f1, %f6, %f17, %f1;
    neg.f32 %f19, %f7;
    fma.rn.f32 %f1, %f19, %f22, %f1;

    // --- Up row (temporarily swap %rd4 to %rd13, save gate ptr in %rd11) ---
    mov.u64 %rd11, %rd4;
    mov.u64 %rd4, %rd13;
    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
{Q4K_SCALE_BLOCK}
    add.u64 %rd10, %rd4, %rd5;
    ld.global.b32 %r19, [%rd10];
    and.b32 %r20, %r19, 15;
    cvt.rn.f32.u32 %f16, %r20;
    mul.f32 %f17, %f16, %f8;
    shr.u32 %r20, %r19, 8;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f9, %f17;
    shr.u32 %r20, %r19, 16;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f10, %f17;
    shr.u32 %r20, %r19, 24;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f11, %f17;
    fma.rn.f32 %f20, %f4, %f17, %f20;
    neg.f32 %f19, %f5;
    fma.rn.f32 %f20, %f19, %f21, %f20;

    shr.u32 %r20, %r19, 4;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    mul.f32 %f17, %f16, %f12;
    shr.u32 %r20, %r19, 12;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f13, %f17;
    shr.u32 %r20, %r19, 20;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f14, %f17;
    shr.u32 %r20, %r19, 28;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f15, %f17;
    fma.rn.f32 %f20, %f6, %f17, %f20;
    neg.f32 %f19, %f7;
    fma.rn.f32 %f20, %f19, %f22, %f20;

    add.u64 %rd4, %rd11, 144;
    add.u64 %rd13, %rd13, 144;
    add.u64 %rd7, %rd7, 1024;
    add.u32 %r17, %r17, 1;
    bra LOOP;

LOOP_DONE:
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 16, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 8, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 4, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 2, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 1, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;

    mov.b32 %r18, %f20;
    shfl.sync.down.b32 %r19, %r18, 16, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f20, %f20, %f2;
    mov.b32 %r18, %f20;
    shfl.sync.down.b32 %r19, %r18, 8, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f20, %f20, %f2;
    mov.b32 %r18, %f20;
    shfl.sync.down.b32 %r19, %r18, 4, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f20, %f20, %f2;
    mov.b32 %r18, %f20;
    shfl.sync.down.b32 %r19, %r18, 2, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f20, %f20, %f2;
    mov.b32 %r18, %f20;
    shfl.sync.down.b32 %r19, %r18, 1, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f20, %f20, %f2;

    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra DONE;
    setp.ne.u32 %p4, %r32, 0;
    @%p4 bra DO_GELU;
    mul.f32 %f23, %f1, {neg_log2e};
    ex2.approx.f32 %f23, %f23;
    add.f32 %f23, %f23, 0f3F800000;
    div.rn.f32 %f24, %f1, %f23;
    bra WRITE_OUT;
DO_GELU:
    mul.f32 %f23, %f1, %f1;
    mul.f32 %f23, %f23, %f1;
    fma.rn.f32 %f25, %f23, {c3}, %f1;
    mul.f32 %f25, %f25, {neg_k};
    ex2.approx.f32 %f25, %f25;
    add.f32 %f25, %f25, 0f3F800000;
    div.rn.f32 %f24, %f1, %f25;
WRITE_OUT:
    mul.f32 %f24, %f24, %f20;
    mul.wide.u32 %rd11, %r7, 4;
    add.u64 %rd11, %rd3, %rd11;
    st.global.f32 [%rd11], %f24;
DONE:
    ret;
}}
"#
    )
}

/// Fused `Q4_K` `qkv` GEMV: single launch reading `x` once for `Q`, `K`, and `V`.
/// Partitions CTAs at `ROWS_PER_CTA = 4` granularity (`cq = ceil(nq/4)`, `ck = ceil(nk/4)`, `cv = ceil(nv/4)`)
/// so every warp inside a CTA belongs to the same matrix (zero warp divergence).
fn ptx_gemv_q4k_qkv() -> String {
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry gemv_qkv(
    .param .u64 pwq,
    .param .u64 pwk,
    .param .u64 pwv,
    .param .u64 px,
    .param .u64 pq,
    .param .u64 pk,
    .param .u64 pv,
    .param .u32 pnq,
    .param .u32 pnk,
    .param .u32 pnv,
    .param .u32 pcols
)
{{
    .reg .pred %p<5>;
    .reg .b16 %h<4>;
    .reg .b32 %r<36>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd2, [px];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r32, [pnq];
    ld.param.u32 %r33, [pnk];
    ld.param.u32 %r34, [pnv];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp_id (0..3)
    and.b32 %r6, %r4, 31;         // lane (0..31)

    add.u32 %r18, %r32, 3;
    shr.u32 %r18, %r18, 2;        // cq = ceil(nq / 4)
    add.u32 %r19, %r33, 3;
    shr.u32 %r19, %r19, 2;        // ck = ceil(nk / 4)
    add.u32 %r20, %r18, %r19;     // cq + ck

    setp.lt.u32 %p1, %r3, %r18;
    @%p1 bra SEL_Q;
    setp.lt.u32 %p1, %r3, %r20;
    @%p1 bra SEL_K;
    // V
    sub.u32 %r3, %r3, %r20;
    ld.param.u64 %rd1, [pwv];
    ld.param.u64 %rd3, [pv];
    mov.u32 %r1, %r34;
    bra SEL_DONE;
SEL_Q:
    ld.param.u64 %rd1, [pwq];
    ld.param.u64 %rd3, [pq];
    mov.u32 %r1, %r32;
    bra SEL_DONE;
SEL_K:
    sub.u32 %r3, %r3, %r18;
    ld.param.u64 %rd1, [pwk];
    ld.param.u64 %rd3, [pk];
    mov.u32 %r1, %r33;
SEL_DONE:
    shl.b32 %r7, %r3, 2;
    add.u32 %r7, %r7, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra DONE;

    shr.u32 %r8, %r2, 8;
    mul.lo.u32 %r9, %r8, 144;
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd4, %rd1, %rd4;

    shr.u32 %r10, %r6, 3;
    and.b32 %r11, %r6, 7;
    shl.b32 %r12, %r6, 2;
    add.u32 %r12, %r12, 16;
    cvt.u64.u32 %rd5, %r12;

    shl.b32 %r13, %r10, 6;
    shl.b32 %r14, %r11, 2;
    add.u32 %r13, %r13, %r14;
    shl.b32 %r13, %r13, 2;
    cvt.u64.u32 %rd6, %r13;
    add.u64 %rd7, %rd2, %rd6;

    and.b32 %r15, %r10, 1;
    shl.b32 %r15, %r15, 4;
    setp.lt.u32 %p2, %r10, 2;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r17, 0;

LOOP:
    setp.ge.u32 %p3, %r17, %r8;
    @%p3 bra LOOP_DONE;

    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
{Q4K_SCALE_BLOCK}
    add.u64 %rd10, %rd4, %rd5;
    ld.global.b32 %r19, [%rd10];
    ld.global.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd7];
    ld.global.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd7+128];

    and.b32 %r20, %r19, 15;
    cvt.rn.f32.u32 %f16, %r20;
    mul.f32 %f17, %f16, %f8;
    shr.u32 %r20, %r19, 8;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f9, %f17;
    shr.u32 %r20, %r19, 16;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f10, %f17;
    shr.u32 %r20, %r19, 24;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f11, %f17;
    add.f32 %f18, %f8, %f9;
    add.f32 %f18, %f18, %f10;
    add.f32 %f18, %f18, %f11;
    fma.rn.f32 %f1, %f4, %f17, %f1;
    neg.f32 %f19, %f5;
    fma.rn.f32 %f1, %f19, %f18, %f1;

    shr.u32 %r20, %r19, 4;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    mul.f32 %f17, %f16, %f12;
    shr.u32 %r20, %r19, 12;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f13, %f17;
    shr.u32 %r20, %r19, 20;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f14, %f17;
    shr.u32 %r20, %r19, 28;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f15, %f17;
    add.f32 %f18, %f12, %f13;
    add.f32 %f18, %f18, %f14;
    add.f32 %f18, %f18, %f15;
    fma.rn.f32 %f1, %f6, %f17, %f1;
    neg.f32 %f19, %f7;
    fma.rn.f32 %f1, %f19, %f18, %f1;

    add.u64 %rd4, %rd4, 144;
    add.u64 %rd7, %rd7, 1024;
    add.u32 %r17, %r17, 1;
    bra LOOP;

LOOP_DONE:
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 16, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 8, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 4, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 2, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 1, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;

    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra DONE;
    mul.wide.u32 %rd11, %r7, 4;
    add.u64 %rd11, %rd3, %rd11;
    st.global.f32 [%rd11], %f1;
DONE:
    ret;
}}
"#
    )
}

/// Returns the `sm_52`-safe PTX 7.0 GEMV kernel source for `ty`, or `None` if unsupported.
pub fn ptx_module(ty: GgmlType) -> Option<String> {
    match ty {
        GgmlType::Q4_0 => Some(PTX_GEMV_Q4_0.to_string()),
        GgmlType::Q5_0 => Some(PTX_GEMV_Q5_0.to_string()),
        GgmlType::Q4K => Some(ptx_gemv_q4k()),
        GgmlType::Q5K => Some(ptx_gemv_q5k()),
        GgmlType::Q6K => Some(PTX_GEMV_Q6K.to_string()),
        GgmlType::Q8_0 => Some(PTX_GEMV_Q8_0.to_string()),
        _ => None,
    }
}

/// Returns the `y[r] += dot(w[r, :], x[:])` PTX 7.0 GEMV kernel source for `ty`.
pub fn ptx_module_add(ty: GgmlType) -> Option<String> {
    let base = ptx_module(ty)?;
    let (old_entry, new_entry, old_st, new_st) = match ty {
        GgmlType::Q4K | GgmlType::Q5K => (
            ".visible .entry gemv(",
            ".visible .entry gemv_add(",
            "st.global.f32 [%rd11], %f1;",
            "ld.global.f32 %f0, [%rd11];\n    add.f32 %f1, %f1, %f0;\n    st.global.f32 [%rd11], %f1;",
        ),
        GgmlType::Q6K => (
            ".visible .entry gemv(",
            ".visible .entry gemv_add(",
            "st.global.f32 [%rd12], %f1;",
            "ld.global.f32 %f0, [%rd12];\n    add.f32 %f1, %f1, %f0;\n    st.global.f32 [%rd12], %f1;",
        ),
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0 => (
            ".visible .entry gemv(",
            ".visible .entry gemv_add(",
            "st.global.f32 [%rd9], %f1;",
            "ld.global.f32 %f0, [%rd9];\n    add.f32 %f1, %f1, %f0;\n    st.global.f32 [%rd9], %f1;",
        ),
        _ => return None,
    };
    Some(base.replacen(old_entry, new_entry, 1).replacen(old_st, new_st, 1))
}

/// Returns PTX 7.0 source for fused `y += w @ x; norm = rmsnorm(y, nw, eps)` using a
/// WDDM-safe single-pass atomic arrival counter (the last arriving CTA runs RMSNorm and resets
/// `counter = 0` and `sum_sq = 0.0` so `cuGraph` replay needs no `memset`).
pub fn ptx_module_add_rmsnorm(ty: GgmlType) -> Option<String> {
    let base = ptx_module(ty)?;
    let rd_y = match ty {
        GgmlType::Q4K | GgmlType::Q5K => "%rd11",
        GgmlType::Q6K => "%rd12",
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0 => "%rd9",
        _ => return None,
    };
    let old_params = "    .param .u32 pcols\n)";
    let new_params = "    .param .u32 pcols,\n    .param .u64 pnw,\n    .param .u64 pnorm,\n    .param .u64 pctr,\n    .param .u64 pss,\n    .param .f32 peps\n)";
    let old_open = ")\n{\n";
    let new_open = ")\n{\n    .shared .align 4 .u32 sm_last;\n    .shared .align 4 .f32 sm_inv;\n    .reg .u32 %rn<10>;\n    .reg .u64 %rnd<10>;\n    .reg .f32 %fn<10>;\n    .reg .pred %pn<4>;\n";
    let old_st = format!("st.global.f32 [{rd_y}], %f1;");
    let new_st = format!(
        "ld.global.f32 %f0, [{rd_y}];\n    add.f32 %f1, %f1, %f0;\n    st.global.f32 [{rd_y}], %f1;\n    ld.param.u64 %rnd3, [pss];\n    mul.f32 %fn0, %f1, %f1;\n    red.global.add.f32 [%rnd3], %fn0;\n    membar.gl;"
    );
    let old_done = "DONE:\n    ret;";
    let new_done = r#"DONE:
    bar.sync 0;
    mov.u32 %rn0, %tid.x;
    setp.eq.u32 %pn0, %rn0, 0;
    @!%pn0 bra WAIT_LAST;
    membar.gl;
    ld.param.u64 %rnd2, [pctr];
    atom.global.add.u32 %rn1, [%rnd2], 1;
    mov.u32 %rn2, %nctaid.x;
    sub.u32 %rn2, %rn2, 1;
    setp.eq.u32 %pn1, %rn1, %rn2;
    selp.u32 %rn3, 1, 0, %pn1;
    st.shared.u32 [sm_last], %rn3;
WAIT_LAST:
    bar.sync 0;
    ld.shared.u32 %rn3, [sm_last];
    setp.eq.u32 %pn1, %rn3, 0;
    @%pn1 bra EXIT_EPILOGUE;
    ld.param.u32 %rn4, [prows];
    ld.param.u64 %rnd0, [py];
    ld.param.u64 %rnd1, [pnw];
    ld.param.u64 %rnd4, [pnorm];
    setp.eq.u32 %pn0, %rn0, 0;
    @!%pn0 bra WAIT_INV;
    membar.gl;
    ld.param.u64 %rnd2, [pctr];
    ld.param.u64 %rnd3, [pss];
    ld.param.f32 %fn3, [peps];
    ld.global.cg.f32 %fn1, [%rnd3];
    st.global.u32 [%rnd2], 0;
    st.global.f32 [%rnd3], 0f00000000;
    cvt.rn.f32.u32 %fn2, %rn4;
    div.rn.f32 %fn1, %fn1, %fn2;
    add.f32 %fn1, %fn1, %fn3;
    rsqrt.approx.f32 %fn1, %fn1;
    st.shared.f32 [sm_inv], %fn1;
WAIT_INV:
    bar.sync 0;
    ld.shared.f32 %fn1, [sm_inv];
    mov.u32 %rn5, %ntid.x;
    and.b32 %rn6, %rn4, 3;
    setp.ne.u32 %pn2, %rn6, 0;
    @%pn2 bra RMS_SCALAR;
    shl.b32 %rn7, %rn0, 2;
    shl.b32 %rn8, %rn5, 2;
RMS_VEC_LOOP:
    setp.ge.u32 %pn2, %rn7, %rn4;
    @%pn2 bra EXIT_EPILOGUE;
    mul.wide.u32 %rnd5, %rn7, 4;
    add.u64 %rnd6, %rnd0, %rnd5;
    add.u64 %rnd7, %rnd1, %rnd5;
    add.u64 %rnd8, %rnd4, %rnd5;
    ld.global.cg.v4.f32 {%fn4, %fn5, %fn6, %fn7}, [%rnd6];
    ld.global.v4.f32 {%fn0, %fn2, %fn3, %fn8}, [%rnd7];
    mul.f32 %fn4, %fn4, %fn1;
    mul.f32 %fn5, %fn5, %fn1;
    mul.f32 %fn6, %fn6, %fn1;
    mul.f32 %fn7, %fn7, %fn1;
    mul.f32 %fn4, %fn4, %fn0;
    mul.f32 %fn5, %fn5, %fn2;
    mul.f32 %fn6, %fn6, %fn3;
    mul.f32 %fn7, %fn7, %fn8;
    st.global.v4.f32 [%rnd8], {%fn4, %fn5, %fn6, %fn7};
    add.u32 %rn7, %rn7, %rn8;
    bra RMS_VEC_LOOP;
RMS_SCALAR:
    mov.u32 %rn7, %rn0;
RMS_SCALAR_LOOP:
    setp.ge.u32 %pn2, %rn7, %rn4;
    @%pn2 bra EXIT_EPILOGUE;
    mul.wide.u32 %rnd5, %rn7, 4;
    add.u64 %rnd6, %rnd0, %rnd5;
    add.u64 %rnd7, %rnd1, %rnd5;
    add.u64 %rnd8, %rnd4, %rnd5;
    ld.global.cg.f32 %fn4, [%rnd6];
    ld.global.f32 %fn0, [%rnd7];
    mul.f32 %fn4, %fn4, %fn1;
    mul.f32 %fn4, %fn4, %fn0;
    st.global.f32 [%rnd8], %fn4;
    add.u32 %rn7, %rn7, %rn5;
    bra RMS_SCALAR_LOOP;
EXIT_EPILOGUE:
    ret;"#;
    let out = base
        .replacen(".visible .entry gemv(", ".visible .entry gemv_add_rmsnorm(", 1)
        .replacen(old_params, new_params, 1)
        .replacen(old_open, new_open, 1)
        .replacen(&old_st, &new_st, 1)
        .replacen(old_done, new_done, 1);
    Some(out)
}

/// Returns PTX for multi-row `Q5_K` (176B / 256) GEMV with branchless hoisted `3x ld.global.b32` scales.
/// Layout: `d`(2) + `dmin`(2) + `scales`(12) + `qh`(32) + `qs`(128) — all 4-byte aligned.
fn ptx_gemv_q5k() -> String {
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry gemv(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols
)
{{
    .reg .pred %p<4>;
    .reg .b16 %h<4>;
    .reg .b32 %r<34>;
    .reg .b64 %rd<13>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [px];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp_id (0..3)
    and.b32 %r6, %r4, 31;         // lane (0..31)
    shl.b32 %r7, %r3, 2;
    add.u32 %r7, %r7, %r5;        // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra DONE;

    shr.u32 %r8, %r2, 8;          // nblk = cols / 256
    mul.lo.u32 %r9, %r8, 176;     // row_stride bytes
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd4, %rd1, %rd4;     // w_row

    shr.u32 %r10, %r6, 3;         // c (0..3)
    and.b32 %r11, %r6, 7;         // u (0..7)
    shl.b32 %r12, %r6, 2;
    add.u32 %r12, %r12, 48;       // qs offset: 48 + lane * 4
    cvt.u64.u32 %rd5, %r12;
    shl.b32 %r16, %r11, 2;
    add.u32 %r16, %r16, 16;       // qh offset: 16 + u * 4
    cvt.u64.u32 %rd12, %r16;

    shl.b32 %r13, %r10, 6;        // c * 64
    shl.b32 %r14, %r11, 2;        // u * 4
    add.u32 %r13, %r13, %r14;     // x_lo elem
    shl.b32 %r13, %r13, 2;        // x_lo byte offset
    cvt.u64.u32 %rd6, %r13;
    add.u64 %rd7, %rd2, %rd6;     // x_lo ptr

    and.b32 %r15, %r10, 1;
    shl.b32 %r15, %r15, 4;        // sh_lo = (c & 1) * 16
    setp.lt.u32 %p2, %r10, 2;     // c < 2
    shl.b32 %r32, %r10, 1;        // qh bit shift = 2 * c (0, 2, 4, 6)

    mov.f32 %f1, 0f00000000;
    mov.u32 %r17, 0;

LOOP:
    setp.ge.u32 %p3, %r17, %r8;
    @%p3 bra LOOP_DONE;

    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+2];
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
{Q4K_SCALE_BLOCK}
    add.u64 %rd10, %rd4, %rd5;
    ld.global.b32 %r19, [%rd10];
    add.u64 %rd10, %rd4, %rd12;
    ld.global.b32 %r33, [%rd10];
    shr.u32 %r33, %r33, %r32;     // align bit 0..3 of each byte to (2*c)
    ld.global.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd7];
    ld.global.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd7+128];

    // Low nibbles (sub-block 2*c) + high bit (bit 0 of shifted qh byte)
    and.b32 %r20, %r19, 15;
    and.b32 %r21, %r33, 1;
    shl.b32 %r21, %r21, 4;
    or.b32 %r20, %r20, %r21;
    cvt.rn.f32.u32 %f16, %r20;
    mul.f32 %f17, %f16, %f8;

    shr.u32 %r20, %r19, 8;
    and.b32 %r20, %r20, 15;
    shr.u32 %r21, %r33, 8;
    and.b32 %r21, %r21, 1;
    shl.b32 %r21, %r21, 4;
    or.b32 %r20, %r20, %r21;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f9, %f17;

    shr.u32 %r20, %r19, 16;
    and.b32 %r20, %r20, 15;
    shr.u32 %r21, %r33, 16;
    and.b32 %r21, %r21, 1;
    shl.b32 %r21, %r21, 4;
    or.b32 %r20, %r20, %r21;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f10, %f17;

    shr.u32 %r20, %r19, 24;
    and.b32 %r20, %r20, 15;
    shr.u32 %r21, %r33, 24;
    and.b32 %r21, %r21, 1;
    shl.b32 %r21, %r21, 4;
    or.b32 %r20, %r20, %r21;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f11, %f17;

    add.f32 %f18, %f8, %f9;
    add.f32 %f18, %f18, %f10;
    add.f32 %f18, %f18, %f11;
    fma.rn.f32 %f1, %f4, %f17, %f1;
    neg.f32 %f19, %f5;
    fma.rn.f32 %f1, %f19, %f18, %f1;

    // High nibbles (sub-block 2*c+1) + high bit (bit 1 of shifted qh byte)
    shr.u32 %r20, %r19, 4;
    and.b32 %r20, %r20, 15;
    shr.u32 %r21, %r33, 1;
    and.b32 %r21, %r21, 1;
    shl.b32 %r21, %r21, 4;
    or.b32 %r20, %r20, %r21;
    cvt.rn.f32.u32 %f16, %r20;
    mul.f32 %f17, %f16, %f12;

    shr.u32 %r20, %r19, 12;
    and.b32 %r20, %r20, 15;
    shr.u32 %r21, %r33, 9;
    and.b32 %r21, %r21, 1;
    shl.b32 %r21, %r21, 4;
    or.b32 %r20, %r20, %r21;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f13, %f17;

    shr.u32 %r20, %r19, 20;
    and.b32 %r20, %r20, 15;
    shr.u32 %r21, %r33, 17;
    and.b32 %r21, %r21, 1;
    shl.b32 %r21, %r21, 4;
    or.b32 %r20, %r20, %r21;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f14, %f17;

    shr.u32 %r20, %r19, 28;
    shr.u32 %r21, %r33, 25;
    and.b32 %r21, %r21, 1;
    shl.b32 %r21, %r21, 4;
    or.b32 %r20, %r20, %r21;
    cvt.rn.f32.u32 %f16, %r20;
    fma.rn.f32 %f17, %f16, %f15, %f17;

    add.f32 %f18, %f12, %f13;
    add.f32 %f18, %f18, %f14;
    add.f32 %f18, %f18, %f15;
    fma.rn.f32 %f1, %f6, %f17, %f1;
    neg.f32 %f19, %f7;
    fma.rn.f32 %f1, %f19, %f18, %f1;

    add.u64 %rd4, %rd4, 176;
    add.u64 %rd7, %rd7, 1024;
    add.u32 %r17, %r17, 1;
    bra LOOP;

LOOP_DONE:
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 16, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 8, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 4, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 2, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r18, %f1;
    shfl.sync.down.b32 %r19, %r18, 1, 31, -1;
    mov.b32 %f2, %r19;
    add.f32 %f1, %f1, %f2;

    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra DONE;
    mul.wide.u32 %rd11, %r7, 4;
    add.u64 %rd11, %rd3, %rd11;
    st.global.f32 [%rd11], %f1;
DONE:
    ret;
}}
"#
    )
}

/// Multi-row `Q4_0` (18B / 32) GEMV, 2-block unrolled with odd-block tail.
const PTX_GEMV_Q4_0: &str = r#".version 7.0
.target sm_52
.address_size 64

.visible .entry gemv(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols
)
{
    .reg .pred %p<4>;
    .reg .b16 %h<4>;
    .reg .b32 %r<18>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [px];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp_id
    and.b32 %r6, %r4, 31;         // lane (0..31)
    shl.b32 %r7, %r3, 2;
    add.u32 %r7, %r7, %r5;        // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra DONE;

    shr.u32 %r8, %r2, 5;          // nblk = cols / 32
    mul.lo.u32 %r9, %r8, 18;      // row_stride
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd4, %rd1, %rd4;     // w_row

    and.b32 %r16, %r6, 15;        // j = lane & 15
    cvt.u64.u32 %rd5, %r16;
    shr.u32 %r17, %r6, 4;         // half = lane >> 4
    shl.b32 %r17, %r17, 2;        // sh = half * 4 (0 or 4)
    shl.b32 %r10, %r6, 2;         // lane * 4
    cvt.u64.u32 %rd6, %r10;
    add.u64 %rd7, %rd2, %rd6;     // x + lane * 4

    mov.f32 %f1, 0f00000000;
    mov.u32 %r11, 0;
    and.b32 %r12, %r8, 0xFFFFFFFE;

LOOP2:
    setp.ge.u32 %p2, %r11, %r12;
    @%p2 bra TAIL;

    add.u64 %rd8, %rd4, %rd5;
    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+18];
    ld.global.u8 %r13, [%rd8+2];
    ld.global.u8 %r14, [%rd8+20];
    ld.global.f32 %f4, [%rd7];
    ld.global.f32 %f5, [%rd7+128];

    shr.u32 %r13, %r13, %r17;
    and.b32 %r13, %r13, 15;
    sub.s32 %r13, %r13, 8;
    shr.u32 %r14, %r14, %r17;
    and.b32 %r14, %r14, 15;
    sub.s32 %r14, %r14, 8;

    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    cvt.rn.f32.s32 %f6, %r13;
    cvt.rn.f32.s32 %f7, %r14;
    mul.f32 %f6, %f6, %f4;
    mul.f32 %f7, %f7, %f5;
    fma.rn.f32 %f1, %f2, %f6, %f1;
    fma.rn.f32 %f1, %f3, %f7, %f1;

    add.u64 %rd4, %rd4, 36;
    add.u64 %rd7, %rd7, 256;
    add.u32 %r11, %r11, 2;
    bra LOOP2;

TAIL:
    setp.ge.u32 %p3, %r11, %r8;
    @%p3 bra REDUCE;
    add.u64 %rd8, %rd4, %rd5;
    ld.global.u16 %h1, [%rd4];
    ld.global.u8 %r13, [%rd8+2];
    ld.global.f32 %f4, [%rd7];
    shr.u32 %r13, %r13, %r17;
    and.b32 %r13, %r13, 15;
    sub.s32 %r13, %r13, 8;
    cvt.f32.f16 %f2, %h1;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f6, %f6, %f4;
    fma.rn.f32 %f1, %f2, %f6, %f1;

REDUCE:
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 16, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 8, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 4, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 2, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 1, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;

    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra DONE;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd9, %rd3, %rd9;
    st.global.f32 [%rd9], %f1;
DONE:
    ret;
}
"#;

/// Multi-row `Q5_0` (22B / 32) GEMV, 2-block unrolled with odd-block tail.
/// `22` is 2-byte aligned, so `qh` uses two `ld.global.u16` loads.
const PTX_GEMV_Q5_0: &str = r#".version 7.0
.target sm_52
.address_size 64

.visible .entry gemv(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols
)
{
    .reg .pred %p<4>;
    .reg .b16 %h<4>;
    .reg .b32 %r<22>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [px];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp_id
    and.b32 %r6, %r4, 31;         // lane (0..31)
    shl.b32 %r7, %r3, 2;
    add.u32 %r7, %r7, %r5;        // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra DONE;

    shr.u32 %r8, %r2, 5;          // nblk = cols / 32
    mul.lo.u32 %r9, %r8, 22;      // row_stride
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd4, %rd1, %rd4;     // w_row

    and.b32 %r16, %r6, 15;        // j = lane & 15
    cvt.u64.u32 %rd5, %r16;
    shr.u32 %r17, %r6, 4;         // half = lane >> 4
    shl.b32 %r17, %r17, 2;        // sh = half * 4 (0 or 4)
    shl.b32 %r10, %r6, 2;         // lane * 4
    cvt.u64.u32 %rd6, %r10;
    add.u64 %rd7, %rd2, %rd6;     // x + lane * 4

    mov.f32 %f1, 0f00000000;
    mov.u32 %r11, 0;
    and.b32 %r12, %r8, 0xFFFFFFFE;

LOOP2:
    setp.ge.u32 %p2, %r11, %r12;
    @%p2 bra TAIL;

    add.u64 %rd8, %rd4, %rd5;
    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+22];
    ld.global.u16 %r18, [%rd4+2];
    ld.global.u16 %r19, [%rd4+4];
    ld.global.u16 %r20, [%rd4+24];
    ld.global.u16 %r21, [%rd4+26];
    ld.global.u8 %r13, [%rd8+6];
    ld.global.u8 %r14, [%rd8+28];
    ld.global.f32 %f4, [%rd7];
    ld.global.f32 %f5, [%rd7+128];

    shl.b32 %r19, %r19, 16;
    or.b32 %r18, %r18, %r19;
    shr.u32 %r18, %r18, %r6;
    and.b32 %r18, %r18, 1;
    shl.b32 %r18, %r18, 4;
    shr.u32 %r13, %r13, %r17;
    and.b32 %r13, %r13, 15;
    or.b32 %r13, %r13, %r18;
    sub.s32 %r13, %r13, 16;

    shl.b32 %r21, %r21, 16;
    or.b32 %r20, %r20, %r21;
    shr.u32 %r20, %r20, %r6;
    and.b32 %r20, %r20, 1;
    shl.b32 %r20, %r20, 4;
    shr.u32 %r14, %r14, %r17;
    and.b32 %r14, %r14, 15;
    or.b32 %r14, %r14, %r20;
    sub.s32 %r14, %r14, 16;

    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    cvt.rn.f32.s32 %f6, %r13;
    cvt.rn.f32.s32 %f7, %r14;
    mul.f32 %f6, %f6, %f4;
    mul.f32 %f7, %f7, %f5;
    fma.rn.f32 %f1, %f2, %f6, %f1;
    fma.rn.f32 %f1, %f3, %f7, %f1;

    add.u64 %rd4, %rd4, 44;
    add.u64 %rd7, %rd7, 256;
    add.u32 %r11, %r11, 2;
    bra LOOP2;

TAIL:
    setp.ge.u32 %p3, %r11, %r8;
    @%p3 bra REDUCE;
    add.u64 %rd8, %rd4, %rd5;
    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %r18, [%rd4+2];
    ld.global.u16 %r19, [%rd4+4];
    ld.global.u8 %r13, [%rd8+6];
    ld.global.f32 %f4, [%rd7];
    shl.b32 %r19, %r19, 16;
    or.b32 %r18, %r18, %r19;
    shr.u32 %r18, %r18, %r6;
    and.b32 %r18, %r18, 1;
    shl.b32 %r18, %r18, 4;
    shr.u32 %r13, %r13, %r17;
    and.b32 %r13, %r13, 15;
    or.b32 %r13, %r13, %r18;
    sub.s32 %r13, %r13, 16;
    cvt.f32.f16 %f2, %h1;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f6, %f6, %f4;
    fma.rn.f32 %f1, %f2, %f6, %f1;

REDUCE:
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 16, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 8, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 4, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 2, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 1, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;

    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra DONE;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd9, %rd3, %rd9;
    st.global.f32 [%rd9], %f1;
DONE:
    ret;
}
"#;

/// Multi-row `Q6_K` (210B / 256) GEMV.
/// `210` is 2-byte aligned (not 4-byte), so `d`, `ql`, and `qh` use coalesced `ld.global.u16`,
/// `sc` uses `ld.global.s8` (4 scales/lane since both bytes of a pair share a 16-elem sub-block),
/// and `x` uses 8-byte aligned `ld.global.v2.f32`.
/// Lane mapping: `half = lane >> 4` (0 or 1), `u = lane & 15` (0..15, 2 bytes/lane).
const PTX_GEMV_Q6K: &str = r#".version 7.0
.target sm_52
.address_size 64

.visible .entry gemv(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols
)
{
    .reg .pred %p<4>;
    .reg .b16 %h<5>;
    .reg .b32 %r<28>;
    .reg .b64 %rd<13>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [px];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp_id
    and.b32 %r6, %r4, 31;         // lane (0..31)
    shl.b32 %r7, %r3, 2;
    add.u32 %r7, %r7, %r5;        // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra DONE;

    shr.u32 %r8, %r2, 8;          // nblk = cols / 256
    mul.lo.u32 %r9, %r8, 210;     // row_stride
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd4, %rd1, %rd4;     // w_row

    // half = lane >> 4 (0 or 1), u = lane & 15 (0..15)
    shr.u32 %r10, %r6, 4;         // half
    and.b32 %r11, %r6, 15;        // u

    shl.b32 %r12, %r10, 6;        // half * 64
    shl.b32 %r13, %r11, 1;        // u * 2
    add.u32 %r12, %r12, %r13;     // ql byte offset: half * 64 + u * 2
    cvt.u64.u32 %rd5, %r12;

    shl.b32 %r14, %r10, 5;        // half * 32
    add.u32 %r14, %r14, %r13;
    add.u32 %r14, %r14, 128;      // qh byte offset: 128 + half * 32 + u * 2
    cvt.u64.u32 %rd6, %r14;

    shl.b32 %r15, %r10, 9;        // half * 512 bytes (128 floats)
    shl.b32 %r16, %r11, 3;        // u * 8 bytes (2 floats)
    add.u32 %r15, %r15, %r16;
    cvt.u64.u32 %rd7, %r15;
    add.u64 %rd7, %rd2, %rd7;     // x + (half * 128 + u * 2) * 4

    shl.b32 %r17, %r10, 3;        // half * 8
    shr.u32 %r18, %r11, 3;        // is_sub = u >> 3 (0 or 1)
    add.u32 %r17, %r17, %r18;
    add.u32 %r17, %r17, 192;      // 192 + half * 8 + is_sub
    cvt.u64.u32 %rd8, %r17;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r19, 0;
    and.b32 %r27, %r8, 0xFFFFFFFE; // even pair count

LOOP2:
    setp.ge.u32 %p2, %r19, %r27;
    @%p2 bra TAIL;

    // Prefetch / issue loads for two super-blocks back-to-back to hide DRAM latency.
    ld.global.u16 %h1, [%rd4+208];
    add.u64 %rd9, %rd4, %rd5;
    add.u64 %rd10, %rd4, %rd6;
    add.u64 %rd11, %rd4, %rd8;
    ld.global.u16 %h2, [%rd9];
    ld.global.u16 %h3, [%rd9+32];
    ld.global.u16 %h4, [%rd10];
    ld.global.s8 %r20, [%rd11];
    ld.global.s8 %r21, [%rd11+2];
    ld.global.s8 %r22, [%rd11+4];
    ld.global.s8 %r23, [%rd11+6];

    cvt.f32.f16 %f2, %h1;
    mov.f32 %f3, 0f00000000;
    cvt.u32.u16 %r24, %h2;
    cvt.u32.u16 %r25, %h3;
    cvt.u32.u16 %r26, %h4;

    ld.global.v2.f32 {%f4, %f5}, [%rd7];
    and.b32 %r13, %r24, 15;
    and.b32 %r12, %r26, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f7, %f6, %f4;
    shr.u32 %r13, %r24, 8;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 8;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    fma.rn.f32 %f7, %f6, %f5, %f7;
    cvt.rn.f32.s32 %f8, %r20;
    fma.rn.f32 %f3, %f8, %f7, %f3;

    ld.global.v2.f32 {%f4, %f5}, [%rd7+128];
    and.b32 %r13, %r25, 15;
    shr.u32 %r12, %r26, 2;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f7, %f6, %f4;
    shr.u32 %r13, %r25, 8;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 10;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    fma.rn.f32 %f7, %f6, %f5, %f7;
    cvt.rn.f32.s32 %f8, %r21;
    fma.rn.f32 %f3, %f8, %f7, %f3;

    ld.global.v2.f32 {%f4, %f5}, [%rd7+256];
    shr.u32 %r13, %r24, 4;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 4;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f7, %f6, %f4;
    shr.u32 %r13, %r24, 12;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 12;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    fma.rn.f32 %f7, %f6, %f5, %f7;
    cvt.rn.f32.s32 %f8, %r22;
    fma.rn.f32 %f3, %f8, %f7, %f3;

    ld.global.v2.f32 {%f4, %f5}, [%rd7+384];
    shr.u32 %r13, %r25, 4;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 6;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f7, %f6, %f4;
    shr.u32 %r13, %r25, 12;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 14;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    fma.rn.f32 %f7, %f6, %f5, %f7;
    cvt.rn.f32.s32 %f8, %r23;
    fma.rn.f32 %f3, %f8, %f7, %f3;
    fma.rn.f32 %f1, %f2, %f3, %f1;

    // Second super-block (+210 bytes w, +1024 bytes x)
    ld.global.u16 %h1, [%rd4+418];
    ld.global.u16 %h2, [%rd9+210];
    ld.global.u16 %h3, [%rd9+242];
    ld.global.u16 %h4, [%rd10+210];
    ld.global.s8 %r20, [%rd11+210];
    ld.global.s8 %r21, [%rd11+212];
    ld.global.s8 %r22, [%rd11+214];
    ld.global.s8 %r23, [%rd11+216];

    cvt.f32.f16 %f2, %h1;
    mov.f32 %f3, 0f00000000;
    cvt.u32.u16 %r24, %h2;
    cvt.u32.u16 %r25, %h3;
    cvt.u32.u16 %r26, %h4;

    ld.global.v2.f32 {%f4, %f5}, [%rd7+1024];
    and.b32 %r13, %r24, 15;
    and.b32 %r12, %r26, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f7, %f6, %f4;
    shr.u32 %r13, %r24, 8;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 8;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    fma.rn.f32 %f7, %f6, %f5, %f7;
    cvt.rn.f32.s32 %f8, %r20;
    fma.rn.f32 %f3, %f8, %f7, %f3;

    ld.global.v2.f32 {%f4, %f5}, [%rd7+1152];
    and.b32 %r13, %r25, 15;
    shr.u32 %r12, %r26, 2;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f7, %f6, %f4;
    shr.u32 %r13, %r25, 8;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 10;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    fma.rn.f32 %f7, %f6, %f5, %f7;
    cvt.rn.f32.s32 %f8, %r21;
    fma.rn.f32 %f3, %f8, %f7, %f3;

    ld.global.v2.f32 {%f4, %f5}, [%rd7+1280];
    shr.u32 %r13, %r24, 4;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 4;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f7, %f6, %f4;
    shr.u32 %r13, %r24, 12;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 12;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    fma.rn.f32 %f7, %f6, %f5, %f7;
    cvt.rn.f32.s32 %f8, %r22;
    fma.rn.f32 %f3, %f8, %f7, %f3;

    ld.global.v2.f32 {%f4, %f5}, [%rd7+1408];
    shr.u32 %r13, %r25, 4;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 6;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f7, %f6, %f4;
    shr.u32 %r13, %r25, 12;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 14;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    fma.rn.f32 %f7, %f6, %f5, %f7;
    cvt.rn.f32.s32 %f8, %r23;
    fma.rn.f32 %f3, %f8, %f7, %f3;
    fma.rn.f32 %f1, %f2, %f3, %f1;

    add.u64 %rd4, %rd4, 420;
    add.u64 %rd7, %rd7, 2048;
    add.u32 %r19, %r19, 2;
    bra LOOP2;

TAIL:
    setp.ge.u32 %p3, %r19, %r8;
    @%p3 bra LOOP_DONE;

    ld.global.u16 %h1, [%rd4+208];
    cvt.f32.f16 %f2, %h1;
    mov.f32 %f3, 0f00000000;

    add.u64 %rd9, %rd4, %rd5;
    add.u64 %rd10, %rd4, %rd6;
    add.u64 %rd11, %rd4, %rd8;
    ld.global.u16 %h2, [%rd9];
    ld.global.u16 %h3, [%rd9+32];
    ld.global.u16 %h4, [%rd10];
    ld.global.s8 %r20, [%rd11];
    ld.global.s8 %r21, [%rd11+2];
    ld.global.s8 %r22, [%rd11+4];
    ld.global.s8 %r23, [%rd11+6];

    cvt.u32.u16 %r24, %h2;
    cvt.u32.u16 %r25, %h3;
    cvt.u32.u16 %r26, %h4;

    ld.global.v2.f32 {%f4, %f5}, [%rd7];
    and.b32 %r13, %r24, 15;
    and.b32 %r12, %r26, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f7, %f6, %f4;
    shr.u32 %r13, %r24, 8;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 8;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    fma.rn.f32 %f7, %f6, %f5, %f7;
    cvt.rn.f32.s32 %f8, %r20;
    fma.rn.f32 %f3, %f8, %f7, %f3;

    ld.global.v2.f32 {%f4, %f5}, [%rd7+128];
    and.b32 %r13, %r25, 15;
    shr.u32 %r12, %r26, 2;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f7, %f6, %f4;
    shr.u32 %r13, %r25, 8;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 10;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    fma.rn.f32 %f7, %f6, %f5, %f7;
    cvt.rn.f32.s32 %f8, %r21;
    fma.rn.f32 %f3, %f8, %f7, %f3;

    ld.global.v2.f32 {%f4, %f5}, [%rd7+256];
    shr.u32 %r13, %r24, 4;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 4;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f7, %f6, %f4;
    shr.u32 %r13, %r24, 12;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 12;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    fma.rn.f32 %f7, %f6, %f5, %f7;
    cvt.rn.f32.s32 %f8, %r22;
    fma.rn.f32 %f3, %f8, %f7, %f3;

    ld.global.v2.f32 {%f4, %f5}, [%rd7+384];
    shr.u32 %r13, %r25, 4;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 6;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f7, %f6, %f4;
    shr.u32 %r13, %r25, 12;
    and.b32 %r13, %r13, 15;
    shr.u32 %r12, %r26, 14;
    and.b32 %r12, %r12, 3;
    shl.b32 %r12, %r12, 4;
    or.b32 %r13, %r13, %r12;
    sub.s32 %r13, %r13, 32;
    cvt.rn.f32.s32 %f6, %r13;
    fma.rn.f32 %f7, %f6, %f5, %f7;
    cvt.rn.f32.s32 %f8, %r23;
    fma.rn.f32 %f3, %f8, %f7, %f3;
    fma.rn.f32 %f1, %f2, %f3, %f1;

LOOP_DONE:
    mov.b32 %r20, %f1;
    shfl.sync.down.b32 %r21, %r20, 16, 31, -1;
    mov.b32 %f2, %r21;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r20, %f1;
    shfl.sync.down.b32 %r21, %r20, 8, 31, -1;
    mov.b32 %f2, %r21;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r20, %f1;
    shfl.sync.down.b32 %r21, %r20, 4, 31, -1;
    mov.b32 %f2, %r21;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r20, %f1;
    shfl.sync.down.b32 %r21, %r20, 2, 31, -1;
    mov.b32 %f2, %r21;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r20, %f1;
    shfl.sync.down.b32 %r21, %r20, 1, 31, -1;
    mov.b32 %f2, %r21;
    add.f32 %f1, %f1, %f2;

    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra DONE;
    mul.wide.u32 %rd12, %r7, 4;
    add.u64 %rd12, %rd3, %rd12;
    st.global.f32 [%rd12], %f1;
DONE:
    ret;
}
"#;

/// Multi-row `Q8_0` (34B / 32) GEMV.
/// `34` is 2-byte aligned (not 4-byte), so `d` uses `ld.global.u16` and `qs[0..32]` uses coalesced `ld.global.s8`.
/// Unrolls 2 blocks per iteration to hide global memory latency.
const PTX_GEMV_Q8_0: &str = r#".version 7.0
.target sm_52
.address_size 64

.visible .entry gemv(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols
)
{
    .reg .pred %p<4>;
    .reg .b16 %h<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [px];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp_id
    and.b32 %r6, %r4, 31;         // lane (0..31)
    shl.b32 %r7, %r3, 2;
    add.u32 %r7, %r7, %r5;        // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra DONE;

    shr.u32 %r8, %r2, 5;          // nblk = cols / 32
    mul.lo.u32 %r9, %r8, 34;      // row_stride
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd4, %rd1, %rd4;     // w_row

    cvt.u64.u32 %rd5, %r6;        // lane
    shl.b32 %r10, %r6, 2;         // lane * 4 bytes
    cvt.u64.u32 %rd6, %r10;
    add.u64 %rd7, %rd2, %rd6;     // x + lane * 4

    mov.f32 %f1, 0f00000000;
    mov.u32 %r11, 0;
    and.b32 %r12, %r8, 0xFFFFFFFE; // even pair count

LOOP2:
    setp.ge.u32 %p2, %r11, %r12;
    @%p2 bra TAIL;

    add.u64 %rd8, %rd4, %rd5;
    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+34];
    ld.global.s8 %r13, [%rd8+2];
    ld.global.s8 %r14, [%rd8+36];
    ld.global.f32 %f4, [%rd7];
    ld.global.f32 %f5, [%rd7+128];

    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    cvt.rn.f32.s32 %f6, %r13;
    cvt.rn.f32.s32 %f7, %r14;
    mul.f32 %f6, %f6, %f4;
    mul.f32 %f7, %f7, %f5;
    fma.rn.f32 %f1, %f2, %f6, %f1;
    fma.rn.f32 %f1, %f3, %f7, %f1;

    add.u64 %rd4, %rd4, 68;
    add.u64 %rd7, %rd7, 256;
    add.u32 %r11, %r11, 2;
    bra LOOP2;

TAIL:
    setp.ge.u32 %p3, %r11, %r8;
    @%p3 bra REDUCE;
    add.u64 %rd8, %rd4, %rd5;
    ld.global.u16 %h1, [%rd4];
    ld.global.s8 %r13, [%rd8+2];
    ld.global.f32 %f4, [%rd7];
    cvt.f32.f16 %f2, %h1;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f6, %f6, %f4;
    fma.rn.f32 %f1, %f2, %f6, %f1;

REDUCE:
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 16, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 8, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 4, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 2, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 1, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;

    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra DONE;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd9, %rd3, %rd9;
    st.global.f32 [%rd9], %f1;
DONE:
    ret;
}
"#;

/// Fused `Q8_0` (34B / 32) `gate_up_glu`: computes `act(dot(w_gate[r], x)) * dot(w_up[r], x)` reading `x` once.
/// Unrolls 2 blocks per iteration to hide global memory latency; `gelu == 0` -> SiLU, else tanh-form GeLU.
fn ptx_gemv_q8_0_gate_up_glu() -> String {
    let neg_log2e = format!("0f{:08X}", (-std::f32::consts::LOG2_E).to_bits());
    let c3 = format!("0f{:08X}", 0.044_715_f32.to_bits());
    let neg_k = format!("0f{:08X}", (-2.0_f32 * (2.0_f32 / std::f32::consts::PI).sqrt() * std::f32::consts::LOG2_E).to_bits());
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry gemv_q8_0_gate_up_glu(
    .param .u64 pw_gate,
    .param .u64 pw_up,
    .param .u64 px,
    .param .u64 pout,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u32 pgelu
)
{{
    .reg .pred %p<4>;
    .reg .b16 %h<5>;
    .reg .b32 %r<18>;
    .reg .b64 %rd<13>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd1, [pw_gate];
    ld.param.u64 %rd10, [pw_up];
    ld.param.u64 %rd2, [px];
    ld.param.u64 %rd3, [pout];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r17, [pgelu];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp_id
    and.b32 %r6, %r4, 31;         // lane (0..31)
    shl.b32 %r7, %r3, 2;
    add.u32 %r7, %r7, %r5;        // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra DONE;

    shr.u32 %r8, %r2, 5;          // nblk = cols / 32
    mul.lo.u32 %r9, %r8, 34;      // row_stride
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd11, %rd10, %rd4;   // w_up_row
    add.u64 %rd4, %rd1, %rd4;     // w_gate_row

    cvt.u64.u32 %rd5, %r6;        // lane
    shl.b32 %r10, %r6, 2;         // lane * 4 bytes
    cvt.u64.u32 %rd6, %r10;
    add.u64 %rd7, %rd2, %rd6;     // x + lane * 4

    mov.f32 %f1, 0f00000000;      // gate_acc
    mov.f32 %f10, 0f00000000;     // up_acc
    mov.u32 %r11, 0;
    and.b32 %r12, %r8, 0xFFFFFFFE;

LOOP2:
    setp.ge.u32 %p2, %r11, %r12;
    @%p2 bra TAIL;

    ld.global.f32 %f4, [%rd7];
    ld.global.f32 %f5, [%rd7+128];

    add.u64 %rd8, %rd4, %rd5;
    add.u64 %rd12, %rd11, %rd5;
    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+34];
    ld.global.s8 %r13, [%rd8+2];
    ld.global.s8 %r14, [%rd8+36];
    ld.global.u16 %h3, [%rd11];
    ld.global.u16 %h4, [%rd11+34];
    ld.global.s8 %r15, [%rd12+2];
    ld.global.s8 %r16, [%rd12+36];

    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    cvt.rn.f32.s32 %f6, %r13;
    cvt.rn.f32.s32 %f7, %r14;
    mul.f32 %f6, %f6, %f4;
    mul.f32 %f7, %f7, %f5;
    fma.rn.f32 %f1, %f2, %f6, %f1;
    fma.rn.f32 %f1, %f3, %f7, %f1;

    cvt.f32.f16 %f11, %h3;
    cvt.f32.f16 %f12, %h4;
    cvt.rn.f32.s32 %f13, %r15;
    cvt.rn.f32.s32 %f14, %r16;
    mul.f32 %f13, %f13, %f4;
    mul.f32 %f14, %f14, %f5;
    fma.rn.f32 %f10, %f11, %f13, %f10;
    fma.rn.f32 %f10, %f12, %f14, %f10;

    add.u64 %rd4, %rd4, 68;
    add.u64 %rd11, %rd11, 68;
    add.u64 %rd7, %rd7, 256;
    add.u32 %r11, %r11, 2;
    bra LOOP2;

TAIL:
    setp.ge.u32 %p3, %r11, %r8;
    @%p3 bra REDUCE;
    ld.global.f32 %f4, [%rd7];
    add.u64 %rd8, %rd4, %rd5;
    add.u64 %rd12, %rd11, %rd5;
    ld.global.u16 %h1, [%rd4];
    ld.global.s8 %r13, [%rd8+2];
    ld.global.u16 %h3, [%rd11];
    ld.global.s8 %r15, [%rd12+2];
    cvt.f32.f16 %f2, %h1;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f6, %f6, %f4;
    fma.rn.f32 %f1, %f2, %f6, %f1;
    cvt.f32.f16 %f11, %h3;
    cvt.rn.f32.s32 %f13, %r15;
    mul.f32 %f13, %f13, %f4;
    fma.rn.f32 %f10, %f11, %f13, %f10;

REDUCE:
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 16, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 8, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 4, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 2, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 1, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;

    mov.b32 %r14, %f10;
    shfl.sync.down.b32 %r15, %r14, 16, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f10, %f10, %f2;
    mov.b32 %r14, %f10;
    shfl.sync.down.b32 %r15, %r14, 8, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f10, %f10, %f2;
    mov.b32 %r14, %f10;
    shfl.sync.down.b32 %r15, %r14, 4, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f10, %f10, %f2;
    mov.b32 %r14, %f10;
    shfl.sync.down.b32 %r15, %r14, 2, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f10, %f10, %f2;
    mov.b32 %r14, %f10;
    shfl.sync.down.b32 %r15, %r14, 1, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f10, %f10, %f2;

    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra DONE;
    setp.ne.u32 %p3, %r17, 0;
    @%p3 bra DO_GELU;
    mul.f32 %f15, %f1, {neg_log2e};
    ex2.approx.f32 %f15, %f15;
    add.f32 %f15, %f15, 0f3F800000;
    div.rn.f32 %f16, %f1, %f15;
    bra WRITE_OUT;
DO_GELU:
    mul.f32 %f15, %f1, %f1;
    mul.f32 %f15, %f15, %f1;
    fma.rn.f32 %f17, %f15, {c3}, %f1;
    mul.f32 %f17, %f17, {neg_k};
    ex2.approx.f32 %f17, %f17;
    add.f32 %f17, %f17, 0f3F800000;
    div.rn.f32 %f16, %f1, %f17;
WRITE_OUT:
    mul.f32 %f16, %f16, %f10;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd9, %rd3, %rd9;
    st.global.f32 [%rd9], %f16;
DONE:
    ret;
}}
"#
    )
}

/// Fused `Q8_0` (34B / 32) `qkv` GEMV: single launch reading `x` once for `Q`, `K`, and `V`.
/// Partitions CTAs at `ROWS_PER_CTA = 4` granularity (zero warp divergence).
fn ptx_gemv_q8_0_qkv() -> String {
    r#".version 7.0
.target sm_52
.address_size 64

.visible .entry gemv_q8_0_qkv(
    .param .u64 pwq,
    .param .u64 pwk,
    .param .u64 pwv,
    .param .u64 px,
    .param .u64 pq,
    .param .u64 pk,
    .param .u64 pv,
    .param .u32 pnq,
    .param .u32 pnk,
    .param .u32 pnv,
    .param .u32 pcols
)
{
    .reg .pred %p<4>;
    .reg .b16 %h<4>;
    .reg .b32 %r<22>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd2, [px];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r18, [pnq];
    ld.param.u32 %r19, [pnk];
    ld.param.u32 %r20, [pnv];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;

    add.u32 %r13, %r18, 3;
    shr.u32 %r13, %r13, 2;
    add.u32 %r14, %r19, 3;
    shr.u32 %r14, %r14, 2;
    add.u32 %r15, %r13, %r14;

    setp.lt.u32 %p1, %r3, %r13;
    @%p1 bra SEL_Q;
    setp.lt.u32 %p1, %r3, %r15;
    @%p1 bra SEL_K;
    sub.u32 %r3, %r3, %r15;
    ld.param.u64 %rd1, [pwv];
    ld.param.u64 %rd3, [pv];
    mov.u32 %r1, %r20;
    bra SEL_DONE;
SEL_Q:
    ld.param.u64 %rd1, [pwq];
    ld.param.u64 %rd3, [pq];
    mov.u32 %r1, %r18;
    bra SEL_DONE;
SEL_K:
    sub.u32 %r3, %r3, %r13;
    ld.param.u64 %rd1, [pwk];
    ld.param.u64 %rd3, [pk];
    mov.u32 %r1, %r19;
SEL_DONE:
    shl.b32 %r7, %r3, 2;
    add.u32 %r7, %r7, %r5;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra DONE;

    shr.u32 %r8, %r2, 5;
    mul.lo.u32 %r9, %r8, 34;
    mul.wide.u32 %rd4, %r7, %r9;
    add.u64 %rd4, %rd1, %rd4;

    cvt.u64.u32 %rd5, %r6;
    shl.b32 %r10, %r6, 2;
    cvt.u64.u32 %rd6, %r10;
    add.u64 %rd7, %rd2, %rd6;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r11, 0;
    and.b32 %r12, %r8, 0xFFFFFFFE;

LOOP2:
    setp.ge.u32 %p2, %r11, %r12;
    @%p2 bra TAIL;

    add.u64 %rd8, %rd4, %rd5;
    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+34];
    ld.global.s8 %r13, [%rd8+2];
    ld.global.s8 %r14, [%rd8+36];
    ld.global.f32 %f4, [%rd7];
    ld.global.f32 %f5, [%rd7+128];

    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    cvt.rn.f32.s32 %f6, %r13;
    cvt.rn.f32.s32 %f7, %r14;
    mul.f32 %f6, %f6, %f4;
    mul.f32 %f7, %f7, %f5;
    fma.rn.f32 %f1, %f2, %f6, %f1;
    fma.rn.f32 %f1, %f3, %f7, %f1;

    add.u64 %rd4, %rd4, 68;
    add.u64 %rd7, %rd7, 256;
    add.u32 %r11, %r11, 2;
    bra LOOP2;

TAIL:
    setp.ge.u32 %p3, %r11, %r8;
    @%p3 bra REDUCE;
    add.u64 %rd8, %rd4, %rd5;
    ld.global.u16 %h1, [%rd4];
    ld.global.s8 %r13, [%rd8+2];
    ld.global.f32 %f4, [%rd7];
    cvt.f32.f16 %f2, %h1;
    cvt.rn.f32.s32 %f6, %r13;
    mul.f32 %f6, %f6, %f4;
    fma.rn.f32 %f1, %f2, %f6, %f1;

REDUCE:
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 16, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 8, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 4, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 2, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;
    mov.b32 %r14, %f1;
    shfl.sync.down.b32 %r15, %r14, 1, 31, -1;
    mov.b32 %f2, %r15;
    add.f32 %f1, %f1, %f2;

    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra DONE;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd9, %rd3, %rd9;
    st.global.f32 [%rd9], %f1;
DONE:
    ret;
}
"#
    .to_string()
}

/// Generates `sm_52`-safe 1-warp/row GEMV (or indexed MoE GEMV with grid `(rows, n_active)`)
/// for any `IQ*` 256-elem super-block type reusing `ptx::emit_iq_lane8_dequant`.
pub fn ptx_gemv_iq(ty: GgmlType, moe: bool) -> Option<(String, &'static str)> {
    use std::fmt::Write as _;
    let (bs, _) = ptx::iq_geom(ty)?;
    let body = ptx::emit_iq_lane8_dequant(ty)?;
    let entry = if moe { "moe_gemv_iq" } else { "gemv_iq" };
    let params = if moe {
        r#"    .param .u64 pbase,
    .param .u64 pexp_bytes,
    .param .u64 pids,
    .param .u64 pweights,
    .param .u64 px,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u64 plut"#
    } else {
        r#"    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u64 plut"#
    };
    let setup = if moe {
        r#"    mov.u32 %r2, %ctaid.y;          // active slot (0..k-1)
    ld.param.u64 %rd1, [pbase];
    ld.param.u64 %rd2, [pexp_bytes];
    ld.param.u64 %rd3, [pids];
    mul.wide.u32 %rd4, %r2, 4;
    add.u64 %rd3, %rd3, %rd4;
    ld.global.u32 %r3, [%rd3];      // expert_id
    mul.wide.u32 %rd4, %r3, 1;
    mad.lo.u64 %rd1, %rd4, %rd2, %rd1; // expert weight base
    mad.lo.u32 %r5, %r2, %r0, %r1;  // y_idx = slot * rows + row
    ld.param.u64 %rd16, [pweights];
    setp.eq.u64 %p3, %rd16, 0;
    @%p3 mov.f32 %f14, 0f3F800000;
    @%p3 bra W_DONE;
    mul.wide.u32 %rd4, %r2, 4;
    add.u64 %rd16, %rd16, %rd4;
    ld.global.f32 %f14, [%rd16];
W_DONE:"#
    } else {
        r#"    ld.param.u64 %rd1, [pw];
    mov.u32 %r5, %r1;               // y_idx = row
    mov.f32 %f14, 0f3F800000;"#
    };
    let mut s = String::with_capacity(body.len() + 2048);
    let _ = writeln!(
        s,
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry {entry}(
{params}
)
{{
    .reg .pred %p<5>;
    .reg .b16 %h<4>;
    .reg .b32 %r<34>;
    .reg .b64 %rd<22>;
    .reg .f32 %f<16>;

    mov.u32 %r1, %ctaid.x;          // row
    ld.param.u32 %r0, [prows];
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    ld.param.u32 %r32, [pcols];
    mov.u32 %r4, %tid.x;            // lane (0..31)
    shr.u32 %r7, %r4, 2;            // ib (0..7)
    and.b32 %r8, %r4, 3;            // l (0..3)
{setup}
    ld.param.u64 %rd17, [px];
    ld.param.u64 %rd18, [py];
    ld.param.u64 %rd15, [plut];

    shr.u32 %r33, %r32, 8;          // n_sb = cols / 256
    mul.lo.u32 %r30, %r33, {bs};    // row_bytes
    mul.wide.u32 %rd19, %r1, %r30;
    add.u64 %rd19, %rd1, %rd19;     // row_ptr

    shl.b32 %r31, %r4, 5;           // lane * 8 * 4B
    cvt.u64.u32 %rd20, %r31;
    add.u64 %rd20, %rd17, %rd20;    // x lane ptr

    mov.f32 %f15, 0f00000000;       // acc
    mov.u32 %r31, 0;                // sb idx
SB_LOOP:
    setp.ge.u32 %p0, %r31, %r33;
    @%p0 bra SB_DONE;
    mov.u64 %rd4, %rd19;
{body}
    ld.global.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd20];
    fma.rn.f32 %f15, %f0, %f8, %f15;
    fma.rn.f32 %f15, %f1, %f9, %f15;
    fma.rn.f32 %f15, %f2, %f10, %f15;
    fma.rn.f32 %f15, %f3, %f11, %f15;
    ld.global.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd20+16];
    fma.rn.f32 %f15, %f4, %f8, %f15;
    fma.rn.f32 %f15, %f5, %f9, %f15;
    fma.rn.f32 %f15, %f6, %f10, %f15;
    fma.rn.f32 %f15, %f7, %f11, %f15;
    add.u64 %rd19, %rd19, {bs};
    add.u64 %rd20, %rd20, 1024;
    add.u32 %r31, %r31, 1;
    bra SB_LOOP;
SB_DONE:
    mov.b32 %r28, %f15;
    shfl.sync.down.b32 %r29, %r28, 16, 31, -1;
    mov.b32 %f12, %r29;
    add.f32 %f15, %f15, %f12;
    mov.b32 %r28, %f15;
    shfl.sync.down.b32 %r29, %r28, 8, 31, -1;
    mov.b32 %f12, %r29;
    add.f32 %f15, %f15, %f12;
    mov.b32 %r28, %f15;
    shfl.sync.down.b32 %r29, %r28, 4, 31, -1;
    mov.b32 %f12, %r29;
    add.f32 %f15, %f15, %f12;
    mov.b32 %r28, %f15;
    shfl.sync.down.b32 %r29, %r28, 2, 31, -1;
    mov.b32 %f12, %r29;
    add.f32 %f15, %f15, %f12;
    mov.b32 %r28, %f15;
    shfl.sync.down.b32 %r29, %r28, 1, 31, -1;
    mov.b32 %f12, %r29;
    add.f32 %f15, %f15, %f12;
    setp.eq.u32 %p0, %r4, 0;
    @!%p0 bra DONE;
    mul.f32 %f15, %f15, %f14;
    mul.wide.u32 %rd21, %r5, 4;
    add.u64 %rd21, %rd18, %rd21;
    st.global.f32 [%rd21], %f15;
DONE:
    ret;
}}"#
    );
    Some((s, entry))
}

/// Generates `sm_52`-safe 1-warp/row GEMV (or indexed MoE GEMV) for `BF16` weights.
pub fn ptx_gemv_bf16(moe: bool) -> (String, &'static str) {
    let entry = if moe { "moe_gemv_bf16" } else { "gemv_bf16" };
    let params = if moe {
        r#"    .param .u64 pbase,
    .param .u64 pexp_bytes,
    .param .u64 pids,
    .param .u64 pweights,
    .param .u64 px,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols"#
    } else {
        r#"    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols"#
    };
    let setup = if moe {
        r#"    mov.u32 %r2, %ctaid.y;
    ld.param.u64 %rd1, [pbase];
    ld.param.u64 %rd2, [pexp_bytes];
    ld.param.u64 %rd3, [pids];
    mul.wide.u32 %rd4, %r2, 4;
    add.u64 %rd3, %rd3, %rd4;
    ld.global.u32 %r3, [%rd3];
    mul.wide.u32 %rd4, %r3, 1;
    mad.lo.u64 %rd1, %rd4, %rd2, %rd1;
    mad.lo.u32 %r5, %r2, %r0, %r1;
    ld.param.u64 %rd5, [pweights];
    setp.eq.u64 %p1, %rd5, 0;
    @%p1 mov.f32 %f4, 0f3F800000;
    @%p1 bra BW_DONE;
    mul.wide.u32 %rd4, %r2, 4;
    add.u64 %rd5, %rd5, %rd4;
    ld.global.f32 %f4, [%rd5];
BW_DONE:"#
    } else {
        r#"    ld.param.u64 %rd1, [pw];
    mov.u32 %r5, %r1;
    mov.f32 %f4, 0f3F800000;"#
    };
    let s = format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry {entry}(
{params}
)
{{
    .reg .pred %p<3>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    ld.param.u32 %r0, [prows];
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE;
    ld.param.u32 %r6, [pcols];
    mov.u32 %r4, %tid.x;
{setup}
    ld.param.u64 %rd6, [px];
    ld.param.u64 %rd7, [py];
    mul.wide.u32 %rd8, %r1, %r6;
    shl.b64 %rd8, %rd8, 1;
    add.u64 %rd8, %rd1, %rd8;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r7, %r4;
BLOOP:
    setp.ge.u32 %p0, %r7, %r6;
    @%p0 bra BDONE;
    mul.wide.u32 %rd9, %r7, 2;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.u16 %r8, [%rd9];
    shl.b32 %r8, %r8, 16;
    mov.b32 %f1, %r8;
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd9, %rd6, %rd9;
    ld.global.f32 %f2, [%rd9];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r7, %r7, 32;
    bra BLOOP;
BDONE:
    mov.b32 %r8, %f0;
    shfl.sync.down.b32 %r9, %r8, 16, 31, -1;
    mov.b32 %f1, %r9;
    add.f32 %f0, %f0, %f1;
    mov.b32 %r8, %f0;
    shfl.sync.down.b32 %r9, %r8, 8, 31, -1;
    mov.b32 %f1, %r9;
    add.f32 %f0, %f0, %f1;
    mov.b32 %r8, %f0;
    shfl.sync.down.b32 %r9, %r8, 4, 31, -1;
    mov.b32 %f1, %r9;
    add.f32 %f0, %f0, %f1;
    mov.b32 %r8, %f0;
    shfl.sync.down.b32 %r9, %r8, 2, 31, -1;
    mov.b32 %f1, %r9;
    add.f32 %f0, %f0, %f1;
    mov.b32 %r8, %f0;
    shfl.sync.down.b32 %r9, %r8, 1, 31, -1;
    mov.b32 %f1, %r9;
    add.f32 %f0, %f0, %f1;
    setp.eq.u32 %p0, %r4, 0;
    @!%p0 bra DONE;
    mul.f32 %f0, %f0, %f4;
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd9, %rd7, %rd9;
    st.global.f32 [%rd9], %f0;
DONE:
    ret;
}}"#
    );
    (s, entry)
}

/// Lazily compiles and launches multi-row `n = 1` GEMV kernels.
pub struct GemvFast {
    api: Arc<GraphApi>,
    iq_lut: Mutex<Option<DevPtr>>,
    funcs: Mutex<HashMap<(GgmlType, u32), *mut c_void>>,
    funcs_add: Mutex<HashMap<(GgmlType, u32), *mut c_void>>,
    funcs_add_norm: Mutex<HashMap<(GgmlType, u32), *mut c_void>>,
    moe_funcs: Mutex<HashMap<GgmlType, *mut c_void>>,
    gate_up_fn: Mutex<Option<*mut c_void>>,
    qkv_fn: Mutex<Option<*mut c_void>>,
    gate_up_q8_fn: Mutex<Option<*mut c_void>>,
    qkv_q8_fn: Mutex<Option<*mut c_void>>,
}

impl Drop for GemvFast {
    fn drop(&mut self) {
        if let Ok(mut g) = self.iq_lut.lock() {
            if let Some(ptr) = g.take() {
                // SAFETY: `ptr` came from `cuMemAlloc_v2` on this context.
                unsafe {
                    let _ = (self.api.mem_free)(ptr);
                }
                infer_core::hardware::device_gave(ptx::IQ_LUT_BYTES as u64);
            }
        }
    }
}

// SAFETY: driver function handles are immutable once loaded on the context.
unsafe impl Send for GemvFast {}
unsafe impl Sync for GemvFast {}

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

impl GemvFast {
    pub fn new(api: Arc<GraphApi>) -> GemvFast {
        GemvFast {
            api,
            iq_lut: Mutex::new(None),
            funcs: Mutex::new(HashMap::new()),
            funcs_add: Mutex::new(HashMap::new()),
            funcs_add_norm: Mutex::new(HashMap::new()),
            moe_funcs: Mutex::new(HashMap::new()),
            gate_up_fn: Mutex::new(None),
            qkv_fn: Mutex::new(None),
            gate_up_q8_fn: Mutex::new(None),
            qkv_q8_fn: Mutex::new(None),
        }
    }

    unsafe fn ensure_iq_lut(&self) -> Result<DevPtr, String> {
        let mut g = self.iq_lut.lock().map_err(|_| "gemv iq_lut poisoned".to_string())?;
        if let Some(p) = *g {
            return Ok(p);
        }
        let bytes = ptx::build_iq_lut_bytes();
        let mut p: DevPtr = 0;
        if (self.api.mem_alloc)(&mut p, bytes.len()) != 0 {
            return Err(format!("cuMemAlloc_v2({}) failed for IQ LUT", bytes.len()));
        }
        if (self.api.htod)(p, bytes.as_ptr().cast(), bytes.len()) != 0 {
            let _ = (self.api.mem_free)(p);
            return Err("cuMemcpyHtoD failed for IQ LUT".into());
        }
        infer_core::hardware::device_took(bytes.len() as u64);
        *g = Some(p);
        Ok(p)
    }

    /// Launches indexed MoE GEMV over `n_active` experts in a single kernel launch (grid `(rows, n_active)`).
    /// Supports all `IQ*` types (`cols % 256 == 0`) and `BF16`.
    /// `active_weights == 0` skips scaling.
    ///
    /// # Safety
    /// All device pointers must be valid and sized for the active expert indices and `rows`/`cols`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_moe_gemv(
        &self,
        stream: &Stream,
        ty: GgmlType,
        experts_base: DevPtr,
        expert_bytes: u64,
        active_ids: DevPtr,
        active_weights: DevPtr,
        x: DevPtr,
        out: DevPtr,
        rows: usize,
        cols: usize,
        n_active: usize,
    ) -> Result<(), String> {
        if rows == 0 || n_active == 0 {
            return Ok(());
        }
        let is_iq = ptx::is_iq_lut_type(ty);
        if is_iq && !cols.is_multiple_of(256) {
            return Err(format!("IQ MoE GEMV requires cols % 256 == 0, got {cols}"));
        }
        let func = {
            let mut map = self.moe_funcs.lock().map_err(|_| "gemv moe cache poisoned".to_string())?;
            if let Some(&f) = map.get(&ty) {
                f
            } else {
                let (src, entry) = if is_iq {
                    ptx_gemv_iq(ty, true).ok_or_else(|| format!("no MoE GEMV PTX for {ty:?}"))?
                } else if matches!(ty, GgmlType::Bf16) {
                    ptx_gemv_bf16(true)
                } else {
                    return Err(format!("no MoE GEMV kernel for {ty:?}"));
                };
                let f = load_entry(&self.api, &src, entry)?;
                map.insert(ty, f);
                f
            }
        };
        let (mut bp, mut eb, mut ip, mut wp, mut xp, mut op) = (experts_base, expert_bytes, active_ids, active_weights, x, out);
        let (mut rows_u, mut cols_u) = (rows as u32, cols as u32);
        let rc = if is_iq {
            let mut lp = self.ensure_iq_lut()?;
            let mut params: [*mut c_void; 9] = [
                std::ptr::from_mut(&mut bp).cast(),
                std::ptr::from_mut(&mut eb).cast(),
                std::ptr::from_mut(&mut ip).cast(),
                std::ptr::from_mut(&mut wp).cast(),
                std::ptr::from_mut(&mut xp).cast(),
                std::ptr::from_mut(&mut op).cast(),
                std::ptr::from_mut(&mut rows_u).cast(),
                std::ptr::from_mut(&mut cols_u).cast(),
                std::ptr::from_mut(&mut lp).cast(),
            ];
            (self.api.launch)(func, rows as u32, n_active as u32, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut())
        } else {
            let mut params: [*mut c_void; 8] = [
                std::ptr::from_mut(&mut bp).cast(),
                std::ptr::from_mut(&mut eb).cast(),
                std::ptr::from_mut(&mut ip).cast(),
                std::ptr::from_mut(&mut wp).cast(),
                std::ptr::from_mut(&mut xp).cast(),
                std::ptr::from_mut(&mut op).cast(),
                std::ptr::from_mut(&mut rows_u).cast(),
                std::ptr::from_mut(&mut cols_u).cast(),
            ];
            (self.api.launch)(func, rows as u32, n_active as u32, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut())
        };
        if rc != 0 {
            return Err(format!("moe_gemv launch failed for {ty:?}"));
        }
        Ok(())
    }

    /// Launches `y[r] = dot(w[r, :], x[:])` for `n = 1` decode token.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `(rows, cols)`, `(cols,)`, and `(rows,)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: DevPtr,
        x: DevPtr,
        y: DevPtr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if rows == 0 {
            return Ok(());
        }
        if ptx::is_iq_lut_type(ty) {
            if !cols.is_multiple_of(256) {
                return Err(format!("cols {cols} not divisible by 256 for {ty:?}"));
            }
            let func = {
                let mut map = self.funcs.lock().map_err(|_| "gemv cache poisoned".to_string())?;
                if let Some(&f) = map.get(&(ty, 1)) {
                    f
                } else {
                    let (src, entry) = ptx_gemv_iq(ty, false).ok_or_else(|| format!("no GemvFast IQ PTX for {ty:?}"))?;
                    let f = load_entry(&self.api, &src, entry)?;
                    map.insert((ty, 1), f);
                    f
                }
            };
            let mut lp = self.ensure_iq_lut()?;
            let (mut w_ptr, mut x_ptr, mut y_ptr) = (w, x, y);
            let (mut rows_u, mut cols_u) = (rows as u32, cols as u32);
            let mut params: [*mut c_void; 6] = [
                std::ptr::from_mut(&mut w_ptr).cast(),
                std::ptr::from_mut(&mut x_ptr).cast(),
                std::ptr::from_mut(&mut y_ptr).cast(),
                std::ptr::from_mut(&mut rows_u).cast(),
                std::ptr::from_mut(&mut cols_u).cast(),
                std::ptr::from_mut(&mut lp).cast(),
            ];
            if (self.api.launch)(func, rows as u32, 1, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
                return Err(format!("gemv_iq launch failed for {ty:?}"));
            }
            return Ok(());
        }
        if matches!(ty, GgmlType::Bf16) {
            let func = {
                let mut map = self.funcs.lock().map_err(|_| "gemv cache poisoned".to_string())?;
                if let Some(&f) = map.get(&(ty, 1)) {
                    f
                } else {
                    let (src, entry) = ptx_gemv_bf16(false);
                    let f = load_entry(&self.api, &src, entry)?;
                    map.insert((ty, 1), f);
                    f
                }
            };
            let (mut w_ptr, mut x_ptr, mut y_ptr) = (w, x, y);
            let (mut rows_u, mut cols_u) = (rows as u32, cols as u32);
            let mut params: [*mut c_void; 5] = [
                std::ptr::from_mut(&mut w_ptr).cast(),
                std::ptr::from_mut(&mut x_ptr).cast(),
                std::ptr::from_mut(&mut y_ptr).cast(),
                std::ptr::from_mut(&mut rows_u).cast(),
                std::ptr::from_mut(&mut cols_u).cast(),
            ];
            if (self.api.launch)(func, rows as u32, 1, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
                return Err("gemv_bf16 launch failed".into());
            }
            return Ok(());
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported weight type {ty:?}"))?;
        if !supports(ty) {
            return Err(format!("no GemvFast kernel for {ty:?}"));
        }
        if cols % k.be != 0 {
            return Err(format!("cols {cols} not divisible by block size {}", k.be));
        }
        let rpt = if rows <= SMALL_ROWS_MAX { ROWS_PER_CTA_SMALL } else { ROWS_PER_CTA };
        let func = {
            let mut map = self.funcs.lock().map_err(|_| "gemv cache poisoned".to_string())?;
            if let Some(&f) = map.get(&(ty, rpt)) {
                f
            } else {
                let mut src = ptx_module(ty).ok_or_else(|| format!("no GemvFast PTX for {ty:?}"))?;
                if rpt == ROWS_PER_CTA_SMALL {
                    src = to_rows_per_cta_2(&src);
                }
                let f = load_entry(&self.api, &src, "gemv")?;
                map.insert((ty, rpt), f);
                f
            }
        };
        let (mut w_ptr, mut x_ptr, mut y_ptr) = (w, x, y);
        let (mut rows_u, mut cols_u) = (rows as u32, cols as u32);
        let mut params: [*mut c_void; 5] = [
            std::ptr::from_mut(&mut w_ptr).cast(),
            std::ptr::from_mut(&mut x_ptr).cast(),
            std::ptr::from_mut(&mut y_ptr).cast(),
            std::ptr::from_mut(&mut rows_u).cast(),
            std::ptr::from_mut(&mut cols_u).cast(),
        ];
        let gx = (rows as u32).div_ceil(rpt);
        if (self.api.launch)(func, gx, 1, 1, rpt * 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err(format!("gemv launch failed for {ty:?}"));
        }
        Ok(())
    }

    /// Launches `y[r] += dot(w[r, :], x[:])` for `n = 1` decode token (fused residual add).
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `(rows, cols)`, `(cols,)`, and `(rows,)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_add(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: DevPtr,
        x: DevPtr,
        y: DevPtr,
        rows: usize,
        cols: usize,
    ) -> Result<(), String> {
        if rows == 0 {
            return Ok(());
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported weight type {ty:?}"))?;
        if !supports(ty) {
            return Err(format!("no GemvFast kernel for {ty:?}"));
        }
        if cols % k.be != 0 {
            return Err(format!("cols {cols} not divisible by block size {}", k.be));
        }
        let rpt = if rows <= SMALL_ROWS_MAX { ROWS_PER_CTA_SMALL } else { ROWS_PER_CTA };
        let func = {
            let mut map = self.funcs_add.lock().map_err(|_| "gemv_add cache poisoned".to_string())?;
            if let Some(&f) = map.get(&(ty, rpt)) {
                f
            } else {
                let mut src = ptx_module_add(ty).ok_or_else(|| format!("no GemvFast add PTX for {ty:?}"))?;
                if rpt == ROWS_PER_CTA_SMALL {
                    src = to_rows_per_cta_2(&src);
                }
                let f = load_entry(&self.api, &src, "gemv_add")?;
                map.insert((ty, rpt), f);
                f
            }
        };
        let (mut w_ptr, mut x_ptr, mut y_ptr) = (w, x, y);
        let (mut rows_u, mut cols_u) = (rows as u32, cols as u32);
        let mut params: [*mut c_void; 5] = [
            std::ptr::from_mut(&mut w_ptr).cast(),
            std::ptr::from_mut(&mut x_ptr).cast(),
            std::ptr::from_mut(&mut y_ptr).cast(),
            std::ptr::from_mut(&mut rows_u).cast(),
            std::ptr::from_mut(&mut cols_u).cast(),
        ];
        let gx = (rows as u32).div_ceil(rpt);
        if (self.api.launch)(func, gx, 1, 1, rpt * 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err(format!("gemv_add launch failed for {ty:?}"));
        }
        Ok(())
    }

    /// Launches fused `y[r] += dot(w[r, :], x[:]); norm = rmsnorm(y, nw, eps)` for `n = 1` decode.
    /// `counter` (`u32[1]`) and `sum_sq` (`f32[1]`) must start zeroed before the first launch; the
    /// last arriving CTA resets both back to zero so `cuGraph` replay needs no `memset`.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `(rows, cols)`, `(cols,)`, `(rows,)`, `1 u32`, `1 f32`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_add_rmsnorm(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: DevPtr,
        x: DevPtr,
        y: DevPtr,
        rows: usize,
        cols: usize,
        norm_w: DevPtr,
        norm_out: DevPtr,
        counter: DevPtr,
        sum_sq: DevPtr,
        eps: f32,
    ) -> Result<(), String> {
        if rows == 0 {
            return Ok(());
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported weight type {ty:?}"))?;
        if !supports(ty) {
            return Err(format!("no GemvFast kernel for {ty:?}"));
        }
        if cols % k.be != 0 {
            return Err(format!("cols {cols} not divisible by block size {}", k.be));
        }
        let rpt = if rows <= SMALL_ROWS_MAX { ROWS_PER_CTA_SMALL } else { ROWS_PER_CTA };
        let func = {
            let mut map = self.funcs_add_norm.lock().map_err(|_| "gemv_add_rmsnorm cache poisoned".to_string())?;
            if let Some(&f) = map.get(&(ty, rpt)) {
                f
            } else {
                let mut src = ptx_module_add_rmsnorm(ty).ok_or_else(|| format!("no GemvFast add_rmsnorm PTX for {ty:?}"))?;
                if rpt == ROWS_PER_CTA_SMALL {
                    src = to_rows_per_cta_2(&src);
                }
                let f = load_entry(&self.api, &src, "gemv_add_rmsnorm")?;
                map.insert((ty, rpt), f);
                f
            }
        };
        let (mut w_ptr, mut x_ptr, mut y_ptr) = (w, x, y);
        let (mut rows_u, mut cols_u) = (rows as u32, cols as u32);
        let (mut nw_ptr, mut norm_ptr, mut ctr_ptr, mut ss_ptr) = (norm_w, norm_out, counter, sum_sq);
        let mut eps_f = eps;
        let mut params: [*mut c_void; 10] = [
            std::ptr::from_mut(&mut w_ptr).cast(),
            std::ptr::from_mut(&mut x_ptr).cast(),
            std::ptr::from_mut(&mut y_ptr).cast(),
            std::ptr::from_mut(&mut rows_u).cast(),
            std::ptr::from_mut(&mut cols_u).cast(),
            std::ptr::from_mut(&mut nw_ptr).cast(),
            std::ptr::from_mut(&mut norm_ptr).cast(),
            std::ptr::from_mut(&mut ctr_ptr).cast(),
            std::ptr::from_mut(&mut ss_ptr).cast(),
            std::ptr::from_mut(&mut eps_f).cast(),
        ];
        let gx = (rows as u32).div_ceil(rpt);
        if (self.api.launch)(func, gx, 1, 1, rpt * 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err(format!("gemv_add_rmsnorm launch failed for {ty:?}"));
        }
        Ok(())
    }

    /// Launches fused `out[r] = act(dot(w_gate[r], x)) * dot(w_up[r], x)` (`n = 1`, `Q4_K`).
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `(rows, cols)`, `(cols,)`, and `(rows,)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gate_up_glu(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w_gate: DevPtr,
        w_up: DevPtr,
        x: DevPtr,
        out: DevPtr,
        rows: usize,
        cols: usize,
        gelu: bool,
    ) -> Result<(), String> {
        if rows == 0 {
            return Ok(());
        }
        let func = match ty {
            GgmlType::Q4K => {
                if cols % 256 != 0 {
                    return Err(format!("cols {cols} not divisible by 256"));
                }
                let mut slot = self.gate_up_fn.lock().map_err(|_| "gemv gate_up cache poisoned".to_string())?;
                if let Some(f) = *slot {
                    f
                } else {
                    let src = ptx_gemv_q4k_gate_up_glu();
                    let f = load_entry(&self.api, &src, "gemv_gate_up_glu")?;
                    *slot = Some(f);
                    f
                }
            }
            GgmlType::Q8_0 => {
                if cols % 32 != 0 {
                    return Err(format!("cols {cols} not divisible by 32"));
                }
                let mut slot = self.gate_up_q8_fn.lock().map_err(|_| "gemv q8_0 gate_up cache poisoned".to_string())?;
                if let Some(f) = *slot {
                    f
                } else {
                    let src = ptx_gemv_q8_0_gate_up_glu();
                    let f = load_entry(&self.api, &src, "gemv_q8_0_gate_up_glu")?;
                    *slot = Some(f);
                    f
                }
            }
            _ => return Err(format!("no fused gate_up_glu kernel for {ty:?}")),
        };
        let (mut wg, mut wu, mut xp, mut op) = (w_gate, w_up, x, out);
        let (mut rows_u, mut cols_u, mut gelu_u) = (rows as u32, cols as u32, u32::from(gelu));
        let mut params: [*mut c_void; 7] = [
            std::ptr::from_mut(&mut wg).cast(),
            std::ptr::from_mut(&mut wu).cast(),
            std::ptr::from_mut(&mut xp).cast(),
            std::ptr::from_mut(&mut op).cast(),
            std::ptr::from_mut(&mut rows_u).cast(),
            std::ptr::from_mut(&mut cols_u).cast(),
            std::ptr::from_mut(&mut gelu_u).cast(),
        ];
        let gx = (rows as u32).div_ceil(ROWS_PER_CTA);
        if (self.api.launch)(func, gx, 1, 1, ROWS_PER_CTA * 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("gemv_gate_up_glu launch failed".to_string());
        }
        Ok(())
    }

    /// Launches fused `q, k, v = wq @ x, wk @ x, wv @ x` reading `x` once (`n = 1`, `Q4_K`).
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `(nq/nk/nv, cols)`, `(cols,)`, and `(nq/nk/nv,)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_qkv(
        &self,
        stream: &Stream,
        ty: GgmlType,
        wq: DevPtr,
        wk: DevPtr,
        wv: DevPtr,
        x: DevPtr,
        q: DevPtr,
        k: DevPtr,
        v: DevPtr,
        nq: usize,
        nk: usize,
        nv: usize,
        cols: usize,
    ) -> Result<(), String> {
        let cq = (nq as u32).div_ceil(ROWS_PER_CTA);
        let ck = (nk as u32).div_ceil(ROWS_PER_CTA);
        let cv = (nv as u32).div_ceil(ROWS_PER_CTA);
        let gx = cq + ck + cv;
        if gx == 0 {
            return Ok(());
        }
        let func = match ty {
            GgmlType::Q4K => {
                if cols % 256 != 0 {
                    return Err(format!("cols {cols} not divisible by 256"));
                }
                let mut slot = self.qkv_fn.lock().map_err(|_| "gemv qkv cache poisoned".to_string())?;
                if let Some(f) = *slot {
                    f
                } else {
                    let src = ptx_gemv_q4k_qkv();
                    let f = load_entry(&self.api, &src, "gemv_qkv")?;
                    *slot = Some(f);
                    f
                }
            }
            GgmlType::Q8_0 => {
                if cols % 32 != 0 {
                    return Err(format!("cols {cols} not divisible by 32"));
                }
                let mut slot = self.qkv_q8_fn.lock().map_err(|_| "gemv q8_0 qkv cache poisoned".to_string())?;
                if let Some(f) = *slot {
                    f
                } else {
                    let src = ptx_gemv_q8_0_qkv();
                    let f = load_entry(&self.api, &src, "gemv_q8_0_qkv")?;
                    *slot = Some(f);
                    f
                }
            }
            _ => return Err(format!("no fused qkv kernel for {ty:?}")),
        };
        let (mut wqp, mut wkp, mut wvp, mut xp) = (wq, wk, wv, x);
        let (mut qp, mut kp, mut vp) = (q, k, v);
        let (mut nq_u, mut nk_u, mut nv_u, mut cols_u) = (nq as u32, nk as u32, nv as u32, cols as u32);
        let mut params: [*mut c_void; 11] = [
            std::ptr::from_mut(&mut wqp).cast(),
            std::ptr::from_mut(&mut wkp).cast(),
            std::ptr::from_mut(&mut wvp).cast(),
            std::ptr::from_mut(&mut xp).cast(),
            std::ptr::from_mut(&mut qp).cast(),
            std::ptr::from_mut(&mut kp).cast(),
            std::ptr::from_mut(&mut vp).cast(),
            std::ptr::from_mut(&mut nq_u).cast(),
            std::ptr::from_mut(&mut nk_u).cast(),
            std::ptr::from_mut(&mut nv_u).cast(),
            std::ptr::from_mut(&mut cols_u).cast(),
        ];
        if (self.api.launch)(func, gx, 1, 1, ROWS_PER_CTA * 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("gemv_qkv launch failed".to_string());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::buf::DevPool;
    use super::*;
    use infer_core::quant::dequantize_row;
    use std::time::Instant;

    fn check_ptx_src(label: &str, entry: &str, src: &str) {
        assert!(src.contains(".version 7.0"), "{label}: missing .version 7.0");
        assert!(src.contains(".target sm_52"), "{label}: missing .target sm_52");
        assert!(src.contains(&format!(".visible .entry {entry}(")), "{label}: missing entry {entry}");
        assert!(!src.contains("bar.sync"), "{label}: unexpected bar.sync");
        assert!(!src.contains(".shared"), "{label}: unexpected shared memory");
        assert!(!src.contains("tanh.approx"), "{label}: unexpected tanh.approx");
        assert!(!src.contains("bf16"), "{label}: unexpected bf16");
        assert!(!src.contains("{{") && !src.contains("}}"), "{label}: stray double braces");
        let opens = src.bytes().filter(|&b| b == b'{').count();
        let closes = src.bytes().filter(|&b| b == b'}').count();
        assert_eq!(opens, closes, "{label}: unbalanced braces");
        for line in src.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("mad.").or_else(|| t.strip_prefix("add.")).or_else(|| t.strip_prefix("mul.")) {
                assert!(!rest.contains("%tid.") && !rest.contains("%ctaid.") && !rest.contains("%ntid."), "{label}: special reg in {t}");
            }
            if t.contains("shfl.sync.") {
                assert!(!t.contains("%f"), "{label}: float reg in shfl.sync: {t}");
            }
            if let Some(target) = t.strip_prefix("bra ").or_else(|| t.split_once("bra ").map(|(_, r)| r)) {
                let lbl = target.trim_end_matches(';');
                assert!(src.contains(&format!("{lbl}:")), "{label}: missing label {lbl}");
            }
        }
    }

    #[test]
    fn gemv_ptx_is_sm52_well_formed() {
        for ty in [GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0] {
            assert!(supports(ty), "{ty:?}");
            let src = ptx_module(ty).unwrap();
            check_ptx_src(&format!("{ty:?}"), "gemv", &src);
            let add_src = ptx_module_add(ty).unwrap();
            check_ptx_src(&format!("{ty:?}_add"), "gemv_add", &add_src);
        }
        assert!(!supports(GgmlType::F32));
        check_ptx_src("Q4K_gate_up_glu", "gemv_gate_up_glu", &ptx_gemv_q4k_gate_up_glu());
        check_ptx_src("Q4K_qkv", "gemv_qkv", &ptx_gemv_q4k_qkv());
        check_ptx_src("Q8_0_gate_up_glu", "gemv_q8_0_gate_up_glu", &ptx_gemv_q8_0_gate_up_glu());
        check_ptx_src("Q8_0_qkv", "gemv_q8_0_qkv", &ptx_gemv_q8_0_qkv());
    }

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }

    fn f32_bytes(s: &[f32]) -> &[u8] {
        // SAFETY: f32 slice is initialized POD bytes.
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), std::mem::size_of_val(s)) }
    }

    fn f32_bytes_mut(s: &mut [f32]) -> &mut [u8] {
        // SAFETY: f32 slice is initialized POD bytes with exclusive access.
        unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), std::mem::size_of_val(s)) }
    }

    #[test]
    fn cuda_gpu_gemv_fast_matches_cpu_and_benches() {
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
                let mut pool = DevPool::new(api.clone(), ctx, 256 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let gemv = GemvFast::new(api.clone());
                let mut seed = 73u64;

                // 1) Correctness against CPU dequantize_row dot on odd rows=37 across all 6 GemvFast types (incl. odd blocks).
                for (ty, cols, scales) in [
                    (GgmlType::Q4_0, 480usize, &[0usize][..]),
                    (GgmlType::Q5_0, 480, &[0][..]),
                    (GgmlType::Q4K, 512, &[0, 2][..]),
                    (GgmlType::Q5K, 512, &[0, 2][..]),
                    (GgmlType::Q6K, 512, &[208][..]),
                    (GgmlType::Q8_0, 480, &[0][..]),
                ] {
                    let k = ptx::kernel(ty).unwrap();
                    let rows = 37usize;
                    let rb = cols / k.be * k.bs;
                    let mut w: Vec<u8> = (0..rows * rb).map(|_| lcg(&mut seed) as u8).collect();
                    for r in 0..rows {
                        for b in 0..cols / k.be {
                            for &o in scales {
                                let h = 0x3400u16 + (lcg(&mut seed) % 0x0400) as u16;
                                let at = r * rb + b * k.bs + o;
                                w[at..at + 2].copy_from_slice(&h.to_le_bytes());
                            }
                        }
                    }
                    let x: Vec<f32> = (0..cols).map(|_| (lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect();
                    let dw = pool.alloc(w.len()).unwrap();
                    let dx = pool.alloc(x.len() * 4).unwrap();
                    let dy = pool.alloc(rows * 4).unwrap();
                    stream.htod_async(dw, &w).unwrap();
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    gemv.launch(&stream, ty, dw, dx, dy, rows, cols).unwrap();
                    let mut got = vec![0f32; rows];
                    stream.dtoh_async(f32_bytes_mut(&mut got), dy).unwrap();
                    stream.sync().unwrap();

                    let mut wf = vec![0f32; cols];
                    for r in 0..rows {
                        dequantize_row(ty, &w[r * rb..(r + 1) * rb], &mut wf);
                        let want: f64 = wf.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
                        let g = got[r] as f64;
                        let tol = 1e-4 * (1.0 + want.abs());
                        assert!((g - want).abs() < tol, "{ty:?} r={r}: gpu {g} cpu {want}");
                    }

                    // Verify launch_add accumulates onto non-zero initial y.
                    let y0: Vec<f32> = (0..rows).map(|i| (i as f32 - 18.0) * 0.25).collect();
                    stream.htod_async(dy, f32_bytes(&y0)).unwrap();
                    gemv.launch_add(&stream, ty, dw, dx, dy, rows, cols).unwrap();
                    let mut got_add = vec![0f32; rows];
                    stream.dtoh_async(f32_bytes_mut(&mut got_add), dy).unwrap();
                    stream.sync().unwrap();
                    for r in 0..rows {
                        let want = got[r] as f64 + y0[r] as f64;
                        let g = got_add[r] as f64;
                        let tol = 1e-4 * (1.0 + want.abs());
                        assert!((g - want).abs() < tol, "{ty:?} add r={r}: gpu {g} want {want}");
                    }
                    pool.reset();
                }

                // 1b) Correctness for fused Q4_K gate_up_glu (SiLU & GeLU) on odd rows=37, cols=512.
                {
                    let ty = GgmlType::Q4K;
                    let k = ptx::kernel(ty).unwrap();
                    let rows = 37usize;
                    let cols = 512usize;
                    let rb = cols / k.be * k.bs;
                    let mk_q4k = |seed: &mut u64| -> Vec<u8> {
                        let mut w: Vec<u8> = (0..rows * rb).map(|_| lcg(seed) as u8).collect();
                        for r in 0..rows {
                            for b in 0..cols / k.be {
                                for o in [0usize, 2usize] {
                                    let h = 0x3400u16 + (lcg(seed) % 0x0400) as u16;
                                    let at = r * rb + b * k.bs + o;
                                    w[at..at + 2].copy_from_slice(&h.to_le_bytes());
                                }
                            }
                        }
                        w
                    };
                    let wg = mk_q4k(&mut seed);
                    let wu = mk_q4k(&mut seed);
                    let x: Vec<f32> = (0..cols).map(|_| (lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect();
                    let dwg = pool.alloc(wg.len()).unwrap();
                    let dwu = pool.alloc(wu.len()).unwrap();
                    let dx = pool.alloc(x.len() * 4).unwrap();
                    let dout = pool.alloc(rows * 4).unwrap();
                    stream.htod_async(dwg, &wg).unwrap();
                    stream.htod_async(dwu, &wu).unwrap();
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    let mut wf = vec![0f32; cols];
                    for gelu in [false, true] {
                        gemv.launch_gate_up_glu(&stream, ty, dwg, dwu, dx, dout, rows, cols, gelu).unwrap();
                        let mut got = vec![0f32; rows];
                        stream.dtoh_async(f32_bytes_mut(&mut got), dout).unwrap();
                        stream.sync().unwrap();
                        for r in 0..rows {
                            dequantize_row(ty, &wg[r * rb..(r + 1) * rb], &mut wf);
                            let g_val: f64 = wf.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
                            dequantize_row(ty, &wu[r * rb..(r + 1) * rb], &mut wf);
                            let u_val: f64 = wf.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
                            let act = if gelu {
                                let c = (2.0_f64 / std::f64::consts::PI).sqrt();
                                0.5 * g_val * (1.0 + (c * (g_val + 0.044_715 * g_val.powi(3))).tanh())
                            } else {
                                g_val / (1.0 + (-g_val).exp())
                            };
                            let want = act * u_val;
                            let g = got[r] as f64;
                            let tol = 1e-3 * (1.0 + want.abs());
                            assert!((g - want).abs() < tol, "gate_up_glu gelu={gelu} r={r}: gpu {g} cpu {want}");
                        }
                    }
                    pool.reset();
                }

                // 1c) Correctness for fused Q4_K qkv on odd nq=37, nk=13, nv=17, cols=512.
                {
                    let ty = GgmlType::Q4K;
                    let k = ptx::kernel(ty).unwrap();
                    let (nq, nk, nv, cols) = (37usize, 13usize, 17usize, 512usize);
                    let rb = cols / k.be * k.bs;
                    let mk_q4k = |rows: usize, seed: &mut u64| -> Vec<u8> {
                        let mut w: Vec<u8> = (0..rows * rb).map(|_| lcg(seed) as u8).collect();
                        for r in 0..rows {
                            for b in 0..cols / k.be {
                                for o in [0usize, 2usize] {
                                    let h = 0x3400u16 + (lcg(seed) % 0x0400) as u16;
                                    let at = r * rb + b * k.bs + o;
                                    w[at..at + 2].copy_from_slice(&h.to_le_bytes());
                                }
                            }
                        }
                        w
                    };
                    let wq = mk_q4k(nq, &mut seed);
                    let wk = mk_q4k(nk, &mut seed);
                    let wv = mk_q4k(nv, &mut seed);
                    let x: Vec<f32> = (0..cols).map(|_| (lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect();
                    let dwq = pool.alloc(wq.len()).unwrap();
                    let dwk = pool.alloc(wk.len()).unwrap();
                    let dwv = pool.alloc(wv.len()).unwrap();
                    let dx = pool.alloc(x.len() * 4).unwrap();
                    let dq = pool.alloc(nq * 4).unwrap();
                    let dk = pool.alloc(nk * 4).unwrap();
                    let dv = pool.alloc(nv * 4).unwrap();
                    stream.htod_async(dwq, &wq).unwrap();
                    stream.htod_async(dwk, &wk).unwrap();
                    stream.htod_async(dwv, &wv).unwrap();
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    gemv.launch_qkv(&stream, ty, dwq, dwk, dwv, dx, dq, dk, dv, nq, nk, nv, cols).unwrap();
                    let mut gq = vec![0f32; nq];
                    let mut gk = vec![0f32; nk];
                    let mut gv = vec![0f32; nv];
                    stream.dtoh_async(f32_bytes_mut(&mut gq), dq).unwrap();
                    stream.dtoh_async(f32_bytes_mut(&mut gk), dk).unwrap();
                    stream.dtoh_async(f32_bytes_mut(&mut gv), dv).unwrap();
                    stream.sync().unwrap();
                    let mut wf = vec![0f32; cols];
                    for (name, w, got) in [("q", &wq, &gq), ("k", &wk, &gk), ("v", &wv, &gv)] {
                        for r in 0..got.len() {
                            dequantize_row(ty, &w[r * rb..(r + 1) * rb], &mut wf);
                            let want: f64 = wf.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
                            let g = got[r] as f64;
                            let tol = 1e-4 * (1.0 + want.abs());
                            assert!((g - want).abs() < tol, "qkv {name} r={r}: gpu {g} cpu {want}");
                        }
                    }
                    pool.reset();
                }

                // 2) Micro-bench on Llama-1B shapes vs baseline `ptx::module` (tile=1).
                for (ty, rows, cols, iters) in [
                    (GgmlType::Q4K, 512usize, 2048usize, 200usize),
                    (GgmlType::Q4K, 2048, 2048, 200),
                    (GgmlType::Q4K, 4096, 2048, 200),
                    (GgmlType::Q4K, 8192, 2048, 100),
                    (GgmlType::Q6K, 2048, 8192, 100),
                    (GgmlType::Q6K, 128_256, 2048, 40),
                ] {
                    let k = ptx::kernel(ty).unwrap();
                    let rb = cols / k.be * k.bs;
                    let w_bytes = rows * rb;
                    let dw = pool.alloc(w_bytes).unwrap();
                    let dx = pool.alloc(cols * 4).unwrap();
                    let dy = pool.alloc(rows * 4).unwrap();
                    let x = vec![0.1f32; cols];
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();

                    let base_fn = load_entry(&api, &ptx::module(&k, 1), "mm").unwrap();
                    let (mut dw_p, mut dx_p, mut dy_p) = (dw, dx, dy);
                    let (mut rows_u, mut cols_u, mut row0_u, mut n_u, mut nblk_u, mut rb_u) =
                        (rows as u32, cols as u32, 0u32, 1u32, (cols / k.be) as u32, rb as u32);
                    let mut bparams: [*mut c_void; 9] = [
                        std::ptr::from_mut(&mut dw_p).cast(),
                        std::ptr::from_mut(&mut dx_p).cast(),
                        std::ptr::from_mut(&mut dy_p).cast(),
                        std::ptr::from_mut(&mut rows_u).cast(),
                        std::ptr::from_mut(&mut cols_u).cast(),
                        std::ptr::from_mut(&mut row0_u).cast(),
                        std::ptr::from_mut(&mut n_u).cast(),
                        std::ptr::from_mut(&mut nblk_u).cast(),
                        std::ptr::from_mut(&mut rb_u).cast(),
                    ];

                    // Warmup + time baseline.
                    for _ in 0..5 {
                        let _ =
                            (api.launch)(base_fn, rows as u32, 1, 1, 32, 1, 1, 0, stream.raw(), bparams.as_mut_ptr(), std::ptr::null_mut());
                    }
                    stream.sync().unwrap();
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        assert_eq!(
                            (api.launch)(base_fn, rows as u32, 1, 1, 32, 1, 1, 0, stream.raw(), bparams.as_mut_ptr(), std::ptr::null_mut()),
                            0
                        );
                    }
                    stream.sync().unwrap();
                    let base_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    let base_gbs = (w_bytes as f64 / 1e9) / (base_ms / 1000.0);

                    // Warmup + time GemvFast.
                    for _ in 0..5 {
                        gemv.launch(&stream, ty, dw, dx, dy, rows, cols).unwrap();
                    }
                    stream.sync().unwrap();
                    let t1 = Instant::now();
                    for _ in 0..iters {
                        gemv.launch(&stream, ty, dw, dx, dy, rows, cols).unwrap();
                    }
                    stream.sync().unwrap();
                    let fast_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    let fast_gbs = (w_bytes as f64 / 1e9) / (fast_ms / 1000.0);

                    eprintln!(
                        "bench {ty:?} {rows}x{cols}: base {base_ms:.4} ms ({base_gbs:.1} GB/s) -> fast {fast_ms:.4} ms ({fast_gbs:.1} GB/s, {:.2}x)",
                        base_ms / fast_ms
                    );
                    pool.reset();
                }

                // 3) Micro-bench fused Q4_K gate_up_glu (8192x2048) and qkv (2048+512+512 x 2048).
                {
                    let ty = GgmlType::Q4K;
                    let k = ptx::kernel(ty).unwrap();
                    let cols = 2048usize;
                    let rb = cols / k.be * k.bs;
                    let iters = 100usize;

                    let rows = 8192usize;
                    let w_bytes = rows * rb;
                    let dwg = pool.alloc(w_bytes).unwrap();
                    let dwu = pool.alloc(w_bytes).unwrap();
                    let dx = pool.alloc(cols * 4).unwrap();
                    let d1 = pool.alloc(rows * 4).unwrap();
                    let d2 = pool.alloc(rows * 4).unwrap();
                    let x = vec![0.1f32; cols];
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    for _ in 0..5 {
                        gemv.launch(&stream, ty, dwg, dx, d1, rows, cols).unwrap();
                        gemv.launch(&stream, ty, dwu, dx, d2, rows, cols).unwrap();
                    }
                    stream.sync().unwrap();
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        gemv.launch(&stream, ty, dwg, dx, d1, rows, cols).unwrap();
                        gemv.launch(&stream, ty, dwu, dx, d2, rows, cols).unwrap();
                    }
                    stream.sync().unwrap();
                    let sep_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    for _ in 0..5 {
                        gemv.launch_gate_up_glu(&stream, ty, dwg, dwu, dx, d1, rows, cols, false).unwrap();
                    }
                    stream.sync().unwrap();
                    let t1 = Instant::now();
                    for _ in 0..iters {
                        gemv.launch_gate_up_glu(&stream, ty, dwg, dwu, dx, d1, rows, cols, false).unwrap();
                    }
                    stream.sync().unwrap();
                    let fused_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    let fused_gbs = ((2 * w_bytes) as f64 / 1e9) / (fused_ms / 1000.0);
                    eprintln!(
                        "bench Q4K gate_up_glu 8192x2048: 2x_gemv {sep_ms:.4} ms -> fused {fused_ms:.4} ms ({fused_gbs:.1} GB/s, {:.2}x)",
                        sep_ms / fused_ms
                    );
                    pool.reset();

                    let (nq, nk, nv) = (2048usize, 512usize, 512usize);
                    let dwq = pool.alloc(nq * rb).unwrap();
                    let dwk = pool.alloc(nk * rb).unwrap();
                    let dwv = pool.alloc(nv * rb).unwrap();
                    let dx = pool.alloc(cols * 4).unwrap();
                    let dq = pool.alloc(nq * 4).unwrap();
                    let dk = pool.alloc(nk * 4).unwrap();
                    let dv = pool.alloc(nv * 4).unwrap();
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    for _ in 0..5 {
                        gemv.launch(&stream, ty, dwq, dx, dq, nq, cols).unwrap();
                        gemv.launch(&stream, ty, dwk, dx, dk, nk, cols).unwrap();
                        gemv.launch(&stream, ty, dwv, dx, dv, nv, cols).unwrap();
                    }
                    stream.sync().unwrap();
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        gemv.launch(&stream, ty, dwq, dx, dq, nq, cols).unwrap();
                        gemv.launch(&stream, ty, dwk, dx, dk, nk, cols).unwrap();
                        gemv.launch(&stream, ty, dwv, dx, dv, nv, cols).unwrap();
                    }
                    stream.sync().unwrap();
                    let sep_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    for _ in 0..5 {
                        gemv.launch_qkv(&stream, ty, dwq, dwk, dwv, dx, dq, dk, dv, nq, nk, nv, cols).unwrap();
                    }
                    stream.sync().unwrap();
                    let t1 = Instant::now();
                    for _ in 0..iters {
                        gemv.launch_qkv(&stream, ty, dwq, dwk, dwv, dx, dq, dk, dv, nq, nk, nv, cols).unwrap();
                    }
                    stream.sync().unwrap();
                    let fused_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    let tot_w = (nq + nk + nv) * rb;
                    let fused_gbs = (tot_w as f64 / 1e9) / (fused_ms / 1000.0);
                    eprintln!(
                        "bench Q4K qkv 2048+512+512x2048: 3x_gemv {sep_ms:.4} ms -> fused {fused_ms:.4} ms ({fused_gbs:.1} GB/s, {:.2}x)",
                        sep_ms / fused_ms
                    );
                    pool.reset();
                }

                // 4) Correctness + micro-bench for fused Q8_0 gate_up_glu (SiLU/GeLU) and qkv (odd cols=480 = 15 blocks).
                {
                    let ty = GgmlType::Q8_0;
                    let k = ptx::kernel(ty).unwrap();
                    let (rows, cols) = (37usize, 480usize);
                    let rb = cols / k.be * k.bs;
                    let mk_q8 = |r_cnt: usize, seed: &mut u64| -> Vec<u8> {
                        let mut w: Vec<u8> = (0..r_cnt * rb).map(|_| lcg(seed) as u8).collect();
                        for r in 0..r_cnt {
                            for b in 0..cols / k.be {
                                let h = 0x3400u16 + (lcg(seed) % 0x0400) as u16;
                                let at = r * rb + b * k.bs;
                                w[at..at + 2].copy_from_slice(&h.to_le_bytes());
                            }
                        }
                        w
                    };
                    let wg = mk_q8(rows, &mut seed);
                    let wu = mk_q8(rows, &mut seed);
                    let x: Vec<f32> = (0..cols).map(|_| (lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect();
                    let dwg = pool.alloc(wg.len()).unwrap();
                    let dwu = pool.alloc(wu.len()).unwrap();
                    let dx = pool.alloc(x.len() * 4).unwrap();
                    let dout = pool.alloc(rows * 4).unwrap();
                    stream.htod_async(dwg, &wg).unwrap();
                    stream.htod_async(dwu, &wu).unwrap();
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    let mut wf = vec![0f32; cols];
                    for gelu in [false, true] {
                        gemv.launch_gate_up_glu(&stream, ty, dwg, dwu, dx, dout, rows, cols, gelu).unwrap();
                        let mut got = vec![0f32; rows];
                        stream.dtoh_async(f32_bytes_mut(&mut got), dout).unwrap();
                        stream.sync().unwrap();
                        for r in 0..rows {
                            dequantize_row(ty, &wg[r * rb..(r + 1) * rb], &mut wf);
                            let g_val: f64 = wf.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
                            dequantize_row(ty, &wu[r * rb..(r + 1) * rb], &mut wf);
                            let u_val: f64 = wf.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
                            let act = if gelu {
                                let c = (2.0_f64 / std::f64::consts::PI).sqrt();
                                0.5 * g_val * (1.0 + (c * (g_val + 0.044_715 * g_val.powi(3))).tanh())
                            } else {
                                g_val / (1.0 + (-g_val).exp())
                            };
                            let want = act * u_val;
                            let g = got[r] as f64;
                            let tol = 1e-4 * (1.0 + want.abs());
                            assert!((g - want).abs() < tol, "q8_0 gate_up_glu gelu={gelu} r={r}: gpu {g} cpu {want}");
                        }
                    }
                    pool.reset();

                    let (nq, nk, nv) = (37usize, 13usize, 17usize);
                    let wq = mk_q8(nq, &mut seed);
                    let wk = mk_q8(nk, &mut seed);
                    let wv = mk_q8(nv, &mut seed);
                    let dwq = pool.alloc(wq.len()).unwrap();
                    let dwk = pool.alloc(wk.len()).unwrap();
                    let dwv = pool.alloc(wv.len()).unwrap();
                    let dx = pool.alloc(x.len() * 4).unwrap();
                    let dq = pool.alloc(nq * 4).unwrap();
                    let dk = pool.alloc(nk * 4).unwrap();
                    let dv = pool.alloc(nv * 4).unwrap();
                    stream.htod_async(dwq, &wq).unwrap();
                    stream.htod_async(dwk, &wk).unwrap();
                    stream.htod_async(dwv, &wv).unwrap();
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    gemv.launch_qkv(&stream, ty, dwq, dwk, dwv, dx, dq, dk, dv, nq, nk, nv, cols).unwrap();
                    let mut gq = vec![0f32; nq];
                    let mut gk = vec![0f32; nk];
                    let mut gv = vec![0f32; nv];
                    stream.dtoh_async(f32_bytes_mut(&mut gq), dq).unwrap();
                    stream.dtoh_async(f32_bytes_mut(&mut gk), dk).unwrap();
                    stream.dtoh_async(f32_bytes_mut(&mut gv), dv).unwrap();
                    stream.sync().unwrap();
                    for (name, w, got) in [("q", &wq, &gq), ("k", &wk, &gk), ("v", &wv, &gv)] {
                        for r in 0..got.len() {
                            dequantize_row(ty, &w[r * rb..(r + 1) * rb], &mut wf);
                            let want: f64 = wf.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
                            let g = got[r] as f64;
                            let tol = 1e-4 * (1.0 + want.abs());
                            assert!((g - want).abs() < tol, "q8_0 qkv {name} r={r}: gpu {g} cpu {want}");
                        }
                    }
                    pool.reset();

                    // Paired micro-bench Q8_0 gate_up_glu (8192x2048) and qkv (2048+512+512x2048).
                    let cols = 2048usize;
                    let rb = cols / k.be * k.bs;
                    let iters = 100usize;
                    let x = vec![0.1f32; cols];
                    let rows = 8192usize;
                    let dwg = pool.alloc(rows * rb).unwrap();
                    let dwu = pool.alloc(rows * rb).unwrap();
                    let dx = pool.alloc(cols * 4).unwrap();
                    let d1 = pool.alloc(rows * 4).unwrap();
                    let d2 = pool.alloc(rows * 4).unwrap();
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    for _ in 0..5 {
                        gemv.launch(&stream, ty, dwg, dx, d1, rows, cols).unwrap();
                        gemv.launch(&stream, ty, dwu, dx, d2, rows, cols).unwrap();
                    }
                    stream.sync().unwrap();
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        gemv.launch(&stream, ty, dwg, dx, d1, rows, cols).unwrap();
                        gemv.launch(&stream, ty, dwu, dx, d2, rows, cols).unwrap();
                    }
                    stream.sync().unwrap();
                    let sep_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    for _ in 0..5 {
                        gemv.launch_gate_up_glu(&stream, ty, dwg, dwu, dx, d1, rows, cols, false).unwrap();
                    }
                    stream.sync().unwrap();
                    let t1 = Instant::now();
                    for _ in 0..iters {
                        gemv.launch_gate_up_glu(&stream, ty, dwg, dwu, dx, d1, rows, cols, false).unwrap();
                    }
                    stream.sync().unwrap();
                    let fused_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    let fused_gbs = ((2 * rows * rb) as f64 / 1e9) / (fused_ms / 1000.0);
                    eprintln!(
                        "bench Q8_0 gate_up_glu 8192x2048: 2x_gemv {sep_ms:.4} ms -> fused {fused_ms:.4} ms ({fused_gbs:.1} GB/s, {:.2}x)",
                        sep_ms / fused_ms
                    );
                    pool.reset();

                    let (nq, nk, nv) = (2048usize, 512usize, 512usize);
                    let dwq = pool.alloc(nq * rb).unwrap();
                    let dwk = pool.alloc(nk * rb).unwrap();
                    let dwv = pool.alloc(nv * rb).unwrap();
                    let dx = pool.alloc(cols * 4).unwrap();
                    let dq = pool.alloc(nq * 4).unwrap();
                    let dk = pool.alloc(nk * 4).unwrap();
                    let dv = pool.alloc(nv * 4).unwrap();
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    for _ in 0..5 {
                        gemv.launch(&stream, ty, dwq, dx, dq, nq, cols).unwrap();
                        gemv.launch(&stream, ty, dwk, dx, dk, nk, cols).unwrap();
                        gemv.launch(&stream, ty, dwv, dx, dv, nv, cols).unwrap();
                    }
                    stream.sync().unwrap();
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        gemv.launch(&stream, ty, dwq, dx, dq, nq, cols).unwrap();
                        gemv.launch(&stream, ty, dwk, dx, dk, nk, cols).unwrap();
                        gemv.launch(&stream, ty, dwv, dx, dv, nv, cols).unwrap();
                    }
                    stream.sync().unwrap();
                    let sep_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    for _ in 0..5 {
                        gemv.launch_qkv(&stream, ty, dwq, dwk, dwv, dx, dq, dk, dv, nq, nk, nv, cols).unwrap();
                    }
                    stream.sync().unwrap();
                    let t1 = Instant::now();
                    for _ in 0..iters {
                        gemv.launch_qkv(&stream, ty, dwq, dwk, dwv, dx, dq, dk, dv, nq, nk, nv, cols).unwrap();
                    }
                    stream.sync().unwrap();
                    let fused_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    let tot_w = (nq + nk + nv) * rb;
                    let fused_gbs = (tot_w as f64 / 1e9) / (fused_ms / 1000.0);
                    eprintln!(
                        "bench Q8_0 qkv 2048+512+512x2048: 3x_gemv {sep_ms:.4} ms -> fused {fused_ms:.4} ms ({fused_gbs:.1} GB/s, {:.2}x)",
                        sep_ms / fused_ms
                    );
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn gemv_add_rmsnorm_ptx_is_sm52_well_formed() {
        for ty in [GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0] {
            let src = ptx_module_add_rmsnorm(ty).unwrap();
            assert!(src.contains(".version 7.0"), "{ty:?}: missing .version 7.0");
            assert!(src.contains(".target sm_52"), "{ty:?}: missing .target sm_52");
            assert!(src.contains(".visible .entry gemv_add_rmsnorm("), "{ty:?}: missing entry");
            assert!(src.contains("bar.sync 0;"), "{ty:?}: missing bar.sync");
            assert!(src.contains("atom.global.add.u32"), "{ty:?}: missing atomic counter");
            assert!(src.contains("red.global.add.f32"), "{ty:?}: missing red.global.add.f32");
            assert!(!src.contains("{{") && !src.contains("}}"), "{ty:?}: stray double braces");
            let opens = src.bytes().filter(|&b| b == b'{').count();
            let closes = src.bytes().filter(|&b| b == b'}').count();
            assert_eq!(opens, closes, "{ty:?}: unbalanced braces");
            for line in src.lines() {
                let t = line.trim();
                if let Some(rest) = t.strip_prefix("mad.").or_else(|| t.strip_prefix("add.")).or_else(|| t.strip_prefix("mul.")) {
                    assert!(!rest.contains("%tid.") && !rest.contains("%ctaid.") && !rest.contains("%ntid."), "{ty:?}: special reg in {t}");
                }
                if t.contains("shfl.sync.") {
                    assert!(!t.contains("%f"), "{ty:?}: float reg in shfl.sync: {t}");
                }
                if let Some(target) = t.strip_prefix("bra ").or_else(|| t.split_once("bra ").map(|(_, r)| r)) {
                    let lbl = target.trim_end_matches(';');
                    assert!(src.contains(&format!("{lbl}:")), "{ty:?}: missing label {lbl}");
                }
            }
        }
    }

    #[test]
    fn cuda_gpu_gemv_add_rmsnorm_parity_replay_and_bench() {
        use super::super::capture::{CapturedDecode, GraphCaptureApi};
        use super::super::ops::Ops;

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
            if (api.ctx_create)(&mut ctx, 0, dev) != 0 {
                return;
            }
            {
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let mut pool = DevPool::new(api.clone(), ctx, 64 * 1024 * 1024).unwrap();
                let gemv = GemvFast::new(api.clone());
                let ops = Ops::new(api.clone()).unwrap();
                let eps = 1e-5f32;
                let mut seed = 0x517cc1b727220a95u64;

                let cases: &[(GgmlType, usize, usize)] = &[
                    (GgmlType::Q4K, 576, 1536),
                    (GgmlType::Q4K, 1024, 2048),
                    (GgmlType::Q4K, 2048, 2048),
                    (GgmlType::Q4K, 4096, 2048),
                    (GgmlType::Q6K, 576, 1536),
                    (GgmlType::Q6K, 2048, 8192),
                    (GgmlType::Q8_0, 1024, 1024),
                    (GgmlType::Q8_0, 2048, 2048),
                ];

                for &(ty, rows, cols) in cases {
                    let k = ptx::kernel(ty).unwrap();
                    let rb = (cols / k.be) * k.bs;
                    let scale_offs: &[usize] = match ty {
                        GgmlType::Q4K => &[0, 2],
                        GgmlType::Q6K => &[208],
                        _ => &[0],
                    };
                    let mut w_bytes: Vec<u8> = (0..rows * rb).map(|_| (lcg(&mut seed) & 0x7f) as u8).collect();
                    for r in 0..rows {
                        for blk in 0..(cols / k.be) {
                            for &o in scale_offs {
                                let h = 0x3400u16 + (lcg(&mut seed) % 0x0400) as u16;
                                let at = r * rb + blk * k.bs + o;
                                w_bytes[at..at + 2].copy_from_slice(&h.to_le_bytes());
                            }
                        }
                    }
                    let x: Vec<f32> = (0..cols).map(|_| (lcg(&mut seed) as f32 / u32::MAX as f32) * 0.5 - 0.25).collect();
                    let y_init: Vec<f32> = (0..rows).map(|_| (lcg(&mut seed) as f32 / u32::MAX as f32) * 0.5 - 0.25).collect();
                    let nw: Vec<f32> = (0..rows).map(|_| 0.5 + (lcg(&mut seed) as f32 / u32::MAX as f32)).collect();

                    let dw = pool.alloc(w_bytes.len()).unwrap();
                    let dx = pool.alloc(cols * 4).unwrap();
                    let dy_ref = pool.alloc(rows * 4).unwrap();
                    let dy_fus = pool.alloc(rows * 4).unwrap();
                    let dnw = pool.alloc(rows * 4).unwrap();
                    let dn_ref = pool.alloc(rows * 4).unwrap();
                    let dn_fus = pool.alloc(rows * 4).unwrap();
                    let dctr = pool.alloc(4).unwrap();
                    let dss = pool.alloc(4).unwrap();

                    stream.htod_async(dw, &w_bytes).unwrap();
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    stream.htod_async(dy_ref, f32_bytes(&y_init)).unwrap();
                    stream.htod_async(dy_fus, f32_bytes(&y_init)).unwrap();
                    stream.htod_async(dnw, f32_bytes(&nw)).unwrap();
                    stream.htod_async(dctr, &0u32.to_le_bytes()).unwrap();
                    stream.htod_async(dss, &0f32.to_le_bytes()).unwrap();

                    gemv.launch_add(&stream, ty, dw, dx, dy_ref, rows, cols).unwrap();
                    ops.launch_rmsnorm(&stream, dy_ref, dnw, dn_ref, rows as u32, eps, 1).unwrap();
                    gemv.launch_add_rmsnorm(&stream, ty, dw, dx, dy_fus, rows, cols, dnw, dn_fus, dctr, dss, eps).unwrap();

                    let mut y_ref_out = vec![0f32; rows];
                    let mut y_fus_out = vec![0f32; rows];
                    let mut n_ref_out = vec![0f32; rows];
                    let mut n_fus_out = vec![0f32; rows];
                    let mut ctr_out = [0u8; 4];
                    let mut ss_out = [0u8; 4];
                    stream.dtoh_async(f32_bytes_mut(&mut y_ref_out), dy_ref).unwrap();
                    stream.dtoh_async(f32_bytes_mut(&mut y_fus_out), dy_fus).unwrap();
                    stream.dtoh_async(f32_bytes_mut(&mut n_ref_out), dn_ref).unwrap();
                    stream.dtoh_async(f32_bytes_mut(&mut n_fus_out), dn_fus).unwrap();
                    stream.dtoh_async(&mut ctr_out, dctr).unwrap();
                    stream.dtoh_async(&mut ss_out, dss).unwrap();
                    stream.sync().unwrap();

                    let max_y = y_ref_out.iter().zip(&y_fus_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    let max_n = n_ref_out.iter().zip(&n_fus_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    let ctr_val = u32::from_le_bytes(ctr_out);
                    let ss_val = f32::from_le_bytes(ss_out);
                    eprintln!("add_rmsnorm {ty:?} {rows}x{cols}: max_y={max_y:.2e} max_n={max_n:.2e} ctr={ctr_val} ss={ss_val}");
                    assert_eq!(ctr_val, 0, "counter not reset for {ty:?} {rows}x{cols}");
                    assert_eq!(ss_val, 0.0, "sum_sq not reset for {ty:?} {rows}x{cols}");
                    assert!(max_y < 1e-4, "y mismatch {max_y} for {ty:?} {rows}x{cols}");
                    assert!(max_n < 1e-4, "norm mismatch {max_n} for {ty:?} {rows}x{cols}");

                    // 200 back-to-back launches without memset (verifies replay safety)
                    if ty == GgmlType::Q6K && rows == 2048 {
                        stream.htod_async(dy_ref, f32_bytes(&y_init)).unwrap();
                        stream.htod_async(dy_fus, f32_bytes(&y_init)).unwrap();
                        for _ in 0..200 {
                            gemv.launch_add(&stream, ty, dw, dx, dy_ref, rows, cols).unwrap();
                            ops.launch_rmsnorm(&stream, dy_ref, dnw, dn_ref, rows as u32, eps, 1).unwrap();
                            gemv.launch_add_rmsnorm(&stream, ty, dw, dx, dy_fus, rows, cols, dnw, dn_fus, dctr, dss, eps).unwrap();
                        }
                        stream.dtoh_async(f32_bytes_mut(&mut n_ref_out), dn_ref).unwrap();
                        stream.dtoh_async(f32_bytes_mut(&mut n_fus_out), dn_fus).unwrap();
                        stream.dtoh_async(&mut ctr_out, dctr).unwrap();
                        stream.dtoh_async(&mut ss_out, dss).unwrap();
                        stream.sync().unwrap();
                        let max_n200 = n_ref_out.iter().zip(&n_fus_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                        assert_eq!(u32::from_le_bytes(ctr_out), 0);
                        assert_eq!(f32::from_le_bytes(ss_out), 0.0);
                        assert!(max_n200 < 1e-4, "200x replay mismatch {max_n200}");
                        eprintln!("200x back-to-back Q6K 2048x8192 OK: max_n={max_n200:.2e}");

                        // cuGraph capture + 50 replays
                        if let Some(cap) = GraphCaptureApi::load() {
                            stream.htod_async(dy_ref, f32_bytes(&y_init)).unwrap();
                            stream.htod_async(dy_fus, f32_bytes(&y_init)).unwrap();
                            stream.sync().unwrap();
                            let mut captured = CapturedDecode::capture(Arc::new(cap), &stream, || {
                                gemv.launch_add_rmsnorm(&stream, ty, dw, dx, dy_fus, rows, cols, dnw, dn_fus, dctr, dss, eps)
                            })
                            .unwrap();
                            for _ in 0..50 {
                                gemv.launch_add(&stream, ty, dw, dx, dy_ref, rows, cols).unwrap();
                                ops.launch_rmsnorm(&stream, dy_ref, dnw, dn_ref, rows as u32, eps, 1).unwrap();
                                captured.replay(&stream).unwrap();
                            }
                            stream.dtoh_async(f32_bytes_mut(&mut n_ref_out), dn_ref).unwrap();
                            stream.dtoh_async(f32_bytes_mut(&mut n_fus_out), dn_fus).unwrap();
                            stream.dtoh_async(&mut ctr_out, dctr).unwrap();
                            stream.dtoh_async(&mut ss_out, dss).unwrap();
                            stream.sync().unwrap();
                            let max_ng = n_ref_out.iter().zip(&n_fus_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                            assert_eq!(u32::from_le_bytes(ctr_out), 0);
                            assert_eq!(f32::from_le_bytes(ss_out), 0.0);
                            assert!(max_ng < 1e-4, "cuGraph replay mismatch {max_ng}");
                            eprintln!("cuGraph 50x replay Q6K 2048x8192 OK: max_n={max_ng:.2e}");
                        }

                        // Micro-bench 16x down_add + rmsnorm
                        let iters = 200;
                        for _ in 0..20 {
                            gemv.launch_add(&stream, ty, dw, dx, dy_ref, rows, cols).unwrap();
                            ops.launch_rmsnorm(&stream, dy_ref, dnw, dn_ref, rows as u32, eps, 1).unwrap();
                        }
                        stream.sync().unwrap();
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            for _ in 0..16 {
                                gemv.launch_add(&stream, ty, dw, dx, dy_ref, rows, cols).unwrap();
                                ops.launch_rmsnorm(&stream, dy_ref, dnw, dn_ref, rows as u32, eps, 1).unwrap();
                            }
                        }
                        stream.sync().unwrap();
                        let sep_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                        let t1 = Instant::now();
                        for _ in 0..iters {
                            for _ in 0..16 {
                                gemv.launch_add_rmsnorm(&stream, ty, dw, dx, dy_fus, rows, cols, dnw, dn_fus, dctr, dss, eps).unwrap();
                            }
                        }
                        stream.sync().unwrap();
                        let fus_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                        eprintln!(
                            "bench 16x Q6K down_add+rmsnorm 2048x8192: sep {sep_ms:.4} ms -> fused {fus_ms:.4} ms ({:.2}x)",
                            sep_ms / fus_ms
                        );
                    }
                    if ty == GgmlType::Q4K && rows == 2048 && cols == 2048 {
                        let iters = 200;
                        for _ in 0..20 {
                            gemv.launch_add(&stream, ty, dw, dx, dy_ref, rows, cols).unwrap();
                            ops.launch_rmsnorm(&stream, dy_ref, dnw, dn_ref, rows as u32, eps, 1).unwrap();
                        }
                        stream.sync().unwrap();
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            for _ in 0..16 {
                                gemv.launch_add(&stream, ty, dw, dx, dy_ref, rows, cols).unwrap();
                                ops.launch_rmsnorm(&stream, dy_ref, dnw, dn_ref, rows as u32, eps, 1).unwrap();
                            }
                        }
                        stream.sync().unwrap();
                        let sep_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                        let t1 = Instant::now();
                        for _ in 0..iters {
                            for _ in 0..16 {
                                gemv.launch_add_rmsnorm(&stream, ty, dw, dx, dy_fus, rows, cols, dnw, dn_fus, dctr, dss, eps).unwrap();
                            }
                        }
                        stream.sync().unwrap();
                        let fus_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                        eprintln!(
                            "bench 16x Q4K wo_add+rmsnorm 2048x2048: sep {sep_ms:.4} ms -> fused {fus_ms:.4} ms ({:.2}x)",
                            sep_ms / fus_ms
                        );
                    }
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn cuda_gpu_iq_gemv_and_moe_match_cpu() {
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
        // SAFETY: driver calls on ordinal 0; pool/stream dropped before ctx destroy.
        unsafe {
            assert_eq!((api.init)(0), 0);
            let mut dev = 0;
            assert_eq!((api.device_get)(&mut dev, 0), 0);
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 64 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let gemv = GemvFast::new(api.clone());
                let mut seed = 0xABCD_1234u64;
                let mut next = || -> u32 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 33) as u32
                };
                for ty in [
                    GgmlType::Iq4Xs,
                    GgmlType::Iq2Xxs,
                    GgmlType::Iq2Xs,
                    GgmlType::Iq2S,
                    GgmlType::Iq3Xxs,
                    GgmlType::Iq3S,
                    GgmlType::Iq1M,
                    GgmlType::Bf16,
                ] {
                    let (bs, be) = if matches!(ty, GgmlType::Bf16) { (2usize, 1usize) } else { ptx::iq_geom(ty).unwrap() };
                    for cols in [256usize, 512, 2048] {
                        let rows = 13usize;
                        let rb = (cols / be) * bs;
                        let mut w: Vec<u8> = (0..rows * rb).map(|_| next() as u8).collect();
                        w[0..rb].fill(0); // all-zero edge row
                        for r in 1..rows {
                            if matches!(ty, GgmlType::Bf16) {
                                for c in 0..cols {
                                    let bf = 0x3C00u16 + (next() % 0x0400) as u16;
                                    let sgn = ((next() & 1) as u16) << 15;
                                    let at = r * rb + c * 2;
                                    w[at..at + 2].copy_from_slice(&(bf | sgn).to_le_bytes());
                                }
                            } else {
                                for b in 0..cols / be {
                                    let at = r * rb + b * bs;
                                    if matches!(ty, GgmlType::Iq1M) {
                                        for (i, nib) in [0x0000u16, 0x0000, 0x8000, 0x3000].into_iter().enumerate() {
                                            let o = at + 48 + i * 2;
                                            let cur = u16::from_le_bytes([w[o], w[o + 1]]) & 0x0FFF;
                                            w[o..o + 2].copy_from_slice(&(cur | nib).to_le_bytes());
                                        }
                                    } else {
                                        let h = 0x2800u16 + (next() % 0x0600) as u16;
                                        w[at..at + 2].copy_from_slice(&h.to_le_bytes());
                                    }
                                }
                            }
                        }
                        let x: Vec<f32> = (0..cols).map(|_| (next() % 2000) as f32 / 1000.0 - 1.0).collect();
                        let dw = pool.alloc(w.len()).unwrap();
                        let dx = pool.alloc(x.len() * 4).unwrap();
                        let dy = pool.alloc(rows * 4).unwrap();
                        let xb = std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), x.len() * 4);
                        stream.htod_async(dw, &w).unwrap();
                        stream.htod_async(dx, xb).unwrap();
                        gemv.launch(&stream, ty, dw, dx, dy, rows, cols).unwrap();
                        let mut got = vec![0f32; rows];
                        let gb = std::slice::from_raw_parts_mut(got.as_mut_ptr().cast::<u8>(), rows * 4);
                        stream.dtoh_async(gb, dy).unwrap();
                        stream.sync().unwrap();
                        let mut wf = vec![0f32; cols];
                        for r in 0..rows {
                            dequantize_row(ty, &w[r * rb..(r + 1) * rb], &mut wf);
                            let want: f64 = wf.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
                            let tol = 5e-4 * (1.0 + want.abs());
                            assert!((got[r] as f64 - want).abs() <= tol, "gemv {ty:?} cols={cols} r={r}: got={} want={want}", got[r]);
                        }
                        pool.reset();
                    }
                    // Indexed MoE GEMV test (12 experts, k=8 active, with and without scaling weights).
                    let (n_exp, k_act, rows, cols) = (12usize, 8usize, 9usize, 256usize);
                    let rb = (cols / be) * bs;
                    let exp_bytes = rows * rb;
                    let mut w: Vec<u8> = (0..n_exp * exp_bytes).map(|_| next() as u8).collect();
                    for e in 0..n_exp {
                        for r in 0..rows {
                            if matches!(ty, GgmlType::Bf16) {
                                for c in 0..cols {
                                    let bf = 0x3C00u16 + (next() % 0x0400) as u16;
                                    let at = e * exp_bytes + r * rb + c * 2;
                                    w[at..at + 2].copy_from_slice(&bf.to_le_bytes());
                                }
                            } else {
                                let at = e * exp_bytes + r * rb;
                                if matches!(ty, GgmlType::Iq1M) {
                                    for (i, nib) in [0x0000u16, 0x0000, 0x8000, 0x3000].into_iter().enumerate() {
                                        let o = at + 48 + i * 2;
                                        let cur = u16::from_le_bytes([w[o], w[o + 1]]) & 0x0FFF;
                                        w[o..o + 2].copy_from_slice(&(cur | nib).to_le_bytes());
                                    }
                                } else {
                                    let h = 0x2800u16 + (next() % 0x0600) as u16;
                                    w[at..at + 2].copy_from_slice(&h.to_le_bytes());
                                }
                            }
                        }
                    }
                    let ids: [u32; 8] = [11, 0, 5, 3, 9, 2, 7, 1];
                    let ws: [f32; 8] = [0.25, 0.5, 0.75, 1.0, 0.1, 0.3, 0.6, 0.9];
                    let x: Vec<f32> = (0..cols).map(|_| (next() % 2000) as f32 / 1000.0 - 1.0).collect();
                    let dw = pool.alloc(w.len()).unwrap();
                    let dids = pool.alloc(k_act * 4).unwrap();
                    let dws = pool.alloc(k_act * 4).unwrap();
                    let dx = pool.alloc(cols * 4).unwrap();
                    let dout = pool.alloc(k_act * rows * 4).unwrap();
                    stream.htod_async(dw, &w).unwrap();
                    stream.htod_async(dids, std::slice::from_raw_parts(ids.as_ptr().cast(), k_act * 4)).unwrap();
                    stream.htod_async(dws, std::slice::from_raw_parts(ws.as_ptr().cast(), k_act * 4)).unwrap();
                    stream.htod_async(dx, std::slice::from_raw_parts(x.as_ptr().cast(), cols * 4)).unwrap();
                    for use_w in [false, true] {
                        let wptr = if use_w { dws } else { 0 };
                        gemv.launch_moe_gemv(&stream, ty, dw, exp_bytes as u64, dids, wptr, dx, dout, rows, cols, k_act).unwrap();
                        let mut got = vec![0f32; k_act * rows];
                        let gb = std::slice::from_raw_parts_mut(got.as_mut_ptr().cast::<u8>(), k_act * rows * 4);
                        stream.dtoh_async(gb, dout).unwrap();
                        stream.sync().unwrap();
                        let mut wf = vec![0f32; cols];
                        for (slot, &eid) in ids.iter().enumerate() {
                            let scale = if use_w { ws[slot] as f64 } else { 1.0 };
                            for r in 0..rows {
                                let base = eid as usize * exp_bytes + r * rb;
                                dequantize_row(ty, &w[base..base + rb], &mut wf);
                                let want = wf.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale;
                                let tol = 5e-4 * (1.0 + want.abs());
                                assert!(
                                    (got[slot * rows + r] as f64 - want).abs() <= tol,
                                    "moe_gemv {ty:?} use_w={use_w} slot={slot} r={r}: got={} want={want}",
                                    got[slot * rows + r]
                                );
                            }
                        }
                    }
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }
}
