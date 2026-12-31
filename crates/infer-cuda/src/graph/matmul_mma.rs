//! Pure-PTX `sm_80`+ INT8 Tensor Core GEMM (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`).
//! Targets `Q4_K`, `Q6_K`, and `Q8_0` weights paired with 40-byte `Q8_1` activation blocks.
//! Zero `nvcc` dependency; modules are only loaded via `cuModuleLoadData` when `cc >= (8, 0)`.

use super::buf::{DevPtr, GraphApi, Stream};
use crate::ptx;
use infer_core::quant::GgmlType;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::{Arc, Mutex};

/// Minimum compute capability (`major * 10 + minor`) required for `m16n8k32.s8.s8`.
pub const MIN_CC: u32 = 80;

/// Returns `true` when `ty` has an `sm_80` INT8 `mma.sync` kernel.
pub fn supports(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4K | GgmlType::Q6K | GgmlType::Q8_0)
}

/// Returns `true` when `cc` (`major * 10 + minor`) supports `sm_80` `mma.sync.m16n8k32.s8.s8`.
pub fn is_available(cc: u32) -> bool {
    cc >= MIN_CC && std::env::var_os("DRAGGY_CUDA_NO_MMA").is_none()
}

/// Returns the PTX 7.0 (`sm_80`) kernel source for `ty`, or `None` if unsupported.
pub fn ptx_module(ty: GgmlType) -> Option<&'static str> {
    match ty {
        GgmlType::Q8_0 => Some(PTX_MMA_Q8_0),
        GgmlType::Q4K => Some(PTX_MMA_Q4K),
        GgmlType::Q6K => Some(PTX_MMA_Q6K),
        _ => None,
    }
}

/// Pure-PTX `sm_80` `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` kernel for `Q8_0` (34B / 32).
/// Computes `y[t * rows + r] = dot(w[r, :], q8_1[t, :])`.
/// Grid: `(ceil(rows/16), ceil(n/8), 1)`, Block: `(32, 1, 1)`.
const PTX_MMA_Q8_0: &str = r#".version 7.0
.target sm_80
.address_size 64

.visible .entry mm_mma(
    .param .u64 pw,
    .param .u64 pq8,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u32 pn
)
{
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .b32 %r<48>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [pq8];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r3, [pn];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %tid.x;
    shr.u32 %r7, %r6, 2;          // groupID = lane / 4 (0..7)
    and.b32 %r8, %r6, 3;          // tid_in_group = lane % 4 (0..3)

    shl.b32 %r9, %r4, 4;
    add.u32 %r10, %r9, %r7;       // r0 = cta_x * 16 + groupID
    add.u32 %r11, %r10, 8;        // r1 = r0 + 8
    sub.u32 %r12, %r1, 1;
    min.u32 %r13, %r10, %r12;     // r0_safe
    min.u32 %r14, %r11, %r12;     // r1_safe

    shl.b32 %r15, %r5, 3;
    shl.b32 %r16, %r8, 1;
    add.u32 %r17, %r15, %r16;     // t0 = cta_y * 8 + tid * 2
    add.u32 %r18, %r17, 1;        // t1 = t0 + 1
    add.u32 %r19, %r15, %r7;      // tb = cta_y * 8 + groupID
    sub.u32 %r20, %r3, 1;
    min.u32 %r21, %r17, %r20;     // t0_safe
    min.u32 %r22, %r18, %r20;     // t1_safe
    min.u32 %r23, %r19, %r20;     // tb_safe

    shr.u32 %r24, %r2, 5;         // nblk = cols / 32
    mul.lo.u32 %r25, %r24, 34;    // row_stride_bytes (Q8_0)
    mul.lo.u32 %r26, %r24, 40;    // q8_stride_bytes (Q8_1)

    // Base pointers for A rows and B cols.
    mul.wide.u32 %rd4, %r13, %r25;
    add.u64 %rd4, %rd1, %rd4;     // w_row0
    mul.wide.u32 %rd5, %r14, %r25;
    add.u64 %rd5, %rd1, %rd5;     // w_row1
    mul.wide.u32 %rd6, %r23, %r26;
    add.u64 %rd6, %rd2, %rd6;     // q8_tb
    mul.wide.u32 %rd7, %r21, %r26;
    add.u64 %rd7, %rd2, %rd7;     // q8_t0
    mul.wide.u32 %rd8, %r22, %r26;
    add.u64 %rd8, %rd2, %rd8;     // q8_t1

    shl.b32 %r27, %r8, 2;         // k_off = tid_in_group * 4 (0, 4, 8, 12)
    cvt.u64.u32 %rd9, %r27;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r28, 0;              // blk

K_LOOP:
    setp.ge.u32 %p1, %r28, %r24;
    @%p1 bra K_DONE;

    // Load Q8_0 f16 scales for r0 and r1.
    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd5];
    cvt.f32.f16 %f5, %h1;         // dw0
    cvt.f32.f16 %f6, %h2;         // dw1

    // Pack 4 unaligned s8 weights for a0 (r0, k_off), a2 (r0, k_off+16).
    add.u64 %rd10, %rd4, %rd9;
    ld.global.u8 %r30, [%rd10+2];
    ld.global.u8 %r31, [%rd10+3];
    ld.global.u8 %r32, [%rd10+4];
    ld.global.u8 %r33, [%rd10+5];
    bfi.b32 %r34, %r31, %r30, 8, 8;
    bfi.b32 %r34, %r32, %r34, 16, 8;
    bfi.b32 %r34, %r33, %r34, 24, 8;

    ld.global.u8 %r30, [%rd10+18];
    ld.global.u8 %r31, [%rd10+19];
    ld.global.u8 %r32, [%rd10+20];
    ld.global.u8 %r33, [%rd10+21];
    bfi.b32 %r36, %r31, %r30, 8, 8;
    bfi.b32 %r36, %r32, %r36, 16, 8;
    bfi.b32 %r36, %r33, %r36, 24, 8;

    // Pack 4 unaligned s8 weights for a1 (r1, k_off), a3 (r1, k_off+16).
    add.u64 %rd11, %rd5, %rd9;
    ld.global.u8 %r30, [%rd11+2];
    ld.global.u8 %r31, [%rd11+3];
    ld.global.u8 %r32, [%rd11+4];
    ld.global.u8 %r33, [%rd11+5];
    bfi.b32 %r35, %r31, %r30, 8, 8;
    bfi.b32 %r35, %r32, %r35, 16, 8;
    bfi.b32 %r35, %r33, %r35, 24, 8;

    ld.global.u8 %r30, [%rd11+18];
    ld.global.u8 %r31, [%rd11+19];
    ld.global.u8 %r32, [%rd11+20];
    ld.global.u8 %r33, [%rd11+21];
    bfi.b32 %r37, %r31, %r30, 8, 8;
    bfi.b32 %r37, %r32, %r37, 16, 8;
    bfi.b32 %r37, %r33, %r37, 24, 8;

    // Load B (Q8_1 col tb, 4-byte aligned at +8).
    add.u64 %rd12, %rd6, %rd9;
    ld.global.b32 %r38, [%rd12+8];
    ld.global.b32 %r39, [%rd12+24];

    // INT8 Tensor Core m16n8k32.
    mov.s32 %r40, 0;
    mov.s32 %r41, 0;
    mov.s32 %r42, 0;
    mov.s32 %r43, 0;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
        {%r40, %r41, %r42, %r43},
        {%r34, %r35, %r36, %r37},
        {%r38, %r39},
        {%r40, %r41, %r42, %r43};

    // Load Q8_1 scales for t0 and t1.
    ld.global.f32 %f7, [%rd7];    // dx0
    ld.global.f32 %f8, [%rd8];    // dx1

    cvt.rn.f32.s32 %f9, %r40;
    cvt.rn.f32.s32 %f10, %r41;
    cvt.rn.f32.s32 %f11, %r42;
    cvt.rn.f32.s32 %f12, %r43;
    mul.f32 %f13, %f5, %f7;
    fma.rn.f32 %f1, %f9, %f13, %f1;
    mul.f32 %f13, %f5, %f8;
    fma.rn.f32 %f2, %f10, %f13, %f2;
    mul.f32 %f13, %f6, %f7;
    fma.rn.f32 %f3, %f11, %f13, %f3;
    mul.f32 %f13, %f6, %f8;
    fma.rn.f32 %f4, %f12, %f13, %f4;

    add.u64 %rd4, %rd4, 34;
    add.u64 %rd5, %rd5, 34;
    add.u64 %rd6, %rd6, 40;
    add.u64 %rd7, %rd7, 40;
    add.u64 %rd8, %rd8, 40;
    add.u32 %r28, %r28, 1;
    bra K_LOOP;

K_DONE:
    setp.lt.u32 %p2, %r10, %r1;
    setp.lt.u32 %p3, %r11, %r1;
    setp.lt.u32 %p4, %r17, %r3;
    setp.lt.u32 %p5, %r18, %r3;

    mul.wide.u32 %rd13, %r17, %r1;
    cvt.u64.u32 %rd14, %r10;
    add.u64 %rd15, %rd13, %rd14;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd3, %rd15;
    and.pred %p1, %p2, %p4;
    @%p1 st.global.f32 [%rd15], %f1;
    and.pred %p1, %p3, %p4;
    @%p1 st.global.f32 [%rd15+32], %f3;

    mul.wide.u32 %rd16, %r18, %r1;
    add.u64 %rd17, %rd16, %rd14;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd3, %rd17;
    and.pred %p1, %p2, %p5;
    @%p1 st.global.f32 [%rd17], %f2;
    and.pred %p1, %p3, %p5;
    @%p1 st.global.f32 [%rd17+32], %f4;
    ret;
}
"#;

/// Pure-PTX `sm_80` `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` kernel for `Q4_K` (144B / 256).
/// Uses unsigned 4-bit `q in [0, 15]` (non-negative in `s8`) and `Q8_1` (`d_x`, `s_x = d_x * sum(q_x)`):
/// `acc += (d * scale) * d_x * dot_s32(q, q_x) - (dmin * min) * s_x`.
const PTX_MMA_Q4K: &str = r#".version 7.0
.target sm_80
.address_size 64

.visible .entry mm_mma(
    .param .u64 pw,
    .param .u64 pq8,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u32 pn
)
{
    .reg .pred %p<6>;
    .reg .b16 %h<6>;
    .reg .b32 %r<56>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [pq8];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r3, [pn];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %tid.x;
    shr.u32 %r7, %r6, 2;          // groupID (0..7)
    and.b32 %r8, %r6, 3;          // tid_in_group (0..3)

    shl.b32 %r9, %r4, 4;
    add.u32 %r10, %r9, %r7;       // r0
    add.u32 %r11, %r10, 8;        // r1
    sub.u32 %r12, %r1, 1;
    min.u32 %r13, %r10, %r12;     // r0_safe
    min.u32 %r14, %r11, %r12;     // r1_safe

    shl.b32 %r15, %r5, 3;
    shl.b32 %r16, %r8, 1;
    add.u32 %r17, %r15, %r16;     // t0
    add.u32 %r18, %r17, 1;        // t1
    add.u32 %r19, %r15, %r7;      // tb
    sub.u32 %r20, %r3, 1;
    min.u32 %r21, %r17, %r20;     // t0_safe
    min.u32 %r22, %r18, %r20;     // t1_safe
    min.u32 %r23, %r19, %r20;     // tb_safe

    shr.u32 %r24, %r2, 5;         // total 32-elem sub-blocks = cols / 32
    shr.u32 %r25, %r2, 8;         // super-blocks = cols / 256
    mul.lo.u32 %r26, %r25, 144;   // w_stride (Q4_K)
    mul.lo.u32 %r27, %r24, 40;    // q8_stride (Q8_1)

    mul.wide.u32 %rd4, %r13, %r26;
    add.u64 %rd4, %rd1, %rd4;     // w_row0
    mul.wide.u32 %rd5, %r14, %r26;
    add.u64 %rd5, %rd1, %rd5;     // w_row1
    mul.wide.u32 %rd6, %r23, %r27;
    add.u64 %rd6, %rd2, %rd6;     // q8_tb
    mul.wide.u32 %rd7, %r21, %r27;
    add.u64 %rd7, %rd2, %rd7;     // q8_t0
    mul.wide.u32 %rd8, %r22, %r27;
    add.u64 %rd8, %rd2, %rd8;     // q8_t1

    shl.b32 %r28, %r8, 2;         // k_off = tid_in_group * 4 (0, 4, 8, 12)
    cvt.u64.u32 %rd9, %r28;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r29, 0;              // super-block idx

SUPER_LOOP:
    setp.ge.u32 %p1, %r29, %r25;
    @%p1 bra K_DONE;

    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+2];
    ld.global.u16 %h3, [%rd5];
    ld.global.u16 %h4, [%rd5+2];
    cvt.f32.f16 %f5, %h1;         // d0
    cvt.f32.f16 %f6, %h2;         // dmin0
    cvt.f32.f16 %f7, %h3;         // d1
    cvt.f32.f16 %f8, %h4;         // dmin1

    mov.u32 %r30, 0;              // sub = 0..7
SUB_LOOP:
    setp.ge.u32 %p2, %r30, 8;
    @%p2 bra SUB_DONE;

    // Decode scale_min_k4(sub) for r0 (%r31=sc0, %r32=mn0) and r1 (%r33=sc1, %r34=mn1).
    setp.lt.u32 %p3, %r30, 4;
    cvt.u64.u32 %rd10, %r30;
    add.u64 %rd11, %rd4, %rd10;
    add.u64 %rd12, %rd5, %rd10;
    @%p3 bra SC_LOW;
    // sub >= 4
    ld.global.u8 %r35, [%rd11+8];
    ld.global.u8 %r36, [%rd11];
    ld.global.u8 %r37, [%rd11+4];
    and.b32 %r31, %r35, 15;
    shr.u32 %r36, %r36, 6;
    bfi.b32 %r31, %r36, %r31, 4, 2;
    shr.u32 %r32, %r35, 4;
    shr.u32 %r37, %r37, 6;
    bfi.b32 %r32, %r37, %r32, 4, 2;

    ld.global.u8 %r35, [%rd12+8];
    ld.global.u8 %r36, [%rd12];
    ld.global.u8 %r37, [%rd12+4];
    and.b32 %r33, %r35, 15;
    shr.u32 %r36, %r36, 6;
    bfi.b32 %r33, %r36, %r33, 4, 2;
    shr.u32 %r34, %r35, 4;
    shr.u32 %r37, %r37, 6;
    bfi.b32 %r34, %r37, %r34, 4, 2;
    bra SC_DONE;
SC_LOW:
    ld.global.u8 %r35, [%rd11+4];
    ld.global.u8 %r36, [%rd11+8];
    and.b32 %r31, %r35, 63;
    and.b32 %r32, %r36, 63;
    ld.global.u8 %r35, [%rd12+4];
    ld.global.u8 %r36, [%rd12+8];
    and.b32 %r33, %r35, 63;
    and.b32 %r34, %r36, 63;
SC_DONE:
    cvt.rn.f32.u32 %f9, %r31;
    mul.f32 %f9, %f5, %f9;        // dw0
    cvt.rn.f32.u32 %f10, %r32;
    mul.f32 %f10, %f6, %f10;      // mw0
    cvt.rn.f32.u32 %f11, %r33;
    mul.f32 %f11, %f7, %f11;      // dw1
    cvt.rn.f32.u32 %f12, %r34;
    mul.f32 %f12, %f8, %f12;      // mw1

    // Unpack 4 packed bytes at w + 16 + (sub >> 1) * 32 + k_off (+ 16).
    shr.u32 %r38, %r30, 1;        // c = sub / 2 (0..3)
    shl.b32 %r38, %r38, 5;        // c * 32
    add.u32 %r38, %r38, 16;
    cvt.u64.u32 %rd13, %r38;
    add.u64 %rd13, %rd13, %rd9;
    and.b32 %r39, %r30, 1;
    setp.ne.u32 %p4, %r39, 0;     // high nibble when sub is odd

    add.u64 %rd14, %rd4, %rd13;
    ld.global.b32 %r40, [%rd14];
    ld.global.b32 %r41, [%rd14+16];
    add.u64 %rd15, %rd5, %rd13;
    ld.global.b32 %r42, [%rd15];
    ld.global.b32 %r43, [%rd15+16];
    @%p4 shr.u32 %r40, %r40, 4;
    @%p4 shr.u32 %r41, %r41, 4;
    @%p4 shr.u32 %r42, %r42, 4;
    @%p4 shr.u32 %r43, %r43, 4;
    and.b32 %r40, %r40, 0x0F0F0F0F; // a0
    and.b32 %r42, %r42, 0x0F0F0F0F; // a1
    and.b32 %r41, %r41, 0x0F0F0F0F; // a2
    and.b32 %r43, %r43, 0x0F0F0F0F; // a3

    // Load B (Q8_1 col tb, 4-byte aligned at +8).
    add.u64 %rd16, %rd6, %rd9;
    ld.global.b32 %r44, [%rd16+8];
    ld.global.b32 %r45, [%rd16+24];

    mov.s32 %r46, 0;
    mov.s32 %r47, 0;
    mov.s32 %r48, 0;
    mov.s32 %r49, 0;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
        {%r46, %r47, %r48, %r49},
        {%r40, %r42, %r41, %r43},
        {%r44, %r45},
        {%r46, %r47, %r48, %r49};

    // Load Q8_1 (d, s) for t0 and t1.
    ld.global.f32 %f13, [%rd7];   // dx0
    ld.global.f32 %f14, [%rd7+4]; // sx0
    ld.global.f32 %f15, [%rd8];   // dx1
    ld.global.f32 %f16, [%rd8+4]; // sx1

    cvt.rn.f32.s32 %f17, %r46;
    mul.f32 %f18, %f9, %f13;
    fma.rn.f32 %f1, %f17, %f18, %f1;
    neg.f32 %f19, %f10;
    fma.rn.f32 %f1, %f19, %f14, %f1;

    cvt.rn.f32.s32 %f17, %r47;
    mul.f32 %f18, %f9, %f15;
    fma.rn.f32 %f2, %f17, %f18, %f2;
    fma.rn.f32 %f2, %f19, %f16, %f2;

    cvt.rn.f32.s32 %f17, %r48;
    mul.f32 %f18, %f11, %f13;
    fma.rn.f32 %f3, %f17, %f18, %f3;
    neg.f32 %f19, %f12;
    fma.rn.f32 %f3, %f19, %f14, %f3;

    cvt.rn.f32.s32 %f17, %r49;
    mul.f32 %f18, %f11, %f15;
    fma.rn.f32 %f4, %f17, %f18, %f4;
    fma.rn.f32 %f4, %f19, %f16, %f4;

    add.u64 %rd6, %rd6, 40;
    add.u64 %rd7, %rd7, 40;
    add.u64 %rd8, %rd8, 40;
    add.u32 %r30, %r30, 1;
    bra SUB_LOOP;

SUB_DONE:
    add.u64 %rd4, %rd4, 144;
    add.u64 %rd5, %rd5, 144;
    add.u32 %r29, %r29, 1;
    bra SUPER_LOOP;

K_DONE:
    setp.lt.u32 %p2, %r10, %r1;
    setp.lt.u32 %p3, %r11, %r1;
    setp.lt.u32 %p4, %r17, %r3;
    setp.lt.u32 %p5, %r18, %r3;

    mul.wide.u32 %rd17, %r17, %r1;
    cvt.u64.u32 %rd18, %r10;
    add.u64 %rd19, %rd17, %rd18;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd19, %rd3, %rd19;
    and.pred %p1, %p2, %p4;
    @%p1 st.global.f32 [%rd19], %f1;
    and.pred %p1, %p3, %p4;
    @%p1 st.global.f32 [%rd19+32], %f3;

    mul.wide.u32 %rd20, %r18, %r1;
    add.u64 %rd21, %rd20, %rd18;
    shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd3, %rd21;
    and.pred %p1, %p2, %p5;
    @%p1 st.global.f32 [%rd21], %f2;
    and.pred %p1, %p3, %p5;
    @%p1 st.global.f32 [%rd21+32], %f4;
    ret;
}
"#;

/// Pure-PTX `sm_80` `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` kernel for `Q6_K` (210B / 256).
/// Uses two `mma.sync` calls per 32-element sub-block (low 16 and high 16) so 6-bit weights
/// in `[-32, 31]` never overflow `s8` when multiplied by their signed 8-bit sub-block scale.
const PTX_MMA_Q6K: &str = r#".version 7.0
.target sm_80
.address_size 64

.visible .entry mm_mma(
    .param .u64 pw,
    .param .u64 pq8,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u32 pn
)
{
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .b32 %r<64>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [pq8];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r3, [pn];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %tid.x;
    shr.u32 %r7, %r6, 2;          // groupID (0..7)
    and.b32 %r8, %r6, 3;          // tid_in_group (0..3)

    shl.b32 %r9, %r4, 4;
    add.u32 %r10, %r9, %r7;       // r0
    add.u32 %r11, %r10, 8;        // r1
    sub.u32 %r12, %r1, 1;
    min.u32 %r13, %r10, %r12;     // r0_safe
    min.u32 %r14, %r11, %r12;     // r1_safe

    shl.b32 %r15, %r5, 3;
    shl.b32 %r16, %r8, 1;
    add.u32 %r17, %r15, %r16;     // t0
    add.u32 %r18, %r17, 1;        // t1
    add.u32 %r19, %r15, %r7;      // tb
    sub.u32 %r20, %r3, 1;
    min.u32 %r21, %r17, %r20;     // t0_safe
    min.u32 %r22, %r18, %r20;     // t1_safe
    min.u32 %r23, %r19, %r20;     // tb_safe

    shr.u32 %r24, %r2, 5;         // total 32-elem sub-blocks = cols / 32
    shr.u32 %r25, %r2, 8;         // super-blocks = cols / 256
    mul.lo.u32 %r26, %r25, 210;   // w_stride (Q6_K)
    mul.lo.u32 %r27, %r24, 40;    // q8_stride (Q8_1)

    mul.wide.u32 %rd4, %r13, %r26;
    add.u64 %rd4, %rd1, %rd4;     // w_row0
    mul.wide.u32 %rd5, %r14, %r26;
    add.u64 %rd5, %rd1, %rd5;     // w_row1
    mul.wide.u32 %rd6, %r23, %r27;
    add.u64 %rd6, %rd2, %rd6;     // q8_tb
    mul.wide.u32 %rd7, %r21, %r27;
    add.u64 %rd7, %rd2, %rd7;     // q8_t0
    mul.wide.u32 %rd8, %r22, %r27;
    add.u64 %rd8, %rd2, %rd8;     // q8_t1

    shl.b32 %r28, %r8, 2;         // k_off (0, 4, 8, 12)
    cvt.u64.u32 %rd9, %r28;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r29, 0;              // super-block idx

SUPER_LOOP:
    setp.ge.u32 %p1, %r29, %r25;
    @%p1 bra K_DONE;

    ld.global.u16 %h1, [%rd4+208];
    ld.global.u16 %h2, [%rd5+208];
    cvt.f32.f16 %f5, %h1;         // d0
    cvt.f32.f16 %f6, %h2;         // d1

    mov.u32 %r30, 0;              // sub = 0..7
SUB_LOOP:
    setp.ge.u32 %p2, %r30, 8;
    @%p2 bra SUB_DONE;

    shr.u32 %r31, %r30, 2;        // hf = sub / 4 (0..1)
    and.b32 %r32, %r30, 3;        // g  = sub % 4 (0..3)
    shl.b32 %r33, %r31, 6;        // hf * 64
    and.b32 %r34, %r32, 1;
    shl.b32 %r34, %r34, 5;        // (g & 1) * 32
    add.u32 %r33, %r33, %r34;     // ql_off
    shl.b32 %r34, %r31, 5;
    add.u32 %r34, %r34, 128;      // qh_off = 128 + hf * 32
    shl.b32 %r35, %r32, 1;        // qh_shift = g * 2
    setp.ge.u32 %p3, %r32, 2;     // ql high nibble when g >= 2
    shl.b32 %r36, %r31, 3;
    add.u32 %r36, %r36, %r35;
    add.u32 %r36, %r36, 192;      // sc_off = 192 + hf * 8 + g * 2

    // Read ql/qh 4 bytes for r0 (k=0..3 + k_off, k=16..19 + k_off) and r1.
    cvt.u64.u32 %rd10, %r33;
    add.u64 %rd10, %rd10, %rd9;
    cvt.u64.u32 %rd11, %r34;
    add.u64 %rd11, %rd11, %rd9;

    add.u64 %rd12, %rd4, %rd10;
    add.u64 %rd13, %rd4, %rd11;
    ld.global.u8 %r40, [%rd12];
    ld.global.u8 %r41, [%rd12+1];
    ld.global.u8 %r42, [%rd12+2];
    ld.global.u8 %r43, [%rd12+3];
    bfi.b32 %r44, %r41, %r40, 8, 8;
    bfi.b32 %r44, %r42, %r44, 16, 8;
    bfi.b32 %r44, %r43, %r44, 24, 8;
    @%p3 shr.u32 %r44, %r44, 4;
    and.b32 %r44, %r44, 0x0F0F0F0F;
    ld.global.u8 %r40, [%rd13];
    ld.global.u8 %r41, [%rd13+1];
    ld.global.u8 %r42, [%rd13+2];
    ld.global.u8 %r43, [%rd13+3];
    bfi.b32 %r45, %r41, %r40, 8, 8;
    bfi.b32 %r45, %r42, %r45, 16, 8;
    bfi.b32 %r45, %r43, %r45, 24, 8;
    shr.u32 %r45, %r45, %r35;
    and.b32 %r45, %r45, 0x03030303;
    shl.b32 %r45, %r45, 4;
    or.b32 %r44, %r44, %r45;
    // Subtract 32 from each byte: bfi keeps the low 8 bits of each wrapped u32 difference.
    and.b32 %r40, %r44, 0xFF;
    sub.u32 %r40, %r40, 32;
    shr.u32 %r41, %r44, 8;
    and.b32 %r41, %r41, 0xFF;
    sub.u32 %r41, %r41, 32;
    shr.u32 %r42, %r44, 16;
    and.b32 %r42, %r42, 0xFF;
    sub.u32 %r42, %r42, 32;
    shr.u32 %r43, %r44, 24;
    sub.u32 %r43, %r43, 32;
    bfi.b32 %r46, %r41, %r40, 8, 8;
    bfi.b32 %r46, %r42, %r46, 16, 8;
    bfi.b32 %r46, %r43, %r46, 24, 8; // a0 (r0, lo16)

    ld.global.u8 %r40, [%rd12+16];
    ld.global.u8 %r41, [%rd12+17];
    ld.global.u8 %r42, [%rd12+18];
    ld.global.u8 %r43, [%rd12+19];
    bfi.b32 %r44, %r41, %r40, 8, 8;
    bfi.b32 %r44, %r42, %r44, 16, 8;
    bfi.b32 %r44, %r43, %r44, 24, 8;
    @%p3 shr.u32 %r44, %r44, 4;
    and.b32 %r44, %r44, 0x0F0F0F0F;
    ld.global.u8 %r40, [%rd13+16];
    ld.global.u8 %r41, [%rd13+17];
    ld.global.u8 %r42, [%rd13+18];
    ld.global.u8 %r43, [%rd13+19];
    bfi.b32 %r45, %r41, %r40, 8, 8;
    bfi.b32 %r45, %r42, %r45, 16, 8;
    bfi.b32 %r45, %r43, %r45, 24, 8;
    shr.u32 %r45, %r45, %r35;
    and.b32 %r45, %r45, 0x03030303;
    shl.b32 %r45, %r45, 4;
    or.b32 %r44, %r44, %r45;
    and.b32 %r40, %r44, 0xFF;
    sub.u32 %r40, %r40, 32;
    shr.u32 %r41, %r44, 8;
    and.b32 %r41, %r41, 0xFF;
    sub.u32 %r41, %r41, 32;
    shr.u32 %r42, %r44, 16;
    and.b32 %r42, %r42, 0xFF;
    sub.u32 %r42, %r42, 32;
    shr.u32 %r43, %r44, 24;
    sub.u32 %r43, %r43, 32;
    bfi.b32 %r47, %r41, %r40, 8, 8;
    bfi.b32 %r47, %r42, %r47, 16, 8;
    bfi.b32 %r47, %r43, %r47, 24, 8; // a2 (r0, hi16)

    // r1 lo16 and hi16.
    add.u64 %rd12, %rd5, %rd10;
    add.u64 %rd13, %rd5, %rd11;
    ld.global.u8 %r40, [%rd12];
    ld.global.u8 %r41, [%rd12+1];
    ld.global.u8 %r42, [%rd12+2];
    ld.global.u8 %r43, [%rd12+3];
    bfi.b32 %r44, %r41, %r40, 8, 8;
    bfi.b32 %r44, %r42, %r44, 16, 8;
    bfi.b32 %r44, %r43, %r44, 24, 8;
    @%p3 shr.u32 %r44, %r44, 4;
    and.b32 %r44, %r44, 0x0F0F0F0F;
    ld.global.u8 %r40, [%rd13];
    ld.global.u8 %r41, [%rd13+1];
    ld.global.u8 %r42, [%rd13+2];
    ld.global.u8 %r43, [%rd13+3];
    bfi.b32 %r45, %r41, %r40, 8, 8;
    bfi.b32 %r45, %r42, %r45, 16, 8;
    bfi.b32 %r45, %r43, %r45, 24, 8;
    shr.u32 %r45, %r45, %r35;
    and.b32 %r45, %r45, 0x03030303;
    shl.b32 %r45, %r45, 4;
    or.b32 %r44, %r44, %r45;
    and.b32 %r40, %r44, 0xFF;
    sub.u32 %r40, %r40, 32;
    shr.u32 %r41, %r44, 8;
    and.b32 %r41, %r41, 0xFF;
    sub.u32 %r41, %r41, 32;
    shr.u32 %r42, %r44, 16;
    and.b32 %r42, %r42, 0xFF;
    sub.u32 %r42, %r42, 32;
    shr.u32 %r43, %r44, 24;
    sub.u32 %r43, %r43, 32;
    bfi.b32 %r48, %r41, %r40, 8, 8;
    bfi.b32 %r48, %r42, %r48, 16, 8;
    bfi.b32 %r48, %r43, %r48, 24, 8; // a1 (r1, lo16)

    ld.global.u8 %r40, [%rd12+16];
    ld.global.u8 %r41, [%rd12+17];
    ld.global.u8 %r42, [%rd12+18];
    ld.global.u8 %r43, [%rd12+19];
    bfi.b32 %r44, %r41, %r40, 8, 8;
    bfi.b32 %r44, %r42, %r44, 16, 8;
    bfi.b32 %r44, %r43, %r44, 24, 8;
    @%p3 shr.u32 %r44, %r44, 4;
    and.b32 %r44, %r44, 0x0F0F0F0F;
    ld.global.u8 %r40, [%rd13+16];
    ld.global.u8 %r41, [%rd13+17];
    ld.global.u8 %r42, [%rd13+18];
    ld.global.u8 %r43, [%rd13+19];
    bfi.b32 %r45, %r41, %r40, 8, 8;
    bfi.b32 %r45, %r42, %r45, 16, 8;
    bfi.b32 %r45, %r43, %r45, 24, 8;
    shr.u32 %r45, %r45, %r35;
    and.b32 %r45, %r45, 0x03030303;
    shl.b32 %r45, %r45, 4;
    or.b32 %r44, %r44, %r45;
    and.b32 %r40, %r44, 0xFF;
    sub.u32 %r40, %r40, 32;
    shr.u32 %r41, %r44, 8;
    and.b32 %r41, %r41, 0xFF;
    sub.u32 %r41, %r41, 32;
    shr.u32 %r42, %r44, 16;
    and.b32 %r42, %r42, 0xFF;
    sub.u32 %r42, %r42, 32;
    shr.u32 %r43, %r44, 24;
    sub.u32 %r43, %r43, 32;
    bfi.b32 %r49, %r41, %r40, 8, 8;
    bfi.b32 %r49, %r42, %r49, 16, 8;
    bfi.b32 %r49, %r43, %r49, 24, 8; // a3 (r1, hi16)

    // Load B (Q8_1 col tb, 4-byte aligned at +8).
    add.u64 %rd14, %rd6, %rd9;
    ld.global.b32 %r50, [%rd14+8];
    ld.global.b32 %r51, [%rd14+24];

    // Load signed i8 scales (lo16, hi16) for r0 and r1.
    cvt.u64.u32 %rd15, %r36;
    add.u64 %rd16, %rd4, %rd15;
    add.u64 %rd17, %rd5, %rd15;
    ld.global.s8 %r52, [%rd16];   // sc0_lo
    ld.global.s8 %r53, [%rd16+1]; // sc0_hi
    ld.global.s8 %r54, [%rd17];   // sc1_lo
    ld.global.s8 %r55, [%rd17+1]; // sc1_hi
    cvt.rn.f32.s32 %f7, %r52;
    mul.f32 %f7, %f5, %f7;        // dw0_lo
    cvt.rn.f32.s32 %f8, %r53;
    mul.f32 %f8, %f5, %f8;        // dw0_hi
    cvt.rn.f32.s32 %f9, %r54;
    mul.f32 %f9, %f6, %f9;        // dw1_lo
    cvt.rn.f32.s32 %f10, %r55;
    mul.f32 %f10, %f6, %f10;      // dw1_hi

    ld.global.f32 %f11, [%rd7];   // dx0
    ld.global.f32 %f12, [%rd8];   // dx1

    // MMA for low 16 elements (a0, a1; a2=0, a3=0).
    mov.s32 %r56, 0;
    mov.s32 %r57, 0;
    mov.s32 %r58, 0;
    mov.s32 %r59, 0;
    mov.b32 %r60, 0;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
        {%r56, %r57, %r58, %r59},
        {%r46, %r48, %r60, %r60},
        {%r50, %r51},
        {%r56, %r57, %r58, %r59};

    cvt.rn.f32.s32 %f13, %r56;
    mul.f32 %f14, %f7, %f11;
    fma.rn.f32 %f1, %f13, %f14, %f1;
    cvt.rn.f32.s32 %f13, %r57;
    mul.f32 %f14, %f7, %f12;
    fma.rn.f32 %f2, %f13, %f14, %f2;
    cvt.rn.f32.s32 %f13, %r58;
    mul.f32 %f14, %f9, %f11;
    fma.rn.f32 %f3, %f13, %f14, %f3;
    cvt.rn.f32.s32 %f13, %r59;
    mul.f32 %f14, %f9, %f12;
    fma.rn.f32 %f4, %f13, %f14, %f4;

    // MMA for high 16 elements (a0=0, a1=0; a2, a3).
    mov.s32 %r56, 0;
    mov.s32 %r57, 0;
    mov.s32 %r58, 0;
    mov.s32 %r59, 0;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
        {%r56, %r57, %r58, %r59},
        {%r60, %r60, %r47, %r49},
        {%r50, %r51},
        {%r56, %r57, %r58, %r59};

    cvt.rn.f32.s32 %f13, %r56;
    mul.f32 %f14, %f8, %f11;
    fma.rn.f32 %f1, %f13, %f14, %f1;
    cvt.rn.f32.s32 %f13, %r57;
    mul.f32 %f14, %f8, %f12;
    fma.rn.f32 %f2, %f13, %f14, %f2;
    cvt.rn.f32.s32 %f13, %r58;
    mul.f32 %f14, %f10, %f11;
    fma.rn.f32 %f3, %f13, %f14, %f3;
    cvt.rn.f32.s32 %f13, %r59;
    mul.f32 %f14, %f10, %f12;
    fma.rn.f32 %f4, %f13, %f14, %f4;

    add.u64 %rd6, %rd6, 40;
    add.u64 %rd7, %rd7, 40;
    add.u64 %rd8, %rd8, 40;
    add.u32 %r30, %r30, 1;
    bra SUB_LOOP;

SUB_DONE:
    add.u64 %rd4, %rd4, 210;
    add.u64 %rd5, %rd5, 210;
    add.u32 %r29, %r29, 1;
    bra SUPER_LOOP;

K_DONE:
    setp.lt.u32 %p2, %r10, %r1;
    setp.lt.u32 %p3, %r11, %r1;
    setp.lt.u32 %p4, %r17, %r3;
    setp.lt.u32 %p5, %r18, %r3;

    mul.wide.u32 %rd18, %r17, %r1;
    cvt.u64.u32 %rd19, %r10;
    add.u64 %rd20, %rd18, %rd19;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd20, %rd3, %rd20;
    and.pred %p1, %p2, %p4;
    @%p1 st.global.f32 [%rd20], %f1;
    and.pred %p1, %p3, %p4;
    @%p1 st.global.f32 [%rd20+32], %f3;

    mul.wide.u32 %rd21, %r18, %r1;
    add.u64 %rd22, %rd21, %rd19;
    shl.b64 %rd22, %rd22, 2;
    add.u64 %rd22, %rd3, %rd22;
    and.pred %p1, %p2, %p5;
    @%p1 st.global.f32 [%rd22], %f2;
    and.pred %p1, %p3, %p5;
    @%p1 st.global.f32 [%rd22+32], %f4;
    ret;
}
"#;

/// Lazily compiles and launches `sm_80`+ INT8 Tensor Core GEMM kernels.
pub struct MmaMatmul {
    api: Arc<GraphApi>,
    cc: u32,
    cache: Mutex<MmaCache>,
}

#[derive(Default)]
struct MmaCache {
    quant_fn: Option<*mut c_void>,
    funcs: HashMap<GgmlType, *mut c_void>,
}

// SAFETY: driver function handles are immutable once loaded on the context.
unsafe impl Send for MmaCache {}
// SAFETY: mutable access to `cache` is serialized by `Mutex`.
unsafe impl Send for MmaMatmul {}
unsafe impl Sync for MmaMatmul {}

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

impl MmaMatmul {
    pub fn new(api: Arc<GraphApi>, cc: u32) -> MmaMatmul {
        MmaMatmul { api, cc, cache: Mutex::new(MmaCache::default()) }
    }

    pub fn is_available(&self) -> bool {
        is_available(self.cc)
    }

    /// Launches `y[t * rows + r] = dot(w[r, :], x[t, :])` using `mma.sync.m16n8k32.s8.s8`.
    /// Quantizes `x` into `q8_scratch` (`n * (cols / 32) * ptx::Q8_1_BYTES` bytes) first.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `(rows, cols)`, `(n, cols)`, `(n, rows)`,
    /// and `q8_scratch`. `self.is_available()` must be true (guarded here as well).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm(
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
        if !self.is_available() {
            return Err(format!("sm_80 MMA requires compute capability >= 8.0 (got {})", self.cc));
        }
        if rows == 0 || n == 0 {
            return Ok(());
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported weight type {ty:?}"))?;
        if !supports(ty) {
            return Err(format!("no sm_80 MMA kernel for {ty:?}"));
        }
        if cols % k.be != 0 || cols % 32 != 0 {
            return Err(format!("cols {cols} not divisible by block size {}", k.be));
        }
        let quant_fn = {
            let mut st = self.cache.lock().map_err(|_| "mma cache poisoned".to_string())?;
            if let Some(f) = st.quant_fn {
                f
            } else {
                let f = load_entry(&self.api, ptx::quant_q8_1_module(), "quant_q8_1")?;
                st.quant_fn = Some(f);
                f
            }
        };

        let mut x_ptr = x;
        let mut q8_ptr = q8_scratch;
        let mut nblk = (n * (cols / 32)) as u32;
        let mut qparams: [*mut c_void; 3] =
            [std::ptr::from_mut(&mut x_ptr).cast(), std::ptr::from_mut(&mut q8_ptr).cast(), std::ptr::from_mut(&mut nblk).cast()];
        if (self.api.launch)(quant_fn, nblk.max(1), 1, 1, 32, 1, 1, 0, stream.raw(), qparams.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("quant_q8_1 launch failed".into());
        }
        self.gemm_q8(stream, ty, w, q8_scratch, y, rows, cols, n)
    }

    /// Launches `mm_mma` against a pre-quantized `Q8_1` activation buffer (`q8_src`).
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `(rows, cols)`, `n * (cols / 32) * ptx::Q8_1_BYTES`,
    /// and `(n, rows)`. `self.is_available()` must be true (guarded here as well).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_q8(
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
        if !self.is_available() {
            return Err(format!("sm_80 MMA requires compute capability >= 8.0 (got {})", self.cc));
        }
        if rows == 0 || n == 0 {
            return Ok(());
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported weight type {ty:?}"))?;
        if !supports(ty) {
            return Err(format!("no sm_80 MMA kernel for {ty:?}"));
        }
        if cols % k.be != 0 || cols % 32 != 0 {
            return Err(format!("cols {cols} not divisible by block size {}", k.be));
        }
        let mma_fn = {
            let mut st = self.cache.lock().map_err(|_| "mma cache poisoned".to_string())?;
            if let Some(f) = st.funcs.get(&ty) {
                *f
            } else {
                let src = ptx_module(ty).ok_or_else(|| format!("no sm_80 MMA PTX for {ty:?}"))?;
                let f = load_entry(&self.api, src, "mm_mma")?;
                st.funcs.insert(ty, f);
                f
            }
        };

        let (mut w_ptr, mut q8_ptr, mut y_ptr) = (w, q8_src, y);
        let (mut rows_u, mut cols_u, mut n_u) = (rows as u32, cols as u32, n as u32);
        let mut params: [*mut c_void; 6] = [
            std::ptr::from_mut(&mut w_ptr).cast(),
            std::ptr::from_mut(&mut q8_ptr).cast(),
            std::ptr::from_mut(&mut y_ptr).cast(),
            std::ptr::from_mut(&mut rows_u).cast(),
            std::ptr::from_mut(&mut cols_u).cast(),
            std::ptr::from_mut(&mut n_u).cast(),
        ];
        let gx = (rows.div_ceil(16)) as u32;
        let gy = (n.div_ceil(8)) as u32;
        if (self.api.launch)(mma_fn, gx, gy, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err(format!("mm_mma launch failed for {ty:?}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::buf::DevPool;
    use super::*;
    use infer_core::quant::dequantize_row;

    fn check_mma_ptx(ty: GgmlType) {
        let src = ptx_module(ty).unwrap();
        assert!(src.contains(".version 7.0"), "{ty:?}: missing .version 7.0");
        assert!(src.contains(".target sm_80"), "{ty:?}: missing .target sm_80");
        assert!(src.contains(".visible .entry mm_mma("), "{ty:?}: missing entry");
        assert!(src.contains("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"), "{ty:?}: missing mma.sync");
        assert!(!src.contains("sub.s8 "), "{ty:?}: invalid sub.s8 instruction");
        assert!(!src.contains("tanh.approx"), "{ty:?}: unexpected tanh.approx");
        assert!(!src.contains("bf16"), "{ty:?}: unexpected bf16");
        let opens = src.bytes().filter(|&b| b == b'{').count();
        let closes = src.bytes().filter(|&b| b == b'}').count();
        assert_eq!(opens, closes, "{ty:?}: unbalanced braces");
        for line in src.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("mad.").or_else(|| t.strip_prefix("add.")).or_else(|| t.strip_prefix("mul.")) {
                assert!(!rest.contains("%tid.") && !rest.contains("%ctaid.") && !rest.contains("%ntid."), "{ty:?}: special reg in {t}");
            }
            if let Some(target) = t.strip_prefix("bra ").or_else(|| t.split_once("bra ").map(|(_, r)| r)) {
                let lbl = target.trim_end_matches(';');
                assert!(src.contains(&format!("{lbl}:")), "{ty:?}: missing label {lbl}");
            }
        }
    }

    #[test]
    fn mma_ptx_and_gates_are_well_formed() {
        assert!(!is_available(52));
        assert!(!is_available(61));
        assert!(!is_available(75));
        assert!(is_available(80) || std::env::var_os("DRAGGY_CUDA_NO_MMA").is_some());
        assert!(supports(GgmlType::Q4K));
        assert!(supports(GgmlType::Q6K));
        assert!(supports(GgmlType::Q8_0));
        assert!(!supports(GgmlType::F32));
        for ty in [GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q6K] {
            check_mma_ptx(ty);
        }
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
    fn cuda_gpu_mma_matches_cpu_reference() {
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
            let (mut major, mut minor) = (0, 0);
            if (api.device_get_attribute)(&mut major, 75, dev) != 0 || (api.device_get_attribute)(&mut minor, 76, dev) != 0 {
                return;
            }
            let cc = (major as u32) * 10 + (minor as u32);
            if !is_available(cc) {
                eprintln!("compute capability {cc} < 80, skipping MMA test");
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 64 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let mma = MmaMatmul::new(api.clone(), cc);
                let mut seed = 41u64;
                for (ty, scales) in [(GgmlType::Q8_0, &[0usize][..]), (GgmlType::Q4K, &[0, 2][..]), (GgmlType::Q6K, &[208][..])] {
                    let k = ptx::kernel(ty).unwrap();
                    let (rows, cols) = (37usize, 512usize);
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
                    let dw = pool.alloc(w.len()).unwrap();
                    stream.htod_async(dw, &w).unwrap();
                    let mut wf = vec![0f32; cols];
                    for n in [16usize, 17, 32, 128, 512] {
                        let x: Vec<f32> = (0..n * cols).map(|_| (lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect();
                        let dx = pool.alloc(x.len() * 4).unwrap();
                        let dy = pool.alloc(n * rows * 4).unwrap();
                        let dq = pool.alloc(n * (cols / 32) * ptx::Q8_1_BYTES).unwrap();
                        stream.htod_async(dx, f32_bytes(&x)).unwrap();
                        mma.gemm(&stream, ty, dw, dx, dy, dq, rows, cols, n).unwrap();
                        let mut got = vec![0f32; n * rows];
                        stream.dtoh_async(f32_bytes_mut(&mut got), dy).unwrap();
                        stream.sync().unwrap();
                        // Quantize x with the exact same Q8_1 formula as `ptx::quant_q8_1_module`
                        // so we assert tight 1e-3 accuracy against the quantized reference and
                        // also verify the mathematical rounding bound against unquantized f32.
                        let mut xq = vec![0i8; n * cols];
                        let mut xd = vec![0f32; n * (cols / 32)];
                        for t in 0..n {
                            for b in 0..cols / 32 {
                                let blk = &x[t * cols + b * 32..t * cols + (b + 1) * 32];
                                let amax = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
                                let d = amax / 127.0;
                                let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                                xd[t * (cols / 32) + b] = d;
                                for j in 0..32 {
                                    xq[t * cols + b * 32 + j] = (blk[j] * id).round_ties_even().clamp(-127.0, 127.0) as i8;
                                }
                            }
                        }
                        for t in [0usize, n / 2, n - 1] {
                            for r in [0usize, 15, 16, rows - 1] {
                                dequantize_row(ty, &w[r * rb..(r + 1) * rb], &mut wf);
                                let want_q8: f64 = (0..cols / 32)
                                    .map(|b| {
                                        let d = xd[t * (cols / 32) + b] as f64;
                                        (0..32).map(|j| wf[b * 32 + j] as f64 * (xq[t * cols + b * 32 + j] as f64 * d)).sum::<f64>()
                                    })
                                    .sum();
                                let want_f32: f64 = wf.iter().zip(&x[t * cols..]).map(|(a, b)| *a as f64 * *b as f64).sum();
                                let max_q8_err: f64 = (0..cols / 32)
                                    .map(|b| {
                                        let half_d = 0.5 * xd[t * (cols / 32) + b] as f64;
                                        (0..32).map(|j| wf[b * 32 + j].abs() as f64 * half_d).sum::<f64>()
                                    })
                                    .sum();
                                let g = got[t * rows + r] as f64;
                                let tol_q8 = 1e-3 * (1.0 + want_q8.abs());
                                assert!(
                                    (g - want_q8).abs() < tol_q8,
                                    "{ty:?} n={n} t={t} r={r}: gpu {g} q8_ref {want_q8} (f32 {want_f32})"
                                );
                                assert!(
                                    (g - want_f32).abs() <= max_q8_err + 1e-3 * (1.0 + want_f32.abs()),
                                    "{ty:?} n={n} t={t} r={r}: gpu {g} f32_ref {want_f32} max_err {max_q8_err}"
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
