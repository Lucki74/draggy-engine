//! Two-pass L2-resident FP16 slab GEMM for `sm_80`+ GPUs.
//!
//! Pass 1 dequantizes a `<= 16 MiB` row slab (`M_slab x cols` `f16`) out of `Q4_K` or `Q6_K`
//! into a reusable device slab that stays hot in RTX 4070's `32 MiB` L2 cache.
//! Pass 2 runs a pure `f16 x f16` `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` GEMM
//! with 2-stage `cp.async.ca.shared.global` pipelining (`128x128x32`, `40,960 B` smem) and
//! zero dequant ALU inside the K-loop, folding `f16x2 -> f32` once per `K=256` super-block.

use super::super::buf::{DevPtr, GraphApi, Stream};
use crate::ptx;
use infer_core::quant::GgmlType;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Minimum compute capability (`major * 10 + minor`) for `sm_80` `cp.async` + `mma.sync.m16n8k16`.
pub const MIN_CC: u32 = 80;
/// Reusable `f16` weight slab size (`16 MiB`, fits `2x` inside RTX 4070's `32 MiB` L2 cache).
pub const SLAB_BYTES: usize = 16 * 1024 * 1024;
/// Dynamic shared memory for 2-stage XOR-swizzled `128x128x32` `cp.async`: `2 * (128 + 128) * 32 * 2 = 32,768 B`.
pub const SMEM_BYTES: u32 = 2 * 256 * 64;
/// Dynamic shared memory for 2-stage XOR-swizzled `128x64x32` `cp.async`: `2 * (128 + 64) * 32 * 2 = 24,576 B`.
pub const SMEM_BYTES_64: u32 = 2 * 192 * 64;
const STAGE_B: usize = 256 * 64; // 16,384 B
const STAGE_B_64: usize = 192 * 64; // 12,288 B

const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;
const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: i32 = 9;

fn dequant_launch_dims(ty: GgmlType, slab_r: usize, cols: usize) -> (u32, u32) {
    match ty {
        GgmlType::Bf16 => {
            let chunks = (slab_r * (cols / 8)) as u32;
            (chunks, chunks.div_ceil(128).max(1))
        }
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 => {
            let blks = (slab_r * (cols / 32)) as u32;
            (blks, blks.div_ceil(32).max(1))
        }
        _ => {
            let sbs = (slab_r * (cols / 256)) as u32;
            (sbs, sbs.div_ceil(4).max(1))
        }
    }
}

/// Returns `true` when `ty` has a Pass 1 dequant-to-`f16` kernel or zero-copy `F16` path.
pub fn supports(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q4K
            | GgmlType::Q6K
            | GgmlType::Q8_0
            | GgmlType::F16
            | GgmlType::Bf16
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q5K
            | GgmlType::Iq4Xs
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq2S
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
            | GgmlType::Iq1M
    )
}

/// Returns whether `ty` requires `cols % 256 == 0` (256-elem super-blocks) vs `cols % 32 == 0`.
pub fn needs_cols_256(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq4Xs
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq2S
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
            | GgmlType::Iq1M
    )
}

/// Pass 1 PTX: dequantize an `IQ*` 256-elem super-block type `[rows, cols]` -> `f16` `[rows, cols]`.
/// `1` warp (`32` lanes) = `1` super-block; `128` thr/CTA = `4` super-blocks/CTA; `16 B` `st.global.v4.b32`.
pub fn ptx_dequant_iq_f16(ty: GgmlType) -> Option<(String, &'static str)> {
    let (bs, _) = ptx::iq_geom(ty)?;
    let body = ptx::emit_iq_lane8_dequant(ty)?;
    let entry = match ty {
        GgmlType::Iq4Xs => "dequant_iq4_xs_f16",
        GgmlType::Iq2Xxs => "dequant_iq2_xxs_f16",
        GgmlType::Iq2Xs => "dequant_iq2_xs_f16",
        GgmlType::Iq2S => "dequant_iq2_s_f16",
        GgmlType::Iq3Xxs => "dequant_iq3_xxs_f16",
        GgmlType::Iq3S => "dequant_iq3_s_f16",
        GgmlType::Iq1M => "dequant_iq1_m_f16",
        _ => return None,
    };
    let mut s = String::with_capacity(body.len() + 1024);
    let _ = writeln!(
        s,
        r#".version 7.0
.target sm_80
.address_size 64

.visible .entry {entry}(
    .param .u64 pw,
    .param .u64 pdst,
    .param .u32 ptotal_sb,
    .param .u64 plut
)
{{
    .reg .pred %p<4>;
    .reg .b16 %h<4>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<16>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;           // warp_in_cta (0..3)
    and.b32 %r4, %r2, 31;          // lane (0..31)
    shl.b32 %r5, %r1, 2;
    add.u32 %r5, %r5, %r3;         // sb_idx
    ld.param.u32 %r6, [ptotal_sb];
    setp.ge.u32 %p1, %r5, %r6;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [pdst];
    ld.param.u64 %rd15, [plut];
    mul.wide.u32 %rd3, %r5, {bs};
    add.u64 %rd4, %rd1, %rd3;      // sb base ptr

    shr.u32 %r7, %r4, 2;           // ib = lane >> 2 (0..7)
    and.b32 %r8, %r4, 3;           // l = lane & 3 (0..3)
{body}
    cvt.rn.f16x2.f32 %r20, %f1, %f0;
    cvt.rn.f16x2.f32 %r21, %f3, %f2;
    cvt.rn.f16x2.f32 %r22, %f5, %f4;
    cvt.rn.f16x2.f32 %r23, %f7, %f6;
    mul.wide.u32 %rd6, %r5, 512;   // sb * 256 * 2B
    shl.b32 %r17, %r4, 4;          // lane * 8 * 2B
    cvt.u64.u32 %rd7, %r17;
    add.u64 %rd8, %rd2, %rd6;
    add.u64 %rd8, %rd8, %rd7;
    st.global.v4.b32 [%rd8], {{%r20, %r21, %r22, %r23}};
DONE:
    ret;
}}"#
    );
    Some((s, entry))
}

/// Returns `true` when pure `f16`-accumulator slab GEMM is enabled (`DRAGGY_CUDA_NO_HALF_SUMS=1` selects `K=256` `f32` fold).
pub fn use_pure_f16() -> bool {
    std::env::var_os("DRAGGY_CUDA_NO_HALF_SUMS").is_none()
}

/// Returns `true` when `sm_80` 2-pass FP16 slab GEMM is enabled.
pub fn is_available(cc: u32) -> bool {
    cc >= MIN_CC
        && std::env::var_os("DRAGGY_CUDA_NO_MMA").is_none()
        && std::env::var_os("DRAGGY_CUDA_NO_F16_MMA").is_none()
        && std::env::var_os("DRAGGY_CUDA_NO_F16_SLAB").is_none()
}

/// Computes the 128-row-aligned slab height keeping `M_slab * cols * 2 <= SLAB_BYTES`.
/// Returns `0` when even a single row exceeds `SLAB_BYTES`.
pub fn slab_rows(rows: usize, cols: usize) -> usize {
    if rows == 0 || cols == 0 || cols.saturating_mul(2) > SLAB_BYTES {
        return 0;
    }
    let max_r = (SLAB_BYTES / (cols * 2)).min(rows);
    let aligned = max_r & !127;
    if aligned >= 128 {
        aligned
    } else {
        rows.min(max_r)
    }
}

/// Pass 1 PTX: dequantize `Q4_K` `[rows, cols]` -> `f16` `[rows, cols]`.
/// `1` warp (`32` lanes) = `1` 256-elem super-block; `128` thr/CTA = `4` super-blocks/CTA.
/// Every lane writes `8` contiguous `f16` (`16 B` `st.global.v4.b32`).
pub fn ptx_dequant_q4k_f16() -> String {
    r#".version 7.0
.target sm_80
.address_size 64

.visible .entry dequant_q4k_f16(
    .param .u64 pw,
    .param .u64 pdst,
    .param .u32 ptotal_sb
)
{
    .reg .pred %p<3>;
    .reg .b16 %h<3>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;           // warp_in_cta (0..3)
    and.b32 %r4, %r2, 31;          // lane (0..31)
    shl.b32 %r5, %r1, 2;
    add.u32 %r5, %r5, %r3;         // sb_idx
    ld.param.u32 %r6, [ptotal_sb];
    setp.ge.u32 %p1, %r5, %r6;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [pdst];
    mul.wide.u32 %rd3, %r5, 144;
    add.u64 %rd4, %rd1, %rd3;      // sb base ptr

    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+2];
    ld.global.b32 %r10, [%rd4+4];
    ld.global.b32 %r11, [%rd4+8];
    ld.global.b32 %r12, [%rd4+12];
    cvt.f32.f16 %f1, %h1;
    cvt.f32.f16 %f2, %h2;

    shr.u32 %r7, %r4, 2;           // sub = lane >> 2 (0..7)
    and.b32 %r8, %r4, 3;           // chunk = lane & 3 (0..3)
    setp.lt.u32 %p2, %r7, 4;
    @%p2 bra SC_LO;
    sub.u32 %r13, %r7, 4;
    shl.b32 %r14, %r13, 3;
    add.u32 %r15, %r14, 6;
    shr.u32 %r16, %r12, %r14;
    shr.u32 %r17, %r10, %r15;
    shr.u32 %r18, %r11, %r15;
    and.b32 %r19, %r16, 15;
    bfi.b32 %r19, %r17, %r19, 4, 2;
    shr.u32 %r20, %r16, 4;
    and.b32 %r20, %r20, 15;
    bfi.b32 %r20, %r18, %r20, 4, 2;
    bra SC_DONE;
SC_LO:
    shl.b32 %r14, %r7, 3;
    shr.u32 %r19, %r10, %r14;
    shr.u32 %r20, %r11, %r14;
    and.b32 %r19, %r19, 63;
    and.b32 %r20, %r20, 63;
SC_DONE:
    cvt.rn.f32.u32 %f3, %r19;
    mul.f32 %f3, %f1, %f3;
    cvt.rn.f32.u32 %f4, %r20;
    mul.f32 %f4, %f2, %f4;
    neg.f32 %f4, %f4;
    cvt.rn.f16x2.f32 %r21, %f3, %f3;
    cvt.rn.f16x2.f32 %r22, %f4, %f4;

    shr.u32 %r13, %r7, 1;          // pair (0..3)
    shl.b32 %r14, %r13, 5;         // pair * 32
    shl.b32 %r15, %r8, 3;          // chunk * 8
    add.u32 %r14, %r14, %r15;
    add.u32 %r14, %r14, 16;        // qs_off (8B aligned)
    cvt.u64.u32 %rd5, %r14;
    add.u64 %rd5, %rd4, %rd5;
    ld.global.v2.b32 {%r23, %r24}, [%rd5];

    and.b32 %r16, %r7, 1;          // odd (0 or 1)
    shl.b32 %r16, %r16, 2;         // shift 0 or 4
    shr.u32 %r23, %r23, %r16;
    shr.u32 %r24, %r24, %r16;

    mov.b32 %r25, 0x64006400;

    and.b32 %r26, %r23, 0x000F000F;
    shr.u32 %r27, %r23, 8;
    and.b32 %r27, %r27, 0x000F000F;
    or.b32 %r26, %r26, %r25;
    or.b32 %r27, %r27, %r25;
    sub.rn.f16x2 %r26, %r26, %r25;
    sub.rn.f16x2 %r27, %r27, %r25;
    fma.rn.f16x2 %r26, %r26, %r21, %r22;
    fma.rn.f16x2 %r27, %r27, %r21, %r22;
    prmt.b32 %r28, %r26, %r27, 0x5410;
    prmt.b32 %r29, %r26, %r27, 0x7632;

    and.b32 %r26, %r24, 0x000F000F;
    shr.u32 %r27, %r24, 8;
    and.b32 %r27, %r27, 0x000F000F;
    or.b32 %r26, %r26, %r25;
    or.b32 %r27, %r27, %r25;
    sub.rn.f16x2 %r26, %r26, %r25;
    sub.rn.f16x2 %r27, %r27, %r25;
    fma.rn.f16x2 %r26, %r26, %r21, %r22;
    fma.rn.f16x2 %r27, %r27, %r21, %r22;
    prmt.b32 %r30, %r26, %r27, 0x5410;
    prmt.b32 %r31, %r26, %r27, 0x7632;

    mul.wide.u32 %rd6, %r5, 512;   // sb * 256 * 2B
    shl.b32 %r17, %r4, 4;          // lane * 8 * 2B
    cvt.u64.u32 %rd7, %r17;
    add.u64 %rd8, %rd2, %rd6;
    add.u64 %rd8, %rd8, %rd7;
    st.global.v4.b32 [%rd8], {%r28, %r29, %r30, %r31};
DONE:
    ret;
}
"#
    .to_string()
}

/// Pass 1 PTX: dequantize `Q6_K` `[rows, cols]` -> `f16` `[rows, cols]` (strictly 2B-safe loads).
/// `1` warp (`32` lanes) = `1` 256-elem super-block; `128` thr/CTA = `4` super-blocks/CTA.
pub fn ptx_dequant_q6k_f16() -> String {
    let mut s = String::with_capacity(4096);
    s.push_str(
        r#".version 7.0
.target sm_80
.address_size 64

.visible .entry dequant_q6k_f16(
    .param .u64 pw,
    .param .u64 pdst,
    .param .u32 ptotal_sb
)
{
    .reg .pred %p<2>;
    .reg .b16 %h<2>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;           // warp_in_cta (0..3)
    and.b32 %r4, %r2, 31;          // lane (0..31)
    shl.b32 %r5, %r1, 2;
    add.u32 %r5, %r5, %r3;         // sb_idx
    ld.param.u32 %r6, [ptotal_sb];
    setp.ge.u32 %p1, %r5, %r6;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [pdst];
    mul.wide.u32 %rd3, %r5, 210;
    add.u64 %rd4, %rd1, %rd3;      // sb base ptr (2B-aligned)

    ld.global.u16 %h1, [%rd4+208];
    cvt.f32.f16 %f1, %h1;

    shr.u32 %r7, %r4, 4;           // hf = lane >> 4 (0 or 1)
    shr.u32 %r8, %r4, 2;
    and.b32 %r8, %r8, 3;           // g = (lane >> 2) & 3 (0..3)
    and.b32 %r9, %r4, 3;           // chunk = lane & 3 (0..3)

    shl.b32 %r10, %r7, 3;          // hf * 8
    shl.b32 %r11, %r8, 1;          // g * 2
    add.u32 %r10, %r10, %r11;
    shr.u32 %r12, %r9, 1;          // chunk >> 1 (0 for 0..1, 1 for 2..3)
    add.u32 %r10, %r10, %r12;
    add.u32 %r10, %r10, 192;
    cvt.u64.u32 %rd5, %r10;
    add.u64 %rd5, %rd4, %rd5;
    ld.global.s8 %r13, [%rd5];
    cvt.rn.f32.s32 %f2, %r13;
    mul.f32 %f2, %f1, %f2;
    cvt.rn.f16x2.f32 %r21, %f2, %f2;

    shl.b32 %r10, %r7, 6;          // hf * 64
    and.b32 %r12, %r8, 1;
    shl.b32 %r12, %r12, 5;         // (g & 1) * 32
    shl.b32 %r14, %r9, 3;          // chunk * 8
    add.u32 %r10, %r10, %r12;
    add.u32 %r10, %r10, %r14;
    cvt.u64.u32 %rd6, %r10;
    add.u64 %rd6, %rd4, %rd6;      // ql ptr (2B-aligned)

    shl.b32 %r10, %r7, 5;          // hf * 32
    add.u32 %r10, %r10, %r14;
    add.u32 %r10, %r10, 128;
    cvt.u64.u32 %rd7, %r10;
    add.u64 %rd7, %rd4, %rd7;      // qh ptr (2B-aligned)

    shr.u32 %r15, %r8, 1;
    shl.b32 %r15, %r15, 2;         // ql_shift = (g >= 2) ? 4 : 0
    shl.b32 %r16, %r8, 1;          // qh_shift = g * 2
    mov.b32 %r25, 0x64006400;
    mov.b32 %r26, 0x64206420;
"#,
    );
    for i in 0..4usize {
        let out_r = 27 + i;
        let off = i * 2;
        let _ = writeln!(
            s,
            "    ld.global.u16 %r17, [%rd6+{off}];\n\
    ld.global.u16 %r18, [%rd7+{off}];\n\
    shr.u32 %r17, %r17, %r15;\n\
    and.b32 %r19, %r17, 0x0F00;\n\
    and.b32 %r17, %r17, 15;\n\
    shl.b32 %r19, %r19, 8;\n\
    or.b32 %r17, %r17, %r19;\n\
    shr.u32 %r18, %r18, %r16;\n\
    and.b32 %r20, %r18, 0x0300;\n\
    and.b32 %r18, %r18, 3;\n\
    shl.b32 %r20, %r20, 12;\n\
    shl.b32 %r18, %r18, 4;\n\
    or.b32 %r18, %r18, %r20;\n\
    or.b32 %r17, %r17, %r18;\n\
    or.b32 %r17, %r17, %r25;\n\
    sub.rn.f16x2 %r17, %r17, %r26;\n\
    mul.rn.f16x2 %r{out_r}, %r17, %r21;"
        );
    }
    s.push_str(
        r#"
    mul.wide.u32 %rd8, %r5, 512;
    shl.b32 %r17, %r4, 4;
    cvt.u64.u32 %rd9, %r17;
    add.u64 %rd10, %rd2, %rd8;
    add.u64 %rd10, %rd10, %rd9;
    st.global.v4.b32 [%rd10], {%r27, %r28, %r29, %r30};
DONE:
    ret;
}
"#,
    );
    s
}

/// Pass 1 PTX: dequantize `Q8_0` (`34 B` block, 2B-aligned) -> `f16`.
/// `4` threads/block -> `8` contiguous `f16` (`16 B` `st.global.v4.b32`) per thread.
pub fn ptx_dequant_q8_0_f16() -> String {
    let mut s = String::with_capacity(2048);
    s.push_str(
        r#".version 7.0
.target sm_80
.address_size 64

.visible .entry dequant_q8_0_f16(
    .param .u64 pw,
    .param .u64 pdst,
    .param .u32 ptotal_blk
)
{
    .reg .pred %p<2>;
    .reg .b16 %h<2>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    shr.u32 %r5, %r4, 2;           // blk_idx
    and.b32 %r6, %r4, 3;           // chunk (0..3)
    ld.param.u32 %r7, [ptotal_blk];
    setp.ge.u32 %p1, %r5, %r7;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [pdst];
    mul.wide.u32 %rd3, %r5, 34;
    add.u64 %rd4, %rd1, %rd3;      // block base (2B-aligned)

    ld.global.u16 %h1, [%rd4];
    cvt.f32.f16 %f1, %h1;
    cvt.rn.f16x2.f32 %r10, %f1, %f1;

    shl.b32 %r8, %r6, 3;           // chunk * 8
    add.u32 %r8, %r8, 2;
    cvt.u64.u32 %rd5, %r8;
    add.u64 %rd5, %rd4, %rd5;
"#,
    );
    for i in 0..4usize {
        let off = i * 2;
        let out_r = 16 + i;
        let _ = writeln!(
            s,
            "    ld.global.u16 %r11, [%rd5+{off}];\n\
    shl.b32 %r12, %r11, 24;\n\
    shr.s32 %r12, %r12, 24;\n\
    cvt.rn.f32.s32 %f2, %r12;\n\
    shl.b32 %r13, %r11, 16;\n\
    shr.s32 %r13, %r13, 24;\n\
    cvt.rn.f32.s32 %f3, %r13;\n\
    cvt.rn.f16x2.f32 %r{out_r}, %f3, %f2;\n\
    mul.rn.f16x2 %r{out_r}, %r{out_r}, %r10;"
        );
    }
    s.push_str(
        r#"
    mul.wide.u32 %rd6, %r5, 64;    // blk * 32 * 2B
    shl.b32 %r9, %r6, 4;           // chunk * 8 * 2B
    cvt.u64.u32 %rd7, %r9;
    add.u64 %rd8, %rd2, %rd6;
    add.u64 %rd8, %rd8, %rd7;
    st.global.v4.b32 [%rd8], {%r16, %r17, %r18, %r19};
DONE:
    ret;
}
"#,
    );
    s
}

/// Pass 1 PTX: convert `BF16` (`2 B`/elem) -> `f16`. `1` thread = `8` contiguous elems (`16 B`).
pub fn ptx_dequant_bf16_f16() -> String {
    r#".version 7.0
.target sm_80
.address_size 64

.visible .entry dequant_bf16_f16(
    .param .u64 pw,
    .param .u64 pdst,
    .param .u32 ptotal_chunks
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<8>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    ld.param.u32 %r5, [ptotal_chunks];
    setp.ge.u32 %p1, %r4, %r5;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [pdst];
    mul.wide.u32 %rd3, %r4, 16;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.v4.b32 {%r6, %r7, %r8, %r9}, [%rd4];

    shl.b32 %r10, %r6, 16;
    and.b32 %r11, %r6, 0xFFFF0000;
    mov.b32 %f0, %r10;
    mov.b32 %f1, %r11;
    cvt.rn.f16x2.f32 %r6, %f1, %f0;

    shl.b32 %r10, %r7, 16;
    and.b32 %r11, %r7, 0xFFFF0000;
    mov.b32 %f2, %r10;
    mov.b32 %f3, %r11;
    cvt.rn.f16x2.f32 %r7, %f3, %f2;

    shl.b32 %r10, %r8, 16;
    and.b32 %r11, %r8, 0xFFFF0000;
    mov.b32 %f4, %r10;
    mov.b32 %f5, %r11;
    cvt.rn.f16x2.f32 %r8, %f5, %f4;

    shl.b32 %r10, %r9, 16;
    and.b32 %r11, %r9, 0xFFFF0000;
    mov.b32 %f6, %r10;
    mov.b32 %f7, %r11;
    cvt.rn.f16x2.f32 %r9, %f7, %f6;

    st.global.v4.b32 [%rd5], {%r6, %r7, %r8, %r9};
DONE:
    ret;
}
"#
    .to_string()
}

#[allow(clippy::too_many_arguments)]
fn emit_dequant_q45_f16(
    entry: &str,
    blk_bytes: usize,
    q_off: usize,
    has_min: bool,
    has_qh: bool,
    qh_off: usize,
    qh_2b_safe: bool,
    bias: i32,
) -> String {
    let mut s = String::with_capacity(2560);
    let _ = writeln!(
        s,
        r#".version 7.0
.target sm_80
.address_size 64

.visible .entry {entry}(
    .param .u64 pw,
    .param .u64 pdst,
    .param .u32 ptotal_blk
)
{{
    .reg .pred %p<2>;
    .reg .b16 %h<4>;
    .reg .b32 %r<26>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    shr.u32 %r5, %r4, 2;           // blk_idx
    and.b32 %r6, %r4, 3;           // chunk (0..3)
    ld.param.u32 %r7, [ptotal_blk];
    setp.ge.u32 %p1, %r5, %r7;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [pdst];
    mul.wide.u32 %rd3, %r5, {blk_bytes};
    add.u64 %rd4, %rd1, %rd3;

    ld.global.u16 %h1, [%rd4];
    cvt.f32.f16 %f1, %h1;"#
    );
    if has_min {
        s.push_str(
            "    ld.global.u16 %h2, [%rd4+2];\n\
    cvt.f32.f16 %f2, %h2;\n",
        );
    }
    s.push_str(
        "    shr.u32 %r8, %r6, 1;           // half (0 or 1)\n\
    and.b32 %r9, %r6, 1;           // sub (0 or 1)\n\
    shl.b32 %r10, %r8, 2;          // shift (0 or 4)\n",
    );
    if has_qh {
        if qh_2b_safe {
            let _ = writeln!(
                s,
                "    ld.global.u16 %h3, [%rd4+{qh_off}];\n\
    ld.global.u16 %r15, [%rd4+{}];\n\
    cvt.u32.u16 %r14, %h3;\n\
    bfi.b32 %r14, %r15, %r14, 16, 16;",
                qh_off + 2
            );
        } else {
            let _ = writeln!(s, "    ld.global.u32 %r14, [%rd4+{qh_off}];");
        }
        s.push_str(
            "    shl.b32 %r15, %r6, 3;          // chunk * 8 (0, 8, 16, 24)\n\
    shr.u32 %r14, %r14, %r15;\n",
        );
    }
    let _ = writeln!(
        s,
        "    shl.b32 %r11, %r9, 3;          // sub * 8\n\
    add.u32 %r11, %r11, {q_off};\n\
    cvt.u64.u32 %rd5, %r11;\n\
    add.u64 %rd5, %rd4, %rd5;"
    );
    for i in 0..4usize {
        let off = i * 2;
        let out_r = 20 + i;
        let _ = writeln!(
            s,
            "    ld.global.u16 %r12, [%rd5+{off}];\n\
    shr.u32 %r12, %r12, %r10;\n\
    and.b32 %r13, %r12, 15;\n\
    shr.u32 %r12, %r12, 8;\n\
    and.b32 %r12, %r12, 15;"
        );
        if has_qh {
            let b0 = i * 2;
            let b1 = i * 2 + 1;
            let _ = writeln!(
                s,
                "    shr.u32 %r16, %r14, {b0};\n\
    and.b32 %r16, %r16, 1;\n\
    bfi.b32 %r13, %r16, %r13, 4, 1;\n\
    shr.u32 %r16, %r14, {b1};\n\
    and.b32 %r16, %r16, 1;\n\
    bfi.b32 %r12, %r16, %r12, 4, 1;"
            );
        }
        if bias != 0 {
            let _ = writeln!(
                s,
                "    sub.s32 %r13, %r13, {bias};\n\
    sub.s32 %r12, %r12, {bias};\n\
    cvt.rn.f32.s32 %f3, %r13;\n\
    cvt.rn.f32.s32 %f4, %r12;"
            );
        } else {
            s.push_str(
                "    cvt.rn.f32.u32 %f3, %r13;\n\
    cvt.rn.f32.u32 %f4, %r12;\n",
            );
        }
        if has_min {
            let _ = writeln!(
                s,
                "    fma.rn.f32 %f3, %f3, %f1, %f2;\n\
    fma.rn.f32 %f4, %f4, %f1, %f2;\n\
    cvt.rn.f16x2.f32 %r{out_r}, %f4, %f3;"
            );
        } else {
            let _ = writeln!(
                s,
                "    mul.f32 %f3, %f3, %f1;\n\
    mul.f32 %f4, %f4, %f1;\n\
    cvt.rn.f16x2.f32 %r{out_r}, %f4, %f3;"
            );
        }
    }
    s.push_str(
        r#"    mul.wide.u32 %rd6, %r5, 64;
    shl.b32 %r17, %r6, 4;
    cvt.u64.u32 %rd7, %r17;
    add.u64 %rd8, %rd2, %rd6;
    add.u64 %rd8, %rd8, %rd7;
    st.global.v4.b32 [%rd8], {%r20, %r21, %r22, %r23};
DONE:
    ret;
}
"#,
    );
    s
}

/// Pass 1 PTX: dequantize `Q4_0` (`18 B`, 2B-aligned) -> `f16`.
pub fn ptx_dequant_q4_0_f16() -> String {
    emit_dequant_q45_f16("dequant_q4_0_f16", 18, 2, false, false, 0, false, 8)
}

/// Pass 1 PTX: dequantize `Q4_1` (`20 B`, 4B-aligned) -> `f16`.
pub fn ptx_dequant_q4_1_f16() -> String {
    emit_dequant_q45_f16("dequant_q4_1_f16", 20, 4, true, false, 0, false, 0)
}

/// Pass 1 PTX: dequantize `Q5_0` (`22 B`, 2B-aligned — two `u16` loads for `qh`) -> `f16`.
pub fn ptx_dequant_q5_0_f16() -> String {
    emit_dequant_q45_f16("dequant_q5_0_f16", 22, 6, false, true, 2, true, 16)
}

/// Pass 1 PTX: dequantize `Q5_1` (`24 B`, 4B-aligned) -> `f16`.
pub fn ptx_dequant_q5_1_f16() -> String {
    emit_dequant_q45_f16("dequant_q5_1_f16", 24, 8, true, true, 4, false, 0)
}

/// Pass 1 PTX: dequantize `Q5_K` (`176 B`, 16B-aligned) -> `f16`.
/// `1` warp (`32` lanes) = `1` 256-elem super-block; `128` thr/CTA = `4` super-blocks/CTA.
pub fn ptx_dequant_q5k_f16() -> String {
    r#".version 7.0
.target sm_80
.address_size 64

.visible .entry dequant_q5k_f16(
    .param .u64 pw,
    .param .u64 pdst,
    .param .u32 ptotal_sb
)
{
    .reg .pred %p<3>;
    .reg .b16 %h<3>;
    .reg .b32 %r<38>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;           // warp_in_cta (0..3)
    and.b32 %r4, %r2, 31;          // lane (0..31)
    shl.b32 %r5, %r1, 2;
    add.u32 %r5, %r5, %r3;         // sb_idx
    ld.param.u32 %r6, [ptotal_sb];
    setp.ge.u32 %p1, %r5, %r6;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [pdst];
    mul.wide.u32 %rd3, %r5, 176;
    add.u64 %rd4, %rd1, %rd3;      // sb base ptr

    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+2];
    ld.global.b32 %r10, [%rd4+4];
    ld.global.b32 %r11, [%rd4+8];
    ld.global.b32 %r12, [%rd4+12];
    cvt.f32.f16 %f1, %h1;
    cvt.f32.f16 %f2, %h2;

    shr.u32 %r7, %r4, 2;           // sub = lane >> 2 (0..7)
    and.b32 %r8, %r4, 3;           // chunk = lane & 3 (0..3)
    setp.lt.u32 %p2, %r7, 4;
    @%p2 bra SC_LO;
    sub.u32 %r13, %r7, 4;
    shl.b32 %r14, %r13, 3;
    add.u32 %r15, %r14, 6;
    shr.u32 %r16, %r12, %r14;
    shr.u32 %r17, %r10, %r15;
    shr.u32 %r18, %r11, %r15;
    and.b32 %r19, %r16, 15;
    bfi.b32 %r19, %r17, %r19, 4, 2;
    shr.u32 %r20, %r16, 4;
    and.b32 %r20, %r20, 15;
    bfi.b32 %r20, %r18, %r20, 4, 2;
    bra SC_DONE;
SC_LO:
    shl.b32 %r14, %r7, 3;
    shr.u32 %r19, %r10, %r14;
    shr.u32 %r20, %r11, %r14;
    and.b32 %r19, %r19, 63;
    and.b32 %r20, %r20, 63;
SC_DONE:
    cvt.rn.f32.u32 %f3, %r19;
    mul.f32 %f3, %f1, %f3;
    cvt.rn.f32.u32 %f4, %r20;
    mul.f32 %f4, %f2, %f4;
    neg.f32 %f4, %f4;
    cvt.rn.f16x2.f32 %r21, %f3, %f3;
    cvt.rn.f16x2.f32 %r22, %f4, %f4;

    // Load 8 qh bytes at 16 + chunk * 8.
    shl.b32 %r15, %r8, 3;          // chunk * 8
    add.u32 %r32, %r15, 16;
    cvt.u64.u32 %rd5, %r32;
    add.u64 %rd5, %rd4, %rd5;
    ld.global.v2.b32 {%r33, %r34}, [%rd5];
    shr.u32 %r33, %r33, %r7;       // bit `sub` in bit 0 of each byte
    shr.u32 %r34, %r34, %r7;
    and.b32 %r33, %r33, 0x01010101;
    and.b32 %r34, %r34, 0x01010101;
    shl.b32 %r33, %r33, 4;         // -> bit 4 of each byte
    shl.b32 %r34, %r34, 4;

    // Load 8 ql bytes at 48 + pair * 32 + chunk * 8.
    shr.u32 %r13, %r7, 1;          // pair (0..3)
    shl.b32 %r14, %r13, 5;         // pair * 32
    add.u32 %r14, %r14, %r15;
    add.u32 %r14, %r14, 48;
    cvt.u64.u32 %rd5, %r14;
    add.u64 %rd5, %rd4, %rd5;
    ld.global.v2.b32 {%r23, %r24}, [%rd5];

    and.b32 %r16, %r7, 1;          // odd (0 or 1)
    shl.b32 %r16, %r16, 2;         // shift 0 or 4
    shr.u32 %r23, %r23, %r16;
    shr.u32 %r24, %r24, %r16;
    and.b32 %r23, %r23, 0x0F0F0F0F;
    and.b32 %r24, %r24, 0x0F0F0F0F;
    or.b32 %r23, %r23, %r33;       // 5-bit unsigned q in each byte
    or.b32 %r24, %r24, %r34;

    mov.b32 %r25, 0x64006400;

    and.b32 %r26, %r23, 0x001F001F;
    shr.u32 %r27, %r23, 8;
    and.b32 %r27, %r27, 0x001F001F;
    or.b32 %r26, %r26, %r25;
    or.b32 %r27, %r27, %r25;
    sub.rn.f16x2 %r26, %r26, %r25;
    sub.rn.f16x2 %r27, %r27, %r25;
    fma.rn.f16x2 %r26, %r26, %r21, %r22;
    fma.rn.f16x2 %r27, %r27, %r21, %r22;
    prmt.b32 %r28, %r26, %r27, 0x5410;
    prmt.b32 %r29, %r26, %r27, 0x7632;

    and.b32 %r26, %r24, 0x001F001F;
    shr.u32 %r27, %r24, 8;
    and.b32 %r27, %r27, 0x001F001F;
    or.b32 %r26, %r26, %r25;
    or.b32 %r27, %r27, %r25;
    sub.rn.f16x2 %r26, %r26, %r25;
    sub.rn.f16x2 %r27, %r27, %r25;
    fma.rn.f16x2 %r26, %r26, %r21, %r22;
    fma.rn.f16x2 %r27, %r27, %r21, %r22;
    prmt.b32 %r30, %r26, %r27, 0x5410;
    prmt.b32 %r31, %r26, %r27, 0x7632;

    mul.wide.u32 %rd6, %r5, 512;
    shl.b32 %r17, %r4, 4;
    cvt.u64.u32 %rd7, %r17;
    add.u64 %rd8, %rd2, %rd6;
    add.u64 %rd8, %rd8, %rd7;
    st.global.v4.b32 [%rd8], {%r28, %r29, %r30, %r31};
DONE:
    ret;
}
"#
    .to_string()
}

fn emit_slab_cpasync_v(s: &mut String, bn128: bool, stage_off: usize, k_off: usize, pred: Option<&str>) {
    let p = pred.map(|n| format!("@{n} ")).unwrap_or_default();
    if bn128 {
        let _ = writeln!(
            s,
            "    {p}cp.async.ca.shared.global [%rd28+{stage_off}], [%rd4+{k_off}], 16;\n\
    {p}cp.async.ca.shared.global [%rd30+{stage_off}], [%rd4+{}], 16;\n\
    {p}cp.async.ca.shared.global [%rd29+{stage_off}], [%rd5+{k_off}], 16;\n\
    {p}cp.async.ca.shared.global [%rd31+{stage_off}], [%rd5+{}], 16;\n\
    {p}cp.async.commit_group;",
            k_off + 16,
            k_off + 16,
        );
    } else {
        let _ = writeln!(
            s,
            "    {p}cp.async.ca.shared.global [%rd28+{stage_off}], [%rd4+{k_off}], 16;\n\
    {p}cp.async.ca.shared.global [%rd30+{stage_off}], [%rd4+{}], 16;\n\
    {p}cp.async.ca.shared.global [%rd29+{stage_off}], [%rd5+{k_off}], 16;\n\
    {p}cp.async.commit_group;",
            k_off + 16,
        );
    }
}

fn emit_slab_mma_v(s: &mut String, n_tiles: usize, stage_off: usize, pure_f16: bool) {
    if !pure_f16 {
        let _ = writeln!(
            s,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r44, %r45, %r46, %r47}}, [%rd21+{stage_off}];\n\
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r50, %r51, %r52, %r53}}, [%rd21+{}];",
            stage_off + 1024
        );
        for kk in 0..2usize {
            let a_ptr = if kk == 0 {
                ("{%r44, %r45, %r46, %r47}", "{%r50, %r51, %r52, %r53}")
            } else {
                ("{%r54, %r55, %r56, %r57}", "{%r58, %r59, %r60, %r61}")
            };
            let b_reg = if kk == 0 { "%rd22" } else { "%rd24" };
            for nt in 0..n_tiles {
                if kk == 0 && nt + 1 == n_tiles {
                    let _ = writeln!(
                        s,
                        "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r54, %r55, %r56, %r57}}, [%rd23+{stage_off}];\n\
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r58, %r59, %r60, %r61}}, [%rd23+{}];",
                        stage_off + 1024
                    );
                }
                let b_off = stage_off + nt * 512;
                let h0 = nt * 2 + 1;
                let h1 = (n_tiles + nt) * 2 + 1;
                let _ = writeln!(
                    s,
                    "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%r48, %r49}}, [{b_reg}+{b_off}];\n\
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16\n\
        {{%rh{h0}, %rh{}}},\n\
        {},\n\
        {{%r48, %r49}},\n\
        {{%rh{h0}, %rh{}}};\n\
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16\n\
        {{%rh{h1}, %rh{}}},\n\
        {},\n\
        {{%r48, %r49}},\n\
        {{%rh{h1}, %rh{}}};",
                    h0 + 1,
                    a_ptr.0,
                    h0 + 1,
                    h1 + 1,
                    a_ptr.1,
                    h1 + 1,
                );
            }
        }
        return;
    }
    // Pure f16 path: drop kk=1 A prefetch (-8 regs), double-buffer B ldmatrix.x2 (+2 regs) to hide LDS stall.
    let b_pair = ["{%r48, %r49}", "{%r54, %r55}"];
    for kk in 0..2usize {
        let a_reg = if kk == 0 { "%rd21" } else { "%rd23" };
        let b_reg = if kk == 0 { "%rd22" } else { "%rd24" };
        let _ = writeln!(
            s,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r44, %r45, %r46, %r47}}, [{a_reg}+{stage_off}];\n\
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r50, %r51, %r52, %r53}}, [{a_reg}+{}];\n\
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {}, [{b_reg}+{stage_off}];",
            stage_off + 1024,
            b_pair[0],
        );
        for nt in 0..n_tiles {
            let cur_b = b_pair[nt & 1];
            if nt + 1 < n_tiles {
                let nxt_b = b_pair[(nt + 1) & 1];
                let nxt_off = stage_off + (nt + 1) * 512;
                let _ = writeln!(s, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {nxt_b}, [{b_reg}+{nxt_off}];");
            }
            let h0 = nt * 2 + 1;
            let h1 = (n_tiles + nt) * 2 + 1;
            let _ = writeln!(
                s,
                "    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16\n\
        {{%rh{h0}, %rh{}}},\n\
        {{%r44, %r45, %r46, %r47}},\n\
        {cur_b},\n\
        {{%rh{h0}, %rh{}}};\n\
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16\n\
        {{%rh{h1}, %rh{}}},\n\
        {{%r50, %r51, %r52, %r53}},\n\
        {cur_b},\n\
        {{%rh{h1}, %rh{}}};",
                h0 + 1,
                h0 + 1,
                h1 + 1,
                h1 + 1,
            );
        }
    }
}

/// Pass 2 PTX: pure `f16 x f16` `128x128x32` 2-stage XOR-swizzled `cp.async` HMMA (`32,768 B` smem).
/// Zero dequant ALU inside the K-loop. `cols` must be divisible by `32`.
pub fn ptx_gemm_f16_cpasync() -> String {
    build_ptx_gemm_f16_cpasync(true, use_pure_f16())
}

/// Pass 2 PTX: pure `f16 x f16` `128x64x32` 2-stage XOR-swizzled `cp.async` HMMA (`24,576 B` smem).
/// Halves accumulator registers (`96 -> 48`) for higher occupancy (`3 CTAs/SM`).
pub fn ptx_gemm_f16_cpasync_64() -> String {
    build_ptx_gemm_f16_cpasync(false, use_pure_f16())
}

fn build_ptx_gemm_f16_cpasync(bn128: bool, pure_f16: bool) -> String {
    let stage_b = if bn128 { STAGE_B } else { STAGE_B_64 };
    let n_shift = if bn128 { 7 } else { 6 };
    let w_n_shift = if bn128 { 6 } else { 5 };
    let n_tiles = if bn128 { 8usize } else { 4usize };
    let n_acc = 2 * n_tiles * 4;
    let n_acc_b32 = 2 * n_tiles * 2;
    let f_decl = if pure_f16 { 5 } else { n_acc + 3 };
    let r_decl = if pure_f16 { 58 } else { 64 };
    let entry = if bn128 { "gemm_f16_cpasync" } else { "gemm_f16_cpasync_64" };
    let mut s = String::with_capacity(32_768);
    let _ = writeln!(
        s,
        r#".version 7.0
.target sm_80
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry {entry}(
    .param .u64 pa,
    .param .u64 pb,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u32 pn,
    .param .u32 pldy
)
{{
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .b32 %r<{r_decl}>;
    .reg .b32 %rh<{}>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<{f_decl}>;

    cvta.shared.u64 %rd20, smem;

    ld.param.u64 %rd1, [pa];
    ld.param.u64 %rd2, [pb];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r3, [pn];
    ld.param.u32 %r15, [pldy];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;
    // L2 CTA swizzle (group_m = 8 CTAs along M per N strip).
    mov.u32 %r36, %nctaid.x;
    mov.u32 %r37, %nctaid.y;
    mad.lo.u32 %r38, %r5, %r36, %r4;
    shl.b32 %r39, %r37, 3;
    div.u32 %r40, %r38, %r39;
    rem.u32 %r41, %r38, %r39;
    shl.b32 %r40, %r40, 3;
    sub.u32 %r42, %r36, %r40;
    min.u32 %r42, %r42, 8;
    rem.u32 %r43, %r41, %r42;
    add.u32 %r4, %r40, %r43;
    div.u32 %r5, %r41, %r42;

    mov.u32 %r6, %tid.x;          // 0..255"#,
        n_acc_b32 + 1,
    );
    let _ = writeln!(
        s,
        r#"    shr.u32 %r7, %r6, 5;          // warp (0..7)
    and.b32 %r8, %r6, 31;         // lane (0..31)
    shr.u32 %r9, %r8, 2;          // groupID (0..7)
    and.b32 %r10, %r8, 3;         // tid_g (0..3)

    shl.b32 %r11, %r4, 7;         // cta_r0 = cta_x * 128
    shl.b32 %r12, %r5, {n_shift}; // cta_t0
    sub.u32 %r13, %r1, 1;
    sub.u32 %r14, %r3, 1;

    shr.u32 %r16, %r2, 8;         // n_sb = cols / 256
    shl.b32 %r18, %r2, 1;         // row_stride_bytes = cols * 2

    // A staging: 2 threads/row -> 32 B = 16 f16 per thread per K=32 step.
    // Bank-conflict-free 64B XOR swizzle: chunk' = chunk ^ ((row >> 1) & 3).
    shr.u32 %r19, %r6, 1;         // ar (0..127)
    and.b32 %r20, %r6, 1;         // ahalf (0..1)
    add.u32 %r21, %r11, %r19;
    min.u32 %r21, %r21, %r13;
    mul.wide.u32 %rd4, %r21, %r18;
    shl.b32 %r29, %r20, 5;
    cvt.u64.u32 %rd6, %r29;
    add.u64 %rd4, %rd4, %rd6;
    add.u64 %rd4, %rd1, %rd4;     // A global ptr

    shl.b32 %r29, %r19, 6;        // ar * 64
    shr.u32 %r28, %r19, 1;
    and.b32 %r28, %r28, 3;        // (ar >> 1) & 3
    shl.b32 %r31, %r20, 1;        // c0 = ahalf * 2
    xor.b32 %r32, %r31, %r28;     // c0'
    shl.b32 %r32, %r32, 4;        // c0' * 16
    add.u32 %r33, %r29, %r32;
    xor.b32 %r34, %r33, 16;       // c1' = c0' ^ 1
    cvt.u64.u32 %rd28, %r33;
    add.u64 %rd28, %rd20, %rd28;
    cvta.to.shared.u64 %rd28, %rd28; // A shared dst chunk 0
    cvt.u64.u32 %rd30, %r34;
    add.u64 %rd30, %rd20, %rd30;
    cvta.to.shared.u64 %rd30, %rd30; // A shared dst chunk 1"#
    );
    if bn128 {
        s.push_str(
            r#"
    add.u32 %r24, %r12, %r19;
    min.u32 %r24, %r24, %r14;
    mul.wide.u32 %rd5, %r24, %r18;
    add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd5, %rd2, %rd5;
    cvt.u64.u32 %rd29, %r33;
    add.u64 %rd29, %rd20, %rd29;
    add.u64 %rd29, %rd29, 8192;
    cvta.to.shared.u64 %rd29, %rd29; // B shared dst chunk 0
    cvt.u64.u32 %rd31, %r34;
    add.u64 %rd31, %rd20, %rd31;
    add.u64 %rd31, %rd31, 8192;
    cvta.to.shared.u64 %rd31, %rd31; // B shared dst chunk 1
"#,
        );
    } else {
        s.push_str(
            r#"
    shr.u32 %r22, %r6, 2;         // br (0..63)
    and.b32 %r23, %r6, 3;         // bcol (0..3)
    add.u32 %r24, %r12, %r22;
    min.u32 %r24, %r24, %r14;
    mul.wide.u32 %rd5, %r24, %r18;
    shl.b32 %r29, %r23, 4;
    cvt.u64.u32 %rd6, %r29;
    add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd5, %rd2, %rd5;
    shl.b32 %r29, %r22, 6;        // br * 64
    shr.u32 %r28, %r22, 1;
    and.b32 %r28, %r28, 3;        // (br >> 1) & 3
    xor.b32 %r32, %r23, %r28;     // bcol'
    shl.b32 %r32, %r32, 4;
    add.u32 %r33, %r29, %r32;
    cvt.u64.u32 %rd29, %r33;
    add.u64 %rd29, %rd20, %rd29;
    add.u64 %rd29, %rd29, 8192;
    cvta.to.shared.u64 %rd29, %rd29;
"#,
        );
    }
    let _ = writeln!(
        s,
        r#"
    shr.u32 %r25, %r7, 1;
    and.b32 %r26, %r7, 1;
    shl.b32 %r25, %r25, 5;
    shl.b32 %r26, %r26, {w_n_shift};
    add.u32 %r27, %r25, %r9;

    // A ldmatrix shared-space pointers for kk=0 (%rd21) and kk=1 (%rd23).
    and.b32 %r28, %r8, 15;        // row_local (0..15)
    add.u32 %r29, %r25, %r28;
    shl.b32 %r29, %r29, 6;        // row * 64
    shr.u32 %r31, %r28, 1;
    and.b32 %r31, %r31, 3;        // (row_local >> 1) & 3
    shr.u32 %r32, %r8, 4;         // chunk (0 or 1)
    xor.b32 %r33, %r32, %r31;
    shl.b32 %r33, %r33, 4;
    add.u32 %r34, %r29, %r33;
    xor.b32 %r35, %r34, 32;       // kk=1 flips bit 5
    cvt.u64.u32 %rd21, %r34;
    add.u64 %rd21, %rd20, %rd21;
    cvta.to.shared.u64 %rd21, %rd21;
    cvt.u64.u32 %rd23, %r35;
    add.u64 %rd23, %rd20, %rd23;
    cvta.to.shared.u64 %rd23, %rd23;

    // B ldmatrix shared-space pointers for kk=0 (%rd22) and kk=1 (%rd24).
    and.b32 %r28, %r8, 7;         // row_local (0..7)
    add.u32 %r29, %r26, %r28;
    shl.b32 %r29, %r29, 6;        // row * 64
    shr.u32 %r31, %r28, 1;
    and.b32 %r31, %r31, 3;        // (row_local >> 1) & 3
    shr.u32 %r32, %r8, 3;
    and.b32 %r32, %r32, 1;        // chunk (0 or 1)
    xor.b32 %r33, %r32, %r31;
    shl.b32 %r33, %r33, 4;
    add.u32 %r34, %r29, %r33;
    xor.b32 %r35, %r34, 32;       // kk=1 flips bit 5
    cvt.u64.u32 %rd22, %r34;
    add.u64 %rd22, %rd20, %rd22;
    add.u64 %rd22, %rd22, 8192;
    cvta.to.shared.u64 %rd22, %rd22;
    cvt.u64.u32 %rd24, %r35;
    add.u64 %rd24, %rd20, %rd24;
    add.u64 %rd24, %rd24, 8192;
    cvta.to.shared.u64 %rd24, %rd24;"#
    );
    if !pure_f16 {
        for i in 1..=n_acc {
            let _ = writeln!(s, "    mov.f32 %f{i}, 0f00000000;");
        }
    }
    for i in 1..=n_acc_b32 {
        let _ = writeln!(s, "    mov.b32 %rh{i}, 0;");
    }
    s.push_str(
        "    mov.u32 %r30, 0;\n\
    setp.eq.u32 %p1, %r16, 0;\n\
    @%p1 bra TAIL_CHECK;\n",
    );
    emit_slab_cpasync_v(&mut s, bn128, 0, 0, None);
    s.push_str(
        "    cp.async.wait_group 0;\n\
    bar.sync 0;\n\
SUPER_LOOP:\n",
    );
    for sub in 0..7usize {
        let cur_off = (sub & 1) * stage_b;
        let nxt_off = ((sub + 1) & 1) * stage_b;
        emit_slab_cpasync_v(&mut s, bn128, nxt_off, (sub + 1) * 64, None);
        emit_slab_mma_v(&mut s, n_tiles, cur_off, pure_f16);
        s.push_str(
            "    cp.async.wait_group 0;\n\
    bar.sync 0;\n",
        );
    }
    s.push_str(
        "    add.u64 %rd4, %rd4, 512;\n\
    add.u64 %rd5, %rd5, 512;\n\
    add.u32 %r30, %r30, 1;\n\
    setp.lt.u32 %p5, %r30, %r16;\n",
    );
    emit_slab_cpasync_v(&mut s, bn128, 0, 0, Some("%p5"));
    emit_slab_mma_v(&mut s, n_tiles, stage_b, pure_f16);
    if !pure_f16 {
        let tf0 = n_acc + 1;
        let tf1 = n_acc + 2;
        for i in 1..=n_acc_b32 {
            let f0 = i * 2 - 1;
            let f1 = i * 2;
            let _ = writeln!(
                s,
                "    mov.b32 {{%h2, %h3}}, %rh{i};\n\
    cvt.f32.f16 %f{tf0}, %h2;\n\
    cvt.f32.f16 %f{tf1}, %h3;\n\
    add.f32 %f{f0}, %f{f0}, %f{tf0};\n\
    add.f32 %f{f1}, %f{f1}, %f{tf1};"
            );
        }
    }
    s.push_str("    @!%p5 bra TAIL_CHECK;\n");
    if !pure_f16 {
        for i in 1..=n_acc_b32 {
            let _ = writeln!(s, "    mov.b32 %rh{i}, 0;");
        }
    }
    s.push_str(
        "    cp.async.wait_group 0;\n\
    bar.sync 0;\n\
    bra SUPER_LOOP;\n\
TAIL_CHECK:\n\
    and.b32 %r30, %r2, 224;\n\
    shr.u32 %r30, %r30, 5;\n\
    setp.eq.u32 %p5, %r30, 0;\n\
    @%p5 bra K_DONE;\n\
TAIL_LOOP:\n",
    );
    emit_slab_cpasync_v(&mut s, bn128, 0, 0, None);
    s.push_str(
        "    cp.async.wait_group 0;\n\
    bar.sync 0;\n",
    );
    emit_slab_mma_v(&mut s, n_tiles, 0, pure_f16);
    s.push_str(
        "    add.u64 %rd4, %rd4, 64;\n\
    add.u64 %rd5, %rd5, 64;\n\
    sub.u32 %r30, %r30, 1;\n\
    setp.ne.u32 %p5, %r30, 0;\n\
    @%p5 bar.sync 0;\n\
    @%p5 bra TAIL_LOOP;\n",
    );
    if !pure_f16 {
        let tf0 = n_acc + 1;
        let tf1 = n_acc + 2;
        for i in 1..=n_acc_b32 {
            let f0 = i * 2 - 1;
            let f1 = i * 2;
            let _ = writeln!(
                s,
                "    mov.b32 {{%h2, %h3}}, %rh{i};\n\
    cvt.f32.f16 %f{tf0}, %h2;\n\
    cvt.f32.f16 %f{tf1}, %h3;\n\
    add.f32 %f{f0}, %f{f0}, %f{tf0};\n\
    add.f32 %f{f1}, %f{f1}, %f{tf1};"
            );
        }
    }
    s.push_str(
        "K_DONE:\n\
    shl.b32 %r42, %r10, 1;\n\
    add.u32 %r42, %r42, %r26;\n\
    add.u32 %r42, %r12, %r42;\n",
    );
    for mt in 0..2usize {
        let mr = mt * 16;
        let _ = writeln!(
            s,
            "    add.u32 %r40, %r11, %r27;\n\
    add.u32 %r40, %r40, {mr};\n\
    add.u32 %r41, %r40, 8;\n\
    setp.lt.u32 %p2, %r40, %r1;\n\
    setp.lt.u32 %p3, %r41, %r1;\n\
    cvt.u64.u32 %rd12, %r40;"
        );
        for nt in 0..n_tiles {
            let off_t = nt * 8;
            if pure_f16 {
                let h0 = (mt * n_tiles + nt) * 2 + 1;
                let h1 = h0 + 1;
                let _ = writeln!(
                    s,
                    "    mov.b32 {{%h2, %h3}}, %rh{h0};\n\
    cvt.f32.f16 %f1, %h2;\n\
    cvt.f32.f16 %f2, %h3;\n\
    mov.b32 {{%h2, %h3}}, %rh{h1};\n\
    cvt.f32.f16 %f3, %h2;\n\
    cvt.f32.f16 %f4, %h3;\n\
    add.u32 %r43, %r42, {off_t};\n\
    add.u32 %r44, %r43, 1;\n\
    setp.lt.u32 %p4, %r43, %r3;\n\
    setp.lt.u32 %p5, %r44, %r3;\n\
    mul.wide.u32 %rd13, %r43, %r15;\n\
    add.u64 %rd14, %rd13, %rd12;\n\
    shl.b64 %rd14, %rd14, 2;\n\
    add.u64 %rd14, %rd3, %rd14;\n\
    and.pred %p1, %p2, %p4;\n\
    @%p1 st.global.f32 [%rd14], %f1;\n\
    and.pred %p1, %p3, %p4;\n\
    @%p1 st.global.f32 [%rd14+32], %f3;\n\
    mul.wide.u32 %rd15, %r44, %r15;\n\
    add.u64 %rd16, %rd15, %rd12;\n\
    shl.b64 %rd16, %rd16, 2;\n\
    add.u64 %rd16, %rd3, %rd16;\n\
    and.pred %p1, %p2, %p5;\n\
    @%p1 st.global.f32 [%rd16], %f2;\n\
    and.pred %p1, %p3, %p5;\n\
    @%p1 st.global.f32 [%rd16+32], %f4;"
                );
            } else {
                let a0 = (mt * n_tiles + nt) * 4 + 1;
                let a1 = a0 + 1;
                let a2 = a0 + 2;
                let a3 = a0 + 3;
                let _ = writeln!(
                    s,
                    "    add.u32 %r43, %r42, {off_t};\n\
    add.u32 %r44, %r43, 1;\n\
    setp.lt.u32 %p4, %r43, %r3;\n\
    setp.lt.u32 %p5, %r44, %r3;\n\
    mul.wide.u32 %rd13, %r43, %r15;\n\
    add.u64 %rd14, %rd13, %rd12;\n\
    shl.b64 %rd14, %rd14, 2;\n\
    add.u64 %rd14, %rd3, %rd14;\n\
    and.pred %p1, %p2, %p4;\n\
    @%p1 st.global.f32 [%rd14], %f{a0};\n\
    and.pred %p1, %p3, %p4;\n\
    @%p1 st.global.f32 [%rd14+32], %f{a2};\n\
    mul.wide.u32 %rd15, %r44, %r15;\n\
    add.u64 %rd16, %rd15, %rd12;\n\
    shl.b64 %rd16, %rd16, 2;\n\
    add.u64 %rd16, %rd3, %rd16;\n\
    and.pred %p1, %p2, %p5;\n\
    @%p1 st.global.f32 [%rd16], %f{a1};\n\
    and.pred %p1, %p3, %p5;\n\
    @%p1 st.global.f32 [%rd16+32], %f{a3};"
                );
            }
        }
    }
    s.push_str("    ret;\n}\n");
    s
}

#[derive(Default)]
struct SlabCache {
    slab: Option<DevPtr>,
    iq_lut: Option<DevPtr>,
    dequant_fns: HashMap<GgmlType, *mut c_void>,
    gemm_fn: Option<*mut c_void>,
    gemm_fn_64: Option<*mut c_void>,
}

// SAFETY: driver handles are immutable once loaded on the context.
unsafe impl Send for SlabCache {}

/// Lazily allocates a reusable `16 MiB` L2-resident `f16` slab and launches Pass 1 + Pass 2.
pub struct F16SlabMatmul {
    api: Arc<GraphApi>,
    cc: u32,
    disabled: AtomicBool,
    cache: Mutex<SlabCache>,
}

// SAFETY: all mutable access to `cache` is serialized by `Mutex`.
unsafe impl Send for F16SlabMatmul {}
unsafe impl Sync for F16SlabMatmul {}

impl Drop for F16SlabMatmul {
    fn drop(&mut self) {
        if let Ok(mut st) = self.cache.lock() {
            if let Some(ptr) = st.slab.take() {
                // SAFETY: `ptr` came from `cuMemAlloc_v2` on the current context, freed before `CudaCtx::drop`.
                unsafe {
                    let _ = (self.api.mem_free)(ptr);
                }
                infer_core::hardware::device_gave(SLAB_BYTES as u64);
            }
            if let Some(ptr) = st.iq_lut.take() {
                // SAFETY: `ptr` came from `cuMemAlloc_v2` on the current context, freed before `CudaCtx::drop`.
                unsafe {
                    let _ = (self.api.mem_free)(ptr);
                }
                infer_core::hardware::device_gave(ptx::IQ_LUT_BYTES as u64);
            }
        }
    }
}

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

impl F16SlabMatmul {
    pub fn new(api: Arc<GraphApi>, cc: u32) -> F16SlabMatmul {
        F16SlabMatmul { api, cc, disabled: AtomicBool::new(false), cache: Mutex::new(SlabCache::default()) }
    }

    pub fn is_available(&self) -> bool {
        !self.disabled.load(Ordering::Relaxed) && is_available(self.cc)
    }

    /// Runs the two-pass slab when feasible, returning `Ok(false)` (and latching disabled on
    /// init/alloc/smem-optin errors) so callers fall back cleanly to `F16MmaMatmul`.
    ///
    /// # Safety
    /// Device pointers must be valid and properly sized.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn try_gemm_f16(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: DevPtr,
        x_f16: DevPtr,
        y: DevPtr,
        rows: usize,
        cols: usize,
        n: usize,
    ) -> Result<bool, String> {
        if !self.is_available() || !supports(ty) {
            return Ok(false);
        }
        let (bs, be) = match ptx::kernel(ty).map(|k| (k.bs, k.be)).or_else(|| ptx::iq_geom(ty)) {
            Some((bs, be)) if cols > 0 && cols % 32 == 0 && cols % be == 0 && (!needs_cols_256(ty) || cols % 256 == 0) => (bs, be),
            _ => return Ok(false),
        };
        let use_64 = matches!(ty, GgmlType::Q4K) || (matches!(ty, GgmlType::Q8_0) && n < 256) || n < 128;
        // Zero-Pass-1 fast path for F16 weights: feed `w` straight into Pass 2 without touching the slab.
        if matches!(ty, GgmlType::F16) {
            let (gemm_fn, smem_bytes, tile_n) = if use_64 {
                match self.ensure_gemm_64() {
                    Ok(f) => (f, SMEM_BYTES_64, 64usize),
                    Err(_) => {
                        self.disabled.store(true, Ordering::Relaxed);
                        return Ok(false);
                    }
                }
            } else {
                match self.ensure_gemm_128() {
                    Ok(f) => (f, SMEM_BYTES, 128usize),
                    Err(_) => {
                        self.disabled.store(true, Ordering::Relaxed);
                        return Ok(false);
                    }
                }
            };
            let (mut ap, mut bp, mut yp) = (w, x_f16, y);
            let (mut rows_u, mut cols_u, mut n_u, mut ldy_u) = (rows as u32, cols as u32, n as u32, rows as u32);
            let mut mm_params: [*mut c_void; 7] = [
                std::ptr::from_mut(&mut ap).cast(),
                std::ptr::from_mut(&mut bp).cast(),
                std::ptr::from_mut(&mut yp).cast(),
                std::ptr::from_mut(&mut rows_u).cast(),
                std::ptr::from_mut(&mut cols_u).cast(),
                std::ptr::from_mut(&mut n_u).cast(),
                std::ptr::from_mut(&mut ldy_u).cast(),
            ];
            let gx = rows.div_ceil(128) as u32;
            let gy = n.div_ceil(tile_n) as u32;
            if (self.api.launch)(gemm_fn, gx, gy, 1, 256, 1, 1, smem_bytes, stream.raw(), mm_params.as_mut_ptr(), std::ptr::null_mut()) != 0
            {
                return Err("gemm_f16_cpasync F16 launch failed".into());
            }
            return Ok(true);
        }
        if slab_rows(rows, cols) == 0 {
            return Ok(false);
        }
        let (slab, dq_fn, gemm_fn) = match self.ensure_ready(ty) {
            Ok(ready) => ready,
            Err(_) => {
                self.disabled.store(true, Ordering::Relaxed);
                return Ok(false);
            }
        };
        let (gemm_fn, smem_bytes, tile_n) = if use_64 {
            match self.ensure_gemm_64() {
                Ok(f) => (f, SMEM_BYTES_64, 64usize),
                Err(_) => {
                    self.disabled.store(true, Ordering::Relaxed);
                    return Ok(false);
                }
            }
        } else {
            (gemm_fn, SMEM_BYTES, 128usize)
        };
        self.launch_slabs(stream, ty, bs, be, slab, dq_fn, gemm_fn, smem_bytes, tile_n, w, x_f16, y, rows, cols, n)?;
        Ok(true)
    }

    unsafe fn ensure_gemm_128(&self) -> Result<*mut c_void, String> {
        let mut st = self.cache.lock().map_err(|_| "f16 slab cache poisoned".to_string())?;
        if let Some(f) = st.gemm_fn {
            return Ok(f);
        }
        let f = load_entry(&self.api, &ptx_gemm_f16_cpasync(), "gemm_f16_cpasync")?;
        if (self.api.func_set_attr)(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, SMEM_BYTES as i32) != 0 {
            return Err(format!("cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES={SMEM_BYTES}) failed for gemm_f16_cpasync"));
        }
        let _ = (self.api.func_set_attr)(f, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
        st.gemm_fn = Some(f);
        Ok(f)
    }

    unsafe fn ensure_ready(&self, ty: GgmlType) -> Result<(DevPtr, *mut c_void, *mut c_void), String> {
        let mut st = self.cache.lock().map_err(|_| "f16 slab cache poisoned".to_string())?;
        let slab = if let Some(p) = st.slab {
            p
        } else {
            let mut p: DevPtr = 0;
            if (self.api.mem_alloc)(&mut p, SLAB_BYTES) != 0 {
                return Err(format!("cuMemAlloc_v2({SLAB_BYTES}) failed for f16 slab"));
            }
            infer_core::hardware::device_took(SLAB_BYTES as u64);
            st.slab = Some(p);
            p
        };
        let dq_fn = if let Some(f) = st.dequant_fns.get(&ty) {
            *f
        } else {
            let (src, entry) = match ty {
                GgmlType::Q4K => (ptx_dequant_q4k_f16(), "dequant_q4k_f16"),
                GgmlType::Q5K => (ptx_dequant_q5k_f16(), "dequant_q5k_f16"),
                GgmlType::Q6K => (ptx_dequant_q6k_f16(), "dequant_q6k_f16"),
                GgmlType::Q8_0 => (ptx_dequant_q8_0_f16(), "dequant_q8_0_f16"),
                GgmlType::Q4_0 => (ptx_dequant_q4_0_f16(), "dequant_q4_0_f16"),
                GgmlType::Q4_1 => (ptx_dequant_q4_1_f16(), "dequant_q4_1_f16"),
                GgmlType::Q5_0 => (ptx_dequant_q5_0_f16(), "dequant_q5_0_f16"),
                GgmlType::Q5_1 => (ptx_dequant_q5_1_f16(), "dequant_q5_1_f16"),
                GgmlType::Bf16 => (ptx_dequant_bf16_f16(), "dequant_bf16_f16"),
                _ => ptx_dequant_iq_f16(ty).ok_or_else(|| format!("no f16 slab dequant kernel for {ty:?}"))?,
            };
            if ptx::is_iq_lut_type(ty) && st.iq_lut.is_none() {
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
                st.iq_lut = Some(p);
            }
            let f = load_entry(&self.api, &src, entry)?;
            st.dequant_fns.insert(ty, f);
            f
        };
        let gemm_fn = if let Some(f) = st.gemm_fn {
            f
        } else {
            let f = load_entry(&self.api, &ptx_gemm_f16_cpasync(), "gemm_f16_cpasync")?;
            if (self.api.func_set_attr)(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, SMEM_BYTES as i32) != 0 {
                return Err(format!("cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES={SMEM_BYTES}) failed for gemm_f16_cpasync"));
            }
            let _ = (self.api.func_set_attr)(f, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
            st.gemm_fn = Some(f);
            f
        };
        Ok((slab, dq_fn, gemm_fn))
    }

    unsafe fn ensure_gemm_64(&self) -> Result<*mut c_void, String> {
        let mut st = self.cache.lock().map_err(|_| "f16 slab cache poisoned".to_string())?;
        if let Some(f) = st.gemm_fn_64 {
            return Ok(f);
        }
        let f = load_entry(&self.api, &ptx_gemm_f16_cpasync_64(), "gemm_f16_cpasync_64")?;
        if (self.api.func_set_attr)(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, SMEM_BYTES_64 as i32) != 0 {
            return Err(format!("cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES={SMEM_BYTES_64}) failed for gemm_f16_cpasync_64"));
        }
        let _ = (self.api.func_set_attr)(f, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
        st.gemm_fn_64 = Some(f);
        Ok(f)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_slab_f16_64(
        &self,
        stream: &Stream,
        slab: DevPtr,
        x_f16: DevPtr,
        y_row0: DevPtr,
        slab_r: usize,
        cols: usize,
        n: usize,
        ldy: usize,
    ) -> Result<(), String> {
        let gemm_fn = self.ensure_gemm_64()?;
        let (mut ap, mut bp, mut yp) = (slab, x_f16, y_row0);
        let (mut rows_u, mut cols_u, mut n_u, mut ldy_u) = (slab_r as u32, cols as u32, n as u32, ldy as u32);
        let mut params: [*mut c_void; 7] = [
            std::ptr::from_mut(&mut ap).cast(),
            std::ptr::from_mut(&mut bp).cast(),
            std::ptr::from_mut(&mut yp).cast(),
            std::ptr::from_mut(&mut rows_u).cast(),
            std::ptr::from_mut(&mut cols_u).cast(),
            std::ptr::from_mut(&mut n_u).cast(),
            std::ptr::from_mut(&mut ldy_u).cast(),
        ];
        let gx = slab_r.div_ceil(128) as u32;
        let gy = n.div_ceil(64) as u32;
        if (self.api.launch)(gemm_fn, gx, gy, 1, 256, 1, 1, SMEM_BYTES_64, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("gemm_f16_cpasync_64 launch failed".into());
        }
        Ok(())
    }

    /// Runs Pass 1 alone on `slab_r` rows starting at `w_slab`.
    ///
    /// # Safety
    /// Device pointers must be valid and properly sized.
    #[cfg(test)]
    pub unsafe fn dequant_slab(&self, stream: &Stream, ty: GgmlType, w_slab: DevPtr, slab_r: usize, cols: usize) -> Result<DevPtr, String> {
        let (slab, dq_fn, _) = self.ensure_ready(ty)?;
        let (total_units, grid) = dequant_launch_dims(ty, slab_r, cols);
        let (mut wp, mut dp, mut sb_u) = (w_slab, slab, total_units);
        let mut params: [*mut c_void; 3] =
            [std::ptr::from_mut(&mut wp).cast(), std::ptr::from_mut(&mut dp).cast(), std::ptr::from_mut(&mut sb_u).cast()];
        if (self.api.launch)(dq_fn, grid, 1, 1, 128, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err(format!("dequant slab launch failed for {ty:?}"));
        }
        Ok(slab)
    }

    /// Runs Pass 2 alone on a pre-dequantized `slab` (`[slab_r, cols]` `f16`).
    ///
    /// # Safety
    /// Device pointers must be valid and properly sized.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_slab_f16(
        &self,
        stream: &Stream,
        slab: DevPtr,
        x_f16: DevPtr,
        y_row0: DevPtr,
        slab_r: usize,
        cols: usize,
        n: usize,
        ldy: usize,
    ) -> Result<(), String> {
        let (_, _, gemm_fn) = self.ensure_ready(GgmlType::Q4K)?;
        let (mut ap, mut bp, mut yp) = (slab, x_f16, y_row0);
        let (mut rows_u, mut cols_u, mut n_u, mut ldy_u) = (slab_r as u32, cols as u32, n as u32, ldy as u32);
        let mut params: [*mut c_void; 7] = [
            std::ptr::from_mut(&mut ap).cast(),
            std::ptr::from_mut(&mut bp).cast(),
            std::ptr::from_mut(&mut yp).cast(),
            std::ptr::from_mut(&mut rows_u).cast(),
            std::ptr::from_mut(&mut cols_u).cast(),
            std::ptr::from_mut(&mut n_u).cast(),
            std::ptr::from_mut(&mut ldy_u).cast(),
        ];
        let gx = slab_r.div_ceil(128) as u32;
        let gy = n.div_ceil(128) as u32;
        if (self.api.launch)(gemm_fn, gx, gy, 1, 256, 1, 1, SMEM_BYTES, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("gemm_f16_cpasync launch failed".into());
        }
        Ok(())
    }

    /// Two-pass L2-resident FP16 slab GEMM: loops over `<= 16 MiB` row slabs of `w`.
    ///
    /// # Safety
    /// Device pointers must be valid and properly sized.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f16(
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
        if !self.is_available() {
            return Err(format!("sm_80 f16 slab requires compute capability >= 8.0 (got {})", self.cc));
        }
        if rows == 0 || cols == 0 || n == 0 {
            return Ok(());
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported weight type {ty:?}"))?;
        if !supports(ty) {
            return Err(format!("no sm_80 f16 slab kernel for {ty:?}"));
        }
        if cols % k.be != 0 || cols % 32 != 0 || (needs_cols_256(ty) && cols % 256 != 0) {
            return Err(format!("cols {cols} not divisible by block size {}", k.be));
        }
        if matches!(ty, GgmlType::F16) {
            let _ = self.try_gemm_f16(stream, ty, w, x_f16, y, rows, cols, n)?;
            return Ok(());
        }
        let (slab, dq_fn, gemm_fn) = self.ensure_ready(ty)?;
        let (gemm_fn, smem_bytes, tile_n) =
            if matches!(ty, GgmlType::Q4K) { (self.ensure_gemm_64()?, SMEM_BYTES_64, 64usize) } else { (gemm_fn, SMEM_BYTES, 128usize) };
        self.launch_slabs(stream, ty, k.bs, k.be, slab, dq_fn, gemm_fn, smem_bytes, tile_n, w, x_f16, y, rows, cols, n)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_slabs(
        &self,
        stream: &Stream,
        ty: GgmlType,
        bs: usize,
        be: usize,
        slab: DevPtr,
        dq_fn: *mut c_void,
        gemm_fn: *mut c_void,
        smem_bytes: u32,
        tile_n: usize,
        w: DevPtr,
        x_f16: DevPtr,
        y: DevPtr,
        rows: usize,
        cols: usize,
        n: usize,
    ) -> Result<(), String> {
        let row_bytes = (cols / be) * bs;
        let m_slab = slab_rows(rows, cols);
        if m_slab == 0 {
            return Err(format!("cols {cols} exceeds f16 slab size ({SLAB_BYTES} B)"));
        }
        let iq_lut = if ptx::is_iq_lut_type(ty) {
            self.cache.lock().map_err(|_| "f16 slab cache poisoned".to_string())?.iq_lut.unwrap_or(0)
        } else {
            0
        };
        let mut row0 = 0usize;
        while row0 < rows {
            let slab_r = (rows - row0).min(m_slab);
            let w_ptr = w + (row0 * row_bytes) as u64;
            let (total_units, dq_grid) = dequant_launch_dims(ty, slab_r, cols);
            let (mut wp, mut dp, mut sb_u, mut lut_p) = (w_ptr, slab, total_units, iq_lut);
            let mut dq_params: [*mut c_void; 4] = [
                std::ptr::from_mut(&mut wp).cast(),
                std::ptr::from_mut(&mut dp).cast(),
                std::ptr::from_mut(&mut sb_u).cast(),
                std::ptr::from_mut(&mut lut_p).cast(),
            ];
            if (self.api.launch)(dq_fn, dq_grid, 1, 1, 128, 1, 1, 0, stream.raw(), dq_params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
                return Err(format!("dequant slab launch failed for {ty:?}"));
            }
            let y_ptr = y + (row0 * 4) as u64;
            let (mut ap, mut bp, mut yp) = (slab, x_f16, y_ptr);
            let (mut rows_u, mut cols_u, mut n_u, mut ldy_u) = (slab_r as u32, cols as u32, n as u32, rows as u32);
            let mut mm_params: [*mut c_void; 7] = [
                std::ptr::from_mut(&mut ap).cast(),
                std::ptr::from_mut(&mut bp).cast(),
                std::ptr::from_mut(&mut yp).cast(),
                std::ptr::from_mut(&mut rows_u).cast(),
                std::ptr::from_mut(&mut cols_u).cast(),
                std::ptr::from_mut(&mut n_u).cast(),
                std::ptr::from_mut(&mut ldy_u).cast(),
            ];
            let gx = slab_r.div_ceil(128) as u32;
            let gy = n.div_ceil(tile_n) as u32;
            if (self.api.launch)(gemm_fn, gx, gy, 1, 256, 1, 1, smem_bytes, stream.raw(), mm_params.as_mut_ptr(), std::ptr::null_mut()) != 0
            {
                return Err("gemm_f16_cpasync launch failed".into());
            }
            row0 += slab_r;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::buf::DevPool;
    use super::super::super::matmul_f16_mma::F16MmaMatmul;
    use super::*;
    use infer_core::quant::dequantize_row;
    use std::time::Instant;

    #[test]
    fn f16_slab_ptx_and_sizing_are_well_formed() {
        assert_eq!(slab_rows(4096, 2048), 4096);
        assert_eq!(slab_rows(8192, 2048), 4096);
        assert_eq!(slab_rows(2048, 8192), 1024);
        assert_eq!(slab_rows(128_256, 2048), 4096);
        assert_eq!(slab_rows(100, 256), 100);
        assert_eq!(slab_rows(16, (SLAB_BYTES / 2) + 1), 0);
        const {
            assert!(SMEM_BYTES == 32_768);
            assert!(SMEM_BYTES_64 == 24_576);
        }
        for src in [
            ptx_dequant_q4k_f16(),
            ptx_dequant_q5k_f16(),
            ptx_dequant_q6k_f16(),
            ptx_dequant_q8_0_f16(),
            ptx_dequant_q4_0_f16(),
            ptx_dequant_q4_1_f16(),
            ptx_dequant_q5_0_f16(),
            ptx_dequant_q5_1_f16(),
            ptx_dequant_bf16_f16(),
            ptx_gemm_f16_cpasync(),
            ptx_gemm_f16_cpasync_64(),
        ] {
            assert!(src.contains(".version 7.0"));
            assert!(src.contains(".target sm_80"));
            assert!(!src.contains("{{"));
            assert!(!src.contains("}}"));
            let opens = src.bytes().filter(|&b| b == b'{').count();
            let closes = src.bytes().filter(|&b| b == b'}').count();
            assert_eq!(opens, closes, "unbalanced braces");
            for line in src.lines() {
                let t = line.trim();
                if let Some(rest) = t.strip_prefix("mad.").or_else(|| t.strip_prefix("add.")).or_else(|| t.strip_prefix("mul.")) {
                    assert!(!rest.contains("%tid.") && !rest.contains("%ctaid.") && !rest.contains("%ntid."), "special reg in {t}");
                }
            }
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

    fn f16_round(v: f32) -> f32 {
        let bits = v.to_bits();
        let s = (bits >> 31) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = bits & 0x7FFFFF;
        let h: u16 = if exp <= 0 {
            s << 15
        } else if exp >= 31 {
            (s << 15) | 0x7C00
        } else {
            let shift = 13;
            let round_bit = 1u32 << (shift - 1);
            let sticky = mant & (round_bit - 1);
            let mut hm = mant >> shift;
            if (mant & round_bit) != 0 && (sticky != 0 || (hm & 1) != 0) {
                hm += 1;
            }
            let (e, m) = if hm == 1024 { (exp + 1, 0) } else { (exp, hm) };
            if e >= 31 {
                (s << 15) | 0x7C00
            } else {
                (s << 15) | ((e as u16) << 10) | (m as u16)
            }
        };
        let hs = ((h >> 15) as u32) << 31;
        let he = ((h >> 10) & 0x1F) as i32;
        let hm = (h & 0x3FF) as u32;
        if he == 0 {
            f32::from_bits(hs)
        } else if he == 31 {
            f32::from_bits(hs | 0x7F80_0000 | (hm << 13))
        } else {
            f32::from_bits(hs | (((he + 112) as u32) << 23) | (hm << 13))
        }
    }

    #[test]
    fn cuda_gpu_f16_slab_matches_cpu_and_benches() {
        let _gpu = crate::gpu_test_lock();
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
        // SAFETY: driver calls on ordinal 0; pool/stream/slab dropped before ctx destroy.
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
                eprintln!("compute capability {cc} < 80, skipping f16 slab test");
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 1024 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let slabm = F16SlabMatmul::new(api.clone(), cc);
                let fused = F16MmaMatmul::new(api.clone(), cc);
                let mut seed = 919u64;

                // 1) Parity for Q4_K, Q6_K, and Q8_0 including odd rows/n and multi-slab.
                for ty in [GgmlType::Q4K, GgmlType::Q6K, GgmlType::Q8_0] {
                    let k = ptx::kernel(ty).unwrap();
                    for (rows, cols, n) in [(100usize, 256usize, 65usize), (200, 512, 130), (2048, 2048, 256), (4200, 2048, 129)] {
                        let rb = cols / k.be * k.bs;
                        let mut w: Vec<u8> = (0..rows * rb).map(|_| lcg(&mut seed) as u8).collect();
                        for r in 0..rows {
                            for b in 0..cols / k.be {
                                let offs: &[usize] = match ty {
                                    GgmlType::Q4K => &[0, 2],
                                    GgmlType::Q6K => &[208],
                                    GgmlType::Q8_0 => &[0],
                                    _ => &[],
                                };
                                for &o in offs {
                                    let h = 0x2800u16 + (lcg(&mut seed) % 0x0600) as u16;
                                    let at = r * rb + b * k.bs + o;
                                    w[at..at + 2].copy_from_slice(&h.to_le_bytes());
                                }
                            }
                        }
                        let x: Vec<f32> = (0..n * cols).map(|_| (lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect();
                        let dw = pool.alloc(w.len()).unwrap();
                        let dx = pool.alloc(x.len() * 4).unwrap();
                        let dx16 = pool.alloc(x.len() * 2).unwrap();
                        let dy = pool.alloc(n * rows * 4).unwrap();
                        stream.htod_async(dw, &w).unwrap();
                        stream.htod_async(dx, f32_bytes(&x)).unwrap();
                        fused.cast_f32_to_f16(&stream, dx, dx16, n * cols).unwrap();
                        slabm.gemm_f16(&stream, ty, dw, dx16, dy, rows, cols, n).unwrap();
                        let mut got = vec![0f32; n * rows];
                        stream.dtoh_async(f32_bytes_mut(&mut got), dy).unwrap();
                        stream.sync().unwrap();

                        let mut wf = vec![0f32; cols];
                        let row_picks = if rows > 4096 {
                            [0usize, 127, 4095, 4096, 4150, rows - 1]
                        } else if rows > 128 {
                            [0, 31, 63, 127, 128, rows - 1]
                        } else {
                            [0, 15, 31, 63, 64, rows - 1]
                        };
                        for t in [0usize, n / 2, n - 1] {
                            for r in row_picks {
                                dequantize_row(ty, &w[r * rb..(r + 1) * rb], &mut wf);
                                let want_f16: f64 =
                                    wf.iter().zip(&x[t * cols..]).map(|(a, b)| f16_round(*a) as f64 * f16_round(*b) as f64).sum();
                                let abs_sum: f64 = wf.iter().zip(&x[t * cols..]).map(|(a, b)| a.abs() as f64 * b.abs() as f64).sum();
                                let g = got[t * rows + r] as f64;
                                assert!(
                                    (g - want_f16).abs() < 2e-3 * (1.0 + abs_sum),
                                    "slab {ty:?} rows={rows} cols={cols} n={n} t={t} r={r}: gpu {g} f16_ref {want_f16} abs_sum {abs_sum}"
                                );
                            }
                        }
                        pool.reset();
                    }
                }

                let (_, _, f128) = slabm.ensure_ready(GgmlType::Q6K).unwrap();
                let f64 = slabm.ensure_gemm_64().unwrap();
                if let Ok(lib) = libloading::Library::new(if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" }) {
                    if let Ok(func_get_attr) = lib.get::<unsafe extern "C" fn(*mut i32, i32, *mut c_void) -> i32>(b"cuFuncGetAttribute\0") {
                        for (lbl, f) in [("xor_128", f128), ("xor_64", f64)] {
                            let (mut nr, mut lb, mut mt) = (0, 0, 0);
                            func_get_attr(&mut nr, 4, f);
                            func_get_attr(&mut lb, 2, f);
                            func_get_attr(&mut mt, 0, f);
                            eprintln!("ATTR {lbl}: num_regs={nr} local_bytes={lb} max_thr={mt}");
                        }
                    }
                }
                // 2) Paired micro-bench: #256 fused vs Pass1 alone vs Pass2 alone vs Pass1+Pass2 combined.
                fn bench<F: FnMut()>(stream: &Stream, mut f: F, iters: usize) -> f64 {
                    for _ in 0..3 {
                        f();
                    }
                    // SAFETY: stream valid on current context.
                    unsafe {
                        stream.sync().unwrap();
                    }
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        f();
                    }
                    // SAFETY: stream valid on current context.
                    unsafe {
                        stream.sync().unwrap();
                    }
                    t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
                }

                for (ty, shapes) in [
                    (
                        GgmlType::Q4K,
                        vec![
                            (2048usize, 2048usize, 128usize, 60usize),
                            (2048, 2048, 256, 60),
                            (2048, 2048, 512, 60),
                            (4096, 2048, 512, 40),
                            (8192, 2048, 512, 25),
                            (4096, 2048, 1024, 25),
                            (8192, 2048, 1024, 15),
                        ],
                    ),
                    (
                        GgmlType::Q6K,
                        vec![
                            (2048usize, 2048usize, 128usize, 60usize),
                            (2048, 8192, 128, 30),
                            (2048, 2048, 512, 40),
                            (2048, 8192, 512, 20),
                            (128_256, 2048, 512, 5),
                            (2048, 8192, 1024, 10),
                            (128_256, 2048, 1024, 3),
                        ],
                    ),
                ] {
                    let k = ptx::kernel(ty).unwrap();
                    for (rows, cols, n, iters) in shapes {
                        let rb = cols / k.be * k.bs;
                        let dw = pool.alloc(rows * rb).unwrap();
                        let dx = pool.alloc(n * cols * 4).unwrap();
                        let dx16 = pool.alloc(n * cols * 2).unwrap();
                        let dy = pool.alloc(n * rows * 4).unwrap();
                        let x = vec![0.1f32; n * cols];
                        stream.htod_async(dx, f32_bytes(&x)).unwrap();
                        fused.cast_f32_to_f16(&stream, dx, dx16, n * cols).unwrap();
                        let flops = 2.0 * rows as f64 * cols as f64 * n as f64;

                        let sr = slab_rows(rows, cols);
                        let p1_bytes_r = (sr * rb) as f64;
                        let p1_ms = bench(
                            &stream,
                            || {
                                let _ = slabm.dequant_slab(&stream, ty, dw, sr, cols).unwrap();
                            },
                            iters,
                        );
                        let slab_ptr = slabm.dequant_slab(&stream, ty, dw, sr, cols).unwrap();
                        let p2_ms = bench(
                            &stream,
                            || {
                                slabm.gemm_slab_f16(&stream, slab_ptr, dx16, dy, sr, cols, n, rows).unwrap();
                            },
                            iters,
                        );
                        let p2_64_ms = bench(
                            &stream,
                            || {
                                slabm.gemm_slab_f16_64(&stream, slab_ptr, dx16, dy, sr, cols, n, rows).unwrap();
                            },
                            iters,
                        );
                        let p12_ms = bench(
                            &stream,
                            || {
                                slabm.gemm_f16(&stream, ty, dw, dx16, dy, rows, cols, n).unwrap();
                            },
                            iters,
                        );
                        let fused_ms = bench(
                            &stream,
                            || {
                                if ty == GgmlType::Q6K && n >= 128 {
                                    fused.gemm_f16(&stream, ty, dw, dx16, dy, rows, cols, n).unwrap();
                                } else {
                                    fused.gemm_f16_64(&stream, ty, dw, dx16, dy, rows, cols, n).unwrap();
                                }
                            },
                            iters,
                        );
                        let p2_flops = 2.0 * sr as f64 * cols as f64 * n as f64;
                        eprintln!(
                            "slab {ty:?} {rows}x{cols} n={n} (sr={sr}): fused={:.2}TF | p1={:.3}ms ({:.0}GB/s) | p2_128={:.2}TF | p2_64={:.2}TF | p1+p2={:.2}TF ({:.2}x)",
                            flops / (fused_ms * 1e9),
                            p1_ms,
                            p1_bytes_r / (p1_ms * 1e6),
                            p2_flops / (p2_ms * 1e9),
                            p2_flops / (p2_64_ms * 1e9),
                            flops / (p12_ms * 1e9),
                            fused_ms / p12_ms,
                        );
                        pool.reset();
                    }
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn cuda_gpu_f16_slab_multi_quant_k32_matches_cpu() {
        let _gpu = crate::gpu_test_lock();
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
        // SAFETY: driver calls on ordinal 0; pool/stream/slab dropped before ctx destroy.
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
                eprintln!("compute capability {cc} < 80, skipping multi-quant slab test");
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 512 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let slabm = F16SlabMatmul::new(api.clone(), cc);
                let fused = F16MmaMatmul::new(api.clone(), cc);
                let mut seed = 0xCAFE_BABEu64;
                for ty in [GgmlType::Q5_0, GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q5_1, GgmlType::Q5K, GgmlType::F16, GgmlType::Bf16] {
                    let k = ptx::kernel(ty).unwrap();
                    let cols_list: &[usize] = if needs_cols_256(ty) { &[256, 2048] } else { &[256, 576, 2048] };
                    for &cols in cols_list {
                        let (rows, n) = (133usize, 65usize);
                        let rb = cols / k.be * k.bs;
                        let mut w: Vec<u8> = (0..rows * rb).map(|_| lcg(&mut seed) as u8).collect();
                        for r in 0..rows {
                            match ty {
                                GgmlType::F16 => {
                                    for c in 0..cols {
                                        let h = 0x2800u16 + (lcg(&mut seed) % 0x0A00) as u16;
                                        let sgn = ((lcg(&mut seed) & 1) as u16) << 15;
                                        let at = r * rb + c * 2;
                                        w[at..at + 2].copy_from_slice(&(h | sgn).to_le_bytes());
                                    }
                                }
                                GgmlType::Bf16 => {
                                    for c in 0..cols {
                                        let bf = 0x3C00u16 + (lcg(&mut seed) % 0x0400) as u16;
                                        let sgn = ((lcg(&mut seed) & 1) as u16) << 15;
                                        let at = r * rb + c * 2;
                                        w[at..at + 2].copy_from_slice(&(bf | sgn).to_le_bytes());
                                    }
                                }
                                _ => {
                                    let offs: &[usize] = match ty {
                                        GgmlType::Q4_0 | GgmlType::Q5_0 => &[0],
                                        GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q5K => &[0, 2],
                                        _ => &[],
                                    };
                                    for b in 0..cols / k.be {
                                        for &o in offs {
                                            let h = 0x2800u16 + (lcg(&mut seed) % 0x0600) as u16;
                                            let at = r * rb + b * k.bs + o;
                                            w[at..at + 2].copy_from_slice(&h.to_le_bytes());
                                        }
                                    }
                                }
                            }
                        }
                        let x: Vec<f32> = (0..n * cols).map(|_| (lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect();
                        let dw = pool.alloc(w.len()).unwrap();
                        let dx = pool.alloc(x.len() * 4).unwrap();
                        let dx16 = pool.alloc(x.len() * 2).unwrap();
                        let dy = pool.alloc(n * rows * 4).unwrap();
                        stream.htod_async(dw, &w).unwrap();
                        stream.htod_async(dx, f32_bytes(&x)).unwrap();
                        fused.cast_f32_to_f16(&stream, dx, dx16, n * cols).unwrap();
                        let ran = slabm.try_gemm_f16(&stream, ty, dw, dx16, dy, rows, cols, n).unwrap();
                        assert!(ran, "{ty:?} cols={cols} should run via slab/F16");
                        let mut got = vec![0f32; n * rows];
                        stream.dtoh_async(f32_bytes_mut(&mut got), dy).unwrap();
                        stream.sync().unwrap();

                        let mut wf = vec![0f32; cols];
                        for t in [0usize, n / 2, n - 1] {
                            for r in [0usize, 15, 63, 127, 128, rows - 1] {
                                dequantize_row(ty, &w[r * rb..(r + 1) * rb], &mut wf);
                                let want: f64 =
                                    wf.iter().zip(&x[t * cols..]).map(|(a, b)| f16_round(*a) as f64 * f16_round(*b) as f64).sum();
                                let abs_sum: f64 = wf.iter().zip(&x[t * cols..]).map(|(a, b)| a.abs() as f64 * b.abs() as f64).sum();
                                let g = got[t * rows + r] as f64;
                                assert!(
                                    (g - want).abs() < 2e-3 * (1.0 + abs_sum),
                                    "multi-slab {ty:?} cols={cols} t={t} r={r}: gpu {g} ref {want} abs_sum {abs_sum}"
                                );
                            }
                        }
                        pool.reset();
                    }
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn cuda_gpu_iq_dequant_f16_matches_cpu() {
        let Ok(api) = GraphApi::load() else {
            eprintln!("no CUDA driver, skipping");
            return;
        };
        let api = Arc::new(api);
        // SAFETY: driver calls on ordinal 0; pool/stream/slab dropped before ctx destroy.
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
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 64 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let slabm = F16SlabMatmul::new(api.clone(), cc);
                let mut seed = 0x1337_C0DEu64;
                for ty in
                    [GgmlType::Iq4Xs, GgmlType::Iq2Xxs, GgmlType::Iq2Xs, GgmlType::Iq2S, GgmlType::Iq3Xxs, GgmlType::Iq3S, GgmlType::Iq1M]
                {
                    let (bs, be) = ptx::iq_geom(ty).unwrap();
                    let (slab, dq_fn, _) = slabm.ensure_ready(ty).unwrap();
                    let iq_lut = slabm.cache.lock().unwrap().iq_lut.unwrap();
                    for cols in [256usize, 512, 2048] {
                        let rows = 13usize; // odd rows
                        let sbs = (rows * (cols / be)) as u32;
                        let rb = (cols / be) * bs;
                        let mut w: Vec<u8> = (0..rows * rb).map(|_| lcg(&mut seed) as u8).collect();
                        // Row 0: all-zero edge block check.
                        w[0..rb].fill(0);
                        // Keep f16 scales finite & well-scaled for non-zero rows.
                        for r in 1..rows {
                            for b in 0..cols / be {
                                let at = r * rb + b * bs;
                                if matches!(ty, GgmlType::Iq1M) {
                                    // Put exponent 0x3800 (~0.5) into top nibbles of sc[0..4] (at+48..at+56).
                                    for (i, nib) in [0x0000u16, 0x0000, 0x8000, 0x3000].into_iter().enumerate() {
                                        let o = at + 48 + i * 2;
                                        let cur = u16::from_le_bytes([w[o], w[o + 1]]) & 0x0FFF;
                                        w[o..o + 2].copy_from_slice(&(cur | nib).to_le_bytes());
                                    }
                                } else {
                                    let h = 0x2800u16 + (lcg(&mut seed) % 0x0600) as u16;
                                    w[at..at + 2].copy_from_slice(&h.to_le_bytes());
                                }
                            }
                        }
                        let dw = pool.alloc(w.len()).unwrap();
                        stream.htod_async(dw, &w).unwrap();
                        let grid = sbs.div_ceil(4);
                        let (mut wp, mut dp, mut sb_u, mut lp) = (dw, slab, sbs, iq_lut);
                        let mut params: [*mut c_void; 4] = [
                            std::ptr::from_mut(&mut wp).cast(),
                            std::ptr::from_mut(&mut dp).cast(),
                            std::ptr::from_mut(&mut sb_u).cast(),
                            std::ptr::from_mut(&mut lp).cast(),
                        ];
                        assert_eq!(
                            (api.launch)(dq_fn, grid, 1, 1, 128, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()),
                            0
                        );
                        let mut raw = vec![0u8; rows * cols * 2];
                        stream.dtoh_async(&mut raw, slab).unwrap();
                        stream.sync().unwrap();
                        let mut wf = vec![0f32; cols];
                        for r in 0..rows {
                            dequantize_row(ty, &w[r * rb..(r + 1) * rb], &mut wf);
                            for (c, &want) in wf.iter().enumerate().take(cols) {
                                let i = r * cols + c;
                                let h = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                                let hs = ((h >> 15) as u32) << 31;
                                let he = ((h >> 10) & 0x1F) as i32;
                                let hm = (h & 0x3FF) as u32;
                                let got = if he == 0 {
                                    f32::from_bits(hs)
                                } else if he == 31 {
                                    f32::from_bits(hs | 0x7F80_0000 | (hm << 13))
                                } else {
                                    f32::from_bits(hs | (((he + 112) as u32) << 23) | (hm << 13))
                                };
                                let tol = 1e-3 * (1.0 + want.abs());
                                assert!(
                                    (got - want).abs() <= tol,
                                    "iq dequant {ty:?} cols={cols} r={r} c={c}: got={got} want={want} tol={tol}"
                                );
                            }
                        }
                        pool.reset();
                    }
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }
}
