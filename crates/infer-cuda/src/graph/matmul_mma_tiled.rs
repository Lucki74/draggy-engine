//! Multi-warp shared-memory `sm_80`+ INT8 Tensor Core GEMM (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`).
//! Uses 4 warps/CTA (`128` threads) computing a `64x32` output tile for `Q4_K` weights paired with
//! 40-byte `Q8_1` activation blocks. Each warp holds `16x32` (`4` `m16n8k32` tiles along N), reusing
//! each staged weight nibble across `32` tokens and each staged `Q8_1` activation across `64` rows.

use super::buf::{DevPtr, GraphApi, Stream};
use crate::ptx;
use infer_core::quant::GgmlType;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

/// Minimum compute capability (`major * 10 + minor`) required for `m16n8k32.s8.s8`.
pub const MIN_CC: u32 = 80;
/// Output rows per CTA (`4` warps * `16` rows/warp).
pub const TILE_M: usize = 64;
/// Output tokens per CTA (`4` `m16n8k32` tiles/warp * `8` tokens/tile).
pub const TILE_N: usize = 32;
/// Dynamic shared memory bytes:
/// `A[64x32]` (2048) + `B[32x32]` (1024) + `DW[64]` (256) + `MW[64]` (256) + `DX[32]` (128) + `SX[32]` (128).
pub const SMEM_BYTES: u32 = 3840;

const SMEM_B_OFF: usize = 2048;
const SMEM_DW_OFF: usize = 3072;
const SMEM_MW_OFF: usize = 3328;
const SMEM_DX_OFF: usize = 3584;
const SMEM_SX_OFF: usize = 3712;

/// Returns `true` when `ty` has a tiled shared-memory `sm_80` INT8 `mma.sync` kernel.
pub fn supports(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4K | GgmlType::Q6K)
}

/// Returns `true` when `cc` (`major * 10 + minor`) supports `sm_80` `mma.sync.m16n8k32.s8.s8`.
pub fn is_available(cc: u32) -> bool {
    cc >= MIN_CC && std::env::var_os("DRAGGY_CUDA_NO_MMA").is_none() && std::env::var_os("DRAGGY_CUDA_NO_MMA_TILED").is_none()
}

/// Generates the PTX 7.0 (`sm_80`) `64x32` shared-memory tiled GEMM kernel for `Q4_K` or `Q6_K`.
pub fn ptx_module(ty: GgmlType) -> Option<String> {
    match ty {
        GgmlType::Q4K => Some(build_ptx_q4k_tiled()),
        GgmlType::Q6K => Some(build_ptx_q6k_tiled()),
        _ => None,
    }
}

fn build_ptx_q4k_tiled() -> String {
    let mut s = String::with_capacity(8192);
    s.push_str(
        r#".version 7.0
.target sm_80
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry mm_mma_tiled(
    .param .u64 pw,
    .param .u64 pq8,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u32 pn
)
{
    .reg .pred %p<8>;
    .reg .b16 %h<4>;
    .reg .b32 %r<56>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<36>;

    // Dynamic shared memory base as generic 64-bit pointer.
    cvta.shared.u64 %rd20, smem;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [pq8];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r3, [pn];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %tid.x;          // 0..127
    shr.u32 %r7, %r6, 5;          // warp_id (0..3)
    and.b32 %r8, %r6, 31;         // lane (0..31)
    shr.u32 %r9, %r8, 2;          // groupID (0..7)
    and.b32 %r10, %r8, 3;         // tid_g (0..3)

    shl.b32 %r11, %r4, 6;         // cta_r0 = cta_x * 64
    shl.b32 %r12, %r5, 5;         // cta_t0 = cta_y * 32
    sub.u32 %r13, %r1, 1;         // rows - 1
    sub.u32 %r14, %r3, 1;         // n - 1

    shr.u32 %r15, %r2, 5;         // total 32-elem sub-blocks = cols / 32
    shr.u32 %r16, %r2, 8;         // super-blocks = cols / 256
    mul.lo.u32 %r17, %r16, 144;   // w_stride (Q4_K bytes/row)
    mul.lo.u32 %r18, %r15, 40;    // q8_stride (Q8_1 bytes/token)

    // Stage-A mapping: 2 threads per row -> ar = tid >> 1 (0..63), ahalf = tid & 1 (0..1).
    shr.u32 %r19, %r6, 1;         // ar
    and.b32 %r20, %r6, 1;         // ahalf
    add.u32 %r21, %r11, %r19;
    min.u32 %r21, %r21, %r13;     // ar_safe
    mul.wide.u32 %rd4, %r21, %r17;
    add.u64 %rd4, %rd1, %rd4;     // w_stage_row

    // Stage-B mapping: 4 threads per token -> bt = tid >> 2 (0..31), bq = tid & 3 (0..3).
    shr.u32 %r22, %r6, 2;         // bt
    and.b32 %r23, %r6, 3;         // bq
    add.u32 %r24, %r12, %r22;
    min.u32 %r24, %r24, %r14;     // bt_safe
    mul.wide.u32 %rd5, %r24, %r18;
    add.u64 %rd5, %rd2, %rd5;     // q8_stage_tok

    // Warp row offset inside CTA tile: w_r0 = warp_id * 16.
    shl.b32 %r25, %r7, 4;         // w_r0 (0, 16, 32, 48)
    add.u32 %r26, %r25, %r9;      // local r0 (0..55)
    add.u32 %r27, %r26, 8;        // local r1 (8..63)

    // Precompute A smem pointers for this lane.
    shl.b32 %r28, %r10, 2;        // k_off = tid_g * 4 (0, 4, 8, 12)
    shl.b32 %r29, %r26, 5;        // local_r0 * 32
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd21, %r29;
    add.u64 %rd21, %rd20, %rd21;  // smem_a0 (a2 at +16)
    add.u64 %rd22, %rd21, 256;    // smem_a1 (a3 at +16)

    // Precompute DW/MW smem pointers for local r0, r1.
    shl.b32 %r29, %r26, 2;
    cvt.u64.u32 %rd23, %r29;
    add.u64 %rd23, %rd20, %rd23;  // smem_dw0 = +3072, smem_mw0 = +3328 (r1 at +32)

    // Precompute B smem base for this lane's groupID.
    shl.b32 %r29, %r9, 5;         // groupID * 32
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd24, %r29;
    add.u64 %rd24, %rd20, %rd24;  // smem_b base (+2048 for nt=0, +256 per nt)

    // Precompute DX/SX smem base for this lane's tid_g * 2.
    shl.b32 %r29, %r10, 3;        // (tid_g * 2) * 4 bytes
    cvt.u64.u32 %rd25, %r29;
    add.u64 %rd25, %rd20, %rd25;  // +3584 for dx0 (+4 for dx1), +3712 for sx0 (+4 for sx1), +32 per nt

    // Stage A destination pointer: smem_A[ar * 32 + ahalf * 16].
    shl.b32 %r29, %r19, 5;
    shl.b32 %r30, %r20, 4;
    add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd26, %r29;
    add.u64 %rd26, %rd20, %rd26;  // dst_a

    // Stage B destination pointer: smem_B[bt * 32 + bq * 8].
    shl.b32 %r29, %r22, 5;
    shl.b32 %r30, %r23, 3;
    add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd27, %r29;
    add.u64 %rd27, %rd20, %rd27;  // dst_b (+2048)

    // 16 accumulators: 4 N-tiles x 4 outputs (c0, c1, c2, c3).
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000;
    mov.f32 %f9, 0f00000000;
    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;

    setp.eq.u32 %p5, %r20, 0;     // ahalf == 0 (writes dw/mw)
    setp.eq.u32 %p6, %r23, 0;     // bq == 0 (writes dx/sx)
    mov.u32 %r31, 0;              // super-block idx

SUPER_LOOP:
    setp.ge.u32 %p1, %r31, %r16;
    @%p1 bra K_DONE;

    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+2];
    cvt.f32.f16 %f17, %h1;        // d_super
    cvt.f32.f16 %f18, %h2;        // dmin_super

    mov.u32 %r32, 0;              // sub = 0..7
SUB_LOOP:
    setp.ge.u32 %p2, %r32, 8;
    @%p2 bra SUB_DONE;

    // 1) Cooperative Stage A: unpack 16 nibbles per thread (2 threads per row).
    shr.u32 %r33, %r32, 1;        // c = sub / 2 (0..3)
    shl.b32 %r33, %r33, 5;        // c * 32
    add.u32 %r33, %r33, 16;
    shl.b32 %r34, %r20, 4;        // ahalf * 16
    add.u32 %r33, %r33, %r34;
    cvt.u64.u32 %rd6, %r33;
    add.u64 %rd6, %rd4, %rd6;     // packed src

    and.b32 %r34, %r32, 1;
    setp.ne.u32 %p3, %r34, 0;     // odd sub -> high nibble
    ld.global.b32 %r35, [%rd6];
    ld.global.b32 %r36, [%rd6+4];
    ld.global.b32 %r37, [%rd6+8];
    ld.global.b32 %r38, [%rd6+12];
    @%p3 shr.u32 %r35, %r35, 4;
    @%p3 shr.u32 %r36, %r36, 4;
    @%p3 shr.u32 %r37, %r37, 4;
    @%p3 shr.u32 %r38, %r38, 4;
    and.b32 %r35, %r35, 0x0F0F0F0F;
    and.b32 %r36, %r36, 0x0F0F0F0F;
    and.b32 %r37, %r37, 0x0F0F0F0F;
    and.b32 %r38, %r38, 0x0F0F0F0F;
    st.b32 [%rd26], %r35;
    st.b32 [%rd26+4], %r36;
    st.b32 [%rd26+8], %r37;
    st.b32 [%rd26+12], %r38;

    // Thread ahalf==0 writes exact Q4_K (dw, mw) for this row and sub-block.
    @!%p5 bra STAGE_A_DONE;
    setp.lt.u32 %p4, %r32, 4;
    cvt.u64.u32 %rd7, %r32;
    add.u64 %rd8, %rd4, %rd7;
    @%p4 bra SC_LOW;
    // sub >= 4: sc uses block[sub-4] high bits, mn uses block[sub] high bits.
    ld.global.u8 %r39, [%rd8+8];  // sc[sub+4]
    ld.global.u8 %r40, [%rd8];    // sc[sub-4]
    ld.global.u8 %r41, [%rd8+4];  // sc[sub]
    and.b32 %r42, %r39, 15;
    shr.u32 %r40, %r40, 6;
    bfi.b32 %r42, %r40, %r42, 4, 2; // sc
    shr.u32 %r43, %r39, 4;
    shr.u32 %r41, %r41, 6;
    bfi.b32 %r43, %r41, %r43, 4, 2; // mn
    bra SC_WR;
SC_LOW:
    ld.global.u8 %r39, [%rd8+4];
    ld.global.u8 %r40, [%rd8+8];
    and.b32 %r42, %r39, 63;       // sc
    and.b32 %r43, %r40, 63;       // mn
SC_WR:
    cvt.rn.f32.u32 %f19, %r42;
    mul.f32 %f19, %f17, %f19;
    cvt.rn.f32.u32 %f20, %r43;
    mul.f32 %f20, %f18, %f20;
    shl.b32 %r39, %r19, 2;
    cvt.u64.u32 %rd9, %r39;
    add.u64 %rd9, %rd20, %rd9;
    st.f32 [%rd9+3072], %f19;
    st.f32 [%rd9+3328], %f20;
STAGE_A_DONE:

    // 2) Cooperative Stage B: copy 8 bytes per thread (4 threads per token).
    shl.b32 %r39, %r23, 3;        // bq * 8
    cvt.u64.u32 %rd10, %r39;
    add.u64 %rd10, %rd5, %rd10;
    ld.global.b32 %r40, [%rd10+8];
    ld.global.b32 %r41, [%rd10+12];
    st.b32 [%rd27+2048], %r40;
    st.b32 [%rd27+2052], %r41;

    @!%p6 bra STAGE_B_DONE;
    ld.global.f32 %f21, [%rd5];
    ld.global.f32 %f22, [%rd5+4];
    shl.b32 %r39, %r22, 2;
    cvt.u64.u32 %rd11, %r39;
    add.u64 %rd11, %rd20, %rd11;
    st.f32 [%rd11+3584], %f21;
    st.f32 [%rd11+3712], %f22;
STAGE_B_DONE:

    bar.sync 0;

    // 3) Load A fragment + (dw, mw) ONCE and reuse across all 4 N-tiles.
    ld.b32 %r44, [%rd21];         // a0
    ld.b32 %r45, [%rd22];         // a1
    ld.b32 %r46, [%rd21+16];      // a2
    ld.b32 %r47, [%rd22+16];      // a3
    ld.f32 %f23, [%rd23+3072];    // dw0
    ld.f32 %f24, [%rd23+3104];    // dw1
    ld.f32 %f25, [%rd23+3328];    // mw0
    ld.f32 %f26, [%rd23+3360];    // mw1
    neg.f32 %f27, %f25;           // -mw0
    neg.f32 %f28, %f26;           // -mw1
"#,
    );

    // Emit 4 unrolled m16n8k32 tiles along N (nt = 0..3).
    for nt in 0..4usize {
        let b_off = SMEM_B_OFF + nt * 256;
        let dx_off = SMEM_DX_OFF + nt * 32;
        let sx_off = SMEM_SX_OFF + nt * 32;
        let a0 = nt * 4 + 1;
        let a1 = nt * 4 + 2;
        let a2 = nt * 4 + 3;
        let a3 = nt * 4 + 4;
        let _ = writeln!(
            s,
            "    // N-tile {nt}\n\
    ld.b32 %r48, [%rd24+{b_off}];\n\
    ld.b32 %r49, [%rd24+{}];\n\
    mov.s32 %r50, 0;\n\
    mov.s32 %r51, 0;\n\
    mov.s32 %r52, 0;\n\
    mov.s32 %r53, 0;\n\
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32\n\
        {{%r50, %r51, %r52, %r53}},\n\
        {{%r44, %r45, %r46, %r47}},\n\
        {{%r48, %r49}},\n\
        {{%r50, %r51, %r52, %r53}};\n\
    ld.f32 %f29, [%rd25+{dx_off}];\n\
    ld.f32 %f30, [%rd25+{}];\n\
    ld.f32 %f31, [%rd25+{sx_off}];\n\
    ld.f32 %f32, [%rd25+{}];\n\
    cvt.rn.f32.s32 %f33, %r50;\n\
    mul.f32 %f34, %f23, %f29;\n\
    fma.rn.f32 %f{a0}, %f33, %f34, %f{a0};\n\
    fma.rn.f32 %f{a0}, %f27, %f31, %f{a0};\n\
    cvt.rn.f32.s32 %f33, %r51;\n\
    mul.f32 %f34, %f23, %f30;\n\
    fma.rn.f32 %f{a1}, %f33, %f34, %f{a1};\n\
    fma.rn.f32 %f{a1}, %f27, %f32, %f{a1};\n\
    cvt.rn.f32.s32 %f33, %r52;\n\
    mul.f32 %f34, %f24, %f29;\n\
    fma.rn.f32 %f{a2}, %f33, %f34, %f{a2};\n\
    fma.rn.f32 %f{a2}, %f28, %f31, %f{a2};\n\
    cvt.rn.f32.s32 %f33, %r53;\n\
    mul.f32 %f34, %f24, %f30;\n\
    fma.rn.f32 %f{a3}, %f33, %f34, %f{a3};\n\
    fma.rn.f32 %f{a3}, %f28, %f32, %f{a3};",
            b_off + 16,
            dx_off + 4,
            sx_off + 4,
        );
    }

    s.push_str(
        r#"    bar.sync 0;

    add.u64 %rd5, %rd5, 40;
    add.u32 %r32, %r32, 1;
    bra SUB_LOOP;

SUB_DONE:
    add.u64 %rd4, %rd4, 144;
    add.u32 %r31, %r31, 1;
    bra SUPER_LOOP;

K_DONE:
    // Global row indices for this lane: gr0, gr1.
    add.u32 %r40, %r11, %r26;     // gr0
    add.u32 %r41, %r40, 8;        // gr1
    setp.lt.u32 %p2, %r40, %r1;   // gr0 < rows
    setp.lt.u32 %p3, %r41, %r1;   // gr1 < rows
    cvt.u64.u32 %rd12, %r40;      // gr0_u64
    shl.b32 %r42, %r10, 1;        // tid_g * 2
    add.u32 %r42, %r12, %r42;     // base gt0 for nt=0
"#,
    );

    for nt in 0..4usize {
        let off_t = nt * 8;
        let a0 = nt * 4 + 1;
        let a1 = nt * 4 + 2;
        let a2 = nt * 4 + 3;
        let a3 = nt * 4 + 4;
        let _ = writeln!(
            s,
            "    // Store N-tile {nt}\n\
    add.u32 %r43, %r42, {off_t};\n\
    add.u32 %r44, %r43, 1;\n\
    setp.lt.u32 %p4, %r43, %r3;\n\
    setp.lt.u32 %p5, %r44, %r3;\n\
    mul.wide.u32 %rd13, %r43, %r1;\n\
    add.u64 %rd14, %rd13, %rd12;\n\
    shl.b64 %rd14, %rd14, 2;\n\
    add.u64 %rd14, %rd3, %rd14;\n\
    and.pred %p1, %p2, %p4;\n\
    @%p1 st.global.f32 [%rd14], %f{a0};\n\
    and.pred %p1, %p3, %p4;\n\
    @%p1 st.global.f32 [%rd14+32], %f{a2};\n\
    mul.wide.u32 %rd15, %r44, %r1;\n\
    add.u64 %rd16, %rd15, %rd12;\n\
    shl.b64 %rd16, %rd16, 2;\n\
    add.u64 %rd16, %rd3, %rd16;\n\
    and.pred %p1, %p2, %p5;\n\
    @%p1 st.global.f32 [%rd16], %f{a1};\n\
    and.pred %p1, %p3, %p5;\n\
    @%p1 st.global.f32 [%rd16+32], %f{a3};"
        );
    }

    s.push_str("    ret;\n}\n");
    // Sanity guards against unused constants triggering warnings.
    let _ = (SMEM_DW_OFF, SMEM_MW_OFF);
    s
}

/// Generates the PTX 7.0 (`sm_80`) `64x32` shared-memory tiled GEMM kernel for `Q6_K` (210B / 256).
/// Uses 2-byte-safe `u16` `d` and byte loads for `ql`/`qh`/`sc`, plus two `mma.sync` calls per
/// 32-element sub-block (low 16 and high 16) so weights in `[-32, 31]` never overflow `s8`.
fn build_ptx_q6k_tiled() -> String {
    let mut s = String::with_capacity(10_240);
    s.push_str(
        r#".version 7.0
.target sm_80
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry mm_mma_tiled(
    .param .u64 pw,
    .param .u64 pq8,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u32 pn
)
{
    .reg .pred %p<8>;
    .reg .b16 %h<2>;
    .reg .b32 %r<56>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<34>;

    cvta.shared.u64 %rd20, smem;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [pq8];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r3, [pn];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %tid.x;          // 0..127
    shr.u32 %r7, %r6, 5;          // warp_id (0..3)
    and.b32 %r8, %r6, 31;         // lane (0..31)
    shr.u32 %r9, %r8, 2;          // groupID (0..7)
    and.b32 %r10, %r8, 3;         // tid_g (0..3)

    shl.b32 %r11, %r4, 6;         // cta_r0 = cta_x * 64
    shl.b32 %r12, %r5, 5;         // cta_t0 = cta_y * 32
    sub.u32 %r13, %r1, 1;
    sub.u32 %r14, %r3, 1;

    shr.u32 %r15, %r2, 5;         // cols / 32
    shr.u32 %r16, %r2, 8;         // cols / 256
    mul.lo.u32 %r17, %r16, 210;   // w_stride (Q6_K bytes/row)
    mul.lo.u32 %r18, %r15, 40;    // q8_stride (Q8_1 bytes/token)

    // Stage A: 2 threads per row -> ar = tid >> 1 (0..63), ahalf = tid & 1 (0=lo16, 1=hi16).
    shr.u32 %r19, %r6, 1;
    and.b32 %r20, %r6, 1;
    add.u32 %r21, %r11, %r19;
    min.u32 %r21, %r21, %r13;
    mul.wide.u32 %rd4, %r21, %r17;
    add.u64 %rd4, %rd1, %rd4;     // w_stage_row

    // Stage B: 4 threads per token -> bt = tid >> 2 (0..31), bq = tid & 3 (0..3).
    shr.u32 %r22, %r6, 2;
    and.b32 %r23, %r6, 3;
    add.u32 %r24, %r12, %r22;
    min.u32 %r24, %r24, %r14;
    mul.wide.u32 %rd5, %r24, %r18;
    add.u64 %rd5, %rd2, %rd5;     // q8_stage_tok

    // Warp row offset inside CTA tile.
    shl.b32 %r25, %r7, 4;
    add.u32 %r26, %r25, %r9;      // local r0 (0..55)

    // Precompute A smem pointers for this lane.
    shl.b32 %r28, %r10, 2;        // k_off = tid_g * 4
    shl.b32 %r29, %r26, 5;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd21, %r29;
    add.u64 %rd21, %rd20, %rd21;  // smem_a0 (a2 at +16)
    add.u64 %rd22, %rd21, 256;    // smem_a1 (a3 at +16)

    // Precompute DW_LO (+3072) / DW_HI (+3328) smem pointers for local r0 (r1 at +32).
    shl.b32 %r29, %r26, 2;
    cvt.u64.u32 %rd23, %r29;
    add.u64 %rd23, %rd20, %rd23;

    // Precompute B smem base (+2048 for nt=0, +256 per nt).
    shl.b32 %r29, %r9, 5;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd24, %r29;
    add.u64 %rd24, %rd20, %rd24;

    // Precompute DX smem base (+3584 for dx0, +4 for dx1, +32 per nt).
    shl.b32 %r29, %r10, 3;
    cvt.u64.u32 %rd25, %r29;
    add.u64 %rd25, %rd20, %rd25;

    // Stage A dst: smem_A[ar * 32 + ahalf * 16].
    shl.b32 %r29, %r19, 5;
    shl.b32 %r30, %r20, 4;
    add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd26, %r29;
    add.u64 %rd26, %rd20, %rd26;

    // Stage B dst: smem_B[bt * 32 + bq * 8].
    shl.b32 %r29, %r22, 5;
    shl.b32 %r30, %r23, 3;
    add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd27, %r29;
    add.u64 %rd27, %rd20, %rd27;

    // 16 accumulators.
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000;
    mov.f32 %f9, 0f00000000;
    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;

    setp.eq.u32 %p5, %r20, 0;     // ahalf == 0 (writes DW_LO)
    setp.eq.u32 %p6, %r23, 0;     // bq == 0 (writes DX)
    mov.b32 %r54, 0;              // zero register for split mma.sync
    mov.u32 %r31, 0;              // super-block idx

SUPER_LOOP:
    setp.ge.u32 %p1, %r31, %r16;
    @%p1 bra K_DONE;

    ld.global.u16 %h1, [%rd4+208];
    cvt.f32.f16 %f17, %h1;        // d_super

    mov.u32 %r32, 0;              // sub = 0..7
SUB_LOOP:
    setp.ge.u32 %p2, %r32, 8;
    @%p2 bra SUB_DONE;

    // 1) Cooperative Stage A: each thread unpacks 16 bytes (ahalf=0 -> k=0..15, ahalf=1 -> k=16..31).
    shr.u32 %r33, %r32, 2;        // hf = sub / 4 (0..1)
    and.b32 %r34, %r32, 3;        // g  = sub % 4 (0..3)
    shl.b32 %r35, %r33, 6;        // hf * 64
    and.b32 %r36, %r34, 1;
    shl.b32 %r36, %r36, 5;        // (g & 1) * 32
    add.u32 %r35, %r35, %r36;     // ql_base
    shl.b32 %r36, %r20, 4;        // ahalf * 16
    add.u32 %r35, %r35, %r36;     // ql_off
    shl.b32 %r37, %r33, 5;
    add.u32 %r37, %r37, 128;
    add.u32 %r37, %r37, %r36;     // qh_off
    shl.b32 %r38, %r34, 1;        // qh_shift = g * 2
    setp.ge.u32 %p3, %r34, 2;     // ql high nibble when g >= 2

    cvt.u64.u32 %rd6, %r35;
    add.u64 %rd6, %rd4, %rd6;     // ql ptr
    cvt.u64.u32 %rd7, %r37;
    add.u64 %rd7, %rd4, %rd7;     // qh ptr
"#,
    );

    // Unpack 16 elements (4 groups of 4 bytes) using 2B-safe byte loads.
    for g4 in 0..4usize {
        let o = g4 * 4;
        let _ = writeln!(
            s,
            "    ld.global.u8 %r40, [%rd6+{o}];\n\
    ld.global.u8 %r41, [%rd6+{}];\n\
    ld.global.u8 %r42, [%rd6+{}];\n\
    ld.global.u8 %r43, [%rd6+{}];\n\
    @%p3 shr.u32 %r40, %r40, 4;\n\
    @%p3 shr.u32 %r41, %r41, 4;\n\
    @%p3 shr.u32 %r42, %r42, 4;\n\
    @%p3 shr.u32 %r43, %r43, 4;\n\
    and.b32 %r40, %r40, 15;\n\
    and.b32 %r41, %r41, 15;\n\
    and.b32 %r42, %r42, 15;\n\
    and.b32 %r43, %r43, 15;\n\
    ld.global.u8 %r44, [%rd7+{o}];\n\
    ld.global.u8 %r45, [%rd7+{}];\n\
    ld.global.u8 %r46, [%rd7+{}];\n\
    ld.global.u8 %r47, [%rd7+{}];\n\
    shr.u32 %r44, %r44, %r38;\n\
    shr.u32 %r45, %r45, %r38;\n\
    shr.u32 %r46, %r46, %r38;\n\
    shr.u32 %r47, %r47, %r38;\n\
    and.b32 %r44, %r44, 3;\n\
    and.b32 %r45, %r45, 3;\n\
    and.b32 %r46, %r46, 3;\n\
    and.b32 %r47, %r47, 3;\n\
    shl.b32 %r44, %r44, 4;\n\
    shl.b32 %r45, %r45, 4;\n\
    shl.b32 %r46, %r46, 4;\n\
    shl.b32 %r47, %r47, 4;\n\
    or.b32 %r40, %r40, %r44;\n\
    or.b32 %r41, %r41, %r45;\n\
    or.b32 %r42, %r42, %r46;\n\
    or.b32 %r43, %r43, %r47;\n\
    sub.u32 %r40, %r40, 32;\n\
    sub.u32 %r41, %r41, 32;\n\
    sub.u32 %r42, %r42, 32;\n\
    sub.u32 %r43, %r43, 32;\n\
    bfi.b32 %r44, %r41, %r40, 8, 8;\n\
    bfi.b32 %r44, %r42, %r44, 16, 8;\n\
    bfi.b32 %r44, %r43, %r44, 24, 8;\n\
    st.b32 [%rd26+{o}], %r44;",
            o + 1,
            o + 2,
            o + 3,
            o + 1,
            o + 2,
            o + 3,
        );
    }

    // Write d_super * sc_lo (ahalf=0 -> +3072) or d_super * sc_hi (ahalf=1 -> +3328).
    s.push_str(
        r#"    shl.b32 %r39, %r33, 3;
    add.u32 %r39, %r39, %r38;
    add.u32 %r39, %r39, 192;
    add.u32 %r39, %r39, %r20;     // sc_off = 192 + hf*8 + g*2 + ahalf
    cvt.u64.u32 %rd8, %r39;
    add.u64 %rd8, %rd4, %rd8;
    ld.global.s8 %r40, [%rd8];
    cvt.rn.f32.s32 %f18, %r40;
    mul.f32 %f18, %f17, %f18;
    shl.b32 %r39, %r19, 2;
    cvt.u64.u32 %rd9, %r39;
    add.u64 %rd9, %rd20, %rd9;
    @%p5 st.f32 [%rd9+3072], %f18;
    @!%p5 st.f32 [%rd9+3328], %f18;

    // 2) Cooperative Stage B: copy 8 bytes per thread (4 threads per token).
    shl.b32 %r39, %r23, 3;
    cvt.u64.u32 %rd10, %r39;
    add.u64 %rd10, %rd5, %rd10;
    ld.global.b32 %r40, [%rd10+8];
    ld.global.b32 %r41, [%rd10+12];
    st.b32 [%rd27+2048], %r40;
    st.b32 [%rd27+2052], %r41;
    @!%p6 bra STAGE_B_DONE;
    ld.global.f32 %f19, [%rd5];
    shl.b32 %r39, %r22, 2;
    cvt.u64.u32 %rd11, %r39;
    add.u64 %rd11, %rd20, %rd11;
    st.f32 [%rd11+3584], %f19;
STAGE_B_DONE:

    bar.sync 0;

    // 3) Load A fragment + (dw_lo, dw_hi) ONCE and reuse across all 4 N-tiles.
    ld.b32 %r44, [%rd21];         // a0 (lo16)
    ld.b32 %r45, [%rd22];         // a1 (lo16)
    ld.b32 %r46, [%rd21+16];      // a2 (hi16)
    ld.b32 %r47, [%rd22+16];      // a3 (hi16)
    ld.f32 %f20, [%rd23+3072];    // dw0_lo
    ld.f32 %f21, [%rd23+3104];    // dw1_lo
    ld.f32 %f22, [%rd23+3328];    // dw0_hi
    ld.f32 %f23, [%rd23+3360];    // dw1_hi
"#,
    );

    for nt in 0..4usize {
        let b_off = SMEM_B_OFF + nt * 256;
        let dx_off = SMEM_DX_OFF + nt * 32;
        let a0 = nt * 4 + 1;
        let a1 = nt * 4 + 2;
        let a2 = nt * 4 + 3;
        let a3 = nt * 4 + 4;
        let _ = writeln!(
            s,
            "    // N-tile {nt} (lo16 then hi16)\n\
    ld.b32 %r48, [%rd24+{b_off}];\n\
    ld.b32 %r49, [%rd24+{}];\n\
    ld.f32 %f24, [%rd25+{dx_off}];\n\
    ld.f32 %f25, [%rd25+{}];\n\
    mov.s32 %r50, 0;\n\
    mov.s32 %r51, 0;\n\
    mov.s32 %r52, 0;\n\
    mov.s32 %r53, 0;\n\
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32\n\
        {{%r50, %r51, %r52, %r53}},\n\
        {{%r44, %r45, %r54, %r54}},\n\
        {{%r48, %r49}},\n\
        {{%r50, %r51, %r52, %r53}};\n\
    cvt.rn.f32.s32 %f26, %r50;\n\
    mul.f32 %f27, %f20, %f24;\n\
    fma.rn.f32 %f{a0}, %f26, %f27, %f{a0};\n\
    cvt.rn.f32.s32 %f26, %r51;\n\
    mul.f32 %f27, %f20, %f25;\n\
    fma.rn.f32 %f{a1}, %f26, %f27, %f{a1};\n\
    cvt.rn.f32.s32 %f26, %r52;\n\
    mul.f32 %f27, %f21, %f24;\n\
    fma.rn.f32 %f{a2}, %f26, %f27, %f{a2};\n\
    cvt.rn.f32.s32 %f26, %r53;\n\
    mul.f32 %f27, %f21, %f25;\n\
    fma.rn.f32 %f{a3}, %f26, %f27, %f{a3};\n\
    mov.s32 %r50, 0;\n\
    mov.s32 %r51, 0;\n\
    mov.s32 %r52, 0;\n\
    mov.s32 %r53, 0;\n\
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32\n\
        {{%r50, %r51, %r52, %r53}},\n\
        {{%r54, %r54, %r46, %r47}},\n\
        {{%r48, %r49}},\n\
        {{%r50, %r51, %r52, %r53}};\n\
    cvt.rn.f32.s32 %f26, %r50;\n\
    mul.f32 %f27, %f22, %f24;\n\
    fma.rn.f32 %f{a0}, %f26, %f27, %f{a0};\n\
    cvt.rn.f32.s32 %f26, %r51;\n\
    mul.f32 %f27, %f22, %f25;\n\
    fma.rn.f32 %f{a1}, %f26, %f27, %f{a1};\n\
    cvt.rn.f32.s32 %f26, %r52;\n\
    mul.f32 %f27, %f23, %f24;\n\
    fma.rn.f32 %f{a2}, %f26, %f27, %f{a2};\n\
    cvt.rn.f32.s32 %f26, %r53;\n\
    mul.f32 %f27, %f23, %f25;\n\
    fma.rn.f32 %f{a3}, %f26, %f27, %f{a3};",
            b_off + 16,
            dx_off + 4,
        );
    }

    s.push_str(
        r#"    bar.sync 0;

    add.u64 %rd5, %rd5, 40;
    add.u32 %r32, %r32, 1;
    bra SUB_LOOP;

SUB_DONE:
    add.u64 %rd4, %rd4, 210;
    add.u32 %r31, %r31, 1;
    bra SUPER_LOOP;

K_DONE:
    add.u32 %r40, %r11, %r26;     // gr0
    add.u32 %r41, %r40, 8;        // gr1
    setp.lt.u32 %p2, %r40, %r1;
    setp.lt.u32 %p3, %r41, %r1;
    cvt.u64.u32 %rd12, %r40;
    shl.b32 %r42, %r10, 1;
    add.u32 %r42, %r12, %r42;
"#,
    );

    for nt in 0..4usize {
        let off_t = nt * 8;
        let a0 = nt * 4 + 1;
        let a1 = nt * 4 + 2;
        let a2 = nt * 4 + 3;
        let a3 = nt * 4 + 4;
        let _ = writeln!(
            s,
            "    // Store N-tile {nt}\n\
    add.u32 %r43, %r42, {off_t};\n\
    add.u32 %r44, %r43, 1;\n\
    setp.lt.u32 %p4, %r43, %r3;\n\
    setp.lt.u32 %p5, %r44, %r3;\n\
    mul.wide.u32 %rd13, %r43, %r1;\n\
    add.u64 %rd14, %rd13, %rd12;\n\
    shl.b64 %rd14, %rd14, 2;\n\
    add.u64 %rd14, %rd3, %rd14;\n\
    and.pred %p1, %p2, %p4;\n\
    @%p1 st.global.f32 [%rd14], %f{a0};\n\
    and.pred %p1, %p3, %p4;\n\
    @%p1 st.global.f32 [%rd14+32], %f{a2};\n\
    mul.wide.u32 %rd15, %r44, %r1;\n\
    add.u64 %rd16, %rd15, %rd12;\n\
    shl.b64 %rd16, %rd16, 2;\n\
    add.u64 %rd16, %rd3, %rd16;\n\
    and.pred %p1, %p2, %p5;\n\
    @%p1 st.global.f32 [%rd16], %f{a1};\n\
    and.pred %p1, %p3, %p5;\n\
    @%p1 st.global.f32 [%rd16+32], %f{a3};"
        );
    }

    s.push_str("    ret;\n}\n");
    s
}

/// Lazily compiles and launches `64x32` shared-memory tiled `sm_80`+ INT8 Tensor Core GEMM.
pub struct MmaTiledMatmul {
    api: Arc<GraphApi>,
    cc: u32,
    cache: Mutex<TiledCache>,
}

#[derive(Default)]
struct TiledCache {
    quant_fn: Option<*mut c_void>,
    funcs: HashMap<GgmlType, *mut c_void>,
}

// SAFETY: driver function handles are immutable once loaded on the context.
unsafe impl Send for TiledCache {}
// SAFETY: mutable access to `cache` is serialized by `Mutex`.
unsafe impl Send for MmaTiledMatmul {}
unsafe impl Sync for MmaTiledMatmul {}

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

impl MmaTiledMatmul {
    pub fn new(api: Arc<GraphApi>, cc: u32) -> MmaTiledMatmul {
        MmaTiledMatmul { api, cc, cache: Mutex::new(TiledCache::default()) }
    }

    pub fn is_available(&self) -> bool {
        is_available(self.cc)
    }

    /// Launches `y[t * rows + r] = dot(w[r, :], q8_src[t, :])` using a pre-quantized `Q8_1` buffer
    /// and `64x32` tiled `mma.sync.m16n8k32`.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `(rows, cols)`, `n * (cols / 32) * ptx::Q8_1_BYTES`
    /// (`q8_src`), and `(n, rows)`. `self.is_available()` must be true (guarded here as well).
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
            return Err(format!("sm_80 tiled MMA requires compute capability >= 8.0 (got {})", self.cc));
        }
        if rows == 0 || n == 0 {
            return Ok(());
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported weight type {ty:?}"))?;
        if !supports(ty) {
            return Err(format!("no sm_80 tiled MMA kernel for {ty:?}"));
        }
        if cols % k.be != 0 || cols % 256 != 0 {
            return Err(format!("cols {cols} not divisible by block size {}", k.be));
        }
        let mma_fn = {
            let mut st = self.cache.lock().map_err(|_| "tiled mma cache poisoned".to_string())?;
            if let Some(f) = st.funcs.get(&ty) {
                *f
            } else {
                let src = ptx_module(ty).ok_or_else(|| format!("no sm_80 tiled MMA PTX for {ty:?}"))?;
                let f = load_entry(&self.api, &src, "mm_mma_tiled")?;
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
        let gx = rows.div_ceil(TILE_M) as u32;
        let gy = n.div_ceil(TILE_N) as u32;
        if (self.api.launch)(mma_fn, gx, gy, 1, 128, 1, 1, SMEM_BYTES, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err(format!("mm_mma_tiled launch failed for {ty:?}"));
        }
        Ok(())
    }

    /// Launches `y[t * rows + r] = dot(w[r, :], x[t, :])` using `64x32` tiled `mma.sync.m16n8k32`.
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
            return Err(format!("sm_80 tiled MMA requires compute capability >= 8.0 (got {})", self.cc));
        }
        if rows == 0 || n == 0 {
            return Ok(());
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported weight type {ty:?}"))?;
        if !supports(ty) {
            return Err(format!("no sm_80 tiled MMA kernel for {ty:?}"));
        }
        if cols % k.be != 0 || cols % 256 != 0 {
            return Err(format!("cols {cols} not divisible by block size {}", k.be));
        }
        let quant_fn = {
            let mut st = self.cache.lock().map_err(|_| "tiled mma cache poisoned".to_string())?;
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
}

#[cfg(test)]
mod tests {
    use super::super::buf::DevPool;
    use super::super::matmul_mma::MmaMatmul;
    use super::*;
    use infer_core::quant::dequantize_row;
    use std::time::Instant;

    #[test]
    fn tiled_mma_ptx_and_gates_are_well_formed() {
        assert!(!is_available(52));
        assert!(!is_available(75));
        assert!(
            is_available(80) || std::env::var_os("DRAGGY_CUDA_NO_MMA").is_some() || std::env::var_os("DRAGGY_CUDA_NO_MMA_TILED").is_some()
        );
        assert!(supports(GgmlType::Q4K));
        assert!(supports(GgmlType::Q6K));
        assert!(!supports(GgmlType::F32));
        for ty in [GgmlType::Q4K, GgmlType::Q6K] {
            let src = ptx_module(ty).unwrap();
            assert!(src.contains(".version 7.0"), "{ty:?}");
            assert!(src.contains(".target sm_80"), "{ty:?}");
            assert!(src.contains(".extern .shared .align 16 .b8 smem[];"), "{ty:?}");
            assert!(src.contains("cvta.shared.u64"), "{ty:?}");
            assert!(src.contains("bar.sync 0;"), "{ty:?}");
            assert!(src.contains("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"), "{ty:?}");
            assert!(!src.contains("{{"), "{ty:?}");
            assert!(!src.contains("}}"), "{ty:?}");
            assert!(!src.contains("tanh.approx"), "{ty:?}");
            assert!(!src.contains("bf16"), "{ty:?}");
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
    fn cuda_gpu_mma_tiled_matches_cpu_and_benches() {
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
                eprintln!("compute capability {cc} < 80, skipping tiled MMA test");
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 512 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let tiled = MmaTiledMatmul::new(api.clone(), cc);
                let single = MmaMatmul::new(api.clone(), cc);
                let mut seed = 97u64;

                // 1) Parity vs exact Q8_1 ref (1e-3) + analytical bound vs unquantized f32.
                for (ty, scales) in [(GgmlType::Q4K, &[0usize, 2][..]), (GgmlType::Q6K, &[208][..])] {
                    let k = ptx::kernel(ty).unwrap();
                    for rows in [37usize, 2048] {
                        let cols = 512usize;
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
                        for n in [16usize, 32, 33, 128, 512] {
                            let x: Vec<f32> = (0..n * cols).map(|_| (lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect();
                            let dx = pool.alloc(x.len() * 4).unwrap();
                            let dy = pool.alloc(n * rows * 4).unwrap();
                            let dq = pool.alloc(n * (cols / 32) * ptx::Q8_1_BYTES).unwrap();
                            stream.htod_async(dx, f32_bytes(&x)).unwrap();
                            tiled.gemm(&stream, ty, dw, dx, dy, dq, rows, cols, n).unwrap();
                            let mut got = vec![0f32; n * rows];
                            stream.dtoh_async(f32_bytes_mut(&mut got), dy).unwrap();
                            stream.sync().unwrap();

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
                            let row_picks = if rows > 64 { [0usize, 15, 63, 64, rows - 1] } else { [0, 15, 16, 31, rows - 1] };
                            for t in [0usize, n / 2, n - 1] {
                                for r in row_picks {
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
                                    assert!(
                                        (g - want_q8).abs() < 1e-3 * (1.0 + want_q8.abs()),
                                        "{ty:?} rows={rows} n={n} t={t} r={r}: gpu {g} q8_ref {want_q8}"
                                    );
                                    assert!(
                                        (g - want_f32).abs() <= max_q8_err + 1e-3 * (1.0 + want_f32.abs()),
                                        "{ty:?} rows={rows} n={n} t={t} r={r}: gpu {g} f32_ref {want_f32} max_err {max_q8_err}"
                                    );
                                }
                            }
                        }
                        pool.reset();
                    }
                }

                // 2) Micro-bench at n = 512 vs 1-warp MmaMatmul (#200).
                for (ty, rows, cols, iters) in [
                    (GgmlType::Q4K, 2048usize, 2048usize, 60usize),
                    (GgmlType::Q4K, 4096, 2048, 40),
                    (GgmlType::Q4K, 8192, 2048, 25),
                    (GgmlType::Q6K, 2048, 2048, 60),
                    (GgmlType::Q6K, 4096, 2048, 40),
                    (GgmlType::Q6K, 8192, 2048, 25),
                    (GgmlType::Q6K, 128_256, 2048, 5),
                ] {
                    let k = ptx::kernel(ty).unwrap();
                    let n = 512usize;
                    let rb = cols / k.be * k.bs;
                    let dw = pool.alloc(rows * rb).unwrap();
                    let dx = pool.alloc(n * cols * 4).unwrap();
                    let dy = pool.alloc(n * rows * 4).unwrap();
                    let dq = pool.alloc(n * (cols / 32) * ptx::Q8_1_BYTES).unwrap();
                    let x = vec![0.1f32; n * cols];
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    let flops = 2.0 * rows as f64 * cols as f64 * n as f64;

                    for _ in 0..3 {
                        single.gemm(&stream, ty, dw, dx, dy, dq, rows, cols, n).unwrap();
                    }
                    stream.sync().unwrap();
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        single.gemm(&stream, ty, dw, dx, dy, dq, rows, cols, n).unwrap();
                    }
                    stream.sync().unwrap();
                    let base_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    let base_tflops = flops / (base_ms * 1e9);

                    for _ in 0..3 {
                        tiled.gemm(&stream, ty, dw, dx, dy, dq, rows, cols, n).unwrap();
                    }
                    stream.sync().unwrap();
                    let t1 = Instant::now();
                    for _ in 0..iters {
                        tiled.gemm(&stream, ty, dw, dx, dy, dq, rows, cols, n).unwrap();
                    }
                    stream.sync().unwrap();
                    let tiled_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    let tiled_tflops = flops / (tiled_ms * 1e9);

                    eprintln!(
                        "bench {ty:?} {rows}x{cols} n={n}: mma1 {base_ms:.3} ms ({base_tflops:.2} TFLOPS) -> tiled64x32 {tiled_ms:.3} ms ({tiled_tflops:.2} TFLOPS, {:.2}x)",
                        base_ms / tiled_ms
                    );
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }
}
