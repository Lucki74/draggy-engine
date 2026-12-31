//! Pure-PTX `sm_80`+ FP16 Tensor Core GEMM (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)
//! with fused on-the-fly `Q4_K` -> `f16` tile dequantization during global-to-shared staging.
//!
//! Key optimizations:
//! - Bit-exact `f16x2` SIMD dequant (`(nibble | 0x6400) - 0x6400`, then `fma.rn.f16x2(q, dw, -mw)`).
//! - Unrolled `sub = 0..7` super-block loop (eliminates `SC_LOW`/`SC_DONE` branch and loop overhead).
//! - `16 B` vectorized `ld.global.v4.b32` + `st.v4.b32` for both `A` (dequantized `Q4_K`) and `B` (`x_f16`).
//! - `ldmatrix.sync.aligned.m8n8.x4` (`A`) and `x2` (`B`) reused across both M-tiles.
//! - Compact single-stage smem (`15 KiB` for `128x64`, `20 KiB` for `128x128`) for `2-3 CTAs/SM`.
//!
//! Note on `f16` range: `Q4_K` weights lie well inside `[-10, 10]`; activations exceeding `65504`
//! saturate to `+-inf` under `cvt.rn.f16.f32` (rare for LLM hidden states). Guarded by `cc >= 80`
//! and `DRAGGY_CUDA_NO_F16_MMA`.

use super::buf::{DevPtr, GraphApi, Stream};
use crate::ptx;
use infer_core::quant::GgmlType;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

/// Minimum compute capability (`major * 10 + minor`) required for `m16n8k16.f32.f16.f16.f32`.
pub const MIN_CC: u32 = 80;
/// Output rows per CTA (`4` row warps * `32` rows/warp).
pub const TILE_M: usize = 128;
/// Output tokens per CTA (`2` col warps * `64` tokens/warp for `128x128`, `32` for `128x64`).
pub const TILE_N: usize = 128;
/// K elements staged per barrier pair.
pub const TILE_K: usize = 32;
/// Padded smem row stride in `f16` elements (`40 * 2B = 80B`, 16-byte aligned, low bank conflict).
const SMEM_STRIDE_F16: usize = 40;
const SMEM_STRIDE_B: usize = SMEM_STRIDE_F16 * 2; // 80 B

const SMEM_B_OFF: usize = TILE_M * SMEM_STRIDE_B; // 10,240 B
/// Single-stage dynamic smem for `128x64x32`: `15,360 B` (`3 CTAs/SM` in `48 KiB`).
pub const SMEM_BYTES_64: u32 = ((TILE_M + 64) * SMEM_STRIDE_B) as u32;
/// Single-stage dynamic smem for `128x128x32`: `20,480 B` (`2 CTAs/SM` in `48 KiB`).
pub const SMEM_BYTES: u32 = ((TILE_M + TILE_N) * SMEM_STRIDE_B) as u32;
/// Single-stage dynamic smem for fused `Q4_K` `gate_up_glu` (`128x64x32`): `A_gate(10240) + A_up(10240) + B(5120) = 25,600 B`.
pub const SMEM_BYTES_GLU: u32 = ((TILE_M + TILE_M + 64) * SMEM_STRIDE_B) as u32;

/// Returns `true` when `ty` has an `sm_80` FP16 Tensor Core GEMM kernel (`128x128` and `128x64`).
pub fn supports(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4K | GgmlType::Q6K)
}

/// Returns `true` when `ty` has a single-pass `128x64` FP16 Tensor Core GEMM kernel.
pub fn supports_64(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4K | GgmlType::Q6K | GgmlType::Q5_0)
}

/// Returns `true` when `cc` (`major * 10 + minor`) supports `sm_80` FP16 `mma.sync.m16n8k16`.
pub fn is_available(cc: u32) -> bool {
    cc >= MIN_CC && std::env::var_os("DRAGGY_CUDA_NO_MMA").is_none() && std::env::var_os("DRAGGY_CUDA_NO_F16_MMA").is_none()
}

/// Returns `true` when full-rate `f16`-accumulator `mma.sync` with `f32` super-block folding is enabled.
pub fn use_half_sums() -> bool {
    std::env::var_os("DRAGGY_CUDA_NO_HALF_SUMS").is_none()
}

/// PTX for vectorized `f32 -> f16` cast (`count` must be even; 2 elements per thread).
pub fn ptx_cast_f32_to_f16() -> String {
    r#".version 7.0
.target sm_80
.address_size 64

.visible .entry cast_f32_to_f16(
    .param .u64 psrc,
    .param .u64 pdst,
    .param .u32 ppairs
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    ld.param.u32 %r4, [ppairs];
    setp.ge.u32 %p1, %r1, %r4;
    @%p1 bra DONE;

    ld.param.u64 %rd1, [psrc];
    ld.param.u64 %rd2, [pdst];
    mul.wide.u32 %rd3, %r1, 8;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.v2.f32 {%f1, %f2}, [%rd4];
    cvt.rn.f16x2.f32 %r5, %f2, %f1;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd5, %rd2, %rd3;
    st.global.b32 [%rd5], %r5;
DONE:
    ret;
}
"#
    .to_string()
}

/// Generates PTX 7.0 (`sm_80`) `128x128x32` FP16 Tensor Core GEMM for `Q4_K` or `Q6_K`.
pub fn ptx_module(ty: GgmlType) -> Option<String> {
    ptx_module_with(ty, use_half_sums())
}

/// Generates PTX 7.0 (`sm_80`) `128x64x32` FP16 Tensor Core GEMM for `Q4_K` or `Q6_K`.
pub fn ptx_module_64(ty: GgmlType) -> Option<String> {
    ptx_module_64_with(ty, use_half_sums())
}

/// Generates `128x128x32` PTX with explicit `half_sums` (`f16` acc + `f32` super-block fold vs `f32` acc).
pub fn ptx_module_with(ty: GgmlType, half_sums: bool) -> Option<String> {
    match ty {
        GgmlType::Q4K => Some(build_ptx_q4k_f16(true, half_sums)),
        GgmlType::Q6K => Some(build_ptx_q6k_f16(true, half_sums)),
        _ => None,
    }
}

/// Generates `128x64x32` PTX with explicit `half_sums` (`f16` acc + `f32` super-block fold vs `f32` acc).
pub fn ptx_module_64_with(ty: GgmlType, half_sums: bool) -> Option<String> {
    match ty {
        GgmlType::Q4K => Some(build_ptx_q4k_f16(false, half_sums)),
        GgmlType::Q6K => Some(build_ptx_q6k_f16(false, half_sums)),
        _ => None,
    }
}

fn emit_mma_loop(s: &mut String, n_tiles: usize, half_sums: bool) {
    if half_sums {
        let b_pair = ["{%r48, %r49}", "{%r54, %r55}"];
        for kk in 0..2usize {
            let k_b = kk * 32;
            let b0_off = SMEM_B_OFF + k_b;
            let _ = writeln!(
                s,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r44, %r45, %r46, %r47}}, [%rd21+{k_b}];\n\
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r50, %r51, %r52, %r53}}, [%rd21+{}];\n\
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {}, [%rd22+{b0_off}];",
                1280 + k_b,
                b_pair[0],
            );
            for nt in 0..n_tiles {
                let cur_b = b_pair[nt & 1];
                if nt + 1 < n_tiles {
                    let nxt_b = b_pair[(nt + 1) & 1];
                    let nxt_off = SMEM_B_OFF + (nt + 1) * 640 + k_b;
                    let _ = writeln!(s, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {nxt_b}, [%rd22+{nxt_off}];");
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
        return;
    }
    for kk in 0..2usize {
        let k_b = kk * 32;
        let _ = writeln!(
            s,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r44, %r45, %r46, %r47}}, [%rd21+{k_b}];\n\
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r50, %r51, %r52, %r53}}, [%rd21+{}];",
            1280 + k_b
        );
        for nt in 0..n_tiles {
            let b_off = SMEM_B_OFF + nt * 640 + k_b;
            let acc0 = nt * 4 + 1;
            let acc1 = (n_tiles + nt) * 4 + 1;
            let _ = writeln!(
                s,
                "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%r48, %r49}}, [%rd22+{b_off}];\n\
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n\
        {{%f{acc0}, %f{}, %f{}, %f{}}},\n\
        {{%r44, %r45, %r46, %r47}},\n\
        {{%r48, %r49}},\n\
        {{%f{acc0}, %f{}, %f{}, %f{}}};\n\
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n\
        {{%f{acc1}, %f{}, %f{}, %f{}}},\n\
        {{%r50, %r51, %r52, %r53}},\n\
        {{%r48, %r49}},\n\
        {{%f{acc1}, %f{}, %f{}, %f{}}};",
                acc0 + 1,
                acc0 + 2,
                acc0 + 3,
                acc0 + 1,
                acc0 + 2,
                acc0 + 3,
                acc1 + 1,
                acc1 + 2,
                acc1 + 3,
                acc1 + 1,
                acc1 + 2,
                acc1 + 3,
            );
        }
    }
}

fn emit_epilogue(s: &mut String, n_tiles: usize, half_sums: bool) {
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
            if half_sums {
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
    mul.wide.u32 %rd13, %r43, %r1;\n\
    add.u64 %rd14, %rd13, %rd12;\n\
    shl.b64 %rd14, %rd14, 2;\n\
    add.u64 %rd14, %rd3, %rd14;\n\
    and.pred %p1, %p2, %p4;\n\
    @%p1 st.global.f32 [%rd14], %f1;\n\
    and.pred %p1, %p3, %p4;\n\
    @%p1 st.global.f32 [%rd14+32], %f3;\n\
    mul.wide.u32 %rd15, %r44, %r1;\n\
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
        }
    }
}

fn emit_l2_swizzle(s: &mut String) {
    s.push_str(
        "    mov.u32 %r4, %ctaid.x;\n\
    mov.u32 %r5, %ctaid.y;\n\
    mov.u32 %r36, %nctaid.x;\n\
    mov.u32 %r37, %nctaid.y;\n\
    mad.lo.u32 %r38, %r5, %r36, %r4;\n\
    shl.b32 %r39, %r37, 3;\n\
    div.u32 %r40, %r38, %r39;\n\
    rem.u32 %r41, %r38, %r39;\n\
    shl.b32 %r40, %r40, 3;\n\
    sub.u32 %r42, %r36, %r40;\n\
    min.u32 %r42, %r42, 8;\n\
    rem.u32 %r43, %r41, %r42;\n\
    add.u32 %r4, %r40, %r43;\n\
    div.u32 %r5, %r41, %r42;\n",
    );
}

fn emit_sub_step(s: &mut String, sub: usize, bn128: bool, half_sums: bool) {
    let n_tiles = if bn128 { 8 } else { 4 };
    let b_src_off = sub * 64;
    let q_off = 16 + (sub / 2) * 32;
    let odd = (sub & 1) != 0;

    let _ = writeln!(s, "    // --- sub {sub} ---");
    // 1) Issue Stage B global loads early.
    if bn128 {
        let _ = writeln!(
            s,
            "    ld.global.v4.b32 {{%r50, %r51, %r52, %r53}}, [%rd5+{b_src_off}];\n\
    ld.global.v4.b32 {{%r54, %r55, %r56, %r57}}, [%rd5+{}];",
            b_src_off + 16
        );
    } else {
        let _ = writeln!(s, "    ld.global.v4.b32 {{%r50, %r51, %r52, %r53}}, [%rd5+{b_src_off}];");
    }

    // 2) Branch-free Q4_K (dw, -mw) extracted from hoisted scales (%r70..%r72).
    if sub < 4 {
        let sh = sub * 8;
        if sh == 0 {
            s.push_str(
                "    and.b32 %r38, %r70, 63;\n\
    and.b32 %r39, %r71, 63;\n",
            );
        } else {
            let _ = writeln!(
                s,
                "    shr.u32 %r35, %r70, {sh};\n\
    shr.u32 %r36, %r71, {sh};\n\
    and.b32 %r38, %r35, 63;\n\
    and.b32 %r39, %r36, 63;"
            );
        }
    } else {
        let k = sub - 4;
        let sh = k * 8;
        let sh_top = sh + 6;
        let _ = writeln!(
            s,
            "    shr.u32 %r35, %r72, {sh};\n\
    shr.u32 %r36, %r70, {sh_top};\n\
    shr.u32 %r37, %r71, {sh_top};\n\
    and.b32 %r38, %r35, 15;\n\
    bfi.b32 %r38, %r36, %r38, 4, 2;\n\
    shr.u32 %r39, %r35, 4;\n\
    and.b32 %r39, %r39, 15;\n\
    bfi.b32 %r39, %r37, %r39, 4, 2;"
        );
    }
    s.push_str(
        "    cvt.rn.f32.u32 %f67, %r38;\n\
    mul.f32 %f67, %f65, %f67;\n\
    cvt.rn.f32.u32 %f68, %r39;\n\
    mul.f32 %f68, %f66, %f68;\n\
    neg.f32 %f68, %f68;\n\
    cvt.rn.f16x2.f32 %r61, %f67, %f67;\n\
    cvt.rn.f16x2.f32 %r62, %f68, %f68;\n",
    );

    // 3) Load shared 16B packed Q4_K bytes ONCE per even/odd pair into %r64..%r67.
    if !odd {
        let _ = writeln!(s, "    ld.global.v4.b32 {{%r64, %r65, %r66, %r67}}, [%rd9+{q_off}];");
    }
    for g4 in 0..2usize {
        let w0 = 64 + g4 * 2;
        let w1 = w0 + 1;
        let sm_off = g4 * 16;
        let sh0 = if odd { format!("    shr.u32 %r{w0}, %r{w0}, 4;\n") } else { String::new() };
        let sh1 = if odd { format!("    shr.u32 %r{w1}, %r{w1}, 4;\n") } else { String::new() };
        let _ = writeln!(
            s,
            "{sh0}\
    and.b32 %r41, %r{w0}, 0x000F000F;\n\
    shr.u32 %r42, %r{w0}, 8;\n\
    and.b32 %r42, %r42, 0x000F000F;\n\
    or.b32 %r41, %r41, %r60;\n\
    or.b32 %r42, %r42, %r60;\n\
    sub.rn.f16x2 %r41, %r41, %r60;\n\
    sub.rn.f16x2 %r42, %r42, %r60;\n\
    fma.rn.f16x2 %r41, %r41, %r61, %r62;\n\
    fma.rn.f16x2 %r42, %r42, %r61, %r62;\n\
    prmt.b32 %r43, %r41, %r42, 0x5410;\n\
    prmt.b32 %r44, %r41, %r42, 0x7632;\n\
{sh1}\
    and.b32 %r41, %r{w1}, 0x000F000F;\n\
    shr.u32 %r42, %r{w1}, 8;\n\
    and.b32 %r42, %r42, 0x000F000F;\n\
    or.b32 %r41, %r41, %r60;\n\
    or.b32 %r42, %r42, %r60;\n\
    sub.rn.f16x2 %r41, %r41, %r60;\n\
    sub.rn.f16x2 %r42, %r42, %r60;\n\
    fma.rn.f16x2 %r41, %r41, %r61, %r62;\n\
    fma.rn.f16x2 %r42, %r42, %r61, %r62;\n\
    prmt.b32 %r45, %r41, %r42, 0x5410;\n\
    prmt.b32 %r46, %r41, %r42, 0x7632;\n\
    st.v4.b32 [%rd26+{sm_off}], {{%r43, %r44, %r45, %r46}};"
        );
    }

    if bn128 {
        s.push_str(
            "    st.v4.b32 [%rd27+10240], {%r50, %r51, %r52, %r53};\n\
    st.v4.b32 [%rd27+10256], {%r54, %r55, %r56, %r57};\n",
        );
    } else {
        s.push_str("    st.v4.b32 [%rd27+10240], {%r50, %r51, %r52, %r53};\n");
    }

    s.push_str("    bar.sync 0;\n");

    // 4) Compute with ldmatrix.sync.m8n8.x4 (A) + x2 (B) reused across both M-tiles.
    emit_mma_loop(s, n_tiles, half_sums);

    s.push_str("    bar.sync 0;\n");
}

fn build_ptx_q4k_f16(bn128: bool, half_sums: bool) -> String {
    let tile_n = if bn128 { 128 } else { 64 };
    let n_shift = if bn128 { 7 } else { 6 };
    let w_n_shift = if bn128 { 6 } else { 5 };
    let n_tiles = if bn128 { 8 } else { 4 };
    let n_acc = 2 * n_tiles * 4;
    let n_acc_b32 = 2 * n_tiles * 2;
    let entry = if bn128 { "mm_f16_mma" } else { "mm_f16_mma_64" };
    let rh_decl = if half_sums { format!("\n    .reg .b32 %rh<{}>;", n_acc_b32 + 1) } else { String::new() };

    let mut s = String::with_capacity(65_536);
    let _ = writeln!(
        s,
        r#".version 7.0
.target sm_80
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry {entry}(
    .param .u64 pw,
    .param .u64 px16,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u32 pn
)
{{
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .b32 %r<76>;{rh_decl}
    .reg .b64 %rd<32>;
    .reg .f32 %f<76>;"#
    );
    s.push_str(
        r#"

    cvta.shared.u64 %rd20, smem;"#,
    );
    let _ = writeln!(
        s,
        r#"

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [px16];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r3, [pn];"#
    );
    emit_l2_swizzle(&mut s);
    let _ = writeln!(
        s,
        r#"    mov.u32 %r6, %tid.x;          // 0..255
    shr.u32 %r7, %r6, 5;          // warp_id (0..7)
    and.b32 %r8, %r6, 31;         // lane (0..31)
    shr.u32 %r9, %r8, 2;          // groupID (0..7)
    and.b32 %r10, %r8, 3;         // tid_g (0..3)

    shl.b32 %r11, %r4, 7;         // cta_r0 = cta_x * 128
    shl.b32 %r12, %r5, {n_shift}; // cta_t0 = cta_y * {tile_n}
    sub.u32 %r13, %r1, 1;
    sub.u32 %r14, %r3, 1;

    shr.u32 %r16, %r2, 8;         // super-blocks = cols / 256
    mul.lo.u32 %r17, %r16, 144;   // w_stride (Q4_K bytes/row)
    shl.b32 %r18, %r2, 1;         // x16_stride (f16 bytes/token)

    // Stage A: 2 threads/row -> ar = tid >> 1 (0..127), ahalf = tid & 1.
    shr.u32 %r19, %r6, 1;
    and.b32 %r20, %r6, 1;
    add.u32 %r21, %r11, %r19;
    min.u32 %r21, %r21, %r13;
    mul.wide.u32 %rd4, %r21, %r17;
    add.u64 %rd4, %rd1, %rd4;     // w_stage_row

    shl.b32 %r29, %r20, 4;        // ahalf * 16 bytes into Q4_K chunk
    cvt.u64.u32 %rd6, %r29;
    add.u64 %rd9, %rd4, %rd6;     // w_stage_q_ptr (advances +144 per super-block)

    mul.lo.u32 %r29, %r19, 80;
    shl.b32 %r28, %r20, 5;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd26, %r29;
    add.u64 %rd26, %rd20, %rd26;  // dst_a"#
    );

    if bn128 {
        s.push_str(
            r#"    // Stage B (BN=128): 2 threads/token -> 32 B = 16 f16 per thread.
    add.u32 %r24, %r12, %r19;
    min.u32 %r24, %r24, %r14;
    mul.wide.u32 %rd5, %r24, %r18;
    shl.b32 %r29, %r20, 5;
    cvt.u64.u32 %rd6, %r29;
    add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd5, %rd2, %rd5;
    mov.u64 %rd27, %rd26;
"#,
        );
    } else {
        s.push_str(
            r#"    // Stage B (BN=64): 4 threads/token -> 16 B = 8 f16 per thread.
    shr.u32 %r22, %r6, 2;
    and.b32 %r23, %r6, 3;
    add.u32 %r24, %r12, %r22;
    min.u32 %r24, %r24, %r14;
    mul.wide.u32 %rd5, %r24, %r18;
    shl.b32 %r29, %r23, 4;
    cvt.u64.u32 %rd6, %r29;
    add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd5, %rd2, %rd5;
    mul.lo.u32 %r29, %r22, 80;
    shl.b32 %r28, %r23, 4;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd27, %r29;
    add.u64 %rd27, %rd20, %rd27;
"#,
        );
    }

    let _ = writeln!(
        s,
        r#"    // 4x2 warp grid.
    shr.u32 %r25, %r7, 1;
    and.b32 %r26, %r7, 1;
    shl.b32 %r25, %r25, 5;
    shl.b32 %r26, %r26, {w_n_shift};

    add.u32 %r27, %r25, %r9;
    // ldmatrix shared-space pointers.
    and.b32 %r28, %r8, 15;
    add.u32 %r29, %r25, %r28;
    mul.lo.u32 %r29, %r29, 80;
    shr.u32 %r28, %r8, 4;
    shl.b32 %r28, %r28, 4;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd21, %r29;
    add.u64 %rd21, %rd20, %rd21;
    cvta.to.shared.u64 %rd21, %rd21;

    and.b32 %r28, %r8, 7;
    add.u32 %r29, %r26, %r28;
    mul.lo.u32 %r29, %r29, 80;
    shr.u32 %r28, %r8, 3;
    and.b32 %r28, %r28, 1;
    shl.b32 %r28, %r28, 4;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd22, %r29;
    add.u64 %rd22, %rd20, %rd22;
    cvta.to.shared.u64 %rd22, %rd22;

    mov.b32 %r60, 0x64006400;"#
    );

    if half_sums {
        for i in 1..=n_acc_b32 {
            let _ = writeln!(s, "    mov.b32 %rh{i}, 0;");
        }
    } else {
        for i in 1..=n_acc {
            let _ = writeln!(s, "    mov.f32 %f{i}, 0f00000000;");
        }
    }

    s.push_str(
        "    mov.u32 %r58, 0;\n\
SUPER_LOOP:\n\
    setp.ge.u32 %p1, %r58, %r16;\n\
    @%p1 bra K_DONE;\n\
    ld.global.u16 %h1, [%rd4];\n\
    ld.global.u16 %h2, [%rd4+2];\n\
    ld.global.b32 %r70, [%rd4+4];\n\
    ld.global.b32 %r71, [%rd4+8];\n\
    ld.global.b32 %r72, [%rd4+12];\n\
    cvt.f32.f16 %f65, %h1;\n\
    cvt.f32.f16 %f66, %h2;\n",
    );

    for sub in 0..8usize {
        emit_sub_step(&mut s, sub, bn128, half_sums);
    }

    s.push_str(
        "    add.u64 %rd4, %rd4, 144;\n\
    add.u64 %rd9, %rd9, 144;\n\
    add.u64 %rd5, %rd5, 512;\n\
    add.u32 %r58, %r58, 1;\n\
    bra SUPER_LOOP;\n\
K_DONE:\n\
    shl.b32 %r42, %r10, 1;\n\
    add.u32 %r42, %r42, %r26;\n\
    add.u32 %r42, %r12, %r42;\n",
    );

    emit_epilogue(&mut s, n_tiles, half_sums);

    s.push_str("    ret;\n}\n");
    s
}

fn emit_sub_step_q6k(s: &mut String, sub: usize, bn128: bool, half_sums: bool, load_qh: bool, load_ql: bool) {
    let n_tiles = if bn128 { 8 } else { 4 };
    let b_src_off = sub * 64;
    let hf = sub / 4;
    let g = sub % 4;
    let ql_off = hf * 64 + (g & 1) * 32;
    let qh_off = 128 + hf * 32;
    let qh_shift = g * 2;
    let high_nib = g >= 2;
    let sc_off = 192 + hf * 8 + g * 2;

    let _ = writeln!(s, "    // --- Q6_K sub {sub} ---");
    // 1) Issue Stage B global loads early.
    if bn128 {
        let _ = writeln!(
            s,
            "    ld.global.v4.b32 {{%r50, %r51, %r52, %r53}}, [%rd5+{b_src_off}];\n\
    ld.global.v4.b32 {{%r54, %r55, %r56, %r57}}, [%rd5+{}];",
            b_src_off + 16
        );
    } else {
        let _ = writeln!(s, "    ld.global.v4.b32 {{%r50, %r51, %r52, %r53}}, [%rd5+{b_src_off}];");
    }

    // 2) Per-thread 16-elem Q6_K scale (ahalf=0 -> sc_lo, ahalf=1 -> sc_hi). Strictly byte-safe.
    let _ = writeln!(
        s,
        "    ld.global.s8 %r35, [%rd10+{sc_off}];\n\
    cvt.rn.f32.s32 %f67, %r35;\n\
    mul.f32 %f67, %f65, %f67;\n\
    cvt.rn.f16x2.f32 %r61, %f67, %f67;"
    );

    // 3) Hoisted 2B-aligned u16 qh (once per half) and ql (once per even/odd pair) + f16x2 dequant.
    if load_qh {
        for i in 0..8usize {
            let _ = writeln!(s, "    ld.global.u16 %rqh{i}, [%rd9+{}];", qh_off + i * 2);
        }
    }
    if load_ql {
        for i in 0..8usize {
            let _ = writeln!(s, "    ld.global.u16 %rql{i}, [%rd9+{}];", ql_off + i * 2);
        }
    }
    for g8 in 0..2usize {
        let sm_off = g8 * 16;
        let out_regs = [43, 44, 45, 46];
        for (pair_i, &out_r) in out_regs.iter().enumerate() {
            let idx = g8 * 4 + pair_i;
            let ql_s0 = if high_nib { format!("    shr.u32 %r30, %rql{idx}, 4;\n") } else { format!("    mov.b32 %r30, %rql{idx};\n") };
            let qh_s0 = if qh_shift > 0 {
                format!("    shr.u32 %r32, %rqh{idx}, {qh_shift};\n")
            } else {
                format!("    mov.b32 %r32, %rqh{idx};\n")
            };
            let _ = writeln!(
                s,
                "{ql_s0}\
    and.b32 %r31, %r30, 0x0F00;\n\
    and.b32 %r30, %r30, 15;\n\
    shl.b32 %r31, %r31, 8;\n\
    or.b32 %r30, %r30, %r31;\n\
{qh_s0}\
    and.b32 %r33, %r32, 0x0300;\n\
    and.b32 %r32, %r32, 3;\n\
    shl.b32 %r33, %r33, 12;\n\
    shl.b32 %r32, %r32, 4;\n\
    or.b32 %r32, %r32, %r33;\n\
    or.b32 %r30, %r30, %r32;\n\
    or.b32 %r30, %r30, %r60;\n\
    sub.rn.f16x2 %r30, %r30, %r62;\n\
    mul.rn.f16x2 %r{out_r}, %r30, %r61;"
            );
        }
        let _ = writeln!(s, "    st.v4.b32 [%rd26+{sm_off}], {{%r43, %r44, %r45, %r46}};");
    }

    if bn128 {
        s.push_str(
            "    st.v4.b32 [%rd27+10240], {%r50, %r51, %r52, %r53};\n\
    st.v4.b32 [%rd27+10256], {%r54, %r55, %r56, %r57};\n",
        );
    } else {
        s.push_str("    st.v4.b32 [%rd27+10240], {%r50, %r51, %r52, %r53};\n");
    }

    s.push_str("    bar.sync 0;\n");

    // 4) Compute with ldmatrix.sync.m8n8.x4 (A) + x2 (B) reused across both M-tiles.
    emit_mma_loop(s, n_tiles, half_sums);

    s.push_str("    bar.sync 0;\n");
}

fn build_ptx_q6k_f16(bn128: bool, half_sums: bool) -> String {
    let tile_n = if bn128 { 128 } else { 64 };
    let n_shift = if bn128 { 7 } else { 6 };
    let w_n_shift = if bn128 { 6 } else { 5 };
    let n_tiles = if bn128 { 8 } else { 4 };
    let n_acc = 2 * n_tiles * 4;
    let n_acc_b32 = 2 * n_tiles * 2;
    let entry = if bn128 { "mm_f16_mma" } else { "mm_f16_mma_64" };
    let rh_decl = if half_sums { format!("\n    .reg .b32 %rh<{}>;", n_acc_b32 + 1) } else { String::new() };

    let mut s = String::with_capacity(65_536);
    let _ = writeln!(
        s,
        r#".version 7.0
.target sm_80
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry {entry}(
    .param .u64 pw,
    .param .u64 px16,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u32 pn
)
{{
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .b32 %r<64>;
    .reg .b32 %rqh<8>;
    .reg .b32 %rql<8>;{rh_decl}
    .reg .b64 %rd<32>;
    .reg .f32 %f<72>;"#
    );
    s.push_str(
        r#"

    cvta.shared.u64 %rd20, smem;"#,
    );
    let _ = writeln!(
        s,
        r#"

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [px16];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r3, [pn];"#
    );
    emit_l2_swizzle(&mut s);
    let _ = writeln!(
        s,
        r#"    mov.u32 %r6, %tid.x;          // 0..255
    shr.u32 %r7, %r6, 5;          // warp_id (0..7)
    and.b32 %r8, %r6, 31;         // lane (0..31)
    shr.u32 %r9, %r8, 2;          // groupID (0..7)
    and.b32 %r10, %r8, 3;         // tid_g (0..3)

    shl.b32 %r11, %r4, 7;         // cta_r0 = cta_x * 128
    shl.b32 %r12, %r5, {n_shift}; // cta_t0 = cta_y * {tile_n}
    sub.u32 %r13, %r1, 1;
    sub.u32 %r14, %r3, 1;

    shr.u32 %r16, %r2, 8;         // super-blocks = cols / 256
    mul.lo.u32 %r17, %r16, 210;   // w_stride (Q6_K bytes/row)
    shl.b32 %r18, %r2, 1;         // x16_stride (f16 bytes/token)

    // Stage A: 2 threads/row -> ar = tid >> 1 (0..127), ahalf = tid & 1.
    shr.u32 %r19, %r6, 1;
    and.b32 %r20, %r6, 1;
    add.u32 %r21, %r11, %r19;
    min.u32 %r21, %r21, %r13;
    mul.wide.u32 %rd4, %r21, %r17;
    add.u64 %rd4, %rd1, %rd4;     // w_stage_row

    shl.b32 %r29, %r20, 4;        // ahalf * 16 bytes into ql/qh
    cvt.u64.u32 %rd6, %r29;
    add.u64 %rd9, %rd4, %rd6;     // w_stage_q_ptr (+210 per super-block)
    cvt.u64.u32 %rd6, %r20;       // ahalf (0 or 1) for sc_lo/sc_hi
    add.u64 %rd10, %rd4, %rd6;    // w_stage_sc_ptr (+210 per super-block)

    mul.lo.u32 %r29, %r19, 80;
    shl.b32 %r28, %r20, 5;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd26, %r29;
    add.u64 %rd26, %rd20, %rd26;  // dst_a"#
    );

    if bn128 {
        s.push_str(
            r#"    // Stage B (BN=128): 2 threads/token -> 32 B = 16 f16 per thread.
    add.u32 %r24, %r12, %r19;
    min.u32 %r24, %r24, %r14;
    mul.wide.u32 %rd5, %r24, %r18;
    shl.b32 %r29, %r20, 5;
    cvt.u64.u32 %rd6, %r29;
    add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd5, %rd2, %rd5;
    mov.u64 %rd27, %rd26;
"#,
        );
    } else {
        s.push_str(
            r#"    // Stage B (BN=64): 4 threads/token -> 16 B = 8 f16 per thread.
    shr.u32 %r22, %r6, 2;
    and.b32 %r23, %r6, 3;
    add.u32 %r24, %r12, %r22;
    min.u32 %r24, %r24, %r14;
    mul.wide.u32 %rd5, %r24, %r18;
    shl.b32 %r29, %r23, 4;
    cvt.u64.u32 %rd6, %r29;
    add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd5, %rd2, %rd5;
    mul.lo.u32 %r29, %r22, 80;
    shl.b32 %r28, %r23, 4;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd27, %r29;
    add.u64 %rd27, %rd20, %rd27;
"#,
        );
    }

    let _ = writeln!(
        s,
        r#"    // 4x2 warp grid.
    shr.u32 %r25, %r7, 1;
    and.b32 %r26, %r7, 1;
    shl.b32 %r25, %r25, 5;
    shl.b32 %r26, %r26, {w_n_shift};

    add.u32 %r27, %r25, %r9;
    // ldmatrix shared-space pointers.
    and.b32 %r28, %r8, 15;
    add.u32 %r29, %r25, %r28;
    mul.lo.u32 %r29, %r29, 80;
    shr.u32 %r28, %r8, 4;
    shl.b32 %r28, %r28, 4;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd21, %r29;
    add.u64 %rd21, %rd20, %rd21;
    cvta.to.shared.u64 %rd21, %rd21;

    and.b32 %r28, %r8, 7;
    add.u32 %r29, %r26, %r28;
    mul.lo.u32 %r29, %r29, 80;
    shr.u32 %r28, %r8, 3;
    and.b32 %r28, %r28, 1;
    shl.b32 %r28, %r28, 4;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd22, %r29;
    add.u64 %rd22, %rd20, %rd22;
    cvta.to.shared.u64 %rd22, %rd22;

    mov.b32 %r60, 0x64006400;     // f16x2(1024.0, 1024.0)
    mov.b32 %r62, 0x64206420;     // f16x2(1056.0, 1056.0) -> (q|0x6400) - 0x6420 == q - 32"#
    );

    if half_sums {
        for i in 1..=n_acc_b32 {
            let _ = writeln!(s, "    mov.b32 %rh{i}, 0;");
        }
    } else {
        for i in 1..=n_acc {
            let _ = writeln!(s, "    mov.f32 %f{i}, 0f00000000;");
        }
    }

    s.push_str(
        "    mov.u32 %r58, 0;\n\
SUPER_LOOP:\n\
    setp.ge.u32 %p1, %r58, %r16;\n\
    @%p1 bra K_DONE;\n\
    ld.global.u16 %h1, [%rd4+208];\n\
    cvt.f32.f16 %f65, %h1;\n",
    );

    // Associative K-order 0,2,1,3,4,6,5,7: hoist qh once per half and ql once per even/odd pair.
    for (sub, load_qh, load_ql) in [
        (0usize, true, true),
        (2, false, false),
        (1, false, true),
        (3, false, false),
        (4, true, true),
        (6, false, false),
        (5, false, true),
        (7, false, false),
    ] {
        emit_sub_step_q6k(&mut s, sub, bn128, half_sums, load_qh, load_ql);
    }

    s.push_str(
        "    add.u64 %rd4, %rd4, 210;\n\
    add.u64 %rd9, %rd9, 210;\n\
    add.u64 %rd10, %rd10, 210;\n\
    add.u64 %rd5, %rd5, 512;\n\
    add.u32 %r58, %r58, 1;\n\
    bra SUPER_LOOP;\n\
K_DONE:\n\
    shl.b32 %r42, %r10, 1;\n\
    add.u32 %r42, %r42, %r26;\n\
    add.u32 %r42, %r12, %r42;\n",
    );

    emit_epilogue(&mut s, n_tiles, half_sums);

    s.push_str("    ret;\n}\n");
    s
}

#[allow(clippy::too_many_arguments)]
fn emit_q4k_dequant_into(
    s: &mut String,
    sub: usize,
    q_ptr: &str,
    sc0: u32,
    sc1: u32,
    sc2: u32,
    d_f: u32,
    dm_f: u32,
    qs_base: u32,
    sm_base: usize,
) {
    let q_off = 16 + (sub / 2) * 32;
    let odd = (sub & 1) != 0;
    if sub < 4 {
        let sh = sub * 8;
        if sh == 0 {
            let _ = writeln!(s, "    and.b32 %r38, %r{sc0}, 63;\n    and.b32 %r39, %r{sc1}, 63;");
        } else {
            let _ = writeln!(
                s,
                "    shr.u32 %r35, %r{sc0}, {sh};\n    shr.u32 %r36, %r{sc1}, {sh};\n    and.b32 %r38, %r35, 63;\n    and.b32 %r39, %r36, 63;"
            );
        }
    } else {
        let k = sub - 4;
        let sh = k * 8;
        let sh_top = sh + 6;
        let _ = writeln!(
            s,
            "    shr.u32 %r35, %r{sc2}, {sh};\n    shr.u32 %r36, %r{sc0}, {sh_top};\n    shr.u32 %r37, %r{sc1}, {sh_top};\n\
    and.b32 %r38, %r35, 15;\n    bfi.b32 %r38, %r36, %r38, 4, 2;\n\
    shr.u32 %r39, %r35, 4;\n    and.b32 %r39, %r39, 15;\n    bfi.b32 %r39, %r37, %r39, 4, 2;"
        );
    }
    let _ = writeln!(
        s,
        "    cvt.rn.f32.u32 %f67, %r38;\n    mul.f32 %f67, %f{d_f}, %f67;\n    cvt.rn.f32.u32 %f68, %r39;\n    mul.f32 %f68, %f{dm_f}, %f68;\n    neg.f32 %f68, %f68;\n    cvt.rn.f16x2.f32 %r61, %f67, %f67;\n    cvt.rn.f16x2.f32 %r62, %f68, %f68;"
    );
    if !odd {
        let _ = writeln!(
            s,
            "    ld.global.v4.b32 {{%r{qs_base}, %r{}, %r{}, %r{}}}, [{q_ptr}+{q_off}];",
            qs_base + 1,
            qs_base + 2,
            qs_base + 3
        );
    }
    for g4 in 0..2usize {
        let w0 = qs_base + (g4 as u32) * 2;
        let w1 = w0 + 1;
        let sm_off = sm_base + g4 * 16;
        let sh0 = if odd { format!("    shr.u32 %r{w0}, %r{w0}, 4;\n") } else { String::new() };
        let sh1 = if odd { format!("    shr.u32 %r{w1}, %r{w1}, 4;\n") } else { String::new() };
        let _ = writeln!(
            s,
            "{sh0}\
    and.b32 %r41, %r{w0}, 0x000F000F;\n    shr.u32 %r42, %r{w0}, 8;\n    and.b32 %r42, %r42, 0x000F000F;\n\
    or.b32 %r41, %r41, %r60;\n    or.b32 %r42, %r42, %r60;\n    sub.rn.f16x2 %r41, %r41, %r60;\n    sub.rn.f16x2 %r42, %r42, %r60;\n\
    fma.rn.f16x2 %r41, %r41, %r61, %r62;\n    fma.rn.f16x2 %r42, %r42, %r61, %r62;\n\
    prmt.b32 %r43, %r41, %r42, 0x5410;\n    prmt.b32 %r44, %r41, %r42, 0x7632;\n\
{sh1}\
    and.b32 %r41, %r{w1}, 0x000F000F;\n    shr.u32 %r42, %r{w1}, 8;\n    and.b32 %r42, %r42, 0x000F000F;\n\
    or.b32 %r41, %r41, %r60;\n    or.b32 %r42, %r42, %r60;\n    sub.rn.f16x2 %r41, %r41, %r60;\n    sub.rn.f16x2 %r42, %r42, %r60;\n\
    fma.rn.f16x2 %r41, %r41, %r61, %r62;\n    fma.rn.f16x2 %r42, %r42, %r61, %r62;\n\
    prmt.b32 %r45, %r41, %r42, 0x5410;\n    prmt.b32 %r46, %r41, %r42, 0x7632;\n\
    st.v4.b32 [%rd26+{sm_off}], {{%r43, %r44, %r45, %r46}};"
        );
    }
}

/// PTX for single-pass `Q5_0` `128x64x32` pure-`f16` HMMA (`15,360 B` smem, `cols % 32 == 0`).
/// Eliminates the Pass 1 `dequant_q5_0_f16` launch overhead on small `Q5_0` matrices (e.g. SmolLM2).
pub fn ptx_q50_f16_mma_64() -> String {
    let mut s = String::with_capacity(24_576);
    s.push_str(
        r#".version 7.0
.target sm_80
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry mm_f16_mma_64(
    .param .u64 pw,
    .param .u64 px16,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u32 pn
)
{
    .reg .pred %p<6>;
    .reg .b16 %h<5>;
    .reg .b32 %r<68>;
    .reg .b32 %rh<17>;
    .reg .b64 %rd<28>;
    .reg .f32 %f<6>;

    cvta.shared.u64 %rd20, smem;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [px16];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r3, [pn];
"#,
    );
    emit_l2_swizzle(&mut s);
    s.push_str(
        r#"    mov.u32 %r6, %tid.x;          // 0..255
    shr.u32 %r7, %r6, 5;          // warp (0..7)
    and.b32 %r8, %r6, 31;         // lane (0..31)
    shr.u32 %r9, %r8, 2;          // groupID (0..7)
    and.b32 %r10, %r8, 3;         // tid_g (0..3)

    shl.b32 %r11, %r4, 7;         // cta_r0 = cta_x * 128
    shl.b32 %r12, %r5, 6;         // cta_t0 = cta_y * 64
    sub.u32 %r13, %r1, 1;
    sub.u32 %r14, %r3, 1;

    shr.u32 %r16, %r2, 5;         // n_k32 = cols / 32
    mul.lo.u32 %r17, %r16, 22;    // row_bytes_w = n_k32 * 22
    shl.b32 %r18, %r2, 1;         // row_stride_b = cols * 2

    // Stage A (Q5_0, 22B/blk, 2B-aligned): 2 thr/row (ahalf=0 -> elems 0..15, ahalf=1 -> 16..31).
    shr.u32 %r19, %r6, 1;         // ar (0..127)
    and.b32 %r20, %r6, 1;         // ahalf (0..1)
    add.u32 %r21, %r11, %r19;
    min.u32 %r21, %r21, %r13;
    mul.wide.u32 %rd4, %r21, %r17;
    add.u64 %rd4, %rd1, %rd4;     // w_row_ptr

    shl.b32 %r29, %r20, 1;        // ahalf * 2
    add.u32 %r29, %r29, 2;        // qh_half offset (2 or 4)
    cvt.u64.u32 %rd6, %r29;
    add.u64 %rd9, %rd4, %rd6;     // w_qh_half_ptr (2B-aligned)
    add.u64 %rd10, %rd4, 6;       // w_qs_ptr (2B-aligned)

    mul.lo.u32 %r29, %r19, 80;
    shl.b32 %r28, %r20, 5;        // ahalf * 16 * 2B
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd26, %r29;
    add.u64 %rd26, %rd20, %rd26;  // dst_a

    // Stage B (BN=64): 4 thr/token -> 16 B = 8 f16.
    shr.u32 %r22, %r6, 2;
    and.b32 %r23, %r6, 3;
    add.u32 %r24, %r12, %r22;
    min.u32 %r24, %r24, %r14;
    mul.wide.u32 %rd5, %r24, %r18;
    shl.b32 %r29, %r23, 4;
    cvt.u64.u32 %rd6, %r29;
    add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd5, %rd2, %rd5;
    mul.lo.u32 %r29, %r22, 80;
    shl.b32 %r28, %r23, 4;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd27, %r29;
    add.u64 %rd27, %rd20, %rd27;  // dst_b (stored at +10240)

    // 4x2 warp grid.
    shr.u32 %r25, %r7, 1;
    and.b32 %r26, %r7, 1;
    shl.b32 %r25, %r25, 5;
    shl.b32 %r26, %r26, 5;
    add.u32 %r27, %r25, %r9;

    // ldmatrix shared-space pointers.
    and.b32 %r28, %r8, 15;
    add.u32 %r29, %r25, %r28;
    mul.lo.u32 %r29, %r29, 80;
    shr.u32 %r28, %r8, 4;
    shl.b32 %r28, %r28, 4;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd21, %r29;
    add.u64 %rd21, %rd20, %rd21;
    cvta.to.shared.u64 %rd21, %rd21;

    and.b32 %r28, %r8, 7;
    add.u32 %r29, %r26, %r28;
    mul.lo.u32 %r29, %r29, 80;
    shr.u32 %r28, %r8, 3;
    and.b32 %r28, %r28, 1;
    shl.b32 %r28, %r28, 4;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd22, %r29;
    add.u64 %rd22, %rd20, %rd22;
    cvta.to.shared.u64 %rd22, %rd22;

    shl.b32 %r30, %r20, 2;        // shift = ahalf * 4 (0 or 4)
"#,
    );
    for i in 1..=16usize {
        let _ = writeln!(s, "    mov.b32 %rh{i}, 0;");
    }
    s.push_str(
        "    mov.u32 %r58, 0;\n\
K_LOOP:\n\
    setp.ge.u32 %p1, %r58, %r16;\n\
    @%p1 bra K_DONE;\n\
    ld.global.v4.b32 {%r60, %r61, %r62, %r63}, [%rd5];\n\
    ld.global.u16 %h1, [%rd4];\n\
    cvt.f32.f16 %f1, %h1;\n\
    ld.global.u16 %h2, [%rd9];\n\
    cvt.u32.u16 %r31, %h2;\n",
    );
    for i in 0..8usize {
        let off = i * 2;
        let out_r = 35 + i;
        let b0 = i * 2;
        let b1 = i * 2 + 1;
        let _ = writeln!(
            s,
            "    ld.global.u16 %r32, [%rd10+{off}];\n\
    shr.u32 %r32, %r32, %r30;\n\
    and.b32 %r33, %r32, 15;\n\
    shr.u32 %r32, %r32, 8;\n\
    and.b32 %r32, %r32, 15;\n\
    shr.u32 %r34, %r31, {b0};\n\
    and.b32 %r34, %r34, 1;\n\
    bfi.b32 %r33, %r34, %r33, 4, 1;\n\
    shr.u32 %r34, %r31, {b1};\n\
    and.b32 %r34, %r34, 1;\n\
    bfi.b32 %r32, %r34, %r32, 4, 1;\n\
    sub.s32 %r33, %r33, 16;\n\
    sub.s32 %r32, %r32, 16;\n\
    cvt.rn.f32.s32 %f2, %r33;\n\
    cvt.rn.f32.s32 %f3, %r32;\n\
    mul.f32 %f2, %f2, %f1;\n\
    mul.f32 %f3, %f3, %f1;\n\
    cvt.rn.f16x2.f32 %r{out_r}, %f3, %f2;"
        );
    }
    s.push_str(
        "    st.v4.b32 [%rd26], {%r35, %r36, %r37, %r38};\n\
    st.v4.b32 [%rd26+16], {%r39, %r40, %r41, %r42};\n\
    st.v4.b32 [%rd27+10240], {%r60, %r61, %r62, %r63};\n\
    bar.sync 0;\n",
    );
    emit_mma_loop(&mut s, 4, true);
    s.push_str(
        "    bar.sync 0;\n\
    add.u64 %rd4, %rd4, 22;\n\
    add.u64 %rd9, %rd9, 22;\n\
    add.u64 %rd10, %rd10, 22;\n\
    add.u64 %rd5, %rd5, 64;\n\
    add.u32 %r58, %r58, 1;\n\
    bra K_LOOP;\n\
K_DONE:\n\
    shl.b32 %r42, %r10, 1;\n\
    add.u32 %r42, %r42, %r26;\n\
    add.u32 %r42, %r12, %r42;\n",
    );
    emit_epilogue(&mut s, 4, true);
    s.push_str("    ret;\n}\n");
    s
}

/// Generates pure-PTX `sm_80` fused `Q4_K` `gate_up_glu` (`128x64x32`, `25,600 B` smem, pure `f16` acc).
/// Stages `B` (`x_f16`) once per `sub=0..7`, accumulates both `gate` (`%rh1..16`) and `up` (`%rh17..32`),
/// applies SiLU (`gelu==0`) or tanh-GeLU (`gelu!=0`) in epilogue registers, and writes `out_f16` directly.
pub fn ptx_q4k_gate_up_glu_f16() -> String {
    let neg_log2e = format!("0f{:08X}", (-std::f32::consts::LOG2_E).to_bits());
    let c3 = format!("0f{:08X}", 0.044_715_f32.to_bits());
    let neg_k = format!("0f{:08X}", (-2.0_f32 * (2.0_f32 / std::f32::consts::PI).sqrt() * std::f32::consts::LOG2_E).to_bits());
    let mut s = String::with_capacity(65_536);
    s.push_str(
        r#".version 7.0
.target sm_80
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry mm_f16_q4k_gate_up_glu(
    .param .u64 pw_gate,
    .param .u64 pw_up,
    .param .u64 px16,
    .param .u64 pout_f16,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u32 pn,
    .param .u32 pgelu
)
{
    .reg .pred %p<7>;
    .reg .b16 %h<6>;
    .reg .b32 %r<88>;
    .reg .b32 %rh<33>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<72>;

    cvta.shared.u64 %rd20, smem;

    ld.param.u64 %rd1, [pw_gate];
    ld.param.u64 %rd17, [pw_up];
    ld.param.u64 %rd2, [px16];
    ld.param.u64 %rd3, [pout_f16];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r3, [pn];
    ld.param.u32 %r34, [pgelu];
    setp.ne.u32 %p6, %r34, 0;
"#,
    );
    emit_l2_swizzle(&mut s);
    s.push_str(
        r#"    mov.u32 %r6, %tid.x;
    shr.u32 %r7, %r6, 5;
    and.b32 %r8, %r6, 31;
    shr.u32 %r9, %r8, 2;
    and.b32 %r10, %r8, 3;

    shl.b32 %r11, %r4, 7;         // cta_r0 = cta_x * 128
    shl.b32 %r12, %r5, 6;         // cta_t0 = cta_y * 64
    sub.u32 %r13, %r1, 1;
    sub.u32 %r14, %r3, 1;

    shr.u32 %r16, %r2, 8;         // super-blocks = cols / 256
    mul.lo.u32 %r17, %r16, 144;
    shl.b32 %r18, %r2, 1;

    // Stage A (gate & up): 2 thr/row.
    shr.u32 %r19, %r6, 1;
    and.b32 %r20, %r6, 1;
    add.u32 %r21, %r11, %r19;
    min.u32 %r21, %r21, %r13;
    mul.wide.u32 %rd4, %r21, %r17;
    add.u64 %rd10, %rd17, %rd4;   // w_up_row
    add.u64 %rd4, %rd1, %rd4;     // w_gate_row

    shl.b32 %r29, %r20, 4;
    cvt.u64.u32 %rd6, %r29;
    add.u64 %rd9, %rd4, %rd6;     // w_gate_q_ptr
    add.u64 %rd11, %rd10, %rd6;   // w_up_q_ptr

    mul.lo.u32 %r29, %r19, 80;
    shl.b32 %r28, %r20, 5;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd26, %r29;
    add.u64 %rd26, %rd20, %rd26;  // dst_a_gate (dst_a_up = +10240)

    // Stage B (BN=64): 4 thr/token -> 16 B = 8 f16.
    shr.u32 %r22, %r6, 2;
    and.b32 %r23, %r6, 3;
    add.u32 %r24, %r12, %r22;
    min.u32 %r24, %r24, %r14;
    mul.wide.u32 %rd5, %r24, %r18;
    shl.b32 %r29, %r23, 4;
    cvt.u64.u32 %rd6, %r29;
    add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd5, %rd2, %rd5;
    mul.lo.u32 %r29, %r22, 80;
    shl.b32 %r28, %r23, 4;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd27, %r29;
    add.u64 %rd27, %rd20, %rd27;  // dst_b (stored at +20480)

    // 4x2 warp grid.
    shr.u32 %r25, %r7, 1;
    and.b32 %r26, %r7, 1;
    shl.b32 %r25, %r25, 5;
    shl.b32 %r26, %r26, 5;
    add.u32 %r27, %r25, %r9;

    // ldmatrix shared-space pointers.
    and.b32 %r28, %r8, 15;
    add.u32 %r29, %r25, %r28;
    mul.lo.u32 %r29, %r29, 80;
    shr.u32 %r28, %r8, 4;
    shl.b32 %r28, %r28, 4;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd21, %r29;
    add.u64 %rd21, %rd20, %rd21;
    cvta.to.shared.u64 %rd21, %rd21;

    and.b32 %r28, %r8, 7;
    add.u32 %r29, %r26, %r28;
    mul.lo.u32 %r29, %r29, 80;
    shr.u32 %r28, %r8, 3;
    and.b32 %r28, %r28, 1;
    shl.b32 %r28, %r28, 4;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd22, %r29;
    add.u64 %rd22, %rd20, %rd22;
    cvta.to.shared.u64 %rd22, %rd22;

    mov.b32 %r60, 0x64006400;
"#,
    );
    for i in 1..=32usize {
        let _ = writeln!(s, "    mov.b32 %rh{i}, 0;");
    }
    s.push_str(
        "    mov.u32 %r58, 0;\n\
SUPER_LOOP:\n\
    setp.ge.u32 %p1, %r58, %r16;\n\
    @%p1 bra K_DONE;\n\
    ld.global.u16 %h1, [%rd4];\n\
    ld.global.u16 %h2, [%rd4+2];\n\
    ld.global.b32 %r70, [%rd4+4];\n\
    ld.global.b32 %r71, [%rd4+8];\n\
    ld.global.b32 %r72, [%rd4+12];\n\
    cvt.f32.f16 %f65, %h1;\n\
    cvt.f32.f16 %f66, %h2;\n\
    ld.global.u16 %h3, [%rd10];\n\
    ld.global.u16 %h4, [%rd10+2];\n\
    ld.global.b32 %r73, [%rd10+4];\n\
    ld.global.b32 %r74, [%rd10+8];\n\
    ld.global.b32 %r75, [%rd10+12];\n\
    cvt.f32.f16 %f69, %h3;\n\
    cvt.f32.f16 %f70, %h4;\n",
    );
    for sub in 0..8usize {
        let b_src_off = sub * 64;
        let _ = writeln!(s, "    // --- glu sub {sub} ---\n    ld.global.v4.b32 {{%r80, %r81, %r82, %r83}}, [%rd5+{b_src_off}];");
        emit_q4k_dequant_into(&mut s, sub, "%rd9", 70, 71, 72, 65, 66, 64, 0);
        emit_q4k_dequant_into(&mut s, sub, "%rd11", 73, 74, 75, 69, 70, 76, 10240);
        s.push_str("    st.v4.b32 [%rd27+20480], {%r80, %r81, %r82, %r83};\n    bar.sync 0;\n");
        for kk in 0..2usize {
            let k_b = kk * 32;
            let _ = writeln!(
                s,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r44, %r45, %r46, %r47}}, [%rd21+{k_b}];\n\
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r50, %r51, %r52, %r53}}, [%rd21+{}];\n\
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r54, %r55, %r56, %r57}}, [%rd21+{}];\n\
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r84, %r85, %r86, %r87}}, [%rd21+{}];",
                1280 + k_b,
                10240 + k_b,
                11520 + k_b
            );
            // %r84..%r87 holds A_up m-tile 1 so %r58 (loop ctr) and %r60 (0x64006400) stay intact.
            for nt in 0..4usize {
                let b_off = 20480 + nt * 640 + k_b;
                let hg0 = nt * 2 + 1;
                let hg1 = (4 + nt) * 2 + 1;
                let hu0 = hg0 + 16;
                let hu1 = hg1 + 16;
                let _ = writeln!(
                    s,
                    "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%r48, %r49}}, [%rd22+{b_off}];\n\
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%rh{hg0}, %rh{}}}, {{%r44, %r45, %r46, %r47}}, {{%r48, %r49}}, {{%rh{hg0}, %rh{}}};\n\
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%rh{hg1}, %rh{}}}, {{%r50, %r51, %r52, %r53}}, {{%r48, %r49}}, {{%rh{hg1}, %rh{}}};\n\
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%rh{hu0}, %rh{}}}, {{%r54, %r55, %r56, %r57}}, {{%r48, %r49}}, {{%rh{hu0}, %rh{}}};\n\
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%rh{hu1}, %rh{}}}, {{%r84, %r85, %r86, %r87}}, {{%r48, %r49}}, {{%rh{hu1}, %rh{}}};",
                    hg0 + 1, hg0 + 1, hg1 + 1, hg1 + 1, hu0 + 1, hu0 + 1, hu1 + 1, hu1 + 1
                );
            }
        }
        s.push_str("    bar.sync 0;\n");
    }
    s.push_str(
        "    add.u64 %rd4, %rd4, 144;\n    add.u64 %rd9, %rd9, 144;\n    add.u64 %rd10, %rd10, 144;\n    add.u64 %rd11, %rd11, 144;\n\
    add.u64 %rd5, %rd5, 512;\n    add.u32 %r58, %r58, 1;\n    bra SUPER_LOOP;\n\
K_DONE:\n\
    shl.b32 %r42, %r10, 1;\n    add.u32 %r42, %r42, %r26;\n    add.u32 %r42, %r12, %r42;\n",
    );
    for mt in 0..2usize {
        let mr = mt * 16;
        let _ = writeln!(
            s,
            "    add.u32 %r40, %r11, %r27;\n    add.u32 %r40, %r40, {mr};\n    add.u32 %r41, %r40, 8;\n\
    setp.lt.u32 %p2, %r40, %r1;\n    setp.lt.u32 %p3, %r41, %r1;\n    cvt.u64.u32 %rd12, %r40;"
        );
        for nt in 0..4usize {
            let off_t = nt * 8;
            let hg0 = (mt * 4 + nt) * 2 + 1;
            let hg1 = hg0 + 1;
            let hu0 = hg0 + 16;
            let hu1 = hg1 + 16;
            let _ = writeln!(
                s,
                "    add.u32 %r43, %r42, {off_t};\n    add.u32 %r44, %r43, 1;\n\
    setp.lt.u32 %p4, %r43, %r3;\n    setp.lt.u32 %p5, %r44, %r3;\n\
    mul.wide.u32 %rd13, %r43, %r1;\n    add.u64 %rd14, %rd13, %rd12;\n    shl.b64 %rd14, %rd14, 1;\n    add.u64 %rd14, %rd3, %rd14;\n\
    mul.wide.u32 %rd15, %r44, %r1;\n    add.u64 %rd16, %rd15, %rd12;\n    shl.b64 %rd16, %rd16, 1;\n    add.u64 %rd16, %rd3, %rd16;\n"
            );
            for (i, (hrg, hru, dst, rpred, tpred)) in [
                (hg0, hu0, "%rd14", "%p2", "%p4"),
                (hg0, hu0, "%rd16", "%p2", "%p5"),
                (hg1, hu1, "%rd14+16", "%p3", "%p4"),
                (hg1, hu1, "%rd16+16", "%p3", "%p5"),
            ]
            .iter()
            .enumerate()
            {
                let pick = if (i & 1) == 0 { "%h1" } else { "%h2" };
                let upick = if (i & 1) == 0 { "%h3" } else { "%h4" };
                let lbl = format!("GLU_S_{mt}_{nt}_{i}");
                let lbl_d = format!("GLU_D_{mt}_{nt}_{i}");
                let _ = writeln!(
                    s,
                    "    mov.b32 {{%h1, %h2}}, %rh{hrg};\n    mov.b32 {{%h3, %h4}}, %rh{hru};\n\
    cvt.f32.f16 %f1, {pick};\n    cvt.f32.f16 %f2, {upick};\n\
    @!%p6 bra {lbl};\n\
    mul.f32 %f3, %f1, %f1;\n    mul.f32 %f3, %f3, %f1;\n    fma.rn.f32 %f4, %f3, {c3}, %f1;\n    mul.f32 %f4, %f4, {neg_k};\n\
    bra {lbl_d};\n\
{lbl}:\n\
    mul.f32 %f4, %f1, {neg_log2e};\n\
{lbl_d}:\n\
    ex2.approx.f32 %f5, %f4;\n    add.f32 %f5, %f5, 0f3F800000;\n    div.rn.f32 %f6, %f1, %f5;\n    mul.f32 %f6, %f6, %f2;\n\
    cvt.rn.f16.f32 %h5, %f6;\n\
    and.pred %p1, {rpred}, {tpred};\n    @%p1 st.global.u16 [{dst}], %h5;"
                );
            }
        }
    }
    s.push_str("    ret;\n}\n");
    s
}

/// Lazily compiles and launches `sm_80`+ FP16 Tensor Core `Q4_K` GEMM.
pub struct F16MmaMatmul {
    api: Arc<GraphApi>,
    cc: u32,
    cache: Mutex<F16MmaCache>,
}

#[derive(Default)]
struct F16MmaCache {
    cast_fn: Option<*mut c_void>,
    gate_up_glu_fn: Option<*mut c_void>,
    funcs: HashMap<GgmlType, *mut c_void>,
    funcs_64: HashMap<GgmlType, *mut c_void>,
}

// SAFETY: driver function handles are immutable once loaded on the context.
unsafe impl Send for F16MmaCache {}
// SAFETY: mutable access to `cache` is serialized by `Mutex`.
unsafe impl Send for F16MmaMatmul {}
unsafe impl Sync for F16MmaMatmul {}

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

impl F16MmaMatmul {
    pub fn new(api: Arc<GraphApi>, cc: u32) -> F16MmaMatmul {
        F16MmaMatmul { api, cc, cache: Mutex::new(F16MmaCache::default()) }
    }

    pub fn is_available(&self) -> bool {
        is_available(self.cc)
    }

    /// Casts `count` (must be even) `f32` activations to `f16` into `dst_f16`.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `count * 4` (`src_f32`) and `count * 2` (`dst_f16`).
    pub unsafe fn cast_f32_to_f16(&self, stream: &Stream, src_f32: DevPtr, dst_f16: DevPtr, count: usize) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        if count % 2 != 0 {
            return Err(format!("cast_f32_to_f16 count {count} must be even"));
        }
        let cast_fn = {
            let mut st = self.cache.lock().map_err(|_| "f16 mma cache poisoned".to_string())?;
            if let Some(f) = st.cast_fn {
                f
            } else {
                let f = load_entry(&self.api, &ptx_cast_f32_to_f16(), "cast_f32_to_f16")?;
                st.cast_fn = Some(f);
                f
            }
        };
        let (mut src, mut dst, mut pairs) = (src_f32, dst_f16, (count / 2) as u32);
        let mut params: [*mut c_void; 3] =
            [std::ptr::from_mut(&mut src).cast(), std::ptr::from_mut(&mut dst).cast(), std::ptr::from_mut(&mut pairs).cast()];
        let grid = pairs.div_ceil(256).max(1);
        if (self.api.launch)(cast_fn, grid, 1, 1, 256, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("cast_f32_to_f16 launch failed".into());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_variant(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: DevPtr,
        x_f16: DevPtr,
        y: DevPtr,
        rows: usize,
        cols: usize,
        n: usize,
        bn128: bool,
    ) -> Result<(), String> {
        if !self.is_available() {
            return Err(format!("sm_80 f16 MMA requires compute capability >= 8.0 (got {})", self.cc));
        }
        if rows == 0 || cols == 0 || n == 0 {
            return Ok(());
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported weight type {ty:?}"))?;
        let ok_ty = if bn128 { supports(ty) } else { supports_64(ty) };
        if !ok_ty {
            return Err(format!("no sm_80 f16 MMA kernel for {ty:?}"));
        }
        let need_256 = !matches!(ty, GgmlType::Q5_0);
        if cols % k.be != 0 || cols % 32 != 0 || (need_256 && cols % 256 != 0) {
            return Err(format!("cols {cols} not divisible by block size {}", k.be));
        }
        let mma_fn = {
            let mut st = self.cache.lock().map_err(|_| "f16 mma cache poisoned".to_string())?;
            let map = if bn128 { &mut st.funcs } else { &mut st.funcs_64 };
            if let Some(f) = map.get(&ty) {
                *f
            } else {
                let (src, entry) = if bn128 {
                    (ptx_module(ty).ok_or_else(|| format!("no sm_80 f16 MMA PTX for {ty:?}"))?, "mm_f16_mma")
                } else if matches!(ty, GgmlType::Q5_0) {
                    (ptx_q50_f16_mma_64(), "mm_f16_mma_64")
                } else {
                    (ptx_module_64(ty).ok_or_else(|| format!("no sm_80 f16 MMA64 PTX for {ty:?}"))?, "mm_f16_mma_64")
                };
                let f = load_entry(&self.api, &src, entry)?;
                map.insert(ty, f);
                f
            }
        };
        let (mut w_ptr, mut x_ptr, mut y_ptr) = (w, x_f16, y);
        let (mut rows_u, mut cols_u, mut n_u) = (rows as u32, cols as u32, n as u32);
        let mut params: [*mut c_void; 6] = [
            std::ptr::from_mut(&mut w_ptr).cast(),
            std::ptr::from_mut(&mut x_ptr).cast(),
            std::ptr::from_mut(&mut y_ptr).cast(),
            std::ptr::from_mut(&mut rows_u).cast(),
            std::ptr::from_mut(&mut cols_u).cast(),
            std::ptr::from_mut(&mut n_u).cast(),
        ];
        let tile_n = if bn128 { 128 } else { 64 };
        let smem = if bn128 { SMEM_BYTES } else { SMEM_BYTES_64 };
        let gx = rows.div_ceil(TILE_M) as u32;
        let gy = n.div_ceil(tile_n) as u32;
        if (self.api.launch)(mma_fn, gx, gy, 1, 256, 1, 1, smem, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err(format!("mm_f16_mma launch failed for {ty:?}"));
        }
        Ok(())
    }

    /// Launches `128x128x32` FP16 Tensor Core GEMM on pre-cast `x_f16`.
    ///
    /// # Safety
    /// Device pointers must be valid and properly sized.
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
        self.launch_variant(stream, ty, w, x_f16, y, rows, cols, n, true)
    }

    /// Launches fused `Q4_K` `gate_up_glu` (`128x64x32`, `25,600 B` smem) writing `out_f16` directly.
    ///
    /// # Safety
    /// Device pointers must be valid and properly sized (`w_gate`/`w_up`: `rows * cols`, `x_f16`: `n * cols * 2`, `out_f16`: `n * rows * 2`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f16_gate_up_glu_f16(
        &self,
        stream: &Stream,
        w_gate: DevPtr,
        w_up: DevPtr,
        x_f16: DevPtr,
        out_f16: DevPtr,
        rows: usize,
        cols: usize,
        n: usize,
        gelu: bool,
    ) -> Result<(), String> {
        if !self.is_available() {
            return Err(format!("sm_80 f16 gate_up_glu requires compute capability >= 8.0 (got {})", self.cc));
        }
        if rows == 0 || cols == 0 || n == 0 {
            return Ok(());
        }
        if cols % 256 != 0 {
            return Err(format!("cols {cols} not divisible by 256"));
        }
        let func = {
            let mut st = self.cache.lock().map_err(|_| "f16 mma cache poisoned".to_string())?;
            if let Some(f) = st.gate_up_glu_fn {
                f
            } else {
                let f = load_entry(&self.api, &ptx_q4k_gate_up_glu_f16(), "mm_f16_q4k_gate_up_glu")?;
                st.gate_up_glu_fn = Some(f);
                f
            }
        };
        let (mut wg, mut wu, mut xp, mut op) = (w_gate, w_up, x_f16, out_f16);
        let (mut rows_u, mut cols_u, mut n_u, mut gelu_u) = (rows as u32, cols as u32, n as u32, u32::from(gelu));
        let mut params: [*mut c_void; 8] = [
            std::ptr::from_mut(&mut wg).cast(),
            std::ptr::from_mut(&mut wu).cast(),
            std::ptr::from_mut(&mut xp).cast(),
            std::ptr::from_mut(&mut op).cast(),
            std::ptr::from_mut(&mut rows_u).cast(),
            std::ptr::from_mut(&mut cols_u).cast(),
            std::ptr::from_mut(&mut n_u).cast(),
            std::ptr::from_mut(&mut gelu_u).cast(),
        ];
        let gx = rows.div_ceil(TILE_M) as u32;
        let gy = n.div_ceil(64) as u32;
        if (self.api.launch)(func, gx, gy, 1, 256, 1, 1, SMEM_BYTES_GLU, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("mm_f16_q4k_gate_up_glu launch failed".into());
        }
        Ok(())
    }

    /// Launches `128x64x32` FP16 Tensor Core GEMM on pre-cast `x_f16`.
    ///
    /// # Safety
    /// Device pointers must be valid and properly sized.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f16_64(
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
        self.launch_variant(stream, ty, w, x_f16, y, rows, cols, n, false)
    }

    /// Casts `x_f32` into `x16_scratch` (`n * cols * 2` bytes) and runs [`Self::gemm_f16`].
    ///
    /// # Safety
    /// All device pointers must be valid and properly sized.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm(
        &self,
        stream: &Stream,
        ty: GgmlType,
        w: DevPtr,
        x_f32: DevPtr,
        y: DevPtr,
        x16_scratch: DevPtr,
        rows: usize,
        cols: usize,
        n: usize,
    ) -> Result<(), String> {
        self.cast_f32_to_f16(stream, x_f32, x16_scratch, n * cols)?;
        self.gemm_f16(stream, ty, w, x16_scratch, y, rows, cols, n)
    }
}

#[cfg(test)]
mod tests {
    use super::super::buf::DevPool;
    use super::super::matmul_mma_64::Mma64Matmul;
    use super::*;
    use infer_core::quant::dequantize_row;
    use std::time::Instant;

    #[test]
    fn f16_mma_ptx_and_gates_are_well_formed() {
        assert!(!is_available(52));
        assert!(!is_available(75));
        assert!(is_available(80) || std::env::var_os("DRAGGY_CUDA_NO_F16_MMA").is_some());
        assert!(supports(GgmlType::Q4K));
        assert!(supports(GgmlType::Q6K));
        assert!(!supports(GgmlType::F32));
        for src in [
            ptx_cast_f32_to_f16(),
            ptx_q4k_gate_up_glu_f16(),
            ptx_module(GgmlType::Q4K).unwrap(),
            ptx_module_64(GgmlType::Q4K).unwrap(),
            ptx_module(GgmlType::Q6K).unwrap(),
            ptx_module_64(GgmlType::Q6K).unwrap(),
        ] {
            assert!(src.contains(".version 7.0"));
            assert!(src.contains(".target sm_80"));
            assert!(!src.contains("{{"));
            assert!(!src.contains("}}"));
            assert!(!src.contains("tanh.approx"));
            assert!(!src.contains("bf16"));
            let opens = src.bytes().filter(|&b| b == b'{').count();
            let closes = src.bytes().filter(|&b| b == b'}').count();
            assert_eq!(opens, closes, "unbalanced braces");
            for line in src.lines() {
                let t = line.trim();
                if let Some(rest) = t.strip_prefix("mad.").or_else(|| t.strip_prefix("add.")).or_else(|| t.strip_prefix("mul.")) {
                    assert!(!rest.contains("%tid.") && !rest.contains("%ctaid.") && !rest.contains("%ntid."), "special reg in {t}");
                }
                if let Some(target) = t.strip_prefix("bra ").or_else(|| t.split_once("bra ").map(|(_, r)| r)) {
                    let lbl = target.trim_end_matches(';');
                    assert!(src.contains(&format!("{lbl}:")), "missing label {lbl}");
                }
            }
        }
        let g = ptx_module_with(GgmlType::Q4K, true).unwrap();
        assert!(g.contains(".extern .shared .align 16 .b8 smem[];"));
        assert!(g.contains("cvta.shared.u64"));
        assert!(g.contains("bar.sync 0;"));
        assert!(g.contains("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16"));
        let g32 = ptx_module_with(GgmlType::Q4K, false).unwrap();
        assert!(g32.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"));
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
    fn cuda_gpu_f16_mma_matches_cpu_and_benches() {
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
                eprintln!("compute capability {cc} < 80, skipping f16 mma test");
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 256 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let f16m = F16MmaMatmul::new(api.clone(), cc);
                let i8m = Mma64Matmul::new(api.clone(), cc);
                let k = ptx::kernel(GgmlType::Q4K).unwrap();
                let mut seed = 521u64;

                let f16_round = |v: f32| -> f32 {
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
                };

                // 1) Parity for BOTH unrolled ldmatrix 128x64 and 128x128 variants.
                for (rows, cols, n) in [(100usize, 256usize, 65usize), (100, 512, 65), (2048, 512, 512)] {
                    let rb = cols / k.be * k.bs;
                    let mut w: Vec<u8> = (0..rows * rb).map(|_| lcg(&mut seed) as u8).collect();
                    for r in 0..rows {
                        for b in 0..cols / k.be {
                            for o in [0usize, 2] {
                                let h = 0x3000u16 + (lcg(&mut seed) % 0x0600) as u16;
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
                    f16m.cast_f32_to_f16(&stream, dx, dx16, n * cols).unwrap();

                    for bn128 in [false, true] {
                        if bn128 {
                            f16m.gemm_f16(&stream, GgmlType::Q4K, dw, dx16, dy, rows, cols, n).unwrap();
                        } else {
                            f16m.gemm_f16_64(&stream, GgmlType::Q4K, dw, dx16, dy, rows, cols, n).unwrap();
                        }
                        let mut got = vec![0f32; n * rows];
                        stream.dtoh_async(f32_bytes_mut(&mut got), dy).unwrap();
                        stream.sync().unwrap();

                        let mut wf = vec![0f32; cols];
                        let row_picks = if rows > 128 { [0usize, 31, 63, 127, 128, rows - 1] } else { [0, 15, 31, 63, 64, rows - 1] };
                        for t in [0usize, n / 2, n - 1] {
                            for r in row_picks {
                                dequantize_row(GgmlType::Q4K, &w[r * rb..(r + 1) * rb], &mut wf);
                                let want_f16: f64 =
                                    wf.iter().zip(&x[t * cols..]).map(|(a, b)| f16_round(*a) as f64 * f16_round(*b) as f64).sum();
                                let abs_sum: f64 = wf.iter().zip(&x[t * cols..]).map(|(a, b)| a.abs() as f64 * b.abs() as f64).sum();
                                let g = got[t * rows + r] as f64;
                                assert!(
                                    (g - want_f16).abs() < 2e-3 * (1.0 + abs_sum),
                                    "bn128={bn128} rows={rows} cols={cols} n={n} t={t} r={r}: gpu {g} f16_ref {want_f16} abs_sum {abs_sum}"
                                );
                            }
                        }
                    }
                    pool.reset();
                }

                // 2) Micro-bench comparing INT8 64x64 vs unrolled ldmatrix f16 128x64 vs 128x128.
                for (rows, cols, n, iters) in [
                    (2048usize, 2048usize, 512usize, 80usize),
                    (4096, 2048, 512, 60),
                    (8192, 2048, 512, 40),
                    (2048, 2048, 1024, 50),
                    (4096, 2048, 1024, 30),
                    (8192, 2048, 1024, 20),
                ] {
                    let rb = cols / k.be * k.bs;
                    let dw = pool.alloc(rows * rb).unwrap();
                    let dx = pool.alloc(n * cols * 4).unwrap();
                    let dx16 = pool.alloc(n * cols * 2).unwrap();
                    let dy = pool.alloc(n * rows * 4).unwrap();
                    let dq = pool.alloc(n * (cols / 32) * ptx::Q8_1_BYTES).unwrap();
                    let x = vec![0.1f32; n * cols];
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    f16m.cast_f32_to_f16(&stream, dx, dx16, n * cols).unwrap();
                    let flops = 2.0 * rows as f64 * cols as f64 * n as f64;

                    let bench = |mut f: Box<dyn FnMut()>| -> f64 {
                        for _ in 0..3 {
                            f();
                        }
                        stream.sync().unwrap();
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            f();
                        }
                        stream.sync().unwrap();
                        t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
                    };

                    let i8_ms = bench(Box::new(|| {
                        i8m.gemm(&stream, GgmlType::Q4K, dw, dx, dy, dq, rows, cols, n).unwrap();
                    }));
                    let d64_ms = bench(Box::new(|| {
                        f16m.gemm_f16_64(&stream, GgmlType::Q4K, dw, dx16, dy, rows, cols, n).unwrap();
                    }));
                    let d128_ms = bench(Box::new(|| {
                        f16m.gemm_f16(&stream, GgmlType::Q4K, dw, dx16, dy, rows, cols, n).unwrap();
                    }));
                    let cast128_ms = bench(Box::new(|| {
                        f16m.gemm(&stream, GgmlType::Q4K, dw, dx, dy, dx16, rows, cols, n).unwrap();
                    }));

                    eprintln!(
                        "bench Q4K {rows}x{cols} n={n}: i8={:.2}TF | u64={:.2}TF ({:.2}x) | u128={:.2}TF ({:.2}x) | cast+128={:.2}TF ({:.2}x) [{d128_ms:.3}ms]",
                        flops / (i8_ms * 1e9),
                        flops / (d64_ms * 1e9),
                        i8_ms / d64_ms,
                        flops / (d128_ms * 1e9),
                        i8_ms / d128_ms,
                        flops / (cast128_ms * 1e9),
                        i8_ms / cast128_ms,
                    );
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn cuda_gpu_f16_mma_q6k_matches_cpu_and_benches() {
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
                eprintln!("compute capability {cc} < 80, skipping f16 mma Q6K test");
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 1024 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let f16m = F16MmaMatmul::new(api.clone(), cc);
                let i8m = Mma64Matmul::new(api.clone(), cc);
                let k = ptx::kernel(GgmlType::Q6K).unwrap();
                let mut seed = 709u64;

                let f16_round = |v: f32| -> f32 {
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
                };

                // 1) Parity for BOTH u64 (128x64) and u128 (128x128) Q6_K variants.
                for (rows, cols, n) in [(100usize, 256usize, 65usize), (100, 512, 65), (2048, 2048, 512)] {
                    let rb = cols / k.be * k.bs;
                    let mut w: Vec<u8> = (0..rows * rb).map(|_| lcg(&mut seed) as u8).collect();
                    for r in 0..rows {
                        for b in 0..cols / k.be {
                            let h = 0x2800u16 + (lcg(&mut seed) % 0x0600) as u16;
                            let at = r * rb + b * k.bs + 208;
                            w[at..at + 2].copy_from_slice(&h.to_le_bytes());
                        }
                    }
                    let x: Vec<f32> = (0..n * cols).map(|_| (lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect();
                    let dw = pool.alloc(w.len()).unwrap();
                    let dx = pool.alloc(x.len() * 4).unwrap();
                    let dx16 = pool.alloc(x.len() * 2).unwrap();
                    let dy = pool.alloc(n * rows * 4).unwrap();
                    stream.htod_async(dw, &w).unwrap();
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    f16m.cast_f32_to_f16(&stream, dx, dx16, n * cols).unwrap();

                    for bn128 in [false, true] {
                        if bn128 {
                            f16m.gemm_f16(&stream, GgmlType::Q6K, dw, dx16, dy, rows, cols, n).unwrap();
                        } else {
                            f16m.gemm_f16_64(&stream, GgmlType::Q6K, dw, dx16, dy, rows, cols, n).unwrap();
                        }
                        let mut got = vec![0f32; n * rows];
                        stream.dtoh_async(f32_bytes_mut(&mut got), dy).unwrap();
                        stream.sync().unwrap();

                        let mut wf = vec![0f32; cols];
                        let row_picks = if rows > 128 { [0usize, 31, 63, 127, 128, rows - 1] } else { [0, 15, 31, 63, 64, rows - 1] };
                        for t in [0usize, n / 2, n - 1] {
                            for r in row_picks {
                                dequantize_row(GgmlType::Q6K, &w[r * rb..(r + 1) * rb], &mut wf);
                                let want_f16: f64 =
                                    wf.iter().zip(&x[t * cols..]).map(|(a, b)| f16_round(*a) as f64 * f16_round(*b) as f64).sum();
                                let abs_sum: f64 = wf.iter().zip(&x[t * cols..]).map(|(a, b)| a.abs() as f64 * b.abs() as f64).sum();
                                let g = got[t * rows + r] as f64;
                                assert!(
                                    (g - want_f16).abs() < 2e-3 * (1.0 + abs_sum),
                                    "Q6K bn128={bn128} rows={rows} cols={cols} n={n} t={t} r={r}: gpu {g} f16_ref {want_f16} abs_sum {abs_sum}"
                                );
                            }
                        }
                    }
                    pool.reset();
                }

                // 2) Micro-bench Q6K vs #229 i8_64x64 on 2048x2048, 2048x8192 (down), 128256x2048 (lm_head).
                for (rows, cols, n, iters) in [
                    (2048usize, 2048usize, 512usize, 60usize),
                    (2048, 8192, 512, 20),
                    (128_256, 2048, 512, 5),
                    (2048, 2048, 1024, 30),
                    (2048, 8192, 1024, 10),
                    (128_256, 2048, 1024, 3),
                ] {
                    let rb = cols / k.be * k.bs;
                    let dw = pool.alloc(rows * rb).unwrap();
                    let dx = pool.alloc(n * cols * 4).unwrap();
                    let dx16 = pool.alloc(n * cols * 2).unwrap();
                    let dy = pool.alloc(n * rows * 4).unwrap();
                    let dq = pool.alloc(n * (cols / 32) * ptx::Q8_1_BYTES).unwrap();
                    let x = vec![0.1f32; n * cols];
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    f16m.cast_f32_to_f16(&stream, dx, dx16, n * cols).unwrap();
                    let flops = 2.0 * rows as f64 * cols as f64 * n as f64;

                    let bench = |mut f: Box<dyn FnMut()>| -> f64 {
                        for _ in 0..3 {
                            f();
                        }
                        stream.sync().unwrap();
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            f();
                        }
                        stream.sync().unwrap();
                        t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
                    };

                    let i8_ms = bench(Box::new(|| {
                        i8m.gemm(&stream, GgmlType::Q6K, dw, dx, dy, dq, rows, cols, n).unwrap();
                    }));
                    let u64_ms = bench(Box::new(|| {
                        f16m.gemm_f16_64(&stream, GgmlType::Q6K, dw, dx16, dy, rows, cols, n).unwrap();
                    }));
                    let u128_ms = bench(Box::new(|| {
                        f16m.gemm_f16(&stream, GgmlType::Q6K, dw, dx16, dy, rows, cols, n).unwrap();
                    }));
                    let cast128_ms = bench(Box::new(|| {
                        f16m.gemm(&stream, GgmlType::Q6K, dw, dx, dy, dx16, rows, cols, n).unwrap();
                    }));

                    eprintln!(
                        "bench Q6K {rows}x{cols} n={n}: i8={:.2}TF | u64={:.2}TF ({:.2}x) | u128={:.2}TF ({:.2}x) | cast+128={:.2}TF ({:.2}x) [{u128_ms:.3}ms]",
                        flops / (i8_ms * 1e9),
                        flops / (u64_ms * 1e9),
                        i8_ms / u64_ms,
                        flops / (u128_ms * 1e9),
                        i8_ms / u128_ms,
                        flops / (cast128_ms * 1e9),
                        i8_ms / cast128_ms,
                    );
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn cuda_gpu_q4k_gate_up_glu_f16_matches_and_benches() {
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
                let mut pool = DevPool::new(api.clone(), ctx, 512 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let f16m = F16MmaMatmul::new(api.clone(), cc);
                let k = ptx::kernel(GgmlType::Q4K).unwrap();
                let mut seed = 881u64;

                let f16_to_f32 = |h: u16| -> f32 {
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
                };
                let act = |g: f32, gelu: bool| -> f32 {
                    if gelu {
                        let inner = (2.0_f32 / std::f32::consts::PI).sqrt() * (g + 0.044_715 * g * g * g);
                        g * 0.5 * (1.0 + inner.tanh())
                    } else {
                        g / (1.0 + (-g).exp())
                    }
                };

                // 1) Parity vs separate gemm_f16_64(gate) + gemm_f16_64(up) + act(g)*u for SiLU & GeLU.
                for (rows, cols, n) in [(100usize, 256usize, 65usize), (256, 512, 129)] {
                    let rb = cols / k.be * k.bs;
                    let mk = |seed: &mut u64| -> Vec<u8> {
                        let mut w: Vec<u8> = (0..rows * rb).map(|_| lcg(seed) as u8).collect();
                        for r in 0..rows {
                            for b in 0..cols / k.be {
                                for o in [0usize, 2] {
                                    let h = 0x2800u16 + (lcg(seed) % 0x0500) as u16;
                                    let at = r * rb + b * k.bs + o;
                                    w[at..at + 2].copy_from_slice(&h.to_le_bytes());
                                }
                            }
                        }
                        w
                    };
                    let wg = mk(&mut seed);
                    let wu = mk(&mut seed);
                    let x: Vec<f32> = (0..n * cols).map(|_| ((lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0) * 0.1).collect();
                    let dwg = pool.alloc(wg.len()).unwrap();
                    let dwu = pool.alloc(wu.len()).unwrap();
                    let dx = pool.alloc(x.len() * 4).unwrap();
                    let dx16 = pool.alloc(x.len() * 2).unwrap();
                    let dg = pool.alloc(n * rows * 4).unwrap();
                    let du = pool.alloc(n * rows * 4).unwrap();
                    let dout = pool.alloc(n * rows * 2).unwrap();
                    stream.htod_async(dwg, &wg).unwrap();
                    stream.htod_async(dwu, &wu).unwrap();
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    f16m.cast_f32_to_f16(&stream, dx, dx16, n * cols).unwrap();
                    f16m.gemm_f16_64(&stream, GgmlType::Q4K, dwg, dx16, dg, rows, cols, n).unwrap();
                    f16m.gemm_f16_64(&stream, GgmlType::Q4K, dwu, dx16, du, rows, cols, n).unwrap();
                    let mut rg = vec![0f32; n * rows];
                    let mut ru = vec![0f32; n * rows];
                    stream.dtoh_async(f32_bytes_mut(&mut rg), dg).unwrap();
                    stream.dtoh_async(f32_bytes_mut(&mut ru), du).unwrap();
                    stream.sync().unwrap();

                    for gelu in [false, true] {
                        f16m.gemm_f16_gate_up_glu_f16(&stream, dwg, dwu, dx16, dout, rows, cols, n, gelu).unwrap();
                        let mut raw = vec![0u8; n * rows * 2];
                        stream.dtoh_async(&mut raw, dout).unwrap();
                        stream.sync().unwrap();
                        for i in 0..n * rows {
                            let h = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                            let got = f16_to_f32(h);
                            let want = act(rg[i], gelu) * ru[i];
                            assert!(
                                (got - want).abs() < 5e-3 * (1.0 + want.abs()),
                                "glu gelu={gelu} rows={rows} cols={cols} n={n} i={i}: got={got} want={want} (g={} u={})",
                                rg[i],
                                ru[i]
                            );
                        }
                    }
                    pool.reset();
                }

                // Print NUM_REGS / LOCAL_SIZE_BYTES / MAX_THREADS_PER_BLOCK.
                if let Ok(lib) = libloading::Library::new(if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" }) {
                    if let Ok(func_get_attr) = lib.get::<unsafe extern "C" fn(*mut i32, i32, *mut c_void) -> i32>(b"cuFuncGetAttribute\0") {
                        let st = f16m.cache.lock().unwrap();
                        if let Some(f) = st.gate_up_glu_fn {
                            let (mut nr, mut lb, mut mt) = (0, 0, 0);
                            func_get_attr(&mut nr, 4, f);
                            func_get_attr(&mut lb, 2, f);
                            func_get_attr(&mut mt, 0, f);
                            eprintln!("ATTR mm_f16_q4k_gate_up_glu: num_regs={nr} local_bytes={lb} max_thr={mt}");
                        }
                    }
                }

                // 2) Q4_K 128x64 vs 128x128 sweep + fused gate_up_glu vs 2x gemm_f16_64.
                fn bench_ms<F: FnMut()>(stream: &Stream, mut f: F, iters: usize) -> f64 {
                    for _ in 0..3 {
                        f();
                    }
                    // SAFETY: valid stream on current context.
                    unsafe {
                        stream.sync().unwrap();
                    }
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        f();
                    }
                    // SAFETY: valid stream on current context.
                    unsafe {
                        stream.sync().unwrap();
                    }
                    t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
                }

                for (rows, cols, n, iters) in [
                    (2048usize, 2048usize, 128usize, 40usize),
                    (2048, 2048, 256, 40),
                    (4096, 2048, 512, 40),
                    (8192, 2048, 512, 30),
                    (4096, 2048, 1024, 25),
                    (8192, 2048, 1024, 20),
                ] {
                    let rb = cols / k.be * k.bs;
                    let dw = pool.alloc(rows * rb).unwrap();
                    let dwu = pool.alloc(rows * rb).unwrap();
                    let dx16 = pool.alloc(n * cols * 2).unwrap();
                    let dy = pool.alloc(n * rows * 4).unwrap();
                    let dy2 = pool.alloc(n * rows * 4).unwrap();
                    let dout = pool.alloc(n * rows * 2).unwrap();
                    let flops = 2.0 * rows as f64 * cols as f64 * n as f64;
                    let m64 = bench_ms(
                        &stream,
                        || {
                            f16m.gemm_f16_64(&stream, GgmlType::Q4K, dw, dx16, dy, rows, cols, n).unwrap();
                        },
                        iters,
                    );
                    let m128 = bench_ms(
                        &stream,
                        || {
                            f16m.gemm_f16(&stream, GgmlType::Q4K, dw, dx16, dy, rows, cols, n).unwrap();
                        },
                        iters,
                    );
                    let m2x = bench_ms(
                        &stream,
                        || {
                            f16m.gemm_f16_64(&stream, GgmlType::Q4K, dw, dx16, dy, rows, cols, n).unwrap();
                            f16m.gemm_f16_64(&stream, GgmlType::Q4K, dwu, dx16, dy2, rows, cols, n).unwrap();
                        },
                        iters,
                    );
                    let mglu = bench_ms(
                        &stream,
                        || {
                            f16m.gemm_f16_gate_up_glu_f16(&stream, dw, dwu, dx16, dout, rows, cols, n, false).unwrap();
                        },
                        iters,
                    );
                    eprintln!(
                        "Q4K {rows}x{cols} n={n}: u64={:.2}TF | u128={:.2}TF ({:.2}x) | 2x_u64={m2x:.3}ms | glu_fused={mglu:.3}ms ({:.2}x, {:.2}TF)",
                        flops / (m64 * 1e9),
                        flops / (m128 * 1e9),
                        m64 / m128,
                        m2x / mglu,
                        (2.0 * flops) / (mglu * 1e9),
                    );
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn cuda_gpu_q50_single_pass_matches_cpu() {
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
                let mut pool = DevPool::new(api.clone(), ctx, 512 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let f16m = F16MmaMatmul::new(api.clone(), cc);
                let k = ptx::kernel(GgmlType::Q5_0).unwrap();
                let mut seed = 0x9988_7766u64;
                let f16_round = |v: f32| -> f32 {
                    let bits = v.to_bits();
                    let s = (bits >> 31) as u16;
                    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
                    let mant = bits & 0x7FFFFF;
                    let h: u16 = if exp <= 0 {
                        s << 15
                    } else if exp >= 31 {
                        (s << 15) | 0x7C00
                    } else {
                        let round_bit = 1u32 << 12;
                        let sticky = mant & (round_bit - 1);
                        let mut hm = mant >> 13;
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
                };
                for (rows, cols, n) in [(101usize, 32usize, 65usize), (192, 576, 129), (576, 576, 512)] {
                    let rb = cols / k.be * k.bs;
                    let mut w: Vec<u8> = (0..rows * rb).map(|_| lcg(&mut seed) as u8).collect();
                    for r in 0..rows {
                        for b in 0..cols / k.be {
                            let h = 0x2800u16 + (lcg(&mut seed) % 0x0600) as u16;
                            let at = r * rb + b * k.bs;
                            w[at..at + 2].copy_from_slice(&h.to_le_bytes());
                        }
                    }
                    let x: Vec<f32> = (0..n * cols).map(|_| (lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect();
                    let dw = pool.alloc(w.len()).unwrap();
                    let dx = pool.alloc(x.len() * 4).unwrap();
                    let dx16 = pool.alloc(x.len() * 2).unwrap();
                    let dy = pool.alloc(n * rows * 4).unwrap();
                    stream.htod_async(dw, &w).unwrap();
                    stream.htod_async(dx, f32_bytes(&x)).unwrap();
                    f16m.cast_f32_to_f16(&stream, dx, dx16, n * cols).unwrap();
                    f16m.gemm_f16_64(&stream, GgmlType::Q5_0, dw, dx16, dy, rows, cols, n).unwrap();
                    let mut got = vec![0f32; n * rows];
                    stream.dtoh_async(f32_bytes_mut(&mut got), dy).unwrap();
                    stream.sync().unwrap();
                    let mut wf = vec![0f32; cols];
                    for t in [0usize, n / 2, n - 1] {
                        for r in [0usize, 15, 63, rows - 1] {
                            dequantize_row(GgmlType::Q5_0, &w[r * rb..(r + 1) * rb], &mut wf);
                            let want: f64 = wf.iter().zip(&x[t * cols..]).map(|(a, b)| f16_round(*a) as f64 * f16_round(*b) as f64).sum();
                            let abs_sum: f64 = wf.iter().zip(&x[t * cols..]).map(|(a, b)| a.abs() as f64 * b.abs() as f64).sum();
                            let g = got[t * rows + r] as f64;
                            assert!(
                                (g - want).abs() < 2e-3 * (1.0 + abs_sum),
                                "q50_64 rows={rows} cols={cols} n={n} t={t} r={r}: got={g} want={want} abs_sum={abs_sum}"
                            );
                        }
                    }
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }
}
