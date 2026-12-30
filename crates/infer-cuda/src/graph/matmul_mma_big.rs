//! 8-warp/CTA (`256` threads) `64x64` `K=128`-batched `sm_80`+ INT8 Tensor Core GEMM for `Q4_K`.
//! Batches 4 `K=32` sub-blocks per `bar.sync 0` pair (`20 KiB` dynamic shared memory, `4x` fewer
//! barriers and `2x` better weight reuse than `64x32` `matmul_mma_tiled`). Each warp computes a
//! `16x32` slice (`4` `m16n8k32` tiles along N, `16` `f32` accumulators per thread).

use super::buf::{DevPtr, GraphApi, Stream};
use crate::ptx;
use infer_core::quant::GgmlType;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

/// Minimum compute capability (`major * 10 + minor`) required for `m16n8k32.s8.s8`.
pub const MIN_CC: u32 = 80;
/// Output rows per CTA (`4` row warps * `16` rows/warp).
pub const TILE_M: usize = 64;
/// Output tokens per CTA (`2` col warps * `32` tokens/warp).
pub const TILE_N: usize = 64;
/// Dynamic shared memory bytes (`20 KiB`):
/// `A[4x64x32]` (8192) + `B[4x64x32]` (8192) + `DW[4x64]` (1024) + `MW[4x64]` (1024)
/// + `DX[4x64]` (1024) + `SX[4x64]` (1024).
pub const SMEM_BYTES: u32 = 20_480;

const SMEM_A_KS_STRIDE: usize = 2048;
const SMEM_B_OFF: usize = 8192;
const SMEM_B_KS_STRIDE: usize = 2048;
const SMEM_DW_OFF: usize = 16_384;
const SMEM_MW_OFF: usize = 17_408;
const SMEM_DX_OFF: usize = 18_432;
const SMEM_SX_OFF: usize = 19_456;
const SMEM_SC_KS_STRIDE: usize = 256;

/// Returns `true` when `ty` has a `64x64` `K=128` batched `sm_80` INT8 `mma.sync` kernel.
pub fn supports(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4K)
}

/// Returns `true` when `cc` (`major * 10 + minor`) supports `sm_80` `mma.sync.m16n8k32.s8.s8`.
pub fn is_available(cc: u32) -> bool {
    cc >= MIN_CC && std::env::var_os("DRAGGY_CUDA_NO_MMA").is_none()
}

/// Generates the PTX 7.0 (`sm_80`) `64x64` `K=128`-batched GEMM kernel for `Q4_K`.
pub fn ptx_module(ty: GgmlType) -> Option<String> {
    match ty {
        GgmlType::Q4K => Some(build_ptx_q4k_big()),
        _ => None,
    }
}

fn emit_stage_half(s: &mut String, label_prefix: &str, high_half: bool) {
    let sub_base = if high_half { 4 } else { 0 };
    let c_bias = if high_half { 2 } else { 0 };
    let _ = writeln!(s, "    // Stage K=128 half (sub = {sub_base}..{}).", sub_base + 4);
    let _ = writeln!(
        s,
        "    // Stage A: 1 thread per (ks, row). sub = {sub_base} + a_ks, c = {c_bias} + (a_ks >> 1).\n\
    shr.u32 %r33, %r19, 1;\n\
    add.u32 %r33, %r33, {c_bias};\n\
    shl.b32 %r33, %r33, 5;\n\
    add.u32 %r33, %r33, 16;\n\
    cvt.u64.u32 %rd6, %r33;\n\
    add.u64 %rd6, %rd4, %rd6;\n\
    and.b32 %r34, %r19, 1;\n\
    setp.ne.u32 %p3, %r34, 0;"
    );
    // Unpack 32 packed bytes (8 u32 loads) into smem A[a_ks][a_row][0..32].
    for k4 in 0..8usize {
        let off = k4 * 4;
        let _ = writeln!(
            s,
            "    ld.global.b32 %r35, [%rd6+{off}];\n\
    @%p3 shr.u32 %r35, %r35, 4;\n\
    and.b32 %r35, %r35, 0x0F0F0F0F;\n\
    st.b32 [%rd26+{off}], %r35;"
        );
    }
    // Branch-free scale_min_k4 for this half (all sub < 4 for half 0, all sub >= 4 for half 1).
    let _ = writeln!(s, "    add.u32 %r36, %r19, {sub_base};\n    cvt.u64.u32 %rd7, %r36;\n    add.u64 %rd8, %rd4, %rd7;");
    if high_half {
        s.push_str(
            "    ld.global.u8 %r37, [%rd8+8];\n\
    ld.global.u8 %r38, [%rd8];\n\
    ld.global.u8 %r39, [%rd8+4];\n\
    and.b32 %r40, %r37, 15;\n\
    shr.u32 %r38, %r38, 6;\n\
    bfi.b32 %r40, %r38, %r40, 4, 2;\n\
    shr.u32 %r41, %r37, 4;\n\
    shr.u32 %r39, %r39, 6;\n\
    bfi.b32 %r41, %r39, %r41, 4, 2;\n",
        );
    } else {
        s.push_str(
            "    ld.global.u8 %r37, [%rd8+4];\n\
    ld.global.u8 %r38, [%rd8+8];\n\
    and.b32 %r40, %r37, 63;\n\
    and.b32 %r41, %r38, 63;\n",
        );
    }
    let _ = writeln!(
        s,
        "    cvt.rn.f32.u32 %f19, %r40;\n\
    mul.f32 %f19, %f17, %f19;\n\
    cvt.rn.f32.u32 %f20, %r41;\n\
    mul.f32 %f20, %f18, %f20;\n\
    st.f32 [%rd28+{SMEM_DW_OFF}], %f19;\n\
    st.f32 [%rd28+{SMEM_MW_OFF}], %f20;"
    );

    // Stage B: 1 thread per (ks, tok), 8 u32 loads + dx, sx.
    s.push_str(
        "    ld.global.f32 %f21, [%rd5];\n\
    ld.global.f32 %f22, [%rd5+4];\n\
    st.f32 [%rd29+18432], %f21;\n\
    st.f32 [%rd29+19456], %f22;\n",
    );
    for k4 in 0..8usize {
        let src_off = 8 + k4 * 4;
        let dst_off = SMEM_B_OFF + k4 * 4;
        let _ = writeln!(s, "    ld.global.b32 %r42, [%rd5+{src_off}];\n    st.b32 [%rd27+{dst_off}], %r42;");
    }

    let _ = writeln!(s, "    bar.sync 0; // {label_prefix} ready");

    // Compute: 4 ks sub-blocks * 4 N-tiles = 16 back-to-back mma.sync per barrier pair.
    for ks in 0..4usize {
        let a_ks = ks * SMEM_A_KS_STRIDE;
        let a_ks_hi = a_ks + 16;
        let dw_off = SMEM_DW_OFF + ks * SMEM_SC_KS_STRIDE;
        let dw1_off = dw_off + 32;
        let mw_off = SMEM_MW_OFF + ks * SMEM_SC_KS_STRIDE;
        let mw1_off = mw_off + 32;
        let _ = writeln!(
            s,
            "    // {label_prefix} ks={ks}\n\
    ld.b32 %r44, [%rd21+{a_ks}];\n\
    ld.b32 %r45, [%rd22+{a_ks}];\n\
    ld.b32 %r46, [%rd21+{a_ks_hi}];\n\
    ld.b32 %r47, [%rd22+{a_ks_hi}];\n\
    ld.f32 %f23, [%rd23+{dw_off}];\n\
    ld.f32 %f24, [%rd23+{dw1_off}];\n\
    ld.f32 %f25, [%rd23+{mw_off}];\n\
    ld.f32 %f26, [%rd23+{mw1_off}];\n\
    neg.f32 %f27, %f25;\n\
    neg.f32 %f28, %f26;"
        );
        for nt in 0..4usize {
            let b_off = SMEM_B_OFF + ks * SMEM_B_KS_STRIDE + nt * 256;
            let b_off_hi = b_off + 16;
            let dx_off = SMEM_DX_OFF + ks * SMEM_SC_KS_STRIDE + nt * 32;
            let dx1_off = dx_off + 4;
            let sx_off = SMEM_SX_OFF + ks * SMEM_SC_KS_STRIDE + nt * 32;
            let sx1_off = sx_off + 4;
            let a0 = nt * 4 + 1;
            let a1 = nt * 4 + 2;
            let a2 = nt * 4 + 3;
            let a3 = nt * 4 + 4;
            let _ = writeln!(
                s,
                "    ld.b32 %r48, [%rd24+{b_off}];\n\
    ld.b32 %r49, [%rd24+{b_off_hi}];\n\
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
    ld.f32 %f30, [%rd25+{dx1_off}];\n\
    ld.f32 %f31, [%rd25+{sx_off}];\n\
    ld.f32 %f32, [%rd25+{sx1_off}];\n\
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
    fma.rn.f32 %f{a3}, %f28, %f32, %f{a3};"
            );
        }
    }

    let _ = writeln!(s, "    bar.sync 0; // {label_prefix} done");
}

fn build_ptx_q4k_big() -> String {
    let mut s = String::with_capacity(24_576);
    s.push_str(
        r#".version 7.0
.target sm_80
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry mm_mma_big(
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
    .reg .b32 %r<56>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<36>;

    cvta.shared.u64 %rd20, smem;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [pq8];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r3, [pn];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %tid.x;          // 0..255
    shr.u32 %r7, %r6, 5;          // warp_id (0..7)
    and.b32 %r8, %r6, 31;         // lane (0..31)
    shr.u32 %r9, %r8, 2;          // groupID (0..7)
    and.b32 %r10, %r8, 3;         // tid_g (0..3)

    shl.b32 %r11, %r4, 6;         // cta_r0 = cta_x * 64
    shl.b32 %r12, %r5, 6;         // cta_t0 = cta_y * 64
    sub.u32 %r13, %r1, 1;         // rows - 1
    sub.u32 %r14, %r3, 1;         // n - 1

    shr.u32 %r15, %r2, 5;         // total 32-elem sub-blocks = cols / 32
    shr.u32 %r16, %r2, 8;         // super-blocks = cols / 256
    mul.lo.u32 %r17, %r16, 144;   // w_stride (Q4_K bytes/row)
    mul.lo.u32 %r18, %r15, 40;    // q8_stride (Q8_1 bytes/token)

    // Stage A/B: 1 thread per (ks=0..3, row/tok=0..63).
    shr.u32 %r19, %r6, 6;         // ks (0..3)
    and.b32 %r20, %r6, 63;        // row/tok (0..63)

    add.u32 %r21, %r11, %r20;
    min.u32 %r21, %r21, %r13;     // row_safe
    mul.wide.u32 %rd4, %r21, %r17;
    add.u64 %rd4, %rd1, %rd4;     // w_stage_row

    add.u32 %r22, %r12, %r20;
    min.u32 %r22, %r22, %r14;     // tok_safe
    mul.wide.u32 %rd5, %r22, %r18;
    mul.wide.u32 %rd9, %r19, 40;
    add.u64 %rd5, %rd5, %rd9;
    add.u64 %rd5, %rd2, %rd5;     // q8_stage_tok + ks * 40

    // Stage dst pointers in smem.
    shl.b32 %r23, %r19, 11;       // ks * 2048
    shl.b32 %r24, %r20, 5;        // idx * 32
    add.u32 %r23, %r23, %r24;
    cvt.u64.u32 %rd26, %r23;
    add.u64 %rd26, %rd20, %rd26;  // dst_a (and dst_b at +8192)
    mov.u64 %rd27, %rd26;

    shl.b32 %r23, %r19, 8;        // ks * 256
    shl.b32 %r24, %r20, 2;        // idx * 4
    add.u32 %r23, %r23, %r24;
    cvt.u64.u32 %rd28, %r23;
    add.u64 %rd28, %rd20, %rd28;  // dst_dw (+16384), dst_mw (+17408), dst_dx (+18432), dst_sx (+19456)
    mov.u64 %rd29, %rd28;

    // 4x2 warp grid: warp_m = warp_id >> 1 (0..3), warp_n = warp_id & 1 (0..1).
    shr.u32 %r25, %r7, 1;         // warp_m
    and.b32 %r26, %r7, 1;         // warp_n
    shl.b32 %r25, %r25, 4;        // w_r0 = warp_m * 16 (0, 16, 32, 48)
    shl.b32 %r26, %r26, 5;        // w_t0 = warp_n * 32 (0, 32)

    add.u32 %r27, %r25, %r9;      // local r0
    shl.b32 %r28, %r10, 2;        // k_off = tid_g * 4 (0, 4, 8, 12)

    // Precompute A smem pointers for this lane.
    shl.b32 %r29, %r27, 5;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd21, %r29;
    add.u64 %rd21, %rd20, %rd21;  // smem_a0 base
    add.u64 %rd22, %rd21, 256;    // smem_a1 base

    // Precompute DW/MW smem base for local r0.
    shl.b32 %r29, %r27, 2;
    cvt.u64.u32 %rd23, %r29;
    add.u64 %rd23, %rd20, %rd23;

    // Precompute B smem base for (w_t0 + groupID).
    add.u32 %r29, %r26, %r9;
    shl.b32 %r29, %r29, 5;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd24, %r29;
    add.u64 %rd24, %rd20, %rd24;

    // Precompute DX/SX smem base for (w_t0 + tid_g * 2).
    shl.b32 %r29, %r10, 1;
    add.u32 %r29, %r26, %r29;
    shl.b32 %r29, %r29, 2;
    cvt.u64.u32 %rd25, %r29;
    add.u64 %rd25, %rd20, %rd25;

    // 16 accumulators: 4 N-tiles x 4 outputs.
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

    mov.u32 %r30, 0;              // super-block idx
SUPER_LOOP:
    setp.ge.u32 %p1, %r30, %r16;
    @%p1 bra K_DONE;

    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+2];
    cvt.f32.f16 %f17, %h1;        // d_super
    cvt.f32.f16 %f18, %h2;        // dmin_super
"#,
    );

    emit_stage_half(&mut s, "H0", false);
    s.push_str("    add.u64 %rd5, %rd5, 160;\n");
    emit_stage_half(&mut s, "H1", true);
    s.push_str(
        r#"    add.u64 %rd4, %rd4, 144;
    add.u64 %rd5, %rd5, 160;
    add.u32 %r30, %r30, 1;
    bra SUPER_LOOP;

K_DONE:
    add.u32 %r40, %r11, %r27;     // gr0
    add.u32 %r41, %r40, 8;        // gr1
    setp.lt.u32 %p2, %r40, %r1;   // gr0 < rows
    setp.lt.u32 %p3, %r41, %r1;   // gr1 < rows
    cvt.u64.u32 %rd12, %r40;      // gr0_u64
    shl.b32 %r42, %r10, 1;        // tid_g * 2
    add.u32 %r42, %r42, %r26;     // w_t0 + tid_g * 2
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
    s
}

/// Lazily compiles and launches `64x64` `K=128`-batched `sm_80`+ INT8 Tensor Core GEMM.
pub struct MmaBigMatmul {
    api: Arc<GraphApi>,
    cc: u32,
    cache: Mutex<BigCache>,
}

#[derive(Default)]
struct BigCache {
    quant_fn: Option<*mut c_void>,
    funcs: HashMap<GgmlType, *mut c_void>,
}

// SAFETY: driver function handles are immutable once loaded on the context.
unsafe impl Send for BigCache {}
// SAFETY: mutable access to `cache` is serialized by `Mutex`.
unsafe impl Send for MmaBigMatmul {}
unsafe impl Sync for MmaBigMatmul {}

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

impl MmaBigMatmul {
    pub fn new(api: Arc<GraphApi>, cc: u32) -> MmaBigMatmul {
        MmaBigMatmul { api, cc, cache: Mutex::new(BigCache::default()) }
    }

    pub fn is_available(&self) -> bool {
        is_available(self.cc)
    }

    /// Launches `y[t * rows + r] = dot(w[r, :], x[t, :])` using `64x64` `K=128`-batched `mma.sync`.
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
            return Err(format!("sm_80 big MMA requires compute capability >= 8.0 (got {})", self.cc));
        }
        if rows == 0 || n == 0 {
            return Ok(());
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported weight type {ty:?}"))?;
        if !supports(ty) {
            return Err(format!("no sm_80 big MMA kernel for {ty:?}"));
        }
        if cols % k.be != 0 || cols % 256 != 0 {
            return Err(format!("cols {cols} not divisible by block size {}", k.be));
        }
        let (quant_fn, mma_fn) = {
            let mut st = self.cache.lock().map_err(|_| "big mma cache poisoned".to_string())?;
            let qfn = if let Some(f) = st.quant_fn {
                f
            } else {
                let f = load_entry(&self.api, ptx::quant_q8_1_module(), "quant_q8_1")?;
                st.quant_fn = Some(f);
                f
            };
            let mfn = if let Some(f) = st.funcs.get(&ty) {
                *f
            } else {
                let src = ptx_module(ty).ok_or_else(|| format!("no sm_80 big MMA PTX for {ty:?}"))?;
                let f = load_entry(&self.api, &src, "mm_mma_big")?;
                st.funcs.insert(ty, f);
                f
            };
            (qfn, mfn)
        };

        let mut x_ptr = x;
        let mut q8_ptr = q8_scratch;
        let mut nblk = (n * (cols / 32)) as u32;
        let mut qparams: [*mut c_void; 3] =
            [std::ptr::from_mut(&mut x_ptr).cast(), std::ptr::from_mut(&mut q8_ptr).cast(), std::ptr::from_mut(&mut nblk).cast()];
        if (self.api.launch)(quant_fn, nblk.max(1), 1, 1, 32, 1, 1, 0, stream.raw(), qparams.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("quant_q8_1 launch failed".into());
        }

        let (mut w_ptr, mut y_ptr) = (w, y);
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
        if (self.api.launch)(mma_fn, gx, gy, 1, 256, 1, 1, SMEM_BYTES, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err(format!("mm_mma_big launch failed for {ty:?}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::buf::DevPool;
    use super::super::matmul_mma_tiled::MmaTiledMatmul;
    use super::*;
    use infer_core::quant::dequantize_row;
    use std::time::Instant;

    #[test]
    fn big_mma_ptx_and_gates_are_well_formed() {
        assert!(!is_available(52));
        assert!(!is_available(75));
        assert!(is_available(80) || std::env::var_os("DRAGGY_CUDA_NO_MMA").is_some());
        assert!(supports(GgmlType::Q4K));
        assert!(!supports(GgmlType::F32));
        let src = ptx_module(GgmlType::Q4K).unwrap();
        assert!(src.contains(".version 7.0"));
        assert!(src.contains(".target sm_80"));
        assert!(src.contains(".extern .shared .align 16 .b8 smem[];"));
        assert!(src.contains("cvta.shared.u64"));
        assert!(src.contains("bar.sync 0;"));
        assert!(src.contains("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"));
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
    fn cuda_gpu_mma_big_matches_cpu_and_benches() {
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
                eprintln!("compute capability {cc} < 80, skipping big MMA test");
                return;
            }
            let mut ctx = std::ptr::null_mut();
            assert_eq!((api.ctx_create)(&mut ctx, 0, dev), 0);
            {
                let mut pool = DevPool::new(api.clone(), ctx, 256 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let big = MmaBigMatmul::new(api.clone(), cc);
                let tiled = MmaTiledMatmul::new(api.clone(), cc);
                let k = ptx::kernel(GgmlType::Q4K).unwrap();
                let mut seed = 131u64;

                // 1) Parity vs exact Q8_1 ref (1e-3) + analytical bound vs unquantized f32.
                for rows in [37usize, 2048] {
                    let cols = 512usize;
                    let rb = cols / k.be * k.bs;
                    let mut w: Vec<u8> = (0..rows * rb).map(|_| lcg(&mut seed) as u8).collect();
                    for r in 0..rows {
                        for b in 0..cols / k.be {
                            for o in [0usize, 2] {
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
                        big.gemm(&stream, GgmlType::Q4K, dw, dx, dy, dq, rows, cols, n).unwrap();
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
                                dequantize_row(GgmlType::Q4K, &w[r * rb..(r + 1) * rb], &mut wf);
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
                                    "rows={rows} n={n} t={t} r={r}: gpu {g} q8_ref {want_q8}"
                                );
                                assert!(
                                    (g - want_f32).abs() <= max_q8_err + 1e-3 * (1.0 + want_f32.abs()),
                                    "rows={rows} n={n} t={t} r={r}: gpu {g} f32_ref {want_f32} max_err {max_q8_err}"
                                );
                            }
                        }
                    }
                    pool.reset();
                }

                // 2) Micro-bench at n = 512 vs 4-warp 64x32 MmaTiledMatmul (#205).
                for (rows, cols, iters) in [(2048usize, 2048usize, 60usize), (4096, 2048, 40), (8192, 2048, 25)] {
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
                        tiled.gemm(&stream, GgmlType::Q4K, dw, dx, dy, dq, rows, cols, n).unwrap();
                    }
                    stream.sync().unwrap();
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        tiled.gemm(&stream, GgmlType::Q4K, dw, dx, dy, dq, rows, cols, n).unwrap();
                    }
                    stream.sync().unwrap();
                    let base_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    let base_tflops = flops / (base_ms * 1e9);

                    for _ in 0..3 {
                        big.gemm(&stream, GgmlType::Q4K, dw, dx, dy, dq, rows, cols, n).unwrap();
                    }
                    stream.sync().unwrap();
                    let t1 = Instant::now();
                    for _ in 0..iters {
                        big.gemm(&stream, GgmlType::Q4K, dw, dx, dy, dq, rows, cols, n).unwrap();
                    }
                    stream.sync().unwrap();
                    let big_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    let big_tflops = flops / (big_ms * 1e9);

                    eprintln!(
                        "bench Q4K {rows}x{cols} n={n}: tiled64x32 {base_ms:.3} ms ({base_tflops:.2} TFLOPS) -> big64x64k128 {big_ms:.3} ms ({big_tflops:.2} TFLOPS, {:.2}x)",
                        base_ms / big_ms
                    );
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }
}
