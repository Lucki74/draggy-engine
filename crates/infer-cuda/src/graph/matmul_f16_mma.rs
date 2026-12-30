//! Pure-PTX `sm_80`+ FP16 Tensor Core GEMM (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)
//! with fused on-the-fly `Q4_K` -> `f16` tile dequantization during global-to-shared staging.
//! Eliminates per-32 INT8 rescaling inside the K-loop by accumulating straight in `f32` across `K`.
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
/// Output tokens per CTA (`2` col warps * `32` tokens/warp).
pub const TILE_N: usize = 64;
/// K elements staged per barrier pair.
pub const TILE_K: usize = 32;
/// Padded smem row stride in `f16` elements (`40 * 2B = 80B`, 16-byte aligned, low bank conflict).
const SMEM_STRIDE_F16: usize = 40;
const SMEM_STRIDE_B: usize = SMEM_STRIDE_F16 * 2; // 80 B
const SMEM_B_OFF: usize = TILE_M * SMEM_STRIDE_B; // 10,240 B
/// Total dynamic shared memory bytes (`15 KiB`, fits 3 CTAs/SM in default 48 KiB smem).
pub const SMEM_BYTES: u32 = ((TILE_M + TILE_N) * SMEM_STRIDE_B) as u32; // 15,360 B

/// Returns `true` when `ty` has an `sm_80` FP16 Tensor Core GEMM kernel.
pub fn supports(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4K)
}

/// Returns `true` when `cc` (`major * 10 + minor`) supports `sm_80` FP16 `mma.sync.m16n8k16`.
pub fn is_available(cc: u32) -> bool {
    cc >= MIN_CC && std::env::var_os("DRAGGY_CUDA_NO_F16_MMA").is_none()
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

/// Generates PTX 7.0 (`sm_80`) `128x64x32` FP16 Tensor Core GEMM for `Q4_K` with fused dequant.
pub fn ptx_module(ty: GgmlType) -> Option<String> {
    match ty {
        GgmlType::Q4K => Some(build_ptx_q4k_f16_mma()),
        _ => None,
    }
}

fn build_ptx_q4k_f16_mma() -> String {
    let mut s = String::with_capacity(20_480);
    s.push_str(
        r#".version 7.0
.target sm_80
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry mm_f16_mma(
    .param .u64 pw,
    .param .u64 px16,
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
    .reg .f32 %f<52>;

    cvta.shared.u64 %rd20, smem;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [px16];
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

    shl.b32 %r11, %r4, 7;         // cta_r0 = cta_x * 128
    shl.b32 %r12, %r5, 6;         // cta_t0 = cta_y * 64
    sub.u32 %r13, %r1, 1;         // rows - 1
    sub.u32 %r14, %r3, 1;         // n - 1

    shr.u32 %r16, %r2, 8;         // super-blocks = cols / 256
    mul.lo.u32 %r17, %r16, 144;   // w_stride (Q4_K bytes/row)
    shl.b32 %r18, %r2, 1;         // x16_stride (f16 bytes/token = cols * 2)

    // Stage A mapping: 2 threads/row -> ar = tid >> 1 (0..127), ahalf = tid & 1 (0..1).
    shr.u32 %r19, %r6, 1;
    and.b32 %r20, %r6, 1;
    add.u32 %r21, %r11, %r19;
    min.u32 %r21, %r21, %r13;
    mul.wide.u32 %rd4, %r21, %r17;
    add.u64 %rd4, %rd1, %rd4;     // w_stage_row

    // Stage A dst: smem_A[ar * 80 + ahalf * 32].
    mul.lo.u32 %r29, %r19, 80;
    shl.b32 %r30, %r20, 5;
    add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd26, %r29;
    add.u64 %rd26, %rd20, %rd26;

    // Stage B mapping: 4 threads/token -> bt = tid >> 2 (0..63), bq = tid & 3 (0..3).
    shr.u32 %r22, %r6, 2;
    and.b32 %r23, %r6, 3;
    add.u32 %r24, %r12, %r22;
    min.u32 %r24, %r24, %r14;
    mul.wide.u32 %rd5, %r24, %r18;
    shl.b32 %r29, %r23, 4;        // bq * 16 bytes (8 f16)
    cvt.u64.u32 %rd6, %r29;
    add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd5, %rd2, %rd5;     // x16_stage_ptr

    // Stage B dst: smem_B[bt * 80 + bq * 16].
    mul.lo.u32 %r29, %r22, 80;
    shl.b32 %r30, %r23, 4;
    add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd27, %r29;
    add.u64 %rd27, %rd20, %rd27;  // (+10240 for B)

    // 4x2 warp grid: warp_m = warp_id >> 1 (0..3), warp_n = warp_id & 1 (0..1).
    shr.u32 %r25, %r7, 1;
    and.b32 %r26, %r7, 1;
    shl.b32 %r25, %r25, 5;        // w_r0 = warp_m * 32 (0, 32, 64, 96)
    shl.b32 %r26, %r26, 5;        // w_t0 = warp_n * 32 (0, 32)

    // Precompute A smem base for (w_r0 + groupID, tid_g * 2).
    add.u32 %r27, %r25, %r9;      // local r0
    mul.lo.u32 %r29, %r27, 80;
    shl.b32 %r28, %r10, 2;        // tid_g * 4 bytes (2 f16)
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd21, %r29;
    add.u64 %rd21, %rd20, %rd21;  // mt=0 (+1280 for mt=1, +640 for r1, +16 for k+8, +32 for kk=16)

    // Precompute B smem base for (w_t0 + groupID, tid_g * 2).
    add.u32 %r29, %r26, %r9;
    mul.lo.u32 %r29, %r29, 80;
    add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd22, %r29;
    add.u64 %rd22, %rd20, %rd22;  // (+10240 for B, +nt*640, +16 for k+8, +32 for kk=16)

    // 32 accumulators: 2 M-tiles x 4 N-tiles x 4 outputs.
"#,
    );

    for i in 1..=32usize {
        let _ = writeln!(s, "    mov.f32 %f{i}, 0f00000000;");
    }

    s.push_str(
        r#"    mov.u32 %r31, 0;              // super-block idx
SUPER_LOOP:
    setp.ge.u32 %p1, %r31, %r16;
    @%p1 bra K_DONE;

    ld.global.u16 %h1, [%rd4];
    ld.global.u16 %h2, [%rd4+2];
    cvt.f32.f16 %f33, %h1;        // d_super
    cvt.f32.f16 %f34, %h2;        // dmin_super

    mov.u32 %r32, 0;              // sub = 0..7
SUB_LOOP:
    setp.ge.u32 %p2, %r32, 8;
    @%p2 bra SUB_DONE;

    // 1) Decode Q4_K (dw, mw) for this row and sub-block.
    setp.lt.u32 %p3, %r32, 4;
    cvt.u64.u32 %rd7, %r32;
    add.u64 %rd8, %rd4, %rd7;
    @%p3 bra SC_LOW;
    ld.global.u8 %r35, [%rd8+8];  // sc[sub+4]
    ld.global.u8 %r36, [%rd8];    // sc[sub-4]
    ld.global.u8 %r37, [%rd8+4];  // sc[sub]
    and.b32 %r38, %r35, 15;
    shr.u32 %r36, %r36, 6;
    bfi.b32 %r38, %r36, %r38, 4, 2;
    shr.u32 %r39, %r35, 4;
    shr.u32 %r37, %r37, 6;
    bfi.b32 %r39, %r37, %r39, 4, 2;
    bra SC_DONE;
SC_LOW:
    ld.global.u8 %r35, [%rd8+4];
    ld.global.u8 %r36, [%rd8+8];
    and.b32 %r38, %r35, 63;
    and.b32 %r39, %r36, 63;
SC_DONE:
    cvt.rn.f32.u32 %f35, %r38;
    mul.f32 %f35, %f33, %f35;     // dw
    cvt.rn.f32.u32 %f36, %r39;
    mul.f32 %f36, %f34, %f36;
    neg.f32 %f36, %f36;           // -mw

    // 2) Cooperative Stage A: dequant 16 Q4_K nibbles -> 8 f16x2 words.
    shr.u32 %r33, %r32, 1;        // c = sub / 2 (0..3)
    shl.b32 %r33, %r33, 5;        // c * 32
    add.u32 %r33, %r33, 16;
    shl.b32 %r34, %r20, 4;        // ahalf * 16
    add.u32 %r33, %r33, %r34;
    cvt.u64.u32 %rd9, %r33;
    add.u64 %rd9, %rd4, %rd9;     // packed src

    and.b32 %r34, %r32, 1;
    setp.ne.u32 %p4, %r34, 0;     // odd sub -> high nibble
"#,
    );

    // Unpack 16 bytes -> 8 f16x2 stores (32 bytes) to smem_A.
    for g4 in 0..4usize {
        let off = g4 * 4;
        let sm_off = g4 * 8;
        let _ = writeln!(
            s,
            "    ld.global.b32 %r40, [%rd9+{off}];\n\
    @%p4 shr.u32 %r40, %r40, 4;\n\
    and.b32 %r41, %r40, 0xFF;\n\
    shr.u32 %r42, %r40, 8;\n\
    and.b32 %r42, %r42, 0xFF;\n\
    shr.u32 %r43, %r40, 16;\n\
    and.b32 %r43, %r43, 0xFF;\n\
    shr.u32 %r44, %r40, 24;\n\
    and.b32 %r41, %r41, 15;\n\
    and.b32 %r42, %r42, 15;\n\
    and.b32 %r43, %r43, 15;\n\
    and.b32 %r44, %r44, 15;\n\
    cvt.rn.f32.u32 %f37, %r41;\n\
    cvt.rn.f32.u32 %f38, %r42;\n\
    cvt.rn.f32.u32 %f39, %r43;\n\
    cvt.rn.f32.u32 %f40, %r44;\n\
    fma.rn.f32 %f37, %f37, %f35, %f36;\n\
    fma.rn.f32 %f38, %f38, %f35, %f36;\n\
    fma.rn.f32 %f39, %f39, %f35, %f36;\n\
    fma.rn.f32 %f40, %f40, %f35, %f36;\n\
    cvt.rn.f16x2.f32 %r45, %f38, %f37;\n\
    cvt.rn.f16x2.f32 %r46, %f40, %f39;\n\
    st.b32 [%rd26+{sm_off}], %r45;\n\
    st.b32 [%rd26+{}], %r46;",
            sm_off + 4,
        );
    }

    s.push_str(
        r#"    // 3) Cooperative Stage B: load 8 f16 (16 B) per thread into smem_B.
    ld.global.v4.b32 {%r40, %r41, %r42, %r43}, [%rd5];
    st.v4.b32 [%rd27+10240], {%r40, %r41, %r42, %r43};

    bar.sync 0;
"#,
    );

    // 4) Compute: 2 k16 steps x 2 M-tiles x 4 N-tiles = 16 back-to-back mma.sync per barrier pair.
    for kk in 0..2usize {
        let k_b = kk * 32;
        for mt in 0..2usize {
            let a_off = mt * 1280 + k_b;
            let _ = writeln!(
                s,
                "    // kk={kk} mt={mt}\n\
    ld.b32 %r44, [%rd21+{a_off}];\n\
    ld.b32 %r45, [%rd21+{}];\n\
    ld.b32 %r46, [%rd21+{}];\n\
    ld.b32 %r47, [%rd21+{}];",
                a_off + 640,
                a_off + 16,
                a_off + 656,
            );
            for nt in 0..4usize {
                let b_off = SMEM_B_OFF + nt * 640 + k_b;
                let acc = (mt * 4 + nt) * 4 + 1;
                let _ = writeln!(
                    s,
                    "    ld.b32 %r48, [%rd22+{b_off}];\n\
    ld.b32 %r49, [%rd22+{}];\n\
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n\
        {{%f{acc}, %f{}, %f{}, %f{}}},\n\
        {{%r44, %r45, %r46, %r47}},\n\
        {{%r48, %r49}},\n\
        {{%f{acc}, %f{}, %f{}, %f{}}};",
                    b_off + 16,
                    acc + 1,
                    acc + 2,
                    acc + 3,
                    acc + 1,
                    acc + 2,
                    acc + 3,
                );
            }
        }
    }

    s.push_str(
        r#"    bar.sync 0;

    add.u64 %rd5, %rd5, 64;
    add.u32 %r32, %r32, 1;
    bra SUB_LOOP;

SUB_DONE:
    add.u64 %rd4, %rd4, 144;
    add.u32 %r31, %r31, 1;
    bra SUPER_LOOP;

K_DONE:
    shl.b32 %r42, %r10, 1;        // tid_g * 2
    add.u32 %r42, %r42, %r26;     // w_t0 + tid_g * 2
    add.u32 %r42, %r12, %r42;     // base gt0 for nt=0
"#,
    );

    for mt in 0..2usize {
        let mr = mt * 16;
        let _ = writeln!(
            s,
            "    // Store M-tile {mt}\n\
    add.u32 %r40, %r11, %r27;\n\
    add.u32 %r40, %r40, {mr};\n\
    add.u32 %r41, %r40, 8;\n\
    setp.lt.u32 %p2, %r40, %r1;\n\
    setp.lt.u32 %p3, %r41, %r1;\n\
    cvt.u64.u32 %rd12, %r40;"
        );
        for nt in 0..4usize {
            let off_t = nt * 8;
            let a0 = (mt * 4 + nt) * 4 + 1;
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
    funcs: HashMap<GgmlType, *mut c_void>,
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

    /// Launches `y[t * rows + r] = dot(w[r, :], x_f16[t, :])` using `128x64x32` FP16 Tensor Cores.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `(rows, cols)`, `(n, cols)` `f16`, and `(n, rows)` `f32`.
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
            return Err(format!("sm_80 f16 MMA requires compute capability >= 8.0 (got {})", self.cc));
        }
        if rows == 0 || cols == 0 || n == 0 {
            return Ok(());
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported weight type {ty:?}"))?;
        if !supports(ty) {
            return Err(format!("no sm_80 f16 MMA kernel for {ty:?}"));
        }
        if cols % k.be != 0 || cols % 256 != 0 {
            return Err(format!("cols {cols} not divisible by block size {}", k.be));
        }
        let mma_fn = {
            let mut st = self.cache.lock().map_err(|_| "f16 mma cache poisoned".to_string())?;
            if let Some(f) = st.funcs.get(&ty) {
                *f
            } else {
                let src = ptx_module(ty).ok_or_else(|| format!("no sm_80 f16 MMA PTX for {ty:?}"))?;
                let f = load_entry(&self.api, &src, "mm_f16_mma")?;
                st.funcs.insert(ty, f);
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
        let gx = rows.div_ceil(TILE_M) as u32;
        let gy = n.div_ceil(TILE_N) as u32;
        if (self.api.launch)(mma_fn, gx, gy, 1, 256, 1, 1, SMEM_BYTES, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err(format!("mm_f16_mma launch failed for {ty:?}"));
        }
        Ok(())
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
        assert!(!supports(GgmlType::F32));
        for src in [ptx_cast_f32_to_f16(), ptx_module(GgmlType::Q4K).unwrap()] {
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
        let g = ptx_module(GgmlType::Q4K).unwrap();
        assert!(g.contains(".extern .shared .align 16 .b8 smem[];"));
        assert!(g.contains("cvta.shared.u64"));
        assert!(g.contains("bar.sync 0;"));
        assert!(g.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"));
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

                // 1) Parity vs CPU f32 ref (f16 rounding tolerance 5e-3 * (1 + |ref|)).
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
                    f16m.gemm(&stream, GgmlType::Q4K, dw, dx, dy, dx16, rows, cols, n).unwrap();
                    let mut got = vec![0f32; n * rows];
                    stream.dtoh_async(f32_bytes_mut(&mut got), dy).unwrap();
                    stream.sync().unwrap();

                    let mut wf = vec![0f32; cols];
                    let f16_round = |v: f32| -> f32 {
                        // Round-to-nearest-even f32 -> f16 -> f32 for exact Tensor Core input parity.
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
                    let row_picks = if rows > 128 { [0usize, 31, 63, 127, 128, rows - 1] } else { [0, 15, 31, 63, 64, rows - 1] };
                    for t in [0usize, n / 2, n - 1] {
                        for r in row_picks {
                            dequantize_row(GgmlType::Q4K, &w[r * rb..(r + 1) * rb], &mut wf);
                            let want_f16: f64 =
                                wf.iter().zip(&x[t * cols..]).map(|(a, b)| f16_round(*a) as f64 * f16_round(*b) as f64).sum();
                            let want_f32: f64 = wf.iter().zip(&x[t * cols..]).map(|(a, b)| *a as f64 * *b as f64).sum();
                            let abs_sum: f64 = wf.iter().zip(&x[t * cols..]).map(|(a, b)| a.abs() as f64 * b.abs() as f64).sum();
                            let g = got[t * rows + r] as f64;
                            assert!(
                                (g - want_f16).abs() < 1e-3 * (1.0 + want_f16.abs()),
                                "Q4K f16mma rows={rows} cols={cols} n={n} t={t} r={r}: gpu {g} f16_ref {want_f16}"
                            );
                            assert!(
                                (g - want_f32).abs() < 2e-3 * (1.0 + abs_sum),
                                "Q4K f16mma rows={rows} cols={cols} n={n} t={t} r={r}: gpu {g} f32_ref {want_f32} abs_sum {abs_sum}"
                            );
                        }
                    }
                    pool.reset();
                }

                // 2) Micro-bench Q4K at n=512 and n=1024 vs #217 INT8 mma4w64x64.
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
                    let flops = 2.0 * rows as f64 * cols as f64 * n as f64;

                    for _ in 0..3 {
                        i8m.gemm(&stream, GgmlType::Q4K, dw, dx, dy, dq, rows, cols, n).unwrap();
                    }
                    stream.sync().unwrap();
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        i8m.gemm(&stream, GgmlType::Q4K, dw, dx, dy, dq, rows, cols, n).unwrap();
                    }
                    stream.sync().unwrap();
                    let i8_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    let i8_tf = flops / (i8_ms * 1e9);

                    for _ in 0..3 {
                        f16m.gemm(&stream, GgmlType::Q4K, dw, dx, dy, dx16, rows, cols, n).unwrap();
                    }
                    stream.sync().unwrap();
                    let t1 = Instant::now();
                    for _ in 0..iters {
                        f16m.gemm(&stream, GgmlType::Q4K, dw, dx, dy, dx16, rows, cols, n).unwrap();
                    }
                    stream.sync().unwrap();
                    let f16_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    let f16_tf = flops / (f16_ms * 1e9);

                    for _ in 0..3 {
                        f16m.gemm_f16(&stream, GgmlType::Q4K, dw, dx16, dy, rows, cols, n).unwrap();
                    }
                    stream.sync().unwrap();
                    let t2 = Instant::now();
                    for _ in 0..iters {
                        f16m.gemm_f16(&stream, GgmlType::Q4K, dw, dx16, dy, rows, cols, n).unwrap();
                    }
                    stream.sync().unwrap();
                    let pure_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    let pure_tf = flops / (pure_ms * 1e9);

                    eprintln!(
                        "bench Q4K {rows}x{cols} n={n}: i8_64x64 {i8_ms:.3} ms ({i8_tf:.2} TF) -> f16_cast+gemm {f16_ms:.3} ms ({f16_tf:.2} TF, {:.2}x) | f16_gemm {pure_ms:.3} ms ({pure_tf:.2} TF, {:.2}x)",
                        i8_ms / f16_ms,
                        i8_ms / pure_ms
                    );
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }
}
