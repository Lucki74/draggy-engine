//! Device-resident quantized matmul launcher reusing `ptx::module_dp4a` (`sm_61`),
//! `ptx::module` (`sm_52`), shared `Q8_1` activation quantization for projection groups,
//! and 4-warp cooperative shared-memory tiled `dp4a` kernels for `Q4_K`, `Q6_K`, and `Q8_0`.

use super::buf::{DevPtr, GraphApi, Stream};
use crate::ptx;
use infer_core::quant::GgmlType;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::fmt::Write;
use std::sync::{Arc, Mutex};

const TILED_MIN_N: usize = 8;
const TILED_N: usize = 16;
const TILED_ROWS: usize = 4;

fn supports_tiled(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4K | GgmlType::Q6K | GgmlType::Q8_0)
}

fn tiled_smem_bytes(ty: GgmlType) -> usize {
    match ty {
        GgmlType::Q8_0 => TILED_N * 4 * ptx::Q8_1_BYTES, // 16 * 160 = 2,560 B
        _ => TILED_N * 8 * ptx::Q8_1_BYTES,              // 16 * 320 = 5,120 B
    }
}

fn common_tiled_reduce_store() -> (String, String, String) {
    let mut sums = String::new();
    let mut reduce = String::new();
    let mut store = String::new();
    for t in 0..TILED_N {
        let _ = writeln!(sums, "mov.f32 %a{t}, 0f00000000;");
        for by in [16, 8, 4, 2, 1] {
            let _ = write!(
                reduce,
                "mov.b32 %r40, %a{t};\nshfl.sync.down.b32 %r41, %r40, {by}, 31, -1;\nmov.b32 %f1, %r41;\nadd.f32 %a{t}, %a{t}, %f1;\n"
            );
        }
        let _ = write!(
            store,
            "add.u32 %r17, %r11, {t};\nsetp.lt.u32 %p3, %r17, %r4;\nand.pred %p4, %p3, %p5;\nmul.lo.u32 %r18, %r17, %r1;\nadd.u32 %r18, %r18, %r10;\nmul.wide.u32 %rd12, %r18, 4;\nadd.u64 %rd13, %rd3, %rd12;\n@%p4 st.global.f32 [%rd13], %a{t};\n"
        );
    }
    (sums, reduce, store)
}

/// Generates a 4-warp cooperative `smem` `dp4a` kernel (`TILE_N = 16`, `ROWS_PER_CTA = 4`)
/// for `Q8_0`, `Q4_K`, or `Q6_K`. All 4 warps share the 16-token `Q8_1` activation tile in
/// module-scope `.extern .shared .align 16 .b8 smem[];`.
pub fn module_tiled_dp4a(ty: GgmlType) -> Option<String> {
    if !supports_tiled(ty) {
        return None;
    }
    let (step, bs, x_step_bytes) = match ty {
        GgmlType::Q8_0 => (4usize, 34usize, 4 * ptx::Q8_1_BYTES), // 160B per token
        GgmlType::Q4K => (1, 144, 8 * ptx::Q8_1_BYTES),           // 320B per token
        GgmlType::Q6K => (1, 210, 8 * ptx::Q8_1_BYTES),           // 320B per token
        _ => return None,
    };
    let stride = step * bs;
    let x_blk_bytes = x_step_bytes / step;
    let total_words = (TILED_N * x_step_bytes) / 4;
    let words_per_tok = x_step_bytes / 4;
    let (sums, reduce, store) = common_tiled_reduce_store();

    let (prep, loop_body) = match ty {
        GgmlType::Q8_0 => {
            let prep = "\
    shr.u32 %r20, %r12, 3;\n\
    and.b32 %r21, %r12, 7;\n\
    mul.lo.u32 %r22, %r20, 34;\n\
    cvt.u64.u32 %rd14, %r22;\n\
    shl.b32 %r23, %r21, 2;\n\
    add.u32 %r23, %r23, %r22;\n\
    add.u32 %r23, %r23, 2;\n\
    cvt.u64.u32 %rd15, %r23;\n\
    mul.lo.u32 %r24, %r20, 40;\n\
    shl.b32 %r25, %r21, 2;\n\
    add.u32 %r25, %r25, %r24;\n\
    add.u32 %r25, %r25, 8;\n\
    cvt.u64.u32 %rd24, %r24;\n\
    cvt.u64.u32 %rd25, %r25;\n";
            let mut b = String::from(
                "add.u32 %r26, %r13, %r20;\n\
                 setp.lt.u32 %p2, %r26, %r5;\n\
                 and.pred %p2, %p2, %p5;\n\
                 mov.f32 %f3, 0f00000000;\n\
                 mov.u32 %r32, 0;\n\
                 @%p2 add.u64 %rd6, %rd10, %rd14;\n\
                 @%p2 ld.global.u16 %h0, [%rd6];\n\
                 @%p2 cvt.f32.f16 %f3, %h0;\n\
                 @%p2 add.u64 %rd6, %rd10, %rd15;\n\
                 @%p2 ld.global.u16 %r32, [%rd6];\n\
                 @%p2 ld.global.u16 %r33, [%rd6+2];\n\
                 @%p2 shl.b32 %r33, %r33, 16;\n\
                 @%p2 or.b32 %r32, %r32, %r33;\n",
            );
            for t in 0..TILED_N {
                let tok_off = t * x_step_bytes;
                let _ = write!(
                    b,
                    "add.u64 %rd6, %rd26, {tok_off};\n\
                     add.u64 %rd7, %rd6, %rd24;\n\
                     ld.f32 %f4, [%rd7];\n\
                     add.u64 %rd7, %rd6, %rd25;\n\
                     ld.s32 %r34, [%rd7];\n\
                     dp4a.s32.s32 %r35, %r32, %r34, 0;\n\
                     cvt.rn.f32.s32 %f5, %r35;\n\
                     mul.f32 %f6, %f3, %f4;\n\
                     @%p2 fma.rn.f32 %a{t}, %f6, %f5, %a{t};\n"
                );
            }
            (prep, b)
        }
        GgmlType::Q4K => {
            // lane 0..31 -> sb = lane >> 2 (0..8), wi = lane & 3 (0..4, 8 bytes/lane).
            // c = sb >> 1 (0..4), is_hi = sb & 1 (0..2).
            let prep = "\
    shr.u32 %r20, %r12, 2;\n\
    and.b32 %r21, %r12, 3;\n\
    shr.u32 %r22, %r20, 1;\n\
    and.b32 %r23, %r20, 1;\n\
    shl.b32 %r24, %r23, 2;\n\
    shl.b32 %r25, %r22, 5;\n\
    shl.b32 %r26, %r21, 3;\n\
    add.u32 %r25, %r25, %r26;\n\
    add.u32 %r25, %r25, 16;\n\
    cvt.u64.u32 %rd14, %r25;\n\
    mul.lo.u32 %r27, %r20, 40;\n\
    cvt.u64.u32 %rd24, %r27;\n\
    add.u32 %r28, %r27, %r26;\n\
    add.u32 %r28, %r28, 8;\n\
    cvt.u64.u32 %rd25, %r28;\n\
    setp.eq.u32 %p6, %r21, 0;\n";
            let mut b = String::from(
                "mov.f32 %f3, 0f00000000;\n\
                 mov.f32 %f4, 0f00000000;\n\
                 mov.f32 %f7, 0f00000000;\n\
                 mov.f32 %f8, 0f00000000;\n\
                 mov.u32 %r32, 0;\n\
                 mov.u32 %r33, 0;\n\
                 @%p5 ld.global.u16 %h0, [%rd10];\n\
                 @%p5 cvt.f32.f16 %f3, %h0;\n\
                 @%p5 ld.global.u16 %h1, [%rd10+2];\n\
                 @%p5 cvt.f32.f16 %f4, %h1;\n\
                 @%p5 add.u64 %rd6, %rd10, %rd14;\n\
                 @%p5 ld.global.u32 %r32, [%rd6];\n\
                 @%p5 ld.global.u32 %r33, [%rd6+4];\n\
                 @%p5 shr.u32 %r32, %r32, %r24;\n\
                 @%p5 shr.u32 %r33, %r33, %r24;\n\
                 @%p5 and.b32 %r32, %r32, 252645135;\n\
                 @%p5 and.b32 %r33, %r33, 252645135;\n\
                 setp.lt.u32 %p7, %r20, 4;\n\
                 add.u32 %r29, %r20, 4;\n\
                 cvt.u64.u32 %rd6, %r29;\n\
                 add.u64 %rd6, %rd10, %rd6;\n\
                 @%p5 ld.global.u8 %r30, [%rd6];\n\
                 @%p5 ld.global.u8 %r31, [%rd6+4];\n\
                 and.b32 %r36, %r30, 63;\n\
                 and.b32 %r37, %r31, 63;\n\
                 add.u32 %r29, %r20, 8;\n\
                 cvt.u64.u32 %rd6, %r29;\n\
                 add.u64 %rd6, %rd10, %rd6;\n\
                 @%p5 ld.global.u8 %r38, [%rd6];\n\
                 and.b32 %r39, %r38, 15;\n\
                 shr.u32 %r38, %r38, 4;\n\
                 shr.u32 %r30, %r30, 6;\n\
                 shl.b32 %r30, %r30, 4;\n\
                 or.b32 %r39, %r39, %r30;\n\
                 shr.u32 %r31, %r31, 6;\n\
                 shl.b32 %r31, %r31, 4;\n\
                 or.b32 %r38, %r38, %r31;\n\
                 selp.u32 %r36, %r36, %r39, %p7;\n\
                 selp.u32 %r37, %r37, %r38, %p7;\n\
                 cvt.rn.f32.u32 %f7, %r36;\n\
                 cvt.rn.f32.u32 %f8, %r37;\n\
                 mul.f32 %f7, %f3, %f7;\n\
                 mul.f32 %f8, %f4, %f8;\n",
            );
            for t in 0..TILED_N {
                let tok_off = t * x_step_bytes;
                let _ = write!(
                    b,
                    "add.u64 %rd6, %rd26, {tok_off};\n\
                     add.u64 %rd7, %rd6, %rd24;\n\
                     ld.f32 %f5, [%rd7];\n\
                     ld.f32 %f6, [%rd7+4];\n\
                     add.u64 %rd7, %rd6, %rd25;\n\
                     ld.s32 %r34, [%rd7];\n\
                     ld.s32 %r35, [%rd7+4];\n\
                     dp4a.s32.s32 %r36, %r32, %r34, 0;\n\
                     dp4a.s32.s32 %r36, %r33, %r35, %r36;\n\
                     cvt.rn.f32.s32 %f9, %r36;\n\
                     mul.f32 %f10, %f7, %f5;\n\
                     @%p5 fma.rn.f32 %a{t}, %f10, %f9, %a{t};\n\
                     mul.f32 %f10, %f8, %f6;\n\
                     neg.f32 %f10, %f10;\n\
                     and.pred %p8, %p5, %p6;\n\
                     @%p8 add.f32 %a{t}, %a{t}, %f10;\n"
                );
            }
            (prep, b)
        }
        GgmlType::Q6K => {
            // lane 0..31 -> half = lane >> 4, sub = (lane >> 2) & 3, k = lane & 3 (8 bytes/lane).
            // Uses u16 loads for ql/qh (Q6_K bs = 210, 2-byte aligned) and dp4a.u32.s32
            // with `-32 * sum(x)` to avoid cross-byte borrow.
            let prep = "\
    shr.u32 %r20, %r12, 4;\n\
    shr.u32 %r21, %r12, 2;\n\
    and.b32 %r21, %r21, 3;\n\
    and.b32 %r22, %r12, 3;\n\
    shl.b32 %r23, %r20, 6;\n\
    and.b32 %r24, %r21, 1;\n\
    shl.b32 %r24, %r24, 5;\n\
    add.u32 %r23, %r23, %r24;\n\
    shl.b32 %r25, %r22, 3;\n\
    add.u32 %r23, %r23, %r25;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    shl.b32 %r26, %r20, 5;\n\
    add.u32 %r26, %r26, 128;\n\
    add.u32 %r26, %r26, %r25;\n\
    cvt.u64.u32 %rd15, %r26;\n\
    shl.b32 %r27, %r20, 3;\n\
    shl.b32 %r28, %r21, 1;\n\
    add.u32 %r27, %r27, %r28;\n\
    shr.u32 %r28, %r22, 1;\n\
    add.u32 %r27, %r27, %r28;\n\
    add.u32 %r27, %r27, 192;\n\
    cvt.u64.u32 %rd23, %r27;\n\
    and.b32 %r29, %r21, 2;\n\
    shl.b32 %r29, %r29, 1;\n\
    shl.b32 %r30, %r21, 1;\n\
    shl.b32 %r31, %r20, 2;\n\
    add.u32 %r31, %r31, %r21;\n\
    mul.lo.u32 %r31, %r31, 40;\n\
    cvt.u64.u32 %rd24, %r31;\n\
    add.u32 %r31, %r31, %r25;\n\
    add.u32 %r31, %r31, 8;\n\
    cvt.u64.u32 %rd25, %r31;\n";
            let mut b = String::from(
                "mov.f32 %f3, 0f00000000;\n\
                 mov.f32 %f7, 0f00000000;\n\
                 mov.u32 %r32, 0;\n\
                 mov.u32 %r33, 0;\n\
                 mov.u32 %r36, 0;\n\
                 mov.u32 %r37, 0;\n\
                 @%p5 ld.global.u16 %h0, [%rd10+208];\n\
                 @%p5 cvt.f32.f16 %f3, %h0;\n\
                 @%p5 add.u64 %rd6, %rd10, %rd23;\n\
                 @%p5 ld.global.s8 %r38, [%rd6];\n\
                 @%p5 cvt.rn.f32.s32 %f7, %r38;\n\
                 @%p5 mul.f32 %f7, %f3, %f7;\n\
                 @%p5 add.u64 %rd6, %rd10, %rd14;\n\
                 @%p5 ld.global.u16 %r32, [%rd6];\n\
                 @%p5 ld.global.u16 %r38, [%rd6+2];\n\
                 @%p5 shl.b32 %r38, %r38, 16;\n\
                 @%p5 or.b32 %r32, %r32, %r38;\n\
                 @%p5 ld.global.u16 %r33, [%rd6+4];\n\
                 @%p5 ld.global.u16 %r38, [%rd6+6];\n\
                 @%p5 shl.b32 %r38, %r38, 16;\n\
                 @%p5 or.b32 %r33, %r33, %r38;\n\
                 @%p5 add.u64 %rd6, %rd10, %rd15;\n\
                 @%p5 ld.global.u16 %r36, [%rd6];\n\
                 @%p5 ld.global.u16 %r38, [%rd6+2];\n\
                 @%p5 shl.b32 %r38, %r38, 16;\n\
                 @%p5 or.b32 %r36, %r36, %r38;\n\
                 @%p5 ld.global.u16 %r37, [%rd6+4];\n\
                 @%p5 ld.global.u16 %r38, [%rd6+6];\n\
                 @%p5 shl.b32 %r38, %r38, 16;\n\
                 @%p5 or.b32 %r37, %r37, %r38;\n\
                 shr.u32 %r32, %r32, %r29;\n\
                 shr.u32 %r33, %r33, %r29;\n\
                 and.b32 %r32, %r32, 252645135;\n\
                 and.b32 %r33, %r33, 252645135;\n\
                 shr.u32 %r36, %r36, %r30;\n\
                 shr.u32 %r37, %r37, %r30;\n\
                 and.b32 %r36, %r36, 50529027;\n\
                 and.b32 %r37, %r37, 50529027;\n\
                 shl.b32 %r36, %r36, 4;\n\
                 shl.b32 %r37, %r37, 4;\n\
                 or.b32 %r32, %r32, %r36;\n\
                 or.b32 %r33, %r33, %r37;\n",
            );
            for t in 0..TILED_N {
                let tok_off = t * x_step_bytes;
                let _ = write!(
                    b,
                    "add.u64 %rd6, %rd26, {tok_off};\n\
                     add.u64 %rd7, %rd6, %rd24;\n\
                     ld.f32 %f5, [%rd7];\n\
                     add.u64 %rd7, %rd6, %rd25;\n\
                     ld.s32 %r34, [%rd7];\n\
                     ld.s32 %r35, [%rd7+4];\n\
                     dp4a.u32.s32 %r38, %r32, %r34, 0;\n\
                     dp4a.u32.s32 %r38, %r33, %r35, %r38;\n\
                     dp4a.u32.s32 %r39, 16843009, %r34, 0;\n\
                     dp4a.u32.s32 %r39, 16843009, %r35, %r39;\n\
                     shl.b32 %r39, %r39, 5;\n\
                     sub.s32 %r38, %r38, %r39;\n\
                     cvt.rn.f32.s32 %f9, %r38;\n\
                     mul.f32 %f10, %f7, %f5;\n\
                     @%p5 fma.rn.f32 %a{t}, %f10, %f9, %a{t};\n"
                );
            }
            (prep, b)
        }
        _ => return None,
    };

    Some(format!(
        r#".version 7.0
.target sm_61
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry mm_tiled(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u32 pn,
    .param .u32 pnblk,
    .param .u32 prb
)
{{
    .reg .pred %p<9>;
    .reg .b16 %h<4>;
    .reg .b32 %r<48>;
    .reg .b64 %rd<28>;
    .reg .f32 %f<16>;
    .reg .f32 %a<{TILED_N}>;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [px];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r4, [pn];
    ld.param.u32 %r5, [pnblk];
    ld.param.u32 %r6, [prb];

    // Q8_1 row stride in bytes: (cols / 32) * 40.
    shr.u32 %r2, %r2, 5;
    mul.lo.u32 %r2, %r2, 40;

    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %tid.x;
    and.b32 %r12, %r8, 31;
    shr.u32 %r14, %r8, 5;

    // CTA grid: row_tiles * n_tiles.
    add.u32 %r15, %r1, 3;
    shr.u32 %r15, %r15, 2;
    div.u32 %r9, %r7, %r15;
    mul.lo.u32 %r16, %r9, %r15;
    sub.u32 %r16, %r7, %r16;
    shl.b32 %r10, %r16, 2;
    add.u32 %r10, %r10, %r14;
    shl.b32 %r11, %r9, 4;

    setp.lt.u32 %p5, %r10, %r1;
    sub.u32 %r19, %r4, 1;

    mul.wide.u32 %rd4, %r10, %r6;
    add.u64 %rd10, %rd1, %rd4;
    cvta.shared.u64 %rd26, smem;

{prep}{sums}    mov.u32 %r13, 0;
LOOP:
    setp.ge.u32 %p1, %r13, %r5;
    @%p1 bra REDUCE;

    // Cooperatively load TILE_N Q8_1 token tiles into shared memory.
    mov.u32 %r42, %r8;
LOAD_LOOP:
    setp.ge.u32 %p7, %r42, {total_words};
    @%p7 bra LOAD_DONE;
    div.u32 %r43, %r42, {words_per_tok};
    mul.lo.u32 %r44, %r43, {words_per_tok};
    sub.u32 %r44, %r42, %r44;
    add.u32 %r45, %r11, %r43;
    min.u32 %r45, %r45, %r19;
    mul.wide.u32 %rd6, %r45, %r2;
    mul.wide.u32 %rd7, %r13, {x_blk_bytes};
    add.u64 %rd6, %rd6, %rd7;
    mul.wide.u32 %rd7, %r44, 4;
    add.u64 %rd6, %rd6, %rd7;
    add.u64 %rd6, %rd2, %rd6;
    ld.global.u32 %r46, [%rd6];
    mul.wide.u32 %rd7, %r42, 4;
    add.u64 %rd7, %rd26, %rd7;
    st.u32 [%rd7], %r46;
    add.u32 %r42, %r42, 128;
    bra LOAD_LOOP;
LOAD_DONE:
    bar.sync 0;
{loop_body}    bar.sync 0;
    add.u64 %rd10, %rd10, {stride};
    add.u32 %r13, %r13, {step};
    bra LOOP;
REDUCE:
{reduce}    setp.ne.u32 %p7, %r12, 0;
    @%p7 bra DONE;
{store}DONE:
    ret;
}}
"#
    ))
}

struct CompiledMatmul {
    funcs: HashMap<(GgmlType, usize), *mut c_void>,
    funcs_dp4a: HashMap<(GgmlType, usize), *mut c_void>,
    funcs_tiled: HashMap<GgmlType, *mut c_void>,
    quant_fn: Option<*mut c_void>,
}

// SAFETY: driver function handles are immutable once loaded on the context.
unsafe impl Send for CompiledMatmul {}

/// Lazily compiles and launches quantized matrix products on device pointers.
pub struct MatmulOps {
    api: Arc<GraphApi>,
    use_dp4a: bool,
    cache: Mutex<CompiledMatmul>,
}

// SAFETY: all mutable access to `cache` is guarded by `Mutex`.
unsafe impl Send for MatmulOps {}
unsafe impl Sync for MatmulOps {}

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

impl MatmulOps {
    pub fn new(api: Arc<GraphApi>, use_dp4a: bool) -> MatmulOps {
        MatmulOps {
            api,
            use_dp4a,
            cache: Mutex::new(CompiledMatmul {
                funcs: HashMap::new(),
                funcs_dp4a: HashMap::new(),
                funcs_tiled: HashMap::new(),
                quant_fn: None,
            }),
        }
    }

    pub fn use_dp4a(&self) -> bool {
        self.use_dp4a
    }

    /// Returns whether this kernel uses `dp4a` + `q8_1` activation quantization for `(ty, cols, n)`.
    pub fn will_use_dp4a(&self, ty: GgmlType, cols: usize, n: usize) -> bool {
        self.use_dp4a && n > 1 && cols % 32 == 0 && ptx::supports_dp4a(ty)
    }

    /// Returns whether the 4-warp shared-memory tiled `dp4a` kernel is selected for `(ty, cols, n)`.
    pub fn will_use_tiled(&self, ty: GgmlType, cols: usize, n: usize) -> bool {
        let ok_cols = ptx::kernel(ty).is_some_and(|k| cols % k.be == 0 && cols % 32 == 0) && (ty != GgmlType::Q8_0 || cols % 128 == 0);
        self.use_dp4a && n >= TILED_MIN_N && ok_cols && supports_tiled(ty)
    }

    /// Quantizes `n * cols` `f32` activations into `Q8_1` blocks at `q8_dst` once so
    /// projection groups (`Q/K/V`, `gate/up`) can reuse them.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for `n * cols * 4` (`x`) and
    /// `n * (cols / 32) * ptx::Q8_1_BYTES` (`q8_dst`).
    pub unsafe fn quantize_q8_1(&self, stream: &Stream, x: DevPtr, q8_dst: DevPtr, cols: usize, n: usize) -> Result<(), String> {
        if n == 0 || cols == 0 {
            return Ok(());
        }
        if cols % 32 != 0 {
            return Err(format!("cols {cols} not divisible by 32 for Q8_1 quantization"));
        }
        let qfn = {
            let mut st = self.cache.lock().map_err(|_| "matmul cache poisoned".to_string())?;
            if let Some(f) = st.quant_fn {
                f
            } else {
                let f = load_entry(&self.api, ptx::quant_q8_1_module(), "quant_q8_1")?;
                st.quant_fn = Some(f);
                f
            }
        };
        let mut x_ptr = x;
        let mut q8_ptr = q8_dst;
        let mut nblocks = ((n * cols) / 32) as u32;
        let mut qparams: [*mut c_void; 3] =
            [std::ptr::from_mut(&mut x_ptr).cast(), std::ptr::from_mut(&mut q8_ptr).cast(), std::ptr::from_mut(&mut nblocks).cast()];
        if (self.api.launch)(qfn, nblocks, 1, 1, 32, 1, 1, 0, stream.raw(), qparams.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("quant_q8_1 launch failed".into());
        }
        Ok(())
    }

    /// Launches `y[t, r] = dot(w[r, :], q8_src[t, :])` using a pre-quantized `Q8_1` activation buffer.
    ///
    /// # Safety
    /// `q8_src` must hold `n * (cols / 32) * ptx::Q8_1_BYTES` bytes produced by [`Self::quantize_q8_1`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_q8(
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
        if rows == 0 || n == 0 {
            return Ok(());
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported CUDA weight type {ty:?}"))?;
        if cols % k.be != 0 || cols % 32 != 0 {
            return Err(format!("cols {cols} not compatible with {ty:?} Q8_1"));
        }
        if self.will_use_tiled(ty, cols, n) {
            let func = {
                let mut st = self.cache.lock().map_err(|_| "matmul cache poisoned".to_string())?;
                if let Some(f) = st.funcs_tiled.get(&ty) {
                    *f
                } else {
                    let ptx_src = module_tiled_dp4a(ty).ok_or_else(|| format!("no tiled kernel for {ty:?}"))?;
                    let f = load_entry(&self.api, &ptx_src, "mm_tiled")?;
                    st.funcs_tiled.insert(ty, f);
                    f
                }
            };
            let mut w_ptr = w;
            let mut x_ptr = q8_src;
            let mut y_ptr = y;
            let mut rows_u = rows as u32;
            let mut cols_u = cols as u32;
            let mut n_u = n as u32;
            let mut nblk_u = (cols / k.be) as u32;
            let mut rb_u = ((cols / k.be) * k.bs) as u32;
            let mut params: [*mut c_void; 8] = [
                std::ptr::from_mut(&mut w_ptr).cast(),
                std::ptr::from_mut(&mut x_ptr).cast(),
                std::ptr::from_mut(&mut y_ptr).cast(),
                std::ptr::from_mut(&mut rows_u).cast(),
                std::ptr::from_mut(&mut cols_u).cast(),
                std::ptr::from_mut(&mut n_u).cast(),
                std::ptr::from_mut(&mut nblk_u).cast(),
                std::ptr::from_mut(&mut rb_u).cast(),
            ];
            let grid = (rows.div_ceil(TILED_ROWS) * n.div_ceil(TILED_N)) as u32;
            let smem = tiled_smem_bytes(ty) as u32;
            if (self.api.launch)(func, grid, 1, 1, 128, 1, 1, smem, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
                return Err(format!("mm_tiled launch failed for {ty:?} ({rows}x{cols}, n={n})"));
            }
            return Ok(());
        }

        let tile = if n == 1 { 1 } else { ptx::TILE };
        let func = {
            let mut st = self.cache.lock().map_err(|_| "matmul cache poisoned".to_string())?;
            if let Some(f) = st.funcs_dp4a.get(&(ty, tile)) {
                *f
            } else {
                let ptx_src = ptx::module_dp4a(&k, tile).ok_or_else(|| format!("no dp4a kernel for {ty:?}"))?;
                let f = load_entry(&self.api, &ptx_src, "mm")?;
                st.funcs_dp4a.insert((ty, tile), f);
                f
            }
        };
        let mut w_ptr = w;
        let mut x_ptr = q8_src;
        let mut y_ptr = y;
        let mut rows_u = rows as u32;
        let mut cols_u = cols as u32;
        let mut row0_u = 0u32;
        let mut n_u = n as u32;
        let mut nblk_u = (cols / k.be) as u32;
        let mut rb_u = ((cols / k.be) * k.bs) as u32;
        let mut params: [*mut c_void; 9] = [
            std::ptr::from_mut(&mut w_ptr).cast(),
            std::ptr::from_mut(&mut x_ptr).cast(),
            std::ptr::from_mut(&mut y_ptr).cast(),
            std::ptr::from_mut(&mut rows_u).cast(),
            std::ptr::from_mut(&mut cols_u).cast(),
            std::ptr::from_mut(&mut row0_u).cast(),
            std::ptr::from_mut(&mut n_u).cast(),
            std::ptr::from_mut(&mut nblk_u).cast(),
            std::ptr::from_mut(&mut rb_u).cast(),
        ];
        let grid = (rows * n.div_ceil(tile)) as u32;
        if (self.api.launch)(func, grid, 1, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err(format!("mm launch failed for {ty:?} ({rows}x{cols}, n={n})"));
        }
        Ok(())
    }

    /// Launches `y[t, r] = dot(w[r, :], x[t, :])` for `n` tokens directly on device pointers.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for the matrix, input, output, and (when
    /// `will_use_dp4a` is true) `n * (cols / 32) * ptx::Q8_1_BYTES` scratch bytes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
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
        if rows == 0 || n == 0 {
            return Ok(());
        }
        if self.will_use_dp4a(ty, cols, n) {
            self.quantize_q8_1(stream, x, q8_scratch, cols, n)?;
            return self.launch_q8(stream, ty, w, q8_scratch, y, rows, cols, n);
        }
        let k = ptx::kernel(ty).ok_or_else(|| format!("unsupported CUDA weight type {ty:?}"))?;
        if cols % k.be != 0 {
            return Err(format!("cols {cols} not divisible by block size {}", k.be));
        }
        let tile = if n == 1 { 1 } else { ptx::TILE };
        let func = {
            let mut st = self.cache.lock().map_err(|_| "matmul cache poisoned".to_string())?;
            if let Some(f) = st.funcs.get(&(ty, tile)) {
                *f
            } else {
                let ptx_src = ptx::module(&k, tile);
                let f = load_entry(&self.api, &ptx_src, "mm")?;
                st.funcs.insert((ty, tile), f);
                f
            }
        };
        let mut w_ptr = w;
        let mut x_ptr = x;
        let mut y_ptr = y;
        let mut rows_u = rows as u32;
        let mut cols_u = cols as u32;
        let mut row0_u = 0u32;
        let mut n_u = n as u32;
        let mut nblk_u = if k.be == 1 { cols as u32 } else { (cols / k.be) as u32 };
        let mut rb_u = ((cols / k.be) * k.bs) as u32;
        let mut params: [*mut c_void; 9] = [
            std::ptr::from_mut(&mut w_ptr).cast(),
            std::ptr::from_mut(&mut x_ptr).cast(),
            std::ptr::from_mut(&mut y_ptr).cast(),
            std::ptr::from_mut(&mut rows_u).cast(),
            std::ptr::from_mut(&mut cols_u).cast(),
            std::ptr::from_mut(&mut row0_u).cast(),
            std::ptr::from_mut(&mut n_u).cast(),
            std::ptr::from_mut(&mut nblk_u).cast(),
            std::ptr::from_mut(&mut rb_u).cast(),
        ];
        let grid = (rows * n.div_ceil(tile)) as u32;
        if (self.api.launch)(func, grid, 1, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err(format!("mm launch failed for {ty:?} ({rows}x{cols}, n={n})"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::buf::{DevPool, GraphApi};
    use super::*;
    use infer_core::quant::dequantize_row;

    fn check_tiled_ptx(ty: GgmlType, src: &str) {
        assert!(src.contains(".version 7.0"), "{ty:?}: missing .version 7.0");
        assert!(src.contains(".target sm_61"), "{ty:?}: missing .target sm_61");
        assert!(src.contains(".extern .shared .align 16 .b8 smem[];"), "{ty:?}: missing module-scope smem");
        assert!(src.contains("cvta.shared.u64"), "{ty:?}: missing cvta.shared.u64");
        assert!(!src.contains("st.shared"), "{ty:?}: use generic st after cvta.shared");
        assert!(!src.contains("ld.shared"), "{ty:?}: use generic ld after cvta.shared");
        assert!(!src.contains("shfl.sync.down.b32 %f"), "{ty:?}: bitcast f32 through b32");
        let opens = src.bytes().filter(|&b| b == b'{').count();
        let closes = src.bytes().filter(|&b| b == b'}').count();
        assert_eq!(opens, closes, "{ty:?}: unbalanced braces");
        for line in src.lines() {
            let t = line.trim();
            if let Some(target) = t.strip_prefix("bra ").or_else(|| t.split_once("bra ").map(|(_, r)| r)) {
                let lbl = target.trim_end_matches(';');
                assert!(src.contains(&format!("{lbl}:")), "{ty:?}: missing label {lbl}");
            }
        }
    }

    #[test]
    fn tiled_ptx_and_gating_are_well_formed() {
        for ty in [GgmlType::Q4K, GgmlType::Q6K, GgmlType::Q8_0] {
            let src = module_tiled_dp4a(ty).unwrap();
            check_tiled_ptx(ty, &src);
        }
        assert!(module_tiled_dp4a(GgmlType::F32).is_none());
        assert!(module_tiled_dp4a(GgmlType::Q5K).is_none());
    }

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    }

    #[test]
    fn cuda_gpu_tiled_dp4a_matches_cpu() {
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
                let mut pool = DevPool::new(api.clone(), ctx, 64 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let ops = MatmulOps::new(api.clone(), true);
                let (rows, cols) = (37usize, 512usize);
                let mut seed = 101u64;
                for (ty, scales) in [(GgmlType::Q8_0, &[0usize][..]), (GgmlType::Q4K, &[0, 2]), (GgmlType::Q6K, &[208])] {
                    let k = ptx::kernel(ty).unwrap();
                    let rb = cols / k.be * k.bs;
                    let mut wdata: Vec<u8> = (0..rows * rb).map(|_| lcg(&mut seed) as u8).collect();
                    for r in 0..rows {
                        for b in 0..cols / k.be {
                            for &o in scales {
                                let h = 0x3400u16 + (lcg(&mut seed) % 0x0400) as u16;
                                let at = r * rb + b * k.bs + o;
                                wdata[at..at + 2].copy_from_slice(&h.to_le_bytes());
                            }
                        }
                    }
                    let dw = pool.alloc(wdata.len()).unwrap();
                    stream.htod_async(dw, &wdata).unwrap();
                    for n in [1usize, 7, 16, 32, 33, 64] {
                        let x: Vec<f32> = (0..n * cols).map(|_| (lcg(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect();
                        let dx = pool.alloc(x.len() * 4).unwrap();
                        let dy = pool.alloc(n * rows * 4).unwrap();
                        let dq8 = pool.alloc(n * (cols / 32) * ptx::Q8_1_BYTES).unwrap();
                        stream.htod_async(dx, as_bytes(&x)).unwrap();
                        ops.launch(&stream, ty, dw, dx, dy, dq8, rows, cols, n).unwrap();
                        let mut got = vec![0f32; n * rows];
                        stream.dtoh_async(as_bytes_mut(&mut got), dy).unwrap();
                        stream.sync().unwrap();
                        let mut wrow = vec![0f32; cols];
                        let use_q8 = ops.will_use_dp4a(ty, cols, n);
                        for t in 0..n {
                            let xt = &x[t * cols..(t + 1) * cols];
                            // Exact `quant_q8_1_module` reference per 32-element block.
                            let mut x_q8 = vec![0f32; cols];
                            let mut x_d = vec![0f32; cols / 32];
                            if use_q8 {
                                for (bi, (blk, dst)) in xt.chunks_exact(32).zip(x_q8.chunks_exact_mut(32)).enumerate() {
                                    let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                                    let d = amax / 127.0;
                                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                                    x_d[bi] = d;
                                    for (j, &v) in blk.iter().enumerate() {
                                        let q = (v * inv).round_ties_even().clamp(-127.0, 127.0);
                                        dst[j] = q * d;
                                    }
                                }
                            }
                            for r in 0..rows {
                                dequantize_row(ty, &wdata[r * rb..(r + 1) * rb], &mut wrow);
                                let want_f32: f64 = wrow.iter().zip(xt).map(|(a, b)| *a as f64 * *b as f64).sum();
                                let g = got[t * rows + r] as f64;
                                if use_q8 {
                                    let want_q8: f64 = wrow.iter().zip(&x_q8).map(|(a, b)| *a as f64 * *b as f64).sum();
                                    let err_bound: f64 = wrow
                                        .chunks_exact(32)
                                        .zip(&x_d)
                                        .map(|(wb, &d)| 0.5 * d as f64 * wb.iter().map(|w| w.abs() as f64).sum::<f64>())
                                        .sum();
                                    assert!(
                                        (g - want_q8).abs() < 1e-3 * (1.0 + want_q8.abs()),
                                        "{ty:?} n={n} t={t} r={r} q8: {g} vs {want_q8}"
                                    );
                                    assert!(
                                        (g - want_f32).abs() < err_bound + 1e-3 * (1.0 + want_f32.abs()),
                                        "{ty:?} n={n} t={t} r={r} f32: {g} vs {want_f32} (bound {err_bound})"
                                    );
                                } else {
                                    assert!(
                                        (g - want_f32).abs() < 1e-3 * (1.0 + want_f32.abs()),
                                        "{ty:?} n={n} t={t} r={r}: {g} vs {want_f32}"
                                    );
                                }
                            }
                        }
                    }
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    fn as_bytes(s: &[f32]) -> &[u8] {
        // SAFETY: f32 slice is initialized POD bytes.
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), std::mem::size_of_val(s)) }
    }

    fn as_bytes_mut(s: &mut [f32]) -> &mut [u8] {
        // SAFETY: f32 slice is initialized POD bytes with exclusive access.
        unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), std::mem::size_of_val(s)) }
    }
}
