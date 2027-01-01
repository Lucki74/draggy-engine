//! Pure-PTX `sm_80`+ FP16 Tensor Core FlashAttention-2 prefill kernel
//! (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`).
//!
//! Geometry (fits in `< 48 KiB` dynamic shared memory with zero `cuFuncSetAttribute`):
//! - `4` warps (`128` threads/CTA), `Br = 64` rows/CTA (`16` Q-rows/warp).
//! - Packs `G = n_head / n_head_kv` GQA heads into `Br` for any `G` in `1..=16`
//!   (Llama 3.2 1B `G=4` -> `16` tokens x `4` heads; SmolLM2 `G=3` -> `21` tokens x `3` heads).
//! - `head_dim = 64`: `Bc = 64`, `Q` in registers (`16` `.b32`), `K/V` in smem (`18 KiB`, 2-stage `cp.async` `36 KiB` for `f16`).
//! - `head_dim = 128`: `Bc = 32`, `Q/K/V` in smem (`34 KiB`, 2-stage `cp.async` `48 KiB` for `f16`).
//! - `head_dim = 256`: `Bc = 16`, `Q/K/V` in smem (`48 KiB`, exact fit with zero `cuFuncSetAttribute`).
//! - Zero `S/P` smem round-trip: `S = Q·K^T` outputs pack directly via `cvt.rn.f16x2.f32`
//!   into the `{a0, a1, a2, a3}` A-fragment of `O += P·V`.

use super::super::buf::{DevPtr, GraphApi, Stream};
use super::AttnParams;
use std::ffi::{c_int, c_void, CString};
use std::fmt::Write as _;

/// Minimum compute capability (`major * 10 + minor`) for `m16n8k16.f32.f16.f16.f32`.
pub const MIN_CC: u32 = 80;
/// Rows per CTA (`4` warps * `16` rows/warp).
pub const BR: u32 = 64;
const WARPS: u32 = 4;
const LOG2E: f32 = std::f32::consts::LOG2_E;

/// Dynamic smem bytes for `head_dim = 64` `f32` KV (`K[64x72] + V[64x72]` f16 = `18,432 B`).
pub const SMEM_D64: u32 = 2 * 64 * 72 * 2;
/// Dynamic smem bytes for `head_dim = 64` `f16` KV 2-stage `cp.async` (`2 * 2 * 64 * 72 * 2 = 36,864 B`).
pub const SMEM_D64_PIPE: u32 = 2 * 2 * 64 * 72 * 2;
/// Dynamic smem bytes for `head_dim = 128` `f32` KV (`Q[64x136] + K[32x136] + V[32x136]` f16 = `34,816 B`).
pub const SMEM_D128: u32 = (64 + 32 + 32) * 136 * 2;
/// Dynamic smem bytes for `head_dim = 128` `f16` KV 2-stage `cp.async` (`(64 + 2 * 64) * 128 * 2 = 49,152 B`).
pub const SMEM_D128_PIPE: u32 = (64 + 2 * (32 + 32)) * 128 * 2;
/// Dynamic smem bytes for `head_dim = 256` (`(64 + 16 + 16) * 256 * 2 = 49,152 B`, exact `48 KiB`).
pub const SMEM_D256: u32 = (64 + 16 + 16) * 256 * 2;

/// Returns `true` when `DRAGGY_CUDA_NO_FA2` is unset and `cc >= 80`.
pub fn is_available(cc: u32) -> bool {
    cc >= MIN_CC && std::env::var_os("DRAGGY_CUDA_NO_FA2").is_none()
}

/// Returns `true` when `p` can run on the FlashAttention-2 Tensor Core prefill kernel.
pub fn supports(p: &AttnParams) -> bool {
    if p.n < 16 || p.gated || p.attn_softcap != 0.0 || p.n_head_kv == 0 || !p.n_head.is_multiple_of(p.n_head_kv) {
        return false;
    }
    if !matches!(p.head_dim, 64 | 128 | 256) {
        return false;
    }
    let g = p.n_head / p.n_head_kv;
    (1..=16).contains(&g)
}

/// Queries the compute capability (`major * 10 + minor`) of the current CUDA context's device.
///
/// # Safety
/// A valid CUDA context should be current; returns `0` if querying fails.
pub unsafe fn query_current_cc(api: &GraphApi) -> u32 {
    let names: &[&str] = if cfg!(windows) { &["nvcuda.dll"] } else { &["libcuda.so.1", "libcuda.so"] };
    let Ok(lib) = names.iter().find_map(|n| libloading::Library::new(*n).ok()).ok_or(()) else {
        return 0;
    };
    let Ok(get_dev): Result<libloading::Symbol<unsafe extern "C" fn(*mut c_int) -> c_int>, _> = lib.get(b"cuCtxGetDevice\0") else {
        return 0;
    };
    let mut dev: c_int = 0;
    if get_dev(&mut dev) != 0 {
        return 0;
    }
    let (mut major, mut minor): (c_int, c_int) = (0, 0);
    if (api.device_get_attribute)(&mut major, 75, dev) == 0 && (api.device_get_attribute)(&mut minor, 76, dev) == 0 {
        (major as u32) * 10 + (minor as u32)
    } else {
        0
    }
}

/// Compiled FlashAttention-2 kernels (all 6 `(f16_kv, head_dim)` variants).
pub struct Fa2Kernels {
    f32_d64: *mut c_void,
    f16_d64: *mut c_void,
    f32_d128: *mut c_void,
    f16_d128: *mut c_void,
    f32_d256: *mut c_void,
    f16_d256: *mut c_void,
}

// SAFETY: driver function handles are immutable once loaded on the context.
unsafe impl Send for Fa2Kernels {}
unsafe impl Sync for Fa2Kernels {}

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

impl Fa2Kernels {
    /// Compiles FA2 kernels when `cc >= 80` and `DRAGGY_CUDA_NO_FA2` is unset.
    ///
    /// # Safety
    /// A valid CUDA context must be current on the calling thread.
    pub unsafe fn try_new(api: &GraphApi) -> Result<Option<Fa2Kernels>, String> {
        let cc = query_current_cc(api);
        if !is_available(cc) {
            return Ok(None);
        }
        Ok(Some(Fa2Kernels {
            f32_d64: compile(api, &ptx_fa2(false, 64), "fa2_mma_f32_d64")?,
            f16_d64: compile(api, &ptx_fa2(true, 64), "fa2_mma_f16_d64")?,
            f32_d128: compile(api, &ptx_fa2(false, 128), "fa2_mma_f32_d128")?,
            f16_d128: compile(api, &ptx_fa2(true, 128), "fa2_mma_f16_d128")?,
            f32_d256: compile(api, &ptx_fa2(false, 256), "fa2_mma_f32_d256")?,
            f16_d256: compile(api, &ptx_fa2(true, 256), "fa2_mma_f16_d256")?,
        }))
    }

    /// Launches the `sm_80`+ FlashAttention-2 Tensor Core prefill kernel.
    ///
    /// # Safety
    /// Device pointers must be valid and sized for the query, cache, and output dimensions.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        api: &GraphApi,
        stream: &Stream,
        q: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        out: DevPtr,
        p: AttnParams,
        f16: bool,
    ) -> Result<(), String> {
        let g = p.n_head / p.n_head_kv;
        let q_per_cta = BR / g;
        let (mut q, mut k_cache, mut v_cache, mut out) = (q, k_cache, v_cache, out);
        let (mut n_head, mut n_head_kv, mut pos0, mut n_ctx) = (p.n_head, p.n_head_kv, p.pos0, p.n_ctx);
        let (mut scale_log2e, mut window, mut n_u) = (p.attn_scale * LOG2E, p.window, p.n);
        let mut params: [*mut c_void; 11] = [
            std::ptr::from_mut(&mut q).cast(),
            std::ptr::from_mut(&mut k_cache).cast(),
            std::ptr::from_mut(&mut v_cache).cast(),
            std::ptr::from_mut(&mut out).cast(),
            std::ptr::from_mut(&mut n_head).cast(),
            std::ptr::from_mut(&mut n_head_kv).cast(),
            std::ptr::from_mut(&mut pos0).cast(),
            std::ptr::from_mut(&mut n_ctx).cast(),
            std::ptr::from_mut(&mut scale_log2e).cast(),
            std::ptr::from_mut(&mut window).cast(),
            std::ptr::from_mut(&mut n_u).cast(),
        ];
        let (func, smem) = match (f16, p.head_dim) {
            (false, 64) => (self.f32_d64, SMEM_D64),
            (true, 64) => (self.f16_d64, SMEM_D64_PIPE),
            (false, 128) => (self.f32_d128, SMEM_D128),
            (true, 128) => (self.f16_d128, SMEM_D128_PIPE),
            (false, 256) => (self.f32_d256, SMEM_D256),
            (true, 256) => (self.f16_d256, SMEM_D256),
            _ => return Err(format!("unsupported head_dim {} for fa2_mma", p.head_dim)),
        };
        let gx = p.n.div_ceil(q_per_cta);
        let gy = p.n_head_kv;
        if (api.launch)(func, gx, gy, 1, WARPS * 32, 1, 1, smem, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("fa2_mma launch failed".into());
        }
        Ok(())
    }
}

/// Emits cooperative `cp.async.cg` K/V tile prefetch into shared-memory buffer offset `buf_reg`.
#[allow(clippy::too_many_arguments)]
fn emit_kv_cpasync_stage(
    s: &mut String,
    k_reg: &str,
    buf_reg: &str,
    chunks_per_row: usize,
    stride_b: usize,
    smem_k_off: usize,
    smem_v_off: usize,
    kv_iters: usize,
) {
    for (is_v, base_off) in [(false, smem_k_off), (true, smem_v_off)] {
        let src_ptr = if is_v { "%rd3" } else { "%rd2" };
        for it in 0..kv_iters {
            let tid_add = it * 128;
            let _ = writeln!(
                s,
                "    add.u32 %r35, %r9, {tid_add};\n\
    div.u32 %r36, %r35, {chunks_per_row};\n\
    rem.u32 %r37, %r35, {chunks_per_row};\n\
    shl.b32 %r37, %r37, 3;\n\
    add.u32 %r38, {k_reg}, %r36;\n\
    mul.lo.u32 %r40, %r36, {stride_b};\n\
    shl.b32 %r41, %r37, 1;\n\
    add.u32 %r40, %r40, %r41;\n\
    add.u32 %r40, %r40, {buf_reg};\n\
    cvt.u64.u32 %rd5, %r40;\n\
    add.u64 %rd5, %rd20, %rd5;\n\
    cvta.to.shared.u64 %rd26, %rd5;\n\
    setp.lt.u32 %p1, %r38, %r21;\n\
    selp.u32 %r42, 16, 0, %p1;\n\
    mad.lo.u32 %r40, %r38, %r23, %r46;\n\
    add.u32 %r40, %r40, %r37;\n\
    cvt.u64.u32 %rd6, %r40;\n\
    shl.b64 %rd6, %rd6, 1;\n\
    add.u64 %rd6, {src_ptr}, %rd6;\n\
    selp.b64 %rd6, %rd6, {src_ptr}, %p1;\n\
    cp.async.cg.shared.global [%rd26+{base_off}], [%rd6], 16, %r42;"
            );
        }
    }
    s.push_str("    cp.async.commit_group;\n");
}

/// Generates pure PTX 7.0 (`sm_80`) for `fa2_mma_{f32|f16}_d{64|128|256}`.
pub fn ptx_fa2(f16_kv: bool, head_dim: u32) -> String {
    debug_assert!(matches!(head_dim, 64 | 128 | 256));
    let d = head_dim as usize;
    let bc: usize = match d {
        64 => 64,
        128 => 32,
        _ => 16,
    };
    let use_pipe = f16_kv && (d == 64 || d == 128);
    // d=256 and piped d=128 drop +8 padding to fit exactly inside default 48 KiB dynamic smem.
    let stride_f16: usize = match (d, use_pipe) {
        (64, _) => 72,
        (128, false) => 136,
        (128, true) => 128,
        _ => 256,
    };
    let stride_b: usize = stride_f16 * 2;
    let k_tiles_d = d / 16; // 4, 8, or 16
    let n_tiles_s = bc / 8; // 8, 4, or 2
    let n_tiles_o = d / 8; // 8, 16, or 32
    let k_tiles_p = bc / 16; // 4, 2, or 1
    let q_in_regs = d == 64;

    // Shared memory offsets (bytes):
    // d=64:  K at 0, V at 64*144 (9216). 1-stage = 18432 B, 2-stage pipe = 36864 B.
    // d=128: Q at 0, K at 64*stride_b, V at 96*stride_b. 1-stage = 34816 B, 2-stage pipe = 49152 B.
    // d=256: Q at 0, K at 64*512 (32768), V at 80*512 (40960). Total = 49152 B.
    let smem_q_off: usize = 0;
    let smem_k_off: usize = if q_in_regs { 0 } else { 64 * stride_b };
    let smem_v_off: usize = smem_k_off + bc * stride_b;
    let stage_b: usize = 2 * bc * stride_b;

    let d_shift: usize = d.trailing_zeros() as usize;
    let bc_shift: usize = bc.trailing_zeros() as usize;
    let kv_shift: usize = if f16_kv { 1 } else { 2 };
    let entry = format!("fa2_mma_{}_d{}", if f16_kv { "f16" } else { "f32" }, d);

    // f32 register layout:
    // O[n_tiles_o * 4]: %f1 .. %(n_tiles_o * 4)
    // S[n_tiles_s * 4]: right after O
    // m0, m1, l0, l1, scale_log2e, alpha0, alpha1, t0..t3, ftmp0..3
    let o_base = 1usize;
    let o_count = n_tiles_o * 4;
    let s_base = o_base + o_count;
    let s_count = n_tiles_s * 4;
    let f_m0 = s_base + s_count;
    let f_m1 = f_m0 + 1;
    let f_l0 = f_m1 + 1;
    let f_l1 = f_l0 + 1;
    let f_scale = f_l1 + 1;
    let f_a0 = f_scale + 1;
    let f_a1 = f_a0 + 1;
    let f_tm0 = f_a1 + 1;
    let f_tm1 = f_tm0 + 1;
    let f_ps0 = f_tm1 + 1;
    let f_ps1 = f_ps0 + 1;
    let f_t0 = f_ps1 + 1;
    let f_t1 = f_t0 + 1;
    let f_t2 = f_t1 + 1;
    let f_t3 = f_t2 + 1;
    let f_count = f_t3 + 2;

    // Q fragment registers (only used when q_in_regs == true, i.e., d=64 -> 16 b32).
    // Regular b32 regs: %r1 .. %r55, Q regs: %r56 .. %r71 (or unused for d=128).
    let q_reg_base = 56usize;
    let r_count = if q_in_regs { q_reg_base + k_tiles_d * 4 } else { 56usize };

    let mut s = String::with_capacity(28_672);
    let _ = writeln!(
        s,
        r#".version 7.0
.target sm_80
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry {entry}(
    .param .u64 pq,
    .param .u64 pk_cache,
    .param .u64 pv_cache,
    .param .u64 pout,
    .param .u32 pn_head,
    .param .u32 pn_head_kv,
    .param .u32 ppos0,
    .param .u32 pn_ctx,
    .param .f32 pscale_log2e,
    .param .u32 pwindow,
    .param .u32 pn
)
{{
    .reg .pred %p<12>;
    .reg .b32 %r<{r_count}>;
    .reg .b64 %rd<30>;
    .reg .f32 %f<{f_count}>;

    cvta.shared.u64 %rd20, smem;

    ld.param.u64 %rd1, [pq];
    ld.param.u64 %rd2, [pk_cache];
    ld.param.u64 %rd3, [pv_cache];
    ld.param.u64 %rd4, [pout];
    ld.param.u32 %r1, [pn_head];
    ld.param.u32 %r2, [pn_head_kv];
    ld.param.u32 %r3, [ppos0];
    ld.param.u32 %r4, [pn_ctx];
    ld.param.f32 %f{f_scale}, [pscale_log2e];
    ld.param.u32 %r5, [pwindow];
    ld.param.u32 %r6, [pn];

    mov.u32 %r7, %ctaid.x;        // q_tile
    mov.u32 %r8, %ctaid.y;        // kv_head
    mov.u32 %r9, %tid.x;          // 0..127
    shr.u32 %r10, %r9, 5;         // warp_id (0..3)
    and.b32 %r11, %r9, 31;        // lane (0..31)
    shr.u32 %r12, %r11, 2;        // gid (0..7)
    and.b32 %r13, %r11, 3;        // tid_g (0..3)

    div.u32 %r14, %r1, %r2;       // G (any integer in 1..=16)
    // q_per_cta = 64 / G; active_rows = q_per_cta * G (guards tail rows when 64 % G != 0).
    div.u32 %r16, 64, %r14;
    mul.lo.u32 %r15, %r16, %r14;  // active_rows (<= 64)
    mul.lo.u32 %r17, %r7, %r16;   // q_tok_min for this CTA
    add.u32 %r18, %r17, %r16;
    sub.u32 %r18, %r18, 1;
    sub.u32 %r19, %r6, 1;
    min.u32 %r18, %r18, %r19;     // q_tok_max (inclusive, clamped to n - 1)
    add.u32 %r19, %r3, %r17;      // q_min_pos = pos0 + q_tok_min
    add.u32 %r20, %r3, %r18;      // q_max_pos = pos0 + q_tok_max (inclusive)

    // kv_len = q_max_pos + 1 (since pos0 + n <= n_ctx)
    add.u32 %r21, %r20, 1;
    // h_base = kv_head * G
    mul.lo.u32 %r22, %r8, %r14;
    // kv row stride in elements: n_head_kv * D
    shl.b32 %r23, %r2, {d_shift};
    // warp_r0 = warp_id * 16
    shl.b32 %r24, %r10, 4;

    // Precompute q_pos0, q_pos1 for this lane's two MMA rows (r0, r1).
    add.u32 %r25, %r24, %r12;     // local_r0
    div.u32 %r26, %r25, %r14;     // q_tok_local0
    add.u32 %r26, %r17, %r26;     // q_tok0
    add.u32 %r27, %r3, %r26;      // q_pos0
    rem.u32 %r28, %r25, %r14;     // g0
    add.u32 %r28, %r22, %r28;     // h0

    add.u32 %r29, %r25, 8;        // local_r1
    div.u32 %r30, %r29, %r14;     // q_tok_local1
    add.u32 %r30, %r17, %r30;     // q_tok1
    add.u32 %r31, %r3, %r30;      // q_pos1
    rem.u32 %r32, %r29, %r14;     // g1
    add.u32 %r32, %r22, %r32;     // h1

    // k_start = (window > 0 && q_min_pos + 1 > window) ? ((q_min_pos + 1 - window) & ~(Bc-1)) : 0
    mov.u32 %r33, 0;
    setp.eq.u32 %p1, %r5, 0;
    @%p1 bra KSTART_DONE;
    add.u32 %r34, %r19, 1;
    setp.gt.u32 %p1, %r34, %r5;
    @%p1 sub.u32 %r33, %r34, %r5;
    and.b32 %r33, %r33, {};
KSTART_DONE:

    // ------------------------------------------------------------------
    // 1) Cooperative Q -> smem (convert f32 -> f16), 8 f16 per chunk.
    //    64 rows x D cols; 128 threads -> 2 threads/row (d=64) or 1 thread per 8 cols.
    //    Use flat chunk loop: chunks_per_row = D / 8 (8 for d=64, 16 for d=128).
    // ------------------------------------------------------------------
"#,
        !(bc as u32 - 1)
    );

    // Emit Q staging: chunks_total = 64 * (d / 8). 128 threads -> 4 iters (d=64) or 8 iters (d=128).
    let chunks_per_row = d / 8;
    let q_iters = (64 * chunks_per_row) / 128;
    for it in 0..q_iters {
        let tid_add = it * 128;
        let _ = writeln!(
            s,
            "    add.u32 %r35, %r9, {tid_add};\n\
    div.u32 %r36, %r35, {chunks_per_row};\n\
    rem.u32 %r37, %r35, {chunks_per_row};\n\
    shl.b32 %r37, %r37, 3;\n\
    div.u32 %r38, %r36, %r14;\n\
    add.u32 %r38, %r17, %r38;\n\
    rem.u32 %r39, %r36, %r14;\n\
    add.u32 %r39, %r22, %r39;\n\
    mul.lo.u32 %r40, %r36, {stride_b};\n\
    shl.b32 %r41, %r37, 1;\n\
    add.u32 %r40, %r40, %r41;\n\
    cvt.u64.u32 %rd5, %r40;\n\
    add.u64 %rd5, %rd20, %rd5;\n\
    setp.lt.u32 %p1, %r36, %r15;\n\
    setp.lt.u32 %p10, %r38, %r6;\n\
    and.pred %p1, %p1, %p10;\n\
    @!%p1 bra Q_ZERO_{it};\n\
    mad.lo.u32 %r40, %r38, %r1, %r39;\n\
    shl.b32 %r40, %r40, {d_shift};\n\
    add.u32 %r40, %r40, %r37;\n\
    cvt.u64.u32 %rd6, %r40;\n\
    shl.b64 %rd6, %rd6, 2;\n\
    add.u64 %rd6, %rd1, %rd6;\n\
    ld.global.v4.f32 {{%f{f_t0}, %f{f_t1}, %f{f_t2}, %f{f_t3}}}, [%rd6];\n\
    cvt.rn.f16x2.f32 %r42, %f{f_t1}, %f{f_t0};\n\
    cvt.rn.f16x2.f32 %r43, %f{f_t3}, %f{f_t2};\n\
    ld.global.v4.f32 {{%f{f_t0}, %f{f_t1}, %f{f_t2}, %f{f_t3}}}, [%rd6+16];\n\
    cvt.rn.f16x2.f32 %r44, %f{f_t1}, %f{f_t0};\n\
    cvt.rn.f16x2.f32 %r45, %f{f_t3}, %f{f_t2};\n\
    bra Q_ST_{it};\n\
Q_ZERO_{it}:\n\
    mov.b32 %r42, 0;\n\
    mov.b32 %r43, 0;\n\
    mov.b32 %r44, 0;\n\
    mov.b32 %r45, 0;\n\
Q_ST_{it}:\n\
    st.v4.b32 [%rd5+{smem_q_off}], {{%r42, %r43, %r44, %r45}};"
        );
    }

    s.push_str(
        r#"
    bar.sync 0;

    // Precompute ldmatrix shared-space pointers for this lane.
    // A-matrix (16x16): lane row = warp_r0 + (lane & 15), col_b = ((lane >> 4) * 8) * 2
"#,
    );
    let _ = writeln!(
        s,
        "    and.b32 %r35, %r11, 15;\n\
    add.u32 %r35, %r24, %r35;\n\
    mul.lo.u32 %r35, %r35, {stride_b};\n\
    shr.u32 %r36, %r11, 4;\n\
    shl.b32 %r36, %r36, 4;\n\
    add.u32 %r35, %r35, %r36;\n\
    cvt.u64.u32 %rd21, %r35;\n\
    add.u64 %rd21, %rd20, %rd21;\n\
    cvta.to.shared.u64 %rd21, %rd21; // ldmatrix Q ptr\n\
\n\
    // B-matrix for K^T (ldmatrix.x2, no .trans): row = (lane & 7), col_b = ((lane >> 3) & 1) * 16\n\
    and.b32 %r35, %r11, 7;\n\
    mul.lo.u32 %r35, %r35, {stride_b};\n\
    shr.u32 %r36, %r11, 3;\n\
    and.b32 %r36, %r36, 1;\n\
    shl.b32 %r36, %r36, 4;\n\
    add.u32 %r35, %r35, %r36;\n\
    cvt.u64.u32 %rd22, %r35;\n\
    add.u64 %rd22, %rd20, %rd22;\n\
    cvta.to.shared.u64 %rd22, %rd22; // ldmatrix K ptr (+smem_k_off + nt*8*stride_b + kd*32)\n\
\n\
    // B-matrix for V (ldmatrix.x2.trans): row = (lane & 15), col_b = 0\n\
    and.b32 %r35, %r11, 15;\n\
    mul.lo.u32 %r35, %r35, {stride_b};\n\
    cvt.u64.u32 %rd23, %r35;\n\
    add.u64 %rd23, %rd20, %rd23;\n\
    cvta.to.shared.u64 %rd23, %rd23; // ldmatrix V ptr (+smem_v_off + kt*16*stride_b + dt*16)"
    );

    if q_in_regs {
        for kd in 0..k_tiles_d {
            let qb = q_reg_base + kd * 4;
            let off = smem_q_off + kd * 32;
            let _ = writeln!(
                s,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r{qb}, %r{}, %r{}, %r{}}}, [%rd21+{off}];",
                qb + 1,
                qb + 2,
                qb + 3
            );
        }
        // Ensure all warps have loaded Q into registers before K overwrites smem[0].
        s.push_str("    bar.sync 0;\n");
    }

    // Initialize O=0, m=-FLT_MAX, l=0.
    for i in 0..o_count {
        let _ = writeln!(s, "    mov.f32 %f{}, 0f00000000;", o_base + i);
    }
    let _ = writeln!(
        s,
        "    mov.f32 %f{f_m0}, 0fFF7FFFFF;\n\
    mov.f32 %f{f_m1}, 0fFF7FFFFF;\n\
    mov.f32 %f{f_l0}, 0f00000000;\n\
    mov.f32 %f{f_l1}, 0f00000000;\n\
\n\
    // Precompute kv_head base offset in elems: kv_head * D\n\
    shl.b32 %r46, %r8, {d_shift};"
    );

    let kv_iters = (bc * chunks_per_row) / 128;
    if use_pipe {
        s.push_str("    mov.u32 %r54, 0; // cur_buf_off\n");
        s.push_str("    setp.gt.u32 %p1, %r33, %r20;\n    @%p1 bra K_DONE;\n");
        emit_kv_cpasync_stage(&mut s, "%r33", "%r54", chunks_per_row, stride_b, smem_k_off, smem_v_off, kv_iters);
    }

    s.push_str(
        "\nK_LOOP:\n\
    setp.gt.u32 %p1, %r33, %r20;\n\
    @%p1 bra K_DONE;\n",
    );

    if use_pipe {
        let _ = writeln!(
            s,
            "    add.u32 %r47, %r33, {bc};\n\
    setp.le.u32 %p10, %r47, %r20;\n\
    sub.u32 %r55, {stage_b}, %r54;\n\
    @!%p10 bra PIPE_WAIT0;"
        );
        emit_kv_cpasync_stage(&mut s, "%r47", "%r55", chunks_per_row, stride_b, smem_k_off, smem_v_off, kv_iters);
        s.push_str(
            "    cp.async.wait_group 1;\n\
    bra PIPE_SYNC;\n\
PIPE_WAIT0:\n\
    cp.async.wait_group 0;\n\
PIPE_SYNC:\n\
    bar.sync 0;\n\
    cvt.u64.u32 %rd27, %r54;\n\
    add.u64 %rd24, %rd22, %rd27;\n\
    add.u64 %rd25, %rd23, %rd27;\n",
        );
    } else {
        // Cooperative K and V staging (Bc rows x D cols).
        for (is_v, base_off, tag) in [(false, smem_k_off, "K"), (true, smem_v_off, "V")] {
            let src_ptr = if is_v { "%rd3" } else { "%rd2" };
            for it in 0..kv_iters {
                let tid_add = it * 128;
                let _ = writeln!(
                    s,
                    "    add.u32 %r35, %r9, {tid_add};\n\
    div.u32 %r36, %r35, {chunks_per_row};\n\
    rem.u32 %r37, %r35, {chunks_per_row};\n\
    shl.b32 %r37, %r37, 3;\n\
    add.u32 %r38, %r33, %r36;\n\
    mul.lo.u32 %r40, %r36, {stride_b};\n\
    shl.b32 %r41, %r37, 1;\n\
    add.u32 %r40, %r40, %r41;\n\
    cvt.u64.u32 %rd5, %r40;\n\
    add.u64 %rd5, %rd20, %rd5;\n\
    setp.lt.u32 %p1, %r38, %r21;\n\
    @!%p1 bra {tag}_Z_{it};\n\
    mad.lo.u32 %r40, %r38, %r23, %r46;\n\
    add.u32 %r40, %r40, %r37;\n\
    cvt.u64.u32 %rd6, %r40;\n\
    shl.b64 %rd6, %rd6, {kv_shift};\n\
    add.u64 %rd6, {src_ptr}, %rd6;"
                );
                if f16_kv {
                    let _ = writeln!(s, "    ld.global.v4.b32 {{%r42, %r43, %r44, %r45}}, [%rd6];");
                } else {
                    let _ = writeln!(
                        s,
                        "    ld.global.v4.f32 {{%f{f_t0}, %f{f_t1}, %f{f_t2}, %f{f_t3}}}, [%rd6];\n\
    cvt.rn.f16x2.f32 %r42, %f{f_t1}, %f{f_t0};\n\
    cvt.rn.f16x2.f32 %r43, %f{f_t3}, %f{f_t2};\n\
    ld.global.v4.f32 {{%f{f_t0}, %f{f_t1}, %f{f_t2}, %f{f_t3}}}, [%rd6+16];\n\
    cvt.rn.f16x2.f32 %r44, %f{f_t1}, %f{f_t0};\n\
    cvt.rn.f16x2.f32 %r45, %f{f_t3}, %f{f_t2};"
                    );
                }
                let _ = writeln!(
                    s,
                    "    bra {tag}_S_{it};\n\
{tag}_Z_{it}:\n\
    mov.b32 %r42, 0;\n\
    mov.b32 %r43, 0;\n\
    mov.b32 %r44, 0;\n\
    mov.b32 %r45, 0;\n\
{tag}_S_{it}:\n\
    st.v4.b32 [%rd5+{base_off}], {{%r42, %r43, %r44, %r45}};"
                );
            }
        }
        s.push_str("\n    bar.sync 0;\n\n");
    }

    let k_ldm_reg = if use_pipe { "%rd24" } else { "%rd22" };
    let v_ldm_reg = if use_pipe { "%rd25" } else { "%rd23" };

    // Zero S accumulators.
    for i in 0..s_count {
        let _ = writeln!(s, "    mov.f32 %f{}, 0f00000000;", s_base + i);
    }

    // S = Q @ K^T using mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32.
    for kd in 0..k_tiles_d {
        let (a0, a1, a2, a3) = if q_in_regs {
            let qb = q_reg_base + kd * 4;
            (qb, qb + 1, qb + 2, qb + 3)
        } else {
            let off = smem_q_off + kd * 32;
            let _ = writeln!(s, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r48, %r49, %r50, %r51}}, [%rd21+{off}];");
            (48, 49, 50, 51)
        };
        for nt in 0..n_tiles_s {
            let k_off = smem_k_off + nt * 8 * stride_b + kd * 32;
            let sb = s_base + nt * 4;
            let _ = writeln!(
                s,
                "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%r52, %r53}}, [{k_ldm_reg}+{k_off}];\n\
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n\
        {{%f{sb}, %f{}, %f{}, %f{}}},\n\
        {{%r{a0}, %r{a1}, %r{a2}, %r{a3}}},\n\
        {{%r52, %r53}},\n\
        {{%f{sb}, %f{}, %f{}, %f{}}};",
                sb + 1,
                sb + 2,
                sb + 3,
                sb + 1,
                sb + 2,
                sb + 3
            );
        }
    }

    // Scale S by scale_log2e.
    for i in 0..s_count {
        let sf = s_base + i;
        let _ = writeln!(s, "    mul.f32 %f{sf}, %f{sf}, %f{f_scale};");
    }

    // Check if this tile is strictly interior (no causal or window mask needed).
    // Interior iff (k0 + Bc - 1 <= q_min_pos) && (window == 0 || k0 + window > q_max_pos).
    let _ = writeln!(
        s,
        "    add.u32 %r35, %r33, {};\n\
    setp.le.u32 %p2, %r35, %r19;\n\
    setp.eq.u32 %p3, %r5, 0;\n\
    add.u32 %r36, %r33, %r5;\n\
    setp.gt.u32 %p4, %r36, %r20;\n\
    or.pred %p3, %p3, %p4;\n\
    and.pred %p2, %p2, %p3;\n\
    @%p2 bra MASK_DONE;",
        bc - 1
    );

    // Mask diagonal / boundary tile: c0 = k0 + nt*8 + tid_g*2, c1 = c0 + 1.
    s.push_str("    shl.b32 %r37, %r13, 1;\n    add.u32 %r37, %r33, %r37;\n");
    for nt in 0..n_tiles_s {
        let sb = s_base + nt * 4;
        let nt_off = nt * 8;
        let _ = writeln!(
            s,
            "    add.u32 %r38, %r37, {nt_off};\n\
    add.u32 %r39, %r38, 1;\n\
    setp.gt.u32 %p4, %r38, %r27;\n\
    setp.gt.u32 %p5, %r39, %r27;\n\
    setp.gt.u32 %p6, %r38, %r31;\n\
    setp.gt.u32 %p7, %r39, %r31;\n\
    setp.eq.u32 %p8, %r5, 0;\n\
    @%p8 bra MW_{nt};\n\
    add.u32 %r40, %r38, %r5;\n\
    add.u32 %r41, %r39, %r5;\n\
    setp.le.u32 %p9, %r40, %r27;\n\
    or.pred %p4, %p4, %p9;\n\
    setp.le.u32 %p9, %r41, %r27;\n\
    or.pred %p5, %p5, %p9;\n\
    setp.le.u32 %p9, %r40, %r31;\n\
    or.pred %p6, %p6, %p9;\n\
    setp.le.u32 %p9, %r41, %r31;\n\
    or.pred %p7, %p7, %p9;\n\
MW_{nt}:\n\
    @%p4 mov.f32 %f{sb}, 0fFF7FFFFF;\n\
    @%p5 mov.f32 %f{}, 0fFF7FFFFF;\n\
    @%p6 mov.f32 %f{}, 0fFF7FFFFF;\n\
    @%p7 mov.f32 %f{}, 0fFF7FFFFF;",
            sb + 1,
            sb + 2,
            sb + 3
        );
    }
    s.push_str("MASK_DONE:\n\n");

    // Online softmax (log2 space): tile row max for r0 and r1.
    let _ = writeln!(s, "    mov.f32 %f{f_tm0}, 0fFF7FFFFF;\n    mov.f32 %f{f_tm1}, 0fFF7FFFFF;");
    for nt in 0..n_tiles_s {
        let sb = s_base + nt * 4;
        let _ = writeln!(
            s,
            "    max.f32 %f{f_tm0}, %f{f_tm0}, %f{sb};\n\
    max.f32 %f{f_tm0}, %f{f_tm0}, %f{};\n\
    max.f32 %f{f_tm1}, %f{f_tm1}, %f{};\n\
    max.f32 %f{f_tm1}, %f{f_tm1}, %f{};",
            sb + 1,
            sb + 2,
            sb + 3
        );
    }
    // 2 butterfly shuffles across the 4 lanes owning each row (masks 1, 2).
    for mask in [1u32, 2] {
        let _ = writeln!(
            s,
            "    mov.b32 %r42, %f{f_tm0};\n\
    shfl.sync.bfly.b32 %r43, %r42, {mask}, 31, -1;\n\
    mov.b32 %f{f_t0}, %r43;\n\
    max.f32 %f{f_tm0}, %f{f_tm0}, %f{f_t0};\n\
    mov.b32 %r42, %f{f_tm1};\n\
    shfl.sync.bfly.b32 %r43, %r42, {mask}, 31, -1;\n\
    mov.b32 %f{f_t1}, %r43;\n\
    max.f32 %f{f_tm1}, %f{f_tm1}, %f{f_t1};"
        );
    }
    let _ = writeln!(
        s,
        "    max.f32 %f{f_tm0}, %f{f_m0}, %f{f_tm0};\n\
    max.f32 %f{f_tm1}, %f{f_m1}, %f{f_tm1};\n\
    sub.f32 %f{f_t0}, %f{f_m0}, %f{f_tm0};\n\
    sub.f32 %f{f_t1}, %f{f_m1}, %f{f_tm1};\n\
    ex2.approx.f32 %f{f_a0}, %f{f_t0};\n\
    ex2.approx.f32 %f{f_a1}, %f{f_t1};\n\
    mul.f32 %f{f_l0}, %f{f_l0}, %f{f_a0};\n\
    mul.f32 %f{f_l1}, %f{f_l1}, %f{f_a1};\n\
    mov.f32 %f{f_m0}, %f{f_tm0};\n\
    mov.f32 %f{f_m1}, %f{f_tm1};"
    );

    // Rescale running O accumulator.
    for nt in 0..n_tiles_o {
        let ob = o_base + nt * 4;
        let _ = writeln!(
            s,
            "    mul.f32 %f{ob}, %f{ob}, %f{f_a0};\n\
    mul.f32 %f{}, %f{}, %f{f_a0};\n\
    mul.f32 %f{}, %f{}, %f{f_a1};\n\
    mul.f32 %f{}, %f{}, %f{f_a1};",
            ob + 1,
            ob + 1,
            ob + 2,
            ob + 2,
            ob + 3,
            ob + 3
        );
    }

    // P = ex2(S - m_new) (zero if masked S <= -1e30f -> 0fCE000000? Use 0fF149F2CA = -1e30f).
    let _ = writeln!(s, "    mov.f32 %f{f_ps0}, 0f00000000;\n    mov.f32 %f{f_ps1}, 0f00000000;");
    for nt in 0..n_tiles_s {
        let sb = s_base + nt * 4;
        for (off, fm, fps) in [(0, f_m0, f_ps0), (1, f_m0, f_ps0), (2, f_m1, f_ps1), (3, f_m1, f_ps1)] {
            let sf = sb + off;
            let _ = writeln!(
                s,
                "    setp.gt.f32 %p4, %f{sf}, 0fF149F2CA;\n\
    sub.f32 %f{f_t0}, %f{sf}, %f{fm};\n\
    ex2.approx.f32 %f{sf}, %f{f_t0};\n\
    selp.f32 %f{sf}, %f{sf}, 0f00000000, %p4;\n\
    add.f32 %f{fps}, %f{fps}, %f{sf};"
            );
        }
    }
    for mask in [1u32, 2] {
        let _ = writeln!(
            s,
            "    mov.b32 %r42, %f{f_ps0};\n\
    shfl.sync.bfly.b32 %r43, %r42, {mask}, 31, -1;\n\
    mov.b32 %f{f_t0}, %r43;\n\
    add.f32 %f{f_ps0}, %f{f_ps0}, %f{f_t0};\n\
    mov.b32 %r42, %f{f_ps1};\n\
    shfl.sync.bfly.b32 %r43, %r42, {mask}, 31, -1;\n\
    mov.b32 %f{f_t1}, %r43;\n\
    add.f32 %f{f_ps1}, %f{f_ps1}, %f{f_t1};"
        );
    }
    let _ = writeln!(s, "    add.f32 %f{f_l0}, %f{f_l0}, %f{f_ps0};\n    add.f32 %f{f_l1}, %f{f_l1}, %f{f_ps1};\n");

    // O += P @ V with ZERO S/P smem round-trip:
    // Pack adjacent S tiles (2*kt, 2*kt+1) straight into {a0, a1, a2, a3} f16x2 regs!
    for kt in 0..k_tiles_p {
        let s0 = s_base + (2 * kt) * 4;
        let s1 = s_base + (2 * kt + 1) * 4;
        let _ = writeln!(
            s,
            "    cvt.rn.f16x2.f32 %r48, %f{}, %f{s0};\n\
    cvt.rn.f16x2.f32 %r49, %f{}, %f{};\n\
    cvt.rn.f16x2.f32 %r50, %f{}, %f{s1};\n\
    cvt.rn.f16x2.f32 %r51, %f{}, %f{};",
            s0 + 1,
            s0 + 3,
            s0 + 2,
            s1 + 1,
            s1 + 3,
            s1 + 2
        );
        for dt in 0..n_tiles_o {
            let v_off = smem_v_off + kt * 16 * stride_b + dt * 16;
            let ob = o_base + dt * 4;
            let _ = writeln!(
                s,
                "    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{%r52, %r53}}, [{v_ldm_reg}+{v_off}];\n\
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n\
        {{%f{ob}, %f{}, %f{}, %f{}}},\n\
        {{%r48, %r49, %r50, %r51}},\n\
        {{%r52, %r53}},\n\
        {{%f{ob}, %f{}, %f{}, %f{}}};",
                ob + 1,
                ob + 2,
                ob + 3,
                ob + 1,
                ob + 2,
                ob + 3
            );
        }
    }

    let _ = writeln!(
        s,
        "\n    bar.sync 0;\n{}\
    add.u32 %r33, %r33, {bc};\n\
    bra K_LOOP;\n\
\n\
K_DONE:\n\
    // Normalize and store O for rows r0 (q_tok0, h0) and r1 (q_tok1, h1).\n\
    setp.gt.f32 %p4, %f{f_l0}, 0f00000000;\n",
        if use_pipe { "    mov.u32 %r54, %r55;\n" } else { "" }
    );
    let _ = writeln!(
        s,
        "    selp.f32 %f{f_a0}, %f{f_l0}, 0f3F800000, %p4;\n\
    rcp.rn.f32 %f{f_a0}, %f{f_a0};\n\
    @!%p4 mov.f32 %f{f_a0}, 0f00000000;\n\
    setp.gt.f32 %p5, %f{f_l1}, 0f00000000;\n\
    selp.f32 %f{f_a1}, %f{f_l1}, 0f3F800000, %p5;\n\
    rcp.rn.f32 %f{f_a1}, %f{f_a1};\n\
    @!%p5 mov.f32 %f{f_a1}, 0f00000000;\n\
\n\
    setp.lt.u32 %p6, %r25, %r15;\n\
    setp.lt.u32 %p10, %r26, %r6;\n\
    and.pred %p6, %p6, %p10;\n\
    @!%p6 bra ST_R1;\n\
    mad.lo.u32 %r40, %r26, %r1, %r28;\n\
    shl.b32 %r40, %r40, {d_shift};\n\
    shl.b32 %r41, %r13, 1;\n\
    add.u32 %r40, %r40, %r41;\n\
    cvt.u64.u32 %rd7, %r40;\n\
    shl.b64 %rd7, %rd7, 2;\n\
    add.u64 %rd7, %rd4, %rd7;"
    );
    for dt in 0..n_tiles_o {
        let ob = o_base + dt * 4;
        let off = dt * 8 * 4;
        let _ = writeln!(
            s,
            "    mul.f32 %f{f_t0}, %f{ob}, %f{f_a0};\n\
    mul.f32 %f{f_t1}, %f{}, %f{f_a0};\n\
    st.global.v2.f32 [%rd7+{off}], {{%f{f_t0}, %f{f_t1}}};",
            ob + 1
        );
    }
    let _ = writeln!(
        s,
        "ST_R1:\n\
    setp.lt.u32 %p7, %r29, %r15;\n\
    setp.lt.u32 %p10, %r30, %r6;\n\
    and.pred %p7, %p7, %p10;\n\
    @!%p7 bra DONE;\n\
    mad.lo.u32 %r40, %r30, %r1, %r32;\n\
    shl.b32 %r40, %r40, {d_shift};\n\
    shl.b32 %r41, %r13, 1;\n\
    add.u32 %r40, %r40, %r41;\n\
    cvt.u64.u32 %rd8, %r40;\n\
    shl.b64 %rd8, %rd8, 2;\n\
    add.u64 %rd8, %rd4, %rd8;"
    );
    for dt in 0..n_tiles_o {
        let ob = o_base + dt * 4;
        let off = dt * 8 * 4;
        let _ = writeln!(
            s,
            "    mul.f32 %f{f_t0}, %f{}, %f{f_a1};\n\
    mul.f32 %f{f_t1}, %f{}, %f{f_a1};\n\
    st.global.v2.f32 [%rd8+{off}], {{%f{f_t0}, %f{f_t1}}};",
            ob + 2,
            ob + 3
        );
    }

    let _ = bc_shift;
    s.push_str("DONE:\n    ret;\n}\n");
    s
}

#[cfg(test)]
mod tests {
    use super::super::super::buf::DevPool;
    use super::super::{kv_layer_bytes_for, AttentionOps};
    use super::*;
    use std::sync::Arc;

    #[test]
    fn fa2_ptx_and_gates_are_well_formed() {
        assert!(!is_available(52));
        assert!(!is_available(75));
        assert!(is_available(80) || std::env::var_os("DRAGGY_CUDA_NO_FA2").is_some());

        let base = AttnParams {
            n_head: 32,
            n_head_kv: 8,
            head_dim: 64,
            pos0: 0,
            n: 64,
            n_ctx: 128,
            attn_scale: 0.125,
            attn_softcap: 0.0,
            window: 0,
            gated: false,
        };
        assert!(supports(&base));
        assert!(supports(&AttnParams { head_dim: 128, ..base }));
        assert!(supports(&AttnParams { head_dim: 256, ..base }));
        assert!(supports(&AttnParams { n_head: 8, n_head_kv: 8, ..base })); // G=1
        assert!(supports(&AttnParams { n_head: 16, n_head_kv: 2, ..base })); // G=8
        assert!(supports(&AttnParams { n_head: 9, n_head_kv: 3, ..base })); // G=3 (SmolLM2)
        assert!(supports(&AttnParams { n_head: 15, n_head_kv: 3, ..base })); // G=5
        assert!(supports(&AttnParams { n_head: 12, n_head_kv: 2, ..base })); // G=6
        assert!(supports(&AttnParams { n_head: 14, n_head_kv: 2, ..base })); // G=7
        assert!(!supports(&AttnParams { n: 15, ..base }));
        assert!(!supports(&AttnParams { gated: true, ..base }));
        assert!(!supports(&AttnParams { attn_softcap: 30.0, ..base }));
        assert!(!supports(&AttnParams { head_dim: 96, ..base }));

        for (f16, hd) in [(false, 64), (true, 64), (false, 128), (true, 128), (false, 256), (true, 256)] {
            let src = ptx_fa2(f16, hd);
            let entry = format!("fa2_mma_{}_d{}", if f16 { "f16" } else { "f32" }, hd);
            assert!(src.contains(".version 7.0"), "{entry}");
            assert!(src.contains(".target sm_80"), "{entry}");
            assert!(src.contains(".extern .shared .align 16 .b8 smem[];"), "{entry}");
            assert!(src.contains("cvta.shared.u64"), "{entry}");
            assert!(src.contains("cvta.to.shared.u64"), "{entry}");
            assert!(src.contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16"), "{entry}");
            assert!(src.contains("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16"), "{entry}");
            assert!(src.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"), "{entry}");
            assert!(src.contains("bar.sync 0;"), "{entry}");
            assert!(!src.contains("{{") && !src.contains("}}"), "{entry}: doubled braces");
            assert!(!src.contains("tanh.approx") && !src.contains("bf16"), "{entry}");
            let opens = src.bytes().filter(|&b| b == b'{').count();
            let closes = src.bytes().filter(|&b| b == b'}').count();
            assert_eq!(opens, closes, "{entry}: unbalanced braces");
            for line in src.lines() {
                let t = line.trim();
                if let Some(rest) = t.strip_prefix("mad.").or_else(|| t.strip_prefix("add.")).or_else(|| t.strip_prefix("mul.")) {
                    assert!(
                        !rest.contains("%tid.") && !rest.contains("%ctaid.") && !rest.contains("%ntid."),
                        "{entry}: special reg in {t}"
                    );
                }
                if let Some(target) = t.strip_prefix("bra ").or_else(|| t.split_once("bra ").map(|(_, r)| r)) {
                    let lbl = target.trim_end_matches(';');
                    assert!(src.contains(&format!("{lbl}:")), "{entry}: missing label {lbl}");
                }
            }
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

    #[test]
    fn cuda_gpu_fa2_matches_scalar_reference() {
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
                let Some(fa2) = Fa2Kernels::try_new(&api).unwrap() else {
                    eprintln!("fa2 unavailable on this device/env, skipping");
                    return;
                };
                let ops = AttentionOps::new(api.clone()).unwrap();
                let mut pool = DevPool::new(api.clone(), ctx, 256 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                let mut seed = 1337u64;
                let mut rnd = || {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
                };
                for &(f16, d, g, n_head_kv, pos0, n, n_ctx, window) in &[
                    (false, 64usize, 4usize, 2usize, 0usize, 16usize, 64usize, 0u32),
                    (true, 64, 4, 2, 0, 33, 64, 0),
                    (false, 64, 1, 4, 17, 64, 128, 0),
                    (true, 64, 8, 2, 33, 129, 256, 64),
                    (false, 64, 4, 8, 0, 512, 512, 0),
                    (true, 64, 4, 8, 0, 512, 512, 0),
                    (false, 128, 4, 2, 0, 33, 64, 0),
                    (true, 128, 4, 2, 19, 64, 128, 32),
                    (false, 128, 8, 1, 0, 129, 192, 0),
                    (false, 256, 4, 1, 0, 33, 64, 0),
                    (true, 256, 4, 1, 0, 64, 128, 0),
                    (false, 256, 4, 1, 17, 129, 192, 64),
                    (true, 256, 4, 1, 0, 512, 512, 0),
                    (false, 64, 3, 3, 0, 64, 128, 0),
                    (true, 64, 3, 3, 17, 129, 256, 0),
                    (false, 64, 5, 2, 0, 65, 128, 0),
                    (true, 128, 6, 2, 0, 33, 64, 0),
                    (false, 128, 7, 1, 9, 45, 64, 0),
                ] {
                    let n_head = n_head_kv * g;
                    let qd = n_head * d;
                    let kvd = n_head_kv * d;
                    let kv_len = pos0 + n;
                    let q_h: Vec<f32> = (0..n * qd).map(|_| rnd() * 0.5).collect();
                    let k_h: Vec<f32> = (0..kv_len * kvd).map(|_| rnd() * 0.5).collect();
                    let v_h: Vec<f32> = (0..kv_len * kvd).map(|_| rnd() * 0.5).collect();
                    let dq = pool.alloc(q_h.len() * 4).unwrap();
                    let dk = pool.alloc(k_h.len() * 4).unwrap();
                    let dv = pool.alloc(v_h.len() * 4).unwrap();
                    let d_out = pool.alloc(q_h.len() * 4).unwrap();
                    let d_ref = pool.alloc(q_h.len() * 4).unwrap();
                    let kc = pool.alloc(kv_layer_bytes_for(n_ctx, n_head_kv, d, f16).unwrap()).unwrap();
                    let vc = pool.alloc(kv_layer_bytes_for(n_ctx, n_head_kv, d, f16).unwrap()).unwrap();
                    stream.htod_async(dq, as_bytes(&q_h)).unwrap();
                    stream.htod_async(dk, as_bytes(&k_h)).unwrap();
                    stream.htod_async(dv, as_bytes(&v_h)).unwrap();
                    ops.launch_kv_write_with(&stream, dk, dv, kc, vc, kvd as u32, 0, kv_len as u32, n_ctx as u32, f16).unwrap();
                    let params = AttnParams {
                        n_head: n_head as u32,
                        n_head_kv: n_head_kv as u32,
                        head_dim: d as u32,
                        pos0: pos0 as u32,
                        n: n as u32,
                        n_ctx: n_ctx as u32,
                        attn_scale: (d as f32).powf(-0.5),
                        attn_softcap: 0.0,
                        window,
                        gated: false,
                    };
                    fa2.launch(&api, &stream, dq, kc, vc, d_out, params, f16).unwrap();
                    ops.launch_gqa_scalar_ref(&stream, dq, kc, vc, d_ref, params, f16).unwrap();
                    let mut got = vec![0f32; n * qd];
                    let mut want = vec![0f32; n * qd];
                    stream.dtoh_async(as_bytes_mut(&mut got), d_out).unwrap();
                    stream.dtoh_async(as_bytes_mut(&mut want), d_ref).unwrap();
                    stream.sync().unwrap();
                    let mut max_err = 0f32;
                    for (&gv, &wv) in got.iter().zip(&want) {
                        max_err = max_err.max((gv - wv).abs());
                    }
                    let tol = if f16 { 4e-3 } else { 3e-3 };
                    assert!(
                        max_err < tol,
                        "fa2 mismatch f16={f16} d={d} g={g} pos0={pos0} n={n} win={window}: max_err={max_err} (tol={tol})"
                    );
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }

    #[test]
    fn cuda_gpu_fa2_micro_bench() {
        let _gpu = crate::gpu_test_lock();
        let Ok(api) = GraphApi::load() else {
            return;
        };
        let api = Arc::new(api);
        // SAFETY: driver calls on ordinal 0 with valid buffers.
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
                let Some(fa2) = Fa2Kernels::try_new(&api).unwrap() else {
                    return;
                };
                let ops = AttentionOps::new(api.clone()).unwrap();
                let mut pool = DevPool::new(api.clone(), ctx, 256 << 20).unwrap();
                let stream = Stream::new(api.clone(), ctx).unwrap();
                for &(f16, n) in &[(false, 512usize), (true, 512), (false, 1024), (true, 1024)] {
                    let (n_head, n_head_kv, d) = (32usize, 8usize, 64usize);
                    let qd = n_head * d;
                    let dq = pool.alloc(n * qd * 4).unwrap();
                    let d_out = pool.alloc(n * qd * 4).unwrap();
                    let kc = pool.alloc(kv_layer_bytes_for(n, n_head_kv, d, f16).unwrap()).unwrap();
                    let vc = pool.alloc(kv_layer_bytes_for(n, n_head_kv, d, f16).unwrap()).unwrap();
                    let params = AttnParams {
                        n_head: n_head as u32,
                        n_head_kv: n_head_kv as u32,
                        head_dim: d as u32,
                        pos0: 0,
                        n: n as u32,
                        n_ctx: n as u32,
                        attn_scale: (d as f32).powf(-0.5),
                        attn_softcap: 0.0,
                        window: 0,
                        gated: false,
                    };
                    let iters = 40;
                    for _ in 0..3 {
                        ops.launch_gqa_prefill(&stream, dq, kc, vc, d_out, params, f16).unwrap();
                    }
                    stream.sync().unwrap();
                    let t0 = std::time::Instant::now();
                    for _ in 0..iters {
                        ops.launch_gqa_prefill(&stream, dq, kc, vc, d_out, params, f16).unwrap();
                    }
                    stream.sync().unwrap();
                    let base_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

                    for _ in 0..3 {
                        fa2.launch(&api, &stream, dq, kc, vc, d_out, params, f16).unwrap();
                    }
                    stream.sync().unwrap();
                    let t1 = std::time::Instant::now();
                    for _ in 0..iters {
                        fa2.launch(&api, &stream, dq, kc, vc, d_out, params, f16).unwrap();
                    }
                    stream.sync().unwrap();
                    let fa2_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                    eprintln!(
                        "bench gqa f16={f16} n={n} (16x): prefill {:.3} ms -> fa2 {:.3} ms ({:.2}x)",
                        base_ms * 16.0,
                        fa2_ms * 16.0,
                        base_ms / fa2_ms
                    );
                    pool.reset();
                }
            }
            let _ = (api.ctx_destroy)(ctx);
        }
    }
}
