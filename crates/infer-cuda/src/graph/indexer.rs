//! Pure-PTX `sm_52`-safe sparse-attention block indexer scoring kernel and CPU top-`keep`
//! selector matching `infer-core/src/block_index.rs` (`ReLU(dot(k_blk, q_h)) * scale` summed
//! across heads, with Wegener bottom-up heap tie-breaking).

use super::buf::{DevPtr, GraphApi, Stream};
use std::ffi::{c_void, CString};
use std::sync::Arc;

/// Returns PTX 7.0 (`sm_52`) source for `indexer_scores`:
/// Grid `(n_blocks, 1, 1)`, block `(32, 1, 1)`.
/// Computes `scores[b] = sum_{h=0..heads} max(dot(k_blk[b], q[h]), 0.0) * scale`.
pub fn ptx_indexer_scores() -> String {
    r#".version 7.0
.target sm_52
.address_size 64

.visible .entry indexer_scores(
    .param .u64 pq,
    .param .u64 pk_blk,
    .param .u64 pscores,
    .param .u32 pheads,
    .param .u32 pdim,
    .param .u32 pn_blocks,
    .param .f32 pscale
)
{
    .reg .pred %p<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<8>;
    .reg .b32 %b<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [pn_blocks];
    setp.ge.u32 %p0, %r0, %r2;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [pq];
    ld.param.u64 %rd1, [pk_blk];
    ld.param.u64 %rd2, [pscores];
    ld.param.u32 %r3, [pheads];
    ld.param.u32 %r4, [pdim];
    ld.param.f32 %f6, [pscale];

    // k_row = pk_blk + b * dim * 4
    mul.lo.u32 %r5, %r0, %r4;
    cvt.u64.u32 %rd3, %r5;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd1, %rd3;

    mov.f32 %f5, 0.0;
    mov.u32 %r6, 0;
HEAD_LOOP:
    setp.ge.u32 %p1, %r6, %r3;
    @%p1 bra HEAD_DONE;

    // q_row = pq + h * dim * 4
    mul.lo.u32 %r7, %r6, %r4;
    cvt.u64.u32 %rd4, %r7;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;

    mov.f32 %f0, 0.0;
    mov.u32 %r8, %r1;
DIM_LOOP:
    setp.ge.u32 %p2, %r8, %r4;
    @%p2 bra DIM_DONE;

    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd4, %rd5;
    add.u64 %rd7, %rd3, %rd5;
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r8, %r8, 32;
    bra DIM_LOOP;
DIM_DONE:
    // Warp sum reduction with mov.b32 around shfl.sync.bfly.b32
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 16, 31, 0xffffffff;
    mov.b32 %f3, %b1;
    add.f32 %f0, %f0, %f3;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 8, 31, 0xffffffff;
    mov.b32 %f3, %b1;
    add.f32 %f0, %f0, %f3;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 4, 31, 0xffffffff;
    mov.b32 %f3, %b1;
    add.f32 %f0, %f0, %f3;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 2, 31, 0xffffffff;
    mov.b32 %f3, %b1;
    add.f32 %f0, %f0, %f3;
    mov.b32 %b0, %f0;
    shfl.sync.bfly.b32 %b1, %b0, 1, 31, 0xffffffff;
    mov.b32 %f3, %b1;
    add.f32 %f0, %f0, %f3;

    // ReLU(dot) * scale
    max.f32 %f0, %f0, 0.0;
    fma.rn.f32 %f5, %f0, %f6, %f5;
    add.u32 %r6, %r6, 1;
    bra HEAD_LOOP;
HEAD_DONE:
    setp.eq.u32 %p3, %r1, 0;
    @!%p3 bra DONE;
    cvt.u64.u32 %rd8, %r0;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f5;
DONE:
    ret;
}
"#
    .to_string()
}

/// Returns PTX 7.0 (`sm_52`) source for `indexer_pool_blocks`:
/// Grid `(n_pool, 1, 1)`, block `(dim.min(256), 1, 1)`.
/// Mean-pools `block` consecutive rows from `k_tokens[(b0 + bi) * block ..]` into `k_blocks[b0 + bi]`.
pub fn ptx_indexer_pool_blocks() -> String {
    r#".version 7.0
.target sm_52
.address_size 64

.visible .entry indexer_pool_blocks(
    .param .u64 pk_tokens,
    .param .u64 pk_blocks,
    .param .u32 pdim,
    .param .u32 pblock,
    .param .u32 pb0,
    .param .u32 pn_pool,
    .param .f32 pinv_block
)
{
    .reg .pred %p<3>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<4>;

    mov.u32 %r0, %ctaid.x;
    ld.param.u32 %r1, [pn_pool];
    setp.ge.u32 %p0, %r0, %r1;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [pk_tokens];
    ld.param.u64 %rd1, [pk_blocks];
    ld.param.u32 %r2, [pdim];
    ld.param.u32 %r3, [pblock];
    ld.param.u32 %r4, [pb0];
    ld.param.f32 %f3, [pinv_block];
    mov.u32 %r5, %tid.x;
    mov.u32 %r6, %ntid.x;

    add.u32 %r7, %r4, %r0; // b = b0 + ctaid.x
DIM_LOOP:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra DONE;

    mov.f32 %f0, 0.0;
    mov.u32 %r8, 0;
TOK_LOOP:
    setp.ge.u32 %p2, %r8, %r3;
    @%p2 bra TOK_DONE;

    // tok_idx = (b * block + t) * dim + d
    mad.lo.u32 %r9, %r7, %r3, %r8;
    mad.lo.u32 %r9, %r9, %r2, %r5;
    cvt.u64.u32 %rd2, %r9;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd2, %rd0, %rd2;
    ld.global.f32 %f1, [%rd2];
    add.f32 %f0, %f0, %f1;
    add.u32 %r8, %r8, 1;
    bra TOK_LOOP;
TOK_DONE:
    mul.f32 %f0, %f0, %f3;
    mad.lo.u32 %r10, %r7, %r2, %r5;
    cvt.u64.u32 %rd3, %r10;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd1, %rd3;
    st.global.f32 [%rd3], %f0;
    add.u32 %r5, %r5, %r6;
    bra DIM_LOOP;
DONE:
    ret;
}
"#
    .to_string()
}

/// Returns PTX 7.0 (`sm_52`) source for `gated_q_norm_rope`:
/// Grid `(n * n_head, 1, 1)`, block `(128, 1, 1)`, 16 bytes dynamic smem.
/// Normalizes and RoPEs ONLY the query half `[0..head_dim]` of each `[q; gate]` head
/// (stride `2 * head_dim`), replacing `n * n_head` separate micro-launches with 1 launch.
pub fn ptx_gated_q_norm_rope() -> String {
    r#".version 7.0
.target sm_52
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry gated_q_norm_rope(
    .param .u64 pq,
    .param .u64 pq_norm,
    .param .u64 pinv_freq,
    .param .u32 pn_head,
    .param .u32 phead_dim,
    .param .u32 pn_rot,
    .param .u32 ppos0,
    .param .f32 pmscale,
    .param .f32 peps,
    .param .u32 phalves
)
{
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<14>;
    .reg .b32 %b<2>;

    mov.u32 %r0, %ctaid.x;    // th = t * n_head + h
    mov.u32 %r1, %tid.x;      // 0..127
    ld.param.u64 %rd0, [pq];
    ld.param.u64 %rd1, [pq_norm];
    ld.param.u64 %rd2, [pinv_freq];
    ld.param.u32 %r2, [pn_head];
    ld.param.u32 %r3, [phead_dim];
    ld.param.u32 %r4, [pn_rot];
    ld.param.u32 %r5, [ppos0];
    ld.param.f32 %f10, [pmscale];
    ld.param.f32 %f11, [peps];
    ld.param.u32 %r6, [phalves];

    // t = th / n_head; q_head_ptr = pq + th * (2 * head_dim) * 4
    div.u32 %r7, %r0, %r2;
    add.u32 %r8, %r7, %r5;    // pos = pos0 + t
    shl.b32 %r9, %r3, 1;      // 2 * head_dim
    mul.lo.u32 %r10, %r0, %r9;
    cvt.u64.u32 %rd3, %r10;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3; // q_ptr

    // Skip RMSNorm when q_norm == 0
    setp.eq.u64 %p0, %rd1, 0;
    @%p0 bra DO_ROPE;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r11, %r1;
SQ_LOOP:
    setp.ge.u32 %p1, %r11, %r3;
    @%p1 bra SQ_DONE;
    cvt.u64.u32 %rd5, %r11;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.f32 %f1, [%rd6];
    fma.rn.f32 %f0, %f1, %f1, %f0;
    add.u32 %r11, %r11, 128;
    bra SQ_LOOP;
SQ_DONE:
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

    shr.u32 %r12, %r1, 5;
    and.b32 %r13, %r1, 31;
    cvta.shared.u64 %rd7, smem;
    setp.eq.u32 %p1, %r13, 0;
    @!%p1 bra WAIT_N;
    cvt.u64.u32 %rd8, %r12;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd7, %rd8;
    st.f32 [%rd8], %f0;
WAIT_N:
    bar.sync 0;
    ld.f32 %f0, [%rd7];
    ld.f32 %f2, [%rd7+4];
    add.f32 %f0, %f0, %f2;
    ld.f32 %f2, [%rd7+8];
    add.f32 %f0, %f0, %f2;
    ld.f32 %f2, [%rd7+12];
    add.f32 %f0, %f0, %f2;

    cvt.rn.f32.u32 %f3, %r3;
    div.rn.f32 %f0, %f0, %f3;
    add.f32 %f0, %f0, %f11;
    sqrt.rn.f32 %f0, %f0;
    div.rn.f32 %f4, 0f3F800000, %f0;

    mov.u32 %r11, %r1;
SC_LOOP:
    setp.ge.u32 %p2, %r11, %r3;
    @%p2 bra SC_DONE;
    cvt.u64.u32 %rd5, %r11;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd4, %rd5;
    add.u64 %rd8, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f5, [%rd8];
    mul.f32 %f1, %f1, %f4;
    mul.f32 %f1, %f1, %f5;
    st.global.f32 [%rd6], %f1;
    add.u32 %r11, %r11, 128;
    bra SC_LOOP;
SC_DONE:
    bar.sync 0;

DO_ROPE:
    shr.u32 %r14, %r4, 1;    // half_rot = n_rot / 2
    cvt.rn.f32.u32 %f12, %r8; // (f32)pos
    setp.ne.u32 %p3, %r6, 0;
    mov.u32 %r11, %r1;
ROPE_LOOP:
    setp.ge.u32 %p4, %r11, %r14;
    @%p4 bra DONE;

    cvt.u64.u32 %rd5, %r11;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.f32 %f5, [%rd6]; // inv_freq[i]
    mul.f32 %f6, %f12, %f5;    // theta = pos * inv_freq[i]
    cos.approx.f32 %f7, %f6;
    sin.approx.f32 %f8, %f6;
    mul.f32 %f7, %f7, %f10;    // c = cos * mscale
    mul.f32 %f8, %f8, %f10;    // s = sin * mscale

    shl.b32 %r15, %r11, 1;     // 2 * i
    add.u32 %r12, %r11, %r14;  // i + half_rot
    add.u32 %r13, %r15, 1;     // 2 * i + 1
    selp.u32 %r15, %r11, %r15, %p3;
    selp.u32 %r12, %r12, %r13, %p3;

    cvt.u64.u32 %rd9, %r15;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd4, %rd9;
    cvt.u64.u32 %rd10, %r12;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd4, %rd10;

    ld.global.f32 %f1, [%rd9];
    ld.global.f32 %f2, [%rd10];
    mul.f32 %f3, %f1, %f7;
    mul.f32 %f4, %f2, %f8;
    sub.f32 %f3, %f3, %f4;
    mul.f32 %f4, %f1, %f8;
    mul.f32 %f9, %f2, %f7;
    add.f32 %f4, %f4, %f9;
    st.global.f32 [%rd9], %f3;
    st.global.f32 [%rd10], %f4;

    add.u32 %r11, %r11, 128;
    bra ROPE_LOOP;
DONE:
    ret;
}
"#
    .to_string()
}

/// Returns PTX 7.0 (`sm_52`) source for register-resident block-skipping sparse GQA (`head_dim == 256`).
/// Grid `(n * n_head, 1, 1)`, block `(32, 1, 1)`, **0 bytes shared memory**:
/// keeps all 8 `q` and 8 `acc` floats per lane in registers (zero `q` re-reads, zero `smem` traffic)
/// and loops over blocks outwardly so masked blocks are skipped in one byte load + branch.
pub fn ptx_gqa_sparse_d256(f16: bool) -> String {
    let entry = if f16 { "gqa_sparse_d256_f16" } else { "gqa_sparse_d256_f32" };
    let kv_shift = if f16 { 1 } else { 2 };
    let kv_stride_off = if f16 { 64 } else { 128 };
    let h_decl = if f16 { "\n    .reg .b16 %h<8>;" } else { "" };
    let load_k: String = (0..8)
        .map(|i| {
            let off = i * kv_stride_off;
            if f16 {
                format!("    ld.global.u16 %h{i}, [%rd10+{off}];\n    cvt.f32.f16 %fk{i}, %h{i};")
            } else {
                format!("    ld.global.f32 %fk{i}, [%rd10+{off}];")
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let load_v: String = (0..8)
        .map(|i| {
            let off = i * kv_stride_off;
            if f16 {
                format!("    ld.global.u16 %h{i}, [%rd11+{off}];\n    cvt.f32.f16 %fv{i}, %h{i};")
            } else {
                format!("    ld.global.f32 %fv{i}, [%rd11+{off}];")
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let load_q: String = (0..8)
        .map(|i| format!("    ld.global.f32 %fq{i}, [%rd5+{}];\n    mov.f32 %fa{i}, 0f00000000;", i * 128))
        .collect::<Vec<_>>()
        .join("\n");
    let dot_q: String = (0..8).map(|i| format!("    fma.rn.f32 %f5, %fq{i}, %fk{i}, %f5;")).collect::<Vec<_>>().join("\n");
    let acc_v: String = (0..8)
        .map(|i| format!("    mul.f32 %fa{i}, %fa{i}, %f14;\n    fma.rn.f32 %fa{i}, %fv{i}, %f15, %fa{i};"))
        .collect::<Vec<_>>()
        .join("\n");
    let store_o: String = (0..8)
        .map(|i| format!("    mul.f32 %fa{i}, %fa{i}, %f18;\n    st.global.f32 [%rd7+{}], %fa{i};", i * 128))
        .collect::<Vec<_>>()
        .join("\n");
    let store_og: String = (0..8)
        .map(|i| {
            let off = i * 128;
            format!(
                "    ld.global.f32 %f19, [%rd6+{off}];\n    mul.f32 %f19, %f19, 0fBFB8AA3B;\n    ex2.approx.f32 %f19, %f19;\n    add.f32 %f19, %f19, 0f3F800000;\n    div.rn.f32 %f19, 0f3F800000, %f19;\n    mul.f32 %fa{i}, %fa{i}, %f18;\n    mul.f32 %fa{i}, %fa{i}, %f19;\n    st.global.f32 [%rd7+{off}], %fa{i};"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry {entry}(
    .param .u64 pq,
    .param .u64 pk_cache,
    .param .u64 pv_cache,
    .param .u64 pout,
    .param .u32 pn_head,
    .param .u32 pn_head_kv,
    .param .u32 ppos0,
    .param .u32 pn_ctx,
    .param .f32 pattn_scale,
    .param .u32 pgated,
    .param .u64 pmask,
    .param .u32 pblock,
    .param .u32 pn_blocks
)
{{
    .reg .pred %p<6>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<20>;
    .reg .f32 %fq<8>;
    .reg .f32 %fk<8>;
    .reg .f32 %fv<8>;
    .reg .f32 %fa<8>;{h_decl}

    ld.param.u64 %rd1, [pq];
    ld.param.u64 %rd2, [pk_cache];
    ld.param.u64 %rd3, [pv_cache];
    ld.param.u64 %rd4, [pout];
    ld.param.u32 %r1, [pn_head];
    ld.param.u32 %r2, [pn_head_kv];
    ld.param.u32 %r4, [ppos0];
    ld.param.u32 %r5, [pn_ctx];
    ld.param.f32 %f1, [pattn_scale];
    ld.param.u32 %r7, [pgated];
    ld.param.u64 %rd12, [pmask];
    ld.param.u32 %r14, [pblock];
    ld.param.u32 %r15, [pn_blocks];

    mov.u32 %r8, %ctaid.x;
    mov.u32 %r9, %tid.x;
    div.u32 %r10, %r8, %r1;     // tok
    mul.lo.u32 %r11, %r10, %r1;
    sub.u32 %r11, %r8, %r11;    // head
    add.u32 %r12, %r10, %r4;    // abs_pos
    setp.ge.u32 %p0, %r12, %r5;
    @%p0 bra DONE;

    div.u32 %r13, %r1, %r2;     // gqa_ratio
    div.u32 %r16, %r11, %r13;   // kv_head
    mul.lo.u32 %r17, %r2, 256;  // kvd

    // Query & gate pointers (stride 2*256 when gated)
    setp.ne.u32 %p1, %r7, 0;
    mad.lo.u32 %r18, %r10, %r1, %r11;
    shl.b32 %r19, %r18, 1;
    selp.u32 %r19, %r19, %r18, %p1;
    mul.wide.u32 %rd5, %r19, 1024;
    add.u64 %rd5, %rd1, %rd5;
    add.u64 %rd6, %rd5, 1024;
    mul.wide.u32 %rd13, %r9, 4;
    add.u64 %rd5, %rd5, %rd13;
    add.u64 %rd6, %rd6, %rd13;

    // Output pointer
    mul.wide.u32 %rd7, %r18, 1024;
    add.u64 %rd7, %rd4, %rd7;
    add.u64 %rd7, %rd7, %rd13;

    // Preload q[0..7] and zero acc[0..7] in registers!
{load_q}

    // kv_head_lane_off = (kv_head * 256 + lane) << kv_shift
    mul.wide.u32 %rd8, %r16, 256;
    cvt.u64.u32 %rd9, %r9;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, {kv_shift};
    // row_bytes = kvd << kv_shift
    mul.wide.u32 %rd14, %r17, 1;
    shl.b64 %rd14, %rd14, {kv_shift};

    add.u32 %r18, %r12, 1;      // end_pos = abs_pos + 1
    mov.f32 %f3, 0fFF800000;    // m = -inf
    mov.f32 %f4, 0f00000000;    // l = 0
    mov.u32 %r19, 1;            // first = 1
    mov.u32 %r20, 0;            // b = 0
    setp.ne.u64 %p2, %rd12, 0;
    setp.ne.u32 %p3, %r14, 0;
    and.pred %p2, %p2, %p3;
    setp.ne.u32 %p3, %r15, 0;
    and.pred %p2, %p2, %p3;

BLK_LOOP:
    mul.lo.u32 %r21, %r20, %r14; // b_start
    setp.ge.u32 %p3, %r21, %r18;
    @%p3 bra POS_DONE;

    @!%p2 bra BLK_ATTEND;
    setp.ge.u32 %p3, %r20, %r15;
    @%p3 bra BLK_ATTEND;
    mad.lo.u32 %r22, %r10, %r15, %r20;
    cvt.u64.u32 %rd15, %r22;
    add.u64 %rd15, %rd12, %rd15;
    ld.global.u8 %r22, [%rd15];
    setp.eq.u32 %p3, %r22, 0;
    @%p3 bra BLK_NEXT;

BLK_ATTEND:
    add.u32 %r22, %r21, %r14;    // b_end = min(b_start + block, end_pos)
    min.u32 %r22, %r22, %r18;
    mov.u32 %r23, %r21;
TOK_LOOP:
    setp.ge.u32 %p3, %r23, %r22;
    @%p3 bra BLK_NEXT;

    mul.wide.u32 %rd9, %r23, 1;
    mad.lo.u64 %rd10, %rd9, %rd14, %rd2;
    add.u64 %rd10, %rd10, %rd8;
    mad.lo.u64 %rd11, %rd9, %rd14, %rd3;
    add.u64 %rd11, %rd11, %rd8;

{load_k}
    mov.f32 %f5, 0f00000000;
{dot_q}
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 16, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 8, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 4, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 2, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 1, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.idx.b32 %r6, %r3, 0, 31, -1;
    mov.b32 %f5, %r6;

    mul.f32 %f5, %f5, %f1;
    max.f32 %f13, %f3, %f5;
    setp.ne.u32 %p4, %r19, 0;
    sub.f32 %f14, %f3, %f13;
    mul.f32 %f14, %f14, 0f3FB8AA3B;
    ex2.approx.f32 %f14, %f14;
    selp.f32 %f14, 0f00000000, %f14, %p4;
    sub.f32 %f15, %f5, %f13;
    mul.f32 %f15, %f15, 0f3FB8AA3B;
    ex2.approx.f32 %f15, %f15;
    fma.rn.f32 %f4, %f4, %f14, %f15;
    mov.f32 %f3, %f13;
    mov.u32 %r19, 0;

{load_v}
{acc_v}
    add.u32 %r23, %r23, 1;
    bra TOK_LOOP;

BLK_NEXT:
    add.u32 %r20, %r20, 1;
    bra BLK_LOOP;

POS_DONE:
    setp.gt.f32 %p5, %f4, 0f00000000;
    div.rn.f32 %f18, 0f3F800000, %f4;
    selp.f32 %f18, %f18, 0f00000000, %p5;
    @%p1 bra STORE_GATED;
{store_o}
    ret;
STORE_GATED:
{store_og}
DONE:
    ret;
}}
"#
    )
}

/// Returns PTX 7.0 (`sm_52`) source for register-resident block-skipping sparse GQA (`head_dim == 256`, `Q8_0` KV).
/// Each 256-element head is 8 `Q8_0` blocks of 34 bytes (`u16` f16 scale + 32 `i8` quants = `272 B`/head).
/// Grid `(n * n_head, 1, 1)`, block `(32, 1, 1)`, 0 bytes shared memory.
pub fn ptx_gqa_sparse_d256_q8_0() -> String {
    let load_k: String = (0..8)
        .map(|i| {
            let off = i * 34;
            format!(
                "    ld.global.u16 %h0, [%rd10+{off}];\n    cvt.f32.f16 %fd, %h0;\n    add.u64 %rd15, %rd10, {};\n    add.u64 %rd15, %rd15, %rd_lane;\n    ld.global.s8 %s0, [%rd15];\n    cvt.rn.f32.s32 %fk{i}, %s0;\n    mul.f32 %fk{i}, %fk{i}, %fd;",
                off + 2
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let load_v: String = (0..8)
        .map(|i| {
            let off = i * 34;
            format!(
                "    ld.global.u16 %h0, [%rd11+{off}];\n    cvt.f32.f16 %fd, %h0;\n    add.u64 %rd15, %rd11, {};\n    add.u64 %rd15, %rd15, %rd_lane;\n    ld.global.s8 %s0, [%rd15];\n    cvt.rn.f32.s32 %fv{i}, %s0;\n    mul.f32 %fv{i}, %fv{i}, %fd;",
                off + 2
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let load_q: String = (0..8)
        .map(|i| format!("    ld.global.f32 %fq{i}, [%rd5+{}];\n    mov.f32 %fa{i}, 0f00000000;", i * 128))
        .collect::<Vec<_>>()
        .join("\n");
    let dot_q: String = (0..8).map(|i| format!("    fma.rn.f32 %f5, %fq{i}, %fk{i}, %f5;")).collect::<Vec<_>>().join("\n");
    let acc_v: String = (0..8)
        .map(|i| format!("    mul.f32 %fa{i}, %fa{i}, %f14;\n    fma.rn.f32 %fa{i}, %fv{i}, %f15, %fa{i};"))
        .collect::<Vec<_>>()
        .join("\n");
    let store_o: String = (0..8)
        .map(|i| format!("    mul.f32 %fa{i}, %fa{i}, %f18;\n    st.global.f32 [%rd7+{}], %fa{i};", i * 128))
        .collect::<Vec<_>>()
        .join("\n");
    let store_og: String = (0..8)
        .map(|i| {
            let off = i * 128;
            format!(
                "    ld.global.f32 %f19, [%rd6+{off}];\n    mul.f32 %f19, %f19, 0fBFB8AA3B;\n    ex2.approx.f32 %f19, %f19;\n    add.f32 %f19, %f19, 0f3F800000;\n    div.rn.f32 %f19, 0f3F800000, %f19;\n    mul.f32 %fa{i}, %fa{i}, %f18;\n    mul.f32 %fa{i}, %fa{i}, %f19;\n    st.global.f32 [%rd7+{off}], %fa{i};"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry gqa_sparse_d256_q8_0(
    .param .u64 pq,
    .param .u64 pk_cache,
    .param .u64 pv_cache,
    .param .u64 pout,
    .param .u32 pn_head,
    .param .u32 pn_head_kv,
    .param .u32 ppos0,
    .param .u32 pn_ctx,
    .param .f32 pattn_scale,
    .param .u32 pgated,
    .param .u64 pmask,
    .param .u32 pblock,
    .param .u32 pn_blocks
)
{{
    .reg .pred %p<6>;
    .reg .b16 %h0;
    .reg .s32 %s0;
    .reg .b32 %r<24>;
    .reg .b64 %rd<16>;
    .reg .u64 %rd_lane;
    .reg .f32 %f<20>;
    .reg .f32 %fd;
    .reg .f32 %fq<8>;
    .reg .f32 %fk<8>;
    .reg .f32 %fv<8>;
    .reg .f32 %fa<8>;

    ld.param.u64 %rd1, [pq];
    ld.param.u64 %rd2, [pk_cache];
    ld.param.u64 %rd3, [pv_cache];
    ld.param.u64 %rd4, [pout];
    ld.param.u32 %r1, [pn_head];
    ld.param.u32 %r2, [pn_head_kv];
    ld.param.u32 %r4, [ppos0];
    ld.param.u32 %r5, [pn_ctx];
    ld.param.f32 %f1, [pattn_scale];
    ld.param.u32 %r7, [pgated];
    ld.param.u64 %rd12, [pmask];
    ld.param.u32 %r14, [pblock];
    ld.param.u32 %r15, [pn_blocks];

    mov.u32 %r8, %ctaid.x;
    mov.u32 %r9, %tid.x;
    cvt.u64.u32 %rd_lane, %r9;
    div.u32 %r10, %r8, %r1;
    mul.lo.u32 %r11, %r10, %r1;
    sub.u32 %r11, %r8, %r11;
    add.u32 %r12, %r10, %r4;
    setp.ge.u32 %p0, %r12, %r5;
    @%p0 bra DONE;

    div.u32 %r13, %r1, %r2;
    div.u32 %r16, %r11, %r13;

    // Query & gate pointers (stride 2*256 when gated)
    setp.ne.u32 %p1, %r7, 0;
    mad.lo.u32 %r18, %r10, %r1, %r11;
    shl.b32 %r19, %r18, 1;
    selp.u32 %r19, %r19, %r18, %p1;
    mul.wide.u32 %rd5, %r19, 1024;
    add.u64 %rd5, %rd1, %rd5;
    add.u64 %rd6, %rd5, 1024;
    mul.wide.u32 %rd13, %r9, 4;
    add.u64 %rd5, %rd5, %rd13;
    add.u64 %rd6, %rd6, %rd13;

    // Output pointer
    mul.wide.u32 %rd7, %r18, 1024;
    add.u64 %rd7, %rd4, %rd7;
    add.u64 %rd7, %rd7, %rd13;

{load_q}

    // Q8_0 head stride = 8 * 34 = 272 bytes; row stride = n_head_kv * 272 bytes.
    mul.wide.u32 %rd8, %r16, 272;
    mul.wide.u32 %rd14, %r2, 272;

    add.u32 %r18, %r12, 1;
    mov.f32 %f3, 0fFF800000;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r19, 1;
    mov.u32 %r20, 0;
    setp.ne.u64 %p2, %rd12, 0;
    setp.ne.u32 %p3, %r14, 0;
    and.pred %p2, %p2, %p3;
    setp.ne.u32 %p3, %r15, 0;
    and.pred %p2, %p2, %p3;

BLK_LOOP:
    mul.lo.u32 %r21, %r20, %r14;
    setp.ge.u32 %p3, %r21, %r18;
    @%p3 bra POS_DONE;

    @!%p2 bra BLK_ATTEND;
    setp.ge.u32 %p3, %r20, %r15;
    @%p3 bra BLK_ATTEND;
    mad.lo.u32 %r22, %r10, %r15, %r20;
    cvt.u64.u32 %rd15, %r22;
    add.u64 %rd15, %rd12, %rd15;
    ld.global.u8 %r22, [%rd15];
    setp.eq.u32 %p3, %r22, 0;
    @%p3 bra BLK_NEXT;

BLK_ATTEND:
    add.u32 %r22, %r21, %r14;
    min.u32 %r22, %r22, %r18;
    mov.u32 %r23, %r21;
TOK_LOOP:
    setp.ge.u32 %p3, %r23, %r22;
    @%p3 bra BLK_NEXT;

    mul.wide.u32 %rd9, %r23, 1;
    mad.lo.u64 %rd10, %rd9, %rd14, %rd2;
    add.u64 %rd10, %rd10, %rd8;
    mad.lo.u64 %rd11, %rd9, %rd14, %rd3;
    add.u64 %rd11, %rd11, %rd8;

{load_k}
    mov.f32 %f5, 0f00000000;
{dot_q}
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 16, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 8, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 4, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 2, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 1, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.idx.b32 %r6, %r3, 0, 31, -1;
    mov.b32 %f5, %r6;

    mul.f32 %f5, %f5, %f1;
    max.f32 %f13, %f3, %f5;
    setp.ne.u32 %p4, %r19, 0;
    sub.f32 %f14, %f3, %f13;
    mul.f32 %f14, %f14, 0f3FB8AA3B;
    ex2.approx.f32 %f14, %f14;
    selp.f32 %f14, 0f00000000, %f14, %p4;
    sub.f32 %f15, %f5, %f13;
    mul.f32 %f15, %f15, 0f3FB8AA3B;
    ex2.approx.f32 %f15, %f15;
    fma.rn.f32 %f4, %f4, %f14, %f15;
    mov.f32 %f3, %f13;
    mov.u32 %r19, 0;

{load_v}
{acc_v}
    add.u32 %r23, %r23, 1;
    bra TOK_LOOP;

BLK_NEXT:
    add.u32 %r20, %r20, 1;
    bra BLK_LOOP;

POS_DONE:
    setp.gt.f32 %p5, %f4, 0f00000000;
    div.rn.f32 %f18, 0f3F800000, %f4;
    selp.f32 %f18, %f18, 0f00000000, %p5;
    @%p1 bra STORE_GATED;
{store_o}
    ret;
STORE_GATED:
{store_og}
DONE:
    ret;
}}
"#
    )
}

/// Returns PTX 7.0 (`sm_61`) source for `dp4a`-accelerated sparse GQA (`head_dim == 256`, `Q8_0` KV).
/// Each warp (32 lanes) maps 4 lanes per 32-element `Q8_0` block (`blk = lane >> 2`, `sub = lane & 3`):
/// - Pre-quantizes `Q` once per block in registers via 4-lane `shfl.sync.bfly.b32` (offsets `2`, `1`).
/// - Uses 2-byte-aligned `ld.global.u16` pairs (safe for 34-byte `Q8_0` block stride!) packed into `i32`
///   for `dp4a.s32.s32` dot products on `K`, and `bfe.s32` signed unpacking for `V`.
pub fn ptx_gqa_sparse_d256_q8_0_dp4a() -> String {
    let pack_q = |idx_start: usize, dst_reg: &str| -> String {
        let mut s = String::new();
        for j in 0..4 {
            let i = idx_start + j;
            s.push_str(&format!(
                "    mul.f32 %ft, %fq{i}, %finv_dq;\n    cvt.rni.s32.f32 %qt{j}, %ft;\n    max.s32 %qt{j}, %qt{j}, -127;\n    min.s32 %qt{j}, %qt{j}, 127;\n    and.b32 %qt{j}, %qt{j}, 255;\n"
            ));
        }
        s.push_str(&format!(
            "    shl.b32 %qt1, %qt1, 8;\n    shl.b32 %qt2, %qt2, 16;\n    shl.b32 %qt3, %qt3, 24;\n    or.b32 {dst_reg}, %qt0, %qt1;\n    or.b32 {dst_reg}, {dst_reg}, %qt2;\n    or.b32 {dst_reg}, {dst_reg}, %qt3;\n"
        ));
        s
    };
    let pq0 = pack_q(0, "%qq0");
    let pq1 = pack_q(4, "%qq1");
    let acc_v: String = (0..4)
        .map(|j| {
            let i0 = j * 2;
            let i1 = j * 2 + 1;
            let off = 2 + j * 2;
            format!(
                "    ld.global.u16 %h{j}, [%rd11+{off}];\n    cvt.u32.u16 %vt, %h{j};\n    bfe.s32 %vs0, %vt, 0, 8;\n    bfe.s32 %vs1, %vt, 8, 8;\n    cvt.rn.f32.s32 %fv0, %vs0;\n    cvt.rn.f32.s32 %fv1, %vs1;\n    mul.f32 %fv0, %fv0, %dv;\n    mul.f32 %fv1, %fv1, %dv;\n    mul.f32 %fa{i0}, %fa{i0}, %f14;\n    fma.rn.f32 %fa{i0}, %fv0, %f15, %fa{i0};\n    mul.f32 %fa{i1}, %fa{i1}, %f14;\n    fma.rn.f32 %fa{i1}, %fv1, %f15, %fa{i1};"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let store_o: String = (0..8)
        .map(|i| format!("    mul.f32 %fa{i}, %fa{i}, %f18;\n    st.global.f32 [%rd7+{}], %fa{i};", i * 4))
        .collect::<Vec<_>>()
        .join("\n");
    let store_og: String = (0..8)
        .map(|i| {
            let off = i * 4;
            format!(
                "    ld.global.f32 %f19, [%rd6+{off}];\n    mul.f32 %f19, %f19, 0fBFB8AA3B;\n    ex2.approx.f32 %f19, %f19;\n    add.f32 %f19, %f19, 0f3F800000;\n    div.rn.f32 %f19, 0f3F800000, %f19;\n    mul.f32 %fa{i}, %fa{i}, %f18;\n    mul.f32 %fa{i}, %fa{i}, %f19;\n    st.global.f32 [%rd7+{off}], %fa{i};"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        r#".version 7.0
.target sm_61
.address_size 64

.visible .entry gqa_sparse_d256_q8_0_dp4a(
    .param .u64 pq,
    .param .u64 pk_cache,
    .param .u64 pv_cache,
    .param .u64 pout,
    .param .u32 pn_head,
    .param .u32 pn_head_kv,
    .param .u32 ppos0,
    .param .u32 pn_ctx,
    .param .f32 pattn_scale,
    .param .u32 pgated,
    .param .u64 pmask,
    .param .u32 pblock,
    .param .u32 pn_blocks
)
{{
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .b16 %hs;
    .reg .b32 %r<26>;
    .reg .b32 %vt;
    .reg .s32 %vs<2>;
    .reg .b32 %qt<4>;
    .reg .s32 %qq<2>;
    .reg .s32 %qk<2>;
    .reg .s32 %is;
    .reg .u32 %u<4>;
    .reg .b64 %rd<16>;
    .reg .u64 %rd_blk;
    .reg .u64 %rd_sub;
    .reg .f32 %f<20>;
    .reg .f32 %fq<8>;
    .reg .f32 %fa<8>;
    .reg .f32 %fv<2>;
    .reg .f32 %ft;
    .reg .f32 %famax;
    .reg .f32 %fdq;
    .reg .f32 %finv_dq;
    .reg .f32 %dk;
    .reg .f32 %dv;

    ld.param.u64 %rd1, [pq];
    ld.param.u64 %rd2, [pk_cache];
    ld.param.u64 %rd3, [pv_cache];
    ld.param.u64 %rd4, [pout];
    ld.param.u32 %r1, [pn_head];
    ld.param.u32 %r2, [pn_head_kv];
    ld.param.u32 %r4, [ppos0];
    ld.param.u32 %r5, [pn_ctx];
    ld.param.f32 %f1, [pattn_scale];
    ld.param.u32 %r7, [pgated];
    ld.param.u64 %rd12, [pmask];
    ld.param.u32 %r14, [pblock];
    ld.param.u32 %r15, [pn_blocks];

    mov.u32 %r8, %ctaid.x;
    mov.u32 %r9, %tid.x;
    shr.u32 %r24, %r9, 2;      // blk in 0..7
    and.b32 %r25, %r9, 3;      // sub in 0..3
    div.u32 %r10, %r8, %r1;
    mul.lo.u32 %r11, %r10, %r1;
    sub.u32 %r11, %r8, %r11;
    add.u32 %r12, %r10, %r4;
    setp.ge.u32 %p0, %r12, %r5;
    @%p0 bra DONE;

    div.u32 %r13, %r1, %r2;
    div.u32 %r16, %r11, %r13;

    // Query & gate pointers: 8 contiguous f32s per lane (`elem_base = lane * 8`).
    setp.ne.u32 %p1, %r7, 0;
    mad.lo.u32 %r18, %r10, %r1, %r11;
    shl.b32 %r19, %r18, 1;
    selp.u32 %r19, %r19, %r18, %p1;
    mul.wide.u32 %rd5, %r19, 1024;
    add.u64 %rd5, %rd1, %rd5;
    add.u64 %rd6, %rd5, 1024;
    mul.wide.u32 %rd13, %r9, 32;
    add.u64 %rd5, %rd5, %rd13;
    add.u64 %rd6, %rd6, %rd13;

    // Output pointer
    mul.wide.u32 %rd7, %r18, 1024;
    add.u64 %rd7, %rd4, %rd7;
    add.u64 %rd7, %rd7, %rd13;

    // Load 8 contiguous Q elements with two 128-bit loads and zero acc[0..7].
    ld.global.v4.f32 {{%fq0, %fq1, %fq2, %fq3}}, [%rd5];
    ld.global.v4.f32 {{%fq4, %fq5, %fq6, %fq7}}, [%rd5+16];
    mov.f32 %fa0, 0f00000000;
    mov.f32 %fa1, 0f00000000;
    mov.f32 %fa2, 0f00000000;
    mov.f32 %fa3, 0f00000000;
    mov.f32 %fa4, 0f00000000;
    mov.f32 %fa5, 0f00000000;
    mov.f32 %fa6, 0f00000000;
    mov.f32 %fa7, 0f00000000;

    // Block-wise Q8_0 quantization across the 4 lanes sharing `blk` (offsets 2, 1).
    abs.f32 %famax, %fq0;
    abs.f32 %ft, %fq1; max.f32 %famax, %famax, %ft;
    abs.f32 %ft, %fq2; max.f32 %famax, %famax, %ft;
    abs.f32 %ft, %fq3; max.f32 %famax, %famax, %ft;
    abs.f32 %ft, %fq4; max.f32 %famax, %famax, %ft;
    abs.f32 %ft, %fq5; max.f32 %famax, %famax, %ft;
    abs.f32 %ft, %fq6; max.f32 %famax, %famax, %ft;
    abs.f32 %ft, %fq7; max.f32 %famax, %famax, %ft;
    mov.b32 %r3, %famax;
    shfl.sync.bfly.b32 %r6, %r3, 2, 31, -1;
    mov.b32 %ft, %r6;
    max.f32 %famax, %famax, %ft;
    mov.b32 %r3, %famax;
    shfl.sync.bfly.b32 %r6, %r3, 1, 31, -1;
    mov.b32 %ft, %r6;
    max.f32 %famax, %famax, %ft;

    div.rn.f32 %fdq, %famax, 0f42FE0000; // amax / 127.0
    setp.gt.f32 %p4, %famax, 0f00000000;
    div.rn.f32 %finv_dq, 0f42FE0000, %famax;
    selp.f32 %finv_dq, %finv_dq, 0f00000000, %p4;
{pq0}{pq1}
    // Q8_0 head stride = 272 B; row stride = n_head_kv * 272 B.
    mul.wide.u32 %rd8, %r16, 272;
    mul.wide.u32 %rd_blk, %r24, 34;
    mul.wide.u32 %rd_sub, %r25, 8;
    add.u64 %rd8, %rd8, %rd_blk;
    mul.wide.u32 %rd14, %r2, 272;

    add.u32 %r18, %r12, 1;
    mov.f32 %f3, 0fFF800000;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r19, 1;
    mov.u32 %r20, 0;
    setp.ne.u64 %p2, %rd12, 0;
    setp.ne.u32 %p3, %r14, 0;
    and.pred %p2, %p2, %p3;
    setp.ne.u32 %p3, %r15, 0;
    and.pred %p2, %p2, %p3;

BLK_LOOP:
    mul.lo.u32 %r21, %r20, %r14;
    setp.ge.u32 %p3, %r21, %r18;
    @%p3 bra POS_DONE;

    @!%p2 bra BLK_ATTEND;
    setp.ge.u32 %p3, %r20, %r15;
    @%p3 bra BLK_ATTEND;
    mad.lo.u32 %r22, %r10, %r15, %r20;
    cvt.u64.u32 %rd15, %r22;
    add.u64 %rd15, %rd12, %rd15;
    ld.global.u8 %r22, [%rd15];
    setp.eq.u32 %p3, %r22, 0;
    @%p3 bra BLK_NEXT;

BLK_ATTEND:
    add.u32 %r22, %r21, %r14;
    min.u32 %r22, %r22, %r18;
    mov.u32 %r23, %r21;
TOK_LOOP:
    setp.ge.u32 %p3, %r23, %r22;
    @%p3 bra BLK_NEXT;

    mul.wide.u32 %rd9, %r23, 1;
    mad.lo.u64 %rd10, %rd9, %rd14, %rd2;
    add.u64 %rd10, %rd10, %rd8;
    mad.lo.u64 %rd11, %rd9, %rd14, %rd3;
    add.u64 %rd11, %rd11, %rd8;

    ld.global.u16 %hs, [%rd10];
    cvt.f32.f16 %dk, %hs;
    add.u64 %rd10, %rd10, %rd_sub;
    ld.global.u16 %h0, [%rd10+2];
    ld.global.u16 %h1, [%rd10+4];
    ld.global.u16 %h2, [%rd10+6];
    ld.global.u16 %h3, [%rd10+8];
    cvt.u32.u16 %u0, %h0;
    cvt.u32.u16 %u1, %h1;
    cvt.u32.u16 %u2, %h2;
    cvt.u32.u16 %u3, %h3;
    shl.b32 %u1, %u1, 16;
    shl.b32 %u3, %u3, 16;
    or.b32 %qk0, %u0, %u1;
    or.b32 %qk1, %u2, %u3;
    mov.s32 %is, 0;
    dp4a.s32.s32 %is, %qq0, %qk0, %is;
    dp4a.s32.s32 %is, %qq1, %qk1, %is;
    cvt.rn.f32.s32 %f5, %is;
    mul.f32 %dk, %dk, %fdq;
    mul.f32 %f5, %f5, %dk;

    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 16, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 8, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 4, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 2, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 1, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.idx.b32 %r6, %r3, 0, 31, -1;
    mov.b32 %f5, %r6;

    mul.f32 %f5, %f5, %f1;
    max.f32 %f13, %f3, %f5;
    setp.ne.u32 %p4, %r19, 0;
    sub.f32 %f14, %f3, %f13;
    mul.f32 %f14, %f14, 0f3FB8AA3B;
    ex2.approx.f32 %f14, %f14;
    selp.f32 %f14, 0f00000000, %f14, %p4;
    sub.f32 %f15, %f5, %f13;
    mul.f32 %f15, %f15, 0f3FB8AA3B;
    ex2.approx.f32 %f15, %f15;
    fma.rn.f32 %f4, %f4, %f14, %f15;
    mov.f32 %f3, %f13;
    mov.u32 %r19, 0;

    ld.global.u16 %hs, [%rd11];
    cvt.f32.f16 %dv, %hs;
    add.u64 %rd11, %rd11, %rd_sub;
{acc_v}
    add.u32 %r23, %r23, 1;
    bra TOK_LOOP;

BLK_NEXT:
    add.u32 %r20, %r20, 1;
    bra BLK_LOOP;

POS_DONE:
    setp.gt.f32 %p5, %f4, 0f00000000;
    div.rn.f32 %f18, 0f3F800000, %f4;
    selp.f32 %f18, %f18, 0f00000000, %p5;
    @%p1 bra STORE_GATED;
{store_o}
    ret;
STORE_GATED:
{store_og}
DONE:
    ret;
}}
"#
    )
}

/// `SPLIT_K` variant of [`ptx_gqa_sparse_d256_q8_0_dp4a`] for `n == 1` decode (`grid = (n_head, split_k, 1)`).
/// Writes unnormalized partial outputs `out_part[(s * n_head + h) * 256 + d]`, `m_part[s * n_head + h]`,
/// and `l_part[s * n_head + h]`; combine with [`ptx_gqa_splitk_combine`].
pub fn ptx_gqa_sparse_d256_q8_0_dp4a_splitk() -> String {
    let pack_q = |idx_start: usize, dst_reg: &str| -> String {
        let mut s = String::new();
        for j in 0..4 {
            let i = idx_start + j;
            s.push_str(&format!(
                "    mul.f32 %ft, %fq{i}, %finv_dq;\n    cvt.rni.s32.f32 %qt{j}, %ft;\n    max.s32 %qt{j}, %qt{j}, -127;\n    min.s32 %qt{j}, %qt{j}, 127;\n    and.b32 %qt{j}, %qt{j}, 255;\n"
            ));
        }
        s.push_str(&format!(
            "    shl.b32 %qt1, %qt1, 8;\n    shl.b32 %qt2, %qt2, 16;\n    shl.b32 %qt3, %qt3, 24;\n    or.b32 {dst_reg}, %qt0, %qt1;\n    or.b32 {dst_reg}, {dst_reg}, %qt2;\n    or.b32 {dst_reg}, {dst_reg}, %qt3;\n"
        ));
        s
    };
    let pq0 = pack_q(0, "%qq0");
    let pq1 = pack_q(4, "%qq1");
    let acc_v: String = (0..4)
        .map(|j| {
            let i0 = j * 2;
            let i1 = j * 2 + 1;
            let off = 2 + j * 2;
            format!(
                "    ld.global.u16 %h{j}, [%rd11+{off}];\n    cvt.u32.u16 %vt, %h{j};\n    bfe.s32 %vs0, %vt, 0, 8;\n    bfe.s32 %vs1, %vt, 8, 8;\n    cvt.rn.f32.s32 %fv0, %vs0;\n    cvt.rn.f32.s32 %fv1, %vs1;\n    mul.f32 %fv0, %fv0, %dv;\n    mul.f32 %fv1, %fv1, %dv;\n    mul.f32 %fa{i0}, %fa{i0}, %f14;\n    fma.rn.f32 %fa{i0}, %fv0, %f15, %fa{i0};\n    mul.f32 %fa{i1}, %fa{i1}, %f14;\n    fma.rn.f32 %fa{i1}, %fv1, %f15, %fa{i1};"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let store_part: String = (0..8).map(|i| format!("    st.global.f32 [%rd7+{}], %fa{i};", i * 4)).collect::<Vec<_>>().join("\n");
    format!(
        r#".version 7.0
.target sm_61
.address_size 64

.visible .entry gqa_sparse_d256_q8_0_dp4a_splitk(
    .param .u64 pq,
    .param .u64 pk_cache,
    .param .u64 pv_cache,
    .param .u64 pout_part,
    .param .u64 pm_part,
    .param .u64 pl_part,
    .param .u32 pn_head,
    .param .u32 pn_head_kv,
    .param .u32 ppos0,
    .param .u32 pn_ctx,
    .param .f32 pattn_scale,
    .param .u32 pgated,
    .param .u64 pmask,
    .param .u32 pblock,
    .param .u32 pn_blocks,
    .param .u32 psplit_k
)
{{
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .b16 %hs;
    .reg .b32 %r<27>;
    .reg .b32 %vt;
    .reg .s32 %vs<2>;
    .reg .b32 %qt<4>;
    .reg .s32 %qq<2>;
    .reg .s32 %qk<2>;
    .reg .s32 %is;
    .reg .u32 %u<4>;
    .reg .b64 %rd<16>;
    .reg .u64 %rd_blk;
    .reg .u64 %rd_sub;
    .reg .f32 %f<16>;
    .reg .f32 %fq<8>;
    .reg .f32 %fa<8>;
    .reg .f32 %fv<2>;
    .reg .f32 %ft;
    .reg .f32 %famax;
    .reg .f32 %fdq;
    .reg .f32 %finv_dq;
    .reg .f32 %dk;
    .reg .f32 %dv;

    ld.param.u64 %rd1, [pq];
    ld.param.u64 %rd2, [pk_cache];
    ld.param.u64 %rd3, [pv_cache];
    ld.param.u64 %rd4, [pout_part];
    ld.param.u64 %rd6, [pm_part];
    ld.param.u64 %rd0, [pl_part];
    ld.param.u32 %r1, [pn_head];
    ld.param.u32 %r2, [pn_head_kv];
    ld.param.u32 %r4, [ppos0];
    ld.param.u32 %r5, [pn_ctx];
    ld.param.f32 %f1, [pattn_scale];
    ld.param.u32 %r7, [pgated];
    ld.param.u64 %rd12, [pmask];
    ld.param.u32 %r14, [pblock];
    ld.param.u32 %r15, [pn_blocks];
    ld.param.u32 %r26, [psplit_k];

    mov.u32 %r11, %ctaid.x;
    mov.u32 %r10, %ctaid.y;
    mov.u32 %r9, %tid.x;
    shr.u32 %r24, %r9, 2;
    and.b32 %r25, %r9, 3;
    mov.u32 %r12, %r4;
    setp.ge.u32 %p0, %r12, %r5;
    @%p0 bra DONE;

    div.u32 %r13, %r1, %r2;
    div.u32 %r16, %r11, %r13;

    setp.ne.u32 %p1, %r7, 0;
    shl.b32 %r19, %r11, 1;
    selp.u32 %r19, %r19, %r11, %p1;
    mul.wide.u32 %rd5, %r19, 1024;
    add.u64 %rd5, %rd1, %rd5;
    mul.wide.u32 %rd13, %r9, 32;
    add.u64 %rd5, %rd5, %rd13;

    mad.lo.u32 %r17, %r10, %r1, %r11;
    mul.wide.u32 %rd7, %r17, 1024;
    add.u64 %rd7, %rd4, %rd7;
    add.u64 %rd7, %rd7, %rd13;

    ld.global.v4.f32 {{%fq0, %fq1, %fq2, %fq3}}, [%rd5];
    ld.global.v4.f32 {{%fq4, %fq5, %fq6, %fq7}}, [%rd5+16];
    mov.f32 %fa0, 0f00000000;
    mov.f32 %fa1, 0f00000000;
    mov.f32 %fa2, 0f00000000;
    mov.f32 %fa3, 0f00000000;
    mov.f32 %fa4, 0f00000000;
    mov.f32 %fa5, 0f00000000;
    mov.f32 %fa6, 0f00000000;
    mov.f32 %fa7, 0f00000000;

    abs.f32 %famax, %fq0;
    abs.f32 %ft, %fq1; max.f32 %famax, %famax, %ft;
    abs.f32 %ft, %fq2; max.f32 %famax, %famax, %ft;
    abs.f32 %ft, %fq3; max.f32 %famax, %famax, %ft;
    abs.f32 %ft, %fq4; max.f32 %famax, %famax, %ft;
    abs.f32 %ft, %fq5; max.f32 %famax, %famax, %ft;
    abs.f32 %ft, %fq6; max.f32 %famax, %famax, %ft;
    abs.f32 %ft, %fq7; max.f32 %famax, %famax, %ft;
    mov.b32 %r3, %famax;
    shfl.sync.bfly.b32 %r6, %r3, 2, 31, -1;
    mov.b32 %ft, %r6;
    max.f32 %famax, %famax, %ft;
    mov.b32 %r3, %famax;
    shfl.sync.bfly.b32 %r6, %r3, 1, 31, -1;
    mov.b32 %ft, %r6;
    max.f32 %famax, %famax, %ft;

    div.rn.f32 %fdq, %famax, 0f42FE0000;
    setp.gt.f32 %p4, %famax, 0f00000000;
    div.rn.f32 %finv_dq, 0f42FE0000, %famax;
    selp.f32 %finv_dq, %finv_dq, 0f00000000, %p4;
{pq0}{pq1}
    mul.wide.u32 %rd8, %r16, 272;
    mul.wide.u32 %rd_blk, %r24, 34;
    mul.wide.u32 %rd_sub, %r25, 8;
    add.u64 %rd8, %rd8, %rd_blk;
    mul.wide.u32 %rd14, %r2, 272;

    add.u32 %r18, %r12, 1;
    mov.f32 %f3, 0fFF800000;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r19, 1;
    mov.u32 %r20, %r10;
    setp.ne.u64 %p2, %rd12, 0;
    setp.ne.u32 %p3, %r14, 0;
    and.pred %p2, %p2, %p3;
    setp.ne.u32 %p3, %r15, 0;
    and.pred %p2, %p2, %p3;

BLK_LOOP:
    mul.lo.u32 %r21, %r20, %r14;
    setp.ge.u32 %p3, %r21, %r18;
    @%p3 bra POS_DONE;

    @!%p2 bra BLK_ATTEND;
    setp.ge.u32 %p3, %r20, %r15;
    @%p3 bra BLK_ATTEND;
    cvt.u64.u32 %rd15, %r20;
    add.u64 %rd15, %rd12, %rd15;
    ld.global.u8 %r22, [%rd15];
    setp.eq.u32 %p3, %r22, 0;
    @%p3 bra BLK_NEXT;

BLK_ATTEND:
    add.u32 %r22, %r21, %r14;
    min.u32 %r22, %r22, %r18;
    mov.u32 %r23, %r21;
TOK_LOOP:
    setp.ge.u32 %p3, %r23, %r22;
    @%p3 bra BLK_NEXT;

    mul.wide.u32 %rd9, %r23, 1;
    mad.lo.u64 %rd10, %rd9, %rd14, %rd2;
    add.u64 %rd10, %rd10, %rd8;
    mad.lo.u64 %rd11, %rd9, %rd14, %rd3;
    add.u64 %rd11, %rd11, %rd8;

    ld.global.u16 %hs, [%rd10];
    cvt.f32.f16 %dk, %hs;
    add.u64 %rd10, %rd10, %rd_sub;
    ld.global.u16 %h0, [%rd10+2];
    ld.global.u16 %h1, [%rd10+4];
    ld.global.u16 %h2, [%rd10+6];
    ld.global.u16 %h3, [%rd10+8];
    cvt.u32.u16 %u0, %h0;
    cvt.u32.u16 %u1, %h1;
    cvt.u32.u16 %u2, %h2;
    cvt.u32.u16 %u3, %h3;
    shl.b32 %u1, %u1, 16;
    shl.b32 %u3, %u3, 16;
    or.b32 %qk0, %u0, %u1;
    or.b32 %qk1, %u2, %u3;
    mov.s32 %is, 0;
    dp4a.s32.s32 %is, %qq0, %qk0, %is;
    dp4a.s32.s32 %is, %qq1, %qk1, %is;
    cvt.rn.f32.s32 %f5, %is;
    mul.f32 %dk, %dk, %fdq;
    mul.f32 %f5, %f5, %dk;

    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 16, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 8, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 4, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 2, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.down.b32 %r6, %r3, 1, 31, -1;
    mov.b32 %f6, %r6;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r3, %f5;
    shfl.sync.idx.b32 %r6, %r3, 0, 31, -1;
    mov.b32 %f5, %r6;

    mul.f32 %f5, %f5, %f1;
    max.f32 %f13, %f3, %f5;
    setp.ne.u32 %p4, %r19, 0;
    sub.f32 %f14, %f3, %f13;
    mul.f32 %f14, %f14, 0f3FB8AA3B;
    ex2.approx.f32 %f14, %f14;
    selp.f32 %f14, 0f00000000, %f14, %p4;
    sub.f32 %f15, %f5, %f13;
    mul.f32 %f15, %f15, 0f3FB8AA3B;
    ex2.approx.f32 %f15, %f15;
    fma.rn.f32 %f4, %f4, %f14, %f15;
    mov.f32 %f3, %f13;
    mov.u32 %r19, 0;

    ld.global.u16 %hs, [%rd11];
    cvt.f32.f16 %dv, %hs;
    add.u64 %rd11, %rd11, %rd_sub;
{acc_v}
    add.u32 %r23, %r23, 1;
    bra TOK_LOOP;

BLK_NEXT:
    add.u32 %r20, %r20, %r26;
    bra BLK_LOOP;

POS_DONE:
{store_part}
    setp.eq.u32 %p5, %r9, 0;
    @!%p5 bra DONE;
    mul.wide.u32 %rd15, %r17, 4;
    add.u64 %rd6, %rd6, %rd15;
    st.global.f32 [%rd6], %f3;
    add.u64 %rd0, %rd0, %rd15;
    st.global.f32 [%rd0], %f4;
DONE:
    ret;
}}
"#
    )
}

/// Returns PTX 7.0 (`sm_52`) online-softmax combine kernel for `SPLIT_K` `head_dim == 256`, `n == 1`.
/// Grid `(n_head, 1, 1)`, block `(256, 1, 1)`. Safely skips empty splits (`l_part <= 0` or `m_part == -inf`).
pub fn ptx_gqa_splitk_combine() -> String {
    r#".version 7.0
.target sm_52
.address_size 64

.visible .entry gqa_splitk_combine(
    .param .u64 pout_part,
    .param .u64 pm_part,
    .param .u64 pl_part,
    .param .u64 pout,
    .param .u64 pgate_q,
    .param .u32 pn_head,
    .param .u32 psplit_k,
    .param .u32 pgated
)
{
    .reg .pred %p<6>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<13>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    ld.param.u64 %rd0, [pout_part];
    ld.param.u64 %rd1, [pm_part];
    ld.param.u64 %rd2, [pl_part];
    ld.param.u64 %rd3, [pout];
    ld.param.u64 %rd4, [pgate_q];
    ld.param.u32 %r2, [pn_head];
    ld.param.u32 %r3, [psplit_k];
    ld.param.u32 %r4, [pgated];

    mov.f32 %f0, 0fFF800000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r5, 1;
    mov.u32 %r6, 0;

LOOP:
    setp.ge.u32 %p0, %r6, %r3;
    @%p0 bra FINAL;

    mad.lo.u32 %r7, %r6, %r2, %r1;
    cvt.u64.u32 %rd5, %r7;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f3, [%rd6];
    add.u64 %rd7, %rd2, %rd5;
    ld.global.f32 %f4, [%rd7];

    setp.le.f32 %p1, %f4, 0f00000000;
    setp.eq.f32 %p2, %f3, 0fFF800000;
    or.pred %p3, %p1, %p2;
    @%p3 bra NEXT;

    mad.lo.u32 %r7, %r7, 256, %r0;
    cvt.u64.u32 %rd8, %r7;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd0, %rd8;
    ld.global.f32 %f5, [%rd8];

    setp.ne.u32 %p4, %r5, 0;
    @!%p4 bra MERGE;
    mov.f32 %f0, %f3;
    mov.f32 %f1, %f4;
    mov.f32 %f2, %f5;
    mov.u32 %r5, 0;
    bra NEXT;

MERGE:
    max.f32 %f6, %f0, %f3;
    sub.f32 %f7, %f0, %f6;
    mul.f32 %f7, %f7, 0f3FB8AA3B;
    ex2.approx.f32 %f8, %f7;
    sub.f32 %f9, %f3, %f6;
    mul.f32 %f9, %f9, 0f3FB8AA3B;
    ex2.approx.f32 %f9, %f9;
    mul.f32 %f1, %f1, %f8;
    fma.rn.f32 %f1, %f4, %f9, %f1;
    mul.f32 %f2, %f2, %f8;
    fma.rn.f32 %f2, %f5, %f9, %f2;
    mov.f32 %f0, %f6;

NEXT:
    add.u32 %r6, %r6, 1;
    bra LOOP;

FINAL:
    setp.gt.f32 %p5, %f1, 0f00000000;
    div.rn.f32 %f10, 0f3F800000, %f1;
    selp.f32 %f10, %f10, 0f00000000, %p5;
    mul.f32 %f2, %f2, %f10;

    setp.ne.u32 %p1, %r4, 0;
    @!%p1 bra STORE;
    mad.lo.u32 %r7, %r1, 512, %r0;
    add.u32 %r7, %r7, 256;
    cvt.u64.u32 %rd9, %r7;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd4, %rd9;
    ld.global.f32 %f11, [%rd9];
    mul.f32 %f11, %f11, 0fBFB8AA3B;
    ex2.approx.f32 %f11, %f11;
    add.f32 %f11, %f11, 0f3F800000;
    div.rn.f32 %f12, 0f3F800000, %f11;
    mul.f32 %f2, %f2, %f12;

STORE:
    mad.lo.u32 %r7, %r1, 256, %r0;
    cvt.u64.u32 %rd10, %r7;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd3, %rd10;
    st.global.f32 [%rd10], %f2;
    ret;
}
"#
    .to_string()
}

/// Compiled sparse block indexer scoring and block-pooling kernels.
pub struct IndexerOps {
    api: Arc<GraphApi>,
    scores_fn: *mut c_void,
    pool_fn: *mut c_void,
    gated_q_fn: *mut c_void,
    sparse_d256_f32: *mut c_void,
    sparse_d256_f16: *mut c_void,
    sparse_d256_q8_0: *mut c_void,
    sparse_d256_q8_0_dp4a: Option<*mut c_void>,
    sparse_d256_q8_0_dp4a_splitk: Option<*mut c_void>,
    splitk_combine: *mut c_void,
}

// SAFETY: driver function handles are immutable once loaded on the context.
unsafe impl Send for IndexerOps {}
unsafe impl Sync for IndexerOps {}

impl IndexerOps {
    /// Compiles `indexer_scores` and `indexer_pool_blocks` on the current CUDA context.
    ///
    /// # Safety
    /// A valid CUDA context must be current on the calling thread.
    pub unsafe fn new(api: Arc<GraphApi>) -> Result<IndexerOps, String> {
        IndexerOps::with_cc(api, 0)
    }

    /// Compiles indexer kernels on the current CUDA context, loading `sm_61` `dp4a` `Q8_0` KV
    /// attention when `cc >= 61`.
    ///
    /// # Safety
    /// A valid CUDA context must be current on the calling thread.
    pub unsafe fn with_cc(api: Arc<GraphApi>, cc: u32) -> Result<IndexerOps, String> {
        let load = |src_str: String, entry: &str| -> Result<*mut c_void, String> {
            let src = CString::new(src_str).map_err(|e| e.to_string())?;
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
        };
        let scores_fn = load(ptx_indexer_scores(), "indexer_scores")?;
        let pool_fn = load(ptx_indexer_pool_blocks(), "indexer_pool_blocks")?;
        let gated_q_fn = load(ptx_gated_q_norm_rope(), "gated_q_norm_rope")?;
        let sparse_d256_f32 = load(ptx_gqa_sparse_d256(false), "gqa_sparse_d256_f32")?;
        let sparse_d256_f16 = load(ptx_gqa_sparse_d256(true), "gqa_sparse_d256_f16")?;
        let sparse_d256_q8_0 = load(ptx_gqa_sparse_d256_q8_0(), "gqa_sparse_d256_q8_0")?;
        let sparse_d256_q8_0_dp4a = if cc >= 61 { load(ptx_gqa_sparse_d256_q8_0_dp4a(), "gqa_sparse_d256_q8_0_dp4a").ok() } else { None };
        let sparse_d256_q8_0_dp4a_splitk =
            if cc >= 61 { load(ptx_gqa_sparse_d256_q8_0_dp4a_splitk(), "gqa_sparse_d256_q8_0_dp4a_splitk").ok() } else { None };
        let splitk_combine = load(ptx_gqa_splitk_combine(), "gqa_splitk_combine")?;
        Ok(IndexerOps {
            api,
            scores_fn,
            pool_fn,
            gated_q_fn,
            sparse_d256_f32,
            sparse_d256_f16,
            sparse_d256_q8_0,
            sparse_d256_q8_0_dp4a,
            sparse_d256_q8_0_dp4a_splitk,
            splitk_combine,
        })
    }

    /// Returns `true` when the `sm_61` `SPLIT_K` `Q8_0` `dp4a` kernel is loaded.
    pub fn has_q8_0_splitk(&self) -> bool {
        self.sparse_d256_q8_0_dp4a_splitk.is_some()
    }

    /// Launches `SPLIT_K` `Q8_0` `dp4a` sparse `d=256` attention for `n == 1` decode, followed by
    /// `gqa_splitk_combine`. Caller must provide preallocated `scratch` of at least
    /// `split_k * n_head * (256 + 2) * 4` bytes.
    ///
    /// # Safety
    /// All device pointers must be valid and properly sized on the current CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gqa_sparse_d256_q8_0_splitk(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        out: DevPtr,
        scratch: DevPtr,
        block_mask: DevPtr,
        block_size: u32,
        n_blocks: u32,
        n_head: u32,
        n_head_kv: u32,
        pos0: u32,
        n_ctx: u32,
        attn_scale: f32,
        gated: bool,
        split_k: u32,
    ) -> Result<(), String> {
        let Some(splitk_fn) = self.sparse_d256_q8_0_dp4a_splitk else {
            return self.launch_gqa_sparse_d256_q8_0(
                stream, q, k_cache, v_cache, out, block_mask, block_size, n_blocks, n_head, n_head_kv, pos0, 1, n_ctx, attn_scale, gated,
            );
        };
        if n_head == 0 || split_k <= 1 {
            return self.launch_gqa_sparse_d256_q8_0(
                stream, q, k_cache, v_cache, out, block_mask, block_size, n_blocks, n_head, n_head_kv, pos0, 1, n_ctx, attn_scale, gated,
            );
        }
        let out_part = scratch;
        let out_bytes = (split_k as u64) * (n_head as u64) * 1024;
        let m_part = out_part + out_bytes;
        let l_part = m_part + (split_k as u64) * (n_head as u64) * 4;
        let (mut qp, mut kc, mut vc, mut op, mut mp, mut lp, mut msk) = (q, k_cache, v_cache, out_part, m_part, l_part, block_mask);
        let (mut nh, mut nhk, mut p0, mut nc, mut sc, mut gt, mut bs, mut nb, mut sk) =
            (n_head, n_head_kv, pos0, n_ctx, attn_scale, u32::from(gated), block_size, n_blocks, split_k);
        let mut params: [*mut c_void; 16] = [
            std::ptr::from_mut(&mut qp).cast(),
            std::ptr::from_mut(&mut kc).cast(),
            std::ptr::from_mut(&mut vc).cast(),
            std::ptr::from_mut(&mut op).cast(),
            std::ptr::from_mut(&mut mp).cast(),
            std::ptr::from_mut(&mut lp).cast(),
            std::ptr::from_mut(&mut nh).cast(),
            std::ptr::from_mut(&mut nhk).cast(),
            std::ptr::from_mut(&mut p0).cast(),
            std::ptr::from_mut(&mut nc).cast(),
            std::ptr::from_mut(&mut sc).cast(),
            std::ptr::from_mut(&mut gt).cast(),
            std::ptr::from_mut(&mut msk).cast(),
            std::ptr::from_mut(&mut bs).cast(),
            std::ptr::from_mut(&mut nb).cast(),
            std::ptr::from_mut(&mut sk).cast(),
        ];
        if (self.api.launch)(splitk_fn, n_head, split_k, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("gqa_sparse_d256_q8_0_dp4a_splitk launch failed".into());
        }
        let (mut out_dst, mut gq) = (out, q);
        let mut cparams: [*mut c_void; 8] = [
            std::ptr::from_mut(&mut op).cast(),
            std::ptr::from_mut(&mut mp).cast(),
            std::ptr::from_mut(&mut lp).cast(),
            std::ptr::from_mut(&mut out_dst).cast(),
            std::ptr::from_mut(&mut gq).cast(),
            std::ptr::from_mut(&mut nh).cast(),
            std::ptr::from_mut(&mut sk).cast(),
            std::ptr::from_mut(&mut gt).cast(),
        ];
        if (self.api.launch)(self.splitk_combine, n_head, 1, 1, 256, 1, 1, 0, stream.raw(), cparams.as_mut_ptr(), std::ptr::null_mut()) != 0
        {
            return Err("gqa_splitk_combine launch failed".into());
        }
        Ok(())
    }

    /// Launches register-resident block-skipping sparse GQA for `head_dim == 256` (`Q8_0` KV, `softcap == 0`, `window == 0`).
    ///
    /// # Safety
    /// Device pointers must be valid and sized for query, `Q8_0` KV cache, `n * n_blocks` `u8` mask, and output.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gqa_sparse_d256_q8_0(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        out: DevPtr,
        block_mask: DevPtr,
        block_size: u32,
        n_blocks: u32,
        n_head: u32,
        n_head_kv: u32,
        pos0: u32,
        n: u32,
        n_ctx: u32,
        attn_scale: f32,
        gated: bool,
    ) -> Result<(), String> {
        let grid = n.saturating_mul(n_head);
        if grid == 0 {
            return Ok(());
        }
        let (mut qp, mut kc, mut vc, mut op, mut mp) = (q, k_cache, v_cache, out, block_mask);
        let (mut nh, mut nhk, mut p0, mut nc, mut sc, mut gt, mut bs, mut nb) =
            (n_head, n_head_kv, pos0, n_ctx, attn_scale, u32::from(gated), block_size, n_blocks);
        let mut params: [*mut c_void; 13] = [
            std::ptr::from_mut(&mut qp).cast(),
            std::ptr::from_mut(&mut kc).cast(),
            std::ptr::from_mut(&mut vc).cast(),
            std::ptr::from_mut(&mut op).cast(),
            std::ptr::from_mut(&mut nh).cast(),
            std::ptr::from_mut(&mut nhk).cast(),
            std::ptr::from_mut(&mut p0).cast(),
            std::ptr::from_mut(&mut nc).cast(),
            std::ptr::from_mut(&mut sc).cast(),
            std::ptr::from_mut(&mut gt).cast(),
            std::ptr::from_mut(&mut mp).cast(),
            std::ptr::from_mut(&mut bs).cast(),
            std::ptr::from_mut(&mut nb).cast(),
        ];
        let func = self.sparse_d256_q8_0_dp4a.unwrap_or(self.sparse_d256_q8_0);
        if (self.api.launch)(func, grid, 1, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("gqa_sparse_d256_q8_0 launch failed".into());
        }
        Ok(())
    }

    /// Launches register-resident block-skipping sparse GQA for `head_dim == 256` (`softcap == 0`, `window == 0`).
    ///
    /// # Safety
    /// Device pointers must be valid and sized for query, KV cache, `n * n_blocks` `u8` mask, and output.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gqa_sparse_d256(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_cache: DevPtr,
        v_cache: DevPtr,
        out: DevPtr,
        block_mask: DevPtr,
        block_size: u32,
        n_blocks: u32,
        n_head: u32,
        n_head_kv: u32,
        pos0: u32,
        n: u32,
        n_ctx: u32,
        attn_scale: f32,
        gated: bool,
        f16: bool,
    ) -> Result<(), String> {
        let grid = n.saturating_mul(n_head);
        if grid == 0 {
            return Ok(());
        }
        let (mut qp, mut kc, mut vc, mut op, mut mp) = (q, k_cache, v_cache, out, block_mask);
        let (mut nh, mut nhk, mut p0, mut nc, mut sc, mut gt, mut bs, mut nb) =
            (n_head, n_head_kv, pos0, n_ctx, attn_scale, u32::from(gated), block_size, n_blocks);
        let mut params: [*mut c_void; 13] = [
            std::ptr::from_mut(&mut qp).cast(),
            std::ptr::from_mut(&mut kc).cast(),
            std::ptr::from_mut(&mut vc).cast(),
            std::ptr::from_mut(&mut op).cast(),
            std::ptr::from_mut(&mut nh).cast(),
            std::ptr::from_mut(&mut nhk).cast(),
            std::ptr::from_mut(&mut p0).cast(),
            std::ptr::from_mut(&mut nc).cast(),
            std::ptr::from_mut(&mut sc).cast(),
            std::ptr::from_mut(&mut gt).cast(),
            std::ptr::from_mut(&mut mp).cast(),
            std::ptr::from_mut(&mut bs).cast(),
            std::ptr::from_mut(&mut nb).cast(),
        ];
        let func = if f16 { self.sparse_d256_f16 } else { self.sparse_d256_f32 };
        if (self.api.launch)(func, grid, 1, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("gqa_sparse_d256 launch failed".into());
        }
        Ok(())
    }

    /// Launches batched `gated_q_norm_rope` over all `n * n_head` heads in a single launch.
    ///
    /// # Safety
    /// `q` must hold `n * n_head * 2 * head_dim` f32s; `q_norm` may be `0` or hold `head_dim` f32s;
    /// `inv_freq` must hold `n_rot / 2` f32s.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gated_q_norm_rope(
        &self,
        stream: &Stream,
        q: DevPtr,
        q_norm: DevPtr,
        inv_freq: DevPtr,
        n_head: u32,
        head_dim: u32,
        n_rot: u32,
        pos0: u32,
        mscale: f32,
        eps: f32,
        halves: bool,
        n: u32,
    ) -> Result<(), String> {
        let grid = n * n_head;
        if grid == 0 || head_dim == 0 {
            return Ok(());
        }
        let (mut qp, mut np, mut ip) = (q, q_norm, inv_freq);
        let (mut nh, mut hd, mut nr, mut p0, mut ms, mut ep, mut hv) = (n_head, head_dim, n_rot, pos0, mscale, eps, u32::from(halves));
        let mut params: [*mut c_void; 10] = [
            std::ptr::from_mut(&mut qp).cast(),
            std::ptr::from_mut(&mut np).cast(),
            std::ptr::from_mut(&mut ip).cast(),
            std::ptr::from_mut(&mut nh).cast(),
            std::ptr::from_mut(&mut hd).cast(),
            std::ptr::from_mut(&mut nr).cast(),
            std::ptr::from_mut(&mut p0).cast(),
            std::ptr::from_mut(&mut ms).cast(),
            std::ptr::from_mut(&mut ep).cast(),
            std::ptr::from_mut(&mut hv).cast(),
        ];
        if (self.api.launch)(self.gated_q_fn, grid, 1, 1, 128, 1, 1, 16, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("gated_q_norm_rope launch failed".into());
        }
        Ok(())
    }

    /// Launches `indexer_pool_blocks` to mean-pool completed blocks `[b0 .. b0 + n_pool)`.
    ///
    /// # Safety
    /// Device buffers must hold at least `(b0 + n_pool) * block * dim` (`k_tokens`) and
    /// `(b0 + n_pool) * dim` (`k_blocks`) `f32` elements.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_pool_blocks(
        &self,
        stream: &Stream,
        k_tokens: DevPtr,
        k_blocks: DevPtr,
        dim: u32,
        block: u32,
        b0: u32,
        n_pool: u32,
    ) -> Result<(), String> {
        if n_pool == 0 || dim == 0 || block == 0 {
            return Ok(());
        }
        let (mut kt, mut kb) = (k_tokens, k_blocks);
        let (mut du, mut bu, mut b0u, mut npu, mut inv) = (dim, block, b0, n_pool, 1.0f32 / block as f32);
        let mut params: [*mut c_void; 7] = [
            std::ptr::from_mut(&mut kt).cast(),
            std::ptr::from_mut(&mut kb).cast(),
            std::ptr::from_mut(&mut du).cast(),
            std::ptr::from_mut(&mut bu).cast(),
            std::ptr::from_mut(&mut b0u).cast(),
            std::ptr::from_mut(&mut npu).cast(),
            std::ptr::from_mut(&mut inv).cast(),
        ];
        let thr = dim.clamp(32, 256);
        if (self.api.launch)(self.pool_fn, n_pool, 1, 1, thr, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("indexer_pool_blocks launch failed".into());
        }
        Ok(())
    }

    /// Launches `indexer_scores` writing `n_blocks` floats into `scores_out`.
    ///
    /// # Safety
    /// Device buffers must be sized for `heads * dim` (`q`), `n_blocks * dim` (`k_blk`),
    /// and `n_blocks` (`scores_out`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_scores(
        &self,
        stream: &Stream,
        q: DevPtr,
        k_blk: DevPtr,
        scores_out: DevPtr,
        heads: u32,
        dim: u32,
        n_blocks: u32,
        scale: f32,
    ) -> Result<(), String> {
        if n_blocks == 0 || heads == 0 || dim == 0 {
            return Ok(());
        }
        let (mut qp, mut kp, mut sp) = (q, k_blk, scores_out);
        let (mut hu, mut du, mut nu, mut sc) = (heads, dim, n_blocks, scale);
        let mut params: [*mut c_void; 7] = [
            std::ptr::from_mut(&mut qp).cast(),
            std::ptr::from_mut(&mut kp).cast(),
            std::ptr::from_mut(&mut sp).cast(),
            std::ptr::from_mut(&mut hu).cast(),
            std::ptr::from_mut(&mut du).cast(),
            std::ptr::from_mut(&mut nu).cast(),
            std::ptr::from_mut(&mut sc).cast(),
        ];
        if (self.api.launch)(self.scores_fn, n_blocks, 1, 1, 32, 1, 1, 0, stream.raw(), params.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return Err("indexer_scores launch failed".into());
        }
        Ok(())
    }
}

/// Exact bottom-up heap `top-k` selector matching `infer-core/src/block_index.rs::best`.
pub fn best_blocks(scores: &[f32], k: usize) -> Vec<usize> {
    if k == 0 || scores.is_empty() {
        return Vec::new();
    }
    if k >= scores.len() {
        return (0..scores.len()).collect();
    }
    let mut heap: Vec<usize> = (0..k).collect();
    let put = |heap: &mut [usize], top: usize, place: usize| {
        let score = |heap: &[usize], node: usize| scores[heap[node]];
        let mut path = vec![top];
        for level in 0.. {
            let children = 2 * path[level] + 1..(2 * path[level] + 3).min(heap.len());
            let Some(child) = children.reduce(|a, b| if score(heap, a) < score(heap, b) { a } else { b }) else { break };
            path.push(child);
        }
        let to = path.iter().skip(1).rposition(|node| score(heap, *node) <= scores[place]).map_or(0, |i| i + 1);
        (0..to).for_each(|i| heap[path[i]] = heap[path[i + 1]]);
        heap[path[to]] = place;
    };
    for top in (0..k / 2).rev() {
        let val = heap[top];
        put(&mut heap, top, val);
    }
    for (place, &sc) in scores.iter().enumerate().skip(k) {
        if sc > scores[heap[0]] {
            put(&mut heap, 0, place);
        }
    }
    heap
}

/// Builds a dense `u32` block mask (length `scores.len()`) selecting the top-`keep` blocks
/// with `infer-core`'s exact tie-break and always marking `last_blk` as attended.
pub fn select_top_blocks(scores: &[f32], keep: usize, last_blk: usize) -> Vec<u32> {
    let n = scores.len();
    let mut mask = vec![0u32; n];
    if n == 0 {
        return mask;
    }
    for b in best_blocks(scores, keep) {
        mask[b] = 1;
    }
    mask[last_blk.min(n - 1)] = 1;
    mask
}

/// Mean-pools completed blocks `b in pos0/block .. (pos0 + n)/block` from `tokens` into `blocks`,
/// matching `infer-core/src/block_index.rs`.
pub fn pool_completed_blocks(tokens: &[f32], blocks: &mut [f32], pos0: usize, n: usize, block: usize, dim: usize) {
    if block == 0 || dim == 0 {
        return;
    }
    let inv = 1.0 / block as f32;
    for b in pos0 / block..(pos0 + n) / block {
        let dst = &mut blocks[b * dim..(b + 1) * dim];
        dst.fill(0.0);
        for t in 0..block {
            let src = &tokens[(b * block + t) * dim..(b * block + t + 1) * dim];
            for (o, &v) in dst.iter_mut().zip(src.iter()) {
                *o += v;
            }
        }
        for o in dst.iter_mut() {
            *o *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_indexer_kernels_are_sm52_well_formed() {
        for src in [
            ptx_indexer_scores(),
            ptx_indexer_pool_blocks(),
            ptx_gated_q_norm_rope(),
            ptx_gqa_sparse_d256(false),
            ptx_gqa_sparse_d256(true),
        ] {
            assert!(src.contains(".version 7.0"));
            assert!(src.contains(".target sm_52"));
            assert!(!src.contains("{{") && !src.contains("}}"));
            assert!(!src.contains("tanh.approx"));
            assert!(!src.contains("bf16"));
        }
        assert!(ptx_indexer_scores().contains("shfl.sync.bfly.b32"));
    }

    #[test]
    fn incremental_block_pooling_matches_batch_including_partial_last_block() {
        let (block, dim, total_toks) = (4, 3, 10); // 2 full blocks + 1 partial trailing block (2 tokens)
        let tokens: Vec<f32> = (0..total_toks * dim).map(|i| (i as f32) * 0.25 - 1.5).collect();

        // Batch reference over all 10 tokens.
        let mut batch_blocks = vec![0.0f32; (total_toks / block) * dim];
        pool_completed_blocks(&tokens, &mut batch_blocks, 0, total_toks, block, dim);

        // Incremental: n=4 prefill (pos=0..4), then n=1 decode (pos=4,5,6,7,8,9).
        let mut inc_tokens = vec![0.0f32; total_toks * dim];
        let mut inc_blocks = vec![0.0f32; (total_toks / block) * dim];
        inc_tokens[..4 * dim].copy_from_slice(&tokens[..4 * dim]);
        pool_completed_blocks(&inc_tokens, &mut inc_blocks, 0, 4, block, dim);
        for p in 4..total_toks {
            inc_tokens[p * dim..(p + 1) * dim].copy_from_slice(&tokens[p * dim..(p + 1) * dim]);
            pool_completed_blocks(&inc_tokens, &mut inc_blocks, p, 1, block, dim);
        }
        assert_eq!(inc_blocks.len(), 2 * dim); // only 2 whole blocks pooled; partial 3rd block stays unpooled
        for (a, b) in inc_blocks.iter().zip(batch_blocks.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn select_top_blocks_matches_infer_core_tie_break_and_keeps_last() {
        let scores = [0.0f32, 0.0, 1.5, 0.0, 2.5, 0.0, 1.5];
        let chosen = best_blocks(&scores, 3);
        assert!(chosen.contains(&4));
        assert!(chosen.contains(&2));
        assert!(chosen.contains(&6));
        assert_eq!(chosen.len(), 3);

        let mask = select_top_blocks(&scores, 2, 5);
        assert_eq!(mask[4], 1);
        assert_eq!(mask[5], 1); // trailing partial block always attended
        assert_eq!(mask.iter().sum::<u32>(), 3);

        // Equal-score tie-break matches Wegener bottom-up heap (first k stay when none strictly exceed).
        let ties = [0.0f32; 6];
        let mut tie_pick = best_blocks(&ties, 2);
        tie_pick.sort_unstable();
        assert_eq!(tie_pick, vec![0, 1]);
    }
}
