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

/// Compiled sparse block indexer scoring and block-pooling kernels.
pub struct IndexerOps {
    api: Arc<GraphApi>,
    scores_fn: *mut c_void,
    pool_fn: *mut c_void,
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
        Ok(IndexerOps { api, scores_fn, pool_fn })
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
        for src in [ptx_indexer_scores(), ptx_indexer_pool_blocks()] {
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
