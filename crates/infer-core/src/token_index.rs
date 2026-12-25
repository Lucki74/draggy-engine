//! Sparse attention of NemoChonk: in a long text, an index picks the tokens that a token looks at. Every token has a
//! key, and a token attends to those whose keys fit it best.
//!
//! Follows llama.cpp at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f (`build_indexer_top_k` in
//! src/models/nemochonk.cpp, `ggml_compute_forward_lightning_indexer` in ggml/src/ggml-cpu/ops.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::block_index::best;
use crate::cpu::math;
use crate::delta_net::dot;
use crate::error::Result;
use crate::model::{Job, Mat, Src, Worker};

/// Sizes of the index, the same in all layers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Shape {
    /// Queries per token.
    pub heads: usize,
    /// Length of a query or key.
    pub dim: usize,
    /// Most tokens that a token attends to.
    pub keep: usize,
    pub eps: f32,
}

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn load(src: &Src, name: &str, n: usize) -> Result<Norm> {
        Ok(Norm { weight: src.f32_tensor(&format!("{name}.weight"), n)?, bias: src.f32_tensor(&format!("{name}.bias"), n)? })
    }

    fn run(&self, w: &Worker, x: &mut [f32], eps: f32) {
        w.tokens(x, self.weight.len(), |cpu, _, row| math::layernorm(cpu, row, &self.weight, &self.bias, eps));
    }
}

/// The index of one layer.
pub(crate) struct TokenIndex {
    shape: Shape,
    q: Mat,
    k: Mat,
    /// How much each query of a token counts.
    weights: Mat,
    q_norm: Norm,
    k_norm: Norm,
}

/// The tokens that some tokens attend to.
pub(crate) struct Picks {
    /// For each token, a bit per token up to itself. `None` when it attends to all.
    tokens: Vec<Option<Vec<u64>>>,
}

impl Picks {
    /// Whether token `t` attends to the one at `position`, which isn't later.
    pub fn has(&self, t: usize, position: usize) -> bool {
        self.tokens[t].as_ref().is_none_or(|bits| bits[position / 64] >> (position % 64) & 1 == 1)
    }
}

/// Keys that a thread scores at once, and tokens that are scored together, so that each key is converted once for them.
const KEYS: usize = 256;
const TOGETHER: usize = 32;

impl TokenIndex {
    /// Loads the index of layer `i`. `place` puts a matrix where its products are computed.
    pub fn load(src: &Src, i: usize, shape: Shape, n_embd: usize, place: impl Fn(Mat) -> Mat) -> Result<TokenIndex> {
        let name = |s: &str| format!("blk.{i}.indexer.{s}");
        let mat = |s: &str, rows| src.mat(&name(s), n_embd, rows).map(&place);
        Ok(TokenIndex {
            shape,
            q: mat("attn_q_b.weight", shape.heads * shape.dim)?,
            k: mat("attn_k.weight", shape.dim)?,
            weights: mat("proj.weight", shape.heads)?,
            q_norm: Norm::load(src, &name("q_norm"), n_embd)?,
            k_norm: Norm::load(src, &name("k_norm"), shape.dim)?,
        })
    }

    /// Adds the tokens of `x`, of which the first is at position `pos0`, to `keys` and picks tokens for each. `keys` has
    /// room for a key at each position, so a cut needs no work.
    pub fn pick(&self, w: &mut Worker, x: &[f32], pos0: usize, keys: &mut [u16]) -> Picks {
        let Shape { heads, dim, keep, eps } = self.shape;
        let n = x.len() / self.k.cols;
        let mut k = vec![0f32; n * dim];
        w.mul(vec![Job { mat: &self.k, x, out: &mut k }]);
        self.k_norm.run(w, &mut k, eps);
        math::to_f16(w.cpu(), &k, &mut keys[pos0 * dim..(pos0 + n) * dim]);

        let mut tokens = vec![None; n];
        // The first tokens attend to all, because the text up to them is no longer than what the index lets through.
        let all = keep.saturating_sub(pos0).min(n);
        if all == n {
            return Picks { tokens };
        }
        let mut normed = x.to_vec();
        self.q_norm.run(w, &mut normed, eps);
        let (mut q, mut weights) = (vec![0f32; n * heads * dim], vec![0f32; n * heads]);
        w.mul(vec![Job { mat: &self.q, x: &normed, out: &mut q }, Job { mat: &self.weights, x, out: &mut weights }]);
        let scale = 1.0 / ((dim * heads) as f32).sqrt();
        weights.iter_mut().for_each(|v| *v *= scale);

        let cpu = w.cpu();
        for (group, picks) in tokens[all..].chunks_mut(TOGETHER).enumerate() {
            let first = all + group * TOGETHER;
            let (count, text) = (picks.len(), pos0 + first + picks.len());
            // Some keys after the other, and for those the scores of each token.
            let mut scores = vec![0f32; text.div_ceil(KEYS) * KEYS * count];
            w.pool.chunks(&mut scores, KEYS * count, |part, scores| {
                let some = &keys[part * KEYS * dim..((part + 1) * KEYS).min(text) * dim];
                let mut full = vec![0f32; some.len()];
                math::from_f16(cpu, some, &mut full);
                for (t, scores) in scores.chunks_exact_mut(KEYS).enumerate() {
                    let t = first + t;
                    let (q, weights) = (&q[t * heads * dim..(t + 1) * heads * dim], &weights[t * heads..(t + 1) * heads]);
                    for (score, key) in scores.iter_mut().zip(full.chunks_exact(dim)) {
                        *score = q.chunks_exact(dim).zip(weights).map(|(q, weight)| dot(q, key).max(0.0) * weight).sum();
                    }
                }
            });
            w.pool.chunks(picks, 1, |t, pick| {
                let own = scores.chunks_exact(KEYS * count).flat_map(|some| &some[t * KEYS..(t + 1) * KEYS]);
                let own: Vec<f32> = own.copied().take(pos0 + first + t + 1).collect();
                let mut bits = vec![0u64; own.len().div_ceil(64)];
                best(&own, keep).into_iter().for_each(|at| bits[at / 64] |= 1 << (at % 64));
                pick[0] = Some(bits);
            });
        }
        Picks { tokens }
    }
}
