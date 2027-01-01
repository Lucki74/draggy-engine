//! Sparse attention of Qwen4: an index picks the parts of the text that a token looks at. The text is cut into blocks
//! of a few tokens. Each block has a key, and a token attends to the blocks whose keys fit it best, and to the
//! tokens after the last whole block.
//!
//! Follows llama.cpp at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f (`build_qsa_sel` and `build_qsa_mask` in
//! src/models/qwen4exp.cpp, `ggml_compute_forward_lightning_indexer` in ggml/src/ggml-cpu/ops.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::cpu::{math, Cpu};
use crate::delta_net::{corrupt, dot};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::model::{Job, Mat, Src, Worker};
use half::f16;

/// Sizes of the index, and the layers that have one.
pub(crate) struct Plan {
    /// Queries per token.
    heads: usize,
    /// Length of a query or key.
    dim: usize,
    /// Tokens per block.
    block: usize,
    /// Most blocks that a token attends to.
    keep: usize,
    pub layers: Vec<bool>,
}

impl Plan {
    /// Reads the plan of a file with `blocks` layers. A key has to hold the `n_rot` values that its position turns.
    pub fn from_gguf(g: &Gguf, arch: &str, blocks: usize, n_rot: usize) -> Result<Option<Plan>> {
        let key = |s: &str| format!("{arch}.attention.{s}");
        let ratios = match g.get(&key("compress_ratios")) {
            None => return Ok(None),
            Some(v) => match v.as_arr() {
                Some(a) if a.len() == blocks => a.iter().map(|v| v.as_u64()).collect(),
                Some(_) => None,
                None => v.as_u64().map(|v| vec![v; blocks]),
            },
        };
        let ratios: Vec<u64> = ratios.ok_or_else(|| corrupt(format!("{} is invalid", key("compress_ratios"))))?;
        let Some(block) = ratios.iter().copied().find(|r| *r > 0) else { return Ok(None) };
        if ratios.iter().any(|r| *r != 0 && *r != block) {
            return Err(corrupt("the layers compress the text into blocks of different sizes"));
        }
        let need = |s: &str| {
            let v = g.get_u64(&key(s)).ok_or_else(|| corrupt(format!("missing metadata {}", key(s))))?;
            // Everything below multiplies two of these at most.
            (1..=1 << 31).contains(&v).then_some(v as usize).ok_or_else(|| corrupt(format!("{} is {v}", key(s))))
        };
        let (heads, dim, budget) = (need("indexer.head_count")?, need("indexer.key_length")?, need("indexer.top_k")?);
        if block < 2 || budget as u64 % block != 0 || dim < n_rot {
            return Err(corrupt(format!("an index of {budget} tokens in blocks of {block} with keys of {dim} values")));
        }
        let block = block as usize;
        Ok(Some(Plan { heads, dim, block, keep: budget / block, layers: ratios.iter().map(|r| *r > 0).collect() }))
    }
}

/// The index of one layer.
pub(crate) struct Index {
    heads: usize,
    dim: usize,
    block: usize,
    keep: usize,
    q: Mat,
    k: Mat,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// How fast each pair of a block's key turns. Pairs that stay still in a query turn here too, as in llama.cpp:
    /// it gives a block its position in every section, and a token of text in the first three only.
    turns: Vec<f32>,
}

/// What a session keeps of its text for the index of one layer, by position. A cut needs no work here: the key of a
/// block is computed again when its last token is read again.
#[derive(Default)]
pub(crate) struct Keys {
    pub tokens: Vec<u16>,
    blocks: Vec<u16>,
}

impl Keys {
    pub fn new(index: Option<&Index>, n_ctx: usize) -> Keys {
        index.map_or_else(Keys::default, |i| Keys { tokens: vec![0; n_ctx * i.dim], blocks: vec![0; n_ctx / i.block * i.dim] })
    }

    /// For an index without blocks, with keys of `dim` values.
    pub fn of_tokens(dim: usize, n_ctx: usize) -> Keys {
        Keys { tokens: vec![0; n_ctx * dim], blocks: Vec::new() }
    }
}

/// The blocks that some tokens attend to.
pub(crate) struct Choice {
    block: usize,
    /// For each token, a flag per whole block. `None` when it attends to all.
    tokens: Vec<Option<Vec<bool>>>,
}

impl Choice {
    /// Whether token `t` attends to the one at `position`, which isn't later.
    pub fn has(&self, t: usize, position: usize) -> bool {
        self.tokens[t].as_ref().is_none_or(|chosen| *chosen.get(position / self.block).unwrap_or(&true))
    }
}

impl Index {
    /// Loads the index of layer `i`. `place` puts a matrix where its products are computed.
    pub fn load(src: &Src, i: usize, plan: &Plan, n_embd: usize, turns: Vec<f32>, place: impl Fn(Mat) -> Mat) -> Result<Index> {
        let name = |s: &str| format!("blk.{i}.indexer.{s}.weight");
        let Plan { heads, dim, block, keep, .. } = *plan;
        Ok(Index {
            heads,
            dim,
            block,
            keep,
            q: place(src.mat(&name("q_proj"), n_embd, heads * dim)?),
            k: place(src.mat(&name("k_proj"), n_embd, dim)?),
            q_norm: src.f32_tensor(&name("q_norm"), dim)?,
            k_norm: src.f32_tensor(&name("k_norm"), dim)?,
            turns,
        })
    }

    /// Leaves out the weights of layer `i`, which attends to the whole text. Files have them all the same.
    pub fn skip(src: &Src, i: usize) {
        for s in ["q_proj", "k_proj", "q_norm", "k_norm"] {
            src.skip(&format!("blk.{i}.indexer.{s}.weight"));
        }
    }

    /// Exposes this indexer's weights and hyperparameters to whole-token graph backends.
    pub fn weights(&self) -> crate::graph::DecoderIndexer<'_> {
        crate::graph::DecoderIndexer {
            heads: self.heads,
            dim: self.dim,
            block: self.block,
            keep: self.keep,
            q: self.q.weight(),
            k: self.k.weight(),
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            turns: &self.turns,
        }
    }

    /// Bytes that a session keeps for each token.
    pub fn bytes_per_token(&self) -> u64 {
        ((self.dim + self.dim.div_ceil(self.block)) * size_of::<u16>()) as u64
    }

    /// Adds the tokens of `x`, of which the first is at position `pos0`, to `keys` and chooses blocks for each.
    /// `rope` turns a key or query to a position, with the turns of the model's queries unless it gets others.
    pub fn choose(
        &self,
        w: &mut Worker,
        x: &[f32],
        pos0: usize,
        eps: f32,
        keys: &mut Keys,
        rope: impl Fn(Cpu, &mut [f32], usize, Option<&[f32]>) + Sync,
    ) -> Choice {
        let (dim, block) = (self.dim, self.block);
        let n = x.len() / self.k.cols;
        let mut k = vec![0f32; n * dim];
        w.mul(vec![Job { mat: &self.k, x, out: &mut k }]);
        store(&k, &mut keys.tokens[pos0 * dim..(pos0 + n) * dim]);
        // The key of a block is the mean of the keys of its tokens, at the position of the first.
        for b in pos0 / block..(pos0 + n) / block {
            let mut key = vec![0f32; dim];
            for token in keys.tokens[b * block * dim..(b + 1) * block * dim].chunks_exact(dim) {
                key.iter_mut().zip(token).for_each(|(m, v)| *m += f16::from_bits(*v).to_f32());
            }
            key.iter_mut().for_each(|m| *m *= 1.0 / block as f32);
            math::rmsnorm(w.cpu(), &mut key, &self.k_norm, eps);
            rope(w.cpu(), &mut key, b * block, Some(&self.turns));
            store(&key, &mut keys.blocks[b * dim..(b + 1) * dim]);
        }

        // With few enough blocks there is nothing to choose.
        if (pos0 + n) / block <= self.keep {
            return Choice { block, tokens: vec![None; n] };
        }
        let mut q = vec![0f32; n * self.heads * dim];
        w.mul(vec![Job { mat: &self.q, x, out: &mut q }]);
        let scale = 1.0 / (dim as f32).sqrt();
        let blocks = &keys.blocks;
        let mut tokens = vec![None; n];
        let mut work: Vec<_> = q.chunks_exact_mut(self.heads * dim).zip(&mut tokens).collect();
        let cpu = w.cpu();
        w.pool.chunks(&mut work, 1, |t, work| {
            let whole = (pos0 + t + 1) / block;
            if whole <= self.keep {
                return;
            }
            let (q, chosen) = &mut work[0];
            for q in q.chunks_exact_mut(dim) {
                math::rmsnorm(cpu, q, &self.q_norm, eps);
                rope(cpu, q, pos0 + t, None);
            }
            let mut full = vec![0f32; dim];
            let score = |key: &[u16]| {
                math::from_f16(cpu, key, &mut full);
                q.chunks_exact(dim).map(|q| dot(&full, q).max(0.0) * scale).sum::<f32>()
            };
            let scores: Vec<f32> = blocks[..whole * dim].chunks_exact(dim).map(score).collect();
            let mut of_token = vec![false; whole];
            best(&scores, self.keep).into_iter().for_each(|b| of_token[b] = true);
            **chosen = Some(of_token);
        });
        Choice { block, tokens }
    }
}

fn store(from: &[f32], to: &mut [u16]) {
    from.iter().zip(to).for_each(|(v, o)| *o = f16::from_f32(*v).to_bits());
}

/// The places of the `k` highest scores, with 0 < k < scores.len(), in no order. Many can be exactly 0, so which of
/// them win matters. This follows llama.cpp as built with GCC's C++ library (libstdc++), because the order of equal
/// scores comes from `std::partial_sort`. A build with another library may choose others. GCC's keeps the best so far
/// in a heap with the lowest on top, which gives way to each later score that is higher. Which of the equal scores is
/// on top then depends on how the heap is put in order. The bottom-up way (I. Wegener, 1993), with the right one of
/// two equal children, gives what llama.cpp chooses.
pub(crate) fn best(scores: &[f32], k: usize) -> Vec<usize> {
    let mut heap: Vec<usize> = (0..k).collect();
    // Puts `place` into the part of the heap below `top`, in which everything else is in order.
    let put = |heap: &mut [usize], top: usize, place: usize| {
        let score = |heap: &[usize], node: usize| scores[heap[node]];
        // The nodes from `top` down to a leaf, always to the child with the lower score.
        let mut path = vec![top];
        for level in 0.. {
            let children = 2 * path[level] + 1..(2 * path[level] + 3).min(heap.len());
            let Some(child) = children.reduce(|a, b| if score(heap, a) < score(heap, b) { a } else { b }) else { break };
            path.push(child);
        }
        // `place` goes to the lowest of them that doesn't score higher, and those above move up by one.
        let to = path.iter().skip(1).rposition(|node| score(heap, *node) <= scores[place]).map_or(0, |i| i + 1);
        (0..to).for_each(|i| heap[path[i]] = heap[path[i + 1]]);
        heap[path[to]] = place;
    };
    (0..k / 2).rev().for_each(|top| put(&mut heap, top, top));
    for place in k..scores.len() {
        if scores[place] > scores[heap[0]] {
            put(&mut heap, 0, place);
        }
    }
    heap
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_best_scores_win() {
        let scores: Vec<f32> = (0..97).map(|i| ((i * 37) % 97) as f32).collect();
        for k in 1..97 {
            let mut got = best(&scores, k);
            got.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
            assert_eq!(got.iter().map(|i| scores[*i]).collect::<Vec<_>>(), (0..k).map(|i| (96 - i) as f32).collect::<Vec<_>>());
        }
    }

    /// Recorded from `std::partial_sort` of GCC. Taking the first or the last of equal scores gives other places.
    #[test]
    fn equal_scores_win_as_in_llama_cpp() {
        let cases: [(&[u8], &[usize]); 6] = [
            (&[0, 1, 1, 0, 0, 0, 1, 0, 3, 3, 2, 2], &[1, 6, 8, 9, 10, 11]),
            (&[0, 0, 0, 2, 0, 0, 0, 2, 1, 0], &[0, 1, 3, 4, 7, 8]),
            (&[3, 0, 0, 0, 0, 1, 1, 1], &[0, 1, 3, 5, 6, 7]),
            (&[0, 1, 3, 3, 4, 2, 4, 2, 0, 3, 0], &[3, 4, 6]),
            (&[0, 0, 0, 1, 0, 0, 0, 1, 1], &[1, 3, 4, 7, 8]),
            (&[2, 0, 1, 1, 0, 0, 1, 1, 2, 0, 1], &[0, 3, 6, 8]),
        ];
        for (scores, want) in cases {
            let scores: Vec<f32> = scores.iter().map(|v| *v as f32).collect();
            let mut got = best(&scores, want.len());
            got.sort();
            assert_eq!(got, want, "{scores:?}");
        }
    }
}
