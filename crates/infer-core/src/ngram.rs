//! The n-gram table of Qwen4. Each token looks up rows for itself together with the tokens before it, and the text
//! gets what they say at the start of one layer. The table is large, so it stays in the mapped file, and only the
//! rows that a text needs are read.
//!
//! Follows llama.cpp at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f (`llm_graph_input_qwen4exp_ple` and
//! `build_ple` in src/models/qwen4exp.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::delta_net::{corrupt, sigmoid, silu, MAX_STATE};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::graph::DecoderNgrams;
use crate::hyper::norm_streams;
use crate::model::{Job, Mat, Src, Worker};
use crate::quant::dequantize_row;
use std::ops::Range;

/// Longest n-gram and most rows per token, as in llama.cpp.
pub(crate) const MAX_SIZE: usize = 8;
const MAX_HEADS: usize = 64;

/// How tokens become rows of the table.
#[derive(Debug, Clone)]
struct Hash {
    /// Tokens in the longest n-gram.
    size: usize,
    /// Rows for each length, from 2 to `size`.
    per_length: usize,
    /// Stands for the tokens before the start of a text.
    eos: u32,
    /// One factor per token of an n-gram, for the latest token first.
    factors: Vec<u64>,
    /// The rows of the table that belong to each head.
    heads: Vec<Range<u64>>,
}

impl Hash {
    /// Rows for the last token of `text`, one per head.
    fn rows<'a>(&'a self, text: &'a [u32]) -> impl Iterator<Item = usize> + 'a {
        let mut mixed = 0;
        let mut ended = false;
        let mixes = (0..self.size).map(move |back| {
            let token = text.len().checked_sub(back + 1).map(|i| text[i]);
            // An end of text hides everything before it, but the current token may be one itself.
            ended = back > 0 && (ended || token.is_none_or(|t| t == self.eos));
            let token = if ended { self.eos } else { token.unwrap_or(self.eos) };
            mixed ^= (token as u64).wrapping_mul(self.factors[back]);
            mixed
        });
        let of_length = self.heads.chunks_exact(self.per_length);
        mixes
            .skip(1)
            .zip(of_length)
            .flat_map(|(mixed, heads)| heads.iter().map(move |rows| (rows.start + mixed % (rows.end - rows.start)) as usize))
    }
}

/// Sizes and constants from the metadata.
pub(crate) struct Plan {
    /// The layer that reads the table.
    pub layer: usize,
    hash: Hash,
    row_dim: usize,
    /// Tokens that the convolution looks at, each `hash.size` tokens before the next.
    kernel: usize,
}

impl Plan {
    /// `None` for a model without a table.
    pub fn from_gguf(g: &Gguf, arch: &str) -> Result<Option<Plan>> {
        let key = |s: &str| format!("{arch}.ple.{s}");
        let list = |s: &str, least: usize| {
            let values = g.get(&key(s)).and_then(|v| v.as_arr()).filter(|a| a.len() >= least);
            let values = values.and_then(|a| a.iter().map(|v| v.as_u64()).collect::<Option<Vec<u64>>>());
            values.ok_or_else(|| corrupt(format!("{} is missing or invalid", key(s))))
        };
        let layer = match g.get(&key("layers")) {
            None => return Ok(None),
            Some(_) => match list("layers", 0)?[..] {
                [] => return Ok(None),
                [layer] => layer as usize,
                _ => return Err(corrupt(format!("{} has more than one layer", key("layers")))),
            },
        };
        let number = |key: String, least: usize, most: usize| {
            let v = g.get_u64(&key).ok_or_else(|| corrupt(format!("missing metadata {key}")))?;
            usize::try_from(v).ok().filter(|v| (least..=most).contains(v)).ok_or_else(|| corrupt(format!("{key} is {v}")))
        };
        let size = number(key("ngram_size"), 2, MAX_SIZE)?;
        let per_length = number(key("heads_per_ngram"), 1, MAX_HEADS / (size - 1))?;
        let n_heads = (size - 1) * per_length;
        let (starts, sizes) = (list("head_offsets", n_heads)?, list("head_vocab_sizes", n_heads)?);
        let heads: Vec<Range<u64>> = starts.iter().zip(&sizes).take(n_heads).map(|(a, n)| *a..a.saturating_add(*n)).collect();
        // Values that went through a small float type on their way into the file overlap.
        let overlap = heads.iter().enumerate().any(|(i, a)| heads[..i].iter().any(|b| a.start < b.end && b.start < a.end));
        if overlap || heads.iter().any(|h| h.is_empty() || h.end > i32::MAX as u64) {
            return Err(corrupt("the rows of the n-gram table overlap or are out of range"));
        }
        Ok(Some(Plan {
            layer,
            hash: Hash {
                size,
                per_length,
                eos: number(key("eos_token_id"), 0, u32::MAX as usize)? as u32,
                factors: list("layer_multipliers", size)?,
                heads,
            },
            row_dim: number(format!("{arch}.embedding_length_per_layer_input"), 1, MAX_STATE / n_heads)?,
            kernel: number(key("conv_kernel"), 1, MAX_STATE)?,
        }))
    }
}

/// The table and what turns its rows into a part of the text.
pub(crate) struct Ngrams {
    hash: Hash,
    table: Mat,
    scale: f32,
    key: Mat,
    value: Mat,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// Weights of the convolution for each part of each stream, the oldest token first.
    conv: Vec<f32>,
    kernel: usize,
}

impl Ngrams {
    /// `place` puts a matrix where its products are computed. The table always stays in the file.
    pub fn load(src: &Src, plan: &Plan, streams: usize, n_embd: usize, place: impl Fn(Mat) -> Mat) -> Result<Ngrams> {
        let wide = streams * n_embd;
        let name = |s: &str| format!("blk.{}.ple_{s}.weight", plan.layer);
        const TABLE: &str = "per_layer_token_embd.weight";
        let needed = plan.hash.heads.iter().map(|h| h.end as usize).max().unwrap_or(0);
        // The table may have rows at its end that nothing refers to.
        let rows = src.dim1(TABLE).unwrap_or(needed);
        if rows < needed {
            return Err(corrupt(format!("{TABLE} has {rows} rows, but the model refers to {needed}")));
        }
        const SCALE: &str = "per_layer_token_embd.scale";
        if plan.row_dim * plan.hash.heads.len() != n_embd {
            return Err(corrupt(format!("{} rows of {} values don't fill {n_embd}", plan.hash.heads.len(), plan.row_dim)));
        }
        let history = plan.kernel.checked_mul(plan.hash.size * wide).filter(|v| *v <= MAX_STATE);
        history.ok_or_else(|| corrupt("the convolution over n-grams is too large"))?;
        Ok(Ngrams {
            hash: plan.hash.clone(),
            table: src.mat(TABLE, plan.row_dim, rows)?,
            scale: if src.has(SCALE) { src.f32_tensor(SCALE, 1)?[0] } else { 1.0 },
            key: place(src.mat(&name("key"), n_embd, wide)?),
            value: place(src.mat(&name("value"), n_embd, n_embd)?),
            norm_key: src.f32_tensor(&name("norm_key"), wide)?,
            norm_query: src.f32_tensor(&name("norm_query"), wide)?,
            norm_conv: src.f32_tensor(&name("norm_conv"), wide)?,
            conv: src.f32_tensor(&name("conv1d"), plan.kernel * wide)?,
            kernel: plan.kernel,
        })
    }

    /// The weights for a device, which gets the rows from `look_up`.
    pub fn weights(&self) -> DecoderNgrams<'_> {
        DecoderNgrams {
            key: self.key.weight(),
            value: self.value.weight(),
            norm_key: &self.norm_key,
            norm_query: &self.norm_query,
            norm_conv: &self.norm_conv,
            conv: &self.conv,
            kernel: self.kernel,
            apart: self.hash.size,
        }
    }

    /// Bytes of the table in the file.
    pub fn table_bytes(&self) -> u64 {
        (self.table.rows * self.table.ty.row_bytes(self.table.cols)) as u64
    }

    /// Tokens that the convolution looks back.
    fn reach(&self) -> usize {
        (self.kernel - 1) * self.hash.size
    }

    /// Values that a session keeps for the tokens to come: the inputs of the convolution for the last `reach` tokens.
    pub fn memory(&self) -> usize {
        self.reach() * self.norm_conv.len()
    }

    /// Reads the rows of the table for `toks`, which follow the text `earlier`.
    pub fn look_up(&self, w: &Worker, earlier: &[u32], toks: &[u32], found: &mut [f32]) {
        let old = earlier.len().min(self.hash.size - 1);
        let text = [&earlier[earlier.len() - old..], toks].concat();
        w.tokens(found, self.key.cols, |_, t, out| {
            for (out, row) in out.chunks_exact_mut(self.table.cols).zip(self.hash.rows(&text[..old + t + 1])) {
                dequantize_row(self.table.ty, self.table.row(row), out);
            }
            if self.scale != 1.0 {
                out.iter_mut().for_each(|v| *v *= self.scale);
            }
        });
    }

    /// Adds what the table says about `toks`, which follow the text `earlier`, to their streams in `x`. `before` is the
    /// memory of the earlier text, and `after` gets the new one.
    #[allow(clippy::too_many_arguments)]
    pub fn add(&self, w: &mut Worker, earlier: &[u32], toks: &[u32], x: &mut [f32], eps: f32, before: &[f32], after: &mut [f32]) {
        let (wide, d, n) = (self.norm_conv.len(), self.value.rows, toks.len());
        let mut found = vec![0f32; n * self.key.cols];
        self.look_up(w, earlier, toks, &mut found);
        let (mut keys, mut values) = (vec![0f32; n * wide], vec![0f32; n * d]);
        w.mul(vec![Job { mat: &self.key, x: &found, out: &mut keys }, Job { mat: &self.value, x: &found, out: &mut values }]);

        // Each stream takes more of the value when it is like its key.
        let (mut key, mut query) = (vec![0f32; n * wide], vec![0f32; n * wide]);
        norm_streams(w, &keys, &self.norm_key, d, eps, &mut key);
        norm_streams(w, x, &self.norm_query, d, eps, &mut query);
        let mut gated = vec![0f32; n * wide];
        w.tokens(&mut gated, d, |_, i, out| {
            let stream = i * d..(i + 1) * d;
            let like = key[stream.clone()].iter().zip(&query[stream]).map(|(k, q)| k * q).sum::<f32>() / (d as f32).sqrt();
            let sign = if like == 0.0 { 0.0 } else { like.signum() };
            let gate = sigmoid(sign * like.abs().max(1e-6).sqrt());
            let t = i / (wide / d);
            out.iter_mut().zip(&values[t * d..(t + 1) * d]).for_each(|(o, v)| *o = v * gate);
        });

        // The convolution mixes each value with the same one of tokens before.
        let mut rows = vec![0f32; before.len() + n * wide];
        rows[..before.len()].copy_from_slice(before);
        norm_streams(w, &gated, &self.norm_conv, d, eps, &mut rows[before.len()..]);
        after.copy_from_slice(&rows[n * wide..]);
        w.tokens(x, wide, |_, t, x| {
            let gated = &gated[t * wide..(t + 1) * wide];
            for (c, (x, w)) in x.iter_mut().zip(self.conv.chunks_exact(self.kernel)).enumerate() {
                let mixed = w.iter().enumerate().map(|(k, w)| w * rows[(t + k * self.hash.size) * wide + c]).sum();
                *x += gated[c] + silu(mixed);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_depend_on_the_tokens_since_the_last_end_of_text() {
        let hash =
            Hash { size: 3, per_length: 2, eos: 9, factors: vec![3, 1 << 63 | 5, 7], heads: vec![0..100, 100..201, 201..310, 310..500] };
        let rows = |text: &[u32]| hash.rows(text).collect::<Vec<_>>();
        let (one, two) = ((4 * 3) ^ 6u64.wrapping_mul(1 << 63 | 5), 8 * 7);
        let want = [one % 100, 100 + one % 101, 201 + (one ^ two) % 109, 310 + (one ^ two) % 190];
        assert_eq!(rows(&[1, 8, 6, 4]), want.map(|v| v as usize));
        assert_eq!(rows(&[8, 6, 4]), rows(&[1, 8, 6, 4]));
        // Before the start of a text there are only ends of text.
        assert_eq!(rows(&[4]), rows(&[9, 9, 4]));
        assert_eq!(rows(&[6, 9, 4]), rows(&[4]));
        assert_eq!(rows(&[9, 6, 4]), rows(&[6, 4]));
        assert_ne!(rows(&[6, 9]), rows(&[9]));
    }
}
