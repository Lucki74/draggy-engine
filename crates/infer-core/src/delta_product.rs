//! Linear attention of NemoChonk: a delta net that writes to its memory three times for each token and fades it once.
//!
//! Follows llama.cpp at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f (`build_gdp` in src/models/nemochonk.cpp and
//! `ggml_compute_forward_gated_delta_net` in ggml/src/ggml-cpu/ops.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::cpu::math;
use crate::delta_net::{dot, sigmoid, silu, softplus};
use crate::error::Result;
use crate::memory::{Sizes, State};
use crate::model::{Job, Mat, Src, Worker};

/// Tokens that the convolution looks at, the current one included.
pub(crate) const KERNEL: usize = 4;
/// Length of a query or key of one head.
pub(crate) const KEY: usize = 128;
/// Length of a value of one head.
pub(crate) const VALUE: usize = 64;
/// Writes for each token.
const WRITES: usize = 3;

/// The weights of one layer.
pub(crate) struct DeltaProduct {
    heads: usize,
    q: Mat,
    k: Mat,
    v: Mat,
    /// Gate on the output.
    gate: Mat,
    /// How much of each new value is written.
    beta: Mat,
    /// How fast the memory fades, with `decay_bias` and `decay`.
    alpha: Mat,
    decay_bias: Vec<f32>,
    decay: Vec<f32>,
    /// The logarithm of the most that the memory fades by with a token, if there is a limit.
    decay_min: Option<f32>,
    /// `KERNEL` weights per channel, the oldest token first.
    conv: Vec<f32>,
    /// Scales the normed values of all heads.
    norm: Vec<f32>,
    out: Mat,
}

impl DeltaProduct {
    /// Loads layer `i`. `place` puts a matrix where its products are computed.
    pub fn load(src: &Src, i: usize, heads: usize, decay_min: Option<f32>, n_embd: usize, place: impl Fn(Mat) -> Mat) -> Result<Self> {
        let mat = |name: &str, cols, rows| src.mat(&format!("blk.{i}.{name}.weight"), cols, rows).map(&place);
        let values = |name: &str, n| src.f32_tensor(&format!("blk.{i}.{name}"), n);
        let (keys, vals) = (KEY * heads, VALUE * heads);
        Ok(DeltaProduct {
            heads,
            q: mat("attn_q", n_embd, keys)?,
            k: mat("attn_k", n_embd, WRITES * keys)?,
            v: mat("attn_v", n_embd, WRITES * vals)?,
            gate: mat("attn_gate", n_embd, vals)?,
            beta: mat("ssm_beta", n_embd, WRITES * heads)?,
            alpha: mat("ssm_alpha", n_embd, heads)?,
            decay_bias: values("ssm_dt.bias", heads)?,
            decay: values("ssm_a.weight", heads)?,
            decay_min,
            conv: values("ssm_conv1d.weight", KERNEL * (keys + WRITES * (keys + vals)))?,
            norm: values("ssm_norm.weight", vals)?,
            out: mat("attn_output", vals, n_embd)?,
        })
    }

    /// Queries, keys and values of one token.
    fn channels(&self) -> usize {
        self.q.rows + self.k.rows + self.v.rows
    }

    /// What the layer keeps: the last inputs of the convolution, and a matrix per head.
    pub fn keeps(&self) -> Sizes {
        Sizes { conv: (KERNEL - 1) * self.channels(), heads: self.heads * VALUE * KEY, ngrams: 0 }
    }

    /// Runs the tokens of `x` one after the other from the memory `before`, which leaves `after`, and returns the
    /// output of each.
    pub fn forward(&self, w: &mut Worker, x: &[f32], eps: f32, before: &State, after: &mut State) -> Vec<f32> {
        let (heads, channels, n) = (self.heads, self.channels(), x.len() / self.q.cols);
        let (keys, vals) = (KEY * heads, VALUE * heads);
        let room = |m: &Mat| vec![0f32; n * m.rows];
        let (mut q, mut k, mut v) = (room(&self.q), room(&self.k), room(&self.v));
        let (mut gated, mut beta, mut alpha) = (room(&self.gate), room(&self.beta), room(&self.alpha));
        w.mul(vec![
            Job { mat: &self.q, x, out: &mut q },
            Job { mat: &self.k, x, out: &mut k },
            Job { mat: &self.v, x, out: &mut v },
            Job { mat: &self.gate, x, out: &mut gated },
            Job { mat: &self.beta, x, out: &mut beta },
            Job { mat: &self.alpha, x, out: &mut alpha },
        ]);

        // The convolution mixes each channel with the same channel of the tokens before.
        let mut rows = before.conv.clone();
        for ((q, k), v) in q.chunks_exact(self.q.rows).zip(k.chunks_exact(self.k.rows)).zip(v.chunks_exact(self.v.rows)) {
            [q, k, v].iter().for_each(|part| rows.extend_from_slice(part));
        }
        after.conv.copy_from_slice(&rows[n * channels..]);
        let mut mixed = vec![0f32; n * channels];
        w.tokens(&mut mixed, channels, |_, t, row| {
            for (c, (v, w)) in row.iter_mut().zip(self.conv.chunks_exact(KERNEL)).enumerate() {
                *v = silu(w.iter().enumerate().map(|(i, w)| rows[(t + i) * channels + c] * w).sum());
            }
            for head in row[..(1 + WRITES) * keys].chunks_exact_mut(KEY) {
                let s = 1.0 / (dot(head, head) + 1e-6).sqrt();
                head.iter_mut().for_each(|v| *v *= s);
            }
        });

        // Row `j` of a head's memory holds what makes value `j` of an output.
        let mut read = vec![0f32; heads * n * VALUE];
        after.heads.copy_from_slice(&before.heads);
        let mut each: Vec<_> = read.chunks_exact_mut(n * VALUE).zip(after.heads.chunks_exact_mut(VALUE * KEY)).collect();
        w.pool.chunks(&mut each, 1, |h, head| {
            let (read, memory) = &mut head[0];
            for (t, read) in read.chunks_exact_mut(VALUE).enumerate() {
                let token = &mixed[t * channels..(t + 1) * channels];
                let fade = softplus(alpha[t * heads + h] + self.decay_bias[h]) * self.decay[h];
                let keep = self.decay_min.map_or(fade, |min| fade.clamp(min, 0.0)).exp();
                memory.iter_mut().for_each(|m| *m *= keep);
                for i in 0..WRITES {
                    let k = &token[(1 + i) * keys + h * KEY..][..KEY];
                    let v = &token[(1 + WRITES) * keys + i * vals + h * VALUE..][..VALUE];
                    let write = sigmoid(beta[(t * WRITES + i) * heads + h]);
                    for (row, v) in memory.chunks_exact_mut(KEY).zip(v) {
                        let delta = (v - dot(row, k)) * write;
                        row.iter_mut().zip(k).for_each(|(m, k)| *m += k * delta);
                    }
                }
                let q = &token[h * KEY..][..KEY];
                memory.chunks_exact(KEY).zip(read).for_each(|(row, read)| *read = dot(row, q) / (KEY as f32).sqrt());
            }
        });

        // The gate comes before the norm, which other types with a delta net have the other way round.
        w.tokens(&mut gated, vals, |cpu, t, row| {
            for (h, (row, norm)) in row.chunks_exact_mut(VALUE).zip(self.norm.chunks_exact(VALUE)).enumerate() {
                row.iter_mut().zip(&read[(h * n + t) * VALUE..]).for_each(|(g, v)| *g = silu(*g) * v);
                math::rmsnorm(cpu, row, norm, eps);
            }
        });
        let mut out = vec![0f32; x.len()];
        w.mul(vec![Job { mat: &self.out, x: &gated, out: &mut out }]);
        out
    }
}
