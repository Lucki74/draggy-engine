//! Hyper-connections of Qwen4: a token's vector runs through the layers in several parallel streams. Each block
//! reads a mix of them and adds its output to each stream with another weight. This takes the place of the norms.
//!
//! Follows llama.cpp at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f (`build_hc_mix` and `build_hc_combine` in
//! src/models/qwen4exp.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::cpu::math;
use crate::delta_net::{corrupt, sigmoid, silu};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::graph::DecoderHyper;
use crate::model::{Job, Mat, Src, Worker};

/// Sizes that all hyper-connections of a model share.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Shape {
    pub streams: usize,
    /// Values that the gates of all streams are computed from.
    rank: usize,
}

impl Shape {
    pub fn from_gguf(g: &Gguf, arch: &str, n_embd: usize) -> Result<Shape> {
        let need = |s: &str, least: u64| {
            let key = format!("{arch}.hyper_connection.{s}");
            let v = g.get_u64(&key).ok_or_else(|| corrupt(format!("missing metadata {key}")))?;
            // The file holds a value for each stream and each of the `n_embd` parts of a vector.
            let fits = v >= least && v.checked_mul(n_embd as u64).is_some_and(|all| all <= g.size());
            fits.then_some(v as usize).ok_or_else(|| corrupt(format!("{key} is {v}")))
        };
        Ok(Shape { streams: need("count", 2)?, rank: need("low_rank", 1)? })
    }
}

/// Mixes the streams for one block.
pub(crate) struct HyperConnection {
    streams: usize,
    /// Scales the normed streams, one after the other.
    norm: Vec<f32>,
    down: Mat,
    up: Mat,
    /// Weighs the output of the block for each stream. The mix for the output matrix has none.
    inject: Option<Mat>,
}

impl HyperConnection {
    /// Loads the tensors whose names start with `name`. `place` puts a matrix where its products are computed.
    pub fn load(src: &Src, name: &str, shape: Shape, n_embd: usize, returns: bool, place: impl Fn(Mat) -> Mat) -> Result<Self> {
        let Shape { streams, rank } = shape;
        let wide = streams * n_embd;
        let mat = |part: &str, cols, rows| src.mat(&format!("{name}_{part}.weight"), cols, rows).map(&place);
        let (down, inject) = if returns && src.has(&format!("{name}_down_inject.weight")) {
            let m = mat("down_inject", wide, rank + streams)?;
            (m.sub(0, rank), Some(m.sub(rank, streams)))
        } else {
            (mat("down", wide, rank)?, if returns { Some(mat("inject", wide, streams)?) } else { None })
        };
        let norm = src.f32_tensor(&format!("{name}_norm.weight"), wide)?;
        Ok(HyperConnection { streams, norm, down, up: mat("up", rank, wide)?, inject })
    }

    pub fn streams(&self) -> usize {
        self.streams
    }

    pub fn weights(&self) -> DecoderHyper<'_> {
        DecoderHyper { norm: &self.norm, down: self.down.weight(), up: self.up.weight(), inject: self.inject.as_ref().map(|m| m.weight()) }
    }

    /// Writes the mix of the streams in `x` to `out`, and returns the weights for `add`, one per token and stream.
    pub fn read(&self, w: &mut Worker, x: &[f32], eps: f32, out: &mut [f32]) -> Vec<f32> {
        let (streams, wide) = (self.streams, self.norm.len());
        let (d, n) = (wide / streams, x.len() / wide);
        let share = 1.0 / streams as f32;
        let mut normed = vec![0f32; x.len()];
        norm_streams(w, x, &self.norm, d, eps, &mut normed);
        let mut low = vec![0f32; n * self.down.rows];
        let mut weights = vec![0f32; self.inject.as_ref().map_or(0, |m| n * m.rows)];
        let mut jobs = vec![Job { mat: &self.down, x: &normed, out: &mut low }];
        jobs.extend(self.inject.as_ref().map(|mat| Job { mat, x: &normed, out: &mut weights }));
        w.mul(jobs);
        low.iter_mut().for_each(|v| *v = silu(*v * share));
        let mut gates = vec![0f32; n * wide];
        w.mul(vec![Job { mat: &self.up, x: &low, out: &mut gates }]);
        w.tokens(out, d, |_, t, out| {
            let row = t * wide..(t + 1) * wide;
            out.fill(0.0);
            for (x, gates) in normed[row.clone()].chunks_exact(d).zip(gates[row].chunks_exact(d)) {
                out.iter_mut().zip(x).zip(gates).for_each(|((o, x), g)| *o += x * sigmoid(*g));
            }
            out.iter_mut().for_each(|o| *o *= share);
        });
        weights.into_iter().map(|w| 2.0 * sigmoid(w * share)).collect()
    }

    /// Adds the output of the block to each stream.
    pub fn add(&self, w: &Worker, x: &mut [f32], block: &[f32], weights: &[f32]) {
        let d = self.norm.len() / self.streams;
        w.tokens(x, self.norm.len(), |cpu, t, x| {
            for (x, weight) in x.chunks_exact_mut(d).zip(&weights[t * self.streams..]) {
                math::add_scaled(cpu, x, &block[t * d..(t + 1) * d], *weight);
            }
        });
    }
}

/// Norms each stream by itself. `scales` holds those of all streams.
pub(crate) fn norm_streams(w: &Worker, x: &[f32], scales: &[f32], d: usize, eps: f32, out: &mut [f32]) {
    let wide = scales.len();
    w.tokens(out, wide, |cpu, t, out| {
        out.copy_from_slice(&x[t * wide..(t + 1) * wide]);
        out.chunks_exact_mut(d).zip(scales.chunks_exact(d)).for_each(|(out, scales)| math::rmsnorm(cpu, out, scales, eps));
    });
}
