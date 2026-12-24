//! Linear attention of Qwen 3.5 and Qwen4: a gated delta net behind a short convolution. Its memory has a fixed size,
//! however long the text is, and can't be cut back to an earlier position.
//!
//! Follows llama.cpp at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f (src/models/qwen35.cpp,
//! src/models/qwen4exp.cpp and
//! `ggml_compute_forward_gated_delta_net` in ggml/src/ggml-cpu/ops.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::cpu::math;
use crate::error::{Code, Error, Result};
use crate::gguf::{Gguf, Value};
use crate::graph::DecoderLinear;
use crate::model::{Job, Mat, Src, Worker};
use crate::ngram::Ngrams;
use std::convert::Infallible;

/// Most values in the memory of one layer. Real models stay near a million, and a broken file could ask for
/// more than any computer has.
pub(crate) const MAX_STATE: usize = 1 << 26;

pub(crate) fn corrupt(what: impl Into<String>) -> Error {
    Error::new(Code::GgufCorrupt, what)
}

/// Sizes of the linear attention layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// Tokens that the convolution looks at, the current one included.
    pub kernel: usize,
    /// Length of a query, key or value of one head.
    pub head_dim: usize,
    /// Heads of the queries and keys. Value head `h` uses query and key head `h % key_heads`.
    pub key_heads: usize,
    pub value_heads: usize,
}

impl Shape {
    fn from_gguf(g: &Gguf, arch: &str) -> Result<Shape> {
        let need = |s: &str| {
            let key = format!("{arch}.ssm.{s}");
            let v = g.get_u64(&key).ok_or_else(|| corrupt(format!("missing metadata {key}")))?;
            usize::try_from(v).ok().filter(|v| (1..=MAX_STATE).contains(v)).ok_or_else(|| corrupt(format!("{key} is {v}")))
        };
        let s = Shape {
            kernel: need("conv_kernel")?,
            head_dim: need("state_size")?,
            key_heads: need("group_count")?,
            value_heads: need("time_step_rank")?,
        };
        if s.value_heads % s.key_heads != 0 || s.head_dim.checked_mul(s.value_heads) != Some(need("inner_size")?) {
            return Err(corrupt("inconsistent linear attention head counts"));
        }
        let heads = s.head_dim.checked_mul(s.head_dim).and_then(|v| v.checked_mul(s.value_heads));
        let conv = s.kernel.checked_mul(s.head_dim * (2 * s.key_heads + s.value_heads));
        match (heads, conv) {
            (Some(h), Some(c)) if h <= MAX_STATE && c <= MAX_STATE => Ok(s),
            _ => Err(corrupt("the linear attention layers are too large")),
        }
    }

    pub fn key_dim(&self) -> usize {
        self.head_dim * self.key_heads
    }

    pub fn value_dim(&self) -> usize {
        self.head_dim * self.value_heads
    }

    /// Queries, keys and values of one token.
    pub fn channels(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    /// Values that a layer remembers: the inputs of the convolution for the last `kernel - 1` tokens, the oldest first,
    /// and a square matrix for each value head.
    pub fn memory(&self) -> [usize; 2] {
        [(self.kernel - 1) * self.channels(), self.head_dim * self.head_dim * self.value_heads]
    }
}

/// Which layers use linear attention, and their sizes.
pub(crate) struct Plan {
    pub shape: Shape,
    pub layers: Vec<bool>,
    /// The output gate becomes a factor through a sigmoid. Otherwise it is SiLU.
    sigmoid_gate: bool,
}

impl Plan {
    /// Reads the layer kinds of a file with `blocks` layers, of which the first `n_layer` run.
    pub fn from_gguf(g: &Gguf, arch: &str, blocks: usize, n_layer: usize) -> Result<Plan> {
        let key = format!("{arch}.attention.recurrent_layers");
        let flag = |v: &Value| v.as_bool().or(v.as_i64().map(|v| v != 0)).ok_or_else(|| corrupt(format!("{key} holds no flags")));
        let mut layers = match g.get(&key) {
            Some(Value::Arr(a)) if a.len() == blocks => a.iter().map(flag).collect::<Result<Vec<_>>>()?,
            Some(Value::Arr(a)) => return Err(corrupt(format!("{key} has {} entries for {blocks} layers", a.len()))),
            Some(v) => vec![flag(v)?; blocks],
            None => match g.get_u64(&format!("{arch}.full_attention_interval")).unwrap_or(4) {
                0 => return Err(corrupt("the interval of the full attention layers is 0")),
                every => (1..=blocks as u64).map(|i| i % every != 0).collect(),
            },
        };
        layers.truncate(n_layer);
        Ok(Plan { shape: Shape::from_gguf(g, arch)?, layers, sigmoid_gate: arch == "qwen4exp" })
    }
}

/// The weights of one layer.
pub(crate) struct DeltaNet {
    shape: Shape,
    qkv: Mat,
    /// Gate on the output.
    gate: Mat,
    /// How much of a new value is written.
    beta: Mat,
    /// How fast the memory fades, with `decay_bias` and `decay`.
    alpha: Mat,
    decay_bias: Vec<f32>,
    decay: Vec<f32>,
    /// `kernel` weights per channel, the oldest token first.
    conv: Vec<f32>,
    norm: Vec<f32>,
    out: Mat,
    sigmoid_gate: bool,
    /// A table that adds to the text at the start of this layer. It needs a memory too, so it lives here.
    pub ngrams: Option<Ngrams>,
}

impl DeltaNet {
    /// Loads layer `i`. `place` puts a matrix where its products are computed.
    pub fn load(src: &Src, i: usize, plan: &Plan, ngrams: Option<Ngrams>, n_embd: usize, place: impl Fn(Mat) -> Mat) -> Result<DeltaNet> {
        let shape = plan.shape;
        let mat = |name: &str, cols, rows| src.mat(&format!("blk.{i}.{name}"), cols, rows).map(&place);
        let values = |name: &str, n| src.f32_tensor(&format!("blk.{i}.{name}"), n);
        // Newer files may join two matrices that multiply the same input.
        let pair = |joined: &str, first: &str, rows: usize, second: &str, more: usize| -> Result<(Mat, Mat)> {
            if src.has(&format!("blk.{i}.{joined}")) {
                let m = mat(joined, n_embd, rows + more)?;
                return Ok((m.sub(0, rows), m.sub(rows, more)));
            }
            Ok((mat(first, n_embd, rows)?, mat(second, n_embd, more)?))
        };
        let heads = shape.value_heads;
        let (qkv, gate) = pair("attn_qkv_gate.weight", "attn_qkv.weight", shape.channels(), "attn_gate.weight", shape.value_dim())?;
        let (beta, alpha) = pair("ssm_beta_alpha.weight", "ssm_beta.weight", heads, "ssm_alpha.weight", heads)?;
        Ok(DeltaNet {
            shape,
            qkv,
            gate,
            beta,
            alpha,
            decay_bias: values("ssm_dt.bias", heads)?,
            decay: values("ssm_a", heads)?,
            conv: values("ssm_conv1d.weight", shape.kernel * shape.channels())?,
            norm: values("ssm_norm.weight", shape.head_dim)?,
            out: mat("ssm_out.weight", shape.value_dim(), n_embd)?,
            sigmoid_gate: plan.sigmoid_gate,
            ngrams,
        })
    }

    /// The weights for a device. It has no n-gram table.
    pub fn weights(&self) -> DecoderLinear<'_> {
        DecoderLinear {
            shape: self.shape,
            qkv: self.qkv.weight(),
            gate: self.gate.weight(),
            beta: self.beta.weight(),
            alpha: self.alpha.weight(),
            decay_bias: &self.decay_bias,
            decay: &self.decay,
            conv: &self.conv,
            norm: &self.norm,
            out: self.out.weight(),
            sigmoid_gate: self.sigmoid_gate,
        }
    }

    /// Lengths of what the layer remembers, in the order of `State`.
    pub fn state_sizes(&self) -> [usize; 3] {
        let [conv, heads] = self.shape.memory();
        [conv, heads, self.ngrams.as_ref().map_or(0, |n| n.memory())]
    }

    /// Runs the tokens of `x` one after the other from the memory `before`, which leaves `after`, and writes the
    /// output of each to `out`.
    pub fn forward(&self, w: &mut Worker, x: &[f32], eps: f32, before: &State, after: &mut State, out: &mut [f32]) {
        let Shape { kernel, head_dim: d, key_heads, value_heads: heads } = self.shape;
        let (channels, n) = (self.shape.channels(), x.len() / self.qkv.cols);
        let room = |m: &Mat| vec![0f32; n * m.rows];
        let (mut mixed, mut gate, mut beta, mut alpha) = (room(&self.qkv), room(&self.gate), room(&self.beta), room(&self.alpha));
        w.mul(vec![
            Job { mat: &self.qkv, x, out: &mut mixed },
            Job { mat: &self.gate, x, out: &mut gate },
            Job { mat: &self.beta, x, out: &mut beta },
            Job { mat: &self.alpha, x, out: &mut alpha },
        ]);

        // The convolution mixes each channel with the same channel of the tokens before.
        let rows = [&before.conv[..], &mixed].concat();
        after.conv.copy_from_slice(&rows[n * channels..]);
        let mut qkv = mixed;
        w.tokens(&mut qkv, channels, |_, t, row| {
            for (c, (v, w)) in row.iter_mut().zip(self.conv.chunks_exact(kernel)).enumerate() {
                *v = silu(w.iter().enumerate().map(|(i, w)| rows[(t + i) * channels + c] * w).sum());
            }
            for head in row[..2 * self.shape.key_dim()].chunks_exact_mut(d) {
                let s = 1.0 / (dot(head, head) + eps).sqrt();
                head.iter_mut().for_each(|v| *v *= s);
            }
        });

        // Row `j` of a head's memory holds what makes value `j` of an output.
        let mut read = vec![0f32; heads * n * d];
        after.heads.copy_from_slice(&before.heads);
        let mut each: Vec<_> = read.chunks_exact_mut(n * d).zip(after.heads.chunks_exact_mut(d * d)).collect();
        w.pool.chunks(&mut each, 1, |h, head| {
            let (read, memory) = &mut head[0];
            for (t, read) in read.chunks_exact_mut(d).enumerate() {
                let token = &qkv[t * channels..(t + 1) * channels];
                let at = |from: usize, head: usize| &token[from + head * d..from + (head + 1) * d];
                let (q, k) = (at(0, h % key_heads), at(self.shape.key_dim(), h % key_heads));
                let v = at(2 * self.shape.key_dim(), h);
                let keep = (softplus(alpha[t * heads + h] + self.decay_bias[h]) * self.decay[h]).exp();
                let write = sigmoid(beta[t * heads + h]);
                for ((row, v), read) in memory.chunks_exact_mut(d).zip(v).zip(read) {
                    row.iter_mut().for_each(|m| *m *= keep);
                    let delta = (v - dot(row, k)) * write;
                    row.iter_mut().zip(k).for_each(|(m, k)| *m += k * delta);
                    *read = dot(row, q) / (d as f32).sqrt();
                }
            }
        });

        let opens = if self.sigmoid_gate { sigmoid } else { silu };
        let mut gated = gate;
        w.tokens(&mut gated, heads * d, |cpu, t, row| {
            let mut normed = vec![0f32; d];
            for (h, row) in row.chunks_exact_mut(d).enumerate() {
                normed.copy_from_slice(&read[(h * n + t) * d..(h * n + t + 1) * d]);
                math::rmsnorm(cpu, &mut normed, &self.norm, eps);
                row.iter_mut().zip(&normed).for_each(|(g, v)| *g = opens(*g) * v);
            }
        });
        w.mul(vec![Job { mat: &self.out, x: &gated, out }]);
    }
}

/// What one layer remembers. Empty for layers with full attention.
#[derive(Clone, Default)]
pub(crate) struct State {
    /// Inputs of the convolution for the last `kernel - 1` tokens, the oldest first.
    pub conv: Vec<f32>,
    /// A matrix per value head, with a row for each value.
    pub heads: Vec<f32>,
    pub ngrams: Vec<f32>,
}

impl State {
    fn new(sizes: [usize; 3]) -> State {
        let [conv, heads, ngrams] = sizes.map(|n| vec![0.0; n]);
        State { conv, heads, ngrams }
    }

    fn clear(&mut self) {
        self.conv.fill(0.0);
        self.heads.fill(0.0);
        self.ngrams.fill(0.0);
    }
}

/// Copies of the memory that a session keeps to go back to.
const CHECKPOINTS: usize = 2;

/// Copies of a memory after some numbers of tokens, in ascending order.
pub struct Checkpoints<T>(Vec<(usize, T)>);

impl<T> Default for Checkpoints<T> {
    fn default() -> Self {
        Checkpoints(Vec::new())
    }
}

impl<T> Checkpoints<T> {
    /// Keeps the copy that `make` returns, which holds `n` tokens. `make` gets the oldest one to use again when there
    /// are enough.
    pub fn save<E>(&mut self, n: usize, make: impl FnOnce(Option<T>) -> std::result::Result<T, E>) -> std::result::Result<(), E> {
        self.0.retain(|(at, _)| *at < n);
        let old = (self.0.len() == CHECKPOINTS).then(|| self.0.remove(0).1);
        self.0.push((n, make(old)?));
        Ok(())
    }

    /// Forgets the copies with more than `n` tokens and returns the latest that is left.
    pub fn back_to(&mut self, n: usize) -> Option<&(usize, T)> {
        self.0.retain(|(at, _)| *at <= n);
        self.0.last()
    }
}

/// What the linear attention layers of a session remember of its tokens.
pub(crate) struct Memory {
    now: Vec<State>,
    /// Written by a run, and swapped with `now` once the whole run succeeded. A run that fails or is cancelled
    /// leaves some layers ahead of others.
    next: Vec<State>,
    checkpoints: Checkpoints<Vec<State>>,
}

impl Memory {
    /// `layers` has the lengths for each layer, all 0 for those without linear attention. `None` when no layer has any.
    pub fn new(layers: &[[usize; 3]]) -> Option<Memory> {
        layers.iter().any(|l| *l != [0; 3]).then(|| {
            let now: Vec<State> = layers.iter().copied().map(State::new).collect();
            Memory { next: now.clone(), now, checkpoints: Checkpoints::default() }
        })
    }

    /// Bytes that a session needs besides its key/value cache.
    pub fn bytes(layers: &[[usize; 3]]) -> u64 {
        let values: usize = layers.iter().flatten().sum();
        (values * size_of::<f32>() * (2 + CHECKPOINTS)) as u64
    }

    pub fn layer(&mut self, i: usize) -> (&State, &mut State) {
        (&self.now[i], &mut self.next[i])
    }

    pub fn commit(&mut self) {
        std::mem::swap(&mut self.now, &mut self.next);
    }

    /// Keeps a copy of the memory, which holds `n` tokens.
    pub fn save(&mut self, n: usize) {
        let Ok(()) = self.checkpoints.save(n, |_| Ok::<_, Infallible>(self.now.clone()));
    }

    /// Goes back to the latest checkpoint within the first `n` tokens, or to the start, and returns its position.
    pub fn rewind(&mut self, n: usize) -> usize {
        match self.checkpoints.back_to(n) {
            Some((at, states)) => {
                self.now.clone_from(states);
                *at
            }
            None => {
                self.now.iter_mut().for_each(State::clear);
                0
            }
        }
    }
}

/// Sums eight at a time, which lets the compiler use vector instructions.
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0f32; 8];
    let (x, y) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f32 = x.remainder().iter().zip(y.remainder()).map(|(a, b)| a * b).sum();
    for (a, b) in x.zip(y) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum::<f32>() + rest
}

pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}
