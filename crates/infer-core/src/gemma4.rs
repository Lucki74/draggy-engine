//! The layers of Gemma 4. Most of them see a window of the last tokens only, with heads of another size than the layers
//! that see everything. The last layers have no keys and values of their own and read those of an earlier layer. In the
//! small models every layer also gets a vector of its own for each token (per-layer embeddings).
//!
//! Follows llama.cpp at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f (src/models/gemma4.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::cpu::attention::{Attention, Cache, KvType};
use crate::cpu::math::{self, Act};
use crate::error::{Code, Error, Result};
use crate::gguf::{Gguf, Value};
use crate::known;
use crate::model::{checked, rope_frequencies, Job, Mat, RopeScaling, RopeStyle, Src, Turns, Worker, MAX_SIZE};
use crate::quant::dequantize_row;
use crate::windows::{self, Windows};
use std::sync::atomic::{AtomicBool, Ordering};

fn corrupt(what: impl Into<String>) -> Error {
    Error::new(Code::GgufCorrupt, what)
}

fn unsupported(what: impl Into<String>) -> Error {
    Error::new(Code::UnsupportedArch, what)
}

/// Every setting that is read here or in `Meta::from_gguf`. Those that ask for more than this version can do are refused
/// by their values.
const SETTINGS: [&str; 26] = [
    "vocab_size",
    "context_length",
    "block_count",
    "embedding_length",
    "embedding_length_per_layer_input",
    "feed_forward_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.key_length_swa",
    "attention.value_length",
    "attention.value_length_swa",
    "attention.layer_norm_rms_epsilon",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "attention.shared_kv_layers",
    "attention.causal",
    "rope.dimension_count",
    "rope.dimension_count_swa",
    "rope.freq_base",
    "rope.freq_base_swa",
    "rope.scaling.type",
    "rope.scaling.factor",
    "final_logit_softcapping",
    "expert_count",
    "nextn_predict_layers",
];

/// Sizes of one layer.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Shape {
    /// Sees the window only.
    local: bool,
    kv_heads: usize,
    head_dim: usize,
    n_ff: usize,
    /// The layer whose keys and values it reads, which can be itself.
    source: usize,
}

pub(crate) struct Plan {
    layers: Vec<Shape>,
    /// Tokens that a local layer sees, the current one included.
    window: usize,
    local_base: f32,
    local_rot: usize,
    /// Length of the vector that each layer gets for a token, or 0.
    per_layer: usize,
    /// Bends the scores of the tokens towards plus and minus this value.
    pub final_softcap: f32,
}

impl Plan {
    pub fn from_gguf(g: &Gguf, n_layer: usize, n_embd: usize, n_head: usize) -> Result<Plan> {
        let key = |s: &str| format!("gemma4.{s}");
        let size = |s: &str, v: Option<u64>| {
            let v = v.ok_or_else(|| corrupt(format!("{} is missing or invalid", key(s))))?;
            checked(&key(s), v, MAX_SIZE, Code::GgufCorrupt)
        };
        let need = |s: &str| size(s, g.get_u64(&key(s)));
        let or = |s: &str, other: usize| if g.get(&key(s)).is_some() { need(s) } else { Ok(other) };
        // One value for all layers or one for each.
        let each = |s: &str| match g.get(&key(s)) {
            Some(Value::Arr(a)) if a.len() == n_layer => a.iter().map(|v| size(s, v.as_u64())).collect(),
            Some(Value::Arr(a)) => Err(corrupt(format!("{} has {} entries for {n_layer} layers", key(s), a.len()))),
            _ => need(s).map(|v| vec![v; n_layer]),
        };
        if g.get_u64(&key("expert_count")).unwrap_or(0) > 0 {
            return Err(unsupported("Gemma 4 with a mixture of experts is not supported"));
        }
        if g.get_u64(&key("nextn_predict_layers")).unwrap_or(0) > 0 {
            return Err(unsupported("Gemma 4 with layers that guess ahead is not supported"));
        }
        if g.get(&key("attention.causal")).and_then(Value::as_bool) == Some(false) {
            return Err(unsupported("Gemma 4 with attention to later tokens is not supported"));
        }
        let pattern = key("attention.sliding_window_pattern");
        let local: Option<Vec<bool>> = g.get(&pattern).and_then(Value::as_arr).and_then(|a| a.iter().map(Value::as_bool).collect());
        let local = local.filter(|l| l.len() == n_layer).ok_or_else(|| corrupt(format!("{pattern} is missing or invalid")))?;

        let head_dim = or("attention.key_length", n_embd / n_head)?;
        let local_dim = need("attention.key_length_swa")?;
        if or("attention.value_length", n_embd / n_head)? != head_dim || need("attention.value_length_swa")? != local_dim {
            return Err(unsupported("Gemma 4 with keys and values of different lengths is not supported"));
        }
        let local_rot = or("rope.dimension_count_swa", or("rope.dimension_count", head_dim)?)?;
        if local_rot > local_dim || local_rot % 2 != 0 {
            return Err(corrupt("invalid rope dimension count of the layers with a window"));
        }
        let (kv_heads, n_ff) = (each("attention.head_count_kv")?, each("feed_forward_length")?);
        if kv_heads.iter().any(|kv| n_head % kv != 0) {
            return Err(corrupt("inconsistent attention head counts"));
        }

        let shared = g.get_u64(&key("attention.shared_kv_layers")).unwrap_or(0);
        let own = n_layer.checked_sub(usize::try_from(shared).unwrap_or(usize::MAX)).filter(|own| shared == 0 || *own >= 2);
        let own = own.ok_or_else(|| corrupt(format!("{shared} of {n_layer} layers share the keys and values of others")))?;
        let layers: Vec<Shape> = (0..n_layer)
            .map(|i| Shape {
                local: local[i],
                kv_heads: kv_heads[i],
                head_dim: if local[i] { local_dim } else { head_dim },
                n_ff: n_ff[i],
                source: if i < own { i } else { own - if local[i] { 2 } else { 1 } },
            })
            .collect();
        // The last two layers with keys and values have to be one of each kind.
        if layers.iter().any(|l| (l.local, l.kv_heads) != (layers[l.source].local, layers[l.source].kv_heads)) {
            return Err(corrupt("a layer shares the keys and values of a layer of another kind"));
        }
        let per_layer = match g.get_u64(&key("embedding_length_per_layer_input")) {
            Some(0) => 0,
            _ => need("embedding_length_per_layer_input")?,
        };
        let plan = Plan {
            layers,
            window: need("attention.sliding_window")?,
            local_base: g.get_f64(&key("rope.freq_base_swa")).unwrap_or(10000.0) as f32,
            local_rot,
            per_layer,
            final_softcap: g.get_f64(&key("final_logit_softcapping")).unwrap_or(30.0) as f32,
        };
        known::settings(g, "gemma4", &SETTINGS)?;
        // These are for other types, and the loader would read them here too.
        known::without(g, &["rope_factors_long.weight", "rope_factors_short.weight"])?;
        Ok(plan)
    }

    /// The largest feed-forward block.
    pub fn n_ff(&self) -> usize {
        self.layers.iter().map(|l| l.n_ff).max().unwrap_or(0)
    }
}

/// The keys and values of a layer that has its own.
struct Own {
    k: Mat,
    /// Without it, the keys are the values too.
    v: Option<Mat>,
    k_norm: Vec<f32>,
}

/// What brings the vector of a layer into the text.
struct Extra {
    gate: Mat,
    proj: Mat,
    norm: Vec<f32>,
}

struct Layer {
    shape: Shape,
    attn_norm: Vec<f32>,
    q: Mat,
    q_norm: Vec<f32>,
    own: Option<Own>,
    out: Mat,
    attn_post_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    /// Gate, up and down.
    ffn: [Mat; 3],
    ffn_post_norm: Vec<f32>,
    extra: Option<Extra>,
    /// Factor on the text after the layer.
    scale: f32,
}

/// Where the vectors of the layers come from: a table by token, and the embedding of the token.
struct PerLayer {
    dim: usize,
    table: Mat,
    proj: Mat,
    norm: Vec<f32>,
}

impl PerLayer {
    /// The vectors of all layers for each token. `x` holds the embeddings.
    fn vectors(&self, w: &mut Worker, toks: &[u32], x: &[f32], eps: f32) -> Vec<f32> {
        let all = self.table.cols;
        let mut out = vec![0f32; toks.len() * all];
        w.mul(vec![Job { mat: &self.proj, x, out: &mut out }]);
        // The projection is also divided by the root of the length of an embedding, which the norm undoes, but for its epsilon.
        let eps = eps * self.proj.cols as f32;
        let from_table = (self.dim as f32).sqrt() * std::f32::consts::FRAC_1_SQRT_2;
        w.tokens(&mut out, all, |cpu, t, out| {
            out.chunks_exact_mut(self.dim).for_each(|v| math::rmsnorm(cpu, v, &self.norm, eps));
            let mut row = vec![0f32; all];
            dequantize_row(self.table.ty, self.table.row(toks[t] as usize), &mut row);
            math::add_scaled(cpu, out, &row, from_table);
        });
        out
    }
}

pub(crate) struct Gemma4 {
    layers: Vec<Layer>,
    per_layer: Option<PerLayer>,
    window: usize,
    /// How fast the pairs of a head turn in the layers that see everything, and in the local ones.
    freqs: [Vec<f32>; 2],
}

/// The tokens that one call reads.
pub(crate) struct Batch<'a> {
    pub toks: &'a [u32],
    /// Position of the first.
    pub pos: usize,
    /// Whether the caller wants scores after every token and not only after the last.
    pub all: bool,
    pub eps: f32,
}

impl Gemma4 {
    /// Loads the layers of a model whose text has `n_embd` values per token. `freqs` are the turns of the layers that see
    /// everything. `place` puts a matrix where its products are computed.
    pub fn load(
        src: &Src,
        plan: &Plan,
        [n_embd, n_head, n_vocab]: [usize; 3],
        freqs: impl Fn(&[f32]) -> Vec<f32>,
        place: impl Fn(Mat) -> Mat,
    ) -> Result<Gemma4> {
        let mat = |name: &str, cols, rows| src.mat(name, cols, rows).map(&place);
        let per_layer = match plan.per_layer {
            0 => None,
            dim => {
                let all = dim * plan.layers.len();
                // Only a few rows are read, and on the CPU.
                let table = src.mat("per_layer_token_embd.weight", all, n_vocab)?;
                let mut norm = src.f32_tensor("per_layer_proj_norm.weight", dim)?;
                norm.iter_mut().for_each(|v| *v *= std::f32::consts::FRAC_1_SQRT_2);
                Some(PerLayer { dim, table, proj: mat("per_layer_model_proj.weight", n_embd, all)?, norm })
            }
        };
        let layer = |(i, shape): (usize, &Shape)| {
            let b = |s: &str| format!("blk.{i}.{s}.weight");
            let mat = |name: &str, cols, rows| mat(&b(name), cols, rows);
            let norm = |name: &str| src.f32_tensor(&b(name), n_embd);
            let Shape { kv_heads, head_dim, n_ff, source, .. } = *shape;
            let own = || -> Result<Own> {
                Ok(Own {
                    k: mat("attn_k", n_embd, kv_heads * head_dim)?,
                    v: src.has(&b("attn_v")).then(|| mat("attn_v", n_embd, kv_heads * head_dim)).transpose()?,
                    k_norm: src.f32_tensor(&b("attn_k_norm"), head_dim)?,
                })
            };
            let extra = || -> Result<Extra> {
                Ok(Extra {
                    gate: mat("inp_gate", n_embd, plan.per_layer)?,
                    proj: mat("proj", plan.per_layer, n_embd)?,
                    norm: norm("post_norm")?,
                })
            };
            if source != i {
                // A file can still hold keys and values for the layers that share others.
                ["attn_k", "attn_v", "attn_k_norm"].iter().for_each(|s| src.skip(&b(s)));
            }
            Ok(Layer {
                attn_norm: norm("attn_norm")?,
                q: mat("attn_q", n_embd, n_head * head_dim)?,
                q_norm: src.f32_tensor(&b("attn_q_norm"), head_dim)?,
                own: (source == i).then(own).transpose()?,
                out: mat("attn_output", n_head * head_dim, n_embd)?,
                attn_post_norm: norm("post_attention_norm")?,
                ffn_norm: norm("ffn_norm")?,
                ffn: [mat("ffn_gate", n_embd, n_ff)?, mat("ffn_up", n_embd, n_ff)?, mat("ffn_down", n_ff, n_embd)?],
                ffn_post_norm: norm("post_ffw_norm")?,
                extra: (plan.per_layer > 0).then(extra).transpose()?,
                scale: match src.has(&b("layer_output_scale")) {
                    true => src.f32_tensor(&b("layer_output_scale"), 1)?[0],
                    false => 1.0,
                },
                shape: shape.clone(),
            })
        };
        let global = match plan.layers.iter().find(|l| !l.local) {
            Some(l) => freqs(&src.f32_tensor("rope_freqs.weight", l.head_dim / 2)?),
            None => Vec::new(),
        };
        let local = rope_frequencies(plan.local_base, plan.local_rot, None, RopeScaling::None).0;
        Ok(Gemma4 {
            layers: plan.layers.iter().enumerate().map(layer).collect::<Result<_>>()?,
            per_layer,
            window: plan.window,
            freqs: [global, local],
        })
    }

    /// Room for the keys and values of `rows` tokens, and in layers with a window for those that `windows` asks for. Layers
    /// that share those of others get none.
    pub fn caches(&self, kind: KvType, rows: usize, windows: Option<&Windows>) -> Vec<Cache> {
        let cache = |l: &Layer| {
            let kind = if l.shape.head_dim % 32 == 0 { kind } else { KvType::F16 };
            match windows.filter(|_| l.shape.local && l.own.is_some()) {
                Some(w) => Cache::wrapping(kind, w.rows(), l.shape.kv_heads, l.shape.head_dim),
                None => Cache::new(kind, if l.own.is_some() { rows } else { 0 }, l.shape.kv_heads, l.shape.head_dim),
            }
        };
        self.layers.iter().map(cache).collect()
    }

    /// What the layers with a window keep of a text of up to `n_ctx` tokens, if that isn't all of it.
    pub fn windows(&self, n_ctx: usize) -> Option<Windows> {
        self.layers.iter().any(|l| l.shape.local && l.own.is_some()).then(|| Windows::new(self.window, n_ctx))?
    }

    /// Bytes of a row in the caches of all layers with a window, or in those of all others (f16).
    fn row_bytes(&self, local: bool) -> u64 {
        let layers = self.layers.iter().filter(|l| l.own.is_some() && l.shape.local == local);
        layers.map(|l| 4 * (l.shape.kv_heads * l.shape.head_dim) as u64).sum()
    }

    /// Cache bytes for each token of a text of up to `n_ctx` tokens, and those that it needs whatever its length: the
    /// caches of the layers with a window and the copies of them (f16).
    pub fn cache_bytes(&self, n_ctx: usize) -> (u64, u64) {
        let (all, some) = (self.row_bytes(false), self.row_bytes(true));
        match windows::wraps(self.window, n_ctx) {
            true => (all, some * windows::rows_in_all(self.window) as u64),
            false => (all + some, 0),
        }
    }

    /// Bytes of the table that gives each layer its vectors. A token needs one row of it.
    pub fn table_bytes(&self) -> u64 {
        self.per_layer.as_ref().map_or(0, |p| p.table.bytes())
    }

    /// Runs the layers over `x`, the embeddings of the tokens, and returns the text after the last layer. Unless the
    /// batch asks for `all`, that can be the last token alone.
    pub fn forward(&self, w: &mut Worker, batch: &Batch, mut x: Vec<f32>, caches: &mut [Cache], cancel: &AtomicBool) -> Result<Vec<f32>> {
        let (mut pos, mut n, eps) = (batch.pos, batch.toks.len(), batch.eps);
        let d = x.len() / n;
        let mut vectors = self.per_layer.as_ref().map(|p| p.vectors(w, batch.toks, &x, eps)).unwrap_or_default();
        let turn = |pos, n| self.freqs.each_ref().map(|f| Turns::new(pos, n, f, 1.0, RopeStyle::Neox));
        let mut turns = turn(pos, n);
        for (i, l) in self.layers.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(Error::new(Code::Cancelled, "cancelled"));
            }
            // From here on no layer keeps anything for later tokens, so only those whose scores count go on.
            if !batch.all && n > 1 && self.layers[i..].iter().all(|l| l.own.is_none()) {
                x.drain(..(n - 1) * d);
                vectors.drain(..vectors.len() / n * (n - 1));
                (pos, n) = (pos + n - 1, 1);
                turns = turn(pos, n);
            }
            let y = self.attend(w, l, &x, pos, i, &turns[l.shape.local as usize], caches, eps);
            add(w, &mut x, y, &l.attn_post_norm, eps);

            let xn = normed(w, x.clone(), &l.ffn_norm, eps);
            let mut y = vec![0f32; n * d];
            let [gate, up, down] = &l.ffn;
            w.feed_forward(Act::Gelu, vec![([gate, up, down], &xn, &mut y)]);
            add(w, &mut x, y, &l.ffn_post_norm, eps);

            if let Some(e) = &l.extra {
                let (dim, all) = (e.gate.rows, vectors.len() / n);
                let (mut g, mut y) = (vec![0f32; n * dim], vec![0f32; n * d]);
                w.mul(vec![Job { mat: &e.gate, x: &x, out: &mut g }]);
                w.tokens(&mut g, dim, |cpu, t, g| math::gated_act(cpu, g, &vectors[t * all + i * dim..][..dim], Act::Gelu));
                w.mul(vec![Job { mat: &e.proj, x: &g, out: &mut y }]);
                add(w, &mut x, y, &e.norm, eps);
            }
            if l.scale != 1.0 {
                x.iter_mut().for_each(|v| *v *= l.scale);
            }
        }
        Ok(x)
    }

    /// The attention of layer `i` over the text up to each token of `x`, the first at position `pos`.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        w: &mut Worker,
        l: &Layer,
        x: &[f32],
        pos: usize,
        i: usize,
        turns: &Turns,
        caches: &mut [Cache],
        eps: f32,
    ) -> Vec<f32> {
        let xn = normed(w, x.to_vec(), &l.attn_norm, eps);
        let n = x.len() / l.q.cols;
        let hd = l.shape.head_dim;
        let kvd = l.shape.kv_heads * hd;
        let heads = |w: &Worker, rows: &mut [f32], dim: usize, norm: &[f32], turned: bool| {
            w.tokens(rows, dim, |cpu, t, row| {
                for head in row.chunks_exact_mut(hd) {
                    math::rmsnorm(cpu, head, norm, eps);
                    if turned {
                        turns.turn(cpu, t, head);
                    }
                }
            });
        };
        let mut q = vec![0f32; n * l.q.rows];
        let mut jobs = vec![Job { mat: &l.q, x: &xn, out: &mut q }];
        if let Some(own) = &l.own {
            let (mut k, mut v) = (vec![0f32; n * kvd], vec![0f32; n * kvd]);
            jobs.push(Job { mat: &own.k, x: &xn, out: &mut k });
            if let Some(mat) = &own.v {
                jobs.push(Job { mat, x: &xn, out: &mut v });
            }
            w.mul(jobs);
            if own.v.is_none() {
                v.copy_from_slice(&k);
            }
            heads(w, &mut k, kvd, &own.k_norm, true);
            heads(w, &mut v, kvd, &vec![1.0; hd], false);
            caches[i].store(w.cpu(), w.pool, pos, &k, &v);
        } else {
            w.mul(jobs);
        }
        heads(w, &mut q, l.q.rows, &l.q_norm, true);
        let how = Attention {
            cache: &caches[l.shape.source],
            heads: l.q.rows / hd,
            scale: 1.0,
            softcap: 0.0,
            window: if l.shape.local { self.window } else { usize::MAX },
            sinks: None,
            sees: None,
        };
        let mut seen = vec![0f32; q.len()];
        how.run(w.cpu(), w.pool, &q, pos, &mut seen);
        let mut out = vec![0f32; x.len()];
        w.mul(vec![Job { mat: &l.out, x: &seen, out: &mut out }]);
        out
    }
}

fn normed(w: &Worker, mut x: Vec<f32>, norm: &[f32], eps: f32) -> Vec<f32> {
    w.tokens(&mut x, norm.len(), |cpu, _, row| math::rmsnorm(cpu, row, norm, eps));
    x
}

/// `x += norm(y)`.
fn add(w: &Worker, x: &mut [f32], y: Vec<f32>, norm: &[f32], eps: f32) {
    let (d, y) = (norm.len(), normed(w, y, norm, eps));
    w.tokens(x, d, |cpu, t, x| math::add_scaled(cpu, x, &y[t * d..(t + 1) * d], 1.0));
}
