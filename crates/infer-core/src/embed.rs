//! Models that turn a text into one vector, on the CPU. So far the type `nomic-bert`: a BERT encoder with rotary positions
//! and gated feed-forward blocks. Follows llama.cpp's `src/models/bert.cpp`, and its pooling and normalisation (MIT).

use crate::cpu::attention::{Attention, Cache, KvType, BLOCK};
use crate::cpu::math;
use crate::cpu::matmul::PACK_FROM;
use crate::error::{Code, Error, Result};
use crate::gguf::{Gguf, Value};
use crate::known;
use crate::model::{rope_frequencies, Job, Mat, RopeScaling, Src, Worker};
use crate::quant::dequantize_row;
use crate::tokenizer::Tokenizer;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

const ARCH: &str = "nomic-bert";
/// Tokens computed together, unless one text has more. This only limits the memory: the vectors don't depend on it.
const BATCH: usize = 2048;

/// How the vectors of the tokens become one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pooling {
    Mean,
    /// The vector of the first token.
    First,
}

/// Factors and offsets of a layer norm.
struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct Layer {
    q: Mat,
    k: Mat,
    v: Mat,
    out: Mat,
    attn_norm: Norm,
    gate: Mat,
    up: Mat,
    down: Mat,
    ff_norm: Norm,
}

pub struct Embedder {
    pub tok: Tokenizer,
    pub name: String,
    dim: usize,
    heads: usize,
    max_tokens: usize,
    eps: f32,
    pooling: Pooling,
    /// Turns per position for each pair of a head.
    freqs: Vec<f32>,
    tokens: Mat,
    /// Added to every token: the vector for the first of two texts, the only kind there is here.
    kind: Option<Vec<f32>>,
    norm: Norm,
    layers: Vec<Layer>,
}

fn unsupported(what: impl std::fmt::Display) -> Error {
    Error::new(Code::UnsupportedArch, format!("this embedding model is not supported: {what}"))
}

/// What a file can set. The last six are only right with one value.
const SETTINGS: [&str; 14] = [
    "block_count",
    "context_length",
    "embedding_length",
    "feed_forward_length",
    "attention.head_count",
    "attention.layer_norm_epsilon",
    "pooling_type",
    "rope.freq_base",
    "attention.causal",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "rope.dimension_count",
    "rope.scaling.type",
];

fn norm(src: &Src, name: &str, n: usize) -> Result<Norm> {
    Ok(Norm { weight: src.f32_tensor(&format!("{name}.weight"), n)?, bias: src.f32_tensor(&format!("{name}.bias"), n)? })
}

impl Embedder {
    pub fn load(path: &Path) -> Result<Embedder> {
        let g = Gguf::open(path)?;
        let arch = g.get_str("general.architecture").unwrap_or_default();
        if arch != ARCH {
            return Err(Error::new(Code::UnsupportedArch, format!("'{arch}' is not a supported type of embedding model")));
        }
        known::settings(&g, ARCH, &SETTINGS)?;
        let key = |s: &str| format!("{ARCH}.{s}");
        let need = |s: &str| {
            let missing = || Error::new(Code::GgufCorrupt, format!("missing metadata {}", key(s)));
            g.get_u64(&key(s)).map(|v| v as usize).ok_or_else(missing)
        };
        let (dim, heads, ff) = (need("embedding_length")?, need("attention.head_count")?, need("feed_forward_length")?);
        let (blocks, max_tokens) = (need("block_count")?, need("context_length")?);
        let eps = g.get_f64(&key("attention.layer_norm_epsilon")).unwrap_or(f64::NAN) as f32;
        if heads == 0 || dim == 0 || dim % heads != 0 || dim / heads % 2 != 0 || ff == 0 || max_tokens == 0 || eps.is_nan() || eps < 0.0 {
            return Err(Error::new(Code::GgufCorrupt, "the sizes of the model make no sense"));
        }
        if blocks > g.tensors.len() {
            return Err(Error::new(Code::GgufCorrupt, format!("{blocks} layers but only {} tensors", g.tensors.len())));
        }
        let head_dim = dim / heads;
        for (name, usual) in [
            ("attention.head_count_kv", heads),
            ("attention.key_length", head_dim),
            ("attention.value_length", head_dim),
            ("rope.dimension_count", head_dim),
        ] {
            if let Some(v) = g.get_u64(&key(name)).filter(|v| *v != usual as u64) {
                return Err(unsupported(format!("{name} is {v}")));
            }
        }
        if g.get_str(&key("rope.scaling.type")).is_some_and(|s| s != "none") {
            return Err(unsupported("it stretches positions"));
        }
        if g.get(&key("attention.causal")).and_then(Value::as_bool) != Some(false) {
            return Err(unsupported("its tokens don't see those after them"));
        }
        let pooling = match g.get_u64(&key("pooling_type")) {
            Some(1) => Pooling::Mean,
            Some(2) => Pooling::First,
            other => return Err(unsupported(format!("its pooling type is {other:?}"))),
        };
        let base = g.get_f64(&key("rope.freq_base")).unwrap_or(10000.0) as f32;

        let tok = Tokenizer::from_gguf(&g)?;
        let name = g.get_str("general.name").unwrap_or(ARCH).to_string();
        let kinds = g.get_u64("tokenizer.ggml.token_type_count").unwrap_or(0) as usize;
        // Queries, keys and values are in one matrix or in three.
        let joined = |i: usize| g.tensor(&format!("blk.{i}.attn_qkv.weight")).is_some();
        known::weights(&g, |layer, name| match (layer, name) {
            (None, "token_embd.weight" | "token_types.weight" | "token_embd_norm.weight" | "token_embd_norm.bias") => true,
            (Some(i), "attn_qkv.weight") => i < blocks,
            (Some(i), "attn_q.weight" | "attn_k.weight" | "attn_v.weight") => i < blocks && !joined(i),
            (Some(i), "attn_output.weight" | "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight") => i < blocks,
            (Some(i), "attn_output_norm.weight" | "attn_output_norm.bias" | "layer_output_norm.weight" | "layer_output_norm.bias") => {
                i < blocks
            }
            _ => false,
        })?;
        let src = Src::Gguf(g);
        // Now `dim` is known to fit in the file. Before this, a damaged one could ask for any amount of memory.
        let tokens = src.mat("token_embd.weight", dim, tok.n_vocab())?;
        let (freqs, _) = rope_frequencies(base, head_dim, None, RopeScaling::None);
        let kind = if src.has("token_types.weight") {
            let all = src.mat("token_types.weight", dim, kinds)?;
            if kinds == 0 {
                return Err(Error::new(Code::GgufCorrupt, "the model has no token types"));
            }
            let mut first = vec![0.0; dim];
            dequantize_row(all.ty, all.row(0), &mut first);
            Some(first)
        } else {
            None
        };
        let mut layers = Vec::with_capacity(blocks);
        for i in 0..blocks {
            let name = |s: &str| format!("blk.{i}.{s}");
            let [q, k, v] = if src.has(&name("attn_qkv.weight")) {
                let all = src.mat(&name("attn_qkv.weight"), dim, 3 * dim)?;
                [0, 1, 2].map(|part| all.sub(part * dim, dim))
            } else {
                let one = |s: &str| src.mat(&name(s), dim, dim);
                [one("attn_q.weight")?, one("attn_k.weight")?, one("attn_v.weight")?]
            };
            layers.push(Layer {
                q,
                k,
                v,
                out: src.mat(&name("attn_output.weight"), dim, dim)?,
                attn_norm: norm(&src, &name("attn_output_norm"), dim)?,
                gate: src.mat(&name("ffn_gate.weight"), dim, ff)?,
                up: src.mat(&name("ffn_up.weight"), dim, ff)?,
                down: src.mat(&name("ffn_down.weight"), ff, dim)?,
                ff_norm: norm(&src, &name("layer_output_norm"), dim)?,
            });
        }
        let norm = norm(&src, "token_embd_norm", dim)?;
        Ok(Embedder { tok, name, dim, heads, max_tokens, eps, pooling, freqs, tokens, kind, norm, layers })
    }

    /// Values in a vector.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// How the vectors of the tokens become one, by llama.cpp's name for it.
    pub fn pooling(&self) -> &'static str {
        match self.pooling {
            Pooling::Mean => "mean",
            Pooling::First => "cls",
        }
    }

    /// The most tokens a text can have.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// The tokens of a text as `embed` needs them. Even an empty text has two.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.tok.encode(text, true, true)
    }

    /// Whether `embed` can take these texts.
    pub fn check(&self, texts: &[Vec<u32>]) -> Result<()> {
        for (i, text) in texts.iter().enumerate() {
            if text.is_empty() {
                return Err(Error::new(Code::Invalid, format!("text {i} has no tokens")));
            }
            if text.len() > self.max_tokens {
                let (n, most) = (text.len(), self.max_tokens);
                return Err(Error::new(Code::ContextOverflow, format!("text {i} has {n} tokens, and the model takes {most} at most")));
            }
            if let Some(id) = text.iter().find(|id| **id as usize >= self.tokens.rows) {
                return Err(Error::new(Code::Invalid, format!("token id {id} outside the vocabulary")));
            }
        }
        Ok(())
    }

    /// One vector of length 1 for each text, given as tokens. A vector has the same bits whichever texts come with it.
    pub fn embed(&self, texts: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        self.embed_until(texts, &AtomicBool::new(false))
    }

    /// Like `embed`, but gives up with `Code::Cancelled` once `cancel` is set. It looks after every 2,048 tokens or so.
    pub fn embed_until(&self, texts: &[Vec<u32>], cancel: &AtomicBool) -> Result<Vec<Vec<f32>>> {
        self.check(texts)?;
        let mut out = Vec::with_capacity(texts.len());
        let mut w = Worker::new();
        let mut rest = texts;
        while !rest.is_empty() {
            if cancel.load(Ordering::Relaxed) {
                return Err(Error::new(Code::Cancelled, "cancelled"));
            }
            let mut size = 0;
            let fits = |text: &&Vec<u32>| {
                size += text.len();
                size <= BATCH
            };
            let (batch, after) = rest.split_at(rest.iter().take_while(fits).count().max(1));
            rest = after;
            let mut batch: Vec<&[u32]> = batch.iter().map(Vec::as_slice).collect();
            let wanted = batch.len();
            // Very few tokens would be added up in another order than many.
            while batch.iter().map(|text| text.len()).sum::<usize>() < PACK_FROM {
                batch.push(batch[0]);
            }
            let vectors = self.forward(&mut w, &batch);
            out.extend(vectors.into_iter().take(wanted));
        }
        if out.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::new(Code::Backend, "the model computed values that are not numbers"));
        }
        Ok(out)
    }

    fn forward(&self, w: &mut Worker, texts: &[&[u32]]) -> Vec<Vec<f32>> {
        let (d, head_dim) = (self.dim, self.dim / self.heads);
        // The text and the position of every token, and the rows of each text in the cache.
        let mut places: Vec<(usize, usize)> = Vec::new();
        let mut rows: Vec<Range<usize>> = Vec::with_capacity(texts.len());
        for (i, text) in texts.iter().enumerate() {
            places.extend((0..text.len()).map(|position| (i, position)));
            let start = rows.last().map_or(0, |r| r.end.next_multiple_of(BLOCK));
            rows.push(start..start + text.len());
        }
        let n = places.len();
        let longest = texts.iter().map(|text| text.len()).max().unwrap_or(0);
        let angles = (0..longest).flat_map(|position| self.freqs.iter().map(move |f| (position as f32 * f).sin_cos()));
        let (sin, cos): (Vec<f32>, Vec<f32>) = angles.unzip();

        let ids: Vec<u32> = texts.concat();
        let mut x = vec![0f32; n * d];
        w.tokens(&mut x, d, |cpu, t, x| {
            dequantize_row(self.tokens.ty, self.tokens.row(ids[t] as usize), x);
            if let Some(kind) = &self.kind {
                math::add_scaled(cpu, x, kind, 1.0);
            }
            self.normalise(cpu, x, &self.norm);
        });
        let mut cache = Cache::new(KvType::F16, rows.last().map_or(0, |r| r.end), self.heads, head_dim);
        let [mut q, mut k, mut v, mut y] = [(); 4].map(|_| vec![0f32; n * d]);
        for l in &self.layers {
            w.mul(vec![
                Job { mat: &l.q, x: &x, out: &mut q },
                Job { mat: &l.k, x: &x, out: &mut k },
                Job { mat: &l.v, x: &x, out: &mut v },
            ]);
            for heads in [&mut q, &mut k] {
                w.tokens(heads, d, |cpu, t, heads| {
                    let of = places[t].1 * self.freqs.len()..(places[t].1 + 1) * self.freqs.len();
                    heads.chunks_exact_mut(head_dim).for_each(|head| math::rotate(cpu, head, &cos[of.clone()], &sin[of.clone()], true));
                });
            }
            let mut from = 0;
            for r in &rows {
                let of = from * d..(from + r.len()) * d;
                cache.store(w.cpu(), w.pool, r.start, &k[of.clone()], &v[of]);
                from += r.len();
            }
            let scale = 1.0 / (head_dim as f32).sqrt();
            let how = Attention { cache: &cache, heads: self.heads, scale, softcap: 0.0, window: usize::MAX, sinks: None, sees: None };
            how.run_over(w.cpu(), w.pool, &q, |t| rows[places[t].0].clone(), &mut y);
            // `q` has served its purpose and has the right size.
            w.mul(vec![Job { mat: &l.out, x: &y, out: &mut q }]);
            self.add(w, &mut x, &q, &l.attn_norm);
            w.feed_forward(false, vec![([&l.gate, &l.up, &l.down], &x, &mut y)]);
            self.add(w, &mut x, &y, &l.ff_norm);
        }

        let mut from = 0;
        let one = |text: &&[u32]| {
            let own = &x[from * d..(from + text.len()) * d];
            from += text.len();
            self.pool(w, own)
        };
        texts.iter().map(one).collect()
    }

    fn normalise(&self, cpu: crate::cpu::Cpu, x: &mut [f32], norm: &Norm) {
        math::layernorm(cpu, x, &norm.weight, &norm.bias, self.eps);
    }

    /// `x = norm(x + y)`.
    fn add(&self, w: &Worker, x: &mut [f32], y: &[f32], norm: &Norm) {
        w.tokens(x, self.dim, |cpu, t, x| {
            math::add_scaled(cpu, x, &y[t * self.dim..(t + 1) * self.dim], 1.0);
            self.normalise(cpu, x, norm);
        });
    }

    /// Makes one vector of length 1 from those of the tokens. One of zeros stays as it is.
    fn pool(&self, w: &Worker, tokens: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; self.dim];
        match self.pooling {
            Pooling::First => out.copy_from_slice(&tokens[..self.dim]),
            Pooling::Mean => {
                let share = self.dim as f32 / tokens.len() as f32;
                tokens.chunks_exact(self.dim).for_each(|token| math::add_scaled(w.cpu(), &mut out, token, share));
            }
        }
        let length = out.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
        let factor = if length > 0.0 { (1.0 / length) as f32 } else { 0.0 };
        out.iter_mut().for_each(|v| *v *= factor);
        out
    }
}
