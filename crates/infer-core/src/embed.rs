//! Models that turn a text into one vector, on the CPU: BERT encoders with rotary positions and gated feed-forward blocks.
//! The type `nomic-bert` is here, and what `modern-bert` has of its own in `modern_bert.rs`. Follows llama.cpp's
//! `src/models/bert.cpp`, and its pooling and normalisation (MIT).

use crate::cpu::attention::{self, Attention, Cache, KvType};
use crate::cpu::math::{self, Act};
use crate::cpu::matmul::PACK_FROM;
use crate::error::{Code, Error, Result};
use crate::gguf::{Gguf, Value};
use crate::known::{self, Settings};
use crate::model::{rope_frequencies, Job, Mat, RopeScaling, Src, Worker};
use crate::modern_bert::{self, Plan};
use crate::quant::dequantize_row;
use crate::tokenizer::Tokenizer;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

const NOMIC: &str = "nomic-bert";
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
pub(crate) struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn new(src: &Src, name: &str, n: usize) -> Result<Norm> {
        Ok(Norm { weight: src.f32_tensor(&format!("{name}.weight"), n)?, bias: src.f32_tensor(&format!("{name}.bias"), n)? })
    }

    pub fn without_offsets(src: &Src, weight: &str, n: usize) -> Result<Norm> {
        Ok(Norm { weight: src.f32_tensor(weight, n)?, bias: vec![0.0; n] })
    }
}

/// The attention and then the feed-forward block. What each computes is added to its input.
pub(crate) struct Layer {
    /// For queries, keys and values.
    pub qkv: [Mat; 3],
    pub out: Mat,
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
    /// Norms in front of the two, which what they are added to doesn't get.
    pub before: [Option<Norm>; 2],
    /// Norms after each addition.
    pub after: [Option<Norm>; 2],
    /// How many tokens a token sees to both sides. Without a number it sees the whole text.
    pub reach: Option<usize>,
}

pub struct Embedder {
    pub tok: Tokenizer,
    pub name: String,
    dim: usize,
    heads: usize,
    max_tokens: usize,
    eps: f32,
    pooling: Pooling,
    act: Act,
    /// Turns per position for each pair of a head, in the layers that see the whole text and in the others.
    freqs: [Vec<f32>; 2],
    tokens: Mat,
    /// Added to every token: the vector for the first of two texts, the only kind there is here.
    kind: Option<Vec<f32>>,
    norm: Norm,
    layers: Vec<Layer>,
    last_norm: Option<Norm>,
}

pub(crate) fn unsupported(what: impl std::fmt::Display) -> Error {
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

fn nomic_layer(src: &Src, i: usize, dim: usize, ff: usize) -> Result<Layer> {
    let name = |s: &str| format!("blk.{i}.{s}");
    // Queries, keys and values are in one matrix or in three.
    let qkv = if src.has(&name("attn_qkv.weight")) {
        let all = src.mat(&name("attn_qkv.weight"), dim, 3 * dim)?;
        [0, 1, 2].map(|part| all.sub(part * dim, dim))
    } else {
        let one = |s: &str| src.mat(&name(s), dim, dim);
        [one("attn_q.weight")?, one("attn_k.weight")?, one("attn_v.weight")?]
    };
    Ok(Layer {
        qkv,
        out: src.mat(&name("attn_output.weight"), dim, dim)?,
        gate: src.mat(&name("ffn_gate.weight"), dim, ff)?,
        up: src.mat(&name("ffn_up.weight"), dim, ff)?,
        down: src.mat(&name("ffn_down.weight"), ff, dim)?,
        before: [None, None],
        after: [Some(Norm::new(src, &name("attn_output_norm"), dim)?), Some(Norm::new(src, &name("layer_output_norm"), dim)?)],
        reach: None,
    })
}

impl Embedder {
    pub fn load(path: &Path) -> Result<Embedder> {
        let g = Gguf::open_with_weights(path)?;
        let arch = g.get_str("general.architecture").unwrap_or_default().to_string();
        let more: &[&str] = match &arch[..] {
            NOMIC => &[],
            modern_bert::ARCH => &modern_bert::SETTINGS,
            _ => return Err(Error::new(Code::UnsupportedArch, format!("unsupported embedding model architecture: '{arch}'"))),
        };
        known::settings(&g, &arch, &[&SETTINGS, more].concat())?;
        known::plain_weights(&g)?;
        let key = |s: &str| format!("{arch}.{s}");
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
        let s = Settings { g: &g, arch: &arch };
        let base = s.or("rope.freq_base", 10000.0, Settings::number)?;
        let modern = if arch == modern_bert::ARCH { Some(Plan::read(&s, blocks)?) } else { None };

        let tok = Tokenizer::from_gguf(&g)?;
        let name = g.get_str("general.name").unwrap_or(&arch).to_string();
        let kinds = g.get_u64("tokenizer.ggml.token_type_count").unwrap_or(0) as usize;
        // Brings the weights into memory, and tells `loading::share` how far that is.
        let reading = g.read_ahead(|_| true, crate::hardware::ram_available());
        let src = Src::Gguf(g);
        // Now `dim` is known to fit in the file. Before this, a damaged one could ask for any amount of memory.
        let tokens = src.mat("token_embd.weight", dim, tok.n_vocab())?;
        let freqs = |base| rope_frequencies(base, head_dim, None, RopeScaling::None).0;
        let kind = if modern.is_none() && src.has("token_types.weight") {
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
            layers.push(match &modern {
                Some(plan) => plan.layer(&src, i, dim, ff)?,
                None => nomic_layer(&src, i, dim, ff)?,
            });
        }
        let (norm, last_norm, act, near_base) = match &modern {
            Some(plan) => {
                let norm = |name| Norm::without_offsets(&src, name, dim);
                (norm("token_embd_norm.weight")?, Some(norm("output_norm.weight")?), plan.act, plan.near_base)
            }
            None => (Norm::new(&src, "token_embd_norm", dim)?, None, Act::Silu, base),
        };
        known::weights(&src, blocks)?;
        if let Some(reading) = reading {
            reading.finish();
        }
        let freqs = [freqs(base), freqs(near_base)];
        Ok(Embedder { tok, name, dim, heads, max_tokens, eps, pooling, act, freqs, tokens, kind, norm, layers, last_norm })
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

    /// Like `embed`, but gives up with `Code::Cancelled` once `cancel` is set. It looks within a text
    /// too, as a long one can take hours.
    pub fn embed_until(&self, texts: &[Vec<u32>], cancel: &AtomicBool) -> Result<Vec<Vec<f32>>> {
        self.check(texts)?;
        let mut out = Vec::with_capacity(texts.len());
        let mut w = Worker::new();
        let mut rest = texts;
        while !rest.is_empty() {
            let mut size = 0;
            let fits = |text: &&Vec<u32>| {
                size += text.len();
                size <= BATCH
            };
            let (batch, after) = rest.split_at(rest.iter().take_while(fits).count().max(1));
            if batch[0].len() > BATCH {
                self.has_room(batch[0].len())?;
            }
            rest = after;
            let mut batch: Vec<&[u32]> = batch.iter().map(Vec::as_slice).collect();
            let wanted = batch.len();
            // Very few tokens would be added up in another order than many.
            while batch.iter().map(|text| text.len()).sum::<usize>() < PACK_FROM {
                batch.push(batch[0]);
            }
            let vectors = self.forward(&mut w, &batch, cancel)?;
            out.extend(vectors.into_iter().take(wanted));
        }
        if out.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::new(Code::Backend, "the model computed values that are not numbers"));
        }
        Ok(out)
    }

    fn forward(&self, w: &mut Worker, texts: &[&[u32]], cancel: &AtomicBool) -> Result<Vec<Vec<f32>>> {
        let (d, head_dim) = (self.dim, self.dim / self.heads);
        // The text and the position of every token, and the rows of each text in the cache.
        let mut places: Vec<(usize, usize)> = Vec::new();
        let mut rows: Vec<Range<usize>> = Vec::with_capacity(texts.len());
        for (i, text) in texts.iter().enumerate() {
            places.extend((0..text.len()).map(|position| (i, position)));
            let start = rows.last().map_or(0, |r| attention::place(r.end, text.len()));
            rows.push(start..start + text.len());
        }
        let n = places.len();
        let longest = texts.iter().map(|text| text.len()).max().unwrap_or(0);
        let angles = self.freqs.each_ref().map(|freqs| {
            let angles = (0..longest).flat_map(|position| freqs.iter().map(move |f| (position as f32 * f).sin_cos()));
            angles.unzip::<f32, f32, Vec<f32>, Vec<f32>>()
        });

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
        let [mut q, mut k, mut v, mut y, mut room] = [(); 5].map(|_| vec![0f32; n * d]);
        for l in &self.layers {
            if cancel.load(Ordering::Relaxed) {
                return Err(Error::new(Code::Cancelled, "cancelled"));
            }
            let input = self.input(w, &x, &l.before[0], &mut room);
            let jobs = l.qkv.iter().zip([&mut q, &mut k, &mut v]).map(|(mat, out)| Job { mat, x: input, out });
            w.mul(jobs.collect());
            let (sin, cos) = &angles[l.reach.is_some() as usize];
            let pairs = head_dim / 2;
            for heads in [&mut q, &mut k] {
                w.tokens(heads, d, |cpu, t, heads| {
                    let of = places[t].1 * pairs..(places[t].1 + 1) * pairs;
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
            let sees = |t: usize| {
                let (text, position) = places[t];
                let Range { start, end } = rows[text].clone();
                // The attention takes nearly all the time of a long text. With nothing to see it is soon over.
                if cancel.load(Ordering::Relaxed) {
                    return start..start;
                }
                match l.reach {
                    Some(reach) => start + position.saturating_sub(reach)..end.min((start + position).saturating_add(reach + 1)),
                    None => start..end,
                }
            };
            how.run_over(w.cpu(), w.pool, &q, sees, &mut y);
            // `q` has served its purpose and has the right size.
            w.mul(vec![Job { mat: &l.out, x: &y, out: &mut q }]);
            self.add(w, &mut x, &q, &l.after[0]);
            let input = self.input(w, &x, &l.before[1], &mut room);
            w.feed_forward(self.act, vec![([&l.gate, &l.up, &l.down], input, &mut y)]);
            self.add(w, &mut x, &y, &l.after[1]);
        }
        // The last attention may have seen nothing.
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::new(Code::Cancelled, "cancelled"));
        }
        if let Some(norm) = &self.last_norm {
            w.tokens(&mut x, d, |cpu, _, x| self.normalise(cpu, x, norm));
        }

        let mut from = 0;
        let one = |text: &&[u32]| {
            let own = &x[from * d..(from + text.len()) * d];
            from += text.len();
            self.pool(w, own)
        };
        Ok(texts.iter().map(one).collect())
    }

    /// An error when there is too little memory for a text of `n` tokens, as a failed allocation would end the whole program.
    /// The most tokens that the file allows can be any number.
    fn has_room(&self, n: usize) -> Result<()> {
        let ff = self.layers.iter().map(|l| l.gate.rows).max().unwrap_or(0);
        // The six buffers of `forward`, keys and values as F16, sine and cosine for two kinds of layers, and in `Worker` the
        // two halves of the feed-forward block and a copy of the input of a matrix.
        let token = 6 * 4 * self.dim + 2 * 2 * self.dim + 2 * 4 * (self.dim / self.heads) + 2 * 4 * ff + 4 * self.dim.max(ff);
        let need = (n as u64).saturating_mul(token as u64);
        // 0 when the system doesn't say.
        let free = crate::hardware::ram_available();
        if free > 0 && need > free {
            let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
            let message = format!("a text of {n} tokens needs {:.1} GiB of memory, and {:.1} GiB are free", gib(need), gib(free));
            return Err(Error::new(Code::OutOfMemory, message));
        }
        Ok(())
    }

    fn normalise(&self, cpu: crate::cpu::Cpu, x: &mut [f32], norm: &Norm) {
        math::layernorm(cpu, x, &norm.weight, &norm.bias, self.eps);
    }

    /// What a block works on: `x` or its norm, which is written to `room`.
    fn input<'a>(&self, w: &Worker, x: &'a [f32], norm: &Option<Norm>, room: &'a mut [f32]) -> &'a [f32] {
        let Some(norm) = norm else { return x };
        w.tokens(room, self.dim, |cpu, t, room| {
            room.copy_from_slice(&x[t * self.dim..(t + 1) * self.dim]);
            self.normalise(cpu, room, norm);
        });
        room
    }

    /// `x = norm(x + y)`, or without the norm.
    fn add(&self, w: &Worker, x: &mut [f32], y: &[f32], norm: &Option<Norm>) {
        w.tokens(x, self.dim, |cpu, t, x| {
            math::add_scaled(cpu, x, &y[t * self.dim..(t + 1) * self.dim], 1.0);
            if let Some(norm) = norm {
                self.normalise(cpu, x, norm);
            }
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
