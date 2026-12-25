//! The layers of NemoChonk. The text runs through them in three parallel streams, of which each block reads a mix. Most
//! layers have linear attention, a few ordinary attention without any positions, and only some have a feed-forward
//! block, which can hold experts that work on a shorter vector.
//!
//! In a long text, an index picks the tokens that ordinary attention looks at (token_index.rs).
//!
//! Follows llama.cpp at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f (src/models/nemochonk.cpp, `build_moe_ffn` and
//! `build_relu_clamp` in src/llama-graph.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::block_index::Keys;
use crate::cpu::attention::{Attention, Cache, KvType};
use crate::cpu::math;
use crate::delta_net::{corrupt, sigmoid};
use crate::delta_product::{self, DeltaProduct};
use crate::error::{Code, Error, Result};
use crate::gguf::{Gguf, Value};
use crate::known;
use crate::memory::{Memory, Sizes};
use crate::model::{checked, note_experts, Job, Mat, Src, Worker, MAX_SIZE};
use crate::token_index::{self, Picks, TokenIndex};
use std::sync::atomic::{AtomicBool, Ordering};

/// Every setting that is read here or in `Meta::from_gguf`, and at the end two that change nothing, as no layer has
/// rotary positions.
const SETTINGS: [&str; 33] = [
    "vocab_size",
    "context_length",
    "block_count",
    "embedding_length",
    "feed_forward_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "attention.indexer.top_k",
    "nextn_predict_layers",
    "expert_count",
    "expert_used_count",
    "expert_shared_count",
    "expert_feed_forward_length",
    "expert_weights_scale",
    "expert_weights_norm",
    "expert_gating_func",
    "moe_latent_size",
    "router_bias_space",
    "hyper_connection.count",
    "ssm.conv_kernel",
    "ssm.group_count",
    "ssm.state_size",
    "ssm.time_step_rank",
    "ssm.inner_size",
    "ssm.decay_min",
    "attention.layer_norm_epsilon",
    "attention.indexer.head_count",
    "attention.indexer.key_length",
    "rope.freq_base",
    "rope.dimension_count",
];

const MODEL: [&str; 4] = ["token_embd.weight", "output.weight", "output_norm.weight", "hc_head_read.weight"];
const LAYER: [&str; 8] = [
    "attn_norm.weight",
    "hc_attn_read.weight",
    "hc_attn_write.weight",
    "hc_attn_mix.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
];
const LINEAR: [&str; 7] =
    ["attn_gate.weight", "ssm_conv1d.weight", "ssm_alpha.weight", "ssm_beta.weight", "ssm_a.weight", "ssm_dt.bias", "ssm_norm.weight"];
const INDEX: [&str; 7] = [
    "indexer.q_norm.weight",
    "indexer.q_norm.bias",
    "indexer.k_norm.weight",
    "indexer.k_norm.bias",
    "indexer.attn_q_b.weight",
    "indexer.attn_k.weight",
    "indexer.proj.weight",
];
const FFN: [&str; 4] = ["ffn_norm.weight", "hc_ffn_read.weight", "hc_ffn_write.weight", "hc_ffn_mix.weight"];
const DENSE: [&str; 2] = ["ffn_up.weight", "ffn_down.weight"];
const EXPERTS: [&str; 11] = [
    "hc_moe_read.weight",
    "ffn_pre_exp_norm.weight",
    "ffn_gate_inp.weight",
    "exp_probs_b.bias",
    "ffn_latent_down.weight",
    "ffn_latent_up.weight",
    "ffn_routed_norm.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
];

const STREAMS: usize = 3;

/// Sizes of one layer.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Shape {
    linear: bool,
    ffn: Option<FfnShape>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum FfnShape {
    Dense(usize),
    /// Length inside an expert, and the experts that a token uses.
    Experts(usize, usize),
}

/// What all layers with experts share.
#[derive(Debug, Clone, Copy)]
struct Routing {
    experts: usize,
    /// Length of the vector that the experts read and write.
    latent: usize,
    /// The bias that helps to choose experts goes on the scores of the router before their sigmoid.
    bias_on_logits: bool,
    /// The weights of the chosen experts add up to 1.
    norm: bool,
    scale: f32,
}

pub(crate) struct Plan {
    layers: Vec<Shape>,
    /// Heads of the linear attention.
    linear_heads: usize,
    decay_min: Option<f32>,
    head_dim: usize,
    routing: Routing,
    index: token_index::Shape,
}

impl Plan {
    /// Reads the settings of a file with `blocks` layers.
    pub fn from_gguf(g: &Gguf, blocks: usize) -> Result<Plan> {
        let key = |s: &str| format!("nemochonk.{s}");
        let bad = |s: &str| corrupt(format!("{} is missing or invalid", key(s)));
        let unsupported = |s: &str| Error::new(Code::UnsupportedArch, format!("NemoChonk with this {} is not supported", key(s)));
        let need = |s: &str| checked(&key(s), g.get_u64(&key(s)).ok_or_else(|| bad(s))?, MAX_SIZE, Code::GgufCorrupt);
        // A layer that doesn't have the part says 0.
        let size = |s: &str, v: Option<u64>| v.filter(|v| *v <= MAX_SIZE).map(|v| v as usize).ok_or_else(|| bad(s));
        // One value for all layers or one for each.
        let each = |s: &str| match g.get(&key(s)) {
            Some(Value::Arr(a)) if a.len() == blocks => a.iter().map(|v| size(s, v.as_u64())).collect(),
            Some(Value::Arr(a)) => Err(corrupt(format!("{} has {} entries for {blocks} layers", key(s), a.len()))),
            v => size(s, v.and_then(Value::as_u64)).map(|v| vec![v; blocks]),
        };
        let only = |s: &str, v: u64| match g.get_u64(&key(s)) {
            None => Err(bad(s)),
            Some(has) if has == v => Ok(()),
            Some(_) => Err(unsupported(s)),
        };
        known::settings(g, "nemochonk", &SETTINGS)?;

        let linear_heads = need("ssm.group_count")?;
        for (s, v) in [
            ("ssm.conv_kernel", delta_product::KERNEL),
            ("ssm.state_size", delta_product::KEY),
            ("ssm.time_step_rank", linear_heads),
            ("ssm.inner_size", delta_product::VALUE * linear_heads),
            ("hyper_connection.count", STREAMS),
            ("expert_shared_count", 1),
            // The router scores each expert by itself.
            ("expert_gating_func", 2),
        ] {
            only(s, v as u64)?;
        }
        if linear_heads > 256 {
            return Err(unsupported("ssm.group_count"));
        }
        let head_dim = need("attention.key_length")?;
        if need("attention.value_length")? != head_dim {
            return Err(unsupported("attention.value_length"));
        }
        let number = |s: &str| g.get_f64(&key(s)).filter(|v| v.is_finite()).ok_or_else(|| bad(s)).map(|v| v as f32);
        number("attention.layer_norm_rms_epsilon")?;
        let index = token_index::Shape {
            heads: need("attention.indexer.head_count")?,
            dim: need("attention.indexer.key_length")?,
            keep: need("attention.indexer.top_k")?,
            eps: number("attention.layer_norm_epsilon")?,
        };
        let decay_min = if g.get(&key("ssm.decay_min")).is_some() { Some(number("ssm.decay_min")?) } else { None };
        // Only a value below 0 is a limit.
        let decay_min = decay_min.filter(|v| *v < 0.0);
        let routing = Routing {
            experts: need("expert_count")?,
            latent: need("moe_latent_size")?,
            bias_on_logits: match g.get_str(&key("router_bias_space")) {
                Some("score") => false,
                Some("logit") => true,
                Some(_) => return Err(unsupported("router_bias_space")),
                None => return Err(bad("router_bias_space")),
            },
            norm: g.get(&key("expert_weights_norm")).and_then(Value::as_bool).ok_or_else(|| bad("expert_weights_norm"))?,
            scale: Some(number("expert_weights_scale")?).filter(|v| *v > 0.0).ok_or_else(|| bad("expert_weights_scale"))?,
        };

        // The last layer may guess tokens further ahead. The model runs without it.
        let ahead = g.get_u64(&key("nextn_predict_layers")).unwrap_or(0) as usize;
        if ahead > 1 {
            return Err(unsupported("nextn_predict_layers"));
        }
        let n_layer = blocks.checked_sub(ahead).filter(|n| *n > 0).ok_or_else(|| bad("block_count"))?;
        let (kv_heads, n_ff) = (each("attention.head_count_kv")?, each("feed_forward_length")?);
        let (expert_ff, used) = (each("expert_feed_forward_length")?, each("expert_used_count")?);
        let layer = |i: usize| {
            if kv_heads[i] > 1 {
                return Err(unsupported("attention.head_count_kv"));
            }
            if expert_ff[i] > 0 && !(1..=routing.experts).contains(&used[i]) {
                return Err(bad("expert_used_count"));
            }
            let ffn = match (expert_ff[i], n_ff[i]) {
                (0, 0) => None,
                (0, n) => Some(FfnShape::Dense(n)),
                (n, _) => Some(FfnShape::Experts(n, used[i])),
            };
            Ok(Shape { linear: kv_heads[i] == 0, ffn })
        };
        let layers = (0..n_layer).map(layer).collect::<Result<Vec<_>>>()?;
        known::weights(g, |i, name| match i {
            None => MODEL.contains(&name),
            Some(i) if i >= n_layer => i < blocks,
            Some(i) => {
                let mixer = if layers[i].linear { LINEAR } else { INDEX };
                let ffn: &[&str] = match layers[i].ffn {
                    None => &[],
                    Some(FfnShape::Dense(_)) => &DENSE,
                    Some(FfnShape::Experts(..)) => &EXPERTS,
                };
                LAYER.contains(&name) || mixer.contains(&name) || ffn.contains(&name) || !ffn.is_empty() && FFN.contains(&name)
            }
        })?;
        // Other types use the embeddings in its place.
        if g.tensor("output.weight").is_none() {
            return Err(Error::new(Code::MissingTensor, "model is missing tensor output.weight"));
        }
        Ok(Plan { layers, linear_heads, decay_min, head_dim, routing, index })
    }

    pub fn n_layer(&self) -> usize {
        self.layers.len()
    }

    /// The largest feed-forward block or expert.
    pub fn n_ff(&self) -> usize {
        let length = |l: &Shape| {
            l.ffn.as_ref().map_or(0, |f| *match f {
                FfnShape::Dense(n) | FfnShape::Experts(n, _) => n,
            })
        };
        self.layers.iter().map(length).max().unwrap_or(0)
    }

    /// The most experts that a token uses in a layer.
    pub fn experts_used(&self) -> usize {
        let used = |l: &Shape| if let Some(FfnShape::Experts(_, used)) = l.ffn { used } else { 0 };
        self.layers.iter().map(used).max().unwrap_or(0)
    }
}

/// How a block reads the text: a weighted sum of the streams, normed.
struct Read {
    weights: Vec<f32>,
    norm: Vec<f32>,
}

impl Read {
    fn load(src: &Src, weights: &str, norm: &str, n_embd: usize) -> Result<Read> {
        Ok(Read { weights: src.f32_tensor(weights, STREAMS)?, norm: src.f32_tensor(norm, n_embd)? })
    }

    fn run(&self, w: &Worker, x: &[f32], eps: f32) -> Vec<f32> {
        let mut out = sum_streams(w, x, &self.weights, self.norm.len());
        w.tokens(&mut out, self.norm.len(), |cpu, _, row| math::rmsnorm(cpu, row, &self.norm, eps));
        out
    }
}

/// The streams of a token follow each other in `x`, with `d` values each.
fn sum_streams(w: &Worker, x: &[f32], weights: &[f32], d: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len() / STREAMS];
    w.tokens(&mut out, d, |cpu, t, row| {
        let streams = x[t * STREAMS * d..(t + 1) * STREAMS * d].chunks_exact(d);
        streams.zip(weights).for_each(|(stream, weight)| math::add_scaled(cpu, row, stream, *weight));
    });
    out
}

/// How a block writes to the text: the streams are mixed, and its output is added to each with another weight.
struct Write {
    /// `STREAMS` weights for each new stream.
    mix: Vec<f32>,
    weights: Vec<f32>,
}

impl Write {
    fn load(src: &Src, name: &str) -> Result<Write> {
        let values = |s: &str, n| src.f32_tensor(&format!("{name}_{s}.weight"), n);
        Ok(Write { mix: values("mix", STREAMS * STREAMS)?, weights: values("write", STREAMS)? })
    }

    fn run(&self, w: &Worker, x: &mut [f32], block: &[f32], d: usize) {
        w.tokens(x, STREAMS * d, |cpu, t, x| {
            let old = x.to_vec();
            x.fill(0.0);
            for ((new, mix), weight) in x.chunks_exact_mut(d).zip(self.mix.chunks_exact(STREAMS)).zip(&self.weights) {
                old.chunks_exact(d).zip(mix).for_each(|(old, mix)| math::add_scaled(cpu, new, old, *mix));
                math::add_scaled(cpu, new, &block[t * d..(t + 1) * d], *weight);
            }
        });
    }
}

#[allow(clippy::large_enum_variant)]
enum Mixer {
    Linear(DeltaProduct),
    Attention([Mat; 4], TokenIndex),
}

#[allow(clippy::large_enum_variant)]
enum Ffn {
    /// Up and down.
    Dense([Mat; 2]),
    Experts(Experts),
}

struct Experts {
    routing: Routing,
    used: usize,
    /// The router and the experts read the text before the attention adds to it.
    read: Read,
    router: Mat,
    bias: Vec<f32>,
    down: Mat,
    up: Mat,
    norm: Vec<f32>,
    /// Up and down of all experts, one after the other.
    each: [Mat; 2],
    /// Up and down of the expert that every token uses.
    shared: [Mat; 2],
}

struct Layer {
    read: Read,
    mixer: Mixer,
    write: Write,
    ffn: Option<(Read, Ffn, Write)>,
}

/// A token that uses an expert, or the expert that a token uses, and the weight of the output.
type Weighted = (usize, f32);

/// Up and down of a block, its input and its output.
type Part<'a> = ([&'a Mat; 2], &'a [f32], &'a mut [f32]);

/// `out = down(square(relu(16 * tanh(up(x) / 16))))` for each pair of matrices and its input.
fn feed_forward(w: &mut Worker, parts: Vec<Part>) {
    const LIMIT: f32 = 16.0;
    const STEP: usize = 4 << 10;
    let mut hidden: Vec<Vec<f32>> = parts.iter().map(|([up, _], x, _)| vec![0f32; x.len() / up.cols * up.rows]).collect();
    w.mul(parts.iter().zip(&mut hidden).map(|(([mat, _], x, _), out)| Job { mat, x, out }).collect());
    let mut all: Vec<&mut [f32]> = hidden.iter_mut().flat_map(|h| h.chunks_mut(STEP)).collect();
    w.pool.chunks(&mut all, 1, |_, part| {
        part[0].iter_mut().for_each(|v| *v = (LIMIT * (*v * (1.0 / LIMIT)).tanh()).max(0.0).powi(2));
    });
    w.mul(parts.into_iter().zip(&hidden).map(|(([_, mat], _, out), x)| Job { mat, x, out }).collect());
}

impl Experts {
    fn load(src: &Src, i: usize, plan: &Plan, [n_ff, used]: [usize; 2], n_embd: usize, place: impl Fn(Mat) -> Mat) -> Result<Experts> {
        let b = |s: &str| format!("blk.{i}.{s}");
        let mat = |name: &str, cols, rows| src.mat(&b(name), cols, rows).map(&place);
        let Routing { experts, latent, .. } = plan.routing;
        Ok(Experts {
            routing: plan.routing,
            used,
            read: Read::load(src, &b("hc_moe_read.weight"), &b("ffn_pre_exp_norm.weight"), n_embd)?,
            router: mat("ffn_gate_inp.weight", n_embd, experts)?,
            bias: src.f32_tensor(&b("exp_probs_b.bias"), experts)?,
            down: mat("ffn_latent_down.weight", n_embd, latent)?,
            up: mat("ffn_latent_up.weight", latent, n_embd)?,
            norm: src.f32_tensor(&b("ffn_routed_norm.weight"), latent)?,
            each: [
                place(src.mat3(&b("ffn_up_exps.weight"), latent, n_ff, experts)?),
                place(src.mat3(&b("ffn_down_exps.weight"), n_ff, latent, experts)?),
            ],
            shared: [mat("ffn_up_shexp.weight", n_embd, n_ff)?, mat("ffn_down_shexp.weight", n_ff, n_embd)?],
        })
    }

    /// The experts for one token and their weights, from the scores of the router.
    fn choose(&self, logits: &[f32]) -> Vec<Weighted> {
        let open: Vec<f32> = logits.iter().map(|v| sigmoid(*v)).collect();
        let scores = if self.routing.bias_on_logits { logits } else { &open };
        let ranks: Vec<f32> = scores.iter().zip(&self.bias).map(|(s, b)| s + b).collect();
        let mut order: Vec<usize> = (0..ranks.len()).collect();
        order.sort_by(|a, b| ranks[*b].total_cmp(&ranks[*a]));
        order.truncate(self.used);
        let sum: f32 = if self.routing.norm { order.iter().map(|e| open[*e]).sum::<f32>().max(6.103_515_6e-5) } else { 1.0 };
        order.into_iter().map(|e| (e, open[e] / sum * self.routing.scale)).collect()
    }

    /// `before` is what these experts read of the text before the attention, and `x` what the shared one reads of it now.
    fn forward(&self, w: &mut Worker, before: &[f32], x: &[f32], eps: f32) -> Vec<f32> {
        let (n, d) = (x.len() / self.up.rows, self.norm.len());
        let (mut logits, mut short) = (vec![0f32; n * self.router.rows], vec![0f32; n * d]);
        w.mul(vec![Job { mat: &self.router, x: before, out: &mut logits }, Job { mat: &self.down, x: before, out: &mut short }]);
        let mut routed: Vec<Vec<Weighted>> = vec![Vec::new(); self.router.rows];
        for (t, logits) in logits.chunks_exact(self.router.rows).enumerate() {
            for (e, weight) in self.choose(logits) {
                w.chosen.iter_mut().for_each(|c| c.push(e));
                routed[e].push((t, weight));
            }
        }
        let of = |all: &Mat, e: usize| all.sub(e * (all.rows / routed.len()), all.rows / routed.len());
        let chosen: Vec<([Mat; 2], &[Weighted])> = routed
            .iter()
            .enumerate()
            .filter(|(_, tokens)| !tokens.is_empty())
            .map(|(e, tokens)| (self.each.each_ref().map(|all| of(all, e)), &tokens[..]))
            .collect();
        chosen.iter().flat_map(|(mats, _)| mats).for_each(Mat::prefetch);

        let read = |tokens: &[Weighted]| tokens.iter().flat_map(|(t, _)| &short[t * d..(t + 1) * d]).copied().collect();
        let inputs: Vec<Vec<f32>> = chosen.iter().map(|(_, tokens)| read(tokens)).collect();
        let mut outputs: Vec<Vec<f32>> = inputs.iter().map(|x| vec![0f32; x.len()]).collect();
        let mut out = vec![0f32; x.len()];
        let experts = chosen.iter().zip(&inputs).zip(&mut outputs);
        let mut parts: Vec<_> = experts.map(|(((mats, _), x), out)| (mats.each_ref(), &x[..], &mut out[..])).collect();
        parts.push((self.shared.each_ref(), x, &mut out));
        feed_forward(w, parts);

        let mut sum = vec![0f32; n * d];
        for ((_, tokens), outputs) in chosen.iter().zip(&outputs) {
            for ((t, weight), y) in tokens.iter().zip(outputs.chunks_exact(d)) {
                math::add_scaled(w.cpu(), &mut sum[t * d..(t + 1) * d], y, *weight);
            }
        }
        w.tokens(&mut sum, d, |cpu, _, row| math::rmsnorm(cpu, row, &self.norm, eps));
        let mut long = vec![0f32; out.len()];
        w.mul(vec![Job { mat: &self.up, x: &sum, out: &mut long }]);
        w.tokens(&mut out, x.len() / n, |cpu, t, row| math::add_scaled(cpu, row, &long[t * row.len()..(t + 1) * row.len()], 1.0));
        out
    }
}

pub(crate) struct NemoChonk {
    layers: Vec<Layer>,
    /// Weights of the streams at the end.
    last: Vec<f32>,
    head_dim: usize,
    /// Length of a key of the index.
    index_dim: usize,
}

impl NemoChonk {
    /// Loads the layers. `place` puts a matrix where its products are computed.
    pub fn load(src: &Src, plan: &Plan, n_embd: usize, n_head: usize, place: impl Fn(Mat) -> Mat) -> Result<NemoChonk> {
        let layer = |(i, shape): (usize, &Shape)| {
            let b = |s: &str| format!("blk.{i}.{s}");
            let mat = |name: &str, cols, rows| src.mat(&b(name), cols, rows).map(&place);
            let mixer = if shape.linear {
                Mixer::Linear(DeltaProduct::load(src, i, plan.linear_heads, plan.decay_min, n_embd, &place)?)
            } else {
                let mats = [
                    mat("attn_q.weight", n_embd, n_head * plan.head_dim)?,
                    mat("attn_k.weight", n_embd, plan.head_dim)?,
                    mat("attn_v.weight", n_embd, plan.head_dim)?,
                    mat("attn_output.weight", n_head * plan.head_dim, n_embd)?,
                ];
                Mixer::Attention(mats, TokenIndex::load(src, i, plan.index, n_embd, &place)?)
            };
            let ffn = match shape.ffn {
                None => None,
                Some(FfnShape::Dense(n)) => Some(Ffn::Dense([mat("ffn_up.weight", n_embd, n)?, mat("ffn_down.weight", n, n_embd)?])),
                Some(FfnShape::Experts(n, used)) => Some(Ffn::Experts(Experts::load(src, i, plan, [n, used], n_embd, &place)?)),
            };
            let around = |ffn| -> Result<_> {
                let read = Read::load(src, &b("hc_ffn_read.weight"), &b("ffn_norm.weight"), n_embd)?;
                Ok((read, ffn, Write::load(src, &b("hc_ffn"))?))
            };
            Ok(Layer {
                read: Read::load(src, &b("hc_attn_read.weight"), &b("attn_norm.weight"), n_embd)?,
                mixer,
                write: Write::load(src, &b("hc_attn"))?,
                ffn: ffn.map(around).transpose()?,
            })
        };
        Ok(NemoChonk {
            layers: plan.layers.iter().enumerate().map(layer).collect::<Result<_>>()?,
            last: src.f32_tensor("hc_head_read.weight", STREAMS)?,
            head_dim: plan.head_dim,
            index_dim: plan.index.dim,
        })
    }

    /// Room for the keys and values of `rows` tokens in the layers with ordinary attention.
    pub fn caches(&self, kind: KvType, rows: usize) -> Vec<Cache> {
        let rows = |l: &Layer| if matches!(l.mixer, Mixer::Linear(_)) { 0 } else { rows };
        self.layers.iter().map(|l| Cache::new(kind, rows(l), 1, self.head_dim)).collect()
    }

    /// Room for the keys of the index for `n_ctx` tokens in the same layers.
    pub fn keys(&self, n_ctx: usize) -> Vec<Keys> {
        let dim = |l: &Layer| if matches!(l.mixer, Mixer::Linear(_)) { 0 } else { self.index_dim };
        self.layers.iter().map(|l| Keys::of_tokens(dim(l), n_ctx)).collect()
    }

    /// Cache bytes for each token (f16).
    pub fn kv_bytes_per_token(&self) -> u64 {
        let cached = self.layers.iter().filter(|l| !matches!(l.mixer, Mixer::Linear(_))).count();
        (cached * (2 * self.head_dim + self.index_dim) * 2) as u64
    }

    /// What each layer remembers besides a key/value cache.
    pub fn keeps(&self) -> Vec<Sizes> {
        self.layers.iter().map(|l| if let Mixer::Linear(net) = &l.mixer { net.keeps() } else { Sizes::default() }).collect()
    }

    /// Runs the layers over `x`, the embeddings of the tokens from position `pos` on, and returns the text after the last
    /// layer without the final norm. Writes the experts of each token to `lines` if the worker collects them.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        w: &mut Worker,
        x: &[f32],
        d: usize,
        pos: usize,
        eps: f32,
        caches: &mut [Cache],
        keys: &mut [Keys],
        memory: &mut Option<Memory>,
        cancel: &AtomicBool,
        lines: &mut String,
    ) -> Result<Vec<f32>> {
        let mut x: Vec<f32> = x.chunks_exact(d).flat_map(|row| row.repeat(STREAMS)).collect();
        for (i, l) in self.layers.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(Error::new(Code::Cancelled, "cancelled"));
            }
            let xn = l.read.run(w, &x, eps);
            let before = match &l.ffn {
                Some((_, Ffn::Experts(e), _)) => e.read.run(w, &x, eps),
                _ => Vec::new(),
            };
            let y = match &l.mixer {
                Mixer::Linear(net) => {
                    let (before, after) = memory.as_mut().expect("a model with linear attention has a memory").layer(i);
                    net.forward(w, &xn, eps, before, after)
                }
                Mixer::Attention(mats, index) => {
                    let picks = index.pick(w, &xn, pos, &mut keys[i].tokens);
                    self.attend(w, mats, &xn, pos, &mut caches[i], &picks)
                }
            };
            l.write.run(w, &mut x, &y, d);
            if let Some((read, ffn, write)) = &l.ffn {
                let xn = read.run(w, &x, eps);
                let y = match ffn {
                    Ffn::Dense(mats) => {
                        let mut y = vec![0f32; xn.len()];
                        feed_forward(w, vec![(mats.each_ref(), &xn, &mut y)]);
                        y
                    }
                    Ffn::Experts(e) => {
                        let y = e.forward(w, &before, &xn, eps);
                        note_experts(lines, w, i, pos, e.used);
                        y
                    }
                };
                write.run(w, &mut x, &y, d);
            }
        }
        Ok(sum_streams(w, &x, &self.last, d))
    }

    /// Ordinary attention to the tokens in `picks`.
    fn attend(&self, w: &mut Worker, [wq, wk, wv, out]: &[Mat; 4], x: &[f32], pos: usize, cache: &mut Cache, picks: &Picks) -> Vec<f32> {
        let n = x.len() / wq.cols;
        let (mut q, mut k, mut v) = (vec![0f32; n * wq.rows], vec![0f32; n * wk.rows], vec![0f32; n * wv.rows]);
        w.mul(vec![Job { mat: wq, x, out: &mut q }, Job { mat: wk, x, out: &mut k }, Job { mat: wv, x, out: &mut v }]);
        cache.store(w.cpu(), w.pool, pos, &k, &v);
        let sees = |t: usize, position: usize| picks.has(t, position);
        let how = Attention {
            cache,
            heads: wq.rows / self.head_dim,
            scale: 1.0 / (self.head_dim as f32).sqrt(),
            softcap: 0.0,
            window: usize::MAX,
            sinks: None,
            sees: Some(&sees),
        };
        let mut seen = vec![0f32; q.len()];
        how.run(w.cpu(), w.pool, &q, pos, &mut seen);
        let mut y = vec![0f32; x.len()];
        w.mul(vec![Job { mat: out, x: &seen, out: &mut y }]);
        y
    }
}
