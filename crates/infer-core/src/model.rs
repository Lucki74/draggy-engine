//! Llama-family transformer (llama, qwen2, qwen3, qwen35, qwen35moe, qwen4exp, gemma4, cohere2, minicpm, minicpm5_moe, lfm3,
//! muse-glimmer, nemochonk, mistral) on the CPU.
//! Follows llama.cpp's graph so logits can be compared against it.

use crate::accel::{self, Accel};
use crate::block_index::{self, Index, Keys};
use crate::cohere2;
pub use crate::cpu::attention::KvType;
use crate::cpu::attention::{Attention, Cache, BLOCK};
use crate::cpu::math::{self, Act};
use crate::cpu::matmul::{products, Product};
use crate::cpu::{Cpu, Pool};
use crate::delta_net::{self, DeltaNet};
use crate::error::{Code, Error, Result};
use crate::gate::{self, Gate};
use crate::gemma4::{self, Gemma4};
use crate::gguf::{Gguf, ReadAhead, Value};
use crate::graph::{
    part, Decoder, DecoderAttention, DecoderEntry, DecoderExperts, DecoderFfn, DecoderLayer, DecoderMixer, DecoderShared, DecoderView,
    GraphDevice, GraphModel, GraphSession, GraphStats, LoadError, MtpLayer, QueryGrowth, StepTime, Times, Timing, Weight,
};
use crate::hyper::{self, HyperConnection};
use crate::known::{self, all_but_each};
use crate::lfm3;
use crate::loading;
use crate::memory::{Memory, Sizes};
use crate::minicpm;
use crate::minicpm5;
use crate::mmap::Bytes;
use crate::muse_glimmer;
use crate::nemochonk::{self, NemoChonk};
use crate::ngram::{self, Ngrams};
use crate::quant::{act_format, dequantize_row, ActFmt, GgmlType};
use crate::safetensors::{Checkpoint, Dtype};
use crate::short_conv::ShortConv;
use crate::template::ChatTemplate;
use crate::tokenizer::Tokenizer;
use crate::windows::Windows;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeStyle {
    /// Adjacent pairs (2i, 2i+1): llama, mistral.
    Norm,
    /// Split halves (i, i + n/2): qwen.
    Neox,
}

#[derive(Debug, Clone)]
pub struct Hparams {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub n_ctx_train: usize,
    pub n_vocab: usize,
    pub eps: f32,
    /// Epsilon of the norms on the outputs of the blocks, where a type has those.
    pub output_eps: f32,
    pub rope_base: f32,
    pub rope_scale: f32,
    pub rope_style: RopeStyle,
    /// Multiplier applied to token embeddings (sqrt(n_embd) for Gemma).
    pub embd_scale: f32,
    /// A norm without weights follows the embeddings.
    pub embd_norm: bool,
    /// GELU (tanh) gate instead of SiLU.
    pub gelu: bool,
    /// Sliding window length, 0 without one, and whether each layer stays within it.
    pub sliding_window: usize,
    pub windowed: Vec<bool>,
    pub attn_scale: f32,
    /// tanh soft cap on attention scores and on final logits (0 disables).
    pub attn_softcap: f32,
    pub final_softcap: f32,
    /// Factors on the output of each block and on the logits, before their soft cap.
    pub residual_scale: f32,
    pub logit_scale: f32,
    /// Mixture of experts: 0 for dense models.
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub nextn_predict_layers: usize,
}

impl Hparams {
    /// True when layer `i` only attends within the sliding window.
    pub fn layer_is_local(&self, i: usize) -> bool {
        self.sliding_window > 0 && self.windowed.get(i) == Some(&true)
    }

    fn act(&self) -> Act {
        if self.gelu {
            Act::Gelu
        } else {
            Act::Silu
        }
    }

    /// Bends the scores of the tokens towards plus and minus the soft cap, if the model has one.
    fn cap(&self, logits: &mut [f32]) {
        let cap = self.final_softcap;
        if cap > 0.0 {
            // A vocabulary of 262,144 tokens takes milliseconds on one thread.
            crate::cpu::pool().chunks(logits, 8192, |_, part| part.iter_mut().for_each(|v| *v = cap * (*v / cap).tanh()));
        }
    }
}

/// A weight matrix that stays in the mapped file.
pub struct Mat {
    bytes: Arc<Bytes>,
    start: usize,
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    rb: usize,
    gpu: Option<GpuRef>,
}

/// Where a matrix lives on an accelerator: the uploaded tensor and the first row of this matrix in it.
#[derive(Clone)]
struct GpuRef {
    acc: Arc<dyn Accel>,
    id: u64,
    row0: usize,
}

impl Mat {
    pub(crate) fn row(&self, i: usize) -> &[u8] {
        &self.data()[i * self.rb..(i + 1) * self.rb]
    }

    fn data(&self) -> &[u8] {
        &self.bytes.as_slice()[self.start..self.start + self.rows * self.rb]
    }

    pub(crate) fn weight(&self) -> Weight<'_> {
        Weight { ty: self.ty, rows: self.rows, cols: self.cols, data: self.data(), file: &self.bytes, start: self.start }
    }

    /// `rows` rows starting at `row0`, sharing the mapping (fused tensors, expert slices).
    pub(crate) fn sub(&self, row0: usize, rows: usize) -> Mat {
        Mat {
            bytes: self.bytes.clone(),
            start: self.start + row0 * self.rb,
            ty: self.ty,
            rows,
            cols: self.cols,
            rb: self.rb,
            gpu: self.gpu.as_ref().map(|g| GpuRef { row0: g.row0 + row0, ..g.clone() }),
        }
    }

    /// Copies the matrix to the accelerator when it accepts it.
    fn offload(mut self, acc: Option<&Arc<dyn Accel>>) -> Mat {
        if let Some(a) = acc {
            if let Some(id) = a.upload(self.ty, self.rows, self.cols, self.data()) {
                self.gpu = Some(GpuRef { acc: a.clone(), id, row0: 0 });
            }
            loading::add(self.bytes());
        }
        self
    }

    /// Size in the file.
    pub(crate) fn bytes(&self) -> u64 {
        (self.rows * self.rb) as u64
    }

    /// Asks the OS to read this matrix into memory ahead of use.
    pub(crate) fn prefetch(&self) {
        self.bytes.prefetch(self.start, self.rows * self.rb);
    }
}

/// Router and stacked expert matrices of one MoE layer. Each expert is a slice of the
/// mapped file, so unused experts stay on disk and routed ones are paged in on demand.
struct Moe {
    router: Mat,
    gate: Experts,
    up: Experts,
    down: Experts,
    route: Routing,
    shared: Option<Shared>,
}

/// The same matrix of every expert: `rows` rows of the first, and those of each further one `step` rows later.
struct Experts {
    all: Mat,
    step: usize,
    rows: usize,
}

impl Experts {
    fn stacked(all: Mat, rows: usize) -> Experts {
        Experts { all, step: rows, rows }
    }

    fn of(&self, e: usize) -> Mat {
        self.all.sub(e * self.step, self.rows)
    }
}

/// How router logits become expert weights.
#[derive(Clone)]
struct Routing {
    /// Sigmoid per expert instead of a softmax over all experts.
    sigmoid: bool,
    /// Added to the scores when picking experts (not to the weights).
    bias: Option<Vec<f32>>,
    /// Renormalize the selected experts' weights to sum to one.
    norm_w: bool,
    /// Multiplier on the final weights.
    scale: f32,
    /// Experts are split into `n_group` groups and only the best `group_used` take part.
    n_group: usize,
    group_used: usize,
}

/// An always-on expert whose output is added to the routed sum.
struct Shared {
    gate: Mat,
    up: Mat,
    down: Mat,
    /// Optional sigmoid gate on the shared output.
    gate_inp: Option<Vec<f32>>,
}

#[allow(clippy::large_enum_variant)]
enum Ffn {
    Dense { gate: Mat, up: Mat, down: Mat },
    Moe(Moe),
}

/// What passes information from one token to the next.
#[allow(clippy::large_enum_variant)]
enum Mixer {
    Attention(FullAttention),
    Linear(DeltaNet),
    Convolution(ShortConv),
}

impl Mixer {
    /// What the layer remembers besides a key/value cache.
    fn keeps(&self) -> Sizes {
        match self {
            Mixer::Attention(_) => Sizes::default(),
            Mixer::Linear(net) => net.keeps(),
            Mixer::Convolution(conv) => conv.keeps(),
        }
    }
}

struct FullAttention {
    gate: Option<Gate>,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo: Mat,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    /// Per-head learned logit that joins the softmax denominator but has no value.
    sinks: Option<Vec<f32>>,
    /// Chooses the tokens that each token attends to, if that isn't all of them.
    index: Option<Index>,
}

/// How a block of a layer reads the text and how its output is added to it.
#[allow(clippy::large_enum_variant)]
enum Entry {
    /// Scales of a norm.
    Norm(Vec<f32>),
    /// The norm also takes the mean away.
    Centred(Centred),
    Hyper(HyperConnection),
}

struct Centred {
    scales: Vec<f32>,
    /// All 0.
    offsets: Vec<f32>,
    eps: f32,
}

impl Entry {
    /// Writes what the block gets of the tokens in `x` to `out`, and returns what `add` needs.
    fn read(&self, w: &mut Worker, x: &[f32], hp: &Hparams, out: &mut [f32]) -> Vec<f32> {
        let d = hp.n_embd;
        match self {
            Entry::Norm(norm) => {
                w.tokens(out, d, |cpu, t, o| {
                    o.copy_from_slice(&x[t * d..(t + 1) * d]);
                    math::rmsnorm(cpu, o, norm, hp.eps);
                });
                Vec::new()
            }
            Entry::Centred(norm) => {
                w.tokens(out, d, |cpu, t, o| {
                    o.copy_from_slice(&x[t * d..(t + 1) * d]);
                    math::layernorm(cpu, o, &norm.scales, &norm.offsets, norm.eps);
                });
                Vec::new()
            }
            Entry::Hyper(h) => h.read(w, x, hp.eps, out),
        }
    }

    /// Adds the output of the block to `x`. `norm` belongs to that output.
    fn add(&self, w: &mut Worker, x: &mut [f32], block: &mut [f32], norm: Option<&[f32]>, weights: &[f32], hp: &Hparams) {
        match self {
            Entry::Norm(_) | Entry::Centred(_) => w.add_branch(x, block, norm, hp),
            Entry::Hyper(h) => h.add(w, x, block, weights),
        }
    }

    /// What the graph needs of it. None for a norm that the graph can't compute.
    fn weights(&self) -> Option<DecoderEntry<'_>> {
        match self {
            Entry::Norm(w) => Some(DecoderEntry::Norm(w)),
            Entry::Centred(_) => None,
            Entry::Hyper(h) => Some(DecoderEntry::Hyper(h.weights())),
        }
    }

    /// Vectors that the text has per token.
    fn streams(&self) -> usize {
        match self {
            Entry::Norm(_) | Entry::Centred(_) => 1,
            Entry::Hyper(h) => h.streams(),
        }
    }
}

struct Layer {
    attn_norm: Entry,
    mixer: Mixer,
    /// Without it the feed-forward block works on the same input as the attention.
    ffn_norm: Option<Entry>,
    attn_post_norm: Option<Vec<f32>>,
    ffn_post_norm: Option<Vec<f32>>,
    ffn: Ffn,
}

/// Trailing MTP (multi-token prediction) block (e.g. `qwen4exp` `blk.40`).
struct MtpBlock {
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: Mat,
    hc_head: Entry,
    layer: Layer,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
}

pub struct Model {
    pub hp: Hparams,
    pub tok: Tokenizer,
    pub template: Option<ChatTemplate>,
    /// Some models have a second one, which is only for requests with tools.
    pub tool_template: Option<ChatTemplate>,
    pub name: String,
    pub file_bytes: u64,
    /// What a GGUF file recommends for sampling, by its keys without `general.sampling.`.
    pub recommended: HashMap<String, Value>,
    embd: Mat,
    out_norm: Entry,
    out: Mat,
    layers: Vec<Layer>,
    /// Optional trailing MTP prediction block (`qwen4exp` `blk.40`).
    mtp: Option<Box<MtpBlock>>,
    /// The layers of Gemma 4, which then stand in for `layers`.
    gemma4: Option<Gemma4>,
    /// The layers of NemoChonk, which also stand in for `layers`.
    nemochonk: Option<NemoChonk>,
    inv_freq: Vec<f32>,
    /// Frequencies for sliding-window layers when they use a different base.
    inv_freq_local: Vec<f32>,
    /// Cos/sin scale from YaRN or the attention factor (1.0 otherwise).
    rope_mscale: f32,
    query_growth: Option<QueryGrowth>,
    /// LongRoPE: original context length and the long-context frequencies, used when the
    /// session context exceeds it (`inv_freq` then holds the short ones).
    long_rope: Option<(usize, Vec<f32>)>,
    /// The whole model on a device, when a graph backend took it.
    graph: Option<Arc<dyn GraphModel>>,
}

/// How rope frequencies are scaled for long context.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeScaling {
    None,
    Linear { factor: f32 },
    Yarn { factor: f32, orig_ctx: usize, attn_factor: f32, beta_fast: f32, beta_slow: f32 },
}

fn yarn_corr_dim(n_dims: usize, orig_ctx: usize, n_rot: f32, base: f32) -> f32 {
    n_dims as f32 * (orig_ctx as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln() / (2.0 * base.ln())
}

/// The factor of YaRN on cos and sin.
fn yarn_scale(factor: f32, multiplier: f32) -> f32 {
    if factor > 1.0 {
        1.0 + 0.1 * multiplier * factor.ln()
    } else {
        1.0
    }
}

/// Per-pair inverse frequencies and the cos/sin scale, as ggml's rope computes them.
pub fn rope_frequencies(base: f32, n_rot: usize, factors: Option<&[f32]>, scaling: RopeScaling) -> (Vec<f32>, f32) {
    let extrap = |i: usize| {
        let f = base.powf(-2.0 * i as f32 / n_rot as f32);
        match factors {
            Some(ff) => f / ff[i],
            None => f,
        }
    };
    match scaling {
        RopeScaling::None => ((0..n_rot / 2).map(extrap).collect(), 1.0),
        RopeScaling::Linear { factor } => ((0..n_rot / 2).map(|i| extrap(i) / factor).collect(), 1.0),
        RopeScaling::Yarn { factor, orig_ctx, attn_factor, beta_fast, beta_slow } => {
            let scale = 1.0 / factor;
            let lo = yarn_corr_dim(n_rot, orig_ctx, beta_fast, base).floor().max(0.0);
            let hi = yarn_corr_dim(n_rot, orig_ctx, beta_slow, base).ceil().min(n_rot as f32 - 1.0);
            let freqs = (0..n_rot / 2)
                .map(|i| {
                    let e = extrap(i);
                    let y = (i as f32 - lo) / (hi - lo).max(0.001);
                    let mix = 1.0 - y.clamp(0.0, 1.0);
                    e * scale * (1.0 - mix) + e * mix
                })
                .collect();
            (freqs, attn_factor * yarn_scale(factor, 1.0))
        }
    }
}

/// Where weights come from: a GGUF file or a Hugging Face safetensors checkpoint.
/// Tensor names are the GGUF ones; the safetensors side translates them.
pub(crate) enum Src {
    Gguf(Gguf),
    St(Checkpoint),
}

fn hf_name(name: &str) -> Option<String> {
    match name {
        "token_embd.weight" => return Some("model.embed_tokens.weight".into()),
        "output.weight" => return Some("lm_head.weight".into()),
        "output_norm.weight" => return Some("model.norm.weight".into()),
        _ => {}
    }
    let rest = name.strip_prefix("blk.")?;
    let (i, tail) = rest.split_once('.')?;
    let t = match tail {
        "attn_norm.weight" => "input_layernorm.weight",
        "ffn_norm.weight" => "post_attention_layernorm.weight",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_q.bias" => "self_attn.q_proj.bias",
        "attn_k.bias" => "self_attn.k_proj.bias",
        "attn_v.bias" => "self_attn.v_proj.bias",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        _ => return None,
    };
    Some(format!("model.layers.{i}.{t}"))
}

/// The usual chat template and the one for requests with tools, from the `chat_template` of a `tokenizer_config.json`.
fn templates(v: &serde_json::Value) -> [Option<String>; 2] {
    let Some(list) = v.as_array() else { return [v.as_str().map(String::from), None] };
    let source = |e: &serde_json::Value| Some(e["template"].as_str()?.to_string());
    let named = |name: &str| list.iter().find(|e| e["name"] == name).and_then(source);
    let tools = named("tool_use");
    let usual = named("default").or_else(|| if tools.is_some() { None } else { list.first().and_then(source) });
    [usual, tools]
}

fn missing(name: &str) -> Error {
    Error::new(Code::MissingTensor, format!("model is missing tensor {name}"))
}

fn st_type(d: Dtype) -> Option<GgmlType> {
    match d {
        Dtype::F32 => Some(GgmlType::F32),
        Dtype::F16 => Some(GgmlType::F16),
        Dtype::Bf16 => Some(GgmlType::Bf16),
        _ => None,
    }
}

fn supported(name: &str, ty: GgmlType) -> Result<()> {
    if ty.supported() {
        return Ok(());
    }
    Err(Error::new(Code::UnsupportedQuant, format!("quantization {} is not supported", ty.name())).with_detail(name.to_string()))
}

impl Src {
    pub(crate) fn has(&self, name: &str) -> bool {
        match self {
            Src::Gguf(g) => g.tensor(name).is_some(),
            Src::St(c) => hf_name(name).is_some_and(|n| c.tensor(&n).is_some()),
        }
    }

    /// Says that nothing needs the weight `name`, though a file may have it.
    pub(crate) fn skip(&self, name: &str) {
        if let Src::Gguf(g) = self {
            g.skip(name);
        }
    }

    pub(crate) fn f32_tensor(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        match self {
            Src::Gguf(g) => {
                let t = g.tensor(name).ok_or_else(|| missing(name))?;
                if t.n_elements() as usize != n {
                    return Err(Error::new(Code::GgufCorrupt, format!("tensor {name} has {} elements, expected {n}", t.n_elements())));
                }
                supported(name, t.ty)?;
                let mut v = vec![0f32; n];
                dequantize_row(t.ty, g.tensor_data(t), &mut v);
                Ok(v)
            }
            Src::St(c) => {
                let hn = hf_name(name).ok_or_else(|| missing(name))?;
                let (f, t) = c.tensor(&hn).ok_or_else(|| missing(name))?;
                let ty =
                    st_type(t.dtype).ok_or_else(|| Error::new(Code::UnsupportedQuant, format!("tensor {hn} has an unsupported dtype")))?;
                let elems: u64 = t.shape.iter().product();
                if elems as usize != n {
                    return Err(Error::new(Code::SafetensorsCorrupt, format!("tensor {hn} has {elems} elements, expected {n}")));
                }
                let mut v = vec![0f32; n];
                dequantize_row(ty, f.data(t), &mut v);
                Ok(v)
            }
        }
    }

    /// Second dimension of a 2-D GGUF tensor, when present.
    pub(crate) fn dim1(&self, name: &str) -> Option<usize> {
        match self {
            Src::Gguf(g) => g.tensor(name).filter(|t| t.dims.len() >= 2).map(|t| t.dims[1] as usize),
            Src::St(_) => None,
        }
    }

    fn opt_f32(&self, name: &str, n: usize) -> Result<Option<Vec<f32>>> {
        if self.has(name) {
            self.f32_tensor(name, n).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Stacked per-expert matrices `[cols, rows, n]`, returned as `n * rows` rows.
    pub(crate) fn mat3(&self, name: &str, cols: usize, rows: usize, n: usize) -> Result<Mat> {
        match self {
            Src::Gguf(g) => {
                let t = g.tensor(name).ok_or_else(|| missing(name))?;
                if !t.has_shape(&[cols, rows, n]) {
                    return Err(Error::new(
                        Code::GgufCorrupt,
                        format!("tensor {name} has shape {:?}, expected [{cols}, {rows}, {n}]", t.dims),
                    ));
                }
                supported(name, t.ty)?;
                let r = g.tensor_range(t);
                Ok(Mat { bytes: g.bytes(t).clone(), start: r.start, ty: t.ty, rows: rows * n, cols, rb: t.ty.row_bytes(cols), gpu: None })
            }
            Src::St(_) => Err(missing(name)),
        }
    }

    pub(crate) fn mat(&self, name: &str, cols: usize, rows: usize) -> Result<Mat> {
        match self {
            Src::Gguf(g) => {
                let t = g.tensor(name).ok_or_else(|| missing(name))?;
                if !t.has_shape(&[cols, rows]) {
                    return Err(Error::new(Code::GgufCorrupt, format!("tensor {name} has shape {:?}, expected [{cols}, {rows}]", t.dims)));
                }
                supported(name, t.ty)?;
                let r = g.tensor_range(t);
                Ok(Mat { bytes: g.bytes(t).clone(), start: r.start, ty: t.ty, rows, cols, rb: t.ty.row_bytes(cols), gpu: None })
            }
            Src::St(c) => {
                let hn = hf_name(name).ok_or_else(|| missing(name))?;
                let (f, t) = c.tensor(&hn).ok_or_else(|| missing(name))?;
                if t.shape.len() != 2 || t.shape[0] as usize != rows || t.shape[1] as usize != cols {
                    return Err(Error::new(
                        Code::SafetensorsCorrupt,
                        format!("tensor {hn} has shape {:?}, expected [{rows}, {cols}]", t.shape),
                    ));
                }
                let ty =
                    st_type(t.dtype).ok_or_else(|| Error::new(Code::UnsupportedQuant, format!("tensor {hn} has an unsupported dtype")))?;
                Ok(Mat { bytes: f.bytes().clone(), start: t.start, ty, rows, cols, rb: ty.row_bytes(cols), gpu: None })
            }
        }
    }
}

/// The largest size that a model may give for a layer. The largest in a file is 24,576, for a feed-forward network. With
/// this limit the product of three sizes fits into 64 bits, and a table for one fits into a few MiB.
pub(crate) const MAX_SIZE: u64 = 1 << 20;
/// The longest text that a model may say it was trained on. The longest known is 10,485,760 tokens.
const MAX_TRAINED: u64 = 1 << 24;

/// A number from the metadata or the config of a model, when it is between 1 and `most`.
pub(crate) fn checked(name: &str, v: u64, most: u64, code: Code) -> Result<usize> {
    match (1..=most).contains(&v) {
        true => Ok(v as usize),
        false => Err(Error::new(code, format!("{name} is {v}, which has to be between 1 and {most}"))),
    }
}

/// Hyperparameters and rope setup, independent of the file format.
struct Meta {
    arch: String,
    style: RopeStyle,
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_rot: usize,
    n_layer: usize,
    n_ff: usize,
    n_ctx_train: usize,
    eps: f32,
    rope_base: f32,
    scaling: RopeScaling,
    /// Per-pair frequency divisors (llama3 scaling), when not stored in the weights.
    freq_factors: Option<Vec<f32>>,
    x: Extra,
}

/// Architecture-specific settings; the defaults describe a plain llama-style model.
struct Extra {
    attn_factor: f32,
    embd_scale: f32,
    embd_norm: bool,
    /// Epsilon of the norms on the outputs of the blocks, if it isn't that of the other norms.
    output_eps: Option<f32>,
    /// Epsilon of the norms if they also take the mean away.
    centred: Option<f32>,
    /// The feed-forward block works on the same input as the attention.
    beside: bool,
    gelu: bool,
    sliding_window: usize,
    windowed: Vec<bool>,
    local_base: Option<f32>,
    /// Original training context (LongRoPE switches to the long factors beyond it).
    orig_ctx: Option<usize>,
    attn_scale: Option<f32>,
    query_growth: Option<QueryGrowth>,
    attn_softcap: f32,
    final_softcap: f32,
    residual_scale: f32,
    logit_scale: f32,
    n_expert: usize,
    n_expert_used: usize,
    nextn_predict_layers: usize,
    moe_sigmoid: bool,
    moe_norm: bool,
    moe_scale: f32,
    moe_groups: usize,
    moe_groups_used: usize,
    /// Layers at the start that have no experts though the others do, and the length of their feed-forward networks.
    dense_first: usize,
    dense_ff: usize,
    /// Rows of the matrix in each layer that computes a gate on the output of the attention.
    own_gate: Option<usize>,
    /// Which layers have a short convolution, and how many tokens it looks at.
    convolves: Vec<bool>,
    reach: usize,
    linear: Option<delta_net::Plan>,
    hyper: Option<hyper::Shape>,
    ngrams: Option<ngram::Plan>,
    index: Option<block_index::Plan>,
    gemma4: Option<gemma4::Plan>,
    nemochonk: Option<nemochonk::Plan>,
}

impl Default for Extra {
    fn default() -> Self {
        Extra {
            attn_factor: 1.0,
            embd_scale: 1.0,
            embd_norm: false,
            output_eps: None,
            centred: None,
            beside: false,
            gelu: false,
            sliding_window: 0,
            windowed: Vec::new(),
            local_base: None,
            orig_ctx: None,
            attn_scale: None,
            query_growth: None,
            attn_softcap: 0.0,
            final_softcap: 0.0,
            residual_scale: 1.0,
            logit_scale: 1.0,
            n_expert: 0,
            n_expert_used: 0,
            nextn_predict_layers: 0,
            moe_sigmoid: false,
            moe_norm: true,
            moe_scale: 1.0,
            moe_groups: 1,
            moe_groups_used: 1,
            dense_first: 0,
            dense_ff: 0,
            own_gate: None,
            convolves: Vec::new(),
            reach: 0,
            linear: None,
            hyper: None,
            ngrams: None,
            index: None,
            gemma4: None,
            nemochonk: None,
        }
    }
}

/// `DRAGGY_ROPE=linear:<factor>` or `yarn:<factor>:<original context>` replaces the rope
/// scaling stored in the file, like llama.cpp's `--rope-scaling` flags.
fn rope_override() -> Option<RopeScaling> {
    let v = std::env::var("DRAGGY_ROPE").ok()?;
    let mut it = v.split(':');
    let kind = it.next()?;
    let factor: f32 = it.next()?.parse().ok()?;
    match kind {
        "linear" => Some(RopeScaling::Linear { factor }),
        "yarn" => Some(RopeScaling::Yarn { factor, orig_ctx: it.next()?.parse().ok()?, attn_factor: 1.0, beta_fast: 32.0, beta_slow: 1.0 }),
        _ => None,
    }
}

/// Frequency divisors for rotary positions in sections (time, height, width, other), of which text moves only the
/// first three. A pair of the last section stays still, which an infinite divisor does. `None` when all pairs turn.
fn still_pairs(g: &Gguf, key: &str, n_rot: usize, head_dim: usize) -> Result<Option<Vec<f32>>> {
    let bad = || Error::new(Code::GgufCorrupt, format!("{key} is missing or invalid"));
    let sections = g.get(key).and_then(|v| v.as_arr()).ok_or_else(bad)?;
    let sections = sections.iter().map(|v| v.as_u64().map(|v| v as usize)).collect::<Option<Vec<_>>>().ok_or_else(bad)?;
    let all = sections.iter().try_fold(0usize, |sum, v| sum.checked_add(*v)).ok_or_else(bad)?;
    if sections.len() != 4 || all == sections[3] || all > head_dim || n_rot as u64 > g.size() {
        return Err(bad());
    }
    let turns = |pair: usize| {
        let i = pair % all;
        i / 3 < sections[i % 3]
    };
    let pairs = 0..n_rot / 2;
    Ok((!pairs.clone().all(turns)).then(|| pairs.map(|i| if turns(i) { 1.0 } else { f32::INFINITY }).collect()))
}

impl Meta {
    fn from_gguf(g: &Gguf, arch: &str) -> Result<Meta> {
        let style = match arch {
            "llama" | "mistral" | "mistral3" | "granite" | "granitemoe" | "cohere2" | "minicpm" | "muse-glimmer" => RopeStyle::Norm,
            "qwen2" | "qwen3" | "qwen3moe" | "qwen35" | "qwen35moe" | "qwen4exp" | "gemma2" | "gemma3" | "gemma4" | "phi3"
            | "minicpm5_moe" | "lfm3" | "nemochonk" => RopeStyle::Neox,
            other => return Err(Error::new(Code::UnsupportedArch, format!("unknown model architecture: '{other}'"))),
        };
        known::plain_weights(g)?;
        let k = |s: &str| format!("{arch}.{s}");
        // Everything below computes with these numbers, so each has to be a possible size.
        let size = |s: &str, most: u64| g.get_u64(&k(s)).map(|v| checked(&k(s), v, most, Code::GgufCorrupt)).transpose();
        let need = |s: &str| -> Result<usize> {
            size(s, MAX_SIZE)?.ok_or_else(|| Error::new(Code::GgufCorrupt, format!("missing metadata {}", k(s))))
        };
        let n_embd = need("embedding_length")?;
        let n_head = need("attention.head_count")?;
        let mut n_head_kv = size("attention.head_count_kv", MAX_SIZE)?.unwrap_or(n_head);
        let head_dim = size("attention.key_length", MAX_SIZE)?.unwrap_or(n_embd / n_head);
        let n_rot = size("rope.dimension_count", MAX_SIZE)?.unwrap_or(head_dim);
        let factor = g.get_f64(&k("rope.scaling.factor")).unwrap_or(1.0) as f32;
        let n_ctx_train = size("context_length", MAX_TRAINED)?.unwrap_or(4096);
        let f = |s: &str| g.get_f64(&k(s)).map(|v| v as f32);
        let kind = g.get_str(&k("rope.scaling.type"));
        // Less than 0 says that it isn't set.
        if let Some(v) = f("rope.scaling.yarn_ext_factor").filter(|v| !(*v < 0.0 || *v == if kind == Some("yarn") { 1.0 } else { 0.0 })) {
            return Err(Error::new(Code::UnsupportedArch, format!("{} is {v}, which is not supported", k("rope.scaling.yarn_ext_factor"))));
        }
        // llama.cpp reads it for this type only.
        let log_multiplier = f("rope.scaling.yarn_log_multiplier").filter(|_| arch == "mistral3").unwrap_or(0.0);
        let scaling = match kind {
            None | Some("none") => RopeScaling::None,
            // llama3 scaling is stored in the rope_freqs tensor
            Some("linear") => RopeScaling::Linear { factor },
            Some("yarn") => RopeScaling::Yarn {
                factor,
                orig_ctx: g.get_u64(&k("rope.scaling.original_context_length")).map(|v| v as usize).unwrap_or(n_ctx_train),
                attn_factor: g.get_f64(&k("rope.scaling.attn_factor")).unwrap_or(1.0) as f32 / yarn_scale(factor, log_multiplier),
                beta_fast: f("rope.scaling.yarn_beta_fast").unwrap_or(32.0),
                beta_slow: f("rope.scaling.yarn_beta_slow").unwrap_or(1.0),
            },
            // LongRoPE keeps its factors in rope_factors_{short,long}.weight
            Some("longrope") => RopeScaling::None,
            Some(other) => {
                return Err(Error::new(Code::UnsupportedArch, format!("rope scaling '{other}' is not supported")));
            }
        };
        let scaling = rope_override().unwrap_or(scaling);
        // Dense models may say 0.
        let experts = |s: &str| if g.get_u64(&k(s)) == Some(0) { Ok(0) } else { size(s, MAX_SIZE).map(|v| v.unwrap_or(0)) };
        let mut x = Extra { n_expert: experts("expert_count")?, n_expert_used: experts("expert_used_count")?, ..Extra::default() };
        x.moe_sigmoid = g.get_u64(&k("expert_gating_func")) == Some(2);
        x.moe_norm = g.get(&k("expert_weights_norm")).and_then(|v| v.as_bool()).unwrap_or(true);
        x.moe_scale = f("expert_weights_scale").filter(|v| *v > 0.0).unwrap_or(1.0);
        x.moe_groups = g.get_u64(&k("expert_group_count")).map_or(1, |v| (v as usize).max(1));
        x.moe_groups_used = g.get_u64(&k("expert_group_used_count")).map_or(x.moe_groups, |v| (v as usize).clamp(1, x.moe_groups));
        if !matches!(scaling, RopeScaling::Yarn { .. }) {
            x.attn_factor = f("rope.scaling.attn_factor").unwrap_or(1.0);
        }
        x.orig_ctx = g.get_u64(&k("rope.scaling.original_context_length")).map(|v| v as usize);
        let blocks = need("block_count")?;
        if blocks > g.tensors.len() {
            return Err(Error::new(Code::GgufCorrupt, format!("{blocks} layers but only {} tensors", g.tensors.len())));
        }
        let (mut n_layer, mut freq_factors) = (blocks, None);
        match arch {
            "qwen35" | "qwen35moe" | "qwen4exp" => {
                // The last layers may guess tokens further ahead. The model runs without them.
                let ahead = g.get_u64(&k("nextn_predict_layers")).unwrap_or(0) as usize;
                x.nextn_predict_layers = ahead;
                n_layer = blocks.saturating_sub(ahead);
                if n_layer == 0 {
                    return Err(Error::new(Code::UnsupportedArch, "the file only holds layers that help another model guess ahead"));
                }
                let linear = delta_net::Plan::from_gguf(g, arch, blocks, n_layer)?;
                freq_factors = still_pairs(g, &k("rope.dimension_sections"), n_rot, head_dim)?;
                if arch == "qwen4exp" {
                    x.hyper = Some(hyper::Shape::from_gguf(g, arch, n_embd)?);
                    x.index = block_index::Plan::from_gguf(g, arch, blocks, n_rot)?;
                    x.ngrams = ngram::Plan::from_gguf(g, arch)?;
                    if let Some(p) = x.ngrams.as_ref().filter(|p| linear.layers.get(p.layer) != Some(&true)) {
                        return Err(Error::new(
                            Code::GgufCorrupt,
                            format!("the n-gram table is for layer {}, which has no linear attention", p.layer),
                        ));
                    }
                } else if (x.n_expert > 0) != (arch == "qwen35moe") {
                    return Err(Error::new(Code::GgufCorrupt, format!("{} experts in a model of the type {arch}", x.n_expert)));
                }
                x.linear = Some(linear);
            }
            "gemma2" | "gemma3" => {
                x.embd_scale = (n_embd as f32).sqrt();
                x.gelu = true;
                x.sliding_window = g.get_u64(&k("attention.sliding_window")).unwrap_or(0) as usize;
                if arch == "gemma2" {
                    x.windowed = all_but_each(2, n_layer);
                    x.attn_softcap = f("attn_logit_softcapping").unwrap_or(50.0);
                    x.final_softcap = f("final_logit_softcapping").unwrap_or(30.0);
                    if n_layer == 46 {
                        x.attn_scale = Some(1.0 / ((n_embd / n_head) as f32).sqrt());
                    }
                } else {
                    x.windowed = all_but_each(6, n_layer);
                    x.local_base = Some(10000.0);
                    // Google's own files have none, some models trained from them do.
                    x.final_softcap = f("final_logit_softcapping").unwrap_or(0.0);
                    // the 27B model scales queries by n_embd / n_head instead of the head size
                    if n_layer == 62 {
                        x.attn_scale = Some(1.0 / ((n_embd / n_head) as f32).sqrt());
                    }
                }
            }
            "gemma4" => {
                if !matches!(scaling, RopeScaling::None | RopeScaling::Linear { .. }) {
                    return Err(Error::new(Code::UnsupportedArch, "this rope scaling is not supported for Gemma 4"));
                }
                let plan = gemma4::Plan::from_gguf(g, n_layer, n_embd, n_head)?;
                x.embd_scale = (n_embd as f32).sqrt();
                x.gelu = true;
                x.final_softcap = plan.final_softcap;
                x.gemma4 = Some(plan);
            }
            "nemochonk" => {
                let plan = nemochonk::Plan::from_gguf(g, blocks)?;
                n_layer = plan.n_layer();
                x.n_expert_used = plan.experts_used();
                // A file without experts may still name their number.
                x.n_expert = if x.n_expert_used == 0 { 0 } else { x.n_expert };
                x.nemochonk = Some(plan);
            }
            "granite" | "granitemoe" => {
                // Granite Docling V2 may store trailing MTP layers (`nextn_predict_layers`) that the graph skips (llama.cpp 4a1463166).
                let ahead = g.get_u64(&k("nextn_predict_layers")).unwrap_or(0) as usize;
                x.nextn_predict_layers = ahead;
                n_layer = blocks.saturating_sub(ahead);
                if n_layer == 0 {
                    return Err(Error::new(Code::UnsupportedArch, "the file only holds layers that help another model guess ahead"));
                }
                x.embd_scale = f("embedding_scale").unwrap_or(1.0);
                x.attn_scale = f("attention.scale");
                x.residual_scale = f("residual_scale").unwrap_or(1.0);
                // Granite divides by it.
                x.logit_scale = 1.0 / f("logit_scale").unwrap_or(1.0);
            }
            "mistral3" => {
                let length = x.orig_ctx.unwrap_or(n_ctx_train);
                if let Some(by) = f("attention.temperature_scale").filter(|v| *v != 0.0) {
                    if length == 0 {
                        return Err(Error::new(Code::GgufCorrupt, format!("{} is 0", k("rope.scaling.original_context_length"))));
                    }
                    x.query_growth = Some(QueryGrowth { length, by });
                }
            }
            "minicpm" => {
                let plan = minicpm::Plan::from_gguf(g, arch, n_layer)?;
                (x.embd_scale, x.residual_scale, x.logit_scale) = (plan.embd_scale, plan.residual_scale, plan.logit_scale);
            }
            "minicpm5_moe" => {
                let plan = minicpm5::Plan::from_gguf(g, arch, n_layer)?;
                x.own_gate = Some(n_head * head_dim);
                x.moe_sigmoid = plan.sigmoid;
                (x.dense_first, x.dense_ff) = (plan.dense_first, plan.dense_ff);
            }
            "cohere2" => {
                let plan = cohere2::Plan::from_gguf(g, arch, n_layer)?;
                (x.centred, x.beside) = (Some(plan.eps), true);
                (x.windowed, x.sliding_window) = (plan.windowed, plan.window);
                // The position turns nothing in the layers that see the whole text.
                freq_factors = Some(vec![f32::INFINITY; n_rot / 2]);
                x.logit_scale = plan.logit_scale;
            }
            "lfm3" => {
                let plan = lfm3::Plan::from_gguf(g, arch, n_layer)?;
                n_head_kv = plan.n_head_kv;
                x.own_gate = Some(n_head);
                (x.convolves, x.reach) = (plan.convolves, plan.reach);
                (x.windowed, x.sliding_window) = (plan.windowed, plan.window);
                x.local_base = Some(plan.window_base);
            }
            "muse-glimmer" => {
                let plan = muse_glimmer::Plan::from_gguf(g, arch, n_layer)?;
                x.embd_norm = true;
                x.output_eps = Some(muse_glimmer::OUTPUT_EPS);
                x.own_gate = Some(n_head * head_dim);
                (x.windowed, x.sliding_window) = (plan.windowed, plan.window);
                x.local_base = Some(plan.window_base);
                // The position turns nothing in the layers that see the whole text.
                freq_factors = Some(vec![f32::INFINITY; n_rot / 2]);
                (x.logit_scale, x.final_softcap) = (plan.logit_scale, plan.softcap);
            }
            _ => {}
        }
        Ok(Meta {
            arch: arch.to_string(),
            style,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_rot,
            n_layer,
            n_ff: match if x.n_expert > 0 && x.nemochonk.is_none() { size("expert_feed_forward_length", MAX_SIZE)? } else { None } {
                Some(v) => v,
                _ if x.nemochonk.is_some() => x.nemochonk.as_ref().map_or(0, |plan| plan.n_ff()),
                // As in llama.cpp, the length is then that of all the experts that a token uses.
                _ if x.linear.is_some() && x.n_expert > 0 => need("feed_forward_length")? / x.n_expert_used.max(1),
                _ => match &x.gemma4 {
                    Some(plan) => plan.n_ff(),
                    None => need("feed_forward_length")?,
                },
            },
            n_ctx_train,
            eps: g.get_f64(&k("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5) as f32,
            rope_base: g.get_f64(&k("rope.freq_base")).unwrap_or(10000.0) as f32,
            scaling,
            freq_factors,
            x,
        })
    }

    /// Reads a Hugging Face `config.json`. Hugging Face llama weights are not permuted for
    /// adjacent-pair rope, so every architecture here uses split-half (neox) rotation.
    fn from_hf(cfg: &serde_json::Value) -> Result<Meta> {
        let bad = |what: &str| Error::new(Code::SafetensorsCorrupt, format!("config.json: {what}"));
        let size = |k: &str, most: u64| {
            cfg.get(k)
                .and_then(|v| v.as_u64())
                .map(|v| checked(&format!("config.json: {k}"), v, most, Code::SafetensorsCorrupt))
                .transpose()
        };
        let u = |k: &str| size(k, MAX_SIZE);
        let f = |k: &str| cfg.get(k).and_then(|v| v.as_f64());
        let model_type = cfg.get("model_type").and_then(|v| v.as_str()).ok_or_else(|| bad("model_type missing"))?;
        let arch = match model_type {
            "llama" | "mistral" | "qwen2" | "qwen3" => model_type,
            other => return Err(Error::new(Code::UnsupportedArch, format!("unknown model architecture: '{other}' for safetensors"))),
        };
        let n_embd = u("hidden_size")?.ok_or_else(|| bad("hidden_size missing"))?;
        let n_head = u("num_attention_heads")?.ok_or_else(|| bad("num_attention_heads missing"))?;
        let head_dim = u("head_dim")?.unwrap_or(n_embd / n_head);
        // transformers 5 keeps every setting of the positions in `rope_parameters`, and earlier versions keep the
        // base next to `rope_scaling`.
        let rope = cfg.get("rope_parameters").or_else(|| cfg.get("rope_scaling")).filter(|v| !v.is_null());
        let in_rope = |k: &str| rope.and_then(|r| r.get(k)).and_then(|v| v.as_f64());
        let partial = f("partial_rotary_factor").or_else(|| in_rope("partial_rotary_factor")).unwrap_or(1.0);
        let n_rot = ((head_dim as f64 * partial) as usize).min(head_dim) & !1;
        let n_ctx_train = size("max_position_embeddings", MAX_TRAINED)?.unwrap_or(4096);
        let rope_base = in_rope("rope_theta").or_else(|| f("rope_theta")).unwrap_or(10000.0) as f32;
        let mut scaling = RopeScaling::None;
        let mut freq_factors = None;
        if let Some(rs) = rope {
            let ty = rs.get("rope_type").or_else(|| rs.get("type")).and_then(|v| v.as_str()).unwrap_or("default");
            let g = |k: &str| rs.get(k).and_then(|v| v.as_f64());
            let factor = g("factor").unwrap_or(1.0) as f32;
            match ty {
                "default" => {}
                "linear" => scaling = RopeScaling::Linear { factor },
                "yarn" => {
                    scaling = RopeScaling::Yarn {
                        factor,
                        orig_ctx: rs
                            .get("original_max_position_embeddings")
                            .and_then(|v| v.as_u64())
                            .map(|v| v as usize)
                            .unwrap_or(n_ctx_train),
                        // The config gives the whole factor on cos and sin, which `rope_frequencies` multiplies by the one
                        // of YaRN.
                        attn_factor: g("attention_factor").map_or(1.0, |a| a as f32 / yarn_scale(factor, 1.0)),
                        beta_fast: g("beta_fast").unwrap_or(32.0) as f32,
                        beta_slow: g("beta_slow").unwrap_or(1.0) as f32,
                    }
                }
                "llama3" => {
                    let low = g("low_freq_factor").unwrap_or(1.0) as f32;
                    let high = g("high_freq_factor").unwrap_or(4.0) as f32;
                    let orig = g("original_max_position_embeddings").unwrap_or(8192.0) as f32;
                    freq_factors = Some(
                        (0..n_rot / 2)
                            .map(|i| {
                                let freq = rope_base.powf(-2.0 * i as f32 / n_rot as f32);
                                let wavelen = 2.0 * std::f32::consts::PI / freq;
                                if wavelen < orig / high {
                                    1.0
                                } else if wavelen > orig / low {
                                    factor
                                } else {
                                    let s = (orig / wavelen - low) / (high - low);
                                    1.0 / ((1.0 - s) / factor + s)
                                }
                            })
                            .collect(),
                    );
                }
                other => return Err(Error::new(Code::UnsupportedArch, format!("rope scaling '{other}' is not supported"))),
            }
        }
        Ok(Meta {
            arch: arch.to_string(),
            style: RopeStyle::Neox,
            n_embd,
            n_head,
            n_head_kv: u("num_key_value_heads")?.unwrap_or(n_head),
            head_dim,
            n_rot,
            n_layer: u("num_hidden_layers")?.ok_or_else(|| bad("num_hidden_layers missing"))?,
            n_ff: u("intermediate_size")?.ok_or_else(|| bad("intermediate_size missing"))?,
            n_ctx_train,
            eps: f("rms_norm_eps").unwrap_or(1e-5) as f32,
            rope_base,
            scaling,
            freq_factors,
            x: Extra::default(),
        })
    }
}

impl Model {
    /// Loads a GGUF file, a `.safetensors` file / index, or a Hugging Face model directory.
    pub fn load(path: &Path) -> Result<Model> {
        Self::load_with(path, None)
    }

    /// Like `load`, but moves the weight matrices the accelerator accepts into its memory.
    pub fn load_with(path: &Path, acc: Option<Arc<dyn Accel>>) -> Result<Model> {
        Self::load_from(path, acc, false)
    }

    /// Like `load`, for a model that the CPU is going to compute. The weights of a GGUF file are read from the disk
    /// while the rest loads, instead of a page at a time on the first token. The load ends when they are in memory,
    /// and `loading::share` says how far they are.
    pub fn load_for_cpu(path: &Path) -> Result<Model> {
        Self::load_from(path, None, true)
    }

    fn load_from(path: &Path, acc: Option<Arc<dyn Accel>>, read_ahead: bool) -> Result<Model> {
        let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase());
        if path.is_dir() || matches!(ext.as_deref(), Some("safetensors") | Some("json")) {
            Self::load_hf(path, acc, read_ahead)
        } else {
            Self::load_gguf(path, acc, read_ahead)
        }
    }

    fn load_gguf(path: &Path, acc: Option<Arc<dyn Accel>>, read_ahead: bool) -> Result<Model> {
        let start = Instant::now();
        let g = Gguf::open_with_weights(path)?;
        log::debug!("load: {} ms for the file's header", start.elapsed().as_millis());
        let file_bytes = g.size();
        let arch =
            g.get_str("general.architecture").ok_or_else(|| Error::new(Code::GgufCorrupt, "general.architecture missing"))?.to_string();
        let meta = Meta::from_gguf(&g, &arch)?;
        // The experts of a mixture are left out: they are read as they are chosen.
        let reading = read_ahead.then(|| g.read_ahead(|t| !t.name.contains("_exps."), crate::hardware::ram_available())).flatten();
        let start = Instant::now();
        let tok = Tokenizer::from_gguf(&g)?;
        log::debug!("load: {} ms for the tokenizer", start.elapsed().as_millis());
        let tmpl = ["tokenizer.chat_template", "tokenizer.chat_template.tool_use"].map(|key| g.get_str(key).map(String::from));
        let name = g
            .get_str("general.name")
            .map(String::from)
            .unwrap_or_else(|| path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
        let sampling = |(k, v): (&String, &Value)| Some((k.strip_prefix("general.sampling.")?.to_string(), v.clone()));
        let recommended = g.meta.iter().filter_map(sampling).collect();
        let model = Model { recommended, ..Self::build(Src::Gguf(g), meta, tok, tmpl, name, file_bytes, acc)? };
        if let Some(reading) = reading {
            reading.finish();
        }
        Ok(model)
    }

    fn load_hf(path: &Path, acc: Option<Arc<dyn Accel>>, read_ahead: bool) -> Result<Model> {
        let dir = if path.is_dir() { path.to_path_buf() } else { path.parent().unwrap_or(Path::new(".")).to_path_buf() };
        // A real one is a few kilobytes. Parsed JSON can take 16 times the room of its text.
        const MAX_CONFIG: u64 = 10 * 1024 * 1024;
        let cfg_bytes = crate::safetensors::read_limited(&dir.join("config.json"), MAX_CONFIG).map_err(|e| match e.code {
            Code::NotFound => Error::new(Code::NotFound, "config.json not found next to the weights"),
            code => Error::new(code, format!("config.json: {}", e.detail)),
        })?;
        let cfg: serde_json::Value =
            serde_json::from_slice(&cfg_bytes).map_err(|e| Error::new(Code::SafetensorsCorrupt, format!("config.json: {e}")))?;
        let weights = if path.is_dir() {
            let idx = dir.join("model.safetensors.index.json");
            if idx.exists() {
                idx
            } else {
                dir.join("model.safetensors")
            }
        } else if path.file_name().is_some_and(|n| n == "config.json") {
            dir.join("model.safetensors")
        } else {
            path.to_path_buf()
        };
        let ck = Checkpoint::open(&weights)?;
        let file_bytes = ck.shards.iter().map(|s| s.bytes().len() as u64).sum();
        let meta = Meta::from_hf(&cfg)?;
        // A file that does not fit would push itself out.
        let reading = (read_ahead && file_bytes < crate::hardware::ram_available())
            .then(|| ReadAhead::start(ck.shards.iter().map(|s| (s.bytes().clone(), 0..s.bytes().len())).collect()));
        if read_ahead && reading.is_none() {
            loading::skip();
        }
        let emb_rows = {
            let (_, t) = ck.tensor("model.embed_tokens.weight").ok_or_else(|| missing("token_embd.weight"))?;
            match t.shape[..] {
                [rows, cols] if cols == meta.n_embd as u64 => rows as usize,
                _ => return Err(Error::new(Code::SafetensorsCorrupt, format!("the embeddings have shape {:?}", t.shape))),
            }
        };
        let tok = Tokenizer::from_hf_dir(&dir, emb_rows)?;
        let tmpl = std::fs::read(dir.join("tokenizer_config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .map_or([None, None], |c| templates(&c["chat_template"]));
        let name = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let model = Self::build(Src::St(ck), meta, tok, tmpl, name, file_bytes, acc)?;
        if let Some(reading) = reading {
            reading.finish();
        }
        Ok(model)
    }

    fn build(
        src: Src,
        m: Meta,
        tok: Tokenizer,
        templates: [Option<String>; 2],
        name: String,
        file_bytes: u64,
        acc: Option<Arc<dyn Accel>>,
    ) -> Result<Model> {
        if acc.is_some() {
            // The table with vectors for each token stays in the file, so no card ever gets it.
            let table = match &src {
                Src::Gguf(g) => g.tensor("per_layer_token_embd.weight").map_or(0, |t| t.nbytes),
                Src::St(_) => 0,
            };
            loading::expect(file_bytes - table);
        }
        let off = |m: Mat| m.offload(acc.as_ref());
        let Meta {
            arch,
            style,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_rot,
            n_layer,
            n_ff,
            n_ctx_train,
            eps,
            rope_base,
            scaling,
            freq_factors,
            x,
        } = m;
        if n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0 {
            return Err(Error::new(Code::GgufCorrupt, "inconsistent attention head counts"));
        }
        if n_rot == 0 || n_rot > head_dim || n_rot % 2 != 0 {
            return Err(Error::new(Code::GgufCorrupt, "invalid rope dimension count"));
        }
        let n_vocab = tok.n_vocab();
        let rope_scale = if let RopeScaling::Linear { factor } = scaling { factor } else { 1.0 };
        let hp = Hparams {
            arch: arch.clone(),
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            n_rot,
            n_ctx_train,
            n_vocab,
            eps,
            output_eps: x.output_eps.unwrap_or(eps),
            rope_base,
            rope_scale,
            rope_style: style,
            embd_scale: x.embd_scale,
            embd_norm: x.embd_norm,
            gelu: x.gelu,
            sliding_window: x.sliding_window,
            windowed: x.windowed,
            attn_scale: x.attn_scale.unwrap_or(1.0 / (head_dim as f32).sqrt()),
            attn_softcap: x.attn_softcap,
            final_softcap: x.final_softcap,
            residual_scale: x.residual_scale,
            logit_scale: x.logit_scale,
            n_expert: x.n_expert,
            n_expert_used: x.n_expert_used,
            nextn_predict_layers: x.nextn_predict_layers,
        };
        if x.n_expert > 0 && (x.n_expert_used == 0 || x.n_expert_used > x.n_expert) {
            return Err(Error::new(Code::GgufCorrupt, "invalid expert counts"));
        }
        let split = acc
            .as_ref()
            .and_then(|a| a.memory_budget())
            .filter(|_| x.n_expert == 0 && x.gemma4.is_none() && x.nemochonk.is_none() && n_layer > 0)
            .map(|vram_available| {
                let layer_bytes = layer_weight_bytes(&src, n_layer);
                let tied_output = !src.has("output.weight");
                let kv_per_token = (n_layer as u64) * 2 * (n_head_kv * head_dim) as u64 * 4;
                crate::plan::plan_dense_split(&crate::plan::DenseSplitInputs {
                    layer_bytes,
                    embd_bytes: tensor_bytes(&src, "token_embd.weight"),
                    output_bytes: if tied_output { 0 } else { tensor_bytes(&src, "output.weight") },
                    tied_output,
                    projector_bytes: 0,
                    kv_per_token,
                    state_bytes: 0,
                    n_ctx: n_ctx_train.min(4096),
                    vram_available,
                    vram_reserve: 0,
                    ram_available: crate::hardware::ram_available(),
                    ram_reserve: 0,
                    scratch_bytes: 64 << 20,
                })
            });
        let embd_acc = split.as_ref().map_or(acc.as_ref(), |s| if s.gpu_embd { acc.as_ref() } else { None });
        let out_acc = split.as_ref().map_or(acc.as_ref(), |s| if s.gpu_output { acc.as_ref() } else { None });
        let embd = src.mat("token_embd.weight", n_embd, n_vocab)?.offload(embd_acc);
        let out = if src.has("output.weight") {
            src.mat("output.weight", n_embd, n_vocab)?.offload(out_acc)
        } else {
            Mat {
                bytes: embd.bytes.clone(),
                start: embd.start,
                ty: embd.ty,
                rows: embd.rows,
                cols: embd.cols,
                rb: embd.rb,
                gpu: embd.gpu.clone(),
            }
        };
        let entry = |norm: &str, hyper: &str, returns: bool| match x.hyper {
            Some(shape) => HyperConnection::load(&src, hyper, shape, n_embd, returns, off).map(Entry::Hyper),
            None => {
                let scales = src.f32_tensor(norm, n_embd)?;
                Ok(match x.centred {
                    Some(eps) => Entry::Centred(Centred { offsets: vec![0.0; scales.len()], scales, eps }),
                    None => Entry::Norm(scales),
                })
            }
        };
        let out_norm = entry("output_norm.weight", "output_hc", false)?;
        let (qd, kvd) = (n_head * head_dim, n_head_kv * head_dim);
        let gemma4 = x.gemma4.as_ref().map(|plan| {
            let freqs = |factors: &[f32]| rope_frequencies(rope_base, n_rot, Some(factors), scaling).0;
            Gemma4::load(&src, plan, [n_embd, n_head, n_vocab], freqs, off)
        });
        let gemma4 = gemma4.transpose()?;
        let nemochonk = x.nemochonk.as_ref().map(|plan| NemoChonk::load(&src, plan, n_embd, n_head, off)).transpose()?;
        let n_plain = if gemma4.is_some() || nemochonk.is_some() { 0 } else { n_layer };
        // Grows with the layers that the file really has.
        let mut layers = Vec::new();
        for i in 0..n_plain {
            let layer_acc = select_layer_acc(split.as_ref(), i, acc.as_ref());
            let off = |m: Mat| m.offload(layer_acc);
            let b = |s: &str| format!("blk.{i}.{s}");
            let mixer = match &x.linear {
                Some(plan) if plan.layers[i] => {
                    let ngrams = x.ngrams.as_ref().filter(|p| p.layer == i);
                    let ngrams = ngrams.map(|p| Ngrams::load(&src, p, out_norm.streams(), n_embd, off)).transpose()?;
                    Mixer::Linear(DeltaNet::load(&src, i, plan, ngrams, n_embd, off)?)
                }
                _ if x.convolves.get(i) == Some(&true) => Mixer::Convolution(ShortConv::load(&src, i, x.reach, n_embd, off)?),
                _ => {
                    let gate = match x.own_gate {
                        Some(rows) => Some(Gate::Own(off(src.mat(&b("attn_gate.weight"), n_embd, rows)?))),
                        None => x.linear.is_some().then_some(Gate::InQuery),
                    };
                    let q_rows = if matches!(gate, Some(Gate::InQuery)) { 2 * qd } else { qd };
                    let (wq, wk, wv) = if src.has(&b("attn_qkv.weight")) {
                        let f = off(src.mat(&b("attn_qkv.weight"), n_embd, q_rows + 2 * kvd)?);
                        (f.sub(0, q_rows), f.sub(q_rows, kvd), f.sub(q_rows + kvd, kvd))
                    } else {
                        (
                            off(src.mat(&b("attn_q.weight"), n_embd, q_rows)?),
                            off(src.mat(&b("attn_k.weight"), n_embd, kvd)?),
                            off(src.mat(&b("attn_v.weight"), n_embd, kvd)?),
                        )
                    };
                    let head_norm = |name: &str| match x.linear.is_some() {
                        true => src.f32_tensor(&b(name), head_dim).map(Some),
                        false => src.opt_f32(&b(name), head_dim),
                    };
                    Mixer::Attention(FullAttention {
                        gate,
                        wq,
                        wk,
                        wv,
                        wo: off(src.mat(&b("attn_output.weight"), qd, n_embd)?),
                        bq: src.opt_f32(&b("attn_q.bias"), q_rows)?,
                        bk: src.opt_f32(&b("attn_k.bias"), kvd)?,
                        bv: src.opt_f32(&b("attn_v.bias"), kvd)?,
                        q_norm: head_norm("attn_q_norm.weight")?,
                        k_norm: head_norm("attn_k_norm.weight")?,
                        sinks: src.opt_f32(&b("attn_sinks.weight"), n_head)?,
                        index: match &x.index {
                            Some(plan) if plan.layers[i] => {
                                let turns = rope_frequencies(rope_base, n_rot, None, scaling).0;
                                Some(Index::load(&src, i, plan, n_embd, turns, off)?)
                            }
                            Some(_) => {
                                Index::skip(&src, i);
                                None
                            }
                            None => None,
                        },
                    })
                }
            };
            let dense = i < x.dense_first;
            let n_ff = if dense { x.dense_ff } else { n_ff };
            let ffn = if x.n_expert > 0 && !dense {
                let ne = x.n_expert;
                let stacked = |name: &str, cols, rows| src.mat3(&b(name), cols, rows, ne).map(|m| Experts::stacked(off(m), rows));
                // Newer files may join the two matrices of each expert that multiply the same input.
                let (gate, up) = if src.has(&b("ffn_gate_up_exps.weight")) {
                    let all = off(src.mat3(&b("ffn_gate_up_exps.weight"), n_embd, 2 * n_ff, ne)?);
                    let up = all.sub(n_ff, all.rows - n_ff);
                    (Experts { all, step: 2 * n_ff, rows: n_ff }, Experts { all: up, step: 2 * n_ff, rows: n_ff })
                } else {
                    (stacked("ffn_gate_exps.weight", n_embd, n_ff)?, stacked("ffn_up_exps.weight", n_embd, n_ff)?)
                };
                let shared_ff = src.dim1(&b("ffn_gate_shexp.weight"));
                if x.linear.is_some() && shared_ff.is_none() {
                    return Err(missing(&b("ffn_gate_shexp.weight")));
                }
                Ffn::Moe(Moe {
                    router: src.mat(&b("ffn_gate_inp.weight"), n_embd, ne)?,
                    gate,
                    up,
                    down: stacked("ffn_down_exps.weight", n_ff, n_embd)?,
                    route: Routing {
                        sigmoid: x.moe_sigmoid,
                        bias: src.opt_f32(&b("exp_probs_b.bias"), ne)?,
                        norm_w: x.moe_norm,
                        scale: x.moe_scale,
                        n_group: x.moe_groups,
                        group_used: x.moe_groups_used,
                    },
                    shared: match shared_ff {
                        Some(ffs) => Some(Shared {
                            gate: off(src.mat(&b("ffn_gate_shexp.weight"), n_embd, ffs)?),
                            up: off(src.mat(&b("ffn_up_shexp.weight"), n_embd, ffs)?),
                            down: off(src.mat(&b("ffn_down_shexp.weight"), ffs, n_embd)?),
                            gate_inp: match x.linear {
                                Some(_) => Some(src.f32_tensor(&b("ffn_gate_inp_shexp.weight"), n_embd)?),
                                None => src.opt_f32(&b("ffn_gate_inp_shexp.weight"), n_embd)?,
                            },
                        }),
                        None => None,
                    },
                })
            } else if src.has(&b("ffn_gate.weight")) {
                Ffn::Dense {
                    gate: off(src.mat(&b("ffn_gate.weight"), n_embd, n_ff)?),
                    up: off(src.mat(&b("ffn_up.weight"), n_embd, n_ff)?),
                    down: off(src.mat(&b("ffn_down.weight"), n_ff, n_embd)?),
                }
            } else {
                // fused [gate; up] projection (Phi-3)
                let f = off(src.mat(&b("ffn_up.weight"), n_embd, 2 * n_ff)?);
                Ffn::Dense { gate: f.sub(0, n_ff), up: f.sub(n_ff, n_ff), down: off(src.mat(&b("ffn_down.weight"), n_ff, n_embd)?) }
            };
            // Qwen 3.5 has the name from its checkpoints, where "post attention" says where the layer stands. It norms
            // the input of the feed-forward network and not the output of the attention.
            let (ffn_norm, attn_post_norm) = match x.linear {
                Some(_) => ("post_attention_norm.weight", None),
                None => ("ffn_norm.weight", src.opt_f32(&b("post_attention_norm.weight"), n_embd)?),
            };
            layers.push(Layer {
                attn_norm: entry(&b("attn_norm.weight"), &b("hc_attn"), true)?,
                mixer,
                ffn_norm: if x.beside { None } else { Some(entry(&b(ffn_norm), &b("hc_ffn"), true)?) },
                attn_post_norm,
                ffn_post_norm: src.opt_f32(&b("post_ffw_norm.weight"), n_embd)?,
                ffn,
            });
        }
        // Load trailing `blk.{n_layer}` MTP prediction block for `qwen4exp` when all its tensors are present.
        let mtp = if arch == "qwen4exp" && src.has(&format!("blk.{n_layer}.nextn.eh_proj.weight")) && x.n_expert > 0 {
            let load_mtp = || -> Result<MtpBlock> {
                let b = |name: &str| format!("blk.{n_layer}.{name}");
                let hc = x.hyper.map_or(1, |s| s.streams);
                let mtp_enorm = src.f32_tensor(&b("nextn.enorm.weight"), n_embd)?;
                let mtp_hnorm = src.f32_tensor(&b("nextn.hnorm.weight"), hc * n_embd)?;
                let eh_proj = off(src.mat(&b("nextn.eh_proj.weight"), 2 * n_embd, n_embd)?);
                let hc_head = entry("", &b("nextn.hc_head"), false)?;
                let mtp_kvd = src.dim1(&b("attn_k.weight")).ok_or_else(|| missing(&b("attn_k.weight")))?;
                let mtp_q_rows = src.dim1(&b("attn_q.weight")).ok_or_else(|| missing(&b("attn_q.weight")))?;
                let mtp_hd = match &src {
                    Src::Gguf(g) => {
                        g.tensor(&b("attn_q_norm.weight")).and_then(|t| t.dims.first().copied()).map(|v| v as usize).unwrap_or(head_dim)
                    }
                    Src::St(_) => head_dim,
                };
                let mtp_n_head_kv = mtp_kvd / mtp_hd;
                let mtp_n_head = mtp_q_rows / (2 * mtp_hd);
                let mtp_qd = mtp_n_head * mtp_hd;
                let wq = off(src.mat(&b("attn_q.weight"), n_embd, mtp_q_rows)?);
                let wk = off(src.mat(&b("attn_k.weight"), n_embd, mtp_kvd)?);
                let wv = off(src.mat(&b("attn_v.weight"), n_embd, mtp_kvd)?);
                let wo = off(src.mat(&b("attn_output.weight"), mtp_qd, n_embd)?);
                let q_norm = Some(src.f32_tensor(&b("attn_q_norm.weight"), mtp_hd)?);
                let k_norm = Some(src.f32_tensor(&b("attn_k_norm.weight"), mtp_hd)?);
                let index = match &x.index {
                    Some(plan) if src.has(&b("indexer.k_proj.weight")) => {
                        let turns = rope_frequencies(rope_base, n_rot, None, scaling).0;
                        Some(Index::load(&src, n_layer, plan, n_embd, turns, off)?)
                    }
                    _ => None,
                };
                let ne = x.n_expert;
                let mtp_n_ff = src.dim1(&b("ffn_gate_exps.weight")).unwrap_or(n_ff);
                let stacked = |name: &str, cols, rows| src.mat3(&b(name), cols, rows, ne).map(|m| Experts::stacked(off(m), rows));
                let shared_ff = src.dim1(&b("ffn_gate_shexp.weight"));
                let mtp_ffn = Ffn::Moe(Moe {
                    router: src.mat(&b("ffn_gate_inp.weight"), n_embd, ne)?,
                    gate: stacked("ffn_gate_exps.weight", n_embd, mtp_n_ff)?,
                    up: stacked("ffn_up_exps.weight", n_embd, mtp_n_ff)?,
                    down: stacked("ffn_down_exps.weight", mtp_n_ff, n_embd)?,
                    route: Routing {
                        sigmoid: x.moe_sigmoid,
                        bias: src.opt_f32(&b("exp_probs_b.bias"), ne)?,
                        norm_w: x.moe_norm,
                        scale: x.moe_scale,
                        n_group: x.moe_groups,
                        group_used: x.moe_groups_used,
                    },
                    shared: match shared_ff {
                        Some(ffs) => Some(Shared {
                            gate: off(src.mat(&b("ffn_gate_shexp.weight"), n_embd, ffs)?),
                            up: off(src.mat(&b("ffn_up_shexp.weight"), n_embd, ffs)?),
                            down: off(src.mat(&b("ffn_down_shexp.weight"), ffs, n_embd)?),
                            gate_inp: src.opt_f32(&b("ffn_gate_inp_shexp.weight"), n_embd)?,
                        }),
                        None => None,
                    },
                });
                Ok(MtpBlock {
                    enorm: mtp_enorm,
                    hnorm: mtp_hnorm,
                    eh_proj,
                    hc_head,
                    layer: Layer {
                        attn_norm: entry(&b("attn_norm.weight"), &b("hc_attn"), true)?,
                        mixer: Mixer::Attention(FullAttention {
                            gate: Some(Gate::InQuery),
                            wq,
                            wk,
                            wv,
                            wo,
                            bq: None,
                            bk: None,
                            bv: None,
                            q_norm,
                            k_norm,
                            sinks: None,
                            index,
                        }),
                        ffn_norm: Some(entry(&b("ffn_norm.weight"), &b("hc_ffn"), true)?),
                        attn_post_norm: None,
                        ffn_post_norm: None,
                        ffn: mtp_ffn,
                    },
                    n_head: mtp_n_head,
                    n_head_kv: mtp_n_head_kv,
                    head_dim: mtp_hd,
                })
            };
            match load_mtp() {
                Ok(mb) => Some(Box::new(mb)),
                Err(e) if e.code == Code::MissingTensor => None,
                Err(e) => return Err(e),
            }
        } else {
            None
        };
        let freq_factors = match freq_factors {
            Some(f) => Some(f),
            None => src.opt_f32("rope_freqs.weight", n_rot / 2)?,
        };
        let (mut inv_freq, mut rope_mscale) = rope_frequencies(rope_base, n_rot, freq_factors.as_deref(), scaling);
        if !matches!(scaling, RopeScaling::Yarn { .. }) {
            rope_mscale = x.attn_factor;
        }
        let mut long_rope = None;
        if src.has("rope_factors_long.weight") && src.has("rope_factors_short.weight") {
            let short = src.f32_tensor("rope_factors_short.weight", n_rot / 2)?;
            let long = src.f32_tensor("rope_factors_long.weight", n_rot / 2)?;
            inv_freq = rope_frequencies(rope_base, n_rot, Some(&short), RopeScaling::None).0;
            let long = rope_frequencies(rope_base, n_rot, Some(&long), RopeScaling::None).0;
            long_rope = Some((x.orig_ctx.unwrap_or(n_ctx_train), long));
        }
        known::OTHER_TASKS.iter().for_each(|name| src.skip(name));
        known::weights(&src, n_layer)?;
        let local_base = x.local_base.unwrap_or(rope_base);
        let inv_freq_local = rope_frequencies(local_base, n_rot, None, RopeScaling::None).0;
        let tk = |id: Option<u32>| id.map(|i| tok.tokens[i as usize].clone()).unwrap_or_default();
        let compile = |t: &String| ChatTemplate::new(t, &tk(tok.bos), &tk(tok.eos));
        let [template, tool_template] = templates.map(|t| t.filter(|t| !t.is_empty()));
        let template = template.or_else(|| tool_template.clone()).as_ref().map(compile).transpose()?;
        // Without it the model can still chat, as in llama.cpp.
        let tool_template = tool_template.as_ref().and_then(|t| {
            compile(t).inspect_err(|e| log::warn!("the chat template for tools is left out: {}: {}", e.message, e.detail)).ok()
        });
        Ok(Model {
            hp,
            tok,
            template,
            tool_template,
            name,
            recommended: HashMap::new(),
            file_bytes,
            embd,
            out_norm,
            out,
            layers,
            mtp,
            gemma4,
            nemochonk,
            inv_freq,
            inv_freq_local,
            rope_mscale,
            query_growth: x.query_growth,
            long_rope,
            graph: None,
        })
    }

    /// Moves the model to a device that runs whole tokens, and returns how it runs there. On an error the model
    /// stays as it was.
    pub fn use_graph(&mut self, dev: &dyn GraphDevice) -> std::result::Result<String, LoadError> {
        let graph = dev.load(&self.decoder()?)?;
        let name = graph.name();
        self.graph = Some(graph);
        Ok(name)
    }

    /// Times of the graph backend's matrix kernels, or `None` when the model runs elsewhere.
    pub fn measure_kernels(&self) -> Result<Option<Vec<StepTime>>> {
        let measured = self.graph.as_ref().map(|g| g.measure_kernels()).transpose();
        measured.map_err(|e| Error::new(Code::DeviceLost, "the GPU stopped while it was measured").with_detail(e))
    }

    /// Fills `x` with the embeddings of `toks`, which must be in the vocabulary.
    fn embed(&self, toks: &[u32], x: &mut [f32]) {
        // Fewer rows per thread take less time than waking it.
        const ROWS: usize = 64;
        let d = self.hp.n_embd;
        crate::cpu::pool().chunks(x, ROWS * d, |i, part| {
            for (x, &id) in part.chunks_exact_mut(d).zip(&toks[i * ROWS..]) {
                dequantize_row(self.embd.ty, self.embd.row(id as usize), x);
                if self.hp.embd_scale != 1.0 {
                    x.iter_mut().for_each(|v| *v *= self.hp.embd_scale);
                }
            }
        });
    }

    /// The model as a plain Llama decoder, or what it has that such a decoder lacks.
    fn decoder(&self) -> std::result::Result<Decoder<'_>, String> {
        const CENTRED: &str = "norms that take the mean away";
        const SHARED: &str = "one norm for both blocks of a layer";
        let hp = &self.hp;
        let extras = [
            (self.gemma4.is_some(), "layers that share keys and values"),
            (self.nemochonk.is_some(), "the layers of NemoChonk"),
            (self.long_rope.is_some(), "LongRoPE"),
            (hp.embd_norm, "a norm after the embeddings"),
            (hp.output_eps != hp.eps, "output norms with an epsilon of their own"),
            (hp.residual_scale != 1.0 || hp.logit_scale != 1.0, "residual or logit scales"),
            (matches!(self.out_norm, Entry::Centred(_)), CENTRED),
            (self.layers.iter().any(|l| l.ffn_norm.is_none()), SHARED),
        ];
        let unsupported = |what: &str| format!("the model uses {what}, which the whole-token graph does not support");
        // All of them, so that one never hides another.
        let lacks: Vec<&str> = extras.iter().filter(|(has, _)| *has).map(|(_, what)| *what).collect();
        if !lacks.is_empty() {
            return Err(unsupported(&lacks.join(" and ")));
        }
        let attention = |a: &'_ FullAttention| -> std::result::Result<(), String> {
            let extras = [
                (a.bq.is_some() || a.bk.is_some() || a.bv.is_some(), "attention biases"),
                (a.sinks.is_some(), "attention sinks"),
                (matches!(a.gate, Some(Gate::Own(_))), "a matrix for the gate on the attention output"),
            ];
            extras.iter().find(|(has, _)| *has).map_or(Ok(()), |(_, what)| Err(unsupported(what)))
        };
        let centred = || unsupported(CENTRED);
        let mut layers = Vec::with_capacity(self.layers.len());
        for (i, l) in self.layers.iter().enumerate() {
            let mixer = match &l.mixer {
                Mixer::Attention(a) => {
                    attention(a)?;
                    DecoderMixer::Attention(DecoderAttention {
                        wq: a.wq.weight(),
                        wk: a.wk.weight(),
                        wv: a.wv.weight(),
                        wo: a.wo.weight(),
                        gated: a.gate.is_some(),
                        view: hp.layer_is_local(i) as usize,
                        q_norm: a.q_norm.as_deref(),
                        k_norm: a.k_norm.as_deref(),
                        index: a.index.as_ref().map(Index::weights),
                    })
                }
                Mixer::Linear(net) => DecoderMixer::Linear(net.weights()),
                Mixer::Convolution(_) => return Err(unsupported("short convolutions")),
            };
            let (ffn, shared, experts) = match &l.ffn {
                Ffn::Dense { gate, up, down } => {
                    (DecoderFfn::Dense { gate: gate.weight(), up: up.weight(), down: down.weight() }, None, None)
                }
                Ffn::Moe(moe) => (
                    DecoderFfn::Experts,
                    moe.shared.as_ref().map(|s| DecoderShared {
                        gate: s.gate.weight(),
                        up: s.up.weight(),
                        down: s.down.weight(),
                        gate_s: s.gate_inp.as_deref(),
                    }),
                    Some(DecoderExperts {
                        router: moe.router.weight(),
                        gate: moe.gate.all.weight(),
                        up: moe.up.all.weight(),
                        down: moe.down.all.weight(),
                        expert_rows: moe.gate.rows,
                        expert_step: moe.gate.step,
                        n_expert: hp.n_expert,
                        n_expert_used: hp.n_expert_used,
                        sigmoid: moe.route.sigmoid,
                        bias: moe.route.bias.as_deref(),
                        norm_w: moe.route.norm_w,
                        scale: moe.route.scale,
                        n_group: moe.route.n_group,
                        group_used: moe.route.group_used,
                    }),
                ),
            };
            if l.attn_norm.streams() > 1 && (l.attn_post_norm.is_some() || l.ffn_post_norm.is_some()) {
                return Err(unsupported("output norms with hyper-connections"));
            }
            layers.push(DecoderLayer {
                mixer_entry: l.attn_norm.weights().ok_or_else(centred)?,
                mixer,
                attn_post_norm: l.attn_post_norm.as_deref(),
                ffn_entry: l.ffn_norm.as_ref().ok_or_else(|| unsupported(SHARED))?.weights().ok_or_else(centred)?,
                ffn,
                shared,
                experts,
                ffn_post_norm: l.ffn_post_norm.as_deref(),
            });
        }
        let mut views = vec![DecoderView { window: None, inv_freq: &self.inv_freq, rope_mscale: self.rope_mscale }];
        if (0..self.layers.len()).any(|i| hp.layer_is_local(i)) {
            views.push(DecoderView { window: Some(hp.sliding_window), inv_freq: &self.inv_freq_local, rope_mscale: 1.0 });
        }
        let mtp = match self.mtp.as_deref() {
            Some(mb) => {
                let (mixer, ffn, shared, experts) = match (&mb.layer.mixer, &mb.layer.ffn) {
                    (Mixer::Attention(a), Ffn::Moe(moe)) => (
                        DecoderMixer::Attention(DecoderAttention {
                            wq: a.wq.weight(),
                            wk: a.wk.weight(),
                            wv: a.wv.weight(),
                            wo: a.wo.weight(),
                            gated: a.gate.is_some(),
                            view: 0,
                            q_norm: a.q_norm.as_deref(),
                            k_norm: a.k_norm.as_deref(),
                            index: a.index.as_ref().map(Index::weights),
                        }),
                        DecoderFfn::Experts,
                        moe.shared.as_ref().map(|s| DecoderShared {
                            gate: s.gate.weight(),
                            up: s.up.weight(),
                            down: s.down.weight(),
                            gate_s: s.gate_inp.as_deref(),
                        }),
                        Some(DecoderExperts {
                            router: moe.router.weight(),
                            gate: moe.gate.all.weight(),
                            up: moe.up.all.weight(),
                            down: moe.down.all.weight(),
                            expert_rows: moe.gate.rows,
                            expert_step: moe.gate.step,
                            n_expert: hp.n_expert,
                            n_expert_used: hp.n_expert_used,
                            sigmoid: moe.route.sigmoid,
                            bias: moe.route.bias.as_deref(),
                            norm_w: moe.route.norm_w,
                            scale: moe.route.scale,
                            n_group: moe.route.n_group,
                            group_used: moe.route.group_used,
                        }),
                    ),
                    _ => return Err("unexpected MTP layer structure".into()),
                };
                Some(Box::new(MtpLayer {
                    enorm: &mb.enorm,
                    hnorm: &mb.hnorm,
                    eh_proj: mb.eh_proj.weight(),
                    hc_head: mb.hc_head.weights().ok_or_else(centred)?,
                    layer: DecoderLayer {
                        mixer_entry: mb.layer.attn_norm.weights().ok_or_else(centred)?,
                        mixer,
                        attn_post_norm: None,
                        ffn_entry: mb.layer.ffn_norm.as_ref().ok_or_else(|| unsupported(SHARED))?.weights().ok_or_else(centred)?,
                        ffn,
                        shared,
                        experts: None,
                        ffn_post_norm: None,
                    },
                    n_head: mb.n_head,
                    n_head_kv: mb.n_head_kv,
                    head_dim: mb.head_dim,
                    experts,
                }))
            }
            None => None,
        };
        Ok(Decoder {
            n_embd: hp.n_embd,
            n_ff: hp.n_ff,
            n_head: hp.n_head,
            n_head_kv: hp.n_head_kv,
            head_dim: hp.head_dim,
            n_vocab: hp.n_vocab,
            eps: hp.eps,
            attn_scale: hp.attn_scale,
            attn_softcap: hp.attn_softcap,
            views,
            halves: hp.rope_style == RopeStyle::Neox,
            query_growth: self.query_growth,
            streams: self.out_norm.streams(),
            gelu: hp.gelu,
            layers,
            out_entry: self.out_norm.weights().ok_or_else(centred)?,
            out: self.out.weight(),
            nextn_predict_layers: hp.nextn_predict_layers,
            mtp,
        })
    }

    /// What each layer remembers besides a key/value cache.
    fn keeps(&self) -> Vec<Sizes> {
        match &self.nemochonk {
            Some(nemo) => nemo.keeps(),
            None => self.layers.iter().map(|l| l.mixer.keeps()).collect(),
        }
    }

    /// Whether each layer has a key/value cache.
    fn cached(&self) -> impl Iterator<Item = bool> + '_ {
        self.layers.iter().map(|l| matches!(l.mixer, Mixer::Attention(_)))
    }

    /// The index of each layer, `None` where there is none.
    fn indexes(&self) -> impl Iterator<Item = Option<&Index>> {
        self.layers.iter().map(|l| match &l.mixer {
            Mixer::Attention(a) => a.index.as_ref(),
            Mixer::Linear(_) | Mixer::Convolution(_) => None,
        })
    }

    /// The cache type that a session gets when it asks for `kv`. Q8_0 needs heads whose size is a multiple of 32.
    pub fn kv_type(&self, kv: KvType) -> KvType {
        if self.hp.head_dim % 32 == 0 {
            kv
        } else {
            KvType::F16
        }
    }

    /// Cache bytes needed per token position across all layers (f16).
    pub fn kv_bytes_per_token(&self) -> u64 {
        if let Some(g) = &self.gemma4 {
            return g.cache_bytes(self.hp.n_ctx_train).0;
        }
        if let Some(nemo) = &self.nemochonk {
            return nemo.kv_bytes_per_token();
        }
        let cached = self.cached().filter(|c| *c).count();
        (cached * 2 * self.hp.n_head_kv * self.hp.head_dim * 2) as u64 + self.indexes().flatten().map(|i| i.bytes_per_token()).sum::<u64>()
    }

    /// Cache bytes needed per token position when the cache is of type `kv`. Q8_0 makes the keys and values smaller,
    /// but not the keys of a block index.
    pub fn cache_bytes_per_token(&self, kv: KvType) -> u64 {
        let all = self.kv_bytes_per_token();
        if self.kv_type(kv) == KvType::F16 {
            return all;
        }
        let index = match &self.nemochonk {
            Some(nemo) => nemo.index_bytes_per_token(),
            None => self.indexes().flatten().map(|i| i.bytes_per_token()).sum(),
        };
        (all - index) * 34 / 64 + index
    }

    /// Bytes of the file that have to be in memory while the model runs.
    pub fn bytes_to_load(&self) -> u64 {
        self.file_bytes - self.bytes_read_as_needed()
    }

    /// The n-gram inputs of the layers that have one.
    fn ngrams(&self) -> impl Iterator<Item = &Ngrams> {
        self.layers.iter().filter_map(|l| match &l.mixer {
            Mixer::Linear(net) => net.ngrams.as_ref(),
            _ => None,
        })
    }

    /// Bytes of weights that don't have to stay in memory, as a token only needs a few rows of them: the
    /// n-gram table and the per-layer embeddings.
    pub fn bytes_read_as_needed(&self) -> u64 {
        self.ngrams().map(|n| n.table_bytes()).sum::<u64>() + self.gemma4.as_ref().map_or(0, |g| g.table_bytes())
    }

    /// Bytes that a session needs whatever the length of its text: what linear attention remembers, and the caches of
    /// the layers of Gemma 4 that see a window, with the copies of them.
    pub fn memory_bytes(&self) -> u64 {
        Memory::bytes(&self.keeps()) + self.gemma4.as_ref().map_or(0, |g| g.cache_bytes(self.hp.n_ctx_train).1)
    }
}

/// `out[t * rows + r]` becomes row `r` of the matrix times row `t` of `x`.
pub(crate) struct Job<'a> {
    pub mat: &'a Mat,
    pub x: &'a [f32],
    pub out: &'a mut [f32],
}

/// Computes the products of matrices that live on an accelerator and returns the jobs that are left for the CPU.
fn accelerated(jobs: Vec<Job>) -> Vec<Job> {
    let (mut acc, mut mats, mut products, mut left) = (None, Vec::new(), Vec::new(), Vec::new());
    for j in jobs {
        let Some(g) = &j.mat.gpu else {
            left.push(j);
            continue;
        };
        acc = Some(&g.acc);
        mats.push(j.mat);
        let n = j.x.len() / j.mat.cols;
        products.push(accel::Product { id: g.id, row0: g.row0, rows: j.mat.rows, x: j.x, n, out: j.out, done: false });
    }
    let Some(acc) = acc else { return left };
    acc.matmul_all(&mut products);
    left.extend(mats.into_iter().zip(products).filter(|(_, p)| !p.done).map(|(mat, p)| Job { mat, x: p.x, out: p.out }));
    left
}

/// The CPU, its threads, and the inputs of the products in progress as the weights need them.
pub(crate) struct Worker {
    cpu: Cpu,
    pub pool: &'static Pool,
    encoded: Vec<u8>,
    /// The experts chosen in this layer, when someone wants to know: `n_expert_used` for each token.
    pub chosen: Option<Vec<usize>>,
}

/// Tokens that a task of an element-wise step takes.
const TOKENS: usize = 8;

impl Worker {
    pub fn new() -> Worker {
        Worker { cpu: Cpu::get(), pool: crate::cpu::pool(), encoded: Vec::new(), chosen: None }
    }

    pub fn cpu(&self) -> Cpu {
        self.cpu
    }

    /// Computes matrix products together: on the accelerator when a matrix lives there, else on the CPU.
    pub fn mul(&mut self, jobs: Vec<Job>) {
        let mut inputs: Vec<(&[f32], usize, ActFmt, usize)> = Vec::new();
        let mut size = 0;
        let mut rest = Vec::with_capacity(jobs.len());
        for j in accelerated(jobs) {
            let fmt = act_format(j.mat.ty);
            let known = inputs.iter().position(|(x, cols, f, _)| std::ptr::eq(*x, j.x) && *cols == j.mat.cols && *f == fmt);
            let input = known.unwrap_or_else(|| {
                inputs.push((j.x, j.mat.cols, fmt, size));
                size += j.x.len() / j.mat.cols * fmt.row_bytes(j.mat.cols);
                inputs.len() - 1
            });
            rest.push((j.mat, input, j.out));
        }
        if self.encoded.len() < size {
            self.encoded.resize(size, 0);
        }
        let mut tail = &mut self.encoded[..size];
        for (x, cols, fmt, _) in &inputs {
            let row = fmt.row_bytes(*cols);
            let (part, after) = tail.split_at_mut(x.len() / cols * row);
            tail = after;
            self.pool.chunks(part, TOKENS * row, |i, part| {
                for (o, x) in part.chunks_exact_mut(row).zip(x[i * TOKENS * cols..].chunks_exact(*cols)) {
                    math::quantize(self.cpu, *fmt, x, o);
                }
            });
        }
        let mut list = Vec::with_capacity(rest.len());
        for (m, input, out) in rest {
            let (x, cols, fmt, at) = inputs[input];
            let act = &self.encoded[at..at + x.len() / cols * fmt.row_bytes(cols)];
            list.push(Product { ty: m.ty, cols, weights: m.data(), act, out });
        }
        products(self.cpu, self.pool, list);
    }

    /// `x += norm(y)`, scaled as the model asks. `y` is what a branch of the layer computed.
    fn add_branch(&self, x: &mut [f32], y: &mut [f32], norm: Option<&[f32]>, hp: &Hparams) {
        let d = hp.n_embd;
        if let Some(norm) = norm {
            self.tokens(y, d, |cpu, _, y| math::rmsnorm(cpu, y, norm, hp.output_eps));
        }
        self.tokens(x, d, |cpu, t, x| math::add_scaled(cpu, x, &y[t * d..(t + 1) * d], hp.residual_scale));
    }

    /// Calls `f` with every token of `x`, which are rows of `dim` values, and its number.
    pub fn tokens(&self, x: &mut [f32], dim: usize, f: impl Fn(Cpu, usize, &mut [f32]) + Sync) {
        self.pool.chunks(x, TOKENS * dim, |i, part| {
            part.chunks_exact_mut(dim).enumerate().for_each(|(j, row)| f(self.cpu, i * TOKENS + j, row));
        });
    }

    /// `out = down(act(gate(x)) * up(x))` for each set of matrices and its input.
    pub fn feed_forward(&mut self, act: Act, parts: Vec<([&Mat; 3], &[f32], &mut [f32])>) {
        let hidden = |(m, x, _): &([&Mat; 3], &[f32], &mut [f32])| x.len() / m[0].cols * m[0].rows;
        let total: usize = parts.iter().map(hidden).sum();
        let (mut g, mut u) = (vec![0f32; total], vec![0f32; total]);
        let (mut jobs, mut left) = (Vec::with_capacity(2 * parts.len()), (&mut g[..], &mut u[..]));
        for p in &parts {
            let (a, b) = (left.0.split_at_mut(hidden(p)), left.1.split_at_mut(hidden(p)));
            left = (a.1, b.1);
            jobs.push(Job { mat: p.0[0], x: p.1, out: a.0 });
            jobs.push(Job { mat: p.0[1], x: p.1, out: b.0 });
        }
        self.mul(jobs);
        const STEP: usize = 16 << 10;
        self.pool.chunks(&mut g, STEP, |i, g| math::gated_act(self.cpu, g, &u[i * STEP..], act));
        let mut at = 0;
        let mut jobs = Vec::with_capacity(parts.len());
        for p in parts {
            let n = hidden(&p);
            jobs.push(Job { mat: p.0[2], x: &g[at..at + n], out: p.2 });
            at += n;
        }
        self.mul(jobs);
    }
}

/// An error when a logit is infinite or not a number, as no token can be chosen from those.
fn finite(logits: &[f32]) -> Result<()> {
    const EXPONENT: u32 = 0x7f80_0000;
    // Looks at every value, as a loop without an early end runs several at a time.
    if logits.iter().fold(false, |bad, v| bad | (v.to_bits() & EXPONENT == EXPONENT)) {
        let n = logits.iter().filter(|v| !v.is_finite()).count();
        return Err(Error::new(Code::Backend, "the model computed values that are not numbers")
            .with_detail(format!("{n} of {} logits are infinite or NaN", logits.len())));
    }
    Ok(())
}

/// The file in `DRAGGY_EXPERT_LOG`, which gets the experts that every session uses, or `None` when it isn't set.
pub fn expert_log() -> Result<Option<File>> {
    let Some(path) = std::env::var_os("DRAGGY_EXPERT_LOG") else { return Ok(None) };
    let file = File::options().create(true).append(true).open(&path);
    file.map(Some).map_err(|e| Error::new(Code::Io, format!("cannot write to the file in DRAGGY_EXPERT_LOG: {e}")))
}

/// Tokens at the end of a prompt that the next prompt of the same chat may have in another form. A template opens the
/// answer there, for example with an empty block of reasoning, and leaves that out once the answer is known.
pub(crate) const OPENING: usize = 16;

/// Prompt tokens that the CPU evaluates per `forward` call.
const SLICE: usize = 256;

pub struct Session {
    pub model: Arc<Model>,
    pub n_ctx: usize,
    /// The cache of each layer, unless `graph` holds it.
    cache: Vec<Cache>,
    /// The keys of the text for each layer with an index.
    keys: Vec<Keys>,
    /// Set when the model runs on a graph backend, which then holds the cache. It is an
    /// error when the device has no room for the cache, which every `forward` returns.
    graph: Option<std::result::Result<Box<dyn GraphSession>, String>>,
    /// What the layers without a cache remember, when the model has any.
    memory: Option<Memory>,
    /// Which part of the text the caches of the layers with a window hold, when that isn't all of it.
    windows: Option<Windows>,
    /// What the CPU does around the graph.
    times: Times,
    /// Gets a line for each token and layer with experts: the position, the layer and the chosen experts.
    expert_log: Option<File>,
    pub tokens: Vec<u32>,
    pub cancel: Arc<AtomicBool>,
}

impl Session {
    pub fn new(model: Arc<Model>, n_ctx: usize) -> Session {
        Session::with_kv(model, n_ctx, KvType::from_env())
    }

    /// Writes the experts that every token uses to `to` from now on.
    pub fn log_experts(&mut self, to: File) {
        self.expert_log = Some(to);
    }

    /// Like `new` with a chosen cache type, if the model can have it.
    pub fn with_kv(model: Arc<Model>, n_ctx: usize, kv: KvType) -> Session {
        Session::build(model, n_ctx, kv, false, None)
    }

    /// Like `with_kv` while forwarding an explicit `f16` KV cache override to whole-token graph backends.
    pub fn with_f16_kv(model: Arc<Model>, n_ctx: usize, kv: KvType, f16_kv: Option<bool>) -> Session {
        Session::build(model, n_ctx, kv, false, f16_kv)
    }

    /// Like `new` for a text that is evaluated in long batches, and that `truncate` can cut anywhere. Other sessions keep
    /// only the last tokens in the layers of Gemma 4 with a window, and take batches of up to 512 tokens there.
    pub fn whole(model: Arc<Model>, n_ctx: usize) -> Session {
        Session::build(model, n_ctx, KvType::from_env(), true, None)
    }

    fn build(model: Arc<Model>, n_ctx: usize, kv: KvType, whole: bool, f16_kv: Option<bool>) -> Session {
        let hp = &model.hp;
        let wanted = kv;
        let kv = model.kv_type(wanted);
        // The plan counts f16 for a model that can't have q8_0, and a card would take twice that by default.
        let f16_kv = if kv == wanted { f16_kv } else { Some(true) };
        let graph = model.graph.as_ref().map(|g| {
            if matches!(kv, KvType::Q8_0) && f16_kv.is_none() {
                g.session_with_q8_kv(n_ctx)
            } else {
                g.session_with_f16_kv(n_ctx, f16_kv)
            }
        });
        let on_card = graph.is_some();
        let windows = model.gemma4.as_ref().filter(|_| !on_card && !whole).and_then(|g| g.windows(n_ctx));
        let rows = |cached: bool| if cached && !on_card { n_ctx } else { 0 };
        Session {
            n_ctx,
            cache: match (&model.gemma4, &model.nemochonk) {
                (Some(g), _) => {
                    let caches = g.caches(kv, rows(true), windows.as_ref());
                    let took = caches.iter().map(|c| c.bytes() as u64).sum::<u64>();
                    let text = model.kv_bytes_per_token() * n_ctx.next_multiple_of(BLOCK) as u64;
                    debug_assert!(whole || took <= text + model.memory_bytes(), "the plan knows less than the caches take");
                    caches
                }
                (_, Some(nemo)) => nemo.caches(kv, rows(true)),
                _ => model.cached().map(|c| Cache::new(kv, rows(c), hp.n_head_kv, hp.head_dim)).collect(),
            },
            keys: match &model.nemochonk {
                Some(nemo) => nemo.keys(n_ctx),
                None => model.indexes().map(|i| Keys::new(i, n_ctx)).collect(),
            },
            graph,
            memory: if on_card { None } else { Memory::new(&model.keeps()) },
            windows,
            times: Times::default(),
            expert_log: expert_log().unwrap_or_else(|e| {
                e.logged();
                None
            }),
            tokens: Vec::new(),
            cancel: Arc::new(AtomicBool::new(false)),
            model,
        }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Why this session cannot run anything, if the graph backend had no room for it.
    pub fn check(&self) -> Result<()> {
        match &self.graph {
            Some(Err(e)) => Err(Error::new(Code::Backend, "the GPU cannot run this conversation").with_detail(e)),
            _ => Ok(()),
        }
    }

    /// Work done on the graph backend, or `None` when this session runs elsewhere.
    pub fn graph_stats(&self) -> Option<GraphStats> {
        self.on_graph().map(|g| g.stats())
    }

    fn on_graph(&self) -> Option<&dyn GraphSession> {
        self.graph.as_ref()?.as_ref().ok().map(|g| g.as_ref())
    }

    /// Measures the graph backend from the next `forward` on. Does nothing when this session runs elsewhere.
    pub fn set_graph_timing(&mut self, timing: Timing) {
        if let Some(Ok(g)) = &mut self.graph {
            g.set_timing(timing);
            self.times = Times::new(timing);
        }
    }

    /// What the graph backend measured since the last call, longest first.
    pub fn take_graph_times(&mut self) -> Vec<StepTime> {
        match &mut self.graph {
            Some(Ok(g)) => [g.take_times(), self.times.take()].concat(),
            _ => Vec::new(),
        }
    }

    /// Prompt tokens to evaluate per `forward` call, small enough that cancelling stays responsive.
    pub fn prefill_slice(&self) -> usize {
        self.on_graph().map_or(SLICE, |g| g.max_batch(false))
    }

    /// Whether `truncate` can always drop the tokens of the last `forward` and keep all others.
    pub fn cuts_ends(&self) -> bool {
        Memory::bytes(&self.model.keeps()) == 0
    }

    /// Drops the tokens after the first `n` and returns how many are left. Layers without a cache can only go back to a
    /// checkpoint or to the start, and so can layers of Gemma 4 with a window if `n` is far back. So that may be fewer than
    /// `n`, and the tokens in between have to be read again.
    #[must_use = "fewer tokens than asked for may be left"]
    pub fn truncate(&mut self, n: usize) -> usize {
        if n < self.len() {
            let n = match (&mut self.memory, &mut self.graph) {
                (Some(m), _) => m.rewind(n),
                (_, Some(Ok(g))) => g.rewind(n).unwrap_or_else(|e| {
                    self.graph = Some(Err(e));
                    0
                }),
                _ => n,
            };
            let n = self.windows.as_mut().map_or(n, |w| w.rewind(n, &mut self.cache));
            self.tokens.truncate(n);
        }
        self.len()
    }

    /// Marks a position near the end as one that `truncate` can go back to: with linear attention the current one, and
    /// with windows the one `OPENING` tokens before. Only the latest few are kept, and other models need none.
    pub fn checkpoint(&mut self) {
        let n = self.len();
        if let Some(w) = &mut self.windows {
            w.save(n.saturating_sub(OPENING), &self.cache);
        }
        if let Some(m) = &mut self.memory {
            m.save(n);
        }
        if let Some(Ok(g)) = &mut self.graph {
            if let Err(e) = g.checkpoint() {
                log::warn!("cannot keep a copy of the memory: {e}");
            }
        }
    }

    /// Returns true if the active graph session supports hardware MTP draft speculation.
    pub fn has_mtp(&self) -> bool {
        matches!(&self.graph, Some(Ok(g)) if g.has_mtp())
    }

    /// Runs one MTP draft step at `pos` for token `tok`, returning the predicted draft token.
    pub fn mtp_draft(&mut self, tok: u32, pos: usize, chain: bool) -> Result<Option<u32>> {
        let Some(Ok(g)) = &mut self.graph else { return Ok(None) };
        let mut embd = vec![0.0f32; self.model.hp.n_embd];
        self.model.embed(&[tok], &mut embd);
        g.mtp_draft(pos, &embd, chain).map_err(|e| Error::new(Code::DeviceLost, "MTP draft failed").with_detail(e))
    }

    /// Enables or disables per-token DeltaNet snapshot capture during the next verify pass.
    pub fn mtp_set_verify_snaps(&mut self, enabled: bool) {
        if let Some(Ok(g)) = &mut self.graph {
            g.mtp_set_verify_snaps(enabled);
        }
    }

    /// Restores the DeltaNet state snapshot captured after verify token index `acc`, resetting `self.tokens` length to `new_len`.
    pub fn mtp_restore_snap(&mut self, acc: usize, new_len: usize) -> Result<()> {
        if let Some(Ok(g)) = &mut self.graph {
            g.mtp_restore_snap(acc).map_err(|e| Error::new(Code::DeviceLost, "MTP restore failed").with_detail(e))?;
        }
        self.tokens.truncate(new_len);
        Ok(())
    }

    /// Number of leading tokens of `prompt` already cached; the cache is cut to that point.
    pub fn reuse_prefix(&mut self, prompt: &[u32]) -> usize {
        let mut n = self.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        // always re-evaluate at least the last token so logits exist
        if n >= prompt.len() {
            n = prompt.len().saturating_sub(1);
        }
        self.truncate(n)
    }

    /// Evaluates `toks` after the cached tokens. Returns logits for the last
    /// token, or for every token when `all` is set.
    pub fn forward(&mut self, toks: &[u32], all: bool) -> Result<Vec<f32>> {
        let mut logits = Vec::new();
        self.forward_into(toks, all, &mut logits)?;
        Ok(logits)
    }

    /// Like `forward`, with the logits in place of what `logits` held. Its memory is used again. After an error it
    /// holds nothing of use.
    pub fn forward_into(&mut self, toks: &[u32], all: bool, logits: &mut Vec<f32>) -> Result<()> {
        logits.clear();
        self.times.lap(None);
        self.forward_inner(toks, all, logits)?;
        self.times.lap(None);
        finite(logits)?;
        self.times.lap(Some(part::CHECK));
        if let Some(m) = &mut self.memory {
            m.commit();
        }
        self.tokens.extend_from_slice(toks);
        if let Some(Ok(g)) = &mut self.graph {
            g.commit(self.tokens.len());
        }
        Ok(())
    }

    fn write_experts(&mut self, lines: &str) {
        if let Some(Err(e)) = self.expert_log.as_mut().map(|to| to.write_all(lines.as_bytes())) {
            log::warn!("cannot write down the experts: {e}");
            self.expert_log = None;
        }
    }

    fn forward_inner(&mut self, toks: &[u32], all: bool, logits: &mut Vec<f32>) -> Result<()> {
        let m = self.model.clone();
        let hp = &m.hp;
        let n = toks.len();
        if n == 0 {
            return Err(Error::new(Code::Invalid, "no tokens to evaluate"));
        }
        let pos0 = self.tokens.len();
        if pos0 + n > self.n_ctx {
            return Err(Error::new(Code::OutOfMemory, "the conversation no longer fits in the context window")
                .with_detail(format!("{} + {n} > {}", pos0, self.n_ctx)));
        }
        if let Some(w) = &mut self.windows {
            if n > w.most() {
                return Err(Error::new(Code::OutOfMemory, "more tokens at once than this session has room for")
                    .with_detail(format!("{n} > {}", w.most())));
            }
            w.write(pos0 + n);
        }
        let d = hp.n_embd;
        let (hd, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
        let (qd, kvd) = (nh * hd, nkv * hd);
        if let Some(id) = toks.iter().find(|id| **id as usize >= hp.n_vocab) {
            return Err(Error::new(Code::Invalid, format!("token id {id} outside the vocabulary")));
        }
        if let Some(g) = &mut self.graph {
            let failed = |e: &str| Error::new(Code::Backend, "the GPU cannot run this conversation").with_detail(e);
            let g = g.as_mut().map_err(|e| failed(e))?;
            logits.reserve_exact(if all { n } else { 1 } * hp.n_vocab);
            let mut w = Worker::new();
            w.chosen = self.expert_log.is_some().then(Vec::new);
            let mut lines = String::new();
            let mut left = toks;
            while !left.is_empty() {
                let pos = pos0 + n - left.len();
                let most = m.query_growth.map_or(usize::MAX, |q| q.same(pos)).min(g.max_batch(all));
                let some;
                (some, left) = left.split_at(most.min(left.len()));
                if self.cancel.load(Ordering::Relaxed) {
                    return Err(Error::new(Code::Cancelled, "cancelled"));
                }
                if !all {
                    logits.clear();
                }
                self.times.lap(None);
                m.embed(some, g.input(some.len()));
                self.times.lap(Some(part::EMBED));
                if let Some(table) = m.ngrams().next() {
                    let before = pos0.saturating_sub(ngram::MAX_SIZE);
                    let read = [&self.tokens[before..], &toks[..pos - pos0]].concat();
                    table.look_up(&w, &read, some, g.rows(some.len()));
                    self.times.lap(Some(part::ROWS));
                }
                let mut experts = |layer: usize, xn: &[f32], out: &mut [f32]| {
                    let Ffn::Moe(moe) = &m.layers[layer].ffn else { unreachable!("the device was told which layers have experts") };
                    if self.cancel.load(Ordering::Relaxed) {
                        return Err("cancelled".into());
                    }
                    moe_ffn(&mut w, moe, hp, xn, out);
                    // The last layer may compute only the last token.
                    note_experts(&mut lines, &mut w, layer, pos + some.len() - xn.len() / d, hp.n_expert_used);
                    Ok(())
                };
                let host_experts: Vec<Option<DecoderExperts<'_>>> = m
                    .layers
                    .iter()
                    .map(|l| match &l.ffn {
                        Ffn::Moe(moe) => Some(DecoderExperts {
                            router: moe.router.weight(),
                            gate: moe.gate.all.weight(),
                            up: moe.up.all.weight(),
                            down: moe.down.all.weight(),
                            expert_rows: moe.gate.rows,
                            expert_step: moe.gate.step,
                            n_expert: hp.n_expert,
                            n_expert_used: hp.n_expert_used,
                            sigmoid: moe.route.sigmoid,
                            bias: moe.route.bias.as_deref(),
                            norm_w: moe.route.norm_w,
                            scale: moe.route.scale,
                            n_group: moe.route.n_group,
                            group_used: moe.route.group_used,
                        }),
                        Ffn::Dense { .. } => None,
                    })
                    .collect();
                let done = g.forward_with_experts(some.len(), pos, all, logits, &mut experts, &host_experts);
                if done.is_err() && self.cancel.load(Ordering::Relaxed) {
                    return Err(Error::new(Code::Cancelled, "cancelled"));
                }
                done.map_err(|e| failed(&e))?;
            }
            self.write_experts(&lines);
            self.times.lap(None);
            hp.cap(logits);
            self.times.lap(Some(part::LOGITS));
            return Ok(());
        }
        let mut w = Worker::new();
        w.chosen = self.expert_log.is_some().then(Vec::new);
        let mut lines = String::new();
        let mut x = vec![0f32; n * d];
        m.embed(toks, &mut x);
        if hp.embd_norm {
            let plain = vec![1.0; d];
            w.tokens(&mut x, d, |cpu, _, row| math::rmsnorm(cpu, row, &plain, hp.eps));
        }
        // Every stream starts with the embedding.
        let streams = m.out_norm.streams();
        if streams > 1 {
            x = x.chunks_exact(d).flat_map(|row| row.repeat(streams)).collect();
        }
        let mut xn = vec![0f32; n * d];
        let (mut q, mut kk, mut vv) = (vec![0f32; n * qd], vec![0f32; n * kvd], vec![0f32; n * kvd]);
        let mut attn = vec![0f32; n * qd];
        let mut proj = vec![0f32; n * d];
        let global_freqs = match &m.long_rope {
            Some((orig, long)) if self.n_ctx > *orig => long,
            _ => &m.inv_freq,
        };
        let turns = Turns::new(pos0, n, global_freqs, m.rope_mscale, hp.rope_style);
        let local_turns = Turns::new(pos0, n, &m.inv_freq_local, 1.0, hp.rope_style);

        if let Some(g) = &m.gemma4 {
            let batch = gemma4::Batch { toks, pos: pos0, all, eps: hp.eps };
            x = g.forward(&mut w, &batch, x, &mut self.cache, &self.cancel)?;
        }
        if let Some(nemo) = &m.nemochonk {
            x = nemo.forward(&mut w, &x, d, pos0, hp.eps, &mut self.cache, &mut self.keys, &mut self.memory, &self.cancel, &mut lines)?;
        }
        const KEEPS: &str = "a model with layers that keep something has a memory";
        for (li, l) in m.layers.iter().enumerate() {
            if self.cancel.load(Ordering::Relaxed) {
                return Err(Error::new(Code::Cancelled, "cancelled"));
            }
            let a = match &l.mixer {
                Mixer::Attention(a) => a,
                Mixer::Convolution(conv) => {
                    let (before, after) = self.memory.as_mut().expect(KEEPS).layer(li);
                    let weights = l.attn_norm.read(&mut w, &x, hp, &mut xn);
                    conv.forward(&mut w, &xn, before, after, &mut proj);
                    finish_layer(&mut w, l, hp, &mut x, &mut xn, &mut proj, &weights);
                    continue;
                }
                Mixer::Linear(net) => {
                    let (before, after) = self.memory.as_mut().expect(KEEPS).layer(li);
                    if let Some(table) = &net.ngrams {
                        table.add(&mut w, &self.tokens, toks, &mut x, hp.eps, &before.ngrams, &mut after.ngrams);
                    }
                    let weights = l.attn_norm.read(&mut w, &x, hp, &mut xn);
                    net.forward(&mut w, &xn, hp.eps, before, after, &mut proj);
                    finish_layer(&mut w, l, hp, &mut x, &mut xn, &mut proj, &weights);
                    note_experts(&mut lines, &mut w, li, pos0, hp.n_expert_used);
                    continue;
                }
            };
            let weights = l.attn_norm.read(&mut w, &x, hp, &mut xn);
            q.resize(n * a.wq.rows, 0.0);
            let mut gates = Vec::new();
            let mut jobs = vec![
                Job { mat: &a.wq, x: &xn, out: &mut q },
                Job { mat: &a.wk, x: &xn, out: &mut kk },
                Job { mat: &a.wv, x: &xn, out: &mut vv },
            ];
            if let Some(Gate::Own(mat)) = &a.gate {
                gates.resize(n * mat.rows, 0.0);
                jobs.push(Job { mat, x: &xn, out: &mut gates });
            }
            w.mul(jobs);
            for (o, bias) in [(&mut q, &a.bq), (&mut kk, &a.bk), (&mut vv, &a.bv)] {
                if let Some(b) = bias {
                    w.tokens(o, b.len(), |cpu, _, row| math::add_scaled(cpu, row, b, 1.0));
                }
            }
            if let Some(Gate::InQuery) = a.gate {
                gates = gate::take_gates(&mut q, hd);
            }
            let local = hp.layer_is_local(li);
            let turns = if local { &local_turns } else { &turns };
            for (o, dim, norm) in [(&mut q, qd, &a.q_norm), (&mut kk, kvd, &a.k_norm)] {
                w.tokens(o, dim, |cpu, t, row| {
                    for head in row.chunks_exact_mut(hd) {
                        if let Some(norm) = norm {
                            math::rmsnorm(cpu, head, norm, hp.eps);
                        }
                        turns.turn(cpu, t, head);
                    }
                });
            }
            if let Some(growth) = m.query_growth.filter(|g| pos0 + n > g.length) {
                w.tokens(&mut q, qd, |_, t, row| {
                    let by = growth.at(pos0 + t);
                    row.iter_mut().for_each(|v| *v *= by);
                });
            }
            let choice = a.index.as_ref().map(|index| {
                let turn = |cpu: Cpu, v: &mut [f32], pos: usize, others: Option<&[f32]>| match others {
                    None => turns.turn(cpu, pos - pos0, v),
                    Some(freqs) => Turns::new(pos, 1, freqs, m.rope_mscale, hp.rope_style).turn(cpu, 0, v),
                };
                index.choose(&mut w, &xn, pos0, hp.eps, &mut self.keys[li], turn)
            });
            let sees = choice.as_ref().map(|c| |t: usize, position: usize| c.has(t, position));
            let cache = &mut self.cache[li];
            cache.store(w.cpu, w.pool, pos0, &kk, &vv);
            let how = Attention {
                cache,
                heads: nh,
                scale: hp.attn_scale,
                softcap: hp.attn_softcap,
                window: if local { hp.sliding_window } else { usize::MAX },
                sinks: a.sinks.as_deref(),
                sees: sees.as_ref().map(|f| f as _),
            };
            how.run(w.cpu, w.pool, &q, pos0, &mut attn);
            if a.gate.is_some() {
                gate::apply(&w, &mut attn, qd, &gates);
            }
            w.mul(vec![Job { mat: &a.wo, x: &attn, out: &mut proj }]);
            finish_layer(&mut w, l, hp, &mut x, &mut xn, &mut proj, &weights);
            note_experts(&mut lines, &mut w, li, pos0, hp.n_expert_used);
        }
        self.write_experts(&lines);

        let nout = if all { n } else { 1 };
        let last = &mut xn[..nout * d];
        m.out_norm.read(&mut w, &x[x.len() - nout * streams * d..], hp, last);
        logits.resize(nout * hp.n_vocab, 0.0);
        w.mul(vec![Job { mat: &m.out, x: last, out: &mut logits[..] }]);
        if hp.logit_scale != 1.0 {
            logits.iter_mut().for_each(|v| *v *= hp.logit_scale);
        }
        hp.cap(logits);
        Ok(())
    }
}

/// Adds the output of the attention in `proj` to `x`, then that of the feed-forward network. `xn` still holds what the
/// attention read, which some models use for both. `xn` and `proj` end
/// up with values of no use. `weights` came with what the attention read.
fn finish_layer(w: &mut Worker, l: &Layer, hp: &Hparams, x: &mut [f32], xn: &mut [f32], proj: &mut [f32], weights: &[f32]) {
    l.attn_norm.add(w, x, proj, l.attn_post_norm.as_deref(), weights, hp);
    let weights = l.ffn_norm.as_ref().map(|norm| norm.read(w, x, hp, xn)).unwrap_or_default();
    match &l.ffn {
        Ffn::Dense { gate, up, down } => w.feed_forward(hp.act(), vec![([gate, up, down], &*xn, &mut *proj)]),
        Ffn::Moe(moe) => moe_ffn(w, moe, hp, xn, proj),
    }
    l.ffn_norm.as_ref().unwrap_or(&l.attn_norm).add(w, x, proj, l.ffn_post_norm.as_deref(), &weights, hp);
}

/// Picks the `k` experts for one token and their weights from the router logits.
fn route_token(r: &Routing, logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let ne = logits.len();
    let mut probs = logits.to_vec();
    if r.sigmoid {
        probs.iter_mut().for_each(|v| *v = 1.0 / (1.0 + (-*v).exp()));
    } else {
        let mx = probs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for v in probs.iter_mut() {
            *v = (*v - mx).exp();
            sum += *v;
        }
        probs.iter_mut().for_each(|v| *v /= sum);
    }
    let mut sel = probs.clone();
    if let Some(b) = &r.bias {
        sel.iter_mut().zip(b).for_each(|(s, b)| *s += b);
    }
    if r.n_group > 1 && ne % r.n_group == 0 {
        let gs = ne / r.n_group;
        let mut scores: Vec<(usize, f32)> = (0..r.n_group)
            .map(|g| {
                let mut v = sel[g * gs..(g + 1) * gs].to_vec();
                v.sort_by(|a, b| b.total_cmp(a));
                (g, v.iter().take(2).sum())
            })
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let keep: Vec<usize> = scores.iter().take(r.group_used).map(|s| s.0).collect();
        for (e, v) in sel.iter_mut().enumerate() {
            if !keep.contains(&(e / gs)) {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    let mut idx: Vec<usize> = (0..ne).collect();
    idx.sort_by(|a, b| sel[*b].total_cmp(&sel[*a]).then(a.cmp(b)));
    idx.truncate(k);
    let tot: f32 = idx.iter().map(|i| probs[*i]).sum::<f32>().max(6.103_515_6e-5);
    idx.into_iter().map(|e| (e, probs[e] / if r.norm_w { tot } else { 1.0 } * r.scale)).collect()
}

/// An expert and the tokens it computes, each with the weight of the result.
type Routed = (usize, Vec<(usize, f32)>);

/// Mixture-of-experts FFN: routing (softmax or sigmoid, optional bias and groups), top-k,
/// optional shared expert. Routed experts are prefetched together before any of them is computed,
/// so a model larger than memory pages in only the experts the batch uses.
fn moe_ffn(w: &mut Worker, moe: &Moe, hp: &Hparams, xn: &[f32], out: &mut [f32]) {
    let (d, ne) = (hp.n_embd, hp.n_expert);
    let mut rl = vec![0f32; xn.len() / d * ne];
    w.mul(vec![Job { mat: &moe.router, x: xn, out: &mut rl }]);
    let mut routed: Vec<Routed> = (0..ne).map(|e| (e, Vec::new())).collect();
    for (t, logits) in rl.chunks_exact(ne).enumerate() {
        for (e, weight) in route_token(&moe.route, logits, hp.n_expert_used) {
            w.chosen.iter_mut().for_each(|c| c.push(e));
            routed[e].1.push((t, weight));
        }
    }
    routed.retain(|r| !r.1.is_empty());
    for (e, _) in &routed {
        [&moe.gate, &moe.up, &moe.down].iter().for_each(|m| m.of(*e).prefetch());
    }
    out.fill(0.0);
    add_experts(w, moe, hp, &routed, xn, out);
    if let Some(sh) = &moe.shared {
        let mut y = vec![0f32; xn.len()];
        w.feed_forward(hp.act(), vec![([&sh.gate, &sh.up, &sh.down], xn, &mut y)]);
        for ((o, y), x) in out.chunks_exact_mut(d).zip(y.chunks_exact(d)).zip(xn.chunks_exact(d)) {
            let weight = sh.gate_inp.as_ref().map_or(1.0, |gi| {
                let z: f32 = gi.iter().zip(x).map(|(a, b)| a * b).sum();
                1.0 / (1.0 + (-z).exp())
            });
            math::add_scaled(w.cpu, o, y, weight);
        }
    }
}

/// Moves the experts chosen in a layer, `used` for each token, from the worker to `lines`, for tokens at the positions
/// from `pos` on.
pub(crate) fn note_experts(lines: &mut String, w: &mut Worker, layer: usize, pos: usize, used: usize) {
    let Some(chosen) = &mut w.chosen else { return };
    for (i, experts) in chosen.chunks_exact(used.max(1)).enumerate() {
        *lines += &format!("{} {layer}", pos + i);
        experts.iter().for_each(|e| *lines += &format!(" {e}"));
        lines.push('\n');
    }
    chosen.clear();
}

/// Adds the weighted results of the experts in `chosen` to `out`, all computed in the same steps.
fn add_experts(w: &mut Worker, moe: &Moe, hp: &Hparams, chosen: &[Routed], xn: &[f32], out: &mut [f32]) {
    let d = hp.n_embd;
    let mats: Vec<[Mat; 3]> = chosen.iter().map(|(e, _)| [moe.gate.of(*e), moe.up.of(*e), moe.down.of(*e)]).collect();
    let tokens = || chosen.iter().flat_map(|(_, tokens)| tokens);
    let x: Vec<f32> = tokens().flat_map(|(t, _)| &xn[t * d..(t + 1) * d]).copied().collect();
    let mut y = vec![0f32; x.len()];
    let (mut x_left, mut y_left) = (&x[..], &mut y[..]);
    let mut parts = Vec::with_capacity(chosen.len());
    for ([gate, up, down], (_, tokens)) in mats.iter().zip(chosen) {
        let (x, more_x) = x_left.split_at(tokens.len() * d);
        let (y, more_y) = y_left.split_at_mut(tokens.len() * d);
        (x_left, y_left) = (more_x, more_y);
        parts.push(([gate, up, down], x, y));
    }
    w.feed_forward(hp.act(), parts);
    for ((t, weight), y) in tokens().zip(y.chunks_exact(d)) {
        math::add_scaled(w.cpu, &mut out[t * d..(t + 1) * d], y, *weight);
    }
}

/// The rotary position angles of a run of tokens, as cosines and sines.
pub(crate) struct Turns {
    cos: Vec<f32>,
    sin: Vec<f32>,
    pairs: usize,
    style: RopeStyle,
}

impl Turns {
    pub fn new(pos0: usize, n: usize, inv_freq: &[f32], mscale: f32, style: RopeStyle) -> Turns {
        let angles = (pos0..pos0 + n).flat_map(|pos| inv_freq.iter().map(move |f| (pos as f32 * f).sin_cos()));
        let (sin, cos) = angles.map(|(s, c)| (s * mscale, c * mscale)).unzip();
        Turns { cos, sin, pairs: inv_freq.len(), style }
    }

    /// Turns a query or key head of token `t` of the run.
    pub fn turn(&self, cpu: Cpu, t: usize, head: &mut [f32]) {
        let of = t * self.pairs..(t + 1) * self.pairs;
        math::rotate(cpu, head, &self.cos[of.clone()], &self.sin[of], self.style == RopeStyle::Neox);
    }
}

/// Returns the accelerator to use for transformer layer `layer` under an optional split plan.
/// When `split` is `None`, all layers receive `acc` (preserving greedy fallback behavior).
fn select_layer_acc<'a>(
    split: Option<&crate::plan::DenseLayerSplit>,
    layer: usize,
    acc: Option<&'a Arc<dyn Accel>>,
) -> Option<&'a Arc<dyn Accel>> {
    match split {
        Some(s) if s.layer_placement(layer) == crate::plan::Placement::Cpu => None,
        _ => acc,
    }
}

fn tensor_bytes(src: &Src, name: &str) -> u64 {
    match src {
        Src::Gguf(g) => g.tensor(name).map_or(0, |t| t.nbytes),
        Src::St(c) => hf_name(name).and_then(|n| c.tensor(&n)).map_or(0, |(_, t)| (t.end - t.start) as u64),
    }
}

/// Bytes of the weights of each layer. One pass over the tensors, because a file can claim far more layers than it has.
fn layer_weight_bytes(src: &Src, n_layer: usize) -> Vec<u64> {
    let mut bytes = vec![0u64; n_layer];
    let mut add = |name: &str, prefix: &str, n: u64| {
        let Some((i, _)) = name.strip_prefix(prefix).and_then(|rest| rest.split_once('.')) else { return };
        // Only the plain spelling of a number names a layer, not "01" or "+1".
        if !i.bytes().all(|b| b.is_ascii_digit()) || (i.len() > 1 && i.starts_with('0')) {
            return;
        }
        if let Some(sum) = i.parse().ok().and_then(|i: usize| bytes.get_mut(i)) {
            *sum = sum.saturating_add(n);
        }
    };
    match src {
        Src::Gguf(g) => g.tensors.iter().for_each(|t| add(&t.name, "blk.", t.nbytes)),
        Src::St(c) => c.shards.iter().flat_map(|s| s.tensors.iter()).for_each(|t| add(&t.name, "model.layers.", (t.end - t.start) as u64)),
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_checkpoint_can_have_a_template_for_tools() {
        let list = |names: &[&str]| -> serde_json::Value {
            names.iter().map(|n| serde_json::json!({ "name": n, "template": format!("the {n} one") })).collect()
        };
        let read = |v: serde_json::Value| templates(&v).map(|t| t.unwrap_or_default());
        assert_eq!(read("one".into()), ["one", ""]);
        assert_eq!(read(list(&["rag", "tool_use", "default"])), ["the default one", "the tool_use one"]);
        assert_eq!(read(list(&["rag", "tool_use"])), ["", "the tool_use one"]);
        assert_eq!(read(list(&["rag", "other"])), ["the rag one", ""]);
        assert_eq!(read(list(&[])), ["", ""]);
        assert_eq!(read(serde_json::Value::Null), ["", ""]);
    }

    #[test]
    fn logits_that_are_not_numbers_are_an_error() {
        assert!(finite(&[1.0, -3e38, 0.0]).is_ok());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let e = finite(&[1.0, bad]).unwrap_err();
            assert!(e.code == Code::Backend && e.detail.starts_with("1 of 2"), "{e}");
        }
    }

    fn f32_mat(v: &[f32], rows: usize, cols: usize) -> Mat {
        let bytes = Bytes::from_vec(v.iter().flat_map(|x| x.to_le_bytes()).collect());
        Mat { bytes, start: 0, ty: GgmlType::F32, rows, cols, rb: cols * 4, gpu: None }
    }

    #[test]
    fn moe_with_identical_experts_equals_one_dense_ffn() {
        let (d, nff, ne) = (4usize, 4usize, 3usize);
        let w = |seed: usize, n: usize| -> Vec<f32> { (0..n).map(|i| (((i * 7 + seed * 13) % 11) as f32 - 5.0) * 0.1).collect() };
        let (g1, u1, d1) = (w(1, nff * d), w(2, nff * d), w(3, d * nff));
        let rep = |v: &[f32]| v.iter().cloned().cycle().take(v.len() * ne).collect::<Vec<f32>>();
        let moe = Moe {
            router: f32_mat(&w(4, ne * d), ne, d),
            gate: Experts::stacked(f32_mat(&rep(&g1), nff * ne, d), nff),
            up: Experts::stacked(f32_mat(&rep(&u1), nff * ne, d), nff),
            down: Experts::stacked(f32_mat(&rep(&d1), d * ne, nff), d),
            route: plain_route(),
            shared: None,
        };
        let hp = Hparams {
            arch: "granitemoe".into(),
            n_layer: 1,
            n_embd: d,
            n_ff: nff,
            n_head: 1,
            n_head_kv: 1,
            head_dim: d,
            n_rot: d,
            n_ctx_train: 8,
            n_vocab: 4,
            eps: 1e-6,
            output_eps: 1e-6,
            rope_base: 1e4,
            rope_scale: 1.0,
            rope_style: RopeStyle::Norm,
            embd_scale: 1.0,
            embd_norm: false,
            gelu: false,
            sliding_window: 0,
            windowed: Vec::new(),
            attn_scale: 1.0,
            attn_softcap: 0.0,
            final_softcap: 0.0,
            residual_scale: 1.0,
            logit_scale: 1.0,
            n_expert: ne,
            n_expert_used: 2,
            nextn_predict_layers: 0,
        };
        let xn: Vec<f32> = (0..2 * d).map(|i| (i as f32 - 3.0) * 0.2).collect();
        let mut out = vec![0f32; 2 * d];
        moe_ffn(&mut Worker::new(), &moe, &hp, &xn, &mut out);
        for t in 0..2 {
            let x = &xn[t * d..(t + 1) * d];
            let dot = |m: &[f32], r: usize, v: &[f32]| (0..v.len()).map(|c| m[r * v.len() + c] * v[c]).sum::<f32>();
            let h: Vec<f32> = (0..nff)
                .map(|r| {
                    let (a, b) = (dot(&g1, r, x), dot(&u1, r, x));
                    a / (1.0 + (-a).exp()) * b
                })
                .collect();
            for r in 0..d {
                let want = dot(&d1, r, &h);
                assert!((out[t * d + r] - want).abs() < 1e-4, "t{t} r{r}: {} vs {want}", out[t * d + r]);
            }
        }
    }

    fn plain_route() -> Routing {
        Routing { sigmoid: false, bias: None, norm_w: true, scale: 1.0, n_group: 1, group_used: 1 }
    }

    #[test]
    fn softmax_routing_normalizes_top_k() {
        let w = route_token(&plain_route(), &[1.0, 3.0, 2.0, 0.0], 2);
        assert_eq!(w.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 2]);
        let sum: f32 = w.iter().map(|x| x.1).sum();
        assert!((sum - 1.0).abs() < 1e-6);
        let ratio = w[0].1 / w[1].1;
        assert!((ratio - 1f32.exp()).abs() < 1e-4);
    }

    #[test]
    fn sigmoid_routing_with_bias_and_scale() {
        let r = Routing { sigmoid: true, bias: Some(vec![0.0, 0.0, 5.0, 0.0]), norm_w: true, scale: 2.5, n_group: 1, group_used: 1 };
        // the bias picks expert 2 although its logit is lowest; weights ignore the bias
        let w = route_token(&r, &[1.0, 2.0, -3.0, 0.0], 2);
        assert_eq!(w[0].0, 2);
        assert_eq!(w[1].0, 1);
        let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
        let tot = sig(-3.0) + sig(2.0);
        assert!((w[0].1 - sig(-3.0) / tot * 2.5).abs() < 1e-5);
        assert!((w.iter().map(|x| x.1).sum::<f32>() - 2.5).abs() < 1e-5);
    }

    #[test]
    fn group_limited_routing_stays_in_best_groups() {
        // groups {0,1} {2,3} {4,5} {6,7}; a group scores the sum of its top two
        let logits = [5.0, 5.0, 0.0, 9.0, 4.0, 4.0, 1.0, 1.0];
        let r = Routing { sigmoid: false, bias: None, norm_w: false, scale: 1.0, n_group: 4, group_used: 2 };
        let picked: Vec<usize> = route_token(&r, &logits, 3).iter().map(|x| x.0).collect();
        // groups 0 and 1 win; the strong expert 3 is kept and nothing outside them is picked
        assert!(picked.iter().all(|e| e / 2 <= 1), "{picked:?}");
        assert!(picked.contains(&3));
    }

    #[test]
    fn shared_expert_adds_dense_output() {
        let (d, nff, ne) = (4usize, 4usize, 2usize);
        let w = |seed: usize, n: usize| -> Vec<f32> { (0..n).map(|i| (((i * 5 + seed * 3) % 9) as f32 - 4.0) * 0.1).collect() };
        let (g1, u1, d1) = (w(1, nff * d), w(2, nff * d), w(3, d * nff));
        let zeros = |n: usize| vec![0f32; n];
        let moe = Moe {
            router: f32_mat(&w(4, ne * d), ne, d),
            gate: Experts::stacked(f32_mat(&zeros(nff * ne * d), nff * ne, d), nff),
            up: Experts::stacked(f32_mat(&zeros(nff * ne * d), nff * ne, d), nff),
            down: Experts::stacked(f32_mat(&zeros(d * ne * nff), d * ne, nff), d),
            route: plain_route(),
            shared: Some(Shared { gate: f32_mat(&g1, nff, d), up: f32_mat(&u1, nff, d), down: f32_mat(&d1, d, nff), gate_inp: None }),
        };
        let mut hp = moe_hp(d, nff, ne);
        hp.n_expert_used = 1;
        let xn: Vec<f32> = (0..d).map(|i| (i as f32 - 1.0) * 0.3).collect();
        let mut out = vec![0f32; d];
        moe_ffn(&mut Worker::new(), &moe, &hp, &xn, &mut out);
        let dot = |m: &[f32], r: usize, v: &[f32]| (0..v.len()).map(|c| m[r * v.len() + c] * v[c]).sum::<f32>();
        let h: Vec<f32> = (0..nff)
            .map(|r| {
                let (a, b) = (dot(&g1, r, &xn), dot(&u1, r, &xn));
                a / (1.0 + (-a).exp()) * b
            })
            .collect();
        for (r, o) in out.iter().enumerate() {
            assert!((o - dot(&d1, r, &h)).abs() < 1e-5);
        }
    }

    fn moe_hp(d: usize, nff: usize, ne: usize) -> Hparams {
        Hparams {
            arch: "granitemoe".into(),
            n_layer: 1,
            n_embd: d,
            n_ff: nff,
            n_head: 1,
            n_head_kv: 1,
            head_dim: d,
            n_rot: d,
            n_ctx_train: 8,
            n_vocab: 4,
            eps: 1e-6,
            output_eps: 1e-6,
            rope_base: 1e4,
            rope_scale: 1.0,
            rope_style: RopeStyle::Norm,
            embd_scale: 1.0,
            embd_norm: false,
            gelu: false,
            sliding_window: 0,
            windowed: Vec::new(),
            attn_scale: 1.0,
            attn_softcap: 0.0,
            final_softcap: 0.0,
            residual_scale: 1.0,
            logit_scale: 1.0,
            n_expert: ne,
            n_expert_used: 2,
            nextn_predict_layers: 0,
        }
    }

    #[test]
    fn yarn_blends_between_interpolated_and_original() {
        let sc = RopeScaling::Yarn { factor: 4.0, orig_ctx: 4096, attn_factor: 1.0, beta_fast: 32.0, beta_slow: 1.0 };
        let (plain, m0) = rope_frequencies(10000.0, 64, None, RopeScaling::None);
        let (y, m) = rope_frequencies(10000.0, 64, None, sc);
        assert_eq!(m0, 1.0);
        assert!((m - (1.0 + 0.1 * 4f32.ln())).abs() < 1e-6);
        // fast-rotating dimensions keep their frequency, slow ones are divided by the factor
        assert!((y[0] - plain[0]).abs() < 1e-6);
        assert!((y[31] - plain[31] / 4.0).abs() < 1e-9);
        assert!(y.iter().zip(&plain).all(|(a, b)| *a <= *b + 1e-9 && *a >= b / 4.0 - 1e-9));
    }

    #[test]
    fn a_config_gives_its_rope_settings_in_either_form() {
        let base = |extra: serde_json::Value| {
            let mut cfg = serde_json::json!({
                "model_type": "qwen3", "hidden_size": 8, "num_attention_heads": 1, "num_hidden_layers": 1,
                "intermediate_size": 8
            });
            cfg.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            Meta::from_hf(&cfg).unwrap()
        };
        let old = base(serde_json::json!({ "rope_theta": 1e6, "rope_scaling": null }));
        let new = base(serde_json::json!({ "rope_parameters": { "rope_theta": 1e6, "rope_type": "default" } }));
        assert_eq!((old.rope_base, new.rope_base), (1e6, 1e6));
        let yarn = base(serde_json::json!({ "rope_parameters": {
            "rope_theta": 1e6, "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64,
            "attention_factor": 1.25
        } }));
        let (_, mscale) = rope_frequencies(yarn.rope_base, yarn.n_rot, None, yarn.scaling);
        assert!((mscale - 1.25).abs() < 1e-6, "{mscale}");
    }

    #[test]
    fn linear_scaling_divides_every_frequency() {
        let (a, _) = rope_frequencies(10000.0, 8, None, RopeScaling::None);
        let (b, _) = rope_frequencies(10000.0, 8, None, RopeScaling::Linear { factor: 2.0 });
        assert!(a.iter().zip(&b).all(|(x, y)| (x / 2.0 - y).abs() < 1e-9));
    }

    #[test]
    fn gemma_layer_pattern_is_five_local_one_global() {
        let hp = Hparams {
            arch: "gemma3".into(),
            n_layer: 12,
            n_embd: 8,
            n_ff: 8,
            n_head: 1,
            n_head_kv: 1,
            head_dim: 8,
            n_rot: 8,
            n_ctx_train: 128,
            n_vocab: 10,
            eps: 1e-6,
            output_eps: 1e-6,
            rope_base: 1e6,
            rope_scale: 1.0,
            rope_style: RopeStyle::Neox,
            embd_scale: 1.0,
            embd_norm: false,
            gelu: true,
            sliding_window: 4,
            windowed: all_but_each(6, 12),
            attn_scale: 1.0,
            attn_softcap: 0.0,
            final_softcap: 0.0,
            residual_scale: 1.0,
            logit_scale: 1.0,
            n_expert: 0,
            n_expert_used: 0,
            nextn_predict_layers: 0,
        };
        let local: Vec<bool> = (0..12).map(|i| hp.layer_is_local(i)).collect();
        assert_eq!(local, [true, true, true, true, true, false, true, true, true, true, true, false]);
    }

    /// A GGUF file of one-number tensors with these names.
    fn gguf_of(names: &[String]) -> Src {
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend((names.len() as u64).to_le_bytes());
        file.extend(0u64.to_le_bytes());
        for (i, name) in names.iter().enumerate() {
            file.extend((name.len() as u64).to_le_bytes());
            file.extend(name.as_bytes());
            file.extend(1u32.to_le_bytes());
            file.extend(1u64.to_le_bytes());
            file.extend(0u32.to_le_bytes());
            file.extend((i as u64 * 32).to_le_bytes());
        }
        file.resize(file.len().next_multiple_of(32) + names.len() * 32, 0);
        Src::Gguf(Gguf::parse(crate::mmap::Bytes::from_vec(file)).unwrap())
    }

    #[test]
    fn layer_weights_are_counted_in_one_pass() {
        let names = ["blk.0.a", "blk.0.b", "blk.1.a", "blk.01.a", "blk.+1.a", "blk.2.a", "token_embd.weight"];
        let src = gguf_of(&names.map(String::from));
        assert_eq!(layer_weight_bytes(&src, 2), [8, 4]);
        // As many layers as a config.json may claim, and as many tensors as a GGUF file may hold. A scan of all tensors
        // for each layer would take minutes.
        let names: Vec<String> = (0..1 << 16).map(|i| format!("blk.{i}.a")).collect();
        let src = gguf_of(&names);
        let start = std::time::Instant::now();
        let bytes = layer_weight_bytes(&src, 1 << 20);
        assert!(start.elapsed().as_secs() < 20);
        assert_eq!(bytes.iter().sum::<u64>(), 4 << 16);
    }

    struct BudgetAccel(Option<u64>);

    impl Accel for BudgetAccel {
        fn name(&self) -> String {
            "fake".into()
        }
        fn upload(&self, _: GgmlType, _: usize, _: usize, _: &[u8]) -> Option<u64> {
            Some(1)
        }
        fn matmul(&self, _: u64, _: usize, _: usize, _: &[f32], _: usize, _: &mut [f32]) -> bool {
            false
        }
        fn memory_budget(&self) -> Option<u64> {
            self.0
        }
    }

    #[test]
    fn select_layer_acc_keeps_layers_contiguous_and_respects_none_budget() {
        let acc: Arc<dyn Accel> = Arc::new(BudgetAccel(Some(1 << 30)));
        // When split is None (e.g. backend returned memory_budget() == None), every layer gets acc.
        for i in 0..8 {
            assert!(select_layer_acc(None, i, Some(&acc)).is_some());
        }
        // Under a split plan, only layers 0..gpu_layers receive acc; no mid-layer split possible.
        let split = crate::plan::plan_dense_split(&crate::plan::DenseSplitInputs {
            layer_bytes: vec![200 << 20; 8],
            embd_bytes: 100 << 20,
            output_bytes: 100 << 20,
            tied_output: false,
            projector_bytes: 0,
            kv_per_token: 0,
            state_bytes: 0,
            n_ctx: 1024,
            vram_available: 1 << 30,
            vram_reserve: 0,
            ram_available: 16 << 30,
            ram_reserve: 0,
            scratch_bytes: 64 << 20,
        });
        assert!(split.gpu_layers > 0 && split.gpu_layers < 8);
        for i in 0..split.gpu_layers {
            assert!(select_layer_acc(Some(&split), i, Some(&acc)).is_some(), "layer {i}");
        }
        for i in split.gpu_layers..8 {
            assert!(select_layer_acc(Some(&split), i, Some(&acc)).is_none(), "layer {i}");
        }
    }

    #[test]
    fn granite_skips_trailing_nextn_layers() {
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        let names = [
            "blk.0.attn_q.weight",
            "blk.1.nextn.eh_proj.weight",
            "blk.1.nextn.input_layernorm.weight",
            "blk.1.nextn.post_attention_layernorm.weight",
            "blk.1.nextn.post_norm.weight",
        ];
        file.extend((names.len() as u64).to_le_bytes());
        file.extend(3u64.to_le_bytes());
        let write_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend((s.len() as u64).to_le_bytes());
            buf.extend(s.as_bytes());
        };
        write_str(&mut file, "general.architecture");
        file.extend(8u32.to_le_bytes());
        write_str(&mut file, "granite");
        write_str(&mut file, "granite.block_count");
        file.extend(4u32.to_le_bytes());
        file.extend(2u32.to_le_bytes());
        write_str(&mut file, "granite.nextn_predict_layers");
        file.extend(4u32.to_le_bytes());
        file.extend(1u32.to_le_bytes());
        for (i, name) in names.iter().enumerate() {
            write_str(&mut file, name);
            file.extend(1u32.to_le_bytes());
            file.extend(1u64.to_le_bytes());
            file.extend(0u32.to_le_bytes());
            file.extend((i as u64 * 32).to_le_bytes());
        }
        file.resize(file.len().next_multiple_of(32) + names.len() * 32, 0);
        let g = Gguf::parse(crate::mmap::Bytes::from_vec(file)).unwrap();
        let blocks = g.get_u64("granite.block_count").unwrap() as usize;
        let ahead = g.get_u64("granite.nextn_predict_layers").unwrap_or(0) as usize;
        let n_layer = blocks.saturating_sub(ahead);
        assert_eq!(n_layer, 1);
        g.skip("blk.0.attn_q.weight");
        assert!(known::weights(&Src::Gguf(g), n_layer).is_ok());
    }
}
