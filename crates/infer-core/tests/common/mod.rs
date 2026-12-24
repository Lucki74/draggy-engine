//! Writes small `qwen35` and `qwen35moe` models with made-up weights. They are the same on every machine, so that answers recorded
//! from llama.cpp (see `scripts/record-llama.py`) hold for them.

// Every file with tests compiles this module for itself and uses only a part of it.
#![allow(dead_code)]

pub mod decoder;

use infer_core::quant::{dequantize_row, quantize_act, ActFmt, GgmlType};

/// Metadata values of the kinds that the models need.
#[derive(Clone)]
pub enum Meta {
    U16(u16),
    U32(u32),
    F32(f32),
    Str(String),
    Bool(bool),
    I32s(Vec<i32>),
    Bools(Vec<bool>),
    Strs(Vec<String>),
}

#[derive(Clone)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Clone, Default)]
pub struct Gguf {
    pub meta: Vec<(String, Meta)>,
    pub tensors: Vec<Tensor>,
    /// Stores the matrices as Q8_0 instead of F32.
    pub q8: bool,
}

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

impl Gguf {
    pub fn set(&mut self, key: &str, v: Meta) {
        self.meta.retain(|(k, _)| k != key);
        self.meta.push((key.into(), v));
    }

    pub fn remove(&mut self, key: &str) {
        self.meta.retain(|(k, _)| k != key);
        self.tensors.retain(|t| t.name != key);
    }

    pub fn tensor(&mut self, name: &str) -> &mut Tensor {
        self.tensors.iter_mut().find(|t| t.name == name).unwrap_or_else(|| panic!("no tensor {name}"))
    }

    /// Whether llama-quantize would also quantize this tensor.
    fn quantized(&self, t: &Tensor) -> bool {
        self.q8 && t.dims.len() >= 2 && !t.name.contains("conv1d") && !t.name.contains("ffn_gate_inp")
    }

    /// The same weights, rounded as in a Q8_0 file, but stored as F32.
    pub fn unpacked(&self) -> Gguf {
        let mut g = self.clone();
        g.q8 = false;
        for (t, new) in self.tensors.iter().zip(&mut g.tensors).filter(|(t, _)| self.quantized(t)) {
            let mut row = vec![0; t.dims[0] / 32 * 34];
            for (from, to) in t.data.chunks_exact(t.dims[0]).zip(new.data.chunks_exact_mut(t.dims[0])) {
                quantize_act(ActFmt::Q8_0, from, &mut row);
                dequantize_row(GgmlType::Q8_0, &row, to);
            }
        }
        g
    }

    pub fn bytes(&self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.meta.len() as u64).to_le_bytes());
        for (k, v) in &self.meta {
            string(&mut out, k);
            let array = |out: &mut Vec<u8>, kind: u32, n: usize| {
                out.extend(9u32.to_le_bytes());
                out.extend(kind.to_le_bytes());
                out.extend((n as u64).to_le_bytes());
            };
            match v {
                Meta::U16(v) => out.extend([&2u32.to_le_bytes()[..], &v.to_le_bytes()].concat()),
                Meta::U32(v) => out.extend([4u32.to_le_bytes(), v.to_le_bytes()].concat()),
                Meta::F32(v) => out.extend([6u32.to_le_bytes(), v.to_le_bytes()].concat()),
                Meta::Bool(v) => out.extend([&7u32.to_le_bytes()[..], &[*v as u8]].concat()),
                Meta::Str(v) => {
                    out.extend(8u32.to_le_bytes());
                    string(&mut out, v);
                }
                Meta::I32s(v) => {
                    array(&mut out, 5, v.len());
                    v.iter().for_each(|v| out.extend(v.to_le_bytes()));
                }
                Meta::Bools(v) => {
                    array(&mut out, 7, v.len());
                    v.iter().for_each(|v| out.push(*v as u8));
                }
                Meta::Strs(v) => {
                    array(&mut out, 8, v.len());
                    v.iter().for_each(|v| string(&mut out, v));
                }
            }
        }
        let mut data: Vec<u8> = Vec::new();
        for t in &self.tensors {
            data.resize(data.len().next_multiple_of(32), 0);
            string(&mut out, &t.name);
            out.extend((t.dims.len() as u32).to_le_bytes());
            t.dims.iter().for_each(|d| out.extend((*d as u64).to_le_bytes()));
            out.extend(if self.quantized(t) { 8u32 } else { 0 }.to_le_bytes());
            out.extend((data.len() as u64).to_le_bytes());
            if self.quantized(t) {
                for row in t.data.chunks_exact(t.dims[0]) {
                    let from = data.len();
                    data.resize(from + row.len() / 32 * 34, 0);
                    quantize_act(ActFmt::Q8_0, row, &mut data[from..]);
                }
            } else {
                t.data.iter().for_each(|v| data.extend(v.to_le_bytes()));
            }
        }
        out.resize(out.len().next_multiple_of(32), 0);
        out.extend(data);
        out
    }
}

/// Whole-number steps only, as the last bits of `ln` and `cos` differ between systems.
struct Rng(u64);

impl Rng {
    /// Between -1 and 1.
    fn even(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 44) as f32) / (1u64 << 19) as f32 - 1.0
    }

    /// Close to a normal distribution with a deviation of 1.
    fn bell(&mut self) -> f32 {
        (0..12).map(|_| self.even()).sum::<f32>() / 2.0
    }
}

pub struct Sizes {
    pub n_embd: usize,
    pub n_ff: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub sections: [i32; 4],
    pub kernel: usize,
    pub state: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    /// True for linear attention.
    pub layers: Vec<bool>,
    /// Names the layer kinds one by one. Otherwise every third layer has full attention.
    pub list_layers: bool,
    /// Writes `attn_qkv_gate` and `ssm_beta_alpha` instead of two matrices each.
    pub joined: bool,
    /// Adds a layer that guesses the token after the next one.
    pub guess_layer: bool,
    /// Uses the embeddings as the output matrix.
    pub tied: bool,
    pub q8: bool,
    pub experts: Option<Experts>,
}

/// Experts in place of one feed-forward block per layer.
#[derive(Clone)]
pub struct Experts {
    pub count: usize,
    /// Experts per token.
    pub used: usize,
    pub n_ff: usize,
    /// The block that every token uses.
    pub shared_ff: usize,
    /// Writes `ffn_gate_up_exps` instead of two tensors.
    pub joined: bool,
    /// Leaves `n_ff` and `shared_ff` out of the metadata, so that they follow from the model's `n_ff`.
    pub implied: bool,
}

impl Sizes {
    pub fn arch(&self) -> &'static str {
        if self.experts.is_some() {
            "qwen35moe"
        } else {
            "qwen35"
        }
    }
}

/// Two value heads per key head, a rotary section that stands still, and a layer to leave out.
pub fn split() -> Sizes {
    Sizes {
        n_embd: 64,
        n_ff: 96,
        heads: 4,
        kv_heads: 2,
        head_dim: 32,
        n_rot: 16,
        sections: [2, 1, 1, 4],
        kernel: 4,
        state: 16,
        key_heads: 2,
        value_heads: 4,
        layers: vec![true, false, true, true, false],
        list_layers: true,
        joined: false,
        guess_layer: true,
        tied: false,
        q8: false,
        experts: None,
    }
}

/// Joined matrices, tied embeddings, 8-bit weights and another kernel length.
pub fn joined() -> Sizes {
    Sizes {
        sections: [3, 3, 2, 0],
        kernel: 3,
        state: 32,
        value_heads: 2,
        layers: vec![true, true, false, true],
        list_layers: false,
        joined: true,
        guess_layer: false,
        tied: true,
        q8: true,
        ..split()
    }
}

/// Experts with separate matrices, and a shared one of another size.
pub fn experts() -> Sizes {
    let experts = Experts { count: 6, used: 2, n_ff: 40, shared_ff: 72, joined: false, implied: false };
    Sizes { experts: Some(experts), ..split() }
}

/// Joined and 8-bit expert matrices, with sizes that follow from `n_ff`.
pub fn joined_experts() -> Sizes {
    let experts = Experts { count: 5, used: 3, n_ff: 32, shared_ff: 96, joined: true, implied: true };
    Sizes { experts: Some(experts), ..joined() }
}

/// Wide enough for the quantization types with blocks of 256.
pub fn wide() -> Sizes {
    Sizes {
        n_embd: 256,
        n_ff: 512,
        head_dim: 64,
        n_rot: 16,
        sections: [3, 3, 2, 0],
        state: 32,
        key_heads: 4,
        value_heads: 8,
        layers: (1..=8).map(|i| i % 4 != 0).collect(),
        guess_layer: false,
        ..split()
    }
}

/// As wide, with experts.
pub fn wide_experts() -> Sizes {
    let experts = Experts { count: 8, used: 3, n_ff: 256, shared_ff: 256, joined: false, implied: false };
    Sizes { experts: Some(experts), ..wide() }
}

const SPECIAL: [&str; 5] = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"];
/// The last two join a letter and an accent that follows it, which only happens when the text isn't cut between them.
const MERGES: [&str; 9] = ["Ġ t", "h e", "Ġt he", "i n", "e r", "a n", "o n", "e Ì", "eÌ ģ"];
const TEMPLATE: &str = "{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}\
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}{%- endif %}";

fn vocabulary() -> Vec<String> {
    let shown = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
    let mut hidden = 255;
    let bytes = (0..256).map(|b| {
        hidden += !shown(b) as u32;
        char::from_u32(if shown(b) { b } else { hidden }).unwrap().to_string()
    });
    bytes.chain(MERGES.iter().map(|m| m.replace(' ', ""))).chain(SPECIAL.map(String::from)).collect()
}

pub fn model(s: &Sizes) -> Gguf {
    let mut g = Gguf { q8: s.q8, ..Gguf::default() };
    let tokens = vocabulary();
    let vocab = tokens.len();
    let special = vocab - SPECIAL.len();
    let blocks = s.layers.len() + s.guess_layer as usize;
    let value_dim = s.state * s.value_heads;
    let arch = s.arch();
    for (k, v) in [
        ("embedding_length", s.n_embd),
        ("feed_forward_length", s.n_ff),
        ("block_count", blocks),
        ("context_length", 4096),
        ("attention.head_count", s.heads),
        ("attention.head_count_kv", s.kv_heads),
        ("attention.key_length", s.head_dim),
        ("attention.value_length", s.head_dim),
        ("rope.dimension_count", s.n_rot),
        ("ssm.conv_kernel", s.kernel),
        ("ssm.state_size", s.state),
        ("ssm.group_count", s.key_heads),
        ("ssm.time_step_rank", s.value_heads),
        ("ssm.inner_size", value_dim),
        ("full_attention_interval", 3),
    ] {
        g.set(&format!("{arch}.{k}"), Meta::U32(v as u32));
    }
    if let Some(e) = &s.experts {
        g.set(&format!("{arch}.expert_count"), Meta::U32(e.count as u32));
        g.set(&format!("{arch}.expert_used_count"), Meta::U32(e.used as u32));
        if !e.implied {
            g.set(&format!("{arch}.expert_feed_forward_length"), Meta::U32(e.n_ff as u32));
            g.set(&format!("{arch}.expert_shared_feed_forward_length"), Meta::U32(e.shared_ff as u32));
        }
    }
    g.set("general.architecture", Meta::Str(arch.into()));
    g.set("general.name", Meta::Str("tiny".into()));
    g.set(&format!("{arch}.rope.dimension_sections"), Meta::I32s(s.sections.to_vec()));
    g.set(&format!("{arch}.rope.freq_base"), Meta::F32(10000.0));
    g.set(&format!("{arch}.attention.layer_norm_rms_epsilon"), Meta::F32(1e-6));
    if s.list_layers {
        g.set(&format!("{arch}.attention.recurrent_layers"), Meta::Bools((0..blocks).map(|i| s.layers.get(i) == Some(&true)).collect()));
    }
    if s.guess_layer {
        g.set(&format!("{arch}.nextn_predict_layers"), Meta::U32(1));
    }
    g.set("tokenizer.ggml.model", Meta::Str("gpt2".into()));
    g.set("tokenizer.ggml.pre", Meta::Str("qwen35".into()));
    g.set("tokenizer.ggml.tokens", Meta::Strs(tokens));
    g.set("tokenizer.ggml.token_type", Meta::I32s((0..vocab).map(|i| if i < special { 1 } else { 3 }).collect()));
    g.set("tokenizer.ggml.merges", Meta::Strs(MERGES.map(String::from).to_vec()));
    g.set("tokenizer.ggml.eos_token_id", Meta::U32(special as u32 + 2));
    g.set("tokenizer.ggml.add_bos_token", Meta::Bool(false));
    g.set("tokenizer.chat_template", Meta::Str(TEMPLATE.into()));

    let mut rng = Rng(0x5eed_1234_abcd_0035);
    let mut add = |name: String, dims: &[usize], value: &mut dyn FnMut(&mut Rng) -> f32| {
        let data = (0..dims.iter().product()).map(|_| value(&mut rng)).collect();
        g.tensors.push(Tensor { name, dims: dims.to_vec(), data });
    };
    // Outputs of a matrix are about as large as its inputs times `gain`.
    let mat = |gain: f32, cols: usize| move |r: &mut Rng| r.bell() * gain / (cols as f32).sqrt();
    let norm = |r: &mut Rng| 1.0 + 0.3 * r.even();
    let d = s.n_embd;
    // Tied embeddings also make the scores of the next token, which have to differ clearly between tokens.
    add("token_embd.weight".into(), &[d, vocab], &mut mat(4.0, d));
    add("output_norm.weight".into(), &[d], &mut { norm });
    if !s.tied {
        add("output.weight".into(), &[d, vocab], &mut mat(4.0, d));
    }
    for i in 0..blocks {
        let mut add = |name: &str, dims: &[usize], value: &mut dyn FnMut(&mut Rng) -> f32| add(format!("blk.{i}.{name}"), dims, value);
        add("attn_norm.weight", &[d], &mut { norm });
        add("post_attention_norm.weight", &[d], &mut { norm });
        if let Some(e) = &s.experts {
            // Routes clearly, so that rounding seldom picks another expert.
            add("ffn_gate_inp.weight", &[d, e.count], &mut mat(3.0, d));
            if e.joined {
                add("ffn_gate_up_exps.weight", &[d, 2 * e.n_ff, e.count], &mut mat(1.5, d));
            } else {
                add("ffn_gate_exps.weight", &[d, e.n_ff, e.count], &mut mat(1.5, d));
                add("ffn_up_exps.weight", &[d, e.n_ff, e.count], &mut mat(1.5, d));
            }
            add("ffn_down_exps.weight", &[e.n_ff, d, e.count], &mut mat(1.5, e.n_ff));
            add("ffn_gate_inp_shexp.weight", &[d], &mut mat(2.0, d));
            add("ffn_gate_shexp.weight", &[d, e.shared_ff], &mut mat(1.0, d));
            add("ffn_up_shexp.weight", &[d, e.shared_ff], &mut mat(1.0, d));
            add("ffn_down_shexp.weight", &[e.shared_ff, d], &mut mat(1.0, e.shared_ff));
        } else {
            add("ffn_gate.weight", &[d, s.n_ff], &mut mat(1.0, d));
            add("ffn_up.weight", &[d, s.n_ff], &mut mat(1.0, d));
            add("ffn_down.weight", &[s.n_ff, d], &mut mat(1.0, s.n_ff));
        }
        if s.layers.get(i) == Some(&true) {
            let channels = 2 * s.state * s.key_heads + value_dim;
            if s.joined {
                add("attn_qkv_gate.weight", &[d, channels + value_dim], &mut mat(1.5, d));
                add("ssm_beta_alpha.weight", &[d, 2 * s.value_heads], &mut mat(1.0, d));
            } else {
                add("attn_qkv.weight", &[d, channels], &mut mat(1.5, d));
                add("attn_gate.weight", &[d, value_dim], &mut mat(1.5, d));
                add("ssm_beta.weight", &[d, s.value_heads], &mut mat(1.0, d));
                add("ssm_alpha.weight", &[d, s.value_heads], &mut mat(1.0, d));
            }
            add("ssm_conv1d.weight", &[s.kernel, channels], &mut |r| r.bell() * 0.7);
            // Heads forget between about 1% and 30% of their memory per token.
            add("ssm_dt.bias", &[s.value_heads], &mut |r| -3.0 + 1.5 * r.even());
            add("ssm_a", &[s.value_heads], &mut |r| -1.5 + 0.5 * r.even());
            add("ssm_norm.weight", &[s.state], &mut { norm });
            add("ssm_out.weight", &[value_dim, d], &mut mat(2.0, value_dim));
        } else {
            let (q, kv) = (s.heads * s.head_dim, s.kv_heads * s.head_dim);
            add("attn_q.weight", &[d, 2 * q], &mut mat(1.0, d));
            add("attn_k.weight", &[d, kv], &mut mat(1.0, d));
            add("attn_v.weight", &[d, kv], &mut mat(1.0, d));
            add("attn_output.weight", &[q, d], &mut mat(3.0, q));
            add("attn_q_norm.weight", &[s.head_dim], &mut { norm });
            add("attn_k_norm.weight", &[s.head_dim], &mut { norm });
        }
        if i == s.layers.len() {
            add("nextn.eh_proj.weight", &[2 * d, d], &mut mat(1.0, 2 * d));
            add("nextn.enorm.weight", &[d], &mut { norm });
            add("nextn.hnorm.weight", &[d], &mut { norm });
        }
    }
    g
}
