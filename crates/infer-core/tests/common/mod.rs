//! Writes small `qwen35`, `qwen35moe` and `qwen4exp` models with made-up weights. They are the same on every machine, so that answers recorded
//! from llama.cpp (see `scripts/record-llama.py`) hold for them.

// Every file with tests compiles this module for itself and uses only a part of it.
#![allow(dead_code)]

pub mod compare;
pub mod decoder;
pub mod encoder;
pub mod gated;
pub mod gemma4;
pub mod nemochonk;

use infer_core::quant::{dequantize_row, quantize_act, ActFmt, GgmlType};

/// Metadata values of the kinds that the models need.
#[derive(Clone)]
pub enum Meta {
    U16(u16),
    U32(u32),
    U64(u64),
    F32(f32),
    Str(String),
    Bool(bool),
    I32s(Vec<i32>),
    U64s(Vec<u64>),
    F32s(Vec<f32>),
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
    /// Stores them as Q4_K, but for the token types, as llama.cpp can only add those in F32.
    pub q4: bool,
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
        self.q8 && t.dims.len() >= 2 && t.dims[0] % 32 == 0 && !t.name.contains("conv1d") && !t.name.contains("ffn_gate_inp")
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
                Meta::U64(v) => out.extend([&10u32.to_le_bytes()[..], &v.to_le_bytes()].concat()),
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
                Meta::U64s(v) => {
                    array(&mut out, 10, v.len());
                    v.iter().for_each(|v| out.extend(v.to_le_bytes()));
                }
                Meta::F32s(v) => {
                    array(&mut out, 6, v.len());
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
            let q4 = self.q4 && t.dims.len() >= 2 && t.name != "token_types.weight";
            out.extend(if q4 { 12 } else { 8 * self.quantized(t) as u32 }.to_le_bytes());
            out.extend((data.len() as u64).to_le_bytes());
            if q4 {
                t.data.as_chunks().0.iter().for_each(|block| data.extend(encoder::q4_k(block)));
            } else if self.quantized(t) {
                for row in t.data.chunks_exact(t.dims[0]) {
                    let from = data.len();
                    data.resize(from + row.len() / 32 * 34, 0);
                    quantize_act(ActFmt::Q8_0, row, &mut data[from..]);
                }
            } else {
                t.data.iter().for_each(|v| data.extend(v.to_le_bytes()));
            }
        }
        if !data.is_empty() {
            out.resize(out.len().next_multiple_of(32), 0);
        }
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
    /// What only Qwen4 has.
    pub qwen4: Option<Qwen4>,
}

#[derive(Clone)]
pub struct Qwen4 {
    pub streams: usize,
    pub rank: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    /// Tokens per block, or 0 for layers that attend to all tokens. One value counts for all layers.
    pub ratios: Vec<i32>,
    /// Tokens in the chosen blocks.
    pub top_k: usize,
    pub table: Option<Table>,
}

/// The n-gram table.
#[derive(Clone)]
pub struct Table {
    pub layer: usize,
    pub row_dim: usize,
    pub size: usize,
    pub kernel: usize,
    /// Rows for each head.
    pub rows: Vec<u64>,
    /// Token that ends a text. A comma here, so that the prompts have some.
    pub eos: u32,
    pub scale: Option<f32>,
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
        if self.qwen4.is_some() {
            "qwen4exp"
        } else if self.experts.is_some() {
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
        qwen4: None,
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

/// All parts of Qwen4 with separate matrices. One of its layers with full attention has no index.
pub fn sparse() -> Sizes {
    let table = Table { layer: 2, row_dim: 16, size: 3, kernel: 4, rows: vec![61, 67, 71, 73], eos: ',' as u32, scale: None };
    let qwen4 =
        Qwen4 { streams: 4, rank: 24, index_heads: 3, index_dim: 24, ratios: vec![0, 4, 0, 0, 0, 4], top_k: 16, table: Some(table) };
    Sizes { qwen4: Some(qwen4), ..experts() }
}

/// The same parts with joined 8-bit matrices, other sizes and no experts.
pub fn joined_sparse() -> Sizes {
    let table = Table { layer: 0, row_dim: 32, size: 2, kernel: 3, rows: vec![97, 89], eos: ',' as u32, scale: Some(0.5) };
    let qwen4 = Qwen4 { streams: 3, rank: 32, index_heads: 2, index_dim: 32, ratios: vec![2], top_k: 10, table: Some(table) };
    Sizes { qwen4: Some(qwen4), ..joined() }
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

/// As wide, with all parts of Qwen4.
pub fn wide_sparse() -> Sizes {
    let rows = vec![1009; 8];
    let table = Table { layer: 1, row_dim: 32, size: 3, kernel: 4, rows, eos: ',' as u32, scale: None };
    let ratios = (1..=8).map(|i| if i % 4 == 0 { 4 } else { 0 }).collect();
    let qwen4 = Qwen4 { streams: 4, rank: 256, index_heads: 4, index_dim: 32, ratios, top_k: 128, table: Some(table) };
    Sizes { qwen4: Some(qwen4), joined: true, ..wide_experts() }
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

type Value<'a> = &'a mut dyn FnMut(&mut Rng) -> f32;

/// Outputs of a matrix are about as large as its inputs times `gain`.
fn mat(gain: f32, cols: usize) -> impl FnMut(&mut Rng) -> f32 {
    move |r| r.bell() * gain / (cols as f32).sqrt()
}

fn norm(r: &mut Rng) -> f32 {
    1.0 + 0.3 * r.even()
}

/// The matrices that mix the streams for one block. `joined` is `None` for a mix that nothing is added after.
fn hyper_connection(add: &mut dyn FnMut(&str, &[usize], Value), q: &Qwen4, d: usize, joined: Option<bool>) {
    let wide = q.streams * d;
    // The products are divided by the number of streams.
    let gain = 2.0 * q.streams as f32;
    add("norm", &[wide], &mut { norm });
    add("up", &[q.rank, wide], &mut mat(2.0, q.rank));
    if joined == Some(true) {
        return add("down_inject", &[wide, q.rank + q.streams], &mut mat(gain, wide));
    }
    add("down", &[wide, q.rank], &mut mat(gain, wide));
    if joined.is_some() {
        add("inject", &[wide, q.streams], &mut mat(gain, wide));
    }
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
    if let Some(q) = &s.qwen4 {
        for (k, v) in [
            ("hyper_connection.count", q.streams),
            ("hyper_connection.low_rank", q.rank),
            ("attention.indexer.head_count", q.index_heads),
            ("attention.indexer.key_length", q.index_dim),
            ("attention.indexer.top_k", q.top_k),
        ] {
            g.set(&format!("{arch}.{k}"), Meta::U32(v as u32));
        }
        let ratios = if q.ratios.len() == 1 { Meta::U32(q.ratios[0] as u32) } else { Meta::I32s(q.ratios.clone()) };
        g.set(&format!("{arch}.attention.compress_ratios"), ratios);
        if let Some(t) = &q.table {
            let starts = (0..t.rows.len()).map(|i| t.rows[..i].iter().sum()).collect();
            g.set(&format!("{arch}.ple.layers"), Meta::I32s(vec![t.layer as i32]));
            g.set(&format!("{arch}.ple.ngram_size"), Meta::U32(t.size as u32));
            g.set(&format!("{arch}.ple.heads_per_ngram"), Meta::U32((t.rows.len() / (t.size - 1)) as u32));
            g.set(&format!("{arch}.ple.conv_kernel"), Meta::U32(t.kernel as u32));
            g.set(&format!("{arch}.ple.eos_token_id"), Meta::U32(t.eos));
            g.set(&format!("{arch}.embedding_length_per_layer_input"), Meta::U32(t.row_dim as u32));
            // The factors of Qwen4-35B-A3B.
            g.set(&format!("{arch}.ple.layer_multipliers"), Meta::U64s(vec![23703573157769, 20109073645365, 8052911324071]));
            g.set(&format!("{arch}.ple.head_offsets"), Meta::U64s(starts));
            g.set(&format!("{arch}.ple.head_vocab_sizes"), Meta::U64s(t.rows.clone()));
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
    g.set("tokenizer.ggml.pre", Meta::Str(if s.qwen4.is_some() { "qwen4" } else { "qwen35" }.into()));
    g.set("tokenizer.ggml.tokens", Meta::Strs(tokens));
    g.set("tokenizer.ggml.token_type", Meta::I32s((0..vocab).map(|i| if i < special { 1 } else { 3 }).collect()));
    g.set("tokenizer.ggml.merges", Meta::Strs(MERGES.map(String::from).to_vec()));
    g.set("tokenizer.ggml.eos_token_id", Meta::U32(special as u32 + 2));
    g.set("tokenizer.ggml.add_bos_token", Meta::Bool(false));
    g.set("tokenizer.chat_template", Meta::Str(TEMPLATE.into()));

    let mut rng = Rng(0x5eed_1234_abcd_0035);
    let mut add = |name: String, dims: &[usize], value: Value| {
        let data = (0..dims.iter().product()).map(|_| value(&mut rng)).collect();
        g.tensors.push(Tensor { name, dims: dims.to_vec(), data });
    };
    let d = s.n_embd;
    // Tied embeddings also make the scores of the next token, which have to differ clearly between tokens.
    add("token_embd.weight".into(), &[d, vocab], &mut mat(4.0, d));
    if let Some(q) = &s.qwen4 {
        hyper_connection(&mut |name, dims, value| add(format!("output_hc_{name}.weight"), dims, value), q, d, None);
        if let Some(t) = &q.table {
            // A few more rows than the heads need, as in the real files.
            let rows = t.rows.iter().sum::<u64>() as usize + 3;
            add("per_layer_token_embd.weight".into(), &[t.row_dim, rows], &mut |r| r.bell());
            if let Some(scale) = t.scale {
                add("per_layer_token_embd.scale".into(), &[1], &mut |_| scale);
            }
        }
    } else {
        add("output_norm.weight".into(), &[d], &mut { norm });
    }
    if !s.tied {
        add("output.weight".into(), &[d, vocab], &mut mat(4.0, d));
    }
    for i in 0..blocks {
        let mut add = |name: &str, dims: &[usize], value: Value| add(format!("blk.{i}.{name}"), dims, value);
        if let Some(q) = &s.qwen4 {
            for block in ["attn", "ffn"] {
                let mut add = |name: &str, dims: &[usize], value: Value| add(&format!("hc_{block}_{name}.weight"), dims, value);
                hyper_connection(&mut add, q, d, Some(s.joined));
            }
            if s.layers.get(i) != Some(&true) {
                add("indexer.q_proj.weight", &[d, q.index_heads * q.index_dim], &mut mat(1.0, d));
                add("indexer.k_proj.weight", &[d, q.index_dim], &mut mat(1.0, d));
                add("indexer.q_norm.weight", &[q.index_dim], &mut { norm });
                add("indexer.k_norm.weight", &[q.index_dim], &mut { norm });
            }
            if let Some(t) = q.table.as_ref().filter(|t| t.layer == i) {
                let (read, wide) = (t.row_dim * t.rows.len(), q.streams * d);
                add("ple_key.weight", &[read, wide], &mut mat(1.0, read));
                add("ple_value.weight", &[read, d], &mut mat(3.0, read));
                add("ple_norm_key.weight", &[wide], &mut { norm });
                add("ple_norm_query.weight", &[wide], &mut { norm });
                add("ple_norm_conv.weight", &[wide], &mut { norm });
                add("ple_conv1d.weight", &[t.kernel, wide], &mut |r| r.bell());
            }
        } else {
            add("attn_norm.weight", &[d], &mut { norm });
            add("post_attention_norm.weight", &[d], &mut { norm });
        }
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
            match &s.qwen4 {
                Some(q) => {
                    add("nextn.hnorm.weight", &[q.streams * d], &mut { norm });
                    hyper_connection(&mut |name, dims, value| add(&format!("nextn.hc_head_{name}.weight"), dims, value), q, d, None);
                }
                None => add("nextn.hnorm.weight", &[d], &mut { norm }),
            }
        }
    }
    g
}
