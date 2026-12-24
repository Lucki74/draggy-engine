//! Small models of Gemma 4 with made-up weights.

use super::{Gguf, Meta, Rng, Tensor};

pub const EMBD: usize = 64;
pub const HEADS: usize = 4;
/// Head sizes of the layers with a window and of those that see everything.
pub const HEAD_DIMS: [usize; 2] = [32, 64];
const PER_LAYER: usize = 32;

struct Parts {
    /// True for the layers with a window.
    local: Vec<bool>,
    /// Layers at the end that read the keys and values of others.
    shared: usize,
    per_layer: bool,
    /// Uses the keys of this layer as its values.
    no_values: Option<usize>,
    scales: bool,
    tied: bool,
}

/// All parts of the small models: a vector per layer, shared keys and values, and larger feed-forward blocks at the end.
pub fn gemma4() -> Gguf {
    let local = [true, false, true, true, false, true, false, true].to_vec();
    let parts = Parts { local, shared: 3, per_layer: true, no_values: None, scales: true, tied: false };
    let mut g = build(&parts, &[2, 1], |i| if i < 5 { 96 } else { 192 });
    for (k, v) in [
        ("rope.freq_base_swa", 5000.0),
        ("final_logit_softcapping", 8.0),
        // Large, because one of the norms takes another multiple of it.
        ("attention.layer_norm_rms_epsilon", 0.01),
    ] {
        g.set(&format!("gemma4.{k}"), Meta::F32(v));
    }
    g
}

/// What the large models are like, with everything optional left out.
pub fn gemma4_plain() -> Gguf {
    let local = [true, true, false, true].to_vec();
    build(&Parts { local, shared: 0, per_layer: false, no_values: Some(1), scales: false, tied: true }, &[2, 2], |_| 96)
}

/// Merges with spaces as in the files. "it" has a token but no merge, and three line breaks are a token that merging in
/// pairs would miss.
const MERGES: [&str; 9] = ["\u{2581} t", "h e", "\u{2581}t he", "i n", "e r", "a n", "o n", "\u{2581} \u{2581}", "\n \n"];

/// Adds a small tokenizer and returns the number of its tokens. Q, X, 2 and every accent have no token of their own.
fn tokenizer(g: &mut Gguf) -> usize {
    let (normal, control, user, byte) = (1, 3, 4, 6);
    let mut tokens: Vec<(String, i32)> = ["<pad>", "<eos>", "<bos>", "<unk>", "<|turn>", "<turn|>"].map(|t| (t.into(), control)).into();
    tokens.extend(["<|tool_call>", "<|tool_response>"].map(|t| (t.into(), user)));
    tokens.push(("</s>".into(), normal));
    tokens.extend((0..256).map(|b| (format!("<0x{b:02X}>"), byte)));
    let single = (' '..='~').filter(|c| !" QX2".contains(*c)).chain(['\u{2581}', '\n']);
    tokens.extend(single.map(|c| (c.to_string(), normal)));
    tokens.extend(MERGES.iter().map(|m| (m.replace(' ', ""), normal)));
    tokens.extend(["it", "\n\n\n"].map(|t| (t.into(), normal)));
    let count = tokens.len();
    let (tokens, kinds) = tokens.into_iter().unzip();
    for (k, v) in [
        ("model", Meta::Str("gemma4".into())),
        ("tokens", Meta::Strs(tokens)),
        ("token_type", Meta::I32s(kinds)),
        ("merges", Meta::Strs(MERGES.map(String::from).into())),
        ("eos_token_id", Meta::U32(1)),
        ("bos_token_id", Meta::U32(2)),
        // It is added in spite of this.
        ("add_bos_token", Meta::Bool(false)),
    ] {
        g.set(&format!("tokenizer.ggml.{k}"), v);
    }
    count
}

fn build(parts: &Parts, kv_heads: &[usize; 2], n_ff: impl Fn(usize) -> usize) -> Gguf {
    let mut g = Gguf::default();
    let vocab = tokenizer(&mut g);
    g.set("general.architecture", Meta::Str("gemma4".into()));
    g.set("general.name", Meta::Str("tiny".into()));
    let layers = parts.local.len();
    let kind = |i: usize| !parts.local[i] as usize;
    for (k, v) in [
        ("embedding_length", EMBD),
        ("block_count", layers),
        ("context_length", 4096),
        ("attention.head_count", HEADS),
        ("attention.key_length", HEAD_DIMS[1]),
        ("attention.value_length", HEAD_DIMS[1]),
        ("attention.key_length_swa", HEAD_DIMS[0]),
        ("attention.value_length_swa", HEAD_DIMS[0]),
        ("rope.dimension_count", HEAD_DIMS[1]),
        ("rope.dimension_count_swa", HEAD_DIMS[0] / 2),
        ("attention.sliding_window", 20),
        ("embedding_length_per_layer_input", if parts.per_layer { PER_LAYER } else { 0 }),
    ] {
        g.set(&format!("gemma4.{k}"), Meta::U32(v as u32));
    }
    let list = |f: &dyn Fn(usize) -> usize| Meta::I32s((0..layers).map(|i| f(i) as i32).collect());
    g.set("gemma4.feed_forward_length", list(&n_ff));
    g.set("gemma4.attention.head_count_kv", list(&|i| kv_heads[kind(i)]));
    g.set("gemma4.attention.sliding_window_pattern", Meta::Bools(parts.local.clone()));
    if parts.shared > 0 {
        g.set("gemma4.attention.shared_kv_layers", Meta::U32(parts.shared as u32));
    }
    g.set("gemma4.rope.freq_base", Meta::F32(1e6));
    g.set("gemma4.attention.layer_norm_rms_epsilon", Meta::F32(1e-6));

    let mut rng = Rng(0x1234_9876_0fed_cba1);
    // Outputs of a matrix are about as large as its inputs times `gain`.
    let mut matrix = |name: String, cols: usize, rows: usize, gain: f32| {
        let data = (0..cols * rows).map(|_| rng.bell() * gain / (cols as f32).sqrt()).collect();
        g.tensors.push(Tensor { name, dims: vec![cols, rows], data });
    };
    // The embeddings are multiplied by the root of their length, and the logits have to stay near the soft cap.
    matrix("token_embd.weight".into(), EMBD, vocab, if parts.tied { 1.2 } else { 1.0 });
    if !parts.tied {
        matrix("output.weight".into(), EMBD, vocab, 6.0);
    }
    if parts.per_layer {
        matrix("per_layer_token_embd.weight".into(), PER_LAYER * layers, vocab, 4.0);
        matrix("per_layer_model_proj.weight".into(), EMBD, PER_LAYER * layers, 0.3);
    }
    for i in 0..layers {
        let (hd, ff) = (HEAD_DIMS[kind(i)], n_ff(i));
        let kv = kv_heads[kind(i)] * hd;
        let own = i < layers - parts.shared;
        for (name, cols, rows, there) in [
            ("attn_q", EMBD, HEADS * hd, true),
            ("attn_k", EMBD, kv, own),
            ("attn_v", EMBD, kv, own && parts.no_values != Some(i)),
            ("attn_output", HEADS * hd, EMBD, true),
            ("ffn_gate", EMBD, ff, true),
            ("ffn_up", EMBD, ff, true),
            ("ffn_down", ff, EMBD, true),
            ("inp_gate", EMBD, PER_LAYER, parts.per_layer),
            ("proj", PER_LAYER, EMBD, parts.per_layer),
        ] {
            if there {
                matrix(format!("blk.{i}.{name}.weight"), cols, rows, 1.0);
            }
        }
    }
    let mut vector = |name: String, n: usize, middle: f32, reach: f32| {
        let data = (0..n).map(|_| middle + reach * rng.even()).collect();
        g.tensors.push(Tensor { name, dims: vec![n], data });
    };
    vector("output_norm.weight".into(), EMBD, 1.0, 0.3);
    if parts.per_layer {
        vector("per_layer_proj_norm.weight".into(), PER_LAYER, 1.5, 0.5);
    }
    for i in 0..layers {
        let hd = HEAD_DIMS[kind(i)];
        for (name, n, middle, there) in [
            ("attn_norm", EMBD, 1.0, true),
            // Nothing else scales the scores.
            ("attn_q_norm", hd, 0.5, true),
            ("attn_k_norm", hd, 0.5, i < layers - parts.shared),
            ("post_attention_norm", EMBD, 0.5, true),
            ("ffn_norm", EMBD, 1.0, true),
            ("post_ffw_norm", EMBD, 0.4, true),
            ("post_norm", EMBD, 0.4, parts.per_layer),
            ("layer_output_scale", 1, 0.8, parts.scales),
        ] {
            if there {
                vector(format!("blk.{i}.{name}.weight"), n, middle, 0.3 * middle);
            }
        }
    }
    // A quarter of the pairs of a head turn.
    let data = (0..HEAD_DIMS[1] / 2).map(|i| if i < HEAD_DIMS[1] / 8 { 1.0 } else { 1e30 }).collect();
    g.tensors.push(Tensor { name: "rope_freqs.weight".into(), dims: vec![HEAD_DIMS[1] / 2], data });
    g
}
