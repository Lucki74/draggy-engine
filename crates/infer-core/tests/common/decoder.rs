//! Small models of the types with ordinary attention that also have options which few models use. The weights are made up.

use super::{model, split, Gguf, Meta, Rng, Tensor};

/// What a model has besides the usual parts of a layer.
#[derive(Default)]
struct Parts {
    layers: usize,
    /// Norms on the outputs of the attention and of the feed-forward block.
    post_norms: bool,
    /// Norms on queries and keys.
    head_norms: bool,
    biases: bool,
    /// Uses the embeddings as the output matrix.
    tied: bool,
    /// Factors on the rotary positions, for short and for long contexts.
    long_rope: bool,
    /// Splits text like NemoChonk, with tokens for groups of digits.
    numbers: bool,
    /// Has a SentencePiece vocabulary.
    pieces: bool,
    /// The attention and the feed-forward block share a norm, which has an epsilon of another name.
    one_norm: bool,
}

const EMBD: usize = 64;
const FF: usize = 96;
pub const HEADS: usize = 4;
const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 32;

/// A window over the last 20 tokens in every layer but the sixth, local angles, norms on both sides of a block, GELU.
pub fn gemma3() -> Gguf {
    let window = ("attention.sliding_window", Meta::U32(20));
    let base = ("rope.freq_base", Meta::F32(100000.0));
    decoder("gemma3", &[window, base], &Parts { layers: 7, post_norms: true, head_norms: true, ..Parts::default() })
}

/// Norms on queries and keys and nothing else besides the usual parts.
pub fn qwen3() -> Gguf {
    decoder("qwen3", &[], &Parts { layers: 3, head_norms: true, ..Parts::default() })
}

/// Soft caps on the scores of the attention and of the tokens, and a window in every second layer.
pub fn gemma2() -> Gguf {
    let options = [
        ("attention.sliding_window", Meta::U32(20)),
        ("attn_logit_softcapping", Meta::F32(2.0)),
        ("final_logit_softcapping", Meta::F32(8.0)),
    ];
    decoder("gemma2", &options, &Parts { layers: 4, post_norms: true, tied: true, ..Parts::default() })
}

/// The same type without its soft caps in the file, which are the usual ones then. The attention has scores and
/// a share in the result that are large enough to notice that.
pub fn gemma2_bare() -> Gguf {
    let window = ("attention.sliding_window", Meta::U32(20));
    let mut g = decoder("gemma2", &[window], &Parts { layers: 4, post_norms: true, tied: true, ..Parts::default() });
    for (end, by) in [("attn_q.weight", 32.0), ("post_attention_norm.weight", 4.0)] {
        g.tensors.iter_mut().filter(|t| t.name.ends_with(end)).flat_map(|t| &mut t.data).for_each(|v| *v *= by);
    }
    g
}

/// Factors on the embeddings, the attention, the residual branches and the logits, biases, and stretched angles (YaRN).
pub fn granite() -> Gguf {
    let options = [
        ("embedding_scale", Meta::F32(1.7)),
        ("attention.scale", Meta::F32(0.09)),
        ("residual_scale", Meta::F32(0.6)),
        ("logit_scale", Meta::F32(1.4)),
        ("rope.scaling.type", Meta::Str("yarn".into())),
        ("rope.scaling.factor", Meta::F32(4.0)),
        ("rope.scaling.original_context_length", Meta::U32(1024)),
    ];
    decoder("granite", &options, &Parts { layers: 3, biases: true, ..Parts::default() })
}

/// Queries that grow with every 16 tokens, and stretched angles without the factor that usually comes with them.
pub fn mistral3() -> Gguf {
    let options = [
        ("attention.temperature_scale", Meta::F32(0.1)),
        ("rope.scaling.type", Meta::Str("yarn".into())),
        ("rope.scaling.factor", Meta::F32(4.0)),
        ("rope.scaling.original_context_length", Meta::U32(16)),
        ("rope.scaling.yarn_log_multiplier", Meta::F32(1.0)),
    ];
    decoder("mistral3", &options, &Parts { layers: 3, ..Parts::default() })
}

/// The factors of Granite with other numbers, and LongRoPE in a context that is short enough for its first list.
pub fn minicpm() -> Gguf {
    let options = [
        ("embedding_scale", Meta::F32(3.0)),
        ("residual_scale", Meta::F32(0.4)),
        ("logit_scale", Meta::F32(1.6)),
        ("rope.scaling.type", Meta::Str("longrope".into())),
        ("rope.scaling.attn_factor", Meta::F32(1.5)),
    ];
    decoder("minicpm", &options, &Parts { layers: 3, long_rope: true, ..Parts::default() })
}

/// The same type with the usual factors on the embeddings and the blocks, which the file leaves out then, and with a
/// context that needs the second list. Its blocks have outputs that are large enough to count next to the embeddings.
pub fn minicpm_long() -> Gguf {
    let options = [
        ("logit_scale", Meta::F32(2.0)),
        ("rope.scaling.type", Meta::Str("longrope".into())),
        ("rope.scaling.original_context_length", Meta::U32(100)),
    ];
    let mut g = decoder("minicpm", &options, &Parts { layers: 3, biases: true, tied: true, long_rope: true, ..Parts::default() });
    for end in ["attn_output.weight", "ffn_down.weight"] {
        g.tensors.iter_mut().filter(|t| t.name.ends_with(end)).flat_map(|t| &mut t.data).for_each(|v| *v *= 8.0);
    }
    g
}

/// A window over the last 20 tokens in every layer but the fourth, which has no positions, and one norm for both blocks
/// of a layer that also takes the mean away.
pub fn cohere2() -> Gguf {
    let options = [("attention.sliding_window", Meta::U32(20)), ("rope.freq_base", Meta::F32(1000.0)), ("logit_scale", Meta::F32(1.0))];
    decoder("cohere2", &options, &Parts { layers: 5, tied: true, one_norm: true, ..Parts::default() })
}

/// The same type with a list of the layers with a window, the usual base for the positions, biases and an output matrix.
pub fn cohere2_list() -> Gguf {
    let options = [
        ("attention.sliding_window", Meta::U32(9)),
        ("attention.sliding_window_pattern", Meta::Bools(vec![false, true, true])),
        ("logit_scale", Meta::F32(1.5)),
    ];
    decoder("cohere2", &options, &Parts { layers: 3, biases: true, one_norm: true, ..Parts::default() })
}

/// A plain Llama with the way of splitting text called `tekken-num3`.
pub fn numbers() -> Gguf {
    decoder("llama", &[], &Parts { layers: 2, numbers: true, ..Parts::default() })
}

/// A plain Llama with a SentencePiece vocabulary.
pub fn pieces() -> Gguf {
    decoder("llama", &[], &Parts { layers: 2, pieces: true, ..Parts::default() })
}

/// Special tokens of three kinds, among them runs of spaces and a line end, then bytes, characters and parts of words.
fn pieces_vocabulary() -> Vec<(String, Meta)> {
    let mut tokens: Vec<(String, i32)> =
        [("<unk>", 2), ("<s>", 3), ("</s>", 3), ("  ", 4), ("   ", 4), ("\n", 4)].map(|(t, kind)| (t.into(), kind)).into();
    tokens.extend((0..256).map(|b| (format!("<0x{b:02X}>"), 6)));
    tokens.extend(("\u{2581}.,;:!?()<>|_".chars()).chain('a'..='z').chain('A'..='Z').chain('0'..='9').map(|c| (c.into(), 1)));
    let words = ["th", "he", "at", "the", "\u{2581}t", "\u{2581}a", "\u{2581}the", "\u{2581}\u{2581}", "hen", "\u{2581}hen", "12"];
    tokens.extend(words.map(|t| (t.into(), 1)));
    let scores = (0..tokens.len()).map(|i| -(i as f32 * 7.0 % 31.0)).collect();
    let (tokens, kinds) = tokens.into_iter().unzip();
    [
        ("model", Meta::Str("llama".into())),
        ("tokens", Meta::Strs(tokens)),
        ("token_type", Meta::I32s(kinds)),
        ("scores", Meta::F32s(scores)),
        ("unknown_token_id", Meta::U32(0)),
        ("bos_token_id", Meta::U32(1)),
        ("eos_token_id", Meta::U32(2)),
    ]
    .map(|(k, v)| (format!("tokenizer.ggml.{k}"), v))
    .into()
}

/// Turns 12345678 into other tokens when it is cut from its start, or not at all, than when it is cut from its end.
const DIGITS: [&str; 9] = ["1 2", "12 3", "3 4", "34 5", "6 7", "67 8", "4 5", "45 6", "7 8"];

/// A token that no merges lead to. It is only found when a whole piece of text is looked up first.
const WHOLE: &str = "901";

/// Makes the tokenizer split text like NemoChonk, which also puts a token at the start.
pub fn cut_numbers(g: &mut Gguf) {
    g.set("tokenizer.ggml.pre", Meta::Str("tekken-num3".into()));
    g.remove("tokenizer.ggml.add_bos_token");
    for (k, v) in &mut g.meta {
        match (k.as_str(), v) {
            ("tokenizer.ggml.tokens", Meta::Strs(tokens)) => {
                tokens.extend(DIGITS.map(|d| d.replace(' ', "")).into_iter().chain([WHOLE.into()]))
            }
            ("tokenizer.ggml.merges", Meta::Strs(merges)) => merges.extend(DIGITS.map(String::from)),
            ("tokenizer.ggml.token_type", Meta::I32s(kinds)) => kinds.extend([1; DIGITS.len() + 1]),
            _ => {}
        }
    }
    let start = |tokens: &[String]| tokens.iter().position(|t| t == "<|endoftext|>");
    let start = g.meta.iter().find_map(|(_, v)| if let Meta::Strs(t) = v { start(t) } else { None }).unwrap();
    g.set("tokenizer.ggml.bos_token_id", Meta::U32(start as u32));
}

fn decoder(arch: &str, options: &[(&str, Meta)], parts: &Parts) -> Gguf {
    // The tokenizer is that of the other small models.
    let mut g = Gguf { meta: model(&split()).meta, ..Gguf::default() };
    g.meta.retain(|(k, _)| k.starts_with("tokenizer."));
    if parts.numbers {
        cut_numbers(&mut g);
    }
    if parts.pieces {
        g.meta = pieces_vocabulary();
    }
    // llama.cpp needs heads of this type that are as long as the embedding together.
    let (heads, kv_heads) = if parts.one_norm { (EMBD / HEAD_DIM, 1) } else { (HEADS, KV_HEADS) };
    let vocab = g.meta.iter().find_map(|(_, v)| if let Meta::Strs(t) = v { Some(t.len()) } else { None }).unwrap();
    g.set("general.architecture", Meta::Str(arch.into()));
    g.set("general.name", Meta::Str("tiny".into()));
    for (k, v) in [
        ("embedding_length", EMBD),
        ("feed_forward_length", FF),
        ("block_count", parts.layers),
        ("context_length", 4096),
        ("attention.head_count", heads),
        ("attention.head_count_kv", kv_heads),
        ("attention.key_length", HEAD_DIM),
        ("attention.value_length", HEAD_DIM),
        ("rope.dimension_count", HEAD_DIM),
    ] {
        g.set(&format!("{arch}.{k}"), Meta::U32(v as u32));
    }
    let epsilon = if parts.one_norm { ("layer_norm_epsilon", 1e-2) } else { ("layer_norm_rms_epsilon", 1e-6) };
    g.set(&format!("{arch}.attention.{}", epsilon.0), Meta::F32(epsilon.1));
    for (k, v) in options {
        g.set(&format!("{arch}.{k}"), v.clone());
    }

    let mut rng = Rng(0x5eed_4321_dcba_0053);
    // Outputs of a matrix are about as large as its inputs times `gain`.
    let mut matrix = |name: String, cols: usize, rows: usize, gain: f32| {
        let data = (0..cols * rows).map(|_| rng.bell() * gain / (cols as f32).sqrt()).collect();
        g.tensors.push(Tensor { name, dims: vec![cols, rows], data });
    };
    let (q, kv) = (heads * HEAD_DIM, kv_heads * HEAD_DIM);
    matrix("token_embd.weight".into(), EMBD, vocab, 4.0);
    if !parts.tied {
        matrix("output.weight".into(), EMBD, vocab, 4.0);
    }
    for i in 0..parts.layers {
        for (name, cols, rows, gain) in [
            ("attn_q", EMBD, q, 1.5),
            ("attn_k", EMBD, kv, 1.5),
            ("attn_v", EMBD, kv, 1.0),
            ("attn_output", q, EMBD, 3.0),
            ("ffn_gate", EMBD, FF, 1.0),
            ("ffn_up", EMBD, FF, 1.0),
            ("ffn_down", FF, EMBD, 2.0),
        ] {
            matrix(format!("blk.{i}.{name}.weight"), cols, rows, gain);
        }
    }
    let mut vector = |name: String, n: usize, middle: f32, reach: f32| {
        let data = (0..n).map(|_| middle + reach * rng.even()).collect();
        g.tensors.push(Tensor { name, dims: vec![n], data });
    };
    vector("output_norm.weight".into(), EMBD, 1.0, 0.3);
    if parts.long_rope {
        vector("rope_factors_short.weight".into(), HEAD_DIM / 2, 1.5, 0.5);
        vector("rope_factors_long.weight".into(), HEAD_DIM / 2, 5.0, 3.0);
    }
    for i in 0..parts.layers {
        for (name, n, there) in [
            ("attn_norm", EMBD, true),
            ("ffn_norm", EMBD, !parts.one_norm),
            ("post_attention_norm", EMBD, parts.post_norms),
            ("post_ffw_norm", EMBD, parts.post_norms),
            ("attn_q_norm", HEAD_DIM, parts.head_norms),
            ("attn_k_norm", HEAD_DIM, parts.head_norms),
        ] {
            if there {
                vector(format!("blk.{i}.{name}.weight"), n, 1.0, 0.3);
            }
        }
        for (name, n) in [("attn_q", q), ("attn_k", kv), ("attn_v", kv)] {
            if parts.biases {
                vector(format!("blk.{i}.{name}.bias"), n, 0.0, 0.5);
            }
        }
    }
    g
}
