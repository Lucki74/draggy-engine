//! Small models that turn a text into a vector. The weights are made up.

use super::{Gguf, Meta, Rng, Tensor};

const LAYERS: usize = 3;
/// The first tokens, all of them special.
const SPECIAL: [&str; 5] = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"];

/// The mean of all tokens, matrices in Q4_K, and one matrix for queries, keys and values, like the file that Draggy uses.
pub fn nomic() -> Gguf {
    nomic_bert(1, true, 256)
}

/// The vector of the first token, matrices in F32, and one for each of queries, keys and values.
pub fn nomic_first() -> Gguf {
    nomic_bert(2, false, 64)
}

/// Adds a WordPiece tokenizer and returns how many tokens it has.
fn vocabulary(g: &mut Gguf) -> usize {
    let mut tokens: Vec<String> = SPECIAL.map(String::from).to_vec();
    tokens.extend(["the", "cat", "cafe", "return", "."].map(|word| format!("\u{2581}{word}")));
    for c in ('a'..='z').chain('0'..='9') {
        tokens.extend([c.to_string(), format!("\u{2581}{c}")]);
    }
    tokens.extend("!=()[]{};,+\u{4f60}\u{43c}\u{1112}".chars().map(|c| format!("\u{2581}{c}")));
    tokens.extend(["at", "an", "\u{438}", "\u{440}", "ing"].map(String::from));
    let vocab = tokens.len();
    g.set("tokenizer.ggml.model", Meta::Str("bert".into()));
    g.set("tokenizer.ggml.token_type", Meta::I32s((0..vocab).map(|i| if i < SPECIAL.len() { 3 } else { 1 }).collect()));
    g.set("tokenizer.ggml.tokens", Meta::Strs(tokens));
    g.set("tokenizer.ggml.token_type_count", Meta::U32(2));
    for (name, id) in [("padding", 0), ("unknown", 1), ("bos", 2), ("seperator", 3)] {
        g.set(&format!("tokenizer.ggml.{name}_token_id"), Meta::U32(id));
    }
    vocab
}

/// A layer that sees the whole text and then two with a window of 9 tokens, which have angles of their own, the exact GELU
/// and the mean of all tokens, like the files that Draggy uses.
pub fn modern() -> Gguf {
    let window = ("attention.sliding_window", Meta::U32(9));
    modern_bert(&[window, ("rope.freq_base_swa", Meta::F32(50.0)), ("pooling_type", Meta::U32(1))], true)
}

/// The other choices: a list of the layers with a window, their usual angles, a norm in front of the first layer too, SiLU,
/// and the vector of the first token.
pub fn modern_first() -> Gguf {
    let options = [
        ("attention.sliding_window", Meta::U32(6)),
        ("attention.sliding_window_pattern", Meta::Bools(vec![true, false, true, true])),
        ("hidden_activation", Meta::Str("silu".into())),
        ("pooling_type", Meta::U32(2)),
    ];
    modern_bert(&options, false)
}

fn modern_bert(options: &[(&str, Meta)], like_draggy: bool) -> Gguf {
    let (embd, ff, layers) = (64, 96, 4);
    let mut g = Gguf { q8: like_draggy, ..Gguf::default() };
    g.set("general.architecture", Meta::Str("modern-bert".into()));
    g.set("general.name", Meta::Str("tiny".into()));
    for (k, v) in [
        ("embedding_length", embd as u32),
        ("feed_forward_length", ff as u32),
        ("block_count", layers as u32),
        ("context_length", 2048),
        ("attention.head_count", 2),
    ] {
        g.set(&format!("modern-bert.{k}"), Meta::U32(v));
    }
    g.set("modern-bert.attention.causal", Meta::Bool(false));
    g.set("modern-bert.attention.layer_norm_epsilon", Meta::F32(1e-2));
    g.set("modern-bert.rope.freq_base", Meta::F32(1000.0));
    for (k, v) in options {
        g.set(&format!("modern-bert.{k}"), v.clone());
    }
    let vocab = vocabulary(&mut g);

    let mut rng = Rng(0x5eed_4321_abcd_0099);
    let mut matrix = |name: String, cols: usize, rows: usize, gain: f32| {
        let data = (0..cols * rows).map(|_| rng.bell() * gain / (cols as f32).sqrt()).collect();
        g.tensors.push(Tensor { name, dims: vec![cols, rows], data });
    };
    matrix("token_embd.weight".into(), embd, vocab, 8.0);
    for i in 0..layers {
        let mut layer = |name: &str, cols, rows, gain| matrix(format!("blk.{i}.{name}.weight"), cols, rows, gain);
        layer("attn_qkv", embd, 3 * embd, 1.5);
        layer("attn_output", embd, embd, 2.0);
        layer("ffn_up", embd, 2 * ff, 1.0);
        layer("ffn_down", ff, embd, 2.0);
    }
    let mut norm = |name: String| {
        let data = (0..embd).map(|_| 1.0 + 0.3 * rng.even()).collect();
        g.tensors.push(Tensor { name: format!("{name}.weight"), dims: vec![embd], data });
    };
    norm("token_embd_norm".into());
    norm("output_norm".into());
    for i in 0..layers {
        if i > 0 || !like_draggy {
            norm(format!("blk.{i}.attn_norm"));
        }
        norm(format!("blk.{i}.ffn_norm"));
    }
    g
}

fn nomic_bert(pooling: u32, like_draggy: bool, embd: usize) -> Gguf {
    let ff = 2 * embd;
    let mut g = Gguf { q4: like_draggy, ..Gguf::default() };
    g.set("general.architecture", Meta::Str("nomic-bert".into()));
    g.set("general.name", Meta::Str("tiny".into()));
    for (k, v) in [
        ("embedding_length", embd as u32),
        ("feed_forward_length", ff as u32),
        ("block_count", LAYERS as u32),
        ("context_length", 2048),
        ("attention.head_count", 4),
        ("pooling_type", pooling),
    ] {
        g.set(&format!("nomic-bert.{k}"), Meta::U32(v));
    }
    g.set("nomic-bert.attention.causal", Meta::Bool(false));
    g.set("nomic-bert.attention.layer_norm_epsilon", Meta::F32(1e-2));
    g.set("nomic-bert.rope.freq_base", Meta::F32(1000.0));
    let vocab = vocabulary(&mut g);

    let mut rng = Rng(0x5eed_1234_dcba_0077);
    // Outputs of a matrix are about as large as its inputs times `gain`.
    let mut matrix = |name: String, cols: usize, rows: usize, gain: f32| {
        let data = (0..cols * rows).map(|_| rng.bell() * gain / (cols as f32).sqrt()).collect();
        g.tensors.push(Tensor { name, dims: vec![cols, rows], data });
    };
    matrix("token_embd.weight".into(), embd, vocab, 16.0);
    matrix("token_types.weight".into(), embd, 2, 8.0);
    for i in 0..LAYERS {
        let mut layer = |name: &str, cols, rows, gain| matrix(format!("blk.{i}.{name}.weight"), cols, rows, gain);
        if like_draggy {
            layer("attn_qkv", embd, 3 * embd, 1.5);
        } else {
            for name in ["attn_q", "attn_k", "attn_v"] {
                layer(name, embd, embd, 1.5);
            }
        }
        layer("attn_output", embd, embd, 2.0);
        layer("ffn_gate", embd, ff, 1.0);
        layer("ffn_up", embd, ff, 1.0);
        layer("ffn_down", ff, embd, 2.0);
    }
    let mut norm = |name: String| {
        for (end, middle) in [("weight", 1.0), ("bias", 0.0)] {
            let data = (0..embd).map(|_| middle + 0.3 * rng.even()).collect();
            g.tensors.push(Tensor { name: format!("{name}.{end}"), dims: vec![embd], data });
        }
    };
    norm("token_embd_norm".into());
    for i in 0..LAYERS {
        norm(format!("blk.{i}.attn_output_norm"));
        norm(format!("blk.{i}.layer_output_norm"));
    }
    g
}

/// A block of Q4_K: eight parts of 32 weights, each with a scale and an offset. Simpler than what llama-quantize does.
pub fn q4_k(x: &[f32; 256]) -> [u8; 144] {
    let parts = x.as_chunks::<32>().0;
    let offsets: Vec<f32> = parts.iter().map(|p| -p.iter().fold(0f32, |a, b| a.min(*b))).collect();
    let scales: Vec<f32> = parts.iter().zip(&offsets).map(|(p, o)| (p.iter().fold(0f32, |a, b| a.max(*b)) + o) / 15.0).collect();
    // The smallest power of two that is enough, and its bits as a 16-bit number.
    let unit = |v: &[f32]| {
        let most = v.iter().fold(0f32, |a, b| a.max(*b));
        let halvings = (0..14).take_while(|n| 63.0 / 2f32.powi(n + 1) >= most).count();
        (0.5f32.powi(halvings as i32), ((15 - halvings as u16) << 10).to_le_bytes())
    };
    let ((d, d_bits), (d_offset, d_offset_bits)) = (unit(&scales), unit(&offsets));
    let mut out = [0u8; 144];
    out[..2].copy_from_slice(&d_bits);
    out[2..4].copy_from_slice(&d_offset_bits);
    for (i, p) in parts.iter().enumerate() {
        let steps = |v: f32, unit: f32| (v / unit).round().clamp(0.0, 63.0) as u8;
        let (s, o) = (steps(scales[i], d).max(1), steps(offsets[i], d_offset));
        if i < 4 {
            out[4 + i] |= s;
            out[8 + i] |= o;
        } else {
            out[i] |= s >> 4 << 6;
            out[4 + i] |= o >> 4 << 6;
            out[8 + i] = s & 15 | (o & 15) << 4;
        }
        for (j, v) in p.iter().enumerate() {
            let q = (v + o as f32 * d_offset) / (s as f32 * d);
            out[16 + i / 2 * 32 + j] |= (q.round().clamp(0.0, 15.0) as u8) << (i % 2 * 4);
        }
    }
    out
}
