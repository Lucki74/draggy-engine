//! Small models of the types with a gate on the attention output that has a matrix of its own. The weights are made up.

use super::{mat, model, norm, split, Gguf, Meta, Rng, Tensor};

pub const EMBD: usize = 64;
const FF: usize = 96;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
pub const EXPERTS: usize = 12;
const EXPERT_FF: usize = 32;

/// What differs between the MiniCPM5 models.
struct Mini {
    dense_first: usize,
    /// Experts that every token uses.
    shared: usize,
    /// How the router scores the experts: 1 is softmax and 2 sigmoid. `None` leaves it out.
    scores: Option<u32>,
    /// Makes the weights of the chosen experts add up to 1.
    share_out: bool,
    scale: f32,
    /// Writes `attn_qkv` instead of three matrices and uses the embeddings as the output matrix.
    joined: bool,
}

/// Built like MiniCPM5 15B-A2.5B: one layer without experts, then a shared expert next to the chosen ones.
pub fn minicpm5() -> Gguf {
    mini(&Mini { dense_first: 1, shared: 2, scores: None, share_out: true, scale: 2.2, joined: false })
}

/// The same with matrices in Q8_0.
pub fn minicpm5_q8() -> Gguf {
    Gguf { q8: true, ..minicpm5() }
}

/// The settings that the real model doesn't use.
pub fn minicpm5_plain() -> Gguf {
    mini(&Mini { dense_first: 0, shared: 0, scores: Some(1), share_out: false, scale: 5.0, joined: true })
}

/// A model without weights and the size of its vocabulary, whose words are those of the other small models.
fn words(arch: &str, pre: &str) -> (Gguf, usize) {
    let mut g = Gguf { meta: model(&split()).meta, ..Gguf::default() };
    g.meta.retain(|(k, _)| k.starts_with("tokenizer."));
    g.set("tokenizer.ggml.pre", Meta::Str(pre.into()));
    let vocab = g.meta.iter().find_map(|(_, v)| if let Meta::Strs(t) = v { Some(t.len()) } else { None }).unwrap();
    g.set("general.architecture", Meta::Str(arch.into()));
    g.set("general.name", Meta::Str("tiny".into()));
    (g, vocab)
}

fn mini(m: &Mini) -> Gguf {
    const LAYERS: usize = 4;
    let (mut g, vocab) = words("minicpm5_moe", "minicpm5");
    let mut set = |key: &str, v: Meta| g.set(&format!("minicpm5_moe.{key}"), v);
    for (key, v) in [
        ("embedding_length", EMBD),
        ("feed_forward_length", FF),
        ("block_count", LAYERS),
        ("context_length", 4096),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("attention.key_length", HEAD_DIM),
        ("attention.value_length", HEAD_DIM),
        ("rope.dimension_count", HEAD_DIM),
        ("leading_dense_block_count", m.dense_first),
        ("expert_count", EXPERTS),
        ("expert_used_count", 4),
        ("expert_shared_count", m.shared),
        ("expert_feed_forward_length", EXPERT_FF),
    ] {
        set(key, Meta::U32(v as u32));
    }
    set("rope.freq_base", Meta::F32(50000.0));
    set("attention.layer_norm_rms_epsilon", Meta::F32(1e-6));
    set("expert_weights_norm", Meta::Bool(m.share_out));
    set("expert_weights_scale", Meta::F32(m.scale));
    if let Some(kind) = m.scores {
        set("expert_gating_func", Meta::U32(kind));
    }

    let mut rng = Rng(0x5eed_9876_abcd_0051);
    let mut add = |name: &str, dims: &[usize], value: &mut dyn FnMut(&mut Rng) -> f32| {
        let data = (0..dims.iter().product()).map(|_| value(&mut rng)).collect();
        g.tensors.push(Tensor { name: format!("{name}.weight"), dims: dims.to_vec(), data });
    };
    let (q, kv) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    add("token_embd", &[EMBD, vocab], &mut mat(4.0, EMBD));
    add("output_norm", &[EMBD], &mut norm);
    if !m.joined {
        add("output", &[EMBD, vocab], &mut mat(4.0, EMBD));
    }
    for i in 0..LAYERS {
        let mut add = |name: &str, dims: &[usize], value: &mut dyn FnMut(&mut Rng) -> f32| add(&format!("blk.{i}.{name}"), dims, value);
        add("attn_norm", &[EMBD], &mut norm);
        add("ffn_norm", &[EMBD], &mut norm);
        if m.joined {
            add("attn_qkv", &[EMBD, q + 2 * kv], &mut mat(1.5, EMBD));
        } else {
            add("attn_q", &[EMBD, q], &mut mat(1.5, EMBD));
            add("attn_k", &[EMBD, kv], &mut mat(1.5, EMBD));
            add("attn_v", &[EMBD, kv], &mut mat(1.0, EMBD));
        }
        add("attn_gate", &[EMBD, q], &mut mat(2.0, EMBD));
        add("attn_output", &[q, EMBD], &mut mat(5.0, q));
        if i < m.dense_first {
            add("ffn_gate", &[EMBD, FF], &mut mat(1.0, EMBD));
            add("ffn_up", &[EMBD, FF], &mut mat(1.0, EMBD));
            add("ffn_down", &[FF, EMBD], &mut mat(2.0, FF));
            continue;
        }
        add("ffn_gate_inp", &[EMBD, EXPERTS], &mut mat(1.5, EMBD));
        add("exp_probs_b", &[EXPERTS], &mut |r| 0.3 * r.even());
        add("ffn_gate_exps", &[EMBD, EXPERT_FF, EXPERTS], &mut mat(1.0, EMBD));
        add("ffn_up_exps", &[EMBD, EXPERT_FF, EXPERTS], &mut mat(1.0, EMBD));
        add("ffn_down_exps", &[EXPERT_FF, EMBD, EXPERTS], &mut mat(2.0, EXPERT_FF));
        if m.shared > 0 {
            let ff = m.shared * EXPERT_FF;
            add("ffn_gate_shexp", &[EMBD, ff], &mut mat(1.0, EMBD));
            add("ffn_up_shexp", &[EMBD, ff], &mut mat(1.0, EMBD));
            add("ffn_down_shexp", &[ff, EMBD], &mut mat(2.0, ff));
        }
    }
    for t in g.tensors.iter_mut().filter(|t| t.name.ends_with("exp_probs_b.weight")) {
        t.name = t.name.replace(".weight", ".bias");
    }
    g
}

/// What a layer of LFM3 passes information from one token to the next with.
#[derive(Clone, Copy, PartialEq)]
enum Mix {
    Convolution,
    /// Attention to the whole text.
    Full,
    /// Attention within the sliding window.
    Window,
}

/// What differs between the LFM3 models.
struct Lfm {
    layers: &'static [Mix],
    /// Tokens that the convolution looks at.
    reach: usize,
    /// Norms on the outputs of the blocks.
    output_norms: bool,
    /// Pairs that the position doesn't turn in the layers that see the whole text. The real model has them at the end of a
    /// head, but there they would hardly turn within the few tokens of a test.
    still: usize,
    /// Writes `attn_qkv` instead of three matrices, and an output matrix instead of using the embeddings.
    joined: bool,
}

/// Built like LFM3 1.7B.
pub fn lfm3() -> Gguf {
    use Mix::*;
    lfm(&Lfm { layers: &[Convolution, Convolution, Full, Convolution, Window], reach: 7, output_norms: true, still: 6, joined: false })
}

/// The same with matrices in Q8_0.
pub fn lfm3_q8() -> Gguf {
    Gguf { q8: true, ..lfm3() }
}

/// The settings that the real model doesn't use.
pub fn lfm3_plain() -> Gguf {
    use Mix::*;
    lfm(&Lfm { layers: &[Window, Convolution, Full], reach: 3, output_norms: false, still: 0, joined: true })
}

fn lfm(m: &Lfm) -> Gguf {
    let (mut g, vocab) = words("lfm3", "lfm2");
    let mut set = |key: &str, v: Meta| g.set(&format!("lfm3.{key}"), v);
    for (key, v) in [
        ("embedding_length", EMBD),
        ("feed_forward_length", FF),
        ("block_count", m.layers.len()),
        ("context_length", 4096),
        ("attention.head_count", HEADS),
        ("attention.key_length", HEAD_DIM),
        ("attention.value_length", HEAD_DIM),
        ("attention.sliding_window", 12),
        ("rope.dimension_count", HEAD_DIM),
        ("shortconv.l_cache", m.reach),
    ] {
        set(key, Meta::U32(v as u32));
    }
    let heads = m.layers.iter().map(|l| if *l == Mix::Convolution { 0 } else { KV_HEADS as i32 });
    set("attention.head_count_kv", Meta::I32s(heads.collect()));
    set("attention.sliding_window_pattern", Meta::Bools(m.layers.iter().map(|l| *l == Mix::Window).collect()));
    set("rope.freq_base", Meta::F32(1e6));
    set("rope.freq_base_swa", Meta::F32(10000.0));
    set("attention.layer_norm_rms_epsilon", Meta::F32(1e-5));

    let mut rng = Rng(0x1f03_2b5d_77c1_e6a9);
    let mut add = |name: &str, dims: &[usize], value: &mut dyn FnMut(&mut Rng) -> f32| {
        let data = (0..dims.iter().product()).map(|_| value(&mut rng)).collect();
        g.tensors.push(Tensor { name: format!("{name}.weight"), dims: dims.to_vec(), data });
    };
    let (q, kv) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    add("token_embd", &[EMBD, vocab], &mut mat(4.0, EMBD));
    add("output_norm", &[EMBD], &mut norm);
    if m.joined {
        add("output", &[EMBD, vocab], &mut mat(4.0, EMBD));
    }
    let mut pair = 0;
    add("rope_freqs", &[HEAD_DIM / 2], &mut |_| {
        pair += 1;
        if pair <= m.still {
            1e30
        } else {
            1.0
        }
    });
    for (i, mix) in m.layers.iter().enumerate() {
        let mut add = |name: &str, dims: &[usize], value: &mut dyn FnMut(&mut Rng) -> f32| add(&format!("blk.{i}.{name}"), dims, value);
        add("attn_norm", &[EMBD], &mut norm);
        add("ffn_norm", &[EMBD], &mut norm);
        if m.output_norms {
            add("post_attention_norm", &[EMBD], &mut norm);
            add("post_ffw_norm", &[EMBD], &mut norm);
        }
        add("ffn_gate", &[EMBD, FF], &mut mat(1.0, EMBD));
        add("ffn_up", &[EMBD, FF], &mut mat(1.0, EMBD));
        add("ffn_down", &[FF, EMBD], &mut mat(2.0, FF));
        if *mix == Mix::Convolution {
            add("shortconv.conv", &[m.reach, EMBD], &mut |r| 0.7 * r.bell());
            add("shortconv.in_proj", &[EMBD, 3 * EMBD], &mut mat(1.0, EMBD));
            add("shortconv.out_proj", &[EMBD, EMBD], &mut mat(2.0, EMBD));
            continue;
        }
        if m.joined {
            add("attn_qkv", &[EMBD, q + 2 * kv], &mut mat(1.5, EMBD));
        } else {
            add("attn_q", &[EMBD, q], &mut mat(1.5, EMBD));
            add("attn_k", &[EMBD, kv], &mut mat(1.5, EMBD));
            add("attn_v", &[EMBD, kv], &mut mat(1.0, EMBD));
        }
        add("attn_q_norm", &[HEAD_DIM], &mut norm);
        add("attn_k_norm", &[HEAD_DIM], &mut norm);
        add("attn_gate", &[EMBD, HEADS], &mut mat(2.0, EMBD));
        add("attn_output", &[q, EMBD], &mut mat(5.0, q));
    }
    g
}

/// What differs between the Muse Glimmer models.
struct Muse {
    /// Which layers stay within the sliding window, as a flag for each or as a period.
    pattern: Meta,
    /// Base of the rotary positions in those layers, if it isn't the usual one.
    window_base: Option<f32>,
    logit_scale: f32,
    softcap: Option<f32>,
    /// Writes `attn_qkv` instead of three matrices.
    joined: bool,
}

/// Built like Muse Glimmer 1.5 30B.
pub fn muse() -> Gguf {
    let pattern = Meta::Bools(vec![true, true, false, true]);
    muse_glimmer(&Muse { pattern, window_base: None, logit_scale: 0.4, softcap: Some(6.0), joined: false })
}

/// The same with matrices in Q8_0.
pub fn muse_q8() -> Gguf {
    Gguf { q8: true, ..muse() }
}

/// The settings that the real model doesn't use.
pub fn muse_plain() -> Gguf {
    muse_glimmer(&Muse { pattern: Meta::U32(2), window_base: Some(300.0), logit_scale: 1.7, softcap: None, joined: true })
}

fn muse_glimmer(m: &Muse) -> Gguf {
    const LAYERS: usize = 4;
    let (mut g, vocab) = words("muse-glimmer", "inkling2");
    let mut set = |key: &str, v: Meta| g.set(&format!("muse-glimmer.{key}"), v);
    for (key, v) in [
        ("embedding_length", EMBD),
        ("feed_forward_length", FF),
        ("block_count", LAYERS),
        ("context_length", 4096),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("attention.key_length", HEAD_DIM),
        ("attention.value_length", HEAD_DIM),
        ("attention.sliding_window", 12),
    ] {
        set(key, Meta::U32(v as u32));
    }
    set("attention.sliding_window_pattern", m.pattern.clone());
    set("rope.freq_base", Meta::F32(500_000.0));
    // Large, so that the norms with another epsilon show.
    set("attention.layer_norm_rms_epsilon", Meta::F32(1e-3));
    set("logit_scale", Meta::F32(m.logit_scale));
    if let Some(base) = m.window_base {
        set("rope.freq_base_swa", Meta::F32(base));
    }
    if let Some(cap) = m.softcap {
        set("final_logit_softcapping", Meta::F32(cap));
    }

    let mut rng = Rng(0x7a11_90cd_42e6_035b);
    let mut add = |name: &str, dims: &[usize], value: &mut dyn FnMut(&mut Rng) -> f32| {
        let data = (0..dims.iter().product()).map(|_| value(&mut rng)).collect();
        g.tensors.push(Tensor { name: format!("{name}.weight"), dims: dims.to_vec(), data });
    };
    let (q, kv) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    // Small, so that the epsilon of the norm after the embeddings shows as well.
    add("token_embd", &[EMBD, vocab], &mut |r| 0.05 * r.bell());
    add("output_norm", &[EMBD], &mut norm);
    add("output", &[EMBD, vocab], &mut mat(4.0, EMBD));
    for i in 0..LAYERS {
        let mut add = |name: &str, dims: &[usize], value: &mut dyn FnMut(&mut Rng) -> f32| add(&format!("blk.{i}.{name}"), dims, value);
        for name in ["attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"] {
            add(name, &[EMBD], &mut norm);
        }
        if m.joined {
            add("attn_qkv", &[EMBD, q + 2 * kv], &mut mat(1.5, EMBD));
        } else {
            add("attn_q", &[EMBD, q], &mut mat(1.5, EMBD));
            add("attn_k", &[EMBD, kv], &mut mat(1.5, EMBD));
            add("attn_v", &[EMBD, kv], &mut mat(1.0, EMBD));
        }
        // The real model has the same number everywhere in the first and ones in the second.
        add("attn_q_norm", &[HEAD_DIM], &mut |_| 2.5);
        add("attn_k_norm", &[HEAD_DIM], &mut |_| 1.0);
        add("attn_gate", &[EMBD, q], &mut mat(2.0, EMBD));
        // The outputs of the blocks are small too.
        add("attn_output", &[q, EMBD], &mut mat(0.05, q));
        add("ffn_gate", &[EMBD, FF], &mut mat(1.0, EMBD));
        add("ffn_up", &[EMBD, FF], &mut mat(1.0, EMBD));
        add("ffn_down", &[FF, EMBD], &mut mat(0.05, FF));
    }
    g
}
