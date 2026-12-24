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

fn mini(m: &Mini) -> Gguf {
    const LAYERS: usize = 4;
    // The words are those of the other small models.
    let mut g = Gguf { meta: model(&split()).meta, ..Gguf::default() };
    g.meta.retain(|(k, _)| k.starts_with("tokenizer."));
    g.set("tokenizer.ggml.pre", Meta::Str("minicpm5".into()));
    let vocab = g.meta.iter().find_map(|(_, v)| if let Meta::Strs(t) = v { Some(t.len()) } else { None }).unwrap();
    g.set("general.architecture", Meta::Str("minicpm5_moe".into()));
    g.set("general.name", Meta::Str("tiny".into()));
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
