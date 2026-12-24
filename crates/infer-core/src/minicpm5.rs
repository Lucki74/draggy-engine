//! What MiniCPM5 with experts has besides the parts of a Llama layer: a gate on the attention, a few layers without
//! experts at the start, and in the others an expert that every token uses next to those that are chosen.
//!
//! Follows llama.cpp at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f (src/models/minicpm5-moe.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::delta_net::corrupt;
use crate::error::{Code, Error, Result};
use crate::gguf::Gguf;
use crate::known;

/// Every setting that is read here or in `Meta::from_gguf`.
const SETTINGS: [&str; 20] = [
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
    "rope.freq_base",
    "rope.dimension_count",
    "leading_dense_block_count",
    "expert_count",
    "expert_used_count",
    "expert_shared_count",
    "expert_feed_forward_length",
    "expert_weights_norm",
    "expert_weights_scale",
    "expert_gating_func",
];

const MODEL: [&str; 3] = ["token_embd.weight", "output_norm.weight", "output.weight"];
const LAYER: [&str; 11] = [
    "attn_norm.weight",
    "attn_qkv.weight",
    "attn_q.weight",
    "attn_q.bias",
    "attn_k.weight",
    "attn_k.bias",
    "attn_v.weight",
    "attn_v.bias",
    "attn_gate.weight",
    "attn_output.weight",
    "ffn_norm.weight",
];
const DENSE: [&str; 3] = ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"];
const EXPERTS: [&str; 5] =
    ["ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
const SHARED: [&str; 3] = ["ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"];

pub(crate) struct Plan {
    /// Layers at the start without experts, and the length of their feed-forward networks.
    pub dense_first: usize,
    pub dense_ff: usize,
    /// The router scores each expert by itself. Otherwise the scores of all experts add up to 1.
    pub sigmoid: bool,
}

impl Plan {
    /// Reads the settings of a file with `n_layer` layers, and refuses the file if it has or lacks weights that would
    /// change the answers unnoticed.
    pub fn from_gguf(g: &Gguf, arch: &str, n_layer: usize) -> Result<Plan> {
        known::settings(g, arch, &SETTINGS)?;
        let key = |s: &str| format!("{arch}.{s}");
        let bad = |s: &str| corrupt(format!("{} is missing or invalid", key(s)));
        let count = |s: &str| g.get_u64(&key(s)).and_then(|v| usize::try_from(v).ok()).ok_or_else(|| bad(s));

        // These have a default in other types, which a value of another kind would silently turn into.
        for s in ["attention.head_count_kv", "attention.key_length", "attention.value_length", "expert_count", "expert_used_count"] {
            count(s)?;
        }
        for s in ["context_length", "rope.freq_base", "rope.dimension_count"] {
            if g.get(&key(s)).is_some_and(|v| v.as_f64().is_none()) {
                return Err(bad(s));
            }
        }
        if count("attention.key_length")? != count("attention.value_length")? {
            return Err(Error::new(Code::UnsupportedArch, "keys and values of different lengths are not supported"));
        }
        for s in ["attention.layer_norm_rms_epsilon", "expert_weights_scale"] {
            g.get_f64(&key(s)).filter(|v| v.is_finite() && *v >= 0.0).ok_or_else(|| bad(s))?;
        }
        g.get(&key("expert_weights_norm")).and_then(|v| v.as_bool()).ok_or_else(|| bad("expert_weights_norm"))?;
        let sigmoid = match g.get(&key("expert_gating_func")).map(|v| v.as_u64()) {
            None | Some(Some(0 | 2)) => true,
            Some(Some(1)) => false,
            Some(_) => return Err(Error::new(Code::UnsupportedArch, "the model chooses its experts in a way that is not supported")),
        };

        let (dense_first, shared) = (count("leading_dense_block_count")?, count("expert_shared_count")?);
        if count("expert_count")? == 0 {
            return Err(corrupt("the model has no experts"));
        }
        let shared_ff = count("expert_feed_forward_length")?.checked_mul(shared).ok_or_else(|| bad("expert_shared_count"))?;
        known::weights(g, |layer, name| match layer {
            None => MODEL.contains(&name),
            Some(i) if i >= n_layer => false,
            Some(i) if i < dense_first => LAYER.contains(&name) || DENSE.contains(&name),
            Some(_) => LAYER.contains(&name) || EXPERTS.contains(&name) || shared > 0 && SHARED.contains(&name),
        })?;
        // Other types run without these.
        let need = |i: usize, s: &str| {
            let name = format!("blk.{i}.{s}");
            g.tensor(&name).ok_or_else(|| Error::new(Code::MissingTensor, format!("model is missing tensor {name}")))
        };
        (0..dense_first.min(n_layer)).try_for_each(|i| need(i, DENSE[0]).map(|_| ()))?;
        for i in dense_first..n_layer {
            need(i, "exp_probs_b.bias")?;
            if shared > 0 && need(i, SHARED[0])?.dims.get(1) != Some(&(shared_ff as u64)) {
                return Err(corrupt(format!("the shared expert of layer {i} doesn't have {shared_ff} rows")));
            }
        }
        Ok(Plan { dense_first, dense_ff: count("feed_forward_length")?, sigmoid })
    }
}
