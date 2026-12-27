//! What Cohere's Command R7B and Command A have besides the parts of a Llama layer: norms that also take the mean away, a
//! feed-forward block that works on the same input as the attention, and rotary positions only in the layers that look at
//! the last tokens.
//!
//! Follows llama.cpp at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f (src/models/cohere2.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::error::{Code, Error, Result};
use crate::gguf::{Gguf, Value};
use crate::known::{self, all_but_each, Settings};

/// Every setting that is read here or in `Meta::from_gguf`.
const SETTINGS: [&str; 16] = [
    "vocab_size",
    "context_length",
    "block_count",
    "embedding_length",
    "feed_forward_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_epsilon",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "rope.freq_base",
    "rope.dimension_count",
    "rope.scaling.type",
    "logit_scale",
];

/// Weights that other types may have. The loader would use them here too, but llama.cpp knows none of them for this type.
const OTHERS: [&str; 8] = [
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "attn_sinks.weight",
    "post_attention_norm.weight",
    "post_ffw_norm.weight",
    "rope_freqs.weight",
    "rope_factors_long.weight",
    "rope_factors_short.weight",
];

pub(crate) struct Plan {
    pub eps: f32,
    pub logit_scale: f32,
    /// Which layers only look at the last `window` tokens. Only those have rotary positions.
    pub windowed: Vec<bool>,
    pub window: usize,
}

impl Plan {
    /// Reads the settings of a file with `n_layer` layers, and refuses the file if it has or lacks weights that would
    /// change the answers unnoticed.
    pub fn from_gguf(g: &Gguf, arch: &str, n_layer: usize) -> Result<Plan> {
        const PATTERN: &str = "attention.sliding_window_pattern";
        known::settings(g, arch, &SETTINGS)?;
        let s = Settings { g, arch };
        // These have a default in other types, which a value of another kind would silently turn into.
        for key in ["context_length", "attention.head_count_kv", "attention.key_length", "attention.value_length", "rope.dimension_count"] {
            s.or(key, 1, Settings::count)?;
        }
        s.or("rope.freq_base", 1.0, Settings::number)?;
        if let (Some(k), Some(v)) = (s.value("attention.key_length"), s.value("attention.value_length")) {
            if k.as_u64() != v.as_u64() {
                return Err(Error::new(Code::UnsupportedArch, "keys and values of different lengths are not supported"));
            }
        }
        if s.value("rope.scaling.type").is_some_and(|v| v.as_str() != Some("none")) {
            return Err(Error::new(Code::UnsupportedArch, "rope scaling is not supported for this type"));
        }
        known::without(g, &OTHERS)?;
        for i in 0..n_layer {
            known::need(g, &format!("blk.{i}.ffn_gate.weight"))?;
        }
        let windowed = match s.value(PATTERN) {
            Some(Value::Arr(_)) => s.flags(PATTERN, n_layer)?,
            _ => all_but_each(s.or(PATTERN, 4, Settings::count)?, n_layer),
        };
        Ok(Plan {
            eps: s.number("attention.layer_norm_epsilon")?,
            logit_scale: s.number("logit_scale")?,
            windowed,
            window: s.count("attention.sliding_window")?,
        })
    }
}
