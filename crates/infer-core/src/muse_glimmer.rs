//! What Muse Glimmer has besides the parts of a Llama layer: most layers attend within a sliding window, and only those
//! turn their queries and keys with the position. A norm without weights follows the embeddings, the outputs of the
//! blocks have norms with an epsilon of their own, and the scores are scaled and capped.
//!
//! Follows llama.cpp at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f (src/models/muse-glimmer.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::error::{Code, Error, Result};
use crate::gguf::Gguf;
use crate::known::{self, Settings};

/// Every setting that is read here or in `Meta::from_gguf`.
const SETTINGS: [&str; 17] = [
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
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "rope.freq_base",
    "rope.freq_base_swa",
    "rope.dimension_count",
    "logit_scale",
    "final_logit_softcapping",
];

const MODEL: [&str; 3] = ["token_embd.weight", "output_norm.weight", "output.weight"];
/// Other types run without these.
const NEEDED: [&str; 6] = [
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "attn_gate.weight",
    "post_attention_norm.weight",
    "post_ffw_norm.weight",
    "ffn_gate.weight",
];
const LAYER: [&str; 12] = [
    "attn_norm.weight",
    "attn_qkv.weight",
    "attn_q.weight",
    "attn_q.bias",
    "attn_k.weight",
    "attn_k.bias",
    "attn_v.weight",
    "attn_v.bias",
    "attn_output.weight",
    "ffn_norm.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];

/// Epsilon of the norms on the outputs of the blocks.
pub(crate) const OUTPUT_EPS: f32 = 1e-8;

pub(crate) struct Plan {
    /// Whether each layer only attends within a window of `window` tokens, and the base of its rotary positions then.
    pub windowed: Vec<bool>,
    pub window: usize,
    pub window_base: f32,
    /// Factor on the scores, and where they are capped after it.
    pub logit_scale: f32,
    pub softcap: f32,
}

impl Plan {
    /// Reads the settings of a file with `n_layer` layers, and refuses the file if it has or lacks weights that would
    /// change the answers unnoticed.
    pub fn from_gguf(g: &Gguf, arch: &str, n_layer: usize) -> Result<Plan> {
        known::settings(g, arch, &SETTINGS)?;
        let s = Settings { g, arch };
        for key in ["context_length", "rope.dimension_count"] {
            s.or(key, 1, Settings::count)?;
        }
        s.number("attention.layer_norm_rms_epsilon")?;
        s.count("attention.head_count_kv")?;
        if s.count("attention.key_length")? != s.count("attention.value_length")? {
            return Err(Error::new(Code::UnsupportedArch, "keys and values of different lengths are not supported"));
        }
        // Either a flag for each layer, or a period of which the last layer sees the whole text.
        let pattern = "attention.sliding_window_pattern";
        let windowed = match s.value(pattern).and_then(|v| v.as_arr()) {
            Some(_) => s.flags(pattern, n_layer)?,
            None => known::all_but_each(s.or(pattern, 4, Settings::count)?, n_layer),
        };

        known::weights(g, |layer, name| match layer {
            None => MODEL.contains(&name),
            Some(i) => i < n_layer && (LAYER.contains(&name) || NEEDED.contains(&name)),
        })?;
        known::need(g, "output.weight")?;
        for i in 0..n_layer {
            NEEDED.iter().try_for_each(|w| known::need(g, &format!("blk.{i}.{w}")).map(|_| ()))?;
        }
        let base = s.number("rope.freq_base")?;
        Ok(Plan {
            windowed,
            window: s.count("attention.sliding_window")?,
            window_base: s.or("rope.freq_base_swa", base, Settings::number)?,
            logit_scale: s.number("logit_scale")?,
            // llama.cpp caps the scores of files that say nothing about it at 30.
            softcap: s.or("final_logit_softcapping", 30.0, Settings::number)?,
        })
    }
}
