//! What MiniCPM 1, 2 and 4 have besides the parts of a Llama layer: factors on the embeddings, on the output of each block and
//! on the scores, and in the newer ones other rotary positions for long texts (LongRoPE).
//!
//! Follows llama.cpp at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f (src/models/minicpm.cpp and granite.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::error::{Code, Error, Result};
use crate::gguf::Gguf;
use crate::known::{self, Settings};

/// Every setting that is read here or in `Meta::from_gguf`.
const SETTINGS: [&str; 18] = [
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
    "rope.scaling.type",
    "rope.scaling.original_context_length",
    "rope.scaling.attn_factor",
    "embedding_scale",
    "residual_scale",
    "logit_scale",
];

/// Weights that other types may have. The loader would use them here too, but llama.cpp knows none of them for this type.
const OTHERS: [&str; 5] =
    ["attn_q_norm.weight", "attn_k_norm.weight", "attn_sinks.weight", "post_attention_norm.weight", "post_ffw_norm.weight"];

pub(crate) struct Plan {
    /// Factors on the embeddings, on the output of each block, and on the scores.
    pub embd_scale: f32,
    pub residual_scale: f32,
    pub logit_scale: f32,
}

impl Plan {
    /// Reads the settings of a file with `n_layer` layers, and refuses the file if it has or lacks weights that would
    /// change the answers unnoticed.
    pub fn from_gguf(g: &Gguf, arch: &str, n_layer: usize) -> Result<Plan> {
        known::settings(g, arch, &SETTINGS)?;
        let s = Settings { g, arch };
        // These have a default in other types, which a value of another kind would silently turn into.
        for key in [
            "context_length",
            "attention.head_count_kv",
            "attention.key_length",
            "attention.value_length",
            "rope.dimension_count",
            "rope.scaling.original_context_length",
        ] {
            s.or(key, 1, Settings::count)?;
        }
        for key in ["rope.freq_base", "rope.scaling.attn_factor"] {
            s.or(key, 1.0, Settings::number)?;
        }
        s.number("attention.layer_norm_rms_epsilon")?;
        if let (Some(k), Some(v)) = (s.value("attention.key_length"), s.value("attention.value_length")) {
            if k.as_u64() != v.as_u64() {
                return Err(Error::new(Code::UnsupportedArch, "keys and values of different lengths are not supported"));
            }
        }

        known::without(g, &OTHERS)?;
        // Which weights hold the changes to the rotary positions depends on their type.
        match s.value("rope.scaling.type").map(|v| v.as_str()) {
            None | Some(Some("none")) => known::without(g, &["rope_factors_long.weight", "rope_factors_short.weight"])?,
            Some(Some("longrope")) => known::without(g, &["rope_freqs.weight"])?,
            Some(_) => return Err(Error::new(Code::UnsupportedArch, "MiniCPM with this kind of rope scaling is not supported")),
        }
        for i in 0..n_layer {
            known::need(g, &format!("blk.{i}.ffn_gate.weight"))?;
        }
        Ok(Plan {
            embd_scale: s.or("embedding_scale", 12.0, Settings::number)?,
            residual_scale: s.or("residual_scale", 1.4 / (n_layer as f32).sqrt(), Settings::number)?,
            // The file has a divisor. Without one, llama.cpp divides by 256 / width, though the model needs the opposite, so
            // such a file is refused.
            logit_scale: 1.0 / s.number("logit_scale")?,
        })
    }
}
