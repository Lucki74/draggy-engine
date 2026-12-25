//! What LFM3 has besides the parts of a Llama layer: most layers have a short convolution in place of attention, some of
//! the others attend within a sliding window only, and the attention has a gate for each head.
//!
//! Follows llama.cpp at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f (src/models/lfm3.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::delta_net::{corrupt, MAX_STATE};
use crate::error::{Code, Error, Result};
use crate::gguf::{Gguf, Value};
use crate::known;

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
    "attention.layer_norm_rms_epsilon",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "rope.freq_base",
    "rope.freq_base_swa",
    "rope.dimension_count",
    "shortconv.l_cache",
];

/// Frequency divisors for the layers that see the whole text.
const TURNS: &str = "rope_freqs.weight";
const OUTPUT_NORMS: [&str; 2] = ["post_attention_norm.weight", "post_ffw_norm.weight"];
/// Weights that other types may have. The loader would use them here too, but llama.cpp knows none of them for this type.
const OTHERS: [&str; 3] = ["attn_sinks.weight", "rope_factors_long.weight", "rope_factors_short.weight"];

pub(crate) struct Plan {
    /// Whether each layer has a short convolution, and how many tokens that looks at, the current one included.
    pub convolves: Vec<bool>,
    pub reach: usize,
    /// Whether each layer only attends within a window of `window` tokens, and the base of its rotary positions then.
    pub windowed: Vec<bool>,
    pub window: usize,
    pub window_base: f32,
    /// Heads of the keys and values in the layers with attention.
    pub n_head_kv: usize,
}

impl Plan {
    /// Reads the settings of a file with `n_layer` layers, and refuses the file if it has or lacks weights that would
    /// change the answers unnoticed.
    pub fn from_gguf(g: &Gguf, arch: &str, n_layer: usize) -> Result<Plan> {
        known::settings(g, arch, &SETTINGS)?;
        let key = |s: &str| format!("{arch}.{s}");
        let bad = |s: &str| corrupt(format!("{} is missing or invalid", key(s)));
        let whole = |v: &Value| v.as_u64().and_then(|v| usize::try_from(v).ok());
        let count = |s: &str| g.get(&key(s)).and_then(whole).filter(|v| *v > 0).ok_or_else(|| bad(s));
        let number = |s: &str| {
            let v = g.get_f64(&key(s)).map(|v| v as f32);
            v.filter(|v| v.is_finite() && *v > 0.0).ok_or_else(|| bad(s))
        };
        let each_layer = |s: &str| g.get(&key(s)).and_then(|v| v.as_arr()).filter(|a| a.len() == n_layer).ok_or_else(|| bad(s));

        // These have a default in other types, which a value of another kind would silently turn into.
        for s in ["context_length", "rope.dimension_count"] {
            if g.get(&key(s)).is_some() {
                count(s)?;
            }
        }
        for s in ["rope.freq_base", "attention.layer_norm_rms_epsilon"] {
            number(s)?;
        }
        if count("attention.key_length")? != count("attention.value_length")? {
            return Err(Error::new(Code::UnsupportedArch, "keys and values of different lengths are not supported"));
        }

        let heads = "attention.head_count_kv";
        let heads = each_layer(heads)?.iter().map(|v| whole(v).ok_or_else(|| bad(heads))).collect::<Result<Vec<_>>>()?;
        let convolves: Vec<bool> = heads.iter().map(|n| *n == 0).collect();
        let mut others = heads.into_iter().filter(|n| *n > 0);
        let n_head_kv = others.next().ok_or_else(|| Error::new(Code::UnsupportedArch, "a model without any attention is not supported"))?;
        if others.any(|n| n != n_head_kv) {
            return Err(Error::new(Code::UnsupportedArch, "layers with different numbers of key and value heads are not supported"));
        }
        let pattern = "attention.sliding_window_pattern";
        let windowed = each_layer(pattern)?.iter().map(|v| v.as_bool().ok_or_else(|| bad(pattern))).collect::<Result<Vec<_>>>()?;
        let reach = count("shortconv.l_cache")?;
        if reach < 2 || reach.checked_mul(count("embedding_length")?).is_none_or(|v| v > MAX_STATE) {
            return Err(bad("shortconv.l_cache"));
        }

        known::without(g, &OTHERS)?;
        // Other types run without the weights below.
        if (0..n_layer).any(|i| !convolves[i] && !windowed[i]) {
            known::need(g, TURNS)?;
        } else {
            known::without(g, &[TURNS])?;
        }
        for (i, convolves) in convolves.iter().enumerate() {
            let need = |s: &str| known::need(g, &format!("blk.{i}.{s}"));
            need("ffn_gate.weight")?;
            if OUTPUT_NORMS.iter().any(|s| need(s).is_ok()) {
                OUTPUT_NORMS.iter().try_for_each(|s| need(s).map(|_| ()))?;
            }
            if !convolves {
                need("attn_q_norm.weight")?;
                need("attn_k_norm.weight")?;
            }
        }
        let window = count("attention.sliding_window")?;
        Ok(Plan { convolves, reach, windowed, window, window_base: number("rope.freq_base_swa")?, n_head_kv })
    }
}
