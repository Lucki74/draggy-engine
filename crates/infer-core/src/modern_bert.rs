//! What ModernBERT has in place of the parts of `nomic-bert`: norms without offsets in front of each block, layers that
//! only look at the tokens nearby, and one matrix for both inputs of the gated feed-forward block.
//!
//! Follows llama.cpp at commit 4ad6576f7e67ee72ca812e6619a0333302aafc8f (src/models/modern-bert.cpp).
//! MIT License, Copyright (c) 2023-2026 The ggml authors. The license text is in NOTICE.

use crate::cpu::math::Act;
use crate::embed::{unsupported, Layer, Norm};
use crate::error::Result;
use crate::gguf::Value;
use crate::known::Settings;
use crate::model::Src;

pub(crate) const ARCH: &str = "modern-bert";

/// What a file can set besides the settings of every embedding model. The RMS epsilon stands next to the other one in
/// some files and has no use.
pub(crate) const SETTINGS: [&str; 6] = [
    "vocab_size",
    "attention.layer_norm_rms_epsilon",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "rope.freq_base_swa",
    "hidden_activation",
];

pub(crate) struct Plan {
    pub act: Act,
    /// How many tokens each layer sees to both sides. Without a number it sees the whole text.
    reach: Vec<Option<usize>>,
    /// For the angles of the layers that don't see the whole text.
    pub near_base: f32,
}

/// By the name in the file. Without one it is GELU.
fn activation(name: Option<&str>) -> Result<Act> {
    match name {
        None | Some("gelu" | "gelu_python") => Ok(Act::GeluErf),
        Some("silu" | "swish" | "swiglu") => Ok(Act::Silu),
        Some(other) => Err(unsupported(format!("hidden_activation is {other:?}"))),
    }
}

impl Plan {
    pub fn read(s: &Settings, n_layer: usize) -> Result<Plan> {
        const PATTERN: &str = "attention.sliding_window_pattern";
        let whole = |s: &Settings, key: &str| s.value(key).and_then(Value::as_u64).ok_or_else(|| s.bad(key));
        let act = activation(s.value("hidden_activation").map(|v| v.as_str().unwrap_or_default()))?;
        let near: Vec<bool> = match s.value(PATTERN) {
            Some(Value::Arr(_)) => s.flags(PATTERN, n_layer)?,
            _ => {
                // The first of each group of layers sees everything.
                let period = s.or(PATTERN, 3, whole)?;
                (0..n_layer as u64).map(|i| period == 0 || i % period != 0).collect()
            }
        };
        // Half of the window lies on each side.
        let half = Some(s.or("attention.sliding_window", 0, whole)?).filter(|w| *w > 0).map(|w| (w / 2) as usize);
        Ok(Plan {
            act,
            reach: near.into_iter().map(|near| half.filter(|_| near)).collect(),
            near_base: s.or("rope.freq_base_swa", 10000.0, Settings::number)?,
        })
    }

    pub fn layer(&self, src: &Src, i: usize, dim: usize, ff: usize) -> Result<Layer> {
        let name = |s: &str| format!("blk.{i}.{s}.weight");
        let norm = |s: &str| Norm::without_offsets(src, &name(s), dim);
        // The embeddings have just had a norm, so the first layer needs none.
        let attn_norm = if i > 0 || src.has(&name("attn_norm")) { Some(norm("attn_norm")?) } else { None };
        let heads = src.mat(&name("attn_qkv"), dim, 3 * dim)?;
        let inputs = src.mat(&name("ffn_up"), dim, ff.saturating_mul(2))?;
        Ok(Layer {
            qkv: [0, 1, 2].map(|part| heads.sub(part * dim, dim)),
            out: src.mat(&name("attn_output"), dim, dim)?,
            gate: inputs.sub(0, ff),
            up: inputs.sub(ff, ff),
            down: src.mat(&name("ffn_down"), ff, dim)?,
            before: [attn_norm, Some(norm("ffn_norm")?)],
            after: [None, None],
            reach: self.reach[i],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{math::gated_act, Cpu};

    /// The tanh form is up to 0.0004 off, which is too little for the small models in tests/embed.rs to notice.
    #[test]
    fn gelu_is_the_exact_one() {
        // From Python: x * (1 + math.erf(x / math.sqrt(2))) / 2.
        let (x, want) = ([-3.0, -1.0, -0.5, 0.5, 1.0, 3.0], [-0.0040496941, -0.15865525, -0.15426877, 0.34573123, 0.84134475, 2.9959503]);
        for name in [None, Some("gelu"), Some("gelu_python")] {
            let mut got = x;
            gated_act(Cpu::get(), &mut got, &[1.0; 6], activation(name).unwrap());
            assert!(got.iter().zip(want).all(|(a, b): (&f32, f32)| (a - b).abs() < 1e-6), "{name:?}: {got:?}");
        }
    }
}
