//! CUDA whole-token `GraphDevice` MVP (PR-1: allocator, stream, elementwise ops, validator).

pub mod attention;
pub mod buf;
pub mod ops;

use infer_core::graph::{Decoder, DecoderEntry, DecoderFfn, DecoderMixer, GraphDevice, GraphModel, LoadError};
use infer_core::quant::GgmlType;
use std::sync::Arc;

/// Returns whether a weight quantization type is supported by the CUDA graph MVP.
pub fn is_supported_weight(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Q4_0 | GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
}

/// Validates that `dec` fits the dense single-stream Llama/Qwen MVP subset.
pub fn validate_decoder(dec: &Decoder) -> Result<(), LoadError> {
    if dec.streams != 1 {
        return Err(LoadError::Unsupported(format!("CUDA graph MVP supports 1 stream, got {}", dec.streams)));
    }
    if dec.n_embd == 0 || dec.n_ff == 0 || dec.n_head == 0 || dec.n_head_kv == 0 || dec.head_dim == 0 || dec.views.is_empty() {
        return Err(LoadError::Unsupported("CUDA graph MVP received degenerate model dimensions".into()));
    }
    if !matches!(dec.out_entry, DecoderEntry::Norm(_)) {
        return Err(LoadError::Unsupported("CUDA graph MVP requires Norm output entry".into()));
    }
    if !is_supported_weight(dec.out.ty) {
        return Err(LoadError::Unsupported(format!("CUDA graph MVP does not support output type {:?}", dec.out.ty)));
    }
    for (i, layer) in dec.layers.iter().enumerate() {
        if !matches!(layer.mixer_entry, DecoderEntry::Norm(_)) || !matches!(layer.ffn_entry, DecoderEntry::Norm(_)) {
            return Err(LoadError::Unsupported(format!("layer {i}: CUDA graph MVP requires Norm entries")));
        }
        match &layer.mixer {
            DecoderMixer::Attention(a) => {
                for (name, ty) in [("wq", a.wq.ty), ("wk", a.wk.ty), ("wv", a.wv.ty), ("wo", a.wo.ty)] {
                    if !is_supported_weight(ty) {
                        return Err(LoadError::Unsupported(format!("layer {i} {name}: unsupported type {ty:?}")));
                    }
                }
            }
            DecoderMixer::Linear(_) => {
                return Err(LoadError::Unsupported(format!("layer {i}: linear attention not yet in CUDA graph MVP")));
            }
        }
        match &layer.ffn {
            DecoderFfn::Dense { gate, up, down } => {
                for (name, ty) in [("gate", gate.ty), ("up", up.ty), ("down", down.ty)] {
                    if !is_supported_weight(ty) {
                        return Err(LoadError::Unsupported(format!("layer {i} {name}: unsupported type {ty:?}")));
                    }
                }
            }
            DecoderFfn::Experts => {
                return Err(LoadError::Unsupported(format!("layer {i}: MoE experts not yet in CUDA graph MVP")));
            }
        }
    }
    Ok(())
}

/// CUDA `GraphDevice` skeleton (full forward loop lands in PR-2/PR-3).
#[derive(Default)]
pub struct CudaGraphDevice;

impl GraphDevice for CudaGraphDevice {
    fn load(&self, dec: &Decoder) -> Result<Arc<dyn GraphModel>, LoadError> {
        validate_decoder(dec)?;
        Err(LoadError::Unsupported("CUDA GraphDevice forward graph lands in PR-3".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_weights_match_mvp_list() {
        for ty in [GgmlType::F32, GgmlType::F16, GgmlType::Q4_0, GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K] {
            assert!(is_supported_weight(ty), "{ty:?}");
        }
        assert!(!is_supported_weight(GgmlType::Iq4Nl));
        assert!(!is_supported_weight(GgmlType::Mxfp4));
    }
}
