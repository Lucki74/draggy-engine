//! Refuses files with settings or weights that the engine doesn't use, as leaving one out would change the answers.

use crate::error::{Code, Error, Result};
use crate::gguf::{Gguf, TensorInfo};

fn unused(what: &str, name: &str) -> Error {
    Error::new(Code::UnsupportedArch, format!("the model has {what} that this version can't use: {name}"))
}

/// Looks at the settings of the type `arch`, which `known` lists without the name of the type. Other programs write
/// notes of their own under other names, so those don't count.
pub(crate) fn settings(g: &Gguf, arch: &str, known: &[&str]) -> Result<()> {
    // Weights that were turned with a Hadamard matrix need their inputs turned as well.
    let other = |key: &str| match key.strip_prefix(arch).and_then(|s| s.strip_prefix('.')) {
        Some(setting) => !known.contains(&setting),
        None => key.starts_with("prism.hadamard."),
    };
    match g.meta.keys().filter(|key| other(key)).min() {
        Some(key) => Err(unused("a setting", key)),
        None => Ok(()),
    }
}

/// A weight that other types run without.
pub(crate) fn need<'a>(g: &'a Gguf, name: &str) -> Result<&'a TensorInfo> {
    g.tensor(name).ok_or_else(|| Error::new(Code::MissingTensor, format!("model is missing tensor {name}")))
}

/// `known` gets the number of the layer, or `None` for a weight outside the layers, and the rest of the name.
pub(crate) fn weights(g: &Gguf, known: impl Fn(Option<usize>, &str) -> bool) -> Result<()> {
    let split = |name: &str| {
        let (i, rest) = name.strip_prefix("blk.")?.split_once('.')?;
        Some((i.parse().ok()?, rest.to_string()))
    };
    let used = |name: &str| match split(name) {
        Some((i, rest)) => known(Some(i), &rest),
        None => known(None, name),
    };
    match g.tensors.iter().find(|t| !used(&t.name)) {
        Some(t) => Err(unused("weights", &t.name)),
        None => Ok(()),
    }
}
