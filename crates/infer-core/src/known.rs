//! Refuses files with settings or weights that the engine doesn't use, as leaving one out would change the answers.

use crate::error::{Code, Error, Result};
use crate::gguf::{Gguf, TensorInfo, Value};
use crate::model::Src;

fn unused(what: &str, name: &str) -> Error {
    Error::new(Code::UnsupportedArch, format!("the model has {what} that this version can't use: {name}"))
}

/// Refuses weights that were turned with a Hadamard matrix, as their inputs need the same turn.
pub(crate) fn plain_weights(g: &Gguf) -> Result<()> {
    match g.meta.keys().filter(|key| key.starts_with("prism.hadamard.")).min() {
        Some(key) => Err(unused("a setting", key)),
        None => Ok(()),
    }
}

/// Looks at the settings of the type `arch`, which `known` lists without the name of the type. Other programs write
/// notes of their own under other names, so those don't count.
pub(crate) fn settings(g: &Gguf, arch: &str, known: &[&str]) -> Result<()> {
    let other = |key: &str| key.strip_prefix(arch).and_then(|s| s.strip_prefix('.')).is_some_and(|setting| !known.contains(&setting));
    match g.meta.keys().filter(|key| other(key)).min() {
        Some(key) => Err(unused("a setting", key)),
        None => Ok(()),
    }
}

/// A weight that other types run without.
pub(crate) fn need<'a>(g: &'a Gguf, name: &str) -> Result<&'a TensorInfo> {
    g.tensor(name).ok_or_else(|| Error::new(Code::MissingTensor, format!("model is missing tensor {name}")))
}

/// Refuses weights with these names, in any layer or outside them. The loader reads some weights of every type that has
/// them, and this is for a type that can't have them.
pub(crate) fn without(g: &Gguf, names: &[&str]) -> Result<()> {
    let plain = |name: &str| name.strip_prefix("blk.").and_then(|s| s.split_once('.')).map_or(name, |(_, rest)| rest).to_string();
    match g.tensors.iter().find(|t| names.contains(&plain(&t.name).as_str())) {
        Some(t) => Err(unused("weights", &t.name)),
        None => Ok(()),
    }
}

/// Weights that llama.cpp accepts too and that have no part in writing text: they turn the output into scores or into an
/// embedding.
pub(crate) const OTHER_TASKS: [&str; 5] = ["cls.output.weight", "cls.output.bias", "dense_2.weight", "dense_2.bias", "dense_3.weight"];

/// Refuses a model with weights that nobody has read. To be called when a model with `n_layer` layers is complete. It
/// needs no list, so it holds for a new type as well.
pub(crate) fn weights(src: &Src, n_layer: usize) -> Result<()> {
    let left = match src {
        Src::Gguf(g) => {
            // The layers behind those that run guess tokens further ahead.
            let arch = g.get_str("general.architecture").unwrap_or_default();
            let blocks = g.get_u64(&format!("{arch}.block_count")).unwrap_or(0) as usize;
            let layer = |name: &str| name.strip_prefix("blk.")?.split_once('.')?.0.parse::<usize>().ok();
            let ahead = |name: &str| layer(name).is_some_and(|i| (n_layer..blocks).contains(&i));
            g.unread().map(|t| &t.name).find(|name| !ahead(name))
        }
        // Old checkpoints store the frequencies of the rotary positions, which follow from the config.
        Src::St(c) => c.unread().find(|name| !name.ends_with(".rotary_emb.inv_freq")),
    };
    match left {
        Some(name) => Err(unused("weights", name)),
        None => Ok(()),
    }
}

/// Reads the settings of a type. A missing one, one of another kind and an impossible value are errors, and never turn
/// into a default.
pub(crate) struct Settings<'a> {
    pub g: &'a Gguf,
    pub arch: &'a str,
}

impl<'a> Settings<'a> {
    pub fn bad(&self, key: &str) -> Error {
        Error::new(Code::GgufCorrupt, format!("{}.{key} is missing or invalid", self.arch))
    }

    pub fn value(&self, key: &str) -> Option<&'a Value> {
        self.g.get(&format!("{}.{key}", self.arch))
    }

    /// A whole number above 0.
    pub fn count(&self, key: &str) -> Result<usize> {
        let v = self.value(key).and_then(|v| v.as_u64()).and_then(|v| usize::try_from(v).ok());
        v.filter(|v| *v > 0).ok_or_else(|| self.bad(key))
    }

    /// A number above 0.
    pub fn number(&self, key: &str) -> Result<f32> {
        let v = self.value(key).and_then(|v| v.as_f64()).map(|v| v as f32);
        v.filter(|v| v.is_finite() && *v > 0.0).ok_or_else(|| self.bad(key))
    }

    /// `without` when the file lacks the setting, and otherwise what `read` makes of it.
    pub fn or<T>(&self, key: &str, without: T, read: impl Fn(&Self, &str) -> Result<T>) -> Result<T> {
        if self.value(key).is_some() {
            read(self, key)
        } else {
            Ok(without)
        }
    }

    /// The entries of a list with one for each of `n` layers.
    pub fn each_layer<T>(&self, key: &str, n: usize, read: impl Fn(&Value) -> Option<T>) -> Result<Vec<T>> {
        let list = self.value(key).and_then(|v| v.as_arr()).filter(|a| a.len() == n);
        list.and_then(|a| a.iter().map(read).collect()).ok_or_else(|| self.bad(key))
    }

    pub fn flags(&self, key: &str, n: usize) -> Result<Vec<bool>> {
        self.each_layer(key, n, Value::as_bool)
    }
}

/// Marks `n` layers except each `period`-th one.
pub(crate) fn all_but_each(period: usize, n: usize) -> Vec<bool> {
    (1..=n).map(|i| i % period != 0).collect()
}
