//! Refuses files with settings or weights that the engine doesn't use, as leaving one out would change the answers.

use crate::error::{Code, Error, Result};
use crate::gguf::{Gguf, TensorInfo, Value};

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
