//! Compares the answers of small models with those recorded from llama.cpp, and with each other.

use super::Gguf;
use infer_core::graph::{Decoder, GraphDevice, GraphModel, LoadError};
use infer_core::model::{Model, Session};
use infer_core::Result;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

pub fn load(g: &Gguf) -> Arc<Model> {
    Arc::new(try_load(g).expect("the model loads"))
}

pub fn try_load(g: &Gguf) -> Result<Model> {
    through_file(g, Model::load)
}

/// Loads a model through a file, as the models take nothing else.
pub fn through_file<T>(g: &Gguf, load: impl Fn(&Path) -> Result<T>) -> Result<T> {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let name = format!("draggy-options-{}-{}.gguf", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed));
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, g.bytes()).unwrap();
    let m = load(&path);
    // Windows can't remove a file that is mapped, so there it stays until the system cleans up.
    let _ = std::fs::remove_file(&path);
    m
}

/// A device for whole tokens that must never get a model.
pub struct WholeTokens;

impl GraphDevice for WholeTokens {
    fn load(&self, _: &Decoder) -> std::result::Result<Arc<dyn GraphModel>, LoadError> {
        panic!("the device got a model that it can't run")
    }
}

pub fn prompt(want: &serde_json::Value) -> Vec<u32> {
    want["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
}

/// Mean KL divergence from llama.cpp over the recorded lengths of the prompt.
pub fn divergence(m: &Arc<Model>, want: &serde_json::Value) -> f64 {
    let prompt = prompt(want);
    let rows = want["scores"].as_array().unwrap();
    let one = |row: &serde_json::Value| {
        let theirs: Vec<f64> = row[1].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let ours = Session::new(m.clone(), 128).forward(&prompt[..row[0].as_u64().unwrap() as usize], false).unwrap();
        let sum: f64 = ours.iter().map(|v| (*v as f64).exp()).sum();
        theirs.iter().zip(&ours).map(|(p, q)| p.exp() * (p - (*q as f64 - sum.ln()))).sum::<f64>()
    };
    rows.iter().map(one).sum::<f64>() / rows.len() as f64
}

/// Most divergence from llama.cpp.
pub const LIMIT: f64 = 1e-5;

pub fn largest_gap(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    // `f32::max` skips NaN, so a NaN has to become a gap of its own. Equal infinities are no gap.
    let gap = |(a, b): (&f32, &f32)| if a == b { 0.0 } else { Some((a - b).abs()).filter(|d| !d.is_nan()).unwrap_or(f32::INFINITY) };
    a.iter().zip(b).map(gap).fold(0.0, f32::max)
}

/// The kernels may add in another order for one token than for many.
pub const SAME: f32 = 1e-3;

/// Reads `toks` in pieces of `size` and returns the scores after each token.
pub fn read(s: &mut Session, toks: &[u32], size: usize) -> Vec<f32> {
    toks.chunks(size).flat_map(|t| s.forward(t, true).unwrap()).collect()
}
