//! Weights that the engine would leave out. A model with such weights gives other answers than it should, so it is refused.

mod common;

use common::decoder::{cohere2, cohere2_list, gemma2, gemma3, granite, minicpm, minicpm_long};
use common::encoder::{modern, modern_first, nomic, nomic_first};
use common::gemma4::{gemma4, gemma4_plain};
use common::nemochonk::{nemochonk, nemochonk_plain};
use common::*;
use infer_core::embed::Embedder;
use infer_core::model::{Model, Session};
use infer_core::tokenizer::Tokenizer;
use infer_core::{Code, Error};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct File(PathBuf);

impl Drop for File {
    fn drop(&mut self) {
        // Windows can't remove a file that is mapped, so there it stays until the system cleans up.
        let _ = std::fs::remove_file(&self.0);
    }
}

fn load(g: &Gguf) -> Result<Model, Error> {
    on_disk(g, Model::load)
}

fn on_disk<T>(g: &Gguf, load: impl Fn(&Path) -> T) -> T {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let name = format!("draggy-unused-{}-{}.gguf", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed));
    let file = File(std::env::temp_dir().join(name));
    std::fs::write(&file.0, g.bytes()).unwrap();
    load(&file.0)
}

fn with(mut g: Gguf, name: &str) -> Gguf {
    g.tensors.push(Tensor { name: name.into(), dims: vec![64], data: vec![0.5; 64] });
    g
}

fn all() -> Vec<Gguf> {
    vec![
        nemochonk(),
        nemochonk_plain(),
        gemma4(),
        gemma4_plain(),
        gemma3(),
        gemma2(),
        granite(),
        minicpm(),
        minicpm_long(),
        cohere2(),
        cohere2_list(),
        model(&split()),
        model(&joined()),
        model(&experts()),
        model(&sparse()),
    ]
}

#[test]
fn every_weight_is_used_or_refused() {
    for g in all() {
        load(&g).unwrap();
        let layers = g.tensors.iter().filter(|t| t.name.ends_with(".attn_output.weight") || t.name.ends_with(".ssm_out.weight")).count();
        let behind = format!("blk.{layers}.attn_norm.weight");
        for name in [
            "output.bias",
            "rope_factors_long.weight",
            "blk.0.attn_output.bias",
            "blk.0.ffn_down.bias",
            "blk.1.new.weight",
            "new.weight",
            &behind,
        ] {
            // MiniCPM reads this one.
            if g.tensors.iter().any(|t| t.name == name) {
                continue;
            }
            let e = load(&with(g.clone(), name)).err().unwrap();
            assert!(e.code == Code::UnsupportedArch && e.message.ends_with(&format!(": {name}")), "{e}");
        }
    }
}

/// Short texts don't need the index of NemoChonk, but a file without a part of it would fail in a long one.
#[test]
fn the_index_of_nemochonk_is_whole() {
    for g in [nemochonk(), nemochonk_plain()] {
        // Layer 6 guesses ahead and doesn't run.
        let runs = |n: &String| n.contains(".indexer.") && !n.starts_with("blk.6.");
        let index: Vec<String> = g.tensors.iter().map(|t| t.name.clone()).filter(runs).collect();
        assert!(!index.is_empty() && index.len() % 7 == 0, "{index:?}");
        for name in &index {
            let (mut without, mut short) = (g.clone(), g.clone());
            without.remove(name);
            let e = load(&without).err().unwrap();
            assert!(e.code == Code::MissingTensor && e.message.contains(name), "{e}");
            let t = short.tensor(name);
            *t.dims.last_mut().unwrap() /= 2;
            t.data.truncate(t.data.len() / 2);
            let e = load(&short).err().unwrap();
            assert!(e.code == Code::GgufCorrupt && e.message.contains(name), "{e}");
        }
        let layer = index[0].split(".indexer.").next().unwrap();
        // Layer 0 has linear attention and so no use for an index.
        for name in [format!("{layer}.indexer.new.weight"), format!("{layer}.indexer.proj.bias"), "blk.0.indexer.proj.weight".into()] {
            let e = load(&with(g.clone(), &name)).err().unwrap();
            assert!(e.code == Code::UnsupportedArch && e.message.ends_with(&format!(": {name}")), "{e}");
        }
    }
}

#[test]
fn weights_for_other_tasks_are_left_out() {
    for g in all() {
        for name in ["cls.output.weight", "cls.output.bias", "dense_2.weight", "dense_2.bias", "dense_3.weight"] {
            load(&with(g.clone(), name)).unwrap();
        }
    }
}

/// An embedding needs the weights that a chat model leaves out.
#[test]
fn every_weight_of_an_embedding_model_is_used_or_refused() {
    for g in [nomic(), nomic_first(), modern(), modern_first()] {
        let load = |g: &Gguf| on_disk(g, Embedder::load);
        load(&g).unwrap();
        for name in ["dense_2.weight", "blk.0.ffn_down.bias", "blk.9.attn_output.weight", "new.weight"] {
            let e = load(&with(g.clone(), name)).err().unwrap();
            assert!(e.code == Code::UnsupportedArch && e.message.ends_with(&format!(": {name}")), "{e}");
        }
        let mut g = g.clone();
        g.set("prism.hadamard.version", Meta::U32(1));
        assert_eq!(load(&g).err().unwrap().code, Code::UnsupportedArch);
    }
}

/// The scores after a short text.
fn scores(g: &Gguf) -> Vec<f32> {
    Session::new(Arc::new(load(g).unwrap()), 64).forward(&(5..45).collect::<Vec<_>>(), false).unwrap()
}

#[test]
fn the_options_of_yarn_are_read_or_refused() {
    let set = |key: &str, v: f32| {
        let mut g = granite();
        g.set(&format!("granite.rope.scaling.{key}"), Meta::F32(v));
        g
    };
    let usual = scores(&granite());
    for (key, same, other) in [("yarn_beta_fast", 32.0, 8.0), ("yarn_beta_slow", 1.0, 4.0)] {
        assert_eq!(scores(&set(key, same)), usual, "{key}");
        assert_ne!(scores(&set(key, other)), usual, "{key}");
    }
    for same in [1.0, -1.0] {
        assert_eq!(scores(&set("yarn_ext_factor", same)), usual);
    }
    for other in [0.0, 0.5, f32::NAN] {
        let e = load(&set("yarn_ext_factor", other)).err().unwrap();
        assert!(e.code == Code::UnsupportedArch && e.message.contains("yarn_ext_factor"), "{e}");
    }
}

#[test]
fn weights_turned_with_a_hadamard_matrix_are_refused() {
    for mut g in all() {
        g.set("prism.hadamard.version", Meta::U32(1));
        let e = load(&g).err().unwrap();
        assert!(e.code == Code::UnsupportedArch && e.message.contains("prism.hadamard.version"), "{e}");
    }
}

/// A folder with a small checkpoint of one layer that also has a weight called `more`.
fn load_checkpoint(more: &str) -> Result<Model, Error> {
    const N: usize = 8;
    let mut weights: Vec<(String, Vec<usize>)> = vec![
        ("model.embed_tokens.weight".into(), vec![N, N]),
        ("model.norm.weight".into(), vec![N]),
        ("model.layers.0.input_layernorm.weight".into(), vec![N]),
        ("model.layers.0.post_attention_layernorm.weight".into(), vec![N]),
        (more.into(), vec![N]),
    ];
    for part in ["self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "mlp.gate", "mlp.up", "mlp.down"] {
        weights.push((format!("model.layers.0.{part}_proj.weight"), vec![N, N]));
    }
    let (mut header, mut end) = (Vec::new(), 0);
    for (name, shape) in &weights {
        let start = end;
        end += shape.iter().product::<usize>() * 4;
        header.push(format!(r#""{name}": {{"dtype": "F32", "shape": {shape:?}, "data_offsets": [{start}, {end}]}}"#));
    }
    let header = format!("{{{}}}", header.join(", "));
    let model = [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &vec![0; end]].concat();
    let config = format!(
        r#"{{"model_type": "llama", "hidden_size": {N}, "num_hidden_layers": 1, "intermediate_size": {N}, "num_attention_heads": 1}}"#
    );
    let tokenizer = r#"{"model": {"type": "BPE", "vocab": {"a": 3}, "merges": []}}"#;
    let dir = std::env::temp_dir().join(format!("draggy-unused-{}-{more}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, bytes) in [("model.safetensors", &model[..]), ("config.json", config.as_bytes()), ("tokenizer.json", tokenizer.as_bytes())] {
        std::fs::write(dir.join(name), bytes).unwrap();
    }
    let loaded = Model::load(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    loaded
}

#[test]
fn every_weight_of_a_checkpoint_is_used_or_refused() {
    // It follows from the config.
    load_checkpoint("model.layers.0.self_attn.rotary_emb.inv_freq").unwrap();
    for name in ["model.layers.0.mlp.down_proj.bias", "model.layers.1.input_layernorm.weight", "new"] {
        let e = load_checkpoint(name).err().unwrap();
        assert!(e.code == Code::UnsupportedArch && e.message.ends_with(&format!(": {name}")), "{e}");
    }
}

/// Such files exist to test tokenizers. They end right after their settings.
#[test]
fn a_file_without_weights_says_so_and_still_splits_text() {
    for whole in [gemma3(), nomic()] {
        let mut g = whole.clone();
        g.tensors.clear();
        assert_ne!(g.bytes().len() % 32, 0, "a file that ends where weights could begin shows nothing");
        for e in [on_disk(&g, Model::load).err(), on_disk(&g, Embedder::load).err()] {
            let e = e.expect("a model without weights can't run");
            assert!(e.code == Code::MissingTensor && e.message.contains("no model weights"), "{e}");
        }
        let ids = |g: &Gguf| on_disk(g, Tokenizer::open).unwrap().encode("The cat sat.", true, true);
        assert_eq!(ids(&g), ids(&whole));
    }
}
