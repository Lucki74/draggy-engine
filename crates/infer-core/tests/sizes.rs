//! Sizes in a model file that no model has. Each is refused before memory is reserved for it or anything is computed from it.

mod common;

use common::decoder::{cohere2, gemma2, gemma3, granite, minicpm};
use common::gemma4::gemma4;
use common::*;
use infer_core::gguf::Gguf as Reader;
use infer_core::mmap::Bytes;
use infer_core::model::Model;
use infer_core::{Code, Error};
use std::path::PathBuf;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let dir = std::env::temp_dir().join(format!("draggy-sizes-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Folder(dir)
    }

    fn load(&self, g: &Gguf) -> Result<Model, Error> {
        let path = self.0.join("m.gguf");
        std::fs::write(&path, g.bytes()).unwrap();
        Model::load(&path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        // Windows can't remove a file that is mapped, so there it stays until the system cleans up.
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Whether the file is refused with these words in the details.
fn refused(e: &Error, words: &[&str]) -> bool {
    e.code == Code::GgufCorrupt && words.iter().all(|w| e.detail.contains(w))
}

fn read(bytes: Vec<u8>) -> Result<Reader, Error> {
    Reader::parse(Bytes::from_vec(bytes))
}

#[test]
fn a_size_has_to_be_possible() {
    let dir = Folder::new("possible");
    let keys = [
        "embedding_length",
        "feed_forward_length",
        "block_count",
        "context_length",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "rope.dimension_count",
    ];
    for g in [gemma2(), gemma3(), gemma4(), granite(), minicpm(), cohere2(), model(&split())] {
        let arch = g.meta.iter().find_map(|(k, v)| if let ("general.architecture", Meta::Str(v)) = (&k[..], v) { Some(v) } else { None });
        let arch = arch.unwrap();
        dir.load(&g).unwrap();
        for key in keys.map(|k| format!("{arch}.{k}")) {
            for v in [0, u32::MAX] {
                let mut g = g.clone();
                g.set(&key, Meta::U32(v));
                let e = dir.load(&g).err().unwrap();
                assert!(e.code == Code::GgufCorrupt && e.message.starts_with(&format!("{key} is {v}")), "{e}");
            }
        }
    }
}

#[test]
fn the_sizes_of_experts_have_to_be_possible() {
    let dir = Folder::new("experts");
    for key in ["expert_count", "expert_used_count", "expert_feed_forward_length"] {
        let mut g = model(&experts());
        g.set(&format!("qwen35moe.{key}"), Meta::U32(u32::MAX));
        let e = dir.load(&g).err().unwrap();
        assert!(e.code == Code::GgufCorrupt && e.message.starts_with(&format!("qwen35moe.{key} is")), "{e}");
    }
}

/// The sizes in a config.
const CONFIG: [&str; 7] = [
    "hidden_size",
    "num_hidden_layers",
    "intermediate_size",
    "max_position_embeddings",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
];

impl Folder {
    /// Loads a checkpoint of embeddings alone, with `size` for each of the sizes in its config.
    fn checkpoint(&self, embeddings: [usize; 2], size: impl Fn(&str) -> u64, vocab: &str) -> Error {
        let bytes = embeddings[0] * embeddings[1] * 4;
        let header = format!(r#"{{"model.embed_tokens.weight":{{"dtype":"F32","shape":{embeddings:?},"data_offsets":[0,{bytes}]}}}}"#);
        let weights = [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &vec![0; bytes]].concat();
        let sizes = CONFIG.map(|k| format!("\"{k}\": {}", size(k))).join(", ");
        let config = format!(r#"{{"model_type": "llama", "rope_scaling": {{"rope_type": "llama3", "factor": 8.0}}, {sizes}}}"#);
        let tokenizer = format!(r#"{{"model": {{"type": "BPE", "vocab": {vocab}, "merges": []}}}}"#);
        for (name, text) in
            [("model.safetensors", &weights[..]), ("config.json", config.as_bytes()), ("tokenizer.json", tokenizer.as_bytes())]
        {
            std::fs::write(self.0.join(name), text).unwrap();
        }
        Model::load(&self.0).err().unwrap()
    }
}

#[test]
fn tokens_have_a_row_in_the_embeddings() {
    let dir = Folder::new("rows");
    // Nothing is wrong with the first, so it gets as far as the missing weights.
    assert_eq!(dir.checkpoint([4, 64], |_| 64, r#"{"a": 3}"#).code, Code::MissingTensor);
    for id in [4, 3_000_000, u64::MAX] {
        assert_eq!(dir.checkpoint([4, 64], |_| 64, &format!(r#"{{"a": {id}}}"#)).code, Code::MissingTokenizer);
    }
    assert_eq!(dir.checkpoint([3_000_000, 0], |_| 64, r#"{"a": 3}"#).code, Code::SafetensorsCorrupt);
}

#[test]
fn a_config_has_to_give_possible_sizes() {
    let dir = Folder::new("config");
    for key in CONFIG {
        for v in [0, 10_000_000_000] {
            let e = dir.checkpoint([4, 64], |k| if k == key { v } else { 64 }, r#"{"a": 3}"#);
            assert!(e.code == Code::SafetensorsCorrupt && e.message.starts_with(&format!("config.json: {key} is {v}")), "{e}");
        }
    }
}

#[test]
fn a_config_has_a_largest_size() {
    let dir = Folder::new("long-config");
    dir.checkpoint([4, 64], |_| 64, r#"{"a": 3}"#);
    let path = dir.0.join("config.json");
    let mut config = std::fs::read(&path).unwrap();
    // The spaces change nothing in what it says.
    config.resize(10 * 1024 * 1024, b' ');
    std::fs::write(&path, &config).unwrap();
    assert_eq!(Model::load(&dir.0).err().unwrap().code, Code::MissingTensor);
    config.push(b' ');
    std::fs::write(&path, &config).unwrap();
    let e = Model::load(&dir.0).err().unwrap();
    assert!(e.code == Code::SafetensorsCorrupt && e.message.starts_with("config.json: file exceeds"), "{e}");
}

#[test]
fn tensors_do_not_share_bytes() {
    let mut bytes = model(&split()).bytes();
    let name = b"blk.1.attn_norm.weight";
    let at = bytes.windows(name.len()).position(|w| w == name).unwrap() + name.len();
    // One dimension, then the type and the offset.
    let offset = at + 4 + 8 + 4;
    let old = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
    read(bytes.clone()).unwrap();
    // It has 64 numbers of 4 bytes, so with 32 bytes less it reaches into its neighbour.
    for new in [0, old - 32, old + 32] {
        bytes[offset..offset + 8].copy_from_slice(&new.to_le_bytes());
        let e = read(bytes.clone()).err().unwrap();
        assert!(refused(&e, &["overlap", "blk.1.attn_norm.weight"]), "{e:?}");
    }
}

#[test]
fn a_tensor_holds_something() {
    let mut g = Gguf::default();
    g.tensors.push(Tensor { name: "w".into(), dims: vec![0, 1 << 40], data: Vec::new() });
    let e = read(g.bytes()).err().unwrap();
    assert!(refused(&e, &["empty"]), "{e:?}");
}

#[test]
fn long_lists_are_refused() {
    let half = || Meta::Bools(vec![false; 9_000_000]);
    let mut g = Gguf::default();
    g.set("a", half());
    read(g.bytes()).unwrap();
    // The limit is for all of them together.
    g.set("b", half());
    let e = read(g.bytes()).err().unwrap();
    assert!(refused(&e, &["arrays"]), "{e:?}");

    let keys = Gguf { meta: (0..70_000).map(|i| (i.to_string(), Meta::Bool(true))).collect(), ..Gguf::default() };
    let tensors = (0..70_000).map(|i| Tensor { name: i.to_string(), dims: vec![1], data: vec![0.0] }).collect();
    for g in [keys, Gguf { tensors, ..Gguf::default() }] {
        let e = read(g.bytes()).err().unwrap();
        assert!(refused(&e, &["too many"]), "{e:?}");
    }
}
