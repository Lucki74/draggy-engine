//! Models that turn a text into a vector: small ones with made-up weights, compared with vectors recorded from llama.cpp.

mod common;

use common::compare::{largest_gap, through_file};
use common::encoder::{modern, modern_first, nomic, nomic_first};
use common::{Gguf, Meta, Tensor};
use infer_core::embed::Embedder;
use infer_core::{Code, Result};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

type Named = (&'static str, fn() -> Gguf, f32);
/// Each with the most that a value may differ from llama.cpp. The values are about 0.06 in the first and 0.12 in the second.
/// Q4_K matrices round their inputs, where the last bit of a number can decide between two steps. llama.cpp's own answers
/// for the first model differ by 0.0047 with `--no-repack` and by 0.0062 with `-fa off`.
const ALL: [Named; 4] =
    [("nomic", nomic, 5e-3), ("nomic_first", nomic_first, 1e-3), ("modern", modern, 5e-3), ("modern_first", modern_first, 1e-3)];

/// Writes the models for `scripts/record-llama.py`.
#[test]
#[ignore = "writes files to the folder in DRAGGY_WRITE_MODELS"]
fn write_models() {
    let dir = PathBuf::from(std::env::var("DRAGGY_WRITE_MODELS").expect("DRAGGY_WRITE_MODELS names a folder"));
    for (name, g, _) in ALL {
        std::fs::write(dir.join(format!("{name}.gguf")), g().bytes()).unwrap();
    }
}

fn load(g: &Gguf) -> Result<Embedder> {
    through_file(g, Embedder::load)
}

struct Recorded {
    text: String,
    tokens: Vec<u32>,
    vector: Vec<f32>,
}

fn recorded(name: &str) -> Vec<Recorded> {
    let all: serde_json::Value = serde_json::from_str(include_str!("data/embed.json")).unwrap();
    let rows: Vec<(String, Vec<u32>, Vec<f32>)> = serde_json::from_value(all[name].clone()).unwrap();
    rows.into_iter().map(|(text, tokens, vector)| Recorded { text, tokens, vector }).collect()
}

/// The largest difference from llama.cpp in any value of any vector.
fn gap(m: &Embedder, want: &[Recorded]) -> f32 {
    let tokens: Vec<Vec<u32>> = want.iter().map(|r| r.tokens.clone()).collect();
    let got = m.embed(&tokens).unwrap();
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).map(|(got, want)| largest_gap(got, &want.vector)).fold(0.0, f32::max)
}

#[test]
fn a_nan_is_not_close_to_anything() {
    assert_eq!(largest_gap(&[f32::NAN], &[1.0]), f32::INFINITY);
    assert_eq!(largest_gap(&[f32::NAN], &[f32::NAN]), f32::INFINITY);
    assert_eq!(largest_gap(&[f32::NEG_INFINITY, 1.0], &[f32::NEG_INFINITY, 1.5]), 0.5);
}

#[test]
fn vectors_match_llama_cpp() {
    for (name, g, limit) in ALL {
        let (m, want) = (load(&g()).unwrap(), recorded(name));
        for r in &want {
            assert_eq!(m.encode(&r.text), r.tokens, "{name}: {:?}", r.text);
        }
        let gap = gap(&m, &want);
        println!("{name}: {gap}");
        assert!(gap < limit, "{name}: {gap}");
    }
}

/// Shows that the comparison notices each part: with another value, the vectors are far off.
#[test]
fn every_part_counts() {
    let far = |name: &str, what: &str, change: &dyn Fn(&mut Gguf)| {
        let (_, g, limit) = ALL.iter().find(|m| m.0 == name).unwrap();
        let mut g = g();
        change(&mut g);
        // Four texts are enough to notice a change.
        let gap = gap(&load(&g).unwrap(), &recorded(name)[4..8]);
        println!("{gap:.5}  {name}, {what}");
        assert!(gap > 2.0 * limit, "{name}, {what}: {gap}");
    };
    for (name, g, _) in ALL {
        let arch = if name.starts_with("nomic") { "nomic-bert" } else { "modern-bert" };
        let set = |key: &str, v: Meta| far(name, key, &|g| g.set(&format!("{arch}.{key}"), v.clone()));
        set("rope.freq_base", Meta::F32(10000.0));
        set("attention.layer_norm_epsilon", Meta::F32(0.1));
        set("pooling_type", Meta::U32(if name.ends_with("first") { 1 } else { 2 }));
        if arch == "modern-bert" {
            set("rope.freq_base_swa", Meta::F32(1000.0));
            set("hidden_activation", Meta::Str(if name == "modern" { "silu" } else { "gelu" }.into()));
            for window in [0, 4, 12] {
                set("attention.sliding_window", Meta::U32(window));
            }
            for period in [0, 2] {
                set("attention.sliding_window_pattern", Meta::U32(period));
            }
        }
        for t in g().tensors {
            // Not all of them, as the last norm times one number gives the same vector.
            far(name, &t.name, &|g| g.tensor(&t.name).data.iter_mut().step_by(2).for_each(|v| *v *= 0.5));
        }
    }
}

/// Alone, among others in any order, and with more tokens than are computed at once.
#[test]
fn a_vector_does_not_depend_on_its_company() {
    for (name, g, _) in ALL {
        let m = load(&g()).unwrap();
        let mut texts: Vec<Vec<u32>> = recorded(name).into_iter().map(|r| r.tokens).collect();
        // Lengths around the blocks of the attention and the groups of rows of the matrix kernels, the longest text, and a
        // long one behind a short one.
        texts.extend(
            [1, 2, 3, 4, 5, 7, 8, 9, 63, 64, 65, 127, 128, 129, 700, 2048, 100, 1700].map(|n| (0..n).map(|i| 5 + i * 7 % 60).collect()),
        );
        let alone: Vec<Vec<f32>> = texts.iter().map(|t| m.embed(std::slice::from_ref(t)).unwrap().remove(0)).collect();
        for turn in [0, 1, 5, 13, 20] {
            texts.rotate_left(turn);
            let together = m.embed(&texts).unwrap();
            texts.rotate_right(turn);
            for (i, v) in together.iter().enumerate() {
                let i = (i + turn) % texts.len();
                assert!(*v == alone[i], "{name}: a text of {} tokens, turned by {turn}", texts[i].len());
            }
        }
        for v in alone {
            let length: f32 = v.iter().map(|v| v * v).sum();
            assert!(v.len() == m.dim() && (length - 1.0).abs() < 1e-5, "{length}");
        }
        assert!(m.embed(&[]).unwrap().is_empty());
    }
}

#[test]
fn texts_that_do_not_fit_are_an_error() {
    let m = load(&nomic()).unwrap();
    let code = |tokens: Vec<u32>| m.embed(&[vec![5], tokens]).unwrap_err().code;
    assert_eq!(code(vec![]), Code::Invalid);
    assert_eq!(code(vec![5, 100_000]), Code::Invalid);
    assert_eq!(code(vec![5; m.max_tokens() + 1]), Code::ContextOverflow);
}

/// The file says how long a text can be, and a failed allocation would end the program.
#[test]
fn a_text_too_long_for_the_memory_is_an_error() {
    let mut g = nomic();
    g.set("nomic-bert.context_length", Meta::U32(u32::MAX));
    let m = load(&g).unwrap();
    assert_eq!(m.embed(&[vec![5; 5000]]).unwrap()[0].len(), m.dim());
    let free = infer_core::hardware::ram_available();
    if free == 0 {
        return println!("skipped: the system doesn't say how much memory is free");
    }
    // One of the buffers alone would take a quarter of the memory.
    let n = free as usize / (16 * m.dim());
    assert_eq!(m.embed(&[vec![5], vec![5; n]]).unwrap_err().code, Code::OutOfMemory);
}

#[test]
fn a_long_text_can_be_cancelled() {
    let mut g = nomic_first();
    g.set("nomic-bert.context_length", Meta::U32(1 << 20));
    let m = load(&g).unwrap();
    let text = [vec![5; 50_000]];
    let cancel = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(50));
            cancel.store(true, Ordering::Relaxed);
        });
        let start = Instant::now();
        let e = m.embed_until(&text, &cancel).unwrap_err();
        println!("gave up after {:?}", start.elapsed());
        assert_eq!(e.code, Code::Cancelled);
    });
}

#[test]
fn modern_models_it_would_get_wrong_are_an_error() {
    let refused = |what: &str, code: Code, change: &dyn Fn(&mut Gguf)| {
        let mut g = modern();
        change(&mut g);
        let got = load(&g).err().unwrap_or_else(|| panic!("{what} loads"));
        assert_eq!(got.code, code, "{what}: {got}");
    };
    for (key, v) in [
        ("decision_block_count", Meta::U32(1)),
        ("hidden_activation", Meta::Str("relu".into())),
        ("pooling_type", Meta::U32(4)),
        ("rope.scaling.type", Meta::Str("yarn".into())),
    ] {
        refused(key, Code::UnsupportedArch, &|g| g.set(&format!("modern-bert.{key}"), v.clone()));
    }
    for (key, v) in [
        ("attention.sliding_window_pattern", Meta::Bools(vec![true; 3])),
        ("attention.sliding_window", Meta::Str("9".into())),
        ("rope.freq_base_swa", Meta::F32(0.0)),
        ("feed_forward_length", Meta::U64(1 << 63)),
        ("block_count", Meta::U64(1 << 62)),
    ] {
        refused(key, Code::GgufCorrupt, &|g| g.set(&format!("modern-bert.{key}"), v.clone()));
    }
    for name in ["output_norm.weight", "blk.1.attn_norm.weight", "blk.0.ffn_up.weight"] {
        refused(name, Code::MissingTensor, &|g| g.remove(name));
    }
    for name in ["token_types.weight", "blk.1.attn_norm.bias", "blk.1.attn_output_norm.weight"] {
        refused(name, Code::UnsupportedArch, &|g| g.tensors.push(Tensor { name: name.into(), dims: vec![64], data: vec![1.0; 64] }));
    }
}

#[test]
fn models_it_would_get_wrong_are_an_error() {
    let refused = |what: &str, code: Code, change: &dyn Fn(&mut Gguf)| {
        let mut g = nomic();
        change(&mut g);
        let got = load(&g).err().unwrap_or_else(|| panic!("{what} loads"));
        assert_eq!(got.code, code, "{what}: {got}");
    };
    for (key, v) in [
        ("general.architecture", Meta::Str("bert".into())),
        ("nomic-bert.pooling_type", Meta::U32(0)),
        ("nomic-bert.attention.causal", Meta::Bool(true)),
        ("nomic-bert.attention.head_count_kv", Meta::U32(2)),
        ("nomic-bert.rope.scaling.type", Meta::Str("yarn".into())),
        ("nomic-bert.expert_count", Meta::U32(4)),
    ] {
        refused(key, Code::UnsupportedArch, &|g| g.set(key, v.clone()));
    }
    refused("a bias", Code::UnsupportedArch, &|g| {
        g.tensors.push(Tensor { name: "blk.0.attn_output.bias".into(), dims: vec![256], data: vec![1.0; 256] })
    });
    for (key, v) in [("attention.head_count", 0), ("attention.head_count", 3), ("block_count", 1 << 30), ("context_length", 0)] {
        refused(key, Code::GgufCorrupt, &|g| g.set(&format!("nomic-bert.{key}"), Meta::U32(v)));
    }
    refused("no epsilon", Code::GgufCorrupt, &|g| g.remove("nomic-bert.attention.layer_norm_epsilon"));
    refused("a missing tensor", Code::MissingTensor, &|g| g.remove("blk.1.ffn_up.weight"));
    refused("a cased vocabulary", Code::MissingTokenizer, &|g| g.set("tokenizer.ggml.normalizer.lowercase", Meta::Bool(false)));
    for (what, token) in [("a long token", "a".repeat(2000)), ("an unknown token without text", String::new())] {
        refused(what, Code::MissingTokenizer, &|g| {
            let Some((_, Meta::Strs(tokens))) = g.meta.iter_mut().find(|(k, _)| k == "tokenizer.ggml.tokens") else { panic!() };
            tokens[1] = token.clone();
        });
    }
}

/// A size from the file must not decide how much memory is asked for before a tensor has confirmed it.
#[test]
fn huge_sizes_are_an_error() {
    for size in [1 << 50, 1 << 62, u64::MAX - 7] {
        for key in ["embedding_length", "feed_forward_length", "block_count", "attention.head_count"] {
            for heads in [1, 4] {
                let mut g = nomic();
                g.set("nomic-bert.attention.head_count", Meta::U32(heads));
                g.set(&format!("nomic-bert.{key}"), Meta::U64(size));
                let got = load(&g).err().unwrap_or_else(|| panic!("{key} = {size} loads"));
                assert_eq!(got.code, Code::GgufCorrupt, "{key} = {size}: {got}");
            }
        }
        let mut g = nomic();
        g.set("tokenizer.ggml.token_type_count", Meta::U64(size));
        assert_eq!(load(&g).err().unwrap().code, Code::GgufCorrupt);
        // This one is only a limit for the length of a text.
        let mut g = nomic();
        g.set("nomic-bert.context_length", Meta::U64(size));
        assert_eq!(load(&g).unwrap().embed(&[vec![5]]).unwrap()[0].len(), 256);
    }
}
