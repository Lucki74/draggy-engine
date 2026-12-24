//! Model options that few types have, on small models with made-up weights, compared with answers recorded from llama.cpp.

mod common;

use common::decoder::{gemma2, gemma3, granite, HEADS, HEAD_DIM};
use common::{Gguf, Meta, Tensor};
use infer_core::model::{KvType, Model, Session};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

type Named = (&'static str, fn() -> Gguf);
const ALL: [Named; 3] = [("gemma3", gemma3), ("gemma2", gemma2), ("granite", granite)];

/// Writes the models for `scripts/record-llama.py`.
#[test]
#[ignore = "writes files to the folder in DRAGGY_WRITE_MODELS"]
fn write_models() {
    let dir = PathBuf::from(std::env::var("DRAGGY_WRITE_MODELS").expect("DRAGGY_WRITE_MODELS names a folder"));
    for (name, g) in ALL {
        std::fs::write(dir.join(format!("{name}.gguf")), g().bytes()).unwrap();
    }
}

/// Loads a model through a file, as `Model` takes nothing else.
fn load(g: &Gguf) -> Arc<Model> {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let name = format!("draggy-options-{}-{}.gguf", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed));
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, g.bytes()).unwrap();
    let m = Model::load(&path);
    // Windows can't remove a file that is mapped, so there it stays until the system cleans up.
    let _ = std::fs::remove_file(&path);
    Arc::new(m.expect("the model loads"))
}

fn recorded(name: &str) -> serde_json::Value {
    let all: serde_json::Value = serde_json::from_str(include_str!("data/options.json")).unwrap();
    all[name].clone()
}

fn prompt(want: &serde_json::Value) -> Vec<u32> {
    want["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
}

/// Mean KL divergence from llama.cpp over the recorded lengths of the prompt.
fn divergence(m: &Arc<Model>, want: &serde_json::Value) -> f64 {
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
const LIMIT: f64 = 1e-5;

#[test]
fn answers_match_llama_cpp() {
    for (name, g) in ALL {
        let kl = divergence(&load(&g()), &recorded(name));
        println!("{name}: {kl:.8}");
        assert!(kl.abs() < LIMIT, "{name}: {kl}");
    }
}

/// Shows that the comparison notices each option: with another value, the answers are far off.
#[test]
fn every_option_counts() {
    let far = |name: &str, what: &str, change: &dyn Fn(&mut Gguf)| {
        let mut g = ALL.iter().find(|m| m.0 == name).unwrap().1();
        change(&mut g);
        let kl = divergence(&load(&g), &recorded(name));
        println!("{kl:>9.5}  {name}, {what}");
        assert!(kl > 30.0 * LIMIT, "{name}, {what}: {kl}");
    };
    for (name, key, v) in [
        ("gemma3", "rope.freq_base", 10000.0),
        ("gemma2", "attn_logit_softcapping", 0.0),
        ("gemma2", "final_logit_softcapping", 0.0),
        ("granite", "embedding_scale", 1.0),
        ("granite", "attention.scale", 0.18),
        ("granite", "residual_scale", 1.0),
        ("granite", "logit_scale", 1.0),
        ("granite", "rope.scaling.factor", 2.0),
        ("granite", "rope.scaling.attn_factor", 1.2),
    ] {
        far(name, key, &|g| g.set(&format!("{name}.{key}"), Meta::F32(v)));
    }
    for (name, tokens) in [("gemma3", 19), ("gemma3", 21), ("gemma2", 19), ("gemma2", 21)] {
        far(name, &format!("a window of {tokens}"), &|g| g.set(&format!("{name}.attention.sliding_window"), Meta::U32(tokens)));
    }
    for (name, end, v) in [
        ("gemma3", "post_attention_norm.weight", 1.0),
        ("gemma3", "post_ffw_norm.weight", 1.0),
        ("gemma3", "attn_q_norm.weight", 1.0),
        ("gemma3", "attn_k_norm.weight", 1.0),
        ("granite", "attn_q.bias", 0.0),
        ("granite", "attn_k.bias", 0.0),
        ("granite", "attn_v.bias", 0.0),
    ] {
        far(name, end, &|g| g.tensors.iter_mut().filter(|t| t.name.ends_with(end)).for_each(|t| t.data.fill(v)));
    }
}

fn largest_gap(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

/// The kernels may add in another order for one token than for many.
const SAME: f32 = 1e-3;

/// Reads `toks` in pieces of `size` and returns the scores after each token.
fn read(s: &mut Session, toks: &[u32], size: usize) -> Vec<f32> {
    toks.chunks(size).flat_map(|t| s.forward(t, true).unwrap()).collect()
}

#[test]
fn pieces_and_cuts_give_the_same_answers() {
    for (name, g) in ALL {
        let m = load(&g());
        let toks = prompt(&recorded(name));
        let want = read(&mut Session::new(m.clone(), 128), &toks, 1);
        for size in [7, 64, 128] {
            let gap = largest_gap(&want, &read(&mut Session::new(m.clone(), 128), &toks, size));
            assert!(gap < SAME, "{name} in pieces of {size}: {gap}");
        }
        let vocab = want.len() / toks.len();
        let mut s = Session::new(m, 128);
        for cut in [70, 30, 64, 63] {
            // Other tokens first, which the cut has to make room for.
            let _ = s.truncate(0);
            s.forward(&toks[..cut], false).unwrap();
            s.forward(&toks[..20], false).unwrap();
            assert_eq!(s.truncate(cut), cut);
            let gap = largest_gap(&want[cut * vocab..], &read(&mut s, &toks[cut..], 9));
            assert!(gap < SAME, "{name} after a cut to {cut}: {gap}");
        }
    }
}

#[test]
fn a_quantized_cache_changes_little() {
    for (name, g) in ALL {
        let m = load(&g());
        let toks = prompt(&recorded(name));
        let want = read(&mut Session::new(m.clone(), 128), &toks, 64);
        let gap = largest_gap(&want, &read(&mut Session::with_kv(m, 128, KvType::Q8_0), &toks, 64));
        println!("{name}: {gap}");
        assert!(gap > 0.0 && gap < 0.3, "{name}: {gap}");
    }
}

/// A sink takes a share of the attention and gives nothing for it. No type that llama.cpp and the engine both run has
/// sinks, so this compares with models that need none: a sink far below the scores does nothing, and one far above
/// them silences its head, as zeros in the output matrix do.
#[test]
fn sinks_take_attention_from_their_head() {
    let toks = prompt(&recorded("granite"));
    let scores = |g: &Gguf| read(&mut Session::new(load(g), 128), &toks, 64);
    let plain = scores(&granite());
    for silent in [None, Some(0), Some(HEADS - 1)] {
        let (mut sinks, mut zeros) = (granite(), granite());
        let data = (0..HEADS).map(|h| if Some(h) == silent { 80.0 } else { -80.0 }).collect();
        sinks.tensors.push(Tensor { name: "blk.1.attn_sinks.weight".into(), dims: vec![HEADS], data });
        if let Some(h) = silent {
            for row in zeros.tensor("blk.1.attn_output.weight").data.chunks_mut(HEADS * HEAD_DIM) {
                row[h * HEAD_DIM..][..HEAD_DIM].fill(0.0);
            }
        }
        let (got, want) = (scores(&sinks), scores(&zeros));
        let gap = largest_gap(&got, &want);
        assert!(gap < SAME, "head {silent:?}: {gap}");
        assert_eq!(largest_gap(&got, &plain) > 0.1, silent.is_some(), "head {silent:?}");
    }
}
