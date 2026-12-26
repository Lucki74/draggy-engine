//! Types with a gate on the attention output, on small models with made-up weights, compared with answers recorded from
//! llama.cpp.

mod common;

use common::compare::WholeTokens;
use common::gated::{minicpm5, minicpm5_plain, minicpm5_q8, EMBD, EXPERTS};
use common::{Gguf, Meta, Tensor};
use infer_core::error::{Code, Error};
use infer_core::graph::LoadError;
use infer_core::model::{Model, Session};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

type Named = (&'static str, fn() -> Gguf);
const ALL: [Named; 3] = [("minicpm5", minicpm5), ("minicpm5_q8", minicpm5_q8), ("minicpm5_plain", minicpm5_plain)];

/// Writes the models for `scripts/record-llama.py`.
#[test]
#[ignore = "writes files to the folder in DRAGGY_WRITE_MODELS"]
fn write_models() {
    let dir = PathBuf::from(std::env::var("DRAGGY_WRITE_MODELS").expect("DRAGGY_WRITE_MODELS names a folder"));
    for (name, g) in ALL {
        std::fs::write(dir.join(format!("{name}.gguf")), g().bytes()).unwrap();
    }
}

/// The graph has gates that come with the queries, but not those of a matrix of their own.
#[test]
fn whole_token_backends_never_get_the_model() {
    for (_, g) in ALL {
        let Err(LoadError::Unsupported(why)) = open(&g()).unwrap().use_graph(&WholeTokens) else { panic!("no refusal") };
        assert!(why.contains("a matrix for the gate"), "{why}");
    }
}

/// Opens a model through a file, as `Model` takes nothing else.
fn open(g: &Gguf) -> Result<Model, Error> {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let name = format!("draggy-gated-{}-{}.gguf", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed));
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, g.bytes()).unwrap();
    let m = Model::load(&path);
    // Windows can't remove a file that is mapped, so there it stays until the system cleans up.
    let _ = std::fs::remove_file(&path);
    m
}

fn load(g: &Gguf) -> Arc<Model> {
    Arc::new(open(g).expect("the model loads"))
}

fn recorded(name: &str) -> serde_json::Value {
    let all: serde_json::Value = serde_json::from_str(include_str!("data/gated.json")).unwrap();
    all[name].clone()
}

fn ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
}

/// Mean KL divergence from llama.cpp over the recorded lengths of the prompt, which `sizes` cuts into pieces to read.
fn divergence(m: &Arc<Model>, want: &serde_json::Value, size: usize) -> f64 {
    let prompt = ids(&want["prompt"]);
    let rows = want["scores"].as_array().unwrap();
    let one = |row: &serde_json::Value| {
        let theirs: Vec<f64> = row[1].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let mut s = Session::new(m.clone(), 128);
        let pieces = prompt[..row[0].as_u64().unwrap() as usize].chunks(size);
        let ours = pieces.map(|t| s.forward(t, false).unwrap()).last().unwrap();
        let sum: f64 = ours.iter().map(|v| (*v as f64).exp()).sum();
        theirs.iter().zip(&ours).map(|(p, q)| p.exp() * (p - (*q as f64 - sum.ln()))).sum::<f64>()
    };
    rows.iter().map(one).sum::<f64>() / rows.len() as f64
}

/// Most divergence from llama.cpp. Measured were 0.0000006 with F32 weights and 0.000001 with 8-bit weights, where a
/// last digit can pick another expert.
const LIMIT: f64 = 1e-5;
const LIMIT_Q8: f64 = 2e-3;

#[test]
fn answers_match_llama_cpp() {
    for (name, g) in ALL {
        let (g, want) = (g(), recorded(name));
        let (m, most) = (load(&g), if g.q8 { LIMIT_Q8 } else { LIMIT });
        for (how, size) in [("at once", 128), ("token by token", 1)] {
            let kl = divergence(&m, &want, size);
            println!("{name}, {how}: {kl:.8}");
            assert!(kl.abs() < most, "{name}, {how}: {kl}");
        }
    }
}

#[test]
fn tokens_match_llama_cpp() {
    for (name, g) in ALL {
        let m = load(&g());
        for text in recorded(name)["texts"].as_array().unwrap() {
            let s = text[0].as_str().unwrap();
            assert_eq!(m.tok.encode(s, true, true), ids(&text[1]), "{name}: {s:?}");
        }
    }
}

/// Shows that the comparison notices each part: with another value, the answers are far off.
#[test]
fn every_part_counts() {
    let far = |name: &str, what: &str, change: &dyn Fn(&mut Gguf)| {
        let mut g = ALL.iter().find(|m| m.0 == name).unwrap().1();
        change(&mut g);
        let kl = divergence(&load(&g), &recorded(name), 128);
        println!("{kl:>9.5}  {name}, {what}");
        assert!(kl > 30.0 * LIMIT, "{name}, {what}: {kl}");
    };
    for (name, key, v) in [
        ("minicpm5", "expert_gating_func", Meta::U32(1)),
        ("minicpm5", "expert_weights_norm", Meta::Bool(false)),
        ("minicpm5", "expert_weights_scale", Meta::F32(1.0)),
        ("minicpm5", "rope.freq_base", Meta::F32(10000.0)),
        ("minicpm5", "rope.dimension_count", Meta::U32(16)),
        ("minicpm5_plain", "expert_gating_func", Meta::U32(2)),
        ("minicpm5_plain", "expert_weights_norm", Meta::Bool(true)),
        ("minicpm5_plain", "expert_weights_scale", Meta::F32(1.0)),
    ] {
        far(name, key, &|g| g.set(&format!("minicpm5_moe.{key}"), v.clone()));
    }
    // With zeros, a gate is half open everywhere.
    for end in ["attn_gate.weight", "exp_probs_b.bias", "ffn_down_shexp.weight", "blk.0.ffn_down.weight"] {
        far("minicpm5", end, &|g| g.tensors.iter_mut().filter(|t| t.name.ends_with(end)).for_each(|t| t.data.fill(0.0)));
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
        let toks = ids(&recorded(name)["prompt"]);
        let want = read(&mut Session::new(m.clone(), 128), &toks, 1);
        for size in [7, 64, 128] {
            let gap = largest_gap(&want, &read(&mut Session::new(m.clone(), 128), &toks, size));
            assert!(gap < SAME, "{name} in pieces of {size}: {gap}");
        }
        let vocab = want.len() / toks.len();
        let mut s = Session::new(m, 128);
        for cut in [70, 30] {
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

fn refusal(g: &Gguf, what: &str) -> Error {
    match open(g) {
        Ok(_) => panic!("{what}: the model loads"),
        Err(e) => e,
    }
}

#[test]
fn unknown_settings_and_weights_are_refused() {
    for (key, v) in [
        ("minicpm5_moe.rope.scaling.factor", Meta::F32(4.0)),
        ("minicpm5_moe.attention.causal", Meta::Bool(false)),
        ("minicpm5_moe.nextn_predict_layers", Meta::U32(1)),
        ("minicpm5_moe.attention.sliding_window", Meta::U32(16)),
        ("minicpm5_moe.expert_group_count", Meta::U32(4)),
        ("prism.hadamard.block_size", Meta::U32(16)),
    ] {
        let mut g = minicpm5();
        g.set(key, v);
        let e = refusal(&g, key);
        assert!(e.code == Code::UnsupportedArch && e.message.contains(key), "{key}: {e}");
    }
    for (key, v) in [("expert_gating_func", 3), ("attention.value_length", 16)] {
        let mut g = minicpm5();
        g.set(&format!("minicpm5_moe.{key}"), Meta::U32(v));
        assert_eq!(refusal(&g, key).code, Code::UnsupportedArch, "{key}");
    }
    for name in
        ["rope_freqs.weight", "blk.1.attn_q_norm.weight", "blk.1.ffn_gate.weight", "blk.0.exp_probs_b.bias", "blk.4.attn_norm.weight"]
    {
        let mut g = minicpm5();
        g.tensors.push(Tensor { name: name.into(), dims: vec![EMBD], data: vec![1.0; EMBD] });
        let e = refusal(&g, name);
        assert!(e.code == Code::UnsupportedArch && e.message.contains(name), "{name}: {e}");
    }
    // Notes that other programs leave in a file don't matter.
    let mut g = minicpm5();
    g.set("quantize.imatrix.file", Meta::Str("x".into()));
    load(&g);
}

#[test]
fn each_missing_weight_or_setting_is_refused() {
    let whole = minicpm5();
    for t in &whole.tensors {
        // Without a matrix for the output, the embeddings take its place.
        if t.name == "output.weight" {
            continue;
        }
        let mut g = whole.clone();
        g.remove(&t.name);
        assert_eq!(refusal(&g, &t.name).code, Code::MissingTensor, "{}", t.name);
    }
    for (key, _) in whole.meta.iter().filter(|(k, _)| k.starts_with("minicpm5_moe.")) {
        if ["rope.freq_base", "rope.dimension_count", "context_length"].iter().any(|s| key.ends_with(s)) {
            continue;
        }
        let mut g = whole.clone();
        g.remove(key);
        assert_eq!(refusal(&g, key).code, Code::GgufCorrupt, "{key}");
    }
}

#[test]
fn wrong_metadata_never_panics() {
    let whole = minicpm5();
    for (key, _) in whole.meta.iter().filter(|(k, _)| k.starts_with("minicpm5_moe.")) {
        let odd = [0, 1, 3, 5, u32::MAX].map(Meta::U32).into_iter();
        for v in odd.chain([Meta::F32(f32::NAN), Meta::F32(-1.0), Meta::Str("x".into()), Meta::I32s(vec![-1, 2, 3, 4]), Meta::U64s(vec![])])
        {
            let mut g = whole.clone();
            g.set(key, v);
            if let Ok(m) = open(&g) {
                let _ = Session::new(Arc::new(m), 16).forward(&[1, 2, 3], false);
            }
        }
    }
}

#[test]
fn wrong_shapes_and_values_are_refused() {
    for name in ["blk.1.attn_gate.weight", "blk.1.ffn_gate_shexp.weight", "blk.1.exp_probs_b.bias", "blk.0.ffn_gate.weight"] {
        let mut g = minicpm5();
        let t = g.tensor(name);
        let last = t.dims.len() - 1;
        t.dims[last] /= 2;
        t.data.truncate(t.dims.iter().product());
        assert_eq!(refusal(&g, name).code, Code::GgufCorrupt, "{name}");
    }
    for (key, v) in [("expert_used_count", Meta::U32(EXPERTS as u32 + 1)), ("rope.freq_base", Meta::Str("50000".into()))] {
        let mut g = minicpm5();
        g.set(&format!("minicpm5_moe.{key}"), v);
        assert_eq!(refusal(&g, key).code, Code::GgufCorrupt, "{key}");
    }
}
