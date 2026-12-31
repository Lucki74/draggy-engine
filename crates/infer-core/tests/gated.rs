//! Types with a gate on the attention output, on small models with made-up weights, compared with answers recorded from
//! llama.cpp.

mod common;

use common::compare::{largest_gap, WholeTokens};
use common::gated::*;
use common::{Gguf, Meta, Tensor};
use infer_core::accel::Accel;
use infer_core::error::{Code, Error};
use infer_core::generate::generate_with;
use infer_core::graph::LoadError;
use infer_core::model::{Model, Session};
use infer_core::quant::GgmlType;
use infer_core::sampler::{Sampler, SamplerParams};
use infer_core::template::Message;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

type Named = (&'static str, fn() -> Gguf);
const ALL: [Named; 9] = [
    ("minicpm5", minicpm5),
    ("minicpm5_q8", minicpm5_q8),
    ("minicpm5_plain", minicpm5_plain),
    ("lfm3", lfm3),
    ("lfm3_q8", lfm3_q8),
    ("lfm3_plain", lfm3_plain),
    ("muse", muse),
    ("muse_q8", muse_q8),
    ("muse_plain", muse_plain),
];

/// Writes the models for `scripts/record-llama.py`.
#[test]
#[ignore = "writes files to the folder in DRAGGY_WRITE_MODELS"]
fn write_models() {
    let dir = PathBuf::from(std::env::var("DRAGGY_WRITE_MODELS").expect("DRAGGY_WRITE_MODELS names a folder"));
    for (name, g) in ALL {
        std::fs::write(dir.join(format!("{name}.gguf")), g().bytes()).unwrap();
    }
}

/// The graph has gates that come with the queries, but not those of a matrix of their own, no short convolutions and no
/// norm after the embeddings.
#[test]
fn whole_token_backends_never_get_the_model() {
    for (name, g) in ALL {
        let Err(LoadError::Unsupported(why)) = open(&g()).unwrap().use_graph(&WholeTokens) else { panic!("no refusal") };
        let lacks = match name.split('_').next() {
            Some("lfm3") if name != "lfm3_plain" => "short convolutions",
            Some("muse") => "a norm after the embeddings",
            _ => "a matrix for the gate",
        };
        assert!(why.contains(lacks), "{name}: {why}");
    }
}

/// Opens a model through a file, as `Model` takes nothing else.
fn open(g: &Gguf) -> Result<Model, Error> {
    open_with(g, None)
}

fn open_with(g: &Gguf, acc: Option<Arc<dyn Accel>>) -> Result<Model, Error> {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let name = format!("draggy-gated-{}-{}.gguf", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed));
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, g.bytes()).unwrap();
    let m = Model::load_with(&path, acc);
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
    let pattern = |of: [bool; 5]| Meta::Bools(of.to_vec());
    for (key, v) in [
        ("rope.freq_base", Meta::F32(10000.0)),
        ("rope.freq_base_swa", Meta::F32(1e6)),
        ("rope.dimension_count", Meta::U32(16)),
        ("attention.sliding_window", Meta::U32(11)),
        ("attention.sliding_window", Meta::U32(13)),
        ("attention.sliding_window_pattern", pattern([false; 5])),
        ("attention.sliding_window_pattern", pattern([false, false, true, false, false])),
        ("attention.layer_norm_rms_epsilon", Meta::F32(1e-2)),
    ] {
        far("lfm3", key, &|g| {
            g.set(&format!("lfm3.{key}"), v.clone());
            if key == "rope.dimension_count" {
                let turns = g.tensor("rope_freqs.weight");
                (turns.dims[0], _) = (8, turns.data.truncate(8));
            }
        });
    }
    far("lfm3", "rope_freqs", &|g| g.tensor("rope_freqs.weight").data.fill(1.0));
    // The weights of the oldest and of the current token, and each third of the matrix before the convolution.
    for (name, at, every) in [("conv", 0, 7), ("conv", 6, 7), ("in_proj", 0, 3), ("in_proj", 1, 3), ("in_proj", 2, 3)] {
        far("lfm3", &format!("{name} {at}"), &|g| {
            let data = &mut g.tensor(&format!("blk.1.shortconv.{name}.weight")).data;
            let part = if name == "conv" { 1 } else { data.len() / every };
            data.chunks_exact_mut(part).skip(at).step_by(every).for_each(|c| c.iter_mut().for_each(|v| *v = -*v));
        });
    }
    for end in ["post_attention_norm.weight", "post_ffw_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight"] {
        far("lfm3", end, &|g| g.tensors.iter_mut().filter(|t| t.name.ends_with(end)).for_each(|t| t.data.fill(2.0)));
    }
    for (name, key, v) in [
        ("muse", "logit_scale", Meta::F32(1.0)),
        ("muse", "logit_scale", Meta::F32(1.0 / 0.4)),
        ("muse", "final_logit_softcapping", Meta::F32(1e6)),
        ("muse", "rope.freq_base", Meta::F32(10000.0)),
        ("muse", "attention.layer_norm_rms_epsilon", Meta::F32(1e-5)),
        ("muse", "attention.sliding_window", Meta::U32(11)),
        ("muse", "attention.sliding_window", Meta::U32(13)),
        ("muse", "attention.sliding_window_pattern", Meta::Bools(vec![true; 4])),
        ("muse", "attention.sliding_window_pattern", Meta::Bools(vec![false, true, true, true])),
        ("muse_plain", "logit_scale", Meta::F32(1.0)),
        ("muse_plain", "rope.freq_base_swa", Meta::F32(500_000.0)),
        ("muse_plain", "attention.sliding_window_pattern", Meta::U32(4)),
    ] {
        far(name, key, &|g| g.set(&format!("muse-glimmer.{key}"), v.clone()));
    }
    for (end, v) in
        [("attn_gate.weight", 0.0), ("attn_q_norm.weight", 1.0), ("post_attention_norm.weight", 1.0), ("post_ffw_norm.weight", 1.0)]
    {
        far("muse", end, &|g| g.tensors.iter_mut().filter(|t| t.name.ends_with(end)).for_each(|t| t.data.fill(v)));
    }
    far("lfm3", "attn_gate", &|g| g.tensors.iter_mut().filter(|t| t.name.ends_with("attn_gate.weight")).for_each(|t| t.data.fill(0.0)));
    // With zeros, a gate is half open everywhere.
    for end in ["attn_gate.weight", "exp_probs_b.bias", "ffn_down_shexp.weight", "blk.0.ffn_down.weight"] {
        far("minicpm5", end, &|g| g.tensors.iter_mut().filter(|t| t.name.ends_with(end)).for_each(|t| t.data.fill(0.0)));
    }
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
        if !s.cuts_ends() {
            continue;
        }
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

/// The models with layers that remember something besides a key/value cache.
const MEMORIES: [Named; 2] = [("lfm3", lfm3), ("lfm3_plain", lfm3_plain)];

#[test]
fn a_cut_never_leaves_the_memory_of_dropped_tokens() {
    for (name, g) in MEMORIES {
        let m = load(&g());
        let toks = ids(&recorded(name)["prompt"]);
        let mut s = Session::new(m.clone(), 128);
        assert!(!s.cuts_ends());
        for upto in [10, 20, 30] {
            s.forward(&toks[s.len()..upto], false).unwrap();
            s.checkpoint();
        }
        s.forward(&toks[30..50], false).unwrap();
        // Only the latest two positions are kept, 20 and 30.
        for (cut, left) in [(45, 30), (29, 20), (19, 0)] {
            assert_eq!(s.truncate(cut), left);
            assert_eq!(s.tokens, toks[..left]);
            // Other tokens than before, so that a memory of the old ones would show.
            let other = &toks[50..60];
            let want = Session::new(m.clone(), 128).forward(&[&toks[..left], other].concat(), false).unwrap();
            let gap = largest_gap(&want, &s.forward(other, false).unwrap());
            assert!(gap < SAME, "{name} after a cut to {cut}: {gap}");
        }
    }
}

/// Counts the products it is asked for and leaves them all to the CPU. After some of them it cancels the run.
#[derive(Default)]
struct Interrupter {
    asked: AtomicUsize,
    cancel: Mutex<Option<(usize, Arc<AtomicBool>)>>,
}

impl Accel for Interrupter {
    fn name(&self) -> String {
        "interrupter".into()
    }

    fn upload(&self, _: GgmlType, _: usize, _: usize, _: &[u8]) -> Option<u64> {
        Some(0)
    }

    fn matmul(&self, _: u64, _: usize, _: usize, _: &[f32], _: usize, _: &mut [f32]) -> bool {
        let n = self.asked.fetch_add(1, Ordering::Relaxed);
        if let Some((_, flag)) = self.cancel.lock().unwrap().as_ref().filter(|(at, _)| n >= *at) {
            flag.store(true, Ordering::Relaxed);
        }
        false
    }
}

#[test]
fn a_cancelled_run_leaves_the_memory_alone() {
    for (name, g) in MEMORIES {
        let acc = Arc::new(Interrupter::default());
        let m = Arc::new(open_with(&g(), Some(acc.clone())).unwrap());
        let toks = ids(&recorded(name)["prompt"]);
        let want = Session::new(m.clone(), 128).forward(&toks[..40], false).unwrap();
        let mut s = Session::new(m, 128);
        s.forward(&toks[..20], false).unwrap();
        // During the first layer and during the next one, which in both models follow or are a convolution.
        for after in [0, 6] {
            *acc.cancel.lock().unwrap() = Some((acc.asked.load(Ordering::Relaxed) + after, s.cancel.clone()));
            // Other tokens than those that follow.
            let e = s.forward(&toks[45..60], false).expect_err("the run is cancelled");
            assert_eq!(e.code, Code::Cancelled);
            s.cancel.store(false, Ordering::Relaxed);
            assert_eq!(s.len(), 20);
        }
        *acc.cancel.lock().unwrap() = None;
        let gap = largest_gap(&want, &s.forward(&toks[20..40], false).unwrap());
        assert!(gap < SAME, "{name}: {gap}");
    }
}

fn answer(s: &mut Session, prompt: &[u32], draft: usize) -> (Vec<u32>, usize) {
    let mut out = Vec::new();
    let stats = generate_with(s, prompt, &mut Sampler::new(SamplerParams::greedy()), 24, draft, |id| {
        out.push(id);
        true
    });
    (out, stats.unwrap().reused_tokens)
}

#[test]
fn chats_and_drafts_change_no_answer() {
    for (name, g) in MEMORIES {
        let m = load(&g());
        let mut chat = vec![Message::new("user", "Why does the cat sit on the mat in the rain?")];
        let mut s = Session::new(m.clone(), 512);
        for turn in 0..3 {
            let text = m.template.as_ref().unwrap().render(&chat, true, None).unwrap();
            let prompt = m.tok.encode(&text, true, true);
            let (got, reused) = answer(&mut s, &prompt, 0);
            assert_eq!(got, answer(&mut Session::new(m.clone(), 512), &prompt, 0).0, "{name}, turn {turn}");
            assert_eq!(reused > 0, turn > 0, "{name}, turn {turn}");
            chat.push(Message::new("assistant", "It is the hen that sat there."));
            chat.push(Message::new("user", "And then?"));
        }
        // The same words again and again invite guesses.
        let prompt = m.tok.encode(&"the hen in the tin ".repeat(8), true, true);
        let plain = answer(&mut Session::new(m.clone(), 512), &prompt, 0);
        assert_eq!(plain, answer(&mut Session::new(m, 512), &prompt, 8), "{name}");
    }
}

#[test]
fn only_what_is_needed_takes_memory() {
    let m = load(&lfm3());
    // Two of five layers have a cache, with 2 heads of 32 keys and 32 values in 16 bits.
    assert_eq!(m.kv_bytes_per_token(), 2 * 2 * 2 * 32 * 2);
    // Three layers remember 6 tokens of 64 values, in four copies of 32 bits.
    assert_eq!(m.memory_bytes(), 3 * 6 * 64 * 4 * 4);
}

fn refusal(g: &Gguf, what: &str) -> Error {
    match open(g) {
        Ok(_) => panic!("{what}: the model loads"),
        Err(e) => e,
    }
}

/// A model of each type, and the start of the names of its settings.
const TYPES: [Named; 3] = [("minicpm5_moe.", minicpm5), ("lfm3.", lfm3), ("muse-glimmer.", muse)];

#[test]
fn an_unknown_architecture_is_reported_in_llama_cpps_words() {
    let mut g = lfm3();
    g.set("general.architecture", Meta::Str("mamba9".into()));
    // Draggy tells the user why a model doesn't load by looking for these words.
    assert_eq!(refusal(&g, "mamba9").message, "unknown model architecture: 'mamba9'");
}

#[test]
fn unknown_settings_and_weights_are_refused() {
    for (arch, whole) in TYPES {
        for (key, v) in [
            ("rope.scaling.factor", Meta::F32(4.0)),
            ("attention.causal", Meta::Bool(false)),
            ("nextn_predict_layers", Meta::U32(1)),
            ("expert_group_count", Meta::U32(4)),
        ] {
            let (mut g, key) = (whole(), format!("{arch}{key}"));
            g.set(&key, v);
            let e = refusal(&g, &key);
            assert!(e.code == Code::UnsupportedArch && e.message.contains(&key), "{key}: {e}");
        }
        let mut g = whole();
        g.set("prism.hadamard.block_size", Meta::U32(16));
        assert_eq!(refusal(&g, arch).code, Code::UnsupportedArch, "{arch}");
        // Notes that other programs leave in a file don't matter.
        let mut g = whole();
        g.set("quantize.imatrix.file", Meta::Str("x".into()));
        load(&g);
    }
    for (whole, key, v) in [
        (minicpm5 as fn() -> Gguf, "minicpm5_moe.attention.sliding_window", Meta::U32(16)),
        (minicpm5, "minicpm5_moe.expert_gating_func", Meta::U32(3)),
        (minicpm5, "minicpm5_moe.attention.value_length", Meta::U32(16)),
        (lfm3, "lfm3.attention.value_length", Meta::U32(16)),
        (lfm3, "lfm3.attention.head_count_kv", Meta::I32s(vec![0, 0, 2, 0, 4])),
        (lfm3, "lfm3.attention.head_count_kv", Meta::I32s(vec![0; 5])),
        (muse, "muse-glimmer.attention.value_length", Meta::U32(16)),
        (muse, "muse-glimmer.expert_count", Meta::U32(4)),
    ] {
        let mut g = whole();
        g.set(key, v);
        assert_eq!(refusal(&g, key).code, Code::UnsupportedArch, "{key}");
    }
    for (whole, name) in [
        (minicpm5 as fn() -> Gguf, "rope_freqs.weight"),
        (minicpm5, "blk.1.attn_q_norm.weight"),
        (minicpm5, "blk.1.ffn_gate.weight"),
        (minicpm5, "blk.0.exp_probs_b.bias"),
        (minicpm5, "blk.4.attn_norm.weight"),
        (lfm3, "rope_factors_long.weight"),
        (lfm3, "blk.2.attn_sinks.weight"),
        (lfm3, "blk.0.attn_gate.weight"),
        (lfm3, "blk.2.shortconv.conv.weight"),
        (lfm3, "blk.2.attn_output.bias"),
        (lfm3, "blk.5.attn_norm.weight"),
        (muse, "rope_freqs.weight"),
        (muse, "blk.1.attn_sinks.weight"),
        (muse, "blk.1.attn_output.bias"),
        (muse, "blk.4.attn_norm.weight"),
    ] {
        let mut g = whole();
        g.tensors.push(Tensor { name: name.into(), dims: vec![EMBD], data: vec![1.0; EMBD] });
        let e = refusal(&g, name);
        assert!(e.code == Code::UnsupportedArch && e.message.contains(name), "{name}: {e}");
    }
    // Nothing would use the frequencies when every layer with attention has a window. llama.cpp refuses such a file too.
    let mut g = lfm3();
    g.set("lfm3.attention.sliding_window_pattern", Meta::Bools(vec![true; 5]));
    let e = refusal(&g, "rope_freqs");
    assert!(e.code == Code::UnsupportedArch && e.message.contains("rope_freqs.weight"), "{e}");
    g.remove("rope_freqs.weight");
    load(&g);
}

#[test]
fn each_missing_weight_or_setting_is_refused() {
    for (arch, whole) in TYPES {
        let whole = whole();
        for t in &whole.tensors {
            // Without a matrix for the output, the embeddings take its place.
            if t.name == "output.weight" && arch != "muse-glimmer." {
                continue;
            }
            let mut g = whole.clone();
            g.remove(&t.name);
            assert_eq!(refusal(&g, &t.name).code, Code::MissingTensor, "{arch}: {}", t.name);
        }
        let own = ["rope.dimension_count", "context_length"].map(|s| format!("{arch}{s}"));
        for (key, _) in whole.meta.iter().filter(|(k, _)| k.starts_with(arch) && !own.contains(k)) {
            // These have a default in llama.cpp too.
            if ["minicpm5_moe.rope.freq_base", "muse-glimmer.attention.sliding_window_pattern", "muse-glimmer.final_logit_softcapping"]
                .contains(&key.as_str())
            {
                continue;
            }
            let mut g = whole.clone();
            g.remove(key);
            assert_eq!(refusal(&g, key).code, Code::GgufCorrupt, "{key}");
        }
    }
}

#[test]
fn wrong_metadata_never_panics() {
    for (arch, whole) in TYPES {
        let whole = whole();
        for (key, _) in whole.meta.iter().filter(|(k, _)| k.starts_with(arch)) {
            let odd = [0, 1, 3, 5, u32::MAX].map(Meta::U32).into_iter();
            for v in odd.chain([
                Meta::F32(f32::NAN),
                Meta::F32(-1.0),
                Meta::Str("x".into()),
                Meta::I32s(vec![-1, 2, 3, 4, 5]),
                Meta::I32s(vec![3; 5]),
                Meta::Bools(vec![true; 5]),
                Meta::U64s(vec![]),
            ]) {
                let mut g = whole.clone();
                g.set(key, v);
                if let Ok(m) = open(&g) {
                    let _ = Session::new(Arc::new(m), 16).forward(&[1, 2, 3], false);
                }
            }
        }
    }
}

#[test]
fn wrong_shapes_and_values_are_refused() {
    for (whole, name) in [
        (minicpm5 as fn() -> Gguf, "blk.1.attn_gate.weight"),
        (minicpm5, "blk.1.ffn_gate_shexp.weight"),
        (minicpm5, "blk.1.exp_probs_b.bias"),
        (minicpm5, "blk.0.ffn_gate.weight"),
        (lfm3, "rope_freqs.weight"),
        (lfm3, "blk.2.attn_gate.weight"),
        (lfm3, "blk.0.shortconv.conv.weight"),
        (lfm3, "blk.0.shortconv.in_proj.weight"),
        (lfm3, "blk.0.shortconv.out_proj.weight"),
        (muse, "blk.0.attn_gate.weight"),
        (muse, "blk.0.attn_q_norm.weight"),
    ] {
        let mut g = whole();
        let t = g.tensor(name);
        let last = t.dims.len() - 1;
        t.dims[last] /= 2;
        t.data.truncate(t.dims.iter().product());
        assert_eq!(refusal(&g, name).code, Code::GgufCorrupt, "{name}");
    }
    for (whole, key, v) in [
        (minicpm5 as fn() -> Gguf, "minicpm5_moe.expert_used_count", Meta::U32(EXPERTS as u32 + 1)),
        (minicpm5, "minicpm5_moe.rope.freq_base", Meta::Str("50000".into())),
        (lfm3, "lfm3.shortconv.l_cache", Meta::U32(1)),
        (lfm3, "lfm3.attention.sliding_window", Meta::U32(0)),
        (lfm3, "lfm3.attention.sliding_window_pattern", Meta::Bools(vec![true; 4])),
        (lfm3, "lfm3.attention.head_count_kv", Meta::U32(2)),
        (muse, "muse-glimmer.logit_scale", Meta::F32(0.0)),
        (muse, "muse-glimmer.attention.sliding_window", Meta::U32(0)),
        (muse, "muse-glimmer.attention.sliding_window_pattern", Meta::U32(0)),
        (muse, "muse-glimmer.attention.sliding_window_pattern", Meta::Bools(vec![true; 3])),
        (muse, "muse-glimmer.final_logit_softcapping", Meta::Str("20".into())),
    ] {
        let mut g = whole();
        g.set(key, v);
        assert_eq!(refusal(&g, key).code, Code::GgufCorrupt, "{key}");
    }
}
