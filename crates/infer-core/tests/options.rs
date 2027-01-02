//! Model options that few types have, on small models with made-up weights, compared with answers recorded from llama.cpp.

mod common;

use common::compare::{divergence, largest_gap, load, prompt, read, try_load, WholeTokens, LIMIT, SAME};
use common::decoder::{
    cohere2, cohere2_list, gemma2, gemma2_bare, gemma3, granite, minicpm, minicpm_long, mistral3, numbers, pieces, HEADS, HEAD_DIM,
};
use common::{Gguf, Meta, Tensor};
use infer_core::error::Code;
use infer_core::graph::LoadError;
use infer_core::model::{KvType, Session};
use std::path::PathBuf;
use std::sync::Arc;

type Named = (&'static str, fn() -> Gguf);
const ALL: [Named; 11] = [
    ("gemma3", gemma3),
    ("gemma2", gemma2),
    ("gemma2_bare", gemma2_bare),
    ("granite", granite),
    ("minicpm", minicpm),
    ("minicpm_long", minicpm_long),
    ("mistral3", mistral3),
    ("numbers", numbers),
    ("pieces", pieces),
    ("cohere2", cohere2),
    ("cohere2_list", cohere2_list),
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

fn recorded(name: &str) -> serde_json::Value {
    let all: serde_json::Value = serde_json::from_str(include_str!("data/options.json")).unwrap();
    all[name].clone()
}

#[test]
fn answers_match_llama_cpp() {
    for (name, g) in ALL {
        let kl = divergence(&load(&g()), &recorded(name));
        println!("{name}: {kl:.8}");
        assert!(kl.abs() < LIMIT, "{name}: {kl}");
    }
}

#[test]
fn tokens_match_llama_cpp() {
    for (name, g) in ALL {
        let m = load(&g());
        for text in recorded(name)["texts"].as_array().unwrap() {
            let s = text[0].as_str().unwrap();
            assert_eq!(serde_json::json!(m.tok.encode(s, true, true)), text[1], "{name}: {s:?}");
        }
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
        ("minicpm", "embedding_scale", 12.0),
        ("minicpm", "residual_scale", 0.8),
        ("minicpm", "logit_scale", 1.0),
        ("minicpm", "rope.scaling.attn_factor", 1.0),
        ("mistral3", "attention.temperature_scale", 0.0),
        ("mistral3", "attention.temperature_scale", 0.13),
        ("mistral3", "rope.scaling.factor", 2.0),
        ("mistral3", "rope.scaling.yarn_log_multiplier", 0.0),
        ("cohere2", "attention.layer_norm_epsilon", 0.3),
        ("cohere2", "rope.freq_base", 10000.0),
    ] {
        far(name, key, &|g| g.set(&format!("{name}.{key}"), Meta::F32(v)));
    }
    for key in ["attn_logit_softcapping", "final_logit_softcapping"] {
        far("gemma2_bare", &format!("no {key}"), &|g| g.set(&format!("gemma2.{key}"), Meta::F32(0.0)));
    }
    for (key, v) in [("embedding_scale", 1.0), ("residual_scale", 1.0)] {
        far("minicpm_long", key, &|g| g.set(&format!("minicpm.{key}"), Meta::F32(v)));
    }
    far("minicpm_long", "a longer first context", &|g| g.set("minicpm.rope.scaling.original_context_length", Meta::U32(128)));
    for (name, key, v) in [
        ("cohere2", "attention.sliding_window", Meta::U32(19)),
        ("cohere2", "attention.sliding_window", Meta::U32(21)),
        ("cohere2", "attention.sliding_window_pattern", Meta::U32(5)),
        ("cohere2_list", "attention.sliding_window_pattern", Meta::Bools(vec![true, true, false])),
        ("cohere2_list", "logit_scale", Meta::F32(1.0)),
    ] {
        far(name, key, &|g| g.set(&format!("cohere2.{key}"), v.clone()));
    }
    for (name, tokens) in [("gemma3", 19), ("gemma3", 21), ("gemma2", 19), ("gemma2", 21)] {
        far(name, &format!("a window of {tokens}"), &|g| g.set(&format!("{name}.attention.sliding_window"), Meta::U32(tokens)));
    }
    far("mistral3", "steps of 32", &|g| g.set("mistral3.rope.scaling.original_context_length", Meta::U32(32)));
    for (name, end, v) in [
        ("gemma3", "post_attention_norm.weight", 1.0),
        ("gemma3", "post_ffw_norm.weight", 1.0),
        ("gemma3", "attn_q_norm.weight", 1.0),
        ("gemma3", "attn_k_norm.weight", 1.0),
        ("granite", "attn_q.bias", 0.0),
        ("granite", "attn_k.bias", 0.0),
        ("granite", "attn_v.bias", 0.0),
        ("minicpm", "rope_factors_short.weight", 1.0),
        ("minicpm_long", "rope_factors_long.weight", 1.0),
    ] {
        far(name, end, &|g| g.tensors.iter_mut().filter(|t| t.name.ends_with(end)).for_each(|t| t.data.fill(v)));
    }
}

/// The recorded answers of Gemma 2 show that the cap itself is right.
#[test]
fn a_gemma3_file_may_cap_its_scores() {
    let scores = |cap: Option<f32>| {
        let mut g = gemma3();
        if let Some(cap) = cap {
            g.set("gemma3.final_logit_softcapping", Meta::F32(cap));
        }
        Session::new(load(&g), 64).forward(&[5, 6, 7], false).unwrap()
    };
    let (free, capped) = (scores(None), scores(Some(2.0)));
    assert!(free.iter().any(|v| v.abs() > 2.0));
    assert!(free.iter().zip(&capped).all(|(f, c)| (2.0 * (f / 2.0).tanh() - c).abs() < 1e-5));
    assert_eq!(scores(Some(0.0)), free);
}

#[test]
fn minicpm_files_that_would_run_wrong_are_refused() {
    let refusal = |change: &dyn Fn(&mut Gguf)| {
        let mut g = minicpm();
        change(&mut g);
        try_load(&g).err().expect("the file is refused")
    };
    for name in ["rope_freqs.weight", "blk.1.attn_q_norm.weight", "blk.1.attn_output.bias", "blk.1.ffn_up.bias"] {
        let e = refusal(&|g| g.tensors.push(Tensor { name: name.into(), dims: vec![16], data: vec![1.0; 16] }));
        assert!(e.code == Code::UnsupportedArch && e.message.contains(name), "{name}: {e}");
    }
    // Only LongRoPE uses these two, and only together.
    let e = refusal(&|g| g.remove("minicpm.rope.scaling.type"));
    assert!(e.code == Code::UnsupportedArch && e.message.contains("rope_factors"), "{e}");
    let e = refusal(&|g| g.remove("rope_factors_long.weight"));
    assert!(e.code == Code::UnsupportedArch && e.message.contains("rope_factors_short"), "{e}");
    for (key, v) in [
        ("rope.scaling.type", Meta::Str("yarn".into())),
        ("rope.scaling.factor", Meta::F32(4.0)),
        ("expert_count", Meta::U32(4)),
        ("attention.value_length", Meta::U32(16)),
    ] {
        let e = refusal(&|g| g.set(&format!("minicpm.{key}"), v.clone()));
        assert_eq!(e.code, Code::UnsupportedArch, "{key}: {e}");
    }
    let e = refusal(&|g| g.remove("minicpm.logit_scale"));
    assert!(e.code == Code::GgufCorrupt && e.message.contains("minicpm.logit_scale"), "{e}");
    let e = refusal(&|g| g.set("minicpm.embedding_scale", Meta::Str("12".into())));
    assert!(e.code == Code::GgufCorrupt && e.message.contains("embedding_scale"), "{e}");
    assert_eq!(refusal(&|g| g.remove("blk.2.ffn_gate.weight")).code, Code::MissingTensor);
}

/// Without the refusals the graph would compute something else. The first model has nothing more that the graph lacks.
#[test]
fn the_graph_refuses_cohere2_by_name_and_the_processor_runs_it() {
    let both = "norms that take the mean away and one norm for both blocks of a layer";
    for (name, g, lacks) in
        [("cohere2", cohere2(), both.to_string()), ("cohere2_list", cohere2_list(), format!("residual or logit scales and {both}"))]
    {
        let mut m = try_load(&g).unwrap();
        let Err(LoadError::Unsupported(why)) = m.use_graph(&WholeTokens) else { panic!("no refusal") };
        assert_eq!(why, format!("the model uses {lacks}, which the whole-token graph does not support"));
        let kl = divergence(&Arc::new(m), &recorded(name));
        assert!(kl.abs() < LIMIT, "{name}: {kl}");
    }
}

#[test]
fn cohere2_files_that_would_run_wrong_are_refused() {
    let refused = |what: &str, code: Code, change: &dyn Fn(&mut Gguf)| {
        let mut g = cohere2();
        change(&mut g);
        let e = try_load(&g).err().unwrap_or_else(|| panic!("{what} loads"));
        assert_eq!(e.code, code, "{what}: {e}");
    };
    for name in ["rope_freqs.weight", "blk.1.attn_q_norm.weight", "blk.1.ffn_norm.weight", "blk.1.attn_output.bias"] {
        let t = Tensor { name: name.into(), dims: vec![64], data: vec![1.0; 64] };
        refused(name, Code::UnsupportedArch, &|g| g.tensors.push(t.clone()));
    }
    for (key, v) in [
        ("rope.scaling.type", Meta::Str("linear".into())),
        ("attention.value_length", Meta::U32(16)),
        ("attention.layer_norm_rms_epsilon", Meta::F32(1e-5)),
        ("expert_count", Meta::U32(4)),
    ] {
        refused(key, Code::UnsupportedArch, &|g| g.set(&format!("cohere2.{key}"), v.clone()));
    }
    refused("a list that is too short", Code::GgufCorrupt, &|g| {
        g.set("cohere2.attention.sliding_window_pattern", Meta::Bools(vec![true; 4]))
    });
    for key in ["logit_scale", "attention.sliding_window", "attention.layer_norm_epsilon"] {
        refused(key, Code::GgufCorrupt, &|g| g.remove(&format!("cohere2.{key}")));
    }
    refused("no gate", Code::MissingTensor, &|g| g.remove("blk.2.ffn_gate.weight"));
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
    // The bare Gemma 2 has very large attention scores on purpose, and rounding changes those more.
    for (name, g) in ALL.into_iter().filter(|m| m.0 != "gemma2_bare") {
        let m = load(&g());
        let toks = prompt(&recorded(name));
        let want = read(&mut Session::new(m.clone(), 128), &toks, 64);
        let gap = largest_gap(&want, &read(&mut Session::with_kv(m, 128, KvType::Q8_0), &toks, 64));
        println!("{name}: {gap}");
        // The plain Llama has the largest, as nothing in it makes the attention or the scores smaller.
        assert!(gap > 0.0 && gap < 0.5, "{name}: {gap}");
    }
}

/// Without a length in the file it is that of the context, as in llama.cpp.
#[test]
fn queries_of_mistral3_need_a_length_to_grow_by() {
    let mut g = mistral3();
    g.remove("mistral3.rope.scaling.original_context_length");
    g.set("mistral3.context_length", Meta::U32(16));
    let kl = divergence(&load(&g), &recorded("mistral3"));
    assert!(kl.abs() < LIMIT, "{kl}");
    g.set("mistral3.rope.scaling.original_context_length", Meta::U32(0));
    let e = try_load(&g).err().expect("a length of 0 has no steps");
    assert_eq!(e.code, Code::GgufCorrupt);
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
