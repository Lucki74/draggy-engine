//! NemoChonk on small models with made-up weights, compared with answers recorded from llama.cpp.

mod common;

use common::compare::{divergence, largest_gap, load, prompt, read, try_load, WholeTokens, LIMIT, SAME};
use common::nemochonk::{nemochonk, nemochonk_index, nemochonk_of, nemochonk_plain, EMBD, PICKED};
use common::{Gguf, Meta, Tensor};
use infer_core::graph::LoadError;
use infer_core::model::{KvType, Model, Session};
use infer_core::Code;
use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::Arc;

type Named = (&'static str, fn() -> Gguf);
const ALL: [Named; 3] = [("nemochonk", nemochonk), ("nemochonk_index", nemochonk_index), ("nemochonk_plain", nemochonk_plain)];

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
    let all: serde_json::Value = serde_json::from_str(include_str!("data/nemochonk.json")).unwrap();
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

/// Shows that the comparison notices each part: with another value, the answers are too far off.
#[test]
fn every_part_counts() {
    let missed = RefCell::new(Vec::new());
    let far = |name: &str, what: &str, change: &dyn Fn(&mut Gguf)| {
        let mut g = ALL.iter().find(|m| m.0 == name).unwrap().1();
        change(&mut g);
        let kl = divergence(&load(&g), &recorded(name));
        println!("{kl:>9.5}  {name}, {what}");
        if kl < 10.0 * LIMIT {
            missed.borrow_mut().push(format!("{name}, {what}: {kl}"));
        }
    };
    let set = |key: &'static str, v: Meta| move |g: &mut Gguf| g.set(&format!("nemochonk.{key}"), v.clone());
    far("nemochonk", "no limit on fading", &|g| g.remove("nemochonk.ssm.decay_min"));
    far("nemochonk", "weights that are not normed", &set("expert_weights_norm", Meta::Bool(false)));
    far("nemochonk_plain", "normed weights", &set("expert_weights_norm", Meta::Bool(true)));
    far("nemochonk", "another weight of the experts", &set("expert_weights_scale", Meta::F32(1.0)));
    far("nemochonk_plain", "a limit on fading", &set("ssm.decay_min", Meta::F32(-0.05)));
    far("nemochonk", "one expert less", &set("expert_used_count", Meta::I32s(vec![1, 1, 2, 2, 1, 1, 2])));
    for (name, bias) in [("nemochonk", "logit"), ("nemochonk_plain", "score")] {
        far(name, &format!("the bias on the {bias}"), &set("router_bias_space", Meta::Str(bias.into())));
        far(name, "another epsilon", &set("attention.layer_norm_rms_epsilon", Meta::F32(1e-6)));
    }
    far("nemochonk_index", "another epsilon of the index", &set("attention.layer_norm_epsilon", Meta::F32(1e-6)));
    far("nemochonk_index", "one token more", &set("attention.indexer.top_k", Meta::U32(PICKED as u32 + 1)));
    for (name, g) in ALL {
        for of in g().tensors {
            // Only one of the models has an index with something to choose in this text, and its second index changes little.
            if of.name.contains("indexer") != (name == "nemochonk_index") || name == "nemochonk_index" && !of.name.starts_with("blk.2.") {
                continue;
            }
            // The last layer only guesses ahead.
            if name == "nemochonk" && of.name.starts_with("blk.6.") {
                continue;
            }
            // All streams are the same at first, and a norm takes away how much of them is read.
            if of.name == "blk.0.hc_attn_read.weight" || name == "nemochonk_plain" && of.name == "blk.0.hc_moe_read.weight" {
                continue;
            }
            // Reversing a tensor keeps its size and spoils its meaning. A few numbers may be almost the same then.
            far(name, &of.name, &|g| match &mut g.tensor(&of.name).data[..] {
                few if few.len() < 4 => few[0] -= 3.0,
                many => many.reverse(),
            });
        }
    }
    assert!(missed.borrow().is_empty(), "{missed:#?}");
}

/// As in llama.cpp, only a value below 0 is a limit.
#[test]
fn a_limit_on_fading_is_below_zero() {
    let toks = prompt(&recorded("nemochonk"));
    let scores = |limit: Option<f32>| {
        let mut g = nemochonk();
        g.remove("nemochonk.ssm.decay_min");
        limit.iter().for_each(|v| g.set("nemochonk.ssm.decay_min", Meta::F32(*v)));
        read(&mut Session::new(load(&g), 128), &toks, 64)
    };
    let without = scores(None);
    for limit in [0.0, -0.0, 0.5] {
        assert_eq!(scores(Some(limit)), without, "{limit}");
    }
    assert_ne!(scores(Some(-0.3)), without);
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
        let mut s = Session::new(m, 128);
        assert!(!s.cuts_anywhere());
        s.forward(&toks[..30], false).unwrap();
        s.checkpoint();
        for (cut, left) in [(35, 30), (29, 0)] {
            // Other tokens first, which must leave no trace.
            s.forward(&toks[..20], false).unwrap();
            assert_eq!(s.truncate(cut), left);
            let gap = largest_gap(&want[left * want.len() / toks.len()..], &read(&mut s, &toks[left..], 9));
            assert!(gap < SAME, "{name} after a cut to {left}: {gap}");
            assert_eq!(s.truncate(left), left);
        }
    }
    // Ordinary attention alone has no memory that could hold it up.
    let mut s = Session::new(load(&nemochonk_of(&[false; 2])), 128);
    s.forward(&prompt(&recorded("nemochonk"))[..30], false).unwrap();
    assert!(s.cuts_anywhere());
    assert_eq!(s.truncate(17), 17);
}

/// The graph runs linear attention, but not that of NemoChonk, whichever kinds of layers a file has.
#[test]
fn whole_token_backends_never_get_the_model() {
    let toks = prompt(&recorded("nemochonk"));
    for g in [nemochonk(), nemochonk_index(), nemochonk_plain(), nemochonk_of(&[true; 2]), nemochonk_of(&[false; 2])] {
        let want = Session::new(load(&g), 128).forward(&toks, false).unwrap();
        let mut m = try_load(&g).unwrap();
        let Err(LoadError::Unsupported(why)) = m.use_graph(&WholeTokens) else { panic!("no refusal") };
        assert!(why.contains("the layers of NemoChonk"), "{why}");
        // It still runs on the CPU.
        assert_eq!(Session::new(m.into(), 128).forward(&toks, false).unwrap(), want);
    }
}

/// Mean KL divergence between two lists of scores for `vocab` tokens.
fn apart(a: &[f32], b: &[f32], vocab: usize) -> f64 {
    let logs = |row: &[f32]| {
        let sum = row.iter().map(|v| (*v as f64).exp()).sum::<f64>().ln();
        row.iter().map(|v| *v as f64 - sum).collect::<Vec<_>>()
    };
    let rows = a.chunks_exact(vocab).zip(b.chunks_exact(vocab));
    let sum: f64 = rows.map(|(a, b)| logs(a).iter().zip(logs(b)).map(|(p, q)| p.exp() * (p - q)).sum::<f64>()).sum();
    sum / (a.len() / vocab) as f64
}

#[test]
fn quantized_weights_and_caches_change_little() {
    for (name, g) in ALL {
        let toks = prompt(&recorded(name));
        let scores = |g: &Gguf, kv| read(&mut Session::with_kv(load(g), 128, kv), &toks, 64);
        let g = g();
        let packed = Gguf { q8: true, ..g.clone() };
        let vocab = load(&g).hp.n_vocab;
        let cache = apart(&scores(&g, KvType::F16), &scores(&g, KvType::Q8_0), vocab);
        let weights = apart(&scores(&packed.unpacked(), KvType::F16), &scores(&packed, KvType::F16), vocab);
        println!("{name}: {cache:.6} with a quantized cache, {weights:.6} with quantized weights");
        // With other weights the index picks a few other tokens. llama.cpp's answers change in the same way.
        assert!(cache > 0.0 && cache < 0.01 && weights > 0.0 && weights < 0.02, "{name}: {cache} {weights}");
    }
}

/// Up to its limit the index lets everything through, and from the next token on it doesn't.
#[test]
fn the_index_starts_past_its_limit() {
    let toks = prompt(&recorded("nemochonk_index"));
    let [with, without] = [nemochonk_index(), nemochonk()].map(|g| load(&g));
    let after = |m: &Arc<Model>, n: usize| Session::new(m.clone(), 128).forward(&toks[..n], false).unwrap();
    assert_eq!(after(&with, PICKED), after(&without, PICKED));
    let gap = largest_gap(&after(&with, PICKED + 1), &after(&without, PICKED + 1));
    assert!(gap > 10.0 * SAME, "{gap}");
}

/// Like a model that writes past the limit after a prompt that is shorter, just as long, or one token longer.
#[test]
fn a_text_grows_past_the_limit() {
    let toks = prompt(&recorded("nemochonk_index"));
    let m = load(&nemochonk_index());
    let whole = read(&mut Session::new(m.clone(), 128), &toks, 128);
    for given in [PICKED - 1, PICKED, PICKED + 1] {
        let mut s = Session::new(m.clone(), 128);
        let mut scores = read(&mut s, &toks[..given], 128);
        scores.extend(read(&mut s, &toks[given..], 1));
        let gap = largest_gap(&whole, &scores);
        assert!(gap < SAME, "after {given} tokens: {gap}");
    }
}

/// Only the layers with ordinary attention take memory for each token, and only the others take some for a session.
#[test]
fn memory_is_counted() {
    let m = load(&nemochonk());
    // Layers 2 and 4 with a key and a value of 32 values, and 16 values for the index. In 16 bits.
    assert_eq!(m.kv_bytes_per_token(), 2 * (2 * 32 + 16) * 2);
    // Layers 0, 1, 3 and 5 with two heads: 3 tokens for the convolution, and the matrices. In 32 bits and four copies.
    assert_eq!(m.memory_bytes(), 4 * (3 * (256 + 3 * (256 + 128)) + 2 * 64 * 128) * 4 * 4);
}

#[test]
fn what_is_not_supported_is_an_error() {
    let fails = |code: Code, says: &str, change: &dyn Fn(&mut Gguf)| {
        let mut g = nemochonk();
        change(&mut g);
        let e = try_load(&g).err().unwrap_or_else(|| panic!("loads in spite of {says}"));
        assert!(e.code == code && e.to_string().contains(says), "{says}: {e}");
    };
    let set = |key: &'static str, v: Meta| move |g: &mut Gguf| g.set(&format!("nemochonk.{key}"), v.clone());
    for (key, v) in [
        ("ssm.conv_kernel", 3),
        ("ssm.state_size", 64),
        ("ssm.time_step_rank", 4),
        ("ssm.inner_size", 256),
        ("hyper_connection.count", 4),
        ("expert_shared_count", 2),
        ("expert_gating_func", 1),
        ("attention.value_length", 16),
        ("nextn_predict_layers", 2),
    ] {
        fails(Code::UnsupportedArch, key, &set(key, Meta::U32(v)));
    }
    fails(Code::UnsupportedArch, "head_count_kv", &set("attention.head_count_kv", Meta::I32s(vec![0, 0, 2, 0, 1, 0, 1])));
    fails(Code::UnsupportedArch, "router_bias_space", &set("router_bias_space", Meta::Str("other".into())));
    fails(Code::UnsupportedArch, "nemochonk.rope.scaling.type", &set("rope.scaling.type", Meta::Str("linear".into())));
    fails(Code::UnsupportedArch, "attention.indexer.types", &set("attention.indexer.types", Meta::U32(1)));
    for name in ["blk.0.ffn_gate.weight", "blk.0.attn_q.bias", "blk.1.ffn_up.weight", "blk.2.ssm_a.weight", "blk.7.attn_norm.weight"] {
        let tensor = Tensor { name: name.into(), dims: vec![EMBD], data: vec![1.0; EMBD] };
        fails(Code::UnsupportedArch, name, &|g| g.tensors.push(tensor.clone()));
    }
    for key in [
        "attention.indexer.top_k",
        "attention.head_count_kv",
        "attention.value_length",
        "expert_count",
        "expert_weights_norm",
        "expert_weights_scale",
        "expert_feed_forward_length",
        "expert_gating_func",
        "moe_latent_size",
        "router_bias_space",
        "ssm.group_count",
        "ssm.state_size",
        "attention.layer_norm_rms_epsilon",
        "attention.layer_norm_epsilon",
        "attention.indexer.head_count",
        "attention.indexer.key_length",
    ] {
        fails(Code::GgufCorrupt, key, &|g| g.remove(&format!("nemochonk.{key}")));
    }
    for key in [
        "embedding_length",
        "block_count",
        "context_length",
        "attention.key_length",
        "attention.indexer.top_k",
        "expert_count",
        "expert_feed_forward_length",
        "feed_forward_length",
        "moe_latent_size",
        "ssm.group_count",
    ] {
        fails(Code::GgufCorrupt, key, &set(key, Meta::U32(u32::MAX)));
    }
    fails(Code::GgufCorrupt, "3 entries for 7", &set("feed_forward_length", Meta::I32s(vec![96; 3])));
    fails(Code::GgufCorrupt, "expert_used_count", &set("expert_used_count", Meta::U32(8)));
    fails(Code::GgufCorrupt, "expert_used_count", &set("expert_used_count", Meta::U32(0)));
    fails(Code::GgufCorrupt, "top_k", &set("attention.indexer.top_k", Meta::U32(0)));
    fails(Code::GgufCorrupt, "decay_min", &set("ssm.decay_min", Meta::F32(f32::NAN)));
    fails(Code::GgufCorrupt, "head_count_kv", &set("attention.head_count_kv", Meta::I32s(vec![-1; 7])));
    // Every weight that something is computed with has to be there.
    for t in nemochonk().tensors.iter().filter(|t| !t.name.starts_with("blk.6.")) {
        fails(Code::MissingTensor, &t.name, &|g| g.remove(&t.name));
    }
}
