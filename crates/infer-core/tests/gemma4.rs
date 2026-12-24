//! Gemma 4 on small models with made-up weights, compared with answers recorded from llama.cpp.

mod common;

use common::compare::{divergence, largest_gap, load, prompt, read, try_load, LIMIT, SAME};
use common::gemma4::{gemma4, gemma4_plain, EMBD, HEAD_DIMS};
use common::{Gguf, Meta, Tensor};
use infer_core::model::{KvType, Session};
use infer_core::Code;
use std::path::PathBuf;

type Named = (&'static str, fn() -> Gguf);
const ALL: [Named; 2] = [("gemma4", gemma4), ("gemma4_plain", gemma4_plain)];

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
    let all: serde_json::Value = serde_json::from_str(include_str!("data/gemma4.json")).unwrap();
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
    let tok = &load(&gemma4()).tok;
    let texts = recorded("gemma4")["texts"].clone();
    assert_eq!(texts.as_array().unwrap().len(), 6);
    for t in texts.as_array().unwrap() {
        let text = t[0].as_str().unwrap();
        let ids = tok.encode(text, true, true);
        assert_eq!(serde_json::json!(ids), t[1], "{text:?}");
        // The sign that stands for a space can't be told from one afterwards.
        assert_eq!(tok.decode(&ids[1..], true), text.replace('\u{2581}', " "));
    }
}

/// Written by the user, a marker of the format is plain text, but one that the file calls user defined stays a token.
#[test]
fn markers_in_plain_text() {
    let tok = &load(&gemma4()).tok;
    let [turn, call] = ["<|turn>", "<|tool_call>"].map(|t| tok.token_id(t).unwrap());
    let ids = tok.encode("<|turn>a<|tool_call>", false, false);
    assert!(!ids.contains(&turn) && ids.ends_with(&[call]), "{ids:?}");
    assert_eq!(tok.decode(&ids, false), "<|turn>a<|tool_call>");
    assert_eq!(tok.decode(&[turn, call], false), "<|tool_call>");
    assert!(tok.is_eog(tok.token_id("<turn|>").unwrap()) && !tok.is_eog(tok.token_id("</s>").unwrap()));
}

/// Shows that the comparison notices each part: with another value, the answers are far off.
#[test]
fn every_part_counts() {
    let far = |name: &str, what: &str, change: &dyn Fn(&mut Gguf)| {
        let mut g = ALL.iter().find(|m| m.0 == name).unwrap().1();
        change(&mut g);
        let kl = divergence(&load(&g), &recorded(name));
        println!("{kl:>9.5}  {name}, {what}");
        assert!(kl > 30.0 * LIMIT, "{name}, {what}: {kl}");
    };
    for (key, v) in [
        ("rope.freq_base", 1e4),
        ("rope.freq_base_swa", 1e4),
        ("final_logit_softcapping", 30.0),
        ("attention.layer_norm_rms_epsilon", 1e-6),
    ] {
        far("gemma4", key, &|g| g.set(&format!("gemma4.{key}"), Meta::F32(v)));
    }
    far("gemma4_plain", "another soft cap than the usual one", &|g| g.set("gemma4.final_logit_softcapping", Meta::F32(1e6)));
    for (name, _) in ALL {
        for tokens in [19, 21] {
            far(name, &format!("a window of {tokens}"), &|g| g.set("gemma4.attention.sliding_window", Meta::U32(tokens)));
        }
        far(name, "turns on the whole head", &|g| g.set("gemma4.rope.dimension_count_swa", Meta::U32(HEAD_DIMS[0] as u32)));
        far(name, "turns of all pairs", &|g| g.tensor("rope_freqs.weight").data.fill(1.0));
    }
    let mut names: Vec<String> = gemma4().tensors.iter().map(|t| t.name.clone()).collect();
    // One layer of each kind: local or not, with keys and values of its own or without.
    names.retain(|n| n != "rope_freqs.weight" && !["blk.2.", "blk.3.", "blk.4.", "blk.7."].iter().any(|l| n.starts_with(l)));
    for of in names {
        // Reversing a tensor keeps its size and spoils its meaning.
        far("gemma4", &of, &|g| match &mut g.tensor(&of).data[..] {
            [one] => *one *= 1.5,
            many => many.reverse(),
        });
    }
}

#[test]
fn pieces_and_cuts_give_the_same_answers() {
    for (name, g) in ALL {
        let m = load(&g());
        let toks = prompt(&recorded(name));
        let vocab = m.hp.n_vocab;
        let want = read(&mut Session::new(m.clone(), 128), &toks, 1);
        for size in [7, 64, 128] {
            let gap = largest_gap(&want, &read(&mut Session::new(m.clone(), 128), &toks, size));
            assert!(gap < SAME, "{name} in pieces of {size}: {gap}");
            // The last layers then compute the last token of a piece only.
            let mut s = Session::new(m.clone(), 128);
            for (i, piece) in toks.chunks(size).enumerate() {
                let last = s.forward(piece, false).unwrap();
                let at = (i * size + piece.len() - 1) * vocab;
                let gap = largest_gap(&want[at..at + vocab], &last);
                assert!(gap < SAME, "{name}, last of piece {i} of {size}: {gap}");
            }
        }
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
        assert!(cache > 0.0 && cache < 0.01 && weights > 0.0 && weights < 0.01, "{name}: {cache} {weights}");
    }
}

/// Some files hold keys and values for the layers that read those of others.
#[test]
fn unused_keys_and_values_change_nothing() {
    let toks = prompt(&recorded("gemma4"));
    let scores = |g: &Gguf| read(&mut Session::new(load(g), 128), &toks, 64);
    let mut g = gemma4();
    for (name, dims) in [("attn_k", vec![EMBD, 64]), ("attn_v", vec![EMBD, 64]), ("attn_k_norm", vec![HEAD_DIMS[0]])] {
        let data = vec![3.0; dims.iter().product()];
        g.tensors.push(Tensor { name: format!("blk.5.{name}.weight"), dims, data });
    }
    assert_eq!(scores(&g), scores(&gemma4()));
}

/// Only the layers with keys and values of their own take memory for each token.
#[test]
fn shared_keys_and_values_take_no_memory() {
    // Layers 0, 2 and 3 with 2 heads of 32 values, and 1 and 4 with 1 head of 64, all in 16 bits.
    assert_eq!(load(&gemma4()).kv_bytes_per_token(), 5 * 64 * 2 * 2);
    let table = gemma4().tensor("per_layer_token_embd.weight").data.len() * 4;
    assert_eq!(load(&gemma4()).bytes_read_as_needed(), table as u64);
}

#[test]
fn what_is_not_supported_is_an_error() {
    let fails = |code: Code, says: &str, change: &dyn Fn(&mut Gguf)| {
        let mut g = gemma4();
        change(&mut g);
        let e = try_load(&g).err().unwrap_or_else(|| panic!("loads in spite of {says}"));
        assert!(e.code == code && e.to_string().contains(says), "{says}: {e}");
    };
    let set = |key: &'static str, v: Meta| move |g: &mut Gguf| g.set(&format!("gemma4.{key}"), v.clone());
    let add =
        |name: &'static str, n: usize| move |g: &mut Gguf| g.tensors.push(Tensor { name: name.into(), dims: vec![n], data: vec![1.0; n] });
    fails(Code::UnsupportedArch, "mixture of experts", &set("expert_count", Meta::U32(4)));
    fails(Code::UnsupportedArch, "guess ahead", &set("nextn_predict_layers", Meta::U32(1)));
    fails(Code::UnsupportedArch, "later tokens", &set("attention.causal", Meta::Bool(false)));
    fails(Code::UnsupportedArch, "rope scaling", &set("rope.scaling.type", Meta::Str("yarn".into())));
    fails(Code::UnsupportedArch, "different lengths", &set("attention.value_length_swa", Meta::U32(16)));
    fails(Code::UnsupportedArch, "gemma4.attn_logit_softcapping", &set("attn_logit_softcapping", Meta::F32(50.0)));
    fails(Code::UnsupportedArch, "blk.0.ffn_gate_inp.weight", &add("blk.0.ffn_gate_inp.weight", EMBD));
    fails(Code::UnsupportedArch, "blk.2.attn_q.scale", &add("blk.2.attn_q.scale", 1));
    fails(Code::UnsupportedArch, "blk.8.attn_norm.weight", &add("blk.8.attn_norm.weight", EMBD));
    fails(Code::UnsupportedArch, "blk.0.inp_gate.weight", &|g| {
        g.set("gemma4.embedding_length_per_layer_input", Meta::U32(0));
        g.tensors.retain(|t| !t.name.starts_with("per_layer"));
    });
    // Layer 3 is local, so a local layer after 3 of its own would read the cache of layer 1, which is not.
    fails(Code::GgufCorrupt, "another kind", &set("attention.shared_kv_layers", Meta::U32(5)));
    fails(Code::GgufCorrupt, "8 layers share", &set("attention.shared_kv_layers", Meta::U32(7)));
    fails(Code::GgufCorrupt, "share the keys", &set("attention.shared_kv_layers", Meta::U32(u32::MAX)));
    fails(Code::GgufCorrupt, "sliding_window_pattern", &set("attention.sliding_window_pattern", Meta::Bools(vec![true; 7])));
    fails(Code::GgufCorrupt, "sliding_window is 0", &set("attention.sliding_window", Meta::U32(0)));
    fails(Code::GgufCorrupt, "head_count is 0", &set("attention.head_count", Meta::U32(0)));
    fails(Code::GgufCorrupt, "3 entries", &set("feed_forward_length", Meta::I32s(vec![96; 3])));
    fails(Code::GgufCorrupt, "head_count_kv", &set("attention.head_count_kv", Meta::I32s(vec![-1; 8])));
    fails(Code::GgufCorrupt, "rope dimension count", &set("rope.dimension_count_swa", Meta::U32(33)));
    for name in ["rope_freqs.weight", "blk.4.attn_k.weight", "blk.0.attn_q_norm.weight", "per_layer_proj_norm.weight", "blk.7.proj.weight"]
    {
        fails(Code::MissingTensor, name, &|g| g.remove(name));
    }
}
