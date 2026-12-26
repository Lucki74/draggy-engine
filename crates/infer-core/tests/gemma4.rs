//! Gemma 4 on small models with made-up weights, compared with answers recorded from llama.cpp.

mod common;

use common::compare::{divergence, largest_gap, load, prompt, read, try_load, LIMIT, SAME};
use common::gemma4::{gemma4, gemma4_plain, EMBD, HEAD_DIMS};
use common::{Gguf, Meta, Tensor};
use infer_core::generate::generate;
use infer_core::model::{KvType, Model, Session};
use infer_core::sampler::{Sampler, SamplerParams};
use infer_core::Code;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;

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

/// Tokens that the caches of the layers with a window hold in the small models, whose window has 20.
const KEPT: usize = 576;

/// A text of `n` tokens that doesn't repeat.
fn long(n: usize) -> Vec<u32> {
    let mut seed = 1u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        5 + (seed >> 16) % 300
    };
    (0..n).map(|_| next()).collect()
}

/// A session with short caches and one that holds everything do the same steps.
struct Both {
    ring: Session,
    whole: Session,
}

impl Both {
    fn new(m: &Arc<Model>) -> Both {
        Both { ring: Session::new(m.clone(), 3000), whole: Session::whole(m.clone(), 3000) }
    }

    fn read(&mut self, toks: &[u32], all: bool) {
        let at = self.ring.len();
        let [a, b] = [&mut self.ring, &mut self.whole].map(|s| s.forward(toks, all).unwrap());
        assert!(a.iter().map(|v| v.to_bits()).eq(b.iter().map(|v| v.to_bits())), "{} tokens from {at} on", toks.len());
    }

    /// Cuts both, the second where the first can go on.
    fn cut(&mut self, n: usize) -> usize {
        let left = self.ring.truncate(n);
        assert_eq!(self.whole.truncate(left), left);
        left
    }
}

#[test]
fn short_caches_change_no_bit_of_a_long_text() {
    for (name, g) in ALL {
        let m = load(&g());
        let toks = long(2600);
        let mut s = Both::new(&m);
        let read = |s: &mut Both, sizes: &[usize]| {
            for n in sizes {
                let at = s.ring.len();
                s.read(&toks[at..at + n], n % 2 == 1);
            }
        };
        read(&mut s, &[256, 256, 100, 1, 1, 40, 256, 557, 1, 256, 64, 3]);
        let len = s.ring.len();
        assert!(len > 3 * KEPT, "{name}");
        // The highest position written minus the rows must not be above the cut minus the window.
        let border = len - 1 + 20 - KEPT;
        assert_eq!(s.cut(border + 1), border + 1, "{name}");
        read(&mut s, &[1, 30, 1]);
        assert_eq!(s.cut(border), border, "{name}: nothing before it was lost since");
        read(&mut s, &[1, 200, 256, 1]);
        s.ring.checkpoint();
        let mark = s.ring.len() - 16;
        read(&mut s, &[256, 256, 256, 1]);
        // Too far back for the caches, but not for the copy.
        let border = s.ring.len() - 1 + 20 - KEPT;
        assert_eq!(s.cut(border - 1), mark, "{name}");
        read(&mut s, &[1, 77, 256, 256, 256]);
        assert_eq!(s.cut(mark), mark, "{name}: the copy can be used again");
        read(&mut s, &[256, 1]);
        assert_eq!(s.cut(mark - 600), 0, "{name}: before all copies");
        read(&mut s, &[256, 256, 256, 5]);
    }
}

#[test]
fn a_run_that_was_stopped_has_taken_its_places() {
    let m = load(&gemma4());
    let toks = long(2600);
    let mut s = Both::new(&m);
    for part in toks[..1024].chunks(256) {
        s.read(part, false);
    }
    s.ring.cancel.store(true, Ordering::Relaxed);
    assert_eq!(s.ring.forward(&toks[1024..1280], false).unwrap_err().code, Code::Cancelled);
    s.ring.cancel.store(false, Ordering::Relaxed);
    assert_eq!(s.ring.len(), 1024);
    // The stopped run would have ended at 1280.
    let border = 1280 - 1 + 20 - KEPT;
    s.read(&toks[1024..1030], true);
    assert_eq!(s.cut(border), border);
    s.read(&toks[border..border + 9], true);
    assert_eq!(s.cut(border - 1), 0);
}

#[test]
fn a_batch_that_is_too_long_is_an_error() {
    let m = load(&gemma4());
    let toks = long(2600);
    let mut s = Session::new(m.clone(), 3000);
    let most = KEPT + 1 - 20;
    assert_eq!(s.forward(&toks[..most + 1], false).unwrap_err().code, Code::OutOfMemory);
    assert!(s.is_empty() && s.forward(&toks[..most], false).is_ok());
    assert!(Session::whole(m, 3000).forward(&toks, false).is_ok());
}

/// The server has one session for all chats, so each cuts the text back to what it shares with the last one.
#[test]
fn two_chats_with_the_same_start_take_turns() {
    let m = load(&gemma4());
    let toks = long(2600);
    let first: Vec<u32> = toks[..1700].to_vec();
    // The other chat shares 900 tokens with it.
    let other: Vec<u32> = [&toks[..900], &toks[1800..2500]].concat();
    let longer: Vec<u32> = [&first[..], &toks[2000..2100]].concat();
    let answer = |s: &mut Session, prompt: &[u32]| {
        let mut out = Vec::new();
        let stats = generate(s, prompt, &mut Sampler::new(SamplerParams::greedy()), 12, |id| {
            out.push(id);
            true
        });
        (out, stats.unwrap().reused_tokens)
    };
    let fresh = |prompt: &[u32]| answer(&mut Session::new(m.clone(), 3000), prompt).0;
    let mut s = Session::new(m.clone(), 3000);
    assert_eq!(answer(&mut s, &first), (fresh(&first), 0));
    assert_eq!(answer(&mut s, &longer), (fresh(&longer), 1700), "the same chat goes on");
    assert_eq!(answer(&mut s, &other), (fresh(&other), 0), "the window at 900 is gone");
    assert_eq!(answer(&mut s, &other[..1590]), (fresh(&other[..1590]), 1589), "a little shorter");
    assert_eq!(answer(&mut s, &first), (fresh(&first), 0));
}

#[test]
fn a_quantized_cache_wraps_too() {
    let toks = long(1500);
    let g = gemma4();
    let m = load(&g);
    let vocab = m.hp.n_vocab;
    let scores = |mut s: Session| toks.chunks(250).flat_map(|t| s.forward(t, true).unwrap()).collect::<Vec<_>>();
    let gap = apart(&scores(Session::with_kv(m.clone(), 3000, KvType::Q8_0)), &scores(Session::whole(m, 3000)), vocab);
    assert!(gap > 0.0 && gap < 0.01, "{gap}");
}

/// Only the layers with keys and values of their own take memory. With a window, that has nothing to do with the length.
#[test]
fn the_plan_knows_what_the_caches_take() {
    // Layers 0, 2 and 3 have a window and 2 heads of 32 values, and 1 and 4 have 1 head of 64, all in 16 bits.
    let m = load(&gemma4());
    let row = 64 * 2 * 2;
    assert_eq!(m.kv_bytes_per_token(), 2 * row);
    // The caches and two copies of the window, which can touch two blocks of 64.
    assert_eq!(m.memory_bytes(), 3 * row * (KEPT + 2 * 2 * 64) as u64);
    // A text that never gets longer than that is kept as a whole.
    let mut g = gemma4();
    g.set("gemma4.context_length", Meta::U32(KEPT as u32 + 2 * 2 * 64));
    let m = load(&g);
    assert_eq!((m.kv_bytes_per_token(), m.memory_bytes()), (5 * row, 0));
    g.set("gemma4.context_length", Meta::U32(KEPT as u32 + 2 * 2 * 64 + 1));
    assert_eq!(load(&g).kv_bytes_per_token(), 2 * row);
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
