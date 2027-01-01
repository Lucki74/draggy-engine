//! The `qwen35`, `qwen35moe` and `qwen4exp` model types on small models with made-up weights, compared with answers
//! recorded from llama.cpp.

mod common;

use common::compare::largest_gap;
use common::*;
use infer_core::accel::Accel;
use infer_core::generate::generate_with;
use infer_core::graph::LoadError;
use infer_core::model::{KvType, Model, Session};
use infer_core::quant::{dequantize_row, GgmlType};
use infer_core::sampler::{Sampler, SamplerParams};
use infer_core::template::Message;
use infer_core::{Code, Error};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

type Named = (&'static str, fn() -> Sizes);
const ALL: [Named; 6] = [
    ("split", split),
    ("joined", joined),
    ("experts", experts),
    ("joined_experts", joined_experts),
    ("sparse", sparse),
    ("joined_sparse", joined_sparse),
];

/// Writes the models for `scripts/record-llama.py` and for comparisons by hand.
#[test]
#[ignore = "writes files to the folder in DRAGGY_WRITE_MODELS"]
fn write_models() {
    let dir = PathBuf::from(std::env::var("DRAGGY_WRITE_MODELS").expect("DRAGGY_WRITE_MODELS names a folder"));
    let wide: [Named; 3] = [("wide", wide), ("wide_experts", wide_experts), ("wide_sparse", wide_sparse)];
    for (name, s) in ALL.into_iter().chain(wide) {
        std::fs::write(dir.join(format!("{name}.gguf")), model(&s()).bytes()).unwrap();
    }
}

/// Loads a model through a file, as `Model` takes nothing else.
fn open(bytes: &[u8], acc: Option<Arc<dyn Accel>>) -> Result<Model, Error> {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let name = format!("draggy-qwen35-{}-{}.gguf", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed));
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, bytes).unwrap();
    let m = Model::load_with(&path, acc);
    // Windows can't remove a file that is mapped, so there it stays until the system cleans up.
    let _ = std::fs::remove_file(&path);
    m
}

fn load(g: &Gguf) -> Arc<Model> {
    Arc::new(open(&g.bytes(), None).expect("the model loads"))
}

fn recorded(name: &str) -> serde_json::Value {
    let all: serde_json::Value = serde_json::from_str(include_str!("data/qwen35.json")).unwrap();
    all[name].clone()
}

fn ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect()
}

/// Most divergence from llama.cpp. Measured were 0.000001, and 0.00065 with 8-bit weights.
const LIMIT_F32: f64 = 1e-5;
const LIMIT_Q8: f64 = 2e-3;

/// Mean KL divergence from llama.cpp over the recorded lengths of the prompt.
fn divergence(m: &Arc<Model>, want: &serde_json::Value) -> f64 {
    let prompt = ids(&want["prompt"]);
    let rows = want["scores"].as_array().unwrap();
    let one = |row: &serde_json::Value| {
        let theirs: Vec<f64> = row[1].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let ours = Session::new(m.clone(), 128).forward(&prompt[..row[0].as_u64().unwrap() as usize], false).unwrap();
        let sum: f64 = ours.iter().map(|v| (*v as f64).exp()).sum();
        theirs.iter().zip(&ours).map(|(p, q)| p.exp() * (p - (*q as f64 - sum.ln()))).sum::<f64>()
    };
    rows.iter().map(one).sum::<f64>() / rows.len() as f64
}

#[test]
fn answers_match_llama_cpp() {
    for (name, s) in ALL {
        let s = s();
        let most = if s.q8 { LIMIT_Q8 } else { LIMIT_F32 };
        let kl = divergence(&load(&model(&s)), &recorded(name));
        println!("{name}: {kl:.7}");
        assert!(kl.abs() < most, "{name}: {kl}");
    }
}

#[test]
fn tokens_match_llama_cpp() {
    let m = load(&model(&split()));
    for t in recorded("split")["texts"].as_array().unwrap() {
        let text = t[0].as_str().unwrap();
        assert_eq!(m.tok.encode(text, true, true), ids(&t[1]), "{text:?}");
    }
}

/// "an" is in the vocabulary, but no merge makes it. llama.cpp gives it as one token in Qwen4 only.
#[test]
fn a_word_of_the_vocabulary_needs_no_merge_in_qwen4() {
    let without = |s: Sizes| {
        let mut g = model(&s);
        let merges = g.meta.iter_mut().find(|(k, _)| k == "tokenizer.ggml.merges");
        let Some((_, Meta::Strs(merges))) = merges else { panic!("no merges") };
        let an = merges.iter().position(|m| m == "a n").unwrap();
        merges[an] = "o n".into();
        load(&g).tok.encode("an on", false, false)
    };
    assert_eq!(without(sparse()), [261, 32, 262]);
    assert_eq!(without(split()), [97, 110, 32, 262]);
}

/// Shows that the comparison notices each part of the computation: without it, the answers are far off.
#[test]
fn every_part_counts() {
    type Change = fn(&mut Gguf);
    let changes: [(&str, Change); 12] = [
        ("the convolution sees only the current token", |g| {
            g.tensor("blk.0.ssm_conv1d.weight").data.chunks_mut(4).for_each(|w| w[..3].fill(0.0))
        }),
        ("the convolution is reversed", |g| g.tensor("blk.0.ssm_conv1d.weight").data.chunks_mut(4).for_each(|w| w.reverse())),
        ("the memory never fades", |g| g.tensor("blk.0.ssm_a").data.fill(0.0)),
        ("the memory fades without its bias", |g| g.tensor("blk.0.ssm_dt.bias").data.fill(0.0)),
        ("all tokens fade the memory alike", |g| g.tensor("blk.0.ssm_alpha.weight").data.fill(0.0)),
        ("all tokens write alike", |g| g.tensor("blk.0.ssm_beta.weight").data.fill(0.0)),
        ("no norm on what is read", |g| g.tensor("blk.0.ssm_norm.weight").data.fill(1.0)),
        ("the output gate is a constant", |g| g.tensor("blk.0.attn_gate.weight").data.fill(0.01)),
        ("value heads in another order", |g| g.tensor("blk.0.attn_qkv.weight").data[64 * 64..].rotate_left(16 * 64)),
        ("full attention without its gate", |g| {
            // Each head has 32 rows of queries and then 32 of gates.
            g.tensor("blk.1.attn_q.weight").data.chunks_mut(64 * 64).for_each(|h| h[32 * 64..].fill(0.0))
        }),
        ("the still section turns", |g| g.set("qwen35.rope.dimension_sections", Meta::I32s(vec![3, 3, 2, 0]))),
        ("other rotary frequencies", |g| g.set("qwen35.rope.freq_base", Meta::F32(1000.0))),
    ];
    // Six experts with matrices of 64 x 40.
    let of_experts: [(&str, Change); 7] = [
        ("fewer experts per token", |g| g.set("qwen35moe.expert_used_count", Meta::U32(1))),
        ("more experts per token", |g| g.set("qwen35moe.expert_used_count", Meta::U32(3))),
        ("routes to other experts", |g| g.tensor("blk.1.ffn_gate_inp.weight").data.rotate_left(64)),
        ("gates of other experts", |g| g.tensor("blk.1.ffn_gate_exps.weight").data.rotate_left(64 * 40)),
        ("experts that open and close by the wrong matrix", |g| {
            let gate = g.tensor("blk.1.ffn_gate_exps.weight").data.clone();
            let up = std::mem::replace(&mut g.tensor("blk.1.ffn_up_exps.weight").data, gate);
            g.tensor("blk.1.ffn_gate_exps.weight").data = up;
        }),
        ("no shared expert", |g| g.tensor("blk.1.ffn_down_shexp.weight").data.fill(0.0)),
        ("the gate of the shared expert is a constant", |g| g.tensor("blk.1.ffn_gate_inp_shexp.weight").data.fill(0.0)),
    ];
    // Layer 1 has the index, with blocks of 4 tokens, and layer 2 the n-gram table. There are 4 streams of 64.
    let of_qwen4: [(&str, Change); 22] = [
        ("the blocks add alike to all streams", |g| g.tensor("blk.1.hc_attn_inject.weight").data.fill(0.0)),
        ("streams in another order", |g| g.tensor("blk.1.hc_ffn_down.weight").data.chunks_mut(256).for_each(|w| w.rotate_left(64))),
        ("the gates of the streams are constants", |g| g.tensor("blk.1.hc_attn_up.weight").data.fill(0.0)),
        ("no scales on the streams", |g| g.tensor("blk.1.hc_ffn_norm.weight").data.fill(1.0)),
        ("the last mix has no gates", |g| g.tensor("output_hc_up.weight").data.fill(0.0)),
        ("the last mix has no scales", |g| g.tensor("output_hc_norm.weight").data.fill(1.0)),
        ("other factors for the n-grams", |g| g.set("qwen4exp.ple.layer_multipliers", Meta::U64s(vec![23703573157769, 20109073645365, 3]))),
        ("no end of text in the n-grams", |g| g.set("qwen4exp.ple.eos_token_id", Meta::U32(3))),
        ("rows of other heads", |g| g.set("qwen4exp.ple.head_offsets", Meta::U64s(vec![67, 0, 128, 199]))),
        ("a scale for the table", |g| g.tensors.push(Tensor { name: "per_layer_token_embd.scale".into(), dims: vec![1], data: vec![0.5] })),
        ("no keys for the n-grams", |g| g.tensor("blk.2.ple_norm_key.weight").data.fill(0.0)),
        ("no scales on the queries for the n-grams", |g| g.tensor("blk.2.ple_norm_query.weight").data.fill(1.0)),
        ("the convolution over n-grams sees only the current one", |g| {
            g.tensor("blk.2.ple_conv1d.weight").data.chunks_mut(4).for_each(|w| w[..3].fill(0.0))
        }),
        ("the convolution over n-grams is reversed", |g| g.tensor("blk.2.ple_conv1d.weight").data.chunks_mut(4).for_each(|w| w.reverse())),
        ("no scales in the convolution over n-grams", |g| g.tensor("blk.2.ple_norm_conv.weight").data.fill(1.0)),
        ("attention to all tokens", |g| g.set("qwen4exp.attention.indexer.top_k", Meta::U32(4096))),
        ("attention to one block less", |g| g.set("qwen4exp.attention.indexer.top_k", Meta::U32(12))),
        ("smaller blocks", |g| g.set("qwen4exp.attention.compress_ratios", Meta::U32(2))),
        ("queries of the index in another order", |g| g.tensor("blk.1.indexer.q_proj.weight").data.rotate_left(64)),
        ("keys of the index in another order", |g| g.tensor("blk.1.indexer.k_proj.weight").data.rotate_left(64)),
        ("no scales on the queries of the index", |g| g.tensor("blk.1.indexer.q_norm.weight").data.fill(1.0)),
        ("no scales on the keys of the index", |g| g.tensor("blk.1.indexer.k_norm.weight").data.fill(1.0)),
    ];
    let all = [("split", split(), &changes[..]), ("experts", experts(), &of_experts), ("sparse", sparse(), &of_qwen4)];
    for (name, s, changes) in all {
        let want = recorded(name);
        for (what, change) in changes {
            let mut g = model(&s);
            change(&mut g);
            let kl = divergence(&load(&g), &want);
            println!("{kl:>9.5}  {what}");
            assert!(kl > 30.0 * LIMIT_F32, "{what}: {kl}");
        }
    }
}

/// Reads `toks` in pieces of the given sizes, over and over, and returns the scores after each token.
fn read(s: &mut Session, toks: &[u32], sizes: &[usize]) -> Vec<f32> {
    let (mut rows, mut rest) = (Vec::new(), toks);
    for size in sizes.iter().cycle() {
        if rest.is_empty() {
            break;
        }
        let (now, later) = rest.split_at(*size.min(&rest.len()));
        rows.extend(s.forward(now, true).unwrap());
        rest = later;
    }
    rows
}

/// A model for each set of things that a session remembers.
const MEMORIES: [Named; 2] = [("split", split), ("sparse", sparse)];

/// Scores are between about -20 and 20. The same text gave the same bits however it was read, but the kernels may add
/// in another order for one token than for many.
const SAME: f32 = 1e-3;

#[test]
fn pieces_of_any_size_give_the_same_answers() {
    for (name, s) in ALL {
        let m = load(&model(&s()));
        let toks = ids(&recorded(name)["prompt"]);
        let want = read(&mut Session::new(m.clone(), 128), &toks, &[1]);
        // Pieces shorter than the convolution, as long, and longer.
        for sizes in [&[2][..], &[3], &[4], &[5], &[64], &[128], &[1, 7, 2, 30]] {
            let gap = largest_gap(&want, &read(&mut Session::new(m.clone(), 128), &toks, sizes));
            assert!(gap < SAME, "{name} in pieces of {sizes:?}: {gap}");
        }
    }
}

/// The lines that a session writes about its experts while it reads `toks` in pieces of the given sizes, in order.
fn experts_used(m: &Arc<Model>, toks: &[u32], sizes: &[usize]) -> Vec<Vec<usize>> {
    let path = std::env::temp_dir().join(format!("draggy-experts-{}-{}.txt", std::process::id(), sizes[0]));
    let mut s = Session::new(m.clone(), 128);
    s.log_experts(std::fs::File::create(&path).unwrap());
    read(&mut s, toks, sizes);
    drop(s);
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let mut lines: Vec<Vec<usize>> = text.lines().map(|l| l.split(' ').map(|n| n.parse().unwrap()).collect()).collect();
    lines.sort();
    lines
}

#[test]
fn a_session_writes_down_the_experts_it_uses() {
    let s = sparse();
    let m = load(&model(&s));
    let toks = ids(&recorded("sparse")["prompt"]);
    let lines = experts_used(&m, &toks, &[1]);
    let (layers, used, all) = (m.hp.n_layer, m.hp.n_expert_used, m.hp.n_expert);
    assert_eq!(lines.len(), toks.len() * layers);
    for (i, line) in lines.iter().enumerate() {
        assert_eq!(line[..2], [i / layers, i % layers], "each token has a line for each layer");
        let mut experts = line[2..].to_vec();
        experts.sort();
        experts.dedup();
        assert!(experts.len() == used && experts.iter().all(|e| *e < all), "{line:?}");
    }
    assert!((layers..lines.len()).any(|i| lines[i][2..] != lines[i % layers][2..]), "tokens use different experts");
    assert_eq!(experts_used(&m, &toks, &[7, 2, 30]), lines);
}

#[test]
fn a_quantized_cache_changes_little() {
    for (name, s) in MEMORIES {
        let m = load(&model(&s()));
        let toks = ids(&recorded(name)["prompt"]);
        let want = read(&mut Session::new(m.clone(), 128), &toks, &[64]);
        let got = read(&mut Session::with_kv(m, 128, KvType::Q8_0), &toks, &[64]);
        let vocab = want.len() / toks.len();
        let mut gaps: Vec<f32> = want.chunks(vocab).zip(got.chunks(vocab)).map(|(a, b)| largest_gap(a, b)).collect();
        // A few tokens get another expert, whose answers are quite different.
        gaps.sort_by(f32::total_cmp);
        let most = gaps[gaps.len() * 9 / 10];
        assert!(most > 0.0 && most < 0.3, "{name}: {gaps:?}");
    }
}

#[test]
fn a_cut_never_leaves_the_memory_of_dropped_tokens() {
    for (name, s) in MEMORIES {
        let m = load(&model(&s()));
        let toks = ids(&recorded(name)["prompt"]);
        let mut s = Session::new(m.clone(), 128);
        assert!(!s.cuts_ends());
        for (upto, n) in [(10, 10), (20, 20), (30, 30)] {
            s.forward(&toks[s.len()..upto], false).unwrap();
            s.checkpoint();
            assert_eq!(s.len(), n);
        }
        s.forward(&toks[30..50], false).unwrap();
        assert_eq!(s.truncate(60), 50, "a cut after the end drops nothing");
        // Only the latest two positions are kept, 20 and 30.
        for (cut, left) in [(45, 30), (29, 20), (19, 0)] {
            assert_eq!(s.truncate(cut), left);
            assert_eq!(s.tokens, toks[..left]);
            // Other tokens than before, so that a memory of the old ones would show.
            let other = &toks[50..60];
            let got = s.forward(other, false).unwrap();
            let mut fresh = Session::new(m.clone(), 128);
            let want = fresh.forward(&[&toks[..left], other].concat(), false).unwrap();
            assert!(largest_gap(&want, &got) < SAME, "after a cut to {cut}");
        }
    }
}

#[test]
fn another_prompt_reuses_only_what_is_equal() {
    for (name, s) in MEMORIES {
        let m = load(&model(&s()));
        let toks = ids(&recorded(name)["prompt"]);
        let mut s = Session::new(m.clone(), 128);
        s.forward(&toks[..40], false).unwrap();
        s.checkpoint();
        s.forward(&toks[40..60], false).unwrap();
        let mut changed = toks[..70].to_vec();
        changed[50] += 1;
        assert_eq!(s.reuse_prefix(&toks[..70]), 60, "a prompt that goes on from here needs no cut");
        assert_eq!(s.reuse_prefix(&changed), 40);
        changed[10] += 1;
        assert_eq!(s.reuse_prefix(&changed), 0);
        let got = s.forward(&changed, false).unwrap();
        assert!(largest_gap(&Session::new(m, 128).forward(&changed, false).unwrap(), &got) < SAME);
    }
}

fn answer(s: &mut Session, prompt: &[u32], draft: usize) -> (Vec<u32>, usize) {
    let mut out = Vec::new();
    let mut sampler = Sampler::new(SamplerParams::greedy());
    let stats = generate_with(s, prompt, &mut sampler, 24, draft, |id| {
        out.push(id);
        true
    });
    (out, stats.unwrap().reused_tokens)
}

#[test]
fn a_chat_goes_on_from_the_last_prompt() {
    for (_, s) in MEMORIES {
        let m = load(&model(&s()));
        let render = |chat: &[Message]| {
            let text = m.template.as_ref().unwrap().render(chat, true, None).unwrap();
            m.tok.encode(&text, true, true)
        };
        let mut chat = vec![Message::new("user", "Why does the cat sit on the mat in the rain?")];
        let mut s = Session::new(m.clone(), 512);
        let mut before = 0;
        for turn in 0..3 {
            let prompt = render(&chat);
            let (got, reused) = answer(&mut s, &prompt, 0);
            assert_eq!(got, answer(&mut Session::new(m.clone(), 512), &prompt, 0).0, "turn {turn}");
            // The template leaves the empty reasoning out of old answers, so the end of the last prompt is read again.
            assert_eq!(reused, before, "turn {turn}");
            before = prompt.len() - 16;
            chat.push(Message::new("assistant", "It is the hen that sat there."));
            chat.push(Message::new("user", "And then?"));
        }
    }
}

#[test]
fn drafting_changes_nothing() {
    for (_, s) in MEMORIES {
        let m = load(&model(&s()));
        // The same words again and again invite guesses.
        let prompt = m.tok.encode(&"the hen in the tin ".repeat(8), true, true);
        let plain = answer(&mut Session::new(m.clone(), 512), &prompt, 0);
        assert_eq!(plain, answer(&mut Session::new(m, 512), &prompt, 8));
    }
}

/// A backend that multiplies matrices as a GPU would, and may cancel the run after some products.
#[derive(Default)]
struct Multiplier {
    /// Takes only every second matrix, and fails at every third product.
    unreliable: bool,
    mats: Mutex<Vec<(usize, Vec<f32>)>>,
    products: AtomicUsize,
    cancel: Mutex<Option<(usize, Arc<AtomicBool>)>>,
    asked: AtomicUsize,
}

impl Accel for Multiplier {
    fn name(&self) -> String {
        "test".into()
    }

    fn upload(&self, ty: GgmlType, rows: usize, cols: usize, data: &[u8]) -> Option<u64> {
        if self.unreliable && self.asked.fetch_add(1, Ordering::Relaxed) % 2 == 1 {
            return None;
        }
        let mut all = vec![0f32; rows * cols];
        dequantize_row(ty, data, &mut all);
        let mut mats = self.mats.lock().unwrap();
        mats.push((cols, all));
        Some(mats.len() as u64 - 1)
    }

    fn matmul(&self, id: u64, row0: usize, rows: usize, x: &[f32], n: usize, out: &mut [f32]) -> bool {
        let count = self.products.fetch_add(1, Ordering::Relaxed);
        if let Some((_, cancel)) = self.cancel.lock().unwrap().as_ref().filter(|(at, _)| *at == count) {
            cancel.store(true, Ordering::Relaxed);
        }
        if self.unreliable && count % 3 == 2 {
            return false;
        }
        let mats = self.mats.lock().unwrap();
        let (cols, all) = &mats[id as usize];
        for (x, out) in x[..n * cols].chunks_exact(*cols).zip(out.chunks_exact_mut(rows)) {
            for (row, o) in all.chunks_exact(*cols).skip(row0).zip(out) {
                *o = row.iter().zip(x).map(|(a, b)| a * b).sum();
            }
        }
        true
    }
}

#[test]
fn matrix_products_may_run_elsewhere() {
    for ((name, s), unreliable) in ALL.into_iter().flat_map(|a| [(a, false), (a, true)]) {
        let g = model(&s());
        // The CPU rounds the inputs of a product with 8-bit weights and a backend doesn't, so the CPU gets the same
        // weights in a file without 8-bit types. Products that may run on either side have no such stand-in.
        if unreliable && g.q8 {
            continue;
        }
        let toks = ids(&recorded(name)["prompt"]);
        let want = Session::new(load(&g.unpacked()), 128).forward(&toks, true).unwrap();
        let acc = Arc::new(Multiplier { unreliable, ..Multiplier::default() });
        let m = Arc::new(open(&g.bytes(), Some(acc.clone())).unwrap());
        let gap = largest_gap(&want, &Session::new(m, 128).forward(&toks, true).unwrap());
        assert!(gap < SAME, "{name}, unreliable {unreliable}: {gap}");
        assert!(acc.products.load(Ordering::Relaxed) > 0);
    }
}

#[test]
fn a_cancelled_run_leaves_the_memory_alone() {
    for (name, s) in MEMORIES {
        let acc = Arc::new(Multiplier::default());
        let m = Arc::new(open(&model(&s()).bytes(), Some(acc.clone())).unwrap());
        let toks = ids(&recorded(name)["prompt"]);
        let want = Session::new(m.clone(), 128).forward(&toks[..40], false).unwrap();
        let mut s = Session::new(m, 128);
        s.forward(&toks[..20], false).unwrap();
        let mut stopped = 0;
        for after in [0, 6, 9, 20] {
            *acc.cancel.lock().unwrap() = Some((acc.products.load(Ordering::Relaxed) + after, s.cancel.clone()));
            // Other tokens than those that follow.
            stopped += s.forward(&toks[45..60], false).is_err_and(|e| e.code == Code::Cancelled) as usize;
            s.cancel.store(false, Ordering::Relaxed);
            assert_eq!(s.len(), 20);
        }
        assert_eq!(stopped, 4);
        *acc.cancel.lock().unwrap() = None;
        assert!(largest_gap(&want, &s.forward(&toks[20..40], false).unwrap()) < SAME);
    }
}

#[test]
fn whole_token_backends_never_get_what_they_lack() {
    use infer_core::graph::{Decoder, DecoderMixer, GraphDevice, GraphModel};
    struct Inspect;
    impl GraphDevice for Inspect {
        fn load(&self, dec: &Decoder) -> std::result::Result<Arc<dyn GraphModel>, LoadError> {
            let has_shared = dec.layers.iter().any(|l| l.shared.is_some());
            let has_experts = dec.layers.iter().any(|l| l.experts.is_some());
            let has_index = dec.layers.iter().any(|l| matches!(&l.mixer, DecoderMixer::Attention(a) if a.index.is_some()));
            let has_hyper_attn = dec.streams > 1 && dec.layers.iter().any(|l| matches!(&l.mixer, DecoderMixer::Attention(_)));
            Err(LoadError::Unsupported(format!(
                "shared={has_shared} experts={has_experts} index={has_index} hyper_attn={has_hyper_attn} nextn={}",
                dec.nextn_predict_layers
            )))
        }
    }
    let inspect = |s: &Sizes, want: &str| {
        let mut m = open(&model(s).bytes(), None).unwrap();
        let Err(LoadError::Unsupported(info)) = m.use_graph(&Inspect) else { panic!("expected Inspect") };
        assert_eq!(info, want, "{info}");
        m
    };
    for (name, s, want) in [
        ("experts", experts(), "shared=true experts=true index=false hyper_attn=false nextn=1"),
        ("sparse", sparse(), "shared=true experts=true index=true hyper_attn=true nextn=1"),
        ("joined_sparse", joined_sparse(), "shared=false experts=false index=true hyper_attn=true nextn=0"),
    ] {
        let m = inspect(&s, want);
        // It still runs on the CPU.
        let most = if s.q8 { LIMIT_Q8 } else { LIMIT_F32 };
        assert!(divergence(&Arc::new(m), &recorded(name)).abs() < most, "{name}");
    }
    // Only the first layer would have an index, and it has linear attention.
    let mut s = joined_sparse();
    s.qwen4.as_mut().unwrap().ratios = vec![2, 0, 0, 0];
    inspect(&s, "shared=false experts=false index=false hyper_attn=true nextn=0");
}

#[test]
fn only_what_is_needed_takes_memory() {
    let m = load(&model(&split()));
    // Two of five layers have a cache, with 2 heads of 32 keys and 32 values in 16 bits.
    assert_eq!(m.kv_bytes_per_token(), 2 * 2 * 2 * 32 * 2);
    // Three layers remember 3 tokens of 128 channels and 4 heads of 16 x 16, in four copies of 32 bits.
    let linear = 3 * (3 * 128 + 4 * 16 * 16) * 4 * 4;
    assert_eq!(m.memory_bytes(), linear);
    assert_eq!((m.bytes_read_as_needed(), m.bytes_to_load()), (0, m.file_bytes));
    let m = load(&model(&sparse()));
    // One layer has an index with a key of 24 values for each token and each block of 4.
    assert_eq!(m.kv_bytes_per_token(), 2 * 2 * 2 * 32 * 2 + (24 + 24 / 4) * 2);
    // The convolution over n-grams needs 4 streams of 64 for the last 3 x 3 tokens.
    assert_eq!(m.memory_bytes(), linear + 9 * 4 * 64 * 4 * 4);
    // The n-gram table has 275 rows of 16.
    assert_eq!((m.bytes_read_as_needed(), m.bytes_to_load()), (275 * 16 * 4, m.file_bytes - 275 * 16 * 4));
}

#[test]
fn files_from_llama_quantize_load() {
    // It writes four dimensions for each tensor.
    let mut g = model(&split());
    g.tensors.iter_mut().for_each(|t| t.dims.resize(4, 1));
    assert!(divergence(&load(&g), &recorded("split")).abs() < LIMIT_F32);
}

fn refusal(g: &Gguf) -> Error {
    match open(&g.bytes(), None) {
        Ok(_) => panic!("the model loaded"),
        Err(e) => e,
    }
}

#[test]
fn broken_files_are_refused() {
    type Break = fn(&mut Gguf);
    let u32s = |key: &str, v: u32| (format!("qwen35.{key}"), Meta::U32(v));
    for (key, v) in [
        u32s("ssm.conv_kernel", 0),
        u32s("ssm.conv_kernel", u32::MAX),
        u32s("ssm.state_size", 0),
        u32s("ssm.state_size", u32::MAX),
        u32s("ssm.group_count", 3),
        u32s("ssm.inner_size", 63),
        u32s("ssm.time_step_rank", 0),
        u32s("block_count", u32::MAX),
        u32s("rope.dimension_count", 128),
        ("qwen35.attention.recurrent_layers".into(), Meta::Bools(vec![true; 3])),
        ("qwen35.attention.recurrent_layers".into(), Meta::Strs(vec!["yes".into(); 6])),
        ("qwen35.rope.dimension_sections".into(), Meta::I32s(vec![2, 1, 1])),
        ("qwen35.rope.dimension_sections".into(), Meta::I32s(vec![0, 0, 0, 8])),
        ("qwen35.rope.dimension_sections".into(), Meta::I32s(vec![-2, 1, 1, 4])),
    ] {
        let mut g = model(&split());
        g.set(&key, v);
        assert_eq!(refusal(&g).code, Code::GgufCorrupt, "{key}");
    }
    let others: [(&str, Break); 3] = [
        ("an interval of 0", |g| {
            g.remove("qwen35.attention.recurrent_layers");
            g.set("qwen35.full_attention_interval", Meta::U32(0));
        }),
        ("no sections", |g| g.remove("qwen35.rope.dimension_sections")),
        ("a short bias", |g| {
            let t = g.tensor("blk.0.ssm_dt.bias");
            t.dims[0] -= 1;
            t.data.pop();
        }),
    ];
    for (what, change) in others {
        let mut g = model(&split());
        change(&mut g);
        assert_eq!(refusal(&g).code, Code::GgufCorrupt, "{what}");
    }
}

#[test]
fn broken_qwen4_files_are_refused() {
    let set = |key: &str, v: Meta| {
        let mut g = model(&sparse());
        g.set(&format!("qwen4exp.{key}"), v.clone());
        assert_eq!(refusal(&g).code, Code::GgufCorrupt, "{key}");
    };
    for (key, wrong) in [
        ("hyper_connection.count", &[0, 1, 5, u32::MAX][..]),
        ("hyper_connection.low_rank", &[0, 23, u32::MAX]),
        ("attention.indexer.head_count", &[0, 2, u32::MAX]),
        ("attention.indexer.key_length", &[0, 8, 25, u32::MAX]),
        // The budget has to be a number of whole blocks.
        ("attention.indexer.top_k", &[0, 3, 17, u32::MAX]),
        ("attention.compress_ratios", &[1, 3, u32::MAX]),
        ("ple.ngram_size", &[0, 1, 4, 9, u32::MAX]),
        ("ple.heads_per_ngram", &[0, 1, 3, u32::MAX]),
        ("ple.conv_kernel", &[0, 3, u32::MAX]),
        ("embedding_length_per_layer_input", &[0, 15, u32::MAX]),
    ] {
        wrong.iter().for_each(|v| set(key, Meta::U32(*v)));
    }
    set("attention.compress_ratios", Meta::I32s(vec![0, 4, 0, 0, 0]));
    set("attention.compress_ratios", Meta::I32s(vec![0, 4, 0, 0, 2, 0]));
    set("attention.compress_ratios", Meta::I32s(vec![0, -4, 0, 0, 0, 0]));
    // A layer with full attention, one that isn't there, and two.
    for layers in [vec![1], vec![17], vec![-1], vec![0, 2]] {
        set("ple.layers", Meta::I32s(layers));
    }
    set("ple.layer_multipliers", Meta::U64s(vec![3, 5]));
    set("ple.head_vocab_sizes", Meta::U64s(vec![61, 67, 71]));
    set("ple.head_vocab_sizes", Meta::U64s(vec![61, 0, 71, 73]));
    set("ple.head_vocab_sizes", Meta::U64s(vec![61, 67, 71, 77]));
    set("ple.head_offsets", Meta::U64s(vec![0, 60, 128, 199]));
    set("ple.head_offsets", Meta::U64s(vec![0, 61, 128, u64::MAX]));
    for key in ["ple.ngram_size", "ple.eos_token_id", "ple.head_offsets", "hyper_connection.count", "attention.indexer.top_k"] {
        let mut g = model(&sparse());
        g.remove(&format!("qwen4exp.{key}"));
        assert_eq!(refusal(&g).code, Code::GgufCorrupt, "no {key}");
    }
    // Without the plan for the table its weights have no meaning.
    let mut g = model(&sparse());
    g.remove("qwen4exp.ple.layers");
    assert_eq!(refusal(&g).code, Code::UnsupportedArch);
    // Nor have the norms that the hyper-connections replace.
    let mut g = model(&sparse());
    let norm = model(&split()).tensors.into_iter().find(|t| t.name == "output_norm.weight").unwrap();
    g.tensors.push(norm);
    assert_eq!(refusal(&g).code, Code::UnsupportedArch);
}

/// Whatever type a file gives a weight, the model runs or the file is refused.
#[test]
fn every_type_of_every_weight_runs_or_is_refused() {
    let mut s = sparse();
    s.qwen4.as_mut().unwrap().table.as_mut().unwrap().scale = Some(0.5);
    for s in [s, split()] {
        let g = model(&s);
        let whole = g.bytes();
        let mut seen = std::collections::HashSet::new();
        for t in &g.tensors {
            // One layer stands for the others with the same weight.
            let kind = t.name.strip_prefix("blk.").and_then(|n| n.split_once('.')).map_or(&t.name[..], |n| n.1);
            if !seen.insert(kind) {
                continue;
            }
            let name = [&(t.name.len() as u64).to_le_bytes()[..], t.name.as_bytes()].concat();
            let at = whole.windows(name.len()).position(|w| w == name).unwrap() + name.len() + 4 + 8 * t.dims.len();
            for ty in 0..45u32 {
                let mut file = whole.clone();
                file[at..at + 4].copy_from_slice(&ty.to_le_bytes());
                match open(&file, None) {
                    Ok(m) => drop(Session::new(Arc::new(m), 24).forward(&(0..24).collect::<Vec<u32>>(), true)),
                    Err(e) => assert!(matches!(e.code, Code::GgufCorrupt | Code::UnsupportedQuant), "{} as type {ty}: {e}", t.name),
                }
                // Whole numbers of 32 bits take the room of the F32 that is there, so only the type can tell. The layer
                // that guesses ahead is not loaded.
                if ty == 26 && !kind.starts_with("nextn.") {
                    assert_eq!(open(&file, None).err().map(|e| e.code), Some(Code::UnsupportedQuant), "{}", t.name);
                }
            }
        }
    }
}

#[test]
fn wrong_expert_counts_are_refused() {
    let refused = |s: &Sizes, key: &str, v: Option<u32>| {
        let mut g = model(s);
        let key = format!("{}.{key}", s.arch());
        match v {
            Some(v) => g.set(&key, Meta::U32(v)),
            None => g.remove(&key),
        }
        assert_eq!(refusal(&g).code, Code::GgufCorrupt, "{key} {v:?}");
    };
    refused(&split(), "expert_count", Some(6));
    refused(&experts(), "expert_count", None);
    refused(&experts(), "expert_used_count", None);
    for v in [0, 5, 7, u32::MAX] {
        refused(&experts(), "expert_count", Some(v));
    }
    for v in [0, 7, u32::MAX] {
        refused(&experts(), "expert_used_count", Some(v));
    }
    // Without this length it is that of the whole model (96) for the two experts of a token, and theirs have 40.
    refused(&experts(), "expert_feed_forward_length", None);
    refused(&joined_experts(), "expert_used_count", Some(2));
}

#[test]
fn missing_and_unknown_weights_are_refused() {
    for s in [split(), experts(), joined_experts(), sparse(), joined_sparse()] {
        each_missing_weight_is_refused(&s);
    }
    let whole = model(&split());
    let mut g = whole.clone();
    let mut extra = g.tensor("blk.1.attn_norm.weight").clone();
    extra.name = "blk.1.attn_post_norm.weight".into();
    g.tensors.push(extra);
    let e = refusal(&g);
    assert_eq!(e.code, Code::UnsupportedArch);
    assert!(e.to_string().contains("blk.1.attn_post_norm.weight"), "{e}");
    let mut g = whole.clone();
    g.set("qwen35.nextn_predict_layers", Meta::U32(6));
    assert_eq!(refusal(&g).code, Code::UnsupportedArch);
    // An ordinary block beside the experts would be left out of the answers.
    let mut g = model(&experts());
    let dense = whole.tensors.iter().find(|t| t.name == "blk.1.ffn_up.weight").unwrap();
    g.tensors.push(dense.clone());
    assert_eq!(refusal(&g).code, Code::UnsupportedArch);
}

fn each_missing_weight_is_refused(s: &Sizes) {
    let whole = model(s);
    for t in &whole.tensors {
        let mut g = whole.clone();
        g.remove(&t.name);
        // Without an output matrix the embeddings take its place, and the table may have a scale. The layer that guesses
        // ahead isn't used, nor is the index of a layer that attends to all tokens.
        let unused = t.name.starts_with("blk.5.") || t.name.starts_with("blk.4.indexer.");
        if ["output.weight", "per_layer_token_embd.scale"].contains(&t.name.as_str()) || unused {
            load(&g);
        } else {
            // Without a gate the loader looks for one inside of `ffn_up`, which then has the wrong size.
            let want = if t.name.ends_with("ffn_gate.weight") { Code::GgufCorrupt } else { Code::MissingTensor };
            assert_eq!(refusal(&g).code, want, "{}", t.name);
        }
    }
}

/// Any metadata may be wrong. The model may then load or not, and run or not, but nothing panics.
#[test]
fn wrong_metadata_never_panics() {
    for s in [split(), experts(), small_sparse()] {
        try_wrong_metadata(&model(&Sizes { n_embd: 32, n_ff: 32, ..s }));
    }
}

/// `sparse` with vectors of 32 values.
fn small_sparse() -> Sizes {
    let mut s = sparse();
    let q = s.qwen4.as_mut().unwrap();
    // An index that has to choose among the few tokens that are read.
    (q.streams, q.rank, q.top_k) = (2, 4, 4);
    q.table.as_mut().unwrap().row_dim = 8;
    s
}

fn try_wrong_metadata(whole: &Gguf) {
    let run = |g: &Gguf| {
        if let Ok(m) = open(&g.bytes(), None) {
            let mut s = Session::new(Arc::new(m), 16);
            let _ = s.forward(&[1, 2, 3, 4, 5, 6, 7], false).and_then(|_| s.forward(&[8, 9], true));
        }
    };
    run(whole);
    for (key, v) in whole.meta.iter().filter(|(k, _)| !k.starts_with("tokenizer.")) {
        let mut g = whole.clone();
        g.remove(key);
        run(&g);
        for n in [0, 1, 2, 3, 5, 8, 17, 64, 1 << 16, 1 << 31, u32::MAX] {
            g.set(key, Meta::U32(n));
            run(&g);
            if let Meta::I32s(old) = v {
                for i in 0..old.len() {
                    let mut new = old.clone();
                    new[i] = n as i32;
                    g.set(key, Meta::I32s(new));
                    run(&g);
                }
            }
            if let Meta::U64s(old) = v {
                for (i, n) in (0..old.len()).flat_map(|i| [(i, n as u64), (i, u64::MAX - n as u64)]) {
                    let mut new = old.clone();
                    new[i] = n;
                    g.set(key, Meta::U64s(new));
                    run(&g);
                }
            }
        }
        for v in [Meta::Str("x".into()), Meta::F32(-1.0), Meta::F32(f32::NAN), Meta::I32s(vec![]), Meta::Bools(vec![true; 6])] {
            g.set(key, v);
            run(&g);
        }
    }
}
