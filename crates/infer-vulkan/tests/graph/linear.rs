//! Linear attention on the graph, on models whose layers have nothing else.

use super::{assert_close, no_gpu, open};
use common::{Gguf, Sizes};
use infer_core::error::Code;
use infer_core::graph::{LoadError, Timing};
use infer_core::model::{Model, Session};
use infer_vulkan::graph::Without;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[path = "../../../infer-core/tests/common/mod.rs"]
pub mod common;

const VOCAB: u32 = 250;
const N_CTX: usize = 1536;

/// More value heads than key heads.
fn floats() -> Sizes {
    Sizes { layers: vec![true; 3], ..common::wide() }
}

/// 8-bit weights, joined matrices, heads as long as those of Qwen 3.5, and another kernel length.
fn bytes() -> Sizes {
    Sizes { state: 128, key_heads: 2, value_heads: 2, kernel: 3, joined: true, q8: true, layers: vec![true; 2], ..common::wide() }
}

/// The model on the CPU and on the graph.
pub fn both(g: &Gguf, without: Without) -> [Arc<Model>; 2] {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let name = format!("draggy-graph-linear-{}-{}.gguf", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed));
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, g.bytes()).unwrap();
    let cpu = Model::load(&path).unwrap();
    let mut gpu = Model::load(&path).unwrap();
    gpu.use_graph(open(without).unwrap().as_ref()).unwrap_or_else(|e| panic!("{e:?}"));
    // Windows can't remove a file that is mapped, so there it stays until the system cleans up.
    let _ = std::fs::remove_file(&path);
    [Arc::new(cpu), Arc::new(gpu)]
}

pub fn tokens(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i * i * 7 + i * 31 + seed * 97) % VOCAB).collect()
}

pub fn session(m: &Arc<Model>) -> Session {
    Session::new(m.clone(), N_CTX)
}

/// The logits of every token, or only of the last one of each piece.
pub fn read(s: &mut Session, toks: &[u32], pieces: &[usize], all: bool) -> Vec<Vec<f32>> {
    let (mut out, mut rest, mut pieces) = (Vec::new(), toks, pieces.iter().cycle());
    while !rest.is_empty() {
        let (now, later) = rest.split_at((*pieces.next().unwrap()).min(rest.len()));
        let logits = s.forward(now, all).unwrap();
        let vocab = if all { logits.len() / now.len() } else { logits.len() };
        out.extend(logits.chunks(vocab).map(|c| c.to_vec()));
        rest = later;
    }
    out
}

#[test]
fn linear_attention_matches_the_cpu() {
    if no_gpu() {
        return;
    }
    let none = Without::default();
    for (sizes, without) in [
        (floats(), none),
        (floats(), Without { subgroup_64: true, wide_vectors: true, ..none }),
        (bytes(), none),
        (bytes(), Without { int_matrix: true, host_logits: true, ..none }),
    ] {
        let [cpu, gpu] = both(&common::model(&sizes), without);
        // Pieces shorter than the convolution, one as long, and enough tokens for every matrix tile.
        let (toks, pieces) = (tokens(1, 420), [1, 1, 2, 3, 4, 1, 40, 128, 1, 200]);
        let [want, got] = [&cpu, &gpu].map(|m| read(&mut session(m), &toks, &pieces, false));
        assert_close("the last token of each piece", &got, &want);
        let [want, got] = [&cpu, &gpu].map(|m| read(&mut session(m), &toks[..100], &[70, 30], true));
        assert_close("every token", &got, &want);
    }
}

/// Passes of a few tokens with the kernels for one, which the other tests don't wait for.
fn small_passes_match_the_cpu(sizes: &Sizes) {
    if no_gpu() {
        return;
    }
    // Beside the kernels for NVIDIA cards they take fewer tokens.
    let [cpu, gpu] = both(&common::model(sizes), Without { background: true, nv_matrix: true, ..Without::default() });
    let mut s = session(&gpu);
    s.set_graph_timing(Timing::Each);
    s.forward(&tokens(7, 5), true).unwrap();
    assert!(s.take_graph_times().iter().any(|t| t.name.ends_with(" as vectors")), "other kernels ran");
    let (toks, pieces) = (tokens(8, 80), [2, 1, 8, 3, 9, 5, 4]);
    for all in [true, false] {
        let [want, got] = [&cpu, &gpu].map(|m| read(&mut session(m), &toks, &pieces, all));
        assert_close("small passes", &got, &want);
    }
}

#[test]
fn small_passes_with_linear_attention() {
    small_passes_match_the_cpu(&floats());
}

#[test]
fn small_passes_with_linear_attention_and_8_bit_weights() {
    small_passes_match_the_cpu(&bytes());
}

#[test]
fn a_prompt_gives_the_same_memory_in_pieces_of_any_size() {
    if no_gpu() {
        return;
    }
    for sizes in [floats(), bytes()] {
        let [cpu, gpu] = both(&common::model(&sizes), Without::default());
        // The graph takes 512 tokens at a time, so it runs these in two pieces, of which the last has 1 to 3 tokens.
        for n in [513, 514, 515] {
            let (toks, next) = (tokens(2, n), tokens(3, 20));
            let after = |m: &Arc<Model>, pieces: &[usize]| {
                let mut s = session(m);
                let last = read(&mut s, &toks, pieces, false).pop().unwrap();
                [vec![last], read(&mut s, &next, &[1, 7], false)].concat()
            };
            let want = after(&cpu, &[n]);
            for pieces in [&[n][..], &[1], &[2, 1, 300]] {
                if n > 513 && pieces == [1] {
                    continue;
                }
                assert_close(&format!("{n} tokens in pieces of {pieces:?}"), &after(&gpu, pieces), &want);
            }
        }
    }
}

#[test]
fn a_cut_never_leaves_the_memory_of_dropped_tokens() {
    if no_gpu() {
        return;
    }
    for sizes in [floats(), bytes()] {
        let [cpu, gpu] = both(&common::model(&sizes), Without::default());
        let toks = tokens(4, 60);
        let mut s = session(&gpu);
        assert!(!s.cuts_ends());
        for upto in [10, 20, 30] {
            s.forward(&toks[s.len()..upto], false).unwrap();
            s.checkpoint();
        }
        s.forward(&toks[30..50], false).unwrap();
        assert_eq!(s.truncate(60), 50, "a cut after the end drops nothing");
        // Only the latest two positions are kept, 20 and 30.
        for (cut, left) in [(45, 30), (29, 20), (19, 0)] {
            assert_eq!(s.truncate(cut), left);
            // Other tokens than before, so that a memory of the old ones would show.
            let other = &toks[50..60];
            let want = session(&cpu).forward(&[&toks[..left], other].concat(), false).unwrap();
            for turn in ["at once", "again"] {
                let got = s.forward(other, false).unwrap();
                assert_close(&format!("{turn} after a cut to {cut}"), &[got], std::slice::from_ref(&want));
                if left > 0 {
                    assert_eq!(s.truncate(left), left);
                } else {
                    assert_eq!(s.truncate(1), 0);
                }
            }
        }
    }
}

#[test]
fn a_cancelled_run_leaves_the_memory_alone() {
    if no_gpu() {
        return;
    }
    let [_, gpu] = both(&common::model(&floats()), Without::default());
    let work = |s: &Session| s.graph_stats().unwrap().dispatches;
    // With logits for every token the graph takes 32 at a time, and a cancelled run ends between two of these.
    let (before, toks) = (tokens(5, 40), tokens(6, 640));
    let mut fresh = session(&gpu);
    fresh.forward(&before, false).unwrap();
    let start = Instant::now();
    let (at, want) = (work(&fresh), fresh.forward(&toks, true).unwrap());
    let (took, whole) = (start.elapsed(), work(&fresh) - at);
    let mut between = 0;
    for part in 1..6 {
        let mut s = session(&gpu);
        s.forward(&before, false).unwrap();
        let (at, cancel) = (work(&s), s.cancel.clone());
        let later = std::thread::spawn(move || {
            std::thread::sleep(took * part / 6 + Duration::from_millis(1));
            cancel.store(true, Ordering::Relaxed);
        });
        let done = s.forward(&toks, true);
        later.join().unwrap();
        s.cancel.store(false, Ordering::Relaxed);
        let Err(e) = done else { continue };
        assert!(e.code == Code::Cancelled && s.len() == before.len(), "{e}");
        between += (1..whole).contains(&(work(&s) - at)) as usize;
        assert!(s.forward(&toks, true).unwrap() == want, "the run after a cancelled one gives something else");
    }
    assert!(between > 0, "no run ended halfway");
}

#[test]
fn linear_attention_of_other_sizes_is_refused() {
    if no_gpu() {
        return;
    }
    let short = Sizes { state: 16, ..floats() };
    let path = std::env::temp_dir().join(format!("draggy-graph-linear-short-{}.gguf", std::process::id()));
    std::fs::write(&path, common::model(&short).bytes()).unwrap();
    let e = Model::load(&path).unwrap().use_graph(open(Without::default()).unwrap().as_ref()).unwrap_err();
    let _ = std::fs::remove_file(&path);
    assert!(matches!(&e, LoadError::Unsupported(e) if e.contains("linear attention with 8 heads of size 16")), "{e:?}");
}
