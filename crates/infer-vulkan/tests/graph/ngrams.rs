//! The n-gram input, on Qwen4 models whose layers all have linear attention.

use super::linear::{both, common, read, session, tokens};
use super::{assert_within, no_gpu, open};
use common::{Gguf, Qwen4, Sizes, Table};
use infer_core::graph::LoadError;
use infer_core::model::Model;
use infer_vulkan::graph::Without;
use std::sync::Arc;

/// Most distance from the CPU with 32-bit weights.
const MOST: f64 = 0.01;

fn sizes(streams: usize, table: Table, like: Sizes) -> Sizes {
    let qwen4 = Qwen4 { streams, rank: 64, index_heads: 4, index_dim: 32, ratios: vec![0], top_k: 128, table: Some(table) };
    Sizes { qwen4: Some(qwen4), layers: vec![true; 3], list_layers: true, ..like }
}

/// As in the real files, with other numbers and without experts. The convolution looks 9 tokens back.
fn joined() -> Gguf {
    let table = Table { layer: 1, row_dim: 32, size: 3, kernel: 4, rows: vec![1009; 8], eos: ',' as u32, scale: None };
    common::model(&sizes(4, table, Sizes { joined: true, ..common::wide() }))
}

/// A table for the first layer, in 8 bits like the matrices.
fn bytes() -> Gguf {
    let table = Table { layer: 0, row_dim: 64, size: 2, kernel: 3, rows: vec![97, 89, 83, 79], eos: ',' as u32, scale: Some(0.5) };
    common::model(&sizes(3, table, Sizes { q8: true, ..common::wide() }))
}

#[test]
fn ngrams_match_the_cpu() {
    if no_gpu() {
        return;
    }
    for (name, g, most) in [("joined", joined(), MOST), ("8 bits", bytes(), 0.1)] {
        let [cpu, gpu] = both(&g, Without::default());
        let (toks, pieces) = (tokens(1, 420), [1, 1, 2, 3, 4, 1, 40, 128, 1, 200]);
        let [want, got] = [&cpu, &gpu].map(|m| read(&mut session(m), &toks, &pieces, false));
        assert_within(most, &format!("{name}, the last token of each piece"), &got, &want);
        let [want, got] = [&cpu, &gpu].map(|m| read(&mut session(m), &toks[..100], &[70, 30], true));
        assert_within(most, &format!("{name}, every token"), &got, &want);
    }
}

/// A batch on the graph ends after 512 tokens, and what follows it looks up n-grams that began before.
#[test]
fn ngrams_reach_into_the_piece_before() {
    if no_gpu() {
        return;
    }
    let [cpu, gpu] = both(&joined(), Without::default());
    let (toks, next) = (tokens(2, 514), tokens(3, 20));
    let after = |m, piece: usize| {
        let mut s = session(m);
        let last = read(&mut s, &toks, &[piece], false).pop().unwrap();
        [vec![last], read(&mut s, &next, &[1, 7], false)].concat()
    };
    let want = after(&cpu, 514);
    for piece in [514, 5] {
        assert_within(MOST, &format!("in pieces of {piece}"), &after(&gpu, piece), &want);
    }
}

#[test]
fn a_cut_leaves_no_trace_of_dropped_ngrams() {
    if no_gpu() {
        return;
    }
    let [cpu, gpu] = both(&joined(), Without::default());
    let toks = tokens(4, 90);
    let mut s = session(&gpu);
    s.forward(&toks[..20], false).unwrap();
    s.checkpoint();
    s.forward(&toks[20..60], false).unwrap();
    for (cut, left) in [(45, 20), (19, 0)] {
        assert_eq!(s.truncate(cut), left);
        let want = read(&mut session(&cpu), &[&toks[..left], &toks[60..]].concat(), &[left + 30], false);
        for pieces in [&[30][..], &[1], &[7]] {
            let got = read(&mut s, &toks[60..], pieces, false).pop().unwrap();
            assert_within(MOST, &format!("in pieces of {pieces:?} after a cut to {left}"), &[got], &want);
            assert_eq!(s.truncate(left), left);
        }
    }
}

/// The graph would have to keep no tokens at all for it, and Vulkan has no empty buffers.
#[test]
fn a_convolution_over_one_token_stays_on_the_cpu() {
    if no_gpu() {
        return;
    }
    let table = Table { layer: 1, row_dim: 32, size: 3, kernel: 1, rows: vec![1009; 8], eos: ',' as u32, scale: None };
    let path = std::env::temp_dir().join(format!("draggy-graph-ngrams-one-{}.gguf", std::process::id()));
    std::fs::write(&path, common::model(&sizes(4, table, common::wide())).bytes()).unwrap();
    let mut m = Model::load(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let e = m.use_graph(open(Without::default()).unwrap().as_ref()).unwrap_err();
    assert!(matches!(&e, LoadError::Unsupported(e) if e.contains("an n-gram convolution over one token")), "{e:?}");
    let last = read(&mut session(&Arc::new(m)), &tokens(5, 20), &[20], false);
    assert!(last[0].iter().all(|v| v.is_finite()));
}
