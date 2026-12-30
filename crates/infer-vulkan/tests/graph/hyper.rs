//! Hyper-connections, on Qwen4 models without an n-gram table whose layers all have linear attention.

use super::linear::{both, common, read, session, tokens};
use super::{assert_within, no_gpu};
use common::{Gguf, Qwen4, Sizes};
use infer_vulkan::graph::Without;

/// Most distance from the CPU with 32-bit weights.
const MOST: f64 = 0.01;
/// The same with 8-bit weights and the kernels for NVIDIA cards. Measured was 0.0081.
const MOST_8_BITS: f64 = 0.02;

fn sizes(streams: usize, rank: usize, like: Sizes) -> Sizes {
    let qwen4 = Qwen4 { streams, rank, index_heads: 4, index_dim: 32, ratios: vec![0], top_k: 128, table: None };
    Sizes { qwen4: Some(qwen4), layers: vec![true; 3], list_layers: true, ..like }
}

/// Matrices of their own for the weights of the streams, and a rank that fills no block of a quantized type.
fn separate() -> Gguf {
    common::model(&sizes(4, 24, common::wide()))
}

/// As in the real files, with other numbers and without experts.
fn joined() -> Gguf {
    common::model(&sizes(4, 256, Sizes { joined: true, ..common::wide() }))
}

fn bytes() -> Gguf {
    common::model(&sizes(3, 32, Sizes { joined: true, q8: true, ..common::wide() }))
}

#[test]
fn hyper_connections_match_the_cpu() {
    if no_gpu() {
        return;
    }
    let none = Without::default();
    for (name, g, without, most) in [
        ("separate", separate(), none, MOST),
        ("separate with wide kernels", separate(), Without { subgroup_64: true, wide_vectors: true, ..none }, MOST),
        ("joined", joined(), none, MOST),
        ("8 bits", bytes(), Without { nv_matrix: true, ..none }, 0.1),
    ] {
        let [cpu, gpu] = both(&g, without);
        let (toks, pieces) = (tokens(1, 420), [1, 1, 2, 3, 4, 1, 40, 128, 1, 200]);
        let [want, got] = [&cpu, &gpu].map(|m| read(&mut session(m), &toks, &pieces, false));
        assert_within(most, &format!("{name}, the last token of each piece"), &got, &want);
        let [want, got] = [&cpu, &gpu].map(|m| read(&mut session(m), &toks[..100], &[70, 30], true));
        assert_within(most, &format!("{name}, every token"), &got, &want);
    }
}

/// The CPU and the integer kernels round what they multiply 8-bit weights with to 8 bits. The kernels for NVIDIA cards
/// don't, so their answers belong next to those for the same weights in 32 bits.
#[test]
fn hyper_connections_with_8_bit_weights_on_the_kernels_for_nvidia_cards() {
    if no_gpu() {
        return;
    }
    let [exact, _] = both(&bytes().unpacked(), Without::default());
    let [_, gpu] = both(&bytes(), Without { nv_hardware: true, background: true, ..Without::default() });
    let toks = tokens(1, 100);
    let [want, got] = [&exact, &gpu].map(|m| read(&mut session(m), &toks, &[70, 30], true));
    assert_within(MOST_8_BITS, "every token", &got, &want);
}

/// The streams of dropped tokens and of an earlier piece lie in the same memory.
#[test]
fn a_prompt_with_streams_can_come_in_pieces_and_be_cut() {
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
