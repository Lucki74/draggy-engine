//! Full attention with gates and with norms on its heads, alone and beside linear attention, as in Qwen 3.5 and Qwen 3.

use super::linear::{both, common, read, session, tokens};
use super::{assert_within, distances, no_gpu};
use common::{compare, decoder, Gguf, Sizes};
use infer_vulkan::graph::Without;

/// Most distance from the CPU with 32-bit weights. The largest measured is 0.0037.
const MOST: f64 = 0.01;

/// Linear attention in three layers of four, with pairs that stand still and values that aren't rotated.
fn mixed() -> Gguf {
    common::model(&Sizes { sections: [2, 1, 1, 4], layers: vec![true, false, true, true, false], ..common::wide() })
}

/// The longest heads, with all of their values rotated, and matrices with 8 or 32 bits.
fn long(q8: bool) -> Gguf {
    let sizes = Sizes { head_dim: 128, n_rot: 128, sections: [24, 20, 20, 0], joined: true, q8, ..common::wide() };
    common::model(&Sizes { layers: vec![false, true], ..sizes })
}

fn full_only() -> Gguf {
    common::model(&Sizes { layers: vec![false; 2], ..common::wide() })
}

#[test]
fn gated_attention_matches_the_cpu() {
    if no_gpu() {
        return;
    }
    let none = Without::default();
    for (name, g, without) in [
        ("mixed", mixed(), none),
        ("mixed with plain attention", mixed(), Without { float_matrix: true, direct_reads: true, ..none }),
        ("long heads", long(false), none),
        ("full attention only", full_only(), none),
        ("Qwen 3", decoder::qwen3(), none),
    ] {
        let [cpu, gpu] = both(&g, without);
        let (toks, pieces) = (tokens(1, 420), [1, 1, 2, 3, 4, 1, 40, 128, 1, 200]);
        let [want, got] = [&cpu, &gpu].map(|m| read(&mut session(m), &toks, &pieces, false));
        assert_within(MOST, &format!("{name}, the last token of each piece"), &got, &want);
        let [want, got] = [&cpu, &gpu].map(|m| read(&mut session(m), &toks[..100], &[70, 30], true));
        assert_within(MOST, &format!("{name}, every token"), &got, &want);
    }
}

/// With 8-bit weights the CPU and the graph also round what goes into a matrix, and not always to the same side. So this
/// compares how far each is from the scores with 32-bit weights.
#[test]
fn weights_with_8_bits_cost_no_more_than_on_the_cpu() {
    if no_gpu() {
        return;
    }
    let [exact, _] = both(&long(false), Without::default());
    let [cpu, gpu] = both(&long(true), Without::default());
    let [exact, cpu, gpu] = [&exact, &cpu, &gpu].map(|m| read(&mut session(m), &tokens(1, 200), &[70, 130], true));
    let [cpu, gpu] = [&cpu, &gpu].map(|rows| distances(rows, &exact).iter().sum::<f64>() / exact.len() as f64);
    println!("{gpu:.4} away from 32-bit weights, the CPU {cpu:.4}");
    // Measured are 0.0438 and 0.0442.
    assert!(gpu < 1.25 * cpu, "{gpu} and {cpu}");
}

/// The only small model with recorded answers whose sizes the graph supports.
#[test]
fn qwen35_matches_llama_cpp() {
    if no_gpu() {
        return;
    }
    let all: serde_json::Value = serde_json::from_str(include_str!("../../../infer-core/tests/data/qwen35.json")).unwrap();
    // The recorded scores come from 8-bit products. The kernels for NVIDIA cards don't round what they multiply, which
    // takes them as far from these as the same weights in 32 bits are on the CPU, 0.014 and 0.017.
    let without = Without { nv_matrix: true, ..Without::default() };
    let [cpu, gpu] = both(&common::model(&common::joined()), without).map(|m| compare::divergence(&m, &all["joined"]));
    println!("{gpu:.7} away from llama.cpp, the CPU {cpu:.7}");
    // The same limit as for the CPU with 8-bit weights.
    assert!(gpu.abs() < 2e-3, "{gpu}");
}

/// The keys and values of dropped tokens are written again, while the memory of linear attention goes back to a copy.
#[test]
fn a_cut_leaves_no_trace_in_layers_of_both_kinds() {
    if no_gpu() {
        return;
    }
    let [cpu, gpu] = both(&mixed(), Without::default());
    let toks = tokens(4, 90);
    let mut s = session(&gpu);
    s.forward(&toks[..20], false).unwrap();
    s.checkpoint();
    s.forward(&toks[20..60], false).unwrap();
    for (cut, left) in [(45, 20), (19, 0)] {
        assert_eq!(s.truncate(cut), left);
        // Other tokens than before, so that a trace of the old ones would show.
        let want = read(&mut session(&cpu), &[&toks[..left], &toks[60..]].concat(), &[left + 30], false);
        for pieces in [&[30][..], &[1], &[7]] {
            let got = read(&mut s, &toks[60..], pieces, false).pop().unwrap();
            assert_within(MOST, &format!("in pieces of {pieces:?} after a cut to {left}"), &[got], &want);
            assert_eq!(s.truncate(left), left);
        }
    }
}
