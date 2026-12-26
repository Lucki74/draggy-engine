//! Queries that grow with their position, as in Mistral 3. In this model they do so every 16 tokens.

use super::linear::{both, common, read, session, tokens};
use super::{assert_within, no_gpu};
use common::compare::divergence;
use common::{decoder::mistral3, Gguf, Meta};
use infer_core::graph::Timing;
use infer_vulkan::graph::Without;

const STEP: usize = 16;
/// Most distance from the CPU with 32-bit weights.
const MOST: f64 = 0.01;

/// Ten times the growth of `mistral3`, so that a token with the factor of another one stands out.
fn steep() -> Gguf {
    let mut g = mistral3();
    g.set("mistral3.attention.temperature_scale", Meta::F32(1.0));
    g
}

/// Half of each query stays as it is when the other half is rotated, and grows all the same.
fn half_rotated() -> Gguf {
    let mut g = steep();
    g.set("mistral3.rope.dimension_count", Meta::U32(16));
    g
}

#[test]
fn mistral3_matches_llama_cpp() {
    if no_gpu() {
        return;
    }
    let all: serde_json::Value = serde_json::from_str(include_str!("../../../infer-core/tests/data/options.json")).unwrap();
    let [cpu, gpu] = both(&mistral3(), Without::default()).map(|m| divergence(&m, &all["mistral3"]));
    println!("{gpu:.8} away from llama.cpp, the CPU {cpu:.8}");
    assert!(gpu.abs() < 1e-5, "{gpu}");
}

/// Every pass of 1 to 9 tokens around the end of a step, so that it falls behind each of the tokens once. Those of 2 to 8
/// use the kernels for one token.
#[test]
fn small_passes_over_the_end_of_a_step() {
    if no_gpu() {
        return;
    }
    let (toks, end) = (tokens(3, 4 * STEP), 3 * STEP);
    for (name, g) in [("rotated", steep()), ("half rotated", half_rotated())] {
        let [cpu, gpu] = both(&g, Without { background: true, ..Without::default() });
        let want = read(&mut session(&cpu), &toks, &[toks.len()], true);
        let mut s = session(&gpu);
        s.forward(&toks[..end], false).unwrap();
        for n in 1..=9 {
            s.set_graph_timing(Timing::Each);
            s.forward(&toks[end..][..n], true).unwrap();
            let as_vectors = s.take_graph_times().iter().any(|t| t.name.ends_with(" as vectors"));
            assert_eq!(as_vectors, (2..=8).contains(&n), "{name}, the kernels for {n} tokens");
            s.set_graph_timing(Timing::Off);
            for before in 0..=n {
                let from = end - before;
                for all in [true, false] {
                    assert_eq!(s.truncate(from), from);
                    let got = read(&mut s, &toks[from..][..n], &[n], all);
                    let want = &want[from..][..n];
                    let what = format!("{name}, {n} tokens, {before} of them before the end of the step");
                    assert_within(MOST, &what, &got, if all { want } else { &want[n - 1..] });
                }
            }
        }
    }
}
