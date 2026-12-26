//! What the types of Gemma have and Llama hasn't: norms on what a layer adds to the text, a GELU gate, and a soft cap on
//! the scores of the tokens.

use super::linear::{both, common, read, session, tokens};
use super::{assert_within, logits, no_gpu, open, tokens as prompt, TestModel, EXPERTS, SHAPE};
use common::{decoder, gemma4, Gguf, Meta};
use infer_core::graph::LoadError;
use infer_core::model::{Model, Session};
use infer_vulkan::graph::Without;
use std::sync::Arc;

/// Most distance from the CPU with 32-bit weights.
const MOST: f64 = 0.01;

/// The graph has no window yet.
fn gemma3() -> Gguf {
    let mut g = decoder::gemma3();
    g.remove("gemma3.attention.sliding_window");
    g
}

/// With the cap on the scores of the tokens, but not the one inside the attention.
fn gemma2() -> Gguf {
    let mut g = decoder::gemma2();
    g.remove("gemma2.attention.sliding_window");
    g.set("gemma2.attn_logit_softcapping", Meta::F32(0.0));
    g
}

#[test]
fn output_norms_and_gelu_match_the_cpu() {
    if no_gpu() {
        return;
    }
    // Waiting for the kernels for few tokens makes the pieces of two to four use them.
    let none = Without { background: true, ..Without::default() };
    for (name, g, without) in [
        ("Gemma 3", gemma3(), none),
        ("Gemma 3 with plain kernels", gemma3(), Without { float_matrix: true, subgroup_64: true, host_logits: true, ..none }),
        ("Gemma 2", gemma2(), none),
    ] {
        let [cpu, gpu] = both(&g, without);
        let (toks, pieces) = (tokens(1, 420), [1, 1, 2, 3, 4, 1, 40, 128, 1, 200]);
        let [want, got] = [&cpu, &gpu].map(|m| read(&mut session(m), &toks, &pieces, false));
        assert_within(MOST, &format!("{name}, the last token of each piece"), &got, &want);
        let [want, got] = [&cpu, &gpu].map(|m| read(&mut session(m), &toks[..100], &[70, 30], true));
        assert_within(MOST, &format!("{name}, every token"), &got, &want);
        // Each of the three has to count for the comparison to mean something.
        let cap = if name == "Gemma 2" { 8.0 } else { f32::MAX };
        assert!(got.iter().flatten().all(|v| v.abs() <= cap), "{name}: a score above {cap}");
        assert!(name != "Gemma 2" || got.iter().flatten().any(|v| v.abs() > 0.5 * cap), "the cap changes nothing");
    }
}

/// With quantized weights, and with experts that the CPU computes.
#[test]
fn output_norms_match_the_cpu_beside_quantized_weights_and_experts() {
    if no_gpu() {
        return;
    }
    for (name, shape) in [("norms", SHAPE), ("norms-experts", EXPERTS)] {
        let file = TestModel::new(name, super::Shape { post_norms: true, ..shape });
        let (m, how) = file.gpu(Without::default()).unwrap();
        super::assert_close(&how, &logits(m), &logits(file.cpu()));
    }
}

/// Without a norm on the way, the last product of a branch adds the text itself, so models without them need no step more.
#[test]
fn only_layers_with_output_norms_take_more_steps() {
    if no_gpu() {
        return;
    }
    let steps = |m: &Arc<Model>, n: usize| {
        let mut s = Session::new(m.clone(), 256);
        s.forward(&prompt(1, n, 200), false).unwrap();
        s.graph_stats().unwrap().dispatches
    };
    let mut without = gemma3();
    without.tensors.retain(|t| !t.name.contains(".post_"));
    let [with, without] = [gemma3(), without].map(|g| both(&g, Without::default())[1].clone());
    for n in [1, 100] {
        assert_eq!(steps(&with, n), steps(&without, n) + 2 * 7, "one more for each norm in 7 layers, {n} tokens");
    }
}

/// What the graph can't do yet has to be said by name, and the model then runs elsewhere.
#[test]
fn the_rest_of_gemma_is_refused_by_name() {
    if no_gpu() {
        return;
    }
    let dev = open(Without::default()).unwrap();
    for (name, g, says) in [
        ("3", decoder::gemma3(), "a sliding attention window"),
        ("2", decoder::gemma2_bare(), "a sliding attention window"),
        ("4", gemma4::gemma4(), "layers that share keys and values"),
        ("4-plain", gemma4::gemma4_plain(), "layers that share keys and values"),
    ] {
        let path = std::env::temp_dir().join(format!("draggy-graph-gemma-{name}-{}.gguf", std::process::id()));
        std::fs::write(&path, g.bytes()).unwrap();
        let e = Model::load(&path).unwrap().use_graph(dev.as_ref()).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(matches!(&e, LoadError::Unsupported(e) if e.contains(says)), "{name}: {e:?}");
    }
}
