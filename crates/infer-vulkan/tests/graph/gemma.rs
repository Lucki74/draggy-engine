//! What the types of Gemma have and Llama hasn't: norms on what a layer adds to the text, a GELU gate, a soft cap on the
//! scores of the tokens, and layers that see a window of the last tokens only and rotate in their own way.

use super::linear::{both, common, read, session, tokens};
use super::{assert_within, logits, no_gpu, open, tokens as prompt, TestModel, EXPERTS, SHAPE};
use common::{decoder, gemma4, Gguf, Meta};
use infer_core::graph::LoadError;
use infer_core::model::{Model, Session};
use infer_vulkan::graph::Without;
use std::sync::Arc;

/// Most distance from the CPU with 32-bit weights.
const MOST: f64 = 0.01;

/// The kernels for cards without float matrices.
fn plain() -> Without {
    Without { float_matrix: true, subgroup_64: true, host_logits: true, ..Without::default() }
}

/// Two of three layers see this many tokens.
fn gemma3(window: u32) -> Gguf {
    let mut g = decoder::gemma3();
    g.set("gemma3.attention.sliding_window", Meta::U32(window));
    g
}

/// All layers see the whole text.
fn gemma3_whole() -> Gguf {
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
    for (name, g, without) in
        [("Gemma 3", gemma3_whole(), none), ("Gemma 3 with plain kernels", gemma3_whole(), plain()), ("Gemma 2", gemma2(), none)]
    {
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

/// The kernels skip blocks of 32 or 64 rows that no token sees, so windows end before, on and after the edge of a block.
#[test]
fn windows_match_the_cpu() {
    if no_gpu() {
        return;
    }
    let none = Without::default();
    let mut cases = vec![("narrow", 20, Without { wide_attention: true, ..none }), ("plain", 20, plain()), ("plain", 65, plain())];
    cases.extend([1, 20, 63, 64, 65, 300].map(|window| ("usual", window, none)));
    for (kernels, window, without) in cases {
        let [cpu, gpu] = both(&gemma3(window), without);
        let name = format!("a window of {window} with {kernels} kernels");
        let (toks, pieces) = (tokens(1, 420), [1, 1, 2, 60, 1, 3, 130, 1, 200, 1]);
        let [want, got] = [&cpu, &gpu].map(|m| read(&mut session(m), &toks, &pieces, false));
        assert_within(MOST, &name, &got, &want);
        let [want, got] = [&cpu, &gpu].map(|m| read(&mut session(m), &toks[..100], &[70, 30], true));
        assert_within(MOST, &format!("{name}, every token"), &got, &want);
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
    let mut without = gemma3_whole();
    without.tensors.retain(|t| !t.name.contains(".post_"));
    let [with, without] = [gemma3_whole(), without].map(|g| both(&g, Without::default())[1].clone());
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
        ("2", decoder::gemma2_bare(), "a soft cap on the scores of the attention"),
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
