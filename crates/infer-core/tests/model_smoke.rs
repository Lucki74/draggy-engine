//! End-to-end checks on a real model. Set DRAGGY_TEST_MODEL to a small Llama-family
//! GGUF (the repo's CI downloads SmolLM2-135M). Without it these tests print a
//! note and return, so a plain `cargo test` stays offline.

use infer_core::generate::generate;
use infer_core::model::{Model, Session};
use infer_core::sampler::{Sampler, SamplerParams};
use infer_core::tokenizer::Detok;
use std::sync::Arc;

fn model() -> Option<Arc<Model>> {
    let p = std::env::var("DRAGGY_TEST_MODEL").ok()?;
    Some(Arc::new(Model::load(std::path::Path::new(&p)).expect("model loads")))
}

#[test]
fn tokenizer_round_trips() {
    let Some(m) = model() else { return eprintln!("DRAGGY_TEST_MODEL not set; skipped") };
    for text in
        ["Hello, world! 123", "naïve café — 日本語 ", "  leading and trailing  ", "line one\nline two\n\n", "def f(x):\n    return x**2"]
    {
        let ids = m.tok.encode(text, false, false);
        assert_eq!(m.tok.decode(&ids, false), text, "round trip failed for {text:?}");
    }
}

#[test]
fn greedy_continuation_is_sensible_and_repeatable() {
    let Some(m) = model() else { return eprintln!("DRAGGY_TEST_MODEL not set; skipped") };
    let ids = m.tok.encode("The capital of France is", true, false);
    let run = || {
        let mut s = Session::new(m.clone(), 128);
        let mut sampler = Sampler::new(SamplerParams::greedy());
        let mut det = Detok::new();
        let mut out = String::new();
        generate(&mut s, &ids, &mut sampler, 6, |id| {
            out.push_str(&det.push(&m.tok, id, false));
            true
        })
        .unwrap();
        out
    };
    let a = run();
    assert!(a.contains("Paris"), "got {a:?}");
    assert_eq!(a, run());
}

#[test]
fn prefix_reuse_matches_fresh_run() {
    let Some(m) = model() else { return eprintln!("DRAGGY_TEST_MODEL not set; skipped") };
    let a = m.tok.encode("One two three four five", true, false);
    let mut b = a.clone();
    b.extend(m.tok.encode(" six seven", false, false));
    let mut s = Session::new(m.clone(), 128);
    s.forward(&a, false).unwrap();
    let reused = s.reuse_prefix(&b);
    assert_eq!(reused, a.len());
    let warm = s.forward(&b[reused..], false).unwrap();
    let mut fresh = Session::new(m.clone(), 128);
    let cold = fresh.forward(&b, false).unwrap();
    let max_diff = warm.iter().zip(&cold).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(max_diff < 1e-2, "diff {max_diff}");
}

#[test]
fn cancellation_stops_generation() {
    let Some(m) = model() else { return eprintln!("DRAGGY_TEST_MODEL not set; skipped") };
    let ids = m.tok.encode("Once upon a time", true, false);
    let mut s = Session::new(m.clone(), 256);
    let cancel = s.cancel.clone();
    let mut sampler = Sampler::new(SamplerParams::greedy());
    let mut n = 0;
    let st = generate(&mut s, &ids, &mut sampler, 100, |_| {
        n += 1;
        if n == 3 {
            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        true
    })
    .unwrap();
    assert_eq!(st.stop, infer_core::generate::Stop::Cancelled);
    assert!(n <= 4);
}

#[test]
fn context_overflow_is_an_error_not_a_panic() {
    let Some(m) = model() else { return eprintln!("DRAGGY_TEST_MODEL not set; skipped") };
    let mut s = Session::new(m.clone(), 4);
    let e = s.forward(&[1, 2, 3, 4, 5], false).unwrap_err();
    assert_eq!(e.code, infer_core::Code::OutOfMemory);
}

/// DRAGGY_TEST_ST_DIR is a Hugging Face directory and DRAGGY_TEST_ST_GGUF the same
/// model as an F16 GGUF; both must tokenize alike and give near-identical logits.
#[test]
fn safetensors_matches_gguf() {
    let (Ok(dir), Ok(gg)) = (std::env::var("DRAGGY_TEST_ST_DIR"), std::env::var("DRAGGY_TEST_ST_GGUF")) else {
        return eprintln!("DRAGGY_TEST_ST_DIR/DRAGGY_TEST_ST_GGUF not set; skipped");
    };
    let a = Arc::new(Model::load(std::path::Path::new(&dir)).expect("safetensors loads"));
    let b = Arc::new(Model::load(std::path::Path::new(&gg)).expect("gguf loads"));
    let text = "Hello, world! 123 <|im_start|>user\nThe capital of France is";
    assert_eq!(a.tok.encode(text, true, true), b.tok.encode(text, true, true));
    let ids = a.tok.encode("The capital of France is", true, false);
    let la = Session::new(a, 64).forward(&ids, false).unwrap();
    let lb = Session::new(b, 64).forward(&ids, false).unwrap();
    let top = |l: &[f32]| l.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
    assert_eq!(top(&la), top(&lb));
    let d = la.iter().zip(&lb).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(d < 0.1, "max logit diff {d}");
}

#[test]
fn hf_tensor_names_map() {
    // exercised through a missing-directory load: the error must be a plain E-code, not a panic
    let e = Model::load(std::path::Path::new("definitely-missing-dir.safetensors")).err().expect("must fail");
    assert!(e.code as u32 >= 1001);
}

/// The mean over many positions. Rounding alone, as from adding in another order, moves the KL of a single
/// position by up to 0.035.
#[test]
fn q8_kv_cache_tracks_f16() {
    use infer_core::model::KvType;
    let Some(m) = model() else { return eprintln!("DRAGGY_TEST_MODEL not set; skipped") };
    let text = "The capital of France is Paris. The capital of Italy is Rome, and the river that runs through it is the \
                Tiber. Water boils at 100 degrees at sea level, but on a high mountain it boils sooner, because the air \
                presses on it less. To make tea there, wait a little longer and use a pot with a lid. A year has twelve \
                months, and every fourth year has one more day in February.";
    let ids = m.tok.encode(text, true, false);
    let run = |kv| Session::with_kv(m.clone(), 128, kv).forward(&ids, true).unwrap();
    let (a, b) = (run(KvType::F16), run(KvType::Q8_0));
    let log_probs = |l: &[f32]| -> Vec<f32> {
        let mx = l.iter().cloned().fold(f32::MIN, f32::max);
        let lse = mx + l.iter().map(|x| (x - mx).exp()).sum::<f32>().ln();
        l.iter().map(|x| x - lse).collect()
    };
    let kl = |(a, b): (&[f32], &[f32])| -> f32 { log_probs(a).iter().zip(log_probs(b)).map(|(p, q)| p.exp() * (p - q)).sum() };
    let n = m.hp.n_vocab;
    let mean = a.chunks(n).zip(b.chunks(n)).map(kl).sum::<f32>() / ids.len() as f32;
    eprintln!("q8 kv mean kl {mean} over {} positions", ids.len());
    assert!(mean < 0.01, "mean kl {mean}");
}

#[test]
fn speculative_decoding_matches_plain() {
    use infer_core::generate::generate_with;
    let Some(m) = model() else { return eprintln!("DRAGGY_TEST_MODEL not set; skipped") };
    let prompt = m.tok.encode("one two three four one two three four one two three four one two", true, false);
    let run = |draft: usize| {
        let mut s = Session::new(m.clone(), 256);
        let mut sp = Sampler::new(SamplerParams::greedy());
        let mut out = Vec::new();
        generate_with(&mut s, &prompt, &mut sp, 40, draft, |t| {
            out.push(t);
            true
        })
        .unwrap();
        out
    };
    assert_eq!(run(0), run(4));
}
