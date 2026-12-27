//! Prompt lookup drafting in the reply loop, on a small model with made-up weights.

mod common;

use common::compare::load;
use common::decoder::qwen3;
use infer_core::generate::{generate_steered, Steer, Stop};
use infer_core::model::Session;
use infer_core::sampler::{Sampler, SamplerParams};

/// Writes tokens that go on repeating the prompt, so that most guesses are right.
struct Repeat<'a> {
    words: &'a [u32],
    written: Vec<u32>,
    wrong_at: usize,
}

impl Steer for Repeat<'_> {
    fn pick(&mut self, _: &mut Sampler, _: &mut [f32]) -> u32 {
        let n = self.written.len();
        let id = if n % self.wrong_at == self.wrong_at - 1 { self.words[0] } else { self.words[n % self.words.len()] };
        self.written.push(id);
        id
    }

    fn token(&mut self, _: u32) -> bool {
        true
    }
}

#[test]
fn a_draft_leaves_no_guesses_in_the_cache() {
    let m = load(&qwen3());
    let words = [5, 6, 7, 8];
    let prompt = words.repeat(4);
    let run = |max_new: usize, draft: usize| {
        let mut s = Session::new(m.clone(), prompt.len() + 64);
        assert!(s.cuts_ends());
        let mut steer = Repeat { words: &words, written: Vec::new(), wrong_at: 7 };
        let stats = generate_steered(&mut s, &prompt, &mut Sampler::new(SamplerParams::greedy()), max_new, draft, &mut steer);
        let stats = stats.unwrap();
        assert!(stats.stop == Stop::MaxTokens);
        (stats.new_tokens, s.len())
    };
    for max_new in 1..16 {
        assert_eq!(run(max_new, 0), run(max_new, 8), "at most {max_new} tokens");
    }
}
