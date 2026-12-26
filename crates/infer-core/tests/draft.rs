//! Speculation on guessed tokens, on a small model with made-up weights.

mod common;

use common::compare::load;
use common::decoder::granite;
use infer_core::generate::{generate_steered, Steer, Stop};
use infer_core::model::Session;
use infer_core::sampler::{Sampler, SamplerParams};

/// Takes its tokens from a list, so that the guesses are known.
struct Script(std::array::IntoIter<u32, 8>);

impl Steer for Script {
    fn pick(&mut self, _: &mut Sampler, _: &mut [f32]) -> u32 {
        self.0.next().unwrap()
    }
    fn token(&mut self, _: u32) -> bool {
        true
    }
}

/// Guessed tokens are in the cache before they are chosen, and must not count towards a full context.
#[test]
fn a_draft_does_not_fill_the_context_early() {
    let m = load(&granite());
    let prompt = [5, 6, 7, 8, 9, 5, 6, 7];
    // Right guesses all the way, then a wrong one.
    for picks in [[8, 9, 5, 6, 7, 8, 9, 5], [8, 9, 10, 11, 12, 13, 14, 15]] {
        let run = |draft: usize| {
            let mut s = Session::new(m.clone(), 12);
            let mut sampler = Sampler::new(SamplerParams::greedy());
            let st = generate_steered(&mut s, &prompt, &mut sampler, 8, draft, &mut Script(picks.into_iter())).unwrap();
            (st.new_tokens, st.stop)
        };
        assert_eq!(run(0), (5, Stop::ContextFull));
        assert_eq!(run(4), run(0));
    }
}
