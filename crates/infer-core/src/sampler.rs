//! Token sampling. Chain order follows llama.cpp: penalties, DRY, top-n-sigma,
//! top-k, typical, top-p, min-p, XTC, temperature, then a draw. Mirostat v2 is
//! a standalone mode that replaces the truncation steps. Temperature 0 is greedy.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplerParams {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    /// Typical sampling mass; 1.0 disables it.
    pub typical_p: f32,
    /// Keep tokens within this many standard deviations of the top logit; 0 disables it.
    pub top_n_sigma: f32,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub penalty_last_n: usize,
    /// DRY repetition penalty strength; 0 disables it.
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    pub dry_penalty_last_n: usize,
    /// Tokens that reset DRY sequence matching (newline and the like).
    pub dry_breakers: Vec<u32>,
    /// XTC: chance of cutting the top choices, and the probability threshold.
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    /// 0 off, 2 for Mirostat v2.
    pub mirostat: u8,
    pub mirostat_tau: f32,
    pub mirostat_eta: f32,
    pub seed: Option<u64>,
    /// Per-token logit biases in `[-100, 100]` applied before sampling.
    pub logit_bias: Vec<(u32, f32)>,
}

impl Default for SamplerParams {
    fn default() -> Self {
        SamplerParams {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            typical_p: 1.0,
            top_n_sigma: 0.0,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            penalty_last_n: 64,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: 4096,
            dry_breakers: Vec::new(),
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            seed: None,
            logit_bias: Vec::new(),
        }
    }
}

impl SamplerParams {
    pub fn greedy() -> Self {
        SamplerParams { temperature: 0.0, ..Default::default() }
    }
}

pub struct Sampler {
    p: SamplerParams,
    rng: u64,
    history: Vec<u32>,
    mu: f32,
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

type Cand = (u32, f32);

fn desc(a: &Cand, b: &Cand) -> std::cmp::Ordering {
    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
}

/// The `k` highest scores, best first, found in one pass that keeps only a few of the vocabulary. `None` when sorting all
/// of it could give another answer: two of the best are equal, the next one is as good as the last, or none is possible.
fn best_few(logits: &[f32], k: usize) -> Option<Vec<Cand>> {
    // One more than asked for shows whether the cut falls between equal scores.
    let keep = k + 1;
    let mut best: Vec<Cand> = Vec::with_capacity(2 * keep + 32);
    // What a score must beat to be among the best. Minus infinity and NaN never do.
    let mut floor = f32::NEG_INFINITY;
    for (block, scores) in logits.chunks(32).enumerate() {
        // Most blocks hold nothing that beats the floor, and the compiler checks one with vector code.
        if !scores.iter().fold(false, |any, l| any | (*l > floor)) {
            continue;
        }
        for (i, l) in scores.iter().enumerate() {
            if *l > floor {
                best.push(((block * 32 + i) as u32, *l));
            }
        }
        if best.len() >= 2 * keep {
            best.select_nth_unstable_by(keep - 1, desc);
            best.truncate(keep);
            floor = best[keep - 1].1;
        }
    }
    best.sort_unstable_by(desc);
    best.truncate(keep);
    let one_answer = !best.is_empty() && best.windows(2).all(|w| w[0].1 > w[1].1);
    best.truncate(k);
    one_answer.then_some(best)
}

/// Sorts like a stable `sort_by(desc)` of candidates that are in id order, several times faster on a whole vocabulary:
/// three counting passes over the bits of the score. No score may be NaN.
fn sort_from_id_order(c: &mut Vec<Cand>) {
    // Rises as the score falls. Adding zero makes -0 a plain zero, which compares equal to it.
    let key = |l: f32| {
        let bits = (l + 0.0).to_bits();
        !(bits ^ if bits >> 31 == 1 { u32::MAX } else { 1 << 31 })
    };
    let mut to = c.clone();
    for shift in [0, 11, 22] {
        let digit = |x: &Cand| (key(x.1) >> shift) as usize % 2048;
        let mut at = [0; 2048];
        c.iter().for_each(|x| at[digit(x)] += 1);
        let mut before = 0;
        for n in &mut at {
            (*n, before) = (before, before + *n);
        }
        for x in c.iter() {
            to[at[digit(x)]] = *x;
            at[digit(x)] += 1;
        }
        std::mem::swap(c, &mut to);
    }
}

/// Probabilities for candidates sorted by descending logit.
fn softmax(c: &[Cand]) -> Vec<f32> {
    let max = c.first().map(|x| x.1).unwrap_or(0.0);
    let mut p: Vec<f32> = c.iter().map(|(_, l)| (l - max).exp()).collect();
    let sum: f32 = p.iter().sum();
    p.iter_mut().for_each(|x| *x /= sum);
    p
}

impl Sampler {
    pub fn new(p: SamplerParams) -> Sampler {
        let seed = p.seed.unwrap_or_else(|| {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
        });
        let mu = 2.0 * p.mirostat_tau;
        Sampler { p, rng: seed, history: Vec::new(), mu }
    }

    pub fn accept(&mut self, t: u32) {
        self.history.push(t);
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.mu = 2.0 * self.p.mirostat_tau;
    }

    pub fn prime(&mut self, toks: &[u32]) {
        self.history.extend_from_slice(toks);
    }

    fn uniform(&mut self) -> f32 {
        (splitmix(&mut self.rng) >> 40) as f32 / (1u64 << 24) as f32
    }

    fn apply_penalties(&self, logits: &mut [f32]) {
        let p = &self.p;
        if p.penalty_last_n == 0 || (p.repeat_penalty == 1.0 && p.frequency_penalty == 0.0 && p.presence_penalty == 0.0) {
            return;
        }
        let from = self.history.len().saturating_sub(p.penalty_last_n);
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for &t in &self.history[from..] {
            *counts.entry(t).or_insert(0) += 1;
        }
        for (t, n) in counts {
            if let Some(l) = logits.get_mut(t as usize) {
                *l = if *l > 0.0 { *l / p.repeat_penalty } else { *l * p.repeat_penalty };
                *l -= n as f32 * p.frequency_penalty + p.presence_penalty;
            }
        }
    }

    /// DRY: penalize tokens that would extend a sequence already present in the recent history.
    fn apply_dry(&self, logits: &mut [f32]) {
        let p = &self.p;
        let h = &self.history[self.history.len().saturating_sub(p.dry_penalty_last_n)..];
        let n = h.len();
        // A window of 0 turns DRY off, as in llama.cpp, and one token repeats nothing.
        if p.dry_multiplier <= 0.0 || n < 2 {
            return;
        }
        let last = h[n - 1];
        if p.dry_breakers.contains(&last) {
            return;
        }
        // for each earlier position j with h[j] == last, the match length is how far the text before it
        // agrees with the text before the end; the token after j would continue the repeat
        let mut best: HashMap<u32, usize> = HashMap::new();
        for j in 0..n - 1 {
            if h[j] != last {
                continue;
            }
            let mut len = 1;
            while len <= j && h[j - len] == h[n - 1 - len] && !p.dry_breakers.contains(&h[j - len]) {
                len += 1;
            }
            let next = h[j + 1];
            if p.dry_breakers.contains(&next) {
                continue;
            }
            let e = best.entry(next).or_insert(0);
            *e = (*e).max(len);
        }
        for (t, len) in best {
            if len >= p.dry_allowed_length {
                if let Some(l) = logits.get_mut(t as usize) {
                    // A long repeat overflows the power. The token must stay possible: a grammar may allow no other.
                    *l -= (p.dry_multiplier * p.dry_base.powi((len - p.dry_allowed_length) as i32)).min(f32::MAX);
                }
            }
        }
    }

    fn apply_logit_bias(&self, logits: &mut [f32]) {
        for &(id, bias) in &self.p.logit_bias {
            if let Some(l) = logits.get_mut(id as usize) {
                if bias <= -100.0 {
                    *l = f32::NEG_INFINITY;
                } else if bias.is_finite() {
                    *l += bias.clamp(-100.0, 100.0);
                }
            }
        }
    }

    pub fn sample(&mut self, logits: &mut [f32]) -> u32 {
        self.apply_penalties(logits);
        self.apply_dry(logits);
        self.apply_logit_bias(logits);
        if self.p.temperature <= 0.0 {
            return argmax(logits);
        }
        let k = self.p.top_k as usize;
        let by_deviation = self.p.top_n_sigma > 0.0;
        // Usually only the best few of a large vocabulary matter, and they are quicker to find on their own.
        let few = self.p.mirostat != 2 && !by_deviation && k > 0 && k < logits.len() / 8;
        let mut c = match few.then(|| best_few(logits, k)).flatten() {
            Some(c) => c,
            None => {
                // A grammar rules tokens out with minus infinity.
                let mut c: Vec<Cand> = logits.iter().enumerate().map(|(i, l)| (i as u32, *l)).filter(|c| c.1 > f32::NEG_INFINITY).collect();
                if c.is_empty() {
                    return argmax(logits);
                }
                if self.p.mirostat == 2 {
                    return self.mirostat2(c);
                }
                if by_deviation {
                    let n = c.len() as f32;
                    let max = c.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
                    let mean = c.iter().map(|x| x.1).sum::<f32>() / n;
                    let sd = (c.iter().map(|x| (x.1 - mean).powi(2)).sum::<f32>() / n).sqrt();
                    let floor = max - self.p.top_n_sigma * sd;
                    // Scores too large to have a deviation say nothing about it.
                    if floor.is_finite() {
                        c.retain(|x| x.1 >= floor);
                    }
                }
                if k > 0 && k < c.len() {
                    c.select_nth_unstable_by(k - 1, desc);
                    c.truncate(k);
                    c.sort_by(desc);
                } else {
                    sort_from_id_order(&mut c);
                }
                c
            }
        };
        if self.p.typical_p < 1.0 {
            c = typical(c, self.p.typical_p);
        }
        let probs = softmax(&c);
        let mut keep = c.len();
        if self.p.top_p < 1.0 {
            let mut cum = 0.0;
            for (i, p) in probs.iter().enumerate() {
                cum += p;
                if cum >= self.p.top_p {
                    keep = keep.min(i + 1);
                    break;
                }
            }
        }
        if self.p.min_p > 0.0 {
            let thr = probs[0] * self.p.min_p;
            let n = probs.iter().take_while(|p| **p >= thr).count();
            keep = keep.min(n.max(1));
        }
        c.truncate(keep);
        if self.p.xtc_probability > 0.0 && c.len() > 1 && self.uniform() < self.p.xtc_probability {
            // exclude every token above the threshold except the least likely of them
            let probs = softmax(&c);
            let above = probs.iter().take_while(|p| **p >= self.p.xtc_threshold).count();
            if above > 1 {
                c.drain(..above - 1);
            }
        }
        self.draw(&c, self.p.temperature)
    }

    fn draw(&mut self, c: &[Cand], temp: f32) -> u32 {
        let max = c[0].1;
        let w: Vec<f32> = c.iter().map(|(_, l)| ((l - max) / temp).exp()).collect();
        let total: f32 = w.iter().sum();
        let mut r = self.uniform() * total;
        for (i, wi) in w.iter().enumerate() {
            r -= wi;
            if r <= 0.0 {
                return c[i].0;
            }
        }
        c[0].0
    }

    fn mirostat2(&mut self, mut c: Vec<Cand>) -> u32 {
        sort_from_id_order(&mut c);
        let probs = softmax(&c);
        // drop tokens whose surprise exceeds mu, always keeping the best
        let keep = probs.iter().take_while(|p| -p.log2() <= self.mu).count().max(1);
        c.truncate(keep);
        let id = self.draw(&c, 1.0);
        let p = softmax(&c);
        let chosen = c.iter().position(|x| x.0 == id).map(|i| p[i]).unwrap_or(1.0);
        self.mu -= self.p.mirostat_eta * (-chosen.log2() - self.p.mirostat_tau);
        id
    }
}

/// Locally typical sampling: keep the tokens whose surprise is closest to the entropy.
fn typical(c: Vec<Cand>, mass: f32) -> Vec<Cand> {
    let probs = softmax(&c);
    let entropy: f32 = probs.iter().filter(|p| **p > 0.0).map(|p| -p * p.ln()).sum();
    let mut order: Vec<usize> = (0..c.len()).collect();
    let dev = |i: usize| (-probs[i].max(1e-30).ln() - entropy).abs();
    order.sort_by(|a, b| dev(*a).partial_cmp(&dev(*b)).unwrap_or(std::cmp::Ordering::Equal));
    let mut cum = 0.0;
    let mut out = Vec::new();
    for i in order {
        out.push(c[i]);
        cum += probs[i];
        if cum >= mass {
            break;
        }
    }
    out.sort_by(desc);
    out
}

pub fn argmax(l: &[f32]) -> u32 {
    let (mut best, mut at) = (f32::NEG_INFINITY, 0);
    for (i, block) in l.chunks(1024).enumerate() {
        // One running maximum per lane, which the compiler turns into vector code.
        let mut lanes = [f32::NEG_INFINITY; 16];
        let chunks = block.chunks_exact(16);
        let rest = chunks.remainder();
        for c in chunks {
            for (m, v) in lanes.iter_mut().zip(c) {
                *m = if *v > *m { *v } else { *m };
            }
        }
        for v in lanes.iter().chain(rest) {
            if *v > best {
                (best, at) = (*v, i * 1024);
            }
        }
    }
    (at + l[at..].iter().position(|v| *v == best).unwrap_or(0)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(seed: u64) -> SamplerParams {
        SamplerParams { seed: Some(seed), top_k: 0, top_p: 1.0, min_p: 0.0, ..Default::default() }
    }

    #[test]
    fn greedy_picks_max() {
        let mut s = Sampler::new(SamplerParams::greedy());
        assert_eq!(s.sample(&mut [0.1, 3.0, 0.5]), 1);
    }

    #[test]
    fn logit_bias_forces_and_bans_tokens() {
        let mut ban = Sampler::new(SamplerParams { logit_bias: vec![(1, -100.0)], ..SamplerParams::greedy() });
        assert_eq!(ban.sample(&mut [0.1, 500.0, 0.5]), 2);

        let mut force = Sampler::new(SamplerParams { logit_bias: vec![(0, 100.0)], ..SamplerParams::greedy() });
        assert_eq!(force.sample(&mut [0.1, 3.0, 0.5]), 0);

        let mut safe =
            Sampler::new(SamplerParams { logit_bias: vec![(99, 100.0), (1, f32::NAN), (2, f32::INFINITY)], ..SamplerParams::greedy() });
        assert_eq!(safe.sample(&mut [0.1, 3.0, 0.5]), 1);
    }

    #[test]
    fn scores_without_a_choice_do_not_panic() {
        for logits in [[f32::NEG_INFINITY; 3], [f32::NAN; 3], [f32::MAX, -f32::MAX, 0.0], [f32::INFINITY, 1.0, 0.0]] {
            for (mirostat, top_n_sigma) in [(0, 0.0), (0, 1.0), (2, 0.0)] {
                let mut s = Sampler::new(SamplerParams { mirostat, top_n_sigma, temperature: 1.0, ..plain(1) });
                assert!(s.sample(&mut logits.clone()) < 3);
            }
        }
    }

    #[test]
    fn extreme_settings_and_scores_give_a_token_of_the_vocabulary() {
        const ODD: [f32; 11] = [0.0, -1.0, 0.5, 2.0, 1e-45, 1e30, f32::MAX, -f32::MAX, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        const COUNTS: [usize; 6] = [0, 1, 2, 5, 40, usize::MAX];
        let mut state = 1u64;
        for case in 0..20_000 {
            let mut next = |n: usize| (splitmix(&mut state) % n as u64) as usize;
            let mut p = SamplerParams { seed: Some(case), ..Default::default() };
            for slot in [
                &mut p.temperature,
                &mut p.top_p,
                &mut p.min_p,
                &mut p.typical_p,
                &mut p.top_n_sigma,
                &mut p.repeat_penalty,
                &mut p.frequency_penalty,
                &mut p.presence_penalty,
                &mut p.dry_multiplier,
                &mut p.dry_base,
                &mut p.xtc_probability,
                &mut p.xtc_threshold,
                &mut p.mirostat_tau,
                &mut p.mirostat_eta,
            ] {
                if next(3) == 0 {
                    *slot = ODD[next(ODD.len())];
                }
            }
            for slot in [&mut p.penalty_last_n, &mut p.dry_allowed_length, &mut p.dry_penalty_last_n] {
                if next(3) == 0 {
                    *slot = COUNTS[next(COUNTS.len())];
                }
            }
            p.top_k = [0, 1, 40, u32::MAX][next(4)];
            p.mirostat = [0, 0, 2][next(3)];
            p.dry_breakers = (0..next(3)).map(|_| next(4) as u32).collect();
            let n = [1, 2, 10, 400][next(4)];
            let mut s = Sampler::new(p.clone());
            s.prime(&(0..next(30)).map(|_| next(4) as u32).collect::<Vec<_>>());
            for _ in 0..3 {
                let mut l: Vec<f32> =
                    (0..n).map(|_| if next(8) == 0 { ODD[next(ODD.len())] } else { next(1000) as f32 / 50.0 - 10.0 }).collect();
                let t = s.sample(&mut l);
                assert!((t as usize) < n, "case {case}: {t} of {n} with {p:?}");
                s.accept(t);
            }
        }
    }

    #[test]
    fn argmax_takes_the_first_of_equal_maxima() {
        let mut l: Vec<f32> = (0..3000).map(|i| -((i * 37 % 101) as f32) - 1.0).collect();
        for at in [2990, 1024, 1023, 3] {
            l[at] = 5.0;
            assert_eq!(argmax(&l), at as u32);
        }
        l[60] = f32::NAN;
        assert_eq!(argmax(&l), 3);
        assert_eq!(argmax(&[f32::NEG_INFINITY; 20]), 0);
    }

    #[test]
    fn counting_passes_order_like_a_stable_sort() {
        let odd = [0.0, -0.0, 1.0, -1.0, f32::INFINITY, f32::MAX, -f32::MAX, f32::MIN_POSITIVE, -1e-45, 1e-45];
        let mut state = 1u64;
        for n in [0, 1, 2, 10, 100, 5000] {
            // Few different scores make many ties, and any bits make every digit matter.
            let c: Vec<Cand> = (0..n)
                .map(|i| {
                    let r = splitmix(&mut state);
                    let l = match r % 3 {
                        0 => odd[(r >> 8) as usize % odd.len()],
                        1 => f32::from_bits((r >> 32) as u32),
                        _ => ((r >> 8) % 7) as f32 - 3.0,
                    };
                    (i, if l.is_nan() { 2.0 } else { l })
                })
                .collect();
            let (mut counted, mut stable) = (c.clone(), c);
            sort_from_id_order(&mut counted);
            stable.sort_by(desc);
            let bits = |c: &[Cand]| c.iter().map(|x| (x.0, x.1.to_bits())).collect::<Vec<_>>();
            assert_eq!(bits(&counted), bits(&stable));
        }
    }

    #[test]
    fn the_best_few_are_those_of_sorting_everything() {
        let mut state = 1u64;
        let mut found = 0;
        for round in 0..4000 {
            let mut next = |n: u64| splitmix(&mut state) % n;
            let n = 1 + next(3000) as usize;
            let k = 1 + next(60) as usize;
            // Every other round has few levels, so that many scores are equal.
            let levels = if round % 2 == 0 { 1 << 24 } else { 50 };
            let mut logits: Vec<f32> = (0..n)
                .map(|_| match next(40) {
                    0 => f32::NEG_INFINITY,
                    1 => f32::NAN,
                    2 if round % 3 == 0 => f32::INFINITY,
                    _ => next(levels) as f32 / levels as f32 * 20.0 - 10.0,
                })
                .collect();
            // Rising scores replace the floor most often.
            if round % 5 == 0 {
                logits.sort_by(f32::total_cmp);
            }
            let mut all: Vec<Cand> = (0..).zip(logits.iter().copied()).filter(|c| c.1 > f32::NEG_INFINITY).collect();
            all.sort_by(desc);
            let tie = all[..all.len().min(k + 1)].windows(2).any(|w| w[0].1 == w[1].1);
            let few = best_few(&logits, k);
            assert_eq!(few.is_none(), tie || all.is_empty(), "round {round}");
            if let Some(few) = few {
                all.truncate(k);
                assert_eq!(few, all, "round {round}");
                found += 1;
            }
        }
        assert!(found > 1000, "{found}");
    }

    #[test]
    fn seeded_is_deterministic() {
        let l = [1.0, 1.1, 0.9, 1.05, 0.2];
        let run = || {
            let mut s = Sampler::new(plain(7));
            (0..20).map(|_| s.sample(&mut l.clone())).collect::<Vec<u32>>()
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn top_k_one_is_greedy() {
        let mut s = Sampler::new(SamplerParams { top_k: 1, seed: Some(1), ..Default::default() });
        for _ in 0..10 {
            assert_eq!(s.sample(&mut [0.1, 3.0, 0.5]), 1);
        }
    }

    #[test]
    fn repeat_penalty_changes_pick() {
        let mut s = Sampler::new(SamplerParams { temperature: 0.0, repeat_penalty: 2.0, ..Default::default() });
        s.accept(1);
        assert_eq!(s.sample(&mut [1.2, 2.0, 0.5]), 0);
    }

    #[test]
    fn frequency_and_presence_penalties() {
        let mut s = Sampler::new(SamplerParams { temperature: 0.0, frequency_penalty: 0.5, presence_penalty: 0.5, ..Default::default() });
        s.prime(&[1, 1, 1]);
        // token 1 loses 3 * 0.5 + 0.5 = 2.0
        assert_eq!(s.sample(&mut [1.0, 2.5, 0.5]), 0);
    }

    #[test]
    fn dry_breaks_a_loop() {
        let mut s = Sampler::new(SamplerParams { temperature: 0.0, dry_multiplier: 5.0, dry_allowed_length: 2, ..Default::default() });
        // history "7 8 9 7 8": 9 would repeat the sequence
        s.prime(&[7, 8, 9, 7, 8]);
        let mut l = vec![0.0; 10];
        l[9] = 3.0;
        l[4] = 2.0;
        assert_eq!(s.sample(&mut l), 4);
    }

    #[test]
    fn dry_leaves_the_only_token_of_a_long_repeat_possible() {
        let mut s = Sampler::new(SamplerParams { temperature: 0.0, dry_multiplier: 1.0, ..Default::default() });
        s.prime(&[7; 400]);
        // A grammar allows token 7 and no other.
        let mut l = vec![f32::NEG_INFINITY; 10];
        l[7] = 1.0;
        assert_eq!(s.sample(&mut l), 7);
    }

    #[test]
    fn dry_off_keeps_loop() {
        let mut s = Sampler::new(SamplerParams { temperature: 0.0, ..Default::default() });
        s.prime(&[7, 8, 9, 7, 8]);
        let mut l = vec![0.0; 10];
        l[9] = 3.0;
        l[4] = 2.0;
        assert_eq!(s.sample(&mut l), 9);
    }

    #[test]
    fn top_n_sigma_cuts_outliers() {
        let p = SamplerParams { top_n_sigma: 1.0, ..plain(3) };
        let mut s = Sampler::new(p);
        for _ in 0..50 {
            let mut l = vec![0.0f32; 20];
            l[5] = 10.0;
            assert_eq!(s.sample(&mut l), 5);
        }
    }

    #[test]
    fn typical_keeps_expected_surprise() {
        let c: Vec<Cand> = vec![(0, 3.0), (1, 2.0), (2, 1.0), (3, 0.0)];
        let out = typical(c, 0.5);
        assert!(!out.is_empty() && out.len() < 4);
    }

    #[test]
    fn xtc_removes_top_choice() {
        let p = SamplerParams { xtc_probability: 1.0, xtc_threshold: 0.2, ..plain(9) };
        let mut s = Sampler::new(p);
        let mut hit_top = false;
        for _ in 0..200 {
            // two tokens above 0.2: the more likely one is removed
            let t = s.sample(&mut [3.0, 2.9, -20.0, -20.0]);
            hit_top |= t == 0;
        }
        assert!(!hit_top);
    }

    #[test]
    fn mirostat2_tracks_target() {
        let p = SamplerParams { mirostat: 2, mirostat_tau: 2.0, ..plain(11) };
        let mut s = Sampler::new(p);
        let base: Vec<f32> = (0..100).map(|i| -(i as f32) * 0.2).collect();
        for _ in 0..200 {
            let t = s.sample(&mut base.clone());
            assert!((t as usize) < 100);
        }
        assert!(s.mu.is_finite());
    }
}
