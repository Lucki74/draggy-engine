//! The graph against the CPU on random models, with cuts, checkpoints and two chats that take turns. A memory that isn't
//! put back or belongs to the other chat gives wrong text without an error, so only a comparison shows it.

use super::linear::common::{model as build, wide, Sizes};
use super::linear::{both, session, tokens};
use super::{distance, no_gpu, Rng};
use infer_vulkan::graph::Without;

/// The largest distance of 291 steps on 28 such models was 0.0000056.
const MOST: f64 = 1e-4;

/// The graph refuses the full attention of these models, so all layers have linear attention. The weights are floats, as
/// 8-bit ones are rounded differently on both sides. Every card has kernels for these head sizes.
fn sizes(pick: &mut impl FnMut(usize) -> usize) -> Sizes {
    let key_heads = 1 + pick(4);
    Sizes {
        state: [32, 64, 96, 128][pick(4)],
        kernel: 2 + pick(9),
        key_heads,
        value_heads: key_heads * (1 + pick(3)),
        joined: pick(2) == 0,
        layers: vec![true; 1 + pick(2)],
        ..wide()
    }
}

#[test]
fn random_models_and_chats_match_the_cpu() {
    if no_gpu() {
        return;
    }
    // Chosen for different sizes and enough cuts of both kinds.
    for seed in [3u64, 7] {
        let (mut to_start, mut to_checkpoint, mut worst) = (0, 0, 0f64);
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut pick = |n: usize| (rng.next() >> 20) as usize % n;
        let s = sizes(&mut pick);
        let model = format!("seed {seed}, heads {}/{} of {}, kernel {}", s.key_heads, s.value_heads, s.state, s.kernel);
        let [cpu, gpu] = both(&build(&s), Without { subgroup_64: true, ..Without::default() });
        let mut chats = [(); 2].map(|_| [session(&cpu), session(&gpu)]);
        for step in 0..60 {
            let which = pick(2);
            let [on_cpu, on_gpu] = &mut chats[which];
            let len = on_cpu.len();
            match pick(8) {
                0 | 1 => {
                    on_cpu.checkpoint();
                    on_gpu.checkpoint();
                }
                2 | 3 if len > 0 => {
                    let n = len - 1 - pick(len.min(40));
                    let left = on_cpu.truncate(n);
                    assert_eq!(on_gpu.truncate(n), left, "{model}, step {step}");
                    *if left == 0 { &mut to_start } else { &mut to_checkpoint } += 1;
                }
                _ => {
                    let (n, all) = ([1, 1, 2, 3, 5, 9, 33, 70][pick(8)], pick(3) == 0);
                    let toks = tokens(pick(1000) as u32, n);
                    let [want, got] = [on_cpu, on_gpu].map(|s| s.forward(&toks, all).unwrap());
                    assert_eq!(want.len(), got.len());
                    let row = want.len() / if all { n } else { 1 };
                    for (t, (want, got)) in want.chunks(row).zip(got.chunks(row)).enumerate() {
                        let off = distance(got, want);
                        worst = worst.max(off);
                        assert!(off < MOST, "{model}, step {step}, chat {which}, {n} tokens after {len}, result {t}: {off:.1e} away");
                    }
                }
            }
        }
        println!("{model}: {to_start} cuts to the start, {to_checkpoint} to a checkpoint, {worst:.1e} away at most");
        assert!(to_start > 2 && to_checkpoint > 2, "{model}: too few cuts");
    }
}
