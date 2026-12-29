//! NEON and SDOT dot products for Q2_K (84 B/block) and Q3_K (110 B/block) weights times Q8_K (292 B/block) activations.

use half::f16;
use std::arch::aarch64::*;

/// Adds the products of 16 bytes to four sums, as SDOT does. A pair is added in 32 bits, where two products of -128 fit.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn add_pairs(sums: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let sums = vpadalq_s16(sums, vmull_s8(vget_low_s8(a), vget_low_s8(b)));
    vpadalq_s16(sums, vmull_high_s8(a, b))
}

/// SDOT through assembly, because `vdotq_s32` is newer than the oldest Rust the engine builds with.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot(mut sums: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    std::arch::asm!(
        "sdot {s:v}.4s, {a:v}.16b, {b:v}.16b",
        s = inout(vreg) sums,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
    );
    sums
}

#[inline(always)]
unsafe fn f16_at(p: *const u8) -> f32 {
    f16::from_bits((p as *const u16).read_unaligned()).to_f32()
}

macro_rules! extra_kernels {
    ($name:ident, $features:literal, $add:ident) => {
        pub mod $name {
            use super::*;

            /// A row of Q2_K weights (84 bytes/block) times one Q8_K activation row (292 bytes/block).
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` Q2_K blocks and `a` as many Q8_K blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_q2k(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let mask = vdupq_n_u8(3);
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 84), a.add(i * 292));
                    let mut total = vdupq_n_s32(0);
                    let mut offsets = 0i32;
                    let mut is = 0usize;
                    for half_block in 0..2 {
                        let q0 = vld1q_u8(w.add(16 + half_block * 32));
                        let q1 = vld1q_u8(w.add(16 + half_block * 32 + 16));
                        macro_rules! group {
                            ($q:expr, 0) => {{
                                let q = vreinterpretq_s8_u8(vandq_u8($q, mask));
                                let x = vld1q_s8(a.add(4 + is * 16) as *const i8);
                                let sc = *w.add(is);
                                let dl = (sc & 0xF) as i32;
                                let ml = (sc >> 4) as i32;
                                let bsum = (a.add(260 + is * 2) as *const i16).read_unaligned() as i32;
                                total = vmlaq_n_s32(total, $add(vdupq_n_s32(0), q, x), dl);
                                offsets += bsum * ml;
                                is += 1;
                            }};
                            ($q:expr, $shift:expr) => {{
                                let q = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<$shift>($q), mask));
                                let x = vld1q_s8(a.add(4 + is * 16) as *const i8);
                                let sc = *w.add(is);
                                let dl = (sc & 0xF) as i32;
                                let ml = (sc >> 4) as i32;
                                let bsum = (a.add(260 + is * 2) as *const i16).read_unaligned() as i32;
                                total = vmlaq_n_s32(total, $add(vdupq_n_s32(0), q, x), dl);
                                offsets += bsum * ml;
                                is += 1;
                            }};
                        }
                        group!(q0, 0);
                        group!(q1, 0);
                        group!(q0, 2);
                        group!(q1, 2);
                        group!(q0, 4);
                        group!(q1, 4);
                        group!(q0, 6);
                        group!(q1, 6);
                    }
                    let dy = (a as *const f32).read_unaligned();
                    let d = f16_at(w.add(80));
                    let dmin = f16_at(w.add(82));
                    s += dy * d * vaddvq_s32(total) as f32 - dy * dmin * offsets as f32;
                }
                s
            }

            /// A row of Q3_K weights (110 bytes/block) times one Q8_K activation row (292 bytes/block).
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` Q3_K blocks and `a` as many Q8_K blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_q3k(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let (mask, four) = (vdupq_n_u8(3), vdupq_n_u8(4));
                let (k1, k2) = (0x03030303u32, 0x0f0f0f0fu32);
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 110), a.add(i * 292));
                    let a0 = (w.add(96) as *const u32).read_unaligned();
                    let a1 = (w.add(100) as *const u32).read_unaligned();
                    let tmp = (w.add(104) as *const u32).read_unaligned();
                    let aux = [
                        (a0 & k2) | ((tmp & k1) << 4),
                        (a1 & k2) | (((tmp >> 2) & k1) << 4),
                        ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4),
                        ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4),
                    ];
                    let hm0 = vld1q_u8(w);
                    let hm1 = vld1q_u8(w.add(16));
                    let mut total = vdupq_n_s32(0);
                    let mut is = 0usize;
                    let mut bit = 1u8;
                    for half_block in 0..2 {
                        let q0 = vld1q_u8(w.add(32 + half_block * 32));
                        let q1 = vld1q_u8(w.add(32 + half_block * 32 + 16));
                        macro_rules! group {
                            ($q:expr, $hm:expr, 0) => {{
                                let lo = vandq_u8($q, mask);
                                let sub = vbicq_u8(four, vtstq_u8($hm, vdupq_n_u8(bit)));
                                let q = vsubq_s8(vreinterpretq_s8_u8(lo), vreinterpretq_s8_u8(sub));
                                let x = vld1q_s8(a.add(4 + is * 16) as *const i8);
                                let sc = (aux[is / 4] >> (8 * (is % 4))) as u8 as i8 as i32 - 32;
                                total = vmlaq_n_s32(total, $add(vdupq_n_s32(0), q, x), sc);
                                is += 1;
                            }};
                            ($q:expr, $hm:expr, $shift:expr) => {{
                                let lo = vandq_u8(vshrq_n_u8::<$shift>($q), mask);
                                let sub = vbicq_u8(four, vtstq_u8($hm, vdupq_n_u8(bit)));
                                let q = vsubq_s8(vreinterpretq_s8_u8(lo), vreinterpretq_s8_u8(sub));
                                let x = vld1q_s8(a.add(4 + is * 16) as *const i8);
                                let sc = (aux[is / 4] >> (8 * (is % 4))) as u8 as i8 as i32 - 32;
                                total = vmlaq_n_s32(total, $add(vdupq_n_s32(0), q, x), sc);
                                is += 1;
                            }};
                        }
                        macro_rules! pair {
                            ($shift:tt) => {{
                                group!(q0, hm0, $shift);
                                group!(q1, hm1, $shift);
                                bit <<= 1;
                            }};
                        }
                        pair!(0);
                        pair!(2);
                        pair!(4);
                        pair!(6);
                    }
                    let dy = (a as *const f32).read_unaligned();
                    let d_all = f16_at(w.add(108));
                    s += d_all * dy * vaddvq_s32(total) as f32;
                }
                s
            }
        }
    };
}

extra_kernels!(base, "neon", add_pairs);
extra_kernels!(dotprod, "neon,dotprod", sdot);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{vec_dot, GgmlType};

    fn make_q8k(blocks: usize, seed: u64) -> Vec<u8> {
        let mut x = seed;
        let mut next = || -> u8 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        };
        let mut act = vec![0u8; blocks * 292];
        for b in 0..blocks {
            let base = b * 292;
            let dy = 0.03125f32 + (b as f32) * 0.015625;
            act[base..base + 4].copy_from_slice(&dy.to_le_bytes());
            for g in 0..16 {
                let mut sum = 0i16;
                for l in 0..16 {
                    let q = match (b, g) {
                        (0, 0) if l % 2 == 0 => -128i8,
                        (0, 0) => 127i8,
                        _ => next() as i8,
                    };
                    act[base + 4 + g * 16 + l] = q as u8;
                    sum += q as i16;
                }
                act[base + 260 + g * 2..base + 262 + g * 2].copy_from_slice(&sum.to_le_bytes());
            }
        }
        act
    }

    fn make_q2k(blocks: usize, extreme: bool) -> Vec<u8> {
        let mut w = vec![0u8; blocks * 84];
        let d = f16::from_f32(0.25).to_bits().to_le_bytes();
        let dmin = f16::from_f32(0.125).to_bits().to_le_bytes();
        for b in 0..blocks {
            let base = b * 84;
            for j in 0..16 {
                w[base + j] = if extreme { 0xFF } else { ((j * 13 + b * 7) & 0xFF) as u8 };
            }
            for j in 0..64 {
                w[base + 16 + j] = if extreme {
                    if b % 2 == 0 {
                        0xFF
                    } else {
                        0x00
                    }
                } else {
                    ((j * 37 + b * 19) & 0xFF) as u8
                };
            }
            w[base + 80..base + 82].copy_from_slice(&d);
            w[base + 82..base + 84].copy_from_slice(&dmin);
        }
        w
    }

    fn make_q3k(blocks: usize, extreme: bool) -> Vec<u8> {
        let mut w = vec![0u8; blocks * 110];
        let d = f16::from_f32(0.5).to_bits().to_le_bytes();
        for b in 0..blocks {
            let base = b * 110;
            for j in 0..32 {
                w[base + j] = if extreme {
                    if b % 2 == 0 {
                        0x00
                    } else {
                        0xFF
                    }
                } else {
                    ((j * 29 + b * 11) & 0xFF) as u8
                };
            }
            for j in 0..64 {
                w[base + 32 + j] = if extreme {
                    if j % 2 == 0 {
                        0xFF
                    } else {
                        0x55
                    }
                } else {
                    ((j * 43 + b * 23) & 0xFF) as u8
                };
            }
            for j in 0..12 {
                w[base + 96 + j] = if extreme {
                    if j % 2 == 0 {
                        0xFF
                    } else {
                        0x00
                    }
                } else {
                    ((j * 53 + b * 31) & 0xFF) as u8
                };
            }
            w[base + 108..base + 110].copy_from_slice(&d);
        }
        w
    }

    fn close(got: f32, want: f32, label: &str) {
        let tol = 1e-4 * want.abs().max(1.0);
        assert!((got - want).abs() <= tol, "{label}: got {got} want {want} (diff {})", (got - want).abs());
    }

    #[test]
    fn q2k_and_q3k_match_scalar() {
        for blocks in [1, 3, 9] {
            for extreme in [false, true] {
                let act = make_q8k(blocks, 0x9E37_79B9_7F4A_7C15 ^ blocks as u64);
                let q2 = make_q2k(blocks, extreme);
                let want2 = vec_dot(GgmlType::Q2K, &q2, &act, blocks * 256);
                let q3 = make_q3k(blocks, extreme);
                let want3 = vec_dot(GgmlType::Q3K, &q3, &act, blocks * 256);
                // SAFETY: NEON is mandatory on aarch64 and slices hold `blocks` blocks.
                unsafe {
                    close(base::dot_q2k(q2.as_ptr(), act.as_ptr(), blocks), want2, "q2k base");
                    close(base::dot_q3k(q3.as_ptr(), act.as_ptr(), blocks), want3, "q3k base");
                    if crate::cpu::neon::has_dotprod() {
                        close(dotprod::dot_q2k(q2.as_ptr(), act.as_ptr(), blocks), want2, "q2k dotprod");
                        close(dotprod::dot_q3k(q3.as_ptr(), act.as_ptr(), blocks), want3, "q3k dotprod");
                    }
                }
            }
        }
    }
}
