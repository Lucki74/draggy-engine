//! Dot products for 64-bit ARM. NEON is part of every such target. SDOT, which multiplies and adds up bytes in one
//! step, is checked for, so the integer kernels exist twice. They add up each block as the plain code does and then take
//! the same float steps, so their results are the same to the bit. The F32 sum adds up in another order.

use crate::quant::scale_min_k4;
use half::f16;
use std::arch::aarch64::*;

/// Whether the processor has SDOT.
pub fn has_dotprod() -> bool {
    std::arch::is_aarch64_feature_detected!("dotprod")
}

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

macro_rules! kernels {
    ($name:ident, $features:literal, $add:ident) => {
        pub mod $name {
            use super::*;

            /// A row of Q8_0 weights times one activation row.
            ///
            /// # Safety
            /// Needs the features of this module. `w` and `a` hold `blocks` Q8_0 blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_q8_0(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 34), a.add(i * 34));
                    let mut sums = vdupq_n_s32(0);
                    for at in [2, 18] {
                        sums = $add(sums, vld1q_s8(w.add(at) as *const i8), vld1q_s8(a.add(at) as *const i8));
                    }
                    s += vaddvq_s32(sums) as f32 * f16_at(w) * f16_at(a);
                }
                s
            }

            /// A row of Q4_0 weights times one Q8_0 activation row.
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` Q4_0 blocks and `a` as many Q8_0 blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_q4_0(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let eight = vdupq_n_s8(8);
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 18), a.add(i * 34));
                    let v = vld1q_u8(w.add(2));
                    let low = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(15))), eight);
                    let high = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(v)), eight);
                    let sums = $add(vdupq_n_s32(0), low, vld1q_s8(a.add(2) as *const i8));
                    let sums = $add(sums, high, vld1q_s8(a.add(18) as *const i8));
                    s += vaddvq_s32(sums) as f32 * f16_at(w) * f16_at(a);
                }
                s
            }

            /// A row of Q4_K weights times one Q8_K activation row.
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` Q4_K blocks and `a` as many Q8_K blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_q4k(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let mask = vdupq_n_u8(15);
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 144), a.add(i * 292));
                    let scales = std::slice::from_raw_parts(w.add(4), 12);
                    let sum = |j: usize| (a.add(260 + j * 2) as *const i16).read_unaligned() as i32;
                    let mut total = vdupq_n_s32(0);
                    let mut offsets = 0i32;
                    for c in 0..4 {
                        let (s1, m1) = scale_min_k4(c * 2, scales);
                        let (s2, m2) = scale_min_k4(c * 2 + 1, scales);
                        let (mut low, mut high) = (vdupq_n_s32(0), vdupq_n_s32(0));
                        for half in 0..2 {
                            // The low halves of 32 bytes are the first 32 weights of 64, the high halves the others.
                            let v = vld1q_u8(w.add(16 + c * 32 + half * 16));
                            let x = a.add(4 + c * 64 + half * 16) as *const i8;
                            low = $add(low, vreinterpretq_s8_u8(vandq_u8(v, mask)), vld1q_s8(x));
                            high = $add(high, vreinterpretq_s8_u8(vshrq_n_u8::<4>(v)), vld1q_s8(x.add(32)));
                        }
                        total = vmlaq_n_s32(total, low, s1 as i32);
                        total = vmlaq_n_s32(total, high, s2 as i32);
                        offsets += (sum(c * 4) + sum(c * 4 + 1)) * m1 as i32 + (sum(c * 4 + 2) + sum(c * 4 + 3)) * m2 as i32;
                    }
                    let dy = (a as *const f32).read_unaligned();
                    s += dy * f16_at(w) * vaddvq_s32(total) as f32 - dy * f16_at(w.add(2)) * offsets as f32;
                }
                s
            }
        }
    };
}
kernels!(base, "neon", add_pairs);
kernels!(dotprod, "neon,dotprod", sdot);

/// Two rows of `n` little-endian floats.
///
/// # Safety
/// Needs NEON. `w` and `a` hold `4 * n` bytes.
#[target_feature(enable = "neon")]
pub unsafe fn dot_f32(w: *const u8, a: *const u8, n: usize) -> f32 {
    // Loading bytes asks for no alignment.
    let load = |p: *const u8, at: usize| vreinterpretq_f32_u8(vld1q_u8(p.add(at * 4)));
    let mut s = [vdupq_n_f32(0.0); 4];
    let whole = n / 16 * 16;
    for i in (0..whole).step_by(16) {
        for (k, s) in s.iter_mut().enumerate() {
            *s = vfmaq_f32(*s, load(w, i + k * 4), load(a, i + k * 4));
        }
    }
    let mut total = vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
    for i in whole..n {
        total += (w.add(i * 4) as *const f32).read_unaligned() * (a.add(i * 4) as *const f32).read_unaligned();
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{vec_dot, GgmlType};
    use crate::simd::{plain_f32, plain_q4_0, plain_q8_0};

    type Dot = unsafe fn(*const u8, *const u8, usize) -> f32;

    /// The Q8_0, Q4_0 and Q4_K kernels of every module this processor can run.
    fn modules() -> Vec<[Dot; 3]> {
        let mut all: Vec<[Dot; 3]> = vec![[base::dot_q8_0, base::dot_q4_0, base::dot_q4k]];
        if has_dotprod() {
            all.push([dotprod::dot_q8_0, dotprod::dot_q4_0, dotprod::dot_q4k]);
        }
        all
    }

    fn bytes(n: usize, seed: &mut u32) -> Vec<u8> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (*seed >> 24) as u8
            })
            .collect()
    }

    /// Writes a small f16 scale at each of `at` in every block of `size` bytes.
    fn scales(blocks: &mut [u8], size: usize, at: &[usize]) {
        for (i, b) in blocks.chunks_exact_mut(size).enumerate() {
            for (j, at) in at.iter().enumerate() {
                let d = f16::from_f32(0.001 * (1 + (i * 3 + j) % 9) as f32);
                b[*at..at + 2].copy_from_slice(&d.to_bits().to_le_bytes());
            }
        }
    }

    #[test]
    fn integer_kernels_equal_the_plain_code() {
        let mut seed = 5;
        for blocks in [1usize, 2, 7, 64] {
            for _ in 0..20 {
                // One byte more in front, so that nothing lies on a boundary of 2.
                let mut q8 = bytes(1 + blocks * 34, &mut seed);
                let mut act = bytes(1 + blocks * 34, &mut seed);
                let mut q4 = bytes(1 + blocks * 18, &mut seed);
                scales(&mut q8[1..], 34, &[0]);
                scales(&mut act[1..], 34, &[0]);
                scales(&mut q4[1..], 18, &[0]);
                let mut k = bytes(1 + blocks * 144, &mut seed);
                let mut k_act = bytes(1 + blocks * 292, &mut seed);
                scales(&mut k[1..], 144, &[0, 2]);
                for b in k_act[1..].chunks_exact_mut(292) {
                    b[..4].copy_from_slice(&0.03f32.to_le_bytes());
                }
                let want = [
                    plain_q8_0(&q8[1..], &act[1..], blocks),
                    plain_q4_0(&q4[1..], &act[1..], blocks),
                    vec_dot(GgmlType::Q4K, &k[1..], &k_act[1..], blocks * 256),
                ];
                for dots in modules() {
                    // SAFETY: the processor has the features, and every slice holds `blocks` blocks.
                    let got = unsafe {
                        [
                            dots[0](q8[1..].as_ptr(), act[1..].as_ptr(), blocks),
                            dots[1](q4[1..].as_ptr(), act[1..].as_ptr(), blocks),
                            dots[2](k[1..].as_ptr(), k_act[1..].as_ptr(), blocks),
                        ]
                    };
                    assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "{blocks} blocks: {got:?} {want:?}");
                }
            }
        }
    }

    /// The largest products, where a 16-bit sum of two would overflow.
    #[test]
    fn extreme_bytes_do_not_overflow() {
        let mut q8 = vec![0x80u8; 34];
        scales(&mut q8, 34, &[0]);
        for dots in modules() {
            // SAFETY: the processor has the features, and the slice is one block.
            let got = unsafe { dots[0](q8.as_ptr(), q8.as_ptr(), 1) };
            assert_eq!(got.to_bits(), plain_q8_0(&q8, &q8, 1).to_bits());
            assert!(got > 0.0);
        }
    }

    #[test]
    fn f32_is_close_to_the_plain_code() {
        for n in [0usize, 1, 3, 15, 16, 17, 33, 1000, 4096] {
            let row = |step: usize| -> Vec<u8> {
                std::iter::once(0).chain((0..n).flat_map(|i| (((i * step) % 101) as f32 * 0.13 - 6.5).to_le_bytes())).collect()
            };
            let (w, a) = (row(37), row(11));
            // SAFETY: NEON is part of the target, and both slices hold `n` floats.
            let got = unsafe { dot_f32(w[1..].as_ptr(), a[1..].as_ptr(), n) };
            let want = plain_f32(&w[1..], &a[1..], n);
            let size: f32 = (0..n).map(|i| plain_f32(&w[1 + i * 4..], &a[1 + i * 4..], 1).abs()).sum();
            assert!((got - want).abs() <= 1e-6 * size, "{n}: {got} {want}");
        }
    }
}
