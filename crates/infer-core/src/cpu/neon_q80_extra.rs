//! ARM64 NEON/SDOT dot products for 32-weight Q8_0-activation formats beyond Q8_0 and Q4_0:
//! IQ4_NL (18B), MXFP4 (17B), Q4_1 (20B), Q5_0 (22B), and Q5_1 (24B).

use super::{add_pairs, f16_at, sdot};
use crate::iq_tables::{KVALUES_FP4, KVALUES_IQ4NL};
use std::arch::aarch64::*;

/// 2^(e-128) as an f32, the E8M0 scale halved (matches `quant::e8m0_half`).
#[inline(always)]
fn e8m0_half(e: u8) -> f32 {
    let bits: u32 = if e < 2 { 0x0020_0000u32 << e } else { ((e as u32) - 1) << 23 };
    f32::from_bits(bits)
}

/// Expands a 16-bit mask into 16 bytes holding `0x10` where the matching bit is set, else `0x00`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn high_bits(mask16: u16) -> uint8x16_t {
    const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let lanes = vcombine_u8(vdup_n_u8(mask16 as u8), vdup_n_u8((mask16 >> 8) as u8));
    vandq_u8(vtstq_u8(lanes, vld1q_u8(BITS.as_ptr())), vdupq_n_u8(16))
}

/// Horizontal sum of two 16-byte signed activation vectors in 32 bits.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn sum_i8_pair(y0: int8x16_t, y1: int8x16_t) -> i32 {
    vaddvq_s32(vaddq_s32(vpaddlq_s16(vpaddlq_s8(y0)), vpaddlq_s16(vpaddlq_s8(y1))))
}

macro_rules! extra_kernels {
    ($name:ident, $features:literal, $add:ident) => {
        pub mod $name {
            use super::*;

            /// A row of IQ4_NL weights times one Q8_0 activation row.
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` 18-byte blocks and `a` as many 34-byte blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_iq4nl(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let table = vld1q_s8(KVALUES_IQ4NL.as_ptr());
                let mask = vdupq_n_u8(15);
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 18), a.add(i * 34));
                    let v = vld1q_u8(w.add(2));
                    let low = vqtbl1q_s8(table, vandq_u8(v, mask));
                    let high = vqtbl1q_s8(table, vshrq_n_u8::<4>(v));
                    let sums = $add(vdupq_n_s32(0), low, vld1q_s8(a.add(2) as *const i8));
                    let sums = $add(sums, high, vld1q_s8(a.add(18) as *const i8));
                    s += vaddvq_s32(sums) as f32 * f16_at(w) * f16_at(a);
                }
                s
            }

            /// A row of MXFP4 weights times one Q8_0 activation row.
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` 17-byte blocks and `a` as many 34-byte blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_mxfp4(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let table = vld1q_s8(KVALUES_FP4.as_ptr());
                let mask = vdupq_n_u8(15);
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 17), a.add(i * 34));
                    let v = vld1q_u8(w.add(1));
                    let low = vqtbl1q_s8(table, vandq_u8(v, mask));
                    let high = vqtbl1q_s8(table, vshrq_n_u8::<4>(v));
                    let sums = $add(vdupq_n_s32(0), low, vld1q_s8(a.add(2) as *const i8));
                    let sums = $add(sums, high, vld1q_s8(a.add(18) as *const i8));
                    s += vaddvq_s32(sums) as f32 * e8m0_half(*w) * f16_at(a);
                }
                s
            }

            /// A row of Q4_1 weights times one Q8_0 activation row.
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` 20-byte blocks and `a` as many 34-byte blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_q4_1(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let mask = vdupq_n_u8(15);
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 20), a.add(i * 34));
                    let v = vld1q_u8(w.add(4));
                    let low = vreinterpretq_s8_u8(vandq_u8(v, mask));
                    let high = vreinterpretq_s8_u8(vshrq_n_u8::<4>(v));
                    let y0 = vld1q_s8(a.add(2) as *const i8);
                    let y1 = vld1q_s8(a.add(18) as *const i8);
                    let sums = $add($add(vdupq_n_s32(0), low, y0), high, y1);
                    let da = f16_at(a);
                    s += vaddvq_s32(sums) as f32 * f16_at(w) * da + sum_i8_pair(y0, y1) as f32 * f16_at(w.add(2)) * da;
                }
                s
            }

            /// A row of Q5_0 weights times one Q8_0 activation row.
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` 22-byte blocks and `a` as many 34-byte blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_q5_0(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let (mask, sixteen) = (vdupq_n_u8(15), vdupq_n_s8(16));
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 22), a.add(i * 34));
                    let qh = (w.add(2) as *const u32).read_unaligned();
                    let v = vld1q_u8(w.add(6));
                    let low = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(v, mask), high_bits(qh as u16))), sixteen);
                    let high = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(v), high_bits((qh >> 16) as u16))), sixteen);
                    let sums = $add(vdupq_n_s32(0), low, vld1q_s8(a.add(2) as *const i8));
                    let sums = $add(sums, high, vld1q_s8(a.add(18) as *const i8));
                    s += vaddvq_s32(sums) as f32 * f16_at(w) * f16_at(a);
                }
                s
            }

            /// A row of Q5_1 weights times one Q8_0 activation row.
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` 24-byte blocks and `a` as many 34-byte blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_q5_1(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let mask = vdupq_n_u8(15);
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 24), a.add(i * 34));
                    let qh = (w.add(4) as *const u32).read_unaligned();
                    let v = vld1q_u8(w.add(8));
                    let low = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(v, mask), high_bits(qh as u16)));
                    let high = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(v), high_bits((qh >> 16) as u16)));
                    let y0 = vld1q_s8(a.add(2) as *const i8);
                    let y1 = vld1q_s8(a.add(18) as *const i8);
                    let sums = $add($add(vdupq_n_s32(0), low, y0), high, y1);
                    let da = f16_at(a);
                    s += vaddvq_s32(sums) as f32 * f16_at(w) * da + sum_i8_pair(y0, y1) as f32 * f16_at(w.add(2)) * da;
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
    use crate::cpu::neon::has_dotprod;
    use crate::quant::{vec_dot, GgmlType};
    use half::f16;

    type Dot = unsafe fn(*const u8, *const u8, usize) -> f32;

    fn modules() -> Vec<[Dot; 5]> {
        macro_rules! five {
            ($m:ident) => {
                [$m::dot_iq4nl as Dot, $m::dot_mxfp4, $m::dot_q4_1, $m::dot_q5_0, $m::dot_q5_1]
            };
        }
        let mut all = vec![five!(base)];
        if has_dotprod() {
            all.push(five!(dotprod));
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

    fn set_scales(blocks: &mut [u8], size: usize, at: &[usize]) {
        for (i, b) in blocks.chunks_exact_mut(size).enumerate() {
            for (j, o) in at.iter().enumerate() {
                let d = f16::from_f32(0.002 * (1 + (i * 3 + j) % 7) as f32);
                b[*o..o + 2].copy_from_slice(&d.to_bits().to_le_bytes());
            }
        }
    }

    #[test]
    fn q80_extra_kernels_match_vec_dot() {
        let layouts: [(GgmlType, usize, &[usize]); 5] = [
            (GgmlType::Iq4Nl, 18, &[0]),
            (GgmlType::Mxfp4, 17, &[]),
            (GgmlType::Q4_1, 20, &[0, 2]),
            (GgmlType::Q5_0, 22, &[0]),
            (GgmlType::Q5_1, 24, &[0, 2]),
        ];
        let mut seed = 17u32;
        for blocks in [1usize, 3, 9] {
            // One leading byte keeps every block unaligned.
            let mut act = bytes(1 + blocks * 34, &mut seed);
            set_scales(&mut act[1..], 34, &[0]);
            for (idx, (ty, size, at)) in layouts.iter().enumerate() {
                let mut w = bytes(1 + blocks * size, &mut seed);
                if *ty == GgmlType::Mxfp4 {
                    for (i, b) in w[1..].chunks_exact_mut(*size).enumerate() {
                        b[0] = 120 + (i % 9) as u8;
                    }
                } else {
                    set_scales(&mut w[1..], *size, at);
                }
                let want = vec_dot(*ty, &w[1..], &act[1..], blocks * 32);
                for dots in modules() {
                    // SAFETY: the processor has the features, and both slices hold `blocks` blocks.
                    let got = unsafe { dots[idx](w[1..].as_ptr(), act[1..].as_ptr(), blocks) };
                    let tol = 1e-4 * want.abs().max(1.0);
                    assert!((got - want).abs() <= tol, "{ty:?} blocks={blocks}: got={got} want={want}");
                }
            }
        }
    }

    #[test]
    fn q80_extra_extreme_weights_and_mxfp4_edges() {
        // Test MXFP4 e8m0_half edge exponents directly.
        assert_eq!(e8m0_half(0).to_bits(), 0x0020_0000);
        assert_eq!(e8m0_half(1).to_bits(), 0x0040_0000);
        assert_eq!(e8m0_half(2).to_bits(), 0x0080_0000);
        assert_eq!(e8m0_half(127), 0.5);
        assert_eq!(e8m0_half(128), 1.0);
        assert_eq!(e8m0_half(255), 2f32.powi(127));

        let mut act = vec![0x7fu8; 1 + 34];
        set_scales(&mut act[1..], 34, &[0]);

        // MXFP4 max-magnitude weights across edge exponents.
        for e in [0u8, 1, 2, 127, 128, 255] {
            let mut w = vec![0x77u8; 1 + 17];
            w[1] = e;
            let want = vec_dot(GgmlType::Mxfp4, &w[1..], &act[1..], 32);
            for dots in modules() {
                // SAFETY: features verified above; slices hold 1 block.
                let got = unsafe { dots[1](w[1..].as_ptr(), act[1..].as_ptr(), 1) };
                if want.is_finite() {
                    let tol = 1e-5 * want.abs().max(1e-30);
                    assert!((got - want).abs() <= tol, "mxfp4 e={e}: got={got} want={want}");
                } else {
                    assert_eq!(got.is_infinite(), want.is_infinite());
                }
            }
        }

        // Q5_0 all-ones high bits and 0xff nibbles (max +15), Q5_1 max +31, Q4_1 max +15, IQ4_NL max magnitude 0x00.
        let extremes: [(usize, GgmlType, usize, &[usize], u8); 4] = [
            (0, GgmlType::Iq4Nl, 18, &[0], 0x00),
            (2, GgmlType::Q4_1, 20, &[0, 2], 0xff),
            (3, GgmlType::Q5_0, 22, &[0], 0xff),
            (4, GgmlType::Q5_1, 24, &[0, 2], 0xff),
        ];
        for (idx, ty, size, at, fill) in extremes {
            let mut w = vec![fill; 1 + size];
            set_scales(&mut w[1..], size, at);
            let want = vec_dot(ty, &w[1..], &act[1..], 32);
            for dots in modules() {
                // SAFETY: features verified above; slices hold 1 block.
                let got = unsafe { dots[idx](w[1..].as_ptr(), act[1..].as_ptr(), 1) };
                let tol = 1e-4 * want.abs().max(1.0);
                assert!((got - want).abs() <= tol, "{ty:?} extreme: got={got} want={want}");
            }
        }
    }
}
