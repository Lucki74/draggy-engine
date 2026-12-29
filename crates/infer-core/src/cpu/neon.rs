//! Dot products for 64-bit ARM. NEON is part of every such target. SDOT, which multiplies and adds up bytes in one
//! step, is checked for, so the integer kernels exist twice. They add up each block as the plain code does and then take
//! the same float steps, so their results are the same to the bit. The F16, F32 and IQ4_XS sums add up in another order.

use crate::iq_tables::KVALUES_IQ4NL;
use crate::quant::scale_min_k4;
use half::f16;
use std::arch::aarch64::*;

#[path = "neon_q80_extra.rs"]
pub mod q80_extra;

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
                dot_k4::<false>(w, a, blocks)
            }

            /// A row of Q5_K weights times one Q8_K activation row.
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` Q5_K blocks and `a` as many Q8_K blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_q5k(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                dot_k4::<true>(w, a, blocks)
            }

            /// Q4_K, or Q5_K when `FIVE`: the same blocks, with the fifth bit of every weight in 32 bytes in front of
            /// the other four.
            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn dot_k4<const FIVE: bool>(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let (size, start) = if FIVE { (176, 48) } else { (144, 16) };
                let (mask, fifth) = (vdupq_n_u8(15), vdupq_n_u8(16));
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * size), a.add(i * 292));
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
                            let v = vld1q_u8(w.add(start + c * 32 + half * 16));
                            let (mut l, mut h) = (vandq_u8(v, mask), vshrq_n_u8::<4>(v));
                            if FIVE {
                                let bits = vld1q_u8(w.add(16 + half * 16));
                                l = vorrq_u8(l, vandq_u8(vtstq_u8(bits, vdupq_n_u8(1 << (c * 2))), fifth));
                                h = vorrq_u8(h, vandq_u8(vtstq_u8(bits, vdupq_n_u8(2 << (c * 2))), fifth));
                            }
                            let x = a.add(4 + c * 64 + half * 16) as *const i8;
                            low = $add(low, vreinterpretq_s8_u8(l), vld1q_s8(x));
                            high = $add(high, vreinterpretq_s8_u8(h), vld1q_s8(x.add(32)));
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

            /// A row of Q6_K weights times one Q8_K activation row.
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` Q6_K blocks and `a` as many Q8_K blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_q6k(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let (mask, top, zero) = (vdupq_n_u8(15), vdupq_n_u8(0x30), vdupq_n_s8(32));
                let weights = |low: uint8x16_t, high: uint8x16_t| vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(low, vandq_u8(high, top))), zero);
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 210), a.add(i * 292));
                    let mut total = vdupq_n_s32(0);
                    for half in 0..2 {
                        for part in 0..2 {
                            let at = half * 64 + part * 16;
                            let (first, second) = (vld1q_u8(w.add(at)), vld1q_u8(w.add(at + 32)));
                            let two = vld1q_u8(w.add(128 + half * 32 + part * 16));
                            let groups = [
                                weights(vandq_u8(first, mask), vshlq_n_u8::<4>(two)),
                                weights(vandq_u8(second, mask), vshlq_n_u8::<2>(two)),
                                weights(vshrq_n_u8::<4>(first), two),
                                weights(vshrq_n_u8::<4>(second), vshrq_n_u8::<2>(two)),
                            ];
                            for (g, q) in groups.into_iter().enumerate() {
                                let x = a.add(4 + half * 128 + g * 32 + part * 16) as *const i8;
                                let scale = *w.add(192 + half * 8 + g * 2 + part) as i8 as i32;
                                total = vmlaq_n_s32(total, $add(vdupq_n_s32(0), q, vld1q_s8(x)), scale);
                            }
                        }
                    }
                    s += f16_at(w.add(208)) * (a as *const f32).read_unaligned() * vaddvq_s32(total) as f32;
                }
                s
            }

            /// A row of IQ4_XS weights times one Q8_K activation row. The plain code adds floats, so the last bits can
            /// differ from its result.
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` IQ4_XS blocks and `a` as many Q8_K blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_iq4xs(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let table = vld1q_s8(KVALUES_IQ4NL.as_ptr());
                let mask = vdupq_n_u8(15);
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 136), a.add(i * 292));
                    let high = (w.add(2) as *const u16).read_unaligned();
                    let mut total = vdupq_n_s32(0);
                    for j in 0..8 {
                        // 32 weights of one scale: the low halves of 16 bytes, then their high halves.
                        let v = vld1q_u8(w.add(8 + j * 16));
                        let x = a.add(4 + j * 32) as *const i8;
                        let sums = $add(vdupq_n_s32(0), vqtbl1q_s8(table, vandq_u8(v, mask)), vld1q_s8(x));
                        let sums = $add(sums, vqtbl1q_s8(table, vshrq_n_u8::<4>(v)), vld1q_s8(x.add(16)));
                        let low = *w.add(4 + j / 2) >> (j % 2 * 4) & 15;
                        let scale = (low as u16 | (high >> (j * 2) & 3) << 4) as i32 - 32;
                        total = vmlaq_n_s32(total, sums, scale);
                    }
                    s += f16_at(w) * (a as *const f32).read_unaligned() * vaddvq_s32(total) as f32;
                }
                s
            }
        }
    };
}
kernels!(base, "neon", add_pairs);
kernels!(dotprod, "neon,dotprod", sdot);

/// Four half floats of `v` as floats. Through assembly, because Rust's f16 intrinsics are not stable yet.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn widen(v: uint8x16_t) -> [float32x4_t; 2] {
    let (low, high): (float32x4_t, float32x4_t);
    std::arch::asm!(
        "fcvtl {low:v}.4s, {v:v}.4h",
        "fcvtl2 {high:v}.4s, {v:v}.8h",
        low = out(vreg) low,
        high = out(vreg) high,
        v = in(vreg) v,
        options(pure, nomem, nostack),
    );
    [low, high]
}

/// A row of `n` little-endian half floats times a row of floats.
///
/// # Safety
/// Needs NEON. `w` holds `2 * n` bytes and `a` holds `4 * n`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_f16_f32(w: *const u8, a: *const u8, n: usize) -> f32 {
    let load = |at: usize| vreinterpretq_f32_u8(vld1q_u8(a.add(at * 4)));
    let mut s = [vdupq_n_f32(0.0); 4];
    let whole = n / 16 * 16;
    for i in (0..whole).step_by(16) {
        for k in 0..2 {
            let [low, high] = widen(vld1q_u8(w.add((i + k * 8) * 2)));
            s[k * 2] = vfmaq_f32(s[k * 2], low, load(i + k * 8));
            s[k * 2 + 1] = vfmaq_f32(s[k * 2 + 1], high, load(i + k * 8 + 4));
        }
    }
    let mut total = vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
    for i in whole..n {
        total += f16_at(w.add(i * 2)) * (a.add(i * 4) as *const f32).read_unaligned();
    }
    total
}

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

/// A row of `n` little-endian brain floats times a row of floats.
///
/// # Safety
/// Needs NEON. `w` holds `2 * n` bytes and `a` holds `4 * n`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_bf16_f32(w: *const u8, a: *const u8, n: usize) -> f32 {
    let load = |at: usize| vreinterpretq_f32_u8(vld1q_u8(a.add(at * 4)));
    let mut s = [vdupq_n_f32(0.0); 4];
    let whole = n / 16 * 16;
    for i in (0..whole).step_by(16) {
        for k in 0..2 {
            let raw = vreinterpretq_u16_u8(vld1q_u8(w.add((i + k * 8) * 2)));
            let low = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(raw))));
            let high = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_high_u16(raw))));
            s[k * 2] = vfmaq_f32(s[k * 2], low, load(i + k * 8));
            s[k * 2 + 1] = vfmaq_f32(s[k * 2 + 1], high, load(i + k * 8 + 4));
        }
    }
    let mut total = vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
    for i in whole..n {
        let bits = u32::from((w.add(i * 2) as *const u16).read_unaligned()) << 16;
        total += f32::from_bits(bits) * (a.add(i * 4) as *const f32).read_unaligned();
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{vec_dot, GgmlType};
    use crate::simd::{plain_bf16, plain_f32, plain_q4_0, plain_q8_0};

    type Dot = unsafe fn(*const u8, *const u8, usize) -> f32;

    /// The Q8_0, Q4_0, Q4_K, Q5_K, Q6_K and IQ4_XS kernels of every module this processor can run.
    fn modules() -> Vec<[Dot; 6]> {
        macro_rules! six {
            ($m:ident) => {
                [$m::dot_q8_0 as Dot, $m::dot_q4_0, $m::dot_q4k, $m::dot_q5k, $m::dot_q6k, $m::dot_iq4xs]
            };
        }
        let mut all = vec![six!(base)];
        if has_dotprod() {
            all.push(six!(dotprod));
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
                // Block size and the places of the scales, of Q4_K, Q5_K, Q6_K and IQ4_XS.
                let layouts: [(GgmlType, usize, &[usize]); 4] = [
                    (GgmlType::Q4K, 144, &[0, 2]),
                    (GgmlType::Q5K, 176, &[0, 2]),
                    (GgmlType::Q6K, 210, &[208]),
                    (GgmlType::Iq4Xs, 136, &[0]),
                ];
                let mut k_act = bytes(1 + blocks * 292, &mut seed);
                for b in k_act[1..].chunks_exact_mut(292) {
                    b[..4].copy_from_slice(&0.03f32.to_le_bytes());
                }
                let k = layouts.map(|(_, size, at)| {
                    let mut w = bytes(1 + blocks * size, &mut seed);
                    scales(&mut w[1..], size, at);
                    w
                });
                for dots in modules() {
                    let (x, x8, n) = (k_act[1..].as_ptr(), act[1..].as_ptr(), blocks * 256);
                    // SAFETY: the processor has the features, and every slice holds `blocks` blocks.
                    let got = unsafe { [dots[0](q8[1..].as_ptr(), x8, blocks), dots[1](q4[1..].as_ptr(), x8, blocks)] };
                    let want = [plain_q8_0(&q8[1..], &act[1..], blocks), plain_q4_0(&q4[1..], &act[1..], blocks)];
                    assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "{blocks} blocks: {got:?} {want:?}");
                    for (i, (ty, ..)) in layouts.iter().enumerate() {
                        // SAFETY: as above.
                        let got = unsafe { dots[2 + i](k[i][1..].as_ptr(), x, blocks) };
                        let want = vec_dot(*ty, &k[i][1..], &k_act[1..], n);
                        if *ty == GgmlType::Iq4Xs {
                            // The sum of the sizes of all products bounds what another order of adding can change.
                            let size = 0.001 * 9.0 * 32.0 * 127.0 * 128.0 * 0.03 * n as f32;
                            assert!((got - want).abs() <= 1e-6 * size, "{blocks} blocks: {got} {want}");
                        } else {
                            assert_eq!(got.to_bits(), want.to_bits(), "{ty:?}, {blocks} blocks: {got} {want}");
                        }
                    }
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
    fn f16_is_close_to_the_plain_code() {
        for n in [0usize, 1, 3, 7, 8, 15, 16, 17, 33, 1000, 4096] {
            // One byte in front, so that nothing lies on a boundary of 2.
            let w: Vec<u8> = std::iter::once(0)
                .chain((0..n).flat_map(|i| f16::from_f32(((i * 37) % 101) as f32 * 0.13 - 6.5).to_bits().to_le_bytes()))
                .collect();
            let a: Vec<u8> = std::iter::once(0).chain((0..n).flat_map(|i| (((i * 11) % 101) as f32 * 0.13 - 6.5).to_le_bytes())).collect();
            // SAFETY: NEON is part of the target, and the slices hold `n` numbers.
            let got = unsafe { dot_f16_f32(w[1..].as_ptr(), a[1..].as_ptr(), n) };
            let (mut want, mut size) = (0f32, 0f32);
            for i in 0..n {
                // SAFETY: as above.
                let p = unsafe { f16_at(w[1 + i * 2..].as_ptr()) } * plain_f32(&1f32.to_le_bytes(), &a[1 + i * 4..], 1);
                want += p;
                size += p.abs();
            }
            assert!((got - want).abs() <= 1e-6 * size, "{n}: {got} {want}");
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

    #[test]
    fn bf16_is_close_to_the_plain_code() {
        for n in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 33, 1000, 4096] {
            // One byte in front, so that nothing lies on a boundary of 2.
            let w: Vec<u8> = std::iter::once(0)
                .chain((0..n).flat_map(|i| half::bf16::from_f32(((i * 37) % 101) as f32 * 0.13 - 6.5).to_bits().to_le_bytes()))
                .collect();
            let a: Vec<u8> = std::iter::once(0).chain((0..n).flat_map(|i| (((i * 11) % 101) as f32 * 0.13 - 6.5).to_le_bytes())).collect();
            // SAFETY: NEON is part of the target, and the slices hold `n` numbers.
            let got = unsafe { dot_bf16_f32(w[1..].as_ptr(), a[1..].as_ptr(), n) };
            let want = plain_bf16(&w[1..], &a[1..], n);
            let size: f32 = (0..n).map(|i| plain_bf16(&w[1 + i * 2..], &a[1 + i * 4..], 1).abs()).sum();
            assert!((got - want).abs() <= 1e-6 * size, "{n}: {got} {want}");
        }
        // Negative, large, zero, and subnormal BF16 values with both SIMD and tail lanes.
        let special: [u16; 9] = [0x0000, 0x8000, 0x0001, 0x007f, 0x807f, 0x3f80, 0xbf80, 0x4640, 0xc640];
        let w: Vec<u8> = std::iter::once(0).chain(special.iter().flat_map(|b| b.to_le_bytes())).collect();
        let a: Vec<u8> = std::iter::once(0).chain((0..special.len()).flat_map(|i| (i as f32 - 4.0).to_le_bytes())).collect();
        // SAFETY: NEON is part of the target, and the slices hold `special.len()` numbers.
        let got = unsafe { dot_bf16_f32(w[1..].as_ptr(), a[1..].as_ptr(), special.len()) };
        let want = plain_bf16(&w[1..], &a[1..], special.len());
        let size: f32 = (0..special.len()).map(|i| plain_bf16(&w[1 + i * 2..], &a[1 + i * 4..], 1).abs()).sum();
        assert!((got - want).abs() <= 1e-6 * size, "special: {got} {want}");
    }
}
