//! NEON and SDOT dot products for 256-weight ultra-low-bit formats (`TQ1_0`, `TQ2_0`, `IQ1_S`, `IQ1_M`)
//! paired with `Q8_K` activations (292 B/block).

use crate::iq_tables::IQ1S_GRID;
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

/// Sums the 16 `i16` block sums stored at `a + 260..292` in a `Q8_K` block.
#[inline(always)]
unsafe fn sum_bsums(a: *const u8) -> i32 {
    let mut sum = 0i32;
    for g in 0..16 {
        sum += (a.add(260 + g * 2) as *const i16).read_unaligned() as i32;
    }
    sum
}

/// Decodes 16 base-3 bytes into unsigned ternary digits `{0, 1, 2}`: `((q as u16 * 3) >> 8)`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn tern_u8(q: uint8x16_t) -> int8x16_t {
    let gt85 = vcgtq_u8(q, vdupq_n_u8(85));
    let gt170 = vcgtq_u8(q, vdupq_n_u8(170));
    vnegq_s8(vreinterpretq_s8_u8(vaddq_u8(gt85, gt170)))
}

/// Computes the 16-element `qh` tail of a `TQ1_0` block (weights 240..256).
#[inline(always)]
unsafe fn tq1_tail(qh: *const u8, y: *const u8) -> i32 {
    const POW3: [u8; 4] = [1, 3, 9, 27];
    let mut sum = 0i32;
    let mut o = 0usize;
    for &p in &POW3 {
        for k in 0..4 {
            let q = ((((*qh.add(k)).wrapping_mul(p)) as u16 * 3) >> 8) as i32;
            sum += q * (*y.add(o) as i8 as i32);
            o += 1;
        }
    }
    sum
}

macro_rules! ultra_kernels {
    ($name:ident, $features:literal, $add:ident) => {
        pub mod $name {
            use super::*;

            /// A row of `TQ2_0` weights (66 bytes/block) times one `Q8_K` activation row (292 bytes/block).
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` `TQ2_0` blocks and `a` as many `Q8_K` blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_tq2_0(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let mask = vdupq_n_u8(3);
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 66), a.add(i * 292));
                    let mut total = vdupq_n_s32(0);
                    let mut is = 0usize;
                    for half_block in 0..2 {
                        let q0 = vld1q_u8(w.add(half_block * 32));
                        let q1 = vld1q_u8(w.add(half_block * 32 + 16));
                        macro_rules! step {
                            ($q:expr) => {{
                                let q = vreinterpretq_s8_u8(vandq_u8($q, mask));
                                let x = vld1q_s8(a.add(4 + is * 16) as *const i8);
                                total = $add(total, q, x);
                                is += 1;
                            }};
                        }
                        step!(q0);
                        step!(q1);
                        step!(vshrq_n_u8::<2>(q0));
                        step!(vshrq_n_u8::<2>(q1));
                        step!(vshrq_n_u8::<4>(q0));
                        step!(vshrq_n_u8::<4>(q1));
                        step!(vshrq_n_u8::<6>(q0));
                        step!(vshrq_n_u8::<6>(q1));
                    }
                    let dy = (a as *const f32).read_unaligned();
                    let d = f16_at(w.add(64));
                    s += d * dy * (vaddvq_s32(total) - sum_bsums(a)) as f32;
                }
                s
            }

            /// A row of `TQ1_0` weights (54 bytes/block) times one `Q8_K` activation row (292 bytes/block).
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` `TQ1_0` blocks and `a` as many `Q8_K` blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_tq1_0(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 54), a.add(i * 292));
                    let mut total = vdupq_n_s32(0);
                    let mut q0 = vld1q_u8(w);
                    let mut q1 = vld1q_u8(w.add(16));
                    let mut o = 0usize;
                    for n in 0..5 {
                        let x0 = vld1q_s8(a.add(4 + o) as *const i8);
                        let x1 = vld1q_s8(a.add(4 + o + 16) as *const i8);
                        total = $add(total, tern_u8(q0), x0);
                        total = $add(total, tern_u8(q1), x1);
                        o += 32;
                        if n < 4 {
                            q0 = vaddq_u8(q0, vaddq_u8(q0, q0));
                            q1 = vaddq_u8(q1, vaddq_u8(q1, q1));
                        }
                    }
                    let mut q2 = vld1q_u8(w.add(32));
                    for n in 0..5 {
                        let x2 = vld1q_s8(a.add(4 + o) as *const i8);
                        total = $add(total, tern_u8(q2), x2);
                        o += 16;
                        if n < 4 {
                            q2 = vaddq_u8(q2, vaddq_u8(q2, q2));
                        }
                    }
                    let tail = tq1_tail(w.add(48), a.add(4 + 240));
                    let dy = (a as *const f32).read_unaligned();
                    let d = f16_at(w.add(52));
                    s += d * dy * (vaddvq_s32(total) + tail - sum_bsums(a)) as f32;
                }
                s
            }

            /// A row of `IQ1_S` weights (50 bytes/block) times one `Q8_K` activation row (292 bytes/block).
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` `IQ1_S` blocks and `a` as many `Q8_K` blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_iq1s(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 50), a.add(i * 292));
                    let mut total = vdupq_n_s32(0);
                    for ib in 0..8 {
                        let qhv = (w.add(34 + ib * 2) as *const u16).read_unaligned();
                        let qs = w.add(2 + ib * 4);
                        let idx = |l: usize| (*qs.add(l) as usize) | ((((qhv as u32) >> (3 * l)) & 7) as usize) << 8;
                        let sign = vdupq_n_s8(if qhv & 0x8000 != 0 { -1 } else { 1 });
                        let g0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(IQ1S_GRID[idx(0)]), vcreate_u64(IQ1S_GRID[idx(1)])));
                        let g1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(IQ1S_GRID[idx(2)]), vcreate_u64(IQ1S_GRID[idx(3)])));
                        let w0 = vaddq_s8(vshlq_n_s8::<3>(g0), sign);
                        let w1 = vaddq_s8(vshlq_n_s8::<3>(g1), sign);
                        let x0 = vld1q_s8(a.add(4 + ib * 32) as *const i8);
                        let x1 = vld1q_s8(a.add(4 + ib * 32 + 16) as *const i8);
                        let sub = $add($add(vdupq_n_s32(0), w0, x0), w1, x1);
                        let scale = (2 * ((qhv >> 12) & 7) + 1) as i32;
                        total = vmlaq_n_s32(total, sub, scale);
                    }
                    let dy = (a as *const f32).read_unaligned();
                    let d = f16_at(w) * 0.125;
                    s += d * dy * vaddvq_s32(total) as f32;
                }
                s
            }

            /// A row of `IQ1_M` weights (56 bytes/block) times one `Q8_K` activation row (292 bytes/block).
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` `IQ1_M` blocks and `a` as many `Q8_K` blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_iq1m(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 56), a.add(i * 292));
                    let sc: [u16; 4] = (w.add(48) as *const [u16; 4]).read_unaligned();
                    let bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
                    let d = f16::from_bits(bits).to_f32() * 0.125;
                    let mut total = vdupq_n_s32(0);
                    for ib in 0..8 {
                        let qs = w.add(ib * 4);
                        let h0 = *w.add(32 + ib * 2) as u32;
                        let h1 = *w.add(32 + ib * 2 + 1) as u32;
                        let i0 = *qs as usize | ((h0 << 8) & 0x700) as usize;
                        let i1 = *qs.add(1) as usize | ((h0 << 4) & 0x700) as usize;
                        let i2 = *qs.add(2) as usize | ((h1 << 8) & 0x700) as usize;
                        let i3 = *qs.add(3) as usize | ((h1 << 4) & 0x700) as usize;
                        let dm = |bit: u32| (if bit != 0 { 0xffu64 } else { 0x01u64 }) * 0x0101_0101_0101_0101;
                        let g0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(IQ1S_GRID[i0]), vcreate_u64(IQ1S_GRID[i1])));
                        let g1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(IQ1S_GRID[i2]), vcreate_u64(IQ1S_GRID[i3])));
                        let sign0 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(dm(h0 & 0x08)), vcreate_u64(dm(h0 & 0x80))));
                        let sign1 = vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(dm(h1 & 0x08)), vcreate_u64(dm(h1 & 0x80))));
                        let w0 = vaddq_s8(vshlq_n_s8::<3>(g0), sign0);
                        let w1 = vaddq_s8(vshlq_n_s8::<3>(g1), sign1);
                        let x0 = vld1q_s8(a.add(4 + ib * 32) as *const i8);
                        let x1 = vld1q_s8(a.add(4 + ib * 32 + 16) as *const i8);
                        let sv = sc[ib / 2] >> (6 * (ib % 2));
                        let s0 = (2 * (sv & 7) + 1) as i32;
                        let s1 = (2 * ((sv >> 3) & 7) + 1) as i32;
                        total = vmlaq_n_s32(total, $add(vdupq_n_s32(0), w0, x0), s0);
                        total = vmlaq_n_s32(total, $add(vdupq_n_s32(0), w1, x1), s1);
                    }
                    let dy = (a as *const f32).read_unaligned();
                    s += d * dy * vaddvq_s32(total) as f32;
                }
                s
            }
        }
    };
}

ultra_kernels!(base, "neon", add_pairs);
ultra_kernels!(dotprod, "neon,dotprod", sdot);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{vec_dot, GgmlType};

    fn rng(state: &mut u64) -> u8 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state as u8
    }

    fn make_q8k(blocks: usize, seed: u64, extreme: bool) -> Vec<u8> {
        let mut st = seed;
        let mut act = vec![0u8; blocks * 292];
        for b in 0..blocks {
            let base = b * 292;
            let dy = 0.03125f32 + (b as f32) * 0.015625;
            act[base..base + 4].copy_from_slice(&dy.to_le_bytes());
            for g in 0..16 {
                let mut sum = 0i16;
                for l in 0..16 {
                    let q = if extreme {
                        if (g + l) % 2 == 0 {
                            -128i8
                        } else {
                            127i8
                        }
                    } else {
                        rng(&mut st) as i8
                    };
                    act[base + 4 + g * 16 + l] = q as u8;
                    sum += q as i16;
                }
                act[base + 260 + g * 2..base + 262 + g * 2].copy_from_slice(&sum.to_le_bytes());
            }
        }
        act
    }

    fn make_weights(ty: GgmlType, blocks: usize, seed: u64, extreme: bool) -> Vec<u8> {
        let mut st = seed;
        let sz = ty.type_size();
        let mut w: Vec<u8> = (0..blocks * sz).map(|_| if extreme { 0xFF } else { rng(&mut st) }).collect();
        for b in w.chunks_exact_mut(sz) {
            match ty {
                GgmlType::Tq2_0 => b[64..66].copy_from_slice(&f16::from_f32(0.125).to_bits().to_le_bytes()),
                GgmlType::Tq1_0 => b[52..54].copy_from_slice(&f16::from_f32(0.125).to_bits().to_le_bytes()),
                GgmlType::Iq1S => b[0..2].copy_from_slice(&f16::from_f32(0.25).to_bits().to_le_bytes()),
                GgmlType::Iq1M => {
                    for (k, o) in [48usize, 50, 52, 54].into_iter().enumerate() {
                        let v = u16::from_le_bytes([b[o], b[o + 1]]);
                        let nib = if k == 2 { 1u16 } else { 0u16 };
                        b[o..o + 2].copy_from_slice(&((v & 0x0fff) | (nib << 12)).to_le_bytes());
                    }
                }
                _ => {}
            }
        }
        w
    }

    fn close(got: f32, want: f32, label: &str) {
        let tol = 1e-4 * want.abs().max(1.0);
        assert!((got - want).abs() <= tol, "{label}: got {got} want {want} (diff {})", (got - want).abs());
    }

    #[test]
    fn ultra_quants_match_scalar() {
        for blocks in [1, 3, 9] {
            for extreme in [false, true] {
                let act = make_q8k(blocks, 0x9E37_79B9_7F4A_7C15 ^ blocks as u64, extreme);
                for ty in [GgmlType::Tq2_0, GgmlType::Tq1_0, GgmlType::Iq1S, GgmlType::Iq1M] {
                    let w = make_weights(ty, blocks, 0x517C_C1B7_2722_0A95 ^ ty as u64 ^ blocks as u64, extreme);
                    let want = vec_dot(ty, &w, &act, blocks * 256);
                    // SAFETY: NEON is mandatory on aarch64 and slices hold `blocks` blocks.
                    unsafe {
                        let got_base = match ty {
                            GgmlType::Tq2_0 => base::dot_tq2_0(w.as_ptr(), act.as_ptr(), blocks),
                            GgmlType::Tq1_0 => base::dot_tq1_0(w.as_ptr(), act.as_ptr(), blocks),
                            GgmlType::Iq1S => base::dot_iq1s(w.as_ptr(), act.as_ptr(), blocks),
                            _ => base::dot_iq1m(w.as_ptr(), act.as_ptr(), blocks),
                        };
                        close(got_base, want, &format!("{} base b={blocks} ext={extreme}", ty.name()));
                        if crate::cpu::neon::has_dotprod() {
                            let got_dp = match ty {
                                GgmlType::Tq2_0 => dotprod::dot_tq2_0(w.as_ptr(), act.as_ptr(), blocks),
                                GgmlType::Tq1_0 => dotprod::dot_tq1_0(w.as_ptr(), act.as_ptr(), blocks),
                                GgmlType::Iq1S => dotprod::dot_iq1s(w.as_ptr(), act.as_ptr(), blocks),
                                _ => dotprod::dot_iq1m(w.as_ptr(), act.as_ptr(), blocks),
                            };
                            close(got_dp, want, &format!("{} dotprod b={blocks} ext={extreme}", ty.name()));
                        }
                    }
                }
            }
        }
    }
}
