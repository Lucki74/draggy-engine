//! NEON and SDOT dot products for 256-weight `IQ2_*` and `IQ3_*` formats
//! (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`) paired with `Q8_K` activations (292 B/block).

use crate::iq_tables::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS};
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

/// Expands four 7-bit indices packed into `aux` into a 32-bit sign mask via `KSIGNS_IQ2XS`.
#[inline(always)]
fn signs_of(aux: u32) -> u32 {
    u32::from_le_bytes(std::array::from_fn(|l| KSIGNS_IQ2XS[(aux >> (7 * l) & 127) as usize]))
}

/// Negates lane `j` of `q` when bit `j` of `m` is set. All grid bytes are `<= 63`, so `vnegq_s8` never overflows.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn apply_signs(q: int8x16_t, m: u16) -> int8x16_t {
    const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bits = vld1q_u8(BITS.as_ptr());
    let s = vcombine_u8(vdup_n_u8(m as u8), vdup_n_u8((m >> 8) as u8));
    let mask = vtstq_u8(s, bits);
    vbslq_s8(mask, vnegq_s8(q), q)
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn from_u64x2(a: u64, b: u64) -> int8x16_t {
    vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(a), vcreate_u64(b)))
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn from_u32x4(v: [u32; 4]) -> int8x16_t {
    vld1q_s8(v.as_ptr() as *const i8)
}

macro_rules! iq23_kernels {
    ($name:ident, $features:literal, $add:ident) => {
        pub mod $name {
            use super::*;

            /// A row of `IQ2_XXS` weights (66 bytes/block) times one `Q8_K` activation row (292 bytes/block).
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` `IQ2_XXS` blocks and `a` as many `Q8_K` blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_iq2xxs(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 66), a.add(i * 292));
                    let mut total = vdupq_n_s32(0);
                    for ib in 0..8 {
                        let aux = (w.add(6 + ib * 8) as *const u32).read_unaligned();
                        let signs = signs_of(aux);
                        let g = |l: usize| IQ2XXS_GRID[*w.add(2 + ib * 8 + l) as usize];
                        let q0 = apply_signs(from_u64x2(g(0), g(1)), signs as u16);
                        let q1 = apply_signs(from_u64x2(g(2), g(3)), (signs >> 16) as u16);
                        let x0 = vld1q_s8(a.add(4 + ib * 32) as *const i8);
                        let x1 = vld1q_s8(a.add(4 + ib * 32 + 16) as *const i8);
                        let sub = $add($add(vdupq_n_s32(0), q0, x0), q1, x1);
                        let sc = (1 + 2 * (aux >> 28)) as i32;
                        total = vmlaq_n_s32(total, sub, sc);
                    }
                    let dy = (a as *const f32).read_unaligned();
                    s += f16_at(w) * dy * 0.125 * vaddvq_s32(total) as f32;
                }
                s
            }

            /// A row of `IQ2_XS` weights (74 bytes/block) times one `Q8_K` activation row (292 bytes/block).
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` `IQ2_XS` blocks and `a` as many `Q8_K` blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_iq2xs(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 74), a.add(i * 292));
                    let mut total = vdupq_n_s32(0);
                    for ib in 0..8 {
                        let v: [u16; 4] = (w.add(2 + ib * 8) as *const [u16; 4]).read_unaligned();
                        let signs = u32::from_le_bytes(v.map(|x| KSIGNS_IQ2XS[(x >> 9) as usize]));
                        let g = |l: usize| IQ2XS_GRID[(v[l] & 511) as usize];
                        let q0 = apply_signs(from_u64x2(g(0), g(1)), signs as u16);
                        let q1 = apply_signs(from_u64x2(g(2), g(3)), (signs >> 16) as u16);
                        let x0 = vld1q_s8(a.add(4 + ib * 32) as *const i8);
                        let x1 = vld1q_s8(a.add(4 + ib * 32 + 16) as *const i8);
                        let sb = *w.add(66 + ib) as i32;
                        total = vmlaq_n_s32(total, $add(vdupq_n_s32(0), q0, x0), 1 + 2 * (sb & 15));
                        total = vmlaq_n_s32(total, $add(vdupq_n_s32(0), q1, x1), 1 + 2 * (sb >> 4));
                    }
                    let dy = (a as *const f32).read_unaligned();
                    s += f16_at(w) * dy * 0.125 * vaddvq_s32(total) as f32;
                }
                s
            }

            /// A row of `IQ2_S` weights (82 bytes/block) times one `Q8_K` activation row (292 bytes/block).
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` `IQ2_S` blocks and `a` as many `Q8_K` blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_iq2s(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 82), a.add(i * 292));
                    let mut total = vdupq_n_s32(0);
                    for ib in 0..8 {
                        let high = *w.add(66 + ib) as u32;
                        let signs = (w.add(34 + ib * 4) as *const u32).read_unaligned();
                        let g = |l: usize| IQ2S_GRID[*w.add(2 + ib * 4 + l) as usize | ((high << (8 - 2 * l)) & 0x300) as usize];
                        let q0 = apply_signs(from_u64x2(g(0), g(1)), signs as u16);
                        let q1 = apply_signs(from_u64x2(g(2), g(3)), (signs >> 16) as u16);
                        let x0 = vld1q_s8(a.add(4 + ib * 32) as *const i8);
                        let x1 = vld1q_s8(a.add(4 + ib * 32 + 16) as *const i8);
                        let sb = *w.add(74 + ib) as i32;
                        total = vmlaq_n_s32(total, $add(vdupq_n_s32(0), q0, x0), 1 + 2 * (sb & 15));
                        total = vmlaq_n_s32(total, $add(vdupq_n_s32(0), q1, x1), 1 + 2 * (sb >> 4));
                    }
                    let dy = (a as *const f32).read_unaligned();
                    s += f16_at(w) * dy * 0.125 * vaddvq_s32(total) as f32;
                }
                s
            }

            /// A row of `IQ3_XXS` weights (98 bytes/block) times one `Q8_K` activation row (292 bytes/block).
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` `IQ3_XXS` blocks and `a` as many `Q8_K` blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_iq3xxs(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 98), a.add(i * 292));
                    let mut total = vdupq_n_s32(0);
                    for ib in 0..8 {
                        let aux = (w.add(66 + ib * 4) as *const u32).read_unaligned();
                        let signs = signs_of(aux);
                        let g = |k: usize| IQ3XXS_GRID[*w.add(2 + ib * 8 + k) as usize];
                        let q0 = apply_signs(from_u32x4([g(0), g(1), g(2), g(3)]), signs as u16);
                        let q1 = apply_signs(from_u32x4([g(4), g(5), g(6), g(7)]), (signs >> 16) as u16);
                        let x0 = vld1q_s8(a.add(4 + ib * 32) as *const i8);
                        let x1 = vld1q_s8(a.add(4 + ib * 32 + 16) as *const i8);
                        let sub = $add($add(vdupq_n_s32(0), q0, x0), q1, x1);
                        let sc = (1 + 2 * (aux >> 28)) as i32;
                        total = vmlaq_n_s32(total, sub, sc);
                    }
                    let dy = (a as *const f32).read_unaligned();
                    s += f16_at(w) * dy * 0.25 * vaddvq_s32(total) as f32;
                }
                s
            }

            /// A row of `IQ3_S` weights (110 bytes/block) times one `Q8_K` activation row (292 bytes/block).
            ///
            /// # Safety
            /// Needs the features of this module. `w` holds `blocks` `IQ3_S` blocks and `a` as many `Q8_K` blocks.
            #[target_feature(enable = $features)]
            pub unsafe fn dot_iq3s(w: *const u8, a: *const u8, blocks: usize) -> f32 {
                let mut s = 0f32;
                for i in 0..blocks {
                    let (w, a) = (w.add(i * 110), a.add(i * 292));
                    let mut total = vdupq_n_s32(0);
                    for ib in 0..8 {
                        let high = *w.add(66 + ib) as u32;
                        let signs = (w.add(74 + ib * 4) as *const u32).read_unaligned();
                        let g = |k: usize| IQ3S_GRID[*w.add(2 + ib * 8 + k) as usize | ((high << (8 - k)) & 256) as usize];
                        let q0 = apply_signs(from_u32x4([g(0), g(1), g(2), g(3)]), signs as u16);
                        let q1 = apply_signs(from_u32x4([g(4), g(5), g(6), g(7)]), (signs >> 16) as u16);
                        let x0 = vld1q_s8(a.add(4 + ib * 32) as *const i8);
                        let x1 = vld1q_s8(a.add(4 + ib * 32 + 16) as *const i8);
                        let sub = $add($add(vdupq_n_s32(0), q0, x0), q1, x1);
                        let sb = (*w.add(106 + ib / 2) >> ((ib % 2) * 4)) & 15;
                        total = vmlaq_n_s32(total, sub, 1 + 2 * sb as i32);
                    }
                    let dy = (a as *const f32).read_unaligned();
                    s += f16_at(w) * dy * vaddvq_s32(total) as f32;
                }
                s
            }
        }
    };
}

iq23_kernels!(base, "neon", add_pairs);
iq23_kernels!(dotprod, "neon,dotprod", sdot);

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
        let d = f16::from_f32(0.0625).to_bits().to_le_bytes();
        for b in w.chunks_exact_mut(sz) {
            b[0..2].copy_from_slice(&d);
        }
        w
    }

    fn close(got: f32, want: f32, label: &str) {
        let tol = 1e-4 * want.abs().max(1.0);
        assert!((got - want).abs() <= tol, "{label}: got {got} want {want} (diff {})", (got - want).abs());
    }

    #[test]
    fn iq2_and_iq3_match_scalar() {
        let types = [GgmlType::Iq2Xxs, GgmlType::Iq2Xs, GgmlType::Iq2S, GgmlType::Iq3Xxs, GgmlType::Iq3S];
        for blocks in [1, 3, 9] {
            for extreme in [false, true] {
                let act = make_q8k(blocks, 0x9E37_79B9_7F4A_7C15 ^ blocks as u64, extreme);
                for ty in types {
                    let w = make_weights(ty, blocks, 0x517C_C1B7_2722_0A95 ^ ty as u64 ^ blocks as u64, extreme);
                    let want = vec_dot(ty, &w, &act, blocks * 256);
                    // SAFETY: NEON is mandatory on aarch64 and slices hold `blocks` blocks.
                    unsafe {
                        let got_base = match ty {
                            GgmlType::Iq2Xxs => base::dot_iq2xxs(w.as_ptr(), act.as_ptr(), blocks),
                            GgmlType::Iq2Xs => base::dot_iq2xs(w.as_ptr(), act.as_ptr(), blocks),
                            GgmlType::Iq2S => base::dot_iq2s(w.as_ptr(), act.as_ptr(), blocks),
                            GgmlType::Iq3Xxs => base::dot_iq3xxs(w.as_ptr(), act.as_ptr(), blocks),
                            _ => base::dot_iq3s(w.as_ptr(), act.as_ptr(), blocks),
                        };
                        close(got_base, want, &format!("{} base b={blocks} ext={extreme}", ty.name()));
                        if crate::cpu::neon::has_dotprod() {
                            let got_dp = match ty {
                                GgmlType::Iq2Xxs => dotprod::dot_iq2xxs(w.as_ptr(), act.as_ptr(), blocks),
                                GgmlType::Iq2Xs => dotprod::dot_iq2xs(w.as_ptr(), act.as_ptr(), blocks),
                                GgmlType::Iq2S => dotprod::dot_iq2s(w.as_ptr(), act.as_ptr(), blocks),
                                GgmlType::Iq3Xxs => dotprod::dot_iq3xxs(w.as_ptr(), act.as_ptr(), blocks),
                                _ => dotprod::dot_iq3s(w.as_ptr(), act.as_ptr(), blocks),
                            };
                            close(got_dp, want, &format!("{} dotprod b={blocks} ext={extreme}", ty.name()));
                        }
                    }
                }
            }
        }
    }
}
