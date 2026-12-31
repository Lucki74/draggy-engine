//! Element-wise steps between the matrix products. They are written as plain loops and compiled
//! once per processor level.

use super::Cpu;
#[cfg(target_arch = "x86_64")]
use super::Level;
use crate::quant::{quantize_act, ActFmt};
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};

/// `a * b + c`, fused where the level has the instruction. Without it `mul_add` is a slow call.
#[inline(always)]
pub(super) fn fma<const F: bool>(a: f32, b: f32, c: f32) -> f32 {
    if F {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Below this `exp` returns 0.
const LOWEST: f32 = -87.3;

/// e to the power `x`, for `x` up to 88, to about two units in the last place.
#[inline(always)]
pub(super) fn exp<const F: bool>(x: f32) -> f32 {
    const ROUND: f32 = 12_582_912.0;
    let v = x.clamp(LOWEST, 88.0);
    // Adding 1.5 * 2^23 leaves the rounded number in the low bits.
    let z = fma::<F>(v, std::f32::consts::LOG2_E, ROUND);
    let n = z - ROUND;
    let r = fma::<F>(n, -1.428_606_8e-6, fma::<F>(n, -0.693_145_75, v));
    let mut p = 1.0 / 720.0;
    for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = fma::<F>(p, r, c);
    }
    let two_n = f32::from_bits((z.to_bits() << 23).wrapping_add(0x3f80_0000));
    if x < LOWEST {
        0.0
    } else {
        p * two_n
    }
}

/// Compiles a function body once per level and picks the version for `cpu`. The body is generic over
/// whether multiply-add is fused.
macro_rules! per_level {
    ($(#[$doc:meta])* $vis:vis fn $name:ident = $body:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)?) => {
        $(#[$doc])*
        $vis fn $name(cpu: Cpu, $($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma,f16c")]
                unsafe fn avx2($($arg: $ty),*) $(-> $ret)? {
                    $body::<true>($($arg),*)
                }
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma,f16c")]
                unsafe fn avx512($($arg: $ty),*) $(-> $ret)? {
                    $body::<true>($($arg),*)
                }
                match cpu.level() {
                    Level::Plain => {}
                    // SAFETY: `cpu` proves the instructions, and the body is safe code.
                    Level::Avx512 => return unsafe { avx512($($arg),*) },
                    // SAFETY: as above.
                    _ => return unsafe { avx2($($arg),*) },
                }
            }
            let _ = cpu;
            $body::<{ cfg!(target_arch = "aarch64") }>($($arg),*)
        }
    };
}
pub(super) use per_level;

per_level! {
    /// `x = x / rms(x) * w`.
    pub fn rmsnorm = rmsnorm_body(x: &mut [f32], w: &[f32], eps: f32)
}

#[inline(always)]
fn rmsnorm_body<const F: bool>(x: &mut [f32], w: &[f32], eps: f32) {
    let mut sums = [0f32; 16];
    let (parts, rest) = x.as_chunks::<16>();
    let rest: f32 = rest.iter().map(|v| v * v).sum();
    for p in parts {
        for i in 0..16 {
            sums[i] = fma::<F>(p[i], p[i], sums[i]);
        }
    }
    let mean = (sums.iter().sum::<f32>() + rest) / x.len() as f32;
    let s = 1.0 / (mean + eps).sqrt();
    for (x, w) in x.iter_mut().zip(w) {
        *x = *x * s * w;
    }
}

per_level! {
    /// `x = (x - mean(x)) / deviation(x) * w + b`.
    pub fn layernorm = layernorm_body(x: &mut [f32], w: &[f32], b: &[f32], eps: f32)
}

#[inline(always)]
fn layernorm_body<const F: bool>(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let n = x.len() as f32;
    let mut sums = [0f32; 16];
    let (parts, rest) = x.as_chunks::<16>();
    for p in parts {
        for i in 0..16 {
            sums[i] += p[i];
        }
    }
    let mean = (sums.iter().sum::<f32>() + rest.iter().sum::<f32>()) / n;
    let mut squares = [0f32; 16];
    for p in parts {
        for i in 0..16 {
            let v = p[i] - mean;
            squares[i] = fma::<F>(v, v, squares[i]);
        }
    }
    let rest: f32 = rest.iter().map(|v| (v - mean) * (v - mean)).sum();
    let s = 1.0 / ((squares.iter().sum::<f32>() + rest) / n + eps).sqrt();
    for ((x, w), b) in x.iter_mut().zip(w).zip(b) {
        *x = fma::<F>((*x - mean) * s, *w, *b);
    }
}

/// What bends the numbers of a gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Silu,
    /// GELU in its tanh form, which is close to the exact one.
    Gelu,
    /// GELU as it is defined, with the error function.
    GeluErf,
}

/// `g = act(g) * u`.
pub fn gated_act(cpu: Cpu, g: &mut [f32], u: &[f32], act: Act) {
    #[cfg(target_arch = "x86_64")]
    if cpu.level() != Level::Plain {
        // SAFETY: every level above plain has AVX2 and FMA.
        unsafe { gated_act_avx2(g, u, act) };
    } else {
        gated_act_body::<false>(g, u, act);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = cpu;
        // SAFETY: AArch64 baseline guarantees NEON.
        unsafe { gated_act_neon(g, u, act) };
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = cpu;
        gated_act_body::<false>(g, u, act);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp8_avx2(x: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let lowest = _mm256_set1_ps(LOWEST);
    let highest = _mm256_set1_ps(88.0);
    let round = _mm256_set1_ps(12_582_912.0);
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(-0.693_145_75);
    let ln2_lo = _mm256_set1_ps(-1.428_606_8e-6);
    // Keep `x` as the second operand so NaN passes through like `f32::clamp`.
    let v = _mm256_min_ps(highest, _mm256_max_ps(lowest, x));
    let z = _mm256_fmadd_ps(v, log2e, round);
    let n = _mm256_sub_ps(z, round);
    let r = _mm256_fmadd_ps(n, ln2_lo, _mm256_fmadd_ps(n, ln2_hi, v));
    let mut p = _mm256_set1_ps(1.0 / 720.0);
    for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    }
    let zi = _mm256_castps_si256(z);
    let two_n = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(zi, 23), _mm256_set1_epi32(0x3f80_0000)));
    let res = _mm256_mul_ps(p, two_n);
    // `_CMP_LT_OQ` is false for NaN, matching scalar `if x < LOWEST { 0.0 }`.
    let mask = _mm256_cmp_ps(x, lowest, _CMP_LT_OQ);
    _mm256_andnot_ps(mask, res)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn erfc8_avx2(x: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let t = _mm256_div_ps(one, _mm256_fmadd_ps(_mm256_set1_ps(0.327_591_1), x, one));
    let mut p = _mm256_set1_ps(1.061_405_4);
    for c in [-1.453_152_1, 1.421_413_8, -0.284_496_72, 0.254_829_6, 0.0] {
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(c));
    }
    let neg_x2 = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(x, x));
    _mm256_mul_ps(p, exp8_avx2(neg_x2))
}

/// Replaces each element with `exp(x[i] - sub)` using AVX2/FMA.
///
/// # Safety
/// Caller must ensure the CPU supports AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn exp_sub_avx2(x: &mut [f32], sub: f32) {
    use core::arch::x86_64::*;
    let s = _mm256_set1_ps(sub);
    let (chunks, rest) = x.as_chunks_mut::<8>();
    for c in chunks {
        let v = _mm256_sub_ps(_mm256_loadu_ps(c.as_ptr()), s);
        _mm256_storeu_ps(c.as_mut_ptr(), exp8_avx2(v));
    }
    for v in rest {
        *v = exp::<true>(*v - sub);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gated_act_avx2(g: &mut [f32], u: &[f32], act: Act) {
    use core::arch::x86_64::*;
    let n = g.len().min(u.len());
    let pairs = n / 8;
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    match act {
        Act::Silu => {
            for i in 0..pairs {
                let off = i * 8;
                let a = _mm256_loadu_ps(g.as_ptr().add(off));
                let b = _mm256_loadu_ps(u.as_ptr().add(off));
                let e = exp8_avx2(_mm256_sub_ps(zero, a));
                let out = _mm256_mul_ps(_mm256_div_ps(a, _mm256_add_ps(one, e)), b);
                _mm256_storeu_ps(g.as_mut_ptr().add(off), out);
            }
        }
        Act::Gelu => {
            let c0 = _mm256_set1_ps(1.595_769);
            let c1 = _mm256_set1_ps(0.044715);
            for i in 0..pairs {
                let off = i * 8;
                let a = _mm256_loadu_ps(g.as_ptr().add(off));
                let b = _mm256_loadu_ps(u.as_ptr().add(off));
                let a3 = _mm256_mul_ps(_mm256_mul_ps(a, a), a);
                let t = _mm256_mul_ps(c0, _mm256_add_ps(a, _mm256_mul_ps(c1, a3)));
                let e = exp8_avx2(_mm256_sub_ps(zero, t));
                let out = _mm256_mul_ps(_mm256_div_ps(a, _mm256_add_ps(one, e)), b);
                _mm256_storeu_ps(g.as_mut_ptr().add(off), out);
            }
        }
        Act::GeluErf => {
            let half = _mm256_set1_ps(0.5);
            let inv_sqrt2 = _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
            let sign_mask = _mm256_set1_ps(-0.0);
            for i in 0..pairs {
                let off = i * 8;
                let a = _mm256_loadu_ps(g.as_ptr().add(off));
                let b = _mm256_loadu_ps(u.as_ptr().add(off));
                let abs_a = _mm256_andnot_ps(sign_mask, a);
                let lost = _mm256_mul_ps(half, erfc8_avx2(_mm256_mul_ps(abs_a, inv_sqrt2)));
                let neg = _mm256_cmp_ps(a, zero, _CMP_LT_OQ);
                let share = _mm256_blendv_ps(_mm256_sub_ps(one, lost), lost, neg);
                let out = _mm256_mul_ps(a, _mm256_mul_ps(share, b));
                _mm256_storeu_ps(g.as_mut_ptr().add(off), out);
            }
        }
    }
    let done = pairs * 8;
    if done < n {
        gated_act_body::<true>(&mut g[done..n], &u[done..n], act);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn exp4_neon(x: core::arch::aarch64::float32x4_t) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::*;
    let lowest = vdupq_n_f32(LOWEST);
    let highest = vdupq_n_f32(88.0);
    let round = vdupq_n_f32(12_582_912.0);
    let log2e = vdupq_n_f32(std::f32::consts::LOG2_E);
    let ln2_hi = vdupq_n_f32(-0.693_145_75);
    let ln2_lo = vdupq_n_f32(-1.428_606_8e-6);
    // ARM64 `vmaxq_f32`/`vminq_f32` propagate NaN, matching `f32::clamp`.
    let v = vminq_f32(vmaxq_f32(x, lowest), highest);
    let z = vfmaq_f32(round, v, log2e);
    let n = vsubq_f32(z, round);
    let r = vfmaq_f32(vfmaq_f32(v, n, ln2_hi), n, ln2_lo);
    let mut p = vdupq_n_f32(1.0 / 720.0);
    for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = vfmaq_f32(vdupq_n_f32(c), p, r);
    }
    let zi = vreinterpretq_u32_f32(z);
    let two_n = vreinterpretq_f32_u32(vaddq_u32(vshlq_n_u32::<23>(zi), vdupq_n_u32(0x3f80_0000)));
    let res = vmulq_f32(p, two_n);
    // `vcltq_f32` is false for NaN, matching scalar `if x < LOWEST { 0.0 }`.
    let mask = vcltq_f32(x, lowest);
    vbslq_f32(mask, vdupq_n_f32(0.0), res)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn erfc4_neon(x: core::arch::aarch64::float32x4_t) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::*;
    let one = vdupq_n_f32(1.0);
    let t = vdivq_f32(one, vfmaq_f32(one, vdupq_n_f32(0.327_591_1), x));
    let mut p = vdupq_n_f32(1.061_405_4);
    for c in [-1.453_152_1, 1.421_413_8, -0.284_496_72, 0.254_829_6, 0.0] {
        p = vfmaq_f32(vdupq_n_f32(c), p, t);
    }
    let neg_x2 = vnegq_f32(vmulq_f32(x, x));
    vmulq_f32(p, exp4_neon(neg_x2))
}

/// Replaces each element with `exp(x[i] - sub)` using AArch64 NEON.
///
/// # Safety
/// Caller must ensure AArch64 NEON is available (guaranteed by the baseline target).
#[cfg(target_arch = "aarch64")]
pub(super) unsafe fn exp_sub_neon(x: &mut [f32], sub: f32) {
    use core::arch::aarch64::*;
    let s = vdupq_n_f32(sub);
    let (chunks, rest) = x.as_chunks_mut::<4>();
    for c in chunks {
        let v = vsubq_f32(vld1q_f32(c.as_ptr()), s);
        vst1q_f32(c.as_mut_ptr(), exp4_neon(v));
    }
    for v in rest {
        *v = exp::<true>(*v - sub);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn gated_act_neon(g: &mut [f32], u: &[f32], act: Act) {
    use core::arch::aarch64::*;
    let n = g.len().min(u.len());
    let quads = n / 4;
    let one = vdupq_n_f32(1.0);
    let zero = vdupq_n_f32(0.0);
    match act {
        Act::Silu => {
            for i in 0..quads {
                let off = i * 4;
                let a = vld1q_f32(g.as_ptr().add(off));
                let b = vld1q_f32(u.as_ptr().add(off));
                let e = exp4_neon(vnegq_f32(a));
                let out = vmulq_f32(vdivq_f32(a, vaddq_f32(one, e)), b);
                vst1q_f32(g.as_mut_ptr().add(off), out);
            }
        }
        Act::Gelu => {
            let c0 = vdupq_n_f32(1.595_769);
            let c1 = vdupq_n_f32(0.044715);
            for i in 0..quads {
                let off = i * 4;
                let a = vld1q_f32(g.as_ptr().add(off));
                let b = vld1q_f32(u.as_ptr().add(off));
                let a3 = vmulq_f32(vmulq_f32(a, a), a);
                let t = vmulq_f32(c0, vfmaq_f32(a, c1, a3));
                let e = exp4_neon(vnegq_f32(t));
                let out = vmulq_f32(vdivq_f32(a, vaddq_f32(one, e)), b);
                vst1q_f32(g.as_mut_ptr().add(off), out);
            }
        }
        Act::GeluErf => {
            let half = vdupq_n_f32(0.5);
            let inv_sqrt2 = vdupq_n_f32(std::f32::consts::FRAC_1_SQRT_2);
            for i in 0..quads {
                let off = i * 4;
                let a = vld1q_f32(g.as_ptr().add(off));
                let b = vld1q_f32(u.as_ptr().add(off));
                let abs_a = vabsq_f32(a);
                let lost = vmulq_f32(half, erfc4_neon(vmulq_f32(abs_a, inv_sqrt2)));
                let neg = vcltq_f32(a, zero);
                let share = vbslq_f32(neg, lost, vsubq_f32(one, lost));
                let out = vmulq_f32(a, vmulq_f32(share, b));
                vst1q_f32(g.as_mut_ptr().add(off), out);
            }
        }
    }
    let done = quads * 4;
    if done < n {
        gated_act_body::<true>(&mut g[done..n], &u[done..n], act);
    }
}

#[inline(always)]
fn gated_act_body<const F: bool>(g: &mut [f32], u: &[f32], act: Act) {
    match act {
        Act::Silu => {
            for (a, b) in g.iter_mut().zip(u) {
                *a = *a / (1.0 + exp::<F>(-*a)) * b;
            }
        }
        // (1 + tanh(t)) / 2 is 1 / (1 + exp(-2t)), and 2t is sqrt(8 / pi) * (x + 0.044715 x^3).
        Act::Gelu => {
            for (a, b) in g.iter_mut().zip(u) {
                let t = 1.595_769 * (*a + 0.044715 * *a * *a * *a);
                *a = *a / (1.0 + exp::<F>(-t)) * b;
            }
        }
        // The share of `x` that stays is (1 + erf(x / sqrt(2))) / 2.
        Act::GeluErf => {
            for (a, b) in g.iter_mut().zip(u) {
                let lost = 0.5 * erfc::<F>(a.abs() * std::f32::consts::FRAC_1_SQRT_2);
                *a *= if *a < 0.0 { lost } else { 1.0 - lost } * b;
            }
        }
    }
}

/// 1 minus the error function, for `x` from 0 on. Off by at most 1.5e-7, not counting how `f32` rounds: formula 7.1.26 of
/// Abramowitz and Stegun, Handbook of Mathematical Functions.
#[inline(always)]
fn erfc<const F: bool>(x: f32) -> f32 {
    let t = 1.0 / fma::<F>(0.327_591_1, x, 1.0);
    let mut p = 1.061_405_4;
    for c in [-1.453_152_1, 1.421_413_8, -0.284_496_72, 0.254_829_6, 0.0] {
        p = fma::<F>(p, t, c);
    }
    p * exp::<F>(-x * x)
}

per_level! {
    /// Turns the pairs of a head by the angles whose cosines and sines are given. A pair is two
    /// neighbours, or with `halves` the same place of both halves of the first `2 * cos.len()` values.
    pub fn rotate = rotate_body(x: &mut [f32], cos: &[f32], sin: &[f32], halves: bool)
}

#[inline(always)]
fn rotate_body<const F: bool>(x: &mut [f32], cos: &[f32], sin: &[f32], halves: bool) {
    let n = cos.len();
    if halves {
        let (a, b) = x[..2 * n].split_at_mut(n);
        for (((a, b), c), s) in a.iter_mut().zip(b).zip(cos).zip(sin) {
            (*a, *b) = (*a * c - *b * s, *a * s + *b * c);
        }
    } else {
        for ((p, c), s) in x[..2 * n].as_chunks_mut::<2>().0.iter_mut().zip(cos).zip(sin) {
            *p = [p[0] * c - p[1] * s, p[0] * s + p[1] * c];
        }
    }
}

per_level! {
    /// `x += y * s`.
    pub fn add_scaled = add_scaled_body(x: &mut [f32], y: &[f32], s: f32)
}

#[inline(always)]
fn add_scaled_body<const F: bool>(x: &mut [f32], y: &[f32], s: f32) {
    // Skip multiplying by 1.0 (matches llama.cpp 358311e5f for Granite residual_scale = 1.0).
    if s == 1.0 {
        for (a, b) in x.iter_mut().zip(y) {
            *a += *b;
        }
        return;
    }
    for (a, b) in x.iter_mut().zip(y) {
        *a = fma::<F>(*b, s, *a);
    }
}

/// `quantize_act` with faster Q8_0 and Q8_K encoders where the processor has them.
pub fn quantize(cpu: Cpu, fmt: ActFmt, x: &[f32], out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if fmt == ActFmt::Q8K && cpu.level() != Level::Plain {
        for (x, o) in x.chunks_exact(256).zip(out.chunks_exact_mut(292)) {
            // SAFETY: every level above plain has AVX2 and FMA, and the chunks have the sizes asked for.
            if !unsafe { super::x86::quantize_q8k(x.as_ptr(), o.as_mut_ptr()) } {
                o.fill(0);
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if fmt == ActFmt::Q8_0 && cpu.level() != Level::Plain {
        for (x, o) in x.chunks_exact(32).zip(out.chunks_exact_mut(34)) {
            // SAFETY: every level above plain has AVX2 and F16C, and the chunks have the sizes asked for.
            unsafe { super::x86::quantize_q8_0(x.as_ptr(), o.as_mut_ptr()) };
        }
        return;
    }
    let _ = cpu;
    quantize_act(fmt, x, out);
}

/// Converts f16 bits to f32.
pub fn from_f16(cpu: Cpu, x: &[u16], out: &mut [f32]) {
    assert_eq!(x.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    if cpu.level() != Level::Plain {
        // SAFETY: every level above plain has F16C, and both slices have the same length.
        unsafe { super::x86::from_f16(x.as_ptr(), out.as_mut_ptr(), x.len()) };
        return;
    }
    let _ = cpu;
    // Where the processor can, as on 64-bit ARM, this converts four values with one instruction.
    x.reinterpret_cast::<half::f16>().convert_to_f32_slice(out);
}

/// Converts f32 to f16 bits, rounding to the nearest.
pub fn to_f16(cpu: Cpu, x: &[f32], out: &mut [u16]) {
    assert_eq!(x.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    if cpu.level() != Level::Plain {
        // SAFETY: every level above plain has F16C, and both slices have the same length.
        unsafe { super::x86::to_f16(x.as_ptr(), out.as_mut_ptr(), x.len()) };
        return;
    }
    let _ = cpu;
    out.reinterpret_cast_mut::<half::f16>().convert_from_f32_slice(x);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(n: usize, seed: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * 37 + seed * 11) % 101) as f32 * 0.13 - 6.5 + (i % 7) as f32 * 0.01).collect()
    }

    #[test]
    fn exp_is_close_over_its_whole_range() {
        for i in -9000..8800 {
            let x = i as f32 * 0.01;
            for got in [exp::<true>(x), exp::<false>(x)] {
                let want = if x < LOWEST { 0.0 } else { x.exp() };
                assert!((got - want).abs() <= want * 3e-7, "{x}: {got} {want}");
            }
        }
        assert_eq!(exp::<false>(f32::NEG_INFINITY), 0.0);
    }

    /// Every half float, and floats that need rounding, in lengths that leave each size of rest behind a group of four.
    #[test]
    fn half_floats_convert_as_one_at_a_time() {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        let floats: Vec<f32> = (0..4099).map(|i| (i as f32 - 2049.0) * 1.000_244_1 * [1e-8, 1e-4, 1.0, 40.0][i % 4]).collect();
        for cpu in Cpu::all() {
            for rest in 0..9 {
                let x = &all[..all.len() - rest];
                let mut wide = vec![0f32; x.len()];
                from_f16(cpu, x, &mut wide);
                for (got, v) in wide.iter().zip(x) {
                    assert_eq!(got.to_bits(), half::f16::from_bits(*v).to_f32().to_bits(), "{} {v:#06x}", cpu.name());
                }
                let x = &floats[..floats.len() - rest];
                let mut half = vec![0u16; x.len()];
                to_f16(cpu, x, &mut half);
                for (got, v) in half.iter().zip(x) {
                    assert_eq!(*got, half::f16::from_f32(*v).to_bits(), "{} {v}", cpu.name());
                }
            }
        }
    }

    #[test]
    fn erfc_is_close() {
        // From Python's math.erfc.
        let known = [
            (0.0, 1.0),
            (0.1, 0.8875371),
            (0.5, 0.4795001),
            (1.0, 0.1572992),
            (1.5, 0.0338949),
            (2.0, 0.0046777),
            (3.0, 2.20905e-5),
            (4.0, 1.54173e-8),
        ];
        for (x, want) in known {
            for got in [erfc::<true>(x), erfc::<false>(x)] {
                assert!((got - want).abs() < 3e-7, "{x}: {got} {want}");
            }
        }
    }

    #[test]
    fn every_level_agrees_with_plain() {
        let near = |a: &[f32], b: &[f32], what: &str| {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert!((x - y).abs() <= 1e-5 * y.abs().max(1e-3), "{what} {i}: {x} {y}");
            }
        };
        let plain = Cpu::all()[0];
        for cpu in Cpu::all() {
            for n in [1usize, 15, 64, 300, 2048] {
                let (x, w) = (wave(n, 1), wave(n, 2));
                let run = |cpu| {
                    let (mut norm, mut near, mut far) = (x.clone(), x.clone(), x.clone());
                    rmsnorm(cpu, &mut norm, &w, 1e-5);
                    rotate(cpu, &mut near, &w[..n / 2], &x[..n / 2], false);
                    rotate(cpu, &mut far, &w[..n / 2], &x[..n / 2], true);
                    let [mut silu, mut gelu, mut erf, mut sum] = [(); 4].map(|_| x.clone());
                    gated_act(cpu, &mut silu, &w, Act::Silu);
                    gated_act(cpu, &mut gelu, &w, Act::Gelu);
                    gated_act(cpu, &mut erf, &w, Act::GeluErf);
                    add_scaled(cpu, &mut sum, &w, 0.3);
                    let mut half = vec![0u16; n];
                    to_f16(cpu, &x, &mut half);
                    let mut back = vec![0f32; n];
                    from_f16(cpu, &half, &mut back);
                    ([norm, near, far, silu, gelu, erf, sum], half, back)
                };
                let (a, b) = (run(cpu), run(plain));
                for (name, (a, b)) in ["norm", "near pairs", "far pairs", "silu", "gelu", "erf", "sum"].iter().zip(a.0.iter().zip(&b.0)) {
                    near(a, b, name);
                }
                assert_eq!(a.1, b.1);
                assert_eq!(a.2, b.2);
                let (mut got, mean) = (x.clone(), x.iter().sum::<f32>() / n as f32);
                layernorm(cpu, &mut got, &w, &x, 1e-5);
                let square = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n as f32;
                for i in 0..n {
                    let want = (x[i] - mean) / (square + 1e-5).sqrt() * w[i] + x[i];
                    assert!((got[i] - want).abs() < 2e-5, "layer norm {i} of {n}: {} {want}", got[i]);
                }
            }
            let mut x = wave(1024, 3);
            x[256..512].fill(0.0);
            x[700] = -9.0;
            x[701] = 9.0;
            // NaN before and after the largest value, 32 places on so that both are in the same place of a register, and
            // a block that has nothing else.
            for i in [0, 9, 132, 255] {
                x[i] = f32::NAN;
            }
            x[100] = 50.0;
            x[768..].fill(f32::NAN);
            let (mut a, mut b) = (vec![1u8; 4 * 292], vec![2u8; 4 * 292]);
            quantize(cpu, ActFmt::Q8K, &x, &mut a);
            quantize(plain, ActFmt::Q8K, &x, &mut b);
            assert_eq!(a, b, "{}", cpu.name());

            // Halves between two steps, both zeros, NaN, infinity, and values so small that 127 / max overflows.
            let mut x: Vec<f32> = (0..8 * 32).map(|i| (i % 255) as f32 * 0.5 - 63.5).collect();
            x[0] = 127.0;
            x[32..64].fill(0.0);
            x[33] = -0.0;
            x[70] = f32::NAN;
            x[100] = f32::INFINITY;
            x[101] = -1.0;
            x[128..160].fill(f32::NAN);
            x[160..192].fill(1e-44);
            x[161] = -1e-44;
            x[162] = 0.0;
            x[192..224].fill(f32::MAX);
            x[193] = f32::MIN;
            let (mut a, mut b) = (vec![1u8; 8 * 34], vec![2u8; 8 * 34]);
            quantize(cpu, ActFmt::Q8_0, &x, &mut a);
            quantize(plain, ActFmt::Q8_0, &x, &mut b);
            assert_eq!(a, b, "{}", cpu.name());
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_exp_and_gated_act_match_scalar() {
        let vals = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -87.4,
            -87.3,
            -10.0,
            -1.0,
            -1e-40,
            -0.0,
            0.0,
            1e-40,
            0.5,
            1.0,
            10.0,
            88.0,
            90.0,
            3.25,
        ];
        for n in [1usize, 3, 4, 5, 7, 15, vals.len()] {
            let mut got = vals[..n].to_vec();
            let want: Vec<f32> = got.iter().map(|v| exp::<true>(*v - 0.5)).collect();
            // SAFETY: AArch64 baseline guarantees NEON.
            unsafe { exp_sub_neon(&mut got, 0.5) };
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                if w.is_nan() {
                    assert!(g.is_nan(), "n={n} i={i}: got {g} want NaN");
                } else {
                    assert!((g - w).abs() <= w.abs().max(1e-6) * 2e-6, "n={n} i={i}: got {g} want {w}");
                }
            }
        }
        let u = vec![0.75f32; vals.len()];
        for act in [Act::Silu, Act::Gelu, Act::GeluErf] {
            for n in [1usize, 3, 5, 15, vals.len()] {
                let mut got = vals[..n].to_vec();
                let mut want = vals[..n].to_vec();
                // SAFETY: AArch64 baseline guarantees NEON.
                unsafe { gated_act_neon(&mut got, &u[..n], act) };
                gated_act_body::<true>(&mut want, &u[..n], act);
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    if w.is_nan() {
                        assert!(g.is_nan(), "{act:?} n={n} i={i}: got {g} want NaN");
                    } else if w.is_infinite() {
                        assert_eq!(g.to_bits(), w.to_bits(), "{act:?} n={n} i={i}: got {g} want {w}");
                    } else {
                        assert!((g - w).abs() <= w.abs().max(1e-5) * 2e-5, "{act:?} n={n} i={i}: got {g} want {w}");
                    }
                }
            }
        }
    }

    #[test]
    fn add_scaled_skips_unit_scale() {
        let base = [0.0f32, -0.0, 1.5, -2.25, 1e-40, 3.0];
        let y = [1.0f32, -0.0, -0.5, 4.75, 1e-40, -3.0];
        let cpu = Cpu::all()[0];
        let mut got = base;
        add_scaled(cpu, &mut got, &y, 1.0);
        for (i, ((&g, &a), &b)) in got.iter().zip(&base).zip(&y).enumerate() {
            assert_eq!(g.to_bits(), (a + b).to_bits(), "unit scale i={i}");
        }
        let mut scaled = base;
        add_scaled(cpu, &mut scaled, &y, 0.5);
        for (i, ((&g, &a), &b)) in scaled.iter().zip(&base).zip(&y).enumerate() {
            assert_eq!(g.to_bits(), (b * 0.5 + a).to_bits(), "scaled i={i}");
        }
    }
}
