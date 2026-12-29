//! Hand-vectorized dot products with runtime feature dispatch.
//! Every `unsafe` block is reached only after the matching
//! feature check and reads inside slice bounds. The kernels for ARM are in `cpu/neon.rs`.
#![allow(unsafe_code)]

#[cfg(target_arch = "aarch64")]
use crate::cpu::neon;
use half::{bf16, f16};
#[cfg(target_arch = "aarch64")]
use std::arch::is_aarch64_feature_detected;

#[inline(always)]
fn f16_at(b: &[u8], o: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[o], b[o + 1]])).to_f32()
}

pub fn dot_f16_f32(w: &[u8], act: &[u8], n: usize) -> f32 {
    assert!(w.len() >= n * 2 && act.len() >= n * 4);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
            // SAFETY: features checked above; bounds asserted above.
            return unsafe { x86::dot_f16_f32(w.as_ptr(), act.as_ptr(), n) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if is_aarch64_feature_detected!("neon") {
            // SAFETY: feature checked above; bounds asserted above.
            return unsafe { neon::dot_f16_f32(w.as_ptr(), act.as_ptr(), n) };
        }
    }
    let mut s = 0f32;
    for i in 0..n {
        s += f16_at(w, i * 2) * f32::from_le_bytes([act[i * 4], act[i * 4 + 1], act[i * 4 + 2], act[i * 4 + 3]]);
    }
    s
}

pub fn dot_f32_f32(w: &[u8], act: &[u8], n: usize) -> f32 {
    assert!(w.len() >= n * 4 && act.len() >= n * 4);
    #[cfg(target_arch = "aarch64")]
    {
        if is_aarch64_feature_detected!("neon") {
            // SAFETY: feature checked above; bounds asserted above.
            return unsafe { neon::dot_f32(w.as_ptr(), act.as_ptr(), n) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: features checked above; bounds asserted above.
            return unsafe { x86::dot_f32_f32(w.as_ptr(), act.as_ptr(), n) };
        }
    }
    plain_f32(w, act, n)
}

pub fn dot_bf16_f32(w: &[u8], act: &[u8], n: usize) -> f32 {
    assert!(w.len() >= n * 2 && act.len() >= n * 4);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: features checked above; bounds asserted above.
            return unsafe { x86::dot_bf16_f32(w.as_ptr(), act.as_ptr(), n) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if is_aarch64_feature_detected!("neon") {
            // SAFETY: feature checked above; bounds asserted above.
            return unsafe { neon::dot_bf16_f32(w.as_ptr(), act.as_ptr(), n) };
        }
    }
    plain_bf16(w, act, n)
}

pub(crate) fn plain_bf16(w: &[u8], act: &[u8], n: usize) -> f32 {
    let mut s = 0f32;
    for i in 0..n {
        s += bf16::from_bits(u16::from_le_bytes([w[i * 2], w[i * 2 + 1]])).to_f32()
            * f32::from_le_bytes([act[i * 4], act[i * 4 + 1], act[i * 4 + 2], act[i * 4 + 3]]);
    }
    s
}

pub(crate) fn plain_f32(w: &[u8], act: &[u8], n: usize) -> f32 {
    let at = |b: &[u8], i: usize| f32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
    let mut s = 0f32;
    for i in 0..n {
        s += at(w, i) * at(act, i);
    }
    s
}

pub fn dot_q4_0_q8_0(w: &[u8], act: &[u8], n: usize) -> f32 {
    let nb = (n / 32).min(w.len() / 18).min(act.len() / 34);
    #[cfg(target_arch = "aarch64")]
    {
        if is_aarch64_feature_detected!("neon") {
            let (w, a) = (w.as_ptr(), act.as_ptr());
            // SAFETY: features checked here; both slices hold `nb` blocks.
            return unsafe {
                if neon::has_dotprod() {
                    neon::dotprod::dot_q4_0(w, a, nb)
                } else {
                    neon::base::dot_q4_0(w, a, nb)
                }
            };
        }
    }
    plain_q4_0(w, act, nb)
}

pub(crate) fn plain_q4_0(w: &[u8], act: &[u8], nb: usize) -> f32 {
    let mut s = 0f32;
    for (wb, ab) in w.chunks_exact(18).zip(act.chunks_exact(34)).take(nb) {
        let mut sumi = 0i32;
        for j in 0..16 {
            sumi += ((wb[2 + j] & 0xF) as i32 - 8) * (ab[2 + j] as i8 as i32);
            sumi += ((wb[2 + j] >> 4) as i32 - 8) * (ab[18 + j] as i8 as i32);
        }
        s += sumi as f32 * f16_at(wb, 0) * f16_at(ab, 0);
    }
    s
}

pub fn dot_q8_0_q8_0(w: &[u8], act: &[u8], n: usize) -> f32 {
    let nb = n / 32;
    assert!(w.len() >= nb * 34 && act.len() >= nb * 34);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: features checked above; bounds asserted above.
            return unsafe { x86::dot_q8_0(w.as_ptr(), act.as_ptr(), nb) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if is_aarch64_feature_detected!("neon") {
            let (w, a) = (w.as_ptr(), act.as_ptr());
            // SAFETY: features checked here; bounds asserted above.
            return unsafe {
                if neon::has_dotprod() {
                    neon::dotprod::dot_q8_0(w, a, nb)
                } else {
                    neon::base::dot_q8_0(w, a, nb)
                }
            };
        }
    }
    plain_q8_0(w, act, nb)
}

pub(crate) fn plain_q8_0(w: &[u8], act: &[u8], nb: usize) -> f32 {
    let mut s = 0f32;
    for b in 0..nb {
        let (wb, ab) = (&w[b * 34..], &act[b * 34..]);
        let mut sumi = 0i32;
        for j in 0..32 {
            sumi += (wb[2 + j] as i8 as i32) * (ab[2 + j] as i8 as i32);
        }
        s += sumi as f32 * f16_at(wb, 0) * f16_at(ab, 0);
    }
    s
}

macro_rules! dispatch_q80_extra {
    ($fn_name:ident, $neon_fn:ident, $stride:expr, $ty:expr) => {
        pub fn $fn_name(w: &[u8], act: &[u8], n: usize) -> f32 {
            let nb = (n / 32).min(w.len() / $stride).min(act.len() / 34);
            #[cfg(target_arch = "aarch64")]
            {
                if is_aarch64_feature_detected!("neon") {
                    let (w, a) = (w.as_ptr(), act.as_ptr());
                    // SAFETY: features checked here; both slices hold `nb` blocks.
                    return unsafe {
                        if neon::has_dotprod() {
                            neon::q80_extra::dotprod::$neon_fn(w, a, nb)
                        } else {
                            neon::q80_extra::base::$neon_fn(w, a, nb)
                        }
                    };
                }
            }
            crate::quant::vec_dot($ty, w, act, nb * 32)
        }
    };
}
dispatch_q80_extra!(dot_iq4nl_q8_0, dot_iq4nl, 18, crate::quant::GgmlType::Iq4Nl);
dispatch_q80_extra!(dot_mxfp4_q8_0, dot_mxfp4, 17, crate::quant::GgmlType::Mxfp4);
dispatch_q80_extra!(dot_q4_1_q8_0, dot_q4_1, 20, crate::quant::GgmlType::Q4_1);
dispatch_q80_extra!(dot_q5_0_q8_0, dot_q5_0, 22, crate::quant::GgmlType::Q5_0);
dispatch_q80_extra!(dot_q5_1_q8_0, dot_q5_1, 24, crate::quant::GgmlType::Q5_1);

#[cfg(target_arch = "x86_64")]
mod x86 {
    use half::f16;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f16_f32(w: *const u8, a: *const u8, n: usize) -> f32 {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= n {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(i * 2) as *const __m128i));
            let w1 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(i * 2 + 16) as *const __m128i));
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(a.add(i * 4) as *const f32), acc0);
            acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(a.add(i * 4 + 32) as *const f32), acc1);
            i += 16;
        }
        let mut acc = _mm256_add_ps(acc0, acc1);
        while i + 8 <= n {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(i * 2) as *const __m128i));
            acc = _mm256_fmadd_ps(w0, _mm256_loadu_ps(a.add(i * 4) as *const f32), acc);
            i += 8;
        }
        let mut s = hsum(acc);
        while i < n {
            let wv = f16::from_bits((w.add(i * 2) as *const u16).read_unaligned()).to_f32();
            s += wv * (a.add(i * 4) as *const f32).read_unaligned();
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_f32(w: *const u8, a: *const u8, n: usize) -> f32 {
        let (w, a) = (w as *const f32, a as *const f32);
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i + 32 <= n {
            for (k, acc) in acc.iter_mut().enumerate() {
                let at = i + k * 8;
                *acc = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(at)), _mm256_loadu_ps(a.add(at)), *acc);
            }
            i += 32;
        }
        while i + 8 <= n {
            acc[0] = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(i)), _mm256_loadu_ps(a.add(i)), acc[0]);
            i += 8;
        }
        let mut s = hsum(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])));
        while i < n {
            s += w.add(i).read_unaligned() * a.add(i).read_unaligned();
            i += 1;
        }
        s
    }

    /// A BF16 value is the upper half of an f32.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_bf16_f32(w: *const u8, a: *const u8, n: usize) -> f32 {
        let (w, a) = (w as *const u16, a as *const f32);
        let load = |at: usize| {
            let halves = _mm_loadu_si128(w.add(at) as *const __m128i);
            _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(halves)))
        };
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i + 32 <= n {
            for (k, acc) in acc.iter_mut().enumerate() {
                let at = i + k * 8;
                *acc = _mm256_fmadd_ps(load(at), _mm256_loadu_ps(a.add(at)), *acc);
            }
            i += 32;
        }
        while i + 8 <= n {
            acc[0] = _mm256_fmadd_ps(load(i), _mm256_loadu_ps(a.add(i)), acc[0]);
            i += 8;
        }
        let mut s = hsum(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])));
        while i < n {
            s += super::bf16::from_bits(w.add(i).read_unaligned()).to_f32() * a.add(i).read_unaligned();
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx2")]
    unsafe fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q8_0(w: *const u8, a: *const u8, nb: usize) -> f32 {
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        for b in 0..nb {
            let (wb, ab) = (w.add(b * 34), a.add(b * 34));
            let dw = f16::from_bits((wb as *const u16).read_unaligned()).to_f32();
            let da = f16::from_bits((ab as *const u16).read_unaligned()).to_f32();
            let x = _mm256_loadu_si256(wb.add(2) as *const __m256i);
            let y = _mm256_loadu_si256(ab.add(2) as *const __m256i);
            let ax = _mm256_sign_epi8(x, x);
            let sy = _mm256_sign_epi8(y, x);
            let p16 = _mm256_maddubs_epi16(ax, sy);
            let p32 = _mm256_madd_epi16(p16, ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(dw * da), acc);
        }
        hsum(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_simd_matches_scalar() {
        let nb = 7;
        let mut w = vec![0u8; nb * 34];
        let mut a = vec![0u8; nb * 34];
        let mut s = 7u32;
        for b in 0..nb {
            for buf in [&mut w, &mut a] {
                buf[b * 34..b * 34 + 2].copy_from_slice(&f16::from_f32(0.02).to_bits().to_le_bytes());
                for j in 0..32 {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    buf[b * 34 + 2 + j] = ((s >> 24) as i8).clamp(-127, 127) as u8;
                }
            }
        }
        let got = dot_q8_0_q8_0(&w, &a, nb * 32);
        let mut want = 0f32;
        for b in 0..nb {
            let mut si = 0i32;
            for j in 0..32 {
                si += (w[b * 34 + 2 + j] as i8 as i32) * (a[b * 34 + 2 + j] as i8 as i32);
            }
            want += si as f32 * f16_at(&w, b * 34) * f16_at(&a, b * 34);
        }
        assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "{got} {want}");
    }

    /// Every value and every partial sum is a small multiple of 1/4, so any order of adding gives the same bits.
    #[test]
    fn float_dots_match_plain_bit_for_bit() {
        for n in (0..100).chain([255, 256, 4096]) {
            let w: Vec<f32> = (0..n).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.5).collect();
            let a: Vec<u8> = (0..n).flat_map(|i| (((i * 5 % 11) as f32 - 5.0) * 0.5).to_le_bytes()).collect();
            let full: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            let half: Vec<u8> = w.iter().flat_map(|v| bf16::from_f32(*v).to_le_bytes()).collect();
            assert_eq!(dot_f32_f32(&full, &a, n).to_bits(), plain_f32(&full, &a, n).to_bits(), "F32 {n}");
            assert_eq!(dot_bf16_f32(&half, &a, n).to_bits(), plain_bf16(&half, &a, n).to_bits(), "BF16 {n}");
        }
    }

    #[test]
    fn f16_simd_matches_scalar() {
        let n = 83;
        let w: Vec<u8> = (0..n).flat_map(|i| f16::from_f32((i as f32 - 40.0) * 0.05).to_bits().to_le_bytes()).collect();
        let a: Vec<u8> = (0..n).flat_map(|i| ((i % 7) as f32 * 0.3 - 1.0).to_le_bytes()).collect();
        let got = dot_f16_f32(&w, &a, n);
        let want: f32 = (0..n).map(|i| (i as f32 - 40.0) * 0.05 * ((i % 7) as f32 * 0.3 - 1.0)).sum();
        assert!((got - want).abs() < 1e-2, "{got} {want}");
    }
}
