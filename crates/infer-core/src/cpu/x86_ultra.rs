//! AVX2 dot and 4-row cache-reusing kernels for 256-weight ultra-low-bit formats (`IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`)
//! paired with `Q8_K` activations (292 bytes per block).

use crate::iq_tables::IQ1S_GRID;
use std::arch::x86_64::*;

/// Adds up a 256-bit register of floats.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sum_ps(v: __m256) -> f32 {
    let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    _mm_cvtss_f32(_mm_add_ss(v, _mm_movehdup_ps(v)))
}

#[inline]
#[target_feature(enable = "f16c")]
unsafe fn half_at(p: *const u8) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(p.cast::<u16>().read_unaligned()))))
}

/// Sums the 16 `i16` activation block sums at `a + 260`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sum_bsums(a: *const u8) -> i32 {
    let b = _mm256_loadu_si256(a.add(260).cast());
    let pairs = _mm256_madd_epi16(b, _mm256_set1_epi16(1));
    let lo = _mm256_castsi256_si128(pairs);
    let hi = _mm256_extracti128_si256::<1>(pairs);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_srli_si128::<8>(s));
    let s = _mm_add_epi32(s, _mm_srli_si128::<4>(s));
    _mm_cvtsi128_si32(s)
}

/// Decodes `q` bytes as unsigned base-3 digits `{0, 1, 2}`: `((q as u16 * 3) >> 8)`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn tern_256(q: __m256i) -> __m256i {
    let s = _mm256_xor_si256(q, _mm256_set1_epi8(-128));
    let gt85 = _mm256_cmpgt_epi8(s, _mm256_set1_epi8(85i8.wrapping_sub(-128)));
    let gt170 = _mm256_cmpgt_epi8(s, _mm256_set1_epi8(170u8.wrapping_sub(128) as i8));
    _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_add_epi8(gt85, gt170))
}

/// 128-bit version of `tern_256` for the 16-byte tail in `TQ1_0`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn tern_128(q: __m128i) -> __m128i {
    let s = _mm_xor_si128(q, _mm_set1_epi8(-128));
    let gt85 = _mm_cmpgt_epi8(s, _mm_set1_epi8(85i8.wrapping_sub(-128)));
    let gt170 = _mm_cmpgt_epi8(s, _mm_set1_epi8(170u8.wrapping_sub(128) as i8));
    _mm_sub_epi8(_mm_setzero_si128(), _mm_add_epi8(gt85, gt170))
}

/// Unpacks 32 `IQ1_S` subblock weights scaled by 8: `8 * grid + delta_sign` in `[-9, 9]`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn iq1s_subblock(wb: *const u8, ib: usize) -> (__m256i, i16) {
    let qhv = (wb.add(34 + ib * 2).cast::<u16>()).read_unaligned();
    let qs = wb.add(2 + ib * 4);
    let idx = |l: usize| (*qs.add(l) as usize) | ((((qhv as u32) >> (3 * l)) & 7) as usize) << 8;
    let g = _mm256_setr_epi64x(IQ1S_GRID[idx(0)] as i64, IQ1S_GRID[idx(1)] as i64, IQ1S_GRID[idx(2)] as i64, IQ1S_GRID[idx(3)] as i64);
    let sign = if qhv & 0x8000 != 0 { -1i8 } else { 1i8 };
    // Mask low 3 bits after 16-bit shift so bytes don't leak into their upper neighbor.
    let g8 = _mm256_and_si256(_mm256_slli_epi16::<3>(g), _mm256_set1_epi8(0xf8u8 as i8));
    let w8 = _mm256_add_epi8(g8, _mm256_set1_epi8(sign));
    let scale = (2 * ((qhv >> 12) & 7) + 1) as i16;
    (w8, scale)
}

/// Dot product of an `IQ1_S` row with a `Q8_K` activation row.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` holds `nb` blocks of 50 bytes and `a` holds `nb` of 292.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq1s(w: *const u8, a: *const u8, nb: usize) -> f32 {
    let mut total = _mm256_setzero_ps();
    for b in 0..nb {
        let (wb, ab) = (w.add(b * 50), a.add(b * 292));
        let mut acc = _mm256_setzero_si256();
        for ib in 0..8 {
            let (w8, scale) = iq1s_subblock(wb, ib);
            let y = _mm256_loadu_si256(ab.add(4 + ib * 32).cast());
            let pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(w8, w8), _mm256_sign_epi8(y, w8));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(scale)));
        }
        let d = half_at(wb) * 0.125 * ab.cast::<f32>().read_unaligned();
        total = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc), total);
    }
    sum_ps(total)
}

/// `IQ1_S` weight row times 4 `Q8_K` activation rows. Bit-exact with `dot_iq1s`.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` holds `nb` blocks of 50 bytes and each of `a` holds `nb` of 292.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq1s_4(w: *const u8, a: [*const u8; 4], nb: usize) -> [f32; 4] {
    let mut total = [_mm256_setzero_ps(); 4];
    for b in 0..nb {
        let wb = w.add(b * 50);
        let mut acc = [_mm256_setzero_si256(); 4];
        for ib in 0..8 {
            let (w8, scale) = iq1s_subblock(wb, ib);
            let aw = _mm256_sign_epi8(w8, w8);
            let sv = _mm256_set1_epi16(scale);
            for (acc, a) in acc.iter_mut().zip(a) {
                let y = _mm256_loadu_si256(a.add(b * 292 + 4 + ib * 32).cast());
                let pairs = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(y, w8));
                *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(pairs, sv));
            }
        }
        let dw = half_at(wb) * 0.125;
        for ((t, acc), a) in total.iter_mut().zip(acc).zip(a) {
            let d = dw * a.add(b * 292).cast::<f32>().read_unaligned();
            *t = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc), *t);
        }
    }
    total.map(|t| sum_ps(t))
}

/// Unpacks 32 `IQ1_M` subblock weights scaled by 8 and the paired 16-weight scale register.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn iq1m_subblock(wb: *const u8, ib: usize, sc: &[u16; 4]) -> (__m256i, __m256i) {
    let qs = wb.add(ib * 4);
    let h0 = *wb.add(32 + ib * 2) as u32;
    let h1 = *wb.add(32 + ib * 2 + 1) as u32;
    let i0 = *qs as usize | ((h0 << 8) & 0x700) as usize;
    let i1 = *qs.add(1) as usize | ((h0 << 4) & 0x700) as usize;
    let i2 = *qs.add(2) as usize | ((h1 << 8) & 0x700) as usize;
    let i3 = *qs.add(3) as usize | ((h1 << 4) & 0x700) as usize;
    let g = _mm256_setr_epi64x(IQ1S_GRID[i0] as i64, IQ1S_GRID[i1] as i64, IQ1S_GRID[i2] as i64, IQ1S_GRID[i3] as i64);
    let dm = |bit: u32| if bit != 0 { -1i64 } else { 1i64 };
    let sign_byte = |bit: u32| (dm(bit) as u8 as u64) * 0x0101_0101_0101_0101;
    let signs = _mm256_setr_epi64x(
        sign_byte(h0 & 0x08) as i64,
        sign_byte(h0 & 0x80) as i64,
        sign_byte(h1 & 0x08) as i64,
        sign_byte(h1 & 0x80) as i64,
    );
    // Mask low 3 bits after 16-bit shift so bytes don't leak into their upper neighbor.
    let g8 = _mm256_and_si256(_mm256_slli_epi16::<3>(g), _mm256_set1_epi8(0xf8u8 as i8));
    let w8 = _mm256_add_epi8(g8, signs);
    let s = sc[ib / 2] >> (6 * (ib % 2));
    let s0 = (2 * (s & 7) + 1) as i16;
    let s1 = (2 * ((s >> 3) & 7) + 1) as i16;
    let sv = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_set1_epi16(s0)), _mm_set1_epi16(s1));
    (w8, sv)
}

#[inline]
#[target_feature(enable = "f16c")]
unsafe fn iq1m_scale(sc: &[u16; 4]) -> f32 {
    let bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits)))) * 0.125
}

/// Dot product of an `IQ1_M` row with a `Q8_K` activation row.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` holds `nb` blocks of 56 bytes and `a` holds `nb` of 292.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq1m(w: *const u8, a: *const u8, nb: usize) -> f32 {
    let mut total = _mm256_setzero_ps();
    for b in 0..nb {
        let (wb, ab) = (w.add(b * 56), a.add(b * 292));
        let sc: [u16; 4] = wb.add(48).cast::<[u16; 4]>().read_unaligned();
        let mut acc = _mm256_setzero_si256();
        for ib in 0..8 {
            let (w8, sv) = iq1m_subblock(wb, ib, &sc);
            let y = _mm256_loadu_si256(ab.add(4 + ib * 32).cast());
            let pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(w8, w8), _mm256_sign_epi8(y, w8));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, sv));
        }
        let d = iq1m_scale(&sc) * ab.cast::<f32>().read_unaligned();
        total = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc), total);
    }
    sum_ps(total)
}

/// `IQ1_M` weight row times 4 `Q8_K` activation rows. Bit-exact with `dot_iq1m`.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` holds `nb` blocks of 56 bytes and each of `a` holds `nb` of 292.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq1m_4(w: *const u8, a: [*const u8; 4], nb: usize) -> [f32; 4] {
    let mut total = [_mm256_setzero_ps(); 4];
    for b in 0..nb {
        let wb = w.add(b * 56);
        let sc: [u16; 4] = wb.add(48).cast::<[u16; 4]>().read_unaligned();
        let mut acc = [_mm256_setzero_si256(); 4];
        for ib in 0..8 {
            let (w8, sv) = iq1m_subblock(wb, ib, &sc);
            let aw = _mm256_sign_epi8(w8, w8);
            for (acc, a) in acc.iter_mut().zip(a) {
                let y = _mm256_loadu_si256(a.add(b * 292 + 4 + ib * 32).cast());
                let pairs = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(y, w8));
                *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(pairs, sv));
            }
        }
        let dw = iq1m_scale(&sc);
        for ((t, acc), a) in total.iter_mut().zip(acc).zip(a) {
            let d = dw * a.add(b * 292).cast::<f32>().read_unaligned();
            *t = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc), *t);
        }
    }
    total.map(|t| sum_ps(t))
}

/// Dot product of a `TQ2_0` row with a `Q8_K` activation row.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` holds `nb` blocks of 66 bytes and `a` holds `nb` of 292.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_tq2_0(w: *const u8, a: *const u8, nb: usize) -> f32 {
    let (three, ones) = (_mm256_set1_epi8(3), _mm256_set1_epi16(1));
    let mut total = _mm256_setzero_ps();
    for b in 0..nb {
        let (wb, ab) = (w.add(b * 66), a.add(b * 292));
        // Codes are in 0..=3, so 8 sums of 2 products fit i16 (max 8 * 2 * 3 * 127 = 6096).
        let mut acc16 = _mm256_setzero_si256();
        for j in 0..2 {
            let v = _mm256_loadu_si256(wb.add(j * 32).cast());
            let mut sh = v;
            for l in 0..4 {
                let q = _mm256_and_si256(sh, three);
                let y = _mm256_loadu_si256(ab.add(4 + (j * 4 + l) * 32).cast());
                acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(q, y));
                sh = _mm256_srli_epi16::<2>(sh);
            }
        }
        let acc = _mm256_madd_epi16(acc16, ones);
        let d = half_at(wb.add(64)) * ab.cast::<f32>().read_unaligned();
        let sumi = _mm256_sub_epi32(acc, _mm256_setr_epi32(sum_bsums(ab), 0, 0, 0, 0, 0, 0, 0));
        total = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), total);
    }
    sum_ps(total)
}

/// `TQ2_0` weight row times 4 `Q8_K` activation rows. Bit-exact with `dot_tq2_0`.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` holds `nb` blocks of 66 bytes and each of `a` holds `nb` of 292.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_tq2_0_4(w: *const u8, a: [*const u8; 4], nb: usize) -> [f32; 4] {
    let (three, ones) = (_mm256_set1_epi8(3), _mm256_set1_epi16(1));
    let mut total = [_mm256_setzero_ps(); 4];
    for b in 0..nb {
        let wb = w.add(b * 66);
        let mut acc16 = [_mm256_setzero_si256(); 4];
        for j in 0..2 {
            let mut sh = _mm256_loadu_si256(wb.add(j * 32).cast());
            for l in 0..4 {
                let q = _mm256_and_si256(sh, three);
                let off = b * 292 + 4 + (j * 4 + l) * 32;
                for (acc16, a) in acc16.iter_mut().zip(a) {
                    let y = _mm256_loadu_si256(a.add(off).cast());
                    *acc16 = _mm256_add_epi16(*acc16, _mm256_maddubs_epi16(q, y));
                }
                sh = _mm256_srli_epi16::<2>(sh);
            }
        }
        let dw = half_at(wb.add(64));
        for ((t, acc16), a) in total.iter_mut().zip(acc16).zip(a) {
            let ab = a.add(b * 292);
            let acc = _mm256_madd_epi16(acc16, ones);
            let sumi = _mm256_sub_epi32(acc, _mm256_setr_epi32(sum_bsums(ab), 0, 0, 0, 0, 0, 0, 0));
            let d = dw * ab.cast::<f32>().read_unaligned();
            *t = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), *t);
        }
    }
    total.map(|t| sum_ps(t))
}

/// Computes the 16-element `qh` tail of a `TQ1_0` block (weights 240..256).
#[inline]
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

/// Dot product of a `TQ1_0` row with a `Q8_K` activation row.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` holds `nb` blocks of 54 bytes and `a` holds `nb` of 292.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_tq1_0(w: *const u8, a: *const u8, nb: usize) -> f32 {
    let ones = _mm256_set1_epi16(1);
    let mut total = _mm256_setzero_ps();
    for b in 0..nb {
        let (wb, ab) = (w.add(b * 54), a.add(b * 292));
        // Codes are in 0..=2, so 5 sums of 2 products fit i16 (max 5 * 2 * 2 * 127 = 2540).
        let mut q = _mm256_loadu_si256(wb.cast());
        let mut acc16 = _mm256_setzero_si256();
        for n in 0..5 {
            let t = tern_256(q);
            let y = _mm256_loadu_si256(ab.add(4 + n * 32).cast());
            acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(t, y));
            if n < 4 {
                q = _mm256_add_epi8(q, _mm256_add_epi8(q, q));
            }
        }
        let mut q16 = _mm_loadu_si128(wb.add(32).cast());
        let mut tail16 = _mm_setzero_si128();
        for n in 0..5 {
            let t = tern_128(q16);
            let y = _mm_loadu_si128(ab.add(4 + 160 + n * 16).cast());
            tail16 = _mm_add_epi16(tail16, _mm_maddubs_epi16(t, y));
            if n < 4 {
                q16 = _mm_add_epi8(q16, _mm_add_epi8(q16, q16));
            }
        }
        acc16 = _mm256_add_epi16(acc16, _mm256_zextsi128_si256(tail16));
        let acc = _mm256_madd_epi16(acc16, ones);
        let extra = tq1_tail(wb.add(48), ab.add(4 + 240)) - sum_bsums(ab);
        let sumi = _mm256_add_epi32(acc, _mm256_setr_epi32(extra, 0, 0, 0, 0, 0, 0, 0));
        let d = half_at(wb.add(52)) * ab.cast::<f32>().read_unaligned();
        total = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), total);
    }
    sum_ps(total)
}

/// `TQ1_0` weight row times 4 `Q8_K` activation rows. Bit-exact with `dot_tq1_0`.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` holds `nb` blocks of 54 bytes and each of `a` holds `nb` of 292.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_tq1_0_4(w: *const u8, a: [*const u8; 4], nb: usize) -> [f32; 4] {
    let ones = _mm256_set1_epi16(1);
    let mut total = [_mm256_setzero_ps(); 4];
    for b in 0..nb {
        let wb = w.add(b * 54);
        let mut q = _mm256_loadu_si256(wb.cast());
        let mut acc16 = [_mm256_setzero_si256(); 4];
        for n in 0..5 {
            let t = tern_256(q);
            let off = b * 292 + 4 + n * 32;
            for (acc16, a) in acc16.iter_mut().zip(a) {
                let y = _mm256_loadu_si256(a.add(off).cast());
                *acc16 = _mm256_add_epi16(*acc16, _mm256_maddubs_epi16(t, y));
            }
            if n < 4 {
                q = _mm256_add_epi8(q, _mm256_add_epi8(q, q));
            }
        }
        let mut q16 = _mm_loadu_si128(wb.add(32).cast());
        let mut tail16 = [_mm_setzero_si128(); 4];
        for n in 0..5 {
            let t = tern_128(q16);
            let off = b * 292 + 4 + 160 + n * 16;
            for (tail16, a) in tail16.iter_mut().zip(a) {
                let y = _mm_loadu_si128(a.add(off).cast());
                *tail16 = _mm_add_epi16(*tail16, _mm_maddubs_epi16(t, y));
            }
            if n < 4 {
                q16 = _mm_add_epi8(q16, _mm_add_epi8(q16, q16));
            }
        }
        let dw = half_at(wb.add(52));
        for (((t, acc16), tail16), a) in total.iter_mut().zip(acc16).zip(tail16).zip(a) {
            let ab = a.add(b * 292);
            let acc = _mm256_madd_epi16(_mm256_add_epi16(acc16, _mm256_zextsi128_si256(tail16)), ones);
            let extra = tq1_tail(wb.add(48), ab.add(4 + 240)) - sum_bsums(ab);
            let sumi = _mm256_add_epi32(acc, _mm256_setr_epi32(extra, 0, 0, 0, 0, 0, 0, 0));
            let d = dw * ab.cast::<f32>().read_unaligned();
            *t = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), *t);
        }
    }
    total.map(|t| sum_ps(t))
}
