//! Integer kernels for K-quants and IQ4_XS on x86-64. A weight row is unpacked block by block into one form,
//! bytes with a scale and an offset per 16 weights, so each type needs only its unpacking here.
//! The 256-bit kernels exist twice because AVX-VNNI adds an instruction and changes nothing else.

// The loops count registers and places in several arrays at once.
#![allow(clippy::needless_range_loop)]

use super::kquant::{Block, Panel, PANEL};
use crate::iq_tables::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_FP4, KVALUES_IQ4NL};
use std::arch::x86_64::*;

/// A row of Q8_0 weights, or of four bits that stand for the values in `table` when `FOUR_BIT`, times four Q8_0
/// activation rows. Each result is added up as for one row.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` holds `nb` weight blocks and each of `a` as many Q8_0 blocks.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_rows<const FOUR_BIT: bool>(table: &[i8; 16], w: *const u8, a: [*const u8; 4], nb: usize) -> [f32; 4] {
    let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr().cast()));
    let (low, ones) = (_mm_set1_epi8(15), _mm256_set1_epi16(1));
    let scale = |p: *const u8| _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(p.cast::<u16>().read_unaligned())));
    let mut acc = [_mm256_setzero_ps(); 4];
    for b in 0..nb {
        let wb = w.add(b * if FOUR_BIT { 18 } else { 34 });
        let x = if FOUR_BIT {
            // The low halves of 16 bytes are the first 16 weights, the high halves the rest.
            let packed = _mm_loadu_si128(wb.add(2).cast());
            let places = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(packed), low), _mm_and_si128(packed, low));
            _mm256_shuffle_epi8(table, places)
        } else {
            _mm256_loadu_si256(wb.add(2).cast())
        };
        let (ax, dw) = (_mm256_sign_epi8(x, x), scale(wb));
        for (acc, a) in acc.iter_mut().zip(a) {
            let ab = a.add(b * 34);
            let y = _mm256_loadu_si256(ab.add(2).cast());
            // The activations don't reach -128, so the sums of two products fit 16 bits.
            let pairs = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(y, x));
            let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
            let d = _mm_cvtss_f32(_mm_mul_ss(dw, scale(ab)));
            *acc = _mm256_fmadd_ps(sums, _mm256_set1_ps(d), *acc);
        }
    }
    acc.map(|acc| {
        let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
    })
}

/// Dot product of a Q4_0 or IQ4_NL row with a Q8_0 row. A weight is four bits that pick one of the 16 values in `table`,
/// and 32 weights share a scale.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` holds `nb` blocks of 18 bytes and `a` holds `nb` of 34.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_4bit(table: &[i8; 16], w: *const u8, a: *const u8, nb: usize) -> f32 {
    let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr().cast()));
    let (low, ones) = (_mm_set1_epi8(15), _mm256_set1_epi16(1));
    let scale = |p: *const u8| _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(p.cast::<u16>().read_unaligned())));
    let mut acc = _mm256_setzero_ps();
    for b in 0..nb {
        let (wb, ab) = (w.add(b * 18), a.add(b * 34));
        // The low halves of 16 bytes are the first 16 weights, the high halves the rest.
        let packed = _mm_loadu_si128(wb.add(2).cast());
        let places = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(packed), low), _mm_and_si128(packed, low));
        let x = _mm256_shuffle_epi8(table, places);
        let y = _mm256_loadu_si256(ab.add(2).cast());
        // Neither side reaches -128, so the sums of two products fit 16 bits.
        let pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(x, x), _mm256_sign_epi8(y, x));
        let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
        let d = _mm_cvtss_f32(_mm_mul_ss(scale(wb), scale(ab)));
        acc = _mm256_fmadd_ps(sums, _mm256_set1_ps(d), acc);
    }
    let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
}

/// 2^(e-128) as an f32, the E8M0 scale halved (matches `quant::e8m0_half`).
#[inline(always)]
pub fn e8m0_half(e: u8) -> f32 {
    let bits: u32 = if e < 2 { 0x0020_0000u32 << e } else { ((e as u32) - 1) << 23 };
    f32::from_bits(bits)
}

/// Dot product of an MXFP4 row with a Q8_0 row. Each 17-byte block holds an E8M0 scale byte followed by 16 bytes of
/// packed E2M1 nibbles picking from `KVALUES_FP4`.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` holds `nb` blocks of 17 bytes and `a` holds `nb` of 34.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_mxfp4(w: *const u8, a: *const u8, nb: usize) -> f32 {
    let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_FP4.as_ptr().cast()));
    let (low, ones) = (_mm_set1_epi8(15), _mm256_set1_epi16(1));
    let scale = |p: *const u8| _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(p.cast::<u16>().read_unaligned())));
    let mut acc = _mm256_setzero_ps();
    for b in 0..nb {
        let (wb, ab) = (w.add(b * 17), a.add(b * 34));
        // The low halves of 16 bytes are the first 16 weights, the high halves the rest.
        let packed = _mm_loadu_si128(wb.add(1).cast());
        let places = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(packed), low), _mm_and_si128(packed, low));
        let x = _mm256_shuffle_epi8(table, places);
        let y = _mm256_loadu_si256(ab.add(2).cast());
        // Weights are in [-12, 12], so two products fit 16 bits with room to spare.
        let pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(x, x), _mm256_sign_epi8(y, x));
        let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
        let d = _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(e8m0_half(*wb)), scale(ab)));
        acc = _mm256_fmadd_ps(sums, _mm256_set1_ps(d), acc);
    }
    sum(acc)
}

/// A row of MXFP4 weights times four Q8_0 activation rows. Each result is added up as in `dot_mxfp4`.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` holds `nb` blocks of 17 bytes and each of `a` holds `nb` of 34.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_mxfp4_rows(w: *const u8, a: [*const u8; 4], nb: usize) -> [f32; 4] {
    let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_FP4.as_ptr().cast()));
    let (low, ones) = (_mm_set1_epi8(15), _mm256_set1_epi16(1));
    let scale = |p: *const u8| _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(p.cast::<u16>().read_unaligned())));
    let mut acc = [_mm256_setzero_ps(); 4];
    for b in 0..nb {
        let wb = w.add(b * 17);
        let packed = _mm_loadu_si128(wb.add(1).cast());
        let places = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(packed), low), _mm_and_si128(packed, low));
        let x = _mm256_shuffle_epi8(table, places);
        let (ax, dw) = (_mm256_sign_epi8(x, x), _mm_set_ss(e8m0_half(*wb)));
        for (acc, a) in acc.iter_mut().zip(a) {
            let ab = a.add(b * 34);
            let y = _mm256_loadu_si256(ab.add(2).cast());
            let pairs = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(y, x));
            let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
            let d = _mm_cvtss_f32(_mm_mul_ss(dw, scale(ab)));
            *acc = _mm256_fmadd_ps(sums, _mm256_set1_ps(d), *acc);
        }
    }
    acc.map(|acc| sum(acc))
}

/// Encodes 32 activations as `quantize_act` does in Q8_0.
///
/// # Safety
/// Needs AVX2 and F16C. `x` holds 32 floats and `out` has room for a Q8_0 block of 34 bytes.
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn quantize_q8_0(x: *const f32, out: *mut u8) {
    let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let v = [0, 8, 16, 24].map(|i| _mm256_loadu_ps(x.add(i)));
    let mut top = _mm256_setzero_ps();
    for v in v {
        // With NaN in the first operand the second is the result, so the largest value so far stays.
        top = _mm256_max_ps(_mm256_and_ps(abs, v), top);
    }
    let mut lanes = [0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), top);
    let amax = lanes.iter().fold(0f32, |a, b| a.max(*b));
    let d = _mm_cvtsi128_si32(_mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm_set_ss(amax / 127.0)));
    (out as *mut u16).write_unaligned(d as u16);
    let id = _mm256_set1_ps(if amax != 0.0 { 127.0 / amax } else { 0.0 });
    // As in a cast: NaN becomes 0 and values out of range stop at the ends.
    let q = v.map(|v| {
        let v = _mm256_mul_ps(v, id);
        let v = _mm256_and_ps(v, _mm256_cmp_ps::<_CMP_ORD_Q>(v, v));
        let v = _mm256_max_ps(_mm256_min_ps(v, _mm256_set1_ps(127.0)), _mm256_set1_ps(-128.0));
        _mm256_cvtps_epi32(v)
    });
    let bytes = _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3]));
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    _mm256_storeu_si256(out.add(2) as *mut __m256i, _mm256_permutevar8x32_epi32(bytes, order));
}

/// Encodes 256 activations as `quantize_act` does. False when the block is all zeros.
///
/// # Safety
/// Needs AVX2. `x` holds 256 floats and `out` has room for a Q8_K block of 292 bytes.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn quantize_q8k(x: *const f32, out: *mut u8) -> bool {
    let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let mut top = _mm256_setzero_ps();
    for i in 0..32 {
        // With NaN in the first operand the second is the result, so the largest value so far stays.
        top = _mm256_max_ps(_mm256_and_ps(abs, _mm256_loadu_ps(x.add(i * 8))), top);
    }
    let mut lanes = [0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), top);
    let amax = lanes.iter().fold(0f32, |a, b| a.max(*b));
    if amax == 0.0 {
        return false;
    }
    let mut max = amax;
    for i in 0..32 {
        let v = _mm256_loadu_ps(x.add(i * 8));
        let hit = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_and_ps(abs, v), _mm256_set1_ps(amax)));
        if hit != 0 {
            max = *x.add(i * 8 + hit.trailing_zeros() as usize);
            break;
        }
    }
    let iscale = -127.0 / max;
    (out as *mut f32).write_unaligned(1.0 / iscale);
    let s = _mm256_set1_ps(iscale);
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    // NaN becomes 0, as in a cast. The conversion alone would make it the smallest number.
    let at = |i: usize| {
        let v = _mm256_mul_ps(s, _mm256_loadu_ps(x.add(i)));
        _mm256_cvtps_epi32(_mm256_and_ps(v, _mm256_cmp_ps::<_CMP_ORD_Q>(v, v)))
    };
    for i in 0..8 {
        let ab = _mm256_packs_epi32(at(i * 32), at(i * 32 + 8));
        let cd = _mm256_packs_epi32(at(i * 32 + 16), at(i * 32 + 24));
        let q = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(ab, cd), order);
        _mm256_storeu_si256(out.add(4 + i * 32) as *mut __m256i, q);
        let pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), q);
        let fours = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
        let halves = _mm256_hadd_epi32(fours, fours);
        let halves = _mm256_hadd_epi32(halves, halves);
        (out.add(260 + i * 4) as *mut i16).write_unaligned(_mm256_extract_epi32::<0>(halves) as i16);
        (out.add(262 + i * 4) as *mut i16).write_unaligned(_mm256_extract_epi32::<4>(halves) as i16);
    }
    true
}

/// Turns the 12 packed bytes of Q4_K and Q5_K into 8 scales and 8 offsets, each twice.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn scales_k4(w: *const u8, b: &mut Block) {
    const M1: u32 = 0x3f3f_3f3f;
    const M2: u32 = 0x0f0f_0f0f;
    const M3: u32 = 0x0303_0303;
    let at = |i: usize| (w.add(4 + i * 4) as *const u32).read_unaligned();
    let (a, m, h) = (at(0), at(1), at(2));
    let scales = (a & M1) as u64 | (((h & M2) | ((a >> 6 & M3) << 4)) as u64) << 32;
    let mins = (m & M1) as u64 | (((h >> 4 & M2) | ((m >> 6 & M3) << 4)) as u64) << 32;
    let twice = |v: u64| {
        let v = _mm_cvtsi64_si128(v as i64);
        _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(v, v))
    };
    _mm256_store_si256(b.scales.0.as_mut_ptr() as *mut __m256i, twice(scales));
    _mm256_store_si256(b.offsets.0.as_mut_ptr() as *mut __m256i, twice(mins));
    let d = _mm_cvtph_ps(_mm_cvtsi32_si128((w as *const i32).read_unaligned()));
    b.d = _mm_cvtss_f32(d);
    b.d_offset = _mm_cvtss_f32(_mm_movehdup_ps(d));
}

/// # Safety
/// Needs AVX2 and F16C. `w` holds a Q4_K block of 144 bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn unpack_q4k(w: *const u8, b: &mut Block) {
    scales_k4(w, b);
    let low = _mm256_set1_epi8(15);
    let q = b.q.0.as_mut_ptr() as *mut __m256i;
    for i in 0..4 {
        let v = _mm256_loadu_si256(w.add(16 + i * 32) as *const __m256i);
        _mm256_store_si256(q.add(i * 2), _mm256_and_si256(v, low));
        _mm256_store_si256(q.add(i * 2 + 1), _mm256_and_si256(_mm256_srli_epi16::<4>(v), low));
    }
}

/// # Safety
/// Needs AVX2 and F16C. `w` holds a Q5_K block of 176 bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn unpack_q5k(w: *const u8, b: &mut Block) {
    scales_k4(w, b);
    let low = _mm256_set1_epi8(15);
    let bit = _mm256_set1_epi8(16);
    let q = b.q.0.as_mut_ptr() as *mut __m256i;
    let mut high = _mm256_loadu_si256(w.add(16) as *const __m256i);
    for i in 0..4 {
        let v = _mm256_loadu_si256(w.add(48 + i * 32) as *const __m256i);
        let a = _mm256_and_si256(_mm256_slli_epi16::<4>(high), bit);
        let c = _mm256_and_si256(_mm256_slli_epi16::<3>(high), bit);
        _mm256_store_si256(q.add(i * 2), _mm256_or_si256(_mm256_and_si256(v, low), a));
        _mm256_store_si256(q.add(i * 2 + 1), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(v), low), c));
        high = _mm256_srli_epi16::<2>(high);
    }
}

/// # Safety
/// Needs AVX2 and F16C. `w` holds a Q3_K block of 110 bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn unpack_q3k(w: *const u8, b: &mut Block) {
    // A weight is its two bits, plus 4 where its bit in the first 32 bytes is set, less 4.
    let low = _mm256_set1_epi8(3);
    let four = _mm256_set1_epi8(4);
    let q = b.q.0.as_mut_ptr() as *mut __m256i;
    let mut high = _mm256_loadu_si256(w as *const __m256i);
    for half in 0..2 {
        let mut v = _mm256_loadu_si256(w.add(32 + half * 32) as *const __m256i);
        for i in 0..4 {
            let h = _mm256_and_si256(_mm256_slli_epi16::<2>(high), four);
            _mm256_store_si256(q.add(half * 4 + i), _mm256_or_si256(_mm256_and_si256(v, low), h));
            v = _mm256_srli_epi16::<2>(v);
            high = _mm256_srli_epi16::<1>(high);
        }
    }
    // 16 scales of 6 bits: four low bits in the first 8 bytes and the two others in the last 4.
    let at = |i: usize| (w.add(96 + i * 4) as *const u32).read_unaligned();
    let (a, c, top) = (at(0), at(1), at(2));
    let part = |v: u32, shift: u32| (v & 0x0f0f_0f0f) | ((top >> shift & 0x0303_0303) << 4);
    let s = _mm_set_epi32(part(c >> 4, 6) as i32, part(a >> 4, 4) as i32, part(c, 2) as i32, part(a, 0) as i32);
    let s = _mm256_sub_epi16(_mm256_cvtepu8_epi16(s), _mm256_set1_epi16(32));
    _mm256_store_si256(b.scales.0.as_mut_ptr() as *mut __m256i, s);
    _mm256_store_si256(b.offsets.0.as_mut_ptr() as *mut __m256i, _mm256_slli_epi16::<2>(s));
    b.d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((w.add(108) as *const u16).read_unaligned() as i32)));
    b.d_offset = b.d;
}

/// # Safety
/// Needs AVX2 and F16C. `w` holds a Q6_K block of 210 bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn unpack_q6k(w: *const u8, b: &mut Block) {
    let low = _mm256_set1_epi8(15);
    let top = _mm256_set1_epi8(0x30);
    let q = b.q.0.as_mut_ptr() as *mut __m256i;
    for i in 0..2 {
        let l0 = _mm256_loadu_si256(w.add(i * 64) as *const __m256i);
        let l1 = _mm256_loadu_si256(w.add(i * 64 + 32) as *const __m256i);
        let h = _mm256_loadu_si256(w.add(128 + i * 32) as *const __m256i);
        let put = |at: usize, l: __m256i, h: __m256i| {
            _mm256_store_si256(q.add(i * 4 + at), _mm256_or_si256(_mm256_and_si256(l, low), _mm256_and_si256(h, top)));
        };
        put(0, l0, _mm256_slli_epi16::<4>(h));
        put(1, l1, _mm256_slli_epi16::<2>(h));
        put(2, _mm256_srli_epi16::<4>(l0), h);
        put(3, _mm256_srli_epi16::<4>(l1), _mm256_srli_epi16::<2>(h));
    }
    let s = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.add(192) as *const __m128i));
    _mm256_store_si256(b.scales.0.as_mut_ptr() as *mut __m256i, s);
    _mm256_store_si256(b.offsets.0.as_mut_ptr() as *mut __m256i, _mm256_slli_epi16::<5>(s));
    b.d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((w.add(208) as *const u16).read_unaligned() as i32)));
    b.d_offset = b.d;
}

/// # Safety
/// Needs AVX2 and F16C. `w` holds a Q2_K block of 84 bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn unpack_q2k(w: *const u8, b: &mut Block) {
    let low = _mm256_set1_epi8(3);
    let q = b.q.0.as_mut_ptr() as *mut __m256i;
    for half in 0..2 {
        let mut v = _mm256_loadu_si256(w.add(16 + half * 32) as *const __m256i);
        for i in 0..4 {
            _mm256_store_si256(q.add(half * 4 + i), _mm256_and_si256(v, low));
            v = _mm256_srli_epi16::<2>(v);
        }
    }
    // 16 bytes with a scale in the low four bits and a minimum in the high four.
    let sc = _mm256_cvtepu8_epi16(_mm_loadu_si128(w as *const __m128i));
    _mm256_store_si256(b.scales.0.as_mut_ptr() as *mut __m256i, _mm256_and_si256(sc, _mm256_set1_epi16(15)));
    _mm256_store_si256(b.offsets.0.as_mut_ptr() as *mut __m256i, _mm256_srli_epi16::<4>(sc));
    b.d = half_at(w.add(80));
    b.d_offset = half_at(w.add(82));
}

#[inline]
#[target_feature(enable = "f16c")]
pub unsafe fn half_at(w: *const u8) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from((w as *const u16).read_unaligned()))))
}

/// Stores 32 weights of an IQ block. `v` holds their sizes, 63 at most, and bit i of `signs` makes weight i negative.
/// 64 is added so that they fit unsigned bytes, and `iq_scales` takes it off again with the offsets.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_signed(q: *mut __m256i, v: __m256i, signs: u32) {
    let minus = minus_of(signs);
    let v = _mm256_sub_epi8(_mm256_xor_si256(v, minus), minus);
    _mm256_store_si256(q, _mm256_add_epi8(v, _mm256_set1_epi8(64)));
}

/// All ones in byte i where bit i of `signs` is set, and zeros elsewhere.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn minus_of(signs: u32) -> __m256i {
    // Byte i of a register takes byte i / 8 of the signs and keeps bit i % 8 of it.
    let spread = _mm256_setr_epi64x(0, 0x0101_0101_0101_0101, 0x0202_0202_0202_0202, 0x0303_0303_0303_0303);
    let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
    let signs = _mm256_shuffle_epi8(_mm256_set1_epi32(signs as i32), spread);
    _mm256_cmpeq_epi8(_mm256_and_si256(signs, bits), bits)
}

/// The scales of an IQ block, one per 16 weights, and its float scale.
#[inline(always)]
fn iq_scales(b: &mut Block, scales: [i16; 16], d: f32) {
    b.scales.0 = scales;
    b.offsets.0 = scales.map(|s| s * 64);
    b.d = d;
    b.d_offset = d;
}

/// The signs of 32 weights from four 7-bit numbers.
#[inline(always)]
fn signs_of(aux: u32) -> u32 {
    u32::from_le_bytes(std::array::from_fn(|l| KSIGNS_IQ2XS[(aux >> (7 * l) & 127) as usize]))
}

/// The sizes of the 32 weights that eight places in the IQ3_XXS table stand for.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sizes_iq3xxs(w: *const u8, i: usize) -> __m256i {
    let at = |k: usize| IQ3XXS_GRID[*w.add(2 + i * 8 + k) as usize] as i32;
    _mm256_setr_epi32(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7))
}

/// As `sizes_iq3xxs` for IQ3_S, whose places have a ninth bit.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sizes_iq3s(w: *const u8, i: usize) -> __m256i {
    let high = u32::from(*w.add(66 + i));
    let at = |k: usize| IQ3S_GRID[*w.add(2 + i * 8 + k) as usize | (high << (8 - k) & 256) as usize] as i32;
    _mm256_setr_epi32(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7))
}

/// The scale of 32 weights of an IQ3_S block.
#[inline(always)]
unsafe fn scale_iq3s(w: *const u8, i: usize) -> i16 {
    1 + 2 * i16::from(*w.add(106 + i / 2) >> (i % 2 * 4) & 15)
}

/// For the seven sign bits of eight weights, a byte per weight: -1 where negative and 1 elsewhere.
static SIGNS_BY_SEVEN: [u64; 128] = {
    let mut table = [0; 128];
    let mut i = 0;
    while i < 128 {
        let mut bytes = [1; 8];
        let mut k = 0;
        while k < 8 {
            if KSIGNS_IQ2XS[i] >> k & 1 != 0 {
                bytes[k] = 0xff;
            }
            k += 1;
        }
        table[i] = u64::from_le_bytes(bytes);
        i += 1;
    }
    table
};

/// A row of IQ3_XXS weights, or of IQ3_S weights when `SMALL`, times one activation row. The signs move to the
/// activations, so nothing is unpacked into a block first and no offset has to come off again.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` and `a` hold `blocks` weight and Q8_K blocks.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq3<const SMALL: bool>(w: *const u8, a: *const u8, blocks: usize) -> f32 {
    let size = if SMALL { 110 } else { 98 };
    let mut total = _mm256_setzero_ps();
    for i in 0..blocks {
        let (w, a) = (w.add(i * size), a.add(i * 292));
        _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(1024) as *const i8);
        _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(1088) as *const i8);
        _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(1152) as *const i8);
        let mut acc = _mm256_setzero_si256();
        for j in 0..8 {
            let (sizes, signs, scale) = if SMALL {
                let negative = minus_of((w.add(74 + j * 4) as *const u32).read_unaligned());
                (sizes_iq3s(w, j), _mm256_or_si256(negative, _mm256_set1_epi8(1)), scale_iq3s(w, j))
            } else {
                let aux = (w.add(66 + j * 4) as *const u32).read_unaligned();
                let at = |l: usize| SIGNS_BY_SEVEN[(aux >> (7 * l) & 127) as usize] as i64;
                (sizes_iq3xxs(w, j), _mm256_setr_epi64x(at(0), at(1), at(2), at(3)), 1 + 2 * (aux >> 28) as i16)
            };
            let v = _mm256_loadu_si256(a.add(4 + j * 32) as *const __m256i);
            // Sizes reach 62 and activations 127, so the sums of two products fit 16 bits.
            let pairs = _mm256_maddubs_epi16(sizes, _mm256_sign_epi8(v, signs));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(scale)));
        }
        // An IQ3_XXS scale is stored four times too large.
        let d = half_at(w) * if SMALL { 1.0 } else { 0.25 };
        total = _mm256_fmadd_ps(_mm256_set1_ps((a as *const f32).read_unaligned() * d), _mm256_cvtepi32_ps(acc), total);
    }
    sum(total)
}

/// # Safety
/// Needs AVX2 and F16C. `w` holds an IQ3_XXS block of 98 bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn unpack_iq3xxs(w: *const u8, b: &mut Block) {
    let q = b.q.0.as_mut_ptr() as *mut __m256i;
    let bias = _mm256_set1_epi8(64);
    let mut scales = [0; 16];
    for i in 0..8 {
        let aux = (w.add(66 + i * 4) as *const u32).read_unaligned();
        let at = |l: usize| SIGNS_BY_SEVEN[(aux >> (7 * l) & 127) as usize] as i64;
        let signs = _mm256_setr_epi64x(at(0), at(1), at(2), at(3));
        let signed = _mm256_sign_epi8(sizes_iq3xxs(w, i), signs);
        _mm256_store_si256(q.add(i), _mm256_add_epi8(signed, bias));
        scales[i * 2..i * 2 + 2].fill(1 + 2 * (aux >> 28) as i16);
    }
    iq_scales(b, scales, half_at(w) * 0.25);
}

/// # Safety
/// Needs AVX2 and F16C. `w` holds an IQ3_S block of 110 bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn unpack_iq3s(w: *const u8, b: &mut Block) {
    let q = b.q.0.as_mut_ptr() as *mut __m256i;
    let mut scales = [0; 16];
    for i in 0..8 {
        store_signed(q.add(i), sizes_iq3s(w, i), (w.add(74 + i * 4) as *const u32).read_unaligned());
        scales[i * 2..i * 2 + 2].fill(scale_iq3s(w, i));
    }
    iq_scales(b, scales, half_at(w));
}

/// # Safety
/// Needs AVX2 and F16C. `w` holds an IQ2_XXS block of 66 bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn unpack_iq2xxs(w: *const u8, b: &mut Block) {
    let q = b.q.0.as_mut_ptr() as *mut __m256i;
    let mut scales = [0; 16];
    for i in 0..8 {
        let aux = (w.add(6 + i * 8) as *const u32).read_unaligned();
        let at = |l: usize| IQ2XXS_GRID[*w.add(2 + i * 8 + l) as usize] as i64;
        let v = _mm256_setr_epi64x(at(0), at(1), at(2), at(3));
        store_signed(q.add(i), v, signs_of(aux));
        scales[i * 2..i * 2 + 2].fill(1 + 2 * (aux >> 28) as i16);
    }
    iq_scales(b, scales, half_at(w) * 0.125);
}

/// The sizes of the 32 weights that four places in the IQ2_XS table stand for.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sizes_iq2xs(places: [u16; 4]) -> __m256i {
    let at = |l: usize| IQ2XS_GRID[(places[l] & 511) as usize] as i64;
    _mm256_setr_epi64x(at(0), at(1), at(2), at(3))
}

/// As `sizes_iq2xs` for IQ2_S, whose places have two high bits in a byte of their own.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sizes_iq2s(w: *const u8, i: usize) -> __m256i {
    let high = u32::from(*w.add(66 + i));
    let at = |l: usize| IQ2S_GRID[*w.add(2 + i * 4 + l) as usize | (high << (8 - 2 * l) & 0x300) as usize] as i64;
    _mm256_setr_epi64x(at(0), at(1), at(2), at(3))
}

/// The two scales in a byte of an IQ2 block, each for 16 weights.
#[inline(always)]
fn scales_iq2(byte: u8) -> (i16, i16) {
    (1 + 2 * i16::from(byte & 15), 1 + 2 * i16::from(byte >> 4))
}

/// A row of IQ2_XS weights, or of IQ2_S weights when `SMALL`, times one activation row, as `dot_iq3` does it.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` and `a` hold `blocks` weight and Q8_K blocks.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq2<const SMALL: bool>(w: *const u8, a: *const u8, blocks: usize) -> f32 {
    let size = if SMALL { 82 } else { 74 };
    let mut total = _mm256_setzero_ps();
    for i in 0..blocks {
        let (w, a) = (w.add(i * size), a.add(i * 292));
        _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(1024) as *const i8);
        _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(1088) as *const i8);
        let mut acc = _mm256_setzero_si256();
        for j in 0..8 {
            let (sizes, signs, byte) = if SMALL {
                let negative = minus_of((w.add(34 + j * 4) as *const u32).read_unaligned());
                (sizes_iq2s(w, j), _mm256_or_si256(negative, _mm256_set1_epi8(1)), *w.add(74 + j))
            } else {
                let places: [u16; 4] = (w.add(2 + j * 8) as *const [u16; 4]).read_unaligned();
                let at = |l: usize| SIGNS_BY_SEVEN[(places[l] >> 9) as usize] as i64;
                (sizes_iq2xs(places), _mm256_setr_epi64x(at(0), at(1), at(2), at(3)), *w.add(66 + j))
            };
            let (low, high) = scales_iq2(byte);
            let scale = _mm256_set_m128i(_mm_set1_epi16(high), _mm_set1_epi16(low));
            let v = _mm256_loadu_si256(a.add(4 + j * 32) as *const __m256i);
            let pairs = _mm256_maddubs_epi16(sizes, _mm256_sign_epi8(v, signs));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, scale));
        }
        let d = (a as *const f32).read_unaligned() * half_at(w) * 0.125;
        total = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc), total);
    }
    sum(total)
}

/// # Safety
/// Needs AVX2 and F16C. `w` holds an IQ2_XS block of 74 bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn unpack_iq2xs(w: *const u8, b: &mut Block) {
    let q = b.q.0.as_mut_ptr() as *mut __m256i;
    let mut scales = [0; 16];
    for i in 0..8 {
        let places: [u16; 4] = (w.add(2 + i * 8) as *const [u16; 4]).read_unaligned();
        let signs = u32::from_le_bytes(places.map(|v| KSIGNS_IQ2XS[(v >> 9) as usize]));
        store_signed(q.add(i), sizes_iq2xs(places), signs);
        (scales[i * 2], scales[i * 2 + 1]) = scales_iq2(*w.add(66 + i));
    }
    iq_scales(b, scales, half_at(w) * 0.125);
}

/// # Safety
/// Needs AVX2 and F16C. `w` holds an IQ2_S block of 82 bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn unpack_iq2s(w: *const u8, b: &mut Block) {
    let q = b.q.0.as_mut_ptr() as *mut __m256i;
    let mut scales = [0; 16];
    for i in 0..8 {
        store_signed(q.add(i), sizes_iq2s(w, i), (w.add(34 + i * 4) as *const u32).read_unaligned());
        (scales[i * 2], scales[i * 2 + 1]) = scales_iq2(*w.add(74 + i));
    }
    iq_scales(b, scales, half_at(w) * 0.125);
}

/// The scale of 32 weights in an IQ4_XS block: four bits after the float scale and the two above them before those.
#[inline(always)]
unsafe fn scale_iq4xs(w: *const u8, i: usize) -> i16 {
    let low = *w.add(4 + i / 2) >> (i % 2 * 4) & 15;
    let high = (w.add(2) as *const u16).read_unaligned() >> (i * 2) & 3;
    (low as u16 | high << 4) as i16 - 32
}

/// The weights of 32 bytes in order: the low and high halves of the first 16 bytes, then those of the others.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn values_iq4xs(w: *const u8, table: __m256i) -> [__m256i; 2] {
    let low = _mm256_set1_epi8(15);
    let v = _mm256_loadu_si256(w as *const __m256i);
    let a = _mm256_shuffle_epi8(table, _mm256_and_si256(v, low));
    let b = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16::<4>(v), low));
    [_mm256_permute2x128_si256::<0x20>(a, b), _mm256_permute2x128_si256::<0x31>(a, b)]
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn table_iq4() -> __m256i {
    _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i))
}

/// Adds 128 to every weight, so that they fit unsigned bytes, and takes it off again with the offsets.
///
/// # Safety
/// Needs AVX2 and F16C. `w` holds an IQ4_XS block of 136 bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn unpack_iq4xs(w: *const u8, b: &mut Block) {
    let table = _mm256_xor_si256(table_iq4(), _mm256_set1_epi8(-128));
    let q = b.q.0.as_mut_ptr() as *mut __m256i;
    for i in 0..4 {
        let v = values_iq4xs(w.add(8 + i * 32), table);
        _mm256_store_si256(q.add(i * 2), v[0]);
        _mm256_store_si256(q.add(i * 2 + 1), v[1]);
    }
    for i in 0..8 {
        let s = scale_iq4xs(w, i);
        b.scales.0[i * 2..i * 2 + 2].fill(s);
        b.offsets.0[i * 2..i * 2 + 2].fill(s * 128);
    }
    b.d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((w as *const u16).read_unaligned() as i32)));
    b.d_offset = b.d;
}

/// A row of IQ4_XS weights times one activation row. Two products of the unpacked weights don't fit 16 bits, so this
/// moves the sign of each weight to its activation instead.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` and `a` hold `blocks` weight and Q8_K blocks.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq4xs(w: *const u8, a: *const u8, blocks: usize) -> f32 {
    let table = table_iq4();
    let mut total = _mm256_setzero_ps();
    for i in 0..blocks {
        let (w, a) = (w.add(i * 136), a.add(i * 292));
        _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(1024) as *const i8);
        _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(1088) as *const i8);
        _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(1152) as *const i8);
        let mut acc = _mm256_setzero_si256();
        for j in 0..4 {
            for (k, q) in values_iq4xs(w.add(8 + j * 32), table).into_iter().enumerate() {
                let v = _mm256_loadu_si256(a.add(4 + j * 64 + k * 32) as *const __m256i);
                let pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(q, q), _mm256_sign_epi8(v, q));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(scale_iq4xs(w, j * 2 + k))));
            }
        }
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((w as *const u16).read_unaligned() as i32)));
        total = _mm256_fmadd_ps(_mm256_set1_ps(d * (a as *const f32).read_unaligned()), _mm256_cvtepi32_ps(acc), total);
    }
    sum(total)
}

/// Adds up a register of floats.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sum(v: __m256) -> f32 {
    let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    _mm_cvtss_f32(_mm_add_ss(v, _mm_movehdup_ps(v)))
}

/// A weight row times one activation row.
macro_rules! dot {
    ($name:ident, $unpack:ident, $size:expr) => {
        /// # Safety
        /// Needs AVX2, FMA and F16C. `w` and `a` hold `blocks` weight and Q8_K blocks.
        #[target_feature(enable = "avx2,fma,f16c")]
        pub unsafe fn $name(w: *const u8, a: *const u8, blocks: usize) -> f32 {
            let mut b = Block::default();
            let mut total = _mm256_setzero_ps();
            for i in 0..blocks {
                let (w, a) = (w.add(i * $size), a.add(i * 292));
                // The next blocks may be on a page the processor does not fetch ahead by itself.
                _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(1024) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(1088) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(1152) as *const i8);
                $unpack(w, &mut b);
                let mut acc = _mm256_setzero_si256();
                let scales = b.scales.0.as_ptr();
                for j in 0..8 {
                    let q = _mm256_load_si256((b.q.0.as_ptr() as *const __m256i).add(j));
                    let v = _mm256_loadu_si256(a.add(4 + j * 32) as *const __m256i);
                    let s = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_set1_epi16(*scales.add(j * 2))),
                        _mm_set1_epi16(*scales.add(j * 2 + 1)),
                    );
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(q, v), s));
                }
                let sums = _mm256_loadu_si256(a.add(260) as *const __m256i);
                let off = _mm256_madd_epi16(sums, _mm256_load_si256(b.offsets.0.as_ptr() as *const __m256i));
                let d = (a as *const f32).read_unaligned();
                total = _mm256_fmadd_ps(_mm256_set1_ps(d * b.d), _mm256_cvtepi32_ps(acc), total);
                total = _mm256_fnmadd_ps(_mm256_set1_ps(d * b.d_offset), _mm256_cvtepi32_ps(off), total);
            }
            sum(total)
        }
    };
}
dot!(dot_q4k, unpack_q4k, 144);
dot!(dot_q5k, unpack_q5k, 176);
dot!(dot_q3k, unpack_q3k, 110);
dot!(dot_q6k, unpack_q6k, 210);
dot!(dot_q2k, unpack_q2k, 84);
dot!(dot_iq2xxs, unpack_iq2xxs, 66);

/// The same with 512-bit registers.
macro_rules! dot_512 {
    ($name:ident, $unpack:ident, $size:expr) => {
        /// # Safety
        /// Needs AVX-512 F, BW, VL and VNNI besides AVX2, FMA and F16C. `w` and `a` hold `blocks`
        /// weight and Q8_K blocks.
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
        pub unsafe fn $name(w: *const u8, a: *const u8, blocks: usize) -> f32 {
            let mut b = Block::default();
            let mut total = _mm512_setzero_ps();
            for i in 0..blocks {
                let (w, a) = (w.add(i * $size), a.add(i * 292));
                _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(1024) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(1088) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(w.wrapping_add(1152) as *const i8);
                $unpack(w, &mut b);
                let mut acc = _mm512_setzero_si512();
                let scales = _mm512_broadcast_i64x4(_mm256_load_si256(b.scales.0.as_ptr() as *const __m256i));
                // Lane k of quarter j repeats scale 4j + k.
                let mut pick = _mm512_set_epi64(PICK * 3, PICK * 3, PICK * 2, PICK * 2, PICK, PICK, 0, 0);
                for j in 0..4 {
                    let q = _mm512_load_si512((b.q.0.as_ptr() as *const __m512i).add(j));
                    let v = _mm512_loadu_si512(a.add(4 + j * 64) as *const __m512i);
                    acc = _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(q, v), _mm512_permutexvar_epi16(pick, scales));
                    pick = _mm512_add_epi16(pick, _mm512_set1_epi16(4));
                }
                let sums = _mm256_loadu_si256(a.add(260) as *const __m256i);
                let off = _mm256_madd_epi16(sums, _mm256_load_si256(b.offsets.0.as_ptr() as *const __m256i));
                let d = (a as *const f32).read_unaligned();
                total = _mm512_fmadd_ps(_mm512_set1_ps(d * b.d), _mm512_cvtepi32_ps(acc), total);
                total = _mm512_fnmadd_ps(_mm512_set1_ps(d * b.d_offset), _mm512_cvtepi32_ps(_mm512_zextsi256_si512(off)), total);
            }
            _mm512_reduce_add_ps(total)
        }
    };
}
/// The number 1 in each 16-bit part.
const PICK: i64 = 0x0001_0001_0001_0001;
dot_512!(dot_q4k_512, unpack_q4k, 144);
dot_512!(dot_q5k_512, unpack_q5k, 176);
dot_512!(dot_q3k_512, unpack_q3k, 110);
dot_512!(dot_q6k_512, unpack_q6k, 210);
dot_512!(dot_q2k_512, unpack_q2k, 84);
dot_512!(dot_iq3xxs_512, unpack_iq3xxs, 98);
dot_512!(dot_iq3s_512, unpack_iq3s, 110);
dot_512!(dot_iq2xxs_512, unpack_iq2xxs, 66);
dot_512!(dot_iq2xs_512, unpack_iq2xs, 74);
dot_512!(dot_iq2s_512, unpack_iq2s, 82);

/// Moves 16 unpacked rows into a panel, four neighbouring weights of a row at a time.
///
/// # Safety
/// Needs AVX2. `rows` holds `PANEL` blocks.
#[target_feature(enable = "avx2")]
pub unsafe fn interleave(rows: &[Block; PANEL], out: &mut Panel) {
    for half in 0..2 {
        for part in 0..8 {
            let part_of = |i: usize| _mm256_load_si256(rows[half * 8 + i].q.0.as_ptr().cast::<__m256i>().add(part));
            let groups = transpose([0, 1, 2, 3, 4, 5, 6, 7].map(part_of));
            let q = out.q.0.as_mut_ptr() as *mut __m256i;
            for (k, group) in groups.into_iter().enumerate() {
                _mm256_store_si256(q.add((part * 8 + k) * 2 + half), group);
            }
        }
    }
}

/// An 8 x 8 transpose of 32-bit groups.
#[inline]
#[target_feature(enable = "avx2")]
pub unsafe fn transpose(r: [__m256i; 8]) -> [__m256i; 8] {
    let lo = |a, b| _mm256_unpacklo_epi32(a, b);
    let hi = |a, b| _mm256_unpackhi_epi32(a, b);
    let (a0, a1, a2, a3) = (lo(r[0], r[1]), hi(r[0], r[1]), lo(r[2], r[3]), hi(r[2], r[3]));
    let (a4, a5, a6, a7) = (lo(r[4], r[5]), hi(r[4], r[5]), lo(r[6], r[7]), hi(r[6], r[7]));
    let l = |a, b| _mm256_unpacklo_epi64(a, b);
    let h = |a, b| _mm256_unpackhi_epi64(a, b);
    let top = [l(a0, a2), h(a0, a2), l(a1, a3), h(a1, a3)];
    let low = [l(a4, a6), h(a4, a6), l(a5, a7), h(a5, a7)];
    std::array::from_fn(|k| {
        if k < 4 {
            _mm256_permute2x128_si256::<0x20>(top[k], low[k])
        } else {
            _mm256_permute2x128_si256::<0x31>(top[k - 4], low[k - 4])
        }
    })
}

/// Reads the four activations of one group, or two neighbouring sums, as one number.
#[inline(always)]
pub unsafe fn four(a: *const u8, at: usize) -> i32 {
    (a.add(at) as *const i32).read_unaligned()
}

/// Multiplies a panel of 16 rows with `T` activation rows. `SUB` weights share a scale.
///
/// # Safety
/// Needs AVX-512 F, BW, VL and VNNI. `a` points to `T` rows of as many Q8_K blocks as `panel` has,
/// `stride` bytes apart.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
pub unsafe fn panel_512<const T: usize, const SUB: usize>(panel: &[Panel], a: *const u8, stride: usize, out: &mut [[f32; PANEL]]) {
    let mut total = [_mm512_setzero_ps(); T];
    for (i, p) in panel.iter().enumerate() {
        let a = a.add(i * 292);
        let q = p.q.0.as_ptr() as *const __m512i;
        let mut acc = [_mm512_setzero_si512(); T];
        for j in 0..256 / SUB {
            let mut part = [_mm512_setzero_si512(); T];
            for g in 0..SUB / 4 {
                let w = _mm512_load_si512(q.add(j * (SUB / 4) + g));
                for (t, part) in part.iter_mut().enumerate() {
                    let v = _mm512_set1_epi32(four(a.add(t * stride), 4 + j * SUB + g * 4));
                    *part = _mm512_dpbusd_epi32(*part, w, v);
                }
            }
            let s = _mm512_load_si512(p.scales.0[j].as_ptr() as *const __m512i);
            for t in 0..T {
                acc[t] = _mm512_add_epi32(acc[t], _mm512_mullo_epi32(part[t], s));
            }
        }
        let d = _mm512_load_ps(p.d.0.as_ptr());
        let d_offset = _mm512_load_ps(p.d_offset.0.as_ptr());
        for t in 0..T {
            let a = a.add(t * stride);
            let mut off = _mm512_setzero_si512();
            for k in 0..8 {
                let m = _mm512_load_si512(p.offsets.0[k].as_ptr() as *const __m512i);
                off = _mm512_dpwssd_epi32(off, m, _mm512_set1_epi32(four(a, 260 + k * 4)));
            }
            let x = _mm512_set1_ps((a as *const f32).read_unaligned());
            total[t] = _mm512_fmadd_ps(_mm512_mul_ps(x, d), _mm512_cvtepi32_ps(acc[t]), total[t]);
            total[t] = _mm512_fnmadd_ps(_mm512_mul_ps(x, d_offset), _mm512_cvtepi32_ps(off), total[t]);
        }
    }
    for t in 0..T {
        _mm512_storeu_ps(out[t].as_mut_ptr(), total[t]);
    }
}

/// `panel_512` with 256-bit registers. `KEEP` groups of products fit 16 bits before they have to be
/// widened, which happens in the same step as the scaling.
///
/// # Safety
/// Needs AVX2 and FMA. The rest is as for `panel_512`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn panel_256<const T: usize, const SUB: usize, const KEEP: usize>(
    panel: &[Panel],
    a: *const u8,
    stride: usize,
    out: &mut [[f32; PANEL]],
) {
    for half in 0..2 {
        let mut total = [_mm256_setzero_ps(); T];
        for (i, p) in panel.iter().enumerate() {
            let a = a.add(i * 292);
            let q = p.q.0.as_ptr() as *const __m256i;
            let mut acc = [_mm256_setzero_si256(); T];
            for j in 0..256 / SUB {
                // Scales are below 2^15, so the pair (scale, scale) is this product.
                let s = _mm256_load_si256((p.scales.0[j].as_ptr() as *const __m256i).add(half));
                let s = _mm256_or_si256(_mm256_and_si256(s, _mm256_set1_epi32(0xffff)), _mm256_slli_epi32::<16>(s));
                for k in 0..SUB / 4 / KEEP {
                    let mut part = [_mm256_setzero_si256(); T];
                    for g in 0..KEEP {
                        let g = k * KEEP + g;
                        let w = _mm256_load_si256(q.add((j * (SUB / 4) + g) * 2 + half));
                        for (t, part) in part.iter_mut().enumerate() {
                            let v = _mm256_set1_epi32(four(a.add(t * stride), 4 + j * SUB + g * 4));
                            *part = _mm256_add_epi16(*part, _mm256_maddubs_epi16(w, v));
                        }
                    }
                    for t in 0..T {
                        acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(part[t], s));
                    }
                }
            }
            finish_256(p, a, stride, half, &acc, &mut total);
        }
        for t in 0..T {
            _mm256_storeu_ps(out[t].as_mut_ptr().add(half * 8), total[t]);
        }
    }
}

/// `panel_256` with the AVX-VNNI instruction that multiplies and adds up bytes in one step.
///
/// # Safety
/// Needs AVX-VNNI, AVX2 and FMA. The rest is as for `panel_512`.
#[target_feature(enable = "avxvnni,avx2,fma")]
pub unsafe fn panel_vnni<const T: usize, const SUB: usize>(panel: &[Panel], a: *const u8, stride: usize, out: &mut [[f32; PANEL]]) {
    for half in 0..2 {
        let mut total = [_mm256_setzero_ps(); T];
        for (i, p) in panel.iter().enumerate() {
            let a = a.add(i * 292);
            let q = p.q.0.as_ptr() as *const __m256i;
            let mut acc = [_mm256_setzero_si256(); T];
            for j in 0..256 / SUB {
                let mut part = [_mm256_setzero_si256(); T];
                for g in 0..SUB / 4 {
                    let w = _mm256_load_si256(q.add((j * (SUB / 4) + g) * 2 + half));
                    for (t, part) in part.iter_mut().enumerate() {
                        let v = _mm256_set1_epi32(four(a.add(t * stride), 4 + j * SUB + g * 4));
                        *part = _mm256_dpbusd_avx_epi32(*part, w, v);
                    }
                }
                let s = _mm256_load_si256((p.scales.0[j].as_ptr() as *const __m256i).add(half));
                for t in 0..T {
                    acc[t] = _mm256_add_epi32(acc[t], _mm256_mullo_epi32(part[t], s));
                }
            }
            finish_256(p, a, stride, half, &acc, &mut total);
        }
        for t in 0..T {
            _mm256_storeu_ps(out[t].as_mut_ptr().add(half * 8), total[t]);
        }
    }
}

/// Applies the offsets and the float scales of one block to half a panel.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn finish_256<const T: usize>(p: &Panel, a: *const u8, stride: usize, half: usize, acc: &[__m256i; T], total: &mut [__m256; T]) {
    let d = _mm256_load_ps(p.d.0.as_ptr().add(half * 8));
    let d_offset = _mm256_load_ps(p.d_offset.0.as_ptr().add(half * 8));
    for t in 0..T {
        let a = a.add(t * stride);
        let mut off = _mm256_setzero_si256();
        for k in 0..8 {
            let m = _mm256_load_si256((p.offsets.0[k].as_ptr() as *const __m256i).add(half));
            off = _mm256_add_epi32(off, _mm256_madd_epi16(m, _mm256_set1_epi32(four(a, 260 + k * 4))));
        }
        let x = _mm256_set1_ps((a as *const f32).read_unaligned());
        total[t] = _mm256_fmadd_ps(_mm256_mul_ps(x, d), _mm256_cvtepi32_ps(acc[t]), total[t]);
        total[t] = _mm256_fnmadd_ps(_mm256_mul_ps(x, d_offset), _mm256_cvtepi32_ps(off), total[t]);
    }
}

/// # Safety
/// Needs AVX2 and F16C. `x` and `out` hold `n` values.
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn from_f16(x: *const u16, out: *mut f32, n: usize) {
    let whole = n / 8 * 8;
    for i in (0..whole).step_by(8) {
        _mm256_storeu_ps(out.add(i), _mm256_cvtph_ps(_mm_loadu_si128(x.add(i) as *const __m128i)));
    }
    for i in whole..n {
        *out.add(i) = half::f16::from_bits(*x.add(i)).to_f32();
    }
}

/// # Safety
/// Needs AVX2 and F16C. `x` and `out` hold `n` values.
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn to_f16(x: *const f32, out: *mut u16, n: usize) {
    let whole = n / 8 * 8;
    for i in (0..whole).step_by(8) {
        let v = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(x.add(i)));
        _mm_storeu_si128(out.add(i) as *mut __m128i, v);
    }
    for i in whole..n {
        *out.add(i) = half::f16::from_f32(*x.add(i)).to_bits();
    }
}

/// Adds `n` rows of `width` floats, each times its weight, to `out`. The sums of 64 columns stay in registers.
///
/// # Safety
/// The processor needs AVX2 and FMA. `out` has `width` floats, `rows` `n * width` and `weights` `n`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn add_rows_avx2(out: *mut f32, rows: *const f32, width: usize, weights: *const f32, n: usize) {
    let mut at = 0;
    while at + 64 <= width {
        let mut s: [__m256; 8] = std::array::from_fn(|i| _mm256_loadu_ps(out.add(at + i * 8)));
        for r in 0..n {
            let (w, row) = (_mm256_broadcast_ss(&*weights.add(r)), rows.add(r * width + at));
            s = [
                _mm256_fmadd_ps(w, _mm256_loadu_ps(row), s[0]),
                _mm256_fmadd_ps(w, _mm256_loadu_ps(row.add(8)), s[1]),
                _mm256_fmadd_ps(w, _mm256_loadu_ps(row.add(16)), s[2]),
                _mm256_fmadd_ps(w, _mm256_loadu_ps(row.add(24)), s[3]),
                _mm256_fmadd_ps(w, _mm256_loadu_ps(row.add(32)), s[4]),
                _mm256_fmadd_ps(w, _mm256_loadu_ps(row.add(40)), s[5]),
                _mm256_fmadd_ps(w, _mm256_loadu_ps(row.add(48)), s[6]),
                _mm256_fmadd_ps(w, _mm256_loadu_ps(row.add(56)), s[7]),
            ];
        }
        for (i, s) in s.into_iter().enumerate() {
            _mm256_storeu_ps(out.add(at + i * 8), s);
        }
        at += 64;
    }
    while at + 8 <= width {
        let mut s = _mm256_loadu_ps(out.add(at));
        for r in 0..n {
            s = _mm256_fmadd_ps(_mm256_broadcast_ss(&*weights.add(r)), _mm256_loadu_ps(rows.add(r * width + at)), s);
        }
        _mm256_storeu_ps(out.add(at), s);
        at += 8;
    }
    for at in at..width {
        *out.add(at) = (0..n).fold(*out.add(at), |s, r| (*weights.add(r)).mul_add(*rows.add(r * width + at), s));
    }
}

/// `add_rows_avx2` with AVX-512.
///
/// # Safety
/// The processor needs AVX-512 F. The pointers are as for `add_rows_avx2`.
#[target_feature(enable = "avx512f")]
pub unsafe fn add_rows_avx512(out: *mut f32, rows: *const f32, width: usize, weights: *const f32, n: usize) {
    let mut at = 0;
    while at + 64 <= width {
        let mut s: [__m512; 4] = std::array::from_fn(|i| _mm512_loadu_ps(out.add(at + i * 16)));
        for r in 0..n {
            let (w, row) = (_mm512_set1_ps(*weights.add(r)), rows.add(r * width + at));
            s = [
                _mm512_fmadd_ps(w, _mm512_loadu_ps(row), s[0]),
                _mm512_fmadd_ps(w, _mm512_loadu_ps(row.add(16)), s[1]),
                _mm512_fmadd_ps(w, _mm512_loadu_ps(row.add(32)), s[2]),
                _mm512_fmadd_ps(w, _mm512_loadu_ps(row.add(48)), s[3]),
            ];
        }
        for (i, s) in s.into_iter().enumerate() {
            _mm512_storeu_ps(out.add(at + i * 16), s);
        }
        at += 64;
    }
    while at < width {
        let part = ((1u32 << (width - at).min(16)) - 1) as __mmask16;
        let mut s = _mm512_maskz_loadu_ps(part, out.add(at));
        for r in 0..n {
            s = _mm512_fmadd_ps(_mm512_set1_ps(*weights.add(r)), _mm512_maskz_loadu_ps(part, rows.add(r * width + at)), s);
        }
        _mm512_mask_storeu_ps(out.add(at), part, s);
        at += 16;
    }
}

/// Dot product of a Q4_1, Q5_0 or Q5_1 row with a Q8_0 row. `FIRST` is where the 16 bytes of low halves begin in a block
/// of `SIZE` bytes. The five-bit types have the fifth bit of all 32 weights in the four bytes before them.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` holds `nb` blocks of `SIZE` bytes and `a` holds `nb` of 34.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_split<const SIZE: usize, const FIRST: usize, const FIVE: bool, const MIN: bool>(
    w: *const u8,
    a: *const u8,
    nb: usize,
) -> f32 {
    let (low, ones) = (_mm_set1_epi8(15), _mm256_set1_epi16(1));
    let scale = |p: *const u8| _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(p.cast::<u16>().read_unaligned()))));
    // Byte i of a register takes byte i / 8 of the fifth bits and keeps bit i % 8 of it.
    let spread = _mm256_setr_epi64x(0, 0x0101_0101_0101_0101, 0x0202_0202_0202_0202, 0x0303_0303_0303_0303);
    let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
    let mut acc = _mm256_setzero_ps();
    for i in 0..nb {
        let (wb, ab) = (w.add(i * SIZE), a.add(i * 34));
        let packed = _mm_loadu_si128(wb.add(FIRST).cast());
        let mut x = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(packed), low), _mm_and_si128(packed, low));
        if FIVE {
            let high = _mm256_set1_epi32(wb.add(FIRST - 4).cast::<i32>().read_unaligned());
            let set = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(high, spread), bits), bits);
            x = _mm256_or_si256(x, _mm256_and_si256(set, _mm256_set1_epi8(16)));
        }
        let y = _mm256_loadu_si256(ab.add(2).cast());
        // A weight is at most 31, so two products fit 16 bits.
        let products = _mm256_madd_epi16(_mm256_maddubs_epi16(x, y), ones);
        let activations = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), y), ones);
        let (d, da) = (scale(wb), scale(ab));
        // Without a minimum the five-bit weights are centred on 16.
        let min = if MIN { scale(wb.add(2)) } else { -16.0 * d };
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(products), _mm256_set1_ps(d * da), acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(activations), _mm256_set1_ps(min * da), acc);
    }
    sum(acc)
}

/// Four-row version of `dot_split` for Q4_1, Q5_0 and Q5_1. Unpacks each weight block once and reuses it across
/// four Q8_0 activation rows; each result matches `dot_split` to the bit.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` holds `nb` blocks of `SIZE` bytes and each of `a` holds `nb` of 34.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_split_rows<const SIZE: usize, const FIRST: usize, const FIVE: bool, const MIN: bool>(
    w: *const u8,
    a: [*const u8; 4],
    nb: usize,
) -> [f32; 4] {
    let (low, ones, one_u8) = (_mm_set1_epi8(15), _mm256_set1_epi16(1), _mm256_set1_epi8(1));
    let scale = |p: *const u8| _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(p.cast::<u16>().read_unaligned()))));
    let spread = _mm256_setr_epi64x(0, 0x0101_0101_0101_0101, 0x0202_0202_0202_0202, 0x0303_0303_0303_0303);
    let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
    let mut acc = [_mm256_setzero_ps(); 4];
    for i in 0..nb {
        let wb = w.add(i * SIZE);
        let packed = _mm_loadu_si128(wb.add(FIRST).cast());
        let mut x = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(packed), low), _mm_and_si128(packed, low));
        if FIVE {
            let high = _mm256_set1_epi32(wb.add(FIRST - 4).cast::<i32>().read_unaligned());
            let set = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(high, spread), bits), bits);
            x = _mm256_or_si256(x, _mm256_and_si256(set, _mm256_set1_epi8(16)));
        }
        let d = scale(wb);
        let min = if MIN { scale(wb.add(2)) } else { -16.0 * d };
        for (acc, a) in acc.iter_mut().zip(a) {
            let ab = a.add(i * 34);
            let y = _mm256_loadu_si256(ab.add(2).cast());
            let products = _mm256_madd_epi16(_mm256_maddubs_epi16(x, y), ones);
            let activations = _mm256_madd_epi16(_mm256_maddubs_epi16(one_u8, y), ones);
            let da = scale(ab);
            *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(products), _mm256_set1_ps(d * da), *acc);
            *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(activations), _mm256_set1_ps(min * da), *acc);
        }
    }
    acc.map(|acc| sum(acc))
}

/// A row of `n` little-endian f16 weights times four f32 activation rows, unpacking each weight once.
///
/// # Safety
/// Needs AVX2, FMA and F16C. `w` holds `2 * n` bytes and each of `a` holds `4 * n`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_f16_rows(w: *const u8, a: [*const u8; 4], n: usize) -> [f32; 4] {
    let mut acc = [_mm256_setzero_ps(); 4];
    let whole = n / 8 * 8;
    for i in (0..whole).step_by(8) {
        let wv = _mm256_cvtph_ps(_mm_loadu_si128(w.add(i * 2).cast()));
        for (acc, a) in acc.iter_mut().zip(a) {
            *acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a.add(i * 4).cast()), *acc);
        }
    }
    let mut out = acc.map(|acc| sum(acc));
    for i in whole..n {
        let wv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(w.add(i * 2).cast::<u16>().read_unaligned()))));
        for (o, a) in out.iter_mut().zip(a) {
            *o += wv * a.add(i * 4).cast::<f32>().read_unaligned();
        }
    }
    out
}

/// A row of `n` little-endian bf16 weights times four f32 activation rows, unpacking each weight once.
///
/// # Safety
/// Needs AVX2 and FMA. `w` holds `2 * n` bytes and each of `a` holds `4 * n`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_bf16_rows(w: *const u8, a: [*const u8; 4], n: usize) -> [f32; 4] {
    let mut acc = [_mm256_setzero_ps(); 4];
    let whole = n / 8 * 8;
    for i in (0..whole).step_by(8) {
        let raw = _mm256_cvtepu16_epi32(_mm_loadu_si128(w.add(i * 2).cast()));
        let wv = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(raw));
        for (acc, a) in acc.iter_mut().zip(a) {
            *acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a.add(i * 4).cast()), *acc);
        }
    }
    let mut out = acc.map(|acc| sum(acc));
    for i in whole..n {
        let wv = f32::from_bits(u32::from(w.add(i * 2).cast::<u16>().read_unaligned()) << 16);
        for (o, a) in out.iter_mut().zip(a) {
            *o += wv * a.add(i * 4).cast::<f32>().read_unaligned();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::iq_tables::*;

    /// `store_signed` adds 64 to these, and `panel_256` adds two products with such a byte in 16 bits.
    #[test]
    fn iq_table_values_are_small() {
        let wide = [&IQ2XXS_GRID[..], &IQ2XS_GRID, &IQ2S_GRID].concat();
        assert!(wide.iter().flat_map(|v| v.to_le_bytes()).all(|v| v <= 63));
        let narrow = [&IQ3XXS_GRID[..], &IQ3S_GRID].concat();
        assert!(narrow.iter().flat_map(|v| v.to_le_bytes()).all(|v| v <= 63));
    }
}
