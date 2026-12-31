//! Blocks of 32 weights times Q8_0 activations, 16 weight rows side by side, so that nothing is added up across a register.
//! The weights are stored 128 too high, because AVX-VNNI wants one side of its products without a sign.

use super::kquant::{Aligned, PANEL, STRIP};
use super::x86::{e8m0_half, four, half_at, transpose};
use super::{Cpu, Level};
use crate::iq_tables::{KVALUES_FP4, KVALUES_IQ4NL};
use crate::quant::GgmlType;
use std::arch::x86_64::*;

/// Bytes of a Q8_0 block.
const ACT_BLOCK: usize = 34;

/// One block from each of `PANEL` rows, four neighbouring weights of a row at a time.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Panel {
    weights: Aligned<[u8; 32 * PANEL]>,
    scales: Aligned<[f32; PANEL]>,
}

impl Panel {
    pub const ZERO: Panel = Panel { weights: Aligned([0; 32 * PANEL]), scales: Aligned([0.0; PANEL]) };
}

/// What a product needs to know about an activation block besides its bytes.
pub struct Head {
    scale: f32,
    /// Takes away what the weights are too high by: -128 times the sum of the activations.
    offset: i32,
}

#[derive(Clone, Copy)]
enum Weights {
    Bytes,
    /// Four bits that stand for one of these values, after a scale of two bytes.
    Table(&'static [i8; 16]),
    /// The same after a scale of one byte.
    Mxfp4,
}

/// The kernel for one of those types. Only `new` makes one, and only for a processor with AVX-VNNI.
#[derive(Clone, Copy)]
pub struct Packed32(Weights);

impl Packed32 {
    pub fn new(cpu: Cpu, ty: GgmlType) -> Option<Packed32> {
        if cpu.level() != Level::AvxVnni {
            return None;
        }
        match ty {
            GgmlType::Q8_0 => Some(Packed32(Weights::Bytes)),
            GgmlType::Q4_0 => Some(Packed32(Weights::Table(&[-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7]))),
            GgmlType::Iq4Nl => Some(Packed32(Weights::Table(&KVALUES_IQ4NL))),
            GgmlType::Mxfp4 => Some(Packed32(Weights::Mxfp4)),
            _ => None,
        }
    }

    fn block_bytes(self) -> usize {
        match self.0 {
            Weights::Bytes => 34,
            Weights::Table(_) => 18,
            Weights::Mxfp4 => 17,
        }
    }

    /// Unpacks up to `PANEL` rows of `row_bytes` bytes each. What comes out for a missing row means nothing.
    pub fn pack(self, rows: &[u8], row_bytes: usize, panel: &mut [Panel]) {
        assert!(rows.len() <= PANEL * row_bytes && panel.len() * self.block_bytes() == row_bytes);
        for (half, rows) in rows.chunks(8 * row_bytes).enumerate() {
            // SAFETY: `new` saw that the processor has AVX2 and F16C, and each row holds a block per element of `panel`.
            unsafe {
                match self.0 {
                    Weights::Bytes => pack_half::<34>(rows, row_bytes, half, panel, |block| bytes(block)),
                    Weights::Table(table) => pack_half::<18>(rows, row_bytes, half, panel, |block| looked_up(table, block)),
                    Weights::Mxfp4 => pack_half::<17>(rows, row_bytes, half, panel, |block| mxfp4(block)),
                }
            }
        }
    }

    /// Fills `heads` with one for each block of `act`.
    pub fn heads(self, act: &[u8], heads: &mut Vec<Head>) {
        heads.clear();
        // SAFETY: `new` saw that the processor has the instructions, and a chunk is one block.
        heads.extend(act.chunks_exact(ACT_BLOCK).map(|block| unsafe { head(block.as_ptr()) }));
    }

    /// Multiplies four weight rows with one activation row, without a panel. Adds in the same order as `strip`, so that a
    /// token gets the same scores alone as among others.
    pub fn rows(self, rows: [&[u8]; 4], act: &[u8], heads: &[Head]) -> [f32; 4] {
        let blocks = act.len() / ACT_BLOCK;
        assert!(heads.len() == blocks && rows.iter().all(|row| row.len() == blocks * self.block_bytes()));
        let rows = rows.map(|row| row.as_ptr());
        // SAFETY: `new` saw that the processor has the instructions, and each row holds a block per element of `heads`.
        unsafe {
            match self.0 {
                Weights::Bytes => multiply_rows::<34>(rows, act, heads, |block| bytes(block)),
                Weights::Table(table) => multiply_rows::<18>(rows, act, heads, |block| looked_up(table, block)),
                Weights::Mxfp4 => multiply_rows::<17>(rows, act, heads, |block| mxfp4(block)),
            }
        }
    }

    /// Multiplies a panel with `out.len()` activation rows, `STRIP` at most, that lie in `act` one after the other.
    pub fn strip(self, panel: &[Panel], act: &[u8], heads: &[Head], out: &mut [[f32; PANEL]]) {
        let blocks = panel.len();
        assert!(out.len() <= STRIP && act.len() >= out.len() * blocks * ACT_BLOCK && heads.len() >= out.len() * blocks);
        let mut done = 0;
        while done < out.len() {
            let (act, heads, out) = (&act[done * blocks * ACT_BLOCK..], &heads[done * blocks..], &mut out[done..]);
            // SAFETY: `new` saw that the processor has the instructions, and `act` and `heads` hold a row per element of `out`.
            done += unsafe {
                match out.len() {
                    8.. => multiply::<8>(panel, act, heads, out),
                    4.. => multiply::<4>(panel, act, heads, out),
                    2.. => multiply::<2>(panel, act, heads, out),
                    _ => multiply::<1>(panel, act, heads, out),
                }
            };
        }
    }
}

/// The scale and the weights of a block of Q8_0.
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn bytes(block: *const u8) -> (f32, __m256i) {
    (half_at(block), _mm256_loadu_si256(block.add(2).cast()))
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn looked_up(table: &[i8; 16], block: *const u8) -> (f32, __m256i) {
    (half_at(block), nibbles(table, block.add(2)))
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn mxfp4(block: *const u8) -> (f32, __m256i) {
    (e8m0_half(*block), nibbles(&KVALUES_FP4, block.add(1)))
}

/// The 32 weights of 16 bytes: the low halves of the bytes are the first 16, the high halves the rest.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn nibbles(table: &[i8; 16], packed: *const u8) -> __m256i {
    let packed = _mm_loadu_si128(packed.cast());
    let places = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed), _mm256_set1_epi8(15));
    _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr().cast())), places)
}

/// Fills one half of the panels with up to 8 rows. `unpack` gives the scale and the weights of a block.
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn pack_half<const BLOCK: usize>(
    rows: &[u8],
    row_bytes: usize,
    half: usize,
    panel: &mut [Panel],
    unpack: impl Fn(*const u8) -> (f32, __m256i),
) {
    for (i, panel) in panel.iter_mut().enumerate() {
        let mut weights = [_mm256_setzero_si256(); 8];
        for (j, row) in rows.chunks_exact(row_bytes).enumerate() {
            let (scale, values) = unpack(row[i * BLOCK..][..BLOCK].as_ptr());
            panel.scales.0[half * 8 + j] = scale;
            weights[j] = _mm256_xor_si256(values, _mm256_set1_epi8(-128));
        }
        let groups = panel.weights.0.as_mut_ptr().cast::<__m256i>();
        for (k, group) in transpose(weights).into_iter().enumerate() {
            _mm256_store_si256(groups.add(k * 2 + half), group);
        }
    }
}

#[inline]
#[target_feature(enable = "avxvnni,avx2,f16c")]
unsafe fn head(block: *const u8) -> Head {
    let values = _mm256_loadu_si256(block.add(2).cast());
    let sums = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(-128), values);
    let sums = _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256::<1>(sums));
    let sums = _mm_add_epi32(sums, _mm_unpackhi_epi64(sums, sums));
    Head { scale: half_at(block), offset: -(_mm_cvtsi128_si32(sums) + _mm_extract_epi32::<1>(sums)) }
}

#[inline]
#[target_feature(enable = "avxvnni,avx2,fma,f16c")]
unsafe fn multiply_rows<const BLOCK: usize>(
    rows: [*const u8; 4],
    act: &[u8],
    heads: &[Head],
    unpack: impl Fn(*const u8) -> (f32, __m256i),
) -> [f32; 4] {
    // The processor follows a row but not the jump to the next four, so ask for those while these are computed.
    let ahead = 4 * BLOCK * heads.len();
    let mut total = _mm_setzero_ps();
    for (i, head) in heads.iter().enumerate() {
        let act = _mm256_loadu_si256(act.as_ptr().add(i * ACT_BLOCK + 2).cast());
        let mut scales = [0f32; 4];
        let mut sums = [_mm256_setzero_si256(); 4];
        for j in 0..4 {
            _mm_prefetch::<_MM_HINT_T0>(rows[j].wrapping_add(i * BLOCK + ahead).cast());
            let (scale, values) = unpack(rows[j].add(i * BLOCK));
            scales[j] = scale;
            sums[j] = _mm256_dpbusd_avx_epi32(sums[j], _mm256_xor_si256(values, _mm256_set1_epi8(-128)), act);
        }
        let sums = _mm256_hadd_epi32(_mm256_hadd_epi32(sums[0], sums[1]), _mm256_hadd_epi32(sums[2], sums[3]));
        let sums = _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256::<1>(sums));
        let sums = _mm_add_epi32(sums, _mm_set1_epi32(head.offset));
        let scales = _mm_mul_ps(_mm_setr_ps(scales[0], scales[1], scales[2], scales[3]), _mm_set1_ps(head.scale));
        total = _mm_fmadd_ps(_mm_cvtepi32_ps(sums), scales, total);
    }
    let mut out = [0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), total);
    out
}

/// Multiplies a panel with the first `T` activation rows and returns `T`.
#[target_feature(enable = "avxvnni,avx2,fma")]
unsafe fn multiply<const T: usize>(panel: &[Panel], act: &[u8], heads: &[Head], out: &mut [[f32; PANEL]]) -> usize {
    let row_bytes = panel.len() * ACT_BLOCK;
    for half in 0..2 {
        let mut totals = [_mm256_setzero_ps(); T];
        for (i, block) in panel.iter().enumerate() {
            let act = act.as_ptr().add(i * ACT_BLOCK + 2);
            let groups = block.weights.0.as_ptr().cast::<__m256i>();
            let mut sums: [__m256i; T] = std::array::from_fn(|t| _mm256_set1_epi32(heads.get_unchecked(t * panel.len() + i).offset));
            for k in 0..8 {
                let weights = _mm256_load_si256(groups.add(k * 2 + half));
                for (t, sum) in sums.iter_mut().enumerate() {
                    *sum = _mm256_dpbusd_avx_epi32(*sum, weights, _mm256_set1_epi32(four(act.add(t * row_bytes), k * 4)));
                }
            }
            let scales = _mm256_load_ps(block.scales.0.as_ptr().add(half * 8));
            for (t, total) in totals.iter_mut().enumerate() {
                let scale = _mm256_mul_ps(scales, _mm256_set1_ps(heads.get_unchecked(t * panel.len() + i).scale));
                *total = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums[t]), scale, *total);
            }
        }
        for (t, total) in totals.into_iter().enumerate() {
            _mm256_storeu_ps(out[t].as_mut_ptr().add(half * 8), total);
        }
    }
    T
}
