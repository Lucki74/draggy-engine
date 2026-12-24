//! Tensor element types, block layouts, dequantization and quantized dot products.
//!
//! Layouts and rounding follow ggml (MIT) so results match llama.cpp's CPU path:
//! legacy blocks pair with Q8_0 activations, K-quants pair with Q8_K activations.

use crate::iq_tables::*;
use half::{bf16, f16};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
    Tq1_0,
    Tq2_0,
    Mxfp4,
}

impl GgmlType {
    pub fn from_id(id: u32) -> Option<GgmlType> {
        use GgmlType::*;
        Some(match id {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            3 => Q4_1,
            6 => Q5_0,
            7 => Q5_1,
            8 => Q8_0,
            9 => Q8_1,
            10 => Q2K,
            11 => Q3K,
            12 => Q4K,
            13 => Q5K,
            14 => Q6K,
            15 => Q8K,
            16 => Iq2Xxs,
            17 => Iq2Xs,
            18 => Iq3Xxs,
            19 => Iq1S,
            20 => Iq4Nl,
            21 => Iq3S,
            22 => Iq2S,
            23 => Iq4Xs,
            24 => I8,
            25 => I16,
            26 => I32,
            27 => I64,
            28 => F64,
            29 => Iq1M,
            30 => Bf16,
            34 => Tq1_0,
            35 => Tq2_0,
            39 => Mxfp4,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        use GgmlType::*;
        match self {
            F32 => "F32",
            F16 => "F16",
            Q4_0 => "Q4_0",
            Q4_1 => "Q4_1",
            Q5_0 => "Q5_0",
            Q5_1 => "Q5_1",
            Q8_0 => "Q8_0",
            Q8_1 => "Q8_1",
            Q2K => "Q2_K",
            Q3K => "Q3_K",
            Q4K => "Q4_K",
            Q5K => "Q5_K",
            Q6K => "Q6_K",
            Q8K => "Q8_K",
            Iq2Xxs => "IQ2_XXS",
            Iq2Xs => "IQ2_XS",
            Iq3Xxs => "IQ3_XXS",
            Iq1S => "IQ1_S",
            Iq4Nl => "IQ4_NL",
            Iq3S => "IQ3_S",
            Iq2S => "IQ2_S",
            Iq4Xs => "IQ4_XS",
            I8 => "I8",
            I16 => "I16",
            I32 => "I32",
            I64 => "I64",
            F64 => "F64",
            Iq1M => "IQ1_M",
            Bf16 => "BF16",
            Tq1_0 => "TQ1_0",
            Tq2_0 => "TQ2_0",
            Mxfp4 => "MXFP4",
        }
    }

    pub fn block_size(self) -> usize {
        use GgmlType::*;
        match self {
            F32 | F16 | Bf16 | I8 | I16 | I32 | I64 | F64 => 1,
            Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q8_1 | Iq4Nl | Mxfp4 => 32,
            _ => 256,
        }
    }

    pub fn type_size(self) -> usize {
        use GgmlType::*;
        match self {
            F32 | I32 => 4,
            F16 | Bf16 | I16 => 2,
            I8 => 1,
            I64 | F64 => 8,
            Q4_0 | Iq4Nl => 18,
            Q4_1 => 20,
            Q5_0 => 22,
            Q5_1 => 24,
            Q8_0 => 34,
            Q8_1 => 40,
            Q2K => 84,
            Q3K => 110,
            Q4K => 144,
            Q5K => 176,
            Q6K => 210,
            Q8K => 292,
            Iq2Xxs => 66,
            Iq2Xs => 74,
            Iq3Xxs => 98,
            Iq1S => 50,
            Iq3S => 110,
            Iq2S => 82,
            Iq4Xs => 136,
            Iq1M => 56,
            Tq1_0 => 54,
            Tq2_0 => 66,
            Mxfp4 => 17,
        }
    }

    pub fn row_bytes(self, n: usize) -> usize {
        n / self.block_size() * self.type_size()
    }

    /// True when `dequantize_row` and `vec_dot` handle this type.
    pub fn supported(self) -> bool {
        use GgmlType::*;
        matches!(
            self,
            F32 | F16
                | Bf16
                | Q4_0
                | Q4_1
                | Q5_0
                | Q5_1
                | Q8_0
                | Q2K
                | Q3K
                | Q4K
                | Q5K
                | Q6K
                | Iq4Nl
                | Iq4Xs
                | Mxfp4
                | Iq2Xxs
                | Iq2Xs
                | Iq2S
                | Iq3Xxs
                | Iq3S
                | Iq1S
                | Iq1M
                | Tq1_0
                | Tq2_0
        )
    }
}

#[inline(always)]
fn h(b: &[u8]) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()
}

#[inline(always)]
fn rd_f32(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline(always)]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Dequantizes `dst.len()` elements (a whole number of blocks) from `src`.
/// Panics only on a length mismatch, which callers establish from tensor shapes.
pub fn dequantize_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) {
    use GgmlType::*;
    let n = dst.len();
    assert!(n % ty.block_size() == 0 && src.len() >= ty.row_bytes(n));
    match ty {
        F32 => {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = rd_f32(&src[i * 4..]);
            }
        }
        F16 => {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = h(&src[i * 2..]);
            }
        }
        Bf16 => {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = bf16::from_bits(u16::from_le_bytes([src[i * 2], src[i * 2 + 1]])).to_f32();
            }
        }
        Q4_0 => {
            for (b, y) in src.chunks_exact(18).zip(dst.chunks_exact_mut(32)) {
                let d = h(b);
                for j in 0..16 {
                    y[j] = ((b[2 + j] & 0xF) as i32 - 8) as f32 * d;
                    y[j + 16] = ((b[2 + j] >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        Q4_1 => {
            for (b, y) in src.chunks_exact(20).zip(dst.chunks_exact_mut(32)) {
                let (d, m) = (h(b), h(&b[2..]));
                for j in 0..16 {
                    y[j] = (b[4 + j] & 0xF) as f32 * d + m;
                    y[j + 16] = (b[4 + j] >> 4) as f32 * d + m;
                }
            }
        }
        Q5_0 => {
            for (b, y) in src.chunks_exact(22).zip(dst.chunks_exact_mut(32)) {
                let d = h(b);
                let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
                for j in 0..16 {
                    let x0 = ((b[6 + j] & 0xF) as u32 | (((qh >> j) & 1) << 4)) as i32 - 16;
                    let x1 = ((b[6 + j] >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4)) as i32 - 16;
                    y[j] = x0 as f32 * d;
                    y[j + 16] = x1 as f32 * d;
                }
            }
        }
        Q5_1 => {
            for (b, y) in src.chunks_exact(24).zip(dst.chunks_exact_mut(32)) {
                let (d, m) = (h(b), h(&b[2..]));
                let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                for j in 0..16 {
                    let x0 = (b[8 + j] & 0xF) as u32 | (((qh >> j) & 1) << 4);
                    let x1 = (b[8 + j] >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4);
                    y[j] = x0 as f32 * d + m;
                    y[j + 16] = x1 as f32 * d + m;
                }
            }
        }
        Q8_0 => {
            for (b, y) in src.chunks_exact(34).zip(dst.chunks_exact_mut(32)) {
                let d = h(b);
                for j in 0..32 {
                    y[j] = (b[2 + j] as i8) as f32 * d;
                }
            }
        }
        Q2K => {
            for (b, y) in src.chunks_exact(84).zip(dst.chunks_exact_mut(256)) {
                let (sc, q) = (&b[0..16], &b[16..80]);
                let (d, dmin) = (h(&b[80..]), h(&b[82..]));
                let (mut is, mut yi) = (0, 0);
                for n in (0..256).step_by(128) {
                    let qq = &q[n / 4..];
                    let mut shift = 0;
                    for _ in 0..4 {
                        for half in 0..2 {
                            let s = sc[is];
                            is += 1;
                            let (dl, ml) = (d * (s & 0xF) as f32, dmin * (s >> 4) as f32);
                            for l in 0..16 {
                                y[yi] = dl * ((qq[half * 16 + l] >> shift) & 3) as f32 - ml;
                                yi += 1;
                            }
                        }
                        shift += 2;
                    }
                }
            }
        }
        Q3K => {
            for (b, y) in src.chunks_exact(110).zip(dst.chunks_exact_mut(256)) {
                let (hm, q, raw) = (&b[0..32], &b[32..96], &b[96..108]);
                let d_all = h(&b[108..]);
                let mut aux = [0u32; 4];
                for i in 0..3 {
                    aux[i] = u32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
                }
                let (k1, k2) = (0x03030303u32, 0x0f0f0f0fu32);
                let tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4);
                aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
                aux[0] = (aux[0] & k2) | ((tmp & k1) << 4);
                aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4);
                let mut scales = [0i8; 16];
                for i in 0..4 {
                    for k in 0..4 {
                        scales[i * 4 + k] = (aux[i] >> (8 * k)) as u8 as i8;
                    }
                }
                let (mut is, mut yi, mut m) = (0, 0, 1u8);
                for n in (0..256).step_by(128) {
                    let qq = &q[n / 4..];
                    let mut shift = 0;
                    for _ in 0..4 {
                        for half in 0..2 {
                            let dl = d_all * (scales[is] as i32 - 32) as f32;
                            is += 1;
                            for l in 0..16 {
                                let lo = ((qq[half * 16 + l] >> shift) & 3) as i32;
                                let sub = if hm[half * 16 + l] & m != 0 { 0 } else { 4 };
                                y[yi] = dl * (lo - sub) as f32;
                                yi += 1;
                            }
                        }
                        shift += 2;
                        m <<= 1;
                    }
                }
            }
        }
        Q4K => {
            for (b, y) in src.chunks_exact(144).zip(dst.chunks_exact_mut(256)) {
                let (d, dmin) = (h(b), h(&b[2..]));
                let (sc, q) = (&b[4..16], &b[16..144]);
                for c in 0..4 {
                    let (s1, m1) = scale_min_k4(c * 2, sc);
                    let (s2, m2) = scale_min_k4(c * 2 + 1, sc);
                    let (d1, mm1, d2, mm2) = (d * s1 as f32, dmin * m1 as f32, d * s2 as f32, dmin * m2 as f32);
                    for l in 0..32 {
                        y[c * 64 + l] = d1 * (q[c * 32 + l] & 0xF) as f32 - mm1;
                        y[c * 64 + 32 + l] = d2 * (q[c * 32 + l] >> 4) as f32 - mm2;
                    }
                }
            }
        }
        Q5K => {
            for (b, y) in src.chunks_exact(176).zip(dst.chunks_exact_mut(256)) {
                let (d, dmin) = (h(b), h(&b[2..]));
                let (sc, qh, ql) = (&b[4..16], &b[16..48], &b[48..176]);
                let (mut u1, mut u2) = (1u8, 2u8);
                for c in 0..4 {
                    let (s1, m1) = scale_min_k4(c * 2, sc);
                    let (s2, m2) = scale_min_k4(c * 2 + 1, sc);
                    let (d1, mm1, d2, mm2) = (d * s1 as f32, dmin * m1 as f32, d * s2 as f32, dmin * m2 as f32);
                    for l in 0..32 {
                        let a = (ql[c * 32 + l] & 0xF) as u32 + if qh[l] & u1 != 0 { 16 } else { 0 };
                        let bq = (ql[c * 32 + l] >> 4) as u32 + if qh[l] & u2 != 0 { 16 } else { 0 };
                        y[c * 64 + l] = d1 * a as f32 - mm1;
                        y[c * 64 + 32 + l] = d2 * bq as f32 - mm2;
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        Q6K => {
            for (b, y) in src.chunks_exact(210).zip(dst.chunks_exact_mut(256)) {
                let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
                let d = h(&b[208..]);
                for half in 0..2 {
                    let (ql, qh, sc, y) = (&ql[half * 64..], &qh[half * 32..], &sc[half * 8..], &mut y[half * 128..]);
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        Iq4Nl => {
            for (b, y) in src.chunks_exact(18).zip(dst.chunks_exact_mut(32)) {
                let d = h(b);
                for j in 0..16 {
                    y[j] = d * KV_IQ4NL[(b[2 + j] & 0xF) as usize] as f32;
                    y[j + 16] = d * KV_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
                }
            }
        }
        Iq4Xs => {
            for (b, y) in src.chunks_exact(136).zip(dst.chunks_exact_mut(256)) {
                let d = h(b);
                let sh = u16::from_le_bytes([b[2], b[3]]);
                let (sl, qs) = (&b[4..8], &b[8..136]);
                for ib in 0..8 {
                    let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    for j in 0..16 {
                        y[ib * 32 + j] = dl * KV_IQ4NL[(qs[ib * 16 + j] & 0xF) as usize] as f32;
                        y[ib * 32 + j + 16] = dl * KV_IQ4NL[(qs[ib * 16 + j] >> 4) as usize] as f32;
                    }
                }
            }
        }
        Mxfp4 => {
            for (b, y) in src.chunks_exact(17).zip(dst.chunks_exact_mut(32)) {
                let d = e8m0_half(b[0]);
                for j in 0..16 {
                    y[j] = KV_MXFP4[(b[1 + j] & 0xF) as usize] as f32 * d;
                    y[j + 16] = KV_MXFP4[(b[1 + j] >> 4) as usize] as f32 * d;
                }
            }
        }
        Iq2Xxs => {
            for (b, y) in src.chunks_exact(66).zip(dst.chunks_exact_mut(256)) {
                let d = h(b);
                for ib in 0..8 {
                    let q = &b[2 + ib * 8..];
                    let aux = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
                    let db = d * (0.5 + (aux >> 28) as f32) * 0.25;
                    for l in 0..4 {
                        let grid = IQ2XXS_GRID[q[l] as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            y[ib * 32 + l * 8 + j] = db * grid[j] as f32 * sign(signs, j);
                        }
                    }
                }
            }
        }
        Iq2Xs => {
            for (b, y) in src.chunks_exact(74).zip(dst.chunks_exact_mut(256)) {
                let d = h(b);
                let (qs, sc) = (&b[2..66], &b[66..74]);
                for ib in 0..8 {
                    let db = [d * (0.5 + (sc[ib] & 0xF) as f32) * 0.25, d * (0.5 + (sc[ib] >> 4) as f32) * 0.25];
                    for l in 0..4 {
                        let v = u16::from_le_bytes([qs[(4 * ib + l) * 2], qs[(4 * ib + l) * 2 + 1]]);
                        let grid = IQ2XS_GRID[(v & 511) as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[(v >> 9) as usize];
                        for j in 0..8 {
                            y[ib * 32 + l * 8 + j] = db[l / 2] * grid[j] as f32 * sign(signs, j);
                        }
                    }
                }
            }
        }
        Iq2S => {
            for (b, y) in src.chunks_exact(82).zip(dst.chunks_exact_mut(256)) {
                let d = h(b);
                let (qs, qh, sc) = (&b[2..34], &b[66..74], &b[74..82]);
                let signs = &b[34..66];
                for ib in 0..8 {
                    let db = [d * (0.5 + (sc[ib] & 0xF) as f32) * 0.25, d * (0.5 + (sc[ib] >> 4) as f32) * 0.25];
                    for l in 0..4 {
                        let idx = qs[ib * 4 + l] as usize | ((((qh[ib] as u32) << (8 - 2 * l)) & 0x300) as usize);
                        let grid = IQ2S_GRID[idx].to_le_bytes();
                        let sg = signs[ib * 4 + l];
                        for j in 0..8 {
                            y[ib * 32 + l * 8 + j] = db[l / 2] * grid[j] as f32 * sign(sg, j);
                        }
                    }
                }
            }
        }
        Iq3Xxs => {
            for (b, y) in src.chunks_exact(98).zip(dst.chunks_exact_mut(256)) {
                let d = h(b);
                let (qs, ss) = (&b[2..66], &b[66..98]);
                for ib in 0..8 {
                    let aux = u32::from_le_bytes([ss[ib * 4], ss[ib * 4 + 1], ss[ib * 4 + 2], ss[ib * 4 + 3]]);
                    let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                    for l in 0..4 {
                        let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                        let g1 = IQ3XXS_GRID[qs[ib * 8 + 2 * l] as usize].to_le_bytes();
                        let g2 = IQ3XXS_GRID[qs[ib * 8 + 2 * l + 1] as usize].to_le_bytes();
                        for j in 0..4 {
                            y[ib * 32 + l * 8 + j] = db * g1[j] as f32 * sign(signs, j);
                            y[ib * 32 + l * 8 + j + 4] = db * g2[j] as f32 * sign(signs, j + 4);
                        }
                    }
                }
            }
        }
        Iq3S => {
            for (b, y) in src.chunks_exact(110).zip(dst.chunks_exact_mut(256)) {
                let d = h(b);
                let (qs, qh, signs, sc) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
                for ib in (0..8).step_by(2) {
                    let db = [d * (1 + 2 * (sc[ib / 2] & 0xF) as i32) as f32, d * (1 + 2 * (sc[ib / 2] >> 4) as i32) as f32];
                    for (half, dbh) in db.iter().enumerate() {
                        let ibh = ib + half;
                        for l in 0..4 {
                            let i1 = qs[ibh * 8 + 2 * l] as usize | ((((qh[ibh] as u32) << (8 - 2 * l)) & 256) as usize);
                            let i2 = qs[ibh * 8 + 2 * l + 1] as usize | ((((qh[ibh] as u32) << (7 - 2 * l)) & 256) as usize);
                            let (g1, g2) = (IQ3S_GRID[i1].to_le_bytes(), IQ3S_GRID[i2].to_le_bytes());
                            let sg = signs[ibh * 4 + l];
                            for j in 0..4 {
                                y[ibh * 32 + l * 8 + j] = dbh * g1[j] as f32 * sign(sg, j);
                                y[ibh * 32 + l * 8 + j + 4] = dbh * g2[j] as f32 * sign(sg, j + 4);
                            }
                        }
                    }
                }
            }
        }
        Iq1S => {
            for (b, y) in src.chunks_exact(50).zip(dst.chunks_exact_mut(256)) {
                let d = h(b);
                let (qs, qh) = (&b[2..34], &b[34..50]);
                for ib in 0..8 {
                    let qhv = u16::from_le_bytes([qh[ib * 2], qh[ib * 2 + 1]]);
                    let dl = d * (2 * ((qhv >> 12) & 7) as i32 + 1) as f32;
                    let delta = if qhv & 0x8000 != 0 { -IQ1_DELTA } else { IQ1_DELTA };
                    for l in 0..4 {
                        let idx = qs[ib * 4 + l] as usize | ((((qhv >> (3 * l)) & 7) as usize) << 8);
                        let grid = IQ1S_GRID[idx].to_le_bytes();
                        for j in 0..8 {
                            y[ib * 32 + l * 8 + j] = dl * (grid[j] as i8 as f32 + delta);
                        }
                    }
                }
            }
        }
        Iq1M => {
            for (b, y) in src.chunks_exact(56).zip(dst.chunks_exact_mut(256)) {
                let (qs, qh, scb) = (&b[0..32], &b[32..48], &b[48..56]);
                let sc: [u16; 4] = std::array::from_fn(|i| u16::from_le_bytes([scb[i * 2], scb[i * 2 + 1]]));
                let bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
                let d = f16::from_bits(bits).to_f32();
                for ib in 0..8 {
                    let s = sc[ib / 2] >> (6 * (ib % 2));
                    let dl = [d * (2 * (s & 7) as i32 + 1) as f32, d * (2 * ((s >> 3) & 7) as i32 + 1) as f32];
                    let (h0, h1) = (qh[ib * 2] as usize, qh[ib * 2 + 1] as usize);
                    let idx = [
                        qs[ib * 4] as usize | ((h0 << 8) & 0x700),
                        qs[ib * 4 + 1] as usize | ((h0 << 4) & 0x700),
                        qs[ib * 4 + 2] as usize | ((h1 << 8) & 0x700),
                        qs[ib * 4 + 3] as usize | ((h1 << 4) & 0x700),
                    ];
                    let dm = |bit: bool| if bit { -IQ1_DELTA } else { IQ1_DELTA };
                    let delta = [dm(h0 & 0x08 != 0), dm(h0 & 0x80 != 0), dm(h1 & 0x08 != 0), dm(h1 & 0x80 != 0)];
                    for l in 0..4 {
                        let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                        for j in 0..8 {
                            y[ib * 32 + l * 8 + j] = dl[l / 2] * (grid[j] as i8 as f32 + delta[l]);
                        }
                    }
                }
            }
        }
        Tq2_0 => {
            for (b, y) in src.chunks_exact(66).zip(dst.chunks_exact_mut(256)) {
                let d = h(&b[64..]);
                let mut o = 0;
                for j in (0..64).step_by(32) {
                    for l in 0..4 {
                        for k in 0..32 {
                            y[o] = (((b[j + k] >> (l * 2)) & 3) as i32 - 1) as f32 * d;
                            o += 1;
                        }
                    }
                }
            }
        }
        Tq1_0 => {
            const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
            let tern = |q: u8, n: usize| -> f32 { ((((q.wrapping_mul(POW3[n])) as u16 * 3) >> 8) as i32 - 1) as f32 };
            for (b, y) in src.chunks_exact(54).zip(dst.chunks_exact_mut(256)) {
                let (qs, qh, d) = (&b[0..48], &b[48..52], h(&b[52..]));
                let mut o = 0;
                for (start, width) in [(0usize, 32usize), (32, 16)] {
                    for n in 0..5 {
                        for m in 0..width {
                            y[o] = tern(qs[start + m], n) * d;
                            o += 1;
                        }
                    }
                }
                for n in 0..4 {
                    for &q in qh {
                        y[o] = tern(q, n) * d;
                        o += 1;
                    }
                }
            }
        }
        _ => panic!("dequantize_row: unsupported type {}", ty.name()),
    }
}

const IQ1_DELTA: f32 = 0.125;

/// -1.0 when bit `j` of the sign byte is set, else 1.0.
#[inline(always)]
fn sign(bits: u8, j: usize) -> f32 {
    if bits & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

// KVALUES_IQ4NL is the non-linear 4-bit codebook shared by IQ4_NL and IQ4_XS.
// KVALUES_FP4 holds doubled E2M1 values; `e8m0_half` compensates.
const KV_IQ4NL: [i8; 16] = KVALUES_IQ4NL;
const KV_MXFP4: [i8; 16] = KVALUES_FP4;

/// 2^(e-128) as an f32, the E8M0 scale halved (matches ggml's GGML_E8M0_TO_FP32_HALF).
fn e8m0_half(e: u8) -> f32 {
    let bits: u32 = if e < 2 { 0x0020_0000u32 << e } else { ((e as u32) - 1) << 23 };
    f32::from_bits(bits)
}

/// Activation encoding paired with a weight type for the integer dot product.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActFmt {
    F32,
    Q8_0,
    Q8K,
}

pub fn act_format(ty: GgmlType) -> ActFmt {
    use GgmlType::*;
    match ty {
        Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Iq4Nl | Mxfp4 => ActFmt::Q8_0,
        Q2K | Q3K | Q4K | Q5K | Q6K | Iq4Xs | Iq2Xxs | Iq2Xs | Iq2S | Iq3Xxs | Iq3S | Iq1S | Iq1M | Tq1_0 | Tq2_0 => ActFmt::Q8K,
        _ => ActFmt::F32,
    }
}

impl ActFmt {
    /// Bytes needed to hold one activation row of `n` elements.
    pub fn row_bytes(self, n: usize) -> usize {
        match self {
            ActFmt::F32 => n * 4,
            ActFmt::Q8_0 => n / 32 * 34,
            ActFmt::Q8K => n / 256 * 292,
        }
    }
}

/// Encodes one activation row into `out` (`out.len() == fmt.row_bytes(x.len())`).
pub fn quantize_act(fmt: ActFmt, x: &[f32], out: &mut [u8]) {
    match fmt {
        ActFmt::F32 => {
            for (i, v) in x.iter().enumerate() {
                out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        ActFmt::Q8_0 => {
            for (xb, ob) in x.chunks_exact(32).zip(out.chunks_exact_mut(34)) {
                let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                // The factor and the rounding of ggml's x86 code. Where a value falls between two steps, others give another
                // step, and in a model with many layers that adds up.
                let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
                ob[0..2].copy_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
                for (j, v) in xb.iter().enumerate() {
                    ob[2 + j] = (v * id).round_ties_even() as i8 as u8;
                }
            }
        }
        ActFmt::Q8K => {
            for (xb, ob) in x.chunks_exact(256).zip(out.chunks_exact_mut(292)) {
                let (mut max, mut amax) = (0f32, 0f32);
                for v in xb {
                    if v.abs() > amax {
                        amax = v.abs();
                        max = *v;
                    }
                }
                if amax == 0.0 {
                    ob.fill(0);
                    continue;
                }
                let iscale = -127.0 / max;
                ob[0..4].copy_from_slice(&(1.0 / iscale).to_le_bytes());
                let mut bsums = [0i16; 16];
                for (j, v) in xb.iter().enumerate() {
                    let q = ((iscale * v).round_ties_even() as i32).min(127) as i8;
                    ob[4 + j] = q as u8;
                    bsums[j / 16] += q as i16;
                }
                for (j, s) in bsums.iter().enumerate() {
                    ob[260 + j * 2..262 + j * 2].copy_from_slice(&s.to_le_bytes());
                }
            }
        }
    }
}

/// Dot product of one weight row (`n` elements) with an encoded activation row.
/// `act` must come from `quantize_act(act_format(ty), ..)`.
pub fn vec_dot(ty: GgmlType, w: &[u8], act: &[u8], n: usize) -> f32 {
    use GgmlType::*;
    match ty {
        F32 => {
            let mut s = 0f32;
            for i in 0..n {
                s += rd_f32(&w[i * 4..]) * rd_f32(&act[i * 4..]);
            }
            s
        }
        F16 => crate::simd::dot_f16_f32(w, act, n),
        Bf16 => {
            let mut s = 0f32;
            for i in 0..n {
                s += bf16::from_bits(u16::from_le_bytes([w[i * 2], w[i * 2 + 1]])).to_f32() * rd_f32(&act[i * 4..]);
            }
            s
        }
        Q8_0 => crate::simd::dot_q8_0_q8_0(w, act, n),
        Q4_0 => {
            let mut s = 0f32;
            for (wb, ab) in w.chunks_exact(18).zip(act.chunks_exact(34)).take(n / 32) {
                let mut sumi = 0i32;
                for j in 0..16 {
                    sumi += ((wb[2 + j] & 0xF) as i32 - 8) * (ab[2 + j] as i8 as i32);
                    sumi += ((wb[2 + j] >> 4) as i32 - 8) * (ab[18 + j] as i8 as i32);
                }
                s += sumi as f32 * h(wb) * h(ab);
            }
            s
        }
        Q5_0 => {
            let mut s = 0f32;
            for (wb, ab) in w.chunks_exact(22).zip(act.chunks_exact(34)).take(n / 32) {
                let qh = u32::from_le_bytes([wb[2], wb[3], wb[4], wb[5]]);
                let mut sumi = 0i32;
                for j in 0..16 {
                    let x0 = ((wb[6 + j] & 0xF) as u32 | (((qh >> j) & 1) << 4)) as i32 - 16;
                    let x1 = ((wb[6 + j] >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4)) as i32 - 16;
                    sumi += x0 * (ab[2 + j] as i8 as i32) + x1 * (ab[18 + j] as i8 as i32);
                }
                s += sumi as f32 * h(wb) * h(ab);
            }
            s
        }
        Q4K => {
            let mut s = 0f32;
            for (wb, ab) in w.chunks_exact(144).zip(act.chunks_exact(292)).take(n / 256) {
                let (d, dmin) = (h(wb), h(&wb[2..]));
                let (sc, q) = (&wb[4..16], &wb[16..144]);
                let dy = rd_f32(ab);
                let qs = &ab[4..260];
                let bs = |i: usize| i16::from_le_bytes([ab[260 + i * 2], ab[261 + i * 2]]) as i32;
                let (mut sumi, mut summs) = (0i32, 0i32);
                for c in 0..4 {
                    let (s1, m1) = scale_min_k4(c * 2, sc);
                    let (s2, m2) = scale_min_k4(c * 2 + 1, sc);
                    let (mut lo, mut hi) = (0i32, 0i32);
                    for l in 0..32 {
                        lo += (q[c * 32 + l] & 0xF) as i32 * (qs[c * 64 + l] as i8 as i32);
                        hi += (q[c * 32 + l] >> 4) as i32 * (qs[c * 64 + 32 + l] as i8 as i32);
                    }
                    sumi += lo * s1 as i32 + hi * s2 as i32;
                    summs += (bs(c * 4) + bs(c * 4 + 1)) * m1 as i32 + (bs(c * 4 + 2) + bs(c * 4 + 3)) * m2 as i32;
                }
                s += dy * d * sumi as f32 - dy * dmin * summs as f32;
            }
            s
        }
        Q5K => {
            let mut s = 0f32;
            for (wb, ab) in w.chunks_exact(176).zip(act.chunks_exact(292)).take(n / 256) {
                let (d, dmin) = (h(wb), h(&wb[2..]));
                let (sc, qh, ql) = (&wb[4..16], &wb[16..48], &wb[48..176]);
                let dy = rd_f32(ab);
                let qs = &ab[4..260];
                let bs = |i: usize| i16::from_le_bytes([ab[260 + i * 2], ab[261 + i * 2]]) as i32;
                let (mut sumi, mut summs) = (0i32, 0i32);
                let (mut u1, mut u2) = (1u8, 2u8);
                for c in 0..4 {
                    let (s1, m1) = scale_min_k4(c * 2, sc);
                    let (s2, m2) = scale_min_k4(c * 2 + 1, sc);
                    let (mut lo, mut hi) = (0i32, 0i32);
                    for l in 0..32 {
                        let a = (ql[c * 32 + l] & 0xF) as i32 + if qh[l] & u1 != 0 { 16 } else { 0 };
                        let b = (ql[c * 32 + l] >> 4) as i32 + if qh[l] & u2 != 0 { 16 } else { 0 };
                        lo += a * (qs[c * 64 + l] as i8 as i32);
                        hi += b * (qs[c * 64 + 32 + l] as i8 as i32);
                    }
                    sumi += lo * s1 as i32 + hi * s2 as i32;
                    summs += (bs(c * 4) + bs(c * 4 + 1)) * m1 as i32 + (bs(c * 4 + 2) + bs(c * 4 + 3)) * m2 as i32;
                    u1 <<= 2;
                    u2 <<= 2;
                }
                s += dy * d * sumi as f32 - dy * dmin * summs as f32;
            }
            s
        }
        Q6K => {
            let mut s = 0f32;
            for (wb, ab) in w.chunks_exact(210).zip(act.chunks_exact(292)).take(n / 256) {
                let (ql, qh, sc) = (&wb[0..128], &wb[128..192], &wb[192..208]);
                let d = h(&wb[208..]);
                let dy = rd_f32(ab);
                let qs = &ab[4..260];
                let mut sumi = 0i32;
                for half in 0..2 {
                    let (ql, qh, sc, qs) = (&ql[half * 64..], &qh[half * 32..], &sc[half * 8..], &qs[half * 128..]);
                    let mut acc = [0i32; 4];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        acc[0] += (sc[is] as i8 as i32) * q1 * (qs[l] as i8 as i32);
                        acc[1] += (sc[is + 2] as i8 as i32) * q2 * (qs[l + 32] as i8 as i32);
                        acc[2] += (sc[is + 4] as i8 as i32) * q3 * (qs[l + 64] as i8 as i32);
                        acc[3] += (sc[is + 6] as i8 as i32) * q4 * (qs[l + 96] as i8 as i32);
                    }
                    sumi += acc.iter().sum::<i32>();
                }
                s += d * dy * sumi as f32;
            }
            s
        }
        // Remaining types: dequantize one block at a time against the quantized activation.
        _ => {
            let (bs, tsz) = (ty.block_size(), ty.type_size());
            let mut tmp = [0f32; 256];
            let mut s = 0f32;
            for (i, wb) in w.chunks_exact(tsz).take(n / bs).enumerate() {
                let t = &mut tmp[..bs];
                dequantize_row(ty, wb, t);
                match act_format(ty) {
                    ActFmt::F32 => s += t.iter().enumerate().map(|(j, v)| v * rd_f32(&act[(i * bs + j) * 4..])).sum::<f32>(),
                    ActFmt::Q8_0 => {
                        for (k, tt) in t.chunks_exact(32).enumerate() {
                            let b = &act[(i * bs / 32 + k) * 34..];
                            s += tt.iter().zip(&b[2..34]).map(|(w, q)| w * (*q as i8) as f32).sum::<f32>() * h(b);
                        }
                    }
                    ActFmt::Q8K => {
                        let b = &act[i * 292..];
                        s += t.iter().zip(&b[4..260]).map(|(w, q)| w * (*q as i8) as f32).sum::<f32>() * rd_f32(b);
                    }
                }
            }
            s
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_sizes_match_ggml() {
        assert_eq!(GgmlType::Q4_0.type_size(), 18);
        assert_eq!(GgmlType::Q8_0.type_size(), 34);
        assert_eq!(GgmlType::Q4K.type_size(), 144);
        assert_eq!(GgmlType::Q5K.type_size(), 176);
        assert_eq!(GgmlType::Q6K.type_size(), 210);
        assert_eq!(GgmlType::Iq4Nl.type_size(), 18);
        assert_eq!(GgmlType::Mxfp4.type_size(), 17);
    }

    #[test]
    fn mxfp4_known_values() {
        // e=128 gives scale 2^1, halved to 1.0 against the doubled codebook; code 7 is 12
        let mut blk = [0u8; 17];
        blk[0] = 128;
        blk[1] = 0x97; // low nibble 7 (+12), high nibble 9 (-1)
        let mut y = [0f32; 32];
        dequantize_row(GgmlType::Mxfp4, &blk, &mut y);
        assert_eq!(y[0], 12.0);
        assert_eq!(y[16], -1.0);
        assert_eq!(e8m0_half(0), 2f32.powi(-128));
        assert_eq!(e8m0_half(1), 2f32.powi(-127));
    }

    #[test]
    fn iq4_nl_known_values() {
        let mut blk = [0u8; 18];
        blk[0..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        blk[2] = 0xF0; // low 0 -> -127, high 15 -> 113
        let mut y = [0f32; 32];
        dequantize_row(GgmlType::Iq4Nl, &blk, &mut y);
        assert_eq!(y[0], -63.5);
        assert_eq!(y[16], 56.5);
    }

    #[test]
    fn q8_0_roundtrip() {
        let x: Vec<f32> = (0..64).map(|i| (i as f32 - 20.0) * 0.37).collect();
        let mut enc = vec![0u8; ActFmt::Q8_0.row_bytes(64)];
        quantize_act(ActFmt::Q8_0, &x, &mut enc);
        let mut back = vec![0f32; 64];
        dequantize_row(GgmlType::Q8_0, &enc, &mut back);
        for (a, b) in x.iter().zip(&back) {
            assert!((a - b).abs() < 0.1, "{a} {b}");
        }
    }

    /// Recorded from ggml's `quantize_row_q8_0` for x86.
    #[test]
    fn q8_0_rounds_halves_like_ggml() {
        // The largest value of a row, others that fall between two steps, and the steps that ggml picks.
        let cases: [(&[f32], &[i8]); 4] = [
            (&[127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5], &[127, 0, 2, 2, 0, -2, -2]),
            (&[9.75, -4.875], &[127, -64]),
            (&[3.625, -1.8125], &[127, -63]),
            (&[22.625, 11.3125], &[127, 64]),
        ];
        for (values, want) in cases {
            let mut x = [0f32; 32];
            x[..values.len()].copy_from_slice(values);
            let mut enc = [0u8; 34];
            quantize_act(ActFmt::Q8_0, &x, &mut enc);
            let got: Vec<i8> = enc[2..2 + want.len()].iter().map(|b| *b as i8).collect();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn q8k_roundtrip_dot() {
        let x: Vec<f32> = (0..256).map(|i| ((i * 7 % 31) as f32 - 15.0) * 0.21).collect();
        let mut enc = vec![0u8; ActFmt::Q8K.row_bytes(256)];
        quantize_act(ActFmt::Q8K, &x, &mut enc);
        let d = rd_f32(&enc);
        for (j, v) in x.iter().enumerate() {
            let q = enc[4 + j] as i8 as f32 * d;
            assert!((q - v).abs() <= d.abs() * 0.51 + 1e-6);
        }
    }

    #[test]
    fn dot_matches_dequant_for_every_supported_type() {
        // random-ish block bytes; compare vec_dot against dequantize then f32 dot.
        use GgmlType::*;
        let mut seed = 12345u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for ty in [Q4_0, Q5_0, Q8_0, Q4K, Q5K, Q6K, Q2K, Q3K, Q4_1, Q5_1, Iq4Nl, Iq4Xs, Mxfp4] {
            let n = 512;
            let mut w = vec![0u8; ty.row_bytes(n)];
            for b in w.iter_mut() {
                *b = rnd();
            }
            // keep f16 scales finite and small
            for blk in w.chunks_exact_mut(ty.type_size()) {
                let scale_at: Vec<usize> = match ty {
                    Q4_0 | Q5_0 | Q8_0 | Iq4Nl | Iq4Xs => vec![0],
                    Mxfp4 => {
                        blk[0] = 126;
                        vec![]
                    }
                    Q4_1 | Q5_1 => vec![0, 2],
                    Q4K | Q5K => vec![0, 2],
                    Q2K => vec![80, 82],
                    Q3K => vec![108],
                    Q6K => vec![208],
                    _ => vec![],
                };
                for o in scale_at {
                    blk[o..o + 2].copy_from_slice(&f16::from_f32(0.01).to_bits().to_le_bytes());
                }
            }
            let x: Vec<f32> = (0..n).map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.3).collect();
            let fmt = act_format(ty);
            let mut enc = vec![0u8; fmt.row_bytes(n)];
            quantize_act(fmt, &x, &mut enc);
            let mut wf = vec![0f32; n];
            dequantize_row(ty, &w, &mut wf);
            // reference: dequantized weights times dequantized activations
            let mut xq = vec![0f32; n];
            match fmt {
                ActFmt::Q8_0 => dequantize_row(Q8_0, &enc, &mut xq),
                ActFmt::Q8K => {
                    for (b, o) in enc.chunks_exact(292).zip(xq.chunks_exact_mut(256)) {
                        let d = rd_f32(b);
                        for j in 0..256 {
                            o[j] = b[4 + j] as i8 as f32 * d;
                        }
                    }
                }
                ActFmt::F32 => xq.copy_from_slice(&x),
            }
            let want: f32 = wf.iter().zip(&xq).map(|(a, b)| a * b).sum();
            let got = vec_dot(ty, &w, &enc, n);
            let tol = 1e-3 * want.abs().max(1.0);
            assert!((got - want).abs() <= tol, "{}: got {got} want {want}", ty.name());
        }
    }
}
