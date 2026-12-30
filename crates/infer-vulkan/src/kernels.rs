//! WGSL block-dot bodies, one per supported weight type. Layouts follow ggml.

use infer_core::quant::GgmlType;

#[path = "../../infer-core/src/iq_tables.rs"]
#[allow(dead_code)]
#[rustfmt::skip]
mod iq_tables;

pub struct Kernel {
    /// Bytes per block.
    pub bs: usize,
    /// Elements per block.
    pub be: usize,
    /// True when the shader reads the shared IQ lookup table bound at `@group(0) @binding(4)`.
    pub uses_lut: bool,
    pub body: &'static str,
}

const LUT_KSIGNS_WORDS: usize = 32; // 128 bytes
const LUT_IQ2XXS_OFF: usize = LUT_KSIGNS_WORDS; // 32 (512 words)
const LUT_IQ2XS_OFF: usize = LUT_IQ2XXS_OFF + 512; // 544 (1024 words)
const LUT_IQ2S_OFF: usize = LUT_IQ2XS_OFF + 1024; // 1568 (2048 words)
const LUT_IQ3XXS_OFF: usize = LUT_IQ2S_OFF + 2048; // 3616 (256 words)
const LUT_IQ3S_OFF: usize = LUT_IQ3XXS_OFF + 256; // 3872 (512 words)
const LUT_IQ1S_OFF: usize = LUT_IQ3S_OFF + 512; // 4384 (4096 words)
const LUT_TOTAL_WORDS: usize = LUT_IQ1S_OFF + 4096; // 8480 words = 33,920 bytes

/// Packs all IQ grid and sign tables into a single little-endian `u32` buffer for `@binding(4)`.
pub fn lut_bytes() -> Vec<u8> {
    let mut words = vec![0u32; LUT_TOTAL_WORDS];
    for (i, chunk) in iq_tables::KSIGNS_IQ2XS.chunks_exact(4).enumerate() {
        words[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    for (i, &v) in iq_tables::IQ2XXS_GRID.iter().enumerate() {
        words[LUT_IQ2XXS_OFF + i * 2] = v as u32;
        words[LUT_IQ2XXS_OFF + i * 2 + 1] = (v >> 32) as u32;
    }
    for (i, &v) in iq_tables::IQ2XS_GRID.iter().enumerate() {
        words[LUT_IQ2XS_OFF + i * 2] = v as u32;
        words[LUT_IQ2XS_OFF + i * 2 + 1] = (v >> 32) as u32;
    }
    for (i, &v) in iq_tables::IQ2S_GRID.iter().enumerate() {
        words[LUT_IQ2S_OFF + i * 2] = v as u32;
        words[LUT_IQ2S_OFF + i * 2 + 1] = (v >> 32) as u32;
    }
    for (i, &v) in iq_tables::IQ3XXS_GRID.iter().enumerate() {
        words[LUT_IQ3XXS_OFF + i] = v;
    }
    for (i, &v) in iq_tables::IQ3S_GRID.iter().enumerate() {
        words[LUT_IQ3S_OFF + i] = v;
    }
    for (i, &v) in iq_tables::IQ1S_GRID.iter().enumerate() {
        words[LUT_IQ1S_OFF + i * 2] = v as u32;
        words[LUT_IQ1S_OFF + i * 2 + 1] = (v >> 32) as u32;
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

const LUT_WGSL: &str = "
@group(0) @binding(4) var<storage, read> lut: array<u32>;

fn lut_b8(word_off: u32, idx: u32) -> u32 {
    return (lut[word_off + (idx >> 2u)] >> ((idx & 3u) * 8u)) & 255u;
}

fn lut_sign(bits: u32, j: u32) -> f32 {
    return select(1.0, -1.0, (bits & (1u << j)) != 0u);
}

fn lut_u8(w: u32, j: u32) -> f32 {
    return f32((w >> (j * 8u)) & 255u);
}

fn lut_s8(w: u32, j: u32) -> f32 {
    let v = i32((w >> (j * 8u)) & 255u);
    return f32(select(v, v - 256, v > 127));
}
";

pub fn kernel(ty: GgmlType) -> Option<Kernel> {
    Some(match ty {
        GgmlType::F32 => Kernel { bs: 4, be: 1, uses_lut: false, body: "return bitcast<f32>(u32le(base)) * x[xo];" },
        GgmlType::F16 => Kernel { bs: 2, be: 1, uses_lut: false, body: "return h16(base) * x[xo];" },
        GgmlType::Bf16 => {
            Kernel { bs: 2, be: 1, uses_lut: false, body: "return bitcast<f32>((b8(base) | (b8(base + 1u) << 8u)) << 16u) * x[xo];" }
        }
        GgmlType::Q8_0 => Kernel {
            bs: 34,
            be: 32,
            uses_lut: false,
            body: "
    var s = 0.0;
    for (var j = 0u; j < 32u; j += 4u) {
        s += dot(i4(u32le(base + 2u + j)), x4(xo + j));
    }
    return h16(base) * s;",
        },
        GgmlType::Q4_0 => Kernel {
            bs: 18,
            be: 32,
            uses_lut: false,
            body: "
    var s = 0.0;
    for (var j = 0u; j < 16u; j += 4u) {
        let q = u32le(base + 2u + j);
        s += dot(u4(q, 15u) - 8.0, x4(xo + j)) + dot(u4(q >> 4u, 15u) - 8.0, x4(xo + j + 16u));
    }
    return h16(base) * s;",
        },
        GgmlType::Q5_0 => Kernel {
            bs: 22,
            be: 32,
            uses_lut: false,
            body: "
    let qh = u32le(base + 2u);
    var s = 0.0;
    for (var j = 0u; j < 16u; j++) {
        let q = b8(base + 6u + j);
        let lo = (q & 15u) | (((qh >> j) & 1u) << 4u);
        let hi = (q >> 4u) | (((qh >> (j + 16u)) & 1u) << 4u);
        s += (f32(lo) - 16.0) * x[xo + j] + (f32(hi) - 16.0) * x[xo + j + 16u];
    }
    return h16(base) * s;",
        },
        GgmlType::Q4K => Kernel {
            bs: 144,
            be: 256,
            uses_lut: false,
            body: "
    let d = h16(base);
    let dmin = h16(base + 2u);
    var s = 0.0;
    for (var g = 0u; g < 4u; g++) {
        let a = scale_min(2u * g, base + 4u);
        let c = scale_min(2u * g + 1u, base + 4u);
        var s1 = 0.0;
        var s2 = 0.0;
        var xs1 = vec4<f32>(0.0);
        var xs2 = vec4<f32>(0.0);
        for (var l = 0u; l < 32u; l += 4u) {
            let q = u32le(base + 16u + g * 32u + l);
            let x1 = x4(xo + g * 64u + l);
            let x2 = x4(xo + g * 64u + 32u + l);
            s1 += dot(u4(q, 15u), x1);
            s2 += dot(u4(q >> 4u, 15u), x2);
            xs1 += x1;
            xs2 += x2;
        }
        let ones = vec4<f32>(1.0);
        s += d * (a.x * s1 + c.x * s2) - dmin * (a.y * dot(xs1, ones) + c.y * dot(xs2, ones));
    }
    return s;",
        },
        GgmlType::Q5K => Kernel {
            bs: 176,
            be: 256,
            uses_lut: false,
            body: "
    let d = h16(base);
    let dmin = h16(base + 2u);
    var s = 0.0;
    for (var g = 0u; g < 4u; g++) {
        let a = scale_min(2u * g, base + 4u);
        let c = scale_min(2u * g + 1u, base + 4u);
        var s1 = 0.0;
        var s2 = 0.0;
        var xs1 = vec4<f32>(0.0);
        var xs2 = vec4<f32>(0.0);
        for (var l = 0u; l < 32u; l += 4u) {
            let q = u32le(base + 48u + g * 32u + l);
            let h = u32le(base + 16u + l) >> (2u * g);
            let x1 = x4(xo + g * 64u + l);
            let x2 = x4(xo + g * 64u + 32u + l);
            s1 += dot(u4(q, 15u) + 16.0 * u4(h, 1u), x1);
            s2 += dot(u4(q >> 4u, 15u) + 16.0 * u4(h >> 1u, 1u), x2);
            xs1 += x1;
            xs2 += x2;
        }
        let ones = vec4<f32>(1.0);
        s += d * (a.x * s1 + c.x * s2) - dmin * (a.y * dot(xs1, ones) + c.y * dot(xs2, ones));
    }
    return s;",
        },
        GgmlType::Q6K => Kernel {
            bs: 210,
            be: 256,
            uses_lut: false,
            body: "
    var s = 0.0;
    for (var hf = 0u; hf < 2u; hf++) {
        let ql = base + 64u * hf;
        let qh = base + 128u + 32u * hf;
        let sc = base + 192u + 8u * hf;
        let xb = xo + 128u * hf;
        for (var l = 0u; l < 32u; l += 4u) {
            let is = sc + l / 16u;
            let a = u32le(ql + l);
            let b = u32le(ql + l + 32u);
            let h = u32le(qh + l);
            s += s8(is) * dot(u4(a, 15u) + 16.0 * u4(h, 3u) - 32.0, x4(xb + l));
            s += s8(is + 2u) * dot(u4(b, 15u) + 16.0 * u4(h >> 2u, 3u) - 32.0, x4(xb + l + 32u));
            s += s8(is + 4u) * dot(u4(a >> 4u, 15u) + 16.0 * u4(h >> 4u, 3u) - 32.0, x4(xb + l + 64u));
            s += s8(is + 6u) * dot(u4(b >> 4u, 15u) + 16.0 * u4(h >> 6u, 3u) - 32.0, x4(xb + l + 96u));
        }
    }
    return h16(base + 208u) * s;",
        },
        GgmlType::Mxfp4 => Kernel {
            bs: 17,
            be: 32,
            uses_lut: false,
            body: "
    let e = b8(base);
    let d = bitcast<f32>(select((e - 1u) << 23u, 0x00200000u << (e & 1u), e < 2u));
    var kv = array<f32, 16>(0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);
    var s = 0.0;
    for (var j = 0u; j < 16u; j++) {
        let q = b8(base + 1u + j);
        s += kv[q & 15u] * x[xo + j] + kv[q >> 4u] * x[xo + j + 16u];
    }
    return d * s;",
        },
        GgmlType::Iq4Nl => Kernel {
            bs: 18,
            be: 32,
            uses_lut: false,
            body: "
    var kv = array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);
    var s = 0.0;
    for (var j = 0u; j < 16u; j++) {
        let q = b8(base + 2u + j);
        s += kv[q & 15u] * x[xo + j] + kv[q >> 4u] * x[xo + j + 16u];
    }
    return h16(base) * s;",
        },
        GgmlType::Iq4Xs => Kernel {
            bs: 136,
            be: 256,
            uses_lut: false,
            body: "
    let d = h16(base);
    let sh = b8(base + 2u) | (b8(base + 3u) << 8u);
    var kv = array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);
    var s = 0.0;
    for (var ib = 0u; ib < 8u; ib++) {
        let sl = b8(base + 4u + (ib >> 1u));
        let ls = ((sl >> ((ib & 1u) * 4u)) & 15u) | (((sh >> (2u * ib)) & 3u) << 4u);
        let dl = d * (f32(ls) - 32.0);
        let qb = base + 8u + ib * 16u;
        let xb = xo + ib * 32u;
        var bs = 0.0;
        for (var j = 0u; j < 16u; j++) {
            let q = b8(qb + j);
            bs += kv[q & 15u] * x[xb + j] + kv[q >> 4u] * x[xb + j + 16u];
        }
        s += dl * bs;
    }
    return s;",
        },
        GgmlType::Q2K => Kernel {
            bs: 84,
            be: 256,
            uses_lut: false,
            body: "
    let d = h16(base + 80u);
    let dmin = h16(base + 82u);
    var is = 0u;
    var yi = 0u;
    var sum = 0.0;
    for (var n = 0u; n < 2u; n++) {
        let qq = base + 16u + n * 32u;
        for (var sh = 0u; sh < 4u; sh++) {
            let shift = sh * 2u;
            for (var hf = 0u; hf < 2u; hf++) {
                let sc = b8(base + is);
                is += 1u;
                let dl = d * f32(sc & 15u);
                let ml = dmin * f32(sc >> 4u);
                var sq = 0.0;
                var sx = 0.0;
                for (var l = 0u; l < 16u; l++) {
                    let xv = x[xo + yi];
                    yi += 1u;
                    sq += f32((b8(qq + hf * 16u + l) >> shift) & 3u) * xv;
                    sx += xv;
                }
                sum += dl * sq - ml * sx;
            }
        }
    }
    return sum;",
        },
        GgmlType::Q3K => Kernel {
            bs: 110,
            be: 256,
            uses_lut: false,
            body: "
    let d_all = h16(base + 108u);
    let a0 = u32le(base + 96u);
    let a1 = u32le(base + 100u);
    let tmp = u32le(base + 104u);
    let k1 = 0x03030303u;
    let k2 = 0x0f0f0f0fu;
    var aux = array<u32, 4>(
        (a0 & k2) | ((tmp & k1) << 4u),
        (a1 & k2) | (((tmp >> 2u) & k1) << 4u),
        ((a0 >> 4u) & k2) | (((tmp >> 4u) & k1) << 4u),
        ((a1 >> 4u) & k2) | (((tmp >> 6u) & k1) << 4u),
    );
    var is = 0u;
    var yi = 0u;
    var m = 1u;
    var sum = 0.0;
    for (var n = 0u; n < 2u; n++) {
        let qq = base + 32u + n * 32u;
        for (var sh = 0u; sh < 4u; sh++) {
            let shift = sh * 2u;
            for (var hf = 0u; hf < 2u; hf++) {
                let sv = i32((aux[is >> 2u] >> ((is & 3u) * 8u)) & 255u);
                is += 1u;
                let dl = d_all * f32(select(sv, sv - 256, sv > 127) - 32);
                var bs = 0.0;
                for (var l = 0u; l < 16u; l++) {
                    let lo = i32((b8(qq + hf * 16u + l) >> shift) & 3u);
                    let sub = select(4, 0, (b8(base + hf * 16u + l) & m) != 0u);
                    bs += f32(lo - sub) * x[xo + yi];
                    yi += 1u;
                }
                sum += dl * bs;
            }
            m = m << 1u;
        }
    }
    return sum;",
        },
        GgmlType::Iq2Xxs => Kernel {
            bs: 66,
            be: 256,
            uses_lut: true,
            body: "
    let d = h16(base);
    var s = 0.0;
    for (var ib = 0u; ib < 8u; ib++) {
        let q = base + 2u + ib * 8u;
        let aux = u32le(q + 4u);
        let db = d * (0.5 + f32(aux >> 28u)) * 0.25;
        for (var l = 0u; l < 4u; l++) {
            let gi = 32u + b8(q + l) * 2u;
            let glo = lut[gi];
            let ghi = lut[gi + 1u];
            let sg = lut_b8(0u, (aux >> (7u * l)) & 127u);
            let xb = xo + ib * 32u + l * 8u;
            for (var j = 0u; j < 4u; j++) {
                s += db * lut_u8(glo, j) * lut_sign(sg, j) * x[xb + j];
                s += db * lut_u8(ghi, j) * lut_sign(sg, j + 4u) * x[xb + j + 4u];
            }
        }
    }
    return s;",
        },
        GgmlType::Iq2Xs => Kernel {
            bs: 74,
            be: 256,
            uses_lut: true,
            body: "
    let d = h16(base);
    let qs = base + 2u;
    let sc = base + 66u;
    var s = 0.0;
    for (var ib = 0u; ib < 8u; ib++) {
        let sb = b8(sc + ib);
        let db0 = d * (0.5 + f32(sb & 15u)) * 0.25;
        let db1 = d * (0.5 + f32(sb >> 4u)) * 0.25;
        for (var l = 0u; l < 4u; l++) {
            let o = qs + (4u * ib + l) * 2u;
            let v = b8(o) | (b8(o + 1u) << 8u);
            let gi = 544u + (v & 511u) * 2u;
            let glo = lut[gi];
            let ghi = lut[gi + 1u];
            let sg = lut_b8(0u, v >> 9u);
            let db = select(db0, db1, l >= 2u);
            let xb = xo + ib * 32u + l * 8u;
            for (var j = 0u; j < 4u; j++) {
                s += db * lut_u8(glo, j) * lut_sign(sg, j) * x[xb + j];
                s += db * lut_u8(ghi, j) * lut_sign(sg, j + 4u) * x[xb + j + 4u];
            }
        }
    }
    return s;",
        },
        GgmlType::Iq2S => Kernel {
            bs: 82,
            be: 256,
            uses_lut: true,
            body: "
    let d = h16(base);
    let qs = base + 2u;
    let signs = base + 34u;
    let qh = base + 66u;
    let sc = base + 74u;
    var s = 0.0;
    for (var ib = 0u; ib < 8u; ib++) {
        let sb = b8(sc + ib);
        let db0 = d * (0.5 + f32(sb & 15u)) * 0.25;
        let db1 = d * (0.5 + f32(sb >> 4u)) * 0.25;
        let qhb = b8(qh + ib);
        for (var l = 0u; l < 4u; l++) {
            let idx = b8(qs + ib * 4u + l) | ((qhb << (8u - 2u * l)) & 0x300u);
            let gi = 1568u + idx * 2u;
            let glo = lut[gi];
            let ghi = lut[gi + 1u];
            let sg = b8(signs + ib * 4u + l);
            let db = select(db0, db1, l >= 2u);
            let xb = xo + ib * 32u + l * 8u;
            for (var j = 0u; j < 4u; j++) {
                s += db * lut_u8(glo, j) * lut_sign(sg, j) * x[xb + j];
                s += db * lut_u8(ghi, j) * lut_sign(sg, j + 4u) * x[xb + j + 4u];
            }
        }
    }
    return s;",
        },
        GgmlType::Iq3Xxs => Kernel {
            bs: 98,
            be: 256,
            uses_lut: true,
            body: "
    let d = h16(base);
    let qs = base + 2u;
    let ss = base + 66u;
    var s = 0.0;
    for (var ib = 0u; ib < 8u; ib++) {
        let aux = u32le(ss + ib * 4u);
        let db = d * (0.5 + f32(aux >> 28u)) * 0.5;
        for (var l = 0u; l < 4u; l++) {
            let sg = lut_b8(0u, (aux >> (7u * l)) & 127u);
            let g1 = lut[3616u + b8(qs + ib * 8u + 2u * l)];
            let g2 = lut[3616u + b8(qs + ib * 8u + 2u * l + 1u)];
            let xb = xo + ib * 32u + l * 8u;
            for (var j = 0u; j < 4u; j++) {
                s += db * lut_u8(g1, j) * lut_sign(sg, j) * x[xb + j];
                s += db * lut_u8(g2, j) * lut_sign(sg, j + 4u) * x[xb + j + 4u];
            }
        }
    }
    return s;",
        },
        GgmlType::Iq3S => Kernel {
            bs: 110,
            be: 256,
            uses_lut: true,
            body: "
    let d = h16(base);
    let qs = base + 2u;
    let qh = base + 66u;
    let signs = base + 74u;
    let sc = base + 106u;
    var s = 0.0;
    for (var ib = 0u; ib < 4u; ib++) {
        let sb = b8(sc + ib);
        let db0 = d * f32(1u + 2u * (sb & 15u));
        let db1 = d * f32(1u + 2u * (sb >> 4u));
        for (var hf = 0u; hf < 2u; hf++) {
            let ibh = ib * 2u + hf;
            let dbh = select(db0, db1, hf != 0u);
            let qhb = b8(qh + ibh);
            for (var l = 0u; l < 4u; l++) {
                let i1 = b8(qs + ibh * 8u + 2u * l) | ((qhb << (8u - 2u * l)) & 256u);
                let i2 = b8(qs + ibh * 8u + 2u * l + 1u) | ((qhb << (7u - 2u * l)) & 256u);
                let g1 = lut[3872u + i1];
                let g2 = lut[3872u + i2];
                let sg = b8(signs + ibh * 4u + l);
                let xb = xo + ibh * 32u + l * 8u;
                for (var j = 0u; j < 4u; j++) {
                    s += dbh * lut_u8(g1, j) * lut_sign(sg, j) * x[xb + j];
                    s += dbh * lut_u8(g2, j) * lut_sign(sg, j + 4u) * x[xb + j + 4u];
                }
            }
        }
    }
    return s;",
        },
        GgmlType::Iq1S => Kernel {
            bs: 50,
            be: 256,
            uses_lut: true,
            body: "
    let d = h16(base);
    let qs = base + 2u;
    let qh = base + 34u;
    var s = 0.0;
    for (var ib = 0u; ib < 8u; ib++) {
        let qhv = b8(qh + ib * 2u) | (b8(qh + ib * 2u + 1u) << 8u);
        let dl = d * f32(2u * ((qhv >> 12u) & 7u) + 1u);
        let delta = select(0.125, -0.125, (qhv & 0x8000u) != 0u);
        for (var l = 0u; l < 4u; l++) {
            let idx = b8(qs + ib * 4u + l) | (((qhv >> (3u * l)) & 7u) << 8u);
            let gi = 4384u + idx * 2u;
            let glo = lut[gi];
            let ghi = lut[gi + 1u];
            let xb = xo + ib * 32u + l * 8u;
            for (var j = 0u; j < 4u; j++) {
                s += dl * (lut_s8(glo, j) + delta) * x[xb + j];
                s += dl * (lut_s8(ghi, j) + delta) * x[xb + j + 4u];
            }
        }
    }
    return s;",
        },
        GgmlType::Iq1M => Kernel {
            bs: 56,
            be: 256,
            uses_lut: true,
            body: "
    let qs = base;
    let qh = base + 32u;
    let scb = base + 48u;
    let s0 = b8(scb) | (b8(scb + 1u) << 8u);
    let s1 = b8(scb + 2u) | (b8(scb + 3u) << 8u);
    let s2 = b8(scb + 4u) | (b8(scb + 5u) << 8u);
    let s3 = b8(scb + 6u) | (b8(scb + 7u) << 8u);
    let bits = (s0 >> 12u) | ((s1 >> 8u) & 0x00f0u) | ((s2 >> 4u) & 0x0f00u) | (s3 & 0xf000u);
    let d = unpack2x16float(bits).x;
    var scs = array<u32, 4>(s0, s1, s2, s3);
    var s = 0.0;
    for (var ib = 0u; ib < 8u; ib++) {
        let sv = scs[ib >> 1u] >> (6u * (ib & 1u));
        let dl0 = d * f32(2u * (sv & 7u) + 1u);
        let dl1 = d * f32(2u * ((sv >> 3u) & 7u) + 1u);
        let h0 = b8(qh + ib * 2u);
        let h1 = b8(qh + ib * 2u + 1u);
        var idxs = array<u32, 4>(
            b8(qs + ib * 4u) | ((h0 << 8u) & 0x700u),
            b8(qs + ib * 4u + 1u) | ((h0 << 4u) & 0x700u),
            b8(qs + ib * 4u + 2u) | ((h1 << 8u) & 0x700u),
            b8(qs + ib * 4u + 3u) | ((h1 << 4u) & 0x700u),
        );
        var dms = array<f32, 4>(
            select(0.125, -0.125, (h0 & 0x08u) != 0u),
            select(0.125, -0.125, (h0 & 0x80u) != 0u),
            select(0.125, -0.125, (h1 & 0x08u) != 0u),
            select(0.125, -0.125, (h1 & 0x80u) != 0u),
        );
        for (var l = 0u; l < 4u; l++) {
            let gi = 4384u + idxs[l] * 2u;
            let glo = lut[gi];
            let ghi = lut[gi + 1u];
            let dl = select(dl0, dl1, l >= 2u);
            let delta = dms[l];
            let xb = xo + ib * 32u + l * 8u;
            for (var j = 0u; j < 4u; j++) {
                s += dl * (lut_s8(glo, j) + delta) * x[xb + j];
                s += dl * (lut_s8(ghi, j) + delta) * x[xb + j + 4u];
            }
        }
    }
    return s;",
        },
        GgmlType::Tq2_0 => Kernel {
            bs: 66,
            be: 256,
            uses_lut: false,
            body: "
    let d = h16(base + 64u);
    var o = 0u;
    var s = 0.0;
    for (var j = 0u; j < 2u; j++) {
        let jb = base + j * 32u;
        for (var l = 0u; l < 4u; l++) {
            for (var k = 0u; k < 32u; k++) {
                s += f32(i32((b8(jb + k) >> (l * 2u)) & 3u) - 1) * x[xo + o];
                o += 1u;
            }
        }
    }
    return d * s;",
        },
        GgmlType::Tq1_0 => Kernel {
            bs: 54,
            be: 256,
            uses_lut: false,
            body: "
    let d = h16(base + 52u);
    var pow3 = array<u32, 5>(1u, 3u, 9u, 27u, 81u);
    var o = 0u;
    var s = 0.0;
    for (var n = 0u; n < 5u; n++) {
        for (var m = 0u; m < 32u; m++) {
            let q = (b8(base + m) * pow3[n]) & 255u;
            s += f32(i32((q * 3u) >> 8u) - 1) * x[xo + o];
            o += 1u;
        }
    }
    for (var n = 0u; n < 5u; n++) {
        for (var m = 0u; m < 16u; m++) {
            let q = (b8(base + 32u + m) * pow3[n]) & 255u;
            s += f32(i32((q * 3u) >> 8u) - 1) * x[xo + o];
            o += 1u;
        }
    }
    for (var n = 0u; n < 4u; n++) {
        for (var m = 0u; m < 4u; m++) {
            let q = (b8(base + 48u + m) * pow3[n]) & 255u;
            s += f32(i32((q * 3u) >> 8u) - 1) * x[xo + o];
            o += 1u;
        }
    }
    return d * s;",
        },
        _ => return None,
    })
}

/// The product of four numbers of a format whose blocks are single numbers.
fn four(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::F32 => {
            "let i = base >> 2u;\n    return dot(bitcast<vec4<f32>>(vec4<u32>(w[i], w[i + 1u], w[i + 2u], w[i + 3u])), x4(xo));"
        }
        GgmlType::F16 => "return dot(vec4<f32>(unpack2x16float(u32le(base)), unpack2x16float(u32le(base + 4u))), x4(xo));",
        GgmlType::Bf16 => {
            "
    let a = u32le(base);
    let b = u32le(base + 4u);
    return dot(bitcast<vec4<f32>>(vec4<u32>(a << 16u, a & 0xffff0000u, b << 16u, b & 0xffff0000u)), x4(xo));"
        }
        _ => return None,
    })
}

pub fn source(ty: GgmlType, k: &Kernel) -> String {
    let four = four(ty);
    let base = include_str!("shader.wgsl")
        .replace("@FOURS@", if four.is_some() { "true" } else { "false" })
        .replace("@FOUR@", four.unwrap_or("return 0.0;"))
        .replace("@BS@", &k.bs.to_string())
        .replace("@BE@", &k.be.to_string())
        .replace("@BODY@", k.body);
    if k.uses_lut {
        base.replace("fn blockdot(", &format!("{LUT_WGSL}\nfn blockdot("))
    } else {
        base
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [GgmlType; 23] = [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Bf16,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q5_0,
        GgmlType::Mxfp4,
        GgmlType::Iq4Nl,
        GgmlType::Iq4Xs,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq2Xxs,
        GgmlType::Iq2Xs,
        GgmlType::Iq2S,
        GgmlType::Iq3Xxs,
        GgmlType::Iq3S,
        GgmlType::Iq1S,
        GgmlType::Iq1M,
        GgmlType::Tq1_0,
        GgmlType::Tq2_0,
    ];

    #[test]
    fn wgsl_kernel_layouts_match_core() {
        for ty in ALL {
            let k = kernel(ty).unwrap_or_else(|| panic!("missing WGSL kernel for {ty:?}"));
            assert_eq!(k.bs, ty.type_size(), "{ty:?} block bytes");
            assert_eq!(k.be, ty.block_size(), "{ty:?} block elems");
            let src = source(ty, &k);
            assert!(!src.contains("@B") && !src.contains("@FOUR"), "{ty:?} unreplaced placeholder");
            let opens = src.bytes().filter(|&b| b == b'{').count();
            let closes = src.bytes().filter(|&b| b == b'}').count();
            assert_eq!(opens, closes, "{ty:?} unbalanced braces");
            let popens = src.bytes().filter(|&b| b == b'(').count();
            let pcloses = src.bytes().filter(|&b| b == b')').count();
            assert_eq!(popens, pcloses, "{ty:?} unbalanced parens");
            assert_eq!(src.contains("@binding(4)"), k.uses_lut, "{ty:?} lut binding mismatch");
        }
    }

    #[test]
    fn lut_packing_matches_source_tables() {
        let raw = lut_bytes();
        assert_eq!(raw.len(), LUT_TOTAL_WORDS * 4);
        let word = |idx: usize| u32::from_le_bytes(raw[idx * 4..idx * 4 + 4].try_into().unwrap());
        assert_eq!(&raw[..128], &iq_tables::KSIGNS_IQ2XS);
        let iq2xxs0 = word(LUT_IQ2XXS_OFF) as u64 | ((word(LUT_IQ2XXS_OFF + 1) as u64) << 32);
        assert_eq!(iq2xxs0, iq_tables::IQ2XXS_GRID[0]);
        let iq2xs_last = word(LUT_IQ2XS_OFF + 511 * 2) as u64 | ((word(LUT_IQ2XS_OFF + 511 * 2 + 1) as u64) << 32);
        assert_eq!(iq2xs_last, iq_tables::IQ2XS_GRID[511]);
        let iq2s_last = word(LUT_IQ2S_OFF + 1023 * 2) as u64 | ((word(LUT_IQ2S_OFF + 1023 * 2 + 1) as u64) << 32);
        assert_eq!(iq2s_last, iq_tables::IQ2S_GRID[1023]);
        assert_eq!(word(LUT_IQ3XXS_OFF + 255), iq_tables::IQ3XXS_GRID[255]);
        assert_eq!(word(LUT_IQ3S_OFF + 511), iq_tables::IQ3S_GRID[511]);
        let iq1s_last = word(LUT_IQ1S_OFF + 2047 * 2) as u64 | ((word(LUT_IQ1S_OFF + 2047 * 2 + 1) as u64) << 32);
        assert_eq!(iq1s_last, iq_tables::IQ1S_GRID[2047]);
    }
}
