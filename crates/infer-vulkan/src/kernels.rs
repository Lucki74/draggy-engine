//! WGSL block-dot bodies, one per supported weight type. Layouts follow ggml.

use infer_core::quant::GgmlType;

pub struct Kernel {
    /// Bytes per block.
    pub bs: usize,
    /// Elements per block.
    pub be: usize,
    pub body: &'static str,
}

pub fn kernel(ty: GgmlType) -> Option<Kernel> {
    Some(match ty {
        GgmlType::F32 => Kernel { bs: 4, be: 1, body: "return bitcast<f32>(u32le(base)) * x[xo];" },
        GgmlType::F16 => Kernel { bs: 2, be: 1, body: "return h16(base) * x[xo];" },
        GgmlType::Bf16 => Kernel { bs: 2, be: 1, body: "return bitcast<f32>((b8(base) | (b8(base + 1u) << 8u)) << 16u) * x[xo];" },
        GgmlType::Q8_0 => Kernel {
            bs: 34,
            be: 32,
            body: "
    var s = 0.0;
    for (var j = 0u; j < 32u; j++) {
        s += s8(base + 2u + j) * x[xo + j];
    }
    return h16(base) * s;",
        },
        GgmlType::Q4_0 => Kernel {
            bs: 18,
            be: 32,
            body: "
    var s = 0.0;
    for (var j = 0u; j < 16u; j++) {
        let q = b8(base + 2u + j);
        s += (f32(q & 15u) - 8.0) * x[xo + j] + (f32(q >> 4u) - 8.0) * x[xo + j + 16u];
    }
    return h16(base) * s;",
        },
        GgmlType::Q5_0 => Kernel {
            bs: 22,
            be: 32,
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
            body: "
    let d = h16(base);
    let dmin = h16(base + 2u);
    var s = 0.0;
    for (var g = 0u; g < 4u; g++) {
        let a = scale_min(2u * g, base + 4u);
        let c = scale_min(2u * g + 1u, base + 4u);
        var s1 = 0.0;
        var s2 = 0.0;
        var xs1 = 0.0;
        var xs2 = 0.0;
        for (var l = 0u; l < 32u; l++) {
            let q = b8(base + 16u + g * 32u + l);
            let x1 = x[xo + g * 64u + l];
            let x2 = x[xo + g * 64u + 32u + l];
            s1 += f32(q & 15u) * x1;
            s2 += f32(q >> 4u) * x2;
            xs1 += x1;
            xs2 += x2;
        }
        s += d * a.x * s1 - dmin * a.y * xs1 + d * c.x * s2 - dmin * c.y * xs2;
    }
    return s;",
        },
        GgmlType::Q5K => Kernel {
            bs: 176,
            be: 256,
            body: "
    let d = h16(base);
    let dmin = h16(base + 2u);
    var s = 0.0;
    for (var g = 0u; g < 4u; g++) {
        let a = scale_min(2u * g, base + 4u);
        let c = scale_min(2u * g + 1u, base + 4u);
        var s1 = 0.0;
        var s2 = 0.0;
        var xs1 = 0.0;
        var xs2 = 0.0;
        for (var l = 0u; l < 32u; l++) {
            let q = b8(base + 48u + g * 32u + l);
            let h = b8(base + 16u + l);
            let x1 = x[xo + g * 64u + l];
            let x2 = x[xo + g * 64u + 32u + l];
            s1 += f32((q & 15u) + select(0u, 16u, (h & (1u << (2u * g))) != 0u)) * x1;
            s2 += f32((q >> 4u) + select(0u, 16u, (h & (2u << (2u * g))) != 0u)) * x2;
            xs1 += x1;
            xs2 += x2;
        }
        s += d * a.x * s1 - dmin * a.y * xs1 + d * c.x * s2 - dmin * c.y * xs2;
    }
    return s;",
        },
        GgmlType::Q6K => Kernel {
            bs: 210,
            be: 256,
            body: "
    let d = h16(base + 208u);
    var s = 0.0;
    for (var hf = 0u; hf < 2u; hf++) {
        let ql = base + 64u * hf;
        let qh = base + 128u + 32u * hf;
        let sc = base + 192u + 8u * hf;
        let xb = xo + 128u * hf;
        for (var l = 0u; l < 32u; l++) {
            let is = l / 16u;
            let a = b8(ql + l);
            let b = b8(ql + l + 32u);
            let h = b8(qh + l);
            let q1 = f32((a & 15u) | (((h >> 0u) & 3u) << 4u)) - 32.0;
            let q2 = f32((b & 15u) | (((h >> 2u) & 3u) << 4u)) - 32.0;
            let q3 = f32((a >> 4u) | (((h >> 4u) & 3u) << 4u)) - 32.0;
            let q4 = f32((b >> 4u) | (((h >> 6u) & 3u) << 4u)) - 32.0;
            s += s8(sc + is) * q1 * x[xb + l];
            s += s8(sc + is + 2u) * q2 * x[xb + l + 32u];
            s += s8(sc + is + 4u) * q3 * x[xb + l + 64u];
            s += s8(sc + is + 6u) * q4 * x[xb + l + 96u];
        }
    }
    return d * s;",
        },
        GgmlType::Mxfp4 => Kernel {
            bs: 17,
            be: 32,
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
        _ => return None,
    })
}

pub fn source(k: &Kernel) -> String {
    include_str!("shader.wgsl").replace("@BS@", &k.bs.to_string()).replace("@BE@", &k.be.to_string()).replace("@BODY@", k.body)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [GgmlType; 14] = [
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
    ];

    #[test]
    fn wgsl_kernel_layouts_match_core() {
        for ty in ALL {
            let k = kernel(ty).unwrap_or_else(|| panic!("missing WGSL kernel for {ty:?}"));
            assert_eq!(k.bs, ty.type_size(), "{ty:?} block bytes");
            assert_eq!(k.be, ty.block_size(), "{ty:?} block elems");
            let src = source(&k);
            assert!(!src.contains("@BS@") && !src.contains("@BE@") && !src.contains("@BODY@"), "{ty:?} unreplaced placeholder");
            let opens = src.bytes().filter(|&b| b == b'{').count();
            let closes = src.bytes().filter(|&b| b == b'}').count();
            assert_eq!(opens, closes, "{ty:?} unbalanced braces");
            let popens = src.bytes().filter(|&b| b == b'(').count();
            let pcloses = src.bytes().filter(|&b| b == b')').count();
            assert_eq!(popens, pcloses, "{ty:?} unbalanced parens");
        }
    }
}
