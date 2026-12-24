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
        _ => return None,
    })
}

pub fn source(k: &Kernel) -> String {
    include_str!("shader.wgsl").replace("@BS@", &k.bs.to_string()).replace("@BE@", &k.be.to_string()).replace("@BODY@", k.body)
}
