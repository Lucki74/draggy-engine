struct P {
    rows: u32,
    cols: u32,
    row0: u32,
    n: u32,
    nblk: u32,
    rb: u32,
    x0: u32,
    y0: u32,
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: P;

const BS: u32 = @BS@u;
const BE: u32 = @BE@u;
const FOURS: bool = @FOURS@;

fn b8(o: u32) -> u32 {
    return (w[o >> 2u] >> ((o & 3u) * 8u)) & 255u;
}

fn s8(o: u32) -> f32 {
    let v = i32(b8(o));
    return f32(select(v, v - 256, v > 127));
}

fn h16(o: u32) -> f32 {
    return unpack2x16float(b8(o) | (b8(o + 1u) << 8u)).x;
}

// Four bytes from any offset.
fn u32le(o: u32) -> u32 {
    let i = o >> 2u;
    let s = (o & 3u) * 8u;
    if (s == 0u) {
        return w[i];
    }
    return (w[i] >> s) | (w[i + 1u] << (32u - s));
}

fn x4(o: u32) -> vec4<f32> {
    return vec4<f32>(x[o], x[o + 1u], x[o + 2u], x[o + 3u]);
}

// The four bytes of a word as signed numbers.
fn i4(v: u32) -> vec4<f32> {
    return vec4<f32>((vec4<i32>(bitcast<i32>(v)) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u));
}

// The four bytes of a word, without the bits that `mask` leaves out.
fn u4(v: u32, mask: u32) -> vec4<f32> {
    return vec4<f32>((vec4<u32>(v) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(mask));
}

fn scale_min(j: u32, q: u32) -> vec2<f32> {
    var d: u32;
    var m: u32;
    if (j < 4u) {
        d = b8(q + j) & 63u;
        m = b8(q + j + 4u) & 63u;
    } else {
        d = (b8(q + j + 4u) & 15u) | ((b8(q + j - 4u) >> 6u) << 4u);
        m = (b8(q + j + 4u) >> 4u) | ((b8(q + j) >> 6u) << 4u);
    }
    return vec2<f32>(f32(d), f32(m));
}

fn blockdot(base: u32, xo: u32) -> f32 {
    @BODY@
}

// Four blocks at a time. Only for the formats with FOURS, whose blocks are single numbers.
fn fourdot(base: u32, xo: u32) -> f32 {
    @FOUR@
}

// Every invocation computes one element of the result, so that all 64 have work however few blocks a row has.
@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nw: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let idx = (wid.y * nw.x + wid.x) * 64u + li;
    if (idx >= p.rows * p.n) {
        return;
    }
    let base0 = (p.row0 + idx % p.rows) * p.rb;
    let x0 = p.x0 + idx / p.rows * p.cols;
    var acc = 0.0;
    var b = 0u;
    if (FOURS) {
        for (; b + 4u <= p.nblk; b += 4u) {
            acc += fourdot(base0 + b * BS, x0 + b * BE);
        }
    }
    for (; b < p.nblk; b++) {
        acc += blockdot(base0 + b * BS, x0 + b * BE);
    }
    y[p.y0 + idx] = acc;
}
