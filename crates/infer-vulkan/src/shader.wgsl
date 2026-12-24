struct P {
    rows: u32,
    cols: u32,
    row0: u32,
    n: u32,
    nblk: u32,
    rb: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: P;

var<workgroup> sh: array<f32, 64>;

const BS: u32 = @BS@u;
const BE: u32 = @BE@u;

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

fn u32le(o: u32) -> u32 {
    return b8(o) | (b8(o + 1u) << 8u) | (b8(o + 2u) << 16u) | (b8(o + 3u) << 24u);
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

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nw: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let idx = wid.y * nw.x + wid.x;
    if (idx >= p.rows * p.n) {
        return;
    }
    let t = idx / p.rows;
    let r = idx % p.rows;
    let base0 = (p.row0 + r) * p.rb;
    var acc = 0.0;
    for (var b = li; b < p.nblk; b += 64u) {
        acc += blockdot(base0 + b * BS, t * p.cols + b * BE);
    }
    sh[li] = acc;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (li < s) {
            sh[li] += sh[li + s];
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        y[idx] = sh[0];
    }
}
