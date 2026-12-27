//! PTX generation for the matrix kernels. There is no NVRTC on the gate machine, so the
//! kernels are emitted as text and JIT-compiled by the driver. One warp computes one row
//! for a tile of tokens. Each lane takes its own weights, so a weight is decoded once and
//! multiplied into one sum per token, and a shuffle reduction then adds up the lanes.
//! Block layouts follow ggml, as in the Vulkan kernels.

use infer_core::quant::GgmlType;
use std::fmt::Write;

/// Tokens that one warp computes together when there are several.
pub const TILE: usize = 8;

pub struct Kernel {
    /// Bytes per block.
    pub bs: usize,
    /// Elements per block.
    pub be: usize,
    ty: GgmlType,
}

pub fn kernel(ty: GgmlType) -> Option<Kernel> {
    let (bs, be) = match ty {
        GgmlType::F32 => (4, 1),
        GgmlType::F16 => (2, 1),
        GgmlType::Q8_0 => (34, 32),
        GgmlType::Q4_0 => (18, 32),
        GgmlType::Q4K => (144, 256),
        GgmlType::Q5K => (176, 256),
        GgmlType::Q6K => (210, 256),
        _ => return None,
    };
    Some(Kernel { bs, be, ty })
}

/// Multiplies the weight in `%f2` into the sums of the tile, with the activations `off` bytes
/// after each of its pointers.
fn accumulate(s: &mut String, tile: usize, off: usize) {
    for t in 0..tile {
        let _ = writeln!(s, "ld.global.f32 %x{t}, [%rd{}+{off}];", 16 + t);
    }
    for t in 0..tile {
        let _ = writeln!(s, "fma.rn.f32 %a{t}, %f2, %x{t}, %a{t};");
    }
}

/// One step of the loop over a row. `%rd10` is the block, `%rd14` the block plus the lane
/// number, `%rd15` the block plus an offset that depends on the type, and `%r12` the lane.
fn body(k: &Kernel, tile: usize) -> String {
    match k.ty {
        GgmlType::F32 => scalar("ld.global.f32 %f2, [%rd10];\n", tile),
        GgmlType::F16 => scalar("ld.global.u16 %h0, [%rd10];\ncvt.f32.f16 %f2, %h0;\n", tile),
        GgmlType::Q8_0 => q8_0(tile),
        GgmlType::Q4_0 => q4_0(tile),
        GgmlType::Q4K => q45k(false, tile),
        GgmlType::Q5K => q45k(true, tile),
        _ => q6k(tile),
    }
}

fn scalar(load: &str, tile: usize) -> String {
    let mut s = String::from(load);
    accumulate(&mut s, tile, 0);
    s
}

fn half_at(s: &mut String, dst: &str, off: usize) {
    let _ = writeln!(s, "ld.global.u16 %h0, [%rd10+{off}];\ncvt.f32.f16 {dst}, %h0;");
}

fn q8_0(tile: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 0);
    s.push_str("ld.global.s8 %r20, [%rd14+2];\ncvt.rn.f32.s32 %f5, %r20;\nmul.f32 %f2, %f3, %f5;\n");
    accumulate(&mut s, tile, 0);
    s
}

/// A byte holds element `j` in its low half and element `j + 16` in its high half.
fn q4_0(tile: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 0);
    s.push_str(
        "ld.global.u8 %r20, [%rd15+2];\nshr.u32 %r20, %r20, %r16;\nand.b32 %r20, %r20, 15;\nsub.s32 %r20, %r20, 8;\ncvt.rn.f32.s32 %f5, %r20;\nmul.f32 %f2, %f3, %f5;\n",
    );
    accumulate(&mut s, tile, 0);
    s
}

/// Loads the 6-bit scale and min of sub-block `sb` (get_scale_min_k4) into `%f10` and `%f11`.
fn scale_min(s: &mut String, sb: usize) {
    if sb < 4 {
        let _ = writeln!(
            s,
            "ld.global.u8 %r20, [%rd10+{}];\nand.b32 %r20, %r20, 63;\ncvt.rn.f32.u32 %f10, %r20;\nld.global.u8 %r20, [%rd10+{}];\nand.b32 %r20, %r20, 63;\ncvt.rn.f32.u32 %f11, %r20;",
            4 + sb,
            4 + sb + 4
        );
    } else {
        let _ = writeln!(
            s,
            "ld.global.u8 %r20, [%rd10+{a}];\nand.b32 %r20, %r20, 15;\nld.global.u8 %r21, [%rd10+{b}];\nshr.u32 %r21, %r21, 6;\nshl.b32 %r21, %r21, 4;\nor.b32 %r20, %r20, %r21;\ncvt.rn.f32.u32 %f10, %r20;\nld.global.u8 %r20, [%rd10+{a}];\nshr.u32 %r20, %r20, 4;\nld.global.u8 %r21, [%rd10+{c}];\nshr.u32 %r21, %r21, 6;\nshl.b32 %r21, %r21, 4;\nor.b32 %r20, %r20, %r21;\ncvt.rn.f32.u32 %f11, %r20;",
            a = 4 + sb + 4,
            b = 4 + sb - 4,
            c = 4 + sb
        );
    }
}

fn q45k(five: bool, tile: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 0);
    half_at(&mut s, "%f4", 2);
    let qs = if five { 48 } else { 16 };
    for sb in 0..8 {
        scale_min(&mut s, sb);
        let _ = writeln!(s, "ld.global.u8 %r22, [%rd14+{}];", qs + (sb / 2) * 32);
        if sb % 2 == 0 {
            s.push_str("and.b32 %r22, %r22, 15;\n");
        } else {
            s.push_str("shr.u32 %r22, %r22, 4;\n");
        }
        if five {
            let _ = writeln!(
                s,
                "ld.global.u8 %r23, [%rd14+16];\nand.b32 %r23, %r23, {};\nsetp.ne.u32 %p2, %r23, 0;\n@%p2 add.u32 %r22, %r22, 16;",
                1u32 << sb
            );
        }
        s.push_str(
            "cvt.rn.f32.u32 %f6, %r22;\nmul.f32 %f8, %f3, %f10;\nmul.f32 %f9, %f4, %f11;\nneg.f32 %f9, %f9;\nfma.rn.f32 %f2, %f8, %f6, %f9;\n",
        );
        accumulate(&mut s, tile, sb * 128);
    }
    s
}

fn q6k(tile: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 208);
    for hf in 0..2 {
        for k in 0..4 {
            // Six bits: four in one half of a low byte and two in the high byte.
            let _ = writeln!(
                s,
                "ld.global.u8 %r20, [%rd14+{}];\nshr.u32 %r20, %r20, {};\nand.b32 %r20, %r20, 15;\nld.global.u8 %r22, [%rd14+{}];\nshr.u32 %r22, %r22, {};\nand.b32 %r22, %r22, 3;\nshl.b32 %r22, %r22, 4;\nor.b32 %r20, %r20, %r22;\nsub.s32 %r20, %r20, 32;\nld.global.s8 %r28, [%rd15+{}];\nmul.lo.s32 %r28, %r28, %r20;\ncvt.rn.f32.s32 %f6, %r28;\nmul.f32 %f2, %f3, %f6;",
                64 * hf + 32 * (k % 2),
                4 * (k / 2),
                128 + 32 * hf,
                2 * k,
                192 + 8 * hf + 2 * k,
            );
            accumulate(&mut s, tile, (128 * hf + 32 * k) * 4);
        }
    }
    s
}

/// Complete PTX module with entry `mm(w, x, y, rows, cols, row0, n, nblk, rb)`, which takes a
/// grid of `rows * ceil(n / tile)` warps.
pub fn module(k: &Kernel, tile: usize) -> String {
    // F32 and F16 lanes stride over single elements. The other lanes visit every block and
    // take their own element of each run of 32.
    let scalar = k.be == 1;
    let first = if scalar { "%r12" } else { "0" };
    let step = if scalar { 32 } else { 1 };
    let (stride, x_stride) = if scalar { (32 * k.bs, 32 * 4) } else { (k.bs, k.be * 4) };
    let lane_bytes = if scalar { k.bs } else { 1 };
    let extra = match k.ty {
        GgmlType::Q4_0 => "and.b32 %r14, %r12, 15;\n",
        GgmlType::Q6K => "shr.u32 %r14, %r12, 4;\n",
        _ => "mov.u32 %r14, 0;\n",
    };
    let block_start = if scalar { "%rd14" } else { "%rd5" };
    let mut pointers = String::new();
    let mut advance = String::new();
    let mut sums = String::new();
    let mut reduce = String::new();
    let mut store = String::new();
    for t in 0..tile {
        let p = 16 + t;
        // Tokens past the last one read it again and store nothing.
        let _ = write!(
            pointers,
            "add.u32 %r17, %r11, {t};\nmin.u32 %r17, %r17, %r19;\nmul.wide.u32 %rd6, %r17, %r2;\nshl.b64 %rd6, %rd6, 2;\nadd.u64 %rd{p}, %rd2, %rd6;\nadd.u64 %rd{p}, %rd{p}, %rd7;\n"
        );
        let _ = writeln!(advance, "add.u64 %rd{p}, %rd{p}, {x_stride};");
        let _ = writeln!(sums, "mov.f32 %a{t}, 0f00000000;");
        for by in [16, 8, 4, 2, 1] {
            let _ = write!(reduce, "shfl.sync.down.b32 %f1, %a{t}, {by}, 31, -1;\nadd.f32 %a{t}, %a{t}, %f1;\n");
        }
        let _ = write!(
            store,
            "add.u32 %r17, %r11, {t};\nsetp.lt.u32 %p3, %r17, %r4;\nmul.lo.u32 %r18, %r17, %r1;\nadd.u32 %r18, %r18, %r10;\nmul.wide.u32 %rd12, %r18, 4;\nadd.u64 %rd13, %rd3, %rd12;\n@%p3 st.global.f32 [%rd13], %a{t};\n"
        );
    }
    format!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry mm(
    .param .u64 pw,
    .param .u64 px,
    .param .u64 py,
    .param .u32 prows,
    .param .u32 pcols,
    .param .u32 prow0,
    .param .u32 pn,
    .param .u32 pnblk,
    .param .u32 prb
)
{{
    .reg .pred %p<8>;
    .reg .b16 %h<4>;
    .reg .b32 %r<48>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<24>;
    .reg .f32 %a<{tile}>;
    .reg .f32 %x<{tile}>;

    ld.param.u64 %rd1, [pw];
    ld.param.u64 %rd2, [px];
    ld.param.u64 %rd3, [py];
    ld.param.u32 %r1, [prows];
    ld.param.u32 %r2, [pcols];
    ld.param.u32 %r3, [prow0];
    ld.param.u32 %r4, [pn];
    ld.param.u32 %r5, [pnblk];
    ld.param.u32 %r6, [prb];
    mov.u32 %r7, %ctaid.x;
    mov.u32 %r12, %tid.x;
    // Row %r10 of this call and the first token %r11 of the tile.
    div.u32 %r9, %r7, %r1;
    mul.lo.u32 %r10, %r9, %r1;
    sub.u32 %r10, %r7, %r10;
    mul.lo.u32 %r11, %r9, {tile};
    add.u32 %r8, %r3, %r10;
    mul.wide.u32 %rd4, %r8, %r6;
    add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd14, %r12, {lane_bytes};
    add.u64 %rd14, %rd5, %rd14;
{extra}    cvt.u64.u32 %rd15, %r14;
    add.u64 %rd15, %rd5, %rd15;
    mul.lo.u32 %r16, %r12, 4;
    and.b32 %r16, %r16, 64;
    shr.u32 %r16, %r16, 4;
    mul.wide.u32 %rd7, %r12, 4;
    sub.u32 %r19, %r4, 1;
{pointers}{sums}    mov.u64 %rd10, {block_start};
    mov.u32 %r13, {first};
LOOP:
    setp.ge.u32 %p1, %r13, %r5;
    @%p1 bra REDUCE;
{body}    add.u64 %rd10, %rd10, {stride};
    add.u64 %rd14, %rd14, {stride};
    add.u64 %rd15, %rd15, {stride};
{advance}    add.u32 %r13, %r13, {step};
    bra LOOP;
REDUCE:
{reduce}    setp.ne.u32 %p4, %r12, 0;
    @%p4 bra DONE;
{store}DONE:
    ret;
}}
"#,
        body = body(k, tile)
    )
}
