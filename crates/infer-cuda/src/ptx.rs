//! PTX generation for the matrix kernels. There is no NVRTC on the gate machine, so the
//! kernels are emitted as text and JIT-compiled by the driver. One warp computes one row
//! for a tile of tokens. Each lane takes its own weights, so a weight is decoded once and
//! multiplied into one sum per token, and a shuffle reduction then adds up the lanes.
//! Block layouts follow ggml, as in the Vulkan kernels.

use infer_core::quant::GgmlType;
use std::fmt::Write;

/// Tokens that one warp computes together when there are several.
pub const TILE: usize = 8;

/// Warps per CTA (each warp computes one row and shares the `x` tile in shared memory).
pub const WARPS: usize = 4;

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
        GgmlType::F16 | GgmlType::Bf16 => (2, 1),
        GgmlType::Q8_0 => (34, 32),
        GgmlType::Q4_0 => (18, 32),
        GgmlType::Q4_1 => (20, 32),
        GgmlType::Q5_0 => (22, 32),
        GgmlType::Q5_1 => (24, 32),
        GgmlType::Mxfp4 => (17, 32),
        GgmlType::Iq4Nl => (18, 32),
        GgmlType::Iq4Xs => (136, 256),
        GgmlType::Q2K => (84, 256),
        GgmlType::Q3K => (110, 256),
        GgmlType::Q4K => (144, 256),
        GgmlType::Q5K => (176, 256),
        GgmlType::Q6K => (210, 256),
        _ => return None,
    };
    Some(Kernel { bs, be, ty })
}

/// Multiplies the weight in `%f2` into the sums of the tile, with the activations `off` bytes
/// after each of its pointers. When `sx_stride > 0`, reads from the shared-memory `x` tile at
/// `%rd28` (already offset by `lane * 4`); otherwise reads directly from global `%rd{16+t}`.
fn accumulate(s: &mut String, tile: usize, off: usize, sx_stride: usize) {
    if sx_stride > 0 {
        for t in 0..tile {
            let _ = writeln!(s, "ld.f32 %x{t}, [%rd28+{}];", t * sx_stride + off);
        }
    } else {
        for t in 0..tile {
            let _ = writeln!(s, "ld.global.f32 %x{t}, [%rd{}+{off}];", 16 + t);
        }
    }
    for t in 0..tile {
        let _ = writeln!(s, "fma.rn.f32 %a{t}, %f2, %x{t}, %a{t};");
    }
}

/// One step of the loop over a row. `%rd10` is the block, `%rd14` the block plus the lane
/// number, `%rd15` the block plus an offset that depends on the type, and `%r12` the lane.
fn body(k: &Kernel, tile: usize) -> String {
    let sx = if k.be > 1 { k.be * 4 } else { 0 };
    match k.ty {
        GgmlType::F32 => scalar("ld.global.f32 %f2, [%rd10];\n", tile),
        GgmlType::F16 => scalar("ld.global.u16 %h0, [%rd10];\ncvt.f32.f16 %f2, %h0;\n", tile),
        GgmlType::Bf16 => scalar("ld.global.u16 %r20, [%rd10];\nshl.b32 %r20, %r20, 16;\nmov.b32 %f2, %r20;\n", tile),
        GgmlType::Q8_0 => q8_0(tile, sx),
        GgmlType::Q4_0 => q4_0(tile, sx),
        GgmlType::Q4_1 => q4_1(tile, sx),
        GgmlType::Q5_0 => q5_0(tile, sx),
        GgmlType::Q5_1 => q5_1(tile, sx),
        GgmlType::Mxfp4 => mxfp4(tile, sx),
        GgmlType::Iq4Nl => iq4_nl(tile, sx),
        GgmlType::Iq4Xs => iq4_xs(tile, sx),
        GgmlType::Q2K => q2k(tile, sx),
        GgmlType::Q3K => q3k(tile, sx),
        GgmlType::Q4K => q45k(false, tile, sx),
        GgmlType::Q5K => q45k(true, tile, sx),
        _ => q6k(tile, sx),
    }
}

fn scalar(load: &str, tile: usize) -> String {
    let mut s = String::from(load);
    accumulate(&mut s, tile, 0, 0);
    s
}

fn half_at(s: &mut String, dst: &str, off: usize) {
    let _ = writeln!(s, "ld.global.u16 %h0, [%rd10+{off}];\ncvt.f32.f16 {dst}, %h0;");
}

fn q8_0(tile: usize, sx: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 0);
    s.push_str("ld.global.s8 %r20, [%rd14+2];\ncvt.rn.f32.s32 %f5, %r20;\nmul.f32 %f2, %f3, %f5;\n");
    accumulate(&mut s, tile, 0, sx);
    s
}

/// A byte holds element `j` in its low half and element `j + 16` in its high half.
fn q4_0(tile: usize, sx: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 0);
    s.push_str(
        "ld.global.u8 %r20, [%rd15+2];\nshr.u32 %r20, %r20, %r16;\nand.b32 %r20, %r20, 15;\nsub.s32 %r20, %r20, 8;\ncvt.rn.f32.s32 %f5, %r20;\nmul.f32 %f2, %f3, %f5;\n",
    );
    accumulate(&mut s, tile, 0, sx);
    s
}

/// Unsigned 4-bit weights with f16 scale `d` and f16 min `m`: `q * d + m`.
fn q4_1(tile: usize, sx: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 0);
    half_at(&mut s, "%f4", 2);
    s.push_str(
        "ld.global.u8 %r20, [%rd15+4];\nshr.u32 %r20, %r20, %r16;\nand.b32 %r20, %r20, 15;\ncvt.rn.f32.u32 %f5, %r20;\nfma.rn.f32 %f2, %f5, %f3, %f4;\n",
    );
    accumulate(&mut s, tile, 0, sx);
    s
}

/// Signed 5-bit weights (`-16..15`) with f16 scale `d`. `qh` is loaded as two u16s because
/// block size 22 is only 2-byte aligned.
fn q5_0(tile: usize, sx: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 0);
    s.push_str(
        "ld.global.u16 %r21, [%rd10+2];\nld.global.u16 %r22, [%rd10+4];\nshl.b32 %r22, %r22, 16;\nor.b32 %r21, %r21, %r22;\nshr.u32 %r21, %r21, %r12;\nand.b32 %r21, %r21, 1;\nshl.b32 %r21, %r21, 4;\nld.global.u8 %r20, [%rd15+6];\nshr.u32 %r20, %r20, %r16;\nand.b32 %r20, %r20, 15;\nor.b32 %r20, %r20, %r21;\nsub.s32 %r20, %r20, 16;\ncvt.rn.f32.s32 %f5, %r20;\nmul.f32 %f2, %f3, %f5;\n",
    );
    accumulate(&mut s, tile, 0, sx);
    s
}

/// Unsigned 5-bit weights (`0..31`) with f16 scale `d` and f16 min `m`: `q * d + m`.
fn q5_1(tile: usize, sx: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 0);
    half_at(&mut s, "%f4", 2);
    s.push_str(
        "ld.global.u32 %r21, [%rd10+4];\nshr.u32 %r21, %r21, %r12;\nand.b32 %r21, %r21, 1;\nshl.b32 %r21, %r21, 4;\nld.global.u8 %r20, [%rd15+8];\nshr.u32 %r20, %r20, %r16;\nand.b32 %r20, %r20, 15;\nor.b32 %r20, %r20, %r21;\ncvt.rn.f32.u32 %f5, %r20;\nfma.rn.f32 %f2, %f5, %f3, %f4;\n",
    );
    accumulate(&mut s, tile, 0, sx);
    s
}

/// E8M0 halved scale (`2^(e-128)`) with doubled FP4 E2M1 codebook packed into `0xC864_3210`
/// (magnitudes `[0, 1, 2, 3, 4, 6, 8, 12]`, bit 3 is sign). Byte-only loads for 17-byte blocks.
fn mxfp4(tile: usize, sx: usize) -> String {
    let mut s = String::new();
    s.push_str(
        "ld.global.u8 %r20, [%rd10];\nsetp.lt.u32 %p2, %r20, 2;\nmov.u32 %r21, 2097152;\nshl.b32 %r21, %r21, %r20;\nsub.u32 %r22, %r20, 1;\nshl.b32 %r22, %r22, 23;\nselp.u32 %r20, %r21, %r22, %p2;\nmov.b32 %f3, %r20;\nld.global.u8 %r20, [%rd15+1];\nshr.u32 %r20, %r20, %r16;\nand.b32 %r20, %r20, 15;\nand.b32 %r21, %r20, 7;\nshl.b32 %r21, %r21, 2;\nmov.u32 %r22, 3362009616;\nshr.u32 %r22, %r22, %r21;\nand.b32 %r22, %r22, 15;\nneg.s32 %r23, %r22;\nsetp.ge.u32 %p2, %r20, 8;\nselp.s32 %r22, %r23, %r22, %p2;\ncvt.rn.f32.s32 %f5, %r22;\nmul.f32 %f2, %f3, %f5;\n",
    );
    accumulate(&mut s, tile, 0, sx);
    s
}

/// Emits a non-linear 4-bit codebook lookup for `KVALUES_IQ4NL` on the nibble in `%r20`,
/// writing the signed float value into `%f5`. Uses `%rd24`, `%rd25`, `%r21`, `%p2`.
fn iq4_lut(s: &mut String) {
    s.push_str(
        "mov.u64 %rd24, 0xF6EADDCFBFAD9881;\nmov.u64 %rd25, 0x7159453526190D01;\nsetp.ge.u32 %p2, %r20, 8;\nselp.u64 %rd24, %rd25, %rd24, %p2;\nand.b32 %r21, %r20, 7;\nshl.b32 %r21, %r21, 3;\nshr.u64 %rd24, %rd24, %r21;\ncvt.u32.u64 %r21, %rd24;\nand.b32 %r21, %r21, 255;\nshl.b32 %r21, %r21, 24;\nshr.s32 %r21, %r21, 24;\ncvt.rn.f32.s32 %f5, %r21;\n",
    );
}

/// 18-byte blocks (f16 scale + 16 nibble bytes). Byte-only loads for qs, u16 for scale.
fn iq4_nl(tile: usize, sx: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 0);
    s.push_str("ld.global.u8 %r20, [%rd15+2];\nshr.u32 %r20, %r20, %r16;\nand.b32 %r20, %r20, 15;\n");
    iq4_lut(&mut s);
    s.push_str("mul.f32 %f2, %f3, %f5;\n");
    accumulate(&mut s, tile, 0, sx);
    s
}

/// 136-byte super-blocks (f16 `d`, u16 `sh`, 4B `sl`, 128B `qs`).
fn iq4_xs(tile: usize, sx: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 0);
    s.push_str("ld.global.u16 %r28, [%rd10+2];\n");
    for ib in 0..8 {
        let _ = writeln!(
            s,
            "ld.global.u8 %r20, [%rd10+{}];\nshr.u32 %r20, %r20, {};\nand.b32 %r20, %r20, 15;\nshr.u32 %r21, %r28, {};\nand.b32 %r21, %r21, 3;\nshl.b32 %r21, %r21, 4;\nor.b32 %r20, %r20, %r21;\nsub.s32 %r20, %r20, 32;\ncvt.rn.f32.s32 %f4, %r20;\nmul.f32 %f4, %f3, %f4;\nld.global.u8 %r20, [%rd15+{}];\nshr.u32 %r20, %r20, %r16;\nand.b32 %r20, %r20, 15;",
            4 + ib / 2,
            4 * (ib % 2),
            2 * ib,
            8 + ib * 16,
        );
        iq4_lut(&mut s);
        s.push_str("mul.f32 %f2, %f4, %f5;\n");
        accumulate(&mut s, tile, ib * 128, sx);
    }
    s
}

/// 84-byte super-blocks (16B `sc`, 64B `qs`, f16 `d`, f16 `dmin`).
/// `%rd15` holds `block + (lane >> 4)`, `%rd14` holds `block + lane`.
fn q2k(tile: usize, sx: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 80);
    half_at(&mut s, "%f4", 82);
    for n in 0..2 {
        for sh in 0..4 {
            let _ = writeln!(
                s,
                "ld.global.u8 %r20, [%rd15+{}];\nand.b32 %r21, %r20, 15;\nshr.u32 %r20, %r20, 4;\ncvt.rn.f32.u32 %f6, %r21;\ncvt.rn.f32.u32 %f7, %r20;\nmul.f32 %f8, %f3, %f6;\nmul.f32 %f9, %f4, %f7;\nneg.f32 %f9, %f9;\nld.global.u8 %r22, [%rd14+{}];\nshr.u32 %r22, %r22, {};\nand.b32 %r22, %r22, 3;\ncvt.rn.f32.u32 %f5, %r22;\nfma.rn.f32 %f2, %f8, %f5, %f9;",
                (n * 4 + sh) * 2,
                16 + n * 32,
                sh * 2,
            );
            accumulate(&mut s, tile, n * 512 + sh * 128, sx);
        }
    }
    s
}

/// Loads a little-endian `u32` at `[%rd10 + off]` using byte loads (safe for 110-byte blocks).
fn load_u32_bytes(s: &mut String, dst: &str, off: usize) {
    let _ = writeln!(
        s,
        "ld.global.u8 {dst}, [%rd10+{off}];\nld.global.u8 %r21, [%rd10+{}];\nshl.b32 %r21, %r21, 8;\nor.b32 {dst}, {dst}, %r21;\nld.global.u8 %r21, [%rd10+{}];\nshl.b32 %r21, %r21, 16;\nor.b32 {dst}, {dst}, %r21;\nld.global.u8 %r21, [%rd10+{}];\nshl.b32 %r21, %r21, 24;\nor.b32 {dst}, {dst}, %r21;",
        off + 1,
        off + 2,
        off + 3,
    );
}

/// 110-byte super-blocks (32B `hm`, 64B `qs`, 12B packed `scales`, f16 `d_all`).
/// Uses byte loads for `scales` because 110 is only 2-byte aligned.
fn q3k(tile: usize, sx: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 108);
    load_u32_bytes(&mut s, "%r24", 96);
    load_u32_bytes(&mut s, "%r25", 100);
    load_u32_bytes(&mut s, "%r26", 104);
    // Unpack 16 signed 6-bit scales (in four u32 words %r27..%r30), matching infer-core.
    s.push_str(
        "and.b32 %r27, %r24, 252645135;\nand.b32 %r21, %r26, 50529027;\nshl.b32 %r21, %r21, 4;\nor.b32 %r27, %r27, %r21;\nand.b32 %r28, %r25, 252645135;\nshr.u32 %r21, %r26, 2;\nand.b32 %r21, %r21, 50529027;\nshl.b32 %r21, %r21, 4;\nor.b32 %r28, %r28, %r21;\nshr.u32 %r29, %r24, 4;\nand.b32 %r29, %r29, 252645135;\nshr.u32 %r21, %r26, 4;\nand.b32 %r21, %r21, 50529027;\nshl.b32 %r21, %r21, 4;\nor.b32 %r29, %r29, %r21;\nshr.u32 %r30, %r25, 4;\nand.b32 %r30, %r30, 252645135;\nshr.u32 %r21, %r26, 6;\nand.b32 %r21, %r21, 50529027;\nshl.b32 %r21, %r21, 4;\nor.b32 %r30, %r30, %r21;\nld.global.u8 %r23, [%rd14];\nshl.b32 %r31, %r14, 3;\n",
    );
    for n in 0..2 {
        for sh in 0..4 {
            let g = n * 4 + sh;
            let aux_reg = 27 + g / 2;
            let base_shift = (g % 2) * 16;
            let _ = writeln!(
                s,
                "add.u32 %r21, %r31, {base_shift};\nshr.u32 %r20, %r{aux_reg}, %r21;\nand.b32 %r20, %r20, 255;\nshl.b32 %r20, %r20, 24;\nshr.s32 %r20, %r20, 24;\nsub.s32 %r20, %r20, 32;\ncvt.rn.f32.s32 %f4, %r20;\nmul.f32 %f4, %f3, %f4;\nld.global.u8 %r22, [%rd14+{}];\nshr.u32 %r22, %r22, {};\nand.b32 %r22, %r22, 3;\nand.b32 %r21, %r23, {};\nsetp.eq.u32 %p2, %r21, 0;\n@%p2 sub.s32 %r22, %r22, 4;\ncvt.rn.f32.s32 %f5, %r22;\nmul.f32 %f2, %f4, %f5;",
                32 + n * 32,
                sh * 2,
                1u32 << g,
            );
            accumulate(&mut s, tile, n * 512 + sh * 128, sx);
        }
    }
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

fn q45k(five: bool, tile: usize, sx: usize) -> String {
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
        accumulate(&mut s, tile, sb * 128, sx);
    }
    s
}

fn q6k(tile: usize, sx: usize) -> String {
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
            accumulate(&mut s, tile, (128 * hf + 32 * k) * 4, sx);
        }
    }
    s
}

/// Complete PTX module with entry `mm(w, x, y, rows, cols, row0, n, nblk, rb)`, which takes a
/// grid of `ceil(rows / WARPS) * ceil(n / tile)` CTAs of `32 * WARPS` threads.
/// Block-quantized types cooperatively load each block's `x` tile into shared memory so all
/// `WARPS` rows in a CTA reuse it.
pub fn module(k: &Kernel, tile: usize) -> String {
    // F32, F16 and Bf16 lanes stride over single elements without shared memory/barriers so
    // odd widths never deadlock. Block-quantized types share one `x` tile across WARPS rows.
    let scalar = k.be == 1;
    let first = if scalar { "%r12" } else { "0" };
    let step = if scalar { 32 } else { 1 };
    let (stride, x_stride) = if scalar { (32 * k.bs, 32 * 4) } else { (k.bs, k.be * 4) };
    let lane_bytes = if scalar { k.bs } else { 1 };
    let extra = match k.ty {
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Mxfp4 | GgmlType::Iq4Nl | GgmlType::Iq4Xs => {
            "and.b32 %r14, %r12, 15;\n"
        }
        GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q6K => "shr.u32 %r14, %r12, 4;\n",
        _ => "mov.u32 %r14, 0;\n",
    };
    let block_start = if scalar { "%rd14" } else { "%rd5" };
    let sx_decl = if scalar { String::new() } else { format!("    .shared .align 16 .b8 sx[{}];\n", tile * k.be * 4) };
    let sx_init = if scalar { String::new() } else { "    cvta.shared.u64 %rd26, sx;\n    add.u64 %rd28, %rd26, %rd7;\n".to_string() };
    let mut coop_load = String::new();
    let end_barrier = if scalar { "" } else { "    bar.sync 0;\n" };
    if !scalar {
        if k.be == 256 {
            for t in 0..tile {
                let base_off = t * k.be * 4;
                let _ = write!(
                    coop_load,
                    "    mul.wide.u32 %rd27, %r32, 4;\n    add.u64 %rd24, %rd{p}, %rd27;\n    add.u64 %rd25, %rd26, %rd27;\n    ld.global.f32 %f0, [%rd24];\n    st.f32 [%rd25+{base_off}], %f0;\n    ld.global.f32 %f0, [%rd24+512];\n    st.f32 [%rd25+{}], %f0;\n",
                    base_off + 512,
                    p = 16 + t,
                );
            }
        } else if tile == 1 {
            coop_load.push_str(
                "    setp.eq.u32 %p6, %r33, 0;\n    @%p6 add.u64 %rd24, %rd16, %rd7;\n    @%p6 ld.global.f32 %f0, [%rd24];\n    @%p6 st.f32 [%rd28], %f0;\n",
            );
        } else {
            for half in 0..tile.div_ceil(WARPS) {
                for w in 0..WARPS {
                    let t = half * WARPS + w;
                    if t < tile {
                        let _ = write!(
                            coop_load,
                            "    setp.eq.u32 %p6, %r33, {w};\n    @%p6 add.u64 %rd24, %rd{p}, %rd7;\n    @%p6 ld.global.f32 %f0, [%rd24];\n    @%p6 st.f32 [%rd28+{}], %f0;\n",
                            t * k.be * 4,
                            p = 16 + t,
                        );
                    }
                }
            }
        }
        coop_load.push_str("    bar.sync 0;\n");
    }
    let mut pointers = String::new();
    let mut advance = String::new();
    let mut sums = String::new();
    let mut reduce = String::new();
    let mut store = String::new();
    for t in 0..tile {
        let p = 16 + t;
        // Tokens past the last one read it again and store nothing.
        let add_lane = if scalar { format!("add.u64 %rd{p}, %rd{p}, %rd7;\n") } else { String::new() };
        let _ = write!(
            pointers,
            "add.u32 %r17, %r11, {t};\nmin.u32 %r17, %r17, %r19;\nmul.wide.u32 %rd6, %r17, %r2;\nshl.b64 %rd6, %rd6, 2;\nadd.u64 %rd{p}, %rd2, %rd6;\n{add_lane}"
        );
        let _ = writeln!(advance, "add.u64 %rd{p}, %rd{p}, {x_stride};");
        let _ = writeln!(sums, "mov.f32 %a{t}, 0f00000000;");
        for by in [16, 8, 4, 2, 1] {
            let _ = write!(reduce, "shfl.sync.down.b32 %f1, %a{t}, {by}, 31, -1;\nadd.f32 %a{t}, %a{t}, %f1;\n");
        }
        let _ = write!(
            store,
            "add.u32 %r17, %r11, {t};\nsetp.lt.u32 %p3, %r17, %r4;\nand.pred %p3, %p3, %p5;\nmul.lo.u32 %r18, %r17, %r1;\nadd.u32 %r18, %r18, %r10;\nmul.wide.u32 %rd12, %r18, 4;\nadd.u64 %rd13, %rd3, %rd12;\n@%p3 st.global.f32 [%rd13], %a{t};\n"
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
{sx_decl}    .reg .pred %p<8>;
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
    mov.u32 %r32, %tid.x;
    shr.u32 %r33, %r32, 5;
    and.b32 %r12, %r32, 31;
    // Row %r10 of this call (across WARPS warps/CTA) and the first token %r11 of the tile.
    add.u32 %r34, %r1, {warps_m1};
    div.u32 %r34, %r34, {WARPS};
    div.u32 %r9, %r7, %r34;
    mul.lo.u32 %r10, %r9, %r34;
    sub.u32 %r10, %r7, %r10;
    mul.lo.u32 %r10, %r10, {WARPS};
    add.u32 %r10, %r10, %r33;
    setp.lt.u32 %p5, %r10, %r1;
    mul.lo.u32 %r11, %r9, {tile};
    // Clamp row index for tail warps so they stay in-bounds and still hit bar.sync 0.
    sub.u32 %r35, %r1, 1;
    min.u32 %r8, %r10, %r35;
    add.u32 %r8, %r3, %r8;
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
{pointers}{sx_init}{sums}    mov.u64 %rd10, {block_start};
    mov.u32 %r13, {first};
LOOP:
    setp.ge.u32 %p1, %r13, %r5;
    @%p1 bra REDUCE;
{coop_load}{body}    add.u64 %rd10, %rd10, {stride};
    add.u64 %rd14, %rd14, {stride};
    add.u64 %rd15, %rd15, {stride};
{advance}    add.u32 %r13, %r13, {step};
{end_barrier}    bra LOOP;
REDUCE:
{reduce}    setp.ne.u32 %p4, %r12, 0;
    @%p4 bra DONE;
{store}DONE:
    ret;
}}
"#,
        warps_m1 = WARPS - 1,
        body = body(k, tile)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use infer_core::quant::dequantize_row;

    const ALL: [GgmlType; 16] = [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Bf16,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Mxfp4,
        GgmlType::Iq4Nl,
        GgmlType::Iq4Xs,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
    ];

    fn check_reg_bounds(src: &str, prefix: &str, limit: usize, ctx: &str) {
        let mut rest = src;
        while let Some(pos) = rest.find(prefix) {
            rest = &rest[pos + prefix.len()..];
            let digits_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            if digits_len == 0 {
                continue;
            }
            let num: usize = rest[..digits_len].parse().unwrap();
            assert!(num < limit, "{ctx}: register {prefix}{num} >= limit {limit}");
            rest = &rest[digits_len..];
        }
    }

    #[test]
    fn kernel_layouts_match_core() {
        for ty in ALL {
            let k = kernel(ty).unwrap_or_else(|| panic!("missing kernel for {ty:?}"));
            assert_eq!(k.bs, ty.type_size(), "{ty:?} block bytes");
            assert_eq!(k.be, ty.block_size(), "{ty:?} block elems");
        }
    }

    #[test]
    fn generated_ptx_is_well_formed() {
        for ty in ALL {
            let k = kernel(ty).unwrap();
            for tile in [1usize, TILE] {
                let src = module(&k, tile);
                let ctx = format!("{ty:?} tile={tile}");
                assert!(src.contains(".version 7.0"), "{ctx}: missing version");
                assert!(src.contains(".target sm_52"), "{ctx}: missing target");
                assert!(src.contains(".visible .entry mm("), "{ctx}: missing entry");
                assert!(!src.contains("bf16"), "{ctx}: sm_52 does not support bf16 PTX ops");
                let opens = src.bytes().filter(|&b| b == b'{').count();
                let closes = src.bytes().filter(|&b| b == b'}').count();
                assert_eq!(opens, closes, "{ctx}: unbalanced braces");
                for line in src.lines() {
                    let t = line.trim();
                    if let Some(target) = t.strip_prefix("bra ").or_else(|| t.split_once("bra ").map(|(_, r)| r)) {
                        let lbl = target.trim_end_matches(';');
                        assert!(src.contains(&format!("{lbl}:")), "{ctx}: missing label {lbl}");
                    }
                }
                check_reg_bounds(&src, "%r", 48, &ctx);
                check_reg_bounds(&src, "%rd", 32, &ctx);
                check_reg_bounds(&src, "%f", 24, &ctx);
                check_reg_bounds(&src, "%h", 4, &ctx);
                check_reg_bounds(&src, "%p", 8, &ctx);
                check_reg_bounds(&src, "%a", tile, &ctx);
                check_reg_bounds(&src, "%x", tile, &ctx);
                if k.bs % 4 != 0 {
                    assert!(!src.contains("ld.global.u32"), "{ctx}: unaligned u32 load for block size {}", k.bs);
                }
                if k.bs % 2 != 0 {
                    assert!(!src.contains("ld.global.u16"), "{ctx}: unaligned u16 load for block size {}", k.bs);
                }
                if k.be > 1 {
                    assert!(src.contains(".shared .align 16 .b8 sx["), "{ctx}: missing shared x tile");
                    assert!(src.contains("bar.sync 0;"), "{ctx}: missing CTA barrier");
                }
            }
        }
    }

    #[test]
    fn new_quant_math_matches_dequantize_row() {
        // Verify the exact bit-level formulas emitted in PTX against infer-core.
        // 1. BF16: u16 << 16 reinterpreted as f32.
        for bits in (0u16..=u16::MAX).step_by(257) {
            let src = bits.to_le_bytes();
            let mut want = [0f32; 1];
            dequantize_row(GgmlType::Bf16, &src, &mut want);
            let got = f32::from_bits((bits as u32) << 16);
            assert_eq!(got.to_bits(), want[0].to_bits(), "bf16 bits={bits:#x}");
        }

        // 2. Q4_1, Q5_0, Q5_1 over multiple blocks (odd count = 3 blocks = 96 elems).
        let blocks = 3usize;
        let mut s = 42u64;
        let mut next_u8 = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 56) as u8
        };

        // Q4_1
        fn f16_to_f32(bits: u16) -> f32 {
            let s = ((bits & 0x8000) as u32) << 16;
            let e = ((bits >> 10) & 0x1F) as u32;
            let m = (bits & 0x03FF) as u32;
            f32::from_bits(s | ((e + 112) << 23) | (m << 13))
        }
        let mut raw = vec![0u8; blocks * 20];
        for b in raw.chunks_exact_mut(20) {
            for x in b.iter_mut() {
                *x = next_u8();
            }
            let d = 0x3400u16 + (next_u8() as u16) * 2;
            let m = 0x3000u16 + (next_u8() as u16) * 2;
            b[0..2].copy_from_slice(&d.to_le_bytes());
            b[2..4].copy_from_slice(&m.to_le_bytes());
        }
        let mut want = vec![0f32; blocks * 32];
        dequantize_row(GgmlType::Q4_1, &raw, &mut want);
        for (bi, b) in raw.chunks_exact(20).enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            let m = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
            for lane in 0..32usize {
                let shift = ((lane * 4) & 64) >> 4;
                let q = ((b[4 + (lane & 15)] >> shift) & 15) as f32;
                let got = q.mul_add(d, m);
                assert_eq!(got.to_bits(), want[bi * 32 + lane].to_bits(), "Q4_1 b={bi} lane={lane}");
            }
        }

        // Q5_0
        let mut raw = vec![0u8; blocks * 22];
        for b in raw.chunks_exact_mut(22) {
            for x in b.iter_mut() {
                *x = next_u8();
            }
            let d = 0x3400u16 + (next_u8() as u16) * 2;
            b[0..2].copy_from_slice(&d.to_le_bytes());
        }
        dequantize_row(GgmlType::Q5_0, &raw, &mut want);
        for (bi, b) in raw.chunks_exact(22).enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            let qh_lo = u16::from_le_bytes([b[2], b[3]]) as u32;
            let qh_hi = u16::from_le_bytes([b[4], b[5]]) as u32;
            let qh = qh_lo | (qh_hi << 16);
            for lane in 0..32usize {
                let shift = ((lane * 4) & 64) >> 4;
                let hi = ((qh >> lane) & 1) << 4;
                let lo = ((b[6 + (lane & 15)] >> shift) & 15) as u32;
                let q = ((lo | hi) as i32 - 16) as f32;
                let got = d * q;
                assert_eq!(got.to_bits(), want[bi * 32 + lane].to_bits(), "Q5_0 b={bi} lane={lane}");
            }
        }

        // Q5_1
        let mut raw = vec![0u8; blocks * 24];
        for b in raw.chunks_exact_mut(24) {
            for x in b.iter_mut() {
                *x = next_u8();
            }
            let d = 0x3400u16 + (next_u8() as u16) * 2;
            let m = 0x3000u16 + (next_u8() as u16) * 2;
            b[0..2].copy_from_slice(&d.to_le_bytes());
            b[2..4].copy_from_slice(&m.to_le_bytes());
        }
        dequantize_row(GgmlType::Q5_1, &raw, &mut want);
        for (bi, b) in raw.chunks_exact(24).enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            let m = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
            let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            for lane in 0..32usize {
                let shift = ((lane * 4) & 64) >> 4;
                let hi = ((qh >> lane) & 1) << 4;
                let lo = ((b[8 + (lane & 15)] >> shift) & 15) as u32;
                let q = (lo | hi) as f32;
                let got = q.mul_add(d, m);
                assert_eq!(got.to_bits(), want[bi * 32 + lane].to_bits(), "Q5_1 b={bi} lane={lane}");
            }
        }

        // MXFP4: check every E8M0 byte (0..=255) and every 4-bit nibble (0..=15).
        let mut raw = vec![0u8; 256 * 17];
        for e in 0..256usize {
            let b = &mut raw[e * 17..(e + 1) * 17];
            b[0] = e as u8;
            for j in 0..16 {
                let lo = j as u8;
                let hi = (15 - j) as u8;
                b[1 + j] = lo | (hi << 4);
            }
        }
        let mut want = vec![0f32; 256 * 32];
        dequantize_row(GgmlType::Mxfp4, &raw, &mut want);
        for e in 0..256usize {
            let b = &raw[e * 17..(e + 1) * 17];
            let eb = b[0] as u32;
            let scale_bits = if eb < 2 { 0x0020_0000u32 << eb } else { (eb - 1) << 23 };
            let d = f32::from_bits(scale_bits);
            for lane in 0..32usize {
                let shift = ((lane * 4) & 64) >> 4;
                let q = ((b[1 + (lane & 15)] >> shift) & 15) as u32;
                let mag = ((0xC864_3210u32 >> ((q & 7) << 2)) & 15) as i32;
                let val = if q >= 8 { -mag } else { mag } as f32;
                let got = d * val;
                assert_eq!(got.to_bits(), want[e * 32 + lane].to_bits(), "MXFP4 e={e} lane={lane}");
            }
        }

        // IQ4_NL LUT bit-packed constants match dequantize_row across all 16 indices.
        const LUT_LO: u64 = 0xF6EA_DDCF_BFAD_9881;
        const LUT_HI: u64 = 0x7159_4535_2619_0D01;
        let lut = |q: u32| -> i32 {
            let word = if q >= 8 { LUT_HI } else { LUT_LO };
            (((word >> ((q & 7) << 3)) as u32 & 255) << 24) as i32 >> 24
        };
        let mut raw = vec![0u8; 18];
        let d_bits = 0x3C00u16; // 1.0
        raw[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for j in 0..16 {
            raw[2 + j] = (j as u8) | ((15 - j as u8) << 4);
        }
        let mut want = vec![0f32; 32];
        dequantize_row(GgmlType::Iq4Nl, &raw, &mut want);
        for lane in 0..32usize {
            let shift = ((lane * 4) & 64) >> 4;
            let q = ((raw[2 + (lane & 15)] >> shift) & 15) as u32;
            let got = lut(q) as f32;
            assert_eq!(got.to_bits(), want[lane].to_bits(), "IQ4_NL lane={lane}");
        }

        // IQ4_XS: 2 super-blocks (512 elems).
        let mut raw = vec![0u8; 2 * 136];
        for b in raw.chunks_exact_mut(136) {
            for x in b.iter_mut() {
                *x = next_u8();
            }
            b[0..2].copy_from_slice(&(0x3400u16 + (next_u8() as u16) * 2).to_le_bytes());
        }
        let mut want = vec![0f32; 2 * 256];
        dequantize_row(GgmlType::Iq4Xs, &raw, &mut want);
        for (bi, b) in raw.chunks_exact(136).enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            let sh = u16::from_le_bytes([b[2], b[3]]) as u32;
            for ib in 0..8usize {
                let lo = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) as u32;
                let hi = ((sh >> (2 * ib)) & 3) << 4;
                let dl = d * ((lo | hi) as i32 - 32) as f32;
                for lane in 0..32usize {
                    let shift = ((lane * 4) & 64) >> 4;
                    let q = ((b[8 + ib * 16 + (lane & 15)] >> shift) & 15) as u32;
                    let got = dl * lut(q) as f32;
                    assert_eq!(got.to_bits(), want[bi * 256 + ib * 32 + lane].to_bits(), "IQ4_XS b={bi} ib={ib} lane={lane}");
                }
            }
        }

        // Q2_K: 2 super-blocks.
        let mut raw = vec![0u8; 2 * 84];
        for b in raw.chunks_exact_mut(84) {
            for x in b.iter_mut() {
                *x = next_u8();
            }
            b[80..82].copy_from_slice(&(0x3400u16 + (next_u8() as u16) * 2).to_le_bytes());
            b[82..84].copy_from_slice(&(0x3000u16 + (next_u8() as u16) * 2).to_le_bytes());
        }
        dequantize_row(GgmlType::Q2K, &raw, &mut want);
        for (bi, b) in raw.chunks_exact(84).enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([b[80], b[81]]));
            let dmin = f16_to_f32(u16::from_le_bytes([b[82], b[83]]));
            for n in 0..2usize {
                for sh in 0..4usize {
                    for lane in 0..32usize {
                        let hf = lane >> 4;
                        let sc = b[(n * 4 + sh) * 2 + hf];
                        let dl = d * (sc & 15) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        let q = ((b[16 + n * 32 + lane] >> (sh * 2)) & 3) as f32;
                        let got = dl.mul_add(q, -ml);
                        assert_eq!(
                            got.to_bits(),
                            want[bi * 256 + n * 128 + sh * 32 + lane].to_bits(),
                            "Q2K b={bi} n={n} sh={sh} lane={lane}"
                        );
                    }
                }
            }
        }

        // Q3_K: 2 super-blocks.
        let mut raw = vec![0u8; 2 * 110];
        for b in raw.chunks_exact_mut(110) {
            for x in b.iter_mut() {
                *x = next_u8();
            }
            b[108..110].copy_from_slice(&(0x3400u16 + (next_u8() as u16) * 2).to_le_bytes());
        }
        dequantize_row(GgmlType::Q3K, &raw, &mut want);
        for (bi, b) in raw.chunks_exact(110).enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([b[108], b[109]]));
            let a0 = u32::from_le_bytes([b[96], b[97], b[98], b[99]]);
            let a1 = u32::from_le_bytes([b[100], b[101], b[102], b[103]]);
            let tmp = u32::from_le_bytes([b[104], b[105], b[106], b[107]]);
            let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
            let aux = [
                (a0 & k2) | ((tmp & k1) << 4),
                (a1 & k2) | (((tmp >> 2) & k1) << 4),
                ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4),
                ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4),
            ];
            for n in 0..2usize {
                for sh in 0..4usize {
                    let g = n * 4 + sh;
                    for lane in 0..32usize {
                        let hf = lane >> 4;
                        let bit_off = (g % 2) * 16 + hf * 8;
                        let sv = (((aux[g / 2] >> bit_off) & 255) << 24) as i32 >> 24;
                        let dl = d * (sv - 32) as f32;
                        let mut q = ((b[32 + n * 32 + lane] >> (sh * 2)) & 3) as i32;
                        if (b[lane] & (1u8 << g)) == 0 {
                            q -= 4;
                        }
                        let got = dl * q as f32;
                        assert_eq!(got.to_bits(), want[bi * 256 + n * 128 + sh * 32 + lane].to_bits(), "Q3K b={bi} g={g} lane={lane}");
                    }
                }
            }
        }
    }
}
