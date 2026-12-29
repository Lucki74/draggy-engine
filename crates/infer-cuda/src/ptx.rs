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
        GgmlType::F16 | GgmlType::Bf16 => (2, 1),
        GgmlType::Q8_0 => (34, 32),
        GgmlType::Q4_0 => (18, 32),
        GgmlType::Q4_1 => (20, 32),
        GgmlType::Q5_0 => (22, 32),
        GgmlType::Q5_1 => (24, 32),
        GgmlType::Mxfp4 => (17, 32),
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
        GgmlType::Bf16 => scalar("ld.global.u16 %r20, [%rd10];\nshl.b32 %r20, %r20, 16;\nmov.b32 %f2, %r20;\n", tile),
        GgmlType::Q8_0 => q8_0(tile),
        GgmlType::Q4_0 => q4_0(tile),
        GgmlType::Q4_1 => q4_1(tile),
        GgmlType::Q5_0 => q5_0(tile),
        GgmlType::Q5_1 => q5_1(tile),
        GgmlType::Mxfp4 => mxfp4(tile),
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

/// Unsigned 4-bit weights with f16 scale `d` and f16 min `m`: `q * d + m`.
fn q4_1(tile: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 0);
    half_at(&mut s, "%f4", 2);
    s.push_str(
        "ld.global.u8 %r20, [%rd15+4];\nshr.u32 %r20, %r20, %r16;\nand.b32 %r20, %r20, 15;\ncvt.rn.f32.u32 %f5, %r20;\nfma.rn.f32 %f2, %f5, %f3, %f4;\n",
    );
    accumulate(&mut s, tile, 0);
    s
}

/// Signed 5-bit weights (`-16..15`) with f16 scale `d`. `qh` is loaded as two u16s because
/// block size 22 is only 2-byte aligned.
fn q5_0(tile: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 0);
    s.push_str(
        "ld.global.u16 %r21, [%rd10+2];\nld.global.u16 %r22, [%rd10+4];\nshl.b32 %r22, %r22, 16;\nor.b32 %r21, %r21, %r22;\nshr.u32 %r21, %r21, %r12;\nand.b32 %r21, %r21, 1;\nshl.b32 %r21, %r21, 4;\nld.global.u8 %r20, [%rd15+6];\nshr.u32 %r20, %r20, %r16;\nand.b32 %r20, %r20, 15;\nor.b32 %r20, %r20, %r21;\nsub.s32 %r20, %r20, 16;\ncvt.rn.f32.s32 %f5, %r20;\nmul.f32 %f2, %f3, %f5;\n",
    );
    accumulate(&mut s, tile, 0);
    s
}

/// Unsigned 5-bit weights (`0..31`) with f16 scale `d` and f16 min `m`: `q * d + m`.
fn q5_1(tile: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 0);
    half_at(&mut s, "%f4", 2);
    s.push_str(
        "ld.global.u32 %r21, [%rd10+4];\nshr.u32 %r21, %r21, %r12;\nand.b32 %r21, %r21, 1;\nshl.b32 %r21, %r21, 4;\nld.global.u8 %r20, [%rd15+8];\nshr.u32 %r20, %r20, %r16;\nand.b32 %r20, %r20, 15;\nor.b32 %r20, %r20, %r21;\ncvt.rn.f32.u32 %f5, %r20;\nfma.rn.f32 %f2, %f5, %f3, %f4;\n",
    );
    accumulate(&mut s, tile, 0);
    s
}

/// E8M0 halved scale (`2^(e-128)`) with doubled FP4 E2M1 codebook packed into `0xC864_3210`
/// (magnitudes `[0, 1, 2, 3, 4, 6, 8, 12]`, bit 3 is sign). Byte-only loads for 17-byte blocks.
fn mxfp4(tile: usize) -> String {
    let mut s = String::new();
    s.push_str(
        "ld.global.u8 %r20, [%rd10];\nsetp.lt.u32 %p2, %r20, 2;\nmov.u32 %r21, 2097152;\nshl.b32 %r21, %r21, %r20;\nsub.u32 %r22, %r20, 1;\nshl.b32 %r22, %r22, 23;\nselp.u32 %r20, %r21, %r22, %p2;\nmov.b32 %f3, %r20;\nld.global.u8 %r20, [%rd15+1];\nshr.u32 %r20, %r20, %r16;\nand.b32 %r20, %r20, 15;\nand.b32 %r21, %r20, 7;\nshl.b32 %r21, %r21, 2;\nmov.u32 %r22, 3362009616;\nshr.u32 %r22, %r22, %r21;\nand.b32 %r22, %r22, 15;\nneg.s32 %r23, %r22;\nsetp.ge.u32 %p2, %r20, 8;\nselp.s32 %r22, %r23, %r22, %p2;\ncvt.rn.f32.s32 %f5, %r22;\nmul.f32 %f2, %f3, %f5;\n",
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
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Mxfp4 => "and.b32 %r14, %r12, 15;\n",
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

#[cfg(test)]
mod tests {
    use super::*;
    use infer_core::quant::dequantize_row;

    const ALL: [GgmlType; 12] = [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Bf16,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Mxfp4,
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
    }
}
