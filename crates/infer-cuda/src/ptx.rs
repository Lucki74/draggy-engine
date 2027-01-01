//! PTX generation for the matrix kernels. There is no NVRTC on the gate machine, so the
//! kernels are emitted as text and JIT-compiled by the driver. One warp computes one row
//! for a tile of tokens. Each lane takes its own weights, so a weight is decoded once and
//! multiplied into one sum per token, and a shuffle reduction then adds up the lanes.
//! Block layouts follow ggml, as in the Vulkan kernels.

use infer_core::quant::GgmlType;
use std::fmt::Write;

/// Shared 256-byte-aligned offsets inside the `34,304 B` device IQ lookup table buffer.
pub const IQ_LUT_OFF_KSIGNS: usize = 0; // [u8; 128]
pub const IQ_LUT_OFF_KV_IQ4NL: usize = 256; // [i8; 16]
pub const IQ_LUT_OFF_IQ2XXS: usize = 512; // [u64; 256] (2,048 B)
pub const IQ_LUT_OFF_IQ2XS: usize = 2_560; // [u64; 512] (4,096 B)
pub const IQ_LUT_OFF_IQ2S: usize = 6_656; // [u64; 1024] (8,192 B)
pub const IQ_LUT_OFF_IQ3XXS: usize = 14_848; // [u32; 256] (1,024 B)
pub const IQ_LUT_OFF_IQ3S: usize = 15_872; // [u32; 512] (2,048 B)
pub const IQ_LUT_OFF_IQ1S: usize = 17_920; // [u64; 2048] (16,384 B)
pub const IQ_LUT_BYTES: usize = 34_304;

#[allow(dead_code)]
#[rustfmt::skip]
#[path = "../../infer-core/src/iq_tables.rs"]
mod iq_tables;

/// Packs all `infer_core::iq_tables` codebooks into a single L2-resident byte buffer.
pub fn build_iq_lut_bytes() -> Vec<u8> {
    use iq_tables::*;
    let mut buf = vec![0u8; IQ_LUT_BYTES];
    buf[IQ_LUT_OFF_KSIGNS..IQ_LUT_OFF_KSIGNS + KSIGNS_IQ2XS.len()].copy_from_slice(&KSIGNS_IQ2XS);
    for (i, &v) in KVALUES_IQ4NL.iter().enumerate() {
        buf[IQ_LUT_OFF_KV_IQ4NL + i] = v as u8;
    }
    for (i, &v) in IQ2XXS_GRID.iter().enumerate() {
        let o = IQ_LUT_OFF_IQ2XXS + i * 8;
        buf[o..o + 8].copy_from_slice(&v.to_le_bytes());
    }
    for (i, &v) in IQ2XS_GRID.iter().enumerate() {
        let o = IQ_LUT_OFF_IQ2XS + i * 8;
        buf[o..o + 8].copy_from_slice(&v.to_le_bytes());
    }
    for (i, &v) in IQ2S_GRID.iter().enumerate() {
        let o = IQ_LUT_OFF_IQ2S + i * 8;
        buf[o..o + 8].copy_from_slice(&v.to_le_bytes());
    }
    for (i, &v) in IQ3XXS_GRID.iter().enumerate() {
        let o = IQ_LUT_OFF_IQ3XXS + i * 4;
        buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, &v) in IQ3S_GRID.iter().enumerate() {
        let o = IQ_LUT_OFF_IQ3S + i * 4;
        buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, &v) in IQ1S_GRID.iter().enumerate() {
        let o = IQ_LUT_OFF_IQ1S + i * 8;
        buf[o..o + 8].copy_from_slice(&v.to_le_bytes());
    }
    buf
}

/// Block geometry `(block_bytes, block_elems)` for all `IQ*` types supported by Wave 10 kernels.
pub fn iq_geom(ty: GgmlType) -> Option<(usize, usize)> {
    match ty {
        GgmlType::Iq4Xs => Some((136, 256)),
        GgmlType::Iq2Xxs => Some((66, 256)),
        GgmlType::Iq2Xs => Some((74, 256)),
        GgmlType::Iq2S => Some((82, 256)),
        GgmlType::Iq3Xxs => Some((98, 256)),
        GgmlType::Iq3S => Some((110, 256)),
        GgmlType::Iq1M => Some((56, 256)),
        _ => None,
    }
}

/// Emits `sm_52`-safe PTX decoding 8 contiguous elements (`%f0..%f7`) for one lane of a 32-lane warp
/// covering one 256-element `IQ*` super-block.
///
/// Expects caller registers:
/// - `%rd4`: super-block base pointer
/// - `%rd15`: device IQ LUT pointer (`build_iq_lut_bytes()`)
/// - `%r7`: `ib = lane >> 2` (`0..7`)
/// - `%r8`: `l = lane & 3` (`0..3`)
///
/// Clobbers: `%p<4>`, `%h<4>`, `%r<32>` (from `%r9` up), `%rd<15>` (from `%rd5` up), `%f<16>`.
pub fn emit_iq_lane8_dequant(ty: GgmlType) -> Option<String> {
    let mut s = String::with_capacity(2048);
    let emit_sign8 = |s: &mut String, sg_r: &str, g_lo: &str, g_hi: &str, db: &str, ndb: &str| {
        for j in 0..8usize {
            let g_r = if j < 4 { g_lo } else { g_hi };
            let sh = (j & 3) * 8;
            let mask = 1u32 << j;
            let _ = writeln!(
                s,
                "    shr.u32 %r28, {g_r}, {sh};\n\
    and.b32 %r28, %r28, 255;\n\
    cvt.rn.f32.u32 %f{j}, %r28;\n\
    and.b32 %r29, {sg_r}, {mask};\n\
    setp.ne.u32 %p1, %r29, 0;\n\
    selp.f32 %f10, {ndb}, {db}, %p1;\n\
    mul.f32 %f{j}, %f{j}, %f10;"
            );
        }
    };
    match ty {
        GgmlType::Iq4Xs => {
            s.push_str(
                "    ld.global.u16 %h1, [%rd4];\n\
    cvt.f32.f16 %f8, %h1;\n\
    ld.global.u16 %r9, [%rd4+2];\n\
    shr.u32 %r10, %r7, 1;\n\
    add.u32 %r10, %r10, 4;\n\
    cvt.u64.u32 %rd5, %r10;\n\
    add.u64 %rd5, %rd4, %rd5;\n\
    ld.global.u8 %r11, [%rd5];\n\
    and.b32 %r12, %r7, 1;\n\
    shl.b32 %r12, %r12, 2;\n\
    shr.u32 %r11, %r11, %r12;\n\
    and.b32 %r11, %r11, 15;\n\
    shl.b32 %r13, %r7, 1;\n\
    shr.u32 %r9, %r9, %r13;\n\
    and.b32 %r9, %r9, 3;\n\
    shl.b32 %r9, %r9, 4;\n\
    or.b32 %r11, %r11, %r9;\n\
    sub.s32 %r11, %r11, 32;\n\
    cvt.rn.f32.s32 %f9, %r11;\n\
    mul.f32 %f8, %f8, %f9;\n\
    shr.u32 %r14, %r8, 1;\n\
    and.b32 %r15, %r8, 1;\n\
    shl.b32 %r16, %r14, 2;\n\
    shl.b32 %r17, %r7, 4;\n\
    shl.b32 %r18, %r15, 3;\n\
    add.u32 %r17, %r17, %r18;\n\
    add.u32 %r17, %r17, 8;\n\
    cvt.u64.u32 %rd6, %r17;\n\
    add.u64 %rd6, %rd4, %rd6;\n\
    add.u64 %rd7, %rd15, 256;\n",
            );
            for j in 0..8usize {
                let _ = writeln!(
                    s,
                    "    ld.global.u8 %r28, [%rd6+{j}];\n\
    shr.u32 %r28, %r28, %r16;\n\
    and.b32 %r28, %r28, 15;\n\
    cvt.u64.u32 %rd8, %r28;\n\
    add.u64 %rd8, %rd7, %rd8;\n\
    ld.global.s8 %r29, [%rd8];\n\
    cvt.rn.f32.s32 %f{j}, %r29;\n\
    mul.f32 %f{j}, %f{j}, %f8;"
                );
            }
        }
        GgmlType::Iq2Xxs => {
            s.push_str(
                "    ld.global.u16 %h1, [%rd4];\n\
    cvt.f32.f16 %f8, %h1;\n\
    shl.b32 %r9, %r7, 3;\n\
    add.u32 %r9, %r9, 2;\n\
    cvt.u64.u32 %rd5, %r9;\n\
    add.u64 %rd5, %rd4, %rd5;\n\
    ld.global.u16 %r10, [%rd5+4];\n\
    ld.global.u16 %r11, [%rd5+6];\n\
    bfi.b32 %r10, %r11, %r10, 16, 16;\n\
    shr.u32 %r12, %r10, 28;\n\
    cvt.rn.f32.u32 %f9, %r12;\n\
    add.f32 %f9, %f9, 0f3F000000;\n\
    mul.f32 %f9, %f9, 0f3E800000;\n\
    mul.f32 %f8, %f8, %f9;\n\
    neg.f32 %f9, %f8;\n\
    cvt.u64.u32 %rd6, %r8;\n\
    add.u64 %rd6, %rd5, %rd6;\n\
    ld.global.u8 %r13, [%rd6];\n\
    mul.lo.u32 %r14, %r8, 7;\n\
    shr.u32 %r15, %r10, %r14;\n\
    and.b32 %r15, %r15, 127;\n\
    cvt.u64.u32 %rd7, %r15;\n\
    add.u64 %rd7, %rd15, %rd7;\n\
    ld.global.u8 %r16, [%rd7];\n\
    mul.wide.u32 %rd8, %r13, 8;\n\
    add.u64 %rd8, %rd15, %rd8;\n\
    add.u64 %rd8, %rd8, 512;\n\
    ld.global.v2.b32 {%r17, %r18}, [%rd8];\n",
            );
            emit_sign8(&mut s, "%r16", "%r17", "%r18", "%f8", "%f9");
        }
        GgmlType::Iq2Xs => {
            s.push_str(
                "    ld.global.u16 %h1, [%rd4];\n\
    cvt.f32.f16 %f8, %h1;\n\
    add.u32 %r9, %r7, 66;\n\
    cvt.u64.u32 %rd5, %r9;\n\
    add.u64 %rd5, %rd4, %rd5;\n\
    ld.global.u8 %r10, [%rd5];\n\
    shr.u32 %r11, %r8, 1;\n\
    shl.b32 %r11, %r11, 2;\n\
    shr.u32 %r10, %r10, %r11;\n\
    and.b32 %r10, %r10, 15;\n\
    cvt.rn.f32.u32 %f9, %r10;\n\
    add.f32 %f9, %f9, 0f3F000000;\n\
    mul.f32 %f9, %f9, 0f3E800000;\n\
    mul.f32 %f8, %f8, %f9;\n\
    neg.f32 %f9, %f8;\n\
    shl.b32 %r12, %r7, 2;\n\
    add.u32 %r12, %r12, %r8;\n\
    shl.b32 %r12, %r12, 1;\n\
    add.u32 %r12, %r12, 2;\n\
    cvt.u64.u32 %rd6, %r12;\n\
    add.u64 %rd6, %rd4, %rd6;\n\
    ld.global.u16 %r13, [%rd6];\n\
    and.b32 %r14, %r13, 511;\n\
    shr.u32 %r15, %r13, 9;\n\
    cvt.u64.u32 %rd7, %r15;\n\
    add.u64 %rd7, %rd15, %rd7;\n\
    ld.global.u8 %r16, [%rd7];\n\
    mul.wide.u32 %rd8, %r14, 8;\n\
    add.u64 %rd8, %rd15, %rd8;\n\
    add.u64 %rd8, %rd8, 2560;\n\
    ld.global.v2.b32 {%r17, %r18}, [%rd8];\n",
            );
            emit_sign8(&mut s, "%r16", "%r17", "%r18", "%f8", "%f9");
        }
        GgmlType::Iq2S => {
            s.push_str(
                "    ld.global.u16 %h1, [%rd4];\n\
    cvt.f32.f16 %f8, %h1;\n\
    add.u32 %r9, %r7, 74;\n\
    cvt.u64.u32 %rd5, %r9;\n\
    add.u64 %rd5, %rd4, %rd5;\n\
    ld.global.u8 %r10, [%rd5];\n\
    shr.u32 %r11, %r8, 1;\n\
    shl.b32 %r11, %r11, 2;\n\
    shr.u32 %r10, %r10, %r11;\n\
    and.b32 %r10, %r10, 15;\n\
    cvt.rn.f32.u32 %f9, %r10;\n\
    add.f32 %f9, %f9, 0f3F000000;\n\
    mul.f32 %f9, %f9, 0f3E800000;\n\
    mul.f32 %f8, %f8, %f9;\n\
    neg.f32 %f9, %f8;\n\
    add.u32 %r12, %r7, 66;\n\
    cvt.u64.u32 %rd6, %r12;\n\
    add.u64 %rd6, %rd4, %rd6;\n\
    ld.global.u8 %r13, [%rd6];\n\
    shl.b32 %r14, %r8, 1;\n\
    sub.u32 %r14, 8, %r14;\n\
    shl.b32 %r13, %r13, %r14;\n\
    and.b32 %r13, %r13, 0x300;\n\
    shl.b32 %r15, %r7, 2;\n\
    add.u32 %r15, %r15, %r8;\n\
    add.u32 %r19, %r15, 2;\n\
    cvt.u64.u32 %rd7, %r19;\n\
    add.u64 %rd7, %rd4, %rd7;\n\
    ld.global.u8 %r14, [%rd7];\n\
    or.b32 %r14, %r14, %r13;\n\
    add.u32 %r19, %r15, 34;\n\
    cvt.u64.u32 %rd7, %r19;\n\
    add.u64 %rd7, %rd4, %rd7;\n\
    ld.global.u8 %r16, [%rd7];\n\
    mul.wide.u32 %rd8, %r14, 8;\n\
    add.u64 %rd8, %rd15, %rd8;\n\
    add.u64 %rd8, %rd8, 6656;\n\
    ld.global.v2.b32 {%r17, %r18}, [%rd8];\n",
            );
            emit_sign8(&mut s, "%r16", "%r17", "%r18", "%f8", "%f9");
        }
        GgmlType::Iq3Xxs => {
            s.push_str(
                "    ld.global.u16 %h1, [%rd4];\n\
    cvt.f32.f16 %f8, %h1;\n\
    shl.b32 %r9, %r7, 2;\n\
    add.u32 %r9, %r9, 66;\n\
    cvt.u64.u32 %rd5, %r9;\n\
    add.u64 %rd5, %rd4, %rd5;\n\
    ld.global.u16 %r10, [%rd5];\n\
    ld.global.u16 %r11, [%rd5+2];\n\
    bfi.b32 %r10, %r11, %r10, 16, 16;\n\
    shr.u32 %r12, %r10, 28;\n\
    cvt.rn.f32.u32 %f9, %r12;\n\
    add.f32 %f9, %f9, 0f3F000000;\n\
    mul.f32 %f9, %f9, 0f3F000000;\n\
    mul.f32 %f8, %f8, %f9;\n\
    neg.f32 %f9, %f8;\n\
    mul.lo.u32 %r14, %r8, 7;\n\
    shr.u32 %r15, %r10, %r14;\n\
    and.b32 %r15, %r15, 127;\n\
    cvt.u64.u32 %rd7, %r15;\n\
    add.u64 %rd7, %rd15, %rd7;\n\
    ld.global.u8 %r16, [%rd7];\n\
    shl.b32 %r12, %r7, 3;\n\
    shl.b32 %r13, %r8, 1;\n\
    add.u32 %r12, %r12, %r13;\n\
    add.u32 %r12, %r12, 2;\n\
    cvt.u64.u32 %rd6, %r12;\n\
    add.u64 %rd6, %rd4, %rd6;\n\
    ld.global.u8 %r13, [%rd6];\n\
    ld.global.u8 %r14, [%rd6+1];\n\
    mul.wide.u32 %rd8, %r13, 4;\n\
    add.u64 %rd8, %rd15, %rd8;\n\
    add.u64 %rd8, %rd8, 14848;\n\
    ld.global.b32 %r17, [%rd8];\n\
    mul.wide.u32 %rd8, %r14, 4;\n\
    add.u64 %rd8, %rd15, %rd8;\n\
    add.u64 %rd8, %rd8, 14848;\n\
    ld.global.b32 %r18, [%rd8];\n",
            );
            emit_sign8(&mut s, "%r16", "%r17", "%r18", "%f8", "%f9");
        }
        GgmlType::Iq3S => {
            s.push_str(
                "    ld.global.u16 %h1, [%rd4];\n\
    cvt.f32.f16 %f8, %h1;\n\
    shr.u32 %r9, %r7, 1;\n\
    add.u32 %r9, %r9, 106;\n\
    cvt.u64.u32 %rd5, %r9;\n\
    add.u64 %rd5, %rd4, %rd5;\n\
    ld.global.u8 %r10, [%rd5];\n\
    and.b32 %r11, %r7, 1;\n\
    shl.b32 %r11, %r11, 2;\n\
    shr.u32 %r10, %r10, %r11;\n\
    and.b32 %r10, %r10, 15;\n\
    shl.b32 %r10, %r10, 1;\n\
    add.u32 %r10, %r10, 1;\n\
    cvt.rn.f32.u32 %f9, %r10;\n\
    mul.f32 %f8, %f8, %f9;\n\
    neg.f32 %f9, %f8;\n\
    add.u32 %r12, %r7, 66;\n\
    cvt.u64.u32 %rd6, %r12;\n\
    add.u64 %rd6, %rd4, %rd6;\n\
    ld.global.u8 %r13, [%rd6];\n\
    shl.b32 %r14, %r8, 1;\n\
    sub.u32 %r15, 8, %r14;\n\
    shl.b32 %r15, %r13, %r15;\n\
    and.b32 %r15, %r15, 256;\n\
    sub.u32 %r19, 7, %r14;\n\
    shl.b32 %r19, %r13, %r19;\n\
    and.b32 %r19, %r19, 256;\n\
    shl.b32 %r12, %r7, 3;\n\
    add.u32 %r12, %r12, %r14;\n\
    add.u32 %r12, %r12, 2;\n\
    cvt.u64.u32 %rd6, %r12;\n\
    add.u64 %rd6, %rd4, %rd6;\n\
    ld.global.u8 %r13, [%rd6];\n\
    ld.global.u8 %r14, [%rd6+1];\n\
    or.b32 %r13, %r13, %r15;\n\
    or.b32 %r14, %r14, %r19;\n\
    shl.b32 %r12, %r7, 2;\n\
    add.u32 %r12, %r12, %r8;\n\
    add.u32 %r12, %r12, 74;\n\
    cvt.u64.u32 %rd7, %r12;\n\
    add.u64 %rd7, %rd4, %rd7;\n\
    ld.global.u8 %r16, [%rd7];\n\
    mul.wide.u32 %rd8, %r13, 4;\n\
    add.u64 %rd8, %rd15, %rd8;\n\
    add.u64 %rd8, %rd8, 15872;\n\
    ld.global.b32 %r17, [%rd8];\n\
    mul.wide.u32 %rd8, %r14, 4;\n\
    add.u64 %rd8, %rd15, %rd8;\n\
    add.u64 %rd8, %rd8, 15872;\n\
    ld.global.b32 %r18, [%rd8];\n",
            );
            emit_sign8(&mut s, "%r16", "%r17", "%r18", "%f8", "%f9");
        }
        GgmlType::Iq1M => {
            s.push_str(
                "    ld.global.u16 %r9, [%rd4+48];\n\
    ld.global.u16 %r10, [%rd4+50];\n\
    ld.global.u16 %r11, [%rd4+52];\n\
    ld.global.u16 %r12, [%rd4+54];\n\
    shr.u32 %r13, %r9, 12;\n\
    shr.u32 %r14, %r10, 8;\n\
    and.b32 %r14, %r14, 0x00F0;\n\
    shr.u32 %r15, %r11, 4;\n\
    and.b32 %r15, %r15, 0x0F00;\n\
    and.b32 %r16, %r12, 0xF000;\n\
    or.b32 %r13, %r13, %r14;\n\
    or.b32 %r13, %r13, %r15;\n\
    or.b32 %r13, %r13, %r16;\n\
    cvt.u16.u32 %h1, %r13;\n\
    cvt.f32.f16 %f8, %h1;\n\
    shr.u32 %r14, %r7, 1;\n\
    shl.b32 %r14, %r14, 1;\n\
    add.u32 %r14, %r14, 48;\n\
    cvt.u64.u32 %rd5, %r14;\n\
    add.u64 %rd5, %rd4, %rd5;\n\
    ld.global.u16 %r15, [%rd5];\n\
    and.b32 %r16, %r7, 1;\n\
    mul.lo.u32 %r16, %r16, 6;\n\
    shr.u32 %r15, %r15, %r16;\n\
    shr.u32 %r16, %r8, 1;\n\
    mul.lo.u32 %r17, %r16, 3;\n\
    shr.u32 %r15, %r15, %r17;\n\
    and.b32 %r15, %r15, 7;\n\
    shl.b32 %r15, %r15, 1;\n\
    add.u32 %r15, %r15, 1;\n\
    cvt.rn.f32.u32 %f9, %r15;\n\
    mul.f32 %f8, %f8, %f9;\n\
    shl.b32 %r14, %r7, 1;\n\
    add.u32 %r14, %r14, %r16;\n\
    add.u32 %r14, %r14, 32;\n\
    cvt.u64.u32 %rd6, %r14;\n\
    add.u64 %rd6, %rd4, %rd6;\n\
    ld.global.u8 %r15, [%rd6];\n\
    and.b32 %r16, %r8, 1;\n\
    setp.eq.u32 %p1, %r16, 0;\n\
    shl.b32 %r17, %r15, 8;\n\
    shl.b32 %r18, %r15, 4;\n\
    selp.b32 %r17, %r17, %r18, %p1;\n\
    and.b32 %r17, %r17, 0x700;\n\
    shl.b32 %r14, %r7, 2;\n\
    add.u32 %r14, %r14, %r8;\n\
    cvt.u64.u32 %rd7, %r14;\n\
    add.u64 %rd7, %rd4, %rd7;\n\
    ld.global.u8 %r18, [%rd7];\n\
    or.b32 %r18, %r18, %r17;\n\
    selp.b32 %r19, 8, 128, %p1;\n\
    and.b32 %r19, %r15, %r19;\n\
    setp.ne.u32 %p2, %r19, 0;\n\
    selp.f32 %f9, 0fBE000000, 0f3E000000, %p2;\n\
    mul.wide.u32 %rd8, %r18, 8;\n\
    add.u64 %rd8, %rd15, %rd8;\n\
    add.u64 %rd8, %rd8, 17920;\n",
            );
            for j in 0..8usize {
                let _ = writeln!(
                    s,
                    "    ld.global.s8 %r28, [%rd8+{j}];\n\
    cvt.rn.f32.s32 %f{j}, %r28;\n\
    add.f32 %f{j}, %f{j}, %f9;\n\
    mul.f32 %f{j}, %f{j}, %f8;"
                );
            }
        }
        _ => return None,
    }
    Some(s)
}

/// Returns `true` when `ty` uses the device IQ lookup table buffer.
pub fn is_iq_lut_type(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Iq4Xs | GgmlType::Iq2Xxs | GgmlType::Iq2Xs | GgmlType::Iq2S | GgmlType::Iq3Xxs | GgmlType::Iq3S | GgmlType::Iq1M)
}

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
        GgmlType::Iq4Nl => iq4_nl(tile),
        GgmlType::Iq4Xs => iq4_xs(tile),
        GgmlType::Q2K => q2k(tile),
        GgmlType::Q3K => q3k(tile),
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

/// Emits a non-linear 4-bit codebook lookup for `KVALUES_IQ4NL` on the nibble in `%r20`,
/// writing the signed float value into `%f5`. Uses `%rd24`, `%rd25`, `%r21`, `%p2`.
fn iq4_lut(s: &mut String) {
    s.push_str(
        "mov.u64 %rd24, 0xF6EADDCFBFAD9881;\nmov.u64 %rd25, 0x7159453526190D01;\nsetp.ge.u32 %p2, %r20, 8;\nselp.u64 %rd24, %rd25, %rd24, %p2;\nand.b32 %r21, %r20, 7;\nshl.b32 %r21, %r21, 3;\nshr.u64 %rd24, %rd24, %r21;\ncvt.u32.u64 %r21, %rd24;\nand.b32 %r21, %r21, 255;\nshl.b32 %r21, %r21, 24;\nshr.s32 %r21, %r21, 24;\ncvt.rn.f32.s32 %f5, %r21;\n",
    );
}

/// 18-byte blocks (f16 scale + 16 nibble bytes). Byte-only loads for qs, u16 for scale.
fn iq4_nl(tile: usize) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f3", 0);
    s.push_str("ld.global.u8 %r20, [%rd15+2];\nshr.u32 %r20, %r20, %r16;\nand.b32 %r20, %r20, 15;\n");
    iq4_lut(&mut s);
    s.push_str("mul.f32 %f2, %f3, %f5;\n");
    accumulate(&mut s, tile, 0);
    s
}

/// 136-byte super-blocks (f16 `d`, u16 `sh`, 4B `sl`, 128B `qs`).
fn iq4_xs(tile: usize) -> String {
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
        accumulate(&mut s, tile, ib * 128);
    }
    s
}

/// 84-byte super-blocks (16B `sc`, 64B `qs`, f16 `d`, f16 `dmin`).
/// `%rd15` holds `block + (lane >> 4)`, `%rd14` holds `block + lane`.
fn q2k(tile: usize) -> String {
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
            accumulate(&mut s, tile, n * 512 + sh * 128);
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
fn q3k(tile: usize) -> String {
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
            accumulate(&mut s, tile, n * 512 + sh * 128);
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
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Mxfp4 | GgmlType::Iq4Nl | GgmlType::Iq4Xs => {
            "and.b32 %r14, %r12, 15;\n"
        }
        GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q6K => "shr.u32 %r14, %r12, 4;\n",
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

/// Returns `true` when `ty` has an `sm_61` `dp4a.s32.s32` kernel paired with `Q8_1` activations.
pub fn supports_dp4a(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Q8_0
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Mxfp4
            | GgmlType::Iq4Nl
            | GgmlType::Iq4Xs
    )
}

/// Bytes per 32-element `Q8_1` activation block (`f32 d`, `f32 s = d * sum(q)`, `32 * i8 q`).
pub const Q8_1_BYTES: usize = 40;

/// PTX module for `quant_q8_1(x, q, nblocks)`: one warp quantizes one 32-element F32 block
/// into a 40-byte `Q8_1` block (`f32 d`, `f32 s`, `32 * i8 q`).
pub fn quant_q8_1_module() -> &'static str {
    r#".version 7.0
.target sm_61
.address_size 64

.visible .entry quant_q8_1(
    .param .u64 px,
    .param .u64 pq,
    .param .u32 pnblk
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [px];
    ld.param.u64 %rd2, [pq];
    ld.param.u32 %r1, [pnblk];
    mov.u32 %r2, %ctaid.x;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE;
    mov.u32 %r3, %tid.x;
    shl.b32 %r4, %r2, 5;
    add.u32 %r4, %r4, %r3;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.f32 %f1, [%rd3];
    abs.f32 %f2, %f1;
    shfl.sync.bfly.b32 %f3, %f2, 16, 31, -1;
    max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 8, 31, -1;
    max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 4, 31, -1;
    max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 2, 31, -1;
    max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 1, 31, -1;
    max.f32 %f2, %f2, %f3;
    div.rn.f32 %f4, %f2, 0f42FE0000;
    setp.gt.f32 %p2, %f2, 0f00000000;
    mov.f32 %f5, 0f00000000;
    @%p2 div.rn.f32 %f5, 0f42FE0000, %f2;
    mul.f32 %f6, %f1, %f5;
    cvt.rni.s32.f32 %r5, %f6;
    max.s32 %r5, %r5, -127;
    min.s32 %r5, %r5, 127;
    mul.wide.u32 %rd4, %r2, 40;
    add.u64 %rd4, %rd2, %rd4;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd5, %rd4, %rd5;
    st.global.s8 [%rd5+8], %r5;
    mov.s32 %r6, %r5;
    shfl.sync.bfly.b32 %r7, %r6, 16, 31, -1;
    add.s32 %r6, %r6, %r7;
    shfl.sync.bfly.b32 %r7, %r6, 8, 31, -1;
    add.s32 %r6, %r6, %r7;
    shfl.sync.bfly.b32 %r7, %r6, 4, 31, -1;
    add.s32 %r6, %r6, %r7;
    shfl.sync.bfly.b32 %r7, %r6, 2, 31, -1;
    add.s32 %r6, %r6, %r7;
    shfl.sync.bfly.b32 %r7, %r6, 1, 31, -1;
    add.s32 %r6, %r6, %r7;
    setp.ne.u32 %p3, %r3, 0;
    @%p3 bra DONE;
    st.global.f32 [%rd4], %f4;
    cvt.rn.f32.s32 %f7, %r6;
    mul.f32 %f7, %f7, %f4;
    st.global.f32 [%rd4+4], %f7;
DONE:
    ret;
}
"#
}

/// Packs 4 low nibbles (at byte positions 0..3 of `src`) through `KVALUES_IQ4NL` into 4
/// signed `i8` bytes in `dst` for `dp4a.s32.s32`. Clobbers `%r27`, `%r28`, `%r29`, `%rd28`, `%rd29`, `%p6`.
fn emit_pack_iq4(s: &mut String, src: &str, dst: &str) {
    s.push_str("mov.u64 %rd28, 0xF6EADDCFBFAD9881;\nmov.u64 %rd29, 0x7159453526190D01;\nmov.u32 ");
    s.push_str(dst);
    s.push_str(", 0;\n");
    for byte in 0..4 {
        let shift = byte * 8;
        let _ = writeln!(
            s,
            "shr.u32 %r27, {src}, {shift};\nand.b32 %r27, %r27, 15;\nsetp.ge.u32 %p6, %r27, 8;\nselp.u64 %rd6, %rd29, %rd28, %p6;\nand.b32 %r28, %r27, 7;\nshl.b32 %r28, %r28, 3;\nshr.u64 %rd6, %rd6, %r28;\ncvt.u32.u64 %r28, %rd6;\nand.b32 %r28, %r28, 255;\nshl.b32 %r28, %r28, {shift};\nor.b32 {dst}, {dst}, %r28;"
        );
    }
}

/// Packs 4 low nibbles (at byte positions 0..3 of `src`) through `KVALUES_FP4` (`0xC864_3210`
/// with sign bit) into 4 signed `i8` bytes in `dst` for `dp4a.s32.s32`.
/// Clobbers `%r27`, `%r28`, `%r29`, `%p6`.
fn emit_pack_mxfp4(s: &mut String, src: &str, dst: &str) {
    let _ = writeln!(s, "mov.u32 {dst}, 0;");
    for byte in 0..4 {
        let shift = byte * 8;
        let _ = writeln!(
            s,
            "shr.u32 %r27, {src}, {shift};\nand.b32 %r27, %r27, 15;\nand.b32 %r28, %r27, 7;\nshl.b32 %r28, %r28, 2;\nmov.u32 %r29, 3362009616;\nshr.u32 %r29, %r29, %r28;\nand.b32 %r29, %r29, 15;\nneg.s32 %r28, %r29;\nsetp.ge.u32 %p6, %r27, 8;\nselp.s32 %r29, %r28, %r29, %p6;\nand.b32 %r29, %r29, 255;\nshl.b32 %r29, %r29, {shift};\nor.b32 {dst}, {dst}, %r29;"
        );
    }
}

/// Generates an `sm_61` `dp4a.s32.s32` PTX module for any supported block-quantized type
/// paired with 40-byte `Q8_1` activation blocks (`mm(w, q8, y, rows, cols, row0, n, nblk, rb)`).
pub fn module_dp4a(k: &Kernel, tile: usize) -> Option<String> {
    if !supports_dp4a(k.ty) {
        return None;
    }
    let mut pointers = String::new();
    let mut advance = String::new();
    let mut sums = String::new();
    let mut reduce = String::new();
    let mut store = String::new();
    let (step, stride, x_stride) = match k.ty {
        GgmlType::Q8_0 => (4usize, 4 * k.bs, 4 * Q8_1_BYTES),
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Mxfp4 | GgmlType::Iq4Nl => {
            (8, 8 * k.bs, 8 * Q8_1_BYTES)
        }
        _ => (1, k.bs, (k.be / 32) * Q8_1_BYTES),
    };
    for t in 0..tile {
        let p = 16 + t;
        let _ = write!(
            pointers,
            "add.u32 %r17, %r11, {t};\nmin.u32 %r17, %r17, %r19;\nmul.wide.u32 %rd6, %r17, %r2;\nadd.u64 %rd{p}, %rd2, %rd6;\n"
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

    let (prep, loop_body) = match k.ty {
        GgmlType::Q4K | GgmlType::Q5K => {
            let five = k.ty == GgmlType::Q5K;
            let qs_base = if five { 48 } else { 16 };
            // lane = 0..31 -> sb = lane >> 2 (0..7), chunk = lane & 3 (0..3, 8 bytes/lane).
            let prep = format!(
                "\
    shr.u32 %r20, %r12, 2;\n\
    and.b32 %r21, %r12, 3;\n\
    setp.eq.u32 %p5, %r21, 0;\n\
    shr.u32 %r22, %r20, 1;\n\
    shl.b32 %r22, %r22, 5;\n\
    shl.b32 %r23, %r21, 3;\n\
    add.u32 %r22, %r22, %r23;\n\
    add.u32 %r22, %r22, {qs_base};\n\
    cvt.u64.u32 %rd14, %r22;\n\
    and.b32 %r24, %r20, 1;\n\
    shl.b32 %r24, %r24, 2;\n\
    mul.lo.u32 %r25, %r20, 40;\n\
    cvt.u64.u32 %rd15, %r25;\n\
    add.u32 %r26, %r25, 8;\n\
    add.u32 %r26, %r26, %r23;\n\
    cvt.u64.u32 %rd24, %r26;\n\
    add.u32 %r26, %r23, 16;\n\
    cvt.u64.u32 %rd25, %r26;\n"
            );
            let mut b = String::new();
            b.push_str(
                "ld.global.u16 %h0, [%rd10];\ncvt.f32.f16 %f3, %h0;\n\
                 ld.global.u16 %h0, [%rd10+2];\ncvt.f32.f16 %f4, %h0;\n\
                 setp.lt.u32 %p2, %r20, 4;\n\
                 cvt.u64.u32 %rd6, %r20;\n\
                 add.u64 %rd6, %rd10, %rd6;\n\
                 ld.global.u8 %r28, [%rd6+4];\n\
                 and.b32 %r28, %r28, 63;\n\
                 ld.global.u8 %r29, [%rd6+8];\n\
                 and.b32 %r29, %r29, 63;\n\
                 ld.global.u8 %r30, [%rd6+8];\n\
                 and.b32 %r31, %r30, 15;\n\
                 ld.global.u8 %r27, [%rd6];\n\
                 shr.u32 %r27, %r27, 6;\n\
                 shl.b32 %r27, %r27, 4;\n\
                 or.b32 %r31, %r31, %r27;\n\
                 shr.u32 %r30, %r30, 4;\n\
                 ld.global.u8 %r27, [%rd6+4];\n\
                 shr.u32 %r27, %r27, 6;\n\
                 shl.b32 %r27, %r27, 4;\n\
                 or.b32 %r30, %r30, %r27;\n\
                 selp.u32 %r28, %r28, %r31, %p2;\n\
                 selp.u32 %r29, %r29, %r30, %p2;\n\
                 cvt.rn.f32.u32 %f5, %r28;\n\
                 cvt.rn.f32.u32 %f6, %r29;\n\
                 mul.f32 %f5, %f3, %f5;\n\
                 mul.f32 %f6, %f4, %f6;\n\
                 add.u64 %rd6, %rd10, %rd14;\n\
                 ld.global.u32 %r32, [%rd6];\n\
                 ld.global.u32 %r33, [%rd6+4];\n\
                 shr.u32 %r32, %r32, %r24;\n\
                 shr.u32 %r33, %r33, %r24;\n\
                 and.b32 %r32, %r32, 0x0f0f0f0f;\n\
                 and.b32 %r33, %r33, 0x0f0f0f0f;\n",
            );
            if five {
                b.push_str(
                    "add.u64 %rd6, %rd10, %rd25;\n\
                     ld.global.u32 %r34, [%rd6];\n\
                     ld.global.u32 %r35, [%rd6+4];\n\
                     shr.u32 %r34, %r34, %r20;\n\
                     shr.u32 %r35, %r35, %r20;\n\
                     and.b32 %r34, %r34, 0x01010101;\n\
                     and.b32 %r35, %r35, 0x01010101;\n\
                     shl.b32 %r34, %r34, 4;\n\
                     shl.b32 %r35, %r35, 4;\n\
                     or.b32 %r32, %r32, %r34;\n\
                     or.b32 %r33, %r33, %r35;\n",
                );
            }
            for t in 0..tile {
                let p = 16 + t;
                let _ = write!(
                    b,
                    "add.u64 %rd7, %rd{p}, %rd24;\n\
                     ld.global.s32 %r34, [%rd7];\n\
                     ld.global.s32 %r35, [%rd7+4];\n\
                     mov.s32 %r36, 0;\n\
                     dp4a.u32.s32 %r36, %r32, %r34, %r36;\n\
                     dp4a.u32.s32 %r36, %r33, %r35, %r36;\n\
                     cvt.rn.f32.s32 %f7, %r36;\n\
                     add.u64 %rd7, %rd{p}, %rd15;\n\
                     ld.global.f32 %f8, [%rd7];\n\
                     mul.f32 %f8, %f8, %f5;\n\
                     fma.rn.f32 %a{t}, %f8, %f7, %a{t};\n\
                     @%p5 ld.global.f32 %f9, [%rd7+4];\n\
                     @%p5 neg.f32 %f9, %f9;\n\
                     @%p5 fma.rn.f32 %a{t}, %f6, %f9, %a{t};\n"
                );
            }
            (prep, b)
        }
        GgmlType::Q8_0 => {
            // 4 blocks/iteration: g = lane >> 3 (0..3), j = lane & 7 (0..7, 4 bytes/lane).
            // Uses u16 pairs for weights because Q8_0 block size is 34 (2-byte aligned).
            let prep = "\
    shr.u32 %r20, %r12, 3;\n\
    and.b32 %r21, %r12, 7;\n\
    mul.lo.u32 %r22, %r20, 34;\n\
    cvt.u64.u32 %rd14, %r22;\n\
    shl.b32 %r23, %r21, 2;\n\
    add.u32 %r23, %r23, %r22;\n\
    add.u32 %r23, %r23, 2;\n\
    cvt.u64.u32 %rd15, %r23;\n\
    mul.lo.u32 %r24, %r20, 40;\n\
    cvt.u64.u32 %rd24, %r24;\n\
    shl.b32 %r25, %r21, 2;\n\
    add.u32 %r25, %r25, %r24;\n\
    add.u32 %r25, %r25, 8;\n\
    cvt.u64.u32 %rd25, %r25;\n"
                .to_string();
            let mut b = String::new();
            b.push_str(
                "add.u32 %r26, %r13, %r20;\n\
                 setp.lt.u32 %p2, %r26, %r5;\n\
                 @%p2 add.u64 %rd6, %rd10, %rd14;\n\
                 @%p2 ld.global.u16 %h0, [%rd6];\n\
                 @%p2 cvt.f32.f16 %f3, %h0;\n\
                 @%p2 add.u64 %rd6, %rd10, %rd15;\n\
                 @%p2 ld.global.u16 %r32, [%rd6];\n\
                 @%p2 ld.global.u16 %r33, [%rd6+2];\n\
                 @%p2 shl.b32 %r33, %r33, 16;\n\
                 @%p2 or.b32 %r32, %r32, %r33;\n",
            );
            for t in 0..tile {
                let p = 16 + t;
                let _ = write!(
                    b,
                    "@%p2 add.u64 %rd7, %rd{p}, %rd25;\n\
                     @%p2 ld.global.s32 %r34, [%rd7];\n\
                     mov.s32 %r36, 0;\n\
                     @%p2 dp4a.s32.s32 %r36, %r32, %r34, %r36;\n\
                     @%p2 cvt.rn.f32.s32 %f7, %r36;\n\
                     @%p2 add.u64 %rd7, %rd{p}, %rd24;\n\
                     @%p2 ld.global.f32 %f8, [%rd7];\n\
                     @%p2 mul.f32 %f8, %f8, %f3;\n\
                     @%p2 fma.rn.f32 %a{t}, %f8, %f7, %a{t};\n"
                );
            }
            (prep, b)
        }
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 => {
            let has_m = matches!(k.ty, GgmlType::Q4_1 | GgmlType::Q5_1);
            let has_qh = matches!(k.ty, GgmlType::Q5_0 | GgmlType::Q5_1);
            let qs_off = match k.ty {
                GgmlType::Q4_0 => 2,
                GgmlType::Q4_1 => 4,
                GgmlType::Q5_0 => 6,
                _ => 8,
            };
            let qh_off = if has_m { 4 } else { 2 };
            let bs = k.bs;
            // 8 blocks/iteration: g = lane >> 2 (0..7), j = lane & 3 (0..3, 4 qs bytes = 8 elems/lane).
            let prep = format!(
                "\
    shr.u32 %r20, %r12, 2;\n\
    and.b32 %r21, %r12, 3;\n\
    setp.eq.u32 %p5, %r21, 0;\n\
    mul.lo.u32 %r22, %r20, {bs};\n\
    cvt.u64.u32 %rd14, %r22;\n\
    shl.b32 %r23, %r21, 2;\n\
    add.u32 %r24, %r22, {qs_off};\n\
    add.u32 %r24, %r24, %r23;\n\
    cvt.u64.u32 %rd15, %r24;\n\
    add.u32 %r24, %r22, {qh_off};\n\
    cvt.u64.u32 %rd26, %r24;\n\
    mul.lo.u32 %r25, %r20, 40;\n\
    cvt.u64.u32 %rd24, %r25;\n\
    add.u32 %r25, %r25, 8;\n\
    add.u32 %r25, %r25, %r23;\n\
    cvt.u64.u32 %rd25, %r25;\n"
            );
            let mut b = String::new();
            b.push_str(
                "add.u32 %r26, %r13, %r20;\n\
                 setp.lt.u32 %p2, %r26, %r5;\n\
                 and.pred %p6, %p2, %p5;\n\
                 @%p2 add.u64 %rd6, %rd10, %rd14;\n\
                 @%p2 ld.global.u16 %h0, [%rd6];\n\
                 @%p2 cvt.f32.f16 %f3, %h0;\n",
            );
            if has_m {
                b.push_str("@%p2 ld.global.u16 %h0, [%rd6+2];\n@%p2 cvt.f32.f16 %f4, %h0;\n");
            } else {
                let neg_bias = if has_qh { "0fC1800000" } else { "0fC1000000" }; // -16.0 or -8.0
                let _ = writeln!(b, "@%p2 mul.f32 %f4, %f3, {neg_bias};");
            }
            if bs % 4 == 0 {
                b.push_str("@%p2 add.u64 %rd6, %rd10, %rd15;\n@%p2 ld.global.u32 %r32, [%rd6];\n");
            } else {
                b.push_str(
                    "@%p2 add.u64 %rd6, %rd10, %rd15;\n\
                     @%p2 ld.global.u16 %r32, [%rd6];\n\
                     @%p2 ld.global.u16 %r33, [%rd6+2];\n\
                     @%p2 shl.b32 %r33, %r33, 16;\n\
                     @%p2 or.b32 %r32, %r32, %r33;\n",
                );
            }
            b.push_str(
                "@%p2 shr.u32 %r33, %r32, 4;\n\
                 @%p2 and.b32 %r32, %r32, 0x0f0f0f0f;\n\
                 @%p2 and.b32 %r33, %r33, 0x0f0f0f0f;\n",
            );
            if has_qh {
                if bs % 4 == 0 {
                    b.push_str("@%p2 add.u64 %rd6, %rd10, %rd26;\n@%p2 ld.global.u32 %r30, [%rd6];\n");
                } else {
                    b.push_str(
                        "@%p2 add.u64 %rd6, %rd10, %rd26;\n\
                         @%p2 ld.global.u16 %r30, [%rd6];\n\
                         @%p2 ld.global.u16 %r31, [%rd6+2];\n\
                         @%p2 shl.b32 %r31, %r31, 16;\n\
                         @%p2 or.b32 %r30, %r30, %r31;\n",
                    );
                }
                // Expand 4 high bits via multiply-mask (`0x02040810`) into 0x10 per byte.
                b.push_str(
                    "@%p2 shr.u32 %r31, %r30, %r23;\n\
                     @%p2 and.b32 %r31, %r31, 15;\n\
                     @%p2 mul.lo.u32 %r31, %r31, 0x02040810;\n\
                     @%p2 and.b32 %r31, %r31, 0x10101010;\n\
                     @%p2 or.b32 %r32, %r32, %r31;\n\
                     @%p2 add.u32 %r27, %r23, 16;\n\
                     @%p2 shr.u32 %r31, %r30, %r27;\n\
                     @%p2 and.b32 %r31, %r31, 15;\n\
                     @%p2 mul.lo.u32 %r31, %r31, 0x02040810;\n\
                     @%p2 and.b32 %r31, %r31, 0x10101010;\n\
                     @%p2 or.b32 %r33, %r33, %r31;\n",
                );
            }
            for t in 0..tile {
                let p = 16 + t;
                let _ = write!(
                    b,
                    "@%p2 add.u64 %rd7, %rd{p}, %rd25;\n\
                     @%p2 ld.global.s32 %r34, [%rd7];\n\
                     @%p2 ld.global.s32 %r35, [%rd7+16];\n\
                     mov.s32 %r36, 0;\n\
                     @%p2 dp4a.u32.s32 %r36, %r32, %r34, %r36;\n\
                     @%p2 dp4a.u32.s32 %r36, %r33, %r35, %r36;\n\
                     @%p2 cvt.rn.f32.s32 %f7, %r36;\n\
                     @%p2 add.u64 %rd7, %rd{p}, %rd24;\n\
                     @%p2 ld.global.f32 %f8, [%rd7];\n\
                     @%p2 mul.f32 %f8, %f8, %f3;\n\
                     @%p2 fma.rn.f32 %a{t}, %f8, %f7, %a{t};\n\
                     @%p6 ld.global.f32 %f9, [%rd7+4];\n\
                     @%p6 fma.rn.f32 %a{t}, %f4, %f9, %a{t};\n"
                );
            }
            (prep, b)
        }
        GgmlType::Q6K => {
            // lane = 0..31 -> half = lane >> 4 (0..1), sub = (lane >> 2) & 3 (0..3), k = lane & 3 (0..3, 8 bytes/lane).
            // Uses u16 loads for ql/qh because Q6K block size is 210 (2-byte aligned).
            let prep = "\
    shr.u32 %r20, %r12, 4;\n\
    shr.u32 %r21, %r12, 2;\n\
    and.b32 %r21, %r21, 3;\n\
    and.b32 %r22, %r12, 3;\n\
    shl.b32 %r23, %r20, 6;\n\
    and.b32 %r24, %r21, 1;\n\
    shl.b32 %r24, %r24, 5;\n\
    add.u32 %r23, %r23, %r24;\n\
    shl.b32 %r25, %r22, 3;\n\
    add.u32 %r23, %r23, %r25;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    shl.b32 %r26, %r20, 5;\n\
    add.u32 %r26, %r26, 128;\n\
    add.u32 %r26, %r26, %r25;\n\
    cvt.u64.u32 %rd15, %r26;\n\
    shl.b32 %r27, %r20, 3;\n\
    shl.b32 %r28, %r21, 1;\n\
    add.u32 %r27, %r27, %r28;\n\
    shr.u32 %r28, %r22, 1;\n\
    add.u32 %r27, %r27, %r28;\n\
    add.u32 %r27, %r27, 192;\n\
    cvt.u64.u32 %rd25, %r27;\n\
    and.b32 %r29, %r21, 2;\n\
    shl.b32 %r29, %r29, 1;\n\
    shl.b32 %r30, %r21, 1;\n\
    shl.b32 %r31, %r20, 2;\n\
    add.u32 %r31, %r31, %r21;\n\
    mul.lo.u32 %r31, %r31, 40;\n\
    cvt.u64.u32 %rd26, %r31;\n\
    add.u32 %r31, %r31, 8;\n\
    add.u32 %r31, %r31, %r25;\n\
    cvt.u64.u32 %rd24, %r31;\n"
                .to_string();
            let mut b = String::new();
            b.push_str(
                "ld.global.u16 %h0, [%rd10+208];\ncvt.f32.f16 %f3, %h0;\n\
                 add.u64 %rd6, %rd10, %rd25;\n\
                 ld.global.s8 %r32, [%rd6];\n\
                 cvt.rn.f32.s32 %f4, %r32;\n\
                 mul.f32 %f4, %f3, %f4;\n\
                 add.u64 %rd6, %rd10, %rd14;\n\
                 ld.global.u16 %r32, [%rd6];\n\
                 ld.global.u16 %r33, [%rd6+2];\n\
                 shl.b32 %r33, %r33, 16;\n\
                 or.b32 %r32, %r32, %r33;\n\
                 ld.global.u16 %r33, [%rd6+4];\n\
                 ld.global.u16 %r34, [%rd6+6];\n\
                 shl.b32 %r34, %r34, 16;\n\
                 or.b32 %r33, %r33, %r34;\n\
                 shr.u32 %r32, %r32, %r29;\n\
                 shr.u32 %r33, %r33, %r29;\n\
                 and.b32 %r32, %r32, 0x0f0f0f0f;\n\
                 and.b32 %r33, %r33, 0x0f0f0f0f;\n\
                 add.u64 %rd6, %rd10, %rd15;\n\
                 ld.global.u16 %r34, [%rd6];\n\
                 ld.global.u16 %r35, [%rd6+2];\n\
                 shl.b32 %r35, %r35, 16;\n\
                 or.b32 %r34, %r34, %r35;\n\
                 ld.global.u16 %r35, [%rd6+4];\n\
                 ld.global.u16 %r36, [%rd6+6];\n\
                 shl.b32 %r36, %r36, 16;\n\
                 or.b32 %r35, %r35, %r36;\n\
                 shr.u32 %r34, %r34, %r30;\n\
                 shr.u32 %r35, %r35, %r30;\n\
                 and.b32 %r34, %r34, 0x03030303;\n\
                 and.b32 %r35, %r35, 0x03030303;\n\
                 shl.b32 %r34, %r34, 4;\n\
                 shl.b32 %r35, %r35, 4;\n\
                 or.b32 %r32, %r32, %r34;\n\
                 or.b32 %r33, %r33, %r35;\n",
            );
            for t in 0..tile {
                let p = 16 + t;
                let _ = write!(
                    b,
                    "add.u64 %rd7, %rd{p}, %rd24;\n\
                     ld.global.s32 %r34, [%rd7];\n\
                     ld.global.s32 %r35, [%rd7+4];\n\
                     mov.s32 %r36, 0;\n\
                     mov.s32 %r37, 0;\n\
                     dp4a.u32.s32 %r36, %r32, %r34, %r36;\n\
                     dp4a.u32.s32 %r36, %r33, %r35, %r36;\n\
                     dp4a.u32.s32 %r37, 0x01010101, %r34, %r37;\n\
                     dp4a.u32.s32 %r37, 0x01010101, %r35, %r37;\n\
                     shl.b32 %r37, %r37, 5;\n\
                     sub.s32 %r36, %r36, %r37;\n\
                     cvt.rn.f32.s32 %f7, %r36;\n\
                     add.u64 %rd7, %rd{p}, %rd26;\n\
                     ld.global.f32 %f8, [%rd7];\n\
                     mul.f32 %f8, %f8, %f4;\n\
                     fma.rn.f32 %a{t}, %f8, %f7, %a{t};\n"
                );
            }
            (prep, b)
        }
        GgmlType::Q2K => {
            // lane = 0..31 -> n = lane >> 4 (0..1), sh = (lane >> 2) & 3 (0..3), c = lane & 3 (8 bytes/lane).
            // hf = c >> 1 (0..1 selects 16-elem sub-block scale/min).
            let prep = "\
    shr.u32 %r20, %r12, 4;\n\
    shr.u32 %r21, %r12, 2;\n\
    and.b32 %r21, %r21, 3;\n\
    and.b32 %r22, %r12, 3;\n\
    shr.u32 %r23, %r22, 1;\n\
    shl.b32 %r24, %r20, 3;\n\
    shl.b32 %r25, %r21, 1;\n\
    add.u32 %r24, %r24, %r25;\n\
    add.u32 %r24, %r24, %r23;\n\
    cvt.u64.u32 %rd14, %r24;\n\
    shl.b32 %r24, %r20, 5;\n\
    shl.b32 %r25, %r22, 3;\n\
    add.u32 %r24, %r24, %r25;\n\
    add.u32 %r24, %r24, 16;\n\
    cvt.u64.u32 %rd15, %r24;\n\
    shl.b32 %r24, %r21, 1;\n\
    shl.b32 %r26, %r20, 2;\n\
    add.u32 %r26, %r26, %r21;\n\
    mul.lo.u32 %r26, %r26, 40;\n\
    cvt.u64.u32 %rd24, %r26;\n\
    add.u32 %r26, %r26, 8;\n\
    add.u32 %r26, %r26, %r25;\n\
    cvt.u64.u32 %rd25, %r26;\n"
                .to_string();
            let mut b = String::new();
            b.push_str(
                "ld.global.u16 %h0, [%rd10+80];\ncvt.f32.f16 %f3, %h0;\n\
                 ld.global.u16 %h0, [%rd10+82];\ncvt.f32.f16 %f4, %h0;\n\
                 add.u64 %rd6, %rd10, %rd14;\n\
                 ld.global.u8 %r27, [%rd6];\n\
                 and.b32 %r28, %r27, 15;\n\
                 shr.u32 %r27, %r27, 4;\n\
                 cvt.rn.f32.u32 %f5, %r28;\n\
                 cvt.rn.f32.u32 %f6, %r27;\n\
                 mul.f32 %f5, %f3, %f5;\n\
                 mul.f32 %f6, %f4, %f6;\n\
                 add.u64 %rd6, %rd10, %rd15;\n\
                 ld.global.u32 %r32, [%rd6];\n\
                 ld.global.u32 %r33, [%rd6+4];\n\
                 shr.u32 %r32, %r32, %r24;\n\
                 shr.u32 %r33, %r33, %r24;\n\
                 and.b32 %r32, %r32, 0x03030303;\n\
                 and.b32 %r33, %r33, 0x03030303;\n",
            );
            for t in 0..tile {
                let p = 16 + t;
                let _ = write!(
                    b,
                    "add.u64 %rd7, %rd{p}, %rd25;\n\
                     ld.global.s32 %r34, [%rd7];\n\
                     ld.global.s32 %r35, [%rd7+4];\n\
                     mov.s32 %r36, 0;\n\
                     mov.s32 %r37, 0;\n\
                     dp4a.u32.s32 %r36, %r32, %r34, %r36;\n\
                     dp4a.u32.s32 %r36, %r33, %r35, %r36;\n\
                     dp4a.u32.s32 %r37, 0x01010101, %r34, %r37;\n\
                     dp4a.u32.s32 %r37, 0x01010101, %r35, %r37;\n\
                     cvt.rn.f32.s32 %f7, %r36;\n\
                     cvt.rn.f32.s32 %f9, %r37;\n\
                     add.u64 %rd7, %rd{p}, %rd24;\n\
                     ld.global.f32 %f8, [%rd7];\n\
                     mul.f32 %f10, %f8, %f5;\n\
                     fma.rn.f32 %a{t}, %f10, %f7, %a{t};\n\
                     mul.f32 %f10, %f8, %f6;\n\
                     neg.f32 %f10, %f10;\n\
                     fma.rn.f32 %a{t}, %f10, %f9, %a{t};\n"
                );
            }
            (prep, b)
        }
        GgmlType::Q3K => {
            // lane = 0..31 -> n = lane >> 4 (0..1), sh = (lane >> 2) & 3 (0..3), c = lane & 3 (8 bytes/lane).
            // Uses byte/u16 loads for weights because Q3K block size is 110 (2-byte aligned).
            let prep = "\
    shr.u32 %r20, %r12, 4;\n\
    shr.u32 %r21, %r12, 2;\n\
    and.b32 %r21, %r21, 3;\n\
    and.b32 %r22, %r12, 3;\n\
    shr.u32 %r23, %r12, 2;\n\
    shr.u32 %r24, %r22, 1;\n\
    shl.b32 %r25, %r23, 1;\n\
    add.u32 %r25, %r25, %r24;\n\
    and.b32 %r26, %r25, 7;\n\
    add.u32 %r26, %r26, 96;\n\
    cvt.u64.u32 %rd14, %r26;\n\
    and.b32 %r26, %r25, 3;\n\
    add.u32 %r26, %r26, 104;\n\
    cvt.u64.u32 %rd26, %r26;\n\
    shr.u32 %r26, %r25, 3;\n\
    shl.b32 %r26, %r26, 2;\n\
    mov.u32 %r27, %r26;\n\
    shr.u32 %r28, %r25, 2;\n\
    shl.b32 %r28, %r28, 1;\n\
    shl.b32 %r24, %r20, 5;\n\
    shl.b32 %r25, %r22, 3;\n\
    add.u32 %r24, %r24, %r25;\n\
    add.u32 %r24, %r24, 32;\n\
    cvt.u64.u32 %rd15, %r24;\n\
    cvt.u64.u32 %rd27, %r25;\n\
    shl.b32 %r24, %r21, 1;\n\
    mul.lo.u32 %r26, %r23, 40;\n\
    cvt.u64.u32 %rd24, %r26;\n\
    add.u32 %r26, %r26, 8;\n\
    add.u32 %r26, %r26, %r25;\n\
    cvt.u64.u32 %rd25, %r26;\n"
                .to_string();
            let mut b = String::new();
            b.push_str(
                "ld.global.u16 %h0, [%rd10+108];\ncvt.f32.f16 %f3, %h0;\n\
                 add.u64 %rd6, %rd10, %rd14;\n\
                 ld.global.u8 %r29, [%rd6];\n\
                 shr.u32 %r29, %r29, %r27;\n\
                 and.b32 %r29, %r29, 15;\n\
                 add.u64 %rd6, %rd10, %rd26;\n\
                 ld.global.u8 %r30, [%rd6];\n\
                 shr.u32 %r30, %r30, %r28;\n\
                 and.b32 %r30, %r30, 3;\n\
                 shl.b32 %r30, %r30, 4;\n\
                 or.b32 %r29, %r29, %r30;\n\
                 shl.b32 %r29, %r29, 24;\n\
                 shr.s32 %r29, %r29, 24;\n\
                 sub.s32 %r29, %r29, 32;\n\
                 cvt.rn.f32.s32 %f4, %r29;\n\
                 mul.f32 %f4, %f3, %f4;\n\
                 add.u64 %rd6, %rd10, %rd15;\n\
                 ld.global.u16 %r32, [%rd6];\n\
                 ld.global.u16 %r33, [%rd6+2];\n\
                 shl.b32 %r33, %r33, 16;\n\
                 or.b32 %r32, %r32, %r33;\n\
                 ld.global.u16 %r33, [%rd6+4];\n\
                 ld.global.u16 %r34, [%rd6+6];\n\
                 shl.b32 %r34, %r34, 16;\n\
                 or.b32 %r33, %r33, %r34;\n\
                 shr.u32 %r32, %r32, %r24;\n\
                 shr.u32 %r33, %r33, %r24;\n\
                 and.b32 %r32, %r32, 0x03030303;\n\
                 and.b32 %r33, %r33, 0x03030303;\n\
                 add.u64 %rd6, %rd10, %rd27;\n\
                 ld.global.u16 %r34, [%rd6];\n\
                 ld.global.u16 %r35, [%rd6+2];\n\
                 shl.b32 %r35, %r35, 16;\n\
                 or.b32 %r34, %r34, %r35;\n\
                 ld.global.u16 %r35, [%rd6+4];\n\
                 ld.global.u16 %r36, [%rd6+6];\n\
                 shl.b32 %r36, %r36, 16;\n\
                 or.b32 %r35, %r35, %r36;\n\
                 shr.u32 %r34, %r34, %r23;\n\
                 shr.u32 %r35, %r35, %r23;\n\
                 and.b32 %r34, %r34, 0x01010101;\n\
                 and.b32 %r35, %r35, 0x01010101;\n\
                 shl.b32 %r34, %r34, 2;\n\
                 shl.b32 %r35, %r35, 2;\n\
                 or.b32 %r32, %r32, %r34;\n\
                 or.b32 %r33, %r33, %r35;\n",
            );
            for t in 0..tile {
                let p = 16 + t;
                let _ = write!(
                    b,
                    "add.u64 %rd7, %rd{p}, %rd25;\n\
                     ld.global.s32 %r34, [%rd7];\n\
                     ld.global.s32 %r35, [%rd7+4];\n\
                     mov.s32 %r36, 0;\n\
                     mov.s32 %r37, 0;\n\
                     dp4a.u32.s32 %r36, %r32, %r34, %r36;\n\
                     dp4a.u32.s32 %r36, %r33, %r35, %r36;\n\
                     dp4a.u32.s32 %r37, 0x01010101, %r34, %r37;\n\
                     dp4a.u32.s32 %r37, 0x01010101, %r35, %r37;\n\
                     shl.b32 %r37, %r37, 2;\n\
                     sub.s32 %r36, %r36, %r37;\n\
                     cvt.rn.f32.s32 %f7, %r36;\n\
                     add.u64 %rd7, %rd{p}, %rd24;\n\
                     ld.global.f32 %f8, [%rd7];\n\
                     mul.f32 %f8, %f8, %f4;\n\
                     fma.rn.f32 %a{t}, %f8, %f7, %a{t};\n"
                );
            }
            (prep, b)
        }
        GgmlType::Mxfp4 | GgmlType::Iq4Nl => {
            let is_mxfp4 = k.ty == GgmlType::Mxfp4;
            let bs = k.bs;
            let qs_off = if is_mxfp4 { 1 } else { 2 };
            // 8 blocks/iteration: g = lane >> 2 (0..7), j = lane & 3 (0..3, 4 qs bytes = 8 elems/lane).
            // Byte-only loads for MXFP4 (17B blocks), u16 for IQ4_NL scale (18B blocks).
            let prep = format!(
                "\
    shr.u32 %r20, %r12, 2;\n\
    and.b32 %r21, %r12, 3;\n\
    mul.lo.u32 %r22, %r20, {bs};\n\
    cvt.u64.u32 %rd14, %r22;\n\
    shl.b32 %r23, %r21, 2;\n\
    add.u32 %r24, %r22, {qs_off};\n\
    add.u32 %r24, %r24, %r23;\n\
    cvt.u64.u32 %rd15, %r24;\n\
    mul.lo.u32 %r25, %r20, 40;\n\
    cvt.u64.u32 %rd24, %r25;\n\
    add.u32 %r25, %r25, 8;\n\
    add.u32 %r25, %r25, %r23;\n\
    cvt.u64.u32 %rd25, %r25;\n"
            );
            let mut b = String::new();
            b.push_str("add.u32 %r26, %r13, %r20;\nsetp.lt.u32 %p2, %r26, %r5;\n@%p2 add.u64 %rd6, %rd10, %rd14;\n");
            if is_mxfp4 {
                b.push_str(
                    "@%p2 ld.global.u8 %r27, [%rd6];\n\
                     @%p2 setp.lt.u32 %p6, %r27, 2;\n\
                     @%p2 mov.u32 %r28, 2097152;\n\
                     @%p2 shl.b32 %r28, %r28, %r27;\n\
                     @%p2 sub.u32 %r29, %r27, 1;\n\
                     @%p2 shl.b32 %r29, %r29, 23;\n\
                     @%p2 selp.u32 %r27, %r28, %r29, %p6;\n\
                     @%p2 mov.b32 %f3, %r27;\n\
                     @%p2 add.u64 %rd6, %rd10, %rd15;\n\
                     @%p2 ld.global.u8 %r30, [%rd6];\n\
                     @%p2 ld.global.u8 %r27, [%rd6+1];\n\
                     @%p2 shl.b32 %r27, %r27, 8;\n\
                     @%p2 or.b32 %r30, %r30, %r27;\n\
                     @%p2 ld.global.u8 %r27, [%rd6+2];\n\
                     @%p2 shl.b32 %r27, %r27, 16;\n\
                     @%p2 or.b32 %r30, %r30, %r27;\n\
                     @%p2 ld.global.u8 %r27, [%rd6+3];\n\
                     @%p2 shl.b32 %r27, %r27, 24;\n\
                     @%p2 or.b32 %r30, %r30, %r27;\n\
                     @%p2 shr.u32 %r31, %r30, 4;\n",
                );
                emit_pack_mxfp4(&mut b, "%r30", "%r32");
                emit_pack_mxfp4(&mut b, "%r31", "%r33");
            } else {
                b.push_str(
                    "@%p2 ld.global.u16 %h0, [%rd6];\n\
                     @%p2 cvt.f32.f16 %f3, %h0;\n\
                     @%p2 add.u64 %rd6, %rd10, %rd15;\n\
                     @%p2 ld.global.u16 %r30, [%rd6];\n\
                     @%p2 ld.global.u16 %r27, [%rd6+2];\n\
                     @%p2 shl.b32 %r27, %r27, 16;\n\
                     @%p2 or.b32 %r30, %r30, %r27;\n\
                     @%p2 shr.u32 %r31, %r30, 4;\n",
                );
                emit_pack_iq4(&mut b, "%r30", "%r32");
                emit_pack_iq4(&mut b, "%r31", "%r33");
            }
            for t in 0..tile {
                let p = 16 + t;
                let _ = write!(
                    b,
                    "@%p2 add.u64 %rd7, %rd{p}, %rd25;\n\
                     @%p2 ld.global.s32 %r34, [%rd7];\n\
                     @%p2 ld.global.s32 %r35, [%rd7+16];\n\
                     mov.s32 %r36, 0;\n\
                     @%p2 dp4a.s32.s32 %r36, %r32, %r34, %r36;\n\
                     @%p2 dp4a.s32.s32 %r36, %r33, %r35, %r36;\n\
                     @%p2 cvt.rn.f32.s32 %f7, %r36;\n\
                     @%p2 add.u64 %rd7, %rd{p}, %rd24;\n\
                     @%p2 ld.global.f32 %f8, [%rd7];\n\
                     @%p2 mul.f32 %f8, %f8, %f3;\n\
                     @%p2 fma.rn.f32 %a{t}, %f8, %f7, %a{t};\n"
                );
            }
            (prep, b)
        }
        GgmlType::Iq4Xs => {
            // lane = 0..31 -> ib = lane >> 2 (0..7), j = lane & 3 (0..3, 4 qs bytes = 8 elems/lane).
            // 136-byte blocks (4-byte aligned).
            let prep = "\
    shr.u32 %r20, %r12, 2;\n\
    and.b32 %r21, %r12, 3;\n\
    shr.u32 %r22, %r20, 1;\n\
    add.u32 %r22, %r22, 4;\n\
    cvt.u64.u32 %rd14, %r22;\n\
    and.b32 %r23, %r20, 1;\n\
    shl.b32 %r23, %r23, 2;\n\
    shl.b32 %r24, %r20, 1;\n\
    shl.b32 %r25, %r21, 2;\n\
    shl.b32 %r26, %r20, 4;\n\
    add.u32 %r26, %r26, %r25;\n\
    add.u32 %r26, %r26, 8;\n\
    cvt.u64.u32 %rd15, %r26;\n\
    mul.lo.u32 %r26, %r20, 40;\n\
    cvt.u64.u32 %rd24, %r26;\n\
    add.u32 %r26, %r26, 8;\n\
    add.u32 %r26, %r26, %r25;\n\
    cvt.u64.u32 %rd25, %r26;\n"
                .to_string();
            let mut b = String::new();
            b.push_str(
                "ld.global.u16 %h0, [%rd10];\ncvt.f32.f16 %f3, %h0;\n\
                 ld.global.u16 %r27, [%rd10+2];\n\
                 add.u64 %rd6, %rd10, %rd14;\n\
                 ld.global.u8 %r28, [%rd6];\n\
                 shr.u32 %r28, %r28, %r23;\n\
                 and.b32 %r28, %r28, 15;\n\
                 shr.u32 %r27, %r27, %r24;\n\
                 and.b32 %r27, %r27, 3;\n\
                 shl.b32 %r27, %r27, 4;\n\
                 or.b32 %r28, %r28, %r27;\n\
                 sub.s32 %r28, %r28, 32;\n\
                 cvt.rn.f32.s32 %f4, %r28;\n\
                 mul.f32 %f4, %f3, %f4;\n\
                 add.u64 %rd6, %rd10, %rd15;\n\
                 ld.global.u32 %r30, [%rd6];\n\
                 shr.u32 %r31, %r30, 4;\n",
            );
            emit_pack_iq4(&mut b, "%r30", "%r32");
            emit_pack_iq4(&mut b, "%r31", "%r33");
            for t in 0..tile {
                let p = 16 + t;
                let _ = write!(
                    b,
                    "add.u64 %rd7, %rd{p}, %rd25;\n\
                     ld.global.s32 %r34, [%rd7];\n\
                     ld.global.s32 %r35, [%rd7+16];\n\
                     mov.s32 %r36, 0;\n\
                     dp4a.s32.s32 %r36, %r32, %r34, %r36;\n\
                     dp4a.s32.s32 %r36, %r33, %r35, %r36;\n\
                     cvt.rn.f32.s32 %f7, %r36;\n\
                     add.u64 %rd7, %rd{p}, %rd24;\n\
                     ld.global.f32 %f8, [%rd7];\n\
                     mul.f32 %f8, %f8, %f4;\n\
                     fma.rn.f32 %a{t}, %f8, %f7, %a{t};\n"
                );
            }
            (prep, b)
        }
        _ => return None,
    };

    Some(format!(
        r#".version 7.0
.target sm_61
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
    div.u32 %r9, %r7, %r1;
    mul.lo.u32 %r10, %r9, %r1;
    sub.u32 %r10, %r7, %r10;
    mul.lo.u32 %r11, %r9, {tile};
    add.u32 %r8, %r3, %r10;
    mul.wide.u32 %rd4, %r8, %r6;
    add.u64 %rd5, %rd1, %rd4;
    sub.u32 %r19, %r4, 1;
    // Stride of one token row of Q8_1 blocks in bytes: (cols / 32) * 40.
    shr.u32 %r2, %r2, 5;
    mul.lo.u32 %r2, %r2, 40;
{prep}{pointers}{sums}    mov.u64 %rd10, %rd5;
    mov.u32 %r13, 0;
LOOP:
    setp.ge.u32 %p1, %r13, %r5;
    @%p1 bra REDUCE;
{loop_body}    add.u64 %rd10, %rd10, {stride};
{advance}    add.u32 %r13, %r13, {step};
    bra LOOP;
REDUCE:
{reduce}    setp.ne.u32 %p4, %r12, 0;
    @%p4 bra DONE;
{store}DONE:
    ret;
}}
"#,
        stride = stride,
        step = step,
    ))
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
                if supports_dp4a(ty) {
                    let dsrc = module_dp4a(&k, tile).unwrap();
                    let dctx = format!("{ty:?} dp4a tile={tile}");
                    assert!(dsrc.contains(".target sm_61"), "{dctx}: missing sm_61");
                    assert!(dsrc.contains("dp4a."), "{dctx}: missing dp4a");
                    check_reg_bounds(&dsrc, "%r", 48, &dctx);
                    check_reg_bounds(&dsrc, "%rd", 32, &dctx);
                    check_reg_bounds(&dsrc, "%f", 24, &dctx);
                    check_reg_bounds(&dsrc, "%a", tile, &dctx);
                    if k.bs % 4 != 0 {
                        assert!(!dsrc.contains("ld.global.u32"), "{dctx}: unaligned u32 load for block size {}", k.bs);
                    }
                    if k.bs % 2 != 0 {
                        assert!(!dsrc.contains("ld.global.u16"), "{dctx}: unaligned u16 load for block size {}", k.bs);
                    }
                }
            }
        }
        let qsrc = quant_q8_1_module();
        assert!(qsrc.contains(".target sm_61") && qsrc.contains(".entry quant_q8_1("));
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
