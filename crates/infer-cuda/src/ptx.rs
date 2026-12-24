//! PTX generation for the block-dot kernels. There is no NVRTC on the gate machine, so the
//! kernels are emitted as text and JIT-compiled by the driver. One warp handles one
//! (row, token) pair; lanes stride over blocks and a shuffle reduction sums the lanes.
//! Block layouts follow ggml, as in the Vulkan kernels.

use infer_core::quant::GgmlType;
use std::fmt::Write;

pub struct Kernel {
    /// Bytes per block.
    pub bs: usize,
    /// Elements per block.
    pub be: usize,
    body: String,
}

/// Scratch registers available to bodies: `%rd10` block pointer, `%rd11` activation pointer,
/// `%f0` running sum, `%r20..%r40` integers, `%f2..%f20` floats, `%h0` half.
pub fn kernel(ty: GgmlType) -> Option<Kernel> {
    let (bs, be, body) = match ty {
        GgmlType::F32 => (4, 1, f32_body()),
        GgmlType::F16 => (2, 1, f16_body()),
        GgmlType::Q8_0 => (34, 32, q8_0()),
        GgmlType::Q4_0 => (18, 32, q4_0()),
        GgmlType::Q4K => (144, 256, q45k(false)),
        GgmlType::Q5K => (176, 256, q45k(true)),
        GgmlType::Q6K => (210, 256, q6k()),
        _ => return None,
    };
    Some(Kernel { bs, be, body })
}

fn f32_body() -> String {
    "ld.global.f32 %f2, [%rd10];\nld.global.f32 %f3, [%rd11];\nfma.rn.f32 %f0, %f2, %f3, %f0;\n".into()
}

fn f16_body() -> String {
    "ld.global.u16 %h0, [%rd10];\ncvt.f32.f16 %f2, %h0;\nld.global.f32 %f3, [%rd11];\nfma.rn.f32 %f0, %f2, %f3, %f0;\n".into()
}

fn half_at(s: &mut String, dst: &str, off: usize) {
    let _ = writeln!(s, "ld.global.u16 %h0, [%rd10+{off}];\ncvt.f32.f16 {dst}, %h0;");
}

fn q8_0() -> String {
    let mut s = String::new();
    half_at(&mut s, "%f2", 0);
    s.push_str("mov.f32 %f4, 0f00000000;\n");
    for j in 0..32 {
        let _ = writeln!(
            s,
            "ld.global.s8 %r20, [%rd10+{}];\ncvt.rn.f32.s32 %f5, %r20;\nld.global.f32 %f6, [%rd11+{}];\nfma.rn.f32 %f4, %f5, %f6, %f4;",
            2 + j,
            j * 4
        );
    }
    s.push_str("fma.rn.f32 %f0, %f2, %f4, %f0;\n");
    s
}

fn q4_0() -> String {
    let mut s = String::new();
    half_at(&mut s, "%f2", 0);
    s.push_str("mov.f32 %f4, 0f00000000;\n");
    for j in 0..16 {
        let _ = writeln!(
            s,
            "ld.global.u8 %r20, [%rd10+{}];\nand.b32 %r21, %r20, 15;\nshr.u32 %r22, %r20, 4;\nsub.s32 %r21, %r21, 8;\nsub.s32 %r22, %r22, 8;\ncvt.rn.f32.s32 %f5, %r21;\ncvt.rn.f32.s32 %f6, %r22;\nld.global.f32 %f7, [%rd11+{}];\nld.global.f32 %f8, [%rd11+{}];\nfma.rn.f32 %f4, %f5, %f7, %f4;\nfma.rn.f32 %f4, %f6, %f8, %f4;",
            2 + j,
            j * 4,
            (j + 16) * 4
        );
    }
    s.push_str("fma.rn.f32 %f0, %f2, %f4, %f0;\n");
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

fn q45k(five: bool) -> String {
    let mut s = String::new();
    half_at(&mut s, "%f2", 0);
    half_at(&mut s, "%f3", 2);
    s.push_str("mov.f32 %f13, 0f00000000;\nmov.f32 %f14, 0f00000000;\n");
    let qs = if five { 48 } else { 16 };
    for sb in 0..8 {
        scale_min(&mut s, sb);
        s.push_str("mov.f32 %f4, 0f00000000;\nmov.f32 %f5, 0f00000000;\n");
        for l in 0..32 {
            let _ = writeln!(s, "ld.global.u8 %r22, [%rd10+{}];", qs + (sb / 2) * 32 + l);
            if sb % 2 == 0 {
                s.push_str("and.b32 %r22, %r22, 15;\n");
            } else {
                s.push_str("shr.u32 %r22, %r22, 4;\n");
            }
            if five {
                let _ = writeln!(
                    s,
                    "ld.global.u8 %r23, [%rd10+{}];\nand.b32 %r23, %r23, {};\nsetp.ne.u32 %p2, %r23, 0;\n@%p2 add.u32 %r22, %r22, 16;",
                    16 + l,
                    1u32 << sb
                );
            }
            let _ = writeln!(
                s,
                "cvt.rn.f32.u32 %f6, %r22;\nld.global.f32 %f7, [%rd11+{}];\nfma.rn.f32 %f4, %f6, %f7, %f4;\nadd.f32 %f5, %f5, %f7;",
                (sb * 32 + l) * 4
            );
        }
        s.push_str(
            "mul.f32 %f8, %f10, %f4;\nfma.rn.f32 %f13, %f2, %f8, %f13;\nmul.f32 %f9, %f11, %f5;\nfma.rn.f32 %f14, %f3, %f9, %f14;\n",
        );
    }
    s.push_str("sub.f32 %f13, %f13, %f14;\nadd.f32 %f0, %f0, %f13;\n");
    s
}

fn q6k() -> String {
    let mut s = String::new();
    half_at(&mut s, "%f2", 208);
    s.push_str("mov.f32 %f4, 0f00000000;\n");
    for hf in 0..2 {
        for l in 0..32 {
            let is = l / 16;
            let _ = writeln!(
                s,
                "ld.global.u8 %r20, [%rd10+{}];\nld.global.u8 %r21, [%rd10+{}];\nld.global.u8 %r22, [%rd10+{}];",
                64 * hf + l,
                64 * hf + l + 32,
                128 + 32 * hf + l
            );
            // q1..q4 land in %r23..%r26, already offset by -32.
            s.push_str(
                "and.b32 %r23, %r20, 15;\nand.b32 %r27, %r22, 3;\nshl.b32 %r27, %r27, 4;\nor.b32 %r23, %r23, %r27;\nsub.s32 %r23, %r23, 32;\n",
            );
            s.push_str(
                "and.b32 %r24, %r21, 15;\nshr.u32 %r27, %r22, 2;\nand.b32 %r27, %r27, 3;\nshl.b32 %r27, %r27, 4;\nor.b32 %r24, %r24, %r27;\nsub.s32 %r24, %r24, 32;\n",
            );
            s.push_str(
                "shr.u32 %r25, %r20, 4;\nshr.u32 %r27, %r22, 4;\nand.b32 %r27, %r27, 3;\nshl.b32 %r27, %r27, 4;\nor.b32 %r25, %r25, %r27;\nsub.s32 %r25, %r25, 32;\n",
            );
            s.push_str(
                "shr.u32 %r26, %r21, 4;\nshr.u32 %r27, %r22, 6;\nshl.b32 %r27, %r27, 4;\nor.b32 %r26, %r26, %r27;\nsub.s32 %r26, %r26, 32;\n",
            );
            for k in 0..4 {
                let _ = writeln!(
                    s,
                    "ld.global.s8 %r28, [%rd10+{}];\nmul.lo.s32 %r28, %r28, %r{};\ncvt.rn.f32.s32 %f6, %r28;\nld.global.f32 %f7, [%rd11+{}];\nfma.rn.f32 %f4, %f6, %f7, %f4;",
                    192 + 8 * hf + is + 2 * k,
                    23 + k,
                    (128 * hf + l + 32 * k) * 4
                );
            }
        }
    }
    s.push_str("fma.rn.f32 %f0, %f2, %f4, %f0;\n");
    s
}

/// Complete PTX module with entry `mm(w, x, y, rows, cols, row0, n, nblk, rb)`.
pub fn module(k: &Kernel) -> String {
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
    .reg .b64 %rd<24>;
    .reg .f32 %f<24>;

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
    mul.lo.u32 %r8, %r1, %r4;
    setp.ge.u32 %p0, %r7, %r8;
    @%p0 bra DONE;
    div.u32 %r9, %r7, %r1;
    mul.lo.u32 %r10, %r9, %r1;
    sub.u32 %r10, %r7, %r10;
    add.u32 %r11, %r3, %r10;
    mul.wide.u32 %rd4, %r11, %r6;
    add.u64 %rd5, %rd1, %rd4;
    mul.wide.u32 %rd6, %r9, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;
    mov.u32 %r12, %tid.x;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r13, %r12;
LOOP:
    setp.ge.u32 %p1, %r13, %r5;
    @%p1 bra REDUCE;
    mul.wide.u32 %rd8, %r13, {bs};
    add.u64 %rd10, %rd5, %rd8;
    mul.wide.u32 %rd9, %r13, {xb};
    add.u64 %rd11, %rd7, %rd9;
{body}
    add.u32 %r13, %r13, 32;
    bra LOOP;
REDUCE:
    shfl.sync.down.b32 %f1, %f0, 16, 31, -1;
    add.f32 %f0, %f0, %f1;
    shfl.sync.down.b32 %f1, %f0, 8, 31, -1;
    add.f32 %f0, %f0, %f1;
    shfl.sync.down.b32 %f1, %f0, 4, 31, -1;
    add.f32 %f0, %f0, %f1;
    shfl.sync.down.b32 %f1, %f0, 2, 31, -1;
    add.f32 %f0, %f0, %f1;
    shfl.sync.down.b32 %f1, %f0, 1, 31, -1;
    add.f32 %f0, %f0, %f1;
    setp.ne.u32 %p3, %r12, 0;
    @%p3 bra DONE;
    mul.wide.u32 %rd12, %r7, 4;
    add.u64 %rd13, %rd3, %rd12;
    st.global.f32 [%rd13], %f0;
DONE:
    ret;
}}
"#,
        bs = k.bs,
        xb = k.be * 4,
        body = k.body
    )
}
