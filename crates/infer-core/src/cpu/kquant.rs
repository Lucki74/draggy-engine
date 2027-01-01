//! K-quant and IQ weights times Q8_K activations. All of them are blocks of 256 weights with scales for 16 or 32 of
//! them, so one unpacked form serves them all on x86-64. The kernels for 64-bit ARM read the blocks as they are, and
//! have them for Q2_K, Q3_K, Q4_K, Q5_K, Q6_K and IQ4_XS.

use super::{Cpu, Level};
use crate::quant::GgmlType;

#[cfg(target_arch = "aarch64")]
#[path = "neon_iq23.rs"]
mod neon_iq23;
#[cfg(target_arch = "aarch64")]
#[path = "neon_kquant_extra.rs"]
mod neon_kquant_extra;
#[cfg(target_arch = "aarch64")]
#[path = "neon_ultra.rs"]
mod neon_ultra;

/// Rows in a panel.
pub const PANEL: usize = 16;
/// Activation rows a panel is multiplied with at once, at most.
pub const STRIP: usize = 8;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Aligned<T>(pub T);

/// 256 weights: weight i is `d * scales[i / 16] * q[i] - d_offset * offsets[i / 16]`.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Block {
    pub q: Aligned<[u8; 256]>,
    pub scales: Aligned<[i16; 16]>,
    pub offsets: Aligned<[i16; 16]>,
    pub d: f32,
    pub d_offset: f32,
}

#[cfg(target_arch = "x86_64")]
impl Default for Block {
    fn default() -> Self {
        Block { q: Aligned([0; 256]), scales: Aligned([0; 16]), offsets: Aligned([0; 16]), d: 0.0, d_offset: 0.0 }
    }
}

/// One block from each of `PANEL` rows, stored so that a register holds the same place of every row:
/// four neighbouring weights, a scale, or two neighbouring offsets.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Panel {
    pub q: Aligned<[u8; 256 * PANEL]>,
    pub scales: Aligned<[[i32; PANEL]; 16]>,
    pub offsets: Aligned<[[[i16; 2]; PANEL]; 8]>,
    pub d: Aligned<[f32; PANEL]>,
    pub d_offset: Aligned<[f32; PANEL]>,
}

impl Panel {
    pub const ZERO: Panel = Panel {
        q: Aligned([0; 256 * PANEL]),
        scales: Aligned([[0; PANEL]; 16]),
        offsets: Aligned([[[0; 2]; PANEL]; 8]),
        d: Aligned([0.0; PANEL]),
        d_offset: Aligned([0.0; PANEL]),
    };
}

/// One of those types and the processor level its kernels run on.
#[derive(Clone, Copy)]
pub struct Kernel {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    cpu: Cpu,
    ty: GgmlType,
}

impl Kernel {
    /// None when there is no kernel for the type at this level.
    pub fn new(cpu: Cpu, ty: GgmlType) -> Option<Kernel> {
        use GgmlType::*;
        let known = matches!(ty, Q2K | Q3K | Q4K | Q5K | Q6K | Iq4Xs | Iq3Xxs | Iq3S | Iq2Xxs | Iq2Xs | Iq2S)
            && cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
            || matches!(ty, Tq1_0 | Tq2_0 | Iq1S | Iq1M) && cfg!(target_arch = "aarch64");
        (known && cpu.level() != Level::Plain).then_some(Kernel {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            cpu,
            ty,
        })
    }

    /// Whether `pack` and `strip` work. AVX2 alone adds up in 16 bits, which unpacked IQ4_XS weights don't fit.
    pub fn packs(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        return self.ty != GgmlType::Iq4Xs || self.cpu.level() != Level::Avx2;
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    /// Dot product of a weight row with an activation row.
    #[cfg(target_arch = "x86_64")]
    pub fn dot(self, w: &[u8], act: &[u8]) -> f32 {
        use super::x86::*;
        let blocks = act.len() / 292;
        assert!(w.len() >= blocks * self.ty.type_size());
        let (w, a) = (w.as_ptr(), act.as_ptr());
        // SAFETY: `cpu` proves the instructions, and both slices hold `blocks` blocks.
        unsafe {
            match (self.cpu.level(), self.ty) {
                (_, GgmlType::Iq4Xs) => dot_iq4xs(w, a, blocks),
                (Level::Avx512, GgmlType::Q2K) => dot_q2k_512(w, a, blocks),
                (Level::Avx512, GgmlType::Iq3Xxs) => dot_iq3xxs_512(w, a, blocks),
                (Level::Avx512, GgmlType::Iq3S) => dot_iq3s_512(w, a, blocks),
                (Level::Avx512, GgmlType::Iq2Xxs) => dot_iq2xxs_512(w, a, blocks),
                (Level::Avx512, GgmlType::Iq2Xs) => dot_iq2xs_512(w, a, blocks),
                (Level::Avx512, GgmlType::Iq2S) => dot_iq2s_512(w, a, blocks),
                (Level::Avx512, GgmlType::Q4K) => dot_q4k_512(w, a, blocks),
                (Level::Avx512, GgmlType::Q5K) => dot_q5k_512(w, a, blocks),
                (Level::Avx512, GgmlType::Q3K) => dot_q3k_512(w, a, blocks),
                (Level::Avx512, _) => dot_q6k_512(w, a, blocks),
                (_, GgmlType::Q2K) => dot_q2k(w, a, blocks),
                (_, GgmlType::Q3K) => dot_q3k(w, a, blocks),
                (_, GgmlType::Iq3Xxs) => dot_iq3::<false>(w, a, blocks),
                (_, GgmlType::Iq3S) => dot_iq3::<true>(w, a, blocks),
                (_, GgmlType::Iq2Xxs) => dot_iq2xxs(w, a, blocks),
                (_, GgmlType::Iq2Xs) => dot_iq2::<false>(w, a, blocks),
                (_, GgmlType::Iq2S) => dot_iq2::<true>(w, a, blocks),
                (_, GgmlType::Q4K) => dot_q4k(w, a, blocks),
                (_, GgmlType::Q5K) => dot_q5k(w, a, blocks),
                (_, _) => dot_q6k(w, a, blocks),
            }
        }
    }

    /// Unpacks up to `PANEL` rows of `row_bytes` bytes each. Missing rows count as zeros.
    #[cfg(target_arch = "x86_64")]
    pub fn pack(self, rows: &[u8], row_bytes: usize, out: &mut [Panel]) {
        use super::x86::*;
        let size = self.ty.type_size();
        let count = rows.len() / row_bytes;
        assert!(count <= PANEL && out.len() * size == row_bytes);
        let mut blocks = [Block::default(); PANEL];
        for (i, p) in out.iter_mut().enumerate() {
            for (r, b) in blocks.iter_mut().enumerate().take(count) {
                let w = rows[r * row_bytes + i * size..][..size].as_ptr();
                // SAFETY: every level that has a kernel has AVX2 and F16C, and `w` points to one block.
                unsafe {
                    match self.ty {
                        GgmlType::Q2K => unpack_q2k(w, b),
                        GgmlType::Q3K => unpack_q3k(w, b),
                        GgmlType::Iq3Xxs => unpack_iq3xxs(w, b),
                        GgmlType::Iq3S => unpack_iq3s(w, b),
                        GgmlType::Iq2Xxs => unpack_iq2xxs(w, b),
                        GgmlType::Iq2Xs => unpack_iq2xs(w, b),
                        GgmlType::Iq2S => unpack_iq2s(w, b),
                        GgmlType::Q4K => unpack_q4k(w, b),
                        GgmlType::Q5K => unpack_q5k(w, b),
                        GgmlType::Iq4Xs => unpack_iq4xs(w, b),
                        _ => unpack_q6k(w, b),
                    }
                }
            }
            // SAFETY: as above.
            unsafe { interleave(&blocks, p) };
            // A scale per 32 weights is in `Block` twice.
            let step = if self.scales_16() { 1 } else { 2 };
            for (r, b) in blocks.iter().enumerate() {
                for j in 0..16 / step {
                    p.scales.0[j][r] = b.scales.0[j * step] as i32;
                }
                for k in 0..8 {
                    p.offsets.0[k][r] = [b.offsets.0[k * 2], b.offsets.0[k * 2 + 1]];
                }
                p.d.0[r] = b.d;
                p.d_offset.0[r] = b.d_offset;
            }
        }
    }

    /// Multiplies a panel with `out.len()` activation rows, `STRIP` at most, that lie in `act` one
    /// after the other.
    #[cfg(target_arch = "x86_64")]
    pub fn strip(self, panel: &[Panel], act: &[u8], out: &mut [[f32; PANEL]]) {
        use super::x86::*;
        let row = panel.len() * 292;
        assert!(out.len() <= STRIP && act.len() >= out.len() * row);
        macro_rules! per_count {
            ($f:ident, $($sub:tt),*) => {{
                let (a, mut at) = (act.as_ptr(), 0);
                while at < out.len() {
                    let left = out.len() - at;
                    // SAFETY: `cpu` proves the instructions, and `act` holds a row per element of `out`.
                    at += unsafe {
                        let (a, out) = (a.add(at * row), &mut out[at..]);
                        per_count!(@pick $f, left, panel, a, row, out, $($sub),*)
                    };
                }
            }};
            (@pick panel_256, $left:ident, $p:ident, $a:ident, $row:ident, $out:ident, $($sub:tt),*) => {
                match $left {
                    4.. => { panel_256::<4, $($sub),*>($p, $a, $row, $out); 4 }
                    2.. => { panel_256::<2, $($sub),*>($p, $a, $row, $out); 2 }
                    _ => { panel_256::<1, $($sub),*>($p, $a, $row, $out); 1 }
                }
            };
            // The other kernels multiply and add up in one instruction, which waits for its own last result. Eight
            // rows give the processor enough of them to work on side by side.
            (@pick $f:ident, $left:ident, $p:ident, $a:ident, $row:ident, $out:ident, $($sub:tt),*) => {
                match $left {
                    8.. => { $f::<8, $($sub),*>($p, $a, $row, $out); 8 }
                    4.. => { $f::<4, $($sub),*>($p, $a, $row, $out); 4 }
                    2.. => { $f::<2, $($sub),*>($p, $a, $row, $out); 2 }
                    _ => { $f::<1, $($sub),*>($p, $a, $row, $out); 1 }
                }
            };
        }
        use GgmlType::*;
        match (self.cpu.level(), self.scales_16()) {
            (Level::Avx512, true) => per_count!(panel_512, 16),
            (Level::Avx512, false) => per_count!(panel_512, 32),
            (Level::AvxVnni, true) => per_count!(panel_vnni, 16),
            (Level::AvxVnni, false) => per_count!(panel_vnni, 32),
            // The last number is how many products of the largest weight a 16-bit sum holds.
            (_, true) => match self.ty {
                Q2K => per_count!(panel_256, 16, 4),
                Q3K | Q6K => per_count!(panel_256, 16, 2),
                _ => per_count!(panel_256, 16, 1),
            },
            (_, false) => match self.ty {
                Q4K => per_count!(panel_256, 32, 8),
                Q5K => per_count!(panel_256, 32, 4),
                _ => per_count!(panel_256, 32, 1),
            },
        }
    }

    /// Whether a scale covers 16 weights and not 32.
    #[cfg(target_arch = "x86_64")]
    fn scales_16(self) -> bool {
        matches!(self.ty, GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q6K | GgmlType::Iq2Xs | GgmlType::Iq2S)
    }
}

#[cfg(not(target_arch = "x86_64"))]
impl Kernel {
    /// Dot product of a weight row with an activation row.
    #[cfg(target_arch = "aarch64")]
    pub fn dot(self, w: &[u8], act: &[u8]) -> f32 {
        use super::neon::{base, dotprod};
        let blocks = act.len() / 292;
        assert!(w.len() >= blocks * self.ty.type_size());
        let (w, a) = (w.as_ptr(), act.as_ptr());
        // SAFETY: `cpu` proves the instructions, and both slices hold `blocks` blocks.
        unsafe {
            match (self.cpu.level(), self.ty) {
                (Level::Dotprod, GgmlType::Q2K) => neon_kquant_extra::dotprod::dot_q2k(w, a, blocks),
                (Level::Dotprod, GgmlType::Q3K) => neon_kquant_extra::dotprod::dot_q3k(w, a, blocks),
                (Level::Dotprod, GgmlType::Tq1_0) => neon_ultra::dotprod::dot_tq1_0(w, a, blocks),
                (Level::Dotprod, GgmlType::Tq2_0) => neon_ultra::dotprod::dot_tq2_0(w, a, blocks),
                (Level::Dotprod, GgmlType::Iq1S) => neon_ultra::dotprod::dot_iq1s(w, a, blocks),
                (Level::Dotprod, GgmlType::Iq1M) => neon_ultra::dotprod::dot_iq1m(w, a, blocks),
                (Level::Dotprod, GgmlType::Iq2Xxs) => neon_iq23::dotprod::dot_iq2xxs(w, a, blocks),
                (Level::Dotprod, GgmlType::Iq2Xs) => neon_iq23::dotprod::dot_iq2xs(w, a, blocks),
                (Level::Dotprod, GgmlType::Iq2S) => neon_iq23::dotprod::dot_iq2s(w, a, blocks),
                (Level::Dotprod, GgmlType::Iq3Xxs) => neon_iq23::dotprod::dot_iq3xxs(w, a, blocks),
                (Level::Dotprod, GgmlType::Iq3S) => neon_iq23::dotprod::dot_iq3s(w, a, blocks),
                (Level::Dotprod, GgmlType::Q4K) => dotprod::dot_q4k(w, a, blocks),
                (Level::Dotprod, GgmlType::Q5K) => dotprod::dot_q5k(w, a, blocks),
                (Level::Dotprod, GgmlType::Q6K) => dotprod::dot_q6k(w, a, blocks),
                (Level::Dotprod, _) => dotprod::dot_iq4xs(w, a, blocks),
                (_, GgmlType::Q2K) => neon_kquant_extra::base::dot_q2k(w, a, blocks),
                (_, GgmlType::Q3K) => neon_kquant_extra::base::dot_q3k(w, a, blocks),
                (_, GgmlType::Tq1_0) => neon_ultra::base::dot_tq1_0(w, a, blocks),
                (_, GgmlType::Tq2_0) => neon_ultra::base::dot_tq2_0(w, a, blocks),
                (_, GgmlType::Iq1S) => neon_ultra::base::dot_iq1s(w, a, blocks),
                (_, GgmlType::Iq1M) => neon_ultra::base::dot_iq1m(w, a, blocks),
                (_, GgmlType::Iq2Xxs) => neon_iq23::base::dot_iq2xxs(w, a, blocks),
                (_, GgmlType::Iq2Xs) => neon_iq23::base::dot_iq2xs(w, a, blocks),
                (_, GgmlType::Iq2S) => neon_iq23::base::dot_iq2s(w, a, blocks),
                (_, GgmlType::Iq3Xxs) => neon_iq23::base::dot_iq3xxs(w, a, blocks),
                (_, GgmlType::Iq3S) => neon_iq23::base::dot_iq3s(w, a, blocks),
                (_, GgmlType::Q4K) => base::dot_q4k(w, a, blocks),
                (_, GgmlType::Q5K) => base::dot_q5k(w, a, blocks),
                (_, GgmlType::Q6K) => base::dot_q6k(w, a, blocks),
                (_, _) => base::dot_iq4xs(w, a, blocks),
            }
        }
    }

    /// Other processors have no level with a kernel.
    #[cfg(not(target_arch = "aarch64"))]
    pub fn dot(self, w: &[u8], act: &[u8]) -> f32 {
        crate::quant::vec_dot(self.ty, w, act, act.len() / 292 * 256)
    }

    pub fn pack(self, _: &[u8], _: usize, _: &mut [Panel]) {
        unreachable!("only the kernels for x86-64 pack")
    }

    pub fn strip(self, _: &[Panel], _: &[u8], _: &mut [[f32; PANEL]]) {
        unreachable!("only the kernels for x86-64 pack")
    }
}
