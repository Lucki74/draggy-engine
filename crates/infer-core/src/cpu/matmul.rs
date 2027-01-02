//! Matrix products. A step computes a list of them together: the three of an attention layer, the two
//! at the start of a feed-forward layer, or those of any set of experts.

use super::kquant::{Kernel, Panel, PANEL, STRIP};
#[cfg(target_arch = "x86_64")]
use super::packed32::{self, Packed32};
use super::{Cpu, Level, Parts, Pool};
use crate::iq_tables::KVALUES_IQ4NL;
use crate::quant::{act_format, vec_dot, GgmlType};
use std::cell::RefCell;

/// `out[t * rows + r]` becomes weight row `r` times activation row `t`.
pub struct Product<'a> {
    pub ty: GgmlType,
    pub cols: usize,
    /// The weight rows, one after the other.
    pub weights: &'a [u8],
    /// Activation rows encoded in `act_format(ty)`.
    pub act: &'a [u8],
    pub out: &'a mut [f32],
}

/// From this many activation rows on it pays to unpack the weights into panels. That adds up in another order, so the last
/// bits of a result differ between fewer rows and more.
pub const PACK_FROM: usize = 3;
/// The most rows a task takes with panels. It takes fewer where the panels would not fit the cache of a core, and where
/// there are more threads than such tasks of a K-quant can keep busy.
const PANEL_ROWS: usize = 64;
const PANEL_BYTES: usize = 384 << 10;

/// The kernels for blocks of 32 weights other than Q8_0. Only `new` makes one, and only for AVX2 or 64-bit ARM.
#[derive(Clone, Copy)]
enum Small {
    /// Four bits that stand for one of these values.
    Table(&'static [i8; 16]),
    Mxfp4,
    Q4_1,
    Q5_0,
    Q5_1,
}

impl Small {
    fn new(cpu: Cpu, ty: GgmlType) -> Option<Small> {
        if cpu.level() == Level::Plain {
            return None;
        }
        match ty {
            // On ARM `vec_dot` has its own kernel for Q4_0.
            GgmlType::Q4_0 if cfg!(target_arch = "x86_64") => Some(Small::Table(&[-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7])),
            GgmlType::Iq4Nl => Some(Small::Table(&KVALUES_IQ4NL)),
            GgmlType::Mxfp4 => Some(Small::Mxfp4),
            GgmlType::Q4_1 => Some(Small::Q4_1),
            GgmlType::Q5_0 => Some(Small::Q5_0),
            GgmlType::Q5_1 => Some(Small::Q5_1),
            _ => None,
        }
    }

    /// Dot product of a weight row with an activation row.
    fn dot(self, w: &[u8], act: &[u8]) -> f32 {
        let blocks = act.len() / 34;
        let size = match self {
            // A scale and half a byte for each of its two weights per table value.
            Small::Table(table) => 2 + table.len(),
            Small::Mxfp4 => 17,
            Small::Q4_1 => 20,
            Small::Q5_0 => 22,
            Small::Q5_1 => 24,
        };
        assert!(w.len() >= blocks * size);
        #[cfg(target_arch = "x86_64")]
        {
            use super::x86::{dot_4bit, dot_mxfp4, dot_split};
            let (w, a) = (w.as_ptr(), act.as_ptr());
            // SAFETY: `new` saw that the processor has the features, and both slices hold `blocks` blocks.
            unsafe {
                match self {
                    Small::Table(table) => dot_4bit(table, w, a, blocks),
                    Small::Mxfp4 => dot_mxfp4(w, a, blocks),
                    Small::Q4_1 => dot_split::<20, 4, false, true>(w, a, blocks),
                    Small::Q5_0 => dot_split::<22, 6, true, false>(w, a, blocks),
                    Small::Q5_1 => dot_split::<24, 8, true, true>(w, a, blocks),
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            use crate::simd::{dot_iq4nl_q8_0, dot_mxfp4_q8_0, dot_q4_1_q8_0, dot_q5_0_q8_0, dot_q5_1_q8_0};
            let n = blocks * 32;
            match self {
                // IQ4_NL's is the only table `new` makes here.
                Small::Table(_) => dot_iq4nl_q8_0(w, act, n),
                Small::Mxfp4 => dot_mxfp4_q8_0(w, act, n),
                Small::Q4_1 => dot_q4_1_q8_0(w, act, n),
                Small::Q5_0 => dot_q5_0_q8_0(w, act, n),
                Small::Q5_1 => dot_q5_1_q8_0(w, act, n),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        unreachable!("`new` makes none here")
    }
}

/// The x86-64 kernel for a row of Q8_0, Q4_0, IQ4_NL, MXFP4, Q4_1, Q5_0, Q5_1, F16, or BF16 weights times
/// `FourRows::N` activation rows at once, which reads and unpacks the weights a single time. Quantized results are the
/// same to the bit as one row at a time. Only `new` makes one, and only when the processor has AVX2.
#[derive(Clone, Copy)]
enum FourRows {
    Q8_0,
    Table(&'static [i8; 16]),
    Mxfp4,
    Q4_1,
    Q5_0,
    Q5_1,
    F16,
    Bf16,
}

impl FourRows {
    const N: usize = 4;

    fn new(cpu: Cpu, ty: GgmlType) -> Option<FourRows> {
        if !cfg!(target_arch = "x86_64") || cpu.level() == Level::Plain {
            return None;
        }
        match ty {
            GgmlType::Q8_0 => Some(FourRows::Q8_0),
            GgmlType::Q4_0 => Some(FourRows::Table(&[-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7])),
            GgmlType::Iq4Nl => Some(FourRows::Table(&KVALUES_IQ4NL)),
            GgmlType::Mxfp4 => Some(FourRows::Mxfp4),
            GgmlType::Q4_1 => Some(FourRows::Q4_1),
            GgmlType::Q5_0 => Some(FourRows::Q5_0),
            GgmlType::Q5_1 => Some(FourRows::Q5_1),
            GgmlType::F16 => Some(FourRows::F16),
            GgmlType::Bf16 => Some(FourRows::Bf16),
            _ => None,
        }
    }

    /// Dot products of a weight row with the `N` activation rows that fill `acts`.
    fn dot(self, w: &[u8], acts: &[u8]) -> [f32; FourRows::N] {
        let row = acts.len() / FourRows::N;
        #[cfg(target_arch = "x86_64")]
        let a = std::array::from_fn(|i| acts[i * row..][..row].as_ptr());
        if matches!(self, FourRows::F16 | FourRows::Bf16) {
            let n = w.len() / 2;
            assert!(row >= n * 4);
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `new` saw that the processor has AVX2/FMA/F16C, and every slice holds `n` elements.
            return unsafe {
                match self {
                    FourRows::F16 => super::x86::dot_f16_rows(w.as_ptr(), a, n),
                    _ => super::x86::dot_bf16_rows(w.as_ptr(), a, n),
                }
            };
            #[cfg(not(target_arch = "x86_64"))]
            unreachable!("`new` makes none here")
        }
        let size = match self {
            FourRows::Q8_0 => 34,
            FourRows::Table(table) => 2 + table.len(),
            FourRows::Mxfp4 => 17,
            FourRows::Q4_1 => 20,
            FourRows::Q5_0 => 22,
            FourRows::Q5_1 => 24,
            FourRows::F16 | FourRows::Bf16 => unreachable!(),
        };
        let blocks = w.len() / size;
        assert!(row >= blocks * 34);
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `new` saw that the processor has the features, and every slice holds `blocks` blocks.
        return unsafe {
            match self {
                FourRows::Table(table) => super::x86::dot_rows::<true>(table, w.as_ptr(), a, blocks),
                FourRows::Q8_0 => super::x86::dot_rows::<false>(&[0; 16], w.as_ptr(), a, blocks),
                FourRows::Mxfp4 => super::x86::dot_mxfp4_rows(w.as_ptr(), a, blocks),
                FourRows::Q4_1 => super::x86::dot_split_rows::<20, 4, false, true>(w.as_ptr(), a, blocks),
                FourRows::Q5_0 => super::x86::dot_split_rows::<22, 6, true, false>(w.as_ptr(), a, blocks),
                FourRows::Q5_1 => super::x86::dot_split_rows::<24, 8, true, true>(w.as_ptr(), a, blocks),
                FourRows::F16 | FourRows::Bf16 => unreachable!(),
            }
        };
        #[cfg(not(target_arch = "x86_64"))]
        unreachable!("`new` makes none here")
    }
}

/// The x86-64 AVX2 kernels for 256-weight ultra-low-bit formats (`IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`) paired with
/// `Q8_K` activations. Only `new` makes one, and only when the processor has AVX2.
#[derive(Clone, Copy)]
enum Ultra {
    Iq1S,
    Iq1M,
    Tq1_0,
    Tq2_0,
}

impl Ultra {
    fn new(cpu: Cpu, ty: GgmlType) -> Option<Ultra> {
        if !cfg!(target_arch = "x86_64") || cpu.level() == Level::Plain {
            return None;
        }
        match ty {
            GgmlType::Iq1S => Some(Ultra::Iq1S),
            GgmlType::Iq1M => Some(Ultra::Iq1M),
            GgmlType::Tq1_0 => Some(Ultra::Tq1_0),
            GgmlType::Tq2_0 => Some(Ultra::Tq2_0),
            _ => None,
        }
    }

    fn size(self) -> usize {
        match self {
            Ultra::Iq1S => 50,
            Ultra::Iq1M => 56,
            Ultra::Tq1_0 => 54,
            Ultra::Tq2_0 => 66,
        }
    }

    fn dot(self, w: &[u8], act: &[u8]) -> f32 {
        let blocks = act.len() / 292;
        assert!(w.len() >= blocks * self.size());
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `new` saw that the processor has AVX2/FMA/F16C, and both slices hold `blocks` blocks.
        return unsafe {
            match self {
                Ultra::Iq1S => super::x86_ultra::dot_iq1s(w.as_ptr(), act.as_ptr(), blocks),
                Ultra::Iq1M => super::x86_ultra::dot_iq1m(w.as_ptr(), act.as_ptr(), blocks),
                Ultra::Tq1_0 => super::x86_ultra::dot_tq1_0(w.as_ptr(), act.as_ptr(), blocks),
                Ultra::Tq2_0 => super::x86_ultra::dot_tq2_0(w.as_ptr(), act.as_ptr(), blocks),
            }
        };
        #[cfg(not(target_arch = "x86_64"))]
        unreachable!("`new` makes none here")
    }

    fn dot4(self, w: &[u8], acts: &[u8]) -> [f32; 4] {
        let blocks = w.len() / self.size();
        let row = acts.len() / 4;
        assert!(row >= blocks * 292);
        #[cfg(target_arch = "x86_64")]
        let a = std::array::from_fn(|i| acts[i * row..][..row].as_ptr());
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `new` saw that the processor has AVX2/FMA/F16C, and every slice holds `blocks` blocks.
        return unsafe {
            match self {
                Ultra::Iq1S => super::x86_ultra::dot_iq1s_4(w.as_ptr(), a, blocks),
                Ultra::Iq1M => super::x86_ultra::dot_iq1m_4(w.as_ptr(), a, blocks),
                Ultra::Tq1_0 => super::x86_ultra::dot_tq1_0_4(w.as_ptr(), a, blocks),
                Ultra::Tq2_0 => super::x86_ultra::dot_tq2_0_4(w.as_ptr(), a, blocks),
            }
        };
        #[cfg(not(target_arch = "x86_64"))]
        unreachable!("`new` makes none here")
    }
}

/// A `Product` cut into tasks of `step` rows.
struct Cut<'a> {
    ty: GgmlType,
    kernel: Option<Kernel>,
    /// The kernel unpacks the weights into panels.
    panels: bool,
    small: Option<Small>,
    ultra: Option<Ultra>,
    cols: usize,
    row_bytes: usize,
    weights: &'a [u8],
    act_bytes: usize,
    act: &'a [u8],
    rows: usize,
    step: usize,
    out: Parts<'a, f32>,
    /// Number of the first task.
    first: usize,
    four_rows: Option<FourRows>,
    /// The kernel for blocks of 32 weights that unpacks them into panels, when the product uses it.
    #[cfg(target_arch = "x86_64")]
    packed32: Option<Packed32>,
}

/// Computes all products on the threads of `pool`.
pub fn products(cpu: Cpu, pool: &Pool, list: Vec<Product>) {
    products_beside(cpu, pool, list, || ())
}

/// Like `products`, while the calling thread first does `here`, for example driving a GPU.
pub fn products_beside<R>(cpu: Cpu, pool: &Pool, list: Vec<Product>, here: impl FnOnce() -> R) -> R {
    let mut tasks = 0;
    let many = list.len();
    let cuts: Vec<Cut> = list.into_iter().map(|p| cut(cpu, pool.threads(), many, p, &mut tasks)).collect();
    let task = |i: usize| {
        let c = &cuts[cuts.partition_point(|c| c.first <= i) - 1];
        let from = (i - c.first) * c.step;
        c.run(from, (from + c.step).min(c.rows));
    };
    pool.run_beside(tasks, task, here)
}

fn cut<'a>(cpu: Cpu, threads: usize, many: usize, p: Product<'a>, tasks: &mut usize) -> Cut<'a> {
    let row_bytes = p.ty.row_bytes(p.cols);
    let rows = p.weights.len() / row_bytes;
    let act_bytes = act_format(p.ty).row_bytes(p.cols);
    let n = p.act.len() / act_bytes;
    assert!(p.weights.len() == rows * row_bytes && p.act.len() == n * act_bytes && p.out.len() == n * rows);
    let kernel = Kernel::new(cpu, p.ty);
    let pack_from = if p.ty == GgmlType::Iq3Xxs { 6 } else { PACK_FROM };
    let panels = n >= pack_from && kernel.is_some_and(|k| k.packs());
    #[cfg(target_arch = "x86_64")]
    let packed32 = Packed32::new(cpu, p.ty);
    let panel = if panels { p.cols / 256 * std::mem::size_of::<Panel>() } else { 0 };
    #[cfg(target_arch = "x86_64")]
    let panel = if packed32.is_some() && n >= PACK_FROM { p.cols / 32 * std::mem::size_of::<packed32::Panel>() } else { panel };
    let step = match PANEL_BYTES.checked_div(panel) {
        Some(panels) => {
            let most = (panels * PANEL).clamp(PANEL, PANEL_ROWS);
            // Small enough that a fast core has more to take while a slow one is still at its first task. A task with
            // blocks of 32 first prepares the whole prompt, so more of those would cost more than they save.
            // When many products run together (for example MoE experts), use `most` to avoid atomic contention on
            // thousands of tiny tasks.
            if kernel.is_some() && many < threads {
                (rows / (threads * 4) / PANEL * PANEL).clamp(PANEL, most)
            } else {
                most
            }
        }
        None => {
            if many >= threads {
                rows.clamp(8, 256)
            } else {
                (rows / (threads * 4)).clamp(8, 64)
            }
        }
    };
    let first = *tasks;
    *tasks += rows.div_ceil(step);
    Cut {
        ty: p.ty,
        kernel,
        panels,
        small: Small::new(cpu, p.ty),
        ultra: Ultra::new(cpu, p.ty),
        cols: p.cols,
        row_bytes,
        weights: p.weights,
        act_bytes,
        act: p.act,
        rows,
        step,
        out: Parts::new(p.out),
        first,
        four_rows: FourRows::new(cpu, p.ty),
        #[cfg(target_arch = "x86_64")]
        packed32,
    }
}

thread_local! {
    static PANELS: RefCell<Vec<Panel>> = const { RefCell::new(Vec::new()) };
}

#[cfg(target_arch = "x86_64")]
thread_local! {
    static PANELS_32: RefCell<(Vec<packed32::Panel>, Vec<packed32::Head>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

impl Cut<'_> {
    fn run(&self, from: usize, to: usize) {
        #[cfg(target_arch = "x86_64")]
        if let Some(kernel) = self.packed32 {
            return PANELS_32.with_borrow_mut(|(panels, heads)| {
                if self.act.len() / self.act_bytes < PACK_FROM {
                    self.run_rows32(kernel, heads, from, to)
                } else {
                    self.run_packed32(kernel, panels, heads, from, to)
                }
            });
        }
        match self.kernel {
            Some(k) if self.panels => PANELS.with_borrow_mut(|p| self.run_panels(k, p, from, to)),
            _ => {
                let done = if self.ultra.is_some() { self.run_ultra_four(from, to) } else { self.run_four_rows(from, to) };
                for r in from..to {
                    let w = self.row(r);
                    for (t, a) in self.act.chunks_exact(self.act_bytes).enumerate().skip(done) {
                        let v = match self.kernel {
                            Some(k) => k.dot(w, a),
                            None => match (self.small, self.ultra) {
                                (Some(k), _) => k.dot(w, a),
                                (_, Some(u)) => u.dot(w, a),
                                (None, None) => vec_dot(self.ty, w, a, self.cols),
                            },
                        };
                        // SAFETY: only the task that has row `r` writes to it.
                        unsafe { self.out.slice(t * self.rows + r, 1)[0] = v };
                    }
                }
            }
        }
    }

    fn run_ultra_four(&self, from: usize, to: usize) -> usize {
        let Some(u) = self.ultra else { return 0 };
        let mut done = 0;
        for acts in self.act.chunks_exact(self.act_bytes * 4) {
            for r in from..to {
                for (i, v) in u.dot4(self.row(r), acts).into_iter().enumerate() {
                    // SAFETY: only the task that has row `r` writes to it.
                    unsafe { self.out.slice((done + i) * self.rows + r, 1)[0] = v };
                }
            }
            done += 4;
        }
        done
    }

    fn row(&self, r: usize) -> &[u8] {
        &self.weights[r * self.row_bytes..(r + 1) * self.row_bytes]
    }

    /// Computes rows `from..to` for the activation rows that fill groups of `FourRows::N`, and says how many those were.
    /// All weight rows take one group before the next one, so they stay in the cache of the core and only the
    /// activations change. The other way round, every weight row would read all the activations again.
    fn run_four_rows(&self, from: usize, to: usize) -> usize {
        let Some(k) = self.four_rows else { return 0 };
        let mut done = 0;
        for acts in self.act.chunks_exact(self.act_bytes * FourRows::N) {
            for r in from..to {
                for (i, v) in k.dot(self.row(r), acts).into_iter().enumerate() {
                    // SAFETY: only the task that has row `r` writes to it.
                    unsafe { self.out.slice((done + i) * self.rows + r, 1)[0] = v };
                }
            }
            done += FourRows::N;
        }
        done
    }

    fn run_panels(&self, k: Kernel, panels: &mut Vec<Panel>, from: usize, to: usize) {
        let blocks = self.cols / 256;
        let count = (to - from).div_ceil(PANEL);
        if panels.len() < count * blocks {
            panels.resize(count * blocks, Panel::ZERO);
        }
        for (i, p) in panels.chunks_exact_mut(blocks).take(count).enumerate() {
            let r = from + i * PANEL;
            k.pack(&self.weights[r * self.row_bytes..(r + PANEL).min(to) * self.row_bytes], self.row_bytes, p);
        }
        for (s, act) in self.act.chunks(STRIP * self.act_bytes).enumerate() {
            let mut out = [[0f32; PANEL]; STRIP];
            let out = &mut out[..act.len() / self.act_bytes];
            for (i, p) in panels.chunks_exact(blocks).take(count).enumerate() {
                k.strip(p, act, out);
                let r = from + i * PANEL;
                let rows = PANEL.min(to - r);
                for (t, o) in out.iter().enumerate() {
                    // SAFETY: only the task that has these rows writes to them.
                    let to = unsafe { self.out.slice((s * STRIP + t) * self.rows + r, rows) };
                    to.copy_from_slice(&o[..rows]);
                }
            }
        }
    }

    /// For so few activation rows that packing the weights would take longer than it saves.
    #[cfg(target_arch = "x86_64")]
    fn run_rows32(&self, kernel: Packed32, heads: &mut Vec<packed32::Head>, from: usize, to: usize) {
        for (t, act) in self.act.chunks_exact(self.act_bytes).enumerate() {
            kernel.heads(act, heads);
            for first in (from..to).step_by(4) {
                let count = 4.min(to - first);
                let products = kernel.rows(std::array::from_fn(|i| self.row(first + i.min(count - 1))), act, heads);
                // SAFETY: only the task that has these rows writes to them.
                unsafe { self.out.slice(t * self.rows + first, count) }.copy_from_slice(&products[..count]);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn run_packed32(&self, kernel: Packed32, panels: &mut Vec<packed32::Panel>, heads: &mut Vec<packed32::Head>, from: usize, to: usize) {
        let blocks = self.cols / 32;
        let count = (to - from).div_ceil(PANEL);
        if panels.len() < count * blocks {
            panels.resize(count * blocks, packed32::Panel::ZERO);
        }
        for (i, panel) in panels.chunks_exact_mut(blocks).take(count).enumerate() {
            let first = from + i * PANEL;
            kernel.pack(&self.weights[first * self.row_bytes..(first + PANEL).min(to) * self.row_bytes], self.row_bytes, panel);
        }
        for (i, act) in self.act.chunks(STRIP * self.act_bytes).enumerate() {
            kernel.heads(act, heads);
            let mut results = [[0f32; PANEL]; STRIP];
            let results = &mut results[..act.len() / self.act_bytes];
            for (j, panel) in panels.chunks_exact(blocks).take(count).enumerate() {
                kernel.strip(panel, act, heads, results);
                let first = from + j * PANEL;
                let rows = PANEL.min(to - first);
                for (k, result) in results.iter().enumerate() {
                    // SAFETY: only the task that has these rows writes to them.
                    let out = unsafe { self.out.slice((i * STRIP + k) * self.rows + first, rows) };
                    out.copy_from_slice(&result[..rows]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::math::quantize;
    use super::*;

    /// Random weight rows with small scales, and activations.
    fn data(ty: GgmlType, rows: usize, cols: usize, n: usize) -> (Vec<u8>, Vec<f32>) {
        let mut seed = 77u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let mut w: Vec<u8> = (0..rows * ty.row_bytes(cols)).map(|_| next()).collect();
        let scales: &[usize] = match ty {
            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q4_1 | GgmlType::Q5_1 => &[0, 2],
            GgmlType::Q6K => &[208],
            GgmlType::Q3K => &[108],
            GgmlType::Q2K => &[80, 82],
            GgmlType::Tq1_0 => &[52],
            GgmlType::Tq2_0 => &[64],
            _ => &[0],
        };
        if ty == GgmlType::Mxfp4 {
            for (i, b) in w.chunks_exact_mut(ty.type_size()).enumerate() {
                // E8M0 exponents around 2^-9..2^-2 keep magnitudes comparable to the f16-scaled types.
                b[0] = 119 + (i % 8) as u8;
            }
        } else if ty == GgmlType::Iq1M {
            // Keep the packed f16 scale bits in the top nibble of each u16 finite and small.
            for b in w.chunks_exact_mut(ty.type_size()) {
                for o in [48usize, 50, 52, 54] {
                    let v = u16::from_le_bytes([b[o], b[o + 1]]);
                    let nib = match o {
                        48 => 0x0,
                        50 => 0x0,
                        52 => 0x1,
                        _ => 0x0,
                    };
                    let v = (v & 0x0fff) | (nib << 12);
                    b[o..o + 2].copy_from_slice(&v.to_le_bytes());
                }
            }
        } else {
            // The other numbers in an IQ4_XS weight reach 127 and 32, so this keeps the weights as small as the others.
            let unit = if ty == GgmlType::Iq4Xs { 0.0002 } else { 0.001 };
            for (i, b) in w.chunks_exact_mut(ty.type_size()).enumerate() {
                for (j, at) in scales.iter().enumerate() {
                    let d = half::f16::from_f32(unit * (1 + (i * 3 + j) % 9) as f32);
                    b[*at..at + 2].copy_from_slice(&d.to_le_bytes());
                }
            }
        }
        (w, (0..n * cols).map(|_| next() as f32 * 0.02 - 2.5).collect())
    }

    #[test]
    fn every_level_agrees_with_plain() {
        let pool = Pool::new(3);
        use GgmlType::*;
        for ty in [Q2K, Q3K, Q4K, Q5K, Q6K, Iq4Xs, Iq3Xxs, Iq3S, Iq2Xxs, Iq2Xs, Iq2S, Iq1S, Iq1M, Tq1_0, Tq2_0, Q8_0] {
            // With 45 rows, a task has full panels and then a part of one.
            for (rows, cols, n) in
                [(1, 256, 1), (37, 512, 1), (70, 768, 2), (16, 256, 3), (45, 256, 4), (48, 256, 8), (131, 512, 15), (65, 2048, 22)]
            {
                let (w, x) = data(ty, rows, cols, n);
                let fmt = act_format(ty);
                let mut act = vec![0u8; n * fmt.row_bytes(cols)];
                quantize(Cpu::all()[0], fmt, &x, &mut act);
                for cpu in Cpu::all() {
                    let mut out = vec![f32::NAN; n * rows];
                    products(cpu, &pool, vec![Product { ty, cols, weights: &w, act: &act, out: &mut out }]);
                    for t in 0..n {
                        let a = &act[t * fmt.row_bytes(cols)..][..fmt.row_bytes(cols)];
                        for r in 0..rows {
                            let row = &w[r * ty.row_bytes(cols)..][..ty.row_bytes(cols)];
                            let (got, want) = (out[t * rows + r], vec_dot(ty, row, a, cols));
                            let near = (got - want).abs() <= 1e-4 * want.abs().max(1.0);
                            assert!(near, "{} {} {rows}x{cols}x{n} row {r} token {t}: {got} {want}", cpu.name(), ty.name());
                        }
                    }
                }
            }
        }
    }

    /// Activations that are all zero but one show each weight with its sign and scale, which a sum of 256 can hide.
    #[test]
    fn single_iq_rows_give_every_weight() {
        let pool = Pool::new(1);
        for ty in [GgmlType::Iq2Xs, GgmlType::Iq2S, GgmlType::Iq3Xxs, GgmlType::Iq3S] {
            // Random blocks, enough to hold every place in the tables and every pattern of signs.
            let (w, _) = data(ty, 200, 256, 1);
            for place in 0..256 {
                let mut x = vec![0.0; 256];
                x[place] = 1.0;
                let mut act = vec![0u8; act_format(ty).row_bytes(256)];
                quantize(Cpu::all()[0], act_format(ty), &x, &mut act);
                for cpu in Cpu::all() {
                    let mut out = vec![f32::NAN; 200];
                    products(cpu, &pool, vec![Product { ty, cols: 256, weights: &w, act: &act, out: &mut out }]);
                    for (r, row) in w.chunks_exact(ty.row_bytes(256)).enumerate() {
                        let (got, want) = (out[r], vec_dot(ty, row, &act, 256));
                        // Kernels that add 64 to each weight take it off again in floats, which loses the last digits.
                        assert!(
                            (got - want).abs() <= 2e-5 * want.abs(),
                            "{} {} row {r} weight {place}: {got} {want}",
                            cpu.name(),
                            ty.name()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn four_rows_at_once_equal_one_at_a_time() {
        let pool = Pool::new(2);
        for ty in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Iq4Nl, GgmlType::Mxfp4, GgmlType::Q4_1, GgmlType::Q5_0, GgmlType::Q5_1] {
            // 32 weights to a block, and activation rows that do and don't fill groups of four.
            for (rows, cols, n) in [(1, 32, 4), (9, 96, 5), (20, 288, 7), (3, 64, 3), (11, 2048, 13), (45, 96, 15)] {
                let (mut w, x) = data(ty, rows, cols, n);
                // A first row of the largest weights.
                for b in w[..ty.row_bytes(cols)].chunks_exact_mut(ty.type_size()) {
                    match ty {
                        GgmlType::Q8_0 => b[2..].fill(0x80),
                        GgmlType::Mxfp4 => b[1..].fill(0x77),
                        GgmlType::Q4_1 | GgmlType::Q5_1 => b[4..].fill(0xff),
                        GgmlType::Q5_0 => b[2..].fill(0xff),
                        _ => b[2..].fill(0),
                    }
                }
                let fmt = act_format(ty);
                let mut act = vec![0u8; n * fmt.row_bytes(cols)];
                quantize(Cpu::all()[0], fmt, &x, &mut act);
                for cpu in Cpu::all() {
                    let mut out = vec![f32::NAN; n * rows];
                    products(cpu, &pool, vec![Product { ty, cols, weights: &w, act: &act, out: &mut out }]);
                    for (t, a) in act.chunks_exact(fmt.row_bytes(cols)).enumerate() {
                        let mut one = vec![f32::NAN; rows];
                        products(cpu, &pool, vec![Product { ty, cols, weights: &w, act: a, out: &mut one }]);
                        let got: Vec<u32> = out[t * rows..][..rows].iter().map(|v| v.to_bits()).collect();
                        let want: Vec<u32> = one.iter().map(|v| v.to_bits()).collect();
                        assert_eq!(got, want, "{} {} {rows}x{cols}x{n} token {t}", cpu.name(), ty.name());
                    }
                }
            }
        }
    }

    /// A prompt's products have few long tasks unless the step follows the number of threads, and then the cores that
    /// finish early have nothing left to take.
    #[test]
    fn tasks_get_smaller_with_more_threads_and_keep_the_bits() {
        let cpu = *Cpu::all().last().expect("there is always one level");
        let (ty, rows, cols, n) = (GgmlType::Q4K, 2048, 2048, 4);
        let (w, x) = data(ty, rows, cols, n);
        let fmt = act_format(ty);
        let mut act = vec![0u8; n * fmt.row_bytes(cols)];
        quantize(Cpu::all()[0], fmt, &x, &mut act);
        let run = |threads: usize| {
            let mut out = vec![0f32; n * rows];
            let mut tasks = 0;
            let step = cut(cpu, threads, 1, Product { ty, cols, weights: &w, act: &act, out: &mut out }, &mut tasks).step;
            products(cpu, &Pool::new(threads), vec![Product { ty, cols, weights: &w, act: &act, out: &mut out }]);
            (step, tasks, out.iter().map(|v| v.to_bits()).collect::<Vec<u32>>())
        };
        let (one, few, many) = (run(1), run(6), run(24));
        if Kernel::new(cpu, ty).is_some_and(|k| k.packs()) {
            assert_eq!([one.0, few.0, many.0], [PANEL_ROWS, PANEL_ROWS, PANEL]);
            assert!(many.1 >= 4 * 24, "{} tasks", many.1);
        }
        assert!(one.2 == few.2 && one.2 == many.2);
    }

    /// Every task with blocks of 32 prepares the whole prompt again, so smaller tasks made Q4_0 prompts 40 % slower.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn tasks_with_blocks_of_32_stay_large() {
        let cpu = *Cpu::all().last().expect("there is always one level");
        let (ty, rows, cols, n) = (GgmlType::Q4_0, 576, 576, 4);
        let (w, x) = data(ty, rows, cols, n);
        let fmt = act_format(ty);
        let mut act = vec![0u8; n * fmt.row_bytes(cols)];
        quantize(Cpu::all()[0], fmt, &x, &mut act);
        let mut out = vec![0f32; n * rows];
        let cut = cut(cpu, 24, 1, Product { ty, cols, weights: &w, act: &act, out: &mut out }, &mut 0);
        if cut.packed32.is_some() {
            assert_eq!(cut.step, PANEL_ROWS);
        }
    }

    /// A processor with AVX-VNNI would pass the tests above without the panels too.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx_vnni_packs_blocks_of_32_weights() {
        for cpu in Cpu::all() {
            for ty in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Iq4Nl, GgmlType::Mxfp4] {
                assert_eq!(Packed32::new(cpu, ty).is_some(), cpu.level() == Level::AvxVnni, "{} {}", cpu.name(), ty.name());
            }
        }
    }

    /// The largest products of every type, where a 16-bit sum would overflow first.
    #[test]
    fn extreme_values_do_not_overflow() {
        let pool = Pool::new(1);
        // In IQ4_XS the bits 0 stand for the largest weight and scale, both negative.
        use GgmlType::*;
        let types = [Q2K, Q3K, Q4K, Q5K, Q6K, Iq3Xxs, Iq3S, Iq2Xxs, Iq2Xs, Iq2S].map(|ty| (ty, 0xff));
        for (ty, bits) in types.into_iter().chain([(Iq4Xs, 0)]) {
            let (rows, cols) = (16, 512);
            let mut w = vec![bits; rows * ty.row_bytes(cols)];
            let one = half::f16::from_f32(1e-3).to_le_bytes();
            for b in w.chunks_exact_mut(ty.type_size()) {
                match ty {
                    // The bits 0 in the scales stand for the largest one.
                    GgmlType::Q3K => {
                        b[96..108].fill(0);
                        b[108..].copy_from_slice(&one);
                    }
                    GgmlType::Q6K => {
                        b[192..208].fill(0x7f);
                        b[208..].copy_from_slice(&one);
                    }
                    GgmlType::Q2K => {
                        b[80..82].copy_from_slice(&one);
                        b[82..84].copy_from_slice(&one);
                    }
                    Iq4Xs | Iq3Xxs | Iq3S | Iq2Xxs | Iq2Xs | Iq2S => b[..2].copy_from_slice(&one),
                    _ => {
                        b[..2].copy_from_slice(&one);
                        b[2..4].copy_from_slice(&one);
                    }
                }
            }
            for sign in [1.0f32, -1.0] {
                // All 127, or all -127 apart from the first, which fixes the sign of the scale.
                let x: Vec<f32> = (0..8 * cols).map(|i| if i % 256 == 0 { -1.0 } else { sign }).collect();
                let mut act = vec![0u8; 8 * 584];
                quantize(Cpu::all()[0], act_format(ty), &x, &mut act);
                for cpu in Cpu::all() {
                    let mut out = vec![0f32; 8 * rows];
                    products(cpu, &pool, vec![Product { ty, cols, weights: &w, act: &act, out: &mut out }]);
                    let want = vec_dot(ty, &w[..ty.row_bytes(cols)], &act[..584], cols);
                    assert!(out.iter().all(|v| (v - want).abs() <= 1e-5 * want.abs()), "{} {}: {want} {out:?}", cpu.name(), ty.name());
                }
            }
        }
    }

    /// The tests below compare with the plain code, which a kernel that nothing calls passes too.
    #[test]
    fn blocks_of_32_weights_have_a_kernel() {
        use GgmlType::*;
        for cpu in Cpu::all() {
            let fast = cpu.level() != Level::Plain;
            for ty in [Iq4Nl, Mxfp4, Q4_1, Q5_0, Q5_1] {
                assert_eq!(Small::new(cpu, ty).is_some(), fast, "{} {}", cpu.name(), ty.name());
            }
            assert_eq!(Small::new(cpu, Q4_0).is_some(), fast && cfg!(target_arch = "x86_64"), "{}", cpu.name());
        }
    }

    /// Random blocks hold every value of a table, and activations of all 127 are the ones that would not fit 16 bits.
    #[test]
    fn small_block_kernels_match_the_plain_code() {
        use GgmlType::*;
        let pool = Pool::new(2);
        let rows = 5;
        for (ty, cols) in [Q4_0, Iq4Nl, Mxfp4, Q4_1, Q5_0, Q5_1].into_iter().flat_map(|ty| [32, 64, 96, 160, 288].map(|cols| (ty, cols))) {
            let (mut w, x) = data(ty, rows, cols, 3);
            // The first row holds only one value, the one furthest from zero: all bits clear, or all set for the types
            // whose values start at zero.
            let (scales, bits) = match ty {
                Mxfp4 => (1, 0x77),
                Q4_1 | Q5_1 => (4, 0xff),
                _ => (2, 0),
            };
            w[..ty.row_bytes(cols)].chunks_exact_mut(ty.type_size()).for_each(|b| b[scales..].fill(bits));
            for x in [x, vec![1.0; 3 * cols], vec![-1.0; 3 * cols]] {
                let mut act = vec![0u8; 3 * act_format(ty).row_bytes(cols)];
                quantize(Cpu::all()[0], act_format(ty), &x, &mut act);
                for cpu in Cpu::all() {
                    let mut out = vec![0f32; 3 * rows];
                    products(cpu, &pool, vec![Product { ty, cols, weights: &w, act: &act, out: &mut out }]);
                    for (t, a) in act.chunks_exact(act.len() / 3).enumerate() {
                        for (r, row) in w.chunks_exact(ty.row_bytes(cols)).enumerate() {
                            let (got, want) = (out[t * rows + r], vec_dot(ty, row, a, cols));
                            assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "{} {}: {got} {want}", cpu.name(), ty.name());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_list_runs_as_one_step_beside_other_work() {
        let pool = Pool::new(4);
        let cpu = Cpu::get();
        let shapes = [(40usize, 256usize, 1usize), (200, 512, 5), (3, 256, 9), (64, 1024, 1)];
        let data: Vec<_> = shapes
            .iter()
            .map(|(rows, cols, n)| {
                let (w, x) = data(GgmlType::Q4K, *rows, *cols, *n);
                let mut act = vec![0u8; n * cols / 256 * 292];
                quantize(cpu, act_format(GgmlType::Q4K), &x, &mut act);
                (w, act)
            })
            .collect();
        let new = || shapes.map(|(rows, _, n)| vec![0f32; rows * n]);
        let list = |outs: &mut [Vec<f32>]| -> usize {
            let mut done = 0;
            for alone in [true, false] {
                let list: Vec<Product> = outs
                    .iter_mut()
                    .zip(&data)
                    .zip(shapes)
                    .map(|((out, (w, act)), (_, cols, _))| Product { ty: GgmlType::Q4K, cols, weights: w, act, out })
                    .collect();
                if alone {
                    list.into_iter().for_each(|p| products(cpu, &pool, vec![p]));
                } else {
                    done = products_beside(cpu, &pool, list, || 7);
                }
            }
            done
        };
        let (mut once, mut both) = (new(), new());
        assert_eq!(list(&mut both), 7);
        for ((out, (w, act)), (_, cols, _)) in once.iter_mut().zip(&data).zip(shapes) {
            products(cpu, &pool, vec![Product { ty: GgmlType::Q4K, cols, weights: w, act, out }]);
        }
        assert_eq!(once, both);
    }

    #[test]
    fn ultra_four_rows_equal_one_at_a_time() {
        let pool = Pool::new(2);
        for ty in [GgmlType::Iq1S, GgmlType::Iq1M, GgmlType::Tq1_0, GgmlType::Tq2_0] {
            for (rows, cols, n) in [(1, 256, 4), (9, 512, 5), (17, 768, 7), (3, 256, 3)] {
                let (w, x) = data(ty, rows, cols, n);
                let fmt = act_format(ty);
                let mut act = vec![0u8; n * fmt.row_bytes(cols)];
                quantize(Cpu::all()[0], fmt, &x, &mut act);
                for cpu in Cpu::all() {
                    let mut out = vec![f32::NAN; n * rows];
                    products(cpu, &pool, vec![Product { ty, cols, weights: &w, act: &act, out: &mut out }]);
                    for (t, a) in act.chunks_exact(fmt.row_bytes(cols)).enumerate() {
                        let mut one = vec![f32::NAN; rows];
                        products(cpu, &pool, vec![Product { ty, cols, weights: &w, act: a, out: &mut one }]);
                        let got: Vec<u32> = out[t * rows..][..rows].iter().map(|v| v.to_bits()).collect();
                        let want: Vec<u32> = one.iter().map(|v| v.to_bits()).collect();
                        assert_eq!(got, want, "{} {} {rows}x{cols}x{n} token {t}", cpu.name(), ty.name());
                    }
                }
            }
        }
    }

    #[test]
    fn float_four_rows_match_plain() {
        let pool = Pool::new(2);
        for ty in [GgmlType::F16, GgmlType::Bf16] {
            for (rows, cols, n) in [(1, 1, 4), (3, 7, 5), (9, 15, 7), (5, 33, 3), (7, 257, 11)] {
                let mut w = vec![0u8; rows * cols * 2];
                for (i, b) in w.chunks_exact_mut(2).enumerate() {
                    let v = (i as f32 * 0.13 - 2.0) * 0.25;
                    let bits = if ty == GgmlType::F16 { half::f16::from_f32(v).to_bits() } else { half::bf16::from_f32(v).to_bits() };
                    b.copy_from_slice(&bits.to_le_bytes());
                }
                let x: Vec<f32> = (0..n * cols).map(|i| (i as f32 * 0.07) % 3.0 - 1.5).collect();
                let mut act = vec![0u8; n * cols * 4];
                quantize(Cpu::all()[0], act_format(ty), &x, &mut act);
                for cpu in Cpu::all() {
                    let mut out = vec![f32::NAN; n * rows];
                    products(cpu, &pool, vec![Product { ty, cols, weights: &w, act: &act, out: &mut out }]);
                    for t in 0..n {
                        let a = &act[t * cols * 4..][..cols * 4];
                        for r in 0..rows {
                            let row = &w[r * cols * 2..][..cols * 2];
                            let (got, want) = (out[t * rows + r], vec_dot(ty, row, a, cols));
                            let near = (got - want).abs() <= 1e-4 * want.abs().max(1.0);
                            assert!(near, "{} {} {rows}x{cols}x{n} r={r} t={t}: {got} {want}", cpu.name(), ty.name());
                        }
                    }
                }
            }
        }
    }
}
