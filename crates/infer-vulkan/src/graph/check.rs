//! Runs the kernels that depend on how a driver handles matrices and subgroups on small random data, and compares
//! them with the CPU. Every model load does this, as nobody has tested most cards and drivers.

use super::few::Few;
use super::linear::{Past, Rest, Rooms};
use super::vk::{Buffer, Place, Slice, Traits};
use super::{has_nv_tiles, vector_kind, Acts, Builder, Heads, Mat, Net, Out, Reads, Tiles, VectorKind};
use infer_core::graph::{LinearShape, Timing};
use infer_core::quant::{dequantize_row, GgmlType};
use infer_core::threads::on_threads;
use std::sync::{Arc, Mutex, PoisonError};

/// What differed from the CPU.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Wrong {
    Batch(GgmlType),
    Vector(GgmlType),
    Few(GgmlType),
    Attention,
    Linear,
}

impl Wrong {
    pub fn what(self) -> String {
        match self {
            Wrong::Batch(ty) => format!("products of {} matrices", ty.name()),
            Wrong::Vector(ty) => format!("products of {} matrices with one token", ty.name()),
            Wrong::Few(ty) => format!("products of {} matrices with few tokens", ty.name()),
            Wrong::Attention => "attention".into(),
            Wrong::Linear => "linear attention".into(),
        }
    }

    /// Turns off the feature that may be the cause, or returns false when only the plain kernels are left.
    pub fn leave_out(self, t: &mut Traits) -> bool {
        let on = match self {
            Wrong::Batch(ty) if t.nv_matrix && has_nv_tiles(ty) && t.decode_vector => &mut t.decode_vector,
            Wrong::Batch(ty) if t.nv_matrix && has_nv_tiles(ty) => &mut t.nv_matrix,
            Wrong::Batch(_) => &mut t.int_matrix,
            Wrong::Vector(_) if t.wide_vectors => &mut t.wide_vectors,
            Wrong::Vector(_) => &mut t.float_vectors,
            Wrong::Few(_) => &mut t.few_tokens,
            Wrong::Attention if t.float_matrix && t.wide_attention => &mut t.wide_attention,
            Wrong::Attention => &mut t.float_matrix,
            // There is only one kernel for each part.
            Wrong::Linear => return false,
        };
        std::mem::take(on)
    }
}

/// Rows of the test matrices: more than one workgroup of every kernel, and not a whole number of them.
const ROWS: usize = 136;
/// Rows of one that is smaller than the largest workgroups.
const FEW_ROWS: usize = 48;
/// Cache rows that attention sees.
const KV: usize = 256;
/// The largest window of the check, so that some rows are older than the window, some blocks of rows as a whole are, and
/// others are inside it as a whole.
const WINDOW: u32 = 120;
/// Largest difference allowed, relative to the root mean square of the right values. Correct kernels round to
/// 16-bit floats on the way and stay under 0.013. A misplaced element is off by about 1.
const TOLERANCE: f32 = 0.05;

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    /// Between -1 and 1.
    fn float(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1 << 23) as f32 - 1.0
    }

    fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.float()).collect()
    }

    /// Whole numbers up to 127 times the scale of their block of 32, which holds 127 of them once. The 8-bit format
    /// stores that exactly.
    fn acts(&mut self, n: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..n).map(|i| if i % 32 == 31 { 127.0 } else { (self.float() * 127.0).round() }).collect();
        for block in v.chunks_mut(32) {
            let scale = [0.125, 0.25, 0.5, 1.0][self.next() as usize >> 30];
            block.iter_mut().for_each(|v| *v *= scale);
        }
        v
    }

    fn weights(&mut self, ty: GgmlType, n: usize) -> Vec<u8> {
        let mut v: Vec<u8> = (0..ty.row_bytes(n)).map(|_| (self.next() >> 24) as u8).collect();
        for b in v.chunks_exact_mut(ty.type_size()) {
            // 16-bit floats near 0.001 times 1/8, 1/4, 1/2 or 1: the scale, and for Q4_K and Q5_K the scale of the
            // offsets, before the rest there and after it in Q6_K.
            let mut power = || (self.next() >> 30) as u8 * 4;
            match ty {
                GgmlType::F32 => b.copy_from_slice(&self.float().to_le_bytes()),
                GgmlType::F16 => b.copy_from_slice(&half::f16::from_f32(self.float()).to_le_bytes()),
                GgmlType::Bf16 => b.copy_from_slice(&self.float().to_le_bytes()[2..]),
                GgmlType::Q4K | GgmlType::Q5K => b[..4].copy_from_slice(&[0x18, 0x08 + power(), 0x20, 0x10 + power()]),
                GgmlType::Q8_0 => b[..2].copy_from_slice(&[0x18, 0x08 + power()]),
                _ => b[208..].copy_from_slice(&[0x18, 0x08 + power()]),
            }
        }
        v
    }
}

/// Test steps, their results, and what those should be.
struct Check<'a> {
    b: Builder<'a>,
    rng: Rng,
    /// What the kernel computes, a name for the log, the result and the right values.
    results: Vec<(Wrong, String, Arc<Buffer>, Want)>,
}

enum Want {
    Floats(Vec<f32>),
    /// The buffer holds 16-bit floats.
    Halves(Vec<f32>),
}

/// Adds steps and what they should compute to a check.
type Part<'a> = Box<dyn FnOnce(&mut Check) -> Result<(), String> + Send + 'a>;

/// Checks the kernels for many tokens. Returns the first that computes something else than the CPU, or `None` when all
/// are right. The log gets every one.
pub fn batches(net: &Net, tiles: &Tiles) -> Result<Option<Wrong>, String> {
    run(net, tiles, None, batch_parts(tiles))
}

/// The same for the kernels for a pass of few tokens.
pub fn few(net: &Net, few: &Few) -> Result<Option<Wrong>, String> {
    let part = |(kind, cols)| Box::new(move |c: &mut Check| c.few(kind, cols, few.tokens)) as Part;
    run(net, net.tiles(), Some(few), kinds(net).into_iter().map(part).collect())
}

/// The kinds of kernels for one token in use, and the columns of a matrix of each.
fn kinds(net: &Net) -> Vec<(VectorKind, usize)> {
    let mut kinds: Vec<(_, usize)> = Vec::new();
    for m in net.mats() {
        if !kinds.iter().any(|(k, _)| *k == m.kind) {
            kinds.push((m.kind, m.cols));
        }
    }
    kinds
}

/// The same for attention and the kernels for one token, and with `batches` for those of `net` for many tokens.
pub fn usual(net: &Net, batches: bool) -> Result<Option<Wrong>, String> {
    let kinds = kinds(net);
    let mut parts: Vec<Part> = vec![Box::new(|c| kinds.into_iter().try_for_each(|(kind, cols)| c.vector(kind, cols)))];
    let views = 0..net.views.len();
    parts.extend(views.flat_map(|v| [1, 70].map(move |n| Box::new(move |c: &mut Check| c.attention(v, n)) as Part)));
    if let Some(s) = net.extras.linear {
        parts.extend(
            [(1, 1, false), (5, 5, true), (9, 1, false)]
                .map(|(n, m, sigmoid)| Box::new(move |c: &mut Check| c.linear(s, n, m, sigmoid)) as Part),
        );
    }
    if batches {
        parts.extend(batch_parts(&net.kernels.tiles));
    }
    run(net, &net.kernels.tiles, None, parts)
}

fn batch_parts(tiles: &Tiles) -> Vec<Part<'static>> {
    let mut types: Vec<_> = tiles.by_type.iter().map(|(ty, tiles)| (*ty, tiles.len())).collect();
    types.sort_by_key(|(ty, _)| ty.name());
    let each = types.into_iter().flat_map(|(ty, n)| (0..n).map(move |i| (ty, i)));
    each.map(|(ty, i)| Box::new(move |c: &mut Check| c.batches(ty, i)) as Part).collect()
}

/// Prepares the parts on a thread each, as the CPU takes far longer for the right values than the GPU for its own. The
/// GPU then runs all of them at once.
fn run(net: &Net, tiles: &Tiles, few: Option<&Few>, parts: Vec<Part>) -> Result<Option<Wrong>, String> {
    let n = parts.len();
    let left = Mutex::new(parts.into_iter().enumerate());
    let prepare = || {
        let mut made = Vec::new();
        loop {
            let Some((i, part)) = left.lock().unwrap_or_else(PoisonError::into_inner).next() else { return made };
            let mut c = Check::new(net, tiles, few);
            made.push((i, part(&mut c).map(|()| (c.b.steps, c.results))));
        }
    };
    let mut made: Vec<_> = on_threads(n, "check", prepare).into_iter().flatten().collect();
    // In the order of the parts, as the first wrong kernel is the one that gives way.
    made.sort_by_key(|(i, _)| *i);
    let mut all = Check::new(net, tiles, few);
    for (_, part) in made {
        let (steps, results) = part?;
        all.b.steps.extend(steps);
        all.results.extend(results);
    }
    all.run()
}

fn floats(b: &Buffer, n: usize) -> Vec<f32> {
    let mut v = Vec::new();
    b.read_f32(n, &mut v);
    v
}

fn halves(b: &Buffer, n: usize) -> Vec<f32> {
    let pairs = floats(b, n.div_ceil(2));
    let both = pairs.iter().flat_map(|p| [p.to_bits() as u16, (p.to_bits() >> 16) as u16]);
    both.take(n).map(half_to_float).collect()
}

fn half_to_float(h: u16) -> f32 {
    let (sign, exp, frac) = (if h >> 15 == 1 { -1.0 } else { 1.0 }, (h >> 10 & 31) as i32, (h & 1023) as f32);
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 => f32::NAN,
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}

impl<'a> Check<'a> {
    fn new(net: &'a Net, tiles: &'a Tiles, few: Option<&'a Few>) -> Check<'a> {
        Check { b: Builder { net, tiles, few, steps: Vec::new(), tile: None }, rng: Rng(0x9e3779b9), results: Vec::new() }
    }

    fn run(self) -> Result<Option<Wrong>, String> {
        self.b.net.gpu.record(self.b.steps, None, Timing::Off)?.run()?;
        let mut wrong = None;
        for (what, name, buf, want) in &self.results {
            let (got, want) = match want {
                Want::Floats(w) => (floats(buf, w.len()), w),
                Want::Halves(w) => (halves(buf, w.len()), w),
            };
            let rms = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
            let most = got.iter().zip(want).map(|(g, w)| (g - w).abs()).fold(0.0, f32::max);
            // The largest of several values skips a NaN.
            let nans = got.iter().filter(|v| v.is_nan()).count();
            log::debug!("check: {name} differs by at most {:.5} of its root mean square, {nans} NaN", most / rms);
            if most > TOLERANCE * rms || nans > 0 {
                wrong = wrong.or(Some(*what));
            }
        }
        Ok(wrong)
    }

    fn buffer(&self, bytes: usize) -> Result<Slice, String> {
        // Zeros, as a kernel that writes nothing must not pass because of what was there.
        let b = self.b.net.gpu.buffer(bytes as u64, Place::Host)?;
        b.write(0, &vec![0; bytes]);
        Ok(b.all())
    }

    fn of_floats(&self, v: &[f32]) -> Result<Slice, String> {
        let b = self.b.net.gpu.buffer(v.len() as u64 * 4, Place::Host)?;
        b.write_f32(0, v);
        Ok(b.all())
    }

    fn of_numbers(&self, v: impl Iterator<Item = u32>) -> Result<Slice, String> {
        self.of_floats(&v.map(f32::from_bits).collect::<Vec<_>>())
    }

    /// Activations of `n` tokens. The kernels may read rows of 16-bit floats up to the next multiple of 256.
    fn of_acts(&self, x: &[f32], n: usize) -> Result<Acts, String> {
        let halves = x.len() / n * n.next_multiple_of(256) * 2;
        Ok(Acts { f: self.of_floats(x)?, q: self.buffer(x.len().div_ceil(128) * 144)?, h: self.buffer(halves)?, n })
    }

    fn matrix(&mut self, ty: GgmlType, rows: usize, cols: usize) -> Result<(Vec<f32>, Slice), String> {
        let data = self.rng.weights(ty, rows * cols);
        let mut plain = vec![0.0; rows * cols];
        dequantize_row(ty, &data, &mut plain);
        let b = self.b.net.gpu.buffer(data.len() as u64, Place::Host)?;
        b.write(0, &data);
        Ok((plain, b.all()))
    }

    /// Products in the three forms the graph uses, with the kernel at `tile`, whichever the graph would pick.
    fn batches(&mut self, ty: GgmlType, tile: usize) -> Result<(), String> {
        let cols = 512;
        let tiles = &self.b.tiles.by_type[&ty];
        let nv_matrix = tiles[tile].reads == Reads::Halves;
        let kernels = match tiles[tile].reads {
            Reads::Floats => "floats".into(),
            _ => Traits { nv_matrix, ..self.b.tiles.traits.clone() }.matrices(),
        };
        let (tile_rows, size, last) = (tiles[tile].rows, tiles[tile].tokens, tile + 1 == tiles.len());
        self.b.tile = Some(tile);
        for rows in [ROWS, FEW_ROWS] {
            let (w, at) = self.matrix(ty, rows, cols)?;
            let kind = vector_kind(&self.b.net.traits, ty, rows, cols);
            let mat = Mat { ty, rows, cols, kind, at };
            // As many tokens as the kernel takes, a few less as most prompts have, and more, which start a second
            // column of workgroups. The larger `mat_nv` kernels have other code for up to a quarter and up
            // to half a column.
            let counts = match nv_matrix {
                _ if rows == FEW_ROWS => vec![size - 3],
                true if size > 64 => vec![size, size - 3, size + size / 4, size + size / 2 - 3],
                false if last => vec![size, size - 3, size + 1],
                _ => vec![size, size - 3],
            };
            for m in counts {
                let x = self.rng.acts(m * cols);
                let a = self.of_acts(&x, m)?;
                self.b.convert(&a, &[(&mat, m)]);
                let name = format!("{} {tile_rows}x{size} with {kernels}", ty.name());
                self.products((Wrong::Batch(ty), name), &mat, &w, &a, &x, m)?;
            }
        }
        Ok(())
    }

    /// Products with the last of three tokens.
    fn vector(&mut self, kind: VectorKind, cols: usize) -> Result<(), String> {
        let (w, at) = self.matrix(kind.0, ROWS, cols)?;
        let mat = Mat { ty: kind.0, rows: ROWS, cols, kind, at };
        let x = self.rng.acts(3 * cols);
        let a = self.of_acts(&x, 3)?;
        self.b.convert(&a, &[(&mat, 1)]);
        self.products((Wrong::Vector(kind.0), format!("{} for one token", kind.0.name())), &mat, &w, &a, &x[2 * cols..], 1)
    }

    /// Products with all of `n` tokens by the kernels for few.
    fn few(&mut self, kind: VectorKind, cols: usize, n: usize) -> Result<(), String> {
        let (w, at) = self.matrix(kind.0, ROWS, cols)?;
        let mat = Mat { ty: kind.0, rows: ROWS, cols, kind, at };
        let x = self.rng.acts(n * cols);
        let a = self.of_acts(&x, n)?;
        self.b.convert(&a, &[(&mat, n)]);
        self.products((Wrong::Few(kind.0), format!("{} for {n} tokens as vectors", kind.0.name())), &mat, &w, &a, &x, n)
    }

    fn products(&mut self, (what, name): (Wrong, String), mat: &Mat, w: &[f32], a: &Acts, x: &[f32], m: usize) -> Result<(), String> {
        let dot = |t: usize, r: usize| -> f32 {
            let (x, w) = (&x[t * mat.cols..][..mat.cols], &w[r * mat.cols..][..mat.cols]);
            // Eight sums at a time, which compilers turn into vector code.
            let mut s = [0f32; 8];
            for (x, w) in x.chunks_exact(8).zip(w.chunks_exact(8)) {
                (0..8).for_each(|i| s[i] += x[i] * w[i]);
            }
            s.iter().sum()
        };
        let want: Vec<f32> = (0..m).flat_map(|t| (0..mat.rows).map(move |r| (t, r))).map(|(t, r)| dot(t, r)).collect();

        let plain = self.buffer(want.len() * 4)?;
        self.b.mat(mat, a, m, Out::Plain(&plain));

        let other: Vec<f32> = self.rng.floats(want.len()).iter().map(|v| v * 30.0).collect();
        let (add, from) = (self.buffer(want.len() * 4)?, self.of_floats(&other)?);
        self.b.mat(mat, a, m, Out::Add(&add, &from));
        let sum = want.iter().zip(&other).map(|(a, b)| a + b).collect();

        // Row `t` goes to cache row `m - 1 - t`, or to `t` with kernels that take only the first position.
        let in_order = m > 1 && self.b.as_vectors(m);
        let row = |t: u32| if in_order { t } else { m as u32 - 1 - t };
        let (cache, pos) = (self.buffer(want.len() * 2)?, self.of_numbers((0..m as u32).map(row))?);
        self.b.mat(mat, a, m, Out::Cache(&cache, &pos));
        let turned = (0..m as u32).flat_map(|t| &want[row(t) as usize * mat.rows..][..mat.rows]).copied().collect();

        self.results.push((what, format!("{name} to the cache"), cache.buffer(), Want::Halves(turned)));
        self.results.push((what, format!("{name} plus residual"), add.buffer(), Want::Floats(sum)));
        self.results.push((what, name, plain.buffer(), Want::Floats(want)));
        Ok(())
    }

    /// `n` tokens at the end of a cache whose last rows none of them may see. `view` is a number in `Net::views`.
    fn attention(&mut self, view: usize, n: usize) -> Result<(), String> {
        let net = self.b.net;
        let (hd, h, kvh) = (net.head_dim, net.n_head, net.n_head_kv);
        let window = net.views[view].window.min(WINDOW);
        let first = KV - 20 - n;
        // Steps of 1/64 are exact in 16 bits. The keys are large enough that a few of them win.
        let mut cache =
            |scale: f32| -> Vec<f32> { self.rng.floats(KV * kvh * hd).iter().map(|v| (v * scale * 64.0).round() / 64.0).collect() };
        let (k, v) = (cache(4.0), cache(4.0));
        let q = self.rng.floats(n * h * hd);
        let store =
            |c: &Check, v: &[f32]| c.of_numbers(v.chunks(2).map(|p| float_to_half(p[0]) as u32 | (float_to_half(p[1]) as u32) << 16));
        let (kc, vc) = (store(self, &k)?, store(self, &v)?);
        let pos = self.of_numbers((first..first + n).map(|p| p as u32))?;
        let out = self.buffer(n * h * hd * 4)?;
        let splits = self.buffer((h * hd + h * 2) * net.split(KV).0 * 4)?;
        let heads = Heads { q: self.of_floats(&q)?, out: out.clone(), splits };
        self.b.attention(view, window, &heads, (&kc, &vc), &pos, n, KV, net.attn_scale);

        let mut want = Vec::with_capacity(n * h * hd);
        for t in 0..n {
            for head in 0..h {
                let q = &q[(t * h + head) * hd..][..hd];
                let row = |c: usize| (c * kvh + head * kvh / h) * hd;
                let from = if window == 0 { 0 } else { (first + t + 1).saturating_sub(window as usize) };
                let seen = from..=first + t;
                let cap = |v: f32| if net.attn_softcap == 0.0 { v } else { (v / net.attn_softcap).tanh() * net.attn_softcap };
                let score = |c: usize| cap(q.iter().zip(&k[row(c)..]).map(|(a, b)| a * b).sum::<f32>() * net.attn_scale);
                let scores: Vec<f32> = seen.clone().map(score).collect();
                let top = scores.iter().copied().fold(f32::MIN, f32::max);
                let mut sum = 0.0;
                let mut mix = vec![0.0; hd];
                for (c, s) in seen.zip(&scores) {
                    let p = (s - top).exp();
                    sum += p;
                    mix.iter_mut().zip(&v[row(c)..]).for_each(|(m, v)| *m += p * v);
                }
                want.extend(mix.iter().map(|m| m / sum));
            }
        }
        self.results.push((Wrong::Attention, "attention".into(), out.buffer(), Want::Floats(want)));
        Ok(())
    }

    /// Linear attention without its matrices, for `n` tokens of which the last `m` get an answer.
    fn linear(&mut self, s: LinearShape, n: usize, m: usize, sigmoid_gate: bool) -> Result<(), String> {
        let (d, heads, channels) = (s.head_dim, s.value_heads, s.channels());
        let ([keeps, values], eps) = (s.memory(), self.b.net.eps);
        let mut random =
            |len: usize, scale: f32, more: f32| -> Vec<f32> { self.rng.floats(len).iter().map(|v| v * scale + more).collect() };
        let (mixed, alpha, beta) = (random(n * channels, 2.0, 0.0), random(n * heads, 2.0, 0.0), random(n * heads, 2.0, 0.0));
        let (gate, conv, norm) = (random(m * s.value_dim(), 2.0, 0.0), random(channels * s.kernel, 1.0, 0.0), random(d, 0.5, 1.0));
        let (bias, decay) = (random(heads, 1.0, 0.0), random(heads, 0.1, -0.15));
        let (rows, mut memory) = ([random(keeps, 2.0, 0.0), mixed.clone()].concat(), random(values, 0.5, 0.0));

        let past = Past { conv: self.of_floats(&rows[..keeps])?, heads: self.of_floats(&memory)? };
        let next = Past { conv: self.buffer(keeps * 4)?, heads: self.buffer(values * 4)? };
        let rest = Rest {
            shape: s,
            decay: self.of_floats(&[&bias[..], &decay].concat())?,
            conv: self.of_floats(&conv)?,
            norm: self.of_floats(&norm)?,
            sigmoid_gate,
        };
        let rooms = Rooms {
            mixed: self.of_floats(&mixed)?.buffer(),
            qkv: self.buffer(n * channels * 4)?.buffer(),
            alpha: self.of_floats(&alpha)?.buffer(),
            beta: self.of_floats(&beta)?.buffer(),
            read: self.buffer(n * s.value_dim() * 4)?.buffer(),
            gate: self.of_floats(&gate)?.buffer(),
        };
        self.b.delta_net(&rest, &rooms, &[past, next.clone()], n, m);

        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
        let mut want = Vec::with_capacity(gate.len());
        for t in 0..n {
            let mix = |c: usize| (0..s.kernel).map(|i| rows[(t + i) * channels + c] * conv[c * s.kernel + i]).sum::<f32>();
            let mut row: Vec<f32> = (0..channels).map(mix).map(|v| v * sigmoid(v)).collect();
            for head in row[..2 * s.key_dim()].chunks_mut(d) {
                let length = (dot(head, head) + eps).sqrt();
                head.iter_mut().for_each(|v| *v /= length);
            }
            for (h, memory) in memory.chunks_mut(d * d).enumerate() {
                let (q, k, v) = (h % s.key_heads, s.key_heads + h % s.key_heads, 2 * s.key_heads + h);
                let [q, k, v] = [q, k, v].map(|at| &row[at * d..][..d]);
                let keep = ((alpha[t * heads + h] + bias[h]).exp().ln_1p() * decay[h]).exp();
                let mut read = Vec::with_capacity(d);
                for (memory, v) in memory.chunks_mut(d).zip(v) {
                    memory.iter_mut().for_each(|m| *m *= keep);
                    let delta = (v - dot(memory, k)) * sigmoid(beta[t * heads + h]);
                    memory.iter_mut().zip(k).for_each(|(m, k)| *m += k * delta);
                    read.push(dot(memory, q) / (d as f32).sqrt());
                }
                if t >= n - m {
                    let length = (dot(&read, &read) / d as f32 + eps).sqrt();
                    let gate = &gate[((t + m - n) * heads + h) * d..];
                    let open = |g: f32| sigmoid(g) * if sigmoid_gate { 1.0 } else { g };
                    want.extend(read.iter().zip(&norm).zip(gate).map(|((v, w), g)| v / length * w * open(*g)));
                }
            }
        }
        let name = |what: &str| format!("linear attention, {what} after {n} tokens");
        self.results.push((
            Wrong::Linear,
            name("rows of the convolution"),
            next.conv.buffer(),
            Want::Floats(rows[n * channels..].to_vec()),
        ));
        self.results.push((Wrong::Linear, name("memory"), next.heads.buffer(), Want::Floats(memory)));
        self.results.push((Wrong::Linear, name("answer"), rooms.gate, Want::Floats(want)));
        Ok(())
    }
}

/// For multiples of 1/64 between -16 and 16.
fn float_to_half(v: f32) -> u16 {
    let b = v.to_bits();
    if v == 0.0 {
        return 0;
    }
    ((b >> 16 & 0x8000) + (((b >> 23 & 255) - 112) << 10) + (b >> 13 & 1023)) as u16
}
