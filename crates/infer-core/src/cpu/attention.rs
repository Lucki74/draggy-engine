//! The key and value cache of a layer, and attention over it. Queries that read the same cached head
//! are answered together, a block of cached rows at a time, so a block is read and converted once.
//!
//! A query with many rows sums them a chunk at a time and puts the chunks together in order. So one
//! token with a long text can give each chunk to a thread, and gets the same bits as in a batch.
//!
//! Scores and sums both come from one loop that adds 64 values times a number. For the scores the
//! keys lie with 64 rows side by side, one group for each dimension.

use super::math::{exp, fma, from_f16, per_level, quantize, to_f16};
#[cfg(target_arch = "x86_64")]
use super::{x86, Level};
use super::{Cpu, Parts, Pool};
use crate::quant::ActFmt;
#[cfg(any(not(target_arch = "aarch64"), test))]
use crate::quant::{dequantize_row, GgmlType};
use std::ops::Range;

/// Storage type of the key/value cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvType {
    #[default]
    F16,
    /// 8-bit blocks of 32 with an f16 scale: about 53% of the f16 size.
    Q8_0,
}

impl KvType {
    /// The type that `DRAGGY_KV` names.
    pub fn from_env() -> KvType {
        std::env::var("DRAGGY_KV").ok().and_then(|s| KvType::parse(&s)).unwrap_or_default()
    }

    pub fn parse(s: &str) -> Option<KvType> {
        match s.to_ascii_lowercase().as_str() {
            "f16" => Some(KvType::F16),
            "q8_0" | "q8" => Some(KvType::Q8_0),
            _ => None,
        }
    }
}

enum Data {
    F16(Vec<u16>),
    Q8_0(Vec<u8>),
}

impl Data {
    fn new(kind: KvType, n: usize) -> Data {
        match kind {
            KvType::F16 => Data::F16(vec![0; n]),
            KvType::Q8_0 => Data::Q8_0(vec![0; ActFmt::Q8_0.row_bytes(n)]),
        }
    }

    fn parts(&mut self) -> DataParts<'_> {
        match self {
            Data::F16(d) => DataParts::F16(Parts::new(d)),
            Data::Q8_0(d) => DataParts::Q8_0(Parts::new(d)),
        }
    }

    /// Copies `n` values of `from` as they are stored, all counted in values. Both ends are ends of blocks in Q8_0.
    fn copy(&mut self, to: usize, from: &Data, at: usize, n: usize) {
        match (self, from) {
            (Data::F16(d), Data::F16(s)) => d[to..to + n].copy_from_slice(&s[at..at + n]),
            (Data::Q8_0(d), Data::Q8_0(s)) => {
                d[q8_bytes(to)..q8_bytes(to + n)].copy_from_slice(&s[q8_bytes(at)..q8_bytes(at + n)]);
            }
            _ => unreachable!("a copy has the type of its cache"),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Data::F16(d) => size_of_val(&d[..]),
            Data::Q8_0(d) => d.len(),
        }
    }

    /// Values from `at` on.
    fn read(&self, cpu: Cpu, at: usize, out: &mut [f32]) {
        match self {
            Data::F16(d) => from_f16(cpu, &d[at..at + out.len()], out),
            Data::Q8_0(d) => {
                let src = &d[q8_bytes(at)..q8_bytes(at + out.len())];
                #[cfg(target_arch = "x86_64")]
                if cpu.level() != Level::Plain {
                    // SAFETY: every level above plain has AVX2 and F16C; src/out hold whole Q8_0 blocks.
                    unsafe { dequant_q8_0_avx2(src, out) };
                } else {
                    dequantize_row(GgmlType::Q8_0, src, out);
                }
                #[cfg(target_arch = "aarch64")]
                {
                    let _ = cpu;
                    // SAFETY: AArch64 baseline guarantees NEON; src/out hold whole Q8_0 blocks.
                    unsafe { dequant_q8_0_neon(src, out) };
                }
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                dequantize_row(GgmlType::Q8_0, src, out);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn dequant_q8_0_avx2(src: &[u8], out: &mut [f32]) {
    use core::arch::x86_64::*;
    assert!(out.len() % 32 == 0 && src.len() >= out.len() / 32 * 34);
    for (b, y) in src.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
        let bits = u16::from_le_bytes([b[0], b[1]]);
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)));
        let dv = _mm256_set1_ps(d);
        let q = b[2..34].as_ptr();
        for i in 0..4 {
            let v8 = _mm_loadl_epi64(q.add(i * 8).cast());
            let v32 = _mm256_cvtepi8_epi32(v8);
            let vf = _mm256_mul_ps(_mm256_cvtepi32_ps(v32), dv);
            _mm256_storeu_ps(y.as_mut_ptr().add(i * 8), vf);
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dequant_q8_0_neon(src: &[u8], out: &mut [f32]) {
    use core::arch::aarch64::*;
    assert!(out.len() % 32 == 0 && src.len() >= out.len() / 32 * 34);
    for (b, y) in src.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
        let d = half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
        let dv = vdupq_n_f32(d);
        let q = b[2..34].as_ptr();
        let yp = y.as_mut_ptr();
        for half in 0..2 {
            let v8 = vld1q_s8(q.add(half * 16).cast());
            let lo16 = vmovl_s8(vget_low_s8(v8));
            let hi16 = vmovl_s8(vget_high_s8(v8));
            let dst = yp.add(half * 16);
            vst1q_f32(dst, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), dv));
            vst1q_f32(dst.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), dv));
            vst1q_f32(dst.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), dv));
            vst1q_f32(dst.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), dv));
        }
    }
}

fn q8_bytes(n: usize) -> usize {
    ActFmt::Q8_0.row_bytes(n)
}

enum DataParts<'a> {
    F16(Parts<'a, u16>),
    Q8_0(Parts<'a, u8>),
}

/// Keys and values of one layer. All rows of a head lie together, padded to whole blocks.
///
/// Values lie row after row, and so do keys in Q8_0, whose blocks run along a row. Keys in F16 lie block after
/// block, and in a block the 64 rows of the first dimension come first, then those of the second.
///
/// A cache that wraps holds the last rows of a text of any length: position `p` lies in row `p % rows`. As `rows` is a
/// multiple of `BLOCK`, a position has the same place in its block as without that.
pub struct Cache {
    rows: usize,
    wraps: bool,
    heads: usize,
    dim: usize,
    keys: Data,
    values: Data,
}

impl Cache {
    /// Room for `rows` tokens with `heads` heads of `dim` values, which must be a multiple of 32 for Q8_0.
    pub fn new(kind: KvType, rows: usize, heads: usize, dim: usize) -> Cache {
        Cache::with(kind, rows, heads, dim, false)
    }

    /// Room for the last `rows` tokens of a text.
    pub fn wrapping(kind: KvType, rows: usize, heads: usize, dim: usize) -> Cache {
        Cache::with(kind, rows, heads, dim, true)
    }

    pub fn wraps(&self) -> bool {
        self.wraps
    }

    fn with(kind: KvType, rows: usize, heads: usize, dim: usize, wraps: bool) -> Cache {
        assert!(kind == KvType::F16 || dim % 32 == 0);
        let rows = rows.next_multiple_of(BLOCK);
        let data = || Data::new(kind, rows * heads * dim);
        Cache { rows, wraps, heads, dim, keys: data(), values: data() }
    }

    /// Where in a head the block of rows from position `block * BLOCK` on begins.
    fn place(&self, block: usize) -> usize {
        block * BLOCK % self.rows
    }

    /// The blocks that hold these positions, as they are stored.
    pub fn copy(&self, positions: Range<usize>) -> Rows {
        let blocks = positions.start / BLOCK..positions.end.div_ceil(BLOCK);
        let n = blocks.len() * BLOCK * self.dim;
        let empty = |of: &Data| match of {
            Data::F16(_) => Data::new(KvType::F16, n * self.heads),
            Data::Q8_0(_) => Data::new(KvType::Q8_0, n * self.heads),
        };
        let mut rows = Rows { keys: empty(&self.keys), values: empty(&self.values), blocks };
        for (at, place) in self.places(rows.blocks.clone()) {
            rows.keys.copy(at, &self.keys, place, BLOCK * self.dim);
            rows.values.copy(at, &self.values, place, BLOCK * self.dim);
        }
        rows
    }

    /// Writes what `copy` took from this cache to its place again.
    pub fn put_back(&mut self, rows: &Rows) {
        for (at, place) in self.places(rows.blocks.clone()) {
            self.keys.copy(place, &rows.keys, at, BLOCK * self.dim);
            self.values.copy(place, &rows.values, at, BLOCK * self.dim);
        }
    }

    /// For each head and block, where it begins in a copy of these blocks and where it does here, counted in values.
    fn places(&self, blocks: Range<usize>) -> Vec<(usize, usize)> {
        let all = (0..self.heads).flat_map(|head| blocks.clone().map(move |block| (head, block)));
        all.enumerate().map(|(i, (head, block))| (i * BLOCK * self.dim, (head * self.rows + self.place(block)) * self.dim)).collect()
    }

    /// Bytes of the keys and values.
    pub fn bytes(&self) -> usize {
        self.keys.bytes() + self.values.bytes()
    }

    /// Writes the keys and values of consecutive tokens, the first at position `row`.
    pub fn store(&mut self, cpu: Cpu, pool: &Pool, row: usize, keys: &[f32], values: &[f32]) {
        let (heads, dim, rows) = (self.heads, self.dim, self.rows);
        let n = keys.len() / (heads * dim);
        assert!(keys.len() == n * heads * dim && values.len() == keys.len());
        assert!(if self.wraps { n <= rows } else { row + n <= rows });
        let (to_keys, to_values) = (self.keys.parts(), self.values.parts());
        let head = |head: usize| {
            let mut half = vec![0u16; dim];
            for i in 0..n {
                let from = (i * heads + head) * dim;
                let (key, value) = (&keys[from..from + dim], &values[from..from + dim]);
                let row = (row + i) % rows;
                let at = (head * rows + row) * dim;
                if let DataParts::F16(k) = &to_keys {
                    to_f16(cpu, key, &mut half);
                    let (block, lane) = (row / BLOCK, row % BLOCK);
                    // SAFETY: a head is one task, and its blocks belong to no other head.
                    let block = unsafe { k.slice((head * rows + block * BLOCK) * dim, BLOCK * dim) };
                    for (to, h) in block[lane..].iter_mut().step_by(BLOCK).zip(&half) {
                        *to = *h;
                    }
                }
                // SAFETY: as above.
                let write = |to: &Parts<u8>, x| quantize(cpu, ActFmt::Q8_0, x, unsafe { to.slice(q8_bytes(at), q8_bytes(dim)) });
                if let DataParts::Q8_0(k) = &to_keys {
                    write(k, key);
                }
                match &to_values {
                    // SAFETY: as above.
                    DataParts::F16(v) => to_f16(cpu, value, unsafe { v.slice(at, dim) }),
                    DataParts::Q8_0(v) => write(v, value),
                }
            }
        };
        // Handing out the work takes longer than writing a few rows.
        if n < 8 {
            (0..heads).for_each(head);
        } else {
            pool.run(heads, head);
        }
    }

    /// The keys of a block of rows, for each dimension the 64 rows side by side.
    fn read_keys(&self, cpu: Cpu, head: usize, block: usize, out: &mut [f32]) {
        let at = (head * self.rows + self.place(block)) * self.dim;
        if let Data::F16(_) = self.keys {
            return self.keys.read(cpu, at, out);
        }
        let mut rows = vec![0f32; out.len()];
        self.keys.read(cpu, at, &mut rows);
        for (r, row) in rows.chunks_exact(self.dim).enumerate() {
            for (to, v) in out[r..].iter_mut().step_by(BLOCK).zip(row) {
                *to = *v;
            }
        }
    }
}

/// Some blocks of rows of a cache.
pub struct Rows {
    blocks: Range<usize>,
    keys: Data,
    values: Data,
}

/// How a layer attends.
pub struct Attention<'a> {
    pub cache: &'a Cache,
    /// Query heads, a multiple of the cached heads.
    pub heads: usize,
    /// Factor on the scores.
    pub scale: f32,
    /// Bends scores towards plus and minus this value. 0 turns it off.
    pub softcap: f32,
    /// How many tokens a token sees, itself included.
    pub window: usize,
    /// A score per head that takes part in the softmax without a value.
    pub sinks: Option<&'a [f32]>,
    /// Whether a token, counted from the first query, sees a cached row of its window. Without this it sees them all.
    pub sees: Option<Sees<'a>>,
}

type Sees<'a> = &'a (dyn Fn(usize, usize) -> bool + Sync);

/// Cached rows per block. A block of keys and one of values fit the first-level cache for the usual head sizes.
pub const BLOCK: usize = 64;
/// Queries answered together at most.
const QUERIES: usize = 32;
/// Rows that are summed on their own before they join the sums of the rows ahead of them.
const CHUNK: usize = 8 * BLOCK;
/// Rows in this many chunks are summed by chunk. Fewer would give too few and uneven tasks.
const SPLIT: usize = 4;

fn by_chunk(rows: &Range<usize>) -> bool {
    !rows.is_empty() && rows.end.div_ceil(CHUNK) - rows.start / CHUNK >= SPLIT
}

/// The first place from `from` on where `rows` rows of their own can lie so that they give the same bits as rows from 0 on.
pub fn place(from: usize, rows: usize) -> usize {
    let late = CHUNK - BLOCK;
    from.next_multiple_of(if by_chunk(&(late..late + rows)) { CHUNK } else { BLOCK })
}

/// One head of one token: its query, the cached rows it sees, and its sums so far.
struct Query<'a> {
    q: &'a [f32],
    /// Counted from the first query.
    token: usize,
    from: usize,
    to: usize,
    /// The largest score so far. `sum` and `out` are relative to its exponential.
    top: f32,
    sum: f32,
    out: &'a mut [f32],
}

impl Attention<'_> {
    /// Answers the queries of consecutive tokens, the first at row `row`. The cache already holds
    /// their keys. `q` and `out` have `heads` parts per token.
    pub fn run(&self, cpu: Cpu, pool: &Pool, q: &[f32], row: usize, out: &mut [f32]) {
        let rows = |token: usize| (row + token + 1).saturating_sub(self.window)..row + token + 1;
        self.run_over(cpu, pool, q, rows, out);
    }

    /// Like `run`, but `rows` says which cached rows each token sees, counted from the first query, and `window` is not used.
    /// Rows that start where `place` says give the same bits wherever they lie in the cache.
    pub fn run_over(&self, cpu: Cpu, pool: &Pool, q: &[f32], rows: impl Fn(usize) -> Range<usize> + Sync, out: &mut [f32]) {
        let (heads, dim, cached) = (self.heads, self.cache.dim, self.cache.heads);
        let n = q.len() / (heads * dim);
        assert!(q.len() == n * heads * dim && out.len() == q.len() && heads % cached == 0);
        let there = |r: Range<usize>| if self.cache.wraps { r.len() <= self.cache.rows } else { r.end <= self.cache.rows };
        assert!((0..n).all(|token| there(rows(token))));
        // Queries `head * per_head ..` read cached head `head`.
        let group = heads / cached;
        let per_head = n * group;
        let out = Parts::new(out);
        // Query `h` of token `token`, adding into `out`. Its sink takes part from the start.
        let query = |token: usize, h: usize, out| {
            let Range { start: from, end: to } = rows(token);
            let sink = self.sinks.map(|s| s[h]);
            let at = (token * heads + h) * dim;
            let top = sink.unwrap_or(f32::NEG_INFINITY);
            let sum = if sink.is_some() { 1.0 } else { 0.0 };
            Query { q: &q[at..at + dim], token, from, to, top, sum, out }
        };
        // One token has only a few queries for each cached head, which leaves threads idle and has
        // each of them read the same rows. With many rows, a thread takes a chunk of them instead.
        let seen = rows(0);
        if n == 1 && by_chunk(&seen) && pool.threads() > 1 {
            let chunks = seen.start / CHUNK..seen.end.div_ceil(CHUNK);
            let count = chunks.len();
            let mut sums = vec![0f32; cached * count * group * dim];
            let mut tops = vec![(0f32, 0f32); cached * count * group];
            let (to_sums, to_tops) = (Parts::new(&mut sums), Parts::new(&mut tops));
            pool.run(cached * count, |i| {
                let (head, part) = (i / count, i % count);
                // SAFETY: the sums and tops of a chunk of a head are in one task only.
                let (sums, tops) = unsafe { (to_sums.slice(i * group * dim, group * dim), to_tops.slice(i * group, group)) };
                let mut queries: Vec<Query> = sums
                    .chunks_exact_mut(dim)
                    .enumerate()
                    .map(|(j, sums)| {
                        let mut q = query(0, head * group + j, sums);
                        if part > 0 {
                            (q.top, q.sum) = (f32::NEG_INFINITY, 0.0);
                        }
                        q
                    })
                    .collect();
                let start = (chunks.start + part) * CHUNK;
                answer(cpu, cpu, self, head, start..start + CHUNK, &mut queries);
                tops.iter_mut().zip(&queries).for_each(|(to, q)| *to = (q.top, q.sum));
            });
            for h in 0..heads {
                // SAFETY: the tasks are done, and each head is taken once.
                let out = unsafe { out.slice(h * dim, dim) };
                let at = |part: usize| h / group * count * group + part * group + h % group;
                let (mut top, mut sum) = tops[at(0)];
                out.copy_from_slice(&sums[at(0) * dim..][..dim]);
                for part in 1..count {
                    let i = at(part);
                    let (next_top, next_sum) = tops[i];
                    let mut q = Query { q: &[], token: 0, from: 0, to: 0, top: next_top, sum: next_sum, out: &mut sums[i * dim..][..dim] };
                    join(cpu, top, sum, out, &mut q);
                    (top, sum) = (q.top, q.sum);
                    out.copy_from_slice(q.out);
                }
                out.iter_mut().for_each(|o| *o *= 1.0 / sum);
            }
            return;
        }
        let tile = (per_head * cached / pool.threads()).clamp(1, QUERIES.min(per_head.max(1)));
        let tiles = per_head.div_ceil(tile);
        pool.run(cached * tiles, |i| {
            let (head, first) = (i / tiles, i % tiles * tile);
            let mut queries: Vec<Query> = (first..(first + tile).min(per_head))
                .map(|j| {
                    let (token, h) = (j / group, head * group + j % group);
                    // SAFETY: each head of each token is in one task only.
                    let out = unsafe { out.slice((token * heads + h) * dim, dim) };
                    out.fill(0.0);
                    query(token, h, out)
                })
                .collect();
            let from = queries.iter().map(|q| q.from).min().unwrap_or(0);
            let to = queries.iter().map(|q| q.to).max().unwrap_or(0);
            if !queries.iter().any(|q| by_chunk(&(q.from..q.to))) {
                answer(cpu, cpu, self, head, from..to, &mut queries);
            } else {
                // The sums of the chunks before this one, for the queries that began in one of them.
                let mut before = vec![0f32; queries.len() * dim];
                let mut tops = vec![None; queries.len()];
                for chunk in from / CHUNK..to.div_ceil(CHUNK) {
                    let start = chunk * CHUNK;
                    for ((q, before), top) in queries.iter_mut().zip(before.chunks_exact_mut(dim)).zip(&mut tops) {
                        *top = (by_chunk(&(q.from..q.to)) && q.from < start && start < q.to).then_some((q.top, q.sum));
                        if top.is_some() {
                            before.copy_from_slice(q.out);
                            q.out.fill(0.0);
                            (q.top, q.sum) = (f32::NEG_INFINITY, 0.0);
                        }
                    }
                    answer(cpu, cpu, self, head, start..start + CHUNK, &mut queries);
                    for ((q, before), top) in queries.iter_mut().zip(before.chunks_exact(dim)).zip(&tops) {
                        if let Some((top, sum)) = *top {
                            join(cpu, top, sum, before, q);
                        }
                    }
                }
            }
            for q in queries {
                let s = 1.0 / q.sum;
                q.out.iter_mut().for_each(|o| *o *= s);
            }
        });
    }
}

per_level! {
    fn answer = answer_body(cpu: Cpu, a: &Attention, head: usize, rows: Range<usize>, queries: &mut [Query])
}

per_level! {
    fn join = join_body(top: f32, sum: f32, out: &[f32], q: &mut Query)
}

/// Puts the sums `top`, `sum` and `out` of earlier rows in front of those of `q`.
#[inline(always)]
fn join_body<const F: bool>(top: f32, sum: f32, out: &[f32], q: &mut Query) {
    let most = if top > q.top { top } else { q.top };
    // Both sums are relative to the exponential of their own largest score.
    let [a, b] = [top, q.top].map(|t| if t == most { 1.0 } else { exp::<F>(t - most) });
    q.top = most;
    q.sum = sum * a + q.sum * b;
    q.out.iter_mut().zip(out).for_each(|(to, o)| *to = *o * a + *to * b);
}

#[inline(always)]
fn answer_body<const F: bool>(cpu: Cpu, a: &Attention, head: usize, rows: Range<usize>, queries: &mut [Query]) {
    let dim = a.cache.dim;
    let from = queries.iter().map(|q| q.from).min().unwrap_or(0).max(rows.start);
    let to = queries.iter().map(|q| q.to).max().unwrap_or(0).min(rows.end);
    let mut both = vec![0f32; 2 * BLOCK * dim];
    let (keys, values) = both.split_at_mut(BLOCK * dim);
    for block in from / BLOCK..to.div_ceil(BLOCK) {
        let start = block * BLOCK;
        a.cache.read_keys(cpu, head, block, keys);
        a.cache.values.read(cpu, (head * a.cache.rows + a.cache.place(block)) * dim, values);
        for q in queries.iter_mut() {
            // The rows of the block that this query sees.
            let (from, to) = (q.from.max(start), q.to.min(start + BLOCK));
            if from >= to {
                continue;
            }
            let seen = from - start..to - start;
            let mut hidden = [false; BLOCK];
            if let Some(sees) = a.sees {
                seen.clone().for_each(|r| hidden[r] = !sees(q.token, start + r));
                if hidden[seen.clone()].iter().all(|h| *h) {
                    continue;
                }
            }
            let mut scores = [0f32; BLOCK];
            add_rows(cpu, &mut scores, keys, q.q);
            for s in &mut scores {
                *s *= a.scale;
            }
            if a.softcap > 0.0 {
                for s in &mut scores {
                    *s = a.softcap * (*s / a.softcap).tanh();
                }
            }
            for (r, s) in scores.iter_mut().enumerate() {
                *s = if seen.contains(&r) && !hidden[r] { *s } else { f32::NEG_INFINITY };
            }
            let top = largest(&scores);
            if top > q.top {
                let shrink = exp::<F>(q.top - top);
                q.sum *= shrink;
                q.out.iter_mut().for_each(|o| *o *= shrink);
                q.top = top;
            }
            #[cfg(target_arch = "x86_64")]
            if cpu.level() != Level::Plain {
                // SAFETY: every level above plain has AVX2 and FMA.
                unsafe { super::math::exp_sub_avx2(&mut scores, q.top) };
            } else {
                for s in &mut scores {
                    *s = exp::<F>(*s - q.top);
                }
            }
            #[cfg(target_arch = "aarch64")]
            // SAFETY: AArch64 baseline guarantees NEON.
            unsafe {
                super::math::exp_sub_neon(&mut scores, q.top)
            };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            for s in &mut scores {
                *s = exp::<F>(*s - q.top);
            }
            q.sum += total(&scores);
            add_rows(cpu, q.out, &values[seen.start * dim..seen.end * dim], &scores[seen]);
        }
    }
}

/// The largest score. Those that are not numbers don't count.
#[inline(always)]
fn largest(v: &[f32; BLOCK]) -> f32 {
    let mut most = [f32::NEG_INFINITY; 16];
    for v in v.as_chunks::<16>().0 {
        for i in 0..16 {
            most[i] = if v[i] > most[i] { v[i] } else { most[i] };
        }
    }
    most.iter().fold(f32::NEG_INFINITY, |a, b| if *b > a { *b } else { a })
}

#[inline(always)]
fn total(v: &[f32; BLOCK]) -> f32 {
    let mut sums = [0f32; 16];
    for v in v.as_chunks::<16>().0 {
        for i in 0..16 {
            sums[i] += v[i];
        }
    }
    sums.iter().sum()
}

/// Adds each row of `rows` times its weight to `out`.
#[inline(always)]
fn add_rows(cpu: Cpu, out: &mut [f32], rows: &[f32], weights: &[f32]) {
    let width = out.len();
    assert_eq!(rows.len(), width * weights.len());
    match cpu.level() {
        // SAFETY: `cpu` proves the instructions, and the lengths are checked above.
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 => unsafe { x86::add_rows_avx512(out.as_mut_ptr(), rows.as_ptr(), width, weights.as_ptr(), weights.len()) },
        // SAFETY: as above.
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 | Level::AvxVnni => unsafe {
            x86::add_rows_avx2(out.as_mut_ptr(), rows.as_ptr(), width, weights.as_ptr(), weights.len())
        },
        _ => {
            const F: bool = cfg!(target_arch = "aarch64");
            let mut at = 0;
            for out in out.chunks_exact_mut(64) {
                add_columns::<F, 64>(out, &rows[at..], width, weights);
                at += 64;
            }
            for out in out[at..].chunks_exact_mut(1) {
                add_columns::<F, 1>(out, &rows[at..], width, weights);
                at += 1;
            }
        }
    }
}

/// `add_rows` for `N` neighbouring columns. The compiler makes the fastest code for 64.
#[inline(always)]
fn add_columns<const F: bool, const N: usize>(out: &mut [f32], rows: &[f32], width: usize, weights: &[f32]) {
    let mut sums = [0f32; N];
    sums.copy_from_slice(out);
    for (row, w) in rows.chunks(width).zip(weights) {
        let row: &[f32; N] = row.first_chunk().expect("a row has these columns");
        for i in 0..N {
            sums[i] = fma::<F>(row[i], *w, sums[i]);
        }
    }
    out.copy_from_slice(&sums);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, mut seed: u32, size: f32) -> Vec<f32> {
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as f32 / 65536.0 - 0.5
        };
        (0..n).map(|_| next() * size).collect()
    }

    struct Case {
        kind: KvType,
        heads: usize,
        cached: usize,
        dim: usize,
        window: usize,
        softcap: f32,
        sinks: bool,
        /// Whether each token sees only some rows.
        hides: bool,
    }

    /// Attention as the formula has it, over the rows the cache gives back.
    fn plain(c: &Case, a: &Attention, q: &[f32], row: usize) -> Vec<f32> {
        let cpu = Cpu::all()[0];
        let group = c.heads / c.cached;
        let mut out = vec![0f32; q.len()];
        for (i, (q, out)) in q.chunks(c.dim).zip(out.chunks_mut(c.dim)).enumerate() {
            let (to, h) = (row + i / c.heads + 1, i % c.heads);
            let read = |d: &Data, r: usize| {
                let mut v = vec![0f32; c.dim];
                d.read(cpu, (h / group * a.cache.rows + r) * c.dim, &mut v);
                v
            };
            let key = |r: usize| -> Vec<f32> {
                let mut v = vec![0f32; BLOCK * c.dim];
                a.cache.read_keys(cpu, h / group, r / BLOCK, &mut v);
                v.into_iter().skip(r % BLOCK).step_by(BLOCK).collect()
            };
            let seen = |r: &usize| a.sees.is_none_or(|sees| sees(i / c.heads, *r));
            let rows: Vec<usize> = (to.saturating_sub(c.window)..to).filter(seen).collect();
            let score = |r: &usize| {
                let s: f64 = key(*r).iter().zip(q).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * a.scale as f64;
                let cap = c.softcap as f64;
                (if cap > 0.0 { cap * (s / cap).tanh() } else { s }).exp()
            };
            let weights: Vec<f64> = rows.iter().map(score).collect();
            let sum = weights.iter().sum::<f64>() + a.sinks.map_or(0.0, |s| (s[h] as f64).exp());
            for (r, w) in rows.iter().zip(&weights) {
                out.iter_mut().zip(read(&a.cache.values, *r)).for_each(|(o, v)| *o += (w / sum) as f32 * v);
            }
        }
        out
    }

    #[test]
    fn every_level_agrees_with_the_formula() {
        let all = usize::MAX;
        let cases = [
            Case { kind: KvType::F16, heads: 8, cached: 2, dim: 64, window: all, softcap: 0.0, sinks: false, hides: false },
            Case { kind: KvType::F16, heads: 3, cached: 3, dim: 40, window: 70, softcap: 0.0, sinks: true, hides: false },
            Case { kind: KvType::F16, heads: 4, cached: 1, dim: 7, window: 3, softcap: 5.0, sinks: false, hides: false },
            Case { kind: KvType::F16, heads: 8, cached: 2, dim: 64, window: all, softcap: 0.0, sinks: false, hides: true },
            Case { kind: KvType::Q8_0, heads: 4, cached: 2, dim: 32, window: all, softcap: 0.0, sinks: true, hides: false },
        ];
        let pool = Pool::new(3);
        for (i, c) in cases.iter().enumerate() {
            let sinks = noise(c.heads, 5, 6.0);
            for cpu in Cpu::all() {
                let mut cache = Cache::new(c.kind, 300, c.cached, c.dim);
                let mut row = 0;
                for n in [1, 2, 150, 1, 77] {
                    let size = n * c.cached * c.dim;
                    cache.store(cpu, &pool, row, &noise(size, row as u32 + 1, 4.0), &noise(size, row as u32 + 2, 2.0));
                    let sinks = c.sinks.then_some(&sinks[..]);
                    let sees = |t: usize, r: usize| (t * 7 + r / 5) % 3 == 0 || t + row == r;
                    let sees = c.hides.then_some(&sees as Sees);
                    let a = Attention { cache: &cache, heads: c.heads, scale: 0.7, softcap: c.softcap, window: c.window, sinks, sees };
                    let q = noise(n * c.heads * c.dim, row as u32 + 3, 4.0);
                    let mut out = vec![f32::NAN; q.len()];
                    a.run(cpu, &pool, &q, row, &mut out);
                    for (j, (got, want)) in out.iter().zip(plain(c, &a, &q, row)).enumerate() {
                        assert!((got - want).abs() < 2e-5, "case {i} {} row {row} value {j}: {got} {want}", cpu.name());
                    }
                    row += n;
                }
            }
        }
    }

    #[test]
    fn the_cache_holds_the_rows_that_were_stored() {
        const DIM: usize = 32;
        const HEADS: usize = 2;
        // Both types hold these numbers exactly: whole steps of 1/32 up to 127, which every block of 32 reaches.
        let exact = |n: usize, seed: u32| -> Vec<f32> {
            let steps = noise(n, seed, 254.0).into_iter().enumerate();
            steps.map(|(i, v)| if i % 32 == 0 { 127.0 / 32.0 } else { v.round() / 32.0 }).collect()
        };
        let (pool, plain) = (Pool::new(3), Cpu::all()[0]);
        for kind in [KvType::F16, KvType::Q8_0] {
            for cpu in Cpu::all() {
                let mut cache = Cache::new(kind, 200, HEADS, DIM);
                let (mut keys, mut values) = (vec![0f32; 200 * HEADS * DIM], vec![0f32; 200 * HEADS * DIM]);
                // The last two write over rows that are in use, as after a cut.
                for (row, n) in [(0, 1), (1, 2), (3, 150), (153, 1), (60, 9), (100, 1)] {
                    let (part, seed) = (row * HEADS * DIM..(row + n) * HEADS * DIM, 2 * (row + n) as u32);
                    keys[part.clone()].copy_from_slice(&exact(part.len(), seed));
                    values[part.clone()].copy_from_slice(&exact(part.len(), seed + 1));
                    cache.store(cpu, &pool, row, &keys[part.clone()], &values[part]);
                }
                for (head, row) in (0..HEADS).flat_map(|h| (0..154).map(move |r| (h, r))) {
                    let from = (row * HEADS + head) * DIM;
                    let mut block = vec![0f32; BLOCK * DIM];
                    cache.read_keys(plain, head, row / BLOCK, &mut block);
                    let key: Vec<f32> = block.into_iter().skip(row % BLOCK).step_by(BLOCK).collect();
                    assert_eq!(key, keys[from..from + DIM], "{kind:?} {} key of head {head} row {row}", cpu.name());
                    let mut value = vec![0f32; DIM];
                    cache.values.read(plain, (head * cache.rows + row) * DIM, &mut value);
                    assert_eq!(value, values[from..from + DIM], "{kind:?} {} value of head {head} row {row}", cpu.name());
                }
            }
        }
    }

    /// A cache that wraps gives the bits of one that holds the whole text, wherever the window lies in it.
    #[test]
    fn a_cache_that_wraps_changes_no_bit() {
        const DIM: usize = 64;
        const HEADS: usize = 2;
        const ROWS: usize = 256;
        let pool = Pool::new(3);
        for (kind, window) in [(KvType::F16, 70), (KvType::Q8_0, 70), (KvType::F16, 1), (KvType::F16, 129)] {
            for cpu in Cpu::all() {
                let mut whole = Cache::new(kind, 2000, HEADS, DIM);
                let mut ring = Cache::wrapping(kind, ROWS, HEADS, DIM);
                let (mut row, mut kept) = (0usize, None);
                let step = |whole: &mut Cache, ring: &mut Cache, row: usize, n: usize| {
                    let size = n * HEADS * DIM;
                    let (keys, values) = (noise(size, row as u32 + 1, 4.0), noise(size, row as u32 + 2, 2.0));
                    let q = noise(2 * size, row as u32 + 3, 4.0);
                    let [a, b] = [whole, ring].map(|cache| {
                        cache.store(cpu, &pool, row, &keys, &values);
                        let heads = 2 * HEADS;
                        let a = Attention { cache, heads, scale: 0.7, softcap: 0.0, window, sinks: None, sees: None };
                        let mut out = vec![f32::NAN; q.len()];
                        a.run(cpu, &pool, &q, row, &mut out);
                        out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    });
                    assert!(a == b, "{kind:?} {} window {window}: {n} rows from {row} on", cpu.name());
                };
                // The longest batch that fits, single tokens over a border of the cache, and all kinds between.
                let longest = ROWS + 1 - window;
                for n in [1, longest, 63, 1, 1, 1, 100, longest, 64, 1, 7, longest, 90].iter().chain(&[1; 200]) {
                    if row > 700 && kept.is_none() {
                        kept = Some((row, ring.copy((row + 1).saturating_sub(window)..row)));
                    }
                    step(&mut whole, &mut ring, row, *n);
                    row += n;
                }
                assert!(row > 3 * ROWS);
                let (row, rows) = kept.unwrap();
                ring.put_back(&rows);
                step(&mut whole, &mut ring, row, 5);
                step(&mut whole, &mut ring, row + 5, longest);
            }
        }
    }

    /// One token over many chunks, which the threads share, gives the bits of a batch, and both follow the formula.
    #[test]
    fn a_split_token_gets_the_bits_of_a_batch() {
        const N: usize = 3;
        let rows = SPLIT * CHUNK + 100;
        assert!(by_chunk(&(70..rows)) && !by_chunk(&(0..CHUNK)));
        let pool = Pool::new(3);
        for (softcap, sinks, hides) in [(0.0, false, false), (5.0, true, false), (0.0, true, true)] {
            let c = Case { kind: KvType::F16, heads: 4, cached: 2, dim: 16, window: rows - 70, softcap, sinks, hides };
            let size = rows * c.cached * c.dim;
            let sink = noise(c.heads, 5, 6.0);
            // Hides whole chunks too.
            let sees = |t: usize, r: usize| (r / CHUNK) % 3 != 1 && (t + r) % 5 != 0;
            for cpu in Cpu::all() {
                let mut cache = Cache::new(c.kind, rows, c.cached, c.dim);
                cache.store(cpu, &pool, 0, &noise(size, 1, 4.0), &noise(size, 2, 2.0));
                let sinks = c.sinks.then_some(&sink[..]);
                let sees = c.hides.then_some(&sees as Sees);
                let a = Attention { cache: &cache, heads: c.heads, scale: 0.7, softcap, window: c.window, sinks, sees };
                let q = noise(N * c.heads * c.dim, 3, 4.0);
                let mut out = vec![f32::NAN; q.len()];
                a.run(cpu, &pool, &q, rows - N, &mut out);
                for (got, want) in out.iter().zip(plain(&c, &a, &q, rows - N)) {
                    assert!((got - want).abs() < 2e-5, "{} softcap {softcap}: {got} {want}", cpu.name());
                }
                // The batch counts its tokens from the first query, and so must a token alone.
                for (t, (q, batch)) in q.chunks(c.heads * c.dim).zip(out.chunks(c.heads * c.dim)).enumerate() {
                    let alone = |_: usize, r: usize| sees.is_none_or(|sees| sees(t, r));
                    let a = Attention { sees: c.hides.then_some(&alone as Sees), ..a };
                    let mut one = vec![f32::NAN; q.len()];
                    a.run(cpu, &pool, q, rows - N + t, &mut one);
                    assert!(one.iter().zip(batch).all(|(a, b)| a.to_bits() == b.to_bits()), "{} softcap {softcap} token {t}", cpu.name());
                }
            }
        }
    }

    #[test]
    fn values_that_are_not_numbers_stay_visible() {
        let pool = Pool::new(1);
        let mut cache = Cache::new(KvType::F16, 4, 1, 32);
        cache.store(Cpu::get(), &pool, 0, &[f32::NAN; 32], &[1.0; 32]);
        let mut out = [0f32; 32];
        let a = Attention { cache: &cache, heads: 1, scale: 1.0, softcap: 0.0, window: usize::MAX, sinks: None, sees: None };
        a.run(Cpu::get(), &pool, &[1.0; 32], 0, &mut out);
        assert!(out.iter().all(|v| v.is_nan()));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_dequant_q8_0_matches_scalar() {
        // Scales: normal, zero, subnormal, +inf, NaN across 5 unaligned 34B blocks.
        let scales: [u16; 5] = [0x3800, 0x0000, 0x0001, 0x7c00, 0x7e00];
        let mut src = vec![0u8; scales.len() * 34];
        for (i, s) in scales.iter().enumerate() {
            let b = &mut src[i * 34..(i + 1) * 34];
            b[0..2].copy_from_slice(&s.to_le_bytes());
            for (j, q) in b[2..34].iter_mut().enumerate() {
                *q = ((i * 53 + j * 17) as i16 - 128) as i8 as u8;
            }
        }
        let mut got = vec![0f32; scales.len() * 32];
        let mut want = vec![0f32; scales.len() * 32];
        // SAFETY: AArch64 baseline guarantees NEON; src/got hold whole Q8_0 blocks.
        unsafe { dequant_q8_0_neon(&src, &mut got) };
        dequantize_row(GgmlType::Q8_0, &src, &mut want);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            if w.is_nan() {
                assert!(g.is_nan(), "i={i}: got {g} want NaN");
            } else {
                assert_eq!(g.to_bits(), w.to_bits(), "i={i}: got {g} want {w}");
            }
        }
    }
}
