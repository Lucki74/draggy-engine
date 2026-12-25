//! The n-gram input: the rows that the CPU found in the table for each token become a part of its streams.

use super::vk::{Buffer, Input, Pipeline, Slice, Use};
use super::{Acts, Builder, Make, Mat, Out, Packer};
use infer_core::graph::DecoderNgrams;
use std::sync::Arc;

/// See `DecoderNgrams`.
pub struct Ngrams {
    pub key: Mat,
    pub value: Mat,
    norm_key: Slice,
    norm_query: Slice,
    norm_conv: Slice,
    conv: Slice,
    kernel: usize,
    apart: usize,
}

impl Ngrams {
    pub fn load<'a>(p: &mut Packer<'a>, n: &DecoderNgrams<'a>) -> Result<Ngrams, String> {
        Ok(Ngrams {
            key: p.mat(&n.key)?,
            value: p.mat(&n.value)?,
            norm_key: p.floats(n.norm_key)?,
            norm_query: p.floats(n.norm_query)?,
            norm_conv: p.floats(n.norm_conv)?,
            conv: p.floats(n.conv)?,
            kernel: n.kernel,
            apart: n.apart,
        })
    }

    /// Tokens that the convolution looks back.
    fn reach(&self) -> usize {
        (self.kernel - 1) * self.apart
    }

    /// Values that a session keeps for the tokens to come, for `wide` values per token.
    pub fn memory(&self, wide: usize) -> usize {
        self.reach() * wide
    }
}

/// Lengths in floats of what goes to the card beside the matrices.
pub fn vectors(n: &DecoderNgrams) -> [usize; 4] {
    [n.norm_key.len(), n.norm_query.len(), n.norm_conv.len(), n.conv.len()]
}

pub struct Kernels {
    gate: Arc<Pipeline>,
    add: Arc<Pipeline>,
    keep: Arc<Pipeline>,
}

impl Kernels {
    pub fn new(make: &Make) -> Result<Kernels, String> {
        Ok(Kernels {
            gate: make(spv!("ngram_gate"), 4, 2, 0, &[])?,
            add: make(spv!("ngram_add"), 5, 3, 0, &[])?,
            keep: make(spv!("delta_keep"), 3, 3, 0, &[])?,
        })
    }
}

/// Room for the steps, a row per token each.
pub struct Rooms {
    /// The rows of the table.
    pub found: Input,
    keys: Arc<Buffer>,
    values: Arc<Buffer>,
    /// The same as `keys` and the streams, normed.
    key: Arc<Buffer>,
    query: Arc<Buffer>,
    /// The part of the value that each stream takes, and the same normed for the convolution.
    gated: Arc<Buffer>,
    rows: Arc<Buffer>,
}

impl Rooms {
    pub fn new(found: Input, embd: usize, streams: usize, rows: impl Fn(usize) -> Result<Arc<Buffer>, String>) -> Result<Rooms, String> {
        let wide = || rows(streams * embd);
        Ok(Rooms { found, keys: wide()?, values: rows(embd)?, key: wide()?, query: wide()?, gated: wide()?, rows: wide()? })
    }
}

impl Builder<'_> {
    /// Adds what the rows in `r` say about `n` tokens to their streams in `x`. `past` is what the layer reads of earlier
    /// tokens and what it writes, which may be the same.
    pub fn ngrams(&mut self, g: &Ngrams, x: &Slice, r: &Rooms, [from, to]: &[Slice; 2], n: usize, acts: impl Fn(Slice, usize) -> Acts) {
        let (d, streams) = (self.net.n_embd, self.net.extras.streams);
        let (wide, t) = ((streams * d) as u32, n as u32);
        let read = |b: &Slice| (b.clone(), Use::Read);
        let write = |b: &Slice| (b.clone(), Use::Write);
        let found = acts(r.found.all().part(0, (n * d * 4) as u64), n);
        let [keys, values, key, query, gated, rows] = [&r.keys, &r.values, &r.key, &r.query, &r.gated, &r.rows].map(|b| b.all());
        self.convert(&found, &[(&g.key, n), (&g.value, n)]);
        self.mat(&g.key, &found, n, Out::Plain(&keys));
        self.mat(&g.value, &found, n, Out::Plain(&values));
        self.norm_rows((&keys, streams), &g.norm_key, &key, n);
        self.norm_rows((x, streams), &g.norm_query, &query, n);

        let k = self.net.kernels.ngrams.as_ref().expect("made for models with an n-gram table");
        let bind = vec![read(&key), read(&query), read(&values), write(&gated)];
        self.push("n-gram gate", &k.gate, bind, vec![d as u32, streams as u32], [streams as u32, t, 1]);
        self.norm_rows((&gated, streams), &g.norm_conv, &rows, n);
        let groups = [wide.div_ceil(256), t, 1];
        let bind = vec![read(from), read(&rows), read(&g.conv), read(&gated), write(x)];
        self.push("n-gram convolution", &k.add, bind, vec![g.kernel as u32, g.apart as u32, wide], groups);
        let bind = vec![read(from), read(&rows), write(to)];
        self.push("keep for the n-grams", &k.keep, bind, vec![g.reach() as u32 + 1, wide, t], [wide.div_ceil(64), 1, 1]);
    }
}
