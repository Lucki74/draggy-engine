//! Hyper-connections: a token's vector runs through the layers in several streams. A block reads a mix of them and adds
//! its output to each with another weight.

use super::vk::{Buffer, Pipeline, Slice, Use};
use super::{spread, Acts, Builder, Make, Mat, Out, Packer};
use infer_core::graph::{DecoderEntry, DecoderHyper, Weight};
use std::sync::Arc;

/// How a block reads the text and adds to it.
pub enum Entry {
    /// Scales of a norm. The output is added to the text.
    Norm(Slice),
    Hyper(Hyper),
}

/// See `DecoderHyper`.
pub struct Hyper {
    norm: Slice,
    down: Mat,
    up: Mat,
    inject: Option<Mat>,
}

impl Entry {
    pub fn load<'a>(p: &mut Packer<'a>, e: &DecoderEntry<'a>) -> Result<Entry, String> {
        Ok(match e {
            DecoderEntry::Norm(scales) => Entry::Norm(p.floats(scales)?),
            DecoderEntry::Hyper(h) => Entry::Hyper(Hyper {
                norm: p.floats(h.norm)?,
                down: p.mat(&h.down)?,
                up: p.mat(&h.up)?,
                inject: h.inject.as_ref().map(|w| p.mat(w)).transpose()?,
            }),
        })
    }

    pub fn mats(&self) -> impl Iterator<Item = &Mat> {
        let hyper = if let Entry::Hyper(h) = self { Some(h) } else { None };
        hyper.into_iter().flat_map(|h| [&h.down, &h.up].into_iter().chain(&h.inject))
    }

    pub fn mats_mut(&mut self) -> impl Iterator<Item = &mut Mat> {
        let hyper = if let Entry::Hyper(h) = self { Some(h) } else { None };
        hyper.into_iter().flat_map(|h| [&mut h.down, &mut h.up].into_iter().chain(&mut h.inject))
    }
}

/// The matrices that go to the card.
pub fn weights<'a>(e: &DecoderEntry<'a>) -> Vec<Weight<'a>> {
    match e {
        DecoderEntry::Norm(_) => Vec::new(),
        DecoderEntry::Hyper(DecoderHyper { down, up, inject, .. }) => [*down, *up].into_iter().chain(*inject).collect(),
    }
}

pub struct Kernels {
    repeat: Arc<Pipeline>,
    low: Arc<Pipeline>,
    mix: Arc<Pipeline>,
    share: Arc<Pipeline>,
}

impl Kernels {
    pub fn new(streams: usize, make: &Make) -> Result<Kernels, String> {
        let c = [streams as u32];
        Ok(Kernels {
            repeat: make(spv!("hyper_repeat"), 2, 2, 0, &c)?,
            low: make(spv!("hyper_low"), 1, 2, 0, &c)?,
            mix: make(spv!("hyper_mix"), 3, 2, 0, &c)?,
            share: make(spv!("hyper_share"), 4, 2, 0, &c)?,
        })
    }
}

/// Room for the steps, a row per token each.
pub struct Rooms {
    /// The normed streams, and a gate for each of their values.
    normed: Arc<Buffer>,
    gates: Arc<Buffer>,
    /// What the gates are computed from.
    low: Arc<Buffer>,
    /// How much of the block's output each stream gets.
    weights: Arc<Buffer>,
    /// The output of the block.
    pub block: Arc<Buffer>,
}

impl Rooms {
    /// `rank` is the largest of all hyper-connections.
    pub fn new(embd: usize, streams: usize, rank: usize, rows: impl Fn(usize) -> Result<Arc<Buffer>, String>) -> Result<Rooms, String> {
        Ok(Rooms {
            normed: rows(streams * embd)?,
            gates: rows(streams * embd)?,
            low: rows(rank)?,
            weights: rows(streams)?,
            block: rows(embd)?,
        })
    }
}

/// The largest number of values that gates are computed from.
pub fn rank<'a>(entries: impl Iterator<Item = &'a Entry>) -> usize {
    entries.filter_map(|e| if let Entry::Hyper(h) = e { Some(h.down.rows) } else { None }).max().unwrap_or(0)
}

impl Builder<'_> {
    /// Makes `n` tokens with one vector each into tokens with that vector in every stream.
    pub fn repeat(&mut self, x: &Slice, out: &Slice, n: usize) {
        let bind = vec![(x.clone(), Use::Read), (out.clone(), Use::Write)];
        self.hyper_step("streams", |k| &k.repeat, bind, n * self.net.extras.streams * self.net.n_embd);
    }

    /// Writes what a block gets of the `n` tokens in `x` to `out`. `leave` then adds the output for the last `m` of them.
    pub fn enter(
        &mut self,
        e: &Entry,
        x: &Slice,
        out: &Slice,
        (n, m): (usize, usize),
        rooms: Option<&Rooms>,
        acts: impl Fn(Slice, usize) -> Acts,
    ) {
        let h = match e {
            Entry::Norm(scales) => return self.norm(x, scales, out, n),
            Entry::Hyper(h) => h,
        };
        let r = rooms.expect("made for models with hyper-connections");
        let (low, gates) = (r.low.all(), r.gates.all());
        self.norm_rows((x, self.net.extras.streams), &h.norm, &r.normed.all(), n);
        let normed = acts(r.normed.all(), n);
        let inject = h.inject.as_ref().map(|w| (w, m));
        self.convert(&normed, &[(&h.down, n)].into_iter().chain(inject).collect::<Vec<_>>());
        self.mat(&h.down, &normed, n, Out::Plain(&low));
        if let Some(w) = &h.inject {
            self.mat(w, &normed, m, Out::Plain(&r.weights.all()));
        }
        self.hyper_step("low", |k| &k.low, vec![(low.clone(), Use::Write)], n * h.down.rows);
        let low = acts(low, n);
        self.convert(&low, &[(&h.up, n)]);
        self.mat(&h.up, &low, n, Out::Plain(&gates));
        let bind = vec![(normed.f, Use::Read), (gates, Use::Read), (out.clone(), Use::Write)];
        self.hyper_step("mix", |k| &k.mix, bind, n * self.net.n_embd);
    }

    /// Adds the output of a block for `m` tokens to each of their streams in `x`, and writes them to `to`.
    pub fn share(&mut self, x: &Slice, block: &Slice, rooms: Option<&Rooms>, to: &Slice, m: usize) {
        let r = rooms.expect("made for models with hyper-connections");
        let bind = vec![(x.clone(), Use::Read), (block.clone(), Use::Read), (r.weights.all(), Use::Read), (to.clone(), Use::Write)];
        self.hyper_step("share", |k| &k.share, bind, m * self.net.extras.streams * self.net.n_embd);
    }

    fn hyper_step(&mut self, what: &str, pipe: impl Fn(&Kernels) -> &Arc<Pipeline>, bind: Vec<(Slice, Use)>, count: usize) {
        let k = self.net.kernels.hyper.as_ref().expect("made for models with hyper-connections");
        let push = vec![count as u32, self.net.n_embd as u32];
        self.push(format!("hyper-connection, {what}"), pipe(k), bind, push, spread(count.div_ceil(256)));
    }
}
