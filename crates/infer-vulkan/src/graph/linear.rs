//! Linear attention: the matrices of a layer, its kernels, and what a session remembers of its tokens.

use super::ngrams::{self, Ngrams};
use super::vk::{Buffer, Gpu, Pipeline, Place, Slice, Use};
use super::{Acts, Builder, Make, Mat, Net, Out, Packer};
use infer_core::graph::{Checkpoints, DecoderLinear, LinearShape, Weight};
use std::sync::Arc;

/// A layer on the card.
pub struct Linear {
    /// Queries, keys and values.
    pub qkv: Mat,
    pub gate: Mat,
    pub beta: Mat,
    pub alpha: Mat,
    pub out: Mat,
    pub rest: Rest,
    /// Comes before the layer. It remembers something too, so it is here.
    pub ngrams: Option<Box<Ngrams>>,
}

/// What lies between the matrices.
pub struct Rest {
    pub shape: LinearShape,
    /// The bias of each value head, then its decay.
    pub decay: Slice,
    pub conv: Slice,
    pub norm: Slice,
    pub sigmoid_gate: bool,
}

impl Linear {
    pub fn load<'a>(p: &mut Packer<'a>, l: &DecoderLinear<'a>) -> Result<Linear, String> {
        Ok(Linear {
            qkv: p.mat(&l.qkv)?,
            gate: p.mat(&l.gate)?,
            beta: p.mat(&l.beta)?,
            alpha: p.mat(&l.alpha)?,
            out: p.mat(&l.out)?,
            rest: Rest {
                shape: l.shape,
                decay: p.floats(&[l.decay_bias, l.decay].concat())?,
                conv: p.floats(l.conv)?,
                norm: p.floats(l.norm)?,
                sigmoid_gate: l.sigmoid_gate,
            },
            ngrams: l.ngrams.as_ref().map(|n| Ngrams::load(p, n).map(Box::new)).transpose()?,
        })
    }

    pub fn mats(&self) -> Vec<&Mat> {
        let all = [&self.qkv, &self.gate, &self.beta, &self.alpha, &self.out].into_iter();
        all.chain(self.ngrams.iter().flat_map(|n| [&n.key, &n.value])).collect()
    }

    pub fn mats_mut(&mut self) -> Vec<&mut Mat> {
        let all = [&mut self.qkv, &mut self.gate, &mut self.beta, &mut self.alpha, &mut self.out].into_iter();
        all.chain(self.ngrams.iter_mut().flat_map(|n| [&mut n.key, &mut n.value])).collect()
    }
}

/// Lengths in floats of what goes to the card beside the matrices.
pub fn vectors(l: &DecoderLinear) -> Vec<usize> {
    let all = [l.decay_bias.len() + l.decay.len(), l.conv.len(), l.norm.len()].into_iter();
    all.chain(l.ngrams.iter().flat_map(|n| ngrams::vectors(n))).collect()
}

/// The matrices that go to the card.
pub fn weights<'a>(l: &DecoderLinear<'a>) -> Vec<Weight<'a>> {
    let all = [l.qkv, l.gate, l.beta, l.alpha, l.out].into_iter();
    all.chain(l.ngrams.iter().flat_map(|n| [n.key, n.value])).collect()
}

pub struct Kernels {
    conv: Arc<Pipeline>,
    keep: Arc<Pipeline>,
    net: Arc<Pipeline>,
    gate: Arc<Pipeline>,
}

impl Kernels {
    pub fn new(shape: LinearShape, subgroup: u32, make: &Make) -> Result<Kernels, String> {
        let d = shape.head_dim as u32;
        Ok(Kernels {
            conv: make(spv!("delta_conv"), 4, 4, 0, &[d])?,
            keep: make(spv!("delta_keep"), 3, 3, 0, &[])?,
            net: make(spv!("gated_delta_net"), 7, 4, subgroup, &[subgroup, d])?,
            gate: make(spv!("delta_gate"), 3, 4, 0, &[d])?,
        })
    }
}

/// Whether the kernels work for these sizes.
pub fn supports(s: LinearShape, subgroup: u32) -> bool {
    s.kernel > 1 && (32..=128).contains(&s.head_dim) && s.head_dim % subgroup as usize == 0 && s.value_heads <= 512
}

/// Room for the steps of a layer, a row per token each.
pub struct Rooms {
    /// Queries, keys and values before the convolution.
    pub mixed: Arc<Buffer>,
    pub qkv: Arc<Buffer>,
    pub alpha: Arc<Buffer>,
    pub beta: Arc<Buffer>,
    /// What the value heads read from the memory.
    pub read: Arc<Buffer>,
    pub gate: Arc<Buffer>,
}

impl Rooms {
    pub fn new(s: LinearShape, rows: impl Fn(usize) -> Result<Arc<Buffer>, String>) -> Result<Rooms, String> {
        Ok(Rooms {
            mixed: rows(s.channels())?,
            qkv: rows(s.channels())?,
            alpha: rows(s.value_heads)?,
            beta: rows(s.value_heads)?,
            read: rows(s.value_dim())?,
            gate: rows(s.value_dim())?,
        })
    }
}

/// What a layer remembers: the inputs of the convolution, and the matrices of the value heads.
#[derive(Clone)]
pub struct Past {
    pub conv: Slice,
    pub heads: Slice,
}

/// What the layers with linear attention of a session remember of its tokens.
pub struct Memory {
    gpu: Arc<Gpu>,
    /// The memory after the last successful run, and room for that of the next. A run that fails or is cancelled leaves
    /// some layers ahead of others there.
    both: [Arc<Buffer>; 2],
    /// Where the inputs of the convolution over n-grams begin, behind all layers, if there is one.
    ngrams: Option<u64>,
    /// Which of the two holds the last run.
    now: usize,
    /// How many tokens it holds.
    tokens: usize,
    /// In the computer's memory, which has more room than the card.
    checkpoints: Checkpoints<Arc<Buffer>>,
}

impl Memory {
    pub fn new(net: &Net, shape: LinearShape) -> Result<Memory, String> {
        let gpu = &net.gpu;
        let layers = || net.layers.iter().filter_map(|l| if let super::Mixer::Linear(l) = &l.mixer { Some(l) } else { None });
        let layers_end = Memory::places(gpu, shape).2 * layers().count() as u64;
        let ngrams = layers().find_map(|l| l.ngrams.as_ref()).map(|n| n.memory(net.extras.streams * net.n_embd) as u64 * 4);
        let size = layers_end + ngrams.unwrap_or(0);
        let both = [gpu.buffer(size, Place::Device)?, gpu.buffer(size, Place::Device)?];
        gpu.clear(&[&both[0]])?;
        Ok(Memory { gpu: gpu.clone(), both, ngrams: ngrams.map(|_| layers_end), now: 0, tokens: 0, checkpoints: Checkpoints::default() })
    }

    /// Bytes of the two parts of a layer, and from one layer to the next.
    fn places(gpu: &Gpu, shape: LinearShape) -> (u64, u64, u64) {
        let [conv, heads] = shape.memory().map(|n| n as u64 * 4);
        let padded = |n: u64| n.next_multiple_of(gpu.offset_align());
        (conv, heads, padded(conv) + padded(heads))
    }

    /// Which of the two memories a run at position `pos` reads. It is the last one for the first tokens after it, and
    /// the next one when they came just before.
    pub fn from(&self, pos: usize) -> usize {
        if pos == self.tokens {
            self.now
        } else {
            1 - self.now
        }
    }

    /// Which one every run writes.
    pub fn to(&self) -> usize {
        1 - self.now
    }

    /// The part of memory `which` for the `i`th layer with linear attention.
    pub fn layer(&self, which: usize, i: usize, shape: LinearShape) -> Past {
        let (conv, heads, each) = Memory::places(&self.gpu, shape);
        let at = i as u64 * each;
        Past { conv: self.both[which].at(at, conv), heads: self.both[which].at(at + each - heads, heads) }
    }

    /// The part of memory `which` for the n-grams.
    pub fn ngrams(&self, which: usize) -> Slice {
        let (all, at) = (&self.both[which], self.ngrams.expect("made for models with an n-gram table"));
        all.at(at, all.size - at)
    }

    pub fn commit(&mut self, n: usize) {
        self.now = 1 - self.now;
        self.tokens = n;
    }

    pub fn save(&mut self) -> Result<(), String> {
        let (gpu, now) = (&self.gpu, &self.both[self.now]);
        self.checkpoints.save(self.tokens, |old| {
            let copy = old.map_or_else(|| gpu.buffer(now.size, Place::Host), Ok)?;
            gpu.copy(now, &copy)?;
            Ok(copy)
        })
    }

    pub fn rewind(&mut self, n: usize) -> Result<usize, String> {
        let now = &self.both[self.now];
        self.tokens = match self.checkpoints.back_to(n) {
            Some((at, copy)) => {
                self.gpu.copy(copy, now)?;
                *at
            }
            None => {
                self.gpu.clear(&[now])?;
                0
            }
        };
        Ok(self.tokens)
    }
}

impl Builder<'_> {
    /// Linear attention over the normalized activations `x`. The last `m` rows go to `out`, with `residual` added.
    /// `past` is what the layer reads and what it writes, which may be the same. `acts` makes room for the gated values.
    #[allow(clippy::too_many_arguments)]
    pub fn linear(&mut self, l: &Linear, x: &Acts, r: &Rooms, past: &[Past; 2], m: usize, acts: impl Fn(Slice, usize) -> Acts, out: Out) {
        let n = x.n;
        self.convert(x, &[(&l.qkv, n), (&l.gate, m), (&l.beta, n), (&l.alpha, n)]);
        self.all_rows(&l.qkv, x, &r.mixed.all());
        self.mat(&l.gate, x, m, Out::Plain(&r.gate.all()));
        self.all_rows(&l.beta, x, &r.beta.all());
        self.all_rows(&l.alpha, x, &r.alpha.all());
        self.delta_net(&l.rest, r, past, n, m);
        let gated = acts(r.gate.all(), m);
        self.convert(&gated, &[(&l.out, m)]);
        self.mat(&l.out, &gated, m, out);
    }

    fn all_rows(&mut self, w: &Mat, x: &Acts, to: &Slice) {
        self.mat(w, x, x.n, Out::Plain(to));
    }

    /// What lies between the matrices: from `mixed`, `alpha`, `beta` and `gate` to the gated values in `gate`.
    pub fn delta_net(&mut self, l: &Rest, r: &Rooms, [from, to]: &[Past; 2], n: usize, m: usize) {
        let (s, k) = (l.shape, self.net.kernels.linear.as_ref().expect("made for models with linear attention"));
        let (d, t, heads, key_heads) = (s.head_dim as u32, n as u32, s.value_heads as u32, s.key_heads as u32);
        let (kernel, channels, qk) = (s.kernel as u32, s.channels() as u32, 2 * s.key_dim() as u32);
        let eps = self.net.eps.to_bits();
        let read = |b: &Slice| (b.clone(), Use::Read);
        let write = |b: &Slice| (b.clone(), Use::Write);
        let (mixed, qkv, seen, gate) = (r.mixed.all(), r.qkv.all(), r.read.all(), r.gate.all());

        let bind = vec![read(&from.conv), read(&mixed), read(&l.conv), write(&qkv)];
        self.push("convolution", &k.conv, bind, vec![kernel, channels, qk, eps], [channels / d, t, 1]);
        let bind = vec![read(&from.conv), read(&mixed), write(&to.conv)];
        self.push("keep for the convolution", &k.keep, bind, vec![kernel, channels, t], [channels.div_ceil(64), 1, 1]);
        let scale = 1.0 / (d as f32).sqrt();
        let bind = [&qkv, &r.alpha.all(), &r.beta.all(), &l.decay, &from.heads].map(read).into_iter();
        let bind = bind.chain([write(&to.heads), write(&seen)]).collect();
        self.push("linear attention", &k.net, bind, vec![heads, key_heads, t, scale.to_bits()], [heads, d, 1]);
        // For each token, a value of the memory fades, is read twice and is written once.
        self.steps.last_mut().expect("just pushed").work = 4 * n as u64 * s.memory()[1] as u64;
        let bind = vec![read(&seen), read(&l.norm), write(&gate)];
        let push = vec![heads, (n - m) as u32, eps, l.sigmoid_gate as u32];
        self.push("gate", &k.gate, bind, push, [heads, m as u32, 1]);
    }
}
