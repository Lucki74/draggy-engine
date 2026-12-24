//! What the layers of a session remember of its text when that isn't a key/value cache: the linear attention and the short
//! convolutions. It has a fixed size, however long the text is, and can't be cut back to an earlier position, so a
//! session keeps copies to go back to.

/// Values that one layer keeps. All are 0 for a layer that needs no such memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Sizes {
    pub conv: usize,
    pub heads: usize,
    pub ngrams: usize,
}

impl Sizes {
    fn sum(&self) -> usize {
        self.conv + self.heads + self.ngrams
    }
}

/// What one layer remembers.
#[derive(Clone)]
pub(crate) struct State {
    /// Inputs of the convolution for the last tokens that it still looks at, the oldest first.
    pub conv: Vec<f32>,
    /// A square matrix per value head of the linear attention.
    pub heads: Vec<f32>,
    pub ngrams: Vec<f32>,
}

impl State {
    fn new(n: Sizes) -> State {
        State { conv: vec![0.0; n.conv], heads: vec![0.0; n.heads], ngrams: vec![0.0; n.ngrams] }
    }

    fn clear(&mut self) {
        self.conv.fill(0.0);
        self.heads.fill(0.0);
        self.ngrams.fill(0.0);
    }
}

/// Copies of the memory that a session keeps to go back to.
const CHECKPOINTS: usize = 2;

/// What all the layers of a session remember of its tokens.
pub(crate) struct Memory {
    now: Vec<State>,
    /// Written by a run, and swapped with `now` once the whole run succeeded. A run that fails or is cancelled
    /// leaves some layers ahead of others.
    next: Vec<State>,
    /// The memory after some number of tokens, in ascending order.
    checkpoints: Vec<(usize, Vec<State>)>,
}

impl Memory {
    /// `None` when no layer keeps anything.
    pub fn new(layers: impl Iterator<Item = Sizes> + Clone) -> Option<Memory> {
        layers.clone().any(|n| n.sum() > 0).then(|| {
            let now: Vec<State> = layers.map(State::new).collect();
            Memory { next: now.clone(), now, checkpoints: Vec::new() }
        })
    }

    /// Bytes that a session needs besides its key/value cache.
    pub fn bytes(layers: impl Iterator<Item = Sizes>) -> u64 {
        let values: usize = layers.map(|n| n.sum()).sum();
        (values * size_of::<f32>() * (2 + CHECKPOINTS)) as u64
    }

    pub fn layer(&mut self, i: usize) -> (&State, &mut State) {
        (&self.now[i], &mut self.next[i])
    }

    pub fn commit(&mut self) {
        std::mem::swap(&mut self.now, &mut self.next);
    }

    /// Keeps a copy of the memory, which holds `n` tokens.
    pub fn save(&mut self, n: usize) {
        self.checkpoints.retain(|(at, _)| *at < n);
        if self.checkpoints.len() == CHECKPOINTS {
            self.checkpoints.remove(0);
        }
        self.checkpoints.push((n, self.now.clone()));
    }

    /// Goes back to the latest checkpoint within the first `n` tokens, or to the start, and returns its position.
    pub fn rewind(&mut self, n: usize) -> usize {
        self.checkpoints.retain(|(at, _)| *at <= n);
        match self.checkpoints.last() {
            Some((at, states)) => {
                self.now.clone_from(states);
                *at
            }
            None => {
                self.now.iter_mut().for_each(State::clear);
                0
            }
        }
    }
}
