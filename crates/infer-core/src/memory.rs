//! What the layers of a session remember of its text when that isn't a key/value cache: the linear attention and the short
//! convolutions. It has a fixed size, however long the text is, and can't be cut back to an earlier position, so a
//! session keeps copies to go back to.

use std::convert::Infallible;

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

/// Copies of a memory after some numbers of tokens, in ascending order.
pub struct Checkpoints<T>(Vec<(usize, T)>);

impl<T> Default for Checkpoints<T> {
    fn default() -> Self {
        Checkpoints(Vec::new())
    }
}

impl<T> Checkpoints<T> {
    /// Keeps the copy that `make` returns, which holds `n` tokens. `make` gets the oldest one to use again when there
    /// are enough.
    pub fn save<E>(&mut self, n: usize, make: impl FnOnce(Option<T>) -> std::result::Result<T, E>) -> std::result::Result<(), E> {
        self.0.retain(|(at, _)| *at < n);
        let old = (self.0.len() == CHECKPOINTS).then(|| self.0.remove(0).1);
        self.0.push((n, make(old)?));
        Ok(())
    }

    /// Forgets the copies with more than `n` tokens and returns the latest that is left.
    pub fn back_to(&mut self, n: usize) -> Option<&(usize, T)> {
        self.0.retain(|(at, _)| *at <= n);
        self.0.last()
    }
}

/// What all the layers of a session remember of its tokens.
pub(crate) struct Memory {
    now: Vec<State>,
    /// Written by a run, and swapped with `now` once the whole run succeeded. A run that fails or is cancelled
    /// leaves some layers ahead of others.
    next: Vec<State>,
    checkpoints: Checkpoints<Vec<State>>,
}

impl Memory {
    /// `None` when no layer keeps anything.
    pub fn new(layers: &[Sizes]) -> Option<Memory> {
        layers.iter().any(|n| n.sum() > 0).then(|| {
            let now: Vec<State> = layers.iter().copied().map(State::new).collect();
            Memory { next: now.clone(), now, checkpoints: Checkpoints::default() }
        })
    }

    /// Bytes that a session needs besides its key/value cache.
    pub fn bytes(layers: &[Sizes]) -> u64 {
        let values: usize = layers.iter().map(|n| n.sum()).sum();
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
        let Ok(()) = self.checkpoints.save(n, |_| Ok::<_, Infallible>(self.now.clone()));
    }

    /// Goes back to the latest checkpoint within the first `n` tokens, or to the start, and returns its position.
    pub fn rewind(&mut self, n: usize) -> usize {
        match self.checkpoints.back_to(n) {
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
