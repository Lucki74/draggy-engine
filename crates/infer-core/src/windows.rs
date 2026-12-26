//! The caches of layers that only see the last tokens. They hold a fixed number of rows, and a new token takes the place
//! of the oldest one. A chat that is cut back further than the caches reach goes on from a copy.

use crate::cpu::attention::{Cache, Rows, BLOCK};

/// Copies kept at a time.
const COPIES: usize = 2;
/// Tokens beside the window that a cache has room for: the longest batch, and as many again that a chat can always be
/// cut back by.
const MORE: usize = 512;

pub(crate) struct Windows {
    /// How many tokens a token sees, itself included.
    window: usize,
    /// The rows of each cache.
    rows: usize,
    /// The first position whose rows nothing has taken the place of. Every place that a run may have written to counts, also
    /// if the run failed.
    from: usize,
    /// The window before some positions, in ascending order: the rows of each layer that has any.
    copies: Vec<(usize, Vec<(usize, Rows)>)>,
}

/// Rows of a cache.
fn rows(window: usize) -> usize {
    (window + MORE).next_multiple_of(BLOCK)
}

/// Whether a text of up to `n_ctx` tokens takes less room in such caches than as a whole, copies included.
pub(crate) fn wraps(window: usize, n_ctx: usize) -> bool {
    window < n_ctx && rows_in_all(window) < n_ctx
}

/// Rows of a copy. A window can begin and end inside a block.
fn copied(window: usize) -> usize {
    (window.div_ceil(BLOCK) + 1) * BLOCK
}

/// Rows that a layer needs for a text of any length, copies included.
pub(crate) fn rows_in_all(window: usize) -> usize {
    rows(window) + COPIES * copied(window)
}

impl Windows {
    /// `None` where caches for the whole text take no more room.
    pub fn new(window: usize, n_ctx: usize) -> Option<Windows> {
        wraps(window, n_ctx).then(|| Windows { window, rows: rows(window), from: 0, copies: Vec::new() })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The longest batch whose first token still finds its window once the last one is written.
    pub fn most(&self) -> usize {
        self.rows + 1 - self.window
    }

    /// Has to be called before a run that writes the rows up to `end`.
    pub fn write(&mut self, end: usize) {
        self.from = self.from.max(end.saturating_sub(self.rows));
    }

    /// The first position that the token at `n` sees.
    fn first(&self, n: usize) -> usize {
        (n + 1).saturating_sub(self.window)
    }

    /// Whether the text can go on after its first `n` tokens. This is the only place that decides it.
    fn holds(&self, n: usize) -> bool {
        self.from <= self.first(n)
    }

    /// Keeps a copy of what the token at `at` sees.
    pub fn save(&mut self, at: usize, caches: &[Cache]) {
        if at == 0 || !self.holds(at) {
            return;
        }
        debug_assert!((at.div_ceil(BLOCK) - self.first(at) / BLOCK) * BLOCK <= copied(self.window));
        self.copies.retain(|(p, _)| *p < at);
        if self.copies.len() == COPIES {
            self.copies.remove(0);
        }
        let layers = caches.iter().enumerate().filter(|(_, c)| c.wraps());
        self.copies.push((at, layers.map(|(i, c)| (i, c.copy(self.first(at)..at))).collect()));
    }

    /// Makes the caches fit for a text of `n` tokens or fewer, and returns how many.
    pub fn rewind(&mut self, n: usize, caches: &mut [Cache]) -> usize {
        self.copies.retain(|(at, _)| *at <= n);
        if self.holds(n) {
            return n;
        }
        let Some((at, layers)) = self.copies.last() else {
            self.from = 0;
            return 0;
        };
        for (i, rows) in layers {
            caches[*i].put_back(rows);
        }
        self.from = self.first(*at);
        *at
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_text_needs_no_ring() {
        assert!(Windows::new(512, 1024 + 2 * 576).is_none());
        assert_eq!(Windows::new(512, 1024 + 2 * 576 + 1).unwrap().rows(), 1024);
        assert!(Windows::new(usize::MAX, 100_000).is_none());
        assert_eq!(rows_in_all(512), 1024 + 2 * 576);
    }

    /// The highest position written so far minus the rows of the cache must not be above the cut minus the window.
    #[test]
    fn a_cut_is_possible_as_long_as_the_window_is_there() {
        for (window, len) in [(20, 3000), (512, 5000), (1, 700), (64, 641)] {
            let new = |len| {
                let mut w = Windows::new(window, 100_000).unwrap();
                w.write(len);
                w
            };
            let border = len - 1 + window - new(len).rows();
            assert_eq!(new(len).rewind(border, &mut []), border, "{window}: at the border");
            assert_eq!(new(len).rewind(border + 1, &mut []), border + 1, "{window}: after it");
            assert_eq!(new(len).rewind(border - 1, &mut []), 0, "{window}: before it");
            // What was written and dropped has taken its places all the same.
            let mut w = new(len);
            assert_eq!(w.rewind(border + 5, &mut []), border + 5);
            w.write(border + 6);
            assert_eq!(w.rewind(border - 1, &mut []), 0, "{window}: written before the cut");
            w.write(10);
            assert_eq!(w.rewind(5, &mut []), 5, "{window}: a new text");
        }
    }

    #[test]
    fn the_longest_batch_leaves_the_window_of_its_first_token() {
        let mut w = Windows::new(512, 100_000).unwrap();
        assert!(w.most() > 256);
        w.write(3000);
        w.write(3000 + w.most());
        // The batch failed, so the text still ends at 3000.
        assert!(w.holds(3000) && !w.holds(2999));
    }
}
