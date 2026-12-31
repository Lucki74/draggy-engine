//! How far the weights of the model being loaded are, for whoever waits for them. A program loads one model at a time.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

static TOTAL: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);
/// In thousandths.
static SHARE: AtomicU32 = AtomicU32::new(0);
static UNKNOWN: AtomicBool = AtomicBool::new(false);

/// Another model is about to be loaded, and nothing of it is there yet.
pub fn reset() {
    SHARE.store(0, Relaxed);
    UNKNOWN.store(false, Relaxed);
}

/// A copy of about `bytes` of weights starts.
pub fn expect(bytes: u64) {
    DONE.store(0, Relaxed);
    TOTAL.store(bytes, Relaxed);
    UNKNOWN.store(false, Relaxed);
}

/// The weights are not copied ahead of their use, so nothing says how far they are.
pub fn skip() {
    UNKNOWN.store(true, Relaxed);
}

/// The model is loaded, so all of its weights are where they belong, whatever was counted of them.
pub fn done() {
    SHARE.store(1000, Relaxed);
    UNKNOWN.store(false, Relaxed);
}

/// [`share`], or nothing when no copy counts it.
pub fn known_share() -> Option<f64> {
    (!UNKNOWN.load(Relaxed)).then(share)
}

/// `bytes` more of them are copied.
pub fn add(bytes: u64) {
    let done = DONE.fetch_add(bytes, Relaxed) + bytes;
    if let Some(share) = done.saturating_mul(1000).checked_div(TOTAL.load(Relaxed)) {
        SHARE.fetch_max(share.min(1000) as u32, Relaxed);
    }
}

/// The share that is loaded, from 0 to 1. It never goes back, also when a second device takes over from the first.
pub fn share() -> f64 {
    f64::from(SHARE.load(Relaxed)) / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_share_follows_the_bytes_and_never_goes_back() {
        add(5);
        assert_eq!(share(), 0.0, "nothing was announced");
        expect(400);
        add(100);
        assert_eq!(share(), 0.25);
        add(200);
        assert_eq!(share(), 0.75);
        expect(100);
        add(10);
        assert_eq!(share(), 0.75);
        add(1000);
        assert_eq!(share(), 1.0);
        reset();
        assert_eq!(share(), 0.0);
    }
}
