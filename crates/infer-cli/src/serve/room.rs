//! Bounds the memory of requests that are read at the same time.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// A number of bytes that all requests share.
pub struct Room {
    free: Mutex<usize>,
    freed: Condvar,
}

/// A part of the room, given back when it is dropped.
pub struct Taken<'a> {
    room: &'a Room,
    bytes: usize,
}

impl Room {
    pub fn new(bytes: usize) -> Room {
        Room { free: Mutex::new(bytes), freed: Condvar::new() }
    }

    fn free(&self) -> MutexGuard<'_, usize> {
        self.free.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits until `bytes` are free, which must not be more than there are in all.
    pub fn take(&self, bytes: usize) -> Taken<'_> {
        let mut free = self.freed.wait_while(self.free(), |free| *free < bytes).unwrap_or_else(PoisonError::into_inner);
        *free -= bytes;
        Taken { room: self, bytes }
    }
}

impl Drop for Taken<'_> {
    fn drop(&mut self) {
        *self.room.free() += self.bytes;
        self.room.freed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::time::Duration;

    #[test]
    fn what_is_taken_at_once_never_exceeds_the_room() {
        let (room, now, most) = (Room::new(10), AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for i in 0..40 {
                let (room, now, most) = (&room, &now, &most);
                s.spawn(move || {
                    let bytes = [1, 4, 10][i % 3];
                    let _taken = room.take(bytes);
                    most.fetch_max(now.fetch_add(bytes, SeqCst) + bytes, SeqCst);
                    std::thread::sleep(Duration::from_millis(1));
                    now.fetch_sub(bytes, SeqCst);
                });
            }
        });
        assert!((4..=10).contains(&most.load(SeqCst)), "{most:?}");
        assert_eq!(*room.free(), 10);
    }
}
