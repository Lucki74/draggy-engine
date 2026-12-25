//! Bounds the memory of requests that are read at the same time.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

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

    /// Waits until `bytes` are free, but no longer than `most`.
    pub fn take(&self, bytes: usize, most: Duration) -> Option<Taken<'_>> {
        let wait = self.freed.wait_timeout_while(self.free(), most, |free| *free < bytes);
        let (mut free, _) = wait.unwrap_or_else(PoisonError::into_inner);
        if *free < bytes {
            return None;
        }
        *free -= bytes;
        Some(Taken { room: self, bytes })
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

    #[test]
    fn what_is_taken_at_once_never_exceeds_the_room() {
        let (room, now, most) = (Room::new(10), AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for i in 0..40 {
                let (room, now, most) = (&room, &now, &most);
                s.spawn(move || {
                    let bytes = [1, 4, 10][i % 3];
                    let _taken = room.take(bytes, Duration::from_secs(60)).unwrap();
                    most.fetch_max(now.fetch_add(bytes, SeqCst) + bytes, SeqCst);
                    std::thread::sleep(Duration::from_millis(1));
                    now.fetch_sub(bytes, SeqCst);
                });
            }
        });
        assert!((4..=10).contains(&most.load(SeqCst)), "{most:?}");
        assert_eq!(*room.free(), 10);
        let all = room.take(10, Duration::ZERO);
        assert!(all.is_some() && room.take(1, Duration::from_millis(1)).is_none());
        drop(all);
        assert!(room.take(1, Duration::ZERO).is_some());
    }
}
