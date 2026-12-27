//! Bounds the connections that are not served: their request has not arrived yet, or it was refused.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// When it is full, whoever has been there longest makes room for a new one. So silent connections keep nobody out.
pub struct Lobby {
    places: usize,
    guests: Mutex<VecDeque<Arc<AtomicBool>>>,
}

/// A place in the lobby, given back when it is dropped.
pub struct Guest<'a> {
    lobby: &'a Lobby,
    has_to_leave: Arc<AtomicBool>,
}

impl Lobby {
    pub fn new(places: usize) -> Lobby {
        Lobby { places, guests: Mutex::default() }
    }

    fn guests(&self) -> MutexGuard<'_, VecDeque<Arc<AtomicBool>>> {
        self.guests.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn enter(&self) -> Guest<'_> {
        let mut guests = self.guests();
        if guests.len() >= self.places {
            guests.pop_front().into_iter().for_each(|oldest| oldest.store(true, Ordering::Relaxed));
        }
        let has_to_leave = Arc::new(AtomicBool::new(false));
        guests.push_back(has_to_leave.clone());
        Guest { lobby: self, has_to_leave }
    }
}

impl Guest<'_> {
    pub fn may_stay(&self) -> bool {
        !self.has_to_leave.load(Ordering::Relaxed)
    }
}

impl Drop for Guest<'_> {
    fn drop(&mut self) {
        self.lobby.guests().retain(|g| !Arc::ptr_eq(g, &self.has_to_leave));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_oldest_makes_room() {
        let lobby = Lobby::new(2);
        let (a, b) = (lobby.enter(), lobby.enter());
        assert!(a.may_stay() && b.may_stay());
        let c = lobby.enter();
        assert!(!a.may_stay() && b.may_stay() && c.may_stay());
        drop((a, b));
        let d = lobby.enter();
        assert!(c.may_stay() && d.may_stay());
    }
}
