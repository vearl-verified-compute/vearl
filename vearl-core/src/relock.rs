//! Locks that survive a panic of another thread (audit S6).
//!
//! `Mutex::lock().unwrap()` panics when the mutex is poisoned, that is when a thread panicked while holding it. In the node, one panic in a
//! connection thread (a malformed message, a bug in one handler) then made every later `lock().unwrap()` of every other thread panic too, and the
//! whole node went down from one bad peer. `relock` takes the lock anyway: the data was last written by a critical section that was cut short, which for
//! the node's state (the chain is validated block by block, the mempool and the peer table are rebuilt as they go) is far better than a dead node.
use std::sync::{Mutex, MutexGuard, PoisonError};

pub trait Relock<T> {
    fn relock(&self) -> MutexGuard<'_, T>;
}

impl<T> Relock<T> for Mutex<T> {
    fn relock(&self) -> MutexGuard<'_, T> {
        self.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
