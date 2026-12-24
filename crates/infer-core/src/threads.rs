//! Threads for one piece of work. When the system refuses to start one, the calling thread does its part, so that costs
//! time and not the work.

use std::panic::resume_unwind;
use std::sync::{Mutex, PoisonError};
use std::thread::{Builder, ScopedJoinHandle};

/// Runs `work` on up to `n` threads at once, the calling one included, and returns what each made. `work` takes its
/// pieces from a place that all of them share, and goes on until none are left.
pub fn on_threads<R: Send>(n: usize, name: &str, work: impl Fn() -> R + Sync) -> Vec<R> {
    std::thread::scope(|s| {
        let start = |_| Builder::new().name(name.into()).spawn_scoped(s, &work).ok();
        let others: Vec<ScopedJoinHandle<R>> = (1..n).map_while(start).collect();
        let mut made = vec![work()];
        made.extend(others.into_iter().map(|t| t.join().unwrap_or_else(|e| resume_unwind(e))));
        made
    })
}

/// Runs both at the same time, `beside` on a thread of its own. Without that thread it runs after `here`.
pub fn both<A: Send, B>(name: &str, beside: impl FnOnce() -> A + Send, here: impl FnOnce() -> B) -> (A, B) {
    // A thread that does not start drops what it was given, so it only gets a way to `beside`.
    let beside = Mutex::new(Some(beside));
    let run = || {
        let f = beside.lock().unwrap_or_else(PoisonError::into_inner).take();
        f.expect("only one thread runs it")()
    };
    std::thread::scope(|s| {
        let thread = Builder::new().name(name.into()).spawn_scoped(s, run);
        let here = here();
        let beside = match thread {
            Ok(t) => t.join().unwrap_or_else(|e| resume_unwind(e)),
            Err(_) => run(),
        };
        (beside, here)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;

    /// The sum of the numbers below 1000, and how many threads worked on it.
    fn sum(n: usize) -> (usize, usize) {
        let next = AtomicUsize::new(0);
        let parts = on_threads(n, "test", || {
            let mut sum = 0;
            loop {
                match next.fetch_add(1, Ordering::Relaxed) {
                    i if i < 1000 => sum += i,
                    _ => return sum,
                }
            }
        });
        (parts.iter().sum(), parts.len())
    }

    #[test]
    fn work_runs_at_the_same_time() {
        // Neither side passes its barrier alone.
        let b = Barrier::new(4);
        assert_eq!(on_threads(4, "test", || b.wait().is_leader()).into_iter().filter(|l| *l).count(), 1);
        let b = Barrier::new(2);
        let (x, y) = both("test", || b.wait().is_leader(), || b.wait().is_leader());
        assert_ne!(x, y);
        for n in [0, 1, 4] {
            assert_eq!(sum(n), (499_500, n.max(1)));
        }
    }

    #[test]
    fn a_panic_reaches_the_caller() {
        let first = AtomicUsize::new(0);
        let one_fails = || on_threads(3, "test", || assert_ne!(first.fetch_add(1, Ordering::Relaxed), 1));
        assert!(catch_unwind(AssertUnwindSafe(one_fails)).is_err());
        assert!(catch_unwind(|| both("test", || panic!("beside"), || ())).is_err());
        assert!(catch_unwind(|| both("test", || (), || panic!("here"))).is_err());
    }

    /// Runs itself again where the system starts no thread. The limit does not hold for root.
    #[cfg(target_os = "linux")]
    #[test]
    fn without_threads_the_caller_does_the_work() {
        if std::env::var_os("DRAGGY_NO_THREADS").is_some() {
            if Builder::new().spawn(|| ()).is_ok() {
                return println!("skipped, threads still start");
            }
            assert_eq!(sum(4), (499_500, 1));
            let order = AtomicUsize::new(0);
            let turn = || order.fetch_add(1, Ordering::Relaxed);
            assert_eq!(both("test", turn, turn), (1, 0));
            return println!("no thread started");
        }
        let me = std::env::current_exe().unwrap();
        let out = std::process::Command::new("bash")
            .args(["-c", r#"ulimit -u 1 && exec "$0" --exact threads::tests::without_threads_the_caller_does_the_work --nocapture"#])
            .arg(me)
            .env("DRAGGY_NO_THREADS", "1")
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "{text}{}", String::from_utf8_lossy(&out.stderr));
        assert!(text.contains("no thread started") || text.contains("skipped, threads still start"), "{text}");
    }
}
