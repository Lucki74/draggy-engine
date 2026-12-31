//! Threads for the CPU backend. A layer needs a dozen short parallel steps, so idle threads keep
//! looking for work for a moment before they sleep, and a thread that wakes late is not waited for.

use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long an idle thread looks for work before it sleeps. Longer than the pause between tokens.
const LOOK: Duration = Duration::from_micros(200);
/// Set in `Shared::state` while threads may join the current job. Above it is the job's number,
/// below it the count of threads in the job.
const OPEN: usize = 1 << 12;

type Task<'a> = dyn Fn(usize) + Sync + 'a;

thread_local! {
    /// Whether this thread is working on a job. A job it starts meanwhile runs on this thread alone.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

struct Shared {
    state: AtomicUsize,
    job: UnsafeCell<Option<*const Task<'static>>>,
    /// Next task to hand out, and how many the job has.
    next: AtomicUsize,
    tasks: AtomicUsize,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    asleep: Mutex<usize>,
    wake: Condvar,
    quit: AtomicBool,
}

// SAFETY: `job` is written only by the thread that holds `Pool::busy`, while the state is closed and
// no thread is in the job, and read only by threads counted in the state. The task it points to is `Sync`.
unsafe impl Sync for Shared {}
// SAFETY: as above; the pointer is only followed while the job is open.
unsafe impl Send for Shared {}

impl Shared {
    fn work(&self, task: &Task) {
        let n = self.tasks.load(Ordering::Relaxed);
        let run = AssertUnwindSafe(|| loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                return;
            }
            task(i);
        });
        if let Err(p) = catch_unwind(run) {
            self.next.store(n, Ordering::Relaxed);
            self.panic.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(p);
        }
    }

    /// Joins the open job if its number is not `seen`. Returns the number of the job it did.
    fn join(&self, seen: usize) -> Option<usize> {
        let mut s = self.state.load(Ordering::Acquire);
        loop {
            if s & OPEN == 0 || s / (2 * OPEN) == seen {
                return None;
            }
            match self.state.compare_exchange_weak(s, s + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break,
                Err(now) => s = now,
            }
        }
        // SAFETY: this thread is counted in the state, so the thread that opened the job waits for it
        // before the task goes away or the pointer changes.
        let task = unsafe { &*(*self.job.get()).expect("an open job has a task") };
        self.work(task);
        self.state.fetch_sub(1, Ordering::AcqRel);
        Some(s / (2 * OPEN))
    }

    fn serve(&self) {
        INSIDE.set(true);
        let mut seen = 0;
        loop {
            let start = Instant::now();
            let mut turns = 0u32;
            loop {
                if let Some(n) = self.join(seen) {
                    seen = n;
                    break;
                }
                turns += 1;
                if turns % 64 != 0 {
                    std::hint::spin_loop();
                } else if start.elapsed() > LOOK {
                    let mut asleep = self.asleep.lock().unwrap_or_else(PoisonError::into_inner);
                    *asleep += 1;
                    while !self.quit.load(Ordering::SeqCst) && {
                        let s = self.state.load(Ordering::SeqCst);
                        s & OPEN == 0 || s / (2 * OPEN) == seen
                    } {
                        asleep = self.wake.wait(asleep).unwrap_or_else(PoisonError::into_inner);
                    }
                    *asleep -= 1;
                    break;
                }
            }
            if self.quit.load(Ordering::SeqCst) {
                return;
            }
        }
    }
}

pub struct Pool {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    /// Held during a job, so that jobs of different threads take turns.
    busy: Mutex<()>,
}

impl Pool {
    /// A pool that runs jobs on `threads` threads, the calling one included.
    pub fn new(threads: usize) -> Pool {
        #[cfg(windows)]
        power::ask_for_full_speed();
        let shared = Arc::new(Shared {
            state: AtomicUsize::new(0),
            job: UnsafeCell::new(None),
            next: AtomicUsize::new(0),
            tasks: AtomicUsize::new(0),
            panic: Mutex::new(None),
            asleep: Mutex::new(0),
            wake: Condvar::new(),
            quit: AtomicBool::new(false),
        });
        let start = |i| {
            let s = shared.clone();
            std::thread::Builder::new().name(format!("engine-{i}")).spawn(move || s.serve()).ok()
        };
        let threads = (1..threads.min(OPEN / 2)).filter_map(start).collect();
        Pool { shared, threads, busy: Mutex::new(()) }
    }

    /// Threads that work on a job, the calling one included.
    pub fn threads(&self) -> usize {
        self.threads.len() + 1
    }

    /// Calls `task` with every number below `tasks`, on all threads.
    pub fn run(&self, tasks: usize, task: impl Fn(usize) + Sync) {
        if tasks == 1 {
            return task(0);
        }
        self.run_beside(tasks, task, || ());
    }

    /// Like `run`, but the calling thread first does `here`, for example waiting for a GPU, while the
    /// other threads start on the tasks. It helps with what is left afterwards.
    pub fn run_beside<R>(&self, tasks: usize, task: impl Fn(usize) + Sync, here: impl FnOnce() -> R) -> R {
        if INSIDE.get() || self.threads.is_empty() || tasks == 0 {
            let out = here();
            (0..tasks).for_each(task);
            return out;
        }
        let turn = self.busy.lock().unwrap_or_else(PoisonError::into_inner);
        let s = &*self.shared;
        let task: &Task = &task;
        // SAFETY: only the lifetime changes. `Close` below ends every use of the pointer before this
        // function returns or unwinds, and the busy lock keeps other jobs out until then.
        let forever = unsafe { std::mem::transmute::<*const Task<'_>, *const Task<'static>>(task) };
        // SAFETY: the state is closed with no thread in it, and this thread holds the busy lock.
        unsafe { *s.job.get() = Some(forever) };
        *s.panic.lock().unwrap_or_else(PoisonError::into_inner) = None;
        s.next.store(0, Ordering::Relaxed);
        s.tasks.store(tasks, Ordering::Relaxed);
        let number = s.state.load(Ordering::Relaxed) / (2 * OPEN) + 1;
        s.state.store(number.wrapping_mul(2 * OPEN) | OPEN, Ordering::SeqCst);
        INSIDE.set(true);
        let close = Close(s);
        if *s.asleep.lock().unwrap_or_else(PoisonError::into_inner) > 0 {
            s.wake.notify_all();
        }
        let out = here();
        s.work(task);
        drop(close);
        if let Some(p) = s.panic.lock().unwrap_or_else(PoisonError::into_inner).take() {
            drop(turn);
            resume_unwind(p);
        }
        out
    }

    /// Calls `task` with the number and the contents of every `size` elements of `data`.
    pub fn chunks<T: Send>(&self, data: &mut [T], size: usize, task: impl Fn(usize, &mut [T]) + Sync) {
        let parts: Vec<Mutex<&mut [T]>> = data.chunks_mut(size).map(Mutex::new).collect();
        self.run(parts.len(), |i| task(i, &mut parts[i].lock().unwrap_or_else(PoisonError::into_inner)));
    }
}

/// Ends the current job: no more threads may join, and those in it are waited for.
struct Close<'a>(&'a Shared);

impl Drop for Close<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.next.store(self.0.tasks.load(Ordering::Relaxed), Ordering::Relaxed);
        }
        INSIDE.set(false);
        self.0.state.fetch_and(!OPEN, Ordering::AcqRel);
        let mut turns = 0u32;
        while self.0.state.load(Ordering::Acquire) % OPEN != 0 {
            turns += 1;
            // The thread waited for may need this core.
            if turns % 4096 == 0 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::SeqCst);
        drop(self.shared.asleep.lock());
        self.shared.wake.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Windows guesses how much speed a program needs from its window. A server has none, so its threads can end up on slow
/// cores at a low clock while nobody else needs the fast ones.
#[cfg(windows)]
mod power {
    use std::ffi::c_void;

    /// `ProcessPowerThrottling` in PROCESS_INFORMATION_CLASS.
    const POWER_THROTTLING: i32 = 4;
    const EXECUTION_SPEED: u32 = 1;

    /// PROCESS_POWER_THROTTLING_STATE.
    #[repr(C)]
    #[derive(Debug, Default, PartialEq)]
    pub struct Throttling {
        version: u32,
        /// What the program decides itself instead of Windows.
        control: u32,
        /// Which of those are slowed down.
        slowed: u32,
    }

    pub const FULL_SPEED: Throttling = Throttling { version: 1, control: EXECUTION_SPEED, slowed: 0 };

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn SetProcessInformation(process: *mut c_void, class: i32, information: *const c_void, size: u32) -> i32;
        #[cfg(test)]
        fn GetProcessInformation(process: *mut c_void, class: i32, information: *mut c_void, size: u32) -> i32;
    }

    /// Asks for the speed a program in the foreground gets. An old Windows refuses, and then all stays as it was.
    pub fn ask_for_full_speed() {
        let size = std::mem::size_of::<Throttling>() as u32;
        // SAFETY: the structure is laid out as Windows wants it and `size` is its size. The handle of the own process is
        // always valid.
        unsafe { SetProcessInformation(GetCurrentProcess(), POWER_THROTTLING, std::ptr::from_ref(&FULL_SPEED).cast(), size) };
    }

    #[cfg(test)]
    pub fn throttling() -> Throttling {
        let mut state = Throttling { version: 1, ..Throttling::default() };
        let size = std::mem::size_of::<Throttling>() as u32;
        // SAFETY: as above, and `state` may be written to.
        let done = unsafe { GetProcessInformation(GetCurrentProcess(), POWER_THROTTLING, std::ptr::from_mut(&mut state).cast(), size) };
        assert_ne!(done, 0, "{}", std::io::Error::last_os_error());
        state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(windows)]
    fn a_pool_runs_at_full_speed_without_a_window() {
        let _pool = Pool::new(1);
        assert_eq!(power::throttling(), power::FULL_SPEED);
    }

    #[test]
    fn every_task_runs_once_awake_or_asleep() {
        let pool = Pool::new(4);
        for round in 0..2000usize {
            let hits: Vec<AtomicUsize> = (0..round % 37).map(|_| AtomicUsize::new(0)).collect();
            pool.run(hits.len(), |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "round {round}");
            if round % 400 == 0 {
                std::thread::sleep(LOOK * 5);
            }
        }
    }

    #[test]
    fn other_threads_work_while_the_caller_waits() {
        let pool = Pool::new(3);
        // The threads are asleep by now, so the job has to wake them.
        std::thread::sleep(LOOK * 5);
        let left = AtomicUsize::new(20);
        let seen = pool.run_beside(
            20,
            |_| {
                left.fetch_sub(1, Ordering::SeqCst);
            },
            || {
                let start = Instant::now();
                while left.load(Ordering::SeqCst) > 0 && start.elapsed() < Duration::from_secs(20) {
                    std::thread::yield_now();
                }
                left.load(Ordering::SeqCst)
            },
        );
        assert_eq!(seen, 0);
    }

    #[test]
    fn jobs_of_several_threads_take_turns() {
        let pool = Pool::new(3);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..500 {
                        let sum = AtomicUsize::new(0);
                        pool.run(9, |i| {
                            sum.fetch_add(i, Ordering::Relaxed);
                        });
                        assert_eq!(sum.into_inner(), 36);
                    }
                });
            }
        });
    }

    #[test]
    fn a_job_inside_a_job_and_a_panic_leave_the_pool_usable() {
        let pool = Pool::new(4);
        let count = AtomicUsize::new(0);
        pool.run(8, |_| {
            pool.run(3, |_| {
                count.fetch_add(1, Ordering::Relaxed);
            })
        });
        assert_eq!(count.load(Ordering::Relaxed), 24);
        for bad in [0, 63] {
            let r = catch_unwind(AssertUnwindSafe(|| pool.run(64, |i| assert_ne!(i, bad))));
            assert!(r.is_err());
        }
        let r = catch_unwind(AssertUnwindSafe(|| pool.run_beside(64, |_| (), || panic!("here"))));
        assert!(r.is_err());
        let mut data = vec![0usize; 100];
        pool.chunks(&mut data, 7, |i, part| part.fill(i));
        assert!(data.iter().enumerate().all(|(i, v)| *v == i / 7));
    }
}
