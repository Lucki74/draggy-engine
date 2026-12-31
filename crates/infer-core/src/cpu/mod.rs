//! The CPU backend: threads, matrix products and attention, with kernels chosen for the processor
//! the program runs on. The plain code in `quant` defines the results; kernels here only do the
//! same sums faster.
#![allow(unsafe_code)]

pub mod attention;
mod kquant;
pub mod math;
pub mod matmul;
#[cfg(target_arch = "aarch64")]
pub(crate) mod neon;
#[cfg(target_arch = "x86_64")]
mod packed32;
pub mod pool;
#[cfg(target_arch = "x86_64")]
mod x86;
#[cfg(target_arch = "x86_64")]
mod x86_ultra;

pub use pool::Pool;
use std::sync::OnceLock;

/// A set of instructions the kernels are written for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// What every processor of the build target has.
    Plain,
    /// AVX2 with FMA and F16C.
    Avx2,
    /// AVX2 and AVX-VNNI.
    AvxVnni,
    /// AVX-512 F, BW, VL and VNNI.
    Avx512,
    /// NEON on 64-bit ARM.
    Neon,
    /// NEON and SDOT.
    Dotprod,
}

/// A level this processor has. Only `Cpu::all` makes one, so a kernel that takes a `Cpu` can rely on
/// its instructions being there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cpu(Level);

impl Cpu {
    /// Every level this processor has, slowest first.
    pub fn all() -> Vec<Cpu> {
        #[allow(unused_mut)]
        let mut all = vec![Cpu(Level::Plain)];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
            all.push(Cpu(Level::Avx2));
            if is_x86_feature_detected!("avxvnni") {
                all.push(Cpu(Level::AvxVnni));
            }
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512vnni")
            {
                all.push(Cpu(Level::Avx512));
            }
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            all.push(Cpu(Level::Neon));
            if neon::has_dotprod() {
                all.push(Cpu(Level::Dotprod));
            }
        }
        all
    }

    /// The level in use: the best one, or the one `DRAGGY_CPU` names (plain, avx2, avx-vnni, avx512, neon, dotprod).
    pub fn get() -> Cpu {
        static CPU: OnceLock<Cpu> = OnceLock::new();
        *CPU.get_or_init(|| {
            let all = Cpu::all();
            let best = all[all.len() - 1];
            let Ok(name) = std::env::var("DRAGGY_CPU") else { return best };
            all.into_iter().find(|c| c.name() == name).unwrap_or_else(|| {
                log::warn!("DRAGGY_CPU={name} is not a level of this processor; using {}", best.name());
                best
            })
        })
    }

    pub fn level(self) -> Level {
        self.0
    }

    pub fn name(self) -> &'static str {
        match self.0 {
            Level::Plain => "plain",
            Level::Avx2 => "avx2",
            Level::AvxVnni => "avx-vnni",
            Level::Avx512 => "avx512",
            Level::Neon => "neon",
            Level::Dotprod => "dotprod",
        }
    }
}

static POOL: OnceLock<Pool> = OnceLock::new();

/// Sets how many threads the CPU backend uses. Only the first call counts, and only before `pool`.
pub fn set_threads(n: usize) {
    let _ = POOL.set(Pool::new(n));
}

/// The threads of the CPU backend, one per physical core unless `set_threads` chose otherwise.
pub fn pool() -> &'static Pool {
    POOL.get_or_init(|| Pool::new(crate::hardware::default_threads()))
}

/// A slice that tasks write to in parts that are not contiguous per task.
struct Parts<'a, T> {
    at: *mut T,
    len: usize,
    _slice: std::marker::PhantomData<&'a mut [T]>,
}

// SAFETY: `slice` is the only access, and its caller keeps the parts of different threads apart.
unsafe impl<T: Send> Sync for Parts<'_, T> {}

impl<'a, T> Parts<'a, T> {
    fn new(s: &'a mut [T]) -> Self {
        Parts { at: s.as_mut_ptr(), len: s.len(), _slice: std::marker::PhantomData }
    }

    /// # Safety
    /// No other live slice of these parts may overlap `at..at + len`.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice(&self, at: usize, len: usize) -> &mut [T] {
        assert!(at <= self.len && len <= self.len - at);
        std::slice::from_raw_parts_mut(self.at.add(at), len)
    }
}
