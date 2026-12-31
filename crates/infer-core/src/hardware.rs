//! Hardware probe: CPU features and topology, RAM, OS. GPU probing lives in the
//! backend crates and is merged by the CLI.

use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use sysinfo::System;

#[derive(Debug, Clone, Serialize)]
pub struct HardwareInfo {
    pub os: String,
    pub arch: String,
    pub cpu_name: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub cpu_features: Vec<&'static str>,
    /// The kernels the CPU backend uses: plain, avx2, avx-vnni, avx512, neon or dotprod.
    pub cpu_kernels: &'static str,
    pub ram_total: u64,
    pub ram_available: u64,
}

pub fn cpu_features() -> Vec<&'static str> {
    let mut f = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! chk {
            ($($n:tt),*) => { $( if std::arch::is_x86_feature_detected!($n) { f.push($n); } )* };
        }
        chk!("sse4.2", "avx", "avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl", "avx512vnni", "avxvnni", "bmi2");
    }
    #[cfg(target_arch = "aarch64")]
    {
        macro_rules! chk {
            ($($n:tt),*) => { $( if std::arch::is_aarch64_feature_detected!($n) { f.push($n); } )* };
        }
        chk!("neon", "dotprod", "fp16", "i8mm", "sve", "bf16");
    }
    f
}

/// Everything about this computer. This takes about 240 ms on a Windows machine with few cores, because sysinfo starts the
/// counters for the load of the processor to learn its name. `physical_cores` and `ram_available` take 0.1 ms.
pub fn probe() -> HardwareInfo {
    let mut sys = memory();
    if let Some(sys) = &mut sys {
        sys.refresh_cpu_all();
    }
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    HardwareInfo {
        os: System::long_os_version().unwrap_or_else(|_| std::env::consts::OS.to_string()),
        arch: std::env::consts::ARCH.to_string(),
        cpu_name: sys.as_ref().and_then(|s| s.cpus().first()).map(|c| c.brand().trim().to_string()).unwrap_or_default(),
        physical_cores: physical_cores(),
        logical_cores: logical,
        cpu_features: cpu_features(),
        cpu_kernels: crate::cpu::Cpu::get().name(),
        ram_total: sys.as_ref().map_or(0, System::total_memory),
        ram_available: sys.as_ref().map_or(0, available),
    }
}

/// Cores of the processor that this program may use. Two threads that share a core count once.
pub fn physical_cores() -> usize {
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    // A container or an affinity mask can leave fewer than the computer has.
    System::physical_core_count().unwrap_or(logical).min(logical).max(1)
}

/// Bytes of memory that programs can still get.
pub fn ram_available() -> u64 {
    memory().map_or(0, |sys| available(&sys))
}

/// What the system says about memory, or `None` on a system that sysinfo cannot read.
fn memory() -> Option<System> {
    let mut sys = System::new().ok()?;
    sys.refresh_memory();
    Some(sys)
}

/// What the computer has free, or what is left under the memory limit of a Linux container if that is less.
fn available(sys: &System) -> u64 {
    let limit = sys.cgroup_limits().map(|c| (c.total_memory, c.rss));
    within_limit(sys.available_memory(), sys.total_memory(), limit)
}

/// `limit` is the most that the container may take and what its programs hold now. The pages of files don't count,
/// as the system can drop them. A limit of all the memory of the computer is no limit.
fn within_limit(free: u64, total: u64, limit: Option<(u64, u64)>) -> u64 {
    match limit {
        Some((most, held)) if most < total => free.min(most.saturating_sub(held)),
        _ => free,
    }
}

static DEVICE: AtomicU64 = AtomicU64::new(0);

/// A backend allocated `bytes` on its device.
pub fn device_took(bytes: u64) {
    DEVICE.fetch_add(bytes, Relaxed);
}

/// A backend freed `bytes` again.
pub fn device_gave(bytes: u64) {
    DEVICE.fetch_sub(bytes, Relaxed);
}

/// What an offloading backend holds on its device. It gives all of it back when it goes.
#[derive(Default)]
pub struct DeviceHeld(u64);

impl DeviceHeld {
    pub fn took(&mut self, bytes: u64) {
        self.0 += bytes;
        device_took(bytes);
    }

    pub fn gave(&mut self, bytes: u64) {
        self.0 -= bytes;
        device_gave(bytes);
    }

    pub fn bytes(&self) -> u64 {
        self.0
    }
}

impl Drop for DeviceHeld {
    fn drop(&mut self) {
        device_gave(self.0);
    }
}

/// Bytes that the backends hold on their devices. 0 when none runs the model.
pub fn device_memory() -> u64 {
    DEVICE.load(Relaxed)
}

/// Bytes of memory this program takes up now, or 0 if nobody can say.
#[cfg(target_os = "linux")]
pub fn own_memory() -> u64 {
    // sysinfo looks at every program on the computer for this.
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kib = status.lines().find_map(|l| l.strip_prefix("VmRSS:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok());
    kib.unwrap_or(0) << 10
}

/// Bytes of memory this program takes up now, or 0 if nobody can say.
#[cfg(windows)]
pub fn own_memory() -> u64 {
    // sysinfo takes over 10 ms here, and the template renderer asks after every request.
    crate::mmap::working_set()
}

/// Bytes of memory this program takes up now, or 0 if nobody can say.
#[cfg(not(any(windows, target_os = "linux")))]
pub fn own_memory() -> u64 {
    use sysinfo::{ProcessRefreshKind, ProcessesToUpdate};
    let Ok(me) = sysinfo::get_current_pid() else { return 0 };
    let Ok(mut sys) = System::new() else { return 0 };
    sys.refresh_processes_specifics(ProcessesToUpdate::Some(&[me]), true, ProcessRefreshKind::nothing().with_memory());
    sys.process(me).map_or(0, |p| p.memory())
}

/// Thread count for decode. Decode is memory bound, so physical cores win.
pub fn default_threads() -> usize {
    physical_cores()
}

/// Free bytes on the volume that holds `path`, if it can be read. Queries only that volume.
pub fn free_disk(path: &std::path::Path) -> Option<u64> {
    let dir = if path.exists() { path } else { path.parent()? };
    fs4::available_space(dir).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_container_limit_caps_the_free_memory() {
        assert_eq!(within_limit(50, 64, None), 50);
        assert_eq!(within_limit(50, 64, Some((64, 10))), 50);
        assert_eq!(within_limit(50, 64, Some((8, 3))), 5);
        assert_eq!(within_limit(2, 64, Some((8, 3))), 2);
        assert_eq!(within_limit(50, 64, Some((8, 9))), 0);
    }

    #[test]
    fn the_short_ways_agree_with_the_whole_probe() {
        let all = probe();
        assert_eq!(physical_cores(), all.physical_cores);
        assert!((1..=all.logical_cores.max(all.physical_cores)).contains(&default_threads()));
        assert!((1..=all.ram_total).contains(&ram_available()));
    }

    #[test]
    fn own_memory_grows_with_what_is_in_use() {
        let before = own_memory();
        let used = std::hint::black_box(vec![1u8; 300 << 20]);
        let after = own_memory();
        assert!(before > 0 && after > before + (100 << 20), "{before} {after}");
        drop(used);
    }

    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn own_memory_is_quick_enough_for_every_request() {
        let start = std::time::Instant::now();
        for _ in 0..1000 {
            assert!(own_memory() > 0);
        }
        assert!(start.elapsed() < std::time::Duration::from_secs(2), "{:?}", start.elapsed());
    }
}
