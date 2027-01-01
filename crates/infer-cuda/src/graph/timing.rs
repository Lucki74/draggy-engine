//! Zero-overhead `CUevent` per-op timing helper for `bench --times` on CUDA graph sessions.
//! Loaded lazily only when `Timing::Whole` or `Timing::Each` is enabled, so `Timing::Off`
//! performs zero extra driver calls and allocates no events.

use super::buf::Stream;
use infer_core::graph::{StepTime, Times, Timing};
use libloading::Library;
use std::ffi::{c_int, c_uint, c_void};
use std::sync::Arc;

type Res = c_int;
type CuEvent = *mut c_void;
type CuStream = *mut c_void;

/// Optional CUDA event Driver API entry points.
pub struct EventApi {
    _lib: Library,
    event_create: unsafe extern "C" fn(*mut CuEvent, c_uint) -> Res,
    event_record: unsafe extern "C" fn(CuEvent, CuStream) -> Res,
    event_sync: unsafe extern "C" fn(CuEvent) -> Res,
    event_elapsed_ms: unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> Res,
    event_destroy: unsafe extern "C" fn(CuEvent) -> Res,
}

// SAFETY: driver function pointers are immutable once loaded.
unsafe impl Send for EventApi {}
unsafe impl Sync for EventApi {}

impl EventApi {
    /// Dynamically loads CUDA event entry points, returning `None` if unavailable.
    pub fn load() -> Option<EventApi> {
        let names: &[&str] = if cfg!(windows) { &["nvcuda.dll"] } else { &["libcuda.so.1", "libcuda.so"] };
        // SAFETY: loading the vendor driver runs its initializers, which is expected.
        let lib = names.iter().find_map(|n| unsafe { Library::new(*n).ok() })?;
        // SAFETY: signatures match CUDA driver API headers (`cuda.h`).
        unsafe {
            let event_create = *lib.get(b"cuEventCreate\0").ok()?;
            let event_record = *lib.get(b"cuEventRecord\0").ok()?;
            let event_sync = *lib.get(b"cuEventSynchronize\0").ok()?;
            let event_elapsed_ms = *lib.get(b"cuEventElapsedTime\0").ok()?;
            let event_destroy = *lib.get(b"cuEventDestroy_v2\0").or_else(|_| lib.get(b"cuEventDestroy\0")).ok()?;
            Some(EventApi { _lib: lib, event_create, event_record, event_sync, event_elapsed_ms, event_destroy })
        }
    }
}

/// Owned pair of CUDA events (`start`, `end`) for measuring GPU duration on a stream.
pub struct EventTimer {
    api: Arc<EventApi>,
    start: CuEvent,
    end: CuEvent,
}

// SAFETY: opaque driver handles used only on the owning context under caller serialization.
unsafe impl Send for EventTimer {}

impl EventTimer {
    /// Creates a pair of default CUDA events on the current context.
    ///
    /// # Safety
    /// A valid CUDA context must be current on the calling thread.
    pub unsafe fn new(api: Arc<EventApi>) -> Result<EventTimer, String> {
        let mut start: CuEvent = std::ptr::null_mut();
        if (api.event_create)(&mut start, 0) != 0 || start.is_null() {
            return Err("cuEventCreate(start) failed".into());
        }
        let mut end: CuEvent = std::ptr::null_mut();
        if (api.event_create)(&mut end, 0) != 0 || end.is_null() {
            let _ = (api.event_destroy)(start);
            return Err("cuEventCreate(end) failed".into());
        }
        Ok(EventTimer { api, start, end })
    }

    /// Records the start event on `stream`.
    ///
    /// # Safety
    /// The context owning `stream` and the events must be current.
    pub unsafe fn begin(&self, stream: &Stream) -> Result<(), String> {
        if (self.api.event_record)(self.start, stream.raw()) != 0 {
            return Err("cuEventRecord(start) failed".into());
        }
        Ok(())
    }

    /// Records the end event on `stream`, waits for it, and returns elapsed milliseconds.
    ///
    /// # Safety
    /// `begin` must have been called on the same stream and context.
    pub unsafe fn finish_ms(&self, stream: &Stream) -> Result<f64, String> {
        if (self.api.event_record)(self.end, stream.raw()) != 0 {
            return Err("cuEventRecord(end) failed".into());
        }
        if (self.api.event_sync)(self.end) != 0 {
            return Err("cuEventSynchronize failed".into());
        }
        let mut ms = 0f32;
        if (self.api.event_elapsed_ms)(&mut ms, self.start, self.end) != 0 {
            return Err("cuEventElapsedTime failed".into());
        }
        Ok(ms as f64)
    }

    /// Measures the GPU duration of `f` queued on `stream` and adds it to `times` under `name`.
    ///
    /// # Safety
    /// The context owning `stream` and the events must be current.
    pub unsafe fn measure_into<F>(&self, stream: &Stream, times: &mut Times, name: &str, f: F) -> Result<(), String>
    where
        F: FnOnce() -> Result<(), String>,
    {
        self.begin(stream)?;
        f()?;
        let ms = self.finish_ms(stream)?;
        times.add(name, ms);
        Ok(())
    }
}

impl Drop for EventTimer {
    fn drop(&mut self) {
        // SAFETY: events came from `cuEventCreate`.
        unsafe {
            if !self.end.is_null() {
                let _ = (self.api.event_destroy)(self.end);
            }
            if !self.start.is_null() {
                let _ = (self.api.event_destroy)(self.start);
            }
        }
    }
}

/// Helper that times an operation only when `Timing::Each` is active and `timer` is available.
///
/// # Safety
/// The context owning `stream` and `timer` (when `Some`) must be current.
pub unsafe fn time_op<F>(timer: Option<&EventTimer>, stream: &Stream, times: &mut Times, name: &str, f: F) -> Result<(), String>
where
    F: FnOnce() -> Result<(), String>,
{
    if times.timing == Timing::Each {
        if let Some(t) = timer {
            return t.measure_into(stream, times, name, f);
        }
    }
    f()
}

/// Drains collected step times in descending millisecond order.
pub fn drain_times(times: &mut Times) -> Vec<StepTime> {
    times.take()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_accumulates_and_sorts_longest_first() {
        let mut times = Times::new(Timing::Each);
        times.add("rmsnorm", 0.10);
        times.add("qkv", 0.50);
        times.add("rmsnorm", 0.15);
        times.add("lm_head", 0.80);
        let steps = drain_times(&mut times);
        assert_eq!(steps.len(), 3);
        assert_eq!(steps[0].name, "lm_head");
        assert_eq!(steps[0].count, 1);
        assert_eq!(steps[1].name, "qkv");
        assert_eq!(steps[1].count, 1);
        assert_eq!(steps[2].name, "rmsnorm");
        assert_eq!(steps[2].count, 2);
        assert!((steps[2].ms - 0.25).abs() < 1e-9);
        assert!(drain_times(&mut times).is_empty());
    }

    #[test]
    fn timing_off_starts_empty() {
        let mut times = Times::new(Timing::Off);
        assert_eq!(times.timing, Timing::Off);
        assert!(drain_times(&mut times).is_empty());
    }
}
