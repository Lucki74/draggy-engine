//! Read-only file mapping. The only place that maps files.
#![allow(unsafe_code)]

use crate::error::Result;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

enum Inner {
    Mapped(memmap2::Mmap, File, PathBuf),
    Owned(Vec<u8>),
}

/// Immutable bytes backed by a mapped file or an owned buffer.
pub struct Bytes(Inner);

impl Bytes {
    pub fn open(path: &Path) -> Result<Arc<Bytes>> {
        let f = File::open(path)?;
        let len = f.metadata()?.len();
        if len == 0 {
            return Ok(Arc::new(Bytes(Inner::Owned(Vec::new()))));
        }
        // SAFETY: the map is read-only and private. A file truncated by another
        // process while mapped can fault; every reader bounds-checks against the
        // length captured at open, and model files are not modified in place.
        let m = unsafe { memmap2::Mmap::map(&f)? };
        Ok(Arc::new(Bytes(Inner::Mapped(m, f, path.to_path_buf()))))
    }

    pub fn from_vec(v: Vec<u8>) -> Arc<Bytes> {
        Arc::new(Bytes(Inner::Owned(v)))
    }

    pub fn as_slice(&self) -> &[u8] {
        match &self.0 {
            Inner::Mapped(m, ..) => m,
            Inner::Owned(v) => v,
        }
    }

    /// Asks the OS to page `start..start + len` in. Unix passes `WillNeed` so the read
    /// proceeds in the background; elsewhere one byte per page is touched, which faults
    /// the pages in on the calling thread. Out-of-range requests are clamped.
    pub fn prefetch(&self, start: usize, len: usize) {
        let Inner::Mapped(m, ..) = &self.0 else { return };
        let start = start.min(m.len());
        let len = len.min(m.len() - start);
        if len == 0 {
            return;
        }
        #[cfg(unix)]
        {
            let _ = m.advise_range(memmap2::Advice::WillNeed, start, len);
        }
        #[cfg(not(unix))]
        {
            let mut sink = 0u8;
            for i in (start..start + len).step_by(4096) {
                sink ^= m[i];
            }
            std::hint::black_box(sink);
        }
    }

    /// Asks the OS to read `start..start + len` from the disk in large requests, without adding the pages to this
    /// process. On Windows the call returns when they are read, so a long range belongs on a thread of its own.
    /// Out-of-range requests are clamped.
    pub fn read_ahead(&self, start: usize, len: usize) {
        let Inner::Mapped(m, ..) = &self.0 else { return };
        let start = start.min(m.len());
        let len = len.min(m.len() - start);
        if len == 0 {
            return;
        }
        #[cfg(unix)]
        {
            let _ = m.advise_range(memmap2::Advice::WillNeed, start, len);
        }
        #[cfg(windows)]
        {
            #[repr(C)]
            struct Range {
                address: *const u8,
                bytes: usize,
            }
            #[link(name = "kernel32")]
            extern "system" {
                fn GetCurrentProcess() -> *mut std::ffi::c_void;
                fn PrefetchVirtualMemory(process: *mut std::ffi::c_void, count: usize, ranges: *const Range, flags: u32) -> i32;
            }
            let range = Range { address: m[start..start + len].as_ptr(), bytes: len };
            // SAFETY: one range that lies inside the map, which lives as long as `self`. The call only reads pages in,
            // and a failure leaves them to be read when they are touched.
            unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0) };
        }
    }

    /// Returns once `start..start + len` is in memory. `read_ahead` alone can return while the disk is still reading.
    pub fn wait_for(&self, start: usize, len: usize) {
        let bytes = self.as_slice();
        let end = start.saturating_add(len).min(bytes.len());
        let range = &bytes[start.min(end)..end];
        // Each page costs a fault even when it is cached, so several threads share them. They take small stripes in
        // order, which keeps a disk that is still reading close to one place.
        const STRIPE: usize = 2 << 20;
        let next = AtomicUsize::new(0);
        let touch = || {
            while let Some(rest) = range.get(next.fetch_add(STRIPE, Ordering::Relaxed)..).filter(|r| !r.is_empty()) {
                for page in rest[..STRIPE.min(rest.len())].chunks(4096) {
                    std::hint::black_box(page[0]);
                }
            }
        };
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let threads = cores.min(8).min(range.len().div_ceil(STRIPE));
        std::thread::scope(|s| {
            for _ in 1..threads {
                // A thread that can't be started leaves its share to the others.
                let _ = std::thread::Builder::new().spawn_scoped(s, touch);
            }
            touch();
        });
    }

    /// Fills `out` with the bytes from `start` on. It reads the file and leaves the mapping alone, whose pages come in
    /// one fault at a time and then count as memory of this process.
    pub fn read(&self, start: usize, out: &mut [u8]) -> io::Result<()> {
        self.read_through(None, start, out)
    }

    /// Opens the file once more, for a thread to read through a handle of its own. `None` when there is no file or
    /// another one has taken its place.
    pub fn reopen(&self) -> Option<File> {
        let Inner::Mapped(_, old, path) = &self.0 else { return None };
        let new = File::open(path).ok()?;
        let of = |f: &File| f.metadata().ok().and_then(|m| Some((m.len(), m.modified().ok()?)));
        (of(old)? == of(&new)?).then_some(new)
    }

    /// Like `read`, but through a handle from `reopen`.
    pub fn read_through(&self, own: Option<&File>, start: usize, out: &mut [u8]) -> io::Result<()> {
        match &self.0 {
            Inner::Mapped(_, f, _) => read_at(own.unwrap_or(f), start as u64, out),
            Inner::Owned(v) => {
                let from = start.checked_add(out.len()).and_then(|end| v.get(start..end));
                out.copy_from_slice(from.ok_or(io::ErrorKind::UnexpectedEof)?);
                Ok(())
            }
        }
    }

    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(unix)]
fn read_at(f: &File, at: u64, out: &mut [u8]) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(f, out, at)
}

#[cfg(windows)]
fn read_at(f: &File, mut at: u64, mut out: &mut [u8]) -> io::Result<()> {
    while !out.is_empty() {
        match std::os::windows::fs::FileExt::seek_read(f, out, at)? {
            0 => return Err(io::ErrorKind::UnexpectedEof.into()),
            n => (at, out) = (at + n as u64, &mut out[n..]),
        }
    }
    Ok(())
}

/// Bytes of this program's working set, or 0 if Windows cannot say. It is here for the `unsafe` the call takes.
#[cfg(windows)]
pub(crate) fn working_set() -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        size: u32,
        page_faults: u32,
        peak_working_set: usize,
        working_set: usize,
        quotas_and_pagefile: [usize; 6],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(process: *mut std::ffi::c_void, counters: *mut Counters, size: u32) -> i32;
    }
    let mut counters = Counters::default();
    let size = std::mem::size_of::<Counters>() as u32;
    // SAFETY: `Counters` is laid out as PROCESS_MEMORY_COUNTERS and `size` is its size, so the call stays inside it.
    // The handle of the own process is always valid.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) };
    if ok == 0 {
        return 0;
    }
    counters.working_set as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_match_the_mapping_and_stop_at_the_end() {
        let p = std::env::temp_dir().join(format!("draggy-read-{}", std::process::id()));
        let data: Vec<u8> = (0..50_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&p, &data).unwrap();
        for b in [Bytes::open(&p).unwrap(), Bytes::from_vec(data.clone())] {
            for (start, len) in [(0, 50_000), (4097, 10_000), (49_999, 1), (50_000, 0)] {
                let mut out = vec![0; len];
                b.read(start, &mut out).unwrap();
                assert_eq!(out, b.as_slice()[start..start + len]);
                out.fill(0);
                b.read_through(b.reopen().as_ref(), start, &mut out).unwrap();
                assert_eq!(out, b.as_slice()[start..start + len]);
            }
            for start in [49_999, 1 << 40] {
                assert_eq!(b.read(start, &mut [0; 2]).unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
            }
        }
        let b = Bytes::open(&p).unwrap();
        assert!(b.reopen().is_some());
        let other = p.with_extension("new");
        std::fs::write(&other, &data[1..]).unwrap();
        // Windows may refuse to replace a mapped file.
        if std::fs::rename(&other, &p).is_ok() {
            assert!(b.reopen().is_none(), "another file has taken its place");
        }
        drop(b);
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(&other);
    }

    #[test]
    fn waiting_on_several_threads_changes_nothing() {
        let p = std::env::temp_dir().join(format!("draggy-stripes-{}", std::process::id()));
        let data: Vec<u8> = (0..(9 << 20) + 7u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&p, &data).unwrap();
        let b = Bytes::open(&p).unwrap();
        for (start, len) in [(0, data.len()), (4097, 5 << 20), (data.len() - 1, usize::MAX), (data.len() + 1, 1)] {
            b.read_ahead(start, len);
            b.wait_for(start, len);
        }
        assert!(b.as_slice() == data);
        drop(b);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn prefetch_clamps_out_of_range() {
        let p = std::env::temp_dir().join(format!("draggy-prefetch-{}", std::process::id()));
        std::fs::write(&p, vec![7u8; 10_000]).unwrap();
        let b = Bytes::open(&p).unwrap();
        b.prefetch(0, 10_000);
        b.prefetch(9_999, 1 << 40);
        b.prefetch(1 << 40, 5);
        b.prefetch(0, 0);
        b.read_ahead(0, usize::MAX);
        b.wait_for(0, usize::MAX);
        b.wait_for(1 << 40, 5);
        b.read_ahead(9_999, 1 << 40);
        b.read_ahead(1 << 40, 5);
        b.read_ahead(0, 0);
        Bytes::from_vec(vec![1, 2, 3]).read_ahead(0, 3);
        assert_eq!(b.as_slice(), vec![7u8; 10_000], "reading ahead changes nothing");
        Bytes::from_vec(vec![1, 2, 3]).prefetch(0, 3);
        drop(b);
        let _ = std::fs::remove_file(&p);
    }
}
