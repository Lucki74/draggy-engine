//! Read-only file mapping. The only place that maps files.
#![allow(unsafe_code)]

use crate::error::Result;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::Arc;

enum Inner {
    Mapped(memmap2::Mmap, File),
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
        Ok(Arc::new(Bytes(Inner::Mapped(m, f))))
    }

    pub fn from_vec(v: Vec<u8>) -> Arc<Bytes> {
        Arc::new(Bytes(Inner::Owned(v)))
    }

    pub fn as_slice(&self) -> &[u8] {
        match &self.0 {
            Inner::Mapped(m, _) => m,
            Inner::Owned(v) => v,
        }
    }

    /// Asks the OS to page `start..start + len` in. Unix passes `WillNeed` so the read
    /// proceeds in the background; elsewhere one byte per page is touched, which faults
    /// the pages in on the calling thread. Out-of-range requests are clamped.
    pub fn prefetch(&self, start: usize, len: usize) {
        let Inner::Mapped(m, _) = &self.0 else { return };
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

    /// Fills `out` with the bytes from `start` on. It reads the file and leaves the mapping alone, whose pages come in
    /// one fault at a time and then count as memory of this process.
    pub fn read(&self, start: usize, out: &mut [u8]) -> io::Result<()> {
        match &self.0 {
            Inner::Mapped(_, f) => read_at(f, start as u64, out),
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
            }
            for start in [49_999, 1 << 40] {
                assert_eq!(b.read(start, &mut [0; 2]).unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
            }
        }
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
        Bytes::from_vec(vec![1, 2, 3]).prefetch(0, 3);
        drop(b);
        let _ = std::fs::remove_file(&p);
    }
}
