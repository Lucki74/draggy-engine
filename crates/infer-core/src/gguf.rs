//! GGUF v2/v3 reader. Every length is checked against the remaining bytes
//! and a limit before any allocation, and no two tensors share bytes, so
//! memory for a model stays in proportion to its file.

use crate::error::{gguf_err, Code, Error, Result};
use crate::loading;
use crate::mmap::Bytes;
use crate::quant::GgmlType;
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const MAX_DEPTH: u32 = 4;
const MAX_DIMS: u32 = 8;
/// Of 78 files of 30 types, none has more than 961 tensors and 130 metadata keys.
const MAX_TENSORS: u64 = 1 << 16;
const MAX_KEYS: u64 = 1 << 16;
/// Metadata keys and tensor names are short identifiers; string values (e.g. chat templates) stay well under 16 MiB.
const MAX_NAME_LEN: u64 = 4096;
const MAX_STR_LEN: u64 = 16 << 20;
/// Items of all metadata arrays together, each of which takes 32 bytes in memory. A vocabulary of 262,144 tokens has
/// 1.3 million with its merges, and the most in any of those files is 8.2 million.
const MAX_ITEMS: usize = 1 << 24;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match self {
            Value::U8(v) => *v as u64,
            Value::U16(v) => *v as u64,
            Value::U32(v) => *v as u64,
            Value::U64(v) => *v,
            Value::I8(v) if *v >= 0 => *v as u64,
            Value::I16(v) if *v >= 0 => *v as u64,
            Value::I32(v) if *v >= 0 => *v as u64,
            Value::I64(v) if *v >= 0 => *v as u64,
            _ => return None,
        })
    }
    pub fn as_i64(&self) -> Option<i64> {
        Some(match self {
            Value::I8(v) => *v as i64,
            Value::I16(v) => *v as i64,
            Value::I32(v) => *v as i64,
            Value::I64(v) => *v,
            Value::U8(v) => *v as i64,
            Value::U16(v) => *v as i64,
            Value::U32(v) => *v as i64,
            Value::U64(v) => i64::try_from(*v).ok()?,
            _ => return None,
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F32(v) => Some(*v as f64),
            Value::F64(v) => Some(*v),
            other => other.as_i64().map(|v| v as f64),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Value::Bool(b) = self {
            Some(*b)
        } else {
            None
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        if let Value::Arr(a) = self {
            Some(a)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the fastest-varying (row length).
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Offset from the start of the tensor data section.
    pub offset: u64,
    pub nbytes: u64,
    /// The file that holds it, counted from 0, for a model that is split into several.
    pub part: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().copied().fold(1u64, u64::saturating_mul)
    }

    /// Whether the tensor has these dimensions. Some writers, llama-quantize among them, add dimensions of 1 at the end.
    pub fn has_shape(&self, want: &[usize]) -> bool {
        let filled = |dims: &mut dyn Iterator<Item = u64>| dims.chain(std::iter::repeat(1)).take(MAX_DIMS as usize).collect::<Vec<_>>();
        want.len() <= MAX_DIMS as usize && filled(&mut self.dims.iter().copied()) == filled(&mut want.iter().map(|d| *d as u64))
    }
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
    /// Array items that may still come.
    items: usize,
}

impl<'a> Cur<'a> {
    fn remaining(&self) -> usize {
        self.b.len() - self.p
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(gguf_err(format!("read of {n} bytes at {} past end {}", self.p, self.b.len())));
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self, max: u64) -> Result<String> {
        let n = self.u64()?;
        if n > max {
            return Err(gguf_err(format!("string length {n} exceeds limit {max}")));
        }
        if n > self.remaining() as u64 {
            return Err(gguf_err(format!("string length {n} exceeds file")));
        }
        Ok(String::from_utf8_lossy(self.take(n as usize)?).into_owned())
    }
    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string(MAX_STR_LEN)?),
            9 => {
                if depth >= MAX_DEPTH {
                    return Err(gguf_err("array nesting too deep"));
                }
                let et = self.u32()?;
                let n = self.u64()?;
                // every element takes at least one byte
                if n > self.remaining() as u64 {
                    return Err(gguf_err(format!("array length {n} exceeds file")));
                }
                self.items = self.items.checked_sub(n as usize).ok_or_else(|| gguf_err("the metadata arrays are too long"))?;
                let mut v = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            t => return Err(gguf_err(format!("unknown metadata value type {t}"))),
        })
    }
}

/// One file of a model.
struct Part {
    bytes: Arc<Bytes>,
    /// Where the tensor data begins.
    data_start: usize,
}

/// Waits for the ranges a piece at a time and tells `waited` the length of each, until `stopped` is set.
fn read_pieces(ranges: &[(Arc<Bytes>, Range<usize>)], size: usize, stopped: &AtomicBool, mut waited: impl FnMut(usize)) {
    let pieces = ranges.iter().flat_map(|(bytes, range)| range.clone().step_by(size).map(move |at| (bytes, at, size.min(range.end - at))));
    // The next piece is asked for while this one is waited for.
    std::thread::scope(|s| {
        let (asked, coming) = std::sync::mpsc::sync_channel(1);
        let ask = move || {
            for (bytes, at, len) in pieces {
                if stopped.load(Ordering::Relaxed) {
                    return;
                }
                bytes.read_ahead(at, len);
                if asked.send((bytes, at, len)).is_err() {
                    return;
                }
            }
        };
        // Without this thread too, the weights are read when they are first used.
        if std::thread::Builder::new().name("read-ahead-ask".into()).spawn_scoped(s, ask).is_err() {
            return;
        }
        for (bytes, at, len) in coming {
            // Pieces already asked for are left to the OS, so that a drop waits for one at most.
            if stopped.load(Ordering::Relaxed) {
                break;
            }
            bytes.wait_for(at, len);
            waited(len);
        }
    });
}

/// Weights on their way from the disk. Dropping it ends the read, so that a load that failed leaves nothing behind.
pub struct ReadAhead {
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl ReadAhead {
    /// Reads the ranges into memory on a thread of its own, in their order, and counts them for [`loading::share`].
    pub(crate) fn start(ranges: Vec<(Arc<Bytes>, Range<usize>)>) -> Self {
        loading::expect(ranges.iter().map(|(_, r)| r.len() as u64).sum());
        // In pieces, because the OS can make the rest of the load wait for as long as one request takes.
        const PIECE: usize = 64 << 20;
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let read = move || {
            let start = std::time::Instant::now();
            read_pieces(&ranges, PIECE, &stopped, |len| loading::add(len as u64));
            log::debug!("load: {} ms to read the weights ahead", start.elapsed().as_millis());
        };
        // Without the thread the weights are read when they are first used.
        ReadAhead { stop, thread: std::thread::Builder::new().name("read-ahead".into()).spawn(read).ok() }
    }

    /// Returns once all of them are in memory.
    pub fn finish(mut self) {
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for ReadAhead {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

pub struct Gguf {
    parts: Vec<Part>,
    pub version: u32,
    pub meta: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    /// Which tensors have been read.
    read: Vec<AtomicBool>,
}

/// All files of a split model, from the name of the first. llama.cpp calls them `<name>-00001-of-00003.gguf` and so on.
pub fn split_files(first: &Path) -> Option<Vec<PathBuf>> {
    let name = first.file_name()?.to_str()?.strip_suffix(".gguf")?;
    let (name, count) = name.rsplit_once("-of-")?;
    let name = name.strip_suffix("-00001")?;
    let digits = count.len() == 5 && count.bytes().all(|b| b.is_ascii_digit());
    let count = count.parse::<usize>().ok().filter(|n| digits && *n > 0)?;
    Some((1..=count).map(|i| first.with_file_name(format!("{name}-{i:05}-of-{count:05}.gguf"))).collect())
}

impl Gguf {
    /// Opens a model. For one that is split into several files, `path` is the first, and the others lie next to it.
    pub fn open(path: &Path) -> Result<Gguf> {
        let mut g = Self::parse(Bytes::open(path)?)?;
        let count = g.get_u64("split.count").unwrap_or(1);
        if count <= 1 {
            return Ok(g);
        }
        let bad = |message: String| Error::new(Code::GgufCorrupt, message);
        match g.get_u64("split.no") {
            Some(0) => {}
            Some(no) => {
                let message = format!("this is file {} of {count} of a model, open the first one instead", no.saturating_add(1));
                return Err(Error::new(Code::Invalid, message));
            }
            None => return Err(bad("split.no is missing".into())),
        }
        let files = split_files(path).filter(|f| f.len() as u64 == count).ok_or_else(|| {
            bad(format!("the model is split into {count} files, so the name of the first has to end with -00001-of-{count:05}.gguf"))
        })?;
        for (no, file) in files.iter().enumerate().skip(1) {
            let name = file.file_name().unwrap_or_default().to_string_lossy();
            // Draggy names a missing part of a model by llama.cpp's word for it.
            let which = format!("shard {} of {count} of the model ({name})", no + 1);
            let bytes = Bytes::open(file).map_err(|e| Error { message: format!("{which}: {}", e.message), ..e })?;
            let next = Self::parse(bytes).map_err(|e| Error { message: format!("{which}: {}", e.message), ..e })?;
            if next.get_u64("split.no") != Some(no as u64) || next.get_u64("split.count") != Some(count) {
                return Err(bad(format!("{which} belongs elsewhere")));
            }
            g.add(next)?;
        }
        match g.get_u64("split.tensors.count") {
            Some(n) if n != g.tensors.len() as u64 => {
                Err(bad(format!("the files of the model hold {} tensors instead of {n}, so they don't belong together", g.tensors.len())))
            }
            _ => Ok(g),
        }
    }

    /// Like `open`, for a model that has to run. Files that hold only a vocabulary can be opened, but not run.
    pub(crate) fn open_with_weights(path: &Path) -> Result<Gguf> {
        let g = Self::open(path)?;
        if g.tensors.is_empty() {
            return Err(Error::new(Code::MissingTensor, "the file has no model weights in it, only a vocabulary or settings"));
        }
        Ok(g)
    }

    /// Adds the tensors of another file. Its metadata says nothing that the first file doesn't.
    fn add(&mut self, other: Gguf) -> Result<()> {
        if self.tensors.len().saturating_add(other.tensors.len()) > MAX_TENSORS as usize {
            return Err(gguf_err("too many tensors across split files"));
        }
        let part = self.parts.len();
        self.parts.extend(other.parts);
        for mut t in other.tensors {
            t.part += part;
            if self.index.insert(t.name.clone(), self.tensors.len()).is_some() {
                return Err(gguf_err(format!("duplicate tensor {}", t.name)));
            }
            self.tensors.push(t);
        }
        self.read.extend(other.read);
        Ok(())
    }

    /// Reads one file, also when it is only a part of a model.
    pub fn parse(bytes: Arc<Bytes>) -> Result<Gguf> {
        let b = bytes.as_slice();
        let mut c = Cur { b, p: 0, items: MAX_ITEMS };
        if c.take(4).map(|m| m != b"GGUF").unwrap_or(true) {
            return Err(gguf_err("bad magic"));
        }
        let version = c.u32()?;
        if !(2..=3).contains(&version) {
            return Err(gguf_err(format!("unsupported GGUF version {version}")));
        }
        let n_tensors = c.u64()?;
        let n_kv = c.u64()?;
        // each tensor record is at least 24 bytes, each kv at least 13
        if n_tensors > (c.remaining() / 24) as u64 || n_kv > (c.remaining() / 13) as u64 {
            return Err(gguf_err("tensor or metadata count exceeds file size"));
        }
        if n_tensors > MAX_TENSORS || n_kv > MAX_KEYS {
            return Err(gguf_err(format!("{n_tensors} tensors and {n_kv} metadata keys are too many")));
        }
        let mut meta = HashMap::with_capacity(n_kv as usize);
        for _ in 0..n_kv {
            let k = c.string(MAX_NAME_LEN)?;
            let t = c.u32()?;
            let v = c.value(t, 0)?;
            meta.insert(k, v);
        }
        let alignment = match meta.get("general.alignment") {
            Some(v) => {
                v.as_u64().filter(|a| *a > 0 && a.is_power_of_two() && *a <= 1 << 20).ok_or_else(|| gguf_err("bad general.alignment"))?
            }
            None => 32,
        };
        let mut tensors = Vec::with_capacity(n_tensors as usize);
        let mut index = HashMap::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = c.string(MAX_NAME_LEN)?;
            let nd = c.u32()?;
            if nd == 0 || nd > MAX_DIMS {
                return Err(gguf_err(format!("tensor {name}: bad dimension count {nd}")));
            }
            let mut dims = Vec::with_capacity(nd as usize);
            let mut n_el: u64 = 1;
            for _ in 0..nd {
                let d = c.u64()?;
                if d == 0 {
                    return Err(gguf_err(format!("tensor {name} is empty")));
                }
                n_el = n_el.checked_mul(d).ok_or_else(|| gguf_err(format!("tensor {name}: element count overflow")))?;
                dims.push(d);
            }
            let ty_id = c.u32()?;
            let ty = GgmlType::from_id(ty_id).ok_or_else(|| gguf_err(format!("tensor {name}: unknown type id {ty_id}")))?;
            let offset = c.u64()?;
            let (bs, ts) = (ty.block_size() as u64, ty.type_size() as u64);
            if dims[0] % bs != 0 {
                return Err(gguf_err(format!("tensor {name}: row length {} not a multiple of block size {bs}", dims[0])));
            }
            let nbytes = (n_el / bs).checked_mul(ts).ok_or_else(|| gguf_err(format!("tensor {name}: size overflow")))?;
            if offset % alignment != 0 {
                return Err(gguf_err(format!("tensor {name}: offset {offset} not aligned to {alignment}")));
            }
            if index.insert(name.clone(), tensors.len()).is_some() {
                return Err(gguf_err(format!("duplicate tensor {name}")));
            }
            tensors.push(TensorInfo { name, dims, ty, offset, nbytes, part: 0 });
        }
        let data_start = (c.p as u64).div_ceil(alignment) * alignment;
        let data_start = usize::try_from(data_start).map_err(|_| gguf_err("data offset overflow"))?;
        // A file without tensors may end right after its metadata.
        if data_start > b.len() && !tensors.is_empty() {
            return Err(gguf_err("data section starts past end of file"));
        }
        let data_len = b.len().saturating_sub(data_start) as u64;
        for t in &tensors {
            let end = t.offset.checked_add(t.nbytes).ok_or_else(|| gguf_err("tensor extent overflow"))?;
            if end > data_len {
                return Err(gguf_err(format!("tensor {} extends past end of file", t.name)));
            }
        }
        // Each byte belongs to one tensor at most. llama.cpp even wants each tensor right behind the one before it.
        let mut order: Vec<&TensorInfo> = tensors.iter().collect();
        order.sort_by_key(|t| t.offset);
        if let Some(w) = order.windows(2).find(|w| w[1].offset - w[0].offset < w[0].nbytes) {
            return Err(gguf_err(format!("tensors {} and {} overlap", w[0].name, w[1].name)));
        }
        let read = tensors.iter().map(|_| AtomicBool::new(false)).collect();
        Ok(Gguf { parts: vec![Part { bytes, data_start }], version, meta, tensors, index, read })
    }

    /// The file that holds the tensor.
    pub fn bytes(&self, t: &TensorInfo) -> &Arc<Bytes> {
        &self.parts[t.part].bytes
    }

    /// Bytes in all files of the model.
    pub fn size(&self) -> u64 {
        self.parts.iter().map(|p| p.bytes.len() as u64).sum()
    }

    /// Reads the tensors that `wanted` picks into memory, in the order they are stored. `None` when they take `room` or
    /// more, because they would push each other out.
    pub fn read_ahead(&self, wanted: impl Fn(&TensorInfo) -> bool, room: u64) -> Option<ReadAhead> {
        let mut tensors: Vec<_> = self.tensors.iter().filter(|t| wanted(t)).collect();
        if tensors.iter().map(|t| t.nbytes).fold(0u64, u64::saturating_add) >= room {
            loading::skip();
            return None;
        }
        tensors.sort_by_key(|t| (t.part, t.offset));
        let ranges = tensors.into_iter().map(|t| {
            let part = &self.parts[t.part];
            let from = part.data_start + t.offset as usize;
            (part.bytes.clone(), from..from + t.nbytes as usize)
        });
        Some(ReadAhead::start(ranges.collect()))
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|i| &self.tensors[*i])
    }

    /// Counts the tensor `name` as read, if there is one.
    pub fn skip(&self, name: &str) {
        if let Some(i) = self.index.get(name) {
            self.read[*i].store(true, Ordering::Relaxed);
        }
    }

    /// The tensors that nobody has read.
    pub fn unread(&self) -> impl Iterator<Item = &TensorInfo> {
        self.tensors.iter().zip(&self.read).filter(|(_, read)| !read.load(Ordering::Relaxed)).map(|(t, _)| t)
    }

    /// Byte range of the tensor inside `bytes(t)`. Asking for it counts as reading the tensor.
    pub fn tensor_range(&self, t: &TensorInfo) -> std::ops::Range<usize> {
        self.skip(&t.name);
        let s = self.parts[t.part].data_start + t.offset as usize;
        s..s + t.nbytes as usize
    }

    pub fn tensor_data(&self, t: &TensorInfo) -> &[u8] {
        &self.bytes(t).as_slice()[self.tensor_range(t)]
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta.get(key)
    }
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(Value::as_u64)
    }
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(Value::as_f64)
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stopped_read_leaves_the_pieces_asked_for() {
        let ranges = [(Bytes::from_vec(vec![0; 8]), 0..8)];
        let stopped = AtomicBool::new(false);
        let mut waited = 0;
        read_pieces(&ranges, 1, &stopped, |_| {
            waited += 1;
            // Long enough for the next piece to be asked for.
            std::thread::sleep(std::time::Duration::from_millis(100));
            stopped.store(true, Ordering::Relaxed);
        });
        assert_eq!(waited, 1);
    }

    #[test]
    fn string_cap_rejects_oversized_length_before_alloc() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(MAX_NAME_LEN + 1).to_le_bytes());
        buf.extend(std::iter::repeat_n(b'a', (MAX_NAME_LEN + 1) as usize));
        let mut c = Cur { b: &buf, p: 0, items: MAX_ITEMS };
        let e = c.string(MAX_NAME_LEN).unwrap_err();
        assert!(e.detail.contains("exceeds limit"), "{e} {}", e.detail);
        let mut c2 = Cur { b: &buf, p: 0, items: MAX_ITEMS };
        assert_eq!(c2.string(MAX_STR_LEN).unwrap().len(), (MAX_NAME_LEN + 1) as usize);
    }

    #[test]
    fn n_elements_saturates_on_overflow() {
        let t = TensorInfo { name: "x".into(), dims: vec![u64::MAX, 2], ty: GgmlType::F32, offset: 0, nbytes: 0, part: 0 };
        assert_eq!(t.n_elements(), u64::MAX);
    }

    #[test]
    fn add_rejects_cumulative_tensor_overflow() {
        let make = |count: usize, prefix: &str| {
            let tensors: Vec<TensorInfo> = (0..count)
                .map(|i| TensorInfo { name: format!("{prefix}{i}"), dims: vec![1], ty: GgmlType::F32, offset: 0, nbytes: 4, part: 0 })
                .collect();
            let index = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
            let read = tensors.iter().map(|_| AtomicBool::new(false)).collect();
            Gguf {
                parts: vec![Part { bytes: Bytes::from_vec(vec![0; 4]), data_start: 0 }],
                version: 3,
                meta: HashMap::new(),
                tensors,
                index,
                read,
            }
        };
        let mut a = make(MAX_TENSORS as usize, "a");
        let b = make(1, "b");
        assert!(a.add(b).unwrap_err().detail.contains("too many tensors"));
    }
}
