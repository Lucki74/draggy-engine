//! safetensors reader (single files and sharded checkpoints). Tensor extents are
//! validated against the file length and against each other; no code is ever
//! executed from a model.

use crate::error::{st_err, Error, Result};
use crate::mmap::Bytes;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const MAX_HEADER: u64 = 100 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F64,
    F32,
    F16,
    Bf16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
    F8E4M3,
    F8E5M2,
}

impl Dtype {
    fn parse(s: &str) -> Option<Dtype> {
        Some(match s {
            "F64" => Dtype::F64,
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::Bf16,
            "I64" => Dtype::I64,
            "I32" => Dtype::I32,
            "I16" => Dtype::I16,
            "I8" => Dtype::I8,
            "U8" => Dtype::U8,
            "BOOL" => Dtype::Bool,
            "F8_E4M3" => Dtype::F8E4M3,
            "F8_E5M2" => Dtype::F8E5M2,
            _ => return None,
        })
    }
    pub fn size(self) -> u64 {
        match self {
            Dtype::F64 | Dtype::I64 => 8,
            Dtype::F32 | Dtype::I32 => 4,
            Dtype::F16 | Dtype::Bf16 | Dtype::I16 => 2,
            _ => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StTensor {
    pub name: String,
    pub dtype: Dtype,
    /// Row-major shape (last dimension fastest), the safetensors convention.
    pub shape: Vec<u64>,
    /// Absolute byte range in the file.
    pub start: usize,
    pub end: usize,
}

pub struct SafeTensorsFile {
    bytes: Arc<Bytes>,
    pub tensors: Vec<StTensor>,
    index: HashMap<String, usize>,
    pub metadata: HashMap<String, String>,
}

impl SafeTensorsFile {
    pub fn open(path: &Path) -> Result<Self> {
        Self::parse(Bytes::open(path)?)
    }

    pub fn parse(bytes: Arc<Bytes>) -> Result<Self> {
        let b = bytes.as_slice();
        if b.len() < 8 {
            return Err(st_err("file shorter than header length field"));
        }
        let hlen = u64::from_le_bytes(b[0..8].try_into().unwrap());
        if hlen > MAX_HEADER || hlen > (b.len() - 8) as u64 {
            return Err(st_err(format!("header length {hlen} out of range")));
        }
        let data_start = 8 + hlen as usize;
        let header: Value = serde_json::from_slice(&b[8..data_start]).map_err(|e| st_err(format!("header json: {e}")))?;
        let obj = header.as_object().ok_or_else(|| st_err("header is not an object"))?;
        let data_len = (b.len() - data_start) as u64;
        let mut tensors = Vec::new();
        let mut metadata = HashMap::new();
        for (k, v) in obj {
            if k == "__metadata__" {
                if let Some(m) = v.as_object() {
                    for (mk, mv) in m {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_string());
                        }
                    }
                }
                continue;
            }
            let dtype = v
                .get("dtype")
                .and_then(Value::as_str)
                .and_then(Dtype::parse)
                .ok_or_else(|| st_err(format!("tensor {k}: unknown dtype")))?;
            let shape: Vec<u64> = v
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| st_err(format!("tensor {k}: missing shape")))?
                .iter()
                .map(|d| d.as_u64().ok_or_else(|| st_err(format!("tensor {k}: bad dimension"))))
                .collect::<Result<_>>()?;
            if shape.len() > 8 {
                return Err(st_err(format!("tensor {k}: too many dimensions")));
            }
            let offs = v
                .get("data_offsets")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 2)
                .ok_or_else(|| st_err(format!("tensor {k}: missing data_offsets")))?;
            let (s, e) = (offs[0].as_u64().ok_or_else(|| st_err("bad offset"))?, offs[1].as_u64().ok_or_else(|| st_err("bad offset"))?);
            let mut n: u64 = 1;
            for d in &shape {
                n = n.checked_mul(*d).ok_or_else(|| st_err(format!("tensor {k}: element count overflow")))?;
            }
            let want = n.checked_mul(dtype.size()).ok_or_else(|| st_err(format!("tensor {k}: size overflow")))?;
            if e < s || e > data_len || e - s != want {
                return Err(st_err(format!(
                    "tensor {k}: data_offsets [{s},{e}] inconsistent with shape (need {want} bytes, data is {data_len})"
                )));
            }
            tensors.push(StTensor { name: k.clone(), dtype, shape, start: data_start + s as usize, end: data_start + e as usize });
        }
        tensors.sort_by_key(|t| t.start);
        for w in tensors.windows(2) {
            if w[1].start < w[0].end {
                return Err(st_err(format!("tensors {} and {} overlap", w[0].name, w[1].name)));
            }
        }
        let index = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(SafeTensorsFile { bytes, tensors, index, metadata })
    }

    pub fn tensor(&self, name: &str) -> Option<&StTensor> {
        self.index.get(name).map(|i| &self.tensors[*i])
    }

    pub fn bytes(&self) -> &Arc<Bytes> {
        &self.bytes
    }

    pub fn data(&self, t: &StTensor) -> &[u8] {
        &self.bytes.as_slice()[t.start..t.end]
    }
}

/// A checkpoint made of one or more safetensors shards.
pub struct Checkpoint {
    pub shards: Vec<SafeTensorsFile>,
    weight_map: HashMap<String, usize>,
    /// The names that `tensor` has found.
    read: Mutex<HashSet<String>>,
}

impl Checkpoint {
    /// `path` is either a `.safetensors` file or a `model.safetensors.index.json`.
    pub fn open(path: &Path) -> Result<Checkpoint> {
        let is_index = path.extension().map(|e| e == "json").unwrap_or(false);
        if !is_index {
            let f = SafeTensorsFile::open(path)?;
            let weight_map = f.tensors.iter().map(|t| (t.name.clone(), 0)).collect();
            return Ok(Checkpoint { shards: vec![f], weight_map, read: Mutex::default() });
        }
        let dir = path.parent().unwrap_or(Path::new("."));
        // The errors name the file, as a checkpoint has many and only one of them may be bad.
        let in_file =
            |file: &str, e: Error| Error { message: format!("{file}: {}", e.message), detail: format!("{file}: {}", e.detail), ..e };
        let index = path.file_name().unwrap_or_default().to_string_lossy();
        let raw_idx = read_limited(path, MAX_HEADER).map_err(|e| in_file(&index, e))?;
        let idx: Value = serde_json::from_slice(&raw_idx).map_err(|e| in_file(&index, st_err(format!("header json: {e}"))))?;
        let wm = idx.get("weight_map").and_then(Value::as_object).ok_or_else(|| in_file(&index, st_err("no weight_map")))?;
        let mut files: Vec<&str> = Vec::new();
        // An index can name hundreds of thousands of files, too many to search one by one.
        let mut numbers: HashMap<&str, usize> = HashMap::new();
        let mut weight_map = HashMap::new();
        for (name, f) in wm {
            let f = f.as_str().ok_or_else(|| st_err("weight_map value is not a string"))?;
            // `file_name` differs from the text for "." and, on Windows, for a name that starts with a drive like "C:model".
            if f.contains("..") || f.contains('\\') || Path::new(f).file_name() != Some(f.as_ref()) {
                return Err(st_err(format!("shard name {f:?} is not a plain file name")));
            }
            let i = *numbers.entry(f).or_insert_with(|| {
                files.push(f);
                files.len() - 1
            });
            weight_map.insert(name.clone(), i);
        }
        let mut shards = Vec::new();
        for f in &files {
            let p: PathBuf = dir.join(f);
            shards.push(SafeTensorsFile::open(&p).map_err(|e| in_file(f, e))?);
        }
        for (name, i) in &weight_map {
            if shards[*i].tensor(name).is_none() {
                return Err(st_err(format!("tensor {name} listed in index but absent from {}", files[*i])));
            }
        }
        Ok(Checkpoint { shards, weight_map, read: Mutex::default() })
    }

    /// The names that nobody has looked up.
    pub fn unread(&self) -> impl Iterator<Item = &String> {
        let read = self.read.lock().unwrap_or_else(|e| e.into_inner()).clone();
        self.weight_map.keys().filter(move |name| !read.contains(*name))
    }

    pub fn tensor(&self, name: &str) -> Option<(&SafeTensorsFile, &StTensor)> {
        let i = *self.weight_map.get(name)?;
        self.read.lock().unwrap_or_else(|e| e.into_inner()).insert(name.to_string());
        let s = &self.shards[i];
        s.tensor(name).map(|t| (s, t))
    }
}

/// Reads a file up to `max` bytes, returning an error if it exceeds the limit.
pub(crate) fn read_limited(path: &Path, max: u64) -> Result<Vec<u8>> {
    use std::io::Read;
    let file = std::fs::File::open(path)?;
    let mut buf = Vec::new();
    file.take(max.saturating_add(1)).read_to_end(&mut buf)?;
    if buf.len() as u64 > max {
        return Err(st_err(format!("file exceeds {max} bytes")));
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(header: &str, data: &[u8]) -> Vec<u8> {
        let mut v = (header.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(header.as_bytes());
        v.extend_from_slice(data);
        v
    }

    #[test]
    fn parses_valid() {
        let h = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"__metadata__":{"x":"y"}}"#;
        let f = SafeTensorsFile::parse(Bytes::from_vec(build(h, &[0; 8]))).unwrap();
        assert_eq!(f.tensor("a").unwrap().shape, vec![2]);
        assert_eq!(f.metadata["x"], "y");
    }

    #[test]
    fn rejects_bad_extents() {
        let h = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,9]}}"#;
        assert!(SafeTensorsFile::parse(Bytes::from_vec(build(h, &[0; 9]))).is_err());
        let h = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        assert!(SafeTensorsFile::parse(Bytes::from_vec(build(h, &[0; 4]))).is_err());
        assert!(SafeTensorsFile::parse(Bytes::from_vec(vec![255; 16])).is_err());
    }

    #[test]
    fn rejects_overlap() {
        let h = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
        assert!(SafeTensorsFile::parse(Bytes::from_vec(build(h, &[0; 12]))).is_err());
    }

    #[test]
    fn a_bad_file_of_a_checkpoint_is_named() {
        let dir = std::env::temp_dir().join(format!("draggy-named-shard-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let index = dir.join("model.safetensors.index.json");
        let message = || Checkpoint::open(&index).err().map(|e| e.message).unwrap_or_default();
        std::fs::write(&index, "{").unwrap();
        assert!(message().starts_with("model.safetensors.index.json: "), "{}", message());
        std::fs::write(&index, serde_json::json!({ "weight_map": { "a": "part.safetensors" } }).to_string()).unwrap();
        assert!(message().starts_with("part.safetensors: "), "{}", message());
        std::fs::write(dir.join("part.safetensors"), [1, 2, 3]).unwrap();
        assert!(message().starts_with("part.safetensors: "), "{}", message());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_index_of_very_many_files_is_read_at_once() {
        let dir = std::env::temp_dir().join(format!("draggy-many-shards-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let index = dir.join("model.safetensors.index.json");
        let map: serde_json::Map<_, _> = (0..300_000).map(|i| (format!("t{i}"), format!("shard-{i:07}").into())).collect();
        std::fs::write(&index, serde_json::json!({ "weight_map": map }).to_string()).unwrap();
        let start = std::time::Instant::now();
        assert!(Checkpoint::open(&index).is_err());
        assert!(start.elapsed().as_secs() < 10, "{:?}", start.elapsed());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn takes_only_plain_shard_names() {
        let dir = std::env::temp_dir().join(format!("draggy-shards-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let index = dir.join("model.safetensors.index.json");
        let open = |name: &str| {
            std::fs::write(&index, serde_json::json!({ "weight_map": { "a": name } }).to_string()).unwrap();
            Checkpoint::open(&index)
        };
        let h = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        std::fs::write(dir.join("model.safetensors"), build(h, &[0; 8])).unwrap();
        assert!(open("model.safetensors").is_ok());
        let drive: &[&str] = if cfg!(windows) { &["C:", "C:model.safetensors"] } else { &[] };
        for name in ["", ".", "..", "a/model.safetensors", "a\\model.safetensors", "model.safetensors/"].iter().chain(drive) {
            let message = open(name).err().map(|e| e.detail).unwrap_or_default();
            assert!(message.contains("plain file name"), "{name:?}: {message}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn read_limited_rejects_oversized_file() {
        let path = std::env::temp_dir().join(format!("draggy-st-limit-{}.json", std::process::id()));
        std::fs::write(&path, [b'a'; 16]).unwrap();
        assert!(read_limited(&path, 8).is_err());
        assert_eq!(read_limited(&path, 16).unwrap().len(), 16);
        let _ = std::fs::remove_file(&path);
    }
}
