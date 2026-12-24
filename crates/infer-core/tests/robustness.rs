//! Mutation tests: corrupted model files must produce errors, never panics,
//! huge allocations or out-of-range reads.

use infer_core::gguf::Gguf;
use infer_core::mmap::Bytes;
use infer_core::safetensors::SafeTensorsFile;

fn gguf_string(v: &mut Vec<u8>, s: &str) {
    v.extend((s.len() as u64).to_le_bytes());
    v.extend(s.as_bytes());
}

/// Smallest useful GGUF: two metadata keys and one F32 tensor of 8 elements.
fn sample_gguf() -> Vec<u8> {
    let mut v = b"GGUF".to_vec();
    v.extend(3u32.to_le_bytes());
    v.extend(1u64.to_le_bytes());
    v.extend(2u64.to_le_bytes());
    gguf_string(&mut v, "general.architecture");
    v.extend(8u32.to_le_bytes());
    gguf_string(&mut v, "llama");
    gguf_string(&mut v, "general.alignment");
    v.extend(4u32.to_le_bytes());
    v.extend(32u32.to_le_bytes());
    gguf_string(&mut v, "w");
    v.extend(1u32.to_le_bytes());
    v.extend(8u64.to_le_bytes());
    v.extend(0u32.to_le_bytes());
    v.extend(0u64.to_le_bytes());
    while v.len() % 32 != 0 {
        v.push(0);
    }
    v.extend([0u8; 32]);
    v
}

fn sample_safetensors() -> Vec<u8> {
    let h = r#"{"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"__metadata__":{"k":"v"}}"#;
    let mut v = (h.len() as u64).to_le_bytes().to_vec();
    v.extend(h.as_bytes());
    v.extend([0u8; 16]);
    v
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn mutate(src: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut b = src.to_vec();
    match rng.next() % 4 {
        0 => {
            for _ in 0..1 + rng.next() % 4 {
                let i = (rng.next() as usize) % b.len();
                b[i] = rng.next() as u8;
            }
        }
        1 => {
            let n = (rng.next() as usize) % b.len();
            b.truncate(n);
        }
        2 => {
            // blow up a length-like field
            let i = (rng.next() as usize) % b.len().saturating_sub(8).max(1);
            for k in 0..8.min(b.len() - i) {
                b[i + k] = 0xFF;
            }
        }
        _ => {
            let i = (rng.next() as usize) % b.len();
            b[i] ^= 1 << (rng.next() % 8);
        }
    }
    b
}

#[test]
fn samples_are_valid() {
    let g = Gguf::parse(Bytes::from_vec(sample_gguf())).unwrap();
    assert_eq!(g.get_str("general.architecture"), Some("llama"));
    assert_eq!(g.tensors.len(), 1);
    SafeTensorsFile::parse(Bytes::from_vec(sample_safetensors())).unwrap();
}

#[test]
fn mutated_gguf_never_panics() {
    let src = sample_gguf();
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    for _ in 0..20000 {
        let m = mutate(&src, &mut rng);
        if let Ok(g) = Gguf::parse(Bytes::from_vec(m)) {
            for t in &g.tensors {
                let r = g.tensor_range(t);
                assert!(r.end <= g.bytes(t).len(), "tensor extent outside file");
                let _ = g.tensor_data(t);
            }
        }
    }
}

#[test]
fn mutated_safetensors_never_panics() {
    let src = sample_safetensors();
    let mut rng = Rng(0xDEAD_BEEF_CAFE_F00D);
    for _ in 0..20000 {
        let m = mutate(&src, &mut rng);
        if let Ok(f) = SafeTensorsFile::parse(Bytes::from_vec(m)) {
            for t in &f.tensors {
                let _ = f.data(t);
            }
        }
    }
}

#[test]
fn rejects_non_gguf() {
    assert!(Gguf::parse(Bytes::from_vec(b"not a model at all".to_vec())).is_err());
    assert!(Gguf::parse(Bytes::from_vec(Vec::new())).is_err());
}
