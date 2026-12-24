#![no_main]
use infer_core::gguf::Gguf;
use infer_core::mmap::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(g) = Gguf::parse(Bytes::from_vec(data.to_vec())) {
        for t in &g.tensors {
            let _ = g.tensor_data(t);
        }
    }
});
