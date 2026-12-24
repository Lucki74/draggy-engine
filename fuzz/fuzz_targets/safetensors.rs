#![no_main]
use infer_core::mmap::Bytes;
use infer_core::safetensors::SafeTensorsFile;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(f) = SafeTensorsFile::parse(Bytes::from_vec(data.to_vec())) {
        for t in &f.tensors {
            let _ = f.data(t);
        }
    }
});
