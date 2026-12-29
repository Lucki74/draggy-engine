#![no_main]
use infer_core::gguf::Gguf;
use infer_core::mmap::Bytes;
use infer_core::tokenizer::{Detok, Tokenizer};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(g) = Gguf::parse(Bytes::from_vec(data.to_vec())) {
        if let Ok(tk) = Tokenizer::from_gguf(&g) {
            let ids = tk.encode("hello world €", true, true);
            let _ = tk.decode(&ids, true);
            let mut detok = Detok::new();
            for id in ids {
                let _ = detok.push(&tk, id, false);
            }
            let _ = detok.flush();
        }
    }
});
