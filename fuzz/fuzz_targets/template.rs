#![no_main]
use infer_core::template::{ChatTemplate, Message};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|src: &str| {
    if let Ok(t) = ChatTemplate::new(src, "<s>", "</s>") {
        let _ = t.render(&[Message::new("user", "hi")], true, None);
    }
});
