#![no_main]
use libfuzzer_sys::fuzz_target;

// The server is part of a binary, so its parser is compiled in here from the same file. This stands in for the one type
// that file takes from the rest of the server.
mod api {
    pub struct Refusal;

    impl Refusal {
        pub fn new(_: u16, _: infer_core::Error) -> Refusal {
            Refusal
        }
    }
}

#[allow(dead_code)]
#[path = "../../crates/infer-cli/src/serve/http.rs"]
mod http;

fuzz_target!(|data: &[u8]| {
    let _ = http::parse_head(data);
});
