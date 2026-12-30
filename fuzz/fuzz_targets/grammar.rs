#![no_main]
use infer_core::grammar::{Grammar, Matcher, Meter};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut parts = data.splitn(2, |&b| b == 0);
    let Some(src) = parts.next().and_then(|b| std::str::from_utf8(b).ok()) else { return };
    let input = parts.next().unwrap_or(b"");
    let meter = Meter::default();
    if let Ok(g) = Grammar::parse_within(src, &meter) {
        if let Ok(mut m) = Matcher::within(g, meter) {
            let _ = m.allows(input);
            let _ = m.may_end();
        }
    }
});
