#![no_main]
use libfuzzer_sys::fuzz_target;

const MAX_HEAD: usize = 16 << 10;
const MAX_HEADERS: usize = 64;

fuzz_target!(|data: &[u8]| {
    let slice = &data[..data.len().min(MAX_HEAD)];
    let mut headers = [httparse::EMPTY_HEADER; MAX_HEADERS];
    let mut req = httparse::Request::new(&mut headers);
    if let Ok(httparse::Status::Complete(size)) = req.parse(slice) {
        let _ = req.method;
        let _ = req.path.map(|p| p.split('?').next());
        let _ = req.version;
        let mut length: Option<usize> = None;
        for h in req.headers.iter() {
            let value = String::from_utf8_lossy(h.value).trim().to_ascii_lowercase();
            match h.name.to_ascii_lowercase().as_str() {
                "host" | "origin" | "sec-fetch-site" => {
                    let _ = value.as_bytes();
                }
                "x-api-key" => {
                    let _ = h.value.trim_ascii();
                }
                "authorization" => {
                    let _ = h.value.split_at_checked(7).filter(|(scheme, _)| scheme.eq_ignore_ascii_case(b"bearer "));
                }
                "content-length" => {
                    let n = value.bytes().all(|b| b.is_ascii_digit()).then(|| value.parse().ok()).flatten();
                    if let Some(n) = n {
                        if length.replace(n).is_some() {
                            return;
                        }
                    }
                }
                "transfer-encoding" => return,
                _ => {}
            }
        }
        let _ = slice.get(size..);
    }
});
