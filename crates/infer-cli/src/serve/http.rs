//! The part of HTTP/1.1 a local API needs, on blocking sockets. Each connection carries one request.

use super::api::Refusal;
use infer_core::{Code, Error};
use std::hint::black_box;
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::time::{Duration, Instant};

const MAX_HEAD: usize = 16 << 10;
const MAX_HEADERS: usize = 64;
/// Far more text than any context window holds.
pub const MAX_BODY: usize = 16 << 20;
/// How long a client that has ended its side is left alone, until it gets a sign that shows whether it is still there.
pub const FIRST_SIGN: Duration = Duration::from_secs(1);
/// Programs on the same computer send a head at once, so a silent connection is not kept for long.
const HEAD_TIME: Duration = Duration::from_secs(5);
/// A body has to arrive whole within this time, because others may wait for the room it takes.
const BODY_TIME: Duration = Duration::from_secs(10);
/// How often a connection that waits for data looks whether it has to leave.
const STEP: Duration = Duration::from_millis(100);
/// How long a client may take no data before its connection closes.
const WRITE_TIME: Duration = Duration::from_secs(300);

/// All of a request but its body.
pub struct Head {
    pub method: String,
    pub path: String,
    /// The client reads chunked and interim replies, which HTTP/1.0 does not have.
    pub http11: bool,
    /// Bytes of the body.
    pub length: usize,
    host: Option<String>,
    from_page: bool,
    keys: Vec<Vec<u8>>,
    expects_continue: bool,
    /// The part of the body that came with the head.
    begun: Vec<u8>,
}

impl Head {
    pub fn is(&self, method: &str, path: &str) -> bool {
        self.method == method && self.path == path
    }
}

fn bad(message: &str) -> Refusal {
    Refusal::new(400, Error::new(Code::Invalid, message))
}

fn too_large(message: String) -> Refusal {
    Refusal::new(413, Error::new(Code::Invalid, message))
}

/// Reads the head from the start of `bytes`. `None` when its end has not arrived.
pub fn parse_head(bytes: &[u8]) -> Result<Option<(Head, usize)>, Refusal> {
    let mut headers = [httparse::EMPTY_HEADER; MAX_HEADERS];
    let mut req = httparse::Request::new(&mut headers);
    let size = match req.parse(bytes) {
        Ok(httparse::Status::Complete(n)) => n,
        Ok(httparse::Status::Partial) => return Ok(None),
        Err(httparse::Error::TooManyHeaders) => return Err(Refusal::new(431, Error::new(Code::Invalid, "too many request headers"))),
        Err(_) => return Err(bad("this is not an HTTP request")),
    };
    let target = req.path.unwrap_or_default();
    let mut head = Head {
        method: req.method.unwrap_or_default().to_string(),
        path: target.split('?').next().unwrap_or_default().to_string(),
        http11: req.version == Some(1),
        host: None,
        from_page: false,
        length: 0,
        keys: Vec::new(),
        expects_continue: false,
        begun: Vec::new(),
    };
    let mut length = None;
    for h in req.headers.iter() {
        let value = String::from_utf8_lossy(h.value).trim().to_ascii_lowercase();
        match h.name.to_ascii_lowercase().as_str() {
            "host" if head.host.is_some() => return Err(bad("two Host headers")),
            "host" => head.host = Some(value),
            "origin" => head.from_page = true,
            // Simple requests of a page carry no Origin. "none" is an address that somebody typed.
            "sec-fetch-site" => head.from_page |= value != "none",
            "x-api-key" => head.keys.push(h.value.trim_ascii().to_vec()),
            "authorization" => {
                if let Some((_, key)) = h.value.split_at_checked(7).filter(|(scheme, _)| scheme.eq_ignore_ascii_case(b"bearer ")) {
                    head.keys.push(key.trim_ascii().to_vec());
                }
            }
            "transfer-encoding" => return Err(Refusal::new(411, Error::new(Code::Invalid, "send the body with a Content-Length"))),
            "content-length" => {
                let n = value.bytes().all(|b| b.is_ascii_digit()).then(|| value.parse().ok()).flatten();
                if n.is_none() || length.replace(n).is_some() {
                    return Err(bad("bad Content-Length header"));
                }
                head.length = n.unwrap_or(0);
            }
            // HTTP/1.0 has no interim replies.
            "expect" => head.expects_continue = head.http11 && value == "100-continue",
            _ => {}
        }
    }
    Ok(Some((head, size)))
}

/// Only programs on this computer may ask. A browser names the page's site in Origin, and a page that points its own
/// domain here still names that domain in Host.
fn check_source(head: &Head, address: SocketAddr) -> Result<(), Refusal> {
    let refuse = |m: &str| Err(Refusal::new(403, Error::new(Code::Refused, m)));
    if head.from_page {
        return refuse("requests from web pages are not accepted");
    }
    let host = head.host.as_deref().unwrap_or_default();
    // Clients leave out port 80, which HTTP has on its own.
    let name = host.strip_suffix(&format!(":{}", address.port())).or((address.port() == 80).then_some(host));
    match name {
        Some("127.0.0.1" | "localhost" | "[::1]") => Ok(()),
        // Another loopback address, such as 127.0.0.2.
        Some(name) if format!("{name}:{}", address.port()) == address.to_string() => Ok(()),
        _ => Err(Refusal::new(403, Error::new(Code::Refused, format!("this server only answers on {address}")))),
    }
}

/// Compares all of a key, so that the time it takes does not show how much of a guess is right.
fn same_key(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |other, (a, b)| black_box(other | (a ^ b))) == 0
}

/// Without `keys` everybody may ask. As in llama-server nobody needs one to see whether the server is ready.
fn check_key(head: &Head, keys: &[String]) -> Result<(), Refusal> {
    let known = |given: &Vec<u8>| keys.iter().fold(false, |found, key| found | same_key(given, key.as_bytes()));
    if keys.is_empty() || head.method == "GET" && ["/health", "/v1/health"].contains(&head.path.as_str()) || head.keys.iter().any(known) {
        return Ok(());
    }
    Err(Refusal::new(401, Error::new(Code::Refused, "Invalid API Key")))
}

/// Adds what the client sends next to `into`. It waits until `end` at most, and no longer than the connection may `stay`.
fn more(sock: &mut TcpStream, into: &mut Vec<u8>, part: &mut [u8], end: Instant, stay: &dyn Fn() -> bool) -> io::Result<()> {
    loop {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() || !stay() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        sock.set_read_timeout(Some(left.min(STEP)))?;
        match sock.read(part) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                into.extend_from_slice(&part[..n]);
                return Ok(());
            }
            Err(e) if is_wait(&e) => {}
            Err(e) => return Err(e),
        }
    }
}

/// Whether a read only ended because nothing came for a while.
pub fn is_wait(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::Interrupted | io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock)
}

/// Reads the head of a request and checks who sent it. An I/O error means there is nobody to answer.
pub fn read_head(sock: &mut TcpStream, address: SocketAddr, keys: &[String], stay: &dyn Fn() -> bool) -> io::Result<Result<Head, Refusal>> {
    let end = Instant::now() + HEAD_TIME;
    let mut part = [0; 4096];
    let mut bytes = Vec::new();
    let (mut head, size) = loop {
        more(sock, &mut bytes, &mut part, end, stay)?;
        match parse_head(&bytes[..bytes.len().min(MAX_HEAD)]) {
            Err(e) => return Ok(Err(e)),
            Ok(Some(found)) => break found,
            Ok(None) if bytes.len() >= MAX_HEAD => {
                return Ok(Err(Refusal::new(431, Error::new(Code::Invalid, "the request headers are too large"))))
            }
            Ok(None) => {}
        }
    };
    // The source is checked before the body, so a web page cannot make the server take one in.
    if let Err(e) = check_source(&head, address).and_then(|_| check_key(&head, keys)) {
        return Ok(Err(e));
    }
    // Only a POST has a use for its body. The health check needs no key, so it must not get to fill the memory.
    let most = if head.method == "POST" { MAX_BODY } else { MAX_HEAD };
    if head.length > most {
        return Ok(Err(too_large(format!("the request is larger than {} KiB", most >> 10))));
    }
    head.begun = bytes.split_off(size);
    Ok(Ok(head))
}

/// Reads the body, once there is room for it.
pub fn read_body(sock: &mut TcpStream, head: &mut Head) -> io::Result<Vec<u8>> {
    if head.expects_continue {
        sock.write_all(GO_ON)?;
    }
    let end = Instant::now() + BODY_TIME;
    let mut part = vec![0; 64 << 10];
    // All of it at once, so that it never takes more than the room it was given.
    let mut body = Vec::with_capacity(head.length.max(head.begun.len()));
    body.append(&mut head.begun);
    while body.len() < head.length {
        more(sock, &mut body, &mut part, end, &|| true)?;
    }
    body.truncate(head.length);
    Ok(body)
}

/// An interim reply, which says that the request is all right so far.
///
/// It may only go to a client that asked for it with `Expect`, or that has ended its side. Others can take it for a broken
/// reply and drop the request, as `fetch` of Node.js does. Those never end their side while they wait.
const GO_ON: &[u8] = b"HTTP/1.1 100 Continue\r\n\r\n";

/// A line that clients of a stream skip.
const COMMENT: &str = ":\n\n";

/// Finds out whether a client that has ended its side is still there. One that waits and one that is gone look the same
/// until something is written, so it gets signs, more and more rarely. The second one follows the first closely: a filter
/// on the way, such as that of an antivirus, can take the first and only fail on the one after it.
pub struct Signs {
    next: Instant,
    pause: Duration,
}

impl Signs {
    pub fn new() -> Signs {
        Signs { next: Instant::now() + FIRST_SIGN, pause: FIRST_SIGN }
    }

    /// Before a reply has begun. An error means that the client left.
    pub fn before_reply(&mut self, sock: &mut TcpStream) -> io::Result<()> {
        self.send(sock, GO_ON)
    }

    /// Sends a sign when it is time for one. The answer of a client that is gone to an earlier one shows as an error of the
    /// socket on Linux, but on Windows only when something is read. The client has ended its side, so a read never waits
    /// and there is nothing left that it could take away.
    fn send(&mut self, sock: &mut TcpStream, sign: &[u8]) -> io::Result<()> {
        if let Some(e) = sock.take_error()? {
            return Err(e);
        }
        if let Err(e) = sock.read(&mut [0]) {
            if !is_wait(&e) {
                return Err(e);
            }
        }
        if Instant::now() < self.next {
            return Ok(());
        }
        self.pause = match self.pause {
            FIRST_SIGN => STEP,
            STEP => 2 * FIRST_SIGN,
            pause => (pause * 2).min(30 * FIRST_SIGN),
        };
        self.next = Instant::now() + self.pause;
        sock.write_all(sign)
    }
}

pub fn prepare(sock: &TcpStream) -> io::Result<()> {
    sock.set_nodelay(true)?;
    sock.set_write_timeout(Some(WRITE_TIME))
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        411 => "Length Required",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

const COMMON: &str = "Server: draggy-engine\r\nConnection: close\r\n";

pub fn reply(sock: &mut TcpStream, status: u16, body: &str) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} {}\r\n{COMMON}Content-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n\r\n",
        reason(status),
        body.len()
    );
    // Write the head and 64 KiB slices: a single multi-megabyte HTTP send loses its trailing segment
    // after ~19 s with WSAECONNRESET (10054) under some Windows loopback filter drivers.
    sock.write_all(head.as_bytes())?;
    for part in body.as_bytes().chunks(64 << 10) {
        sock.write_all(part)?;
    }
    Ok(())
}

/// Ends the connection so that a client still sending its request gets the reply first: a socket closed with unread
/// data in it throws away what was written.
pub fn close_after_refusal(sock: &mut TcpStream, stay: &dyn Fn() -> bool) {
    let _ = sock.shutdown(Shutdown::Write);
    let end = Instant::now() + Duration::from_secs(2);
    let (mut part, mut rest) = ([0; 4096], Vec::new());
    while more(sock, &mut rest, &mut part, end, stay).is_ok() {
        rest.clear();
    }
}

/// A reply of server-sent events.
pub struct Events<'a> {
    sock: &'a mut TcpStream,
    chunked: bool,
}

impl<'a> Events<'a> {
    pub fn start(sock: &'a mut TcpStream, chunked: bool) -> io::Result<Events<'a>> {
        let framing = if chunked { "Transfer-Encoding: chunked\r\n" } else { "" };
        let version = if chunked { "1.1" } else { "1.0" };
        let head = format!(
            "HTTP/{version} 200 OK\r\n{COMMON}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n{framing}\r\n"
        );
        sock.write_all(head.as_bytes())?;
        Ok(Events { sock, chunked })
    }

    pub fn send(&mut self, data: &str) -> io::Result<()> {
        self.sock.write_all(self.framed(format!("data: {data}\n\n")).as_bytes())
    }

    /// Sends a comment when it is time for a sign. An error means that the client left.
    pub fn sign(&mut self, signs: &mut Signs) -> io::Result<()> {
        signs.send(self.sock, self.framed(COMMENT.into()).as_bytes())
    }

    fn framed(&self, event: String) -> String {
        if self.chunked {
            format!("{:x}\r\n{event}\r\n", event.len())
        } else {
            event
        }
    }

    pub fn finish(self) -> io::Result<()> {
        if self.chunked {
            self.sock.write_all(b"0\r\n\r\n")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(text: &str) -> Result<Head, u16> {
        parse_head(text.as_bytes()).map(|h| h.expect("a whole head").0).map_err(|r| r.status)
    }

    fn at(address: &str) -> SocketAddr {
        address.parse().unwrap()
    }

    #[test]
    fn reads_a_head() {
        let h = head("POST /tokenize?x=1 HTTP/1.1\r\nHOST: LocalHost:80\r\ncontent-length: 12\r\nExpect: 100-continue\r\n\r\n").unwrap();
        assert_eq!((h.method.as_str(), h.path.as_str(), h.length), ("POST", "/tokenize", 12));
        assert!(h.http11 && h.expects_continue && !h.from_page);
        assert!(check_source(&h, at("127.0.0.1:80")).is_ok());
        assert!(check_source(&h, at("127.0.0.1:81")).is_err());
        assert!(parse_head(b"GET / HTTP/1.1\r\nHost: x").unwrap().is_none());
        assert!(!head("POST / HTTP/1.0\r\nExpect: 100-continue\r\n\r\n").unwrap().expects_continue);
    }

    #[test]
    fn a_client_of_port_80_need_not_name_it() {
        for (host, address, ok) in [
            ("localhost", "127.0.0.1:80", true),
            ("[::1]", "[::1]:80", true),
            ("127.0.0.2", "127.0.0.2:80", true),
            ("localhost:80", "127.0.0.1:80", true),
            ("localhost:81", "127.0.0.1:80", false),
            ("evil.example", "127.0.0.1:80", false),
            ("localhost", "127.0.0.1:81", false),
        ] {
            let h = head(&format!("GET / HTTP/1.1\r\nHost: {host}\r\n\r\n")).unwrap();
            assert_eq!(check_source(&h, at(address)).is_ok(), ok, "{host} {address}");
        }
    }

    #[test]
    fn only_a_post_may_carry_a_large_body() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = listener.local_addr().unwrap();
        // The client announces a body and sends none of it.
        let ask = |method: &str, keys: &[String]| {
            let mut client = TcpStream::connect(address).unwrap();
            write!(client, "{method} /health HTTP/1.1\r\nHost: {address}\r\nContent-Length: {}\r\n\r\n", MAX_HEAD + 1).unwrap();
            client.shutdown(Shutdown::Write).unwrap();
            let mut sock = listener.accept().unwrap().0;
            let head = read_head(&mut sock, address, keys, &|| true).unwrap();
            head.map(|mut h| read_body(&mut sock, &mut h)).map_err(|refusal| refusal.status)
        };
        assert_eq!(ask("GET", &["secret".into()]).err(), Some(413));
        // The server waits for the body of a POST, which never comes.
        assert!(ask("POST", &[]).unwrap().is_err());
    }

    #[test]
    fn refuses_bodies_of_unclear_length() {
        for (line, status) in [
            ("Content-Length: 1\r\nContent-Length: 1", 400),
            ("Content-Length: +1", 400),
            ("Content-Length: ", 400),
            ("Content-Length: 99999999999999999999999", 400),
            ("Transfer-Encoding: chunked", 411),
            ("Host: a\r\nHost: b", 400),
        ] {
            assert_eq!(head(&format!("POST / HTTP/1.1\r\n{line}\r\n\r\n")).err(), Some(status), "{line}");
        }
    }

    #[test]
    fn a_client_has_to_know_a_key() {
        let keys = ["Secret-1".to_string(), "two".to_string()];
        for (lines, ok) in [
            ("Authorization: Bearer Secret-1", true),
            ("authorization: bearer  two ", true),
            ("X-Api-Key: two", true),
            ("X: y", false),
            ("Authorization: Secret-1", false),
            ("Authorization: Bearer", false),
            ("Authorization: Bearer ", false),
            ("Authorization: Bearer secret-1", false),
            ("Authorization: Bearer Secret-2", false),
            ("Authorization: Bearer Secret-1x", false),
            ("Authorization: Basic Secret-1", false),
            ("X-Api-Key: tw", false),
        ] {
            let of = |method: &str, path: &str| head(&format!("{method} {path} HTTP/1.1\r\n{lines}\r\n\r\n")).unwrap();
            assert_eq!(check_key(&of("GET", "/props"), &keys).is_ok(), ok, "{lines}");
            assert!(check_key(&of("GET", "/props"), &[]).is_ok());
            assert!(check_key(&of("GET", "/health"), &keys).is_ok());
            assert_eq!(check_key(&of("POST", "/health"), &keys).is_ok(), ok, "{lines}");
        }
    }

    /// Each system shows it in another way, so what this finds on one says nothing about the others.
    #[test]
    fn the_first_sign_is_enough_to_see_that_a_client_left() {
        let door = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let client = TcpStream::connect(door.local_addr().unwrap()).unwrap();
        let mut sock = door.accept().unwrap().0;
        drop(client);
        assert_eq!(sock.read(&mut [0]).unwrap(), 0);
        let mut signs = Signs::new();
        while signs.before_reply(&mut sock).is_ok() {
            std::thread::sleep(Duration::from_millis(5));
        }
        // Each sign doubles the pause.
        assert_eq!(signs.pause, STEP, "only a later sign showed it");
    }

    #[test]
    fn the_second_sign_follows_the_first_closely() {
        let door = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let mut client = TcpStream::connect(door.local_addr().unwrap()).unwrap();
        let mut sock = door.accept().unwrap().0;
        client.shutdown(Shutdown::Write).unwrap();
        assert_eq!(sock.read(&mut [0]).unwrap(), 0);
        let mut signs = Signs::new();
        let start = Instant::now();
        while start.elapsed() < FIRST_SIGN + FIRST_SIGN / 2 {
            signs.before_reply(&mut sock).unwrap();
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(sock);
        let mut sent = Vec::new();
        client.read_to_end(&mut sent).unwrap();
        assert_eq!(sent, [GO_ON, GO_ON].concat());
    }

    #[test]
    fn a_connection_that_has_to_leave_does_not_wait() {
        let door = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = door.local_addr().unwrap();
        let _silent = TcpStream::connect(address).unwrap();
        let (mut sock, asked) = (door.accept().unwrap().0, Instant::now());
        assert!(read_head(&mut sock, address, &[], &|| false).is_err());
        assert!(asked.elapsed() < HEAD_TIME);
    }

    #[test]
    fn only_this_computer_may_ask() {
        for (lines, ok) in [
            ("Host: 127.0.0.1:9", true),
            ("Host: [::1]:9", true),
            ("Host: 127.0.0.1", false),
            ("Host: evil.example:9", false),
            ("Host: 127.0.0.1.evil.example:9", false),
            ("X: y", false),
            ("Host: 127.0.0.1:9\r\nOrigin: http://127.0.0.1:9", false),
            ("Host: 127.0.0.1:9\r\nOrigin: null", false),
            ("Host: 127.0.0.1:9\r\nSec-Fetch-Site: cross-site", false),
            ("Host: 127.0.0.1:9\r\nsec-fetch-site: same-site", false),
            ("Host: 127.0.0.1:9\r\nSec-Fetch-Site: same-origin", false),
            ("Host: 127.0.0.1:9\r\nSec-Fetch-Site: none", true),
        ] {
            let h = head(&format!("GET / HTTP/1.1\r\n{lines}\r\n\r\n")).unwrap();
            assert_eq!(check_source(&h, at("127.0.0.1:9")).is_ok(), ok, "{lines}");
        }
        let other = head("GET / HTTP/1.1\r\nHost: 127.0.0.2:9\r\n\r\n").unwrap();
        assert!(check_source(&other, at("127.0.0.2:9")).is_ok());
        assert!(check_source(&other, at("127.0.0.1:9")).is_err());
    }

    #[test]
    fn a_status_line_names_its_own_status() {
        // What a server says when it is asked for what it was not started to do.
        assert_eq!(reason(501), "Not Implemented");
        assert_eq!(reason(500), "Internal Server Error");
    }
}
