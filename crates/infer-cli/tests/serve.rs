//! Starts the real `serve` command on a free port with a tiny model and talks to it over plain sockets.

mod embeddings;
mod tiny;

use serde_json::{json, Value};
use std::cell::RefCell;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tiny::{model_and_numbers, model_file, model_with, model_with_all, ASKS, CALLS, COIN, LONG, TEMPLATE, WIDE};

/// A folder of its own for the model and the program's data, removed at the end.
struct Dir(PathBuf);

impl Dir {
    fn new() -> Dir {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let name = format!("draggy-engine-serve-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        Dir(dir)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Server {
    child: Child,
    host: String,
    port: u16,
    /// What the server wrote to stderr.
    log: Arc<Mutex<String>>,
    _dir: Dir,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn command(model: &std::path::Path, args: &[&str]) -> Command {
    command_with_layers(model, "0", args)
}

fn command_with_layers(model: &std::path::Path, ngl: &str, args: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_draggy-engine"));
    c.arg("serve").arg("-m").arg(model).args(["-ngl", ngl, "-t", "2"]).args(args).stdin(Stdio::null()).stdout(Stdio::null());
    c.stderr(Stdio::piped()).env("DRAGGY_ENGINE_HOME", model.with_file_name("home")).env_remove("LLAMA_API_KEY");
    c
}

impl Server {
    /// The arguments are the ones Draggy passes to llama-server.
    fn start(ctx: usize) -> Server {
        Server::start_with(ctx, "127.0.0.1", |c| c)
    }

    fn start_with(ctx: usize, host: &str, change: impl FnOnce(Command) -> Command) -> Server {
        Server::start_model(ctx, &model_file(), host, change)
    }

    fn start_model(ctx: usize, file: &[u8], host: &str, change: impl FnOnce(Command) -> Command) -> Server {
        let dir = Dir::new();
        let model = dir.0.join("tiny.gguf");
        std::fs::write(&model, file).unwrap();
        let ctx = ctx.to_string();
        let args = ["--port", "0", "--host", host, "-c", &ctx, "-ctk", "q8_0", "-ctv", "q8_0", "--parallel", "1", "-b", "512"];
        let more = ["-ub", "512", "-tb", "2", "--cache-reuse", "256", "--jinja", "--min-p", "0"];
        let mut child = change(command(&model, &[&args[..], &more[..]].concat())).spawn().unwrap();
        let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
        let log = Arc::new(Mutex::new(String::new()));
        let mut port = None;
        for line in lines.by_ref() {
            let line = line.unwrap();
            log.lock().unwrap().push_str(&(line.clone() + "\n"));
            if let Some((_, p)) = line.split_once(&format!("http://{host}:")) {
                port = p.trim().parse().ok();
                break;
            }
        }
        let into = log.clone();
        std::thread::spawn(move || {
            for line in lines.map_while(Result::ok) {
                into.lock().unwrap().push_str(&(line + "\n"));
            }
        });
        let port = port.unwrap_or_else(|| panic!("the server did not start: {}", log.lock().unwrap()));
        let s = Server { child, host: host.into(), port, log, _dir: dir };
        s.until("ready", || s.get("/health").0 == 200);
        s
    }

    fn until(&self, what: &str, done: impl Fn() -> bool) {
        let start = Instant::now();
        while !done() {
            assert!(start.elapsed() < Duration::from_secs(60), "not {what} in time: {}", self.log());
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn log(&self) -> String {
        self.log.lock().unwrap().clone()
    }

    fn send(&self, bytes: &[u8]) -> TcpStream {
        let mut s = TcpStream::connect((self.host.as_str(), self.port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        // A refused request may not be read to its end.
        let _ = s.write_all(bytes);
        s
    }

    fn open(&self, method: &str, path: &str, body: &str) -> TcpStream {
        let head = format!("{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nContent-Length: {}\r\n\r\n", self.host, self.port, body.len());
        self.send((head + body).as_bytes())
    }

    fn get(&self, path: &str) -> (u16, Value) {
        reply(self.open("GET", path, ""))
    }

    fn post(&self, path: &str, body: Value) -> (u16, Value) {
        reply(self.open("POST", path, &body.to_string()))
    }

    fn open_chat(&self, word: &str, more: Value) -> TcpStream {
        self.open("POST", "/v1/chat/completions", &chat_body(word, more).to_string())
    }

    fn chat(&self, word: &str, more: Value) -> (u16, Value) {
        reply(self.open_chat(word, more))
    }

    fn stream(&self, word: &str, mut more: Value) -> Vec<Value> {
        more["stream"] = json!(true);
        events(self.open_chat(word, more))
    }
}

fn chat_body(word: &str, more: Value) -> Value {
    let mut body = json!({ "messages": [{ "role": "user", "content": word }], "temperature": 0 });
    body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    body
}

/// An interim reply.
const GO_ON: &[u8] = b"HTTP/1.1 100 Continue\r\n\r\n";

/// Status, head and body of a reply whose connection the server closes.
fn read_all(mut s: TcpStream) -> (u16, String, Vec<u8>) {
    let mut all = Vec::new();
    let _ = s.read_to_end(&mut all);
    while let Some(rest) = all.strip_prefix(GO_ON) {
        all = rest.to_vec();
    }
    let at = all.windows(4).position(|w| w == b"\r\n\r\n").unwrap_or_else(|| panic!("no reply: {:?}", String::from_utf8_lossy(&all)));
    let head = String::from_utf8(all[..at].to_vec()).unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    (status, head, all[at + 4..].to_vec())
}

fn reply(s: TcpStream) -> (u16, Value) {
    let (status, head, body) = read_all(s);
    assert!(head.contains("Content-Type: application/json"), "{head}");
    assert!(head.contains(&format!("Content-Length: {}", body.len())), "{head}");
    (status, serde_json::from_slice(&body).unwrap())
}

/// Takes the chunks apart, as strictly as an HTTP client.
fn dechunk(mut body: &[u8]) -> String {
    let mut out = Vec::new();
    loop {
        let at = body.windows(2).position(|w| w == b"\r\n").expect("a chunk size");
        let size = usize::from_str_radix(std::str::from_utf8(&body[..at]).unwrap(), 16).unwrap();
        let (chunk, rest) = body[at + 2..].split_at(size);
        out.extend(chunk);
        body = rest.strip_prefix(b"\r\n").expect("a line break after the chunk");
        if size == 0 {
            assert!(body.is_empty());
            return String::from_utf8(out).unwrap();
        }
    }
}

/// The events of a stream that ended with `[DONE]`.
fn events(s: TcpStream) -> Vec<Value> {
    let (status, head, body) = read_all(s);
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
    assert!(head.contains("Content-Type: text/event-stream"), "{head}");
    let body = dechunk(&body);
    let mut events: Vec<&str> = body.split_terminator("\n\n").map(|e| e.strip_prefix("data: ").unwrap()).collect();
    assert_eq!(events.pop(), Some("[DONE]"));
    events.into_iter().map(|e| serde_json::from_str(e).unwrap()).collect()
}

/// The pieces of one field of the deltas.
fn pieces<'a>(events: &'a [Value], field: &str) -> Vec<&'a str> {
    events.iter().filter_map(|e| e["choices"][0]["delta"][field].as_str()).collect()
}

fn content(v: &Value) -> &str {
    v["choices"][0]["message"]["content"].as_str().unwrap_or_else(|| panic!("{v}"))
}

/// Reads until the reply has begun, and leaves the rest.
fn wait_for_text(s: &mut TcpStream) {
    let mut seen = Vec::new();
    let mut part = [0; 512];
    while !String::from_utf8_lossy(&seen).contains("\"content\":\"la") {
        let n = s.read(&mut part).unwrap();
        assert!(n > 0, "the stream ended: {}", String::from_utf8_lossy(&seen));
        seen.extend(&part[..n]);
    }
}

fn refused(r: (u16, Value), status: u16, code: &str) -> String {
    assert_eq!((r.0, r.1["error"]["engine_code"].as_str()), (status, Some(code)), "{}", r.1);
    assert_eq!(r.1["error"]["code"], status);
    r.1["error"]["message"].as_str().unwrap().to_string()
}

#[test]
fn describes_the_model_and_counts_tokens() {
    let s = Server::start(2048);
    assert_eq!(s.get("/health"), (200, json!({ "status": "ok" })));
    let (_, props) = s.get("/props");
    assert_eq!(props["default_generation_settings"]["n_ctx"], 2048);
    assert_eq!(props["default_generation_settings"]["params"]["min_p"], 0.0);
    let (_, models) = s.get("/v1/models");
    assert!(models["data"][0]["id"].as_str().unwrap().ends_with("tiny.gguf"));
    let count = |body| s.post("/tokenize", body).1["tokens"].as_array().unwrap().len();
    assert_eq!(count(json!({ "model": "x", "content": "abc" })), 3);
    assert_eq!(count(json!({ "content": "" })), 0);
    assert_eq!(count(json!({ "content": "abc", "add_special": true })), 4);
    assert_eq!(count(json!({ "content": "", "add_special": true })), 1, "the start token");
    assert_eq!(count(json!({ "add_special": true })), 0);
    let (_, prompt) = s.post("/apply-template", json!({ "messages": [{ "role": "user", "content": "say hello" }] }));
    assert_eq!(prompt, json!({ "prompt": "user: say hello\n<|hello|>" }));
    // Draggy follows the load over HTTP/1.0, where the end of the connection ends the feed.
    let request = format!("GET /models/sse HTTP/1.0\r\nHost: 127.0.0.1:{}\r\n\r\n", s.port);
    let (_, head, feed) = read_all(s.send(request.as_bytes()));
    assert!(!head.contains("chunked"), "{head}");
    let feed = String::from_utf8(feed).unwrap();
    let event: Value = serde_json::from_str(feed.trim().strip_prefix("data: ").unwrap()).unwrap();
    assert_eq!(event["data"]["status"], "loaded");
}

#[test]
fn streams_a_reply() {
    let s = Server::start(2048);
    let ev = s.stream("say hello", json!({ "stream_options": { "include_usage": true }, "return_progress": true }));
    let progress: Vec<_> = ev.iter().filter_map(|e| e.get("prompt_progress")).collect();
    let total = progress[0]["total"].as_u64().unwrap();
    assert_eq!(progress[0]["processed"], 0);
    assert_eq!(progress.last().unwrap()["processed"], total);
    let ev = &ev[progress.len()..];
    assert_eq!(ev[0]["choices"][0]["delta"], json!({ "role": "assistant", "content": null }));
    assert_eq!(pieces(ev, "content"), ["Hel", "lo", " wor", "ld"]);
    let [.., finish, usage] = ev else { panic!("too few events") };
    assert_eq!(finish["choices"][0], json!({ "index": 0, "delta": {}, "finish_reason": "stop" }));
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["prompt_tokens"], total);
    // The end of text counts, as in llama-server.
    assert_eq!(usage["usage"]["completion_tokens"], 5);
    assert_eq!(usage["usage"]["total_tokens"], total + 5);
    assert_eq!(usage["timings"]["prompt_n"], total);
    assert_eq!(usage["timings"]["predicted_n"], 5);
    assert!(usage["timings"]["predicted_per_second"].as_f64().unwrap() > 0.0);
    assert!(ev.iter().all(|e| e["id"] == ev[0]["id"] && e["object"] == "chat.completion.chunk"));

    // Without the request for usage the timings are in the last event.
    let ev = s.stream("hello", json!({}));
    assert_eq!(ev.last().unwrap()["choices"][0]["finish_reason"], "stop");
    assert_eq!(ev.last().unwrap()["timings"]["predicted_n"], 5);
    // A character of three tokens arrives in one piece.
    assert_eq!(pieces(&s.stream("euro", json!({})), "content"), ["€", "5"]);

    let (_, whole) = s.chat("hello", json!({}));
    assert_eq!(whole["choices"][0]["message"], json!({ "role": "assistant", "content": "Hello world" }));
    assert_eq!(whole["choices"][0]["finish_reason"], "stop");
    assert_eq!(whole["usage"]["completion_tokens"], 5);
    let (_, raw) = s.post("/v1/completions", json!({ "prompt": "<|hello|>", "temperature": 0 }));
    assert_eq!((raw["object"].as_str(), raw["choices"][0]["text"].as_str()), (Some("text_completion"), Some("Hello world")));
}

#[test]
fn guessing_ahead_changes_no_reply() {
    let replies = |draft: &str| {
        let s = Server::start_with(256, "127.0.0.1", |mut c| {
            c.args(["--draft", draft]);
            c
        });
        // The second request reads what the first one left in the cache.
        ["the hen in the tin the hen in the tin", "the hen in the tin"].map(|word| {
            let (status, v) = s.chat(word, json!({"temperature": 0, "max_tokens": 40}));
            assert_eq!(status, 200, "{v}");
            (v["choices"][0].clone(), v["usage"]["completion_tokens"].clone())
        })
    };
    assert_eq!(replies("0"), replies("8"));
}

#[test]
fn a_draft_setting_that_is_no_number_is_ignored() {
    for setting in ["", "many", "-1", "8"] {
        let s = Server::start_with(256, "127.0.0.1", |mut c| {
            c.env("DRAGGY_DRAFT", setting);
            c
        });
        assert_eq!(content(&s.chat("hello", json!({})).1), "Hello world", "{setting}");
    }
}

#[test]
fn limits_and_stop_strings_end_a_reply() {
    let s = Server::start(256);
    let end = |more| {
        let (_, v) = s.chat("hello", more);
        (content(&v).to_string(), v["choices"][0]["finish_reason"].as_str().unwrap().to_string())
    };
    let is = |text: &str, reason: &str| (text.to_string(), reason.to_string());
    // No tokens at all only reads the prompt into the cache.
    assert_eq!(end(json!({ "max_tokens": 0 })), is("", "length"));
    assert_eq!(end(json!({ "max_tokens": 2 })), is("Hello", "length"));
    assert_eq!(end(json!({ "max_completion_tokens": 1, "max_tokens": 3 })), is("Hel", "length"));
    assert_eq!(end(json!({ "stop": "o w" })), is("Hell", "stop"));
    assert_eq!(end(json!({ "stop": ["never", "rld"] })), is("Hello wo", "stop"));
    // A stop string that only begins is part of the reply.
    assert_eq!(end(json!({ "stop": ["ld!"] })), is("Hello world", "stop"));
    assert_eq!(pieces(&s.stream("hello", json!({ "stop": ["o w"] })), "content").concat(), "Hell");

    let (_, v) = s.chat("loop", json!({}));
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["total_tokens"], 256, "the reply fills the context");
}

#[test]
fn separates_reasoning_from_the_answer() {
    let s = Server::start(2048);
    let ev = s.stream("think", json!({}));
    assert_eq!(pieces(&ev, "reasoning_content").concat(), "Hm ok");
    assert_eq!(pieces(&ev, "content").concat(), "Yes sir");
    let (_, v) = s.chat("think", json!({ "thinking_budget_tokens": 1 }));
    assert_eq!(v["choices"][0]["message"], json!({ "role": "assistant", "content": "Yes sir", "reasoning_content": "Hm" }));
    // With thinking off the template closes the block. The blank line after it is not part of the answer.
    let (_, v) = s.chat("think", json!({ "chat_template_kwargs": { "enable_thinking": false } }));
    assert_eq!(v["choices"][0]["message"], json!({ "role": "assistant", "content": "Yes sir" }));
}

#[test]
fn continues_a_reply_that_the_client_began() {
    let s = Server::start(2048);
    let ask = |last: Value| json!({ "messages": [{ "role": "user", "content": "x" }, last], "temperature": 0, "max_tokens": 1 });
    let prompt = |last: Value| s.post("/apply-template", ask(last)).1["prompt"].as_str().unwrap().to_string();
    let start = "user: x\n";
    // As in llama-server the reply starts with a reasoning block, also an empty one.
    let answer = json!({ "role": "assistant", "content": "Answer:\n" });
    assert_eq!(prompt(answer), format!("{start}<|x|><think></think>Answer:\n"));
    let both = json!({ "role": "assistant", "content": "So", "reasoning_content": "hm" });
    assert_eq!(prompt(both), format!("{start}<|x|><think>hm</think>So"));
    assert_eq!(prompt(json!({ "role": "assistant", "content": "" })), start);
    let (_, v) = s.post("/v1/chat/completions", ask(json!({ "role": "assistant", "content": "Go <|hello|>" })));
    assert_eq!(content(&v), "Go <|hello|>Hel");
}

#[test]
fn a_continued_reply_is_spaced_as_the_template_spaces_earlier_ones() {
    let template = "{% for m in messages %}[{{ m.role }}]{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>\
        {% endif %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}";
    let s = Server::start_model(256, &model_with(template), "127.0.0.1", |c| c);
    let prompt = |last: Value| {
        let body = json!({ "messages": [{ "role": "user", "content": "x" }, last] });
        s.post("/apply-template", body).1["prompt"].as_str().unwrap().to_string()
    };
    let answer = json!({ "role": "assistant", "content": "A" });
    assert_eq!(prompt(answer), "[user]x[assistant]<think></think>A");
    let both = json!({ "role": "assistant", "content": "A", "reasoning_content": "hm" });
    assert_eq!(prompt(both), "[user]x[assistant]<think>hm</think>A");
}

#[test]
fn keeps_what_two_turns_share() {
    let s = Server::start(2048);
    let ask = |messages: Value, more: Value| {
        let mut body = json!({ "messages": messages, "temperature": 0 });
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let (_, v) = s.post("/v1/chat/completions", body);
        let n = |k: &str| v["usage"][k].as_u64().unwrap();
        (
            n("prompt_tokens"),
            v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap(),
            v["timings"]["prompt_n"].as_u64().unwrap(),
        )
    };
    let first = json!({ "role": "user", "content": "say hello" });
    let (total, cached, read) = ask(json!([first]), json!({}));
    assert_eq!((cached, read), (0, total));
    let turns = json!([first, { "role": "assistant", "content": "Hello world" }, { "role": "user", "content": "hello" }]);
    let (more, cached, read) = ask(turns.clone(), json!({}));
    // All of the first prompt but the token that asked for its reply.
    assert_eq!((cached, read), (total - 1, more - cached));
    let (again, cached, _) = ask(turns.clone(), json!({}));
    assert_eq!((again, cached), (more, more - 1));
    assert_eq!(ask(turns, json!({ "cache_prompt": false })).1, 0);
}

#[test]
fn runs_without_a_subcommand_and_logs_what_draggy_reads() {
    let s = Server::start_with(2048, "127.0.0.1", |serve| {
        let mut bare = Command::new(serve.get_program());
        bare.args(serve.get_args().skip(1)).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
        bare.envs(serve.get_envs().filter_map(|(name, value)| Some((name, value?))));
        bare
    });
    s.chat("hello", json!({}));
    s.chat("hello", json!({}));
    s.until("logged", || s.log().matches("generated 5 tokens").count() == 2);
    let log = s.log();
    for line in [
        "srv    load_model: loading model '",
        "srv    load_model: model loaded in ",
        "slot get_availabl: selected slot by LRU\n",
        "slot get_availabl: selected slot by LCP similarity, f_sim_best = 1.000, f_keep = 0.",
        "slot print_timing: prompt eval time = ",
        // The second time only the last token of the prompt is read again.
        " ms / 1 tokens\n",
    ] {
        assert!(log.contains(line), "{line:?}: {log}");
    }
    // Nothing went to a GPU.
    assert!(!log.contains("offloaded"), "{log}");
}

#[test]
fn a_request_in_between_leaves_a_chat_in_the_cache() {
    let s = Server::start(2048);
    let cached = |role: &str, text: &str| {
        let body = json!({ "messages": [{ "role": role, "content": text }], "temperature": 0, "max_tokens": 1 });
        let (_, v) = s.post("/v1/chat/completions", body);
        let n = |v: &Value| v.as_u64().unwrap();
        (n(&v["usage"]["prompt_tokens"]), n(&v["usage"]["prompt_tokens_details"]["cached_tokens"]))
    };
    let chat = "say hello ".repeat(20);
    let (total, first) = cached("user", &chat);
    assert_eq!(first, 0);
    cached("system", &"coin ".repeat(20));
    assert_eq!(cached("user", &chat), (total, total - 1));
}

// Draggy puts the user's extra llama-server arguments after its own, and llama-server lets the last of two win.
#[test]
fn takes_the_extra_arguments_that_llama_server_takes() {
    let s = Server::start_with(256, "127.0.0.1", |mut c| {
        c.args(["--jinja", "-b", "1024", "--min-p", "0.5"]);
        c.args(["-fa", "on", "--flash-attn", "--mmap", "--no-mmap", "--mlock", "--warmup", "--no-warmup", "--no-webui"]);
        c.args(["-cb", "--cont-batching", "-nocb", "--no-cont-batching", "--cache-ram", "0", "-v", "--verbose"]);
        c.args(["--temp", "0.5", "--top-k", "7", "--top-p", "0.25", "--repeat-penalty", "1.5"]);
        c
    });
    let params = s.get("/props").1["default_generation_settings"]["params"].clone();
    for (name, value) in [("min_p", 0.5), ("temperature", 0.5), ("top_k", 7.0), ("top_p", 0.25), ("repeat_penalty", 1.5)] {
        assert_eq!(params[name].as_f64(), Some(value), "{name}: {params}");
    }

    let s = Server::start_with(2048, "127.0.0.1", |mut c| {
        c.args(["--temperature", "1", "-s", "3"]);
        c
    });
    let tosses: Vec<String> = (0..20).map(|_| content(&s.chat("coin", json!({})).1).to_string()).collect();
    assert!(tosses.iter().all(|t| t == &tosses[0]), "one seed, one reply: {tosses:?}");
}

#[test]
fn template_arguments_from_the_command_line_hold_until_a_request_says_otherwise() {
    let template = "{{ tone }} {% if enable_thinking %}think{% else %}plain{% endif %}";
    let s = Server::start_model(256, &model_with(template), "127.0.0.1", |mut c| {
        c.args(["--chat-template-kwargs", r#"{"tone":"calm","enable_thinking":true}"#]);
        c
    });
    let prompt = |mut more: Value| {
        more["messages"] = json!([{ "role": "user", "content": "hi" }]);
        s.post("/apply-template", more).1["prompt"].as_str().unwrap().to_string()
    };
    assert_eq!(prompt(json!({})), "calm think");
    assert_eq!(prompt(json!({ "chat_template_kwargs": { "tone": "loud" } })), "loud think");
    assert_eq!(prompt(json!({ "chat_template_kwargs": { "enable_thinking": false } })), "calm plain");
    assert_eq!(prompt(json!({ "reasoning_effort": "none" })), "calm plain");
}

#[test]
fn values_that_no_request_could_send_are_refused_at_the_start() {
    let dir = Dir::new();
    let model = dir.0.join("tiny.gguf");
    std::fs::write(&model, model_file()).unwrap();
    for args in [["--repeat-penalty", "0"], ["--temp", "nan"], ["--chat-template-kwargs", "[1]"]] {
        let out = command(&model, &args).output().unwrap();
        let said = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && said.contains(&format!("invalid value '{}'", args[1])), "{args:?}: {said}");
    }
}

#[test]
fn samples_as_asked() {
    let s = Server::start(2048);
    let toss = |more: Value| content(&s.chat("coin", more).1).to_string();
    let tosses: Vec<String> = (0..30).map(|seed| toss(json!({ "temperature": 1, "seed": seed }))).collect();
    let again: Vec<String> = (0..30).map(|seed| toss(json!({ "temperature": 1, "seed": seed }))).collect();
    assert_eq!(tosses, again, "a seed decides the reply");
    assert!(COIN.1.iter().all(|side| tosses.iter().any(|t| t == side)), "{tosses:?}");
    assert!((0..10).all(|seed| toss(json!({ "temperature": 1, "top_k": 1, "seed": seed })) == toss(json!({}))));
    // The penalty on a token of the prompt decides between two equals.
    let (_, v) = s.chat("heads coin", json!({ "presence_penalty": 1.5 }));
    assert!(COIN.1.contains(&content(&v)));
}

#[test]
fn a_client_that_leaves_stops_its_reply() {
    let s = Server::start(LONG);
    let mut gone = s.open_chat("loop", json!({ "stream": true }));
    wait_for_text(&mut gone);
    drop(gone);
    assert_eq!(content(&s.chat("hello", json!({})).1), "Hello world");
    s.until("cancelled", || s.log().contains("cancelled after"));
    // One that waits for a whole reply too. Nothing shows when it begins, so the client leaves later each time.
    let cancelled = || s.log().matches("cancelled after").count();
    let mut pause = Duration::from_millis(10);
    while cancelled() < 2 {
        assert!(pause < Duration::from_secs(60), "no reply was cancelled: {}", s.log());
        let gone = s.open_chat("loop", json!({}));
        std::thread::sleep(pause);
        drop(gone);
        pause *= 2;
    }
    // The cache outlives a cancelled reply.
    let (_, v) = s.chat("hello", json!({}));
    assert_eq!(content(&v), "Hello world");
    assert!(v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() > 0);
    assert!(!s.log().contains("failed"), "{}", s.log());
}

#[test]
fn requests_wait_their_turn_and_too_many_are_refused() {
    let s = Server::start(LONG);
    let mut first = s.open_chat("loop", json!({ "stream": true }));
    wait_for_text(&mut first);
    // One runs, 32 may wait, and the other 8 are told so at once.
    let asks: Vec<_> = (0..40).map(|_| s.open_chat("hello", json!({ "stream": true }))).collect();
    asks.iter().for_each(|a| a.set_nonblocking(true).unwrap());
    let answered = |a: &TcpStream| a.peek(&mut [0]).is_ok();
    s.until("refused", || asks.iter().filter(|a| answered(a)).count() == 8);
    let (refusals, waiting): (Vec<_>, Vec<_>) = asks.into_iter().partition(answered);
    // The server still answers other questions.
    assert_eq!(s.get("/health").0, 200);
    drop(first);
    let blocking = |a: TcpStream| a.set_nonblocking(false).map(|_| a).unwrap();
    for a in refusals {
        refused(reply(blocking(a)), 503, "E7004");
    }
    for a in waiting {
        assert_eq!(pieces(&events(blocking(a)), "content").concat(), "Hello world");
    }
}

#[test]
fn a_waiting_client_hears_how_many_are_ahead() {
    let s = Server::start(LONG);
    let mut first = s.open_chat("loop", json!({ "stream": true }));
    wait_for_text(&mut first);
    let ask = json!({ "stream": true, "return_progress": true, "stream_options": { "include_usage": true } });
    let hear = |client: &mut TcpStream, got: &mut Vec<u8>, waiting: &str| {
        while !got.ends_with(waiting.as_bytes()) {
            let mut byte = [0];
            client.read_exact(&mut byte).unwrap();
            got.push(byte[0]);
        }
    };
    let mut second = s.open_chat("hello", ask.clone());
    hear(&mut second, &mut Vec::new(), "\"waiting\":1");
    let (mut third, mut got) = (s.open_chat("hello", ask), Vec::new());
    hear(&mut third, &mut got, "\"waiting\":2");
    let silent = s.open_chat("hello", json!({ "stream": true }));
    // One that leaves makes room.
    drop(second);
    hear(&mut third, &mut got, "\"waiting\":1");
    silent.set_nonblocking(true).unwrap();
    assert!(silent.peek(&mut [0]).is_err(), "a client that did not ask hears nothing");
    drop((silent, first));
    third.read_to_end(&mut got).unwrap();
    let got = String::from_utf8(got).unwrap();
    let events: Vec<Value> = got.lines().filter_map(|l| serde_json::from_str(l.strip_prefix("data: ")?).ok()).collect();
    assert_eq!(pieces(&events, "content").concat(), "Hello world");
    let total = events.last().unwrap()["usage"]["prompt_tokens"].as_u64().unwrap();
    let told: Vec<_> = events.iter().filter_map(|e| e.get("prompt_progress")).collect();
    assert!(told.iter().all(|p| p["total"] == total), "{got}");
    let waits: Vec<_> = told.iter().filter_map(|p| p["waiting"].as_u64()).collect();
    assert!(waits.starts_with(&[2, 1]) && waits.is_sorted_by(|a, b| a > b), "{got}");
    assert!(told.last().unwrap().get("waiting").is_none(), "{got}");
}

#[test]
fn a_slow_reader_holds_nobody_up() {
    let s = Server::start(LONG);
    // 20 MB, which is more than the socket buffers of both sides hold.
    let slow = s.open_chat("flood", json!({ "stream": true, "max_tokens": 5000 }));
    assert_eq!(content(&s.chat("hello", json!({})).1), "Hello world");
    let ev = events(slow);
    assert_eq!(pieces(&ev, "content").concat().len(), 5000 * WIDE);
    assert_eq!(ev.last().unwrap()["choices"][0]["finish_reason"], "length");
}

#[test]
fn refuses_what_it_cannot_do() {
    let s = Server::start(256);
    let tool = json!([{ "type": "function", "function": { "name": "f" } }]);
    for more in [
        json!({ "tools": tool, "functions": tool }),
        json!({ "response_format": { "type": "xml" } }),
        json!({ "json_schema": { "type": "string", "minLength": 9999 } }),
        json!({ "logit_bias": { "5": 1 } }),
        json!({ "n": 2 }),
        json!({ "messages": [{ "role": "user", "content": [{ "type": "image_url", "image_url": { "url": "file:///etc/passwd" } }] }] }),
    ] {
        refused(s.chat("hello", more), 400, "E7003");
    }
    for more in [
        json!({ "messages": null }),
        json!({ "messages": [] }),
        json!({ "messages": [{ "content": "x" }] }),
        json!({ "messages": [{ "role": "user" }] }),
        json!({ "max_tokens": "ten" }),
        json!({ "temperature": "hot" }),
        json!({ "stop": 5 }),
        json!({ "stop": "x".repeat(1001) }),
        json!({ "repeat_penalty": 0 }),
        json!({ "repeat_penalty": 1e9 }),
        json!({ "presence_penalty": 1e30 }),
        json!({ "frequency_penalty": -101 }),
        json!({ "grammar": "root ::=" , "json_schema": {} }),
        json!({ "grammar": "root ::= (" }),
        json!({ "response_format": { "type": "json_schema" } }),
        json!({ "tools": [{ "type": "function" }] }),
        json!({ "tools": tool, "tool_choice": "maybe" }),
        json!({ "tools": tool, "tool_choice": { "type": "function", "function": { "name": "g" } } }),
        json!({ "tools": tool, "grammar": "root ::= \"a\"" }),
    ] {
        refused(s.chat("hello", more), 400, "E7002");
    }
    // Fields that ask for nothing, and fields nobody knows, change nothing.
    let more = json!({ "tools": [], "n": 1, "response_format": { "type": "text" }, "options": { "num_ctx": 1 }, "think": false });
    assert_eq!(content(&s.chat("hello", more).1), "Hello world");

    let (status, v) = s.chat(&"x ".repeat(300), json!({ "stream": true }));
    assert_eq!((status, &v["error"]["type"], &v["error"]["n_ctx"]), (400, &json!("exceed_context_size_error"), &json!(256)));
    let n = v["error"]["n_prompt_tokens"].as_u64().unwrap();
    let message = refused((status, v), 400, "E2202");
    assert_eq!(message, format!("request ({n} tokens) exceeds the available context size (256 tokens), try increasing it"));

    refused(reply(s.open("POST", "/v1/chat/completions", "{\"a\":")), 400, "E7002");
    refused(reply(s.open("POST", "/v1/chat/completions", "[]")), 400, "E7002");
    refused(s.get("/etc/passwd"), 404, "E1002");
    refused(s.get("/v1/chat/completions"), 404, "E1002");
}

#[test]
fn takes_a_prompt_in_the_forms_of_llama_server() {
    let s = Server::start(256);
    let id = s.post("/tokenize", json!({ "content": "<|hello|>" })).1["tokens"][0].as_u64().unwrap();
    let ask = |prompt: Value| s.post("/v1/completions", json!({ "prompt": prompt, "temperature": 0 }));
    // Only a text at the start gets the token that begins one, and tokens are taken as they are.
    for (prompt, read) in [
        (json!("<|hello|>"), 2),
        (json!(["<|hello|>"]), 2),
        (json!([id]), 1),
        (json!([[id]]), 1),
        (json!([1, id]), 2),
        (json!(["abc", id]), 5),
        (json!([id, "<|hello|>"]), 2),
    ] {
        let (_, v) = ask(prompt.clone());
        assert_eq!((v["choices"][0]["text"].as_str(), v["usage"]["prompt_tokens"].as_u64()), (Some("Hello world"), Some(read)), "{prompt}");
    }
    for prompt in [json!(["a", "b"]), json!([[id], [id]])] {
        refused(ask(prompt), 400, "E7003");
    }
    let texts: Vec<Value> = std::iter::repeat_n(json!("a"), 65).chain([json!(id)]).collect();
    for prompt in
        [json!(5), json!([]), json!([[]]), json!([true]), json!([-1]), json!([1.5]), json!([1_000_000]), json!([[["a"]]]), json!(texts)]
    {
        refused(ask(prompt), 400, "E7002");
    }
    refused(ask(json!(vec![id; 300])), 400, "E2202");
}

#[test]
fn an_earlier_turn_may_have_said_nothing() {
    let s = Server::start(256);
    let turns =
        json!([{ "role": "user", "content": "x" }, { "role": "assistant", "content": null }, { "role": "user", "content": "say hello" }]);
    let (_, v) = s.post("/apply-template", json!({ "messages": turns }));
    assert_eq!(v["prompt"], "user: x\nassistant: \nuser: say hello\n<|hello|>");
    refused(s.chat("hello", json!({ "messages": [{ "role": "assistant" }] })), 400, "E7002");
}

#[test]
fn keeps_tool_calls_of_earlier_turns_as_they_were() {
    let s = Server::start(2048);
    let call = |arguments: Value| json!([{ "id": "1", "type": "function", "function": { "name": "f", "arguments": arguments } }]);
    let render = |arguments: Value| {
        let turns = json!([{ "role": "assistant", "content": null, "tool_calls": call(arguments) }, { "role": "tool", "content": "ok" }]);
        s.post("/apply-template", json!({ "messages": turns }))
    };
    let (_, v) = render(json!("{\"z\":1,\"a\":2}"));
    assert!(v["prompt"].as_str().unwrap().contains(r#""arguments": {"z": 1, "a": 2}"#), "{v}");
    assert_eq!(render(json!({ "z": 1, "a": 2 })).1, v);
    assert!(refused(render(json!("{")), 400, "E7002").starts_with("failed to parse tool call"));
}

#[test]
fn a_template_gets_tools_as_llama_server_writes_them() {
    let s = Server::start_model(256, &model_with("{{ tools | tojson }}"), "127.0.0.1", |c| c);
    let tools = json!([
        { "x": 1, "function": { "parameters": { "type": "object" }, "strict": true, "name": "f", "description": "d" }, "type": "function" },
        { "type": "function", "function": { "name": "g", "description": null } },
    ]);
    let (_, v) = s.post("/apply-template", json!({ "messages": [{ "role": "user", "content": "x" }], "tools": tools }));
    let first = r#"{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}"#;
    let second = r#"{"type": "function", "function": {"name": "g", "description": "", "parameters": {}}}"#;
    assert_eq!(v["prompt"], format!("[{first}, {second}]"), "{v}");
}

#[test]
fn template_switches_are_set_as_llama_server_sets_them() {
    let switches = "{% if enable_thinking %}think{% else %}plain{% endif %} {{ add_generation_prompt is defined }}";
    let prompt = |template: &str, more: Value| {
        let s = Server::start_model(256, &model_with(template), "127.0.0.1", |c| c);
        let mut body = json!({ "messages": [{ "role": "user", "content": "x" }] });
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        s.post("/apply-template", body).1["prompt"].as_str().unwrap().to_string()
    };
    assert_eq!(prompt(switches, json!({})), "plain True");
    assert_eq!(prompt(switches, json!({ "chat_template_kwargs": { "enable_thinking": true } })), "think True");
    assert_eq!(prompt(switches, json!({ "add_generation_prompt": false })), "plain False");
    let marked = format!("{switches}{{% if false %}}</think>{{% endif %}}");
    assert_eq!(prompt(&marked, json!({})), "think True");
}

#[test]
fn a_system_message_the_template_cannot_take_joins_the_next_one() {
    let turns = "{% for m in messages %}{{ m.role }}: {{ m.content }}|{% endfor %}";
    let refuses = format!("{{% if messages[0].role == 'system' %}}{{{{ raise_exception('no system') }}}}{{% endif %}}{turns}");
    let drops = "{% for m in messages %}{% if m.role != 'system' %}{{ m.role }}: {{ m.content }}|{% endif %}{% endfor %}";
    let system = json!({ "role": "system", "content": "Be brief." });
    for template in [&*refuses, drops] {
        let s = Server::start_model(256, &model_with(template), "127.0.0.1", |c| c);
        let prompt = |messages: Value| s.post("/apply-template", json!({ "messages": messages })).1["prompt"].clone();
        assert_eq!(prompt(json!([system, { "role": "user", "content": "Hi" }])), "user: Be brief.\nHi|");
    }
}

#[test]
fn a_template_gets_messages_the_way_it_reads_them() {
    let start = |template: &str| Server::start_model(256, &model_with(template), "127.0.0.1", |c| c);
    let prompt = |s: &Server, messages: Value| {
        let (_, v) = s.post("/apply-template", json!({ "messages": messages }));
        v["prompt"].as_str().unwrap_or_else(|| panic!("{v}")).to_string()
    };
    let part = |text: &str| json!({ "type": "text", "text": text });
    let parts = json!([{ "role": "user", "content": [part("a"), part("b"), part("c")] }]);
    // This one takes the parts as they are, and the other one only knows a text.
    let s = start("{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}{% endfor %}");
    assert_eq!(prompt(&s, parts.clone()), "abc");
    let s = start("{% for m in messages %}{{ m.content }}[{{ m.thinking }}|{{ m.reasoning_content }}]{% endfor %}");
    assert_eq!(prompt(&s, parts), "a\nb\nc[|]");
    let blank = json!([{ "role": "user", "content": [part(""), part("a"), part(""), part("b")] }]);
    assert_eq!(prompt(&s, blank), "a\n\nb[|]");
    for given in [json!({ "reasoning_content": "hm" }), json!({ "thinking": "hm" }), json!({ "reasoning_content": "hm", "thinking": "hm" })]
    {
        let mut old = json!({ "role": "assistant", "content": "x" });
        old.as_object_mut().unwrap().extend(given.as_object().unwrap().clone());
        assert_eq!(prompt(&s, json!([old, { "role": "user", "content": "y" }])), "x[hm|hm]y[|]");
    }
    let s = start("{{ preserve_thinking }} {{ clear_thinking }} {{ truncate_history_thinking }} {{ drop_thinking }} {{ reasoning_effort }} {{ reasoning_strength }}");
    let prompt = |more: Value| {
        let mut body = json!({ "messages": [{ "role": "user", "content": "x" }] });
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        s.post("/apply-template", body).1["prompt"].as_str().unwrap().to_string()
    };
    assert_eq!(prompt(json!({ "reasoning_effort": "low" })), "True False False False low low");
    assert_eq!(prompt(json!({ "chat_template_kwargs": { "preserve_reasoning": false } })), "False True True True  ");
    assert_eq!(prompt(json!({ "chat_template_kwargs": { "clear_thinking": true } })), "True True False False  ");
}

/// A server for a model with this template, and what it answers to one message.
fn ask_template(template: &str) -> (Server, impl Fn(&Server) -> (u16, Value)) {
    let s = Server::start_model(256, &model_with(template), "127.0.0.1", |c| c);
    (s, |s: &Server| s.post("/apply-template", json!({ "messages": [{ "role": "user", "content": "x" }] })))
}

/// Each step is short, and the text is twice as long after it.
const DOUBLES: &str = "{% set n = namespace(s='x') %}{% for i in range(60) %}{% set n.s = n.s ~ n.s %}{% endfor %}y";

#[test]
fn a_template_that_fills_the_memory_is_stopped() {
    let (s, ask) = ask_template(DOUBLES);
    for _ in 0..2 {
        assert!(refused(ask(&s), 400, "E2401").contains("too much memory"));
    }
    assert_eq!(s.get("/health").0, 200);
}

#[test]
fn the_other_commands_stop_such_a_template_too() {
    let dir = Dir::new();
    let model = dir.0.join("tiny.gguf");
    std::fs::write(&model, model_with(DOUBLES)).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_draggy-engine")).arg("run").arg(&model).args(["-p", "x", "--chat"]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8(out.stderr).unwrap().contains("too much memory"));
}

/// Leaves no GPU for CUDA to see and no driver for Vulkan to load.
#[cfg(not(target_os = "macos"))]
fn without_gpu<'a>(c: &'a mut Command, dir: &Dir) -> &'a mut Command {
    let nothing = dir.0.join("no-driver.json");
    c.env("CUDA_VISIBLE_DEVICES", "-1").env("VK_DRIVER_FILES", &nothing).env("VK_ICD_FILENAMES", &nothing)
}

#[cfg(not(target_os = "macos"))]
#[test]
fn auto_without_a_gpu_refuses_a_cache_that_does_not_fit_in_memory() {
    // The longest the engine accepts.
    const HUGE: u32 = 1 << 24;
    let dir = Dir::new();
    let model = dir.0.join("tiny.gguf");
    // The model says it was trained on a context whose cache no computer has room for.
    // Each token takes 16 KiB of cache, so 256 GiB in all.
    let mut file = tiny::model_of_width(TEMPLATE, &[], 4096);
    let key = b"llama.context_length";
    // The value follows its key and its type.
    let at = file.windows(key.len()).position(|w| w == key).unwrap() + key.len() + 4;
    file[at..at + 4].copy_from_slice(&HUGE.to_le_bytes());
    std::fs::write(&model, file).unwrap();
    let ctx = HUGE.to_string();
    // Not `command`, whose -ngl 0 keeps the model on the CPU from the start.
    let mut serve = Command::new(env!("CARGO_BIN_EXE_draggy-engine"));
    serve.args(["--backend", "auto", "serve", "--port", "0", "-c", &ctx, "-m"]).arg(&model).env_remove("LLAMA_API_KEY");
    let out = without_gpu(&mut serve, &dir).stderr(Stdio::piped()).output().unwrap();
    let said = String::from_utf8(out.stderr).unwrap();
    assert!(!out.status.success() && said.contains("MiB free"), "{said}");
}

// macOS has Metal, which `without_gpu` does not hide.
#[cfg(not(target_os = "macos"))]
#[test]
fn auto_says_when_it_falls_back_to_the_cpu() {
    let dir = Dir::new();
    let model = dir.0.join("tiny.gguf");
    std::fs::write(&model, model_file()).unwrap();
    let mut run = Command::new(env!("CARGO_BIN_EXE_draggy-engine"));
    run.args(["--backend", "auto", "run"]).arg(&model).args(["-p", "x", "--max-tokens", "1"]);
    let out = without_gpu(&mut run, &dir).output().unwrap();
    let said = String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success(), "{said}");
    assert!(said.contains("backend: cpu, as no GPU could be opened"), "{said}");
}

#[test]
fn a_template_that_breaks_its_program_leaves_the_server() {
    // The text would be longer than any memory.
    let (s, ask) = ask_template("{% if messages[0].content == 'x' %}{% set s = 'x' | indent(9999999999999999999) %}{% endif %}y");
    assert_eq!(ask(&s).0, 400);
    let (_, v) = s.post("/apply-template", json!({ "messages": [{ "role": "user", "content": "z" }] }));
    assert_eq!(v["prompt"], "y");
}

#[test]
fn the_error_of_a_template_reaches_the_client_and_not_the_log() {
    let (s, ask) = ask_template("{% if messages[0].content == 'x' %}{{ raise_exception('no marzipan') }}{% endif %}");
    assert!(refused(ask(&s), 400, "E2401").contains("no marzipan"));
    assert!(!s.log().contains("marzipan"));
}

/// Speaks to the program that renders templates, as the server does, and gives it one second for a request.
#[test]
fn a_template_with_long_steps_is_stopped() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_draggy-engine"))
        .args(["render-templates", "1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut to = child.stdin.take().unwrap();
    let mut send = |v: Value| {
        let text = v.to_string();
        to.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
        to.write_all(text.as_bytes()).unwrap();
    };
    // Nothing here is a filter or writes, and those are where a template looks at the time itself. Comparing two long
    // texts also costs no steps for their length.
    let compare = "{% for i in range(100000) %}{% for j in range(100000) %}{% if a == b %}{% endif %}{% endfor %}{% endfor %}";
    send(json!([compare, "", ""]));
    send(json!({ "messages": [], "a": "x".repeat(1_000_000), "b": "x".repeat(1_000_000) }));
    let start = Instant::now();
    while child.try_wait().unwrap().is_none() && start.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(20));
    }
    let _ = child.kill();
    assert_eq!(child.wait().unwrap().code(), Some(3));
}

#[cfg(target_os = "linux")]
#[test]
fn a_template_program_that_ended_is_replaced() {
    let (s, ask) = ask_template("{{ messages[0].content }}");
    let children = || {
        let out = Command::new("pgrep").args(["-P", &s.child.id().to_string()]).output().unwrap();
        String::from_utf8(out.stdout).unwrap()
    };
    let prompt = || ask(&s).1["prompt"].clone();
    assert_eq!(prompt(), "x");
    let first = children();
    // The same one takes the next request.
    assert_eq!((prompt(), children()), (json!("x"), first.clone()));
    assert!(Command::new("kill").args(["-9", first.trim()]).status().unwrap().success());
    assert_eq!(prompt(), "x");
    assert_ne!(children(), first);
}

#[cfg(target_os = "linux")]
#[test]
fn an_update_of_the_program_leaves_a_running_server_alone() {
    use std::os::unix::ffi::OsStrExt;
    let dir = Dir::new();
    // The name is not Unicode, which a path does not have to be.
    let program = dir.0.join(std::ffi::OsStr::from_bytes(b"engine-\xff"));
    // Not with fs::copy: a child of another test could hold the file open for writing for a moment, and then it can't start.
    assert!(Command::new("cp").arg(env!("CARGO_BIN_EXE_draggy-engine")).arg(&program).status().unwrap().success());
    let s = Server::start_model(4096, &model_with("{{ messages[0].content }}"), "127.0.0.1", |c| {
        let mut copy = Command::new(&program);
        copy.args(c.get_args()).envs(c.get_envs().filter_map(|(k, v)| Some((k, v?))));
        copy.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
        copy
    });
    let prompt = || s.post("/apply-template", json!({ "messages": [{ "role": "user", "content": "x" }] })).1["prompt"].clone();
    assert_eq!(prompt(), "x");
    let new = dir.0.join("new");
    std::fs::write(&new, "another version").unwrap();
    std::fs::rename(&new, &program).unwrap();
    assert!(Command::new("pkill").args(["-9", "-P", &s.child.id().to_string()]).status().unwrap().success());
    assert_eq!(prompt(), "x");
}

#[cfg(unix)]
#[test]
fn an_argument_need_not_be_unicode() {
    use std::os::unix::ffi::OsStrExt;
    let out = Command::new(env!("CARGO_BIN_EXE_draggy-engine")).arg(std::ffi::OsStr::from_bytes(b"\xff")).output().unwrap();
    assert_eq!(out.status.code(), Some(2), "{}", String::from_utf8_lossy(&out.stderr));
}

fn light() -> Value {
    let on = json!({ "type": "object", "properties": { "on": { "type": "boolean" } }, "required": ["on"] });
    json!([{ "type": "function", "function": { "name": "light", "description": "Switch the light", "parameters": on } }])
}

#[test]
fn a_grammar_decides_what_can_be_written() {
    let s = Server::start(2048);
    let get = |more: Value| content(&s.chat("hello", more).1).to_string();
    // This model has no opinion about any other text, so it must not be offered to think first, which it would never end.
    let off = json!({ "enable_thinking": false });
    // The model wants to write "Hello world".
    assert_eq!(get(json!({ "grammar": "root ::= \"Hel\" [k-m] \"p\"" })), "Helkp");
    assert_eq!(get(json!({ "grammar": "root ::= [a-zA-Z ]+" })), "Hello world");
    let schema = json!({ "type": "object", "properties": { "a": { "enum": ["né"] } }, "required": ["a"] });
    for more in [
        json!({ "json_schema": schema, "chat_template_kwargs": off }),
        json!({ "response_format": { "type": "json_schema", "json_schema": { "name": "x", "schema": schema } }, "chat_template_kwargs": off }),
    ] {
        assert_eq!(serde_json::from_str::<Value>(&get(more)).unwrap(), json!({ "a": "né" }));
    }
    assert_eq!(get(json!({ "response_format": { "type": "json_object" }, "chat_template_kwargs": off, "max_tokens": 1 })), "{");
    let (_, v) = s.post("/v1/completions", json!({ "prompt": "<|hello|>", "grammar": "root ::= \"no\"" }));
    assert_eq!(v["choices"][0]["text"], "no");
    let message = refused(s.chat("hello", json!({ "grammar": "root ::= x" })), 400, "E7002");
    assert!(message.contains("failed to parse grammar"));
}

#[test]
fn a_grammar_is_kept_to_the_end() {
    let s = Server::start(2048);
    let get = |word: &str, more: Value| content(&s.chat(word, more).1).to_string();
    // The model wants to end before the text is complete.
    assert_eq!(get("hello", json!({ "grammar": "root ::= \"Hello world!\"" })), "Hello world!");
    // It wants to write a control token whose name would fit, but nobody would see it.
    assert_eq!(get("sign", json!({})), "!");
    assert_eq!(get("sign", json!({ "grammar": "root ::= \"<s>\"" })), "<s>");
    // Reasoning ends with its budget here too, and the answer has to fit after it.
    let (_, v) = s.chat("think", json!({ "json_schema": { "const": 17 }, "thinking_budget_tokens": 1 }));
    assert_eq!(v["choices"][0]["message"], json!({ "role": "assistant", "content": "17", "reasoning_content": "Hm" }));
    // The strongest penalties there are.
    let hard = json!({ "grammar": "root ::= [a-c]{40}", "temperature": 1, "presence_penalty": 100, "frequency_penalty": 100, "repeat_penalty": 100 });
    let text = get("hello", hard);
    assert!(text.len() == 40 && text.bytes().all(|b| (b'a'..=b'c').contains(&b)), "{text}");
}

#[test]
fn a_grammar_that_fails_leaves_the_cache_alone() {
    let s = Server::start(2048);
    let cached = || s.chat("hello", json!({})).1["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    assert_eq!(cached(), 0);
    let before = cached();
    assert!(before > 0);
    // Each rule is fine alone. After the x there are too many ways to go on.
    let ways: String = (0..20).map(|i| format!(" | \"x\" word \"{i}\"")).collect();
    let words: String = (0..4000).map(|i| format!(" | \"q{i}\"")).collect();
    let grammar = format!("root ::= \"y\"{{0}} (\"x\" word{ways})\nword ::= \"q\"{words}");
    refused(s.chat("hello", json!({ "grammar": grammar })), 400, "E7002");
    assert_eq!(cached(), before);
}

#[test]
fn a_reply_ends_with_a_turn_that_waits_for_a_tool() {
    let s = Server::start(2048);
    let (_, v) = s.chat("turn", json!({}));
    assert_eq!((content(&v), v["choices"][0]["finish_reason"].as_str()), ("so", Some("stop")));
}

#[test]
fn a_tool_call_is_read_out_of_the_reply() {
    let s = Server::start(4096);
    let (_, v) = s.chat("call", json!({ "tools": light() }));
    let message = &v["choices"][0]["message"];
    assert_eq!((message["content"].as_str(), v["choices"][0]["finish_reason"].as_str()), (Some("On it.\n"), Some("tool_calls")));
    assert_eq!(message["tool_calls"].as_array().unwrap().len(), 1);
    assert_eq!(message["tool_calls"][0]["type"], "function");
    assert_eq!(message["tool_calls"][0]["function"], json!({ "name": "light", "arguments": "{\"on\": true}" }));

    let ev = s.stream("call", json!({ "tools": light(), "parallel_tool_calls": true }));
    assert_eq!(pieces(&ev, "content").concat(), "On it.\n");
    let calls: Vec<_> = ev.iter().filter_map(|e| e["choices"][0]["delta"].get("tool_calls")).map(|c| &c[0]).collect();
    assert_eq!((&calls[0]["index"], &calls[0]["function"]["name"]), (&json!(0), &json!("light")));
    assert!(calls[0]["id"].as_str().unwrap().len() > 8);
    let arguments: String = calls.iter().map(|c| c["function"]["arguments"].as_str().unwrap()).collect();
    assert_eq!(arguments, "{\"on\": true}");
    assert!(calls[1..].iter().all(|c| c["index"] == 0 && c.get("id").is_none()));
    assert_eq!(ev.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");

    // This template writes several calls of a message, so the model may make several.
    let number = |more: Value| s.chat("both", more).1["choices"][0]["message"]["tool_calls"].as_array().unwrap().len();
    assert_eq!(number(json!({ "tools": light() })), 2);
    assert_eq!(number(json!({ "tools": light(), "parallel_tool_calls": false })), 1);

    // Without tools the same reply is only text.
    let text = content(&s.chat("call", json!({ "tools": light(), "tool_choice": "none" })).1).to_string();
    assert!(text.contains("<tool_call>") && text.contains("</tool_call>"), "{text}");
    assert_eq!(content(&s.chat("hello", json!({ "tools": light() })).1), "Hello world");
}

#[test]
fn a_tagged_tool_call_is_read_and_limited() {
    assert!(TEMPLATE.contains(ASKS[0]));
    let s = Server::start_model(4096, &model_with(&TEMPLATE.replace(ASKS[0], ASKS[1])), "127.0.0.1", |c| c);
    let (_, v) = s.chat("tagged", json!({ "tools": light() }));
    let message = &v["choices"][0]["message"];
    assert_eq!((message["reasoning_content"].as_str(), message["content"].as_str()), (Some("Hm.\n"), Some("")), "{v}");
    assert_eq!(message["tool_calls"][0]["function"], json!({ "name": "light", "arguments": "{\"on\": true}" }));
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    // This model wants to write something else.
    let off = json!({ "enable_thinking": false });
    let (_, v) = s.chat("hello", json!({ "tools": light(), "tool_choice": "required", "chat_template_kwargs": off }));
    let function = &v["choices"][0]["message"]["tool_calls"][0]["function"];
    assert_eq!(function["name"], "light", "{v}");
    assert!(serde_json::from_str::<Value>(function["arguments"].as_str().unwrap()).unwrap()["on"].is_boolean());
}

#[test]
fn a_tool_call_in_the_format_of_the_template_is_read_and_limited() {
    assert!(TEMPLATE.contains(CALLS));
    let marked = "{% for c in m.tool_calls %}[TOOL_CALLS]{{ c.function.name }}[ARGS]{{ c.function.arguments | tojson }}{% endfor %}";
    let template = TEMPLATE.replace(ASKS[0], "").replace(CALLS, marked);
    let s = Server::start_model(4096, &model_with(&template), "127.0.0.1", |c| c);
    let (_, v) = s.chat("marked", json!({ "tools": light() }));
    let message = &v["choices"][0]["message"];
    assert_eq!(message["content"], "Sure. ", "{v}");
    assert_eq!(message["tool_calls"][0]["function"], json!({ "name": "light", "arguments": "{\"on\": false}" }));
    let off = json!({ "enable_thinking": false });
    let (_, v) = s.chat("hello", json!({ "tools": light(), "tool_choice": "required", "chat_template_kwargs": off }));
    assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "light", "{v}");
}

#[test]
fn requests_with_tools_use_the_template_for_them() {
    const TOOLS: &str = "tokenizer.chat_template.tool_use";
    // Like the usual template of Command R7B, this one knows no tools and refuses their results.
    let usual = "{% for m in messages %}{% if m.role == 'tool' %}{{ raise_exception('no such role') }}{% endif %}usual {{ m.content }} {% endfor %}";
    let start = |templates: &[(&str, &str)]| Server::start_model(4096, &model_with_all(templates, &[], 32), "127.0.0.1", |c| c);
    let ask = |s: &Server, messages: &Value, more: Value| {
        let mut body = json!({ "messages": messages });
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        s.post("/apply-template", body)
    };
    let prompt = |s: &Server, messages: &Value, more: Value| {
        let (status, v) = ask(s, messages, more);
        assert_eq!(status, 200, "{v}");
        v["prompt"].as_str().unwrap().to_string()
    };
    let hi = json!([{ "role": "user", "content": "call" }]);
    let called = json!([
        { "role": "user", "content": "call" },
        { "role": "assistant", "content": "", "tool_calls": [{ "type": "function", "id": "1", "function": { "name": "light", "arguments": "{}" } }] },
        { "role": "tool", "tool_call_id": "1", "content": "on" },
    ]);

    let s = start(&[("tokenizer.chat_template", usual), (TOOLS, TEMPLATE)]);
    for none in [json!({}), json!({ "tools": [] }), json!({ "tools": null })] {
        assert_eq!(prompt(&s, &hi, none), "usual call ");
    }
    assert!(prompt(&s, &hi, json!({ "tools": light() })).starts_with("light {\"name\""));
    refused(ask(&s, &called, json!({})), 400, "E2401");
    for choice in ["auto", "none"] {
        let text = prompt(&s, &called, json!({ "tools": light(), "tool_choice": choice }));
        assert!(text.contains("tool: on\n"), "{text}");
    }
    // How this model writes its calls stands only in the template for tools.
    let (_, v) = s.chat("call", json!({ "tools": light() }));
    assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"], json!({ "name": "light", "arguments": "{\"on\": true}" }), "{v}");
    let (_, props) = s.get("/props");
    assert_eq!((&props["chat_template"], &props["chat_template_tool_use"]), (&json!(usual), &json!(TEMPLATE)));

    // The same goes for the marks of its reasoning.
    let marked = format!("{}{{# [SYSTEM_PROMPT] [/THINK] #}}", TEMPLATE.replace("<think></think>", ""));
    let s = start(&[("tokenizer.chat_template", &format!("{usual}<|mistral|>")), (TOOLS, &marked)]);
    let (_, v) = s.chat("mistral", json!({ "tools": light() }));
    assert_eq!(v["choices"][0]["message"], json!({ "role": "assistant", "content": "Done!!", "reasoning_content": "Well." }));

    // A model with only that one uses it for every chat.
    let s = start(&[(TOOLS, TEMPLATE)]);
    assert!(prompt(&s, &hi, json!({})).starts_with("user: call\n"));
    assert_eq!(content(&s.chat("hello", json!({})).1), "Hello world");

    // One that can't be read is left out.
    for bad in ["{% if %}", ""] {
        let s = start(&[("tokenizer.chat_template", usual), (TOOLS, bad)]);
        assert_eq!(prompt(&s, &hi, json!({ "tools": light() })), "usual call ");
        assert!(s.get("/props").1.get("chat_template_tool_use").is_none());
    }
}

/// A server with the usual template, but with these texts for earlier calls and for the marks of its reasoning.
fn with_own_marks(calls: &str, marks: &str) -> Server {
    let calls = format!("{{% for c in m.tool_calls %}}{calls}{{% endfor %}}{{# {marks} #}}");
    let template = TEMPLATE.replace(ASKS[0], "").replace(CALLS, &calls).replace("<think></think>", "");
    Server::start_model(4096, &model_with(&template), "127.0.0.1", |c| c)
}

#[test]
fn a_plan_before_a_call_is_reasoning() {
    let template = "{% if tools %}{{ tools | tojson }}{% endif %}{% for m in messages %}<|{{ m.role }}|>\
        {% if m.tool_calls %}<|START_THINKING|>{{ m.tool_plan }}<|END_THINKING|><|START_ACTION|>[\n\
        {% for c in m.tool_calls %}    {\"tool_call_id\": \"{{ loop.index0 }}\", \"tool_name\": \"{{ c.function.name }}\", \"parameters\": {{ c.function.arguments | tojson }}}{% if not loop.last %},{% endif %}{{ '\\n' }}{% endfor %}\
        ]<|END_ACTION|>{% else %}{{ m.content }}{% endif %}<|end|>{% endfor %}{% if add_generation_prompt %}<|{{ messages[-1].content.split(' ')[-1] }}|>{% endif %}";
    let s = Server::start_model(4096, &model_with(template), "127.0.0.1", |c| c);
    let light_on = json!({ "name": "light", "arguments": "{\"on\": true}" });
    for (ask, plan) in [("command", "I look it up."), ("planned", "First <|END_of it.")] {
        for choice in ["auto", "required"] {
            let more = json!({ "tools": light(), "tool_choice": choice });
            let (_, v) = s.chat(ask, more.clone());
            let message = &v["choices"][0]["message"];
            assert_eq!((&message["reasoning_content"], &message["content"]), (&json!(plan), &json!("")), "{v}");
            assert_eq!(message["tool_calls"][0]["function"], light_on, "{v}");
            let ev = s.stream(ask, more);
            assert_eq!((pieces(&ev, "reasoning_content").concat(), pieces(&ev, "content").concat()), (plan.into(), String::new()));
            let calls: Vec<_> = ev.iter().filter_map(|e| e["choices"][0]["delta"].get("tool_calls")).map(|c| &c[0]["function"]).collect();
            let arguments: String = calls.iter().filter_map(|c| c["arguments"].as_str()).collect();
            assert_eq!(json!({ "name": calls[0]["name"], "arguments": arguments }), light_on, "{ev:?}");
        }
    }
    // The plan stands before the call in the next prompt too.
    let call = json!({ "type": "function", "id": "x", "function": light_on });
    let old = json!([{ "role": "user", "content": "a" }, { "role": "assistant", "reasoning_content": "Hm.", "tool_calls": [call] },
        { "role": "tool", "tool_call_id": "x", "content": "on" }]);
    let prompt = s.post("/apply-template", json!({ "messages": old, "add_generation_prompt": false })).1["prompt"].to_string();
    assert!(prompt.contains("<|START_THINKING|>Hm.<|END_THINKING|><|START_ACTION|>["), "{prompt}");
}

#[test]
fn reads_the_messages_and_the_calls_of_muse_glimmer() {
    let template = "{% if tools %}{{ tools | tojson }}{% endif %}{% for m in messages %}{% if m.role != 'assistant' %}<|start|>{{ m.role }}<|message|>{{ m.content }}\
        {% else %}{% if m.reasoning_content %}<|start|>assistant to=self<|message|>{{ m.reasoning_content }}<|eom|>{% endif %}\
        {% for c in m.tool_calls %}<|start|>assistant to={{ c.function.name }}<|message|><atem:function_calls>\n<atem:invoke name=\"{{ c.function.name }}\">\n\
        {% for k, v in c.function.arguments | items %}<atem:parameter name=\"{{ k }}\">{% if v is string %}{{ v }}{% else %}{{ v | tojson }}{% endif %}</atem:parameter>\n{% endfor %}\
        </atem:invoke>\n</atem:function_calls>{% else %}<|start|>assistant to=user<|message|>{{ m.content }}{% endfor %}{% endif %}<|eot|>{% endfor %}\
        {% if add_generation_prompt %}<|start|>assistant<|{{ messages[-1].content.split(' ')[-1] }}|>{% endif %}";
    let s = Server::start_model(4096, &model_with(template), "127.0.0.1", |c| c);
    let (_, v) = s.chat("muse", json!({ "tools": light() }));
    let message = &v["choices"][0]["message"];
    assert_eq!((&message["reasoning_content"], &message["content"]), (&json!("Hm."), &json!("")), "{v}");
    assert_eq!(message["tool_calls"][0]["function"], json!({ "name": "light", "arguments": "{\"on\": true}" }), "{v}");
    let (_, v) = s.chat("hello", json!({ "tools": light(), "tool_choice": "required" }));
    assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "light", "{v}");
    // A reply that the client began is for the user.
    let begun = |more: Value| {
        let mut begun = json!({ "role": "assistant", "content": "So" });
        begun.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        s.post("/apply-template", json!({ "messages": [{ "role": "user", "content": "x" }, begun] })).1["prompt"].clone()
    };
    assert_eq!(begun(json!({})), "<|start|>user<|message|>x<|eot|><|start|>assistant<|x|> to=user<|message|>So");
    let thought = " to=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>So";
    assert_eq!(begun(json!({ "reasoning_content": "hm" })), format!("<|start|>user<|message|>x<|eot|><|start|>assistant<|x|>{thought}"));
}

#[test]
fn a_reply_continues_in_the_block_the_template_opened() {
    let start = |template: &str| Server::start_model(256, &model_with(template), "127.0.0.1", |c| c);
    let begun = |s: &Server, more: Value| {
        let mut begun = json!({ "role": "assistant" });
        begun.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let body = json!({ "messages": [{ "role": "user", "content": "x" }, begun] });
        s.post("/apply-template", body).1["prompt"].as_str().unwrap().to_string()
    };
    let both = json!({ "content": "So", "reasoning_content": "hm" });
    // A template without thinking marks cannot take reasoning, and llama-server leaves it out.
    let s = start("{% for m in messages %}{{ m.content }};{% endfor %}{% if add_generation_prompt %}>{% endif %}");
    assert_eq!(begun(&s, both.clone()), "x;>So");
    assert_eq!(begun(&s, json!({ "content": "", "reasoning_content": "hm" })), "x;>");
    // One that opens the block itself, and one that reads an unset switch as on.
    for (template, start_of) in [
        ("{% for m in messages %}{{ m.content }};{% endfor %}{% if add_generation_prompt %}><think>\n{% endif %}{% if false %}</think>{% endif %}", "x;>"),
        ("{% if add_generation_prompt is not defined %}{% set add_generation_prompt = true %}{% endif %}{% for m in messages %}{{ m.content }};{% endfor %}{% if add_generation_prompt %}>{% endif %}{% if false %}</think>{% endif %}", "x;>"),
    ] {
        let s = start(template);
        assert_eq!(begun(&s, both.clone()), format!("{start_of}<think>hm</think>So"));
        assert_eq!(begun(&s, json!({ "content": "", "reasoning_content": "hm" })), format!("{start_of}<think>hm"));
    }
}

/// `none` asks for no reasoning, also where a template only knows other words.
#[test]
fn a_template_may_not_know_an_effort_of_none() {
    let template = "{% if reasoning_effort | default('high') not in ['low', 'high'] %}{{ raise_exception('low or high') }}{% endif %}{{ enable_thinking }}{% if false %}</think>{% endif %}";
    let s = Server::start_model(256, &model_with(template), "127.0.0.1", |c| c);
    let ask =
        |effort: &str| s.post("/apply-template", json!({ "messages": [{ "role": "user", "content": "x" }], "reasoning_effort": effort }));
    assert_eq!(ask("none").1["prompt"], "False");
    assert_eq!(ask("low").1["prompt"], "True");
    let (status, v) = ask("medium");
    assert!(status == 400 && v.to_string().contains("low or high"), "{v}");
}

#[test]
fn reads_the_reasoning_and_the_calls_of_gemma() {
    let s = with_own_marks("{{ '<|tool_call>call:' + c.function.name }}{}<tool_call|>", "<|\"|> <channel|>");
    let call = json!({ "name": "light", "arguments": "{\"on\": true}" });
    let (_, v) = s.chat("channel", json!({ "tools": light() }));
    let choice = &v["choices"][0];
    assert_eq!(choice["message"]["tool_calls"][0]["function"], call, "{v}");
    assert_eq!((choice["message"]["reasoning_content"].as_str(), content(&v)), (Some("Hmm.\n"), ""));
    assert_eq!(choice["finish_reason"], "tool_calls");
    let ev = s.stream("channel", json!({ "tools": light() }));
    assert_eq!(pieces(&ev, "reasoning_content").concat(), "Hmm.\n");
    assert_eq!(pieces(&ev, "content").concat(), "");
    let calls: Vec<_> = ev.iter().filter_map(|e| e["choices"][0]["delta"].get("tool_calls")).map(|c| &c[0]["function"]).collect();
    assert_eq!(calls[0]["name"], "light");
    assert_eq!(calls.iter().map(|c| c["arguments"].as_str().unwrap()).collect::<String>(), "{\"on\": true}");
    // This model wants to write something else, and may only reason first.
    let (_, v) = s.chat("hello", json!({ "tools": light(), "tool_choice": "required", "thinking_budget_tokens": 0 }));
    let arguments = v["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].as_str().unwrap_or_else(|| panic!("{v}"));
    assert!(serde_json::from_str::<Value>(arguments).unwrap()["on"].is_boolean(), "{v}");

    // Some files have the quote as a control token.
    let text = json!({ "type": "object", "properties": { "text": { "type": "string" } }, "required": ["text"] });
    let say = json!([{ "type": "function", "function": { "name": "say", "parameters": text } }]);
    let (_, v) = s.chat("quoted", json!({ "tools": say }));
    let call = json!({ "name": "say", "arguments": "{\"text\": \"one \\\"two\\\"\"}" });
    assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"], call, "{v}");

    assert_eq!(s.chat("ended", json!({})).1["choices"][0]["message"], json!({ "role": "assistant", "content": "Fine" }));
    let (_, v) = s.chat("channel", json!({ "thinking_budget_tokens": 0 }));
    assert_eq!(v["choices"][0]["message"], json!({ "role": "assistant", "content": "", "reasoning_content": "Hmm" }));
    // Marks in what the user or a tool wrote mean nothing.
    for text in ["<|channel>thought hello", "<channel|> hello", "<|tool_call> hello"] {
        for role in ["user", "tool"] {
            let messages = json!([{ "role": role, "content": text }, { "role": "user", "content": text }]);
            let (_, v) = s.post("/v1/chat/completions", json!({ "messages": messages, "temperature": 0 }));
            assert_eq!(v["choices"][0]["message"], json!({ "role": "assistant", "content": "Hello world" }), "{role}: {text}");
        }
    }
    let begun = json!({ "role": "assistant", "content": "So", "reasoning_content": "hm" });
    let (_, v) = s.post("/apply-template", json!({ "messages": [{ "role": "user", "content": "x" }, begun] }));
    assert_eq!(v["prompt"], "user: x\n<|x|><|channel>thought\nhm<channel|>So");
}

/// Gemma 4's template leaves the start of the reply out after the result of a tool.
#[test]
fn a_reply_of_gemma_always_has_its_start() {
    let (s, _) =
        ask_template("{{ messages[0].content + '<turn|>\n' }}{% if add_generation_prompt and tools %}<|turn>model{{ '\n' }}{% endif %}");
    let prompt = |more: Value| {
        let mut body = json!({ "messages": [{ "role": "user", "content": "x" }] });
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        s.post("/apply-template", body).1["prompt"].clone()
    };
    assert_eq!(prompt(json!({})), "x<turn|>\n<|turn>model\n");
    assert_eq!(prompt(json!({ "tools": light() })), "x<turn|>\n<|turn>model\n");
    assert_eq!(prompt(json!({ "add_generation_prompt": false })), "x<turn|>\n");
}

#[test]
fn reads_the_reasoning_and_the_calls_of_mistral() {
    let s = with_own_marks(
        "{% set name = c.function.name %}{{ '[TOOL_CALLS]' + name + '[ARGS]' }}{{ c.function.arguments | tojson }}",
        "[SYSTEM_PROMPT] [/THINK]",
    );
    let (_, v) = s.chat("mistral", json!({}));
    assert_eq!(v["choices"][0]["message"], json!({ "role": "assistant", "content": "Done!!", "reasoning_content": "Well." }));
    let ev = s.stream("mistral", json!({}));
    assert_eq!((pieces(&ev, "reasoning_content").concat(), pieces(&ev, "content").concat()), ("Well.".into(), "Done!!".into()));
    // Marks in what the user wrote mean nothing.
    for text in ["[THINK] hello", "[/THINK] hello", "[THINK]a[/THINK] [TOOL_CALLS] hello"] {
        assert_eq!(s.chat(text, json!({})).1["choices"][0]["message"], json!({ "role": "assistant", "content": "Hello world" }));
    }
    let (_, v) = s.chat("marked", json!({ "tools": light() }));
    let message = &v["choices"][0]["message"];
    assert_eq!(message["tool_calls"][0]["function"], json!({ "name": "light", "arguments": "{\"on\": false}" }), "{v}");
    let begun = json!({ "role": "assistant", "content": "So", "reasoning_content": "hm" });
    let (_, v) = s.post("/apply-template", json!({ "messages": [{ "role": "user", "content": "x" }, begun] }));
    assert_eq!(v["prompt"], "user: x\n<|x|>[THINK]hm[/THINK]So");
}

#[test]
fn a_model_that_shows_no_format_for_calls_answers_in_text() {
    let template = TEMPLATE.replace(ASKS[0], "").replace(CALLS, "");
    let s = Server::start_model(4096, &model_with(&template), "127.0.0.1", |c| c);
    let (status, v) = s.chat("hello", json!({ "tools": light() }));
    assert_eq!((status, content(&v)), (200, "Hello world"), "{v}");
    // The log is read on another thread, so it can be behind the reply.
    s.until("logged", || s.log().contains("nothing shows how this model writes tool calls"));
    refused(s.chat("hello", json!({ "tools": light(), "tool_choice": "required" })), 400, "E7003");
}

#[test]
fn a_tool_call_always_names_a_known_tool() {
    let s = Server::start(4096);
    let must = json!({ "type": "function", "function": { "name": "light" } });
    for (word, more) in [
        ("wrong", json!({ "tools": light() })),
        ("hello", json!({ "tools": light(), "tool_choice": "required", "chat_template_kwargs": { "enable_thinking": false } })),
        ("think", json!({ "tools": light(), "tool_choice": must })),
    ] {
        let (_, v) = s.chat(word, more);
        let function = &v["choices"][0]["message"]["tool_calls"][0]["function"];
        assert_eq!(function["name"], "light", "{v}");
        let arguments: Value = serde_json::from_str(function["arguments"].as_str().unwrap()).unwrap();
        assert!(arguments["on"].is_boolean());
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
        if word == "think" {
            assert_eq!(v["choices"][0]["message"]["reasoning_content"], "Hm ok");
        }
    }
    // Text that only looked like a call is shown.
    assert_eq!(content(&s.chat("almost", json!({ "tools": light() })).1), "See <tool_ca");
    let (_, v) = s.chat("call", json!({ "tools": light(), "max_tokens": 3 }));
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["choices"][0]["message"], json!({ "role": "assistant", "content": "On it.\n<tool_call>\n{\"name\": \"light\", " }));
    // A reply that is cut in the middle of a call says so.
    let (_, v) = s.chat("call", json!({ "tools": light(), "max_tokens": 4 }));
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], "{\"on\"");
}

#[test]
fn only_local_programs_may_ask_and_only_so_much() {
    let s = Server::start(2048);
    let ask = |lines: &str| reply(s.send(format!("GET /health HTTP/1.1\r\n{lines}\r\n\r\n").as_bytes()));
    let host = format!("Host: 127.0.0.1:{}", s.port);
    assert_eq!(ask(&host).0, 200);
    assert_eq!(ask(&format!("Host: localhost:{}", s.port)).0, 200);
    refused(ask(&format!("Host: evil.example:{}", s.port)), 403, "E7006");
    refused(ask(&format!("{host}\r\nOrigin: https://evil.example")), 403, "E7006");
    refused(ask(&format!("{host}\r\nX: {}", "x".repeat(20_000))), 431, "E7002");
    let many: String = (0..100).map(|i| format!("\r\nX{i}: x")).collect();
    refused(ask(&(host.clone() + &many)), 431, "E7002");
    refused(ask(&format!("{host}\r\nContent-Length: 99999999")), 413, "E7002");
    refused(reply(s.send(b"hello there\r\n\r\n")), 400, "E7002");
}

/// macOS has no other loopback address than 127.0.0.1.
#[cfg(not(target_os = "macos"))]
#[test]
fn answers_on_the_loopback_address_it_was_given() {
    let s = Server::start_with(256, "127.0.0.2", |c| c);
    assert_eq!(content(&s.chat("hello", json!({})).1), "Hello world");
}

/// A number out of a file that Linux keeps for each program.
#[cfg(target_os = "linux")]
fn status(s: &Server, key: &str) -> usize {
    let text = std::fs::read_to_string(format!("/proc/{}/status", s.child.id())).unwrap();
    let line = text.lines().find_map(|l| l.strip_prefix(key)).unwrap();
    line.trim_start_matches(':').split_whitespace().next().unwrap().parse().unwrap()
}

#[cfg(target_os = "linux")]
#[test]
fn large_requests_do_not_add_up_in_memory() {
    let s = Server::start(256);
    let before = status(&s, "VmRSS");
    // Each of these takes more than 300 MB once it is read.
    let body = format!("{{\"messages\":[{}[]]}}", "[],".repeat(5_500_000));
    let all: Vec<_> = (0..4).map(|_| s.open("POST", "/apply-template", &body)).collect();
    all.into_iter().for_each(|r| drop(refused(reply(r), 400, "E7002")));
    let took = (status(&s, "VmHWM") - before) >> 10;
    assert!(took < 900, "{took} MB");
}

/// The arguments of an earlier call take the most memory, because each step reads them into something new.
#[cfg(target_os = "linux")]
#[test]
fn a_large_tool_call_is_not_kept_twice() {
    let s = Server::start(256);
    let before = status(&s, "VmRSS");
    let arguments = format!("[{}1]", "{\"\":1},".repeat(1_000_000));
    let call = json!({ "type": "function", "function": { "name": "f", "arguments": arguments } });
    let body = json!({ "messages": [{ "role": "assistant", "content": "", "tool_calls": [call] }, { "role": "user", "content": "x" }] });
    let (code, _) = s.post("/apply-template", body);
    let took = (status(&s, "VmHWM") - before) >> 10;
    assert!(code == 200 && took < 1000, "{code} {took} MB");
}

/// A request of which only the head arrives.
fn head_only(s: &Server, length: usize) -> TcpStream {
    let host = format!("{}:{}", s.host, s.port);
    s.send(format!("POST /tokenize HTTP/1.1\r\nHost: {host}\r\nContent-Length: {length}\r\n\r\n").as_bytes())
}

#[cfg(target_os = "linux")]
#[test]
fn a_body_is_read_when_there_is_room_for_it() {
    let s = Server::start(256);
    let before = status(&s, "VmRSS");
    let part = "a".repeat(8 << 20);
    std::thread::scope(|scope| {
        for _ in 0..24 {
            scope.spawn(|| {
                // The last byte is missing, so all of them would be in memory together.
                let mut c = head_only(&s, part.len() + 1);
                c.set_write_timeout(Some(Duration::from_secs(1))).unwrap();
                let _ = c.write_all(part.as_bytes());
                std::thread::sleep(Duration::from_secs(1));
            });
        }
    });
    let took = (status(&s, "VmHWM") - before) >> 10;
    // Together they are 192 MB. The memory of a body that is gone can stay with the program for a while.
    assert!(took < 100, "{took} MB");
}

#[test]
fn a_body_that_never_comes_gives_its_room_back() {
    let s = Server::start(256);
    let asked = Instant::now();
    let host = format!("{}:{}", s.host, s.port);
    let head = format!("POST /tokenize HTTP/1.1\r\nHost: {host}\r\nContent-Length: {}\r\nExpect: 100-continue\r\n\r\n", 16 << 20);
    let mut never = s.send(head.as_bytes());
    // Once this arrives, all the room belongs to that request.
    never.read_exact(&mut [0; GO_ON.len()]).unwrap();
    assert_eq!(content(&s.chat("hello", json!({})).1), "Hello world");
    assert!(asked.elapsed() < Duration::from_secs(25), "{:?}", asked.elapsed());
    drop(never);
}

#[test]
fn silent_connections_keep_nobody_out() {
    let s = Server::start(256);
    let asked = Instant::now();
    let silent: Vec<_> = (0..300).map(|i| s.send(if i % 2 == 0 { b"" } else { b"GET /health HT" })).collect();
    assert_eq!(s.get("/health").0, 200);
    assert_eq!(content(&s.chat("hello", json!({})).1), "Hello world");
    // One that waits alone is not kept for long either.
    assert_eq!(silent.last().unwrap().read(&mut [0]).unwrap_or(0), 0);
    assert!(asked.elapsed() < Duration::from_secs(25), "{:?}", asked.elapsed());
}

#[cfg(target_os = "linux")]
#[test]
fn only_so_many_connections_are_open_at_once() {
    let s = Server::start(256);
    let open = || std::fs::read_dir(format!("/proc/{}/fd", s.child.id())).unwrap().count();
    let (own, done, most) = (open(), AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while done.load(Ordering::Relaxed) < 4 {
                most.fetch_max(open(), Ordering::Relaxed);
            }
        });
        for _ in 0..4 {
            scope.spawn(|| {
                let _silent: Vec<_> = (0..200).map(|_| s.send(b"")).collect();
                most.fetch_max(open(), Ordering::Relaxed);
                done.fetch_add(1, Ordering::Relaxed);
            });
        }
    });
    let most = most.into_inner();
    assert!(most < own + 300, "{most}");
    assert_eq!(s.get("/health").0, 200);
}

#[test]
fn health_is_answered_when_every_place_is_taken() {
    let s = Server::start(256);
    let (taken, answer) = (RefCell::new(Vec::new()), RefCell::new((0, Value::Null)));
    s.until("full", || {
        // Asking takes a place for a moment, so that one of these can be refused. The next round makes up for it.
        taken.borrow_mut().extend((0..64).map(|_| head_only(&s, 1)));
        *answer.borrow_mut() = s.get("/props");
        answer.borrow().0 == 503
    });
    for path in ["/health", "/v1/health"] {
        assert_eq!(s.get(path).0, 200, "{path}");
    }
    refused(answer.take(), 503, "E7004");
    drop(taken);
    s.until("free", || s.get("/props").0 == 200);
}

#[test]
fn a_client_that_is_done_sending_still_gets_its_reply() {
    let s = Server::start(LONG);
    let done = |word: &str, more: Value| {
        let c = s.open_chat(word, more);
        c.shutdown(std::net::Shutdown::Write).unwrap();
        c
    };
    let mut first = done("loop", json!({ "stream": true }));
    wait_for_text(&mut first);
    // These wait behind the first one. One of the two that are done sending leaves.
    let mut usual = s.open_chat("hello", json!({}));
    let (mut stays, leaves) = (done("hello", json!({})), done("hello", json!({})));
    let mut sign = [0; GO_ON.len()];
    stays.read_exact(&mut sign).unwrap();
    assert_eq!(sign, GO_ON);
    drop(leaves);
    // No sign goes into a reply that has begun.
    let mut part = vec![0; 1 << 20];
    let n = first.read(&mut part).unwrap();
    assert!(n > 0 && !String::from_utf8_lossy(&part[..n]).contains("Continue"));
    std::thread::sleep(Duration::from_secs(5));
    drop(first);
    assert_eq!(content(&reply(stays).1), "Hello world");
    // Some clients take an interim reply that they didn't ask for as an error.
    let mut whole = Vec::new();
    usual.read_to_end(&mut whole).unwrap();
    assert!(whole.starts_with(b"HTTP/1.1 200"), "{}", String::from_utf8_lossy(&whole));
    // This one comes after the client that left, which got none.
    assert_eq!(content(&s.chat("hello", json!({})).1), "Hello world");
    s.until("logged", || s.log().matches("generated 5 tokens").count() == 3);
    assert_eq!(s.log().matches("from the cache)").count(), 4, "{}", s.log());
}

#[test]
fn a_key_keeps_others_out() {
    let s = Server::start_with(256, "127.0.0.1", |mut c| {
        c.env("LLAMA_API_KEY", "marzipan");
        c
    });
    let ask = |method: &str, path: &str, line: &str| {
        let body = if method == "POST" { chat_body("hello", json!({})).to_string() } else { String::new() };
        let head = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Length: {}\r\n{line}\r\n", s.port, body.len());
        read_all(s.send((head + &body).as_bytes()))
    };
    for (method, path) in
        [("GET", "/props"), ("GET", "/v1/models"), ("GET", "/models/sse"), ("GET", "/x"), ("POST", "/v1/chat/completions")]
    {
        for line in ["", "Authorization: Bearer marzipam\r\n"] {
            let (status, _, body) = ask(method, path, line);
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!((status, &body["error"]["type"]), (401, &json!("authentication_error")), "{path}");
        }
        let (status, ..) = ask(method, path, "Authorization: Bearer marzipan\r\n");
        assert_eq!(status, if path == "/x" { 404 } else { 200 }, "{path}");
    }
    assert_eq!(s.get("/health"), (200, json!({ "status": "ok" })));
    assert!(!s.log().contains("marzipan"));
}

#[test]
fn a_value_of_the_file_that_no_request_could_have_is_not_used() {
    let file = |penalty| model_and_numbers(TEMPLATE, &[("general.sampling.penalty_repeat", penalty), ("general.sampling.temp", 0.5)]);
    for (penalty, used) in [(1000.0, false), (0.0, false), (f32::NAN, false), (1.5, true)] {
        let s = Server::start_model(256, &file(penalty), "127.0.0.1", |c| c);
        let (status, v) = s.chat("hello", json!({}));
        assert_eq!(status, 200, "{v}");
        let warned = || s.log().contains("'penalty_repeat', which is out of range");
        if !used {
            s.until("warned", warned);
        }
        assert_eq!(warned(), !used, "{}", s.log());
        let params = &s.get("/props").1["default_generation_settings"]["params"];
        assert_eq!((&params["repeat_penalty"], &params["temperature"]), (&json!(if used { 1.5 } else { 1.0 }), &json!(0.5)));
    }
}

#[test]
fn a_client_that_reads_nothing_holds_nobody_up() {
    let s = Server::start(256);
    // It fills all the room there is for requests, and its reply is too large for the buffers on the way.
    let (start, end) = ("{\"messages\":[{\"role\":\"user\",\"content\":\"", "\"}]}");
    let body = format!("{start}{}{end}", "a".repeat((16 << 20) - start.len() - end.len()));
    let slow = s.open("POST", "/apply-template", &body);
    // The reply has begun.
    assert!(slow.peek(&mut [0]).unwrap() > 0);
    let asked = Instant::now();
    assert_eq!(content(&s.chat("hello", json!({})).1), "Hello world");
    assert!(asked.elapsed() < Duration::from_secs(100), "{:?}", asked.elapsed());
    drop(slow);
}

/// Nothing is written while the prompt is read, so only the closed connection shows that nobody waits any more.
#[test]
fn a_client_that_leaves_during_the_prompt_of_a_stream_stops_it() {
    let s = Server::start(LONG);
    let body = chat_body(&format!("{} loop", "x".repeat(LONG - 1000)), json!({ "stream": true })).to_string();
    for (i, version) in ["1.1", "1.0"].into_iter().enumerate() {
        let host = format!("{}:{}", s.host, s.port);
        let head = format!("POST /v1/chat/completions HTTP/{version}\r\nHost: {host}\r\nContent-Length: {}\r\n\r\n", body.len());
        let mut leaves = s.send((head + &body).as_bytes());
        let mut seen = Vec::new();
        while !seen.ends_with(b"\r\n\r\n") {
            let mut byte = [0];
            leaves.read_exact(&mut byte).unwrap();
            seen.extend(byte);
        }
        drop(leaves);
        assert_eq!(content(&s.chat("hello", json!({})).1), "Hello world");
        // It never came to the first token.
        s.until("logged", || s.log().matches("generated 5 tokens").count() == i + 1);
        assert_eq!(s.log().matches("cancelled after 0 tokens").count(), i + 1, "HTTP/{version}: {}", s.log());
    }
}

/// A reply that nobody can cancel must not start, so everything that can fail comes before it is in the queue.
#[cfg(target_os = "linux")]
#[test]
fn a_connection_without_a_second_handle_starts_no_reply() {
    const HANDLES: usize = 40;
    let s = Server::start_with(LONG, "127.0.0.1", |c| {
        let mut sh = Command::new("sh");
        sh.arg("-c").arg(format!("ulimit -n {HANDLES}; exec \"$0\" \"$@\"")).arg(c.get_program()).args(c.get_args());
        sh.envs(c.get_envs().filter_map(|(k, v)| Some((k, v?))));
        sh.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
        sh
    });
    // The limit is one on their numbers. A handle with a higher number, which whatever started the tests can leave open,
    // takes nothing from it.
    let number = |e: &std::io::Result<std::fs::DirEntry>| e.as_ref().unwrap().file_name().to_str().unwrap().parse::<usize>().unwrap();
    let handles = || std::fs::read_dir(format!("/proc/{}/fd", s.child.id())).unwrap().filter(|e| number(e) < HANDLES);
    let open = || handles().count();
    // The server opens files for a moment while it starts. Once it has replied it is done with that.
    assert_eq!(content(&s.chat("hello", json!({})).1), "Hello world");
    let is_socket = |e: std::io::Result<std::fs::DirEntry>| {
        std::fs::read_link(e.unwrap().path()).is_ok_and(|to| to.to_string_lossy().starts_with("socket:"))
    };
    let sockets = || handles().filter_map(|e| is_socket(e).then_some(())).count();
    // The connections before this one have ended, and only the listener is left.
    s.until("alone", || sockets() == 1);
    // All at once, because the server doesn't keep a silent connection for long.
    let idle: Vec<_> = (open()..HANDLES - 1).map(|_| s.send(b"")).collect();
    s.until("connected", || sockets() == 1 + idle.len() && open() == HANDLES - 1);
    let mut lost = s.open_chat("loop", json!({}));
    let end = lost.read(&mut [0; 16]).or_else(|e| if e.kind() == std::io::ErrorKind::ConnectionReset { Ok(0) } else { Err(e) });
    assert_eq!(end.expect("the server closes the connection"), 0, "there was a second handle");
    drop(idle);
    assert_eq!(content(&s.chat("hello", json!({})).1), "Hello world");
    s.until("logged", || s.log().matches("generated 5 tokens").count() == 2);
    assert!(!s.log().contains("cancelled") && s.log().matches("from the cache)").count() == 2, "{}", s.log());
}

#[test]
fn the_log_holds_no_text_of_requests() {
    let s = Server::start(256);
    let secret = "marzipan";
    s.chat(&format!("{secret} hello"), json!({}));
    s.chat(&secret.repeat(100), json!({}));
    s.chat("hello", json!({ secret: 1, "max_tokens": secret }));
    s.post("/tokenize", json!({ "content": secret }));
    reply(s.open("POST", "/v1/completions", &format!("{{{secret}")));
    s.get(&format!("/{secret}"));
    s.until("logged", || s.log().contains("generated 5 tokens"));
    assert!(!s.log().contains(secret), "{}", s.log());
}

#[test]
fn says_why_it_cannot_start() {
    let dir = Dir::new();
    let model = dir.0.join("tiny.gguf");
    let fails = |args: &[&str]| {
        let out = command(&model, args).output().unwrap();
        assert!(!out.status.success());
        String::from_utf8(out.stderr).unwrap()
    };
    assert!(fails(&["--port", "0"]).contains("error"));
    std::fs::write(&model, b"GGUF but not really").unwrap();
    assert!(fails(&["--port", "0"]).contains("error: E"));
    std::fs::write(&model, model_file()).unwrap();
    let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    assert!(fails(&["--port", &port]).contains("couldn't bind HTTP server socket"));
    assert!(fails(&["--port", "0", "--host", "0.0.0.0"]).contains("E7006"));
    assert!(fails(&["--port", "0", "-ctk", "q5_0", "-ctv", "q5_0"]).contains("E7003"));
    assert!(fails(&["--port", "0", "-ctk", "q4_0", "-ctv", "q8_0"]).contains("E7003"));
    assert!(fails(&["--port", "0", "--mmproj", "x"]).contains("--mmproj"));
}

#[test]
fn starts_with_the_cache_type_draggy_asks_for_on_a_small_card() {
    let dir = Dir::new();
    let model = dir.0.join("tiny.gguf");
    std::fs::write(&model, model_file()).unwrap();
    let mut child = command(&model, &["--port", "0", "-c", "256", "-ctk", "q4_0", "-ctv", "q4_0"]).spawn().unwrap();
    let lines = BufReader::new(child.stderr.take().unwrap()).lines().map_while(Result::ok);
    let mut said = String::new();
    for line in lines {
        said.push_str(&(line.clone() + "\n"));
        if line.starts_with("listening on") {
            break;
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    assert!(said.contains("there is no q4_0 cache") && said.contains("listening on"), "{said}");
}

#[cfg(unix)]
#[test]
fn a_stop_signal_ends_replies_and_the_program() {
    let mut s = Server::start(LONG);
    let mut running = s.open_chat("loop", json!({ "stream": true }));
    wait_for_text(&mut running);
    let waiting = s.open_chat("hello", json!({}));
    // Connections are accepted in their order, so the one before this has been too.
    assert_eq!(s.get("/health").0, 200);
    assert!(Command::new("kill").arg(s.child.id().to_string()).status().unwrap().success());
    refused(reply(waiting), 503, "E4001");
    let mut rest = String::new();
    let _ = running.read_to_string(&mut rest);
    assert!(rest.contains("the server is stopping") && !rest.contains("[DONE]"), "{}", &rest[rest.len().saturating_sub(300)..]);
    assert_eq!(s.child.wait().unwrap().code(), Some(0));
}

#[test]
fn answers_at_the_other_names_of_llama_server() {
    let s = Server::start_with(256, "127.0.0.1", |mut c| {
        c.env("LLAMA_API_KEY", "k");
        c
    });
    assert_eq!(s.get("/v1/health"), (200, json!({ "status": "ok" })));
    // The others still need the key.
    assert_eq!(s.get("/models").0, 401);
    let s = Server::start(256);
    assert_eq!(s.get("/models").0, 200);
    assert_eq!(s.post("/chat/completions", chat_body("hello", json!({}))).0, 200);
}

#[test]
fn handles_utf8_stop_boundaries_malformed_schemas_and_http_framing() {
    let s = Server::start(256);

    // Multi-byte UTF-8 ("€" split across <0xE2>, <0x82>, <0xAC>) with stop strings.
    assert_eq!(pieces(&s.stream("euro", json!({ "stop": ["€6"] })), "content").concat(), "€5");
    assert_eq!(pieces(&s.stream("euro", json!({ "stop": ["€"] })), "content").concat(), "");
    assert_eq!(pieces(&s.stream("euro", json!({ "stop": ["€5"] })), "content").concat(), "");
    let (_, v) = s.chat("euro", json!({ "stop": ["€6"] }));
    assert_eq!(content(&v), "€5");

    // Malformed json_schema inputs return 400 and leave the server healthy.
    for (schema, code) in [
        (json!(123), "E7002"),
        (json!("not-a-schema"), "E7002"),
        (json!({ "type": "bogus" }), "E7002"),
        (json!({ "$ref": "#/does/not/exist" }), "E7003"),
        (json!({ "type": "object", "properties": 42 }), "E7002"),
        (json!({ "enum": [] }), "E7002"),
    ] {
        refused(s.chat("hello", json!({ "json_schema": schema })), 400, code);
    }
    assert_eq!(s.get("/health").0, 200);

    // Malformed HTTP framing: chunked body, duplicate/invalid Content-Length, oversized headers/body.
    let host = format!("Host: 127.0.0.1:{}", s.port);
    let raw = |req: &str| reply(s.send(req.as_bytes()));
    refused(raw(&format!("POST /v1/chat/completions HTTP/1.1\r\n{host}\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n")), 411, "E7002");
    refused(
        raw(&format!("POST /v1/chat/completions HTTP/1.1\r\n{host}\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{{}}")),
        400,
        "E7002",
    );
    refused(raw(&format!("POST /v1/chat/completions HTTP/1.1\r\n{host}\r\nContent-Length: -1\r\n\r\n")), 400, "E7002");
    refused(raw(&format!("POST /v1/chat/completions HTTP/1.1\r\n{host}\r\nContent-Length: abc\r\n\r\n")), 400, "E7002");
    refused(raw(&format!("GET /health HTTP/1.1\r\n{host}\r\nX-Pad: {}\r\n\r\n", "a".repeat(16 << 10))), 431, "E7002");
    let many_headers: String = (0..65).map(|i| format!("X-{i}: v\r\n")).collect();
    refused(raw(&format!("GET /health HTTP/1.1\r\n{host}\r\n{many_headers}\r\n")), 431, "E7002");
    refused(raw(&format!("POST /v1/chat/completions HTTP/1.1\r\n{host}\r\nContent-Length: {}\r\n\r\n", (16 << 20) + 1)), 413, "E7002");
    assert_eq!(content(&s.chat("hello", json!({})).1), "Hello world");
}

#[test]
fn reports_all_timings_and_usage_fields() {
    let s = Server::start(256);
    let (status, v) = s.chat("hello", json!({}));
    assert_eq!(status, 200);
    let usage = &v["usage"];
    let prompt_tokens = usage["prompt_tokens"].as_u64().unwrap();
    let completion_tokens = usage["completion_tokens"].as_u64().unwrap();
    let total_tokens = usage["total_tokens"].as_u64().unwrap();
    assert_eq!(total_tokens, prompt_tokens + completion_tokens);
    let timings = &v["timings"];
    assert_eq!(timings["prompt_n"].as_u64().unwrap(), prompt_tokens);
    assert_eq!(timings["predicted_n"].as_u64().unwrap(), completion_tokens);
    for key in ["prompt_ms", "prompt_per_second", "predicted_ms", "predicted_per_second"] {
        assert!(timings[key].as_f64().is_some_and(|x| x.is_finite() && x >= 0.0), "{key}: {timings}");
    }
}

/// What a server logs until its model is loaded.
fn load_log(mut command: Command) -> String {
    let mut child = command.spawn().unwrap();
    let mut log = String::new();
    for line in BufReader::new(child.stderr.take().unwrap()).lines().map_while(Result::ok) {
        log.push_str(&(line.clone() + "\n"));
        if line.contains("model loaded") {
            break;
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    log
}

// llama-server's -ngl is `auto` when it is left out, and Draggy leaves it out unless the user set a count.
#[test]
fn a_server_told_nothing_about_the_gpu_looks_for_one() {
    let dir = Dir::new();
    let model = dir.0.join("tiny.gguf");
    std::fs::write(&model, model_file()).unwrap();
    let plain = || {
        let mut c = Command::new(env!("CARGO_BIN_EXE_draggy-engine"));
        c.arg("serve").arg("-m").arg(&model).args(["-t", "2", "--port", "0"]).stdin(Stdio::null()).stdout(Stdio::null());
        c.stderr(Stdio::piped()).env("DRAGGY_ENGINE_HOME", model.with_file_name("home"));
        c.env_remove("LLAMA_API_KEY").env_remove("DRAGGY_BACKEND");
        c
    };
    // Which backend it is depends on the machine, and one that can't run the whole model says that it is the CPU.
    let log = load_log(plain());
    assert!(log.contains("backend: "), "{log}");
    let mut named = plain();
    named.env("DRAGGY_BACKEND", "cpu");
    let log = load_log(named);
    assert!(!log.contains("backend: ") && !log.contains("offloaded"), "{log}");
}

#[test]
fn layers_for_the_gpu_pick_a_backend_and_a_named_one_wins() {
    let dir = Dir::new();
    let model = dir.0.join("tiny.gguf");
    std::fs::write(&model, model_file()).unwrap();
    let asked = |ngl| {
        let mut c = command_with_layers(&model, ngl, &["--port", "0"]);
        c.env_remove("DRAGGY_BACKEND");
        c
    };
    // Which backend it is depends on the machine, and one without a GPU says that it is the CPU.
    let log = load_log(asked("99"));
    assert!(log.contains("backend: "), "{log}");
    let mut named = asked("99");
    named.env("DRAGGY_BACKEND", "cpu");
    let log = load_log(named);
    assert!(!log.contains("backend: ") && log.contains("load_tensors: offloaded 0/"), "{log}");
    let log = load_log(asked("0"));
    assert!(!log.contains("backend: ") && !log.contains("offloaded"), "{log}");
}
