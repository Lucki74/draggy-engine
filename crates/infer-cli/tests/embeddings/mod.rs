//! `serve --embedding` with a small made-up model, compared with answers recorded from llama-server.

#[path = "../../../infer-core/tests/common/mod.rs"]
mod made_up;

use super::*;
use made_up::encoder::nomic_first;

/// The arguments with which Draggy starts llama-server for document search.
const DRAGGY: [&str; 13] = ["--embedding", "-c", "8192", "--parallel", "4", "-b", "2048", "-ub", "2048", "-t", "2", "-tb", "2"];

/// `serve` for the model of `c` and with its folder, but with these arguments.
fn with_args(c: Command, args: &[&str]) -> Command {
    let mut new = Command::new(c.get_program());
    new.args(c.get_args().take(3)).args(["--host", "127.0.0.1", "--port", "0"]).args(args);
    new.envs(c.get_envs().filter_map(|(k, v)| Some((k, v?))));
    new.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
    new
}

fn start(args: &[&str]) -> Server {
    Server::start_model(0, &nomic_first().bytes(), "127.0.0.1", |c| with_args(c, args))
}

fn vector(row: &Value) -> Vec<f32> {
    let Some(text) = row["embedding"].as_str() else { return serde_json::from_value(row["embedding"].clone()).unwrap() };
    let letter = |c: u8| match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => 0,
    };
    let of_four = |four: &[u8]| four.iter().fold(0u32, |bits, c| bits << 6 | letter(*c) as u32).to_be_bytes();
    let bytes: Vec<u8> = text.as_bytes().chunks(4).flat_map(|four| of_four(four).into_iter().skip(1)).collect();
    bytes.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// What has to be the same as in llama-server, without the numbers and the words of an error.
fn outline(reply: &Value, model: &str) -> Value {
    let mut v = reply.clone();
    if let Some(error) = v.get("error") {
        return json!({ "code": error["code"], "type": error["type"] });
    }
    v["data"].as_array_mut().unwrap().iter_mut().for_each(|row| row["embedding"] = json!(row["embedding"].is_string()));
    if v["model"] == model {
        v["model"] = json!("PATH");
    }
    v
}

#[test]
fn vectors_come_as_from_llama_server() {
    let s = start(&DRAGGY);
    let all: Value = serde_json::from_str(include_str!("llama.json")).unwrap();
    let path = s._dir.0.join("tiny.gguf").to_string_lossy().into_owned();
    let mut alone = None;
    for row in all["replies:nomic_first"].as_array().unwrap() {
        let [body, status, want] = row.as_array().unwrap().as_slice() else { panic!("{row}") };
        let shown: String = body.to_string().chars().take(80).collect();
        let (got_status, got) = s.post("/v1/embeddings", body.clone());
        assert_eq!((json!(got_status), outline(&got, &path)), (status.clone(), outline(want, "PATH")), "{shown}");
        for (got, want) in got["data"].as_array().into_iter().flatten().zip(want["data"].as_array().into_iter().flatten()) {
            assert!(made_up::compare::largest_gap(&vector(got), &vector(want)) < 1e-3, "{shown}");
        }
        // The same text gives the same bits, as numbers and as base64.
        if body["input"] == "a cat" && status == 200 {
            let v = vector(&got["data"][0]);
            assert_eq!(*alone.get_or_insert(v.clone()), v, "{shown}");
        }
    }
    assert!(!s.log().contains("failed"), "{}", s.log());
    assert!(s.log().contains("srv    load_model: model loaded in "), "{}", s.log());
}

#[test]
fn an_embedding_server_does_nothing_else() {
    let s = start(&DRAGGY);
    let ask = |body| s.post("/v1/embeddings", body);
    let texts = |n| json!({ "input": vec![""; n] });
    assert_eq!(ask(texts(2048)).1["data"].as_array().unwrap().len(), 2048);
    assert!(refused(ask(texts(2049)), 400, "E7002").contains("2049"));
    // The size of the vectors and their length are those of the model.
    assert_eq!(ask(json!({ "input": "a", "dimensions": 64, "embd_normalize": 2, "encoding_format": null })).0, 200);
    refused(ask(json!({ "input": "a", "dimensions": 8 })), 400, "E7003");
    refused(ask(json!({ "input": "a", "embd_normalize": -1 })), 400, "E7003");
    refused(ask(json!({ "input": [5, "cat"] })), 400, "E7002");
    for path in ["/v1/chat/completions", "/v1/completions"] {
        let (status, v) = s.post(path, chat_body("hello", json!({ "prompt": "hello" })));
        assert_eq!((status, &v["error"]["type"]), (501, &json!("not_supported_error")), "{v}");
    }
    for path in ["/embedding", "/embeddings", "/tokenize"] {
        assert_eq!(s.post(path, json!({ "content": "a" })).0, 404);
    }
    let (status, v) = Server::start(256).post("/v1/embeddings", json!({ "input": "a" }));
    assert_eq!((status, &v["error"]["type"]), (501, &json!("not_supported_error")), "{v}");
    assert!(!s.log().contains("hello"));
}

#[test]
fn the_model_is_listed_with_its_context() {
    let s = start(&DRAGGY);
    let (status, v) = s.get("/v1/models");
    assert_eq!(status, 200, "{v}");
    assert_eq!(v["models"][0]["capabilities"], json!(["embedding"]));
    let meta = &v["data"][0]["meta"];
    assert_eq!(meta["n_embd"], 64);
    assert!(meta["n_ctx"].as_u64().unwrap() > 0, "{v}");
}

#[test]
fn the_load_feed_says_when_the_model_is_loaded() {
    let s = start(&DRAGGY);
    let request = format!("GET /models/sse HTTP/1.0\r\nHost: 127.0.0.1:{}\r\n\r\n", s.port);
    let (status, _, feed) = read_all(s.send(request.as_bytes()));
    assert_eq!(status, 200);
    let feed = String::from_utf8(feed).unwrap();
    let event: Value = serde_json::from_str(feed.trim().strip_prefix("data: ").unwrap()).unwrap();
    assert_eq!(event["data"]["status"], "loaded");
}

#[test]
fn the_context_limits_the_length_of_a_text() {
    let ids = |n| json!({ "input": vec![5; n] });
    let s = start(&["--embeddings", "-c", "1024", "-np", "4", "--pooling", "cls"]);
    assert_eq!(s.post("/v1/embeddings", ids(256)).0, 200);
    let message = refused(s.post("/v1/embeddings", ids(257)), 400, "E2202");
    assert!(message.contains("257") && message.contains("256"), "{message}");
    let s = start(&["--embedding"]);
    assert_eq!(s.post("/v1/embeddings", ids(2048)).0, 200);
}

/// A request that the model is at work on, with so many tokens that it ends only when it is cancelled.
fn endless(s: &Server) -> TcpStream {
    let request = s.open("POST", "/v1/embeddings", &json!({ "input": vec![vec![5; 2048]; 2048] }).to_string());
    s.until("at work", || s.log().contains("computing 2048 texts with 4194304 tokens"));
    request
}

#[test]
fn a_client_that_leaves_stops_the_work() {
    let s = start(&DRAGGY);
    let gone = endless(&s);
    assert!(!s.log().contains("cancelled"), "{}", s.log());
    drop(gone);
    assert_eq!(s.post("/v1/embeddings", json!({ "input": "a cat" })).0, 200);
    s.until("cancelled", || s.log().contains("ms: 2048 texts with 4194304 tokens"));
    let log = s.log();
    assert!(!log.contains("2048 texts with 4194304 tokens in") && !log.contains("failed"), "{log}");
}

#[test]
fn a_full_line_answers_as_it_does_for_chat() {
    let s = start(&DRAGGY);
    let first = endless(&s);
    // The model is busy and nobody waits, so there is room for 32 of these.
    let asks: Vec<TcpStream> = (0..40).map(|_| s.open("POST", "/v1/embeddings", &json!({ "input": "a cat" }).to_string())).collect();
    asks.iter().for_each(|a| a.set_nonblocking(true).unwrap());
    let answered = |a: &TcpStream| a.peek(&mut [0]).is_ok();
    s.until("refused", || asks.iter().filter(|a| answered(a)).count() == 8);
    let (refusals, waiting): (Vec<_>, Vec<_>) = asks.into_iter().partition(answered);
    assert_eq!(s.get("/health").0, 200);
    drop(first);
    let blocking = |a: TcpStream| a.set_nonblocking(false).map(|_| a).unwrap();
    for a in refusals {
        refused(reply(blocking(a)), 503, "E7004");
    }
    for a in waiting {
        assert_eq!(reply(blocking(a)).0, 200);
    }
}

#[test]
fn says_why_it_cannot_start_with_a_model() {
    let dir = Dir::new();
    let (text, vectors) = (dir.0.join("text.gguf"), dir.0.join("vectors.gguf"));
    std::fs::write(&text, model_file()).unwrap();
    std::fs::write(&vectors, nomic_first().bytes()).unwrap();
    let fails = |model: &PathBuf, args: &[&str]| {
        let out = command(model, &[&["--port", "0"], args].concat()).output().unwrap();
        assert!(!out.status.success());
        String::from_utf8(out.stderr).unwrap()
    };
    assert!(fails(&text, &["--embedding"]).contains("unsupported embedding model architecture"));
    assert!(fails(&vectors, &[]).contains("nomic-bert"));
    assert!(fails(&vectors, &["--embedding", "--pooling", "mean"]).contains("cls pooling"));
    assert!(fails(&text, &["--pooling", "mean"]).contains("--embedding"));
    assert!(fails(&text, &["--parallel", "2"]).contains("--parallel 1"));
}
