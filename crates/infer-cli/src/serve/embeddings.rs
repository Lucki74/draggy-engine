//! `serve --embedding`: answers `/v1/embeddings` with the vectors of an embedding model, computed on the CPU.

use super::api::{self, field, invalid, text, unsupported, whole, Answer, Refusal};
use super::worker::{stopping, Queue, Waits};
use super::{http, say, Incoming, ServeArgs, Server};
use infer_core::embed::Embedder;
use infer_core::{Code, Error, Result};
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::io;
use std::net::TcpStream;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

pub const PATH: &str = "/v1/embeddings";
/// Most texts of one request, as in Draggy's own API. Without a limit the vectors of many empty texts would fill the memory.
const MAX_TEXTS: usize = 2048;

type Vectors = Vec<Vec<f32>>;

/// The part of a server that has an embedding model.
#[derive(Default)]
pub struct Embeddings {
    loaded: OnceLock<Loaded>,
    pub queue: Queue<Job>,
}

struct Loaded {
    model: Embedder,
    /// The most tokens a text can have.
    longest: usize,
}

/// Texts that wait for their vectors.
pub struct Job {
    texts: Vec<Vec<u32>>,
    reply: Sender<Result<Vectors>>,
    /// Set when nobody waits for the reply any more.
    cancel: Arc<AtomicBool>,
}

impl Waits for Job {
    fn cancel(&self) -> &Arc<AtomicBool> {
        &self.cancel
    }

    fn fail(&self, e: Error) {
        let _ = self.reply.send(Err(e));
    }
}

pub fn not_here(message: &str) -> Refusal {
    Refusal::new(501, Error::new(Code::Unsupported, message))
}

impl Embeddings {
    pub fn ready(&self) -> bool {
        self.loaded.get().is_some()
    }

    /// Loads the model and answers jobs until the program ends.
    pub fn work(&self, args: &ServeArgs) -> Result<()> {
        let start = Instant::now();
        let model = Embedder::load(&args.model)?;
        if let Some(asked) = args.pooling.as_deref().filter(|p| *p != model.pooling()) {
            let message = format!("this model has {} pooling, which can't be changed to {asked}", model.pooling());
            return Err(Error::new(Code::Unsupported, message));
        }
        // llama-server gives each of its parallel requests an equal part of the context.
        let longest = match args.ctx_size {
            0 => model.max_tokens(),
            n => (n / args.parallel as usize).min(model.max_tokens()),
        };
        say(format_args!("srv    load_model: model loaded in {:.1} s for texts of up to {longest} tokens", start.elapsed().as_secs_f64()));
        let model = &self.loaded.get_or_init(|| Loaded { model, longest }).model;
        loop {
            let job = self.queue.pop();
            if job.cancel.load(Ordering::Relaxed) {
                continue;
            }
            let (n, tokens) = (job.texts.len(), count(&job.texts));
            say(format_args!("computing {n} texts with {tokens} tokens"));
            let start = Instant::now();
            let outcome = catch_unwind(AssertUnwindSafe(|| model.embed_until(&job.texts, &job.cancel)))
                .unwrap_or_else(|_| Err(Error::new(Code::Backend, "the engine failed while it computed these vectors")));
            let ms = start.elapsed().as_millis();
            match outcome {
                Ok(vectors) => {
                    say(format_args!("{n} texts with {tokens} tokens in {ms} ms"));
                    let _ = job.reply.send(Ok(vectors));
                }
                Err(e) if e.code == Code::Cancelled => {
                    say(format_args!("cancelled after {ms} ms: {n} texts with {tokens} tokens"));
                    job.fail(stopping());
                }
                Err(e) => {
                    say(format_args!("vectors failed after {ms} ms: {e}"));
                    job.fail(e.logged());
                }
            }
        }
    }

    pub fn route(&self, server: &Server, sock: &mut TcpStream, mut r: http::Head) -> io::Result<Answer<()>> {
        // The feed is for the time before the model is there, so it comes before the check for that.
        if r.is("GET", "/models/sse") {
            return server.while_there(sock, false, |sock, client| server.follow_load(sock, r.http11, client.cancel).map(Ok));
        }
        match (r.method.as_str(), r.path.as_str()) {
            ("GET", "/v1/models") | ("POST", PATH) => {}
            ("POST", "/v1/chat/completions" | "/v1/completions") => {
                return Ok(Err(not_here("this server was started with --embedding and writes no text")))
            }
            _ => return Ok(Err(Refusal::not_found())),
        }
        let Some(loaded) = self.loaded.get() else { return Ok(Err(Refusal::loading())) };
        let body = match server.body(sock, &mut r)? {
            Ok(body) => body,
            Err(refusal) => return Ok(Err(refusal)),
        };
        if r.path == "/v1/models" {
            let model = &loaded.model;
            let meta = json!({ "n_vocab": model.tok.tokens.len(), "n_ctx": loaded.longest, "n_embd": model.dim() });
            return http::reply(sock, 200, &api::model_list(&server.path, super::now(), meta, "embedding").to_string()).map(Ok);
        }
        server.while_there(sock, r.http11, |sock, client| {
            let wanted = api::parse_body(&body.bytes).and_then(|b| loaded.read(&b, &server.path));
            drop(body);
            let (texts, form) = match wanted {
                Ok(wanted) => wanted,
                Err(refusal) => return Ok(Err(refusal)),
            };
            let tokens = count(&texts);
            let (reply, events) = channel();
            if let Err(e) = self.queue.push(Job { texts, reply, cancel: client.cancel.clone() }) {
                return Ok(Err(e.into()));
            }
            match (Incoming { events, client }).next()? {
                Ok(vectors) => {
                    let reply = form.write(&vectors, tokens)?;
                    client.talk.begin();
                    http::reply(sock, 200, &reply).map(Ok)
                }
                Err(e) => Ok(Err(e.into())),
            }
        })
    }
}

fn count(texts: &[Vec<u32>]) -> usize {
    texts.iter().map(Vec::len).sum()
}

impl Loaded {
    fn read(&self, body: &Map<String, Value>, path: &str) -> Answer<(Vec<Vec<u32>>, Form)> {
        let dim = self.model.dim();
        if whole(body, "dimensions")?.is_some_and(|n| n != dim as i64) {
            return Err(unsupported(format!("field 'dimensions' can only be {dim}, the size of this model's vectors")));
        }
        // 2 stands for the length of 1 that every vector has.
        if whole(body, "embd_normalize")?.is_some_and(|n| n != 2) {
            return Err(unsupported("field 'embd_normalize' can only be 2"));
        }
        let base64 = match text(body, "encoding_format")? {
            None | Some("float") => false,
            Some("base64") => true,
            Some(_) => return Err(invalid("field 'encoding_format' must be float or base64")),
        };
        let inputs = match field(body, "input") {
            None => return Err(invalid("field 'input' is required")),
            Some(Value::Array(all)) if !all.first().is_some_and(Value::is_number) => all,
            Some(one) => std::slice::from_ref(one),
        };
        if inputs.is_empty() {
            return Err(invalid("field 'input' must not be empty"));
        }
        if inputs.len() > MAX_TEXTS {
            return Err(invalid(format!("field 'input' holds {} texts, and the most is {MAX_TEXTS}", inputs.len())));
        }
        let texts = inputs.iter().enumerate().map(|(i, input)| self.tokens(i, input)).collect::<Answer<Vec<_>>>()?;
        self.model.check(&texts)?;
        let model = text(body, "model")?.unwrap_or(path).to_string();
        Ok((texts, Form { model, base64 }))
    }

    fn tokens(&self, i: usize, input: &Value) -> Answer<Vec<u32>> {
        let id = |v: &Value| v.as_u64().and_then(|id| u32::try_from(id).ok());
        let tokens = match input {
            Value::String(text) => Some(self.model.encode(text)),
            Value::Array(ids) => ids.iter().map(id).collect(),
            _ => None,
        };
        let tokens = tokens.ok_or_else(|| invalid("field 'input' must be a text, a list of token ids, or a list of these"))?;
        if tokens.len() > self.longest {
            let message = format!("text {i} has {} tokens, and the most is {}", tokens.len(), self.longest);
            return Err(Refusal::new(400, Error::new(Code::ContextOverflow, message)));
        }
        Ok(tokens)
    }
}

/// How the client wants the reply.
struct Form {
    model: String,
    base64: bool,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Vector<'a> {
    Numbers(&'a [f32]),
    Base64(String),
}

#[derive(Serialize)]
struct Row<'a> {
    embedding: Vector<'a>,
    index: usize,
    object: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    encoding_format: Option<&'a str>,
}

#[derive(Serialize)]
struct Reply<'a> {
    model: &'a str,
    object: &'a str,
    usage: Value,
    data: Vec<Row<'a>>,
}

impl Form {
    fn row<'a>(&self, index: usize, v: &'a [f32]) -> Row<'a> {
        let packed = || base64(&v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let embedding = if self.base64 { Vector::Base64(packed()) } else { Vector::Numbers(v) };
        Row { embedding, index, object: "embedding", encoding_format: self.base64.then_some("base64") }
    }

    fn write(&self, vectors: &[Vec<f32>], tokens: usize) -> io::Result<String> {
        let usage = json!({ "prompt_tokens": tokens, "total_tokens": tokens });
        let data = vectors.iter().enumerate().map(|(i, v)| self.row(i, v)).collect();
        Ok(serde_json::to_string(&Reply { model: &self.model, object: "list", usage, data })?)
    }
}

fn base64(bytes: &[u8]) -> String {
    const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for three in bytes.chunks(3) {
        let bits = (0..3).fold(0, |bits, i| bits << 8 | three.get(i).map_or(0, |b| *b as usize));
        out.extend((0..4).map(|i| if i <= three.len() { LETTERS[bits >> (18 - 6 * i) & 63] as char } else { '=' }));
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64_fills_up_the_last_four() {
        assert_eq!(["", "f", "fo", "foo", "foob"].map(|s| super::base64(s.as_bytes())), ["", "Zg==", "Zm8=", "Zm9v", "Zm9vYg=="]);
    }
}
