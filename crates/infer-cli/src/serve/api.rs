//! Reads the JSON of requests and writes the JSON of replies, in the shape llama-server uses.

use super::text::{Split, END_THINK, THINK};
use infer_core::generate::GenStats;
use infer_core::model::Model;
use infer_core::sampler::SamplerParams;
use infer_core::template::ChatTemplate;
use infer_core::{Code, Error};
use minijinja::Value as Var;
use serde_json::{json, Map, Value};

/// Why a request is not answered.
#[derive(Debug)]
pub struct Refusal {
    pub status: u16,
    pub error: Error,
    /// Prompt tokens and context size, when the prompt is what does not fit.
    overflow: Option<(usize, usize)>,
}

impl Refusal {
    pub fn new(status: u16, error: Error) -> Refusal {
        Refusal { status, error, overflow: None }
    }

    pub fn not_found() -> Refusal {
        Refusal::new(404, Error::new(Code::NotFound, "there is nothing at this address"))
    }

    /// Draggy knows these words as "still loading".
    pub fn loading() -> Refusal {
        Refusal::new(503, Error::new(Code::Loading, "Loading model"))
    }

    pub fn body(&self) -> Value {
        let kind = match (self.status, self.overflow) {
            (_, Some(_)) => "exceed_context_size_error",
            (403, _) => "permission_error",
            (404, _) => "not_found_error",
            (503, _) => "unavailable_error",
            (400..=499, _) => "invalid_request_error",
            _ => "server_error",
        };
        let mut error = json!({
            "code": self.status,
            "engine_code": self.error.code.as_str(),
            "message": self.error.message,
            "type": kind,
        });
        if let Some((prompt, ctx)) = self.overflow {
            error["n_prompt_tokens"] = json!(prompt);
            error["n_ctx"] = json!(ctx);
        }
        json!({ "error": error })
    }
}

impl From<Error> for Refusal {
    fn from(e: Error) -> Refusal {
        let status = match e.code {
            Code::Invalid | Code::Template | Code::Unsupported => 400,
            Code::Busy | Code::Loading | Code::Cancelled => 503,
            _ => 500,
        };
        Refusal::new(status, e)
    }
}

type Answer<T> = Result<T, Refusal>;

fn invalid(message: impl Into<String>) -> Refusal {
    Error::new(Code::Invalid, message).into()
}

fn unsupported(message: impl Into<String>) -> Refusal {
    Error::new(Code::Unsupported, message).into()
}

pub fn parse_body(body: &[u8]) -> Answer<Map<String, Value>> {
    match serde_json::from_slice(body) {
        Ok(Value::Object(map)) => Ok(map),
        Ok(_) => Err(invalid("the request body must be a JSON object")),
        // The position is enough to find the mistake, and the text stays out of messages and logs.
        Err(e) => Err(invalid(format!("the request body is not valid JSON at line {} column {}", e.line(), e.column()))),
    }
}

/// A field that is present and not null.
fn field<'a>(body: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
    body.get(name).filter(|v| !v.is_null())
}

fn typed<'a, T>(body: &'a Map<String, Value>, name: &str, kind: &str, read: impl Fn(&'a Value) -> Option<T>) -> Answer<Option<T>> {
    field(body, name).map(|v| read(v).ok_or_else(|| invalid(format!("field '{name}' must be {kind}")))).transpose()
}

fn flag(body: &Map<String, Value>, name: &str) -> Answer<Option<bool>> {
    typed(body, name, "true or false", Value::as_bool)
}

fn number(body: &Map<String, Value>, name: &str) -> Answer<Option<f32>> {
    typed(body, name, "a number", |v| v.as_f64().map(|n| n as f32).filter(|n| n.is_finite()))
}

fn whole(body: &Map<String, Value>, name: &str) -> Answer<Option<i64>> {
    // JavaScript writes large whole numbers as 1e21 and some clients write 40.0.
    typed(body, name, "a whole number", |v| v.as_i64().or_else(|| v.as_f64().filter(|n| n.fract() == 0.0).map(|n| n as i64)))
}

fn text<'a>(body: &'a Map<String, Value>, name: &str) -> Answer<Option<&'a str>> {
    typed(body, name, "text", Value::as_str)
}

/// Fields of llama-server and OpenAI that change the reply and that this server cannot follow, each with the values
/// that ask for nothing. `null`, `false` and anything empty ask for nothing either.
const CANNOT: &[(&str, &[&str])] = &[
    ("adaptive_target", &["-1", "-1.0"]),
    ("audio", &[]),
    ("best_of", &["1"]),
    ("dry_multiplier", &["0", "0.0"]),
    ("dynatemp_range", &["0", "0.0"]),
    ("echo", &[]),
    ("function_call", &["\"none\"", "\"auto\""]),
    ("functions", &[]),
    ("grammar", &[]),
    ("ignore_eos", &[]),
    ("json_schema", &[]),
    ("logit_bias", &[]),
    ("logprobs", &["0"]),
    ("lora", &[]),
    ("min_keep", &["0"]),
    ("mirostat", &["0"]),
    ("modalities", &["[\"text\"]"]),
    ("n", &["1"]),
    ("n_discard", &["0"]),
    ("n_indent", &["0"]),
    ("n_keep", &["0"]),
    ("n_probs", &["0"]),
    ("reasoning_format", &["\"auto\"", "\"deepseek\""]),
    ("response_format", &["{\"type\":\"text\"}"]),
    ("samplers", &[]),
    ("suffix", &[]),
    ("t_max_predict_ms", &["0", "-1"]),
    ("tools", &[]),
    ("top_logprobs", &["0"]),
    ("web_search_options", &[]),
];

fn refuse_what_we_cannot(body: &Map<String, Value>) -> Answer<()> {
    for (name, neutral) in CANNOT {
        let asks = match field(body, name) {
            None | Some(Value::Bool(false)) => false,
            Some(Value::String(s)) if s.is_empty() => false,
            Some(Value::Array(a)) if a.is_empty() => false,
            Some(Value::Object(o)) if o.is_empty() => false,
            Some(v) => !neutral.contains(&v.to_string().as_str()),
        };
        if asks {
            return Err(unsupported(format!("field '{name}' is not supported")));
        }
    }
    Ok(())
}

fn sampling(body: &Map<String, Value>, defaults: &SamplerParams) -> Answer<SamplerParams> {
    let mut p = defaults.clone();
    for (name, slot) in [
        ("temperature", &mut p.temperature),
        ("top_p", &mut p.top_p),
        ("min_p", &mut p.min_p),
        ("typical_p", &mut p.typical_p),
        ("top_n_sigma", &mut p.top_n_sigma),
        ("repeat_penalty", &mut p.repeat_penalty),
        ("presence_penalty", &mut p.presence_penalty),
        ("frequency_penalty", &mut p.frequency_penalty),
        ("xtc_probability", &mut p.xtc_probability),
        ("xtc_threshold", &mut p.xtc_threshold),
    ] {
        if let Some(n) = number(body, name)? {
            *slot = n;
        }
    }
    if p.repeat_penalty <= 0.0 {
        return Err(invalid("field 'repeat_penalty' must be above 0"));
    }
    if let Some(k) = whole(body, "top_k")? {
        p.top_k = k.clamp(0, u32::MAX as i64) as u32;
    }
    if let Some(n) = whole(body, "repeat_last_n")? {
        p.penalty_last_n = usize::try_from(n).map_err(|_| invalid("field 'repeat_last_n' must not be negative"))?;
    }
    if let Some(seed) = whole(body, "seed")? {
        // Both mean "pick one" to llama-server.
        p.seed = u64::try_from(seed).ok().filter(|s| *s != u32::MAX as u64);
    }
    Ok(p)
}

fn stops(body: &Map<String, Value>) -> Answer<Vec<String>> {
    const MOST: usize = 64;
    let words: Vec<String> = match field(body, "stop") {
        None => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .map(|v| v.as_str().map(String::from))
            .collect::<Option<_>>()
            .ok_or_else(|| invalid("field 'stop' must be text or a list of texts"))?,
        Some(_) => return Err(invalid("field 'stop' must be text or a list of texts")),
    };
    if words.len() > MOST {
        return Err(invalid(format!("field 'stop' holds more than {MOST} texts")));
    }
    Ok(words.into_iter().filter(|w| !w.is_empty()).collect())
}

/// How the client wants the reply.
pub struct Form {
    /// `/v1/completions`, whose choices hold `text` in place of a message.
    pub legacy: bool,
    pub stream: bool,
    /// Usage in an event of its own at the end of the stream.
    pub usage: bool,
    pub progress: bool,
}

/// A request to generate text, ready for the model.
pub struct Generation {
    pub form: Form,
    pub prompt: Vec<u32>,
    pub sampling: SamplerParams,
    pub max_new: usize,
    pub stops: Vec<String>,
    pub reuse: bool,
    pub split: Split,
    pub budget: Option<usize>,
    /// The start of the reply that the client wrote itself: reasoning and answer.
    pub begun: (String, String),
}

/// What requests are checked against.
pub struct Served<'a> {
    pub model: &'a Model,
    pub n_ctx: usize,
    pub defaults: &'a SamplerParams,
}

impl Served<'_> {
    pub fn chat(&self, body: &Map<String, Value>) -> Answer<Generation> {
        refuse_what_we_cannot(body)?;
        let prompt = self.prompt(body)?;
        let tokens = self.encode(&prompt.text);
        let options = field(body, "stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool);
        self.generation(body, tokens, prompt.split, prompt.begun, false, options.unwrap_or(false))
    }

    pub fn completion(&self, body: &Map<String, Value>) -> Answer<Generation> {
        refuse_what_we_cannot(body)?;
        let prompt = text(body, "prompt")?.ok_or_else(|| invalid("field 'prompt' is required"))?;
        let tokens = self.model.tok.encode(prompt, true, true);
        self.generation(body, tokens, Split::off(), Default::default(), true, false)
    }

    fn generation(
        &self,
        body: &Map<String, Value>,
        prompt: Vec<u32>,
        split: Split,
        begun: (String, String),
        legacy: bool,
        usage: bool,
    ) -> Answer<Generation> {
        if prompt.is_empty() {
            return Err(invalid("the prompt is empty"));
        }
        let (n, ctx) = (prompt.len(), self.n_ctx);
        if n >= ctx {
            // Draggy and its users know this sentence from llama-server.
            let message = format!("request ({n} tokens) exceeds the available context size ({ctx} tokens), try increasing it");
            return Err(Refusal { status: 400, error: Error::new(Code::ContextOverflow, message), overflow: Some((n, ctx)) });
        }
        let limit = match whole(body, "max_completion_tokens")? {
            Some(n) => Some(n),
            None => whole(body, "max_tokens")?.or(whole(body, "n_predict")?),
        };
        // No limit, or a negative one, runs until the context is full.
        let max_new = limit.and_then(|n| usize::try_from(n).ok()).unwrap_or(usize::MAX).min(ctx - n);
        Ok(Generation {
            form: Form {
                legacy,
                stream: flag(body, "stream")?.unwrap_or(false),
                usage,
                progress: flag(body, "return_progress")?.unwrap_or(false),
            },
            prompt,
            sampling: sampling(body, self.defaults)?,
            max_new,
            stops: stops(body)?,
            reuse: flag(body, "cache_prompt")?.unwrap_or(true),
            split,
            // A negative budget is no budget.
            budget: whole(body, "thinking_budget_tokens")?.and_then(|n| usize::try_from(n).ok()),
            begun,
        })
    }

    pub fn tokenize(&self, body: &Map<String, Value>) -> Answer<Value> {
        let special = flag(body, "parse_special")?.unwrap_or(true);
        let add = flag(body, "add_special")?.unwrap_or(false);
        if flag(body, "with_pieces")? == Some(true) {
            return Err(unsupported("field 'with_pieces' is not supported"));
        }
        let tokens = match text(body, "content")?.unwrap_or_default() {
            "" => Vec::new(),
            text => self.model.tok.encode(text, add, special),
        };
        Ok(json!({ "tokens": tokens }))
    }

    pub fn apply_template(&self, body: &Map<String, Value>) -> Answer<Value> {
        refuse_what_we_cannot(body)?;
        Ok(json!({ "prompt": self.prompt(body)?.text }))
    }

    fn encode(&self, prompt: &str) -> Vec<u32> {
        self.model.tok.encode(prompt, true, true)
    }

    fn prompt(&self, body: &Map<String, Value>) -> Answer<Prompt> {
        let template = self.model.template.as_ref().ok_or_else(|| Error::new(Code::Template, "this model has no chat template"))?;
        let mut prompt = render(template, body)?;
        // The tokenizer adds the first token itself.
        if self.model.tok.add_bos && !template.bos_token.is_empty() {
            if let Some(rest) = prompt.text.strip_prefix(&template.bos_token) {
                prompt.text = rest.to_string();
            }
        }
        Ok(prompt)
    }
}

struct Prompt {
    text: String,
    split: Split,
    begun: (String, String),
}

fn render(template: &ChatTemplate, body: &Map<String, Value>) -> Answer<Prompt> {
    let messages = field(body, "messages").ok_or_else(|| invalid("field 'messages' is required"))?;
    let messages = messages.as_array().ok_or_else(|| invalid("field 'messages' must be a list"))?;
    if messages.is_empty() {
        return Err(invalid("field 'messages' is empty"));
    }
    let mut messages = messages.iter().map(message).collect::<Answer<Vec<_>>>()?;

    let mut vars = typed(body, "chat_template_kwargs", "an object", Value::as_object)?.cloned().unwrap_or_default();
    let mut thinking = flag(&vars, "enable_thinking")?;
    if let Some(effort) = text(body, "reasoning_effort")? {
        thinking = thinking.or((effort == "none").then_some(false));
        vars.entry("reasoning_effort").or_insert_with(|| json!(effort));
    }

    // A last message from the assistant is the start of the reply, and the model continues it.
    let role = |m: &Map<String, Value>| m["role"] == "assistant";
    let begun = if messages.last().is_some_and(role) { messages.pop() } else { None };
    if begun.is_some() && messages.last().is_some_and(role) {
        return Err(invalid("two assistant messages at the end of the list"));
    }
    let word = |m: &Map<String, Value>, k: &str| m.get(k).and_then(Value::as_str).unwrap_or_default().to_string();
    let begun = match &begun {
        Some(m) if m.contains_key("tool_calls") => return Err(invalid("an assistant message with tool calls cannot be continued")),
        Some(m) => (word(m, "reasoning_content"), word(m, "content")),
        None => Default::default(),
    };
    let continues = begun != Default::default();
    if continues {
        // Its own reasoning is written below. Without any, the reply is past thinking.
        thinking = Some(!begun.0.is_empty());
    }

    vars.insert("enable_thinking".into(), json!(thinking.unwrap_or(true)));
    vars.insert("messages".into(), Value::Array(messages.into_iter().map(Value::Object).collect()));
    let ask = continues || flag(body, "add_generation_prompt")?.unwrap_or(true);
    vars.insert("add_generation_prompt".into(), json!(ask));
    // The template gets a copy of its own, so the first one goes before it runs.
    let copy = Var::from_serialize(&vars);
    drop(vars);
    let mut text = template.render_with(copy).map_err(|e| {
        // The detail can quote the conversation, so it goes to the client and never to the log.
        let message = format!("{}: {}", e.message, e.detail);
        Refusal::from(Error::new(e.code, message))
    })?;

    let thinks = template.source().contains(END_THINK);
    let end = text.trim_end();
    let mut split = match () {
        _ if !thinks || end.ends_with(END_THINK) => Split::off(),
        _ if end.ends_with(THINK) => Split::inside(),
        _ => Split::maybe(),
    };
    if continues {
        split = Split::off();
        if !begun.0.is_empty() {
            if !end.ends_with(THINK) {
                text.push_str("<think>\n");
            }
            text.push_str(&begun.0);
            if begun.1.is_empty() {
                split = Split::inside();
            } else {
                text.push_str("\n</think>\n\n");
            }
        }
        text.push_str(&begun.1);
    }
    Ok(Prompt { text, split, begun })
}

/// A message with the fields that templates read, and its content as one text.
fn message(m: &Value) -> Answer<Map<String, Value>> {
    let m = m.as_object().ok_or_else(|| invalid("a message must be an object"))?;
    let role = text(m, "role")?.ok_or_else(|| invalid("a message has no 'role'"))?;
    let calls = typed(m, "tool_calls", "a list", Value::as_array)?.filter(|c| !c.is_empty());
    let content = match m.get("content") {
        None if role != "assistant" => return Err(invalid("a message has no 'content'")),
        None | Some(Value::Null) if role == "assistant" && calls.is_none() && field(m, "reasoning_content").is_none() => {
            return Err(invalid("an assistant message needs 'content' or 'tool_calls'"))
        }
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts.iter().map(part).collect::<Answer<Vec<_>>>()?.join("\n"),
        Some(_) => return Err(invalid("a message's 'content' must be text or a list of parts")),
    };
    // Few templates know the newer name.
    let role = if role == "developer" { "system" } else { role };
    let mut out = Map::new();
    out.insert("role".into(), json!(role));
    out.insert("content".into(), json!(content));
    for name in ["reasoning_content", "name", "tool_call_id"] {
        if let Some(value) = text(m, name)? {
            out.insert(name.into(), json!(value));
        }
    }
    if let Some(calls) = calls {
        out.insert("tool_calls".into(), calls.iter().map(call).collect::<Answer<Vec<_>>>()?.into());
    }
    Ok(out)
}

fn part(p: &Value) -> Answer<&str> {
    match p.get("type").and_then(Value::as_str) {
        Some("text") => p.get("text").and_then(Value::as_str).ok_or_else(|| invalid("a text part has no 'text'")),
        // Draggy knows the first words from llama-server.
        Some("image_url") => Err(unsupported("image input is not supported by this engine")),
        _ => Err(unsupported("only text can be sent to this engine")),
    }
}

/// A tool call from an earlier turn. Templates write the arguments themselves, so they get them as an object.
fn call(c: &Value) -> Answer<Value> {
    let bad = |why: &str| invalid(format!("failed to parse tool call: {why}"));
    let function = c.get("function").and_then(Value::as_object).ok_or_else(|| bad("it has no 'function'"))?;
    let name = function.get("name").and_then(Value::as_str).ok_or_else(|| bad("it has no name"))?;
    let arguments = match function.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(s)) if s.trim().is_empty() => json!({}),
        Some(Value::String(s)) => serde_json::from_str(s).map_err(|_| bad("its arguments are not valid JSON"))?,
        Some(v) => v.clone(),
    };
    let mut out = json!({ "type": "function", "function": { "name": name, "arguments": arguments } });
    if let Some(id) = c.get("id").and_then(Value::as_str) {
        out["id"] = json!(id);
    }
    Ok(out)
}

/// The fields every part of one reply shares.
pub struct Labels {
    pub id: String,
    pub created: u64,
    pub model: String,
}

fn fingerprint() -> String {
    format!("draggy-engine-{}", env!("CARGO_PKG_VERSION"))
}

impl Labels {
    fn object(&self, object: &str, choices: Value) -> Value {
        json!({
            "id": self.id,
            "object": object,
            "created": self.created,
            "model": self.model,
            "system_fingerprint": fingerprint(),
            "choices": choices,
        })
    }

    pub fn chat_event(&self, delta: Value, finish: Option<&str>) -> Value {
        self.object("chat.completion.chunk", json!([{ "index": 0, "delta": delta, "finish_reason": finish }]))
    }

    /// The first event, and the ones that report on the prompt before it.
    pub fn role_event(&self) -> Value {
        self.chat_event(json!({ "role": "assistant", "content": null }), None)
    }

    pub fn usage_event(&self) -> Value {
        self.object("chat.completion.chunk", json!([]))
    }

    pub fn whole_chat(&self, reasoning: &str, content: &str, finish: &str) -> Value {
        let mut message = json!({ "role": "assistant", "content": content });
        if !reasoning.is_empty() {
            message["reasoning_content"] = json!(reasoning);
        }
        self.object("chat.completion", json!([{ "index": 0, "message": message, "finish_reason": finish }]))
    }

    /// `/v1/completions` uses one shape for the pieces and for the whole.
    pub fn text(&self, text: &str, finish: Option<&str>) -> Value {
        self.object("text_completion", json!([{ "index": 0, "text": text, "logprobs": null, "finish_reason": finish }]))
    }
}

pub fn usage(s: &GenStats) -> Value {
    json!({
        "prompt_tokens": s.prompt_tokens,
        "completion_tokens": s.new_tokens,
        "total_tokens": s.prompt_tokens + s.new_tokens,
        "prompt_tokens_details": { "cached_tokens": s.reused_tokens },
    })
}

pub fn timings(s: &GenStats) -> Value {
    let read = s.prompt_tokens - s.reused_tokens;
    let rates = |n: usize, ms: f64| (ms / n.max(1) as f64, if ms > 0.0 { n as f64 / ms * 1e3 } else { 0.0 });
    let (prompt_ms, predicted_ms) = (s.prefill.as_secs_f64() * 1e3, s.decode.as_secs_f64() * 1e3);
    let (prompt_each, prompt_rate) = rates(read, prompt_ms);
    let (predicted_each, predicted_rate) = rates(s.new_tokens, predicted_ms);
    json!({
        "cache_n": s.reused_tokens,
        "prompt_n": read,
        "prompt_ms": prompt_ms,
        "prompt_per_token_ms": prompt_each,
        "prompt_per_second": prompt_rate,
        "predicted_n": s.new_tokens,
        "predicted_ms": predicted_ms,
        "predicted_per_token_ms": predicted_each,
        "predicted_per_second": predicted_rate,
    })
}

pub fn props(served: &Served, path: &str) -> Value {
    let p = served.defaults;
    let template = served.model.template.as_ref();
    json!({
        "default_generation_settings": {
            "n_ctx": served.n_ctx,
            "params": {
                "temperature": p.temperature,
                "top_k": p.top_k,
                "top_p": p.top_p,
                "min_p": p.min_p,
                "typical_p": p.typical_p,
                "top_n_sigma": p.top_n_sigma,
                "repeat_penalty": p.repeat_penalty,
                "repeat_last_n": p.penalty_last_n,
                "presence_penalty": p.presence_penalty,
                "frequency_penalty": p.frequency_penalty,
                "xtc_probability": p.xtc_probability,
                "xtc_threshold": p.xtc_threshold,
            },
        },
        "total_slots": 1,
        "model_alias": path,
        "model_path": path,
        "modalities": { "vision": false, "audio": false },
        "chat_template": template.map_or("", |t| t.source()),
        "bos_token": template.map_or("", |t| &t.bos_token),
        "eos_token": template.map_or("", |t| &t.eos_token),
        "build_info": fingerprint(),
    })
}

pub fn models(served: &Served, path: &str, created: u64) -> Value {
    let hp = &served.model.hp;
    let meta = json!({
        "n_vocab": hp.n_vocab,
        "n_ctx": served.n_ctx,
        "n_ctx_train": hp.n_ctx_train,
        "n_embd": hp.n_embd,
        "size": served.model.file_bytes,
    });
    json!({
        "object": "list",
        "data": [{ "id": path, "object": "model", "created": created, "owned_by": "draggy-engine", "meta": meta }],
        "models": [{ "name": path, "model": path, "type": "model", "capabilities": ["completion"] }],
    })
}

/// One line of the feed that tells how far the model has loaded.
pub fn load_event(path: &str, loaded: Option<f64>) -> Value {
    let data = match loaded {
        Some(share) => json!({
            "status": "loading",
            "progress": { "stages": ["text_model"], "current": "text_model", "value": share },
        }),
        None => json!({ "status": "loaded" }),
    };
    json!({ "model": path, "event": "status_change", "data": data })
}
