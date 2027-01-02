//! Reads the JSON of requests and writes the JSON of replies, in the shape llama-server uses.

use super::text::{Marks, Split, MARKS};
use super::tools::{schema_grammar, Choice, Reader, Tool};
use super::worker::{Activity, Task, TokenLogprob};
use super::Loaded;
use crate::renderer::Renderer;
use infer_core::generate::GenStats;
use infer_core::grammar::{Grammar, Meter};
use infer_core::sampler::SamplerParams;
use infer_core::{hardware, loading};
use infer_core::{Code, Error};
use serde_json::{json, Map, Value};
use std::ops::RangeInclusive;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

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
            (401, _) => "authentication_error",
            (403, _) => "permission_error",
            (404, _) => "not_found_error",
            (501, _) => "not_supported_error",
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

pub type Answer<T> = Result<T, Refusal>;

pub fn invalid(message: impl Into<String>) -> Refusal {
    Error::new(Code::Invalid, message).into()
}

pub fn unsupported(message: impl Into<String>) -> Refusal {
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
pub fn field<'a>(body: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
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

pub fn whole(body: &Map<String, Value>, name: &str) -> Answer<Option<i64>> {
    // JavaScript writes large whole numbers as 1e21 and some clients write 40.0.
    typed(body, name, "a whole number", |v| v.as_i64().or_else(|| v.as_f64().filter(|n| n.fract() == 0.0).map(|n| n as i64)))
}

pub fn text<'a>(body: &'a Map<String, Value>, name: &str) -> Answer<Option<&'a str>> {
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
    ("grammar_lazy", &[]),
    ("grammar_triggers", &[]),
    ("ignore_eos", &[]),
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
    ("samplers", &[]),
    ("suffix", &[]),
    ("t_max_predict_ms", &["0", "-1"]),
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

/// Beyond these a penalty no longer weighs tokens against each other, and larger ones leave the range of numbers.
pub const REPEAT_PENALTIES: RangeInclusive<f32> = 0.01..=100.0;

/// Maximum number of top alternative token logprobs returned per generated token.
pub const MAX_TOP_LOGPROBS: usize = 20;

fn parse_logit_bias(body: &Map<String, Value>, n_vocab: usize) -> Answer<Vec<(u32, f32)>> {
    let Some(map) = typed(body, "logit_bias", "an object", Value::as_object)? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(map.len());
    for (key, value) in map {
        let id = key
            .parse::<u32>()
            .ok()
            .filter(|&id| (id as usize) < n_vocab)
            .ok_or_else(|| invalid(format!("field 'logit_bias' key '{key}' must be a valid token ID")))?;
        let bias = value
            .as_f64()
            .map(|n| n as f32)
            .filter(|n| n.is_finite() && (-100.0..=100.0).contains(n))
            .ok_or_else(|| invalid("field 'logit_bias' values must be finite numbers between -100 and 100"))?;
        out.push((id, bias));
    }
    Ok(out)
}

fn parse_logprobs(body: &Map<String, Value>, legacy: bool) -> Answer<Option<usize>> {
    let top = match whole(body, "top_logprobs")? {
        None => None,
        Some(n) if (0..=MAX_TOP_LOGPROBS as i64).contains(&n) => Some(n as usize),
        Some(_) => return Err(invalid(format!("field 'top_logprobs' must be between 0 and {MAX_TOP_LOGPROBS}"))),
    };
    if legacy {
        let count = match field(body, "logprobs") {
            None | Some(Value::Bool(false)) => None,
            Some(Value::Bool(true)) => Some(top.unwrap_or(0)),
            Some(v) => {
                let n = v
                    .as_i64()
                    .or_else(|| v.as_f64().filter(|n| n.fract() == 0.0).map(|n| n as i64))
                    .ok_or_else(|| invalid("field 'logprobs' must be a whole number or true or false"))?;
                if !(0..=MAX_TOP_LOGPROBS as i64).contains(&n) {
                    return Err(invalid(format!("field 'logprobs' must be between 0 and {MAX_TOP_LOGPROBS}")));
                }
                (n > 0).then_some(n as usize)
            }
        };
        return Ok(count);
    }
    let enabled = flag(body, "logprobs")?.unwrap_or(false);
    if !enabled {
        if top.is_some_and(|n| n > 0) {
            return Err(invalid("field 'top_logprobs' requires 'logprobs' to be true"));
        }
        return Ok(None);
    }
    Ok(Some(top.unwrap_or(0)))
}

fn sampling(body: &Map<String, Value>, defaults: &SamplerParams, n_vocab: usize) -> Answer<SamplerParams> {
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
    if !REPEAT_PENALTIES.contains(&p.repeat_penalty) {
        return Err(invalid("field 'repeat_penalty' must be between 0.01 and 100"));
    }
    for (name, penalty) in [("presence_penalty", p.presence_penalty), ("frequency_penalty", p.frequency_penalty)] {
        if penalty.abs() > 100.0 {
            return Err(invalid(format!("field '{name}' must be between -100 and 100")));
        }
    }
    if let Some(k) = whole(body, "top_k")? {
        p.top_k = k.clamp(0, u32::MAX as i64) as u32;
    }
    if let Some(n) = whole(body, "repeat_last_n")? {
        p.penalty_last_n = usize::try_from(n).map_err(|_| invalid("field 'repeat_last_n' must not be negative"))?;
    }
    if let Some(seed) = whole(body, "seed")? {
        p.seed = self::seed(seed);
    }
    p.logit_bias = parse_logit_bias(body, n_vocab)?;
    Ok(p)
}

/// llama-server takes -1 and the largest number of 32 bits to mean "pick one".
pub fn seed(n: i64) -> Option<u64> {
    u64::try_from(n).ok().filter(|s| *s != u32::MAX as u64)
}

fn stops(body: &Map<String, Value>) -> Answer<Vec<String>> {
    const MOST: usize = 64;
    // The end of the reply is compared with each of them again after every token.
    const LONGEST: usize = 1000;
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
    if words.iter().any(|w| w.len() > LONGEST) {
        return Err(invalid(format!("field 'stop' holds a text of more than {LONGEST} bytes")));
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
    /// Include OpenAI `logprobs` in choices.
    pub logprobs: bool,
}

/// A request to generate text, ready for the model.
pub struct Generation {
    pub form: Form,
    pub task: Task,
    /// The start of the reply that the client wrote itself: reasoning and answer.
    pub begun: (String, String),
}

/// What the reply has to look like.
#[derive(Default)]
pub struct Limits {
    /// The grammar of the reply from its first token on.
    pub whole: Option<Grammar>,
    /// What reads tool calls, and the grammar of the reply from the first call on if `whole` does not cover it.
    pub calls: Option<(Reader, Option<Grammar>)>,
    /// What all of it may still cost.
    pub meter: Meter,
}

/// What requests are checked against, and what they are answered with.
impl Loaded {
    /// Stops early once `cancel` is set.
    pub fn chat(&self, body: &Map<String, Value>, cancel: &Arc<AtomicBool>) -> Answer<Generation> {
        refuse_what_we_cannot(body)?;
        let mut prompt = self.prompt(body)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::new(Code::Cancelled, "cancelled").into());
        }
        let tokens = self.encode(&prompt.text)?;
        let limits = self.limits(body, &mut prompt.split, cancel)?;
        let options = field(body, "stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool);
        let mut generation = self.generation(body, tokens, prompt.split, false, options.unwrap_or(false))?;
        generation.begun = prompt.begun;
        generation.task.limits = limits;
        Ok(generation)
    }

    pub fn completion(&self, body: &Map<String, Value>, cancel: &Arc<AtomicBool>) -> Answer<Generation> {
        refuse_what_we_cannot(body)?;
        let prompt = field(body, "prompt").ok_or_else(|| invalid("field 'prompt' is required"))?;
        if field(body, "tools").is_some() {
            return Err(unsupported("field 'tools' is only supported in chats"));
        }
        let tokens = self.raw_tokens(prompt)?;
        let limits = self.limits(body, &mut Split::off(), cancel)?;
        let mut generation = self.generation(body, tokens, Split::off(), true, false)?;
        generation.task.limits = limits;
        Ok(generation)
    }

    fn generation(&self, body: &Map<String, Value>, prompt: Vec<u32>, split: Split, legacy: bool, usage: bool) -> Answer<Generation> {
        let limit = match whole(body, "max_completion_tokens")? {
            Some(n) => Some(n),
            None => whole(body, "max_tokens")?.or(whole(body, "n_predict")?),
        };
        // No limit, or a negative one, runs until the context is full.
        let max_new = limit.and_then(|n| usize::try_from(n).ok()).unwrap_or(usize::MAX).min(self.n_ctx - prompt.len());
        let logprobs = parse_logprobs(body, legacy)?;
        let n_vocab = self.model.tok.n_vocab().min(self.model.hp.n_vocab);
        Ok(Generation {
            form: Form {
                legacy,
                stream: flag(body, "stream")?.unwrap_or(false),
                usage,
                progress: flag(body, "return_progress")?.unwrap_or(false),
                logprobs: logprobs.is_some(),
            },
            task: Task {
                prompt,
                sampling: sampling(body, &self.defaults, n_vocab)?,
                max_new,
                stops: stops(body)?,
                reuse: flag(body, "cache_prompt")?.unwrap_or(true),
                split,
                // A negative budget is no budget.
                budget: whole(body, "thinking_budget_tokens")?.and_then(|n| usize::try_from(n).ok()),
                limits: Limits::default(),
                logprobs,
            },
            begun: Default::default(),
        })
    }

    fn limits(&self, body: &Map<String, Value>, split: &mut Split, cancel: &Arc<AtomicBool>) -> Answer<Limits> {
        let grammar = text(body, "grammar")?.filter(|g| !g.trim().is_empty());
        let schema = schema(body)?;
        let tools = tools(body)?;
        if usize::from(grammar.is_some()) + usize::from(schema.is_some()) + usize::from(tools.is_some()) > 1 {
            return Err(invalid("a request can have only one of 'grammar', a JSON schema and 'tools'"));
        }
        let mut limits = Limits { meter: Meter::new(cancel.clone()), ..Default::default() };
        if let Some(grammar) = grammar {
            limits.whole = Some(Grammar::parse_within(grammar, &limits.meter)?);
        }
        if let Some(schema) = schema {
            limits.whole = Some(schema_grammar(schema, split, &limits.meter)?);
        }
        if let Some((tools, choice)) = tools {
            let several = flag(body, "parallel_tool_calls")?;
            let Some(format) = &self.format else {
                if choice == Choice::Must {
                    return Err(unsupported("nothing shows how this model writes tool calls, so it can't be made to write one"));
                }
                // As in llama-server the model still sees its tools, and what it writes stays text.
                super::say(format_args!("nothing shows how this model writes tool calls, so they stay in the text"));
                return Ok(limits);
            };
            let several = several.unwrap_or(format.several);
            let grammar = Some(format.grammar(&tools, choice, several, split, &limits.meter)?);
            let reader = Reader::new(format.clone(), &tools);
            match choice {
                Choice::Auto => {
                    limits.calls = Some((reader, grammar));
                    // Under a grammar for the whole reply only `</think>` can end the reasoning.
                    split.also_ends_at(format.ends_reasoning.then(|| format.open.to_string()));
                }
                Choice::Must => (limits.whole, limits.calls) = (grammar, Some((reader, None))),
            }
        }
        if limits.whole.is_some() {
            split.only_once();
        }
        Ok(limits)
    }

    pub fn tokenize(&self, body: &Map<String, Value>) -> Answer<Value> {
        let special = flag(body, "parse_special")?.unwrap_or(true);
        let add = flag(body, "add_special")?.unwrap_or(false);
        if flag(body, "with_pieces")? == Some(true) {
            return Err(unsupported("field 'with_pieces' is not supported"));
        }
        let tokens = text(body, "content")?.map(|text| self.model.tok.encode(text, add, special)).unwrap_or_default();
        Ok(json!({ "tokens": tokens }))
    }

    pub fn apply_template(&self, body: &Map<String, Value>) -> Answer<Value> {
        refuse_what_we_cannot(body)?;
        Ok(json!({ "prompt": self.prompt(body)?.text }))
    }

    /// The tokens of a prompt that leaves room for a reply.
    fn encode(&self, prompt: &str) -> Answer<Vec<u32>> {
        self.fits(self.model.tok.encode(prompt, true, true))
    }

    /// The tokens of the `prompt` of `/v1/completions`, which takes the same forms as llama-server's.
    fn raw_tokens(&self, prompt: &Value) -> Answer<Vec<u32>> {
        // Every text is searched for all special tokens, so a long list of short ones would be slow.
        const MOST_TEXTS: usize = 64;
        let pieces = pieces(prompt)?;
        if pieces.iter().filter(|p| p.is_string()).count() > MOST_TEXTS {
            return Err(invalid(format!("field 'prompt' holds more than {MOST_TEXTS} texts")));
        }
        let known = self.model.tok.n_vocab().min(self.model.hp.n_vocab) as u64;
        let mut tokens = Vec::new();
        for (at, piece) in pieces.iter().enumerate() {
            match piece {
                // As in llama-server only a text at the start gets the token that begins one.
                Value::String(text) => tokens.extend(self.model.tok.encode(text, at == 0, true)),
                _ => {
                    let token = piece.as_u64().filter(|t| *t < known);
                    tokens.push(token.ok_or_else(|| invalid(NOT_A_PROMPT))? as u32);
                }
            }
        }
        self.fits(tokens)
    }

    fn fits(&self, tokens: Vec<u32>) -> Answer<Vec<u32>> {
        let (n, ctx) = (tokens.len(), self.n_ctx);
        if n == 0 {
            return Err(invalid("the prompt is empty"));
        }
        if n >= ctx {
            // Draggy and its users know this sentence from llama-server.
            let message = format!("request ({n} tokens) exceeds the available context size ({ctx} tokens), try increasing it");
            return Err(Refusal { status: 400, error: Error::new(Code::ContextOverflow, message), overflow: Some((n, ctx)) });
        }
        Ok(tokens)
    }

    fn prompt(&self, body: &Map<String, Value>) -> Answer<Prompt> {
        // As in llama-server, also when the request forbids calls. The chat can have earlier ones.
        let tools = typed(body, "tools", "a list", Value::as_array)?.is_some_and(|t| !t.is_empty());
        let renderer = self.tool_renderer.as_ref().filter(|_| tools).or(self.renderer.as_ref());
        let renderer = renderer.ok_or_else(|| Error::new(Code::Template, "this model has no chat template"))?;
        let template = renderer.template();
        let mut prompt = render(renderer, body, &self.kwargs)?;
        // The tokenizer adds the first token itself.
        if self.model.tok.add_bos && !template.bos_token.is_empty() {
            if let Some(rest) = prompt.text.strip_prefix(&template.bos_token) {
                prompt.text = rest.to_string();
            }
        }
        Ok(prompt)
    }
}

const NOT_A_PROMPT: &str = "field 'prompt' must be text or a list of texts and tokens of this model";

/// The texts and tokens of the one prompt in `prompt`. Clients of OpenAI also send a list that holds one prompt.
fn pieces(prompt: &Value) -> Answer<&[Value]> {
    match prompt {
        Value::String(_) => Ok(std::slice::from_ref(prompt)),
        // Texts without a token among them are a prompt each, as in llama-server.
        Value::Array(list) if list.iter().any(Value::is_number) => Ok(list),
        Value::Array(list) => match list.as_slice() {
            [] | [Value::String(_)] => Ok(list),
            [Value::Array(one)] => Ok(one),
            [_] => Err(invalid(NOT_A_PROMPT)),
            _ => Err(unsupported("field 'prompt' holds several prompts, and only one is answered per request")),
        },
        _ => Err(invalid(NOT_A_PROMPT)),
    }
}

/// The JSON schema the reply has to fit, under any of its three names.
fn schema(body: &Map<String, Value>) -> Answer<Option<&Value>> {
    static ANY_OBJECT: OnceLock<Value> = OnceLock::new();
    let own = field(body, "json_schema");
    let Some(format) = typed(body, "response_format", "an object", Value::as_object)? else { return Ok(own) };
    let named = match format.get("type").and_then(Value::as_str) {
        Some("text") => None,
        Some("json_object") => Some(field(format, "schema").unwrap_or_else(|| ANY_OBJECT.get_or_init(|| json!({ "type": "object" })))),
        Some("json_schema") => {
            let schema = field(format, "json_schema").and_then(|s| s.get("schema"));
            Some(schema.ok_or_else(|| invalid("field 'response_format' has no schema"))?)
        }
        _ => return Err(unsupported("field 'response_format' has an unknown type")),
    };
    if own.is_some() && named.is_some() {
        return Err(invalid("a request can have only one JSON schema"));
    }
    Ok(own.or(named))
}

/// The tools the model may call, and whether it has to. None when there are none or the client forbids calls.
fn tools(body: &Map<String, Value>) -> Answer<Option<(Vec<Tool<'_>>, Choice)>> {
    let Some(list) = typed(body, "tools", "a list", Value::as_array)?.filter(|t| !t.is_empty()) else { return Ok(None) };
    let mut tools = Vec::new();
    for tool in list {
        let function = tool.get("function").and_then(Value::as_object).ok_or_else(|| invalid("a tool has no 'function'"))?;
        let name = text(function, "name")?.ok_or_else(|| invalid("a tool has no name"))?;
        tools.push(Tool { name, parameters: field(function, "parameters") });
    }
    match field(body, "tool_choice") {
        None => Ok(Some((tools, Choice::Auto))),
        Some(Value::String(s)) if s == "auto" => Ok(Some((tools, Choice::Auto))),
        Some(Value::String(s)) if s == "required" => Ok(Some((tools, Choice::Must))),
        Some(Value::String(s)) if s == "none" => Ok(None),
        Some(choice) => {
            let name = choice.get("function").and_then(|f| f.get("name")).and_then(Value::as_str);
            let name = name.ok_or_else(|| invalid("field 'tool_choice' must be auto, none, required or a function"))?;
            tools.retain(|t| t.name == name);
            if tools.is_empty() {
                return Err(invalid("field 'tool_choice' names a tool that is not in 'tools'"));
            }
            Ok(Some((tools, Choice::Must)))
        }
    }
}

/// The tools as a template gets them from llama-server: three fields in this order and nothing else the client sent.
fn listed(tools: &Value) -> Value {
    let tool = |tool: &Value| {
        let of = |name: &str, none: Value| tool["function"].get(name).filter(|v| !v.is_null()).cloned().unwrap_or(none);
        json!({ "type": "function", "function": {
            "name": of("name", json!("")),
            "description": of("description", json!("")),
            "parameters": of("parameters", json!({})),
        } })
    };
    tools.as_array().into_iter().flatten().map(tool).collect()
}

/// Whether a template takes a message in several parts and puts nothing between them. Others only take one text.
fn joins_parts(renderer: &Renderer) -> bool {
    let part = |text: &str| json!({ "type": "text", "text": text });
    let vars = json!({ "messages": [{ "role": "user", "content": [part("one"), part("another")] }] });
    renderer.render(vars).is_ok_and(|text| text.contains("oneanother"))
}

/// Whether the template writes the text of a system message.
fn knows_system(renderer: &Renderer) -> bool {
    let vars = json!({ "messages": [{ "role": "system", "content": "oneanother" }, { "role": "user", "content": "x" }] });
    renderer.render(vars).is_ok_and(|text| text.contains("oneanother"))
}

struct Prompt {
    text: String,
    split: Split,
    begun: (String, String),
}

/// Stand-ins for the answer and the reasoning of an earlier reply.
const SAID: &str = "oneanswer";
const THOUGHT: &str = "onethought";

/// What `history` has inside and after the reasoning block around `THOUGHT`, if it is only space.
fn spacing<'a>(history: &'a str, marks: &Marks) -> Option<[&'a str; 3]> {
    let (before, rest) = history.split_once(THOUGHT)?;
    let (between, _) = rest.split_once(SAID)?;
    let opened = &before[before.rfind(marks.open)? + marks.open.len()..];
    let (ending, closed) = between.split_once(marks.end)?;
    let space = [opened, ending, closed];
    space.iter().all(|s| s.trim().is_empty()).then_some(space)
}

fn render(renderer: &Renderer, body: &Map<String, Value>, kwargs: &Map<String, Value>) -> Answer<Prompt> {
    let messages = field(body, "messages").ok_or_else(|| invalid("field 'messages' is required"))?;
    let messages = messages.as_array().ok_or_else(|| invalid("field 'messages' must be a list"))?;
    if messages.is_empty() {
        return Err(invalid("field 'messages' is empty"));
    }
    let parts = |m: &Value| m.get("content").and_then(Value::as_array).is_some_and(|parts| parts.len() > 1);
    let between = if messages.iter().any(parts) && joins_parts(renderer) { "" } else { "\n" };
    let mut messages = messages.iter().map(|m| message(m, between)).collect::<Answer<Vec<_>>>()?;

    // Gemma 2 and others refuse a system message or drop it. llama-server puts its text before the next message.
    if messages[0]["role"] == "system" && !knows_system(renderer) {
        let system = messages.remove(0);
        if let Some(next) = messages.first_mut() {
            let [system, content] = [&system, next].map(|m| m["content"].as_str().unwrap_or_default());
            let both = format!("{system}\n{content}");
            next.insert("content".into(), json!(both));
        }
    }

    // The server's own variables, then the request's, name by name as in llama-server.
    let mut vars = kwargs.clone();
    if field(body, "reasoning_effort").is_some() {
        vars.retain(|name, _| !matches!(&**name, "enable_thinking" | "reasoning_effort" | "reasoning_strength"));
    }
    vars.extend(typed(body, "chat_template_kwargs", "an object", Value::as_object)?.cloned().unwrap_or_default());
    let mut thinking = flag(&vars, "enable_thinking")?;
    if let Some(effort) = text(body, "reasoning_effort")? {
        thinking = thinking.or((effort == "none").then_some(false));
        vars.entry("reasoning_effort").or_insert_with(|| json!(effort));
    }
    if let Some(effort) = field(&vars, "reasoning_effort").cloned() {
        vars.entry("reasoning_strength").or_insert(effort);
    }
    // Earlier reasoning stays in the prompt, as in llama-server. Each template has its own name for that.
    let keep = flag(&vars, "preserve_reasoning")?.unwrap_or(true);
    for (name, value) in
        [("preserve_thinking", keep), ("clear_thinking", !keep), ("truncate_history_thinking", !keep), ("drop_thinking", !keep)]
    {
        vars.entry(name).or_insert(json!(value));
    }

    // A last message from the assistant is the start of the reply, and the model continues it.
    let role = |m: &Map<String, Value>| m["role"] == "assistant";
    let begun = if messages.last().is_some_and(role) { messages.pop() } else { None };
    if begun.is_some() && messages.last().is_some_and(role) {
        return Err(invalid("two assistant messages at the end of the list"));
    }
    let popped = begun.is_some();
    let word = |m: &Map<String, Value>, k: &str| m.get(k).and_then(Value::as_str).unwrap_or_default().to_string();
    let begun = match &begun {
        Some(m) if m.contains_key("tool_calls") => return Err(invalid("an assistant message with tool calls cannot be continued")),
        Some(m) => (word(m, "reasoning_content"), word(m, "content")),
        None => Default::default(),
    };
    let continues = begun != Default::default();

    // As in llama-server a request that says nothing turns thinking on only for a template that can think.
    let marks = Marks::of(renderer.template().source());
    // Reasoning in a message of its own is written below. Without any, the reply is past thinking.
    let headed = marks.is_some_and(|m| m.header.is_some());
    if continues && headed {
        thinking = Some(!begun.0.is_empty());
    }
    vars.insert("enable_thinking".into(), json!(thinking.unwrap_or(marks.is_some())));
    vars.insert("messages".into(), Value::Array(messages.into_iter().map(Value::Object).collect()));
    // A model that may not call a tool is not told about any.
    vars.remove("tools");
    if tools(body)?.is_some() {
        vars.insert("tools".into(), listed(&body["tools"]));
    }
    // An empty one leaves nothing to continue, and llama-server then asks for no reply either.
    let ask = continues || !popped && flag(body, "add_generation_prompt")?.unwrap_or(true);
    // llama-server leaves it unset when it is off, and a template can take that to mean on.
    vars.remove("add_generation_prompt");
    if ask {
        vars.insert("add_generation_prompt".into(), json!(true));
    }
    let draw = |vars: &Map<String, Value>| {
        // Some templates only know the efforts of a model that always thinks.
        let without = (field(vars, "reasoning_effort").is_some_and(|e| e == "none")).then(|| {
            let mut vars = vars.clone();
            vars.retain(|name, _| !matches!(&**name, "reasoning_effort" | "reasoning_strength"));
            vars
        });
        let rendered =
            renderer.render(Value::Object(vars.clone())).or_else(|e| without.map_or(Err(e), |v| renderer.render(Value::Object(v))));
        let mut text = rendered.map_err(|e| {
            // The detail can quote the conversation, so it goes to the client and never to the log.
            let message = format!("{}: {}", e.message, e.detail);
            Refusal::from(Error::new(e.code, message))
        })?;
        // After a text and the result of its call, Gemma 4's template forgets to begin the reply. llama.cpp adds this too.
        if vars.contains_key("add_generation_prompt") && text.ends_with("<turn|>\n") {
            text.push_str("<|turn>model\n");
        }
        Ok::<_, Refusal>(text)
    };
    let mut text = draw(&vars)?;
    // llama-server writes the start of the reply after what the template adds to ask for one, and writes its
    // reasoning block anew. A template that cannot think gets the answer alone.
    if continues && !headed {
        vars.remove("add_generation_prompt");
        let before = draw(&vars)?;
        let shared: usize = before.chars().zip(text.chars()).take_while(|(a, b)| a == b).map(|(a, _)| a.len_utf8()).sum();
        let mut reply = text.split_off(shared);
        let (reasoning, content) = (&begun.0, &begun.1);
        if let Some(marks) = marks {
            // llama-server writes the block with the space that the template writes around it in an earlier reply, and
            // with none if the template leaves earlier reasoning out.
            let mut sample = vars.clone();
            sample.insert(
                "messages".into(),
                json!([{ "role": "user", "content": "q" }, { "role": "assistant", "content": SAID, "reasoning_content": THOUGHT }]),
            );
            sample.insert("enable_thinking".into(), json!(true));
            let sample = draw(&sample).ok();
            // Gemma's channel name ends with a line break, which belongs to the mark.
            let bare = [if marks.open.starts_with("<|channel>") { "\n" } else { "" }, "", ""];
            let [opened, ending, closed] = sample.as_deref().and_then(|s| spacing(s, marks)).unwrap_or(bare);
            reply.truncate(reply.find(marks.open).unwrap_or(reply.len()));
            reply.extend([marks.open, opened, reasoning]);
            if !content.is_empty() {
                reply.extend([ending, marks.end, closed]);
            }
        }
        text = before + &reply + content;
    }
    let end = text.trim_end();
    let mut split = match marks {
        None => Split::off(),
        Some(marks) if end.ends_with(marks.end) => Split::after(marks),
        Some(marks) if end.ends_with(marks.open) => Split::inside(marks),
        Some(marks) => Split::maybe(marks),
    };
    if continues && headed {
        let marks = marks.unwrap_or(&MARKS[0]);
        split = Split::answer(marks);
        if begun.0.is_empty() {
            text.push_str(&marks.header.map_or(String::new(), |h| h.user()));
        } else {
            let [opened, ending, closed] = marks.space;
            if !end.ends_with(marks.open) {
                text.push_str(&[marks.open, opened].concat());
            }
            text.push_str(&begun.0);
            if begun.1.is_empty() {
                split = Split::inside(marks);
            } else {
                text.push_str(&[ending, marks.end, closed].concat());
            }
        }
        text.push_str(&begun.1);
    } else if let Some(marks) = marks.filter(|_| continues) {
        split = if begun.1.is_empty() { Split::inside(marks) } else { Split::answer(marks) };
    } else if continues {
        split = Split::off();
    }
    Ok(Prompt { text, split, begun })
}

/// A message with the fields that templates read, and its content as one text with `between` between its parts.
fn message(m: &Value, between: &str) -> Answer<Map<String, Value>> {
    let m = m.as_object().ok_or_else(|| invalid("a message must be an object"))?;
    let role = text(m, "role")?.ok_or_else(|| invalid("a message has no 'role'"))?;
    let calls = typed(m, "tool_calls", "a list", Value::as_array)?.filter(|c| !c.is_empty());
    let reasoning = text(m, "reasoning_content")?.or(text(m, "thinking")?);
    let content = match m.get("content") {
        None if role != "assistant" => return Err(invalid("a message has no 'content'")),
        // As in llama-server `null` is enough, which clients send for a turn that said nothing.
        None if calls.is_none() && reasoning.is_none() => return Err(invalid("an assistant message needs 'content' or 'tool_calls'")),
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let texts = parts.iter().map(part).collect::<Answer<Vec<_>>>()?;
            // As llama-server joins them, nothing comes before the first part that says something.
            texts[texts.iter().take_while(|t| t.is_empty()).count()..].join(between)
        }
        Some(_) => return Err(invalid("a message's 'content' must be text or a list of parts")),
    };
    // Few templates know the newer name.
    let role = if role == "developer" { "system" } else { role };
    let mut out = Map::new();
    out.insert("role".into(), json!(role));
    out.insert("content".into(), json!(content));
    // Templates know the reasoning by one of these names, the last one if it comes before a call.
    for name in ["reasoning_content", "thinking", "tool_plan"] {
        if let Some(reasoning) = reasoning {
            out.insert(name.into(), json!(reasoning));
        }
    }
    for name in ["name", "tool_call_id"] {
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

    pub fn whole_chat(&self, reasoning: &str, content: &str, calls: Vec<Value>, finish: &str) -> Value {
        let mut message = json!({ "role": "assistant", "content": content });
        if !calls.is_empty() {
            message["tool_calls"] = calls.into();
        }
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

pub fn props(served: &Loaded, path: &str) -> Value {
    let p = &served.defaults;
    let template = served.model.template.as_ref();
    let mut props = json!({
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
    });
    if let Some(t) = &served.model.tool_template {
        props["chat_template_tool_use"] = json!(t.source());
    }
    props
}

pub fn models(served: &Loaded, path: &str, created: u64) -> Value {
    let hp = &served.model.hp;
    let meta = json!({
        "n_vocab": hp.n_vocab,
        "n_ctx": served.n_ctx,
        "n_ctx_train": hp.n_ctx_train,
        "n_embd": hp.n_embd,
        "size": served.model.file_bytes,
    });
    model_list(path, created, meta, "completion")
}

/// The list of the one model a server has, with what it can do.
pub fn model_list(path: &str, created: u64, meta: Value, capability: &str) -> Value {
    json!({
        "object": "list",
        "data": [{ "id": path, "object": "model", "created": created, "owned_by": "draggy-engine", "meta": meta }],
        "models": [{ "name": path, "model": path, "type": "model", "capabilities": [capability] }],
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

/// The answer to `/status`. `n_ctx` is there once the model is loaded, and `failed` once the server can't go on. Errors
/// hold no text of a request, as they also go to the log.
pub fn status(path: &str, n_ctx: Option<usize>, failed: Option<&Error>, now: &Activity, queued: usize) -> Value {
    let state = match (failed, n_ctx, &now.reply) {
        (Some(_), ..) => "error",
        (None, None, _) => "loading",
        (None, Some(_), None) => "ready",
        (None, Some(_), Some(r)) if r.generated == 0 => "processing_prompt",
        (None, Some(_), Some(_)) => "generating",
    };
    let mut memory = json!({ "process_bytes": hardware::own_memory() });
    let device = hardware::device_memory();
    if device > 0 {
        memory["device_bytes"] = json!(device);
    }
    let mut status = json!({ "state": state, "model": path, "queued": queued, "memory": memory });
    if let Some(share) = loading::known_share().filter(|_| state == "loading") {
        status["progress"] = json!(share);
    }
    if let Some(n_ctx) = n_ctx {
        status["n_ctx"] = json!(n_ctx);
    }
    if let Some(r) = &now.reply {
        status["task"] = json!({
            "prompt_tokens": r.prompt,
            "cached_tokens": r.cached,
            "processed_tokens": r.processed,
            "generated_tokens": r.generated,
            "time_ms": r.started.elapsed().as_millis() as u64,
        });
    }
    if let Some(e) = failed.or(now.error.as_ref()) {
        status["error"] = json!({ "engine_code": e.code.as_str(), "message": e.message });
    }
    status
}

/// Serializes token logprobs in OpenAI chat or legacy completion format.
pub fn logprobs_value(tokens: &[TokenLogprob], legacy: bool, text_offset: &mut usize) -> Value {
    if legacy {
        let mut names = Vec::with_capacity(tokens.len());
        let mut probs = Vec::with_capacity(tokens.len());
        let mut tops = Vec::with_capacity(tokens.len());
        let mut offsets = Vec::with_capacity(tokens.len());
        for t in tokens {
            offsets.push(*text_offset);
            *text_offset += t.token.len();
            names.push(json!(t.token));
            probs.push(json!(t.logprob));
            let mut top = Map::new();
            for (tok, lp, _) in &t.top_logprobs {
                top.insert(tok.clone(), json!(lp));
            }
            tops.push(Value::Object(top));
        }
        return json!({
            "tokens": names,
            "token_logprobs": probs,
            "top_logprobs": tops,
            "text_offset": offsets,
        });
    }
    let content: Vec<Value> = tokens
        .iter()
        .map(|t| {
            let top: Vec<Value> =
                t.top_logprobs.iter().map(|(tok, lp, bytes)| json!({ "token": tok, "logprob": lp, "bytes": bytes })).collect();
            json!({ "token": t.token, "logprob": t.logprob, "bytes": t.bytes, "top_logprobs": top })
        })
        .collect();
    json!({ "content": content })
}

/// The last line of the feed when the model could not be loaded. llama-server sends `unloaded` before it exits.
pub fn load_failed(path: &str, e: &Error) -> Value {
    let error = json!({ "engine_code": e.code.as_str(), "message": e.message });
    let data = json!({ "status": "unloaded", "exit_code": 1, "error": error });
    json!({ "model": path, "event": "status_change", "data": data })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obj(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn logit_bias_validates_keys_and_bounds() {
        assert_eq!(parse_logit_bias(&obj(json!({})), 10).unwrap(), vec![]);
        assert_eq!(parse_logit_bias(&obj(json!({ "logit_bias": { "3": -100, "7": 12.5 } })), 10).unwrap().len(), 2);
        assert!(parse_logit_bias(&obj(json!({ "logit_bias": { "10": 1.0 } })), 10).is_err());
        assert!(parse_logit_bias(&obj(json!({ "logit_bias": { "abc": 1.0 } })), 10).is_err());
        assert!(parse_logit_bias(&obj(json!({ "logit_bias": { "1": 101.0 } })), 10).is_err());
        assert!(parse_logit_bias(&obj(json!({ "logit_bias": { "1": -100.1 } })), 10).is_err());
    }

    #[test]
    fn logprobs_validates_chat_and_legacy_shapes() {
        assert_eq!(parse_logprobs(&obj(json!({})), false).unwrap(), None);
        assert_eq!(parse_logprobs(&obj(json!({ "logprobs": false })), false).unwrap(), None);
        assert_eq!(parse_logprobs(&obj(json!({ "logprobs": true })), false).unwrap(), Some(0));
        assert_eq!(parse_logprobs(&obj(json!({ "logprobs": true, "top_logprobs": 5 })), false).unwrap(), Some(5));
        assert!(parse_logprobs(&obj(json!({ "logprobs": true, "top_logprobs": 21 })), false).is_err());
        assert!(parse_logprobs(&obj(json!({ "top_logprobs": 3 })), false).is_err());
        assert_eq!(parse_logprobs(&obj(json!({ "logprobs": 0 })), true).unwrap(), None);
        assert_eq!(parse_logprobs(&obj(json!({ "logprobs": 4 })), true).unwrap(), Some(4));
        assert!(parse_logprobs(&obj(json!({ "logprobs": 21 })), true).is_err());
    }
}
