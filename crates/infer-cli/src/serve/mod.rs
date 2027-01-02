//! `serve`: a local HTTP server with the part of llama-server's API that Draggy uses.

mod api;
mod embeddings;
mod format;
mod gemma;
mod http;
mod lobby;
mod room;
mod tagged;
mod text;
mod tools;
mod worker;

use crate::renderer::Renderer;
use api::{Form, Labels, Refusal};
use clap::Args;
use embeddings::Embeddings;
use format::Format;
use infer_core::generate::draft_setting;
use infer_core::hardware;
use infer_core::loading;
use infer_core::model::{KvType, Model};
use infer_core::reasoning::Part;
use infer_core::sampler::SamplerParams;
use infer_core::{Code, Error, Result};
use lobby::{Guest, Lobby};
use room::Room;
use serde_json::{json, Map, Value};
use std::ffi::OsString;
use std::fmt::Arguments;
use std::io::{self, Read, Write};
use std::net::{IpAddr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
pub(crate) use text::{Marks, Split, MARKS};
use worker::{Event, Job, Queue};

/// Requests served at once. More are told that the server is busy.
const MAX_SERVED: usize = 64;
/// Connections there can be in all. Those that are served and those in the lobby are half of them, and the others are
/// about to leave.
const MAX_CONNECTIONS: usize = 4 * MAX_SERVED;
/// How long a request waits for its turn before the client hears how many are ahead, if it asked for the progress.
const FIRST_WAIT: Duration = Duration::from_secs(1);
/// How long a request waits for room to read its body into.
const ROOM_TIME: Duration = Duration::from_secs(30);
/// Another name for `--api-key`, the same as in llama-server.
const KEY_VARIABLE: &str = "LLAMA_API_KEY";
/// How long running replies get to end when the server stops.
const STOP_TIME: Duration = Duration::from_secs(2);

/// The arguments Draggy starts llama-server with, under the same names.
#[derive(Args, Clone)]
#[command(args_override_self = true)]
pub struct ServeArgs {
    /// Path to a .gguf model
    #[arg(short, long)]
    model: PathBuf,
    /// Loopback address to listen on
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Key that clients have to send as `Authorization: Bearer KEY`, or several with commas between them. Other programs
    /// can read a command line, so better put it into the variable LLAMA_API_KEY
    #[arg(long)]
    api_key: Option<String>,
    /// Context window in tokens, up to what the model was trained on. 0 takes the largest that fits
    #[arg(short, long, default_value_t = 0)]
    ctx_size: usize,
    /// Type of the key cache: f16 or q8_0, and q4_0 is kept as q8_0 [also -ctk]
    #[arg(long, default_value = "f16")]
    cache_type_k: String,
    /// Type of the value cache, the same as for the keys [also -ctv]
    #[arg(long, default_value = "f16")]
    cache_type_v: String,
    /// Layers for the GPU. 0 keeps the model on the CPU. Any other count, auto or all picks a GPU for the whole model,
    /// unless --backend names one. Without it and without --backend, the GPU runs the model only if it can run all of
    /// it, and else the CPU does [also -ngl]
    #[arg(long, allow_hyphen_values = true)]
    pub n_gpu_layers: Option<String>,
    /// Worker threads (default: physical cores)
    #[arg(short, long)]
    pub threads: Option<usize>,
    /// Default min-p for requests that name none
    #[arg(long, value_parser = finite)]
    min_p: Option<f32>,
    /// Default temperature for requests that name none, as are the next four
    #[arg(long, alias = "temperature", value_parser = finite, allow_hyphen_values = true)]
    temp: Option<f32>,
    /// Default top-k
    #[arg(long, allow_hyphen_values = true)]
    top_k: Option<i64>,
    /// Default top-p
    #[arg(long, value_parser = finite)]
    top_p: Option<f32>,
    /// Default repeat penalty, from 0.01 to 100
    #[arg(long, value_parser = penalty)]
    repeat_penalty: Option<f32>,
    /// Default seed. -1 picks one for every reply
    #[arg(short, long, allow_hyphen_values = true)]
    seed: Option<i64>,
    /// Variables for the chat template, as a JSON object. Those of a request come first
    #[arg(long, value_parser = object)]
    chat_template_kwargs: Option<Map<String, Value>>,
    /// Serve an embedding model, which only answers /v1/embeddings. It runs on the CPU
    #[arg(long, visible_alias = "embeddings")]
    pub embedding: bool,
    /// How the vectors of the tokens become one: mean or cls. Only what the model has [needs --embedding]
    #[arg(long, requires = "embedding")]
    pooling: Option<String>,
    /// Always 1, as more requests wait their turn. With --embedding, a text gets this part of the context [also -np]
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..))]
    parallel: u8,
    /// Accepted for llama-server's sake and always on
    #[arg(long)]
    jinja: bool,
    /// Accepted for llama-server's sake, without effect. So are the next three: they only tune its speed
    #[arg(short, long)]
    batch_size: Option<usize>,
    /// Without effect [also -ub]
    #[arg(long)]
    ubatch_size: Option<usize>,
    /// Without effect [also -tb]
    #[arg(long)]
    threads_batch: Option<usize>,
    /// Without effect. The start that two prompts share is always reused
    #[arg(long)]
    cache_reuse: Option<usize>,
    /// Guesses up to this many tokens ahead from the text so far, which speeds up replies that repeat it. 0 turns it off.
    /// Has no effect on models that can't take back a wrong guess. Without this, the number in DRAGGY_DRAFT counts
    #[arg(long)]
    draft: Option<usize>,
    #[command(flatten)]
    ignored: Ignored,
}

/// llama-server's options that only change its speed, its memory use or what it prints. They are taken without effect,
/// so that a command line written for llama-server starts this server too. The help leaves them out.
#[derive(clap::Args, Clone)]
struct Ignored {
    #[arg(long, hide = true)]
    mmap: bool,
    #[arg(long, hide = true)]
    no_mmap: bool,
    #[arg(long, hide = true)]
    mlock: bool,
    #[arg(long, hide = true, num_args = 0..=1)]
    flash_attn: Option<Option<String>>,
    #[arg(long, hide = true)]
    warmup: bool,
    #[arg(long, hide = true)]
    no_warmup: bool,
    #[arg(long, hide = true)]
    no_webui: bool,
    #[arg(long, hide = true)]
    cont_batching: bool,
    #[arg(long, hide = true)]
    no_cont_batching: bool,
    #[arg(long, hide = true, allow_hyphen_values = true)]
    cache_ram: Option<i64>,
    #[arg(short, long, hide = true)]
    verbose: bool,
}

fn finite(value: &str) -> std::result::Result<f32, String> {
    value.parse().ok().filter(|n: &f32| n.is_finite()).ok_or_else(|| "not a number".into())
}

fn penalty(value: &str) -> std::result::Result<f32, String> {
    finite(value).ok().filter(|n| api::REPEAT_PENALTIES.contains(n)).ok_or_else(|| "must be between 0.01 and 100".into())
}

fn object(value: &str) -> std::result::Result<Map<String, Value>, String> {
    serde_json::from_str(value).map_err(|e| format!("not a JSON object: {e}"))
}

/// Spells out llama-server's short options of several letters, which clap cannot name.
pub fn long_names(args: impl Iterator<Item = std::ffi::OsString>) -> Vec<std::ffi::OsString> {
    let mut args: Vec<_> = args.collect();
    if args.iter().skip(1).any(|a| a == "serve") {
        for a in &mut args {
            let long = match a.to_str() {
                Some("-ctk") => "--cache-type-k",
                Some("-ctv") => "--cache-type-v",
                Some("-ngl") => "--n-gpu-layers",
                Some("-np") => "--parallel",
                Some("-ub") => "--ubatch-size",
                Some("-tb") => "--threads-batch",
                Some("-fa") => "--flash-attn",
                Some("-cb") => "--cont-batching",
                Some("-nocb") => "--no-cont-batching",
                _ => continue,
            };
            *a = long.into();
        }
    }
    args
}

/// A line for whoever started the server. It never holds text of a request. Nobody may be reading it any more.
fn say(line: Arguments) {
    let _ = writeln!(io::stderr(), "{line}");
}

struct Loaded {
    model: Arc<Model>,
    n_ctx: usize,
    defaults: SamplerParams,
    /// The template variables from the command line.
    kwargs: Map<String, Value>,
    renderer: Option<Renderer>,
    tool_renderer: Option<Renderer>,
    /// How the model writes tool calls.
    format: Option<Arc<Format>>,
}

struct Server {
    address: SocketAddr,
    path: String,
    /// What a client has to know. If there are none, everybody on this computer may ask.
    keys: Vec<String>,
    loaded: OnceLock<Loaded>,
    /// Why the load failed, for those who follow it.
    failed: OnceLock<Error>,
    queue: Queue,
    /// In place of `loaded` and `queue` when the server has an embedding model.
    embeddings: Option<Embeddings>,
    connections: AtomicUsize,
    lobby: Lobby,
    served: AtomicUsize,
    room: Room,
    stopping: AtomicBool,
}

/// A cache type there is none of here. Draggy asks for it when q8_0 may not fit the card.
const NO_CACHE_OF: &str = "q4_0";

/// Loads the model and answers until the program is told to stop.
pub fn run(args: ServeArgs, on_cpu: bool, load: impl Fn(&Path) -> Result<Arc<Model>>) -> Result<()> {
    let stored = if args.cache_type_k == NO_CACHE_OF { "q8_0" } else { &args.cache_type_k };
    let kv = match (KvType::parse(stored), args.cache_type_k == args.cache_type_v) {
        (Some(kv), true) => kv,
        _ => {
            return Err(Error::new(
                Code::Unsupported,
                format!("cache types {} and {} are not supported: use f16, q8_0 or q4_0 for both", args.cache_type_k, args.cache_type_v),
            ))
        }
    };
    if args.cache_type_k == NO_CACHE_OF {
        say(format_args!("there is no q4_0 cache, so it is q8_0, which takes almost twice the memory"));
    }
    if args.parallel > 1 && !args.embedding {
        return Err(Error::new(Code::Unsupported, "one reply is written at a time: use --parallel 1"));
    }
    if !args.host.is_loopback() {
        return Err(Error::new(Code::Refused, "the server only listens on this computer: use --host 127.0.0.1"));
    }
    let keys = keys(args.api_key.clone(), std::env::var_os(KEY_VARIABLE))?;
    let listener = TcpListener::bind((args.host, args.port)).map_err(|e| {
        let message = format!("couldn't bind HTTP server socket to {}:{}: {e}", args.host, args.port);
        Error::new(Code::Io, message)
    })?;
    let mut server = Server::new(listener.local_addr()?, &args.model, keys);
    server.embeddings = args.embedding.then(Embeddings::default);
    let server = Arc::new(server);
    // A panic message can quote the text it failed on.
    std::panic::set_hook(Box::new(|info| {
        let at = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
        say(format_args!("internal error at {at}"));
    }));
    let s = server.clone();
    ctrlc::set_handler(move || s.stop())
        .map_err(|e| Error::new(Code::Io, "cannot listen for the stop signal").with_detail(e.to_string()))?;
    let s = server.clone();
    std::thread::Builder::new().name("accept".into()).spawn(move || s.accept(listener))?;
    say(format_args!("listening on http://{}", server.address));
    // Draggy follows the load by llama-server's lines, so this one and the ones after it are worded like them.
    say(format_args!("srv    load_model: loading model '{}'", server.path));
    let end = match &server.embeddings {
        Some(embeddings) => embeddings.work(&args),
        None => server.work(&args, kv, on_cpu, load),
    };
    server.finish(end)
}

/// The keys from the command line, or else those from the variable. A mistake in them must not open the server to all.
fn keys(line: Option<String>, variable: Option<OsString>) -> Result<Vec<String>> {
    let variable = variable.filter(|v| !v.is_empty()).map(OsString::into_string).transpose();
    let Some(given) = line.map_or(variable, |line| Ok(Some(line))).map_err(|_| Error::new(Code::Invalid, "the API key is not Unicode"))?
    else {
        return Ok(Vec::new());
    };
    let keys: Vec<String> = given.split(',').map(|k| k.trim().to_string()).filter(|k| !k.is_empty()).collect();
    if keys.is_empty() {
        return Err(Error::new(Code::Invalid, "the API key is empty"));
    }
    Ok(keys)
}

/// llama-server's defaults, then what the model file recommends, then the command line.
fn defaults(args: &ServeArgs, model: &Model) -> SamplerParams {
    let mut p = SamplerParams { temperature: 0.8, ..Default::default() };
    let any = f32::MIN..=f32::MAX;
    for (name, slot, range) in [
        ("temp", &mut p.temperature, any.clone()),
        ("top_p", &mut p.top_p, any.clone()),
        ("min_p", &mut p.min_p, any.clone()),
        ("xtc_probability", &mut p.xtc_probability, any.clone()),
        ("xtc_threshold", &mut p.xtc_threshold, any),
        ("penalty_repeat", &mut p.repeat_penalty, api::REPEAT_PENALTIES),
    ] {
        let Some(value) = model.recommended.get(name).and_then(|v| v.as_f64()).map(|v| v as f32) else { continue };
        // A request could not ask for it either.
        if range.contains(&value) {
            *slot = value;
        } else {
            say(format_args!("the model file recommends {value} for '{name}', which is out of range and not used"));
        }
    }
    let whole = |name: &str| model.recommended.get(name).and_then(|v| v.as_i64());
    p.top_k = whole("top_k").map_or(p.top_k, |k| k.clamp(0, u32::MAX as i64) as u32);
    p.penalty_last_n = whole("penalty_last_n").map_or(p.penalty_last_n, |n| usize::try_from(n).unwrap_or(usize::MAX));
    p.min_p = args.min_p.unwrap_or(p.min_p);
    p.temperature = args.temp.unwrap_or(p.temperature);
    p.top_k = args.top_k.map_or(p.top_k, |k| k.clamp(0, u32::MAX as i64) as u32);
    p.top_p = args.top_p.unwrap_or(p.top_p);
    p.repeat_penalty = args.repeat_penalty.unwrap_or(p.repeat_penalty);
    p.seed = args.seed.and_then(api::seed);
    p
}

/// The context window to run with, or why there is no memory for it.
fn context(args: &ServeArgs, model: &Model, kv: KvType, on_cpu: bool, available: u64) -> Result<usize> {
    let per_token = model.cache_bytes_per_token(kv);
    let free = available.saturating_sub(model.memory_bytes());
    let trained = model.hp.n_ctx_train;
    if args.ctx_size == 0 {
        let plan = infer_core::plan::plan(model.bytes_to_load(), per_token, trained, 0, free);
        return Some(plan.max_ctx).filter(|n| *n > 0).ok_or_else(|| no_room(model.bytes_to_load(), free));
    }
    let n_ctx = args.ctx_size.min(trained);
    if n_ctx < args.ctx_size {
        say(format_args!("the model was trained on {trained} tokens, so the context is no larger"));
    }
    // The weights are read from the file as needed, but the cache has to be in memory.
    let cache = per_token.saturating_mul(n_ctx as u64);
    if on_cpu && cache > free {
        return Err(no_room(cache, free));
    }
    Ok(n_ctx)
}

/// What to say when the model can't have the cache that was asked for.
fn cache_line(model: &Model, kv: KvType) -> Option<String> {
    let line =
        || format!("the heads of this model hold {} values and a q8_0 cache needs a multiple of 32, so it is f16", model.hp.head_dim);
    (model.kv_type(kv) != kv).then(line)
}

/// llama-server's report of the layers on the GPU, which Draggy reads. llama.cpp counts the output layer as one more.
fn offload_line(n_layer: usize, on_card: bool, none_of_those_asked_for: bool) -> Option<String> {
    let total = n_layer + 1;
    let layers = match (on_card, none_of_those_asked_for) {
        (true, _) => total,
        (false, true) => 0,
        (false, false) => return None,
    };
    Some(format!("load_tensors: offloaded {layers}/{total} layers to GPU"))
}

/// Runs `open`, and once more when the GPU had no room or failed and `leave` can give it up.
fn or_on_cpu<T>(open: impl Fn() -> Result<T>, leave: impl FnOnce() -> bool) -> Result<T> {
    match open() {
        Err(e) if matches!(e.code, Code::Backend | Code::OutOfMemory) && leave() => {
            say(format_args!("{}. It runs on the CPU instead", e.message));
            open()
        }
        other => other,
    }
}

/// Contexts below the largest are tried in multiples of this.
const CTX_STEP: usize = 256;

/// The largest context up to `most` that `make` has room for, found within an eighth, and what it made. The error is
/// the one for `most`.
fn largest<T>(most: usize, make: impl Fn(usize) -> Result<T>) -> Result<(usize, T)> {
    let first = match make(most) {
        Ok(made) => return Ok((most, made)),
        Err(e) => e,
    };
    let down = |n: usize| n / CTX_STEP * CTX_STEP;
    let (mut over, mut fits) = (most, down(most / 2));
    // What a try makes is dropped at once, so that the next one has all of the memory.
    while fits > 0 && make(fits).is_err() {
        (over, fits) = (fits, down(fits / 2));
    }
    if fits == 0 {
        return Err(first);
    }
    while over - fits > (fits / 8).max(CTX_STEP) {
        // At least a step up, as half of the way can round down to `fits` again.
        let between = down(fits + (over - fits) / 2).max(fits + CTX_STEP);
        match make(between) {
            Ok(_) => fits = between,
            Err(_) => over = between,
        }
    }
    Ok((fits, make(fits)?))
}

fn refused(e: Error, n_ctx: usize) -> Error {
    if e.code != Code::Backend {
        return e;
    }
    // The console and `/status` show the message alone, so the GPU's reason has to be in it.
    let message = format!("{} with a context of {n_ctx} tokens: {}", e.message, e.detail);
    Error::new(e.code, message).with_detail(e.detail)
}

fn no_room(need: u64, free: u64) -> Error {
    let message = format!(
        "not enough memory: {} MiB needed and {} MiB free. Choose a smaller context or model, or close other programs",
        need >> 20,
        free >> 20
    );
    Error::new(Code::OutOfMemory, message)
}

/// Tells the thread that listens to a client to end, even when the reply ends in a panic. Its handle of the socket
/// would keep the connection open and the client waiting.
struct Leave<'a>(&'a AtomicBool);

impl Drop for Leave<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Counts a connection for as long as it lives.
struct Place<'a>(&'a AtomicUsize);

impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Server {
    fn new(address: SocketAddr, model: &Path, keys: Vec<String>) -> Server {
        Server {
            address,
            path: model.to_string_lossy().into_owned(),
            keys,
            loaded: OnceLock::new(),
            failed: OnceLock::new(),
            queue: Queue::default(),
            embeddings: None,
            connections: AtomicUsize::new(0),
            lobby: Lobby::new(MAX_SERVED),
            served: AtomicUsize::new(0),
            // Room for one of the largest, or for many of the usual ones.
            room: Room::new(http::MAX_BODY),
            stopping: AtomicBool::new(false),
        }
    }

    /// Loads the model and writes replies until that is no longer possible.
    fn work(&self, args: &ServeArgs, kv: KvType, on_cpu: bool, load: impl Fn(&Path) -> Result<Arc<Model>>) -> Result<()> {
        let start = Instant::now();
        let open = || {
            let model = load(&args.model)?;
            // A graph backend keeps the model and its cache on the card, so free RAM says nothing about the context.
            let on_card = crate::runs_on().is_some_and(|(name, offload)| name != "cpu" && offload.is_none());
            let ram = if on_card { u64::MAX } else { hardware::ram_available() };
            let most = context(args, &model, kv, on_cpu || crate::no_gpu(), ram)?;
            // Only a session shows whether the cache fits on the GPU. Until there is one, the server is not ready.
            let make = |n| worker::session(&model, n, kv);
            // The plan doesn't count what the card has left, so a context nobody asked for may have to be smaller.
            // One asked for with q4_0 was sized for about half the memory that q8_0 takes.
            let shrinks = args.ctx_size == 0 || args.cache_type_k == NO_CACHE_OF;
            let made = if shrinks { largest(most, make) } else { make(most).map(|sess| (most, sess)) };
            let (n_ctx, sess) = made.map_err(|e| refused(e, most))?;
            Ok((model, on_card, most, n_ctx, sess))
        };
        let (model, on_card, most, n_ctx, sess) = or_on_cpu(open, crate::leave_gpu)?;
        if let Some(line) = cache_line(&model, kv) {
            say(format_args!("{line}"));
        }
        let defaults = defaults(args, &model);
        if n_ctx < most {
            say(format_args!("there is no room for a context of {most} tokens, so it is {n_ctx}"));
        }
        let renderer = model.template.clone().map(Renderer::new);
        let tool_renderer = model.tool_template.clone().map(Renderer::new);
        let format = tool_renderer.as_ref().or(renderer.as_ref()).and_then(|r| {
            let ends: Vec<&str> =
                (0..model.tok.tokens.len()).filter(|id| model.tok.is_eog(*id as u32)).map(|id| &*model.tok.tokens[id]).collect();
            Format::of(r.template().source(), &|vars| r.render(vars).ok(), &ends, &model.tok.tokens).map(Arc::new)
        });
        // One model marks its reasoning in one way, whichever template a request uses.
        let marks = [&renderer, &tool_renderer].into_iter().flatten().find_map(|r| Marks::of(r.template().source())).unwrap_or(&MARKS[0]);
        let kwargs = args.chat_template_kwargs.clone().unwrap_or_default();
        let loaded = Loaded { model: model.clone(), n_ctx, defaults, kwargs, renderer, tool_renderer, format: format.clone() };
        let no_gpu = crate::runs_on().is_some_and(|(name, _)| name == "cpu");
        let asked = crate::gpu_by_default() || crate::wants_gpu(args.n_gpu_layers.as_deref());
        if let Some(line) = offload_line(model.hp.n_layer, on_card, no_gpu && asked) {
            say(format_args!("{line}"));
        }
        say(format_args!("srv    load_model: model loaded in {:.1} s with a context of {n_ctx} tokens", start.elapsed().as_secs_f64()));
        let _ = self.loaded.set(loaded);
        worker::run(model, sess, kv, format.as_deref(), marks, args.draft.unwrap_or_else(draft_setting), &self.queue)
    }

    /// Ends the server with what became of the model.
    fn finish(&self, end: Result<()>) -> Result<()> {
        if let Err(e) = &end {
            let _ = self.failed.set(e.clone());
        }
        self.close();
        end
    }

    /// Ends the replies and gives them a moment to say so.
    fn close(&self) {
        self.stopping.store(true, Ordering::SeqCst);
        let why = self.failed.get().cloned().unwrap_or_else(worker::stopping);
        self.queue.stop(&why);
        self.embeddings.iter().for_each(|e| e.queue.stop(&why));
        let start = Instant::now();
        while self.connections.load(Ordering::SeqCst) > 0 && start.elapsed() < STOP_TIME {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Runs on the signal's own thread and ends the program.
    fn stop(&self) {
        self.close();
        say(format_args!("stopped"));
        std::process::exit(0);
    }

    fn accept(self: Arc<Self>, listener: TcpListener) {
        loop {
            // The lobby has told its oldest ones to leave, which takes them a moment.
            while self.connections.load(Ordering::SeqCst) >= MAX_CONNECTIONS {
                std::thread::sleep(Duration::from_millis(5));
            }
            let sock = match listener.accept() {
                Ok((sock, _)) => sock,
                Err(_) => {
                    // Out of file handles, most likely. It passes when connections end.
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                }
            };
            self.connections.fetch_add(1, Ordering::SeqCst);
            let server = self.clone();
            let serve = move || {
                let _place = Place(&server.connections);
                // An error here is a client that left.
                let _ = server.connection(sock);
            };
            if self.stopping.load(Ordering::SeqCst) || std::thread::Builder::new().name("connection".into()).spawn(serve).is_err() {
                // The closure was dropped with the socket in it, so nothing counted this connection down.
                self.connections.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }

    fn connection(&self, mut sock: TcpStream) -> io::Result<()> {
        http::prepare(&sock)?;
        let mut guest = Some(self.lobby.enter());
        let mut read = http::read_head(&mut sock, self.address, &self.keys, &|| guest.as_ref().is_none_or(Guest::may_stay))?;
        if let Ok(head) = &mut read {
            // Other names that llama-server has for these, which its clients may use.
            let other = match head.path.as_str() {
                "/v1/health" => Some("/health"),
                "/models" => Some("/v1/models"),
                "/chat/completions" => Some("/v1/chat/completions"),
                _ => None,
            };
            head.path = other.map_or(std::mem::take(&mut head.path), String::from);
        }
        let outcome = match read {
            // This takes no place, so that whoever started the server can always see how it is.
            Ok(head) if head.is("GET", "/health") => match self.ready() {
                true => Ok(http::reply(&mut sock, 200, &json!({ "status": "ok" }).to_string())?),
                false => Err(Refusal::loading()),
            },
            // Neither does this, which llama-server has no path for. An embedding server has no replies to tell of.
            Ok(head) if head.is("GET", "/status") && self.embeddings.is_none() => {
                Ok(http::reply(&mut sock, 200, &self.status().to_string())?)
            }
            Ok(head) => match self.place() {
                Some(_place) => {
                    guest = None;
                    self.route(&mut sock, head)?
                }
                None => Err(Error::new(Code::Busy, "too many connections; try again in a moment").into()),
            },
            Err(refusal) => Err(refusal),
        };
        if let Err(refusal) = outcome {
            http::reply(&mut sock, refusal.status, &refusal.body().to_string())?;
            let guest = guest.unwrap_or_else(|| self.lobby.enter());
            http::close_after_refusal(&mut sock, &|| guest.may_stay());
        }
        Ok(())
    }

    /// What the model is doing.
    fn status(&self) -> Value {
        let n_ctx = self.loaded.get().map(|l| l.n_ctx);
        let mut status = api::status(&self.path, n_ctx, self.failed.get(), &self.queue.activity(), self.queue.waiting());
        if let (Some(_), Some((name, offload))) = (n_ctx, crate::runs_on()) {
            status["backend"] = json!(name);
            if let Some(offload) = offload {
                status["offload"] = json!(offload);
            }
        }
        status
    }

    /// A place among the requests that are served, if one is free.
    fn place(&self) -> Option<Place<'_>> {
        let mut served = self.served.load(Ordering::SeqCst);
        while served < MAX_SERVED {
            match self.served.compare_exchange_weak(served, served + 1, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => return Some(Place(&self.served)),
                Err(now) => served = now,
            }
        }
        None
    }

    /// Reads the body of a request once there is room for it.
    fn body(&self, sock: &mut TcpStream, r: &mut http::Head) -> io::Result<std::result::Result<Body<'_>, Refusal>> {
        // What a body turns into can take 90 times its size. The room is there before the first byte is read.
        let Some(room) = self.room.take(r.length, ROOM_TIME) else {
            return Ok(Err(Error::new(Code::Busy, "too many large requests at once; try again in a moment").into()));
        };
        Ok(Ok(Body { bytes: http::read_body(sock, r)?, _room: room }))
    }

    /// Answers a request, or says why it is refused. An I/O error means that the client left.
    fn route(&self, sock: &mut TcpStream, mut r: http::Head) -> io::Result<std::result::Result<(), Refusal>> {
        const GETS: [&str; 2] = ["/props", "/v1/models"];
        const POSTS: [&str; 2] = ["/tokenize", "/apply-template"];
        const REPLIES: [&str; 2] = ["/v1/chat/completions", "/v1/completions"];
        if let Some(embeddings) = &self.embeddings {
            return embeddings.route(self, sock, r);
        }
        if r.is("POST", embeddings::PATH) {
            return Ok(Err(embeddings::not_here("this server has a model that writes text. Start one with --embedding for vectors")));
        }
        if r.is("GET", "/models/sse") {
            // Nothing may come in it for a long time. So here the end of the input still counts as leaving.
            return self.while_there(sock, false, |sock, client| self.follow_load(sock, r.http11, client.cancel).map(Ok));
        }
        let known = GETS.iter().any(|p| r.is("GET", p)) || POSTS.iter().chain(&REPLIES).any(|p| r.is("POST", p));
        if !known {
            return Ok(Err(Refusal::not_found()));
        }
        let Some(served) = self.loaded.get() else { return Ok(Err(Refusal::loading())) };
        let body = match self.body(sock, &mut r)? {
            Ok(body) => body,
            Err(refusal) => return Ok(Err(refusal)),
        };
        if REPLIES.contains(&r.path.as_str()) {
            return self.while_there(sock, r.http11, |sock, client| self.write(sock, served, &r, body, client));
        }
        let answer = match r.path.as_str() {
            "/props" => Ok(api::props(served, &self.path)),
            "/v1/models" => Ok(api::models(served, &self.path, now())),
            "/tokenize" => api::parse_body(&body.bytes).and_then(|b| served.tokenize(&b)),
            _ => api::parse_body(&body.bytes).and_then(|b| served.apply_template(&b)),
        };
        let answer = answer.map(|a| a.to_string());
        // A client that reads its reply slowly, or never, keeps no room from the others.
        drop(body);
        match answer {
            Ok(body) => http::reply(sock, 200, &body).map(Ok),
            Err(refusal) => Ok(Err(refusal)),
        }
    }

    /// Reports the load as it happens, in steps of at least a hundredth while weights are copied to a device, and ends
    /// with it. The step that reaches 1 is sent however small it is, because a client reads it as the weights being in.
    fn follow_load(&self, sock: &mut TcpStream, chunked: bool, gone: &AtomicBool) -> io::Result<()> {
        let mut events = http::Events::start(sock, chunked)?;
        if !self.ready() {
            let line = |share: Option<f64>| {
                let mut event = api::load_event(&self.path, Some(share.unwrap_or_default()));
                if share.is_none() {
                    event["data"] = json!({ "status": "loading" });
                }
                event.to_string()
            };
            let mut told = loading::known_share();
            events.send(&line(told))?;
            while !self.ready() {
                if self.stopping.load(Ordering::SeqCst) || gone.load(Ordering::Relaxed) {
                    // The reason is set before the server stops.
                    if let Some(e) = self.failed.get() {
                        events.send(&api::load_failed(&self.path, e).to_string())?;
                        return events.finish();
                    }
                    return Ok(());
                }
                let share = loading::known_share();
                let news = |(told, share): (f64, f64)| share - told >= 0.01 || (share >= 1.0 && told < 1.0);
                if told.zip(share).map_or(told != share, news) {
                    told = share;
                    events.send(&line(told))?;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        events.send(&api::load_event(&self.path, None).to_string())?;
        events.finish()
    }

    /// Whether the model the server was started with is loaded, of either kind.
    fn ready(&self) -> bool {
        self.embeddings.as_ref().map_or_else(|| self.loaded.get().is_some(), |e| e.ready())
    }

    /// Writes a reply for as long as the client is there. `answer` gets a flag that is set once the client is gone.
    fn while_there(
        &self,
        sock: &mut TcpStream,
        http11: bool,
        answer: impl FnOnce(&mut TcpStream, Client) -> io::Result<std::result::Result<(), Refusal>>,
    ) -> io::Result<std::result::Result<(), Refusal>> {
        let cancel = Arc::new(AtomicBool::new(false));
        // A client that leaves closes its end, which the read below notices at once. The timeout is for Windows, where the
        // shutdown at the end does not wake a read.
        sock.set_read_timeout(Some(Duration::from_millis(250)))?;
        let ear = sock.try_clone()?;
        let (gone, talk) = (cancel.clone(), Arc::new(Talk::default()));
        let heard = talk.clone();
        let listener = std::thread::Builder::new().name("client".into()).spawn(move || listen(ear, http11, &gone, &heard));
        let Ok(listener) = listener else {
            return Ok(Err(Error::new(Code::Busy, "too many threads are running").into()));
        };
        let leave = Leave(&cancel);
        let outcome = answer(sock, Client { cancel: &cancel, talk: &talk });
        drop(leave);
        if matches!(outcome, Ok(Err(_))) {
            talk.begin();
            // The refusal is still to be written, and the listener leaves when the client does.
            return outcome;
        }
        // One end at a time: macOS refuses both together after the client has closed its side, and then sends no end.
        let _ = sock.shutdown(Shutdown::Write);
        let _ = sock.shutdown(Shutdown::Read);
        let _ = listener.join();
        outcome
    }

    fn write(
        &self,
        sock: &mut TcpStream,
        served: &Loaded,
        r: &http::Head,
        body: Body,
        client: Client,
    ) -> io::Result<std::result::Result<(), Refusal>> {
        let cancel = client.cancel;
        let wanted = api::parse_body(&body.bytes).and_then(|b| match r.path.as_str() {
            "/v1/completions" => served.completion(&b, cancel),
            _ => served.chat(&b, cancel),
        });
        drop(body);
        if cancel.load(Ordering::Relaxed) {
            say(format_args!("a client left before its request was ready for the model"));
            return Err(io::ErrorKind::ConnectionAborted.into());
        }
        let g = match wanted {
            Ok(generation) => generation,
            Err(refusal) => return Ok(Err(refusal)),
        };
        let (tx, events) = channel();
        let turn = Turn { total: g.task.prompt.len(), ahead: &|| self.queue.ahead(cancel) };
        let job = Job { task: g.task, events: tx, cancel: cancel.clone() };
        if let Err(e) = self.queue.push(job) {
            return Ok(Err(e.into()));
        }
        let labels = Labels { id: new_id("chatcmpl-"), created: now(), model: self.path.clone() };
        let next = Incoming { events, client };
        match g.form.stream {
            true => stream(sock, &labels, &g.form, &next, &turn, r.http11),
            false => whole(sock, &labels, &g.form, &next, g.begun),
        }
    }
}

/// The bytes of a request and the room they take.
struct Body<'a> {
    bytes: Vec<u8>,
    _room: room::Taken<'a>,
}

/// What a reply and the thread that listens to its client tell each other.
#[derive(Clone, Copy)]
struct Client<'a> {
    /// The client left, or the reply is over.
    cancel: &'a Arc<AtomicBool>,
    talk: &'a Talk,
}

/// How far the two sides of a connection are.
#[derive(Default)]
struct Talk {
    /// The reply has begun, so only the reply itself may write.
    begun: Mutex<bool>,
    /// The client sends nothing more. It still waits for the reply, or it is gone.
    ended: AtomicBool,
}

impl Talk {
    fn begin(&self) {
        *self.begun.lock().unwrap_or_else(PoisonError::into_inner) = true;
    }
}

/// Finds out when the client leaves. One that only closed its sending side still waits for the reply, and gets signs until
/// the reply begins. HTTP/1.0 has no interim replies, and there the end counts as leaving, as in llama-server.
fn listen(mut sock: TcpStream, http11: bool, gone: &AtomicBool, talk: &Talk) {
    let mut rest = [0; 1024];
    let mut signs = None;
    while !gone.load(Ordering::Relaxed) {
        let left = match &mut signs {
            None => match sock.read(&mut rest) {
                Ok(0) if http11 => {
                    talk.ended.store(true, Ordering::Relaxed);
                    signs = Some(http::Signs::new());
                    false
                }
                Ok(n) => n == 0,
                Err(e) => !http::is_wait(&e),
            },
            Some(signs) => {
                std::thread::sleep(Duration::from_millis(50));
                let begun = talk.begun.lock().unwrap_or_else(PoisonError::into_inner);
                if *begun {
                    // Now the reply itself finds out.
                    return;
                }
                signs.before_reply(&mut sock).is_err()
            }
        };
        if left {
            gone.store(true, Ordering::Relaxed);
        }
    }
}

/// Where a request is in the queue.
struct Turn<'a> {
    /// The tokens of its prompt.
    total: usize,
    /// The requests before it, counting the running one. None when it doesn't wait.
    ahead: &'a dyn Fn() -> Option<usize>,
}

/// The events of one reply, for as long as the client is there.
struct Incoming<'a, E = Event> {
    events: Receiver<E>,
    client: Client<'a>,
}

impl<E> Incoming<'_, E> {
    fn next(&self) -> io::Result<E> {
        self.next_while(|| Ok(()))
    }

    /// Runs `check` before each short wait, and at least once.
    fn next_while(&self, mut check: impl FnMut() -> io::Result<()>) -> io::Result<E> {
        loop {
            check()?;
            if let Some(event) = self.short_wait()? {
                return Ok(event);
            }
        }
    }

    /// None when `most` is over.
    fn next_within(&self, most: Duration) -> io::Result<Option<E>> {
        let end = Instant::now() + most;
        while Instant::now() < end {
            if let Some(event) = self.short_wait()? {
                return Ok(Some(event));
            }
        }
        Ok(None)
    }

    fn short_wait(&self) -> io::Result<Option<E>> {
        match self.events.recv_timeout(Duration::from_millis(100)) {
            Ok(event) => Ok(Some(event)),
            Err(RecvTimeoutError::Timeout) if !self.client.cancel.load(Ordering::Relaxed) => Ok(None),
            Err(_) => Err(io::ErrorKind::ConnectionAborted.into()),
        }
    }
}

fn finish_reason(cut: bool, called: bool) -> &'static str {
    if cut {
        "length"
    } else if called {
        "tool_calls"
    } else {
        "stop"
    }
}

fn whole(
    sock: &mut TcpStream,
    labels: &Labels,
    form: &Form,
    events: &Incoming,
    begun: (String, String),
) -> io::Result<std::result::Result<(), Refusal>> {
    // As in llama-server the reply starts with the part that the client wrote.
    let (mut reasoning, mut content) = begun;
    if !reasoning.is_empty() && !content.is_empty() {
        reasoning.push('\n');
    }
    let mut calls: Vec<(String, String)> = Vec::new();
    let mut logprobs: Vec<worker::TokenLogprob> = Vec::new();
    loop {
        match events.next()? {
            Event::Prompt { .. } => {}
            Event::Text(Part::Reasoning, t) => reasoning.push_str(&t),
            Event::Text(Part::Answer, t) => content.push_str(&t),
            Event::Logprob(lp) => logprobs.push(lp),
            Event::Call(name) => calls.push((name, String::new())),
            Event::Arguments(t) => calls.iter_mut().last().into_iter().for_each(|(_, arguments)| arguments.push_str(&t)),
            Event::Failed(e) => return Ok(Err(e.into())),
            Event::Done { stats, cut } => {
                let finish = finish_reason(cut, !calls.is_empty());
                let call = |(name, arguments)| json!({ "type": "function", "function": { "name": name, "arguments": arguments }, "id": new_id("call_") });
                let calls = calls.into_iter().map(call).collect();
                let mut body =
                    if form.legacy { labels.text(&content, Some(finish)) } else { labels.whole_chat(&reasoning, &content, calls, finish) };
                if form.logprobs {
                    let mut offset = 0;
                    body["choices"][0]["logprobs"] = api::logprobs_value(&logprobs, form.legacy, &mut offset);
                }
                body["usage"] = api::usage(&stats);
                body["timings"] = api::timings(&stats);
                events.client.talk.begin();
                return http::reply(sock, 200, &body.to_string()).map(Ok);
            }
        }
    }
}

fn stream(
    sock: &mut TcpStream,
    labels: &Labels,
    form: &Form,
    events: &Incoming,
    turn: &Turn,
    chunked: bool,
) -> io::Result<std::result::Result<(), Refusal>> {
    let progress = form.progress && !form.legacy;
    // The status is sent with the first event, so that a reply that fails before it gets a proper one. Only a client that
    // asked for the progress and has to wait gets the status earlier.
    let mut first = if progress { events.next_within(FIRST_WAIT)? } else { None };
    if first.is_none() && !(progress && (turn.ahead)().is_some()) {
        first = Some(events.next()?);
    }
    if let Some(Event::Failed(e)) = first {
        return Ok(Err(e.into()));
    }
    events.client.talk.begin();
    let mut out = http::Events::start(sock, chunked)?;
    let mut signs = None;
    let mut sign = |out: &mut http::Events| match events.client.talk.ended.load(Ordering::Relaxed) {
        true => out.sign(signs.get_or_insert_with(http::Signs::new)),
        false => Ok(()),
    };
    let mut event = match first {
        Some(event) => event,
        None => {
            let mut told = None;
            events.next_while(|| {
                sign(&mut out)?;
                let ahead = (turn.ahead)();
                if ahead.is_none() || ahead == told {
                    return Ok(());
                }
                told = ahead;
                let mut v = labels.role_event();
                v["prompt_progress"] = json!({ "total": turn.total, "cache": 0, "processed": 0, "time_ms": 0, "waiting": ahead });
                out.send(&v.to_string())
            })?
        }
    };
    let mut begun = form.legacy;
    let mut calls = 0;
    let mut pending_lp: Vec<worker::TokenLogprob> = Vec::new();
    let mut text_offset = 0usize;
    loop {
        let mut send = |v: &Value| out.send(&v.to_string());
        if !begun && !matches!(event, Event::Prompt { .. } | Event::Failed(_)) {
            send(&labels.role_event())?;
            begun = true;
        }
        match event {
            Event::Prompt { cached, processed, ms, total } if progress => {
                let mut v = labels.role_event();
                v["prompt_progress"] = json!({ "total": total, "cache": cached, "processed": processed, "time_ms": ms });
                send(&v)?;
            }
            Event::Prompt { .. } => {}
            Event::Logprob(lp) => pending_lp.push(lp),
            Event::Text(_, t) if form.legacy => {
                let mut v = labels.text(&t, None);
                if form.logprobs && !pending_lp.is_empty() {
                    v["choices"][0]["logprobs"] = api::logprobs_value(&pending_lp, true, &mut text_offset);
                    pending_lp.clear();
                }
                send(&v)?;
            }
            Event::Text(Part::Reasoning, t) => {
                let mut v = labels.chat_event(json!({ "reasoning_content": t }), None);
                if form.logprobs && !pending_lp.is_empty() {
                    v["choices"][0]["logprobs"] = api::logprobs_value(&pending_lp, false, &mut text_offset);
                    pending_lp.clear();
                }
                send(&v)?;
            }
            Event::Text(Part::Answer, t) => {
                let mut v = labels.chat_event(json!({ "content": t }), None);
                if form.logprobs && !pending_lp.is_empty() {
                    v["choices"][0]["logprobs"] = api::logprobs_value(&pending_lp, false, &mut text_offset);
                    pending_lp.clear();
                }
                send(&v)?;
            }
            Event::Call(name) => {
                let function = json!({ "name": name, "arguments": "" });
                let call = json!({ "index": calls, "id": new_id("call_"), "type": "function", "function": function });
                send(&labels.chat_event(json!({ "tool_calls": [call] }), None))?;
                calls += 1;
            }
            Event::Arguments(t) => {
                let call = json!({ "index": calls - 1, "function": { "arguments": t } });
                send(&labels.chat_event(json!({ "tool_calls": [call] }), None))?;
            }
            Event::Failed(e) => {
                send(&Refusal::from(e).body())?;
                break;
            }
            Event::Done { stats, cut } => {
                let finish = Some(finish_reason(cut, calls > 0));
                let mut v = if form.legacy { labels.text("", finish) } else { labels.chat_event(json!({}), finish) };
                if form.logprobs && !pending_lp.is_empty() {
                    v["choices"][0]["logprobs"] = api::logprobs_value(&pending_lp, form.legacy, &mut text_offset);
                    pending_lp.clear();
                }
                if form.usage {
                    send(&v)?;
                    v = labels.usage_event();
                }
                if form.usage || form.legacy {
                    v["usage"] = api::usage(&stats);
                }
                v["timings"] = api::timings(&stats);
                send(&v)?;
                out.send("[DONE]")?;
                break;
            }
        }
        // Many events write nothing, such as those of the prompt.
        event = events.next_while(|| sign(&mut out))?;
    }
    out.finish().map(Ok)
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn new_id(kind: &str) -> String {
    use std::hash::{BuildHasher, Hasher, RandomState};
    let part = || RandomState::new().build_hasher().finish();
    format!("{kind}{:016x}{:016x}", part(), part())
}

#[cfg(test)]
#[path = "../../../infer-core/tests/common/mod.rs"]
mod made_up;

#[cfg(test)]
#[path = "../../tests/tiny/mod.rs"]
#[allow(dead_code)]
pub mod tiny;

#[cfg(test)]
mod tests {
    use super::text::Split;
    use super::worker::Task;
    use super::*;
    use clap::Parser;
    use infer_core::graph::{Decoder, Experts, GraphDevice, GraphModel, GraphSession, GraphStats, LoadError, StepTime, Timing};

    #[derive(Parser)]
    struct Line {
        #[command(flatten)]
        args: ServeArgs,
    }

    #[test]
    fn a_table_that_stays_in_the_file_takes_no_memory() {
        let path = std::env::temp_dir().join(format!("draggy-serve-table-{}.gguf", std::process::id()));
        std::fs::write(&path, made_up::model(&made_up::sparse()).bytes()).unwrap();
        let model = Model::load(&path).unwrap();
        // Windows can't remove a file that is mapped.
        let _ = std::fs::remove_file(&path);
        let args = Line::parse_from(["serve", "-m", "x"]).args;
        let most = |weights: u64, available: u64| {
            infer_core::plan::plan(weights, model.kv_bytes_per_token(), model.hp.n_ctx_train, 0, available - model.memory_bytes()).max_ctx
        };
        // The least memory, to a few KB, that has room for the weights without the table.
        let least = (1..).map(|i| i * 5000 + model.memory_bytes()).find(|n| most(model.bytes_to_load(), *n) > 0).unwrap();
        assert_eq!(most(model.file_bytes, least), 0);
        assert!(context(&args, &model, KvType::F16, true, least).unwrap() > 0);
        assert_eq!(context(&args, &model, KvType::F16, true, least - 5000).unwrap_err().code, Code::OutOfMemory);
        // With the model on the card, free RAM doesn't limit the context.
        assert_eq!(context(&args, &model, KvType::F16, false, u64::MAX).unwrap(), model.hp.n_ctx_train);
    }

    #[test]
    fn a_refusal_of_the_gpu_says_why() {
        let e = Error::new(Code::Backend, "the GPU cannot run this conversation").with_detail("out of VRAM");
        assert_eq!(refused(e, 512).message, "the GPU cannot run this conversation with a context of 512 tokens: out of VRAM");
        assert_eq!(refused(Error::new(Code::OutOfMemory, "no RAM"), 512).message, "no RAM");
    }

    #[test]
    fn the_keys_of_an_index_do_not_shrink_with_the_cache() {
        let path = std::env::temp_dir().join(format!("draggy-serve-index-{}.gguf", std::process::id()));
        let sizes = made_up::Sizes { head_dim: 32, ..made_up::sparse() };
        std::fs::write(&path, made_up::model(&sizes).bytes()).unwrap();
        let model = Model::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let (all, small) = (model.kv_bytes_per_token(), model.cache_bytes_per_token(KvType::Q8_0));
        assert!(small > all * 34 / 64 && small < all, "{small} of {all}");
        let args = Line::parse_from(["serve", "-m", "x", "-c", "64"]).args;
        let room = model.memory_bytes() + small * 64;
        assert!(context(&args, &model, KvType::Q8_0, true, room).is_ok());
        assert!(context(&args, &model, KvType::Q8_0, true, room - 1).is_err());
    }

    #[test]
    fn a_cache_that_the_model_can_not_have_is_not_counted() {
        for (sizes, smaller) in [(made_up::split(), true), (made_up::Sizes { head_dim: 48, ..made_up::split() }, false)] {
            let path = std::env::temp_dir().join(format!("draggy-serve-cache-{}-{}.gguf", std::process::id(), sizes.head_dim));
            std::fs::write(&path, made_up::model(&sizes).bytes()).unwrap();
            let model = Model::load(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            let args = Line::parse_from(["serve", "-m", "x", "-c", "64"]).args;
            // Room for the cache of 64 tokens in f16 and not a byte more.
            let room = model.memory_bytes() + model.kv_bytes_per_token() * 64;
            assert_eq!(context(&args, &model, KvType::F16, true, room).unwrap(), 64);
            assert_eq!(context(&args, &model, KvType::Q8_0, true, room - 1).is_ok(), smaller, "{}", sizes.head_dim);
            assert_eq!(cache_line(&model, KvType::Q8_0).is_none(), smaller, "{}", sizes.head_dim);
            assert_eq!(cache_line(&model, KvType::F16), None);
        }
    }

    #[test]
    fn a_context_that_is_too_large_for_the_card_is_made_smaller() {
        let room = |limit: usize| move |n: usize| if n <= limit { Ok(n) } else { Err(Error::new(Code::Backend, n.to_string())) };
        assert_eq!(largest(8192, room(8192)).unwrap().0, 8192);
        let (n, made) = largest(131_072, room(50_000)).unwrap();
        assert!(n == made && n <= 50_000 && n > 50_000 - 50_000 / 8, "{n}");
        assert_eq!(largest(131_072, room(256)).unwrap().0, 256);
        // A trained context that is no multiple of the step and less than two steps above what fits.
        assert_eq!(largest(700, room(300)).unwrap().0, 256);
        // Nothing has room, so the reason is the one for the context that was wanted.
        assert_eq!(largest(1000, room(0)).unwrap_err().message, "1000");
    }

    #[test]
    fn the_layers_line_is_the_one_draggy_reads() {
        assert_eq!(offload_line(30, true, false).unwrap(), "load_tensors: offloaded 31/31 layers to GPU");
        assert_eq!(offload_line(30, false, true).unwrap(), "load_tensors: offloaded 0/31 layers to GPU");
        assert_eq!(offload_line(30, false, false), None);
    }

    #[test]
    fn a_gpu_without_room_is_left_once_and_only_when_it_may_be() {
        let calls = std::cell::Cell::new(0);
        let fails_first = |code| {
            calls.set(0);
            let calls = &calls;
            move || {
                calls.set(calls.get() + 1);
                if calls.get() == 1 {
                    return Err(Error::new(code, "no room"));
                }
                Ok(calls.get())
            }
        };
        assert_eq!(or_on_cpu(fails_first(Code::Backend), || true).unwrap(), 2);
        assert_eq!(or_on_cpu(fails_first(Code::OutOfMemory), || true).unwrap(), 2);
        assert!(or_on_cpu(fails_first(Code::Backend), || false).is_err());
        assert_eq!(calls.get(), 1);
        // No other backend would read a file better.
        assert!(or_on_cpu(fails_first(Code::Io), || true).is_err());
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn short_options_are_spelled_out_for_serve_only() {
        let run = |line: &str| {
            let out = long_names(line.split(' ').map(Into::into));
            out.iter().map(|a| a.to_str().unwrap()).collect::<Vec<_>>().join(" ")
        };
        assert_eq!(run("x serve -ngl 0 -tb 4 -t 2"), "x serve --n-gpu-layers 0 --threads-batch 4 -t 2");
        assert_eq!(run("x run m -p -ngl"), "x run m -p -ngl");
    }

    /// A device with room for one session, which fails at the first token. No session can be made after `makes` of them.
    #[derive(Clone)]
    struct Small {
        live: Arc<AtomicUsize>,
        makes: Arc<AtomicUsize>,
    }

    struct SmallSession(Small, Vec<f32>);

    impl Drop for SmallSession {
        fn drop(&mut self) {
            self.0.live.fetch_sub(1, Ordering::SeqCst);
        }
    }

    impl GraphDevice for Small {
        fn load(&self, _: &Decoder) -> std::result::Result<Arc<dyn GraphModel>, LoadError> {
            Ok(Arc::new(self.clone()))
        }
    }

    impl GraphModel for Small {
        fn name(&self) -> String {
            "small".into()
        }

        fn session(&self, _: usize) -> std::result::Result<Box<dyn GraphSession>, String> {
            // Only the worker makes sessions, so nothing happens between the two steps.
            if self.makes.load(Ordering::SeqCst) == 0 {
                return Err("no room".into());
            }
            self.makes.fetch_sub(1, Ordering::SeqCst);
            if self.live.load(Ordering::SeqCst) > 0 {
                return Err("no room".into());
            }
            self.live.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(SmallSession(self.clone(), Vec::new())))
        }

        fn measure_kernels(&self) -> std::result::Result<Vec<StepTime>, String> {
            Ok(Vec::new())
        }
    }

    impl GraphSession for SmallSession {
        fn max_batch(&self, _: bool) -> usize {
            64
        }

        fn input(&mut self, n: usize) -> &mut [f32] {
            self.1.resize(n * 4096, 0.0);
            &mut self.1
        }

        fn forward(&mut self, _: usize, _: usize, _: bool, _: &mut Vec<f32>, _: &mut Experts) -> std::result::Result<(), String> {
            Err("lost".into())
        }

        fn stats(&self) -> GraphStats {
            GraphStats::default()
        }

        fn set_timing(&mut self, _: Timing) {}

        fn take_times(&mut self) -> Vec<StepTime> {
            Vec::new()
        }
    }

    fn work(server: &Arc<Server>, makes: usize) -> Error {
        let name = format!("draggy-engine-small-{}-{makes}.gguf", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, tiny::model_file()).unwrap();
        let args = Line::parse_from(["x", "-c", "256", "-m", path.to_str().unwrap()]).args;
        let small = Small { live: Arc::default(), makes: Arc::new(makes.into()) };
        let load = move |path: &Path| {
            let mut model = Model::load(path)?;
            model.use_graph(&small).unwrap_or_else(|_| panic!("the device takes every model"));
            Ok(Arc::new(model))
        };
        let (server, (tx, rx)) = (server.clone(), channel());
        std::thread::spawn(move || tx.send(server.work(&args, KvType::F16, false, load)));
        let end = rx.recv_timeout(Duration::from_secs(120));
        let _ = std::fs::remove_file(&path);
        end.expect("it goes on without a session").expect_err("the device is broken")
    }

    #[test]
    fn the_load_feed_says_how_far_the_weights_are() {
        use std::io::BufRead;
        let server = Arc::new(Server::new(([127, 0, 0, 1], 1).into(), Path::new("x"), Vec::new()));
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        let (mut sock, _) = listener.accept().unwrap();
        let following = server.clone();
        let feed = std::thread::spawn(move || following.follow_load(&mut sock, false, &AtomicBool::new(false)));
        let mut lines = io::BufReader::new(client).lines().map(|l| l.unwrap());
        let mut next = || lines.find(|l| l.starts_with("data: ")).unwrap();
        assert!(next().contains(r#""value":0.0"#));
        loading::expect(4);
        loading::add(1);
        assert!(next().contains(r#""value":0.25"#));
        loading::add(2);
        assert!(next().contains(r#""value":0.75"#));
        loading::expect(1000);
        loading::add(995);
        assert!(next().contains(r#""value":0.995"#));
        // Too small a step for the feed, if it were not the last one.
        loading::add(5);
        assert!(next().contains(r#""value":1.0"#));
        // Nothing says how far weights are that are not read ahead, so the line has no share.
        loading::skip();
        let line = next();
        assert!(line.contains(r#""status":"loading""#) && !line.contains("progress"), "{line}");
        // Once the model is loaded there is nothing left to count.
        loading::done();
        assert!(next().contains(r#""value":1.0"#));
        server.stopping.store(true, Ordering::SeqCst);
        feed.join().unwrap().unwrap();
    }

    #[test]
    fn a_follower_that_leaves_gives_up_its_place_before_the_model_is_loaded() {
        let server = Arc::new(Server::new(([127, 0, 0, 1], 1).into(), Path::new("x"), Vec::new()));
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        client.write_all(b"GET /models/sse HTTP/1.1\r\nHost: 127.0.0.1:1\r\n\r\n").unwrap();
        let (sock, _) = listener.accept().unwrap();
        let (following, (done, ended)) = (server.clone(), channel());
        std::thread::spawn(move || {
            let _ = following.connection(sock);
            let _ = done.send(());
        });
        // The client leaves after the only line that a load without progress sends.
        let mut lines = io::BufRead::lines(io::BufReader::new(client));
        assert!(lines.any(|l| l.unwrap().starts_with("data: ")));
        drop(lines);
        let left = ended.recv_timeout(Duration::from_secs(20));
        server.stopping.store(true, Ordering::SeqCst);
        left.expect("the feed ends with its client");
    }

    #[test]
    fn the_load_feed_says_why_the_model_could_not_be_loaded() {
        use std::io::BufRead;
        let server = Arc::new(Server::new(([127, 0, 0, 1], 1).into(), Path::new("x"), Vec::new()));
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        let (mut sock, _) = listener.accept().unwrap();
        let following = server.clone();
        let feed = std::thread::spawn(move || following.follow_load(&mut sock, false, &AtomicBool::new(false)));
        let mut lines = io::BufReader::new(client).lines().map(|l| l.unwrap()).filter(|l| l.starts_with("data: "));
        assert!(lines.next().unwrap().contains(r#""status":"loading""#));
        let args = Line::parse_from(["serve", "-m", "no-such-model.gguf"]).args;
        let load = |path: &Path| Model::load(path).map(Arc::new);
        let end = server.work(&args, KvType::F16, false, load);
        assert_eq!(server.finish(end).unwrap_err().code, Code::NotFound);
        let last = lines.find(|l| !l.contains(r#""status":"loading""#)).expect("the feed says that the load failed");
        let event: Value = serde_json::from_str(&last["data: ".len()..]).unwrap();
        assert_eq!(event["event"], "status_change");
        assert_eq!(event["data"]["status"], "unloaded");
        assert_eq!(event["data"]["exit_code"], 1);
        assert_eq!(event["data"]["error"]["engine_code"], Code::NotFound.as_str());
        assert!(event["data"]["error"]["message"].is_string());
        feed.join().unwrap().unwrap();
    }

    #[test]
    fn the_status_says_what_the_model_does() {
        let mut now = worker::Activity::default();
        let of = |n_ctx, failed: Option<&Error>, now: &worker::Activity| api::status("x", n_ctx, failed, now, 1);
        assert_eq!(of(None, None, &now)["state"], "loading");
        let ready = of(Some(512), None, &now);
        assert_eq!((&ready["state"], &ready["n_ctx"], &ready["queued"]), (&json!("ready"), &json!(512), &json!(1)));
        assert!(ready["memory"]["process_bytes"].as_u64().unwrap() > 0);
        assert!(ready.get("task").is_none() && ready.get("error").is_none());

        let mut reply = worker::Progress { prompt: 9, cached: 2, processed: 5, generated: 0, started: Instant::now() };
        now.reply = Some(reply);
        let reading = of(Some(512), None, &now);
        assert_eq!((&reading["state"], &reading["task"]["processed_tokens"]), (&json!("processing_prompt"), &json!(5)));
        reply.generated = 3;
        now.reply = Some(reply);
        assert_eq!(of(Some(512), None, &now)["state"], "generating");

        let lost = Error::new(Code::Backend, "made up");
        (now.reply, now.error) = (None, Some(lost.clone()));
        let after = of(Some(512), None, &now);
        assert_eq!((&after["state"], &after["error"]["engine_code"]), (&json!("ready"), &json!(Code::Backend.as_str())));
        assert_eq!(of(None, Some(&lost), &now)["state"], "error");
    }

    #[test]
    fn a_connection_beyond_the_most_waits_until_another_one_ends() {
        let server = Arc::new(Server::new(([127, 0, 0, 1], 1).into(), Path::new("x"), Vec::new()));
        server.connections.store(MAX_CONNECTIONS, Ordering::SeqCst);
        let door = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let mut client = TcpStream::connect(door.local_addr().unwrap()).unwrap();
        client.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1:1\r\n\r\n").unwrap();
        let accepting = server.clone();
        std::thread::spawn(move || accepting.accept(door));
        client.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
        assert!(client.read(&mut [0]).is_err(), "answered at once");
        server.connections.fetch_sub(1, Ordering::SeqCst);
        client.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        assert_eq!(client.read(&mut [0]).unwrap(), 1);
    }

    #[test]
    fn a_wrong_key_does_not_open_the_server() {
        let of = |line: Option<&str>, variable: Option<&str>| keys(line.map(Into::into), variable.map(Into::into));
        assert_eq!(of(None, None).unwrap(), Vec::<String>::new());
        assert_eq!(of(None, Some("")).unwrap(), Vec::<String>::new());
        assert_eq!(of(None, Some("a, b,")).unwrap(), ["a", "b"]);
        assert_eq!(of(Some("c"), Some("a")).unwrap(), ["c"]);
        assert!(of(Some(""), None).is_err() && of(Some(" ,"), Some("a")).is_err());
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            assert!(keys(None, Some(OsString::from_vec(vec![b'a', 0xff]))).is_err());
        }
    }

    #[test]
    fn a_sign_never_goes_into_a_reply() {
        let door = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        // A usual client, which keeps its side open, gets none either.
        for (answered, ends, sent) in [(false, true, "HTTP/1.1 100 Continue\r\n\r\n"), (true, true, ""), (false, false, "")] {
            let mut client = TcpStream::connect(door.local_addr().unwrap()).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
            let sock = door.accept().unwrap().0;
            sock.set_read_timeout(Some(Duration::from_millis(50))).unwrap();
            if ends {
                client.shutdown(Shutdown::Write).unwrap();
            }
            let (gone, talk) = (AtomicBool::new(false), Talk { begun: Mutex::new(answered), ended: AtomicBool::new(false) });
            std::thread::scope(|s| {
                s.spawn(|| listen(sock, true, &gone, &talk));
                let mut got = vec![0; sent.len()];
                let read = client.read_exact(&mut got);
                if sent.is_empty() {
                    std::thread::sleep(http::FIRST_SIGN + http::FIRST_SIGN / 2);
                }
                assert!(!gone.swap(true, Ordering::Relaxed), "the client is still there");
                read.unwrap();
                assert_eq!(String::from_utf8(got).unwrap(), sent);
            });
            let mut rest = String::new();
            client.read_to_string(&mut rest).unwrap();
            if !sent.is_empty() {
                // A slow machine can let the next sign out before the client counts as gone, as GitHub's Mac has.
                rest = rest.replace(sent, "");
            }
            assert_eq!(rest, "");
        }
    }

    /// The turn of a request that doesn't wait.
    const RUNS: Turn = Turn { total: 9, ahead: &|| None };

    #[test]
    fn a_client_that_asked_for_the_progress_hears_how_many_are_ahead() {
        let server = Server::new(([127, 0, 0, 1], 1).into(), Path::new("x"), Vec::new());
        let door = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let labels = Labels { id: String::new(), created: 0, model: String::new() };
        let failed = || Event::Failed(Error::new(Code::Busy, "made up"));
        // Asked for the progress, and fails before a client is told anything.
        for (progress, early) in [(true, false), (true, true), (false, false)] {
            let mut client = TcpStream::connect(door.local_addr().unwrap()).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
            let mut sock = door.accept().unwrap().0;
            let form = Form { legacy: false, stream: true, usage: false, progress, logprobs: false };
            let ahead = Mutex::new(Some(2));
            let (tx, events) = channel();
            if early {
                tx.send(failed()).unwrap();
            }
            let mut got = String::new();
            let refused = std::thread::scope(|s| {
                // If this fails, it goes, and the reply ends.
                let tx = tx;
                let reply = s.spawn(|| {
                    let turn = Turn { total: 9, ahead: &|| *ahead.lock().unwrap() };
                    server.while_there(&mut sock, true, |sock, client| {
                        stream(sock, &labels, &form, &Incoming { events, client }, &turn, true)
                    })
                });
                if progress && !early {
                    let mut hear = |waiting: &str| {
                        while !got.ends_with(waiting) {
                            let mut byte = [0];
                            client.read_exact(&mut byte).unwrap();
                            got.push(byte[0] as char);
                        }
                    };
                    hear("\"waiting\":2");
                    *ahead.lock().unwrap() = Some(1);
                    hear("\"waiting\":1");
                } else if !early {
                    std::thread::sleep(FIRST_WAIT * 3 / 2);
                }
                if !early {
                    // Time to say the same again, which it must not.
                    std::thread::sleep(Duration::from_millis(300));
                    tx.send(failed()).unwrap();
                }
                reply.join().unwrap().unwrap().is_err()
            });
            drop(sock);
            client.read_to_string(&mut got).unwrap();
            assert_eq!(refused, early || !progress, "a refusal has a status of its own");
            if refused {
                assert_eq!(got, "", "progress: {progress}");
                continue;
            }
            let events: Vec<Value> =
                got.lines().filter_map(|l| l.strip_prefix("data: ")).map(|e| serde_json::from_str(e).unwrap()).collect();
            let told: Vec<_> = events.iter().map(|e| e["prompt_progress"].clone()).collect();
            let wait = |n| json!({ "total": 9, "cache": 0, "processed": 0, "time_ms": 0, "waiting": n });
            assert_eq!(told, [wait(2), wait(1), Value::Null], "{got}");
            assert_eq!(events[2]["error"]["code"], 503, "{got}");
        }
    }

    /// The model reads a long prompt, or it writes something that is held back.
    #[test]
    fn a_silent_stream_finds_out_whether_its_client_is_there() {
        let server = Server::new(([127, 0, 0, 1], 1).into(), Path::new("x"), Vec::new());
        let door = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let labels = Labels { id: String::new(), created: 0, model: String::new() };
        let form = Form { legacy: false, stream: true, usage: false, progress: false, logprobs: false };
        let prompt = || Event::Prompt { total: 9, cached: 0, processed: 0, ms: 0 };
        for (stays, busy) in [(true, true), (false, true), (false, false)] {
            let mut client = TcpStream::connect(door.local_addr().unwrap()).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
            let mut sock = door.accept().unwrap().0;
            let (tx, events) = channel();
            tx.send(prompt()).unwrap();
            std::thread::scope(|s| {
                let reply = s.spawn(|| {
                    server.while_there(&mut sock, true, |sock, client| {
                        stream(sock, &labels, &form, &Incoming { events, client }, &RUNS, true)
                    })
                });
                let mut head = Vec::new();
                while !head.ends_with(b"\r\n\r\n") {
                    head.push(0);
                    client.read_exact(head.last_mut().map(std::slice::from_mut).unwrap()).unwrap();
                }
                client.shutdown(Shutdown::Write).unwrap();
                let client = stays.then_some(client);
                let start = Instant::now();
                while !reply.is_finished() && start.elapsed() < if stays { http::FIRST_SIGN * 2 } else { Duration::from_secs(20) } {
                    if busy {
                        let _ = tx.send(prompt());
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
                let left = reply.is_finished();
                let _ = tx.send(Event::Failed(Error::new(Code::Busy, "made up")));
                let outcome = reply.join().unwrap();
                assert_eq!((left, outcome.is_ok()), (!stays, stays), "busy: {busy}");
                if let Some(mut client) = client {
                    let mut got = String::new();
                    client.read_to_string(&mut got).unwrap();
                    let rest = got.strip_prefix(&"3\r\n:\n\n\r\n".repeat(2)).expect("two comments");
                    assert!(!rest.contains("\n:") && rest.contains("made up") && rest.ends_with("\r\n0\r\n\r\n"), "{got}");
                }
            });
        }
    }

    #[test]
    fn a_refused_request_takes_one_place_in_the_lobby() {
        let server = Server::new(([127, 0, 0, 1], 1).into(), Path::new("x"), Vec::new());
        server.served.store(MAX_SERVED, Ordering::SeqCst);
        let door = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let guests: Vec<_> = (1..MAX_SERVED).map(|_| server.lobby.enter()).collect();
        let mut client = TcpStream::connect(door.local_addr().unwrap()).unwrap();
        client.write_all(b"GET /props HTTP/1.1\r\nHost: 127.0.0.1:1\r\n\r\n").unwrap();
        client.shutdown(Shutdown::Write).unwrap();
        server.connection(door.accept().unwrap().0).unwrap();
        let mut got = String::new();
        client.read_to_string(&mut got).unwrap();
        assert!(got.starts_with("HTTP/1.1 503"), "{got}");
        assert!(guests.iter().all(Guest::may_stay));
    }

    #[test]
    fn a_server_without_room_for_a_session_is_never_ready() {
        let server = Arc::new(Server::new(([127, 0, 0, 1], 1).into(), Path::new("x"), Vec::new()));
        let e = work(&server, 0);
        assert!(e.code == Code::Backend && e.detail == "no room", "{e}");
        assert!(server.loaded.get().is_none());
    }

    #[test]
    fn a_failed_session_goes_before_the_next_one_comes() {
        let server = Arc::new(Server::new(([127, 0, 0, 1], 1).into(), Path::new("x"), Vec::new()));
        let (events, replies) = channel();
        let ask = || {
            let job = Job {
                task: Task {
                    prompt: vec![1, 2],
                    sampling: SamplerParams::greedy(),
                    max_new: 1,
                    stops: Vec::new(),
                    reuse: true,
                    split: Split::off(),
                    budget: None,
                    limits: Default::default(),
                    logprobs: None,
                },
                events: events.clone(),
                cancel: Arc::default(),
            };
            server.queue.push(job)
        };
        (0..4).for_each(|_| ask().unwrap());
        let e = work(&server, 3);
        assert_eq!((e.code, e.detail.as_str()), (Code::Backend, "no room"));
        let failures = replies.try_iter().filter(|e| matches!(e, Event::Failed(e) if e.detail == "lost")).count();
        assert_eq!(failures, 3, "each job had a session of its own");
        let now = server.queue.activity();
        assert!(now.reply.is_none());
        assert_eq!(now.error.map(|e| e.detail).as_deref(), Some("lost"));
        // The last one still waits. It and a later one hear why there is no reply.
        server.finish(Err(e)).unwrap_err();
        assert!(matches!(replies.try_recv(), Ok(Event::Failed(e)) if e.detail == "no room"));
        assert_eq!(ask().unwrap_err().detail, "no room");
        // A signal that comes now changes nothing about that.
        server.queue.stop(&worker::stopping());
        assert_eq!(ask().unwrap_err().detail, "no room");
    }

    #[test]
    fn a_client_that_leaves_before_its_request_is_ready_costs_no_reply() {
        let path = std::env::temp_dir().join(format!("draggy-engine-early-{}.gguf", std::process::id()));
        std::fs::write(&path, tiny::model_file()).unwrap();
        let model = Model::load(&path);
        let _ = std::fs::remove_file(&path);
        let served = Loaded {
            model: Arc::new(model.unwrap()),
            n_ctx: 256,
            defaults: SamplerParams::greedy(),
            kwargs: Default::default(),
            renderer: None,
            tool_renderer: None,
            format: None,
        };
        let server = Server::new(([127, 0, 0, 1], 1).into(), Path::new("x"), Vec::new());
        // A request that gets as far as the queue is refused there.
        server.queue.stop(&worker::stopping());
        let door = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let text = r#"{"prompt": "hello", "max_tokens": 1}"#;
        for (version, leaves) in [("1.1", true), ("1.0", true), ("1.1", false), ("1.0", false)] {
            let mut client = TcpStream::connect(door.local_addr().unwrap()).unwrap();
            let head = format!("POST /v1/completions HTTP/{version}\r\nHost: 127.0.0.1:1\r\nContent-Length: {}\r\n\r\n", text.len());
            client.write_all((head + text).as_bytes()).unwrap();
            let client = (!leaves).then_some(client);
            let mut sock = door.accept().unwrap().0;
            let read = http::read_head(&mut sock, server.address, &server.keys, &|| true).unwrap();
            let mut head = read.unwrap_or_else(|refusal| panic!("{}", refusal.body()));
            let body = server.body(&mut sock, &mut head).unwrap().unwrap_or_else(|refusal| panic!("{}", refusal.body()));
            let outcome = server.while_there(&mut sock, head.http11, |sock, client| {
                // This stands for work that takes as long as it takes to notice, on any machine.
                let start = Instant::now();
                while leaves && !client.cancel.load(Ordering::Relaxed) {
                    assert!(start.elapsed() < Duration::from_secs(30), "HTTP/{version}: nobody noticed in 30 s that the client left");
                    std::thread::sleep(Duration::from_millis(5));
                }
                server.write(sock, &served, &head, body, client)
            });
            match outcome {
                Err(e) => assert!(leaves && e.kind() == io::ErrorKind::ConnectionAborted, "HTTP/{version}: {e}"),
                Ok(outcome) => {
                    assert!(!leaves && outcome.is_err_and(|refusal| refusal.status == 503), "HTTP/{version}: it got to the queue")
                }
            }
            drop(client);
        }
    }

    #[test]
    fn a_reply_that_panics_closes_its_connection() {
        let server = Server::new(([127, 0, 0, 1], 1).into(), Path::new("x"), Vec::new());
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        let (mut sock, _) = listener.accept().unwrap();
        let answer = std::thread::spawn(move || {
            let _ = server.while_there(&mut sock, true, |_, _| panic!("made up"));
        });
        assert!(answer.join().is_err());
        let end = client.read(&mut [0]).or_else(|e| if e.kind() == io::ErrorKind::ConnectionReset { Ok(0) } else { Err(e) });
        assert_eq!(end.expect("the server closes the connection"), 0);
    }

    #[test]
    fn ctk_f16_forwards_f16_kv_hint_without_env() {
        #[derive(Clone)]
        struct CaptureKv(Arc<Mutex<Vec<Option<bool>>>>, Arc<Mutex<usize>>);
        struct DummySession;
        impl GraphSession for DummySession {
            fn max_batch(&self, _: bool) -> usize {
                64
            }
            fn input(&mut self, _: usize) -> &mut [f32] {
                &mut []
            }
            fn forward(&mut self, _: usize, _: usize, _: bool, _: &mut Vec<f32>, _: &mut Experts) -> std::result::Result<(), String> {
                Ok(())
            }
            fn stats(&self) -> GraphStats {
                GraphStats::default()
            }
            fn set_timing(&mut self, _: Timing) {}
            fn take_times(&mut self) -> Vec<StepTime> {
                Vec::new()
            }
        }
        impl GraphDevice for CaptureKv {
            fn load(&self, _: &Decoder) -> std::result::Result<Arc<dyn GraphModel>, LoadError> {
                Ok(Arc::new(self.clone()))
            }
        }
        impl GraphModel for CaptureKv {
            fn name(&self) -> String {
                "capture-kv".into()
            }
            fn session(&self, _: usize) -> std::result::Result<Box<dyn GraphSession>, String> {
                self.session_with_f16_kv(0, None)
            }
            fn session_with_f16_kv(&self, _: usize, f16_kv: Option<bool>) -> std::result::Result<Box<dyn GraphSession>, String> {
                self.0.lock().unwrap().push(f16_kv);
                Ok(Box::new(DummySession))
            }
            fn session_with_q8_kv(&self, _: usize) -> std::result::Result<Box<dyn GraphSession>, String> {
                *self.1.lock().unwrap() += 1;
                Ok(Box::new(DummySession))
            }
            fn measure_kernels(&self) -> std::result::Result<Vec<StepTime>, String> {
                Ok(Vec::new())
            }
        }

        let name = format!("draggy-engine-ctk-{}.gguf", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, tiny::model_file()).unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_q8 = Arc::new(Mutex::new(0usize));
        let mut model = Model::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        model.use_graph(&CaptureKv(seen.clone(), seen_q8.clone())).unwrap();
        let model = Arc::new(model);
        let _ = worker::session(&model, 16, KvType::F16).unwrap();
        let _ = worker::session(&model, 16, KvType::Q8_0).unwrap();
        assert_eq!(*seen.lock().unwrap(), vec![Some(true)]);
        assert_eq!(*seen_q8.lock().unwrap(), 1);

        // Heads of 48 cannot have q8_0. The card then keeps f16 too, and not its larger default.
        let sizes = made_up::Sizes { head_dim: 48, ..made_up::split() };
        std::fs::write(&path, made_up::model(&sizes).bytes()).unwrap();
        let mut model = Model::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        model.use_graph(&CaptureKv(seen.clone(), seen_q8.clone())).unwrap();
        let _ = worker::session(&Arc::new(model), 16, KvType::Q8_0).unwrap();
        assert_eq!(*seen.lock().unwrap(), vec![Some(true), Some(true)]);
        assert_eq!(*seen_q8.lock().unwrap(), 1);
    }
}
