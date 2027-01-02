//! draggy-engine command line.

mod bench;
mod chat;
mod models;
mod offload;
mod parity;
mod plain;
mod progress;
mod renderer;
mod serve;
mod store;
mod tui;

use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand};
use infer_core::config;
use infer_core::embed::Embedder;
use infer_core::generate::generate;
use infer_core::graph::{part, GraphDevice, LoadError, StepTime, Timing};
use infer_core::hardware;
use infer_core::model::{Model, Session};
use infer_core::sampler::{Sampler, SamplerParams};
use infer_core::threads::both;
use infer_core::tokenizer::Detok;
use infer_core::{Code, Error, Result};
use progress::STDERR;
use std::ffi::OsString;
use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "draggy-engine", about = "Local LLM inference engine")]
struct Cli {
    /// Compute backend: cpu, cuda, vulkan (metal on macOS), cuda:N or vulkan:N (device index), or auto.
    /// vulkan-graph runs whole tokens on the GPU for the models it supports, and vulkan for the rest. It takes a number
    /// too, or a part of the GPU's name: vulkan-graph:4070
    /// The default is cpu, or auto for serve with -ngl above 0, and for chat `default_backend` of config.json
    #[arg(long, global = true, env = "DRAGGY_BACKEND")]
    backend: Option<String>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Clone)]
struct Common {
    /// Path to a .gguf model
    model: PathBuf,
    /// Worker threads (default, and with 0: physical cores)
    #[arg(long)]
    threads: Option<usize>,
}

/// For a count where 0 would leave nothing to measure or compare.
fn at_least_one() -> clap::builder::RangedU64ValueParser<usize> {
    clap::builder::RangedU64ValueParser::new().range(1..)
}

#[derive(Subcommand)]
enum Cmd {
    /// Show CPU, memory and OS details
    Probe {
        #[arg(long)]
        json: bool,
    },
    /// Show model metadata
    Info { model: PathBuf },
    /// Print token ids for a text
    Tokenize {
        model: PathBuf,
        text: String,
        /// Parse special token text such as <|im_end|>
        #[arg(long)]
        special: bool,
        /// Do not add BOS/EOS
        #[arg(long)]
        no_add: bool,
    },
    /// Generate text from a prompt
    Run {
        #[command(flatten)]
        c: Common,
        #[arg(short, long)]
        prompt: String,
        /// Wrap the prompt with the model's chat template
        #[arg(long)]
        chat: bool,
        #[arg(short = 'n', long, default_value_t = 128)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
    },
    /// Print the top next-token logits for a prompt
    Logits {
        #[command(flatten)]
        c: Common,
        #[arg(short, long)]
        prompt: String,
        #[arg(long, default_value_t = 10)]
        top: usize,
    },
    /// Print a vector for each text, as JSON with one vector per line
    Embed {
        #[command(flatten)]
        c: Common,
        /// The texts. Without any, a JSON array of strings is read from stdin
        texts: Vec<String>,
    },
    /// Measure prompt processing and generation speed
    Bench {
        #[command(flatten)]
        c: Common,
        #[arg(long, default_value_t = 128, value_parser = at_least_one())]
        prompt_len: usize,
        #[arg(short = 'n', long, default_value_t = 64)]
        gen: usize,
        /// Times to run the prompt and the generation. A GPU that sat idle is slower on the first.
        #[arg(long, default_value_t = 1)]
        repeat: usize,
        /// Compare against a baseline JSON file or shell command using alternating paired runs
        #[arg(long)]
        compare: Option<String>,
        /// Then measure how long the GPU works, as a whole and per kernel (whole-token graph only)
        #[arg(long)]
        times: bool,
        /// Then measure every matrix kernel the card could use for 512 tokens, and copies to the card (whole-token graph
        /// only)
        #[arg(long)]
        kernels: bool,
    },
    /// Compare logits and tokens against a llama.cpp build
    Parity {
        #[command(flatten)]
        c: Common,
        /// Folder containing llama-server
        #[arg(long)]
        llama_dir: PathBuf,
        #[arg(short, long, default_value = "The capital of France is", conflicts_with = "text")]
        prompt: String,
        #[arg(long, default_value_t = 16, value_parser = at_least_one(), conflicts_with = "text")]
        steps: usize,
        /// Compare over this text file instead of continuing the prompt
        #[arg(long)]
        text: Option<PathBuf>,
        /// Pieces of 512 tokens to take from the text; 255 tokens of each are compared
        #[arg(long, default_value_t = 9, value_parser = at_least_one(), requires = "text")]
        pieces: usize,
        /// Fail when mean KL exceeds this
        #[arg(long, default_value_t = 0.02)]
        max_kl: f64,
    },
    /// Chat with a model in a full-screen UI, or line by line
    Chat {
        /// Model file (default: the first one in the library)
        model: Option<PathBuf>,
        /// Read lines from stdin and print the answer, no full-screen UI
        #[arg(long)]
        plain: bool,
        /// Worker threads (default, and with 0: physical cores)
        #[arg(long)]
        threads: Option<usize>,
        /// Continue the most recent chat
        #[arg(long)]
        resume: bool,
    },
    /// Answer requests over HTTP on this computer, the way llama-server does for Draggy
    Serve(Box<serve::ServeArgs>),
    /// Manage stored data
    Data {
        #[command(subcommand)]
        action: DataCmd,
    },
    /// Local model library and downloads
    Models {
        #[command(subcommand)]
        action: ModelsCmd,
    },
}

#[derive(Subcommand)]
enum ModelsCmd {
    /// List models in the library
    List,
    /// Search Hugging Face for GGUF models
    Search { query: String },
    /// List the files of a Hugging Face repository
    Files { repo: String },
    /// Download one file of a repository (resumes, verifies SHA-256)
    Pull { repo: String, file: String },
    /// Delete a model file from the library
    Rm { file: PathBuf },
}

#[derive(Subcommand)]
enum DataCmd {
    /// Print the data directory
    Path,
    /// Copy settings and chats (not models) to a folder
    Export { dest: PathBuf },
    /// Delete everything stored, including downloaded models
    Wipe {
        #[arg(long)]
        yes: bool,
    },
}

/// The command line. Draggy reads `--help` and `--version` as llama-server's.
fn command() -> clap::Command {
    // It only passes the options that it finds in the help.
    let serve = clap::Command::new("serve").disable_help_flag(true).help_template("{options}");
    let options = serve::ServeArgs::augment_args(serve).render_help();
    let build = option_env!("DRAGGY_BUILD").unwrap_or("0");
    let version = format!("version: {} (build {build})", env!("CARGO_PKG_VERSION"));
    Cli::command().version(&*version.leak()).after_help(format!("Options of serve, which also work without naming it:\n{options}"))
}

/// llama-server has no subcommands, so a command line that begins with an option means `serve`.
fn with_serve(args: impl Iterator<Item = OsString>) -> Vec<OsString> {
    let mut args: Vec<_> = args.collect();
    let mut at = 1;
    // Only `--backend` may come before a subcommand.
    while let Some(word) = args.get(at).map(|word| word.as_encoded_bytes()) {
        match word {
            b"--backend" => at += 2,
            _ if word.starts_with(b"--backend=") => at += 1,
            b"-h" | b"--help" | b"-V" | b"--version" => break,
            _ => {
                if word.starts_with(b"-") {
                    args.insert(at, "serve".into());
                }
                break;
            }
        }
    }
    args
}

fn setup_threads(n: Option<usize>) {
    infer_core::cpu::set_threads(thread_count(n, hardware::default_threads));
    mark("the threads run");
}

/// The threads asked for, or `default` without a wish or with 0.
fn thread_count(asked: Option<usize>, default: impl FnOnce() -> usize) -> usize {
    asked.filter(|n| *n > 0).unwrap_or_else(default)
}

static STARTED: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

/// Milliseconds since the program started.
fn since_start() -> u128 {
    STARTED.get_or_init(Instant::now).elapsed().as_millis()
}

/// Logs how long after its start the program got to a point on the way to the first token.
fn mark(what: &str) {
    log::debug!("start: {} ms until {what}", since_start());
}

static BACKEND: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Resolves the `--backend` choice to an accelerator. `auto` falls back to the CPU quietly;
/// an explicit `vulkan` that cannot start is an error.
pub fn open_accel(spec: &str) -> Result<Option<Arc<dyn infer_core::accel::Accel>>> {
    let (kind, arg) = spec.split_once(':').unwrap_or((spec, ""));
    match kind {
        "" | "cpu" => Ok(None),
        "vulkan" | "metal" | "gpu" => infer_vulkan::open(arg).map(Some).map_err(|e| Error::new(Code::Io, e)),
        "cuda" => infer_cuda::open(arg).map(Some).map_err(|e| Error::new(Code::Io, e)),
        "auto" => Ok(infer_cuda::open("auto").or_else(|_| infer_vulkan::open("auto")).ok()),
        o => Err(Error::new(Code::Io, format!("unknown backend '{o}' (cpu, cuda, cuda:N, vulkan, vulkan:N, vulkan-graph, metal, auto)"))),
    }
}

static RUNS_ON: std::sync::Mutex<Option<(String, Option<String>)>> = std::sync::Mutex::new(None);

/// The backend that runs the loaded model, and for one that only takes over work, how much of the model it has.
pub fn runs_on() -> Option<(String, Option<String>)> {
    RUNS_ON.lock().unwrap().clone()
}

fn now_runs_on(name: String, offload: Option<String>) {
    *RUNS_ON.lock().unwrap() = Some((name, offload));
}

/// Set when `--backend auto` found no GPU or gave it up, so that the model and its cache are in this computer's memory.
static NO_GPU: AtomicBool = AtomicBool::new(false);

pub fn no_gpu() -> bool {
    NO_GPU.load(Ordering::Relaxed)
}

/// Set for a `serve` that got neither -ngl nor a backend, which means `auto` to llama-server. The GPU is then only
/// used for a whole model, as taking over part of the work can be slower than the CPU.
static GPU_BY_DEFAULT: AtomicBool = AtomicBool::new(false);

pub fn gpu_by_default() -> bool {
    GPU_BY_DEFAULT.load(Ordering::Relaxed)
}

/// Moves a `serve` that chose the GPU by itself to the CPU for the next load. False when the caller chose the backend,
/// or the model is on the CPU already.
pub fn leave_gpu() -> bool {
    gpu_by_default() && !NO_GPU.swap(true, Ordering::Relaxed)
}

pub fn load_model(p: &std::path::Path) -> Result<Arc<Model>> {
    let start = Instant::now();
    infer_core::loading::reset();
    let logs_experts = infer_core::model::expert_log()?.is_some();
    let m = load_on_backend(p)?;
    // Not every backend counts every byte, and a server still has a context to set up after this.
    infer_core::loading::done();
    if logs_experts && m.hp.n_expert == 0 {
        eprintln!("DRAGGY_EXPERT_LOG gets no lines from {}, which has no experts", m.name);
    }
    log::debug!("load: {} ms for the whole model", start.elapsed().as_millis());
    mark("the model is loaded");
    Ok(m)
}

fn try_graph_backend(kind: &str, no_cuda_graph: bool) -> bool {
    kind == "vulkan-graph" || ((kind == "cuda" || kind == "auto") && !no_cuda_graph)
}

fn load_on_backend(p: &std::path::Path) -> Result<Arc<Model>> {
    let spec = if no_gpu() { "cpu" } else { BACKEND.get().map(|s| s.as_str()).unwrap_or("cpu") };
    let (kind, arg) = spec.split_once(':').unwrap_or((spec, ""));
    let try_graph = try_graph_backend(kind, std::env::var_os("DRAGGY_NO_CUDA_GRAPH").is_some());
    if try_graph {
        let graph_arg = if kind == "vulkan-graph" { arg } else { spec };
        // Opening the card and reading the file's header and vocabulary don't need each other.
        let (dev, m) = both("open the card", || open_graph(graph_arg), || Model::load(p));
        let mut m = m?;
        match dev.map_err(LoadError::from).and_then(|d| m.use_graph(d.as_ref())) {
            Ok(name) => {
                let tag = if kind == "vulkan-graph" { " (vulkan-graph)" } else { "" };
                STDERR.say(format_args!("backend: {name}{tag}"));
                now_runs_on(format!("{name}{tag}"), None);
                return Ok(Arc::new(m));
            }
            Err(LoadError::Unsupported(e)) if kind == "vulkan-graph" => {
                STDERR.say(format_args!("vulkan-graph cannot run this model: {e}. Using vulkan."))
            }
            Err(LoadError::Unsupported(e)) => {
                STDERR.say(format_args!("cuda-graph cannot run this model: {e}. Falling back."));
                log::debug!("graph backend declined ({spec}): {e}");
            }
            // The GPU backend would start more work on the same card.
            Err(LoadError::Lost(e)) => {
                return Err(Error::new(Code::Backend, "the GPU stopped working while the model loaded").with_detail(e))
            }
        }
    }
    let acc = if gpu_by_default() { None } else { open_accel(if kind == "vulkan-graph" { "vulkan" } else { spec })? };
    if acc.is_none() && kind == "auto" {
        NO_GPU.store(true, Ordering::Relaxed);
        let why = if gpu_by_default() { "no GPU runs this whole model" } else { "no GPU could be opened" };
        STDERR.say(format_args!("backend: cpu, as {why}"));
    }
    let model = match acc {
        Some(a) => {
            let name = a.name();
            STDERR.say(format_args!("backend: {name}"));
            let counted = offload::Counted::new(a);
            let model = Model::load_with(p, Some(counted.clone()));
            if model.is_ok() {
                let summary = counted.summary();
                STDERR.say(format_args!("backend: {summary}"));
                now_runs_on(name, Some(summary));
            }
            model
        }
        None => {
            now_runs_on("cpu".into(), None);
            Model::load_for_cpu(p)
        }
    };
    Ok(Arc::new(model?))
}

/// Opens a GPU that runs whole tokens.
#[cfg(not(target_os = "macos"))]
fn open_graph(arg: &str) -> std::result::Result<Arc<dyn GraphDevice>, String> {
    if let Some(rest) = arg.strip_prefix("cuda") {
        if std::env::var_os("DRAGGY_NO_CUDA_GRAPH").is_some() {
            return Err("CUDA graph backend disabled by DRAGGY_NO_CUDA_GRAPH".into());
        }
        let sel = rest.strip_prefix(':').unwrap_or(rest);
        return infer_cuda::graph::open(sel);
    }
    if arg == "auto" && std::env::var_os("DRAGGY_NO_CUDA_GRAPH").is_none() {
        if let Ok(dev) = infer_cuda::graph::open("auto") {
            return Ok(dev);
        }
    }
    infer_vulkan::graph::open(arg)
}

#[cfg(target_os = "macos")]
fn open_graph(_: &str) -> std::result::Result<Arc<dyn GraphDevice>, String> {
    Err("macOS has no Vulkan driver".into())
}

/// Made-up token ids for `bench`, from id 1000 on where the vocabulary reaches that far.
fn bench_ids(len: usize, n_vocab: u32) -> Vec<u32> {
    let span = n_vocab.saturating_sub(1000).max(1);
    (0..len as u32).map(|i| (1000 + (i.wrapping_mul(7919)) % span) % n_vocab.max(1)).collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn no_graph() -> Error {
    Error::new(Code::Invalid, "only the vulkan-graph backend measures its kernels")
}

/// Runs the prompt and the generation again with the GPU's clock on: once to compare the whole with the time that
/// passes outside, and once to list the kernels, which then run one after the other. Times are
/// medians, as whatever else uses the card can disturb a run.
fn gpu_times(s: &mut Session, ids: &[u32], gen: usize) -> Result<()> {
    let mut logits = Vec::new();
    for timing in [Timing::Whole, Timing::Each] {
        s.set_graph_timing(timing);
        for (what, part, before, n) in
            [("new prompt length", ids, 0, 1), ("prompt", ids, 0, 12), ("generated token", &ids[..1], ids.len(), gen)]
        {
            let mut wall = Vec::new();
            let mut times: Vec<(StepTime, Vec<f64>)> = Vec::new();
            for i in 0..n {
                let _ = s.truncate(before + i * (ids.len() - part.len()).min(1));
                let t = Instant::now();
                s.forward_into(part, false, &mut logits)?;
                wall.push(t.elapsed().as_secs_f64() * 1e3);
                let run = s.take_graph_times();
                if run.is_empty() {
                    return Err(no_graph());
                }
                for t in run {
                    match times.iter_mut().find(|(o, _)| o.name == t.name) {
                        Some((_, ms)) => ms.push(t.ms),
                        None => times.push((t.clone(), vec![t.ms])),
                    }
                }
            }
            // A part that some runs lack took no time in them.
            let mut times: Vec<_> = times
                .into_iter()
                .map(|(t, mut ms)| {
                    ms.resize(n, 0.0);
                    (t, median(ms))
                })
                .collect();
            times.sort_by(|a, b| b.1.total_cmp(&a.1));
            if timing == Timing::Whole {
                let busy = times.iter().find(|(t, _)| t.name == part::GPU).map_or(0.0, |t| t.1);
                println!("{what}: {:.3} ms, of which the GPU works {busy:.3}", median(wall));
                for (t, ms) in times.iter().filter(|(t, _)| t.name != part::GPU) {
                    println!("  {ms:>9.3} ms {}", t.name);
                }
                continue;
            }
            let busy: f64 = times.iter().map(|t| t.1).sum();
            println!("{what} by kernel, {busy:.3} ms in all:");
            for (t, ms) in times {
                println!("  {ms:>9.3} ms {:>5.1}%  {:>4} x {}", ms / busy * 100.0, t.count, t.name);
            }
        }
    }
    s.set_graph_timing(Timing::Off);
    Ok(())
}

/// Whether llama-server's -ngl asks for the GPU: a count other than 0, where negative ones and the words mean all that fit.
pub fn wants_gpu(ngl: Option<&str>) -> bool {
    ngl.is_some_and(|n| matches!(n, "auto" | "all") || n.parse::<i64>().is_ok_and(|n| n != 0))
}

/// The backend to load on. `-ngl 0` keeps the model on the CPU even when a backend is named.
fn chosen_backend(given: Option<String>, ngl: Option<&str>) -> String {
    if ngl.is_some_and(|n| n.parse() == Ok(0)) {
        return "cpu".into();
    }
    given.unwrap_or_else(|| if wants_gpu(ngl) { "auto" } else { "cpu" }.into())
}

fn run() -> Result<()> {
    // Neither the arguments nor the path of the program need to be Unicode.
    let mut words = std::env::args_os().skip(1);
    if words.next().is_some_and(|w| w == renderer::COMMAND) {
        return Ok(renderer::serve(words.next().and_then(|w| w.to_str()?.parse().ok()))?);
    }
    since_start();
    config::init_logging();
    mark("the log is open");
    let matches = command().get_matches_from(serve::long_names(with_serve(std::env::args_os()).into_iter()));
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|error| error.exit());
    let ngl = match &cli.cmd {
        Cmd::Serve(a) => a.n_gpu_layers.as_deref(),
        _ => None,
    };
    // Only chat reads the settings, so that a broken config.json stops no other command.
    let given = match (cli.backend, &cli.cmd) {
        (None, Cmd::Chat { .. }) => Some(config::Config::load()?.default_backend),
        (given, _) => given,
    };
    let by_default = given.is_none() && matches!(&cli.cmd, Cmd::Serve(a) if a.n_gpu_layers.is_none() && !a.embedding);
    GPU_BY_DEFAULT.store(by_default, Ordering::Relaxed);
    let backend = chosen_backend(given, if by_default { Some("auto") } else { ngl });
    let on_cpu = matches!(backend.as_str(), "" | "cpu");
    let _ = BACKEND.set(if on_cpu { "cpu".into() } else { backend });
    match cli.cmd {
        Cmd::Serve(args) => {
            setup_threads(args.threads);
            if let Err(e) = serve::run(*args, on_cpu, load_model) {
                // Draggy shows the lines with this word when the server does not start.
                eprintln!("error: {}", e.logged());
                std::process::exit(1);
            }
        }
        Cmd::Probe { json } => {
            let hw = hardware::probe();
            if json {
                println!("{}", serde_json::to_string_pretty(&hw)?);
            } else {
                println!("os        {}", hw.os);
                println!("cpu       {} ({} cores, {} threads)", hw.cpu_name, hw.physical_cores, hw.logical_cores);
                println!("features  {}", hw.cpu_features.join(" "));
                println!("kernels   {}", hw.cpu_kernels);
                println!(
                    "memory    {:.1} GiB total, {:.1} GiB available",
                    hw.ram_total as f64 / 1073741824.0,
                    hw.ram_available as f64 / 1073741824.0
                );
            }
        }
        Cmd::Info { model } => {
            if model.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
                let g = infer_core::gguf::Gguf::open(&model)?;
                let mut keys: Vec<_> = g.meta.iter().filter(|(k, _)| !k.starts_with("tokenizer.ggml.") || k.ends_with("_id")).collect();
                keys.sort_by(|a, b| a.0.cmp(b.0));
                for (k, v) in keys {
                    println!("{k} = {}", shortened(&format!("{v:?}")));
                }
                let mut counts = std::collections::BTreeMap::new();
                for t in &g.tensors {
                    *counts.entry(t.ty.name()).or_insert(0usize) += 1;
                }
                println!("tensors: {} {:?}", g.tensors.len(), counts);
            }
            let m = load_model(&model)?;
            let p = infer_core::plan::plan(
                m.bytes_to_load(),
                m.kv_bytes_per_token(),
                m.hp.n_ctx_train,
                0,
                hardware::ram_available().saturating_sub(m.memory_bytes()),
            );
            println!(
                "memory plan: weights {} MiB, kv {} KiB/token, max context {} tokens, fits: {}",
                p.weights >> 20,
                p.kv_per_token >> 10,
                p.max_ctx,
                p.fits
            );
            if m.bytes_read_as_needed() > 0 {
                println!("read from the file as needed: {} MiB", m.bytes_read_as_needed() >> 20);
            }
        }
        Cmd::Tokenize { model, text, special, no_add } => {
            let tk = infer_core::tokenizer::Tokenizer::open(&model)?;
            let ids = tk.encode(&text, !no_add, special);
            println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
        }
        Cmd::Run { c, prompt, chat, max_tokens, temp, seed, ctx } => {
            setup_threads(c.threads);
            let m = load_model(&c.model)?;
            let text = if chat {
                let renderer = m.template.clone().map(renderer::Renderer::new);
                let messages = serde_json::json!([{ "role": "user", "content": prompt }]);
                let vars = serde_json::json!({ "messages": messages, "add_generation_prompt": true, "enable_thinking": true });
                renderer.ok_or_else(|| Error::new(Code::Template, "this model has no chat template"))?.render(vars)?
            } else {
                prompt
            };
            let ids = m.tok.encode(&text, true, chat);
            let mut s = Session::new(m.clone(), ctx.max(ids.len() + max_tokens).min(m.hp.n_ctx_train.max(ids.len() + max_tokens)));
            let mut sampler = Sampler::new(SamplerParams { temperature: temp, seed, ..Default::default() });
            mark("the session has its memory");
            let mut det = Detok::new();
            let mut out = std::io::stdout();
            let terminal = out.is_terminal();
            let mut first = true;
            let st = generate(&mut s, &ids, &mut sampler, max_tokens, |id| {
                if std::mem::take(&mut first) {
                    mark("the first token");
                }
                let _ = write!(out, "{}", plain::shown(&det.push(&m.tok, id, false), terminal));
                let _ = out.flush();
                true
            })?;
            println!("{}", plain::shown(&det.flush(), terminal));
            eprintln!(
                "prompt {} tok ({:.1} t/s)  generated {} tok ({:.1} t/s)  stop {:?}",
                st.prompt_tokens,
                st.prefill_tps(),
                st.new_tokens,
                st.decode_tps(),
                st.stop
            );
        }
        Cmd::Logits { c, prompt, top } => {
            setup_threads(c.threads);
            let m = load_model(&c.model)?;
            let ids = m.tok.encode(&prompt, true, true);
            let mut s = Session::whole(m.clone(), ids.len() + 1);
            let l = s.forward(&ids, false)?;
            let mut idx: Vec<usize> = (0..l.len()).collect();
            idx.sort_by(|a, b| l[*b].partial_cmp(&l[*a]).unwrap());
            println!("tokens: {ids:?}");
            for i in idx.into_iter().take(top) {
                println!("{:>8} {:>10.4} {:?}", i, l[i], m.tok.decode(&[i as u32], true));
            }
        }
        Cmd::Embed { c, mut texts } => {
            setup_threads(c.threads);
            if !on_cpu {
                eprintln!("embeddings run on the CPU only");
            }
            if texts.is_empty() {
                texts = serde_json::from_reader(std::io::stdin().lock())
                    .map_err(|e| Error::new(Code::Invalid, format!("stdin holds no JSON array of strings: {e}")))?;
            }
            let m = Embedder::load(&c.model)?;
            let t = Instant::now();
            let tokens: Vec<Vec<u32>> = texts.iter().map(|text| m.encode(text)).collect();
            let vectors = m.embed(&tokens)?;
            let (seconds, count) = (t.elapsed().as_secs_f64(), tokens.iter().map(Vec::len).sum::<usize>());
            let mut out = std::io::stdout().lock();
            for v in &vectors {
                writeln!(out, "{}", serde_json::to_string(v)?)?;
            }
            let n = texts.len();
            eprintln!("{n} texts, {count} tokens in {seconds:.3} s ({:.1} texts/s, {:.0} t/s)", n as f64 / seconds, count as f64 / seconds);
        }
        Cmd::Bench { c, prompt_len, gen, repeat, compare, times, kernels } => {
            setup_threads(c.threads);
            let m = load_model(&c.model)?;
            let n_vocab = m.hp.n_vocab as u32;
            let ids: Vec<u32> = bench_ids(prompt_len, n_vocab);
            let mut s = Session::whole(m.clone(), prompt_len + gen + 1);
            mark("the session has its memory");
            let mut sampler = Sampler::new(SamplerParams::greedy());
            println!("model {} ({:.2} GiB)", m.name, m.file_bytes as f64 / 1073741824.0);
            let mut once = |first: bool| -> Result<bench::Sample> {
                let _ = s.truncate(0);
                // ignore end tokens so the run always produces `gen` tokens
                let t = Instant::now();
                let mut logits = s.forward(&ids, false)?;
                let pre = t.elapsed();
                if first {
                    println!("first token {} ms after the program started", since_start());
                    mark("the first token");
                }
                let before = s.graph_stats();
                let t = Instant::now();
                for _ in 0..gen {
                    let id = sampler.sample(&mut logits);
                    s.forward_into(&[id], false, &mut logits)?;
                }
                let dec = t.elapsed();
                let prompt_tok_s = prompt_len as f64 / pre.as_secs_f64();
                let gen_tok_s = gen as f64 / dec.as_secs_f64();
                println!("prompt   {:>4} tok  {:>8.1} t/s", prompt_len, prompt_tok_s);
                println!("generate {:>4} tok  {:>8.1} t/s", gen, gen_tok_s);
                if let (Some(a), Some(b)) = (before, s.graph_stats()) {
                    let per = |n: u64| n as f64 / gen.max(1) as f64;
                    println!(
                        "submits {:.1}  dispatches {:.0} per generated token",
                        per(b.submits - a.submits),
                        per(b.dispatches - a.dispatches)
                    );
                }
                Ok(bench::Sample { prompt_tok_s, gen_tok_s })
            };
            if let Some(target) = compare {
                let mut first = true;
                bench::compare(&target, repeat.max(1), || {
                    let res = once(first);
                    first = false;
                    res
                })?;
            } else {
                for i in 0..repeat.max(1) {
                    once(i == 0)?;
                }
            }
            if times {
                gpu_times(&mut s, &ids, gen.max(1))?;
            }
            if kernels {
                println!("each matrix kernel and copy to the card, median:");
                for t in m.measure_kernels()?.ok_or_else(no_graph)? {
                    println!("  {:>9.3} ms {}", t.ms, t.name);
                }
            }
        }
        Cmd::Parity { c, llama_dir, prompt, steps, text, pieces, max_kl } => {
            setup_threads(c.threads);
            match text {
                Some(t) => parity::run_text(&c.model, &llama_dir, &t, pieces, max_kl)?,
                None => parity::run(&c.model, &llama_dir, &prompt, steps, max_kl)?,
            }
        }
        Cmd::Chat { model, plain, threads, resume } => {
            setup_threads(threads);
            let cfg = config::Config::load()?;
            let path = match model {
                Some(p) => p,
                None => {
                    let lib = models::library(&cfg.models_dir());
                    lib.iter()
                        .find(|m| m.chat)
                        .or_else(|| lib.first())
                        .map(|m| m.path.clone())
                        .ok_or_else(|| Error::new(Code::NotFound, "no models found; pass a model file or run `models pull`"))?
                }
            };
            // Before the model, which can take minutes.
            let dir = config::data_dir();
            config::ensure_dir(&dir)?;
            let store = store::Store::open(&dir.join("chats.db"))?;
            let last = if resume { store.conversations()?.into_iter().next().map(|c| c.id) } else { None };
            let m = match std::io::stderr().is_terminal() {
                true => STDERR.while_loading(infer_core::loading::share, || load_model(&path)),
                false => load_model(&path),
            }?;
            let mut chat = chat::Chat::new(m, store, cfg);
            if let Some(id) = last {
                chat.open(id)?;
            }
            if plain {
                let terminals = [std::io::stdout().is_terminal(), std::io::stderr().is_terminal()];
                plain::run(&mut chat, std::io::stdin().lock(), std::io::stdout(), std::io::stderr(), terminals)?;
            } else {
                tui::run(chat, path)?;
            }
        }
        Cmd::Models { action } => {
            let dir = config::Config::load()?.models_dir();
            match action {
                ModelsCmd::List => {
                    for m in models::library(&dir) {
                        println!("{:>8.2} GiB  {:<10} {:<10} {}", m.size as f64 / 1073741824.0, m.quant, m.arch, m.path.display());
                    }
                }
                ModelsCmd::Search { query } => {
                    for m in models::search(models::HF_BASE, &query, 20)? {
                        println!("{:<60} {:>10} downloads {:>6} likes", m.id, m.downloads, m.likes);
                    }
                }
                ModelsCmd::Files { repo } => {
                    for f in models::repo_files(models::HF_BASE, &repo)? {
                        println!("{:>8.2} GiB  {}", f.size as f64 / 1073741824.0, f.path);
                    }
                }
                ModelsCmd::Pull { repo, file } => {
                    let files = models::repo_files(models::HF_BASE, &repo)?;
                    let mut shown = 0;
                    let dest = models::pull(models::HF_BASE, &repo, &files, &file, &dir, |done, total| {
                        let pct = (done * 100).checked_div(total).unwrap_or(0);
                        if pct != shown {
                            shown = pct;
                            eprint!("\r{pct:>3}%  {} MiB", done >> 20);
                        }
                    })?;
                    eprintln!();
                    println!("saved {}", dest.display());
                }
                ModelsCmd::Rm { file } => {
                    for f in models::remove(&dir, &file)? {
                        println!("deleted {}", f.display());
                    }
                }
            }
        }
        Cmd::Data { action } => match action {
            DataCmd::Path => println!("{}", config::data_dir().display()),
            DataCmd::Export { dest } => {
                let n = config::export_data(&dest)?;
                println!("copied {n} files to {}", dest.display());
            }
            DataCmd::Wipe { yes } => {
                if !yes {
                    return Err(Error::new(
                        Code::Invalid,
                        format!("this deletes everything in {}; run again with --yes", config::data_dir().display()),
                    ));
                }
                config::wipe_data()?;
                println!("deleted {}", config::data_dir().display());
            }
        },
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        if !e.detail.is_empty() {
            log::error!("{e}: {}", e.detail);
        }
        std::process::exit(1);
    }
}

/// The start of `s`, for a list with one value on each line.
fn shortened(s: &str) -> String {
    match s.char_indices().nth(120) {
        Some((end, _)) => format!("{}…", &s[..end]),
        None => s.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_values_are_cut_between_two_characters() {
        assert_eq!(shortened(&"é".repeat(120)), "é".repeat(120));
        assert_eq!(shortened(&format!("a{}", "é".repeat(120))), format!("a{}…", "é".repeat(119)));
    }

    #[test]
    fn flags_that_would_check_nothing_are_refused() {
        let parse = |args: &str| Cli::try_parse_from(args.split(' ')).map(|_| ()).map_err(|e| e.kind());
        let parity = "draggy-engine parity m.gguf --llama-dir bin";
        for wrong in ["--steps 0", "--text t.txt --pieces 0"] {
            assert_eq!(parse(&format!("{parity} {wrong}")), Err(clap::error::ErrorKind::ValueValidation), "{wrong}");
        }
        for wrong in ["--text t.txt --steps 4", "--text t.txt --prompt hi"] {
            assert_eq!(parse(&format!("{parity} {wrong}")), Err(clap::error::ErrorKind::ArgumentConflict), "{wrong}");
        }
        assert_eq!(parse(&format!("{parity} --pieces 3")), Err(clap::error::ErrorKind::MissingRequiredArgument));
        for right in ["", " --steps 4 --prompt hi", " --text t.txt --pieces 3", " --text t.txt"] {
            assert_eq!(parse(&format!("{parity}{right}")), Ok(()), "{right}");
        }
        assert_eq!(parse("draggy-engine bench m.gguf --prompt-len 0"), Err(clap::error::ErrorKind::ValueValidation));
    }

    #[test]
    fn layers_for_the_gpu_pick_one_unless_a_backend_is_named() {
        for ngl in ["1", "99", "-1", "-2", "auto", "all"] {
            assert_eq!(chosen_backend(None, Some(ngl)), "auto", "{ngl}");
            assert_eq!(chosen_backend(Some("cpu".into()), Some(ngl)), "cpu", "{ngl}");
            assert_eq!(chosen_backend(Some("cuda:1".into()), Some(ngl)), "cuda:1", "{ngl}");
        }
        for ngl in [None, Some("0"), Some(""), Some("many")] {
            assert_eq!(chosen_backend(None, ngl), "cpu", "{ngl:?}");
        }
        assert_eq!(chosen_backend(Some("cuda".into()), Some("0")), "cpu");
        assert_eq!(chosen_backend(Some("vulkan".into()), None), "vulkan");
    }

    #[test]
    fn a_command_line_of_options_alone_means_serve() {
        let spelled = |line: &str| with_serve(line.split(' ').map(OsString::from)).join(" ".as_ref()).into_string().unwrap();
        for (line, meant) in [
            ("x -m a.gguf --port 1", "x serve -m a.gguf --port 1"),
            ("x --backend cuda -ngl 9 -m a.gguf", "x --backend cuda serve -ngl 9 -m a.gguf"),
            ("x --backend=cuda --model=a.gguf", "x --backend=cuda serve --model=a.gguf"),
        ] {
            assert_eq!(spelled(line), meant);
        }
        for line in ["x", "x --help", "x -V", "x --version", "x chat --plain", "x --backend cuda chat", "x --backend=cpu serve -m a"] {
            assert_eq!(spelled(line), line);
        }
    }

    #[test]
    fn draggy_reads_the_help_and_the_version_as_llama_servers() {
        let help = command().render_help().to_string();
        // Draggy takes every word like this for an option, and ignores a help with fewer than 21 of them.
        let named: std::collections::BTreeSet<&str> = help
            .split(|character: char| !(character.is_ascii_alphanumeric() || character == '-'))
            .filter_map(|word| word.strip_prefix("--"))
            .filter(|name| !name.is_empty())
            .collect();
        assert!(named.len() >= 21, "{named:?}");
        let served = command();
        let known: Vec<&str> = served
            .find_subcommand("serve")
            .unwrap()
            .get_arguments()
            .chain(served.get_arguments())
            .flat_map(|arg| arg.get_long().into_iter().chain(arg.get_all_aliases().into_iter().flatten()))
            .chain(["help", "version"])
            .collect();
        let unknown: Vec<_> = named.iter().filter(|name| !known.contains(name)).collect();
        assert!(unknown.is_empty(), "{unknown:?}");
        for asked in ["model", "cache-reuse", "jinja", "min-p", "threads-batch", "ubatch-size", "embedding"] {
            assert!(named.contains(asked), "{asked}");
        }
        let version = command().render_version();
        assert!(version.contains("version: ") && version.contains("(build "), "{version}");
    }

    #[test]
    fn bench_ids_stay_inside_the_vocabulary() {
        assert_eq!(bench_ids(3, 32000), [1000, 8919, 16838]);
        for n_vocab in [1, 300, 1000, 1001] {
            assert!(bench_ids(64, n_vocab).iter().all(|id| *id < n_vocab), "{n_vocab}");
        }
    }

    #[test]
    fn no_thread_count_and_zero_mean_the_default() {
        assert_eq!([None, Some(0), Some(1), Some(12)].map(|n| thread_count(n, || 6)), [6, 6, 1, 12]);
    }

    #[test]
    fn no_cuda_graph_disables_auto_and_cuda_only() {
        assert!(try_graph_backend("auto", false));
        assert!(!try_graph_backend("auto", true));
        assert!(try_graph_backend("cuda", false));
        assert!(!try_graph_backend("cuda", true));
        assert!(try_graph_backend("vulkan-graph", false));
        assert!(try_graph_backend("vulkan-graph", true));
        assert!(!try_graph_backend("vulkan", false));
        assert!(!try_graph_backend("cpu", false));
    }
}
