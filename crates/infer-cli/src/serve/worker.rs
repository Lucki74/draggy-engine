//! Runs one reply at a time on the model. Connections put jobs in a queue and get events back.

use super::api::Limits;
use super::format::Format;
use super::text::{Marks, Split, Stops};
use super::tools::{Out, Reader};
use infer_core::generate::{generate_steered, GenStats, Steer, Stop};
use infer_core::grammar::{Grammar, Matcher, Meter, Vocab};
use infer_core::hardware;
use infer_core::model::{KvType, Model, Session};
use infer_core::reasoning::Part;
use infer_core::sampler::{Sampler, SamplerParams};
use infer_core::tokenizer::{Detok, TokKind, Tokenizer};
use infer_core::{Code, Error, Result};
use std::cell::OnceCell;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

/// Requests that may wait for the model.
const MAX_WAITING: usize = 32;

/// What the worker does, for whoever asks.
#[derive(Clone, Default)]
pub struct Activity {
    /// The reply that is being written.
    pub reply: Option<Progress>,
    /// Why the last reply failed. One that works clears it.
    pub error: Option<Error>,
}

/// How far a reply is, in tokens.
#[derive(Clone, Copy)]
pub struct Progress {
    pub prompt: usize,
    /// Of the prompt, those that were in the cache already.
    pub cached: usize,
    /// Of the prompt, those that are in the cache now.
    pub processed: usize,
    pub generated: usize,
    pub started: Instant,
}

/// Log-probability record for one generated token.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<(String, f32, Vec<u8>)>,
}

/// Finite floor substituted when a logit is `-inf`/`NaN` so JSON stays valid.
const MIN_LOGPROB: f32 = -9999.0;

fn token_piece(tok: &Tokenizer, id: u32) -> (String, Vec<u8>) {
    let bytes = tok.token_bytes(id, true);
    let text = String::from_utf8_lossy(&bytes).into_owned();
    (text, bytes)
}

/// Computes exact `ln_softmax` (in `f64`) for `chosen` and the `top_k` highest finite tokens.
pub fn compute_logprob(logits: &[f32], chosen: u32, top_k: usize, piece: impl Fn(u32) -> (String, Vec<u8>)) -> TokenLogprob {
    let mut max = f64::NEG_INFINITY;
    for &l in logits {
        let v = l as f64;
        if v.is_finite() && v > max {
            max = v;
        }
    }
    let lse = if max.is_finite() {
        let mut sum = 0.0f64;
        for &l in logits {
            let v = l as f64;
            if v.is_finite() {
                sum += (v - max).exp();
            }
        }
        max + sum.ln()
    } else {
        f64::NAN
    };
    let lp_of = |v: f32| -> f32 {
        let vd = v as f64;
        if !vd.is_finite() || !lse.is_finite() {
            return MIN_LOGPROB;
        }
        let lp = (vd - lse) as f32;
        if lp.is_finite() {
            lp
        } else {
            MIN_LOGPROB
        }
    };
    let chosen_lp = logits.get(chosen as usize).map_or(MIN_LOGPROB, |&v| lp_of(v));
    let (token, bytes) = piece(chosen);
    let mut top_logprobs = Vec::new();
    if top_k > 0 {
        let mut best: Vec<(u32, f32)> = logits.iter().enumerate().filter_map(|(i, &l)| l.is_finite().then_some((i as u32, l))).collect();
        best.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        best.truncate(top_k);
        top_logprobs = best
            .into_iter()
            .map(|(id, v)| {
                let (t, b) = piece(id);
                (t, lp_of(v), b)
            })
            .collect();
    }
    TokenLogprob { token, logprob: chosen_lp, bytes, top_logprobs }
}

/// What to generate, checked and tokenized.
pub struct Task {
    pub prompt: Vec<u32>,
    pub sampling: SamplerParams,
    pub max_new: usize,
    pub stops: Vec<String>,
    /// Keep what the cache shares with this prompt.
    pub reuse: bool,
    pub split: Split,
    /// Reasoning tokens after which the block is closed.
    pub budget: Option<usize>,
    pub limits: Limits,
    /// When `Some(top_k)`, emits `Event::Logprob` per generated token.
    pub logprobs: Option<usize>,
}

/// A task in the queue, with where its reply goes.
pub struct Job {
    pub task: Task,
    pub events: Sender<Event>,
    /// Set when nobody waits for the reply any more.
    pub cancel: Arc<AtomicBool>,
}

pub enum Event {
    /// `processed` of the prompt's tokens are in the cache, `cached` of them from an earlier request.
    Prompt {
        total: usize,
        cached: usize,
        processed: usize,
        ms: u64,
    },
    Text(Part, String),
    /// Token log-probability emitted when `Task::logprobs` is set.
    Logprob(TokenLogprob),
    /// A tool call begins, with this name.
    Call(String),
    /// The next piece of the arguments of the last call.
    Arguments(String),
    /// The reply is complete. `cut` when a limit ended it rather than the model or a stop string.
    Done {
        stats: GenStats,
        cut: bool,
    },
    Failed(Error),
}

/// What the queue has to know of a job.
pub trait Waits {
    /// Set when nobody waits for the reply any more.
    fn cancel(&self) -> &Arc<AtomicBool>;
    /// Tells the client why there is no reply.
    fn fail(&self, e: Error);
}

impl Waits for Job {
    fn cancel(&self) -> &Arc<AtomicBool> {
        &self.cancel
    }

    fn fail(&self, e: Error) {
        let _ = self.events.send(Event::Failed(e));
    }
}

struct Waiting<J> {
    jobs: VecDeque<J>,
    running: Option<Arc<AtomicBool>>,
    /// Why there are no more replies.
    stopping: Option<Error>,
}

/// The jobs waiting for the model.
pub struct Queue<J = Job> {
    state: Mutex<Waiting<J>>,
    filled: Condvar,
    activity: Mutex<Activity>,
}

impl<J> Default for Queue<J> {
    fn default() -> Self {
        Queue {
            state: Mutex::new(Waiting { jobs: VecDeque::new(), running: None, stopping: None }),
            filled: Condvar::new(),
            activity: Mutex::default(),
        }
    }
}

pub fn stopping() -> Error {
    Error::new(Code::Cancelled, "the server is stopping")
}

impl<J: Waits> Queue<J> {
    fn state(&self) -> MutexGuard<'_, Waiting<J>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// What the worker does now.
    pub fn activity(&self) -> Activity {
        self.activity.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// How many jobs wait for the model.
    pub fn waiting(&self) -> usize {
        self.state().jobs.iter().filter(|j| !j.cancel().load(Ordering::Relaxed)).count()
    }

    pub fn push(&self, job: J) -> Result<()> {
        let mut s = self.state();
        if let Some(why) = &s.stopping {
            return Err(why.clone());
        }
        s.jobs.retain(|j| !j.cancel().load(Ordering::Relaxed));
        if s.jobs.len() >= MAX_WAITING {
            return Err(Error::new(Code::Busy, "too many requests are waiting for the model; try again in a moment"));
        }
        s.jobs.push_back(job);
        self.filled.notify_one();
        Ok(())
    }

    pub fn pop(&self) -> J {
        let mut s = self.state();
        s.running = None;
        // The model gets no job that nobody waits for any more.
        s.jobs.retain(|j| !j.cancel().load(Ordering::Relaxed));
        loop {
            if let Some(job) = s.jobs.pop_front() {
                s.running = Some(job.cancel().clone());
                return job;
            }
            s = self.filled.wait(s).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// How many jobs come before the one with this flag, counting the running one. None when it doesn't wait. New jobs go
    /// to the end, so the number of a job never goes up.
    pub fn ahead(&self, cancel: &Arc<AtomicBool>) -> Option<usize> {
        let s = self.state();
        let at = s.jobs.iter().position(|j| Arc::ptr_eq(j.cancel(), cancel))?;
        let waiting = s.jobs.iter().take(at).filter(|j| !j.cancel().load(Ordering::Relaxed)).count();
        Some(waiting + usize::from(s.running.is_some()))
    }

    /// Ends the running reply and every waiting one, and takes no more. The first reason counts.
    pub fn stop(&self, why: &Error) {
        let mut s = self.state();
        let why = s.stopping.get_or_insert_with(|| why.clone()).clone();
        if let Some(cancel) = &s.running {
            cancel.store(true, Ordering::Relaxed);
        }
        for job in s.jobs.drain(..) {
            job.fail(why.clone());
        }
    }

    fn is_stopping(&self) -> bool {
        self.state().stopping.is_some()
    }
}

/// Follows one reply: forces the end of too long reasoning, cuts at stop strings and sends the text.
struct Reply<'a> {
    model: &'a Model,
    events: &'a Sender<Event>,
    meter: Meter,
    started: Instant,
    total: usize,
    cached: Option<usize>,
    detok: Detok,
    stops: Stops,
    split: Split,
    budget: Option<usize>,
    thought: usize,
    forced: VecDeque<u32>,
    stopped: bool,
    vocab: &'a OnceCell<Vocab>,
    /// How the model writes calls.
    format: Option<&'a Format>,
    /// How it marks its reasoning.
    marks: &'static Marks,
    /// What the text has to follow now.
    grammar: Option<Matcher>,
    /// What it has to follow once a tool call begins.
    call_grammar: Option<Grammar>,
    calls: Option<Reader>,
    logprobs: Option<usize>,
    pending_logprob: Option<TokenLogprob>,
    failed: Option<Error>,
    activity: &'a Mutex<Activity>,
}

fn note(activity: &Mutex<Activity>, what: impl FnOnce(&mut Activity)) {
    what(&mut activity.lock().unwrap_or_else(PoisonError::into_inner));
}

/// Whether a token is part of the text. Control tokens are not, except for the tags that `Split` and `Reader` need. Some
/// files mark those as control tokens and others as text.
fn written(tok: &Tokenizer, format: Option<&Format>, marks: &Marks, id: u32) -> bool {
    let text = tok.tokens[id as usize].as_str();
    tok.kinds[id as usize] != TokKind::Control || marks.writes(text) || format.is_some_and(|f| f.writes(text))
}

/// Takes what was written into account. A choice among tokens that are all ruled out can break the grammar, and such a
/// reply must not look like a good one.
fn follow(grammar: &mut Matcher, text: &[u8]) -> Result<()> {
    match grammar.advance(text)? {
        true => Ok(()),
        false => Err(Error::new(Code::Backend, "the model wrote something that the grammar does not allow")),
    }
}

impl Reply<'_> {
    fn send(&mut self, parts: Vec<(Part, String)>) -> Result<()> {
        for (part, text) in parts {
            let Some(reader) = self.calls.as_mut().filter(|_| part == Part::Answer) else {
                let _ = self.events.send(Event::Text(part, text));
                continue;
            };
            let mut out = reader.push(&text);
            if let Some(rest) = reader.just_opened() {
                let grammar = self.call_grammar.take().map(|g| Matcher::within(g, self.meter.clone())).transpose()?;
                let fits = match grammar {
                    None => true,
                    Some(mut grammar) => {
                        let fits = grammar.advance(rest.as_bytes())?;
                        self.grammar = fits.then_some(grammar);
                        fits
                    }
                };
                if fits {
                    out.extend(reader.push(""));
                } else {
                    // The token that opened the call went on with something else.
                    out.push(Out::Text(reader.not_a_call()));
                    self.calls = None;
                }
            }
            self.report(out);
        }
        Ok(())
    }

    fn report(&self, out: impl IntoIterator<Item = Out>) {
        for out in out {
            let _ = self.events.send(match out {
                Out::Text(text) => Event::Text(Part::Answer, text),
                Out::Call(name) => Event::Call(name),
                Out::Arguments(text) => Event::Arguments(text),
            });
        }
    }

    /// Chooses a token that the grammar allows.
    fn pick_within(&mut self, grammar: &mut Matcher, sampler: &mut Sampler, logits: &mut [f32]) -> Result<u32> {
        let (tok, format, marks) = (&self.model.tok, self.format, self.marks);
        let mut fits = |id: u32| -> Result<bool> {
            match tok.kinds[id as usize] {
                _ if tok.is_eog(id) => Ok(grammar.may_end()),
                TokKind::Unknown | TokKind::Unused => Ok(false),
                _ => {
                    let bytes = tok.token_bytes(id, true);
                    Ok(!bytes.is_empty() && written(tok, format, marks, id) && grammar.allows(&bytes)?)
                }
            }
        };
        if let Some(id) = self.forced.pop_front() {
            if fits(id)? {
                return Ok(id);
            }
            self.forced.clear();
        }
        // Most tokens fit, and looking at one is much quicker than looking at all.
        let before = logits.to_vec();
        let id = sampler.sample(logits);
        if fits(id)? {
            return Ok(id);
        }
        logits.copy_from_slice(&before);
        let vocab = self.vocab.get_or_init(|| Vocab::new(tok, |id| written(tok, format, marks, id)));
        if !grammar.mask(vocab, logits)? {
            return Err(Error::new(Code::Invalid, "the model has no token that the grammar allows here"));
        }
        Ok(sampler.sample(logits))
    }

    fn check_budget(&mut self) {
        if self.split.is_reasoning() && self.budget.is_some_and(|b| self.thought >= b) {
            self.budget = None;
            self.forced = self.model.tok.encode(self.marks.end, false, true).into();
        }
    }
}

impl Steer for Reply<'_> {
    fn progress(&mut self, done: usize) {
        let cached = *self.cached.get_or_insert(done);
        let ms = self.started.elapsed().as_millis() as u64;
        note(self.activity, |a| a.reply.iter_mut().for_each(|r| (r.cached, r.processed) = (cached, done)));
        let _ = self.events.send(Event::Prompt { total: self.total, cached, processed: done, ms });
    }

    fn pick(&mut self, sampler: &mut Sampler, logits: &mut [f32]) -> u32 {
        let Some(mut grammar) = self.grammar.take() else {
            let id = self.forced.pop_front().unwrap_or_else(|| sampler.sample(logits));
            if let Some(top_k) = self.logprobs {
                let tok = &self.model.tok;
                self.pending_logprob = Some(compute_logprob(logits, id, top_k, |t| token_piece(tok, t)));
            }
            return id;
        };
        let picked = self.pick_within(&mut grammar, sampler, logits);
        self.grammar = Some(grammar);
        let id = picked.unwrap_or_else(|e| {
            self.failed = Some(e);
            0
        });
        if self.failed.is_none() {
            if let Some(top_k) = self.logprobs {
                let tok = &self.model.tok;
                self.pending_logprob = Some(compute_logprob(logits, id, top_k, |t| token_piece(tok, t)));
            }
        }
        id
    }

    fn token(&mut self, id: u32) -> bool {
        let tok = &self.model.tok;
        if self.failed.is_none() {
            self.failed = self.grammar.as_mut().and_then(|g| follow(g, &tok.token_bytes(id, true)).err());
        }
        if self.failed.is_some() {
            return false;
        }
        if let Some(lp) = self.pending_logprob.take() {
            let _ = self.events.send(Event::Logprob(lp));
        }
        note(self.activity, |a| a.reply.iter_mut().for_each(|r| r.generated += 1));
        self.thought += self.split.is_reasoning() as usize;
        let piece = self.detok.push(tok, id, written(tok, self.format, self.marks, id));
        let (text, stopped) = self.stops.push(&piece);
        self.stopped = stopped;
        let parts = self.split.push(&text);
        self.failed = self.send(parts).err();
        self.check_budget();
        !stopped && self.failed.is_none()
    }
}

/// A session that has the memory it needs.
pub fn session(model: &Arc<Model>, n_ctx: usize, kv: KvType) -> Result<Session> {
    let f16_kv = matches!(kv, KvType::F16).then_some(true);
    let sess = Session::with_f16_kv(model.clone(), n_ctx, kv, f16_kv);
    sess.check()?;
    Ok(sess)
}

/// The most conversations that stay in the cache, as many as llama-server has slots.
const SLOTS: usize = 4;

/// Tokens at the end of a prompt that the next turn of a chat may have in another form, where the template opens the answer.
const OPENING: usize = 16;

/// Tokens that may be lost from the end of a session before a shared prefix counts as another conversation.
/// Matches llama.cpp `25c79c810` (`server: save the outgoing conversation to the prompt cache`).
const DROPPED: usize = 256;

/// A session and the length of the last prompt it was given.
struct Slot {
    sess: Session,
    asked: usize,
}

fn shared(held: &[u32], prompt: &[u32]) -> usize {
    held.iter().zip(prompt).take_while(|(a, b)| a == b).count()
}

/// Whether `prompt` can go on in a session that holds `held` without much being lost: it goes on where the last prompt
/// of the session ended, or it keeps at least half of what the session holds while dropping fewer than `DROPPED` tokens.
fn goes_on(held: &[u32], asked: usize, prompt: &[u32]) -> bool {
    let shared = shared(held, prompt);
    (shared * 2 >= held.len() && held.len().saturating_sub(shared) < DROPPED) || (shared * 2 >= asked && shared + OPENING >= asked)
}

/// Whether there is memory for one more session when there are `held`. A session on the graph backend has its cache on
/// the card, where only one fits.
fn room_for_more(model: &Model, sess: &Session, held: usize) -> bool {
    let cache = (model.kv_bytes_per_token() * sess.n_ctx as u64).saturating_add(model.memory_bytes());
    sess.graph_stats().is_none() && fits(hardware::ram_available(), cache, held)
}

/// A cache takes its memory as it fills, so what is free may not count the sessions there are. There has to be room for
/// all of them when full, and for the new one.
fn fits(free: u64, cache: u64, held: usize) -> bool {
    free >= cache.saturating_mul(held as u64 + 1)
}

/// Puts the session that `prompt` should go on in at the end of `slots`, which are in the order of their last use. A
/// prompt that would overwrite a conversation gets a session of its own while there is memory, and after that the one
/// that was not used for the longest.
fn choose(slots: &mut Vec<Slot>, model: &Arc<Model>, kv: KvType, prompt: &[u32]) {
    let best = (0..slots.len())
        .filter(|&i| goes_on(&slots[i].sess.tokens, slots[i].asked, prompt))
        .max_by_key(|&i| shared(&slots[i].sess.tokens, prompt));
    // Worded like llama-server's line, which Draggy reads.
    match best.map(|i| (shared(&slots[i].sess.tokens, prompt), slots[i].sess.tokens.len())) {
        Some((kept, held)) if kept > 0 => super::say(format_args!(
            "slot get_availabl: selected slot by LCP similarity, f_sim_best = {:.3}, f_keep = {:.3}",
            kept as f64 / prompt.len() as f64,
            kept as f64 / held as f64
        )),
        _ => super::say(format_args!("slot get_availabl: selected slot by LRU")),
    }
    let slot = match best {
        Some(i) => slots.remove(i),
        None => {
            let more = slots.len() < SLOTS && room_for_more(model, &slots[0].sess, slots.len());
            match more.then(|| session(model, slots[0].sess.n_ctx, kv)) {
                Some(Ok(sess)) => Slot { sess, asked: 0 },
                _ => slots.remove(0),
            }
        }
    };
    slots.push(slot);
}

/// Answers jobs until a session fails and no other can be made.
pub fn run(
    model: Arc<Model>,
    sess: Session,
    kv: KvType,
    format: Option<&Format>,
    marks: &'static Marks,
    draft: usize,
    queue: &Queue,
) -> Result<()> {
    let n_ctx = sess.n_ctx;
    let vocab = OnceCell::new();
    let mut slots = vec![Slot { sess, asked: 0 }];
    loop {
        let job = queue.pop();
        if job.cancel.load(Ordering::Relaxed) {
            continue;
        }
        let events = job.events.clone();
        let started = Instant::now();
        let prompt = job.task.prompt.len();
        let reply = Progress { prompt, cached: 0, processed: 0, generated: 0, started };
        note(&queue.activity, |a| a.reply = Some(reply));
        choose(&mut slots, &model, kv, &job.task.prompt);
        let Some(slot) = slots.last_mut() else { continue };
        slot.asked = job.task.prompt.len();
        let sess = &mut slot.sess;
        let (error, broken) =
            match catch_unwind(AssertUnwindSafe(|| answer(sess, &model, &vocab, format, marks, draft, job, &queue.activity))) {
                Ok(Ok(Ok(stats))) => {
                    let what = if stats.stop == Stop::Cancelled { "cancelled after" } else { "generated" };
                    // Draggy reads the speed of a prompt from this line of llama-server's, which leaves the cached tokens out.
                    super::say(format_args!(
                        "slot print_timing: prompt eval time = {:.2} ms / {} tokens",
                        stats.prefill.as_secs_f64() * 1000.0,
                        stats.prompt_tokens - stats.reused_tokens
                    ));
                    super::say(format_args!(
                        "prompt {} tokens ({} from the cache) in {} ms, {what} {} tokens in {} ms",
                        stats.prompt_tokens,
                        stats.reused_tokens,
                        stats.prefill.as_millis(),
                        stats.new_tokens,
                        stats.decode.as_millis()
                    ));
                    note(&queue.activity, |a| a.reply = None);
                    if stats.stop == Stop::Cancelled && queue.is_stopping() {
                        let _ = events.send(Event::Failed(stopping()));
                    }
                    continue;
                }
                Ok(Ok(Err(e))) => (e, false),
                Ok(Err(e)) => (e, true),
                Err(_) => (Error::new(Code::Backend, "the engine failed while it wrote this reply"), true),
            };
        super::say(format_args!("reply failed after {} ms: {error}", started.elapsed().as_millis()));
        // Before the client hears of it, so that whoever asks next gets the new state.
        note(&queue.activity, |a| (a.reply, a.error) = (None, Some(error.clone())));
        let _ = events.send(Event::Failed(error.logged()));
        if broken {
            // What the cache holds now is unknown. The old one goes first, because there may be no room for two.
            slots.pop();
            if slots.is_empty() {
                slots.push(Slot { sess: session(&model, n_ctx, kv)?, asked: 0 });
            }
        }
    }
}

/// Writes one reply. The outer error is one of the model, and the inner one of the reply alone, which leaves the session as
/// good as it was.
#[allow(clippy::too_many_arguments)]
fn answer(
    sess: &mut Session,
    model: &Model,
    vocab: &OnceCell<Vocab>,
    format: Option<&Format>,
    marks: &'static Marks,
    draft: usize,
    job: Job,
    activity: &Mutex<Activity>,
) -> Result<Result<GenStats>> {
    sess.cancel = job.cancel.clone();
    if !job.task.reuse {
        let _ = sess.truncate(0);
    }
    let (calls, call_grammar) = job.task.limits.calls.unzip();
    let grammar = match job.task.limits.whole.map(|g| Matcher::within(g, job.task.limits.meter.clone())).transpose() {
        Ok(grammar) => grammar,
        Err(e) => return Ok(Err(e)),
    };
    let mut reply = Reply {
        model,
        events: &job.events,
        meter: job.task.limits.meter,
        started: Instant::now(),
        total: job.task.prompt.len(),
        cached: None,
        detok: Detok::new(),
        stops: Stops::new(job.task.stops),
        split: job.task.split,
        budget: job.task.budget,
        thought: 0,
        forced: VecDeque::new(),
        stopped: false,
        vocab,
        format,
        marks,
        grammar,
        call_grammar: call_grammar.flatten(),
        calls,
        logprobs: job.task.logprobs,
        pending_logprob: None,
        failed: None,
        activity,
    };
    reply.check_budget();
    let mut sampler = Sampler::new(job.task.sampling);
    let stats = generate_steered(sess, &job.task.prompt, &mut sampler, job.task.max_new, draft, &mut reply)?;
    Ok(finish(reply, stats))
}

/// Sends what is left of a reply once the model is done.
fn finish(mut reply: Reply, mut stats: GenStats) -> Result<GenStats> {
    match reply.failed {
        // The grammar noticed that the client left.
        Some(e) if e.code == Code::Cancelled => return Ok(GenStats { stop: Stop::Cancelled, ..stats }),
        Some(e) => return Err(e),
        None => {}
    }
    if stats.stop == Stop::Cancelled && !reply.stopped {
        return Ok(stats);
    }
    if reply.stopped {
        stats.stop = Stop::EndOfText;
    } else {
        let tail = reply.detok.flush();
        let (text, stopped) = reply.stops.push(&tail);
        let text = if stopped { text } else { text + &reply.stops.finish() };
        let parts = reply.split.push(&text);
        reply.send(parts)?;
    }
    let parts = reply.split.finish();
    reply.send(parts)?;
    let rest = reply.calls.as_mut().and_then(Reader::finish);
    reply.report(rest);
    let cut = matches!(stats.stop, Stop::MaxTokens | Stop::ContextFull);
    note(reply.activity, |a| (a.reply, a.error) = (None, None));
    let _ = reply.events.send(Event::Done { stats: stats.clone(), cut });
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Waits for Arc<AtomicBool> {
        fn cancel(&self) -> &Arc<AtomicBool> {
            self
        }

        fn fail(&self, _: Error) {}
    }

    #[test]
    fn the_number_of_jobs_ahead_only_goes_down() {
        let queue = Queue::default();
        let jobs: [Arc<AtomicBool>; 4] = Default::default();
        let ahead = || jobs.each_ref().map(|j| queue.ahead(j));
        jobs[..3].iter().for_each(|j| queue.push(j.clone()).unwrap());
        assert_eq!(ahead(), [Some(0), Some(1), Some(2), None]);
        assert!(Arc::ptr_eq(&queue.pop(), &jobs[0]));
        assert_eq!(ahead(), [None, Some(1), Some(2), None]);
        // Its client leaves. The model must not get it, or it would count as the running one.
        jobs[1].store(true, Ordering::Relaxed);
        assert_eq!(ahead()[2], Some(1));
        queue.push(jobs[3].clone()).unwrap();
        assert_eq!(ahead(), [None, None, Some(1), Some(2)]);
        jobs[2].store(true, Ordering::Relaxed);
        assert!(Arc::ptr_eq(&queue.pop(), &jobs[3]));
        assert_eq!(ahead(), [None; 4]);
    }

    #[test]
    fn a_session_is_kept_for_the_next_turn_of_its_chat() {
        let held: Vec<u32> = (0..100).collect();
        let next = |shared: u32| (0..shared).chain(500..600).collect::<Vec<u32>>();
        assert!(goes_on(&[], 0, &held));
        assert!(goes_on(&held, 40, &held));
        // Most of the answer was reasoning, which the next turn leaves out.
        assert!(goes_on(&held, 30, &next(30)));
        assert!(goes_on(&held, 30, &next(20)));
        // The last message was changed.
        assert!(goes_on(&held, 90, &next(60)));
        // Another request, with or without the same instructions at its start.
        assert!(!goes_on(&held, 90, &next(0)));
        assert!(!goes_on(&held, 90, &next(30)));
        assert!(!goes_on(&held, 10, &next(1)));
        // Two long conversations sharing a system prompt stay above half kept, but dropping >= DROPPED tokens is a fork.
        let long: Vec<u32> = (0..1300).collect();
        let forked = |shared: u32| (0..shared).chain(5000..5300).collect::<Vec<u32>>();
        assert!(goes_on(&long, 1300, &forked(1045)));
        assert!(!goes_on(&long, 1300, &forked(1000)));
        // Continuing right where the previous prompt ended still reuses the slot even when >= DROPPED reply tokens are dropped.
        assert!(goes_on(&long, 1000, &forked(1000)));
    }

    #[test]
    fn another_session_needs_room_for_the_ones_that_have_not_filled_yet() {
        assert!(fits(200, 100, 1));
        assert!(!fits(199, 100, 1));
        assert!(!fits(200, 100, 3));
        assert!(fits(400, 100, 3));
    }

    #[test]
    fn text_outside_the_grammar_is_an_error() {
        let mut m = Matcher::new(Grammar::parse("root ::= \"ab\"").unwrap()).unwrap();
        follow(&mut m, b"a").unwrap();
        assert_eq!(follow(&mut m, b"x").unwrap_err().code, Code::Backend);
        follow(&mut m, b"b").unwrap();
    }

    #[test]
    fn compute_logprob_matches_ln_softmax_and_handles_neg_inf() {
        let logits = [0.0f32, 1.0, 2.0, f32::NEG_INFINITY];
        let denom = (0.0f64.exp() + 1.0f64.exp() + 2.0f64.exp()).ln();
        let lp = compute_logprob(&logits, 2, 2, |id| (format!("t{id}"), format!("t{id}").into_bytes()));
        assert_eq!(lp.token, "t2");
        assert!((lp.logprob as f64 - (2.0 - denom)).abs() < 1e-5);
        assert_eq!(lp.top_logprobs.len(), 2);
        assert_eq!(lp.top_logprobs[0].0, "t2");
        assert_eq!(lp.top_logprobs[1].0, "t1");
        assert!(lp.top_logprobs.iter().all(|(_, v, _)| v.is_finite()));

        let masked = compute_logprob(&logits, 3, 2, |id| (format!("t{id}"), format!("t{id}").into_bytes()));
        assert!(masked.logprob.is_finite());
        assert_eq!(masked.logprob, MIN_LOGPROB);
    }
}
