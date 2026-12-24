//! Runs one reply at a time on the model. Connections put jobs in a queue and get events back.

use super::text::{Split, Stops, END_THINK, THINK};
use infer_core::generate::{generate_steered, GenStats, Steer, Stop};
use infer_core::model::{KvType, Model, Session};
use infer_core::reasoning::Part;
use infer_core::sampler::{Sampler, SamplerParams};
use infer_core::tokenizer::{Detok, TokKind};
use infer_core::{Code, Error, Result};
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

/// Requests that may wait for the model.
const MAX_WAITING: usize = 32;

/// What to generate, checked and tokenized.
pub struct Job {
    pub prompt: Vec<u32>,
    pub sampling: SamplerParams,
    pub max_new: usize,
    pub stops: Vec<String>,
    /// Keep what the cache shares with this prompt.
    pub reuse: bool,
    pub split: Split,
    /// Reasoning tokens after which the block is closed.
    pub budget: Option<usize>,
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
    /// The reply is complete. `cut` when a limit ended it rather than the model or a stop string.
    Done {
        stats: GenStats,
        cut: bool,
    },
    Failed(Error),
}

#[derive(Default)]
struct Waiting {
    jobs: VecDeque<Job>,
    running: Option<Arc<AtomicBool>>,
    stopping: bool,
}

/// The jobs waiting for the model.
#[derive(Default)]
pub struct Queue {
    state: Mutex<Waiting>,
    filled: Condvar,
}

fn stopping() -> Error {
    Error::new(Code::Cancelled, "the server is stopping")
}

impl Queue {
    fn state(&self) -> MutexGuard<'_, Waiting> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn push(&self, job: Job) -> Result<()> {
        let mut s = self.state();
        if s.stopping {
            return Err(stopping());
        }
        s.jobs.retain(|j| !j.cancel.load(Ordering::Relaxed));
        if s.jobs.len() >= MAX_WAITING {
            return Err(Error::new(Code::Busy, "too many requests are waiting for the model; try again in a moment"));
        }
        s.jobs.push_back(job);
        self.filled.notify_one();
        Ok(())
    }

    fn pop(&self) -> Job {
        let mut s = self.state();
        s.running = None;
        loop {
            if let Some(job) = s.jobs.pop_front() {
                s.running = Some(job.cancel.clone());
                return job;
            }
            s = self.filled.wait(s).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Ends the running reply and every waiting one, and takes no more.
    pub fn stop(&self) {
        let mut s = self.state();
        s.stopping = true;
        if let Some(cancel) = &s.running {
            cancel.store(true, Ordering::Relaxed);
        }
        for job in s.jobs.drain(..) {
            let _ = job.events.send(Event::Failed(stopping()));
        }
    }

    fn is_stopping(&self) -> bool {
        self.state().stopping
    }
}

/// Follows one reply: forces the end of too long reasoning, cuts at stop strings and sends the text.
struct Reply<'a> {
    model: &'a Model,
    events: &'a Sender<Event>,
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
}

impl Reply<'_> {
    fn send(&self, parts: Vec<(Part, String)>) {
        for (part, text) in parts {
            let _ = self.events.send(Event::Text(part, text));
        }
    }

    fn check_budget(&mut self) {
        if self.split.is_reasoning() && self.budget.is_some_and(|b| self.thought >= b) {
            self.budget = None;
            self.forced = self.model.tok.encode(END_THINK, false, true).into();
        }
    }
}

impl Steer for Reply<'_> {
    fn progress(&mut self, done: usize) {
        let cached = *self.cached.get_or_insert(done);
        let ms = self.started.elapsed().as_millis() as u64;
        let _ = self.events.send(Event::Prompt { total: self.total, cached, processed: done, ms });
    }

    fn pick(&mut self, sampler: &mut Sampler, logits: &mut [f32]) -> u32 {
        self.forced.pop_front().unwrap_or_else(|| sampler.sample(logits))
    }

    fn token(&mut self, id: u32) -> bool {
        self.thought += self.split.is_reasoning() as usize;
        // Control tokens carry no text for the reader, except for the tags that `Split` needs.
        let tok = &self.model.tok;
        let shown = tok.kinds[id as usize] != TokKind::Control || matches!(tok.tokens[id as usize].as_str(), THINK | END_THINK);
        let piece = self.detok.push(tok, id, shown);
        let (text, stopped) = self.stops.push(&piece);
        self.stopped = stopped;
        let parts = self.split.push(&text);
        self.send(parts);
        self.check_budget();
        !stopped
    }
}

/// A session that has the memory it needs.
pub fn session(model: &Arc<Model>, n_ctx: usize, kv: KvType) -> Result<Session> {
    let sess = Session::with_kv(model.clone(), n_ctx, kv);
    sess.check()?;
    Ok(sess)
}

/// Answers jobs until a session fails and no other can be made.
pub fn run(model: Arc<Model>, mut sess: Session, kv: KvType, queue: &Queue) -> Result<()> {
    let n_ctx = sess.n_ctx;
    loop {
        let job = queue.pop();
        if job.cancel.load(Ordering::Relaxed) {
            continue;
        }
        let events = job.events.clone();
        let started = Instant::now();
        let error = match catch_unwind(AssertUnwindSafe(|| answer(&mut sess, &model, job))) {
            Ok(Ok(stats)) => {
                let what = if stats.stop == Stop::Cancelled { "cancelled after" } else { "generated" };
                super::say(format_args!(
                    "prompt {} tokens ({} from the cache) in {} ms, {what} {} tokens in {} ms",
                    stats.prompt_tokens,
                    stats.reused_tokens,
                    stats.prefill.as_millis(),
                    stats.new_tokens,
                    stats.decode.as_millis()
                ));
                if stats.stop == Stop::Cancelled && queue.is_stopping() {
                    let _ = events.send(Event::Failed(stopping()));
                }
                continue;
            }
            Ok(Err(e)) => e,
            Err(_) => Error::new(Code::Backend, "the engine failed while it wrote this reply"),
        };
        super::say(format_args!("reply failed after {} ms: {error}", started.elapsed().as_millis()));
        let _ = events.send(Event::Failed(error.logged()));
        // What the cache holds after a failure is unknown. The old one goes first, because there may be no room for two.
        drop(sess);
        sess = session(&model, n_ctx, kv)?;
    }
}

fn answer(sess: &mut Session, model: &Model, job: Job) -> Result<GenStats> {
    sess.cancel = job.cancel.clone();
    if !job.reuse {
        let _ = sess.truncate(0);
    }
    let mut reply = Reply {
        model,
        events: &job.events,
        started: Instant::now(),
        total: job.prompt.len(),
        cached: None,
        detok: Detok::new(),
        stops: Stops::new(job.stops),
        split: job.split,
        budget: job.budget,
        thought: 0,
        forced: VecDeque::new(),
        stopped: false,
    };
    reply.check_budget();
    let mut sampler = Sampler::new(job.sampling);
    let mut stats = generate_steered(sess, &job.prompt, &mut sampler, job.max_new, 0, &mut reply)?;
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
        reply.send(parts);
    }
    let parts = reply.split.finish();
    reply.send(parts);
    let cut = matches!(stats.stop, Stop::MaxTokens | Stop::ContextFull);
    let _ = job.events.send(Event::Done { stats: stats.clone(), cut });
    Ok(stats)
}
