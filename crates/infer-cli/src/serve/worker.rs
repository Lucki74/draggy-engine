//! Runs one reply at a time on the model. Connections put jobs in a queue and get events back.

use super::api::Limits;
use super::format::Format;
use super::text::{Marks, Split, Stops};
use super::tools::{Out, Reader};
use infer_core::generate::{generate_steered, GenStats, Steer, Stop};
use infer_core::grammar::{Grammar, Matcher, Meter, Vocab};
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
    stopping: bool,
}

/// The jobs waiting for the model.
pub struct Queue<J = Job> {
    state: Mutex<Waiting<J>>,
    filled: Condvar,
}

impl<J> Default for Queue<J> {
    fn default() -> Self {
        Queue { state: Mutex::new(Waiting { jobs: VecDeque::new(), running: None, stopping: false }), filled: Condvar::new() }
    }
}

pub fn stopping() -> Error {
    Error::new(Code::Cancelled, "the server is stopping")
}

impl<J: Waits> Queue<J> {
    fn state(&self) -> MutexGuard<'_, Waiting<J>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn push(&self, job: J) -> Result<()> {
        let mut s = self.state();
        if s.stopping {
            return Err(stopping());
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
        loop {
            if let Some(job) = s.jobs.pop_front() {
                s.running = Some(job.cancel().clone());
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
            job.fail(stopping());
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
    failed: Option<Error>,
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
        let _ = self.events.send(Event::Prompt { total: self.total, cached, processed: done, ms });
    }

    fn pick(&mut self, sampler: &mut Sampler, logits: &mut [f32]) -> u32 {
        let Some(mut grammar) = self.grammar.take() else {
            return self.forced.pop_front().unwrap_or_else(|| sampler.sample(logits));
        };
        let picked = self.pick_within(&mut grammar, sampler, logits);
        self.grammar = Some(grammar);
        picked.unwrap_or_else(|e| {
            self.failed = Some(e);
            0
        })
    }

    fn token(&mut self, id: u32) -> bool {
        let tok = &self.model.tok;
        if self.failed.is_none() {
            self.failed = self.grammar.as_mut().and_then(|g| follow(g, &tok.token_bytes(id, true)).err());
        }
        if self.failed.is_some() {
            return false;
        }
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
    let sess = Session::with_kv(model.clone(), n_ctx, kv);
    sess.check()?;
    Ok(sess)
}

/// Answers jobs until a session fails and no other can be made.
pub fn run(model: Arc<Model>, mut sess: Session, kv: KvType, format: Option<&Format>, marks: &'static Marks, queue: &Queue) -> Result<()> {
    let n_ctx = sess.n_ctx;
    let vocab = OnceCell::new();
    loop {
        let job = queue.pop();
        if job.cancel.load(Ordering::Relaxed) {
            continue;
        }
        let events = job.events.clone();
        let started = Instant::now();
        let (error, broken) = match catch_unwind(AssertUnwindSafe(|| answer(&mut sess, &model, &vocab, format, marks, job))) {
            Ok(Ok(Ok(stats))) => {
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
            Ok(Ok(Err(e))) => (e, false),
            Ok(Err(e)) => (e, true),
            Err(_) => (Error::new(Code::Backend, "the engine failed while it wrote this reply"), true),
        };
        super::say(format_args!("reply failed after {} ms: {error}", started.elapsed().as_millis()));
        let _ = events.send(Event::Failed(error.logged()));
        if broken {
            // What the cache holds now is unknown. The old one goes first, because there may be no room for two.
            drop(sess);
            sess = session(&model, n_ctx, kv)?;
        }
    }
}

/// Writes one reply. The outer error is one of the model, and the inner one of the reply alone, which leaves the session as
/// good as it was.
fn answer(
    sess: &mut Session,
    model: &Model,
    vocab: &OnceCell<Vocab>,
    format: Option<&Format>,
    marks: &'static Marks,
    job: Job,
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
        failed: None,
    };
    reply.check_budget();
    let mut sampler = Sampler::new(job.task.sampling);
    let stats = generate_steered(sess, &job.task.prompt, &mut sampler, job.task.max_new, 0, &mut reply)?;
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
    let _ = reply.events.send(Event::Done { stats: stats.clone(), cut });
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_outside_the_grammar_is_an_error() {
        let mut m = Matcher::new(Grammar::parse("root ::= \"ab\"").unwrap()).unwrap();
        follow(&mut m, b"a").unwrap();
        assert_eq!(follow(&mut m, b"x").unwrap_err().code, Code::Backend);
        follow(&mut m, b"b").unwrap();
    }
}
