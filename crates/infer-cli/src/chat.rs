//! Chat engine shared by the TUI and the plain mode: keeps the model session,
//! builds prompts from the stored branch and saves every message.

use crate::renderer::Renderer;
use crate::serve::{Marks, Split, MARKS};
use crate::store::{Place, Store, StoredMessage, Turn};
use infer_core::config::Config;
use infer_core::generate::{generate, GenStats, Stop};
use infer_core::model::{Model, Session};
use infer_core::reasoning::{Part, ReasoningParser};
use infer_core::sampler::{Sampler, SamplerParams};
use infer_core::tokenizer::Detok;
use infer_core::{Code, Error, Result};
use serde_json::json;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub struct Chat {
    pub model: Arc<Model>,
    pub sess: Session,
    renderer: Option<Renderer>,
    pub store: Store,
    /// The stored conversation and its message that the next one follows. A new one is not stored before its first answer.
    place: Option<(i64, i64)>,
    pub cfg: Config,
    pub system: String,
    pub model_name: String,
    /// The question that began the history of the last prompt.
    oldest: Option<i64>,
}

pub fn sampler_params(cfg: &Config) -> SamplerParams {
    SamplerParams {
        temperature: cfg.temperature,
        top_k: cfg.top_k,
        top_p: cfg.top_p,
        min_p: cfg.min_p,
        repeat_penalty: cfg.repeat_penalty,
        seed: cfg.seed,
        ..Default::default()
    }
}

fn title_of(text: &str) -> String {
    let t: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut s: String = t.chars().take(48).collect();
    if t.chars().count() > 48 {
        s.push('…');
    }
    s
}

/// The questions in `hist` that got an answer, each with it. Older versions also saved those that got none.
fn answered(hist: &[StoredMessage]) -> Vec<&[StoredMessage]> {
    hist.windows(2).filter(|m| m[0].role == "user" && m[1].role == "assistant").collect()
}

/// Builds a prompt without as few of the oldest of `turns` turns as possible, so that it `fits`. `build` gets how many to
/// leave out. When none fits, the result is the one without any of them.
fn fitting<P>(turns: usize, mut build: impl FnMut(usize) -> Result<P>, fits: impl Fn(&P) -> bool) -> Result<P> {
    let whole = build(0)?;
    if turns == 0 || fits(&whole) {
        return Ok(whole);
    }
    // Leaving out `few` is not enough, and `best` leaves out `many`.
    let (mut few, mut many, mut best) = (0, turns, None);
    while many - few > 1 {
        let middle = few + (many - few) / 2;
        let prompt = build(middle)?;
        if fits(&prompt) {
            (many, best) = (middle, Some(prompt));
        } else {
            few = middle;
        }
    }
    best.map_or_else(|| build(turns), Ok)
}

/// Like [`fitting`] for the next message of a chat whose last prompt left out the first `before` turns. While it fits
/// `room`, this one leaves out the same ones, so the cache holds its start. When more have to go, a quarter of the room is
/// freed at once, so that the next messages can leave out the same again.
fn keeping<P>(turns: usize, before: usize, room: usize, mut build: impl FnMut(usize) -> Result<P>, len: impl Fn(&P) -> usize) -> Result<P> {
    let same = build(before)?;
    if len(&same) <= room {
        return Ok(same);
    }
    let mut shorten = |most| fitting(turns - before, |more| build(before + more), |p| len(p) <= most);
    let low = room - room / 4;
    let short = shorten(low)?;
    if len(&short) <= low {
        Ok(short)
    } else {
        shorten(room)
    }
}

fn session(model: &Arc<Model>, cfg: &Config) -> Session {
    Session::new(model.clone(), cfg.context.clamp(256, model.hp.n_ctx_train.max(256)))
}

impl Chat {
    pub fn new(model: Arc<Model>, store: Store, cfg: Config) -> Chat {
        let sess = session(&model, &cfg);
        let system = cfg.system_prompt.clone();
        let model_name = model.name.clone();
        let renderer = model.template.clone().map(Renderer::new);
        Chat { model, sess, renderer, store, place: None, cfg, system, model_name, oldest: None }
    }

    /// Goes on with another model in an empty conversation. It lets go of the old one before `load` reads the new one, so
    /// that the two are never in memory together. When the new one can't be loaded, the old one is loaded again from `from` and the conversation
    /// stays as it was. The result inside says which of the two happened. Without either model there is no chat left.
    pub fn switch_model(self, from: &Path, to: &Path, load: impl Fn(&Path) -> Result<Arc<Model>>) -> Result<(Chat, Result<()>)> {
        // A wrong path is the usual mistake, and it is not worth loading the old model twice.
        if let Err(e) = std::fs::metadata(to) {
            return Ok((self, Err(e.into())));
        }
        let Chat { model, sess, renderer, store, place, cfg, system, model_name, oldest } = self;
        let cancel = sess.cancel.clone();
        drop((sess, renderer, model, model_name));
        let (model, switched) = match load(to) {
            Ok(model) => (model, Ok(())),
            Err(e) => match load(from) {
                Ok(model) => (model, Err(e)),
                Err(_) => return Err(e),
            },
        };
        let mut sess = session(&model, &cfg);
        sess.cancel = cancel;
        let renderer = model.template.clone().map(Renderer::new);
        let model_name = model.name.clone();
        let mut chat = Chat { model, sess, renderer, store, place, cfg, system, model_name, oldest };
        if switched.is_ok() {
            chat.new_chat();
        }
        Ok((chat, switched))
    }

    /// Stops the reply when it is set. It stays the same one as long as the chat lives. Clear it before `send`.
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.sess.cancel.clone()
    }

    /// Starts an empty conversation.
    pub fn new_chat(&mut self) {
        self.place = None;
        self.oldest = None;
    }

    /// The conversation if it is stored.
    pub fn stored(&self) -> Option<i64> {
        self.place.map(|(conv, _)| conv)
    }

    /// Switches to a stored conversation, positioned at its latest message.
    pub fn open(&mut self, id: i64) -> Result<()> {
        let gone = || Error::new(Code::NotFound, "that chat no longer exists");
        let c = self.store.conversation(id)?.ok_or_else(gone)?;
        self.place = Some((id, self.store.last_leaf(id)?.ok_or_else(gone)?));
        self.system = c.system;
        self.oldest = None;
        Ok(())
    }

    pub fn set_system(&mut self, text: &str) -> Result<()> {
        self.system = text.to_string();
        // The new one is read from the start anyway, and it may leave room for older turns.
        self.oldest = None;
        match self.stored() {
            Some(conv) => self.store.set_system(conv, text),
            None => Ok(()),
        }
    }

    pub fn history(&self) -> Result<Vec<StoredMessage>> {
        match self.place {
            Some((_, leaf)) => self.store.branch(leaf),
            None => Ok(Vec::new()),
        }
    }

    /// The prompt for `text` after the answered questions in `hist`, without the oldest of them if they don't fit the
    /// context, as tokens and as text. With them comes how many were left out.
    fn prompt(&self, hist: &[StoredMessage], text: &str, max_new: usize) -> Result<(Vec<u32>, String, usize)> {
        let renderer = self.renderer.as_ref().ok_or_else(|| Error::new(Code::Template, "this model has no chat template"))?;
        let turns = answered(hist);
        let build = |left_out: usize| {
            let mut messages = Vec::new();
            if !self.system.trim().is_empty() {
                messages.push(json!({ "role": "system", "content": self.system }));
            }
            messages.extend(turns[left_out..].iter().copied().flatten().map(|m| json!({ "role": m.role, "content": m.content })));
            messages.push(json!({ "role": "user", "content": text }));
            let vars = json!({ "messages": messages, "add_generation_prompt": true, "enable_thinking": self.cfg.thinking });
            let text = renderer.render(vars)?;
            Ok((self.model.tok.encode(&text, true, true), text, left_out))
        };
        let before = turns.iter().position(|t| Some(t[0].id) == self.oldest).unwrap_or(0);
        keeping(turns.len(), before, self.sess.n_ctx.saturating_sub(max_new), build, |(ids, ..)| ids.len())
    }

    /// Sends a user message and streams the reply through `on`. Both messages are saved, or none of them after an error, so
    /// the next message never follows one without a reply.
    pub fn send(&mut self, text: &str, mut on: impl FnMut(Part, &str)) -> Result<GenStats> {
        let stopped = || Error::new(Code::Cancelled, "stopped before the answer began");
        let max_new = (self.sess.n_ctx / 2).clamp(64, 4096);
        let hist = self.history()?;
        let (ids, prompt, left_out) = self.prompt(&hist, text, max_new)?;
        if ids.len() >= self.sess.n_ctx {
            return Err(Error::new(Code::Invalid, "the message is longer than the context window"));
        }
        // `generate` clears the flag.
        if self.sess.cancel.load(Ordering::Relaxed) {
            return Err(stopped());
        }
        let mut sampler = Sampler::new(sampler_params(&self.cfg));
        sampler.prime(&ids);
        let mut det = Detok::new();
        let marks = self.renderer.as_ref().and_then(|r| Marks::of(r.template().source()));
        let mut parser = Splitter::new(marks, &prompt);
        let (mut reasoning, mut answer) = (String::new(), String::new());
        let model = self.model.clone();
        let mut sink = |parts: Vec<(Part, String)>, on: &mut dyn FnMut(Part, &str)| {
            for (p, s) in parts {
                match p {
                    Part::Reasoning => reasoning.push_str(&s),
                    Part::Answer => answer.push_str(&s),
                }
                on(p, &s);
            }
        };
        let stats = generate(&mut self.sess, &ids, &mut sampler, max_new, |id| {
            // Some files mark the tags of the reasoning as control tokens, which are otherwise no part of the text.
            let tag = marks.zip(model.tok.tokens.get(id as usize)).is_some_and(|(m, t)| m.writes(t));
            let piece = det.push(&model.tok, id, tag);
            if !piece.is_empty() {
                sink(parser.push(&piece), &mut on);
            }
            true
        })?;
        let tail = det.flush();
        let mut parts = parser.push(&tail);
        parts.extend(parser.finish());
        sink(parts, &mut on);
        if stats.stop == Stop::Cancelled && answer.trim().is_empty() && reasoning.trim().is_empty() {
            return Err(stopped());
        }
        let title = title_of(text);
        let place = match self.place {
            Some((conv, leaf)) => Place::After { conv, leaf },
            None => Place::New { title: &title, model: &self.model_name, system: &self.system },
        };
        let turn = Turn {
            question: text,
            answer: answer.trim(),
            reasoning: reasoning.trim(),
            tokens: stats.new_tokens as i64,
            tokens_per_second: stats.decode_tps(),
        };
        let (conv, user, reply) = self.store.add_turn(place, &turn)?;
        self.place = Some((conv, reply));
        self.oldest = Some(answered(&hist).get(left_out).map_or(user, |t| t[0].id));
        Ok(stats)
    }
}

/// Splits a reply into reasoning and answer. A template that shows how it marks them is read as the server reads it.
enum Splitter {
    Marked(Split),
    Unmarked(ReasoningParser),
}

impl Splitter {
    /// For the reply to `prompt`.
    fn new(marks: Option<&'static Marks>, prompt: &str) -> Splitter {
        let end = prompt.trim_end();
        match marks {
            Some(m) if end.ends_with(m.end) => Splitter::Marked(Split::after(m)),
            Some(m) if end.ends_with(m.open) => Splitter::Marked(Split::inside(m)),
            Some(m) => Splitter::Marked(Split::maybe(m)),
            // Harmony, whose channels can follow each other.
            None if prompt.contains("<|start|>") => Splitter::Unmarked(ReasoningParser::new()),
            // Any other reply is the answer, unless it thinks first. It can write about tags.
            None if end.ends_with("<think>") => Splitter::Marked(Split::inside(&MARKS[0])),
            None => Splitter::Marked(Split::maybe(&MARKS[0])),
        }
    }

    fn push(&mut self, piece: &str) -> Vec<(Part, String)> {
        match self {
            Splitter::Marked(s) => s.push(piece),
            Splitter::Unmarked(p) => p.push(piece),
        }
    }

    fn finish(&mut self) -> Vec<(Part, String)> {
        match self {
            Splitter::Marked(s) => s.finish(),
            Splitter::Unmarked(p) => p.finish(),
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::serve::tiny::{model_with, TEMPLATE};

    pub fn model(name: &str, template: &str) -> Arc<Model> {
        let path = std::env::temp_dir().join(format!("draggy-chat-{name}-{}.gguf", std::process::id()));
        std::fs::write(&path, model_with(template)).unwrap();
        let model = Model::load(&path).unwrap();
        // Windows can't remove a file that is mapped.
        let _ = std::fs::remove_file(&path);
        Arc::new(model)
    }

    /// A chat in a conversation with one turn.
    fn stored(model: Arc<Model>) -> Chat {
        let mut store = Store::memory().unwrap();
        let turn = Turn { question: "hello", answer: "Hello world", reasoning: "", tokens: 2, tokens_per_second: 1.0 };
        let (conv, ..) = store.add_turn(Place::New { title: "hello", model: "", system: "" }, &turn).unwrap();
        let mut chat = Chat::new(model, store, Config::default());
        chat.open(conv).unwrap();
        chat
    }

    #[test]
    fn another_model_brings_its_template_and_can_be_stopped() {
        let chat = Chat::new(model("first", TEMPLATE), Store::memory().unwrap(), Config::default());
        let stop = chat.cancel_flag();
        let second = model("second", "{{ bos_token }}another");
        // Any file that exists will do, because `load` is what reads it.
        let file = std::env::current_exe().unwrap();
        let (mut chat, switched) = chat.switch_model(&file, &file, |_| Ok(second.clone())).unwrap();
        switched.unwrap();
        let template = chat.renderer.as_ref().unwrap().template();
        assert_eq!(template.source(), "{{ bos_token }}another");
        let of_model = second.template.as_ref().unwrap();
        assert_eq!((&template.bos_token, &template.eos_token), (&of_model.bos_token, &of_model.eos_token));
        assert!(chat.sess.forward(&[5], false).is_ok());
        stop.store(true, Ordering::Relaxed);
        assert_eq!(chat.sess.forward(&[5], false).unwrap_err().code, Code::Cancelled);
    }

    #[test]
    fn a_new_chat_leaves_the_stored_one_alone() {
        let mut chat = stored(model("stored", TEMPLATE));
        let conv = chat.stored();
        chat.set_system("be brief").unwrap();
        chat.new_chat();
        assert!(chat.stored().is_none() && chat.history().unwrap().is_empty());
        chat.set_system("").unwrap();
        assert_eq!(chat.store.conversations().unwrap().len(), 1);
        chat.open(conv.unwrap()).unwrap();
        assert_eq!((chat.system.as_str(), chat.history().unwrap().len(), chat.stored()), ("be brief", 2, conv));
    }

    #[test]
    fn the_old_model_is_gone_before_the_new_one_loads_and_comes_back_after_a_failure() {
        let first = model("kept", TEMPLATE);
        let old = Arc::downgrade(&first);
        let chat = stored(first);
        let (conv, stop) = (chat.stored(), chat.cancel_flag());
        let file = std::env::current_exe().unwrap();
        let (broken, back) = (file.with_file_name("broken"), file.clone());
        std::fs::write(&broken, "").unwrap();
        let (mut chat, switched) = chat
            .switch_model(&back, &broken, |p| {
                if p == broken {
                    assert!(old.upgrade().is_none(), "the old model is still in memory");
                    return Err(Error::new(Code::GgufCorrupt, "broken"));
                }
                Ok(model("again", TEMPLATE))
            })
            .unwrap();
        let _ = std::fs::remove_file(&broken);
        assert_eq!(switched.unwrap_err().code, Code::GgufCorrupt);
        assert!(conv.is_some());
        assert_eq!(chat.stored(), conv);
        stop.store(true, Ordering::Relaxed);
        assert_eq!(chat.sess.forward(&[5], false).unwrap_err().code, Code::Cancelled);

        let missing = file.with_file_name("no-such-model");
        let (_, switched) = chat.switch_model(&file, &missing, |_| panic!("nothing to load")).unwrap();
        assert!(switched.is_err());
    }

    #[test]
    fn a_full_context_keeps_its_start_for_a_while() {
        let model = model("full", TEMPLATE);
        let answer = |sess: &mut Session, prompt: &[u32]| {
            let mut reply = Vec::new();
            let mut sampler = Sampler::new(SamplerParams::default());
            let stats = generate(sess, prompt, &mut sampler, 16, |id| {
                reply.push(id);
                true
            });
            (reply, prompt.len() - stats.unwrap().reused_tokens)
        };
        // A chat of 30 messages with room for 512 tokens. Returns how many tokens it reads.
        let chat = |keeps: bool| {
            let mut sess = Session::new(model.clone(), 1024);
            let (mut before, mut read) = (0, 0);
            for turns in 0..30 {
                let build = |left_out: usize| {
                    let history: String = (left_out..turns).map(|i| format!("{i} hello\nHello world\n")).collect();
                    Ok((left_out, model.tok.encode(&format!("be kind\n{history}{turns} <|hello|>"), true, true)))
                };
                let (left_out, prompt) = match keeps {
                    true => keeping(turns, before, 512, build, |(_, ids)| ids.len()),
                    false => fitting(turns, build, |(_, ids)| ids.len() <= 512),
                }
                .unwrap();
                before = left_out;
                let (reply, new) = answer(&mut sess, &prompt);
                let (from_nothing, all) = answer(&mut Session::new(model.clone(), 1024), &prompt);
                assert_eq!((&reply, all), (&from_nothing, prompt.len()));
                assert!(!reply.is_empty() && prompt.len() <= 512);
                read += new;
            }
            assert!(before > 0, "the chat never got too long");
            read
        };
        let (kept, moved) = (chat(true), chat(false));
        assert!(kept * 2 < moved, "{kept} {moved}");
    }

    #[test]
    fn a_long_chat_is_cut_in_few_steps() {
        // Each turn takes 10 tokens and the new question 5.
        for room in 0..120 {
            let mut built = 0;
            let build = |left_out: usize| {
                built += 1;
                Ok((10 - left_out) * 10 + 5)
            };
            let got = fitting(10, build, |tokens| *tokens <= room).unwrap();
            assert_eq!(got, (0..=10).map(|n| n * 10 + 5).filter(|n| *n <= room).max().unwrap_or(5), "{room}");
            assert!(built <= 6, "{built}");
        }
    }

    #[test]
    fn questions_without_an_answer_are_left_out() {
        let roles = ["user", "user", "assistant", "user", "assistant", "user"];
        let message = |(i, role): (usize, &str)| StoredMessage {
            id: i as i64,
            parent_id: None,
            role: role.into(),
            content: i.to_string(),
            reasoning: String::new(),
            tokens: 0,
            tokens_per_second: 0.0,
        };
        let hist: Vec<_> = roles.into_iter().enumerate().map(message).collect();
        let text: Vec<&str> = answered(&hist).into_iter().flatten().map(|m| m.content.as_str()).collect();
        assert_eq!(text, ["1", "2", "3", "4"]);
    }
}
