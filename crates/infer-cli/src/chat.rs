//! Chat engine shared by the TUI and the plain mode: keeps the model session,
//! builds prompts from the stored branch and saves every message.

use crate::renderer::Renderer;
use crate::serve::{Marks, Split};
use crate::store::{Store, StoredMessage};
use infer_core::config::Config;
use infer_core::generate::{generate, GenStats, Stop};
use infer_core::model::{Model, Session};
use infer_core::reasoning::{Part, ReasoningParser};
use infer_core::sampler::{Sampler, SamplerParams};
use infer_core::tokenizer::Detok;
use infer_core::{Code, Error, Result};
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub struct Chat {
    pub model: Arc<Model>,
    pub sess: Session,
    renderer: Option<Renderer>,
    pub store: Store,
    pub conv: i64,
    pub leaf: Option<i64>,
    pub cfg: Config,
    pub system: String,
    pub model_name: String,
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

fn session(model: &Arc<Model>, cfg: &Config) -> Session {
    Session::new(model.clone(), cfg.context.clamp(256, model.hp.n_ctx_train.max(256)))
}

impl Chat {
    pub fn new(model: Arc<Model>, store: Store, cfg: Config) -> Result<Chat> {
        let sess = session(&model, &cfg);
        let system = cfg.system_prompt.clone();
        let model_name = model.name.clone();
        let renderer = model.template.clone().map(Renderer::new);
        let mut c = Chat { model, sess, renderer, store, conv: 0, leaf: None, cfg, system, model_name };
        c.new_chat()?;
        Ok(c)
    }

    /// Goes on with another model in an empty conversation.
    pub fn use_model(&mut self, model: Arc<Model>) -> Result<()> {
        let mut sess = session(&model, &self.cfg);
        // Whoever stops the replies keeps the flag from the start.
        sess.cancel = self.cancel_flag();
        self.sess = sess;
        self.renderer = model.template.clone().map(Renderer::new);
        self.model_name = model.name.clone();
        self.model = model;
        self.new_chat()
    }

    /// Stops the reply when it is set. It stays the same one as long as the chat lives. Clear it before `send`.
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.sess.cancel.clone()
    }

    /// Starts an empty conversation.
    pub fn new_chat(&mut self) -> Result<()> {
        self.conv = self.store.new_conversation(&self.model_name, &self.system)?;
        self.leaf = None;
        Ok(())
    }

    /// Switches to a stored conversation, positioned at its latest message.
    pub fn open(&mut self, id: i64) -> Result<()> {
        let c = self.store.conversation(id)?.ok_or_else(|| Error::new(Code::NotFound, "that chat no longer exists"))?;
        self.conv = id;
        self.system = c.system;
        self.leaf = self.store.last_leaf(id)?;
        Ok(())
    }

    pub fn set_system(&mut self, text: &str) -> Result<()> {
        self.system = text.to_string();
        self.store.set_system(self.conv, text)
    }

    pub fn history(&self) -> Result<Vec<StoredMessage>> {
        match self.leaf {
            Some(l) => self.store.branch(l),
            None => Ok(Vec::new()),
        }
    }

    /// The prompt for `text` after the answered questions in `hist`, without the oldest of them if they don't fit the
    /// context, as tokens and as text.
    fn prompt(&self, hist: &[StoredMessage], text: &str, max_new: usize) -> Result<(Vec<u32>, String)> {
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
            Ok((self.model.tok.encode(&text, true, true), text))
        };
        fitting(turns.len(), build, |(ids, _)| ids.len() + max_new <= self.sess.n_ctx)
    }

    /// Sends a user message and streams the reply through `on`. Both messages are saved, or none of them after an error, so
    /// the next message never follows one without a reply.
    pub fn send(&mut self, text: &str, mut on: impl FnMut(Part, &str)) -> Result<GenStats> {
        let stopped = || Error::new(Code::Cancelled, "stopped before the answer began");
        let max_new = (self.sess.n_ctx / 2).clamp(64, 4096);
        let (ids, prompt) = self.prompt(&self.history()?, text, max_new)?;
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
        if self.leaf.is_none() {
            self.store.set_title(self.conv, &title_of(text))?;
        }
        let user = self.store.add_message(self.conv, self.leaf, "user", text, "", 0, 0.0)?;
        let reply = self.store.add_message(
            self.conv,
            Some(user),
            "assistant",
            answer.trim(),
            reasoning.trim(),
            stats.new_tokens as i64,
            stats.decode_tps(),
        )?;
        self.leaf = Some(reply);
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
            None if end.ends_with("<think>") => Splitter::Unmarked(ReasoningParser::starting_in_reasoning()),
            None => Splitter::Unmarked(ReasoningParser::new()),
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

    #[test]
    fn another_model_brings_its_template_and_can_be_stopped() {
        let mut chat = Chat::new(model("first", TEMPLATE), Store::memory().unwrap(), Config::default()).unwrap();
        let stop = chat.cancel_flag();
        let second = model("second", "{{ bos_token }}another");
        chat.use_model(second.clone()).unwrap();
        let template = chat.renderer.as_ref().unwrap().template();
        assert_eq!(template.source(), "{{ bos_token }}another");
        let of_model = second.template.as_ref().unwrap();
        assert_eq!((&template.bos_token, &template.eos_token), (&of_model.bos_token, &of_model.eos_token));
        assert!(chat.sess.forward(&[5], false).is_ok());
        stop.store(true, Ordering::Relaxed);
        assert_eq!(chat.sess.forward(&[5], false).unwrap_err().code, Code::Cancelled);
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
        let mut store = Store::memory().unwrap();
        let conv = store.new_conversation("", "").unwrap();
        let mut leaf = None;
        for (i, role) in ["user", "user", "assistant", "user", "assistant", "user"].into_iter().enumerate() {
            leaf = Some(store.add_message(conv, leaf, role, &i.to_string(), "", 0, 0.0).unwrap());
        }
        let hist = store.branch(leaf.unwrap()).unwrap();
        let text: Vec<&str> = answered(&hist).into_iter().flatten().map(|m| m.content.as_str()).collect();
        assert_eq!(text, ["1", "2", "3", "4"]);
    }
}
