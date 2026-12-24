//! Chat engine shared by the TUI and the plain mode: keeps the model session,
//! builds prompts from the stored branch and saves every message.

use crate::renderer::Renderer;
use crate::store::{Store, StoredMessage};
use infer_core::config::Config;
use infer_core::generate::{generate, GenStats};
use infer_core::model::{Model, Session};
use infer_core::reasoning::{Part, ReasoningParser};
use infer_core::sampler::{Sampler, SamplerParams};
use infer_core::tokenizer::Detok;
use infer_core::{Code, Error, Result};
use serde_json::json;
use std::sync::atomic::AtomicBool;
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

impl Chat {
    pub fn new(model: Arc<Model>, store: Store, cfg: Config) -> Result<Chat> {
        let ctx = cfg.context.clamp(256, model.hp.n_ctx_train.max(256));
        let sess = Session::new(model.clone(), ctx);
        let system = cfg.system_prompt.clone();
        let model_name = model.name.clone();
        let renderer = model.template.clone().map(Renderer::new);
        let mut c = Chat { model, sess, renderer, store, conv: 0, leaf: None, cfg, system, model_name };
        c.new_chat()?;
        Ok(c)
    }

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

    /// Prompt text for the stored branch plus a pending user message, trimmed to fit the context.
    fn prompt(&self, hist: &[StoredMessage], max_new: usize) -> Result<(Vec<u32>, bool)> {
        let renderer = self.renderer.as_ref().ok_or_else(|| Error::new(Code::Template, "this model has no chat template"))?;
        let mut from = 0;
        loop {
            let mut messages = Vec::new();
            if !self.system.trim().is_empty() {
                messages.push(json!({ "role": "system", "content": self.system }));
            }
            messages.extend(hist[from..].iter().map(|m| json!({ "role": m.role, "content": m.content })));
            let vars = json!({ "messages": messages, "add_generation_prompt": true, "enable_thinking": self.cfg.thinking });
            let text = renderer.render(vars)?;
            let ids = self.model.tok.encode(&text, true, true);
            if ids.len() + max_new <= self.sess.n_ctx || hist.len() - from <= 1 {
                let open = text.trim_end().ends_with("<think>");
                return Ok((ids, open));
            }
            // drop the oldest message; keep the last user turn
            from += 1;
        }
    }

    /// Sends a user message and streams the reply through `on`. Both messages are saved.
    pub fn send(&mut self, text: &str, mut on: impl FnMut(Part, &str)) -> Result<GenStats> {
        let first = self.leaf.is_none();
        let user = self.store.add_message(self.conv, self.leaf, "user", text, "", 0, 0.0)?;
        self.leaf = Some(user);
        if first {
            self.store.set_title(self.conv, &title_of(text))?;
        }
        let hist = self.history()?;
        let max_new = (self.sess.n_ctx / 2).clamp(64, 4096);
        let (ids, open) = self.prompt(&hist, max_new)?;
        if ids.len() >= self.sess.n_ctx {
            return Err(Error::new(Code::Invalid, "the message is longer than the context window"));
        }
        let mut sampler = Sampler::new(sampler_params(&self.cfg));
        sampler.prime(&ids);
        let mut det = Detok::new();
        let mut parser = if open { ReasoningParser::starting_in_reasoning() } else { ReasoningParser::new() };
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
            let piece = det.push(&model.tok, id, false);
            if !piece.is_empty() {
                sink(parser.push(&piece), &mut on);
            }
            true
        })?;
        let tail = det.flush();
        let mut parts = parser.push(&tail);
        parts.extend(parser.finish());
        sink(parts, &mut on);
        let reply = self.store.add_message(
            self.conv,
            self.leaf,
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
