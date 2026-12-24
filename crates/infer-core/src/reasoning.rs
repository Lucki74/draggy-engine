//! Streaming split of model output into reasoning and answer text.
//!
//! Understands `<think>...</think>` and the harmony channel format
//! (`<|channel|>analysis<|message|>...<|end|>` then `<|channel|>final<|message|>...`).
//! Tags can arrive split across chunks, so the parser holds back any tail that
//! could still turn into a tag.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Reasoning,
    Answer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Answer,
    Think,
    /// Inside `<|channel|>` waiting for the channel name and `<|message|>`.
    ChannelName,
    /// After `<|start|>`: the role name is dropped until a channel or message begins.
    Role,
    HarmonyReasoning,
    HarmonyAnswer,
}

const TAGS: &[&str] = &["<think>", "</think>", "<|channel|>", "<|message|>", "<|end|>", "<|start|>", "<|return|>"];

#[derive(Debug)]
pub struct ReasoningParser {
    mode: Mode,
    pending: String,
    name: String,
}

impl Default for ReasoningParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ReasoningParser {
    pub fn new() -> Self {
        ReasoningParser { mode: Mode::Answer, pending: String::new(), name: String::new() }
    }

    /// Starts inside a reasoning block, for templates that put `<think>` in the prompt.
    pub fn starting_in_reasoning() -> Self {
        ReasoningParser { mode: Mode::Think, pending: String::new(), name: String::new() }
    }

    fn part(&self) -> Option<Part> {
        match self.mode {
            Mode::Answer | Mode::HarmonyAnswer => Some(Part::Answer),
            Mode::Think | Mode::HarmonyReasoning => Some(Part::Reasoning),
            Mode::ChannelName | Mode::Role => None,
        }
    }

    /// Feeds a chunk and returns the pieces that are ready, in order.
    pub fn push(&mut self, chunk: &str) -> Vec<(Part, String)> {
        self.pending.push_str(chunk);
        self.drain(false)
    }

    /// Releases anything held back at the end of the stream.
    pub fn finish(&mut self) -> Vec<(Part, String)> {
        self.drain(true)
    }

    fn drain(&mut self, last: bool) -> Vec<(Part, String)> {
        let mut out: Vec<(Part, String)> = Vec::new();
        let emit = |p: Part, s: &str, out: &mut Vec<(Part, String)>| {
            if s.is_empty() {
                return;
            }
            match out.last_mut() {
                Some((lp, ls)) if *lp == p => ls.push_str(s),
                _ => out.push((p, s.to_string())),
            }
        };
        loop {
            // find the earliest complete tag
            let mut best: Option<(usize, &str)> = None;
            for t in TAGS {
                if let Some(i) = self.pending.find(t) {
                    if best.is_none_or(|(b, _)| i < b) {
                        best = Some((i, t));
                    }
                }
            }
            let Some((i, tag)) = best else { break };
            let before: String = self.pending[..i].to_string();
            self.pending.drain(..i + tag.len());
            if self.mode == Mode::ChannelName {
                // text before <|message|> is the channel name
                if tag == "<|message|>" {
                    self.name.push_str(&before);
                    self.mode = if self.name.trim().starts_with("final") { Mode::HarmonyAnswer } else { Mode::HarmonyReasoning };
                    self.name.clear();
                } else {
                    self.name.push_str(&before);
                }
                continue;
            }
            if let Some(p) = self.part() {
                emit(p, &before, &mut out);
            }
            if self.mode == Mode::Role && tag == "<|message|>" {
                self.mode = Mode::HarmonyAnswer;
                continue;
            }
            match tag {
                "<think>" if self.mode == Mode::Answer => self.mode = Mode::Think,
                "</think>" if self.mode == Mode::Think => self.mode = Mode::Answer,
                "<|channel|>" => {
                    self.name.clear();
                    self.mode = Mode::ChannelName;
                }
                "<|end|>" | "<|return|>" if matches!(self.mode, Mode::HarmonyReasoning | Mode::HarmonyAnswer) => self.mode = Mode::Answer,
                // tags that do not apply here are kept as text
                "<|start|>" if self.mode == Mode::Answer => self.mode = Mode::Role,
                "<|start|>" | "<|message|>" | "<|end|>" | "<|return|>" => {}
                other => {
                    if let Some(p) = self.part() {
                        emit(p, other, &mut out);
                    }
                }
            }
        }
        // hold back a tail that could still grow into a tag
        let keep = if last {
            0
        } else {
            (1..=self.pending.len().min(12))
                .rev()
                .find(|&n| {
                    self.pending.is_char_boundary(self.pending.len() - n) && {
                        let tail = &self.pending[self.pending.len() - n..];
                        TAGS.iter().any(|t| t.len() > n && t.starts_with(tail))
                    }
                })
                .unwrap_or(0)
        };
        let cut = self.pending.len() - keep;
        let ready: String = self.pending[..cut].to_string();
        self.pending.drain(..cut);
        if self.mode == Mode::ChannelName {
            self.name.push_str(&ready);
        } else if self.mode == Mode::Role {
        } else if let Some(p) = self.part() {
            emit(p, &ready, &mut out);
        }
        out
    }
}

/// Splits a complete text with the same rules, for stored messages.
pub fn split(text: &str, starts_in_reasoning: bool) -> (String, String) {
    let mut p = if starts_in_reasoning { ReasoningParser::starting_in_reasoning() } else { ReasoningParser::new() };
    let mut reasoning = String::new();
    let mut answer = String::new();
    for (part, s) in p.push(text).into_iter().chain(p.finish()) {
        match part {
            Part::Reasoning => reasoning.push_str(&s),
            Part::Answer => answer.push_str(&s),
        }
    }
    (reasoning, answer)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(chunks: &[&str]) -> (String, String) {
        let mut p = ReasoningParser::new();
        let (mut r, mut a) = (String::new(), String::new());
        for c in chunks {
            for (part, s) in p.push(c) {
                match part {
                    Part::Reasoning => r.push_str(&s),
                    Part::Answer => a.push_str(&s),
                }
            }
        }
        for (part, s) in p.finish() {
            match part {
                Part::Reasoning => r.push_str(&s),
                Part::Answer => a.push_str(&s),
            }
        }
        (r, a)
    }

    #[test]
    fn plain_text_passes_through() {
        assert_eq!(run(&["hello ", "world"]), (String::new(), "hello world".into()));
    }

    #[test]
    fn think_block_is_separated() {
        assert_eq!(run(&["<think>why</think>because"]), ("why".into(), "because".into()));
    }

    #[test]
    fn tags_split_across_chunks() {
        let text = "<think>step one</think>done";
        for cut in 1..text.len() {
            let (a, b) = text.split_at(cut);
            assert_eq!(run(&[a, b]), ("step one".into(), "done".into()), "cut at {cut}");
        }
    }

    #[test]
    fn lone_angle_bracket_is_kept() {
        assert_eq!(run(&["a < b and c <", "d"]), (String::new(), "a < b and c <d".into()));
        assert_eq!(run(&["x <"]), (String::new(), "x <".into()));
    }

    #[test]
    fn unterminated_think_stays_reasoning() {
        assert_eq!(run(&["<think>still going"]), ("still going".into(), String::new()));
    }

    #[test]
    fn harmony_channels() {
        let t = "<|channel|>analysis<|message|>thinking<|end|><|start|>assistant<|channel|>final<|message|>answer<|return|>";
        assert_eq!(run(&[t]), ("thinking".into(), "answer".into()));
        for cut in 1..t.len() {
            if t.is_char_boundary(cut) {
                let (a, b) = t.split_at(cut);
                assert_eq!(run(&[a, b]), ("thinking".into(), "answer".into()), "cut at {cut}");
            }
        }
    }

    #[test]
    fn prompt_opened_think() {
        assert_eq!(split("hmm</think>ok", true), ("hmm".into(), "ok".into()));
    }

    #[test]
    fn multibyte_text_near_a_tag_prefix() {
        assert_eq!(run(&["é<", "think>ß</think>ü"]), ("ß".into(), "éü".into()));
    }
}
