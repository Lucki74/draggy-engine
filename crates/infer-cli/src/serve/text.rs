//! Cuts the model's text at stop strings and splits its reasoning from the answer.

use infer_core::reasoning::Part;

/// The texts around a model's reasoning.
#[derive(Debug, PartialEq, Eq)]
pub struct Marks {
    pub open: &'static str,
    pub end: &'static str,
    /// The words that templates put after `open`, before `end` and after it.
    pub space: [&'static str; 3],
    /// More reasoning can follow the answer, and `end` can turn up without `open`.
    again: bool,
    /// How each message of a reply begins, if a reply can have several.
    pub header: Option<Header>,
}

/// The words that say whom a message is for, such as `<|start|>assistant to=user<|message|>`. The prompt ends after `start`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub start: &'static str,
    /// Before the name.
    pub to: &'static str,
    /// After the name.
    pub end: &'static str,
}

/// No tool has a longer name than this.
const MAX_NAME: usize = 256;

enum Read {
    /// So many bytes are a header.
    Header(usize),
    /// It can still become one.
    More,
    No,
}

impl Header {
    /// Whom an answer is for.
    pub fn user(&self) -> String {
        [self.to, "user", self.end].concat()
    }

    /// A header at the start of `text`. The words before its end are optional.
    fn read(&self, text: &str) -> Read {
        let rest = text.strip_prefix(self.start).unwrap_or(text);
        if self.start.starts_with(rest) || self.to.starts_with(rest) || self.end.starts_with(rest) && rest != self.end {
            return Read::More;
        }
        let name = rest.strip_prefix(self.to).unwrap_or(rest);
        let length = match name.len() == rest.len() {
            true => 0,
            false => name.find(|c: char| c.is_whitespace() || self.end.starts_with(c)).unwrap_or(name.len()),
        };
        match &name[length..] {
            _ if length > MAX_NAME => Read::No,
            end if end.starts_with(self.end) => Read::Header(text.len() - end.len() + self.end.len()),
            end if self.end.starts_with(end) => Read::More,
            _ => Read::No,
        }
    }
}

/// Those of most models come first, so that a template that knows several keeps them.
pub const MARKS: &[Marks] = &[
    Marks { open: "<think>", end: "</think>", space: ["\n", "\n", "\n\n"], again: false, header: None },
    // NemoChonk and other models of Mistral
    Marks { open: "[THINK]", end: "[/THINK]", space: ["", "", ""], again: false, header: None },
    // Gemma 4. It can write an empty block or a single end mark after its answer, which llama.cpp drops as well.
    Marks { open: "<|channel>thought", end: "<channel|>", space: ["\n", "\n", ""], again: true, header: None },
    // Muse Glimmer. Its reasoning is a message of its own.
    Marks {
        open: " to=self<|message|>",
        end: "<|eom|>",
        space: ["", "", "<|start|>assistant to=user<|message|>"],
        again: true,
        header: Some(Header { start: "<|start|>assistant", to: " to=", end: "<|message|>" }),
    },
    // Command R7B and later models of Cohere, which plan their calls there
    Marks { open: "<|START_THINKING|>", end: "<|END_THINKING|>", space: ["", "", ""], again: false, header: None },
];

impl Marks {
    /// The marks that a chat template knows.
    pub fn of(template: &str) -> Option<&'static Marks> {
        let begins = |m: &Marks| m.header.is_none_or(|h| template.contains(&[h.start, m.open].concat()));
        MARKS.iter().find(|m| template.contains(m.end) && begins(m))
    }

    /// Whether a token with this text is a mark or begins one.
    pub fn writes(&self, token: &str) -> bool {
        let begins = |word: &str| token.len() > 1 && word.starts_with(token);
        token == self.end || begins(self.open) || self.header.is_some_and(|h| begins(h.start) || begins(h.end))
    }
}

/// Length of the longest end of `text` that could still grow into `word`.
pub fn partial(text: &str, word: &str) -> usize {
    let start = text.len().saturating_sub(word.len().saturating_sub(1));
    (start..text.len()).filter(|&i| text.is_char_boundary(i)).find(|&i| word.starts_with(&text[i..])).map_or(0, |i| text.len() - i)
}

/// Ends the text at the first stop string, which can arrive in pieces.
pub struct Stops {
    words: Vec<String>,
    held: String,
}

impl Stops {
    pub fn new(words: Vec<String>) -> Stops {
        Stops { words, held: String::new() }
    }

    /// Takes a piece. Returns the text that is safe to show and whether a stop string ended it.
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        self.held.push_str(piece);
        if let Some(at) = self.words.iter().filter_map(|w| self.held.find(w.as_str())).min() {
            self.held.truncate(at);
            return (std::mem::take(&mut self.held), true);
        }
        let keep = self.words.iter().map(|w| partial(&self.held, w)).max().unwrap_or(0);
        let tail = self.held.split_off(self.held.len() - keep);
        (std::mem::replace(&mut self.held, tail), false)
    }

    /// The text held back, once no more follows.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    /// Nothing but white space so far, so a `<think>` can still come.
    Start,
    /// Right after `<think>`, whose line break is not part of the reasoning.
    Opened,
    Reasoning,
    /// Right after `</think>`, whose blank line is not part of the answer.
    Closed,
    /// Before the header of a message.
    Header,
    Answer,
}

/// Splits a reply into reasoning and answer. As in llama-server a `<think>` counts only at the start of the reply, so an
/// answer can write about the tag.
pub struct Split {
    at: At,
    held: String,
    marks: &'static Marks,
    /// Reasoning can still follow the answer.
    again: bool,
    /// Words of the answer that end the reasoning without its end mark. After them comes no more reasoning.
    or: Option<String>,
}

impl Split {
    fn new(at: At, marks: &'static Marks) -> Split {
        Split { at, held: String::new(), marks, again: marks.again, or: None }
    }

    /// For a prompt that ends inside a reasoning block.
    pub fn inside(marks: &'static Marks) -> Split {
        Split::new(At::Reasoning, marks)
    }

    /// For a model that opens the block itself.
    pub fn maybe(marks: &'static Marks) -> Split {
        Split::new(if marks.header.is_some() { At::Header } else { At::Start }, marks)
    }

    /// For a prompt that ends right after a reasoning block.
    pub fn after(marks: &'static Marks) -> Split {
        Split::new(At::Closed, marks)
    }

    /// For a prompt that ends inside the answer.
    pub fn answer(marks: &'static Marks) -> Split {
        Split::new(At::Answer, marks)
    }

    /// Everything is the answer.
    pub fn off() -> Split {
        Split { again: false, ..Split::new(At::Answer, &MARKS[0]) }
    }

    pub fn marks(&self) -> &'static Marks {
        self.marks
    }

    /// For a reply of a fixed form, whose answer may hold any text.
    pub fn only_once(&mut self) {
        self.again = false;
    }

    /// Lets `words` end the reasoning too. They belong to the answer.
    pub fn also_ends_at(&mut self, words: Option<String>) {
        self.or = words;
    }

    pub fn is_reasoning(&self) -> bool {
        matches!(self.at, At::Opened | At::Reasoning)
    }

    /// Whether a reasoning block can still open.
    pub fn may_open(&self) -> bool {
        matches!(self.at, At::Start | At::Header)
    }

    pub fn push(&mut self, piece: &str) -> Vec<(Part, String)> {
        self.held.push_str(piece);
        self.drain(false)
    }

    /// The text held back, once no more follows.
    pub fn finish(&mut self) -> Vec<(Part, String)> {
        self.drain(true)
    }

    fn drain(&mut self, last: bool) -> Vec<(Part, String)> {
        let mut out = Vec::new();
        let mut emit = |part, text: String| {
            if !text.is_empty() {
                out.push((part, text));
            }
        };
        loop {
            match self.at {
                At::Start => {
                    let text = self.held.trim_start();
                    if let Some(rest) = text.strip_prefix(self.marks.open) {
                        self.held = rest.to_string();
                        self.at = At::Opened;
                    } else if self.marks.open.starts_with(text) && !last {
                        break;
                    } else {
                        self.at = At::Answer;
                    }
                }
                At::Opened | At::Closed => {
                    self.held = self.held.trim_start_matches(['\n', '\r']).to_string();
                    if self.held.is_empty() {
                        break;
                    }
                    self.at = match self.at {
                        At::Opened => At::Reasoning,
                        _ if self.marks.header.is_some() => At::Header,
                        _ => At::Answer,
                    };
                }
                At::Header => {
                    let read = self.marks.header.map_or(Read::No, |h| h.read(&self.held));
                    match read {
                        Read::More if !last => break,
                        Read::Header(length) => {
                            let header: String = self.held.drain(..length).collect();
                            self.at = if header.ends_with(self.marks.open) { At::Opened } else { At::Answer };
                        }
                        _ => self.at = At::Answer,
                    }
                }
                At::Reasoning => {
                    let (end, or) = (self.held.find(self.marks.end), self.or.as_ref().and_then(|or| self.held.find(or)));
                    if let Some(i) = or.filter(|i| end.is_none_or(|end| *i < end)) {
                        let rest = self.held.split_off(i);
                        emit(Part::Reasoning, std::mem::replace(&mut self.held, rest));
                        self.at = At::Answer;
                        self.again = false;
                        continue;
                    }
                    if let Some(i) = end {
                        let rest = self.held.split_off(i + self.marks.end.len());
                        self.held.truncate(i);
                        emit(Part::Reasoning, std::mem::replace(&mut self.held, rest));
                        self.at = At::Closed;
                        continue;
                    }
                    let held = |word| partial(&self.held, word);
                    let keep = if last { 0 } else { held(self.marks.end).max(self.or.as_deref().map_or(0, held)) };
                    let tail = self.held.split_off(self.held.len() - keep);
                    emit(Part::Reasoning, std::mem::replace(&mut self.held, tail));
                    break;
                }
                At::Answer if self.again => {
                    let find = |word: &str| self.held.find(word).map(|i| (i, word.len()));
                    let (open, end, or) = (find(self.marks.open), find(self.marks.end), self.or.as_deref().and_then(find));
                    let Some((i, len)) = [open, end, or].into_iter().flatten().min() else {
                        let held = |word| partial(&self.held, word);
                        let keep = held(self.marks.open).max(held(self.marks.end)).max(self.or.as_deref().map_or(0, held));
                        let tail = self.held.split_off(self.held.len() - if last { 0 } else { keep });
                        emit(Part::Answer, std::mem::replace(&mut self.held, tail));
                        break;
                    };
                    let rest = self.held.split_off(i);
                    emit(Part::Answer, std::mem::replace(&mut self.held, rest));
                    if or == Some((i, len)) {
                        self.again = false;
                        continue;
                    }
                    self.held.drain(..len);
                    if open == Some((i, len)) {
                        self.at = At::Opened;
                    } else if self.marks.header.is_some() {
                        self.at = At::Header;
                    }
                }
                At::Answer => {
                    emit(Part::Answer, std::mem::take(&mut self.held));
                    break;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every way to cut `text` in two has to give the same split.
    fn split(new: impl Fn() -> Split, text: &str) -> (String, String) {
        let run = |pieces: &[&str]| {
            let mut s = new();
            let mut out = (String::new(), String::new());
            for (part, t) in pieces.iter().flat_map(|p| s.push(p)).collect::<Vec<_>>().into_iter().chain(s.finish()) {
                if part == Part::Reasoning { &mut out.0 } else { &mut out.1 }.push_str(&t);
            }
            out
        };
        let whole = run(&[text]);
        for cut in (0..text.len()).filter(|&i| text.is_char_boundary(i)) {
            assert_eq!(run(&[&text[..cut], &text[cut..]]), whole, "cut at {cut}");
        }
        whole
    }

    fn pair(a: &str, b: &str) -> (String, String) {
        (a.into(), b.into())
    }

    #[test]
    fn splits_as_llama_server_does() {
        let (maybe, inside, after) = (|| Split::maybe(&MARKS[0]), || Split::inside(&MARKS[0]), || Split::after(&MARKS[0]));
        assert_eq!(split(maybe, "<think>\nabc\n</think>\n\nhi"), pair("abc\n", "hi"));
        assert_eq!(split(maybe, "<think> abc </think> hi "), pair(" abc ", " hi "));
        assert_eq!(split(maybe, "\n<think>abc</think>hi"), pair("abc", "hi"));
        assert_eq!(split(maybe, "x <think>abc</think> hi"), pair("", "x <think>abc</think> hi"));
        assert_eq!(split(maybe, "<think>abc"), pair("abc", ""));
        assert_eq!(split(inside, "\nabc</think>é</think>"), pair("\nabc", "é</think>"));
        assert_eq!(split(inside, "a < b </thi"), pair("a < b </thi", ""));
        assert_eq!(split(after, "\n\nhi\n"), pair("", "hi\n"));
        assert_eq!(split(after, "\n"), pair("", ""));
        assert_eq!(split(Split::off, "\nhi"), pair("", "\nhi"));
        assert_eq!(split(Split::off, "<think>abc</think>\n\nhi"), pair("", "<think>abc</think>\n\nhi"));
    }

    #[test]
    fn a_call_can_end_the_reasoning() {
        let new = || {
            let mut s = Split::inside(&MARKS[0]);
            s.also_ends_at(Some("<tool_call>".into()));
            s
        };
        assert_eq!(split(new, "a <tool\n<tool_call>\n</think>"), pair("a <tool\n", "<tool_call>\n</think>"));
        assert_eq!(split(new, "a</think>\n<tool_call>"), pair("a", "<tool_call>"));
        assert_eq!(split(new, "a <tool"), pair("a <tool", ""));
        assert_eq!(split(|| Split::inside(&MARKS[0]), "a <tool_call>"), pair("a <tool_call>", ""));
    }

    #[test]
    fn a_reply_that_only_looks_like_a_tag_is_kept() {
        let maybe = || Split::maybe(&MARKS[0]);
        assert_eq!(split(maybe, "\n <thin"), pair("", "\n <thin"));
        assert_eq!(split(maybe, "\nhello"), pair("", "\nhello"));
    }

    #[test]
    fn a_template_shows_the_marks() {
        assert_eq!(Marks::of("{{ '[THINK]' + r + '[/THINK]' }}").unwrap().open, "[THINK]");
        assert_eq!(Marks::of("{% for part in text.split('<channel|>') %}").unwrap().open, "<|channel>thought");
        assert_eq!(Marks::of("<think></think> <channel|> [/THINK]").unwrap().open, "<think>");
        assert_eq!(Marks::of("{{ m.content }} <|channel|>"), None);
        let gemma = &MARKS[2];
        assert!(gemma.writes("<|channel>") && gemma.writes("<channel|>") && !gemma.writes("<") && !gemma.writes("thought"));
    }

    #[test]
    fn mistral_and_gemma_mark_their_reasoning_too() {
        let mistral = || Split::maybe(&MARKS[1]);
        assert_eq!(split(mistral, "[THINK]a [x] </think>[/THINK]hi [THINK]"), pair("a [x] </think>", "hi [THINK]"));
        assert_eq!(split(mistral, "[THINK]never closed [/THIN"), pair("never closed [/THIN", ""));
        assert_eq!(split(mistral, "[THIN air]"), pair("", "[THIN air]"));
        let gemma = || Split::maybe(&MARKS[2]);
        assert_eq!(split(gemma, "<|channel>thought\na < b\n<channel|>hi"), pair("a < b\n", "hi"));
        assert_eq!(split(gemma, "<|channel>thought\nnever closed"), pair("never closed", ""));
        // An empty block, one after the answer, and an end without a start.
        assert_eq!(split(gemma, "<|channel>thought\n<channel|>hi<|channel>thought\n<channel|>"), pair("", "hi"));
        assert_eq!(split(gemma, "hi<channel|> you <|chan"), pair("", "hi you <|chan"));
        assert_eq!(split(|| Split::inside(&MARKS[2]), "a<channel|>b"), pair("a", "b"));
    }

    #[test]
    fn a_plan_before_a_call_is_reasoning() {
        let marks = Marks::of("<|START_THINKING|>{{ message.tool_plan }}<|END_THINKING|>").unwrap();
        let call = "<|START_ACTION|>[]<|END_ACTION|>";
        let reply = format!("<|START_THINKING|>I look <|here|>.<|END_THINKING|>{call}");
        assert_eq!(split(|| Split::maybe(marks), &reply), pair("I look <|here|>.", call));
        assert_eq!(split(|| Split::maybe(marks), call), pair("", call));
        assert_eq!(split(|| Split::inside(marks), &format!("I look.<|END_THINKING|>{call}")), pair("I look.", call));
    }

    #[test]
    fn a_reply_can_be_several_messages() {
        let muse = || Split::maybe(&MARKS[3]);
        let all = " to=self<|message|>a < b<|eom|><|start|>assistant to=commentary<|message|>Wait. <|eom|><|start|>assistant to=user<|message|>hi to=you";
        assert_eq!(split(muse, all), pair("a < b", "Wait. hi to=you"));
        assert_eq!(split(muse, " to=user<|message|> to=self\nhi"), pair("", " to=self\nhi"));
        assert_eq!(split(muse, "<|message|>hi"), pair("", "hi"));
        assert_eq!(split(muse, " to=self<|message|>a<|eom|><|start|>assistant to=self<|message|>b"), pair("ab", ""));
        assert_eq!(
            split(muse, " to=read_file<|message|><x>1</x><|eom|><|start|>assistant to=ls<|message|><x>2</x>"),
            pair("", "<x>1</x><x>2</x>")
        );
        // What only looks like a header is kept.
        for text in ["hi", " to=a b<|message|>", " to=", " to=user<|mess", "<|start|>user"] {
            assert_eq!(split(muse, text), pair("", text));
        }
        let long = format!(" to={}<|message|>", "x".repeat(MAX_NAME + 1));
        assert_eq!(split(muse, &long), pair("", &long));
        assert_eq!(split(|| Split::inside(&MARKS[3]), "a<|eom|><|start|>assistant to=user<|message|>b"), pair("a", "b"));
        assert_eq!(Marks::of("'<|start|>assistant to=self<|message|>' '<|eom|>'"), Some(&MARKS[3]));
        assert_eq!(Marks::of("'<|start|>assistant<|message|>' '<|eom|>'"), None);
        let shown = ["<|start|>", "<|message|>", "<|eom|>"].map(|t| MARKS[3].writes(t));
        assert!(shown == [true; 3] && !MARKS[3].writes("<|eot|>") && !MARKS[2].writes("<|message|>"));
    }

    /// The text of a call can hold the marks, for example when it writes a file about them.
    #[test]
    fn what_follows_a_call_is_no_reasoning() {
        let new = || {
            let mut s = Split::maybe(&MARKS[2]);
            s.also_ends_at(Some("<|tool_call>".into()));
            s
        };
        let call = "<|tool_call>x<channel|><|channel>thought y";
        assert_eq!(split(new, &format!("hi {call}")), pair("", &format!("hi {call}")));
        assert_eq!(split(new, &format!("<|channel>thought\na {call}")), pair("a ", call));
        let fixed = || {
            let mut s = Split::maybe(&MARKS[2]);
            s.only_once();
            s
        };
        assert_eq!(split(fixed, "<|channel>thought\na<channel|>b<channel|>"), pair("a", "b<channel|>"));
    }

    #[test]
    fn stops_across_pieces() {
        let mut s = Stops::new(vec!["lo t".into(), "zz".into()]);
        assert_eq!(s.push("hel"), ("he".into(), false));
        assert_eq!(s.push("lo"), ("l".into(), false));
        assert_eq!(s.push(" there"), (String::new(), true));
        let mut s = Stops::new(vec!["ab".into()]);
        assert_eq!(s.push("éa"), ("é".into(), false));
        assert_eq!(s.finish(), "a");
    }

    #[test]
    fn the_earliest_stop_wins() {
        let mut s = Stops::new(vec!["d".into(), "b".into()]);
        assert_eq!(s.push("abcd"), ("a".into(), true));
    }
}
