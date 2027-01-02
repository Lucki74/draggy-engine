//! How a model writes tool calls. Common formats are listed here. Any other one is read from the chat template, which gets
//! calls with known names and values to write down.

use super::text::{Header, Marks, MARKS};
use super::tools::inside;
use infer_core::schema::{literal, Notation};
use serde_json::{json, Map, Value};
use std::borrow::Cow;

/// Renders the template of a model with these variables. None if it cannot take them.
pub type Render<'a> = &'a dyn Fn(Value) -> Option<String>;

type Text = Cow<'static, str>;

/// Stands for the id of a call in the texts of a format.
pub const ID: char = '\0';
const ID_LENGTH: usize = 64;

#[derive(Debug, Clone, PartialEq)]
pub struct Format {
    /// Begins a call.
    pub open: Text,
    /// Whether the call has to be the whole reply.
    pub alone: bool,
    /// Whether the call also ends reasoning that is still open.
    pub ends_reasoning: bool,
    /// Whether a message can hold several calls, unless the client says something else.
    pub several: bool,
    pub body: Body,
}

// There is one per model, and a box could not be part of a constant.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum Body {
    /// One JSON object with the name and the arguments, and white space wherever JSON takes it.
    Json {
        /// Between `open` and the tool's name.
        before_name: &'static [&'static str],
        arguments: &'static str,
        close: &'static str,
    },
    Exact(Exact),
}

/// The texts of a call, which stand there exactly so.
#[derive(Debug, Clone, PartialEq)]
pub struct Exact {
    /// Between the opening words and the name.
    pub before: Text,
    /// Between the name and the arguments.
    pub after: Text,
    /// How each argument is written. Without this they are one object.
    pub tags: Option<Tags>,
    /// How that object is written.
    pub notation: Notation,
    /// From the arguments of the last call on.
    pub end: Text,
    /// From the arguments of a call to the name of the next one. Without this each call opens anew.
    pub again: Option<Text>,
}

/// The texts around the name and the value of an argument. A text value can have other ones than the rest.
#[derive(Debug, Clone, PartialEq)]
pub struct Tags {
    pub before: Text,
    pub text_open: Text,
    pub text_end: Text,
    pub other_open: Text,
    pub other_end: Text,
    pub between: Text,
    /// Values are written as in Python, so texts have quotes.
    pub python: bool,
    /// Stands before and after a text with characters that could end it, such as `<![CDATA[` and `]]>`.
    pub wrap: Option<(Text, Text)>,
}

impl Tags {
    /// The text after an argument's name, whatever its value is.
    pub fn name_end(&self) -> &str {
        &self.text_open[..common(&self.text_open, &self.other_open)]
    }

    fn texts(&self) -> Vec<&str> {
        let mut all = vec![&*self.before, &self.text_open, &self.text_end, &self.other_open, &self.other_end, &self.between];
        all.extend(self.wrap.iter().flat_map(|(open, end)| [&**open, end]));
        all
    }

    /// Whether nothing but the value shows what it is.
    pub fn alike(&self) -> bool {
        !self.python && self.text_open == self.other_open && self.text_end == self.other_end
    }
}

const fn text(s: &'static str) -> Text {
    Cow::Borrowed(s)
}

/// Formats, each with the words of a chat template that ask for it and with a token that the model has to have too, where
/// those words are not enough.
const FORMATS: &[(&[&str], Option<&str>, Format)] = &[
    // Qwen 2.5, Qwen 3, Hermes
    (
        &[r#"{"name": <function-name>, "arguments": <args-"#],
        None,
        Format {
            open: text("<tool_call>"),
            alone: false,
            ends_reasoning: false,
            several: false,
            body: Body::Json { before_name: &["{", "\"name\"", ":"], arguments: "\"arguments\"", close: "</tool_call>" },
        },
    ),
    // Qwen 3.5, Qwen 4, Qwen 3 Coder, Nemotron 3, LFM3. Qwen 3.5 sometimes begins a call without `</think>` before it.
    (
        &["<tool_call>\n<function=", "<parameter="],
        None,
        Format {
            open: text("<tool_call>"),
            alone: false,
            ends_reasoning: true,
            several: false,
            body: Body::Exact(Exact {
                before: text("\n<function="),
                after: text(">\n"),
                tags: Some(Tags {
                    before: text("<parameter="),
                    text_open: text(">\n"),
                    text_end: text("\n</parameter>\n"),
                    other_open: text(">\n"),
                    other_end: text("\n</parameter>\n"),
                    between: text(""),
                    python: false,
                    wrap: None,
                }),
                notation: Notation::Json,
                end: text("</function>\n</tool_call>"),
                again: None,
            }),
        },
    ),
    // LFM2 and LFM2.5, whose templates don't all write calls themselves
    (
        &["List of tools: "],
        Some("<|tool_call_start|>"),
        Format {
            open: text("<|tool_call_start|>"),
            alone: false,
            ends_reasoning: false,
            several: true,
            body: Body::Exact(Exact {
                before: text("["),
                after: text("("),
                tags: Some(Tags {
                    before: text(""),
                    text_open: text("="),
                    text_end: text(""),
                    other_open: text("="),
                    other_end: text(""),
                    between: text(", "),
                    python: true,
                    wrap: None,
                }),
                notation: Notation::Json,
                end: text(")]<|tool_call_end|>"),
                again: Some(text("), ")),
            }),
        },
    ),
    // Llama 3.1 and later
    (
        &[r#"{"name": function name, "parameters": dictionary"#],
        None,
        Format {
            open: text("{\"name\":"),
            alone: true,
            ends_reasoning: false,
            several: false,
            body: Body::Json { before_name: &[], arguments: "\"parameters\"", close: "" },
        },
    ),
    // Gemma 4 and models made from it. It sometimes begins a call without ending its reasoning, as llama.cpp says too.
    (
        &["<|tool_call>call:", Notation::GEMMA_QUOTE],
        None,
        Format {
            open: text("<|tool_call>"),
            alone: false,
            ends_reasoning: true,
            several: true,
            body: Body::Exact(Exact {
                before: text("call:"),
                after: text(""),
                tags: None,
                notation: Notation::Gemma,
                end: text("<tool_call|>"),
                again: None,
            }),
        },
    ),
    // NemoChonk, Ministral 3. A call can end the reasoning here too. Older Mistral models write an id before `[ARGS]`.
    (
        &["[SYSTEM_PROMPT]", "[TOOL_CALLS]", "name + '[ARGS]'"],
        None,
        Format {
            open: text("[TOOL_CALLS]"),
            alone: false,
            ends_reasoning: true,
            several: true,
            body: Body::Exact(Exact {
                before: text(""),
                after: text("[ARGS]"),
                tags: None,
                notation: Notation::Json,
                end: text(""),
                again: None,
            }),
        },
    ),
];

impl Format {
    /// The listed format that a template asks for. `tokens` are those of the model.
    pub fn listed(template: &str, tokens: &[String]) -> Option<Format> {
        let template = template.replace("\\\"", "\"").replace("\\n", "\n");
        let known = |token: &Option<&str>| token.is_none_or(|token| tokens.iter().any(|t| t == token));
        let asked = FORMATS.iter().find(|(asks, token, _)| asks.iter().all(|words| template.contains(words)) && known(token));
        asked.map(|(.., format)| format.clone())
    }

    /// The format of a model. `ends` are the texts that end a reply. None if nobody can tell how it writes a call.
    pub fn of(template: &str, render: Render, ends: &[&str], tokens: &[String]) -> Option<Format> {
        let Some(mut format) = Format::listed(template, tokens) else {
            return derived(render, ends, Marks::of(template).and_then(|m| m.header));
        };
        format.several |= writes_several(render);
        Some(format)
    }

    pub fn exact(&self) -> Option<&Exact> {
        match &self.body {
            Body::Exact(e) => Some(e),
            Body::Json { .. } => None,
        }
    }

    pub fn tags(&self) -> Option<&Tags> {
        self.exact()?.tags.as_ref()
    }

    pub fn notation(&self) -> Notation {
        self.exact().map_or(Notation::Json, |e| e.notation)
    }

    /// A tool's name as it stands in a call.
    pub fn written(&self, name: &str) -> String {
        let quoted = self.exact().is_some_and(|e| if e.before.is_empty() { &self.open } else { &e.before }.ends_with("\": \""));
        if quoted {
            inside(name)
        } else {
            name.to_string()
        }
    }

    /// Whether a token with this text is part of how a call is written.
    pub fn writes(&self, token: &str) -> bool {
        let within = |texts: &[&str]| texts.iter().any(|t| t.contains(token));
        if token.is_empty() {
            return false;
        }
        within(&[&self.open])
            || match &self.body {
                Body::Json { close, .. } => within(&[close]),
                Body::Exact(e) => {
                    within(&[&e.before, &e.after, &e.end, e.again.as_deref().unwrap_or("")])
                        || e.notation == Notation::Gemma && within(&[Notation::GEMMA_QUOTE])
                        || e.tags.as_ref().is_some_and(|t| within(&t.texts()))
                }
            }
    }
}

/// A text of a format as part of a grammar rule.
pub fn rule(text: &str) -> String {
    let parts: Vec<String> = text.split(ID).map(literal).collect();
    parts.join(&format!(" [A-Za-z0-9_-]{{1,{ID_LENGTH}}} "))
}

#[derive(Debug, PartialEq)]
pub enum Next<'a> {
    /// The text was there, and this follows.
    Found(&'a str),
    /// It can still come.
    More,
    No,
}

/// Looks for a text of a format at the start of `held`.
pub fn next<'a>(held: &'a str, text: &str) -> Next<'a> {
    let mut rest = held;
    for (i, part) in text.split(ID).enumerate() {
        if i > 0 {
            rest = rest.trim_start_matches(|c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'));
            if rest.is_empty() {
                return Next::More;
            }
        }
        match rest.strip_prefix(part) {
            Some(after) => rest = after,
            None if part.starts_with(rest) => return Next::More,
            None => return Next::No,
        }
    }
    Next::Found(rest)
}

const USER: &str = "Zebra?";
const ANSWER: &str = "Yak";
const TOOLS: [&str; 2] = ["quokka_one", "wombat_two"];
/// Some templates take only ids of nine letters and digits.
const IDS: [&str; 2] = ["a7Q9x2K4m", "b8R3y5L6n"];
const KEYS: [&str; 3] = ["firstkey", "secondkey", "thirdkey"];
const NUMBER: &str = "70075";
/// A text that some templates write in a special way.
const ODD: &str = "Yak <&>\nZebu";
/// The words around a call are short. A longer text belongs to something else.
const MAX_TEXT: usize = 200;

fn values(count: usize) -> Map<String, Value> {
    let all = [json!("Vulture"), json!(70075), json!("Xerus")];
    KEYS.iter().map(|k| k.to_string()).zip(all).take(count).collect()
}

/// Lets a template write one message of the assistant.
struct Writer<'a> {
    render: Render<'a>,
}

impl Writer<'_> {
    fn write(&self, answer: Option<Value>) -> Option<String> {
        let parameters = json!({ "type": "object", "properties": {
            "firstkey": { "type": "string", "description": "a" },
            "secondkey": { "type": "integer", "description": "b" },
            "thirdkey": { "type": "string", "description": "c" },
        }, "required": [] });
        let tool = |name| json!({ "type": "function", "function": { "name": name, "description": "d", "parameters": parameters } });
        let ask = answer.is_none();
        let messages: Vec<Value> = std::iter::once(json!({ "role": "user", "content": USER })).chain(answer).collect();
        let vars = json!({ "messages": messages, "tools": TOOLS.map(tool), "add_generation_prompt": ask, "enable_thinking": false });
        (self.render)(vars)
    }

    fn calls(&self, arguments: &[Map<String, Value>]) -> Option<String> {
        let call = |(i, a): (usize, &Map<String, Value>)| json!({ "id": IDS[i], "type": "function", "function": { "name": TOOLS[i], "arguments": a } });
        let calls: Vec<Value> = arguments.iter().enumerate().map(call).collect();
        self.write(Some(json!({ "role": "assistant", "content": "", "tool_calls": calls })))
    }
}

/// Whether a template writes more than the first call of a message.
fn writes_several(render: Render) -> bool {
    // The list of tools names the second one too.
    let named = |calls: &[_]| Writer { render }.calls(calls).map(|text| text.matches(TOOLS[1]).count());
    named(&[values(1), values(1)]).is_some_and(|both| both > named(&[values(1)]).unwrap_or(0))
}

/// Length of what two texts have in common at their start.
fn common(a: &str, b: &str) -> usize {
    a.char_indices().zip(b.chars()).find(|((_, a), b)| a != b).map_or(a.len().min(b.len()), |((i, _), _)| i)
}

/// Length of what two texts have in common at their end.
fn common_end(a: &str, b: &str) -> usize {
    a.chars().rev().zip(b.chars().rev()).take_while(|(a, b)| a == b).map(|(a, _)| a.len_utf8()).sum()
}

/// The two texts between and after which `word` stands, if it is there once.
fn around<'a>(text: &'a str, word: &str) -> Option<(&'a str, &'a str)> {
    text.split_once(word).filter(|(_, rest)| !rest.contains(word))
}

fn derived(render: Render, ends: &[&str], header: Option<Header>) -> Option<Format> {
    let w = Writer { render };
    let one = w.calls(&[values(3)])?;
    let asked = w.write(None)?;
    let said = w.write(Some(json!({ "role": "assistant", "content": ANSWER })))?;
    let (_, tail) = said.rsplit_once(ANSWER)?;
    // What the model itself writes: from the prompt for its reply to the end of the turn.
    let reply = |full: &str| -> Option<String> {
        let asked_for = full.rfind(USER)?;
        // A header can say the name too, and that is not part of the call.
        let named = header.map(|h| [h.to, TOOLS[0], h.end].concat());
        let named = named.and_then(|named| Some(asked_for + full[asked_for..].find(&named)? + named.len()));
        let from = named.unwrap_or(asked_for);
        let name = from + full[from..].find(TOOLS[0])?;
        let mut start = if full.starts_with(&asked) { asked.len() } else { common(full, &said) };
        // Two marks can begin alike.
        if let Some(mark) = full[..start.min(name)].rfind(['<', '[']).filter(|i| !full[*i..start.min(name)].contains(['>', ']'])) {
            start = mark;
        }
        let start = start.max(from);
        let head = full.get(start..name)?;
        let start = start + MARKS.iter().filter_map(|m| Some(head.rfind(m.end)? + m.end.len())).max().unwrap_or(0);
        let mut text = &full[start..];
        for end in ends.iter().filter(|e| !e.is_empty()) {
            text = text.find(end).map_or(text, |i| &text[..i]);
        }
        let text = text.strip_suffix(tail).filter(|_| !tail.is_empty()).unwrap_or(text);
        let text = IDS.iter().fold(text.trim_start().to_string(), |text, id| text.replace(id, &ID.to_string()));
        // Command R7B's template numbers all calls of a chat instead, so this reply can begin with any number.
        Some(["0", "1"].iter().fold(text, |text, n| text.replace(&format!("_id\": \"{n}\""), &format!("_id\": \"{ID}\""))))
    };
    let one = reply(&one)?;
    let (before, rest) = around(&one, TOOLS[0])?;
    let (after, tags, end) = match object(rest) {
        Some((start, stop)) => (rest[..start].to_string(), None, rest[stop..].to_string()),
        None => {
            let fewer = reply(&w.calls(&[values(2)])?)?;
            let (after, mut tags, end) = tagged(rest, around(&fewer, TOOLS[0])?.1)?;
            let odd = Map::from_iter([(KEYS[0].to_string(), json!(ODD))]);
            tags.wrap = w.calls(&[odd]).and_then(|full| wrap(&reply(&full)?, &tags));
            (after, Some(tags), end)
        }
    };
    // The name would have nothing to end it.
    if after.is_empty() {
        return None;
    }
    let arguments = rest.strip_prefix(after.as_str())?.strip_suffix(end.as_str())?;
    // Some templates refuse a second call or leave it out.
    let both = w.calls(&[values(3), values(3)]).and_then(|full| reply(&full));
    let again = both.and_then(|both| {
        let first = format!("{before}{}{after}{arguments}", TOOLS[0]);
        let last = format!("{}{after}{arguments}{end}", TOOLS[1]);
        let again = both.strip_prefix(&first)?.strip_suffix(&last)?;
        Some(Text::from(again.to_string())).filter(|t| !t.is_empty() && !t.contains(TOOLS[1]))
    });
    // With headers each call is a message of its own.
    let several = again.is_some() || header.is_some() && writes_several(render);
    let (open, alone) = opening(before)?;
    // It would turn up in ordinary answers too.
    if said[said.rfind(USER)?..].contains(&open) {
        return None;
    }
    // The line break after the last call belongs to the message.
    let end = end.trim_end().to_string();
    let mut texts = vec![before, &after, &end, again.as_deref().unwrap_or("")];
    texts.extend(tags.iter().flat_map(Tags::texts));
    if texts.iter().any(|t| t.len() > MAX_TEXT) {
        return None;
    }
    let before = before[open.len()..].to_string().into();
    let body = Body::Exact(Exact { before, after: after.into(), tags, notation: Notation::Json, end: end.into(), again: again.clone() });
    Some(Format { open: open.into(), alone, ends_reasoning: false, several, body })
}

/// What stands around [`ODD`] beside the usual words.
fn wrap(call: &str, tags: &Tags) -> Option<(Text, Text)> {
    let (before, after) = around(call, ODD)?;
    let (_, open) = before.rsplit_once(&*tags.text_open).filter(|_| !tags.python)?;
    let (end, _) = after.split_once(&*tags.text_end)?;
    // Its first character has to tell it from a text that stands there as it is.
    let known = !end.is_empty() && open.chars().next().is_some_and(|c| tags.text_end.starts_with(c));
    known.then(|| (open.to_string().into(), end.to_string().into()))
}

/// The words at the start of a call that show that it is one, and whether they can stand in any answer.
fn opening(before: &str) -> Option<(String, bool)> {
    let whole = before.trim_end();
    let mark = |end| whole.find(end).map(|i| &whole[..=i]);
    let alone = whole.starts_with(['{', '[']) && whole.contains('"');
    let open = match whole.chars().next()? {
        '<' => mark('>').unwrap_or(whole),
        '[' if mark(']').is_some_and(|m| m[1..m.len() - 1].chars().all(|c| c.is_ascii_uppercase() || c == '_')) => mark(']')?,
        // The space after it is up to the model.
        _ if alone => mark(':').unwrap_or(whole),
        // A plain word can begin any answer.
        _ => return None,
    };
    let is_mark = open.starts_with('[') && open.ends_with(']');
    Some((open.to_string(), alone && !is_mark)).filter(|(open, _)| !open.contains(ID) && open.len() > 1)
}

/// Where the JSON object with the arguments stands.
fn object(rest: &str) -> Option<(usize, usize)> {
    let expected = Value::Object(values(3));
    rest.match_indices('{').find_map(|(start, _)| {
        let mut read = serde_json::Deserializer::from_str(&rest[start..]).into_iter::<Value>();
        let found = read.next()?.ok()?;
        (found == expected).then(|| (start, start + read.byte_offset()))
    })
}

/// How arguments with a name for each are written, with the texts between the tool's name and the first of them and after
/// the last. `rest` has a text, a number and a text, and `fewer` ends with the number.
fn tagged(rest: &str, fewer: &str) -> Option<(String, Tags, String)> {
    let (after, first) = around(rest, KEYS[0])?;
    let (text_open, first) = around(first, "Vulture")?;
    let (text_next, second) = around(first, KEYS[1])?;
    let (other_open, second) = around(second, NUMBER)?;
    let (other_next, third) = around(second, KEYS[2])?;
    let text_last = third.strip_prefix(text_open)?.strip_prefix("Xerus")?;
    let (_, other_last) = around(fewer, NUMBER)?;
    // What follows a value of a kind in any case belongs to it.
    let (mut text_end, other_end) = (common(text_next, text_last), common(other_next, other_last));
    let (next, last) = (&text_next[text_end..], &text_last[text_end..]);
    if (next, last) != (&other_next[other_end..], &other_last[other_end..]) {
        return None;
    }
    let before = &after[after.len() - common_end(after, next)..];
    let between = &next[..next.len() - before.len()];
    let quote = text_open.chars().last().filter(|q| ['"', '\''].contains(q) && text_next.starts_with(*q));
    let mut open = text_open;
    let python = quote.is_some();
    if python {
        // The quote can stand only between the values, and then nothing ends the last text.
        (open, text_end) = (&text_open[..text_open.len() - 1], text_end.checked_sub(1)?);
        if (open, &text_next[1..=text_end]) != (other_open, &other_next[..other_end]) {
            return None;
        }
    }
    let text_end = if python { &text_next[1..=text_end] } else { &text_next[..text_end] };
    // A text without quotes needs something to end it, and a name something to end that.
    if !python && text_end.is_empty() || common(open, other_open) == 0 || [before, between, last].concat().is_empty() {
        return None;
    }
    let own = |s: &str| Text::from(s.to_string());
    let tags = Tags {
        before: own(before),
        text_open: own(open),
        text_end: own(text_end),
        other_open: own(other_open),
        other_end: own(&other_next[..other_end]),
        between: own(between),
        python,
        wrap: None,
    };
    Some((after[..after.len() - before.len()].to_string(), tags, last.to_string()))
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::serve::text::Split;
    use crate::serve::tools::{Choice, Out, Reader, Tool};
    use infer_core::grammar::{Matcher, Meter};
    use infer_core::template::ChatTemplate;
    use minijinja::value::{Serde, Value as Var};
    use std::sync::Arc;

    /// A template that writes a call with these pieces of Jinja around the name and the arguments.
    fn template(before: &str, call: &str, between: &str, after: &str) -> String {
        format!(
            "{{%- if tools %}}Tools: {{{{ tools | tojson }}}}\n{{% endif %}}{{%- for m in messages %}}<|{{{{ m.role }}}}|>{{{{ m.content }}}}{{%- if m.tool_calls %}}{before}{{%- for c in m.tool_calls %}}{{%- set f = c.function %}}{call}{{%- if not loop.last %}}{between}{{%- endif %}}{{%- endfor %}}{after}{{%- endif %}}<|end|>\n{{% endfor %}}{{%- if add_generation_prompt %}}<|assistant|>{{%- endif %}}"
        )
    }

    fn named(open: &str, value: &str, between: &str) -> String {
        format!("{{%- for k, v in f.arguments.items() %}}{open}{{{{ k }}}}{value}{{%- if not loop.last %}}{between}{{%- endif %}}{{%- endfor %}}")
    }

    fn templates() -> Vec<(&'static str, String)> {
        let either = "{%- if v is string %}{{ v }}{%- else %}{{ v | tojson }}{%- endif %}";
        let own = |text: &str, other: &str| format!("{{%- if v is string %}}{text}{{%- else %}}{other}{{%- endif %}}");
        let quoted = own(
            "='{{ v | replace(\"\\\\\", \"\\\\\\\\\") | replace(\"'\", \"\\\\'\") | replace(\"\\n\", \"\\\\n\") }}'",
            "={{ v | tojson }}",
        );
        vec![
            (
                "name and JSON after a mark",
                template("", "[TOOL_CALLS]{{ f.name }}[CALL_ID]{{ c.id }}[ARGS]{{ f.arguments | tojson }}", "", ""),
            ),
            (
                "a list of JSON objects",
                template(
                    "[TOOL_CALLS][",
                    "{\"name\": \"{{ f.name }}\", \"arguments\": {{ f.arguments | tojson }}, \"id\": \"{{ c.id }}\"}",
                    ", ",
                    "]",
                ),
            ),
            ("bare JSON", template("", "{\"name\": \"{{ f.name }}\", \"input\": {{ f.arguments | tojson }}}", "\n", "")),
            (
                "tags for keys and values",
                template(
                    "",
                    &format!(
                        "\n<tool_call>{{{{ f.name }}}}{}\n</tool_call>",
                        named("\n<arg_key>", &format!("</arg_key>\n<arg_value>{either}</arg_value>"), "")
                    ),
                    "",
                    "{{ '\n' }}",
                ),
            ),
            (
                "tags with a wrapper for some texts",
                template(
                    "",
                    &format!(
                        "<call name=\"{{{{ f.name }}}}\">{}</call>",
                        named(
                            "<value name=\"",
                            "\">{%- if v is string and ('<' in v or '\n' in v) %}<![CDATA[{{ v }}]]>{%- elif v is string %}{{ v }}{%- else %}{{ v | tojson }}{%- endif %}</value>",
                            ""
                        )
                    ),
                    "\n",
                    "",
                ),
            ),
            (
                "tags that name the kind of a value",
                template(
                    "\n\n<calls>\n",
                    &format!(
                        "<invoke name=\"{{{{ f.name }}}}\">\n{}</invoke>\n",
                        named(
                            "<parameter name=\"",
                            &own("\" string=\"true\">{{ v }}</parameter>\n", "\" string=\"false\">{{ v | tojson }}</parameter>\n"),
                            ""
                        )
                    ),
                    "",
                    "</calls>",
                ),
            ),
            (
                "quotes of their own",
                template(
                    "",
                    &format!("<|call>call:{{{{ f.name }}}}{{{{ '{{' }}}}{}}}<call|>", named("", &own(":<|q|>{{ v }}<|q|>", ":{{ v | tojson }}"), ",")),
                    "",
                    "",
                ),
            ),
            ("Python", template("<|calls|>[", &format!("{{{{ f.name }}}}({})", named("", &quoted, ", ")), ", ", "]<|/calls|>")),
        ]
    }

    fn render(template: &ChatTemplate, vars: Value) -> Option<String> {
        template.render_with(Var::from(Serde(&vars))).ok()
    }

    /// The format of a template, after which every call that the template writes is one that the grammar allows and is
    /// read back as it was.
    pub fn round_trip(template: &str, bos: &str, ends: &[&str]) -> std::result::Result<Format, String> {
        let t = ChatTemplate::new(template, bos, ends.first().unwrap_or(&"")).map_err(|e| e.to_string())?;
        let tokens = ["<|tool_call_start|>".to_string()];
        let format = Arc::new(Format::of(t.source(), &|vars| render(&t, vars), ends, &tokens).ok_or("no format")?);
        let schema = json!({ "type": "object", "properties": {
            "path": { "type": "string" }, "line": { "type": "integer" }, "all": { "type": "boolean" },
            "mode": { "enum": ["fast", "slow"] }, "list": { "type": "array", "items": { "type": "integer" } }, "any": {},
        }, "required": ["path"] });
        let tools = [Tool { name: "edit", parameters: Some(&schema) }, Tool { name: "edit_all", parameters: Some(&schema) }];
        let arguments = [
            json!({ "path": "src/main.rs" }),
            json!({ "path": "<b>&]]", "line": 12, "all": true, "mode": "fast" }),
            json!({ "path": "it's \"é\"\n  x = [1, {2}], (3)", "all": false, "list": [1, 2], "any": "yes" }),
            json!({ "path": "", "line": -3, "any": 5 }),
            json!({ "path": "C:\\dir\\", "any": "\\\"" }),
            json!({ "path": "a\\\"b \\\\ \\n \n '\\'\" \\", "any": "\\" }),
        ];
        for (i, a) in arguments.iter().enumerate() {
            for b in arguments.iter().map(Some).chain([None]) {
                let mut calls = vec![("edit", a)];
                calls.extend(b.filter(|_| format.several).map(|b| ("edit_all", b)));
                let given: Vec<Value> = calls
                    .iter()
                    .zip(IDS)
                    .map(|((name, a), id)| json!({ "id": id, "type": "function", "function": { "name": name, "arguments": a } }))
                    .collect();
                let tool = |name| json!({ "type": "function", "function": { "name": name, "description": "d", "parameters": schema } });
                let offered = ["edit", "edit_all"].map(tool);
                let vars = json!({ "messages": [
                    { "role": "user", "content": "Go" },
                    { "role": "assistant", "content": "", "tool_calls": given },
                ], "tools": offered, "enable_thinking": false });
                let text = render(&t, vars).ok_or("it does not render")?;
                let from = text.rfind("Go").ok_or("no question")?;
                let start = from + text[from..].find(&*format.open).ok_or("no call")?;
                let mut reply = &text[start..];
                for end in ends {
                    reply = reply.find(end).map_or(reply, |i| &reply[..i]);
                }
                // Some templates write every value the way Python does. The grammar asks for JSON, as llama.cpp does.
                let python = matches!(&format.body, Body::Exact(Exact { tags: Some(t), .. }) if !t.python);
                let json = if python { reply.replace(">True<", ">true<").replace(">False<", ">false<") } else { reply.to_string() };
                let json = if python { json.replace("\nTrue\n", "\ntrue\n").replace("\nFalse\n", "\nfalse\n") } else { json };
                let reply = json.trim_end();
                let split = Marks::of(template).map_or_else(Split::off, Split::maybe);
                let grammar = format.grammar(&tools, Choice::Auto, true, &split, &Meter::default()).map_err(|e| e.to_string())?;
                let mut m = Matcher::new(grammar).map_err(|e| e.to_string())?;
                let rest = &reply[format.open.len()..];
                if !m.advance(rest.as_bytes()).unwrap() || !m.may_end() {
                    return Err(format!("the grammar refuses {i}: {reply:?} {format:?}"));
                }
                for size in [1, 3, 1000] {
                    let mut reader = Reader::new(format.clone(), &tools);
                    let chars: Vec<char> = reply.chars().collect();
                    let mut out: Vec<Out> = chars.chunks(size).flat_map(|c| reader.push(&c.iter().collect::<String>())).collect();
                    out.extend(reader.push(""));
                    out.extend(reader.finish());
                    let mut read: Vec<(String, String)> = Vec::new();
                    for piece in out {
                        match piece {
                            Out::Call(name) => read.push((name, String::new())),
                            Out::Arguments(more) => read.last_mut().ok_or("arguments without a call")?.1 += &more,
                            Out::Text(text) => return Err(format!("text {text:?} in {reply:?}")),
                        }
                    }
                    let read: Vec<(&str, Value)> =
                        read.iter().map(|(n, a)| (n.as_str(), serde_json::from_str(a).unwrap_or(json!(a)))).collect();
                    let expected: Vec<(&str, Value)> = calls.iter().map(|(n, a)| (*n, (*a).clone())).collect();
                    if read != expected {
                        return Err(format!("{reply:?} is read as {read:?}"));
                    }
                }
            }
        }
        Ok(Arc::unwrap_or_clone(format))
    }

    #[test]
    fn a_format_is_read_from_a_template() {
        for (name, template) in templates() {
            let format = round_trip(&template, "<s>", &["<|end|>"]).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(format.several, "{name}");
            assert_eq!(format.alone, name == "bare JSON", "{name}");
            let wrapped = matches!(&format.body, Body::Exact(Exact { tags: Some(Tags { wrap: Some(_), .. }), .. }));
            assert_eq!(wrapped, name == "tags with a wrapper for some texts", "{name}");
        }
    }

    /// Templates with the parts of the real ones that write a call.
    #[test]
    fn the_calls_of_gemma_and_mistral_are_read_back() {
        let value = "{%- macro value(v) %}{%- if v is string %}{{ '<|\"|>' + v + '<|\"|>' }}{%- elif v is boolean %}{{ 'true' if v else 'false' }}\
            {%- elif v is mapping %}{{ '{' }}{%- for k, w in v | dictsort %}{{ k }}:{{ value(w) }}{%- if not loop.last %},{%- endif %}{%- endfor %}{{ '}' }}\
            {%- elif v is sequence %}[{%- for w in v %}{{ value(w) }}{%- if not loop.last %},{%- endif %}{%- endfor %}]\
            {%- else %}{{ v }}{%- endif %}{%- endmacro %}";
        let gemma = value.to_string() + &template("", "{{ '<|tool_call>call:' + f.name }}{{ value(f.arguments) }}<tool_call|>", "", "");
        let call = "{%- set name = f.name %}{{ '[TOOL_CALLS]' + name + '[ARGS]' }}{{ f.arguments | tojson }}";
        let mistral = "{# [SYSTEM_PROMPT] #}".to_string() + &template("", call, "", "");
        for (template, open) in [(gemma, "<|tool_call>"), (mistral, "[TOOL_CALLS]")] {
            let format = round_trip(&template, "<s>", &["<|end|>"]).unwrap();
            assert!(format.open == open && format.ends_reasoning && format.several, "{format:?}");
        }
    }

    /// The header of a message says the tool's name before the call does.
    #[test]
    fn a_header_is_no_part_of_a_call() {
        let value = "{%- if v is string or v is number and v is not boolean %}{{ v }}{%- else %}{{ v | tojson }}{%- endif %}";
        let arguments = named("<atem:parameter name=\"", &format!("\">{value}</atem:parameter>\n"), "");
        let call = format!(
            "<|start|>assistant to={{{{ f.name }}}}<|message|><atem:function_calls>\n<atem:invoke name=\"{{{{ f.name }}}}\">{{{{ '\\n' }}}}{arguments}</atem:invoke>\n</atem:function_calls>"
        );
        let template = format!(
            "{{%- if tools %}}{{{{ tools | tojson }}}} such as {{{{ tools[0].function.name }}}}{{%- endif %}}{{%- for m in messages %}}{{%- if m.role != 'assistant' %}}<|start|>{{{{ m.role }}}}<|message|>{{{{ m.content }}}}\
            {{%- else %}}{{%- if m.reasoning %}}<|start|>assistant to=self<|message|>{{{{ m.reasoning }}}}<|eom|>{{%- endif %}}\
            {{%- for c in m.tool_calls %}}{{%- set f = c.function %}}{call}{{%- if not loop.last %}}<|eom|>{{%- endif %}}\
            {{%- else %}}<|start|>assistant to=user<|message|>{{{{ m.content }}}}{{%- endfor %}}{{%- endif %}}<|eot|>{{%- endfor %}}\
            {{%- if add_generation_prompt %}}<|start|>assistant{{%- endif %}}"
        );
        let format = round_trip(&template, "", &["<|eot|>"]).unwrap();
        assert!(format.open == "<atem:function_calls>" && format.several && !format.alone, "{format:?}");
        let tools = [Tool { name: "edit", parameters: None }, Tool { name: "ls", parameters: None }];
        let split = Split::maybe(Marks::of(&template).unwrap());
        let fits = |choice, several, text: &str| {
            let mut m = Matcher::new(format.grammar(&tools, choice, several, &split, &Meter::default()).unwrap()).unwrap();
            m.advance(text.as_bytes()).unwrap() && m.may_end()
        };
        let one = |name: &str| {
            format!(" to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n</atem:invoke>\n</atem:function_calls>")
        };
        let thought = " to=self<|message|>I look.<|eom|><|start|>assistant";
        let both = format!("{}<|eom|><|start|>assistant{}", one("edit"), one("ls"));
        assert!(fits(Choice::Must, false, &one("ls")));
        assert!(fits(Choice::Must, false, &format!("{thought}{}", one("edit"))));
        assert!(fits(Choice::Must, true, &both) && !fits(Choice::Must, false, &both));
        assert!(!fits(Choice::Must, false, &one("rm")) && !fits(Choice::Must, false, " to=user<|message|>hi"));
    }

    /// Command R7B writes a plan before its calls, and its template always leaves room for one.
    #[test]
    fn a_plan_is_no_part_of_a_call() {
        let call =
            "{{ '\\n' }}    {\"tool_call_id\": \"{{ loop.index0 }}\", \"tool_name\": \"{{ f.name }}\", \"parameters\": {{ f.arguments | tojson }}}";
        let template =
            template("<|START_THINKING|>{{ m.tool_plan }}<|END_THINKING|><|START_ACTION|>[", call, ",", "{{ '\n' }}]<|END_ACTION|>");
        let format = round_trip(&template, "<s>", &["<|end|>"]).unwrap();
        assert!(format.open == "<|START_ACTION|>" && format.several && !format.alone, "{format:?}");
        let tools = [Tool { name: "edit", parameters: None }];
        let fits = |split: &Split, text: &str| {
            let mut m = Matcher::new(format.grammar(&tools, Choice::Must, false, split, &Meter::default()).unwrap()).unwrap();
            m.advance(text.as_bytes()).unwrap() && m.may_end()
        };
        let call = "<|START_ACTION|>[\n    {\"tool_call_id\": \"0\", \"tool_name\": \"edit\", \"parameters\": {}}\n]<|END_ACTION|>";
        let marks = Marks::of(&template).unwrap();
        for plan in ["", "<|START_THINKING|><|END_THINKING|>", "<|START_THINKING|>I look at <|START_ACTION|>.<|END_THINKING|>"] {
            assert!(fits(&Split::maybe(marks), &format!("{plan}{call}")), "{plan}");
        }
        assert!(fits(&Split::inside(marks), &format!("I look.<|END_THINKING|>{call}")));
        assert!(!fits(&Split::maybe(marks), &format!("I look.{call}")));
        // The numbers of the calls go on through the whole chat.
        for first in [0, 7] {
            let one = |n: i32| format!("\n    {{\"tool_call_id\": \"{n}\", \"tool_name\": \"edit\", \"parameters\": {{\"n\": {n}}}}}");
            let reply = format!("<|START_ACTION|>[{}\n]<|END_ACTION|>", [first, first + 1, first + 2].map(one).join(","));
            let grammar = format.grammar(&tools, Choice::Auto, true, &Split::off(), &Meter::default()).unwrap();
            let mut m = Matcher::new(grammar).unwrap();
            assert!(m.advance(&reply.as_bytes()[format.open.len()..]).unwrap() && m.may_end(), "{reply}");
            let mut reader = Reader::new(Arc::new(format.clone()), &tools);
            let read: Vec<Out> = reply.chars().flat_map(|c| reader.push(&c.to_string())).collect();
            let text = |out: &Out| if let Out::Arguments(more) = out { more.clone() } else { String::new() };
            assert_eq!(read.iter().filter(|out| matches!(out, Out::Call(name) if name == "edit")).count(), 3);
            assert_eq!(
                read.iter().map(text).collect::<String>(),
                [first, first + 1, first + 2].map(|n| format!("{{\"n\": {n}}}")).concat()
            );
        }
    }

    #[test]
    fn a_template_without_a_format_has_none() {
        let of = |template: &str| {
            let t = ChatTemplate::new(template, "", "").unwrap();
            Format::of(template, &|vars| render(&t, vars), &["<|end|>"], &[])
        };
        // It leaves calls out, refuses them, and writes the name into the head of the message.
        assert_eq!(of("{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"), None);
        assert_eq!(
            of("{% for m in messages %}{% if m.tool_calls %}{{ raise_exception('no') }}{% endif %}{{ m.content }}{% endfor %}"),
            None
        );
        assert_eq!(
            of(&template(" to={{ m.tool_calls[0].function.name }}", "<c name=\"{{ f.name }}\">{{ f.arguments | tojson }}</c>", "", "")),
            None
        );
        // It begins like any other answer.
        assert_eq!(of(&template("", "to={{ f.name }} {{ f.arguments | tojson }}", "", "")), None);
        assert_eq!(of(&template("", "<|assistant|>{{ f.name }} {{ f.arguments | tojson }}", "", "")), None);
        // Texts this long are no marks.
        let long = "x".repeat(MAX_TEXT + 1);
        let tag = |key: &str, open: &str, text: &str, end: &str| {
            let value = format!("{open}{{%- if '<' in v|string %}}<![CDATA[{{{{ v }}}}{text}{{%- else %}}{{{{ v }}}}{{%- endif %}}{end}");
            of(&template("", &format!("<c={{{{ f.name }}}}>{}</c>", named(key, &value, "")), "", ""))
        };
        assert!(tag("<k=", ">", "]]>", "</k>").is_some());
        assert_eq!(tag(&format!("<{long}="), ">", "]]>", "</k>"), None);
        assert_eq!(tag("<k=", &format!(" {long}>"), "]]>", "</k>"), None);
        assert_eq!(tag("<k=", ">", "]]>", &format!("</{long}>")), None);
        assert_eq!(tag("<k=", ">", &format!("{long}]]>"), "</k>"), None);
        // The quote belongs to what stands between the values, so the last text has none after it.
        let quote = "{%- if v is string %}='{{ v }}{%- else %}={{ v }}{%- endif %}";
        assert_eq!(of(&template("", &format!("<c={{{{ f.name }}}}>{}</c>", named("", quote, "', ")), "", "")), None);
        // Nothing would end the name or a value.
        assert_eq!(of(&template("", "<call>{{ f.name }}{{ f.arguments | tojson }}", "", "")), None);
        assert_eq!(of(&template("", &format!("<call>{{{{ f.name }}}}: {}", named("", "={{ v }}", "")), "", "")), None);
    }

    #[test]
    fn common_words_alone_do_not_pick_a_listed_format() {
        let own = template("List of tools: ", "<call>{{ f.name }}: {{ f.arguments | tojson }}</call>", "", "");
        let t = ChatTemplate::new(&own, "", "").unwrap();
        let of = |tokens: &[String]| Format::of(&own, &|vars| render(&t, vars), &["<|end|>"], tokens).map(|f| f.open.to_string());
        assert_eq!(of(&["<|tool_call_start|>".into()]).unwrap(), "<|tool_call_start|>");
        assert_ne!(of(&["<call>".into()]), Some("<|tool_call_start|>".into()));
    }

    #[test]
    fn a_text_of_a_format_can_come_in_pieces() {
        let text = "[ID]\0[ARGS]";
        assert_eq!(next("[ID]a1_[ARGS]{}", text), Next::Found("{}"));
        for more in ["", "[I", "[ID]", "[ID]a1", "[ID]a1[AR"] {
            assert_eq!(next(more, text), Next::More, "{more}");
        }
        assert_eq!(next("[ID]a b", text), Next::No);
    }

    /// Checks all templates of a folder, for example those of llama.cpp.
    #[test]
    #[ignore = "needs DRAGGY_TEST_TEMPLATES"]
    fn formats_of_many_templates() {
        let folder = std::env::var("DRAGGY_TEST_TEMPLATES").unwrap();
        let mut files: Vec<_> = std::fs::read_dir(folder).unwrap().map(|e| e.unwrap().path()).collect();
        files.sort();
        for file in files.iter().filter(|f| f.extension().is_some_and(|e| e == "jinja")) {
            let ends = [
                "</s>",
                "<|im_end|>",
                "<|eot_id|>",
                "<|eom_id|>",
                "<|eot|>",
                "<turn|>",
                "<|end|>",
                "<|endoftext|>",
                "<|tool_response>",
                "<|END_OF_TURN_TOKEN|>",
                "<|return|>",
                "<|call|>",
                "<seed:eos>",
                "<|role_end|>",
                "<|end_of_text|>",
                "<｜end▁of▁sentence｜>",
                "</assistant>",
                "<|message_sep|>",
                "<end_of_sentence>",
                "[e~[",
                "<SPECIAL_12>",
                "<sep>",
                "<|end_of_msg|>",
                "<|calls|>",
            ];
            let found = round_trip(&std::fs::read_to_string(file).unwrap(), "<s>", &ends);
            println!("{}: {found:?}", file.file_stem().unwrap().to_string_lossy());
        }
    }
}
