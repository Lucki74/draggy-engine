//! Tool calls: the grammar that keeps a call readable, and the reader that takes it out of the reply.

use super::format::{self, next, Body, Exact, Format, Next, Tags};
use super::gemma;
use super::tagged::{self, until};
use super::text::{partial, Split};
use infer_core::grammar::{Grammar, Meter};
use infer_core::schema::{literal, Allowance, Notation, Rules, Types, BASE};
use infer_core::Result;
use serde_json::Value;
use std::collections::HashMap;
use std::fmt::Write;
use std::sync::Arc;

/// A tool that the model may call.
pub struct Tool<'a> {
    pub name: &'a str,
    pub parameters: Option<&'a Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    /// The model decides.
    Auto,
    /// The reply has to be a call.
    Must,
}

impl Format {
    /// The grammar of a reply from its first call on. Under [`Choice::Auto`] it starts after the words that open the
    /// call, and under [`Choice::Must`] with the reply.
    pub fn grammar(&self, tools: &[Tool], choice: Choice, several: bool, split: &Split, meter: &Meter) -> Result<Grammar> {
        let mut left = Allowance::default();
        let arguments: Vec<Option<Arguments>> = tools.iter().enumerate().map(|(i, tool)| self.arguments(i, tool, &mut left)).collect();
        let build = |arguments: &[Option<&Arguments>], meter: &Meter| self.with_arguments(tools, arguments, choice, several, split, meter);
        let mut unchecked = tools.iter().zip(&arguments).filter(|(t, a)| t.parameters.is_some_and(is_object) && a.is_none()).count();
        let all: Vec<Option<&Arguments>> = arguments.iter().map(Option::as_ref).collect();
        // The other half is enough for a grammar without any schema and for the reply.
        let trial = meter.half();
        let mut grammar = build(&all, &trial);
        if grammar.is_err() {
            // The schemas are too much together. The largest go first, and only as many as needed.
            let size = |a: &Arguments| a.grammar(&self.base(), &trial).map_or(usize::MAX, |g| g.size());
            let mut order: Vec<_> = arguments.iter().enumerate().filter_map(|(i, a)| a.as_ref().map(|a| (size(a), i))).collect();
            order.sort_unstable_by(|a, b| b.cmp(a));
            let without = |n: usize| {
                let mut kept = all.clone();
                order[..n].iter().for_each(|(_, i)| kept[*i] = None);
                kept
            };
            let (mut least, mut most) = (order.len().min(1), order.len());
            while least < most {
                let middle = (least + most) / 2;
                match build(&without(middle), &trial) {
                    Ok(_) => most = middle,
                    Err(_) => least = middle + 1,
                }
            }
            unchecked += most;
            grammar = build(&without(most), meter);
        }
        if unchecked > 0 && grammar.is_ok() {
            super::say(format_args!("no check of the arguments of {unchecked} of {} tools: invalid or too large schemas", tools.len()));
        }
        grammar
    }

    fn with_arguments(
        &self,
        tools: &[Tool],
        arguments: &[Option<&Arguments>],
        choice: Choice,
        several: bool,
        split: &Split,
        meter: &Meter,
    ) -> Result<Grammar> {
        let mut out = String::new();
        let mut calls = Vec::new();
        for (i, (tool, arguments)) in tools.iter().zip(arguments).enumerate() {
            out.push_str(arguments.map_or("", |a| &a.rules));
            let start = arguments.map(|a| a.start.as_str());
            let _ = match &self.body {
                Body::Json { arguments, .. } => {
                    let start = start.unwrap_or("json-object");
                    let (name, word) = (literal(&Value::from(tool.name).to_string()), literal(arguments));
                    writeln!(out, "call-{i} ::= {name} space \",\" space {word} space \":\" space {start}")
                }
                Body::Exact(e) => {
                    let name = literal(&self.written(tool.name));
                    let any = if e.tags.is_some() { "any-arguments" } else { "json-object" };
                    writeln!(out, "call-{i} ::= {name} {} {}", format::rule(&e.after), start.unwrap_or(any))
                }
            };
            calls.push(format!("call-{i}"));
        }
        let (open, calls) = (literal(&self.open), calls.join(" | "));
        let mut anew = several && !self.alone;
        let _ = match &self.body {
            Body::Json { before_name, close, .. } => {
                let close = literal(close);
                let before: String = before_name.iter().map(|w| literal(w) + " space ").collect();
                writeln!(out, "body ::= space {before}({calls}) space \"}}\" space {close}")
            }
            Body::Exact(e) => {
                let more = match &e.again {
                    Some(again) if several => {
                        anew = false;
                        format!("({} ({calls}))*", format::rule(again))
                    }
                    _ => String::new(),
                };
                writeln!(out, "body ::= {} ({calls}) {more} {}", format::rule(&e.before), format::rule(&e.end))
            }
        };
        let more = if anew { format!("(space {open} body)*") } else { String::new() };
        let start = match choice {
            Choice::Auto => String::new(),
            Choice::Must => format!("thinking {open} "),
        };
        Grammar::parse_within(&format!("root ::= {start}body {more}\n{out}{}{}", self.base(), thinking(split)), meter)
    }

    fn exact(&self) -> Option<&Exact> {
        match &self.body {
            Body::Exact(e) => Some(e),
            Body::Json { .. } => None,
        }
    }

    fn tags(&self) -> Option<&Tags> {
        self.exact()?.tags.as_ref()
    }

    fn notation(&self) -> Notation {
        self.exact().map_or(Notation::Json, |e| e.notation)
    }

    /// The rules that the arguments of every tool can use.
    fn base(&self) -> String {
        self.notation().base() + &self.tags().map_or(String::new(), tagged::base)
    }

    /// A tool's name as it stands in a call.
    fn written(&self, name: &str) -> String {
        let quoted = self.exact().is_some_and(|e| if e.before.is_empty() { &self.open } else { &e.before }.ends_with("\": \""));
        if quoted {
            inside(name)
        } else {
            name.to_string()
        }
    }

    /// The rules for the arguments of a tool. None if any will do, or the schema is no use.
    fn arguments(&self, i: usize, tool: &Tool, left: &mut Allowance) -> Option<Arguments> {
        let schema = tool.parameters.filter(|p| is_object(p))?;
        let prefix = format!("t{i}-");
        if let Some(tags) = self.tags() {
            let (start, rules) = tagged::arguments(schema, &prefix, tags, left).ok()?;
            return Some(Arguments { start, rules });
        }
        let mut rules = Rules::new(schema, false, prefix, left).written_in(self.notation());
        let start = rules.value(schema).ok()?;
        Some(Arguments { start, rules: rules.finish() })
    }
}

/// The rules for the arguments of one tool.
struct Arguments {
    start: String,
    rules: String,
}

impl Arguments {
    fn grammar(&self, base: &str, meter: &Meter) -> Result<Grammar> {
        Grammar::parse_within(&format!("root ::= {}\n{}{base}", self.start, self.rules), meter)
    }
}

/// Whether the arguments of a tool are described as an object, which is all that a call can hold.
fn is_object(schema: &Value) -> bool {
    let other = ["$ref", "const", "enum", "allOf"].iter().any(|w| schema.get(w).is_some())
        || schema.get("properties").is_none() && ["anyOf", "oneOf"].iter().any(|w| schema.get(w).is_some());
    !other && (schema["type"] == "object" || schema.get("type").is_none() && schema.get("properties").is_some())
}

/// The rule `thinking`: the reasoning that may come before a reply of a fixed format.
fn thinking(split: &Split) -> String {
    let marks = split.marks();
    let block = match split {
        s if s.is_reasoning() => "in blank".to_string(),
        s if s.may_open() => format!("({} in blank)?", literal(marks.open)),
        _ => "\"\"".to_string(),
    };
    format!("thinking ::= {block}\nblank ::= [ \\n]{{0,4}}\n{}", until("in", marks.end))
}

/// The grammar of a reply that has to fit a JSON schema.
pub fn schema_grammar(schema: &Value, split: &Split, meter: &Meter) -> Result<Grammar> {
    let mut left = Allowance::default();
    let mut rules = Rules::new(schema, true, String::new(), &mut left);
    let start = rules.value(schema)?;
    if !rules.skipped().is_empty() {
        let words: Vec<&str> = rules.skipped().iter().copied().collect();
        super::say(format_args!("the reply is not held to these words of its JSON schema: {}", words.join(", ")));
    }
    Grammar::parse_within(&format!("root ::= thinking {start}\n{}{BASE}{}", rules.finish(), thinking(split)), meter)
}

#[derive(Debug, PartialEq)]
pub enum Out {
    Text(String),
    /// A call begins.
    Call(String),
    /// The next piece of its arguments.
    Arguments(String),
}

#[derive(Debug, PartialEq)]
enum At {
    /// No call yet.
    Text,
    /// Between the opening words and the arguments.
    Head,
    /// Before the name of a further call in the same block.
    Name,
    Arguments {
        depth: usize,
        quoted: bool,
        escaped: bool,
    },
    /// Inside arguments that Gemma writes.
    Gemma(gemma::Arguments),
    /// Between tagged arguments.
    Parameters {
        first: bool,
    },
    /// Before the value of an argument.
    Named(String),
    /// Inside the value of an argument.
    Value(Kind),
    /// After a call.
    Between,
}

/// What the value of an argument is.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Text,
    /// Text between the two texts of [`Tags::wrap`].
    Wrapped,
    /// One of these, and nothing around it says which.
    Any(Types),
    Json,
    Python,
}

impl Kind {
    /// Whether it is known to be a text, so that each piece of it can be passed on.
    fn is_text(self) -> bool {
        matches!(self, Kind::Text | Kind::Wrapped)
    }
}

/// Separates the calls in a reply from its text.
pub struct Reader {
    format: Arc<Format>,
    at: At,
    held: String,
    /// Text that is not white space was shown, so a call can no longer be the whole reply.
    spoke: bool,
    /// What each argument of each tool may hold, if the format does not show it.
    types: HashMap<String, HashMap<String, Types>>,
    names: Vec<String>,
    tool: String,
}

impl Reader {
    pub fn new(format: Arc<Format>, tools: &[Tool]) -> Reader {
        let mut left = Allowance::default();
        let mut types = HashMap::new();
        for tool in tools.iter().filter(|_| format.tags().is_some_and(Tags::alike)) {
            let Some(schema) = tool.parameters else { continue };
            let known = schema["properties"].as_object().into_iter().flatten();
            let of = known.map(|(name, value)| (name.clone(), Types::of(schema, value, &mut left).unwrap_or(Types::ANY)));
            types.insert(tool.name.to_string(), of.collect());
        }
        let names = tools.iter().map(|t| t.name.to_string()).collect();
        Reader { format, at: At::Text, held: String::new(), spoke: false, types, names, tool: String::new() }
    }

    /// What came after the opening words of the first call, if it has just begun and its name is not known.
    pub fn just_opened(&self) -> Option<&str> {
        (self.at == At::Head).then_some(self.held.as_str())
    }

    /// Treats what looked like a call as text.
    pub fn not_a_call(&mut self) -> String {
        self.at = At::Text;
        self.spoke = true;
        self.format.open.to_string() + &std::mem::take(&mut self.held)
    }

    /// Takes a piece of the answer. It stops after the opening words of a call until it is called again, so that the
    /// grammar can take over there.
    pub fn push(&mut self, piece: &str) -> Vec<Out> {
        self.held.push_str(piece);
        let mut out = Vec::new();
        loop {
            match &mut self.at {
                At::Text => {
                    let (text, found) = self.text();
                    if !text.is_empty() {
                        self.spoke |= !text.trim().is_empty();
                        out.push(Out::Text(text));
                    }
                    if found {
                        self.at = At::Head;
                    }
                    return out;
                }
                At::Head | At::Name => {
                    let Some((name, end)) = self.head() else { return out };
                    self.held.drain(..end);
                    self.tool.clone_from(&name);
                    out.push(Out::Call(name));
                    self.at = match self.format.notation() {
                        Notation::Json => At::Arguments { depth: 0, quoted: false, escaped: false },
                        Notation::Gemma => At::Gemma(gemma::Arguments::default()),
                    };
                    if self.format.tags().is_some() {
                        out.push(Out::Arguments("{".into()));
                        self.at = At::Parameters { first: true };
                    }
                }
                At::Parameters { first } => {
                    let first = *first;
                    match self.parameter(first) {
                        None => return out,
                        Some(Some((name, rest))) => {
                            out.push(Out::Arguments(format!("{}{}: ", if first { "" } else { ", " }, Value::from(name.as_str()))));
                            self.held.drain(..self.held.len() - rest);
                            self.at = At::Named(name);
                        }
                        Some(None) => {
                            out.push(Out::Arguments("}".into()));
                            self.at = At::Between;
                        }
                    }
                }
                At::Named(name) => {
                    let types = self.types.get(&self.tool).and_then(|t| t.get(name)).copied().unwrap_or(Types::ANY);
                    let Some((kind, rest)) = self.opened(types) else { return out };
                    self.held.drain(..self.held.len() - rest);
                    if kind.is_text() {
                        out.push(Out::Arguments("\"".into()));
                    }
                    self.at = At::Value(kind);
                }
                At::Value(kind) => {
                    let kind = *kind;
                    let (end, mark) = self.end_of_value(kind);
                    // Only a text can be passed on before all of it is known.
                    let keep = if kind.is_text() { partial(&self.held, &mark) } else { self.held.len() };
                    let rest = self.held.split_off(end.unwrap_or(self.held.len() - keep));
                    let value = std::mem::replace(&mut self.held, rest);
                    if end.is_some() {
                        self.held.drain(..mark.len());
                        self.at = At::Parameters { first: false };
                        out.push(Out::Arguments(match kind {
                            Kind::Text | Kind::Wrapped => inside(&value) + "\"",
                            Kind::Any(types) => tagged::json(&value, types),
                            Kind::Json => tagged::plain(&value),
                            Kind::Python => tagged::python(&value),
                        }));
                    } else {
                        if !value.is_empty() {
                            out.push(Out::Arguments(inside(&value)));
                        }
                        return out;
                    }
                }
                At::Arguments { depth, quoted, escaped } => {
                    let mut end = None;
                    for (i, c) in self.held.char_indices() {
                        match c {
                            _ if *escaped => *escaped = false,
                            '\\' if *quoted => *escaped = true,
                            '"' => *quoted = !*quoted,
                            '{' | '[' if !*quoted => *depth += 1,
                            '}' | ']' if !*quoted => *depth = depth.saturating_sub(1),
                            _ => {}
                        }
                        if *depth == 0 && !*quoted {
                            end = Some(i + c.len_utf8());
                            break;
                        }
                    }
                    let rest = self.held.split_off(end.unwrap_or(self.held.len()));
                    let text = std::mem::replace(&mut self.held, rest);
                    if !text.is_empty() {
                        out.push(Out::Arguments(text));
                    }
                    if end.is_none() {
                        return out;
                    }
                    self.at = At::Between;
                }
                At::Gemma(arguments) => {
                    let (json, ended) = arguments.read(&mut self.held);
                    if !json.is_empty() {
                        out.push(Out::Arguments(json));
                    }
                    if !ended {
                        return out;
                    }
                    self.at = At::Between;
                }
                At::Between => {
                    if let Some(again) = self.format.exact().and_then(|e| e.again.as_deref()) {
                        let Next::Found(rest) = next(&self.held, again) else { return out };
                        self.held = rest.to_string();
                        self.at = At::Name;
                        continue;
                    }
                    let open = &self.format.open;
                    let Some(i) = self.held.find(&**open).filter(|_| !self.format.alone) else { return out };
                    self.held.drain(..i + open.len());
                    self.at = At::Head;
                }
            }
        }
    }

    /// The name of the next argument and how much is held after it, or that there is none. None if that is not known yet.
    fn parameter(&self, first: bool) -> Option<Option<(String, usize)>> {
        let (exact, tags) = (self.format.exact()?, self.format.tags()?);
        let before = if first { tags.before.to_string() } else { format!("{}{}", tags.between, tags.before) };
        let ends = [Some(&exact.end), exact.again.as_ref()].map(|end| end.map_or(Next::No, |end| next(&self.held, end)));
        // Without words before a name, only the end of the call can be told apart from one.
        if ends.iter().any(|end| matches!(end, Next::Found(_))) {
            return Some(None);
        }
        let rest = match next(&self.held, &before) {
            Next::Found(rest) => rest,
            Next::More => return None,
            Next::No => return Some(None),
        };
        let mark = tags.name_end();
        let (name, _) = rest.split_once(mark)?;
        Some(Some((name.to_string(), rest.len() - name.len())))
    }

    /// What kind of value begins and how much is held after the words that open it.
    fn opened(&self, types: Types) -> Option<(Kind, usize)> {
        let tags = self.format.tags()?;
        let (text, other) = (next(&self.held, &tags.text_open), next(&self.held, &tags.other_open));
        if let (Next::Found(rest), Some((open, _)), true) = (&text, &tags.wrap, types.has_text()) {
            match next(rest, open) {
                Next::Found(rest) => return Some((Kind::Wrapped, rest.len())),
                Next::More => return None,
                Next::No => {}
            }
        }
        match (text, other) {
            (Next::Found(rest), _) if tags.python => Some((Kind::Python, rest.len())),
            (Next::Found(rest), _) if tags.alike() => Some((if types.only_text() { Kind::Text } else { Kind::Any(types) }, rest.len())),
            // One can be the start of the other.
            (Next::Found(_), Next::Found(rest)) if tags.other_open.len() > tags.text_open.len() => Some((Kind::Json, rest.len())),
            (Next::Found(_), Next::More) | (Next::More, _) => None,
            (Next::Found(rest), _) => Some((Kind::Text, rest.len())),
            (Next::No, Next::Found(rest)) => Some((Kind::Json, rest.len())),
            (Next::No, _) => None,
        }
    }

    /// Where the value ends, if that is known, and the text that ends it.
    fn end_of_value(&self, kind: Kind) -> (Option<usize>, String) {
        let (Some(exact), Some(tags)) = (self.format.exact(), self.format.tags()) else { return (None, String::new()) };
        let mark = match (kind, &tags.wrap) {
            (Kind::Wrapped, Some((_, end))) => format!("{end}{}", tags.text_end),
            (Kind::Text, _) => tags.text_end.to_string(),
            _ => tags.other_end.to_string(),
        };
        if !mark.is_empty() {
            return (self.held.find(&mark), mark);
        }
        let after = [Some(&tags.between), Some(&exact.end), exact.again.as_ref()];
        let stops: Vec<char> = after.into_iter().flatten().filter_map(|t| t.chars().next()).collect();
        (tagged::end_of_value(&self.held, &stops), String::new())
    }

    /// The text held back, once no more follows. A call that was cut off before its arguments is text too.
    pub fn finish(&mut self) -> Option<Out> {
        let text = match self.at {
            At::Text => std::mem::take(&mut self.held),
            At::Head => self.not_a_call(),
            At::Value(kind) => {
                let held = std::mem::take(&mut self.held);
                let held = if kind.is_text() || matches!(kind, Kind::Any(_)) { inside(&held) } else { held };
                return (!held.is_empty()).then_some(Out::Arguments(held));
            }
            At::Gemma(ref arguments) => {
                let held = arguments.rest(&std::mem::take(&mut self.held));
                return (!held.is_empty()).then_some(Out::Arguments(held));
            }
            At::Name | At::Arguments { .. } | At::Parameters { .. } | At::Named(_) | At::Between => String::new(),
        };
        (!text.is_empty()).then_some(Out::Text(text))
    }

    /// Takes the text up to a call out of what is held, and tells whether a call begins there.
    fn text(&mut self) -> (String, bool) {
        let open: &str = &self.format.open;
        let keep = if self.format.alone {
            let start = self.held.trim_start();
            if self.spoke || start.is_empty() {
                0
            } else if let Some(rest) = start.strip_prefix(open) {
                self.held = rest.to_string();
                return (String::new(), true);
            } else if open.starts_with(start) {
                self.held.len()
            } else {
                0
            }
        } else if let Some(i) = self.held.find(open) {
            let rest = self.held.split_off(i + open.len());
            self.held.truncate(i);
            return (std::mem::replace(&mut self.held, rest), true);
        } else {
            partial(&self.held, open)
        };
        let rest = self.held.split_off(self.held.len() - keep);
        (std::mem::replace(&mut self.held, rest), false)
    }

    /// The name of the tool and where its arguments start, once all of that has arrived. The grammar has made sure of
    /// the form.
    fn head(&self) -> Option<(String, usize)> {
        let skip = |at: usize, word: &str| {
            let rest = self.held[at..].trim_start();
            rest.strip_prefix(word).map(|rest| self.held.len() - rest.len())
        };
        let (before_name, arguments) = match &self.format.body {
            Body::Json { before_name, arguments, .. } => (before_name, *arguments),
            Body::Exact(e) => {
                let before = if self.at == At::Name { "" } else { &*e.before };
                let Next::Found(rest) = next(&self.held, before) else { return None };
                return self.names.iter().find_map(|name| match next(rest.strip_prefix(&*self.format.written(name))?, &e.after) {
                    // Without words after it, only the arguments show that the name has ended.
                    Next::Found(rest) if e.after.is_empty() && !rest.starts_with('{') => None,
                    Next::Found(rest) => Some((name.clone(), self.held.len() - rest.len())),
                    _ => None,
                });
            }
        };
        let mut at = 0;
        for word in *before_name {
            at = skip(at, word)?;
        }
        at = skip(at, "")?;
        let mut names = serde_json::Deserializer::from_str(&self.held[at..]).into_iter::<String>();
        let name = names.next()?.ok()?;
        at += names.byte_offset();
        for word in [",", arguments, ":"] {
            at = skip(at, word)?;
        }
        at = skip(at, "")?;
        (at < self.held.len()).then_some((name, at))
    }
}

/// The JSON of a text without its quotes, which can be made piece by piece.
pub fn inside(text: &str) -> String {
    let json = Value::from(text).to_string();
    json[1..json.len() - 1].to_string()
}

#[cfg(test)]
mod tests {
    use super::super::text::MARKS;
    use super::*;
    use infer_core::grammar::Matcher;
    use serde_json::json;

    fn listed(template: &str) -> Arc<Format> {
        Arc::new(Format::listed(template, &["<|tool_call_start|>".into()]).unwrap())
    }

    fn tags() -> Arc<Format> {
        listed(r#"{\"name\": <function-name>, \"arguments\": <args-json-object>}"#)
    }

    fn plain() -> Arc<Format> {
        listed(r#"{"name": function name, "parameters": dictionary of argument name and its value}"#)
    }

    /// Reads `reply` in pieces of `size` characters and joins the pieces of each kind.
    fn read_calls(format: Arc<Format>, tools: &[Tool], reply: &str, size: usize) -> Vec<Out> {
        let mut reader = Reader::new(format, tools);
        let chars: Vec<char> = reply.chars().collect();
        let mut pieces: Vec<Out> = chars.chunks(size).flat_map(|c| reader.push(&c.iter().collect::<String>())).collect();
        pieces.extend(reader.push(""));
        pieces.extend(reader.finish());
        let mut out: Vec<Out> = Vec::new();
        for piece in pieces {
            match (out.last_mut(), piece) {
                (Some(Out::Text(a)), Out::Text(b)) | (Some(Out::Arguments(a)), Out::Arguments(b)) => a.push_str(&b),
                (_, piece) => out.push(piece),
            }
        }
        out
    }

    fn read(format: Arc<Format>, reply: &str, size: usize) -> Vec<Out> {
        read_calls(format, &[], reply, size)
    }

    /// How Qwen 4 is told to write a call.
    fn tagged() -> Arc<Format> {
        listed("'<tool_call>\\n<function={function-name}>\\n<parameter={parameter-name}>\\n{parameter-value}\\n</parameter>'")
    }

    fn edit() -> Value {
        json!({ "type": "object", "properties": {
            "path": { "type": "string" },
            "mode": { "enum": ["all", "one"] },
            "line": { "type": "integer", "minimum": 1 },
            "text": { "type": ["string", "null"] },
            "more": { "type": "array", "items": { "type": "boolean" } },
        }, "required": ["path", "mode"] })
    }

    /// A tagged call without the words that open it.
    fn call(name: &str, arguments: &[(&str, &str)]) -> String {
        let arguments: String = arguments.iter().map(|(k, v)| format!("<parameter={k}>\n{v}\n</parameter>\n")).collect();
        format!("\n<function={name}>\n{arguments}</function>\n</tool_call>")
    }

    #[test]
    fn tagged_calls_become_json() {
        let schema = edit();
        let tools = [Tool { name: "edit", parameters: Some(&schema) }, Tool { name: "now", parameters: None }];
        let first =
            call("edit", &[("path", "a\"\n</parameter> \\é\n"), ("mode", "one"), ("line", "12"), ("text", "null"), ("more", "[true]")]);
        let second = call("now", &[("x", "[1]"), ("y", "yes: 1"), ("z", "")]);
        let reply = format!("Sure.\n<tool_call>{first}\n<tool_call>{second}");
        let expected = [
            json!({ "path": "a\"\n</parameter> \\é\n", "mode": "one", "line": 12, "text": null, "more": [true] }),
            json!({ "x": [1], "y": "yes: 1", "z": "" }),
        ];
        for size in 1..30 {
            let out = read_calls(tagged(), &tools, &reply, size);
            let [Out::Text(text), Out::Call(a), Out::Arguments(x), Out::Call(b), Out::Arguments(y)] = &out[..] else { panic!("{out:?}") };
            assert_eq!((text.as_str(), a.as_str(), b.as_str()), ("Sure.\n", "edit", "now"));
            assert_eq!([x, y].map(|json| serde_json::from_str::<Value>(json).unwrap()), expected, "{size}");
            assert_eq!(read_calls(tagged(), &tools, "<tool_call>\n<function=ed", size), [Out::Text("<tool_call>\n<function=ed".into())]);
            let empty = [Out::Call("now".into()), Out::Arguments("{}".into())];
            assert_eq!(read_calls(tagged(), &tools, &format!("<tool_call>{}", call("now", &[])), size), empty);
            // The schema allows a text here and no number.
            let text = [Out::Call("edit".into()), Out::Arguments("{\"text\": \"12\"}".into())];
            assert_eq!(read_calls(tagged(), &tools, &format!("<tool_call>{}", call("edit", &[("text", "12")])), size), text);
            // What was cut off is still there.
            let cut = "<tool_call>\n<function=edit>\n<parameter=path>\nab\n</par";
            let expected = [Out::Call("edit".into()), Out::Arguments("{\"path\": \"ab\\n</par".into())];
            assert_eq!(read_calls(tagged(), &tools, cut, size), expected);
        }
    }

    #[test]
    fn a_tagged_text_is_passed_on_as_it_comes() {
        let schema = edit();
        let mut reader = Reader::new(tagged(), &[Tool { name: "edit", parameters: Some(&schema) }]);
        reader.push("<tool_call>");
        reader.push("\n<function=edit>\n<parameter=path>\n");
        assert_eq!(reader.push("one\ntwo\n"), [Out::Arguments("one\\ntwo".into())]);
        assert_eq!(reader.push("three"), [Out::Arguments("\\nthree".into())]);
    }

    #[test]
    fn tagged_calls_keep_to_the_tools() {
        let schema = edit();
        let many: Vec<String> = (0..8).map(|i| format!("p{i}")).collect();
        let long = json!({ "properties": many.iter().map(|p| (p.clone(), json!({ "type": "string" }))).collect::<serde_json::Map<_, _>>(), "required": many });
        // Too many for a rule for each set of them.
        let some: Vec<String> = many.iter().map(|p| if p == "p0" { "path".into() } else { p.clone() }).collect();
        let some = json!({ "properties": some.iter().map(|p| (p.clone(), json!({ "type": "string" }))).collect::<serde_json::Map<_, _>>(), "required": ["path"] });
        let none = json!({ "type": "object", "properties": {} });
        let open = json!({ "type": "object" });
        let tool = |name, parameters| Tool { name, parameters };
        let tools = [
            tool("edit", Some(&schema)),
            tool("now", None),
            tool("long", Some(&long)),
            tool("some", Some(&some)),
            tool("none", Some(&none)),
            tool("open", Some(&open)),
        ];
        let m = |reply: &str| {
            let mut m = Matcher::new(tagged().grammar(&tools, Choice::Auto, false, &Split::off(), &Meter::default()).unwrap()).unwrap();
            m.advance(reply.as_bytes()).unwrap() && m.may_end()
        };
        let (path, mode) = (("path", "x\n</function>"), ("mode", "all"));
        for good in [
            call("edit", &[path, mode]),
            // Qwen does not always keep the order.
            call("edit", &[mode, ("line", "3"), path, ("text", "1")]),
            call("edit", &[path, mode, ("more", "[true, false]")]),
            call("now", &[]),
            call("now", &[("zone", "utc")]),
            call("none", &[]),
            call("open", &[path]),
            call("long", &many.iter().map(|p| (p.as_str(), "v")).collect::<Vec<_>>()),
            call("some", &[("p5", "v"), path, ("p1", "v")]),
        ] {
            assert!(m(&good), "{good}");
        }
        for bad in [
            call("edit", &[path]),
            call("edit", &[path, path]),
            call("edit", &[path, mode, ("line", "3"), ("line", "4")]),
            call("some", &[("p5", "v")]),
            call("some", &std::iter::once(path).chain([("p5", "v"); 8]).collect::<Vec<_>>()),
            call("edit", &[path, ("mode", "none")]),
            call("edit", &[path, mode, ("line", "0")]),
            call("edit", &[path, mode, ("other", "1")]),
            call("write", &[path, mode]),
            call("none", &[path]),
            call("long", &[("p0", "v")]),
        ] {
            assert!(!m(&bad), "{bad}");
        }
    }

    fn gemma() -> Arc<Format> {
        listed("'<|tool_call>call:' + name ... '<|\"|>'")
    }

    #[test]
    fn calls_of_gemma_keep_to_the_tools() {
        let schema = json!({ "type": "object", "properties": {
            "zone": { "type": "string", "minLength": 2 },
            "Area": { "type": "object", "properties": { "b": { "type": "integer" }, "a": { "enum": ["x", 1, { "k": "v" }] } }, "required": ["b"] },
            "list": { "type": "array", "items": { "type": ["string", "null"] }, "maxItems": 2 },
            "odd: key": { "type": "boolean" },
            "day": { "type": "string", "format": "date" },
        }, "required": ["zone"] });
        let tools = [Tool { name: "set", parameters: Some(&schema) }, Tool { name: "set_all", parameters: None }];
        let takes = |reply: &str| {
            let reply = reply.replace('`', "<|\"|>");
            let mut m = Matcher::new(gemma().grammar(&tools, Choice::Auto, true, &Split::off(), &Meter::default()).unwrap()).unwrap();
            m.advance(reply.as_bytes()).unwrap() && m.may_end()
        };
        for good in [
            "call:set{zone:`a \"b\"\n<|x`}<tool_call|>",
            "call:set{Area:{a:`x`,b:-3},day:`2026-01-31`,list:[`a`,null],`odd: key`:true,zone:``}<tool_call|>",
            "call:set{Area:{a:{k:`v`},b:3},zone:`<`}<tool_call|>\n<|tool_call>call:set_all{}<tool_call|>",
            "call:set_all{any-thing:[1,{x:`y`}],`a b`:null}<tool_call|>",
        ] {
            assert!(takes(good), "{good}");
        }
        for bad in [
            "call:set{}<tool_call|>",
            "call:set{zone:\"a\"}<tool_call|>",
            "call:set{zone:1}<tool_call|>",
            // Its template sorts the names, so the model does as well.
            "call:set{zone:`a`,list:[]}<tool_call|>",
            "call:set{Area:{a:`x`},zone:`a`}<tool_call|>",
            "call:set{Area:{a:`y`,b:1},zone:`a`}<tool_call|>",
            "call:set{list:[``,``,``],zone:`a`}<tool_call|>",
            "call:set{other:1,zone:`a`}<tool_call|>",
            "call:unset{zone:`a`}<tool_call|>",
            "call:set{zone:`a}<tool_call|>",
        ] {
            assert!(!takes(bad), "{bad}");
        }
    }

    #[test]
    fn calls_of_gemma_and_mistral_become_json() {
        let tools = [Tool { name: "set", parameters: None }, Tool { name: "set_all", parameters: None }];
        let mistral = listed("'[SYSTEM_PROMPT]' '[TOOL_CALLS]' + name + '[ARGS]'");
        let marked = "Ok [TOOL_CALLS]set_all[ARGS]{\"a\": \"[TOOL_CALLS] }\"}[TOOL_CALLS]set[ARGS]{}";
        let own = "Ok <|tool_call>call:set_all{a:<|\"|>[TOOL_CALLS] }<|\"|>}<tool_call|><|tool_call>call:set{}<tool_call|>";
        let (text, call, args) = (|s: &str| Out::Text(s.into()), |s: &str| Out::Call(s.into()), |s: &str| Out::Arguments(s.into()));
        for size in 1..40 {
            for (format, reply) in [(&mistral, marked), (&gemma(), own)] {
                let expected = [text("Ok "), call("set_all"), args("{\"a\": \"[TOOL_CALLS] }\"}"), call("set"), args("{}")];
                assert_eq!(read_calls(format.clone(), &tools, reply, size), expected, "{size}");
            }
            let cut = "<|tool_call>call:set{a:<|\"|>x\ny<|";
            assert_eq!(read_calls(gemma(), &tools, cut, size), [call("set"), args("{\"a\": \"x\\ny<|")]);
            assert_eq!(read_calls(gemma(), &tools, "<|tool_call>call:se", size), [text("<|tool_call>call:se")]);
        }
    }

    #[test]
    fn a_tagged_number_can_be_larger_than_rust_holds() {
        let schema =
            json!({ "properties": { "n": { "type": "number" }, "l": { "type": "array" }, "s": { "type": ["string", "boolean"] } } });
        let tools = [Tool { name: "f", parameters: Some(&schema) }];
        let reply = format!("<tool_call>{}", call("f", &[("n", "1e400"), ("l", "[-1e999]"), ("s", "1e400")]));
        let expected = r#"{"n": 1e400, "l": [-1e999], "s": "1e400"}"#;
        assert_eq!(read_calls(tagged(), &tools, &reply, 5), [Out::Call("f".into()), Out::Arguments(expected.into())]);
    }

    /// The arguments of `schemas`, one after the other, until they are too much together.
    fn followed(schemas: &[Value]) -> usize {
        let mut left = Allowance::default();
        schemas.iter().take_while(|schema| tagged::arguments(schema, "t-", tagged().tags().unwrap(), &mut left).is_ok()).count()
    }

    #[test]
    fn tagged_arguments_of_all_tools_share_one_allowance() {
        let properties = |n: usize, value: Value| (0..n).map(|i| (format!("p{i}"), value.clone())).collect::<serde_json::Map<_, _>>();
        // One long text for each of many arguments.
        let long =
            json!({ "$defs": { "e": { "enum": ["x".repeat(100_000)] } }, "properties": properties(50, json!({ "$ref": "#/$defs/e" })) });
        assert_eq!(followed(&[long]), 0);
        // Six arguments in any order take a rule for each set of them.
        let small = json!({ "properties": properties(6, json!({ "type": "string" })) });
        assert!((100..2000).contains(&followed(&vec![small; 5000])));
        let large = json!({ "properties": properties(2000, json!({})), "required": ["p0", "p1", "p2", "p3", "p4", "p5"] });
        assert_eq!(followed(&vec![large; 5]), 5);
    }

    #[test]
    fn a_tagged_argument_that_is_required_twice_is_written_once() {
        let schema = json!({ "type": "object", "properties": { "a": { "type": "string" } }, "required": ["a", "a", "b", "b"] });
        let tools = [Tool { name: "f", parameters: Some(&schema) }];
        let fits = |arguments: &[(&str, &str)]| {
            let grammar = tagged().grammar(&tools, Choice::Auto, false, &Split::off(), &Meter::default()).unwrap();
            let mut m = Matcher::new(grammar).unwrap();
            m.advance(call("f", arguments).as_bytes()).unwrap() && m.may_end()
        };
        assert!(fits(&[("a", "x"), ("b", "y")]) && fits(&[("b", "y"), ("a", "x")]));
        assert!(!fits(&[("a", "x"), ("b", "y"), ("b", "y")]));
    }

    #[test]
    fn calls_are_taken_out_of_the_text() {
        let (text, call, args) = (|s: &str| Out::Text(s.into()), |s: &str| Out::Call(s.into()), |s: &str| Out::Arguments(s.into()));
        let two = "Let me see.\n<tool_call>\n{\"name\": \"a\", \"arguments\": {\"x\": \"}\\\"{\", \"y\": [{}]}}\n</tool_call>\n<tool_call>\n{\"name\": \"b\", \"arguments\": {}}\n</tool_call>";
        let whole = "{\"name\": \"a\\u0062\", \"parameters\": {\"p\": {\"q\": 1}}}";
        for size in 1..12 {
            let expected = vec![text("Let me see.\n"), call("a"), args("{\"x\": \"}\\\"{\", \"y\": [{}]}"), call("b"), args("{}")];
            assert_eq!(read(tags(), two, size), expected, "{size}");
            assert_eq!(read(plain(), whole, size), [call("ab"), args("{\"p\": {\"q\": 1}}")]);
            assert_eq!(read(tags(), "1 <tool> <tool_cal", size), [text("1 <tool> <tool_cal")]);
            assert_eq!(read(plain(), &format!("See {whole}"), size), [text(&format!("See {whole}"))]);
            assert_eq!(read(plain(), "{\"nam", size), [text("{\"nam")]);
            for cut in ["<tool_call>", "<tool_call>\n{\"name\": \"a\"", "<tool_call>\n{\"name\": \"a\", \"arguments\":"] {
                assert_eq!(read(tags(), &format!("Now {cut}"), size), [text(&format!("Now {cut}"))]);
            }
            assert_eq!(read(plain(), "{\"name\": \"a\", ", size), [text("{\"name\": \"a\", ")]);
        }
    }

    #[test]
    fn only_known_tools_with_fitting_arguments_can_be_called() {
        let path = json!({ "type": "object", "properties": { "path": { "type": "string" } }, "required": ["path"] });
        let odd = json!({ "type": "object", "properties": { "n": { "type": "integer", "multipleOf": 3 } } });
        let tools = [Tool { name: "read", parameters: Some(&path) }, Tool { name: "odd", parameters: Some(&odd) }];
        let fits = |format: Arc<Format>, choice, several, split: &Split, reply: &str| {
            let mut m = Matcher::new(format.grammar(&tools, choice, several, split, &Meter::default()).unwrap()).unwrap();
            m.advance(reply.as_bytes()).unwrap() && m.may_end()
        };
        let call = |name: &str, args: &str| format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {args}}}\n</tool_call>");
        let good = call("read", "{\"path\": \"a\"}");
        let (off, maybe, inside) = (Split::off(), Split::maybe(&MARKS[0]), Split::inside(&MARKS[0]));
        assert!(fits(tags(), Choice::Must, false, &off, &good));
        assert!(!fits(tags(), Choice::Must, false, &off, ""));
        assert!(!fits(tags(), Choice::Must, false, &off, &call("write", "{}")));
        assert!(!fits(tags(), Choice::Must, false, &off, &call("read", "{}")));
        // What the grammar cannot express is left to the model.
        assert!(fits(tags(), Choice::Must, false, &off, &call("odd", "{\"n\": 1}")));
        assert!(!fits(tags(), Choice::Must, false, &off, &call("odd", "{\"n\": \"x\"}")));
        assert!(!fits(tags(), Choice::Must, false, &off, &format!("{good}\n{good}")));
        assert!(fits(tags(), Choice::Must, true, &off, &format!("{good}\n{good}")));
        assert!(fits(tags(), Choice::Must, false, &maybe, &format!("<think>\na <</think </b></think>\n\n{good}")));
        assert!(fits(tags(), Choice::Must, false, &maybe, &good));
        assert!(fits(tags(), Choice::Must, false, &inside, &format!("hm</think>\n\n{good}")));
        assert!(!fits(tags(), Choice::Must, false, &inside, &good));
        assert!(fits(tags(), Choice::Auto, false, &off, good.strip_prefix("<tool_call>").unwrap()));
        let plain_call = "{\"name\": \"read\", \"parameters\": {\"path\": \"a\"}}";
        assert!(fits(plain(), Choice::Must, true, &off, plain_call));
        assert!(!fits(plain(), Choice::Must, true, &off, &format!("{plain_call}{plain_call}")));
    }

    #[test]
    fn only_the_largest_schemas_are_left_out() {
        let texts = |n: usize| {
            let properties: serde_json::Map<_, _> =
                (0..n).map(|i| (format!("p{i}"), json!({ "type": "string", "maxLength": 2000 }))).collect();
            json!({ "type": "object", "properties": properties, "required": ["p0"] })
        };
        let small = json!({ "type": "object", "properties": { "path": { "type": "string" } }, "required": ["path"] });
        let (large, larger, invalid) = (texts(10), texts(20), json!({ "type": "object", "properties": 1 }));
        let tool = |name, parameters| Tool { name, parameters: Some(parameters) };
        // Each of these fits alone.
        let tools = [tool("read", &small), tool("larger", &larger), tool("large", &large), tool("odd", &invalid)];
        let split = Split::off();
        let checked = |tools: &[Tool], name: &str| {
            let mut m = Matcher::new(tags().grammar(tools, Choice::Must, false, &split, &Meter::default()).unwrap()).unwrap();
            let call = format!("<tool_call>{{\"name\": \"{name}\", \"arguments\": {{}}}}</tool_call>");
            !m.advance(call.as_bytes()).unwrap()
        };
        assert!(checked(&tools[1..2], "larger") && checked(&tools[2..3], "large"));
        assert_eq!(["read", "larger", "large", "odd"].map(|name| checked(&tools, name)), [true, false, true, false]);
    }

    #[test]
    fn many_costly_tools_take_little_time_together() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let properties: serde_json::Map<_, _> = (0..1500).map(|i| (format!("a{i}"), json!({ "type": "integer" }))).collect();
            let costly = json!({ "type": "object", "properties": properties });
            let names: Vec<String> = (0..300).map(|i| format!("t{i}")).collect();
            let tools: Vec<Tool> = names.iter().map(|name| Tool { name, parameters: Some(&costly) }).collect();
            // A small schema with many parts brings in little text, but takes time.
            let twice = |i: usize| json!({ "allOf": [{ "properties": { "a": { "$ref": format!("#/$defs/a{i}") } } }], "x": i });
            let mut deep = json!({ "type": "object", "properties": { "a": twice(1) } });
            deep["$defs"] = (0..90).map(|i| (format!("a{i}"), twice(i + 1))).collect::<serde_json::Map<_, _>>().into();
            let short: Vec<Tool> = names.iter().map(|name| Tool { name, parameters: Some(&deep) }).collect();
            for tools in [tools, short] {
                let mut m = Matcher::new(tags().grammar(&tools, Choice::Must, false, &Split::off(), &Meter::default()).unwrap()).unwrap();
                assert!(m.advance(b"<tool_call>{\"name\": \"t299\", \"arguments\": {").unwrap());
            }
            tx.send(()).unwrap();
        });
        rx.recv_timeout(std::time::Duration::from_secs(120)).expect("it ends soon");
    }

    #[test]
    fn trying_out_tools_counts_for_the_request() {
        let meter = Meter::default();
        let large = format!("root ::= {}", "[a-z]{0,2000} ".repeat(10));
        let times = (0..).take_while(|_| Grammar::parse_within(&large, &meter).is_ok()).count();
        assert!(times > 1, "{times}");
        let tool = Tool { name: "t", parameters: None };
        assert!(tags().grammar(&[tool], Choice::Must, false, &Split::off(), &meter).is_err());
    }

    #[test]
    fn a_schema_can_follow_reasoning() {
        let fits = |split: &Split, reply: &str| {
            let mut m = Matcher::new(schema_grammar(&json!({ "type": "integer" }), split, &Meter::default()).unwrap()).unwrap();
            m.advance(reply.as_bytes()).unwrap() && m.may_end()
        };
        assert!(fits(&Split::off(), "12") && !fits(&Split::off(), "<think>a</think>12"));
        assert!(fits(&Split::maybe(&MARKS[0]), "12") && fits(&Split::maybe(&MARKS[0]), "<think>a</think>\n\n12"));
        assert!(fits(&Split::inside(&MARKS[0]), "a</think>12") && !fits(&Split::inside(&MARKS[0]), "12"));
    }
}
