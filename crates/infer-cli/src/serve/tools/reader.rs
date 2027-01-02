//! Takes the calls out of a reply as it comes.

use super::super::format::{next, Body, Format, Next, Tags};
use super::super::gemma;
use super::super::say;
use super::super::tagged;
use super::super::text::partial;
use super::{inside, Tool};
use infer_core::schema::{Allowance, Notation, Types};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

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
    /// The tagged arguments that the call has so far.
    written: HashSet<String>,
    /// The argument being read is one of them again. The first one was passed on already, so this one is left out.
    repeated: bool,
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
        Reader {
            format,
            at: At::Text,
            held: String::new(),
            spoke: false,
            types,
            names,
            tool: String::new(),
            written: HashSet::new(),
            repeated: false,
        }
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
                        self.written.clear();
                        self.at = At::Parameters { first: true };
                    }
                }
                At::Parameters { first } => {
                    let first = *first;
                    match self.parameter(first) {
                        None => return out,
                        Some(Some((name, rest))) => {
                            self.repeated = !self.written.insert(name.clone());
                            if self.repeated {
                                say(format_args!("a call has the same argument twice, and only the first one counts"));
                            } else {
                                out.push(Out::Arguments(format!("{}{}: ", if first { "" } else { ", " }, Value::from(name.as_str()))));
                            }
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
                    if kind.is_text() && !self.repeated {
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
                        if self.repeated {
                            continue;
                        }
                        out.push(Out::Arguments(match kind {
                            Kind::Text | Kind::Wrapped => inside(&value) + "\"",
                            Kind::Any(types) => tagged::json(&value, types),
                            Kind::Json => tagged::plain(&value),
                            Kind::Python => tagged::python(&value),
                        }));
                    } else {
                        if !value.is_empty() && !self.repeated {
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
                return (!held.is_empty() && !self.repeated).then_some(Out::Arguments(held));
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
