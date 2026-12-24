//! Tool calls: the grammar that keeps a call readable, and the reader that takes it out of the reply.

use super::text::{partial, Split, END_THINK};
use infer_core::grammar::{Grammar, Meter};
use infer_core::schema::{literal, Allowance, Rules, BASE};
use infer_core::{Code, Error, Result};
use serde_json::Value;
use std::fmt::Write;

/// How a model family writes a call.
#[derive(Debug, PartialEq)]
pub struct Format {
    /// Words of the chat template that ask for this format.
    asks: &'static str,
    open: &'static str,
    /// Whether the call has to be the whole reply.
    alone: bool,
    /// Between `open` and the tool's name.
    before_name: &'static [&'static str],
    arguments: &'static str,
    close: &'static str,
}

const FORMATS: &[Format] = &[
    // Qwen 2.5, Qwen 3, Hermes
    Format {
        asks: r#"{"name": <function-name>, "arguments": <args-"#,
        open: "<tool_call>",
        alone: false,
        before_name: &["{", "\"name\"", ":"],
        arguments: "\"arguments\"",
        close: "</tool_call>",
    },
    // Llama 3.1 and later
    Format {
        asks: r#"{"name": function name, "parameters": dictionary"#,
        open: "{\"name\":",
        alone: true,
        before_name: &[],
        arguments: "\"parameters\"",
        close: "",
    },
];

/// Whether a token with this text is part of how a call is written.
pub fn is_mark(token: &str) -> bool {
    FORMATS.iter().any(|f| f.open == token || f.close == token)
}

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
    pub fn of(template: &str) -> Result<&'static Format> {
        let template = template.replace("\\\"", "\"");
        FORMATS
            .iter()
            .find(|f| template.contains(f.asks))
            .ok_or_else(|| Error::new(Code::Unsupported, "tool calls are not supported for the chat template of this model"))
    }

    /// The grammar of a reply from its first call on. Under [`Choice::Auto`] it starts after the words that open the
    /// call, and under [`Choice::Must`] with the reply.
    pub fn grammar(&self, tools: &[Tool], choice: Choice, several: bool, split: &Split, meter: &Meter) -> Result<Grammar> {
        let mut left = Allowance::default();
        let arguments: Vec<Option<Arguments>> = tools.iter().enumerate().map(|(i, tool)| Arguments::of(i, tool, &mut left)).collect();
        let build = |arguments: &[Option<&Arguments>], meter: &Meter| self.with_arguments(tools, arguments, choice, several, split, meter);
        let mut unchecked = tools.iter().zip(&arguments).filter(|(t, a)| t.parameters.is_some_and(is_object) && a.is_none()).count();
        let all: Vec<Option<&Arguments>> = arguments.iter().map(Option::as_ref).collect();
        // The other half is enough for a grammar without any schema and for the reply.
        let trial = meter.half();
        let mut grammar = build(&all, &trial);
        if grammar.is_err() {
            // The schemas are too much together. The largest go first, and only as many as needed.
            let size = |a: &Arguments| a.grammar(&trial).map_or(usize::MAX, |g| g.size());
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
        let join = |words: &[&str]| words.iter().map(|w| literal(w) + " space ").collect::<String>();
        let mut out = String::new();
        let mut calls = Vec::new();
        for (i, (tool, arguments)) in tools.iter().zip(arguments).enumerate() {
            let arguments = arguments.map_or("json-object", |a| {
                out.push_str(&a.rules);
                &a.start
            });
            let name = literal(&Value::from(tool.name).to_string());
            let _ = writeln!(out, "call-{i} ::= {name} space \",\" space {} space \":\" space {arguments}", literal(self.arguments));
            calls.push(format!("call-{i}"));
        }
        let (open, close) = (literal(self.open), literal(self.close));
        let _ = writeln!(out, "body ::= space {}({}) space \"}}\" space {close}", join(self.before_name), calls.join(" | "));
        let more = if several && !self.alone { format!("(space {open} body)*") } else { String::new() };
        let start = match choice {
            Choice::Auto => String::new(),
            Choice::Must => format!("thinking {open} "),
        };
        Grammar::parse_within(&format!("root ::= {start}body {more}\n{out}{BASE}{}", thinking(split)), meter)
    }
}

/// The rules for the arguments of one tool.
struct Arguments {
    start: String,
    rules: String,
}

impl Arguments {
    /// None if any object will do, or the schema is no use.
    fn of(i: usize, tool: &Tool, left: &mut Allowance) -> Option<Arguments> {
        let schema = tool.parameters.filter(|p| is_object(p))?;
        let mut rules = Rules::new(schema, false, format!("t{i}-"), left);
        let start = rules.value(schema).ok()?;
        Some(Arguments { start, rules: rules.finish() })
    }

    fn grammar(&self, meter: &Meter) -> Result<Grammar> {
        Grammar::parse_within(&format!("root ::= {}\n{}{BASE}", self.start, self.rules), meter)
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
    let block = match split {
        s if s.is_reasoning() => "in-0 blank",
        s if s.may_open() => "(\"<think>\" in-0 blank)?",
        _ => "\"\"",
    };
    let mut out = format!("thinking ::= {block}\nblank ::= [ \\n]{{0,4}}\nin-0 ::= [^<] in-0 | \"<\" in-1\n");
    // Each rule has seen one more character of the closing tag.
    let tag: Vec<char> = END_THINK.chars().collect();
    for (i, c) in tag.iter().enumerate().skip(1) {
        let next = if i + 1 == tag.len() { String::new() } else { format!("in-{}", i + 1) };
        let _ = writeln!(out, "in-{i} ::= \"{c}\" {next} | \"<\" in-1 | [^<{c}] in-0");
    }
    out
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
    Arguments {
        depth: usize,
        quoted: bool,
        escaped: bool,
    },
    /// After a call.
    Between,
}

/// Separates the calls in a reply from its text.
pub struct Reader {
    format: &'static Format,
    at: At,
    held: String,
    /// Text that is not white space was shown, so a call can no longer be the whole reply.
    spoke: bool,
}

impl Reader {
    pub fn new(format: &'static Format) -> Reader {
        Reader { format, at: At::Text, held: String::new(), spoke: false }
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
                At::Head => {
                    let Some((name, end)) = self.head() else { return out };
                    self.held.drain(..end);
                    out.push(Out::Call(name));
                    self.at = At::Arguments { depth: 0, quoted: false, escaped: false };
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
                At::Between => {
                    let Some(i) = self.held.find(self.format.open).filter(|_| !self.format.alone) else { return out };
                    self.held.drain(..i + self.format.open.len());
                    self.at = At::Head;
                }
            }
        }
    }

    /// The text held back, once no more follows. A call that was cut off before its arguments is text too.
    pub fn finish(&mut self) -> Option<Out> {
        let text = match self.at {
            At::Text => std::mem::take(&mut self.held),
            At::Head => self.not_a_call(),
            At::Arguments { .. } | At::Between => String::new(),
        };
        (!text.is_empty()).then_some(Out::Text(text))
    }

    /// Takes the text up to a call out of what is held, and tells whether a call begins there.
    fn text(&mut self) -> (String, bool) {
        let open = self.format.open;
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
        let mut at = 0;
        for word in self.format.before_name {
            at = skip(at, word)?;
        }
        at = skip(at, "")?;
        let mut names = serde_json::Deserializer::from_str(&self.held[at..]).into_iter::<String>();
        let name = names.next()?.ok()?;
        at += names.byte_offset();
        for word in [",", self.format.arguments, ":"] {
            at = skip(at, word)?;
        }
        at = skip(at, "")?;
        (at < self.held.len()).then_some((name, at))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infer_core::grammar::Matcher;
    use serde_json::json;

    fn tags() -> &'static Format {
        Format::of(r#"{\"name\": <function-name>, \"arguments\": <args-json-object>}"#).unwrap()
    }

    fn plain() -> &'static Format {
        Format::of(r#"{"name": function name, "parameters": dictionary of argument name and its value}"#).unwrap()
    }

    /// Reads `reply` in pieces of `size` characters and joins the pieces of each kind.
    fn read(format: &'static Format, reply: &str, size: usize) -> Vec<Out> {
        let mut reader = Reader::new(format);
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
        let fits = |format: &Format, choice, several, split: &Split, reply: &str| {
            let mut m = Matcher::new(format.grammar(&tools, choice, several, split, &Meter::default()).unwrap()).unwrap();
            m.advance(reply.as_bytes()).unwrap() && m.may_end()
        };
        let call = |name: &str, args: &str| format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {args}}}\n</tool_call>");
        let good = call("read", "{\"path\": \"a\"}");
        let (off, maybe, inside) = (Split::off(), Split::maybe(), Split::inside());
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
        rx.recv_timeout(std::time::Duration::from_secs(30)).expect("it ends soon");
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
        assert!(fits(&Split::maybe(), "12") && fits(&Split::maybe(), "<think>a</think>\n\n12"));
        assert!(fits(&Split::inside(), "a</think>12") && !fits(&Split::inside(), "12"));
    }
}
