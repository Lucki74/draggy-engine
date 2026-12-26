//! The grammar of a reply that can hold calls, or that has to fit a schema.

use super::super::format::{self, Body, Format};
use super::super::say;
use super::super::tagged::{self, until};
use super::super::text::Split;
use super::{Choice, Tool};
use infer_core::grammar::{Grammar, Meter};
use infer_core::schema::{literal, Allowance, Rules, BASE};
use infer_core::Result;
use serde_json::Value;
use std::fmt::Write;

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
            say(format_args!("no check of the arguments of {unchecked} of {} tools: invalid or too large schemas", tools.len()));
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
        let header = split.marks().header;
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
        // With headers each call is a message of its own, and its header says the name as well.
        let head = header.map(|h| {
            let names: Vec<String> = tools.iter().map(|t| literal(&self.written(t.name))).collect();
            format!("{} ({}) {} ", literal(h.to), names.join(" | "), literal(h.end))
        });
        let before_next = match (&head, header) {
            (Some(head), Some(h)) => format!("{} {head}", literal(&[split.marks().end, h.start].concat())),
            _ => "space ".to_string(),
        };
        let more = if anew { format!("({before_next}{open} body)*") } else { String::new() };
        let start = match choice {
            Choice::Auto => String::new(),
            Choice::Must => format!("thinking {}{open} ", head.unwrap_or_default()),
        };
        Grammar::parse_within(&format!("root ::= {start}body {more}\n{out}{}{}", self.base(), thinking(split)), meter)
    }

    /// The rules that the arguments of every tool can use.
    fn base(&self) -> String {
        self.notation().base() + &self.tags().map_or(String::new(), tagged::base)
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
    let then = marks.header.map_or("blank".to_string(), |h| literal(h.start));
    let block = match split {
        s if s.is_reasoning() => format!("in {then}"),
        s if s.may_open() => format!("({} in {then})?", literal(marks.open)),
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
        say(format_args!("the reply is not held to these words of its JSON schema: {}", words.join(", ")));
    }
    let header = split.marks().header.map_or(String::new(), |h| literal(&h.user()));
    Grammar::parse_within(&format!("root ::= thinking {header} {start}\n{}{BASE}{}", rules.finish(), thinking(split)), meter)
}
