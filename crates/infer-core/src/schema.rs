//! Writes a JSON schema as a GBNF grammar, with the white space and the key order of llama.cpp: required keys first,
//! then the optional ones, each in the order of the schema.

use crate::error::{Code, Error, Result};
use serde::de::IgnoredAny;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write;

/// White space is limited, so that a model cannot fill its reply with it.
pub const BASE: &str = r#"space ::= | " " | "\n"{1,2} [ \t]{0,20}
json-char ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
json-string ::= "\"" json-char* "\""
json-whole ::= "-"? ("0" | [1-9] [0-9]{0,15})
json-integer ::= json-whole
json-number ::= json-whole ("." [0-9]{1,16})? ([eE] [-+]? [0-9]{1,3})?
json-boolean ::= "true" | "false"
json-null ::= "null"
json-object ::= "{" space (json-string ":" space json-value ("," space json-string ":" space json-value)*)? space "}"
json-array ::= "[" space (json-value ("," space json-value)*)? space "]"
json-value ::= json-object | json-array | json-string | json-number | json-boolean | json-null
"#;

/// The rules of [`BASE`] for the way Gemma 4 writes values: texts stand between two `<|"|>` as they are, and keys mostly
/// without quotes.
const GEMMA: &str = r#"json-string ::= "<|\"|>" text-0
text-0 ::= [^<] text-0 | "<" text-1
text-1 ::= [^<|] text-0 | "<" text-1 | "|" text-2
text-2 ::= [^<"] text-0 | "<" text-1 | "\"" text-3
text-3 ::= [^<|] text-0 | "<" text-1 | "|" text-4
text-4 ::= [^<>] text-0 | "<" text-1 | ">"
json-key ::= [^\x00-\x20\x7F"'<:,{}\[\]] [^\x00-\x1F\x7F"'<:,{}\[\]]{0,63} | json-string
"#;

/// How the values under a schema are written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Notation {
    Json,
    /// As in the tool calls of Gemma 4.
    Gemma,
}

impl Notation {
    /// What stands before and after a text of Gemma.
    pub const GEMMA_QUOTE: &'static str = "<|\"|>";

    /// The rules that those of a schema build on.
    pub fn base(self) -> String {
        let lines = |keep: &dyn Fn(&str) -> bool| BASE.lines().filter(|l| keep(l)).flat_map(|l| [l, "\n"]).collect::<String>();
        match self {
            Notation::Json => BASE.into(),
            Notation::Gemma => {
                let own = lines(&|l| !l.starts_with("json-char ") && !l.starts_with("json-string "));
                own.replace("json-string \":\"", "json-key \":\"") + GEMMA
            }
        }
    }

    fn quote(self) -> &'static str {
        match self {
            Notation::Json => "\"",
            Notation::Gemma => Notation::GEMMA_QUOTE,
        }
    }

    /// The rule for any key of an object.
    fn any_key(self) -> &'static str {
        match self {
            Notation::Json => "json-string",
            Notation::Gemma => "json-key",
        }
    }

    /// Whether Gemma can write a key without quotes. Its template does that with all of them, which some would not survive.
    fn is_plain(name: &str) -> bool {
        !name.is_empty() && !name.contains([':', ',', '{', '}', '[', ']', '<', '"', '\'']) && name.trim() == name
    }

    /// The key of an object.
    pub fn key(self, name: &str) -> String {
        match self {
            Notation::Json => Value::from(name).to_string(),
            Notation::Gemma if Notation::is_plain(name) => name.into(),
            Notation::Gemma => format!("{0}{name}{0}", self.quote()),
        }
    }

    /// A value without any white space.
    fn write(self, value: &Value) -> String {
        match (self, value) {
            (Notation::Gemma, Value::String(text)) => format!("{0}{text}{0}", self.quote()),
            (Notation::Gemma, Value::Array(items)) => {
                format!("[{}]", items.iter().map(|v| self.write(v)).collect::<Vec<_>>().join(","))
            }
            (Notation::Gemma, Value::Object(members)) => {
                let members = members.iter().map(|(name, v)| format!("{}:{}", self.key(name), self.write(v)));
                format!("{{{}}}", members.collect::<Vec<_>>().join(","))
            }
            _ => value.to_string(),
        }
    }
}

/// Words that narrow a value down in a way the grammar does not follow, as in llama.cpp. Any other word is a note.
const SKIPPED: &[&str] = &[
    "$ref",
    "additionalItems",
    "additionalProperties",
    "allOf",
    "anyOf",
    "contains",
    "dependentRequired",
    "dependentSchemas",
    "else",
    "exclusiveMaximum",
    "exclusiveMinimum",
    "format",
    "if",
    "items",
    "maxContains",
    "maxItems",
    "maxLength",
    "maxProperties",
    "maximum",
    "minContains",
    "minItems",
    "minLength",
    "minProperties",
    "minimum",
    "multipleOf",
    "not",
    "oneOf",
    "pattern",
    "patternProperties",
    "prefixItems",
    "properties",
    "propertyNames",
    "required",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
    "uniqueItems",
];

/// Whether a word says something about which values fit. Any other word is a note.
fn narrows(word: &str) -> bool {
    ["type", "const", "enum"].contains(&word) || SKIPPED.contains(&word)
}

/// Makes `known` ask for what `more` asks too. It stays one flat list, so that many parts do not nest deeply.
fn require_both(known: &mut Value, more: &Value) {
    let says_nothing =
        |schema: &Value| *schema == Value::Bool(true) || schema.as_object().is_some_and(|words| !words.keys().any(|word| narrows(word)));
    if known == more || says_nothing(more) {
        return;
    }
    if says_nothing(known) {
        *known = more.clone();
    } else if let Some(Value::Array(parts)) =
        known.as_object_mut().filter(|words| words.len() == 1).and_then(|words| words.get_mut("allOf"))
    {
        parts.push(more.clone());
    } else {
        let parts = Value::Array(vec![known.take(), more.clone()]);
        *known = Value::Object(Map::from_iter([("allOf".into(), parts)]));
    }
}

/// The words that are followed for a type.
fn followed(kind: &str) -> &'static [&'static str] {
    match kind {
        "object" => &["properties", "required", "additionalProperties"],
        "array" => &["items", "prefixItems", "minItems", "maxItems"],
        "string" => &["minLength", "maxLength", "format", "pattern"],
        "integer" => &["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"],
        _ => &[],
    }
}

const DATE: &str = r#"[0-9]{4} "-" ("0" [1-9] | "1" [0-2]) "-" ("0" [1-9] | [12] [0-9] | "3" [01])"#;
const TIME: &str =
    r#"([01] [0-9] | "2" [0-3]) (":" [0-5] [0-9]){2} ("." [0-9]{3})? ("Z" | [+\-] ([01] [0-9] | "2" [0-3]) ":" [0-5] [0-9])"#;
const UUID: &str = r#"[0-9a-fA-F]{8} ("-" [0-9a-fA-F]{4}){3} "-" [0-9a-fA-F]{12}"#;

/// The kinds of value that a schema allows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Types(u8);

impl Types {
    pub const ANY: Types = Types(63);
    const NAMES: [&'static str; 6] = ["string", "null", "boolean", "number", "object", "array"];
    /// Schemas looked at for one answer. References can bring in more than anyone would write.
    const MOST: usize = 1000;

    fn named(name: &str) -> Types {
        let name = if name == "integer" { "number" } else { name };
        Types::NAMES.iter().position(|n| *n == name).map_or(Types::ANY, |i| Types(1 << i))
    }

    fn of_value(value: &Value) -> Types {
        Types::named(match value {
            Value::String(_) => "string",
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Number(_) => "number",
            Value::Object(_) => "object",
            Value::Array(_) => "array",
        })
    }

    /// The kind of the value in `json`, or None if that is not JSON. A number may be larger than Rust can hold.
    pub fn of_json(json: &str) -> Option<Types> {
        serde_json::from_str::<IgnoredAny>(json).ok()?;
        Some(Types::named(match json.trim_start().as_bytes()[0] {
            b'"' => "string",
            b'n' => "null",
            b't' | b'f' => "boolean",
            b'{' => "object",
            b'[' => "array",
            _ => "number",
        }))
    }

    /// `schema` is a part of `root`, where its references point.
    pub fn of(root: &Value, schema: &Value, left: &mut Allowance) -> Result<Types> {
        Types::look(root, schema, &mut { Types::MOST }, left)
    }

    fn look(root: &Value, schema: &Value, steps: &mut usize, left: &mut Allowance) -> Result<Types> {
        left.take(1, 0)?;
        if *steps == 0 {
            return Ok(Types::ANY);
        }
        *steps -= 1;
        let any_of = |all: &mut dyn Iterator<Item = Types>| all.fold(Types(0), |a, b| Types(a.0 | b.0));
        let list = |word: &str| schema.get(word).and_then(Value::as_array);
        if let Some(target) = schema.get("$ref") {
            let target = target.as_str().unwrap_or_default();
            left.take(0, target.len())?;
            return target_of(root, target).map_or(Ok(Types::ANY), |s| Types::look(root, s, steps, left));
        }
        if let Some(value) = schema.get("const") {
            return Ok(Types::of_value(value));
        }
        if let Some(values) = list("enum") {
            left.take(values.len(), 0)?;
            return Ok(any_of(&mut values.iter().map(Types::of_value)));
        }
        let own = match schema.get("type") {
            Some(Value::String(name)) => Types::named(name),
            Some(Value::Array(names)) => {
                left.take(names.len(), 0)?;
                any_of(&mut names.iter().filter_map(Value::as_str).map(Types::named))
            }
            _ if schema.get("properties").is_some() => Types::named("object"),
            _ if schema.get("items").or(schema.get("prefixItems")).is_some() => Types::named("array"),
            _ => match list("anyOf").or(list("oneOf")) {
                Some(branches) => {
                    branches.iter().try_fold(Types(0), |all, s| Ok::<_, Error>(Types(all.0 | Types::look(root, s, steps, left)?.0)))?
                }
                None => Types::ANY,
            },
        };
        list("allOf").into_iter().flatten().try_fold(own, |all, s| Ok(Types(all.0 & Types::look(root, s, steps, left)?.0)))
    }

    /// The texts a schema chooses from, if it allows nothing else.
    pub fn texts<'a>(root: &'a Value, schema: &'a Value, left: &mut Allowance) -> Result<Option<Vec<&'a str>>> {
        let mut schema = schema;
        for _ in 0..MAX_DEPTH {
            let Some(target) = schema.get("$ref") else { break };
            let target = target.as_str().unwrap_or_default();
            left.take(1, target.len())?;
            let Some(next) = target_of(root, target) else { return Ok(None) };
            schema = next;
        }
        let one = schema.get("const").map(std::slice::from_ref);
        let values = one.or(schema.get("enum").and_then(Value::as_array).map(Vec::as_slice)).unwrap_or_default();
        left.take(values.len(), 0)?;
        Ok(values.iter().map(Value::as_str).collect::<Option<Vec<_>>>().filter(|texts| !texts.is_empty()))
    }

    pub fn has_text(self) -> bool {
        self.meets(Types::named("string"))
    }

    pub fn only_text(self) -> bool {
        self == Types::named("string")
    }

    /// Whether some value fits both.
    pub fn meets(self, other: Types) -> bool {
        self.0 & other.0 != 0
    }
}

fn target_of<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    reference.strip_prefix('#').and_then(|path| root.pointer(path))
}

/// What the schemas of one request may still turn into, all of them together. A short schema can bring in the same part any
/// number of times.
pub struct Allowance {
    /// Counted again each time a reference brings them in.
    parts: usize,
    /// Bytes of grammar, and of text that `allOf` copies.
    text: usize,
}

impl Default for Allowance {
    fn default() -> Allowance {
        Allowance { parts: 100_000, text: 4 << 20 }
    }
}

impl Allowance {
    pub fn take(&mut self, parts: usize, text: usize) -> Result<()> {
        match (self.parts.checked_sub(parts), self.text.checked_sub(text)) {
            (Some(parts), Some(text)) => *self = Allowance { parts, text },
            _ => {
                *self = Allowance { parts: 0, text: 0 };
                return Err(invalid("it is too large"));
            }
        }
        Ok(())
    }
}

/// The parts of a value and the bytes of text in it.
fn weight(value: &Value) -> (usize, usize) {
    let sum = |values: &mut dyn Iterator<Item = &Value>| values.map(weight).fold((1, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    match value {
        Value::String(text) => (1, text.len()),
        Value::Array(items) => sum(&mut items.iter()),
        Value::Object(members) => {
            let (parts, text) = sum(&mut members.values());
            (parts, text + members.keys().map(String::len).sum::<usize>())
        }
        _ => (1, 0),
    }
}

/// Makes the rules for one schema.
pub struct Rules<'a> {
    out: String,
    /// How much of `out` the allowance has paid for.
    paid: usize,
    left: &'a mut Allowance,
    count: usize,
    /// In front of every rule name, to keep several sets apart.
    prefix: String,
    /// Where `$ref` looks things up.
    root: &'a Value,
    refs: HashMap<String, String>,
    /// The rule of each `allOf` so far, by its text.
    joined: HashMap<String, String>,
    /// Refuse what llama.cpp follows and this does not. Otherwise such a part is left open.
    strict: bool,
    notation: Notation,
    depth: usize,
    skipped: BTreeSet<&'static str>,
}

/// How deep a schema may be nested, with its references followed.
const MAX_DEPTH: usize = 100;
/// The largest count a grammar takes.
const MAX_COUNT: u64 = 2000;

/// A GBNF literal.
pub fn literal(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out + "\""
}

/// A character in a GBNF set of them.
pub fn in_set(c: char) -> String {
    match c {
        '\n' => "\\n".into(),
        '\r' => "\\r".into(),
        '\t' => "\\t".into(),
        '\\' | ']' | '[' | '-' | '^' => format!("\\{c}"),
        c => c.into(),
    }
}

fn unsupported(word: &str) -> Error {
    Error::new(Code::Unsupported, format!("the JSON schema keyword '{word}' is not supported"))
}

fn invalid(message: &str) -> Error {
    Error::new(Code::Invalid, format!("the JSON schema is not valid: {message}"))
}

impl<'a> Rules<'a> {
    pub fn new(root: &'a Value, strict: bool, prefix: String, left: &'a mut Allowance) -> Rules<'a> {
        let (out, refs, joined, skipped) = (String::new(), HashMap::new(), HashMap::new(), BTreeSet::new());
        Rules { out, paid: 0, left, count: 0, prefix, root, refs, joined, strict, notation: Notation::Json, depth: 0, skipped }
    }

    pub fn written_in(self, notation: Notation) -> Rules<'a> {
        Rules { notation, ..self }
    }

    /// What is left for more rules, and for what the caller writes itself.
    pub fn allowance(&mut self) -> &mut Allowance {
        self.left
    }

    /// The words so far that the grammar does not follow.
    pub fn skipped(&self) -> &BTreeSet<&'static str> {
        &self.skipped
    }

    fn skip(&mut self, word: &str) {
        self.skipped.extend(SKIPPED.iter().find(|w| **w == word));
    }

    /// Leaves out a word that llama.cpp follows, which is an error if the caller relies on it.
    fn lack(&mut self, word: &str) -> Result<()> {
        self.skip(word);
        if self.strict {
            Err(unsupported(word))
        } else {
            Ok(())
        }
    }

    /// The rules made so far. They need those of [`Notation::base`].
    pub fn finish(self) -> String {
        self.out
    }

    fn name(&mut self) -> String {
        self.count += 1;
        format!("{}v{}", self.prefix, self.count)
    }

    fn rule(&mut self, body: &str) -> String {
        let name = self.name();
        let _ = writeln!(self.out, "{name} ::= {body}");
        name
    }

    /// Adds the rules for a value and returns the name of the one it starts with.
    pub fn value(&mut self, schema: &Value) -> Result<String> {
        if self.depth == MAX_DEPTH {
            return Err(invalid("it is nested too deeply"));
        }
        self.left.take(1, 0)?;
        self.depth += 1;
        let rule = self.exact(schema);
        self.depth -= 1;
        self.left.take(0, self.out.len() - self.paid)?;
        self.paid = self.out.len();
        match rule {
            Err(e) if e.code == Code::Unsupported && !self.strict => Ok("json-value".into()),
            other => other,
        }
    }

    fn exact(&mut self, schema: &Value) -> Result<String> {
        let schema = match schema {
            Value::Bool(true) => return Ok("json-value".into()),
            Value::Object(schema) => schema,
            _ => return Err(invalid("a schema must be an object")),
        };
        let mut follow = |words: &[&str]| {
            let others = schema.keys().filter(|w| *w != "type" && !words.contains(&w.as_str()));
            others.for_each(|w| self.skip(w));
        };
        if let Some(target) = schema.get("$ref") {
            follow(&["$ref"]);
            return self.reference(target.as_str().ok_or_else(|| invalid("'$ref' must be text"))?);
        }
        if let Some(value) = schema.get("const") {
            follow(&[]);
            return Ok(self.rule(&literal(&self.notation.write(value))));
        }
        if let Some(values) = schema.get("enum") {
            follow(&[]);
            let values = values.as_array().filter(|v| !v.is_empty()).ok_or_else(|| invalid("'enum' must be a list of values"))?;
            let values: Vec<String> = values.iter().map(|v| literal(&self.notation.write(v))).collect();
            return Ok(self.rule(&values.join(" | ")));
        }
        if schema.contains_key("allOf") {
            return self.all_of(schema);
        }
        // Next to properties, these mostly say which of them go together.
        if let Some(word) = ["anyOf", "oneOf"].into_iter().find(|w| schema.contains_key(*w) && !schema.contains_key("properties")) {
            follow(&[word]);
            let branches = schema[word].as_array().filter(|b| !b.is_empty());
            let branches = branches.ok_or_else(|| invalid("'anyOf' and 'oneOf' must be lists of schemas"))?;
            let branches = branches.iter().map(|b| self.value(b)).collect::<Result<Vec<_>>>()?;
            return Ok(self.rule(&branches.join(" | ")));
        }
        let mut kinds = match schema.get("type") {
            Some(Value::String(kind)) => vec![kind.as_str()],
            // There are seven types.
            Some(Value::Array(kinds)) if (1..=7).contains(&kinds.len()) => {
                kinds.iter().map(Value::as_str).collect::<Option<_>>().ok_or_else(|| invalid("a type must be text"))?
            }
            Some(_) => return Err(invalid("'type' must be text or a list of different texts")),
            None if schema.contains_key("properties") => vec!["object"],
            None if schema.contains_key("items") || schema.contains_key("prefixItems") => vec!["array"],
            None => {
                follow(&[]);
                return Ok("json-value".into());
            }
        };
        follow(&kinds.iter().flat_map(|k| followed(k)).copied().collect::<Vec<_>>());
        // An array that must hold items and may hold none can't exist, so only the other types fit.
        let no_items = schema.get("items") == Some(&Value::Bool(false)) && !schema.contains_key("prefixItems");
        let needs_items = schema.get("minItems").and_then(Value::as_u64).is_some_and(|least| least > 0);
        if no_items && needs_items && kinds.iter().any(|kind| *kind != "array") {
            kinds.retain(|kind| *kind != "array");
        }
        let names = kinds.into_iter().map(|kind| self.typed(kind, schema)).collect::<Result<Vec<_>>>()?;
        Ok(match names.len() {
            1 => names[0].clone(),
            _ => self.rule(&names.join(" | ")),
        })
    }

    fn target(&mut self, reference: &str) -> Result<&'a Value> {
        self.left.take(0, reference.len())?;
        target_of(self.root, reference).ok_or_else(|| unsupported("$ref to another document"))
    }

    fn all_of(&mut self, schema: &Map<String, Value>) -> Result<String> {
        let mut schema = schema.clone();
        if let Some(Value::Array(parts)) = schema.get_mut("allOf") {
            let mut known = HashSet::new();
            parts.retain(|part| known.insert(part.to_string()));
        }
        let text = Value::Object(schema.clone()).to_string();
        self.left.take(0, text.len())?;
        if let Some(name) = self.joined.get(&text) {
            return Ok(name.clone());
        }
        let whole = self.merged(&schema)?;
        // Known before its rules are made, because a property of two parts can ask for the same two again.
        let name = self.name();
        self.joined.insert(text, name.clone());
        let value = self.value(&Value::Object(whole))?;
        self.define(name, &value)
    }

    /// The parts of an `allOf` and what stands next to it as one schema.
    fn merged(&mut self, schema: &Map<String, Value>) -> Result<Map<String, Value>> {
        let parts = schema["allOf"].as_array().ok_or_else(|| invalid("'allOf' must be a list of schemas"))?;
        let mut whole = Map::new();
        self.join(&mut whole, schema)?;
        whole.remove("allOf");
        for part in parts {
            let mut part = part;
            let mut followed = 0;
            while let Some(reference) = part.get("$ref").and_then(Value::as_str) {
                if followed == MAX_DEPTH {
                    return Err(invalid("it is nested too deeply"));
                }
                part = self.target(reference)?;
                followed += 1;
            }
            self.join(&mut whole, part.as_object().ok_or_else(|| invalid("a schema must be an object"))?)?;
        }
        Ok(whole)
    }

    /// Adds what `part` says to `whole`.
    fn join(&mut self, whole: &mut Map<String, Value>, part: &Map<String, Value>) -> Result<()> {
        self.left.take(part.len(), 0)?;
        for (word, value) in part {
            if !narrows(word) {
                continue;
            }
            let (parts, text) = weight(value);
            self.left.take(parts, text)?;
            match (whole.get_mut(word), value) {
                (None, _) => {
                    whole.insert(word.clone(), value.clone());
                }
                (Some(Value::Object(all)), Value::Object(more)) if word == "properties" => {
                    for (name, property) in more {
                        match all.get_mut(name) {
                            Some(known) => require_both(known, property),
                            None => {
                                all.insert(name.clone(), property.clone());
                            }
                        }
                    }
                }
                (Some(Value::Array(all)), Value::Array(more)) if word == "required" || word == "allOf" => all.extend(more.iter().cloned()),
                (Some(known), _) if known == value => {}
                _ => self.lack("allOf")?,
            }
        }
        Ok(())
    }

    fn reference(&mut self, target: &str) -> Result<String> {
        if let Some(name) = self.refs.get(target) {
            return Ok(name.clone());
        }
        let found = self.target(target)?;
        // Known before its rules are made, because it can refer to itself.
        let name = self.name();
        self.refs.insert(target.into(), name.clone());
        let value = self.value(found)?;
        self.define(name, &value)
    }

    /// Writes the rule of a name that was given out before.
    fn define(&mut self, name: String, value: &str) -> Result<String> {
        if value == name {
            return Err(invalid("a '$ref' refers to itself"));
        }
        let _ = writeln!(self.out, "{name} ::= {value}");
        Ok(name)
    }

    /// The counts under two words of the schema, if one of them is there.
    fn bounds(&mut self, schema: &Map<String, Value>, least: &str, most: &str) -> Result<Option<(u64, Option<u64>)>> {
        let get = |word: &str| {
            let count = |v: &Value| v.as_u64().ok_or_else(|| invalid(&format!("'{word}' must be a whole number")));
            schema.get(word).map(count).transpose()
        };
        let (mut low, mut high) = (get(least)?.unwrap_or(0), get(most)?);
        if high.is_some_and(|high| high < low) {
            return Err(invalid("a maximum is below its minimum"));
        }
        if low > MAX_COUNT {
            self.lack(least)?;
            low = 0;
        }
        if high.is_some_and(|high| high > MAX_COUNT) {
            self.skip(most);
            high = None;
        }
        Ok((low > 0 || high.is_some()).then_some((low, high)))
    }

    fn typed(&mut self, kind: &str, schema: &Map<String, Value>) -> Result<String> {
        let times = |(least, most): (u64, Option<u64>)| format!("{{{least},{}}}", most.map_or(String::new(), |m| m.to_string()));
        match kind {
            "object" => self.object(schema),
            "array" => {
                if let Some(Value::Array(items)) = schema.get("prefixItems").or(schema.get("items")) {
                    let items = items.iter().map(|item| self.value(item)).collect::<Result<Vec<_>>>()?;
                    return Ok(self.rule(&format!("\"[\" space {} space \"]\"", items.join(" \",\" space "))));
                }
                if schema.get("items") == Some(&Value::Bool(false)) {
                    if self.bounds(schema, "minItems", "maxItems")?.is_some_and(|(least, _)| least > 0) {
                        return Err(invalid("'minItems' asks for items and 'items' allows none"));
                    }
                    return Ok(self.rule("\"[\" space \"]\""));
                }
                let item = schema.get("items").map_or(Ok("json-value".into()), |items| self.value(items))?;
                let (least, most) = self.bounds(schema, "minItems", "maxItems")?.unwrap_or((0, None));
                let more = times((least.saturating_sub(1), most.map(|m| m.saturating_sub(1))));
                let some = format!("{item} (\",\" space {item}){more}");
                let items = match (least, most) {
                    (_, Some(0)) => String::new(),
                    (0, _) => format!("({some})?"),
                    _ => some,
                };
                Ok(self.rule(&format!("\"[\" space {items} space \"]\"")))
            }
            "string" => self.string(schema, times),
            "integer" => {
                let (low, high) = limits(schema)?;
                Ok(match (low, high) {
                    (None, None) => "json-integer".into(),
                    _ => {
                        let between = between(low, high)?;
                        self.rule(&between)
                    }
                })
            }
            "number" | "boolean" | "null" => Ok(format!("json-{kind}")),
            _ => Err(invalid("a type is unknown")),
        }
    }

    fn string(&mut self, schema: &Map<String, Value>, times: impl Fn((u64, Option<u64>)) -> String) -> Result<String> {
        if schema.contains_key("pattern") {
            self.skip("pattern");
        }
        let form = match schema.get("format").and_then(Value::as_str) {
            Some("date") => DATE.into(),
            Some("time") => TIME.into(),
            Some("date-time") => format!("{DATE} \"T\" {TIME}"),
            Some("uuid") => UUID.into(),
            other => {
                other.into_iter().for_each(|_| self.skip("format"));
                match self.bounds(schema, "minLength", "maxLength")? {
                    None => return Ok("json-string".into()),
                    // Its texts have no characters of their own that could be counted.
                    Some(_) if self.notation == Notation::Gemma => {
                        self.skip("minLength");
                        return Ok("json-string".into());
                    }
                    Some(bounds) => format!("json-char{}", times(bounds)),
                }
            }
        };
        let quote = literal(self.notation.quote());
        Ok(self.rule(&format!("{quote} {form} {quote}")))
    }

    /// The rule for any key but `names`. A key that begins like one of them gets no `\u`, which could spell the rest of it.
    /// Gemma writes such a key without quotes, as a name in quotes is the same name.
    fn other_key(&mut self, names: &[&str]) -> Result<String> {
        if names.is_empty() {
            return Ok(self.notation.any_key().into());
        }
        // A part of the names for each beginning that some of them share.
        self.left.take(0, names.iter().map(|n| 40 * n.len()).sum())?;
        let mut parts: Vec<(BTreeMap<char, usize>, bool)> = vec![Default::default()];
        for name in names.iter().filter(|n| self.notation == Notation::Json || Notation::is_plain(n)) {
            let mut at = 0;
            for c in name.chars() {
                let new = parts.len();
                at = *parts[at].0.entry(c).or_insert(new);
                if at == new {
                    parts.push(Default::default());
                }
            }
            parts[at].1 = true;
        }
        // What ends a key, what follows once it is no name any more, and what no key holds.
        let (end, rest, never) = match self.notation {
            Notation::Json => ("\"\\\"\"", self.rule("json-char* \"\\\"\""), "\"\\\\\\x7F"),
            Notation::Gemma => ("\"\"", self.rule("[^\\x00-\\x1F\\x7F\"'<:,{}\\[\\]]{0,63}"), "\\x7F\"'<:,{}\\[\\]"),
        };
        let wide = self.rule(&format!("[^\\x00-\\x7F] {rest}"));
        let mut rules = vec![String::new(); parts.len()];
        for (i, (next, whole)) in parts.iter().enumerate().rev() {
            let others: String = next.keys().map(|c| in_set(*c)).collect();
            // White space at the start or the end of a key doesn't count for Gemma.
            let blank = if self.notation == Notation::Gemma && (i == 0 || *whole) { " " } else { "" };
            let mut body = match next.keys().all(char::is_ascii) {
                true => format!("[^\\x00-\\x1F{never}{blank}{others}\u{80}-\u{10FFFF}] {rest} | {wide}"),
                false => format!("[^\\x00-\\x1F{never}{blank}{others}] {rest}"),
            };
            if self.notation == Notation::Json {
                let known = |short: &char| {
                    next.contains_key(match short {
                        'b' => &'\x08',
                        'f' => &'\x0c',
                        'n' => &'\n',
                        'r' => &'\r',
                        't' => &'\t',
                        c => c,
                    })
                };
                let free: String = "\"\\/bfnrt".chars().filter(|short| !known(short)).map(in_set).collect();
                if !free.is_empty() {
                    let _ = write!(body, " | \"\\\\\" [{free}] {rest}");
                }
            }
            for (c, part) in next {
                let c = Value::from(c.to_string()).to_string();
                let _ = write!(body, " | {} {}", literal(&c[1..c.len() - 1]), rules[*part]);
            }
            // The empty key of Gemma would be no key.
            if !whole && (i > 0 || self.notation == Notation::Json) {
                let _ = write!(body, " | {end}");
            }
            rules[i] = self.rule(&body);
        }
        Ok(match self.notation {
            Notation::Json => self.rule(&format!("{end} {}", rules[0])),
            Notation::Gemma => rules.swap_remove(0),
        })
    }

    fn object(&mut self, schema: &Map<String, Value>) -> Result<String> {
        let none = Map::new();
        let properties = match schema.get("properties") {
            None => &none,
            Some(p) => p.as_object().ok_or_else(|| invalid("'properties' must be an object"))?,
        };
        let mut names: Vec<&str> = match schema.get("required") {
            None => Vec::new(),
            Some(r) => {
                let names = r.as_array().and_then(|r| r.iter().map(Value::as_str).collect());
                names.ok_or_else(|| invalid("'required' must be a list of names"))?
            }
        };
        let mut required = HashSet::new();
        names.retain(|name| required.insert(*name));
        let others = match schema.get("additionalProperties") {
            None if properties.is_empty() && required.is_empty() => return Ok("json-object".into()),
            None | Some(Value::Bool(false)) => None,
            Some(any) => Some(self.value(any)?),
        };
        let any = Value::Bool(true);
        let mut members = Vec::new();
        let known = properties.iter().map(|(name, value)| (name.as_str(), value, required.contains(name.as_str())));
        let unknown = names.iter().filter(|name| !properties.contains_key(**name)).map(|name| (*name, &any, true));
        for (name, value, needed) in known.chain(unknown) {
            let value = self.value(value)?;
            members.push((name, format!("{} space \":\" space {value}", literal(&self.notation.key(name))), needed));
        }
        match self.notation {
            Notation::Json => members.sort_by_key(|(.., needed)| !needed),
            // The order in which its template writes them.
            Notation::Gemma => members.sort_by_cached_key(|(name, ..)| name.to_lowercase()),
        }
        // From the last member to the first: what can follow once a member is written, and what can come if none is yet.
        let (mut after, mut start) = match others {
            None => ("\"\"".into(), "\"\"".into()),
            Some(value) => {
                let known: Vec<&str> = members.iter().map(|(name, ..)| *name).collect();
                let one = format!("{} \":\" space {value}", self.other_key(&known)?);
                (self.rule(&format!("(\",\" space {one})*")), self.rule(&format!("({one} (\",\" space {one})*)?")))
            }
        };
        for (_, member, needed) in members.into_iter().rev() {
            let skip = |rest: &str| if needed { String::new() } else { format!(" | {rest}") };
            let first = format!("{member} {after}{}", skip(&start));
            let next = format!("\",\" space {member} {after}{}", skip(&after));
            start = self.rule(&first);
            after = self.rule(&next);
        }
        Ok(self.rule(&format!("\"{{\" space {start} space \"}}\"")))
    }
}

/// The smallest and the largest whole number that the limits of a schema allow.
fn limits(schema: &Map<String, Value>) -> Result<(Option<i64>, Option<i64>)> {
    let read = |word: &str, exclusive: &str, up: i64| -> Result<Option<i64>> {
        // A number as cast is cut to the range of i64.
        let nearest = |v: &Value, exclusive: bool| match (v.as_i64(), v.as_f64()) {
            (Some(n), _) if exclusive => Ok(n.saturating_add(up)),
            (Some(n), _) => Ok(n),
            (_, Some(n)) if exclusive && n.fract() == 0.0 => Ok((n as i64).saturating_add(up)),
            (_, Some(n)) => Ok(if up > 0 { n.ceil() } else { n.floor() } as i64),
            _ => Err(invalid(&format!("'{word}' must be a number"))),
        };
        // An old form says with true that the limit itself is out.
        let old = schema.get(exclusive) == Some(&Value::Bool(true));
        let own = schema.get(word).map(|v| nearest(v, old)).transpose()?;
        let other = schema.get(exclusive).filter(|v| !v.is_boolean()).map(|v| nearest(v, true)).transpose()?;
        Ok(own.into_iter().chain(other).max_by_key(|n| if up > 0 { *n } else { n.saturating_neg() }))
    };
    Ok((read("minimum", "exclusiveMinimum", 1)?, read("maximum", "exclusiveMaximum", -1)?))
}

/// The whole numbers from `low` to `high`, both included. Without a limit they have up to 16 digits.
fn between(low: Option<i64>, high: Option<i64>) -> Result<String> {
    const MOST: i64 = 9_999_999_999_999_999;
    let least = low.unwrap_or(if high.is_some_and(|h| h < -MOST) { i64::MIN } else { -MOST });
    let most = high.unwrap_or(if least > MOST { i64::MAX } else { MOST });
    if least > most {
        return Err(invalid("a maximum is below its minimum"));
    }
    let mut out = Vec::new();
    if least < 0 {
        let mut below = Vec::new();
        same_length(most.min(-1).unsigned_abs(), least.unsigned_abs(), &mut below);
        out.push(format!("\"-\" ({})", below.join(" | ")));
    }
    if most >= 0 {
        same_length(least.max(0) as u64, most as u64, &mut out);
    }
    Ok(out.join(" | "))
}

/// Splits a range where its numbers get longer.
fn same_length(mut low: u64, high: u64, out: &mut Vec<String>) {
    while low.to_string().len() < high.to_string().len() {
        let last = 10u64.pow(low.to_string().len() as u32) - 1;
        out.push(digits(low.to_string().as_bytes(), last.to_string().as_bytes()));
        low = last + 1;
    }
    out.push(digits(low.to_string().as_bytes(), high.to_string().as_bytes()));
}

/// Texts of digits from `low` to `high`, which are equally long.
fn digits(low: &[u8], high: &[u8]) -> String {
    let one = |a: u8, b: u8| format!("[{}-{}]", a as char, b as char);
    let (Some((a, low)), Some((b, high))) = (low.split_first(), high.split_first()) else { return String::new() };
    let rest = low.len();
    if low.iter().all(|d| *d == b'0') && high.iter().all(|d| *d == b'9') {
        return if rest == 0 { one(*a, *b) } else { format!("{} [0-9]{{{rest}}}", one(*a, *b)) };
    }
    if a == b {
        return format!("{} ({})", one(*a, *a), digits(low, high));
    }
    let mut out = vec![format!("{} ({})", one(*a, *a), digits(low, &vec![b'9'; rest]))];
    if b - a > 1 {
        out.push(format!("{} [0-9]{{{rest}}}", one(a + 1, b - 1)));
    }
    out.push(format!("{} ({})", one(*b, *b), digits(&vec![b'0'; rest], high)));
    out.join(" | ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::{Grammar, Matcher};
    use serde_json::json;

    fn grammar(schema: &Value) -> Result<String> {
        let mut left = Allowance::default();
        let mut rules = Rules::new(schema, true, String::new(), &mut left);
        let value = rules.value(schema)?;
        Ok(format!("root ::= {value}\n{}{BASE}", rules.finish()))
    }

    fn takes(grammar: &str, text: &str) -> bool {
        let mut m = Matcher::new(Grammar::parse(grammar).unwrap_or_else(|e| panic!("{e}\n{grammar}"))).unwrap();
        m.advance(text.as_bytes()).unwrap() && m.may_end()
    }

    #[test]
    fn a_schema_allows_what_it_describes() {
        let list = json!({ "$ref": "#/$defs/n", "$defs": { "n": { "type": "object", "properties": {
            "v": { "type": "integer" }, "next": { "anyOf": [{ "$ref": "#/$defs/n" }, { "type": "null" }] } }, "required": ["v"] } } });
        for (schema, yes, no) in [
            // What Draggy sends to repair a call.
            (
                json!({ "type": "object", "properties": { "name": { "type": "string", "enum": ["a", "b\"c"] }, "args": { "type": "object" } }, "required": ["name", "args"] }),
                vec![r#"{"name": "a", "args": {}}"#, "{\n  \"name\": \"b\\\"c\",\n  \"args\": {\"x\": [1, null, {\"y\": \"é\\n\"}]}\n}"],
                vec![r#"{"name": "z", "args": {}}"#, r#"{"name": "a"}"#, r#"{"name": "a", "args": 1}"#, r#"{"name": "a", "args": {}} x"#],
            ),
            (
                json!({ "properties": { "a": { "type": "integer" }, "b": { "type": "boolean" }, "c": { "type": ["string", "null"] } }, "required": ["b"] }),
                vec![r#"{"b":true}"#, r#"{"b":true,"a":-12}"#, r#"{"b":false, "c":null}"#, r#"{"b":false,"a":0,"c":"x"}"#],
                vec!["{}", r#"{"a":1}"#, r#"{"b":true,}"#, r#"{"b":true,"a":1.5}"#, r#"{"b":true,"d":1}"#, r#"{"b":true,"a":01}"#],
            ),
            (
                json!({ "type": "object", "properties": { "a": { "const": 1 } }, "additionalProperties": { "type": "number" } }),
                vec!["{}", r#"{"a":1}"#, r#"{"z":2.5e-3}"#, r#"{"a":1,"y":2,"z":3}"#],
                vec![r#"{"a":2,"b":"x"}"#, r#"{"y":"x"}"#],
            ),
            // A key beside the declared ones is none of them, however it is spelled.
            (
                json!({ "properties": { "mode": { "enum": ["r"] } }, "additionalProperties": true }),
                vec!["{}", r#"{"mode":"r"}"#, r#"{"mode":"r","mod":1,"modes":2,"Mode":3,"x\n":4,"":5,"é":6,"m\"":7}"#, r#"{"x\u0041":1}"#],
                vec![
                    r#"{"mode":"x"}"#,
                    r#"{"mode":"r","mode":"x"}"#,
                    r#"{"a":1,"mode":"x"}"#,
                    r#"{"\u006dode":"x"}"#,
                    r#"{"mod\u0065":"x"}"#,
                ],
            ),
            (
                json!({ "properties": { "a/b": { "type": "null" }, "ab\n\"\\é": { "type": "null" }, "a": { "type": "null" } }, "required": ["z"], "additionalProperties": { "type": "integer" } }),
                vec![r#"{"z":[],"a/b":null,"ab\n\"\\é":null,"a":null,"a/":1,"ab":2,"ab\n\"":3,"aé":4}"#, r#"{"z":0,"ab\n\"\\e":1}"#],
                vec![r#"{"z":0,"a/b":1}"#, r#"{"z":0,"a\/b":1}"#, r#"{"z":0,"ab\n\"\\é":1}"#, r#"{"z":0,"z":1}"#, r#"{"z":0,"a":1}"#],
            ),
            (
                json!({ "type": "array", "items": { "type": "string", "minLength": 1, "maxLength": 3 }, "minItems": 2, "maxItems": 3 }),
                vec![r#"["a","bcd"]"#, r#"["é","\u00e9x","c"]"#],
                vec![r#"["a"]"#, r#"["a","b","c","d"]"#, r#"["","b"]"#, r#"["abcd","b"]"#],
            ),
            (json!({ "type": "array", "maxItems": 0 }), vec!["[]"], vec!["[1]"]),
            (json!({ "type": "array", "items": false }), vec!["[]", "[ ]"], vec!["[1]", "[null]"]),
            // A property that two parts describe has to fit both. A part with only a note or `true` adds nothing.
            (
                json!({ "allOf": [
                    { "type": "object", "properties": { "a": { "type": "string" } }, "required": ["a"] },
                    { "properties": { "a": { "minLength": 2 } } },
                    { "properties": { "a": { "description": "d" } } },
                    { "properties": { "a": true } }] }),
                vec![r#"{"a":"xy"}"#],
                vec![r#"{"a":"x"}"#, r#"{"a":12}"#, r#"{"a":"xy","a":"xy"}"#],
            ),
            (list, vec![r#"{"v":1,"next":{"v":2,"next":null}}"#], vec![r#"{"v":1,"next":3}"#]),
            (
                json!({ "type": "array", "prefixItems": [{ "type": "integer" }, { "type": "string" }], "items": false }),
                vec![r#"[1,"a"]"#],
                vec!["[1]", r#"["a",1]"#, r#"[1,"a",2]"#],
            ),
            (
                json!({ "allOf": [{ "$ref": "#/$defs/a" }, { "properties": { "b": { "type": "null" } }, "required": ["b"] }],
                    "$defs": { "a": { "type": "object", "properties": { "a": { "type": "integer" } }, "required": ["a"] } } }),
                vec![r#"{"a":1,"b":null}"#],
                vec![r#"{"a":1}"#, r#"{"b":null}"#],
            ),
            // A part can name a schema that only names another one.
            (
                json!({ "allOf": [{ "$ref": "#/$defs/a" }, { "properties": { "b": { "type": "null" } }, "required": ["b"] }],
                    "$defs": { "a": { "$ref": "#/$defs/c" }, "c": { "properties": { "a": { "type": "integer" } }, "required": ["a"] } } }),
                vec![r#"{"a":1,"b":null}"#],
                vec![r#"{"a":1}"#, r#"{"b":null}"#],
            ),
            // Each `next` of a wide list has to be a wide list too.
            (
                json!({ "$ref": "#/$defs/wide", "$defs": {
                    "list": { "type": "object", "properties": { "v": { "type": "integer" }, "next": { "$ref": "#/$defs/list" } }, "required": ["v"] },
                    "wide": { "allOf": [{ "$ref": "#/$defs/list" }, { "properties": { "next": { "$ref": "#/$defs/wide" }, "w": { "type": "null" } }, "required": ["w"] }] } } }),
                vec![r#"{"v":1,"w":null}"#, r#"{"v":1,"w":null,"next":{"v":2,"w":null,"next":{"v":3,"w":null}}}"#],
                vec![r#"{"v":1}"#, r#"{"v":1,"w":null,"next":{"v":2}}"#],
            ),
            (
                json!({ "type": "string", "format": "date-time" }),
                vec![r#""2026-12-24T18:30:00Z""#, r#""2026-12-24T18:30:00.250-01:30""#],
                vec![r#""2026-13-24T18:30:00Z""#, r#""tomorrow""#],
            ),
            (json!({ "type": "string", "format": "uuid" }), vec![r#""123e4567-e89b-12d3-a456-426614174000""#], vec![r#""123e4567""#]),
            // White space only where it is on the way to something, so a model cannot go on with it at the end.
            (json!({ "items": {} }), vec!["[ 1, \"a\"\n]", "[ ]"], vec!["[1] ", "[1 ,2]"]),
            (json!({ "type": "object" }), vec!["{ \"a\": 1, \"b\": {}\n}", "{ }"], vec!["{} ", "{\"a\":1}\n", "{\"a\":1 ,\"b\":2}"]),
            (json!({ "properties": { "a": {} }, "required": ["a"] }), vec!["{ \"a\": 1\n}"], vec!["{\"a\":1} ", "{\"a\":1}\n"]),
            // A name that is required twice is one name.
            (json!({ "type": "object", "required": ["x", "x"] }), vec![r#"{"x":1}"#], vec!["{}", r#"{"x":1,"x":1}"#]),
            (json!({}), vec!["1", "\"x\"", "{\"a\":[true]}"], vec!["x", ""]),
        ] {
            let g = grammar(&schema).unwrap();
            yes.iter().for_each(|t| assert!(takes(&g, t), "{schema} takes {t}\n{g}"));
            no.iter().for_each(|t| assert!(!takes(&g, t), "{schema} refuses {t}\n{g}"));
        }
    }

    /// The rules when parts that cannot be followed stay open, and the words left out.
    fn open(schema: &Value) -> (String, Vec<&'static str>) {
        let mut left = Allowance::default();
        let mut rules = Rules::new(schema, false, String::new(), &mut left);
        let value = rules.value(schema).unwrap();
        let skipped = rules.skipped().iter().copied().collect();
        (format!("root ::= {value}\n{}{BASE}", rules.finish()), skipped)
    }

    #[test]
    fn tells_which_kinds_of_value_fit() {
        let root =
            json!({ "$defs": { "mode": { "enum": ["r", "w"] }, "a": { "anyOf": [{ "$ref": "#/$defs/a" }, { "$ref": "#/$defs/a" }] } } });
        let fits = |schema: Value| {
            let types = Types::of(&root, &schema, &mut Allowance::default()).unwrap();
            let values = [json!("x"), json!(null), json!(true), json!(1.5), json!({}), json!([])];
            values.iter().zip("tnbdoa".chars()).filter(|(v, _)| types.meets(Types::of_value(v))).map(|(_, c)| c).collect::<String>()
        };
        for (schema, expected) in [
            (json!({ "type": "string" }), "t"),
            (json!({ "type": ["integer", "null"] }), "nd"),
            (json!({ "anyOf": [{ "type": "string" }, { "properties": {} }] }), "to"),
            (json!({ "enum": ["a", 1, null] }), "tnd"),
            (json!({ "$ref": "#/$defs/mode" }), "t"),
            (json!({ "items": {} }), "a"),
            (json!({ "allOf": [{ "type": ["string", "null"] }, { "type": ["null", "array"] }] }), "n"),
            (json!({ "description": "d" }), "tnbdoa"),
            (json!({ "$ref": "#/$defs/a" }), "tnbdoa"),
        ] {
            assert_eq!(fits(schema.clone()), expected, "{schema}");
        }
        let texts = |schema: Value| Types::texts(&root, &schema, &mut Allowance::default()).unwrap().map(|texts| texts.join(" "));
        assert_eq!(texts(json!({ "$ref": "#/$defs/mode" })), Some("r w".into()));
        assert_eq!(texts(json!({ "enum": ["a", 1] })), None);
    }

    #[test]
    fn looking_at_kinds_of_values_counts() {
        let many = |part: Value| vec![part; 10_000];
        let root = json!({ "$defs": {
            "enum": { "enum": many(json!("a")) }, "type": { "type": many(json!("null")) }, "anyOf": { "anyOf": many(json!({})) },
            "allOf": { "allOf": many(json!({})) },
        } });
        for (word, _) in root["$defs"].as_object().unwrap() {
            let schema = json!({ "$ref": format!("#/$defs/{word}") });
            let mut left = Allowance::default();
            let times = (0..100).take_while(|_| Types::of(&root, &schema, &mut left).is_ok()).count();
            assert!((5..10).contains(&times), "{word} {times}");
        }
        let schema = json!({ "$ref": "#/$defs/enum" });
        let mut left = Allowance::default();
        let times = (0..100).take_while(|_| Types::texts(&root, &schema, &mut left).is_ok()).count();
        assert!((5..10).contains(&times), "{times}");
    }

    #[test]
    fn a_free_key_of_gemma_is_no_declared_one() {
        let schema = json!({ "properties": { "mode": { "type": "null" }, "a:b": { "type": "null" } }, "additionalProperties": { "type": "integer" } });
        let mut left = Allowance::default();
        let mut rules = Rules::new(&schema, true, String::new(), &mut left).written_in(Notation::Gemma);
        let value = rules.value(&schema).unwrap();
        let g = format!("root ::= {value}\n{}{}", rules.finish(), Notation::Gemma.base());
        for text in ["{}", "{mode:null}", "{<|\"|>a:b<|\"|>:null,mode:null,mod:1,modes:2,a:3,é b:4}"] {
            assert!(takes(&g, text), "{text}\n{g}");
        }
        for text in ["{mode:1}", "{mode:null,mode:1}", "{mode :1}", "{<|\"|>mode<|\"|>:1}", "{<|\"|>a:b<|\"|>:1}", "{:1}"] {
            assert!(!takes(&g, text), "{text}\n{g}");
        }
    }

    #[test]
    fn many_long_names_leave_room_for_free_keys() {
        let names =
            |n: usize, long: usize| (0..n).map(|i| (format!("{i:0long$}"), json!({ "type": "null" }))).collect::<Map<String, Value>>();
        let schema = |names| json!({ "properties": names, "additionalProperties": true });
        let g = grammar(&schema(names(300, 24))).unwrap();
        assert!(takes(&g, &format!("{{\"{:024}\":null,\"{:024}\":1}}", 7, 300)));
        assert!(!takes(&g, &format!("{{\"{:024}\":1}}", 299)));
        assert_eq!(grammar(&schema(names(20_000, 200))).unwrap_err().code, Code::Invalid);
    }

    #[test]
    fn whole_numbers_keep_their_limits() {
        let edges = [-1000, -101, -100, -99, -21, -20, -9, -1, 0, 1, 5, 9, 10, 19, 99, 100, 115, 999, 1000];
        for low in edges {
            for high in edges.into_iter().filter(|h| *h >= low) {
                // Another digit could follow, so the end of the text has to fit too.
                let g = grammar(&json!({ "type": "integer", "minimum": low, "maximum": high })).unwrap();
                let g = g.replacen("root ::=", "root ::= whole \".\"\nwhole ::=", 1);
                let mut m = Matcher::new(Grammar::parse(&g).unwrap()).unwrap();
                for n in -1101..=1101i64 {
                    assert_eq!(m.allows(format!("{n}.").as_bytes()).unwrap(), (low..=high).contains(&n), "{n} in {low}..={high}");
                }
            }
        }
        for (limits, yes, no) in [
            (json!({ "exclusiveMinimum": 5, "exclusiveMaximum": 8 }), vec!["6", "7"], vec!["5", "8"]),
            (json!({ "minimum": 5, "exclusiveMinimum": true }), vec!["6", "9999999999999999"], vec!["5", "-6"]),
            (json!({ "minimum": 1.5, "maximum": 3.5 }), vec!["2", "3"], vec!["1", "4"]),
            (json!({ "exclusiveMinimum": 1.5 }), vec!["2"], vec!["1"]),
            (json!({ "maximum": -3 }), vec!["-3", "-9999999999999999"], vec!["-2", "0", "3"]),
            (
                json!({ "minimum": i64::MIN, "maximum": 1e300 }),
                vec!["-9223372036854775808", "9223372036854775807"],
                vec!["9223372036854775808"],
            ),
        ] {
            let mut schema = limits.clone();
            schema["type"] = json!("integer");
            let g = grammar(&schema).unwrap();
            yes.iter().for_each(|t| assert!(takes(&g, t), "{schema} takes {t}"));
            no.iter().for_each(|t| assert!(!takes(&g, t), "{schema} refuses {t}"));
        }
        assert_eq!(grammar(&json!({ "type": "integer", "minimum": 2, "maximum": 1 })).unwrap_err().code, Code::Invalid);
    }

    #[test]
    fn a_word_that_cannot_be_followed_leaves_the_rest_alone() {
        for (schema, word, no) in [
            (json!({ "type": "number", "minimum": 3 }), "minimum", "\"x\""),
            (json!({ "type": "integer", "multipleOf": 5 }), "multipleOf", "1.5"),
            (json!({ "type": "string", "format": "email" }), "format", "1"),
            (json!({ "type": "string", "pattern": "a+" }), "pattern", "1"),
            (json!({ "type": "string", "pattern": "^a+$" }), "pattern", "1"),
            (json!({ "type": "string", "maxLength": 9999 }), "maxLength", "1"),
            (json!({ "type": "array", "uniqueItems": true, "items": { "type": "null" } }), "uniqueItems", "[1]"),
            (json!({ "enum": [1, 2], "minimum": 1 }), "minimum", "3"),
            (json!({ "$ref": "#/$defs/a", "minLength": 2, "$defs": { "a": { "type": "null" } } }), "minLength", "1"),
            (json!({ "type": "object", "properties": { "a": { "not": {} } }, "required": ["a"] }), "not", "{}"),
            (json!({ "properties": { "a": {} }, "anyOf": [{ "required": ["a"] }] }), "anyOf", "1"),
            (json!({ "type": "object", "minProperties": 1 }), "minProperties", "1"),
        ] {
            let (g, skipped) = open(&schema);
            assert_eq!(skipped, [word], "{schema}");
            assert!(!takes(&g, no), "{schema} refuses {no}\n{g}");
            assert_eq!(grammar(&schema).unwrap(), g, "{schema}");
        }
        // Words nobody has defined are notes, and they can hold anything, so they are not named.
        assert!(open(&json!({ "type": "null", "x-secret": 1, "description": "d" })).1.is_empty());
    }

    #[test]
    fn long_lists_take_little_time() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let names = |n: usize| (0..n).map(|i| format!("{i:07}")).rev();
            let properties: Map<String, Value> = names(90_000).map(|name| (name, json!({ "type": "null" }))).collect();
            // Each property was looked up in the whole list of names.
            let required: Vec<String> = names(1_000_000).collect();
            assert_eq!(grammar(&json!({ "properties": properties, "required": required })).unwrap_err().code, Code::Invalid);
            // Each word was looked up in a list as long as that of the types.
            let mut schema: Map<String, Value> = names(300_000).map(|word| (word, Value::Null)).collect();
            schema.insert("type".into(), vec!["string"; 1_000_000].into());
            assert_eq!(grammar(&schema.into()).unwrap_err().code, Code::Invalid);
            tx.send(()).unwrap();
        });
        rx.recv_timeout(std::time::Duration::from_secs(20)).expect("both end soon");
    }

    #[test]
    fn a_property_in_many_parts_does_not_nest() {
        let part = |i: usize| {
            let words = if i % 2 == 0 { json!({ "type": "string" }) } else { json!({ "minLength": 2 }) };
            json!({ "properties": { "a": words } })
        };
        let parts: Vec<Value> = (0..1000).map(part).collect();
        let g = grammar(&json!({ "allOf": parts })).unwrap();
        assert!(takes(&g, r#"{"a":"xy"}"#) && !takes(&g, r#"{"a":"x"}"#));
    }

    #[test]
    fn two_parts_may_each_have_parts() {
        let part = |name: &str, kind: &str| json!({ "allOf": [{ "properties": { name: { "type": kind } }, "required": [name] }] });
        let schema = json!({ "allOf": [part("a", "string"), part("b", "null")] });
        let (g, skipped) = open(&schema);
        assert!(skipped.is_empty(), "{skipped:?}");
        assert_eq!(grammar(&schema).unwrap(), g);
        assert!(takes(&g, r#"{"a":"x","b":null}"#));
        for text in [r#"{"a":"x"}"#, r#"{"b":null}"#, r#"{"a":"x","b":1}"#] {
            assert!(!takes(&g, text), "{text}");
        }
    }

    #[test]
    fn an_array_that_cannot_be_leaves_the_other_types() {
        let g = grammar(&json!({ "type": ["array", "null"], "items": false, "minItems": 1 })).unwrap();
        assert!(takes(&g, "null") && !takes(&g, "[]") && !takes(&g, "[1]"));
        let g = grammar(&json!({ "type": ["array", "null"], "items": false, "minItems": 0 })).unwrap();
        assert!(takes(&g, "null") && takes(&g, "[]"));
        let pair = json!({ "type": ["array", "null"], "prefixItems": [{ "type": "null" }], "items": false, "minItems": 1 });
        assert!(takes(&grammar(&pair).unwrap(), "[null]"));
    }

    #[test]
    fn what_llama_cpp_follows_is_refused_or_left_open() {
        for (schema, no) in [
            (json!({ "type": "string", "minLength": 9999 }), Some("1")),
            (json!({ "allOf": [{ "type": "string" }, { "type": "null" }] }), Some("1")),
            (json!({ "allOf": [{ "enum": [1, 2] }, { "enum": [2, 3] }] }), Some("3")),
            (
                json!({ "allOf": [{ "properties": { "a": { "type": "string" } } }, { "properties": { "a": { "type": "null" } } }] }),
                Some(r#"{"a":1}"#),
            ),
            (json!({ "$ref": "https://example.com/x" }), None),
        ] {
            assert_eq!(grammar(&schema).unwrap_err().code, Code::Unsupported, "{schema}");
            let (g, _) = open(&schema);
            assert!(no.map_or(takes(&g, "1"), |no| !takes(&g, no)), "{schema}\n{g}");
        }
        for schema in [
            json!(1),
            json!({ "type": "thing" }),
            json!({ "enum": [] }),
            json!({ "type": "array", "minItems": 2, "maxItems": 1 }),
            json!({ "type": "array", "items": false, "minItems": 1 }),
        ] {
            assert_eq!(grammar(&schema).unwrap_err().code, Code::Invalid, "{schema}");
        }
        // References in a row, long enough to use up the stack.
        let chain: Map<String, Value> = (0..50_000).map(|i| (format!("a{i}"), json!({ "$ref": format!("#/$defs/a{}", i + 1) }))).collect();
        assert_eq!(grammar(&json!({ "$ref": "#/$defs/a0", "$defs": chain })).unwrap_err().code, Code::Invalid);
        // Each level brings the next one in twice, without a name that could be used again.
        let twice = |i: usize| json!({ "properties": { "a": { "allOf": [{ "$ref": format!("#/$defs/a{i}") }] }, "b": { "allOf": [{ "$ref": format!("#/$defs/a{i}") }] } } });
        let tree: Map<String, Value> = (0..90).map(|i| (format!("a{i}"), twice(i + 1))).collect();
        assert_eq!(grammar(&json!({ "$ref": "#/$defs/a0", "$defs": tree })).unwrap_err().code, Code::Invalid);
        // The same large part for each property, next to a word that differs: as a rule of its own, and as a copy.
        for part in [json!({ "enum": ["x".repeat(100_000)] }), json!({ "properties": { "a": { "description": "x".repeat(100_000) } } })] {
            let all: Map<String, Value> =
                (0..1000).map(|i| (format!("p{i}"), json!({ "allOf": [{ "$ref": "#/$defs/e" }], "minItems": i }))).collect();
            let schema = json!({ "type": "object", "properties": all, "$defs": { "e": part } });
            assert_eq!(grammar(&schema).unwrap_err().code, Code::Invalid);
        }
        // Several schemas share one allowance.
        let (mut left, half) = (Allowance::default(), json!({ "enum": ["x".repeat(3 << 20)] }));
        Rules::new(&half, false, String::new(), &mut left).value(&half).unwrap();
        assert_eq!(Rules::new(&half, false, String::new(), &mut left).value(&half).unwrap_err().code, Code::Invalid);
        // References that lead nowhere but to themselves, alone and as parts.
        let circles = json!({
            "a": { "$ref": "#/$defs/b" }, "b": { "$ref": "#/$defs/a" }, "c": { "allOf": [{ "$ref": "#/$defs/a" }] },
            "d": { "allOf": [{ "$ref": "#/$defs/e" }] }, "e": { "allOf": [{ "$ref": "#/$defs/d" }] },
        });
        for name in ["a", "c", "d"] {
            let circle = json!({ "$ref": format!("#/$defs/{name}"), "$defs": circles });
            assert!(grammar(&circle).map_or(true, |g| Grammar::parse(&g).is_err() || !takes(&g, "1")), "{name}");
        }
    }
}
