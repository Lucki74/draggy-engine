//! The arguments of a call in the format of Qwen 3.5 and Qwen 4, where each one has a tag of its own. A text stands there
//! as it is, and anything else as JSON.

use infer_core::schema::{literal, Allowance, Rules, Types};
use infer_core::{Code, Error, Result};
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::fmt::Write;

pub const FUNCTION: &str = "<function=";
pub const END_FUNCTION: &str = "</function>";
pub const PARAMETER: &str = "<parameter=";
/// Ends the name of a parameter.
pub const NAMED: &str = ">\n";
pub const END_PARAMETER: &str = "\n</parameter>\n";

/// Qwen does not always keep the order of the schema. Up to this many parameters may come in any order and only once, which
/// takes a rule for each set of them.
const ANY_ORDER: usize = 6;

/// The rule `name`: any text up to and with `tag`, whose first character may come again only at its end.
pub fn until(name: &str, tag: &str) -> String {
    let show = |c: char| if c == '\n' { "\\n".to_string() } else { c.to_string() };
    let tag: Vec<char> = tag.chars().collect();
    let first = show(tag[0]);
    let mut out = format!("{name} ::= [^{first}] {name} | \"{first}\" {name}-1\n");
    // Each rule has seen one more character of the tag.
    for (i, c) in tag.iter().enumerate().skip(1) {
        let next = if i + 1 == tag.len() { String::new() } else { format!("{name}-{}", i + 1) };
        let again = if *c == tag[0] { String::new() } else { format!(" | \"{first}\" {name}-1") };
        let c = show(*c);
        let _ = writeln!(out, "{name}-{i} ::= \"{c}\" {next}{again} | [^{first}{c}] {name}");
    }
    out
}

/// Rules for the arguments of tools without a schema that can be followed: `any-arguments`, and `any-text` for one value.
pub fn base() -> String {
    let name = format!("{} [^>\\n]+ {}", literal(PARAMETER), literal(NAMED));
    format!("any-arguments ::= ({name} any-text)*\n{}", until("any-text", END_PARAMETER))
}

/// The rules for the arguments that `schema` describes, and the name of the first one.
pub fn arguments(schema: &Value, prefix: &str, left: &mut Allowance) -> Result<(String, String)> {
    let mut rules = Rules::new(schema, false, prefix.to_string(), left);
    let end = literal(END_PARAMETER);
    let names = || schema["required"].as_array().into_iter().flatten().filter_map(Value::as_str);
    let required: HashSet<&str> = names().collect();
    let none = Map::new();
    let known = match schema.get("properties") {
        None if required.is_empty() => return Ok(("any-arguments".into(), String::new())),
        None => &none,
        Some(known) => known.as_object().ok_or_else(|| Error::new(Code::Invalid, "'properties' must be an object"))?,
    };
    let any = Value::Bool(true);
    let mut seen = HashSet::new();
    let unknown = names().filter(|name| !known.contains_key(*name) && seen.insert(*name)).map(|name| (name, &any));
    let mut out = String::new();
    // A few words of a schema can become a long rule, and many tools many of them.
    let mut add = |rules: &mut Rules, rule: String| {
        out.push_str(&rule);
        rules.allowance().take(0, rule.len())
    };
    let (mut needed, mut others) = (Vec::new(), Vec::new());
    for (i, (name, value)) in known.iter().map(|(name, value)| (name.as_str(), value)).chain(unknown).enumerate() {
        let types = Types::of(schema, value, rules.allowance())?;
        let value = match Types::texts(schema, value, rules.allowance())? {
            Some(texts) => format!("({}) {end}", texts.iter().map(|t| literal(t)).collect::<Vec<_>>().join(" | ")),
            None if types.has_text() => "any-text".into(),
            None => format!("{} {end}", rules.value(value)?),
        };
        add(&mut rules, format!("{prefix}p{i} ::= {} {value}\n", literal(&format!("{PARAMETER}{name}{NAMED}"))))?;
        if required.contains(name) { &mut needed } else { &mut others }.push(format!("{prefix}p{i}"));
    }
    let must = needed.len();
    // With too many parameters, only the number of the optional ones is limited, so that a model cannot repeat one for ever.
    let mut between = "";
    let others_rule = format!("{prefix}others");
    if must + others.len() <= ANY_ORDER {
        needed.append(&mut others);
    } else if !others.is_empty() {
        add(&mut rules, format!("{others_rule} ::= ({}){{0,{}}}\n", others.join(" | "), others.len()))?;
        between = &others_rule;
    }
    if needed.len() > ANY_ORDER {
        add(&mut rules, format!("{prefix}s0 ::= {} {between}\n", needed.join(" ")))?;
    } else {
        // One rule for each set of parameters that were written, with a bit for each of them. The required ones come first.
        for set in 0..1usize << needed.len() {
            let missing = (0..needed.len()).filter(|i| set >> i & 1 == 0);
            let next = missing.map(|i| format!("{} {prefix}s{}", needed[i], set | 1 << i));
            let end = ((set + 1) % (1 << must) == 0).then(|| "\"\"".to_string());
            add(&mut rules, format!("{prefix}s{set} ::= {between} ({})\n", next.chain(end).collect::<Vec<_>>().join(" | ")))?;
        }
    }
    Ok((format!("{prefix}s0"), out + &rules.finish()))
}

/// A value as JSON. `raw` is all that stood in its tag.
pub fn json(raw: &str, types: Types) -> String {
    match Types::of_json(raw) {
        // Text in quotes is JSON only where no text may stand.
        Some(kind) if types.meets(kind) != kind.has_text() => raw.trim().to_string(),
        _ => Value::from(raw).to_string(),
    }
}
