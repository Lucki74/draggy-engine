//! The arguments of a call in the formats where each one has a name and texts around it.

use super::format::Tags;
use infer_core::schema::{literal, Allowance, Rules, Types};
use infer_core::{Code, Error, Result};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write;
use std::str::Chars;

/// Qwen does not always keep the order of the schema. Up to this many parameters may come in any order and only once, which
/// takes a rule for each set of them.
const ANY_ORDER: usize = 6;

/// A character in a set of them.
fn in_set(c: char) -> String {
    match c {
        '\n' => "\\n".into(),
        '\r' => "\\r".into(),
        '\t' => "\\t".into(),
        '\\' | ']' | '[' | '-' | '^' => format!("\\{c}"),
        c => c.into(),
    }
}

/// The rule `name`: any text up to and with `tag`.
pub fn until(name: &str, tag: &str) -> String {
    let tag: Vec<char> = tag.chars().collect();
    let mut out = String::new();
    // Each rule stands for how much of the tag has just been written.
    let rule = |seen: usize| if seen == 0 { name.to_string() } else { format!("{name}-{seen}") };
    // For each rule, how much of the tag stands there after each next character that is part of it.
    let mut rows: Vec<BTreeMap<char, usize>> = Vec::new();
    // The rule for the same text without its first character.
    let mut back = 0;
    for (seen, c) in tag.iter().enumerate() {
        let mut row = rows.get(back).cloned().unwrap_or_default();
        back = if seen == 0 { 0 } else { row.get(c).copied().unwrap_or(0) };
        row.insert(*c, seen + 1);
        let mut others = String::new();
        let mut next = String::new();
        for (c, kept) in &row {
            others += &in_set(*c);
            let after = if *kept == tag.len() { String::new() } else { rule(*kept) };
            let _ = write!(next, " | {} {after}", literal(&c.to_string()));
        }
        let _ = writeln!(out, "{} ::= [^{others}] {name}{next}", rule(seen));
        rows.push(row);
    }
    out
}

/// A text as Python writes it, or as JSON.
const PYTHON: &str = r#"py-text ::= "'" ([^'\\\x00-\x1F] | "\\" [^\x00-\x1F])* "'" | json-string
"#;

/// Rules for the arguments of tools without a schema that can be followed: `any-arguments`, and `any-text` for a value.
pub fn base(tags: &Tags) -> String {
    let stop = tags.text_open.chars().chain(tags.between.chars()).next().map_or(String::new(), in_set);
    let name = format!("{} [^\\n{stop}]+", literal(&tags.before));
    let any = value(tags, Types::ANY, "json-value");
    let text = match &tags.wrap {
        _ if tags.python => PYTHON.to_string(),
        None => until("any-text", &tags.text_end),
        Some((open, end)) => {
            let first = open.chars().next().map_or(String::new(), in_set);
            let (open, none) = (literal(open), literal(&tags.text_end));
            let plain = until("plain-text", &tags.text_end) + &until("wrapped-text", &format!("{end}{}", tags.text_end));
            format!("any-text ::= {open} wrapped-text | {none} | [^{first}] plain-text\n{plain}")
        }
    };
    format!("any-argument ::= {name} {any}\nany-arguments ::= (any-argument ({} any-argument)*)?\n{text}", literal(&tags.between))
}

/// What stands from the end of an argument's name to the end of its value. `json` is the rule for its JSON.
fn value(tags: &Tags, types: Types, json: &str) -> String {
    let (open, end) = (literal(&tags.other_open), literal(&tags.other_end));
    if tags.python {
        let text = if types.has_text() { "py-text | " } else { "" };
        return format!("{open} ({text}{json} | \"True\" | \"False\" | \"None\") {end}");
    }
    let text = format!("{} any-text", literal(&tags.text_open));
    match (types.has_text(), tags.alike() || types.only_text()) {
        (true, true) => text,
        (true, false) => format!("({text} | {open} {json} {end})"),
        (false, _) => format!("{open} {json} {end}"),
    }
}

/// One of these texts.
fn one_of(tags: &Tags, texts: &[&str]) -> String {
    let choice = |f: &dyn Fn(&str) -> String| texts.iter().map(|t| f(t)).collect::<Vec<_>>().join(" | ");
    if tags.python {
        let quoted = |t: &str| format!("{} | {}", literal(&python_text(t)), literal(&Value::from(t).to_string()));
        return format!("{} ({}) {}", literal(&tags.text_open), choice(&quoted), literal(&tags.text_end));
    }
    format!("{} ({}) {}", literal(&tags.text_open), choice(&literal), literal(&tags.text_end))
}

fn python_text(text: &str) -> String {
    let inside = Value::from(text).to_string();
    format!("'{}'", inside[1..inside.len() - 1].replace("\\\"", "\"").replace('\'', "\\'"))
}

/// The rules for the arguments that `schema` describes, and the name of the first one.
pub fn arguments(schema: &Value, prefix: &str, tags: &Tags, left: &mut Allowance) -> Result<(String, String)> {
    let mut rules = Rules::new(schema, false, prefix.to_string(), left);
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
            Some(texts) => one_of(tags, &texts),
            None if types.has_text() && (tags.alike() || types.only_text()) => self::value(tags, types, ""),
            None => self::value(tags, types, &rules.value(value)?),
        };
        add(&mut rules, format!("{prefix}p{i} ::= {} {value}\n", literal(&format!("{}{name}", tags.before))))?;
        if required.contains(name) { &mut needed } else { &mut others }.push(format!("{prefix}p{i}"));
    }
    let must = needed.len();
    if !tags.between.is_empty() && must + others.len() > ANY_ORDER {
        // The required ones in their order, and then the others. Two rules, because the first one of all has no text before.
        let (between, most) = (literal(&tags.between), others.len());
        let any = if others.is_empty() { "\"\"".to_string() } else { format!("({between} ({})){{0,{most}}}", others.join(" | ")) };
        let start = match must {
            0 => format!("(({}) {any})?", others.join(" | ")),
            _ => format!("{} {any}", needed.join(&format!(" {between} "))),
        };
        add(&mut rules, format!("{prefix}s0 ::= {start}\n"))?;
        return Ok((format!("{prefix}s0"), out + &rules.finish()));
    }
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
            let first = if set == 0 { String::new() } else { literal(&tags.between) };
            let next = missing.map(|i| format!("{first} {} {prefix}s{}", needed[i], set | 1 << i));
            let end = ((set + 1) % (1 << must) == 0).then(|| "\"\"".to_string());
            add(&mut rules, format!("{prefix}s{set} ::= {between} ({})\n", next.chain(end).collect::<Vec<_>>().join(" | ")))?;
        }
    }
    Ok((format!("{prefix}s0"), out + &rules.finish()))
}

/// A value in Python's words as JSON, or as a text if it is neither.
pub fn python(raw: &str) -> String {
    let mut out = String::new();
    let mut rest = raw.trim();
    while let Some(c) = rest.chars().next() {
        let end = match c {
            '\'' | '"' => quoted(rest).unwrap_or(rest.len()),
            c if c.is_alphabetic() => rest.find(|c: char| !c.is_alphanumeric()).unwrap_or(rest.len()),
            c => c.len_utf8(),
        };
        let (word, after) = rest.split_at(end);
        match word {
            "True" => out.push_str("true"),
            "False" => out.push_str("false"),
            "None" => out.push_str("null"),
            _ if c == '\'' || c == '"' && Types::of_json(word).is_none() => out.push_str(&Value::from(unquoted(word)).to_string()),
            _ => out.push_str(word),
        }
        rest = after;
    }
    match Types::of_json(&out) {
        Some(_) => out,
        None => Value::from(raw).to_string(),
    }
}

/// What a text in quotes stands for in Python.
fn unquoted(word: &str) -> String {
    // The number of a character, if that many hexadecimal digits come next.
    fn number(chars: &mut Chars, digits: usize) -> Option<u32> {
        let text = chars.as_str().get(..digits).filter(|t| t.bytes().all(|b| b.is_ascii_hexdigit()))?;
        chars.nth(digits - 1);
        u32::from_str_radix(text, 16).ok()
    }
    let inside = &word[1..];
    let mut chars = inside.strip_suffix(&word[..1]).unwrap_or(inside).chars();
    let mut out = String::new();
    while let Some(c) = chars.next() {
        let Some(escaped) = (c == '\\').then(|| chars.next()).flatten() else {
            out.push(c);
            continue;
        };
        let digits = match escaped {
            'x' => 2,
            'u' => 4,
            'U' => 8,
            _ => 0,
        };
        let simple = match escaped {
            '\\' | '\'' | '"' => Some(escaped),
            'n' => Some('\n'),
            'r' => Some('\r'),
            't' => Some('\t'),
            '0' => Some('\0'),
            _ => None,
        };
        if let Some(simple) = simple {
            out.push(simple);
        } else if let Some(mut code) = (digits > 0).then(|| number(&mut chars, digits)).flatten() {
            // JSON writes characters with large numbers as two of them.
            let mut ahead = chars.clone();
            if (0xD800..0xDC00).contains(&code) && ahead.next() == Some('\\') && ahead.next() == Some('u') {
                if let Some(low) = number(&mut ahead, 4).filter(|low| (0xDC00..0xE000).contains(low)) {
                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                    chars = ahead;
                }
            }
            out.push(char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER));
        } else {
            // Python leaves the others as they are.
            out.extend([c, escaped]);
        }
    }
    out
}

/// A value that should be JSON, or a text if it is not.
pub fn plain(raw: &str) -> String {
    match Types::of_json(raw) {
        Some(_) => raw.trim().to_string(),
        None => Value::from(raw).to_string(),
    }
}

/// Where a text that starts with a quote ends.
fn quoted(text: &str) -> Option<usize> {
    let quote = text.chars().next()?;
    let mut escaped = false;
    text.char_indices().skip(1).find_map(|(i, c)| match c {
        _ if escaped => {
            escaped = false;
            None
        }
        '\\' => {
            escaped = true;
            None
        }
        c => (c == quote).then(|| i + c.len_utf8()),
    })
}

/// Where a value ends that has nothing of its own after it: before one of `stops`, outside all quotes and brackets.
pub fn end_of_value(text: &str, stops: &[char]) -> Option<usize> {
    let mut depth = 0usize;
    let mut at = 0;
    while let Some(c) = text[at..].chars().next() {
        match c {
            _ if depth == 0 && at > 0 && stops.contains(&c) => return Some(at),
            '\'' | '"' => {
                at += quoted(&text[at..])?;
                continue;
            }
            '{' | '[' => depth += 1,
            '}' | ']' => depth = depth.saturating_sub(1),
            _ => {}
        }
        at += c.len_utf8();
    }
    None
}

/// A value as JSON. `raw` is all that stood in its tag.
pub fn json(raw: &str, types: Types) -> String {
    match Types::of_json(raw) {
        // Text in quotes is JSON only where no text may stand.
        Some(kind) if types.meets(kind) != kind.has_text() => raw.trim().to_string(),
        _ => Value::from(raw).to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infer_core::grammar::{Grammar, Matcher};

    #[test]
    fn a_value_of_python_becomes_json() {
        for (raw, text) in [
            (r#"'a\\"b'"#, r#"a\"b"#.to_string()),
            (r"'C:\\dir\\'", r"C:\dir\".to_string()),
            (r#"'\\\"'"#, r#"\""#.to_string()),
            (r"'\\n \n \t \x41 \u00e9 \ud83d\ude00 \U0001f600 \0 \d'", "\\n \n \t A \u{e9} \u{1f600} \u{1f600} \0 \\d".to_string()),
            (r#""it\'s \"so\"""#, "it's \"so\"".to_string()),
            (r#""a\/b""#, "a/b".to_string()),
        ] {
            assert_eq!(serde_json::from_str::<Value>(&python(raw)).unwrap(), Value::from(text), "{raw}");
        }
        assert_eq!(python("[True, 'a', None, {'b': False}]"), r#"[true, "a", null, {"b": false}]"#);
        // Neither Python nor JSON.
        assert_eq!(python("a b"), r#""a b""#);
    }

    #[test]
    fn a_text_ends_at_the_first_tag() {
        for tag in ["aab", "</p>", "abab c", "x"] {
            let grammar = format!("root ::= t\n{}", until("t", tag));
            let takes = |text: &str| {
                let mut m = Matcher::new(Grammar::parse(&grammar).unwrap()).unwrap();
                m.advance(text.as_bytes()).unwrap() && m.may_end()
            };
            for before in ["", "a", "aa", "aaa", "ab", "aba", "abab", "<", "<</", "</p", "é"] {
                let text = format!("{before}{tag}");
                assert_eq!(takes(&text), text.find(tag) == Some(before.len()), "{text}");
                assert!(!takes(before) && !takes(&format!("{text}{tag}")));
            }
        }
    }
}
