//! The arguments of a tool call as Gemma 4 writes them, turned into JSON piece by piece. Texts stand between two `<|"|>`
//! without any escapes, and keys mostly without quotes: `{on:true,room:<|"|>hall<|"|>}`.

use super::text::partial;
use super::tools::inside;
use infer_core::schema::Notation;
use serde::de::IgnoredAny;
use serde_json::Value;

const QUOTE: &str = Notation::GEMMA_QUOTE;

/// Reads one object, from its first bracket to its last.
#[derive(Debug, Default, PartialEq)]
pub struct Arguments {
    /// The brackets that are open.
    open: Vec<char>,
    /// The next word is a key.
    key: bool,
    /// Inside a text.
    quoted: bool,
}

impl Arguments {
    /// Takes what is complete out of `held` and returns its JSON, and whether the object has ended.
    pub fn read(&mut self, held: &mut String) -> (String, bool) {
        let mut out = String::new();
        let mut at = 0;
        let mut ended = false;
        while let Some(c) = held[at..].chars().next().filter(|_| !ended) {
            let rest = &held[at..];
            if self.quoted {
                let end = rest.find(QUOTE);
                let text = &rest[..end.unwrap_or(rest.len() - partial(rest, QUOTE))];
                out += &inside(text);
                at += text.len();
                if end.is_none() {
                    break;
                }
                out.push('"');
                at += QUOTE.len();
                self.quoted = false;
                continue;
            }
            match c {
                '{' | '[' => {
                    self.open.push(c);
                    self.key = c == '{';
                    out.push(c);
                }
                '}' | ']' => {
                    self.open.pop();
                    ended = self.open.is_empty();
                    out.push(c);
                }
                ',' => {
                    self.key = self.open.last() == Some(&'{');
                    out += ", ";
                }
                ':' => {
                    self.key = false;
                    out += ": ";
                }
                c if c.is_whitespace() => {}
                _ if rest.starts_with(QUOTE) => {
                    self.quoted = true;
                    out.push('"');
                    at += QUOTE.len();
                    continue;
                }
                _ if QUOTE.starts_with(rest) => break,
                _ => {
                    // What follows shows where a word without quotes ends.
                    let Some(end) = rest.find([':', ',', '{', '}', '[', ']']) else { break };
                    let word = rest[..end].trim_end();
                    let known = !self.key && serde_json::from_str::<IgnoredAny>(word).is_ok();
                    out += &if known { word.to_string() } else { Value::from(word).to_string() };
                    at += end;
                    continue;
                }
            }
            at += c.len_utf8();
        }
        held.drain(..at);
        (out, ended)
    }

    /// What is left of a text that was cut off.
    pub fn rest(&self, held: &str) -> String {
        if self.quoted {
            inside(held)
        } else {
            String::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn read(text: &str, size: usize) -> (String, String) {
        let (mut arguments, mut held, mut out) = (Arguments::default(), String::new(), String::new());
        for piece in text.chars().collect::<Vec<_>>().chunks(size) {
            held.extend(piece);
            let (json, ended) = arguments.read(&mut held);
            out += &json;
            if ended {
                break;
            }
        }
        out += &arguments.rest(&held);
        (out, held)
    }

    #[test]
    fn every_kind_of_value_becomes_json() {
        let text = r#"{a:<|"|>x "y" \n {z},[:<|<|"|>,b-c:-1.5e3,<|"|>d:e<|"|>:[true, null,{f:[]}],g:{},h:<|"|><|"|>}"#;
        let expected = json!({ "a": "x \"y\" \\n {z},[:<|", "b-c": -1.5e3, "d:e": [true, null, { "f": [] }], "g": {}, "h": "" });
        for size in 1..text.len() {
            let (json, held) = read(text, size);
            assert_eq!(serde_json::from_str::<Value>(&json).unwrap(), expected, "{size}: {json}");
            assert_eq!(held, "", "{size}");
        }
        assert_eq!(read("{}", 1).0, "{}");
        assert_eq!(read("{ on\n\t : true , b c :[ 1 ] }", 3).0, r#"{"on": true, "b c": [1]}"#);
        assert_eq!(read("{n:1e999}", 2).0, r#"{"n": 1e999}"#);
    }

    #[test]
    fn a_text_is_passed_on_as_it_comes() {
        let (mut arguments, mut held) = (Arguments::default(), String::from("{text:<|\"|>one\n<|\""));
        assert_eq!(arguments.read(&mut held), ("{\"text\": \"one\\n".into(), false));
        held += "two";
        assert_eq!(arguments.read(&mut held), ("<|\\\"two".into(), false));
        held += "<|\"";
        assert_eq!(arguments.read(&mut held).0, "");
        assert_eq!(arguments.rest(&held), "<|\\\"");
    }

    #[test]
    fn only_the_object_is_taken() {
        let mut held = String::from("{a:{b:1}}<tool_call|>{");
        assert_eq!(Arguments::default().read(&mut held), ("{\"a\": {\"b\": 1}}".into(), true));
        assert_eq!(held, "<tool_call|>{");
    }
}
