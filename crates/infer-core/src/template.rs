//! Chat templates: renders the Jinja template stored in the model with
//! minijinja, so the prompt matches what the model was trained on.

use crate::error::{Code, Error, Result};
use fancy_regex::{Captures, Regex};
use minijinja::machinery::{tokenize, Token};
use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Rest, Serde, Value as JVal, ValueKind, ValueOrKwargs};
use minijinja::{context, filters, Environment, ErrorKind, State};
use serde::{Deserialize, Serialize};
use serde_json::ser::{Formatter, PrettyFormatter, Serializer};
use std::io;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Message { role: role.into(), content: content.into() }
    }
}

/// Steps a template may take, so that one with an endless loop ends after some seconds. minijinja also counts a step
/// for every 64 bytes that a template makes, so this caps those at about 4 GB. The heaviest template measured takes 29
/// million for a chat of 2,000 messages.
const MAX_STEPS: u64 = 64_000_000;
/// One step can sort a long list, so the time counts too. It is looked at before each filter and each piece of output.
const MAX_TIME: Duration = Duration::from_secs(20);
/// Bytes of a prompt. The largest request has 16 MiB.
const MAX_TEXT: usize = 64 << 20;
/// Bytes of a template. The longest of 19 model files has 18,569.
const MAX_SOURCE: usize = 128 << 10;
/// Names, values and signs in one tag. minijinja looks at everything before an operator again for each operator, so
/// the time to read a tag grows with the square of its parts. The longest tag of 108 templates has 57 parts.
const MAX_PARTS: usize = 500;
/// All of a tag, with the items of its lists. Translategemma lists some 500 languages in one.
const MAX_TAG: usize = 8192;
/// Stack for each byte of a template while it is parsed. The parser goes one step deeper with each part of a long
/// expression, and the most that a byte was seen to take is 411 bytes.
const STACK_PER_BYTE: usize = 2 << 10;
/// Cap the parser thread stack so a MAX_SOURCE template cannot reserve hundreds of MiB per render.
const MAX_PARSE_STACK: usize = 64 << 20;
const MAX_JSON_DEPTH: usize = 64;
const MAX_JSON_INDENT: usize = 64;
const TOO_MUCH: &str = "the chat template writes too much text";
const TOO_LONG: &str = "the chat template takes too long, or the chat has too many messages for it";

#[derive(Clone)]
pub struct ChatTemplate {
    src: String,
    max_steps: u64,
    max_time: Duration,
    pub bos_token: String,
    pub eos_token: String,
}

fn tojson(v: JVal, kwargs: minijinja::value::Kwargs) -> std::result::Result<JVal, minijinja::Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    let sort: Option<bool> = kwargs.get("sort_keys")?;
    let ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let separators: Option<Vec<String>> = kwargs.get("separators")?;
    kwargs.assert_all_used()?;
    let invalid = |e: String| minijinja::Error::new(ErrorKind::InvalidOperation, e);
    let (item, key) = match separators.as_deref() {
        // Those of Python's json.dumps.
        None => (", ", ": "),
        Some([item, key]) if indent.is_none() => (item.as_str(), key.as_str()),
        Some(_) => return Err(invalid("tojson cannot use these separators".into())),
    };
    // The text counts as it is written, since a short list can ask for a long one.
    if indent.is_some_and(|n| n > MAX_JSON_INDENT) {
        return Err(invalid(TOO_MUCH.into()));
    }
    let end = Instant::now() + MAX_TIME;
    let mut json = json_text(&v, indent, item, key, end)?;
    if sort.unwrap_or(false) {
        let value = serde_json::to_value(&v).map_err(|e| invalid(e.to_string()))?;
        let sorted_val = sorted(value, 0)?;
        json = json_text(&sorted_val, indent, item, key, end)?;
    }
    let out = if ascii.unwrap_or(false) { escaped(&json, MAX_TEXT, end)? } else { json };
    Ok(JVal::from_safe_string(out))
}

fn json_text(
    v: &impl Serialize,
    indent: Option<usize>,
    item: &str,
    key: &str,
    end: Instant,
) -> std::result::Result<String, minijinja::Error> {
    let mut page = Page::until(end);
    let done = match indent {
        Some(n) => v.serialize(&mut Serializer::with_formatter(&mut page, PythonFloats(PrettyFormatter::with_indent(&vec![b' '; n])))),
        None => v.serialize(&mut Serializer::with_formatter(&mut page, PythonFloats(Separated { item, key }))),
    };
    done.map_err(|e| minijinja::Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    Ok(String::from_utf8(page.text).expect("serde writes text"))
}

/// JSON on one line, with these texts between the items and after a key.
struct Separated<'a> {
    item: &'a str,
    key: &'a str,
}

impl Formatter for Separated<'_> {
    fn begin_array_value<W: ?Sized + io::Write>(&mut self, to: &mut W, first: bool) -> io::Result<()> {
        to.write_all(if first { b"" } else { self.item.as_bytes() })
    }

    fn begin_object_key<W: ?Sized + io::Write>(&mut self, to: &mut W, first: bool) -> io::Result<()> {
        self.begin_array_value(to, first)
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, to: &mut W) -> io::Result<()> {
        to.write_all(self.key.as_bytes())
    }
}

/// Another formatter, with floats as `float_text` writes them.
struct PythonFloats<F>(F);

macro_rules! pass_on {
    ($($name:ident($($arg:ident: $type:ty),*))*) => {$(
        fn $name<W: ?Sized + io::Write>(&mut self, to: &mut W $(, $arg: $type)*) -> io::Result<()> {
            self.0.$name(to $(, $arg)*)
        }
    )*};
}

impl<F: Formatter> Formatter for PythonFloats<F> {
    fn write_f64<W: ?Sized + io::Write>(&mut self, to: &mut W, value: f64) -> io::Result<()> {
        to.write_all(float_text(value).as_bytes())
    }

    pass_on! {
        begin_array() end_array() begin_array_value(first: bool) end_array_value()
        begin_object() end_object() begin_object_key(first: bool) begin_object_value() end_object_value()
    }
}

/// A finite float as Python writes it, which is what llama.cpp does: with an exponent below 1e-4 and from 1e16 on.
fn float_text(value: f64) -> String {
    let short = format!("{value:e}");
    let (digits, exponent) = short.split_once('e').expect("it is written with an exponent");
    let exponent: i32 = exponent.parse().expect("an exponent is a number");
    if !(-4..16).contains(&exponent) {
        return format!("{digits}e{exponent:+03}");
    }
    let mut text = value.to_string();
    if !text.contains('.') {
        text.push_str(".0");
    }
    text
}

/// `float_text` of a value that is a finite float.
fn float_of(value: &JVal) -> Option<String> {
    if value.kind() != ValueKind::Number || value.is_integer() {
        return None;
    }
    f64::try_from(value.clone()).ok().filter(|v| v.is_finite()).map(float_text)
}

/// The `string` filter, with floats as `float_text` writes them.
fn string(state: &State, value: JVal) -> std::result::Result<JVal, minijinja::Error> {
    match float_of(&value) {
        Some(text) => Ok(text.into()),
        None => filters::string(state, &value),
    }
}

/// Only the texts in JSON can hold such characters.
fn escaped(json: &str, max_len: usize, end: Instant) -> std::result::Result<String, minijinja::Error> {
    let mut out = String::new();
    for (i, c) in json.chars().enumerate() {
        if i % 1024 == 0 && Instant::now() > end {
            return Err(minijinja::Error::new(ErrorKind::InvalidOperation, TOO_LONG));
        }
        if c.is_ascii() {
            if out.len() + 1 > max_len {
                return Err(minijinja::Error::new(ErrorKind::InvalidOperation, TOO_MUCH));
            }
            out.push(c);
        } else {
            let mut buf = [0u16; 2];
            let units = c.encode_utf16(&mut buf);
            if out.len() + units.len() * 6 > max_len {
                return Err(minijinja::Error::new(ErrorKind::InvalidOperation, TOO_MUCH));
            }
            for unit in units {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    Ok(out)
}

fn sorted(v: serde_json::Value, depth: usize) -> std::result::Result<serde_json::Value, minijinja::Error> {
    if depth > MAX_JSON_DEPTH {
        return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "tojson value is nested too deeply"));
    }
    match v {
        serde_json::Value::Object(m) => {
            let mut keys: Vec<_> = m.into_iter().collect();
            keys.sort_by(|a, b| a.0.cmp(&b.0));
            let mut out = serde_json::Map::with_capacity(keys.len());
            for (k, v) in keys {
                out.insert(k, sorted(v, depth + 1)?);
            }
            Ok(serde_json::Value::Object(out))
        }
        serde_json::Value::Array(a) => {
            let mut out = Vec::with_capacity(a.len());
            for v in a {
                out.push(sorted(v, depth + 1)?);
            }
            Ok(serde_json::Value::Array(out))
        }
        o => Ok(o),
    }
}

/// Turns `{% generation %}` blocks, which Hugging Face adds to Jinja to mark answers for training, into blocks that
/// always apply. The marks for the space around them stay.
fn without_generation_blocks(src: &str) -> String {
    let tag = Regex::new(r"\{%([-+]?)\s*(end)?generation\s*([-+]?)%\}").expect("the pattern is valid");
    let replaced = tag.replace_all(src, |c: &Captures<str>| {
        let inside = if c.get(2).is_some() { "endif" } else { "if true" };
        format!("{{%{} {inside} {}%}}", &c[1], &c[3])
    });
    replaced.into_owned()
}

/// The template as minijinja gets it, or nothing if a tag has too many parts. minijinja already works out constants while it
/// reads, and a list times a number has no useful limit there. A filter is no constant, so `* 1 | int *` puts the product off
/// until the template runs, where time and memory are limited.
fn prepared(src: &str, syntax: SyntaxConfig) -> Option<String> {
    let (mut out, mut copied, mut parts, mut all) = (String::new(), 0, 0, 0);
    // For each open bracket, the parts before its items and the most that one of them reached.
    let mut open: Vec<(usize, usize)> = Vec::new();
    let mut before = Token::Comma;
    // The parser refuses a template at the first text that is not a token.
    for (token, span) in tokenize(src, false, syntax).map_while(std::result::Result::ok) {
        all += 1;
        match token {
            Token::VariableStart | Token::BlockStart | Token::TemplateData(_) => {
                (parts, all) = (0, 0);
                open.clear();
            }
            Token::ParenOpen | Token::BracketOpen | Token::BraceOpen => {
                parts += 1;
                open.push((parts, parts));
            }
            Token::ParenClose | Token::BracketClose | Token::BraceClose => {
                parts = open.pop().map_or(parts, |(_, most)| most.max(parts)) + 1;
            }
            // The items of a list stand side by side, so the parser goes no deeper from one to the next.
            Token::Comma if !open.is_empty() => {
                let (start, most) = open.last_mut().expect("a bracket is open");
                *most = (*most).max(parts);
                parts = *start;
            }
            _ => parts += 1,
        }
        if parts > MAX_PARTS || all > MAX_TAG {
            return None;
        }
        // In `f(*list)` the star is no product.
        if matches!(token, Token::Mul) && !matches!(before, Token::ParenOpen | Token::Comma) {
            let end = span.end_offset as usize;
            out.push_str(&src[copied..end]);
            out.push_str("1|int*");
            copied = end;
        }
        before = token;
    }
    out.push_str(&src[copied..]);
    Some(out)
}

impl ChatTemplate {
    pub fn new(src: &str, bos_token: &str, eos_token: &str) -> Result<ChatTemplate> {
        let t = ChatTemplate {
            src: without_generation_blocks(src),
            max_steps: MAX_STEPS,
            max_time: MAX_TIME,
            bos_token: bos_token.into(),
            eos_token: eos_token.into(),
        };
        t.env(Instant::now())?;
        Ok(t)
    }

    /// The Jinja source as the model stores it.
    pub fn source(&self) -> &str {
        &self.src
    }

    fn env(&self, end: Instant) -> Result<Environment<'static>> {
        let mut env = Environment::new();
        let syntax = SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build();
        let syntax = syntax.expect("the delimiters are those of Jinja");
        env.set_syntax(syntax.clone());
        env.set_fuel(Some(self.max_steps));
        env.set_unknown_method_callback(|state, value, method, args| {
            // The only method that pads without looking at the steps left. A column can take 4 bytes.
            if let (Some(format), "format") = (value.as_str(), method) {
                state.consume_fuel(padded_to(format) / 16)?;
            }
            minijinja_contrib::pycompat::unknown_method_callback(state, value, method, args)
        });
        env.set_formatter(|out, state, value| match float_of(value) {
            Some(text) => Ok(out.write_str(&text)?),
            None => minijinja::escape_formatter(out, state, value),
        });
        env.add_function("raise_exception", |msg: String| -> std::result::Result<JVal, minijinja::Error> {
            Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_function("strftime_now", |fmt: String| -> String { strftime(&fmt) });
        // llama-server gives every template the date under these names. Llama 3 writes it into its system prompt.
        env.add_global("date_string", strftime("%d %b %Y"));
        env.add_global("datetime", strftime("%b %d %Y"));
        // Those whose work grows with the value they get.
        // The built-in `dictsort`, `groupby`, `indent`, `items`, `replace` and `reverse` stay as they are: only they count
        // their steps, and the public functions of those names don't.
        for (name, filter) in [
            ("join", JVal::from_function(filters::join)),
            ("list", JVal::from_function(filters::list)),
            ("lower", JVal::from_function(filters::lower)),
            ("map", JVal::from_function(filters::map)),
            ("max", JVal::from_function(filters::max)),
            ("min", JVal::from_function(filters::min)),
            ("reject", JVal::from_function(filters::reject)),
            ("rejectattr", JVal::from_function(filters::rejectattr)),
            ("select", JVal::from_function(filters::select)),
            ("selectattr", JVal::from_function(filters::selectattr)),
            ("sort", JVal::from_function(filters::sort)),
            ("split", JVal::from_function(filters::split)),
            ("string", JVal::from_function(string)),
            ("sum", JVal::from_function(filters::sum)),
            ("tojson", JVal::from_function(tojson)),
            ("trim", JVal::from_function(filters::trim)),
            ("unique", JVal::from_function(filters::unique)),
            ("upper", JVal::from_function(filters::upper)),
        ] {
            env.add_filter(name, move |state: &mut State, args: Rest<ValueOrKwargs>| {
                if Instant::now() > end {
                    return Err(ErrorKind::OutOfFuel.into());
                }
                filter.call(state, &args.into_values())
            });
        }
        let fail = |why: String| Error::new(Code::Template, "chat template does not parse").with_detail(why);
        if self.src.len() > MAX_SOURCE {
            return Err(fail(format!("it has {} bytes", self.src.len())));
        }
        let src = prepared(&self.src, syntax).ok_or_else(|| fail(format!("one of its tags has more than {MAX_PARTS} parts")))?;
        let parsed = std::thread::scope(|s| {
            let stack = ((1 << 20) + src.len() * STACK_PER_BYTE).min(MAX_PARSE_STACK);
            let thread = std::thread::Builder::new().stack_size(stack);
            let parser = thread.spawn_scoped(s, || env.add_template_owned("chat".to_string(), src))?;
            parser.join().map_err(|_| std::io::Error::other("the parser failed"))
        });
        parsed.map_err(|e| fail(e.to_string()))?.map_err(|e| fail(e.to_string()))?;
        Ok(env)
    }

    /// Renders messages to a prompt string. `thinking` is passed as
    /// `enable_thinking` for templates that read it.
    pub fn render(&self, messages: &[Message], add_generation_prompt: bool, thinking: Option<bool>) -> Result<String> {
        self.render_with(context! {
            messages => Serde(messages),
            add_generation_prompt => add_generation_prompt,
            enable_thinking => thinking.unwrap_or(true),
        })
    }

    /// Renders with the variables of `vars`, which hold at least `messages`. The BOS and EOS text comes from the model.
    pub fn render_with(&self, vars: JVal) -> Result<String> {
        let end = Instant::now() + self.max_time;
        let env = self.env(end)?;
        let tpl = env.get_template("chat").map_err(|e| Error::new(Code::Template, e.to_string()))?;
        let ctx = context! { bos_token => self.bos_token.as_str(), eos_token => self.eos_token.as_str(), ..vars };
        let mut page = Page::until(end);
        let done = tpl.render_captured_to(ctx, &mut page).map(drop);
        if let Some(why) = page.stopped {
            return Err(Error::new(Code::Template, why));
        }
        done.map_err(|e| {
            if e.kind() == ErrorKind::OutOfFuel {
                return Error::new(Code::Template, TOO_LONG);
            }
            let mut m = e.to_string();
            let mut src = std::error::Error::source(&e);
            while let Some(s) = src {
                m.push_str(&format!(": {s}"));
                src = s.source();
            }
            Error::new(Code::Template, "chat template failed").with_detail(m)
        })?;
        Ok(String::from_utf8(page.text).expect("minijinja writes text"))
    }
}

/// The columns that the fields of a `str.format` string pad to. A field ends in a width, then maybe `,` or `_`, a
/// precision and a type.
fn padded_to(format: &str) -> u64 {
    let digits = |s: &str| s.len() - s.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    let mut columns: u64 = 0;
    for field in format.split_inclusive('}').filter_map(|part| part.strip_suffix('}')) {
        let mut field = field.strip_suffix(|c| "bdoxXeEfFgGcs".contains(c)).unwrap_or(field);
        if let Some(rest) = field[..field.len() - digits(field)].strip_suffix('.') {
            field = rest;
        }
        let field = field.strip_suffix([',', '_']).unwrap_or(field);
        let width = &field[field.len() - digits(field)..];
        if !width.is_empty() {
            columns = columns.saturating_add(width.parse().unwrap_or(u64::MAX));
        }
    }
    columns
}

/// The output of a template, which ends at a size and at a time.
struct Page {
    text: Vec<u8>,
    end: Instant,
    /// Why it ended early.
    stopped: Option<&'static str>,
}

impl Page {
    fn until(end: Instant) -> Page {
        Page { text: Vec::new(), end, stopped: None }
    }
}

impl io::Write for Page {
    fn write(&mut self, part: &[u8]) -> io::Result<usize> {
        if self.text.len() + part.len() > MAX_TEXT {
            self.stopped = Some(TOO_MUCH);
        } else if Instant::now() > self.end {
            self.stopped = Some(TOO_LONG);
        }
        if let Some(why) = self.stopped {
            return Err(io::Error::other(why));
        }
        self.text.extend(part);
        Ok(part.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn strftime(fmt: &str) -> String {
    // civil date from the system clock (UTC)
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let (y, m, d) = civil(days);
    const MONTHS: [&str; 12] =
        ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    let mut out = String::new();
    let mut it = fmt.chars();
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('Y') => out.push_str(&y.to_string()),
            Some('m') => out.push_str(&format!("{m:02}")),
            Some('d') => out.push_str(&format!("{d:02}")),
            Some('B') => out.push_str(MONTHS[(m - 1) as usize]),
            Some('b') => out.push_str(&MONTHS[(m - 1) as usize][..3]),
            Some('H') => out.push_str(&format!("{:02}", rem / 3600)),
            Some('M') => out.push_str(&format!("{:02}", rem % 3600 / 60)),
            Some('S') => out.push_str(&format!("{:02}", rem % 60)),
            Some('%') => out.push('%'),
            Some(o) => {
                out.push('%');
                out.push(o);
            }
            None => out.push('%'),
        }
    }
    out
}

/// Days since 1970-01-01 to (year, month, day).
fn civil(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// ChatML fallback for models that ship no template.
pub const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

#[cfg(test)]
mod tests {
    use super::*;

    /// Each of these takes the parser deeper with every part, and none may exhaust its stack.
    #[test]
    fn long_expressions_end_in_a_result() {
        for (start, part, end) in [
            ("{{ 1", "+1", " }}"),
            ("{{ 1", "~1", " }}"),
            ("{{ ", "-", "1 }}"),
            ("{{ ", "not ", "1 }}"),
            ("{{ ", "(", "1 }}"),
            ("{{ 1", "|e", " }}"),
            ("{{ a", ".a", " }}"),
            ("{{ a", "()", " }}"),
            ("{{ a", "[0]", " }}"),
            ("{{ 1", " if 1 else 1", " }}"),
            ("{% if 0 %}", "{%elif 0%}", "{% endif %}"),
            ("", "{%if 1%}", ""),
        ] {
            let long = |bytes: usize| [start, &part.repeat((bytes - start.len() - end.len()) / part.len()), end].concat();
            let _ = ChatTemplate::new(&long(MAX_SOURCE), "", "");
            assert!(ChatTemplate::new(&long(MAX_SOURCE + 100), "", "").is_err(), "{part}");
        }
    }

    #[test]
    fn a_tag_has_only_so_many_parts() {
        let detail = |src: &str| ChatTemplate::new(src, "", "").map(drop).unwrap_err().detail;
        // The text in a tag, a comment or a raw block is no tag, whatever it looks like.
        for part in ["~1", " or a", "|e", ".a", "~'}}'", "~\"{% if a %}\"", "~'\\'{{'"] {
            let tag = |parts: usize| format!("{{# {{{{ ' #}}{{% raw %}}{{{{ \" {{% endraw %}}{{{{ a{} }}}}", part.repeat(parts));
            assert!(detail(&tag(MAX_PARTS)).contains("more than 500 parts"), "{part}");
            let fits = tag(MAX_PARTS / 2 - 1);
            assert!(ChatTemplate::new(&fits.repeat(20), "", "").is_ok(), "{part}");
        }
        assert!(ChatTemplate::new(&"{% raw %}{{ a }}{% endraw %}".repeat(MAX_PARTS), "", "").is_ok());
        // A long list is no long expression, but what follows a bracket still counts what was in it.
        let list = |items: usize| format!("{{% set a = {{{}}} %}}", "'k': 'v' ~ 'w', ".repeat(items));
        assert!(ChatTemplate::new(&list(1000), "", "").is_ok());
        assert!(detail(&list(2000)).contains("more than 500 parts"));
        let chain = "+1".repeat(MAX_PARTS / 2);
        assert!(detail(&format!("{{{{ ((1{chain}){chain}){chain} }}}}")).contains("more than 500 parts"));
        assert!(detail(&format!("{{% if a{} %}}{{% endif %}}", "+1".repeat(MAX_PARTS))).contains("more than 500 parts"));
    }

    #[test]
    fn products_wait_until_the_template_runs() {
        let syntax = || SyntaxConfig::builder().build().unwrap();
        assert_eq!(prepared("* {{ [1] * 9 }}", syntax()).unwrap(), "* {{ [1] *1|int* 9 }}");
        let same = "{{ 2 ** 3 }}{{ f(*a, *b, **c) }}{{ ' * ' }}{# a * b #}{% raw %}{{ a * b }}{% endraw %}";
        assert_eq!(prepared(same, syntax()).unwrap(), same);
        let src = "{{ 7 * 3 / 2*4 ** 2 }} {{ 'ab'*2 }} {{ '-' * -1 }}{{ 2 * [1, 'é'] }} {{ 1.5*3 * -2 }} {{ dict(a=2)['a'] * 2 }}";
        let text = ChatTemplate::new(src, "", "").unwrap().render(&[], false, None).unwrap();
        assert_eq!(text, "168.0 abab [1, 'é', 1, 'é'] -9.0 4");
    }

    #[test]
    fn knows_the_date_as_llama_server_tells_it() {
        let t = ChatTemplate::new("{{ date_string }}|{{ datetime }}", "", "").unwrap();
        let now = [strftime("%d %b %Y"), strftime("%b %d %Y")].join("|");
        assert_eq!(t.render(&[], false, None).unwrap(), now);
        // A request can name its own.
        assert_eq!(t.render_with(context! { date_string => "a", datetime => "b" }).unwrap(), "a|b");
    }

    #[test]
    fn renders_chatml() {
        let t = ChatTemplate::new(CHATML, "", "").unwrap();
        let s = t.render(&[Message::new("user", "hi")], true, None).unwrap();
        assert_eq!(s, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn raise_exception_surfaces() {
        let t = ChatTemplate::new("{{ raise_exception('bad roles') }}", "", "").unwrap();
        let e = t.render(&[], false, None).unwrap_err();
        assert_eq!(e.code, Code::Template);
        assert!(e.detail.contains("bad roles"));
    }

    #[test]
    fn a_template_that_does_not_end_is_stopped() {
        let mut t = ChatTemplate::new("{% for a in range(3000) %}{% for b in range(3000) %}{% endfor %}{% endfor %}x", "", "").unwrap();
        t.max_steps = 100_000;
        let e = t.render(&[], false, None).unwrap_err();
        assert!(e.code == Code::Template && e.message.contains("too long"), "{e}");
        // Each render starts from the full number.
        let mut t = ChatTemplate::new(CHATML, "", "").unwrap();
        t.max_steps = 1000;
        (0..100).for_each(|_| drop(t.render(&[Message::new("user", "hi")], true, None).unwrap()));
    }

    #[test]
    fn a_template_has_only_so_much_time() {
        // Few steps, but each of them is long.
        let sorts = "{% set l = range(100000) | list %}{% for i in range(10000) %}{% if l | sort %}{% endif %}{% endfor %}";
        let writes = "{% for i in range(100000) %}{% for j in range(100000) %}x{% endfor %}{% endfor %}";
        for src in [sorts, writes] {
            let mut t = ChatTemplate::new(src, "", "").unwrap();
            t.max_time = Duration::from_millis(50);
            let start = Instant::now();
            let e = t.render(&[], false, None).unwrap_err();
            assert!(e.code == Code::Template && e.message.contains("too long"), "{e}");
            assert!(start.elapsed() < Duration::from_secs(5), "{:?}", start.elapsed());
        }
    }

    #[test]
    fn a_template_writes_only_so_much() {
        let src = format!("{{% for i in range(100000) %}}{}{{% endfor %}}", "x".repeat(10_000));
        let e = ChatTemplate::new(&src, "", "").unwrap().render(&[], false, None).unwrap_err();
        assert!(e.code == Code::Template && e.message.contains("too much text"), "{e}");
    }

    #[test]
    fn no_step_can_take_all_the_memory() {
        for src in [
            "{{ 'x' | indent(1000000000000) }}",
            "{{ 'x\\ny' | indent(1000000000000) }}",
            "{{ '{:>1000000000000}'.format(1) }}",
            "{{ '{:}>1000000000000,}'.format(1) }}",
            "{{ '{0:{<999999999999999999999.2f}'.format(1) }}",
            "{{ '{:600000000}{:600000000}'.format(1, 2) }}",
            "{{ '%01000000000000d' | format(1) }}",
            "{{ 'x' * 1000000000000 }}",
        ] {
            let e = ChatTemplate::new(src, "", "").unwrap().render(&[], false, None).unwrap_err();
            assert_eq!(e.code, Code::Template, "{src}: {e}");
        }
        let fits = "{{ '{:>6}|{:.3f}|{}'.format('ab', 1, 'ref 5551234567') }}|{{ 'a\\nb' | indent(2) }}";
        let t = ChatTemplate::new(fits, "", "").unwrap();
        assert_eq!(t.render(&[], false, None).unwrap(), "    ab|1.000|ref 5551234567|a\n  b");
    }

    #[test]
    fn a_growing_value_is_stopped() {
        for grow in ["n.s ~ n.s", "n.s + n.s", "n.s | replace('a', 'aaaa')", "n.s.replace('a', 'aaaa')"] {
            let src = format!("{{% set n = namespace(s='a') %}}{{% for i in range(100) %}}{{% set n.s = {grow} %}}{{% endfor %}}");
            let mut t = ChatTemplate::new(&src, "", "").unwrap();
            t.max_steps = 100_000;
            let e = t.render(&[], false, None).unwrap_err();
            assert!(e.code == Code::Template && e.message.contains("too long"), "{grow}: {e}");
        }
    }

    /// Templates put together from pieces of the language and extreme numbers must end in text or an error.
    #[test]
    fn damaged_templates_end_in_a_result() {
        const SEEDS: [&str; 4] = [
            CHATML,
            "{% set n = namespace(s='ab') %}{% for i in range(9) %}{% set n.s = n.s ~ i %}{% endfor %}{{ n.s[::-1] }}",
            "{% for m in messages %}{{ m.content.split('a')[-1].strip() | indent(2) }}{% endfor %}",
            "{{ '{:>8}{}'.format(1, messages) }}{{ '%5.2f' | format(1.5) }}{{ messages | tojson(indent=2) }}",
        ];
        const PIECES: [&str; 40] = [
            "{{",
            "}}",
            "{%",
            "%}",
            "(",
            ")",
            "[",
            "]",
            "'",
            "\"",
            "~",
            "+",
            "-",
            "*",
            "**",
            "//",
            "%",
            ":",
            ".",
            "|",
            ",",
            "=",
            "0",
            "9223372036854775807",
            "-9223372036854775808",
            "999999999999",
            "1e308",
            "messages",
            " for x in ",
            " endfor ",
            "range(",
            "|indent(",
            "|replace(",
            ".format(",
            "|batch(",
            "|slice(",
            "|round(",
            "{:>",
            "[::",
            "é🙂",
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut below = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        let messages = [Message::new("user", "a\nb a")];
        for _ in 0..1000 {
            let mut src: Vec<char> = SEEDS[below(SEEDS.len())].chars().collect();
            for _ in 0..1 + below(6) {
                let at = below(src.len() + 1);
                let end = (at + 1 + below(20)).min(src.len());
                match below(3) {
                    0 => drop(src.splice(at..at, PIECES[below(PIECES.len())].chars())),
                    1 => drop(src.drain(at..end)),
                    _ => {
                        let copy = src[at..end].to_vec();
                        let to = below(src.len() + 1);
                        drop(src.splice(to..to, copy));
                    }
                }
            }
            let src: String = src.into_iter().collect();
            let Ok(mut t) = ChatTemplate::new(&src, "<s>", "</s>") else { continue };
            t.max_steps = 100_000;
            if let Err(e) = t.render(&messages, true, None) {
                assert_eq!(e.code, Code::Template, "{src}: {e}");
            }
        }
    }

    #[test]
    fn replace_takes_a_count() {
        let t = ChatTemplate::new("{{ 'aaa' | replace('a', 'b', 1) }} {{ 'aaa' | replace('a', 'b', count=2) }}", "", "").unwrap();
        assert_eq!(t.render(&[], false, None).unwrap(), "baa bba");
    }

    #[test]
    fn tojson_matches_python() {
        let t = ChatTemplate::new("{{ {'a': [1, 2], 'b': 'x'} | tojson }}", "", "").unwrap();
        assert_eq!(t.render(&[], false, None).unwrap(), r#"{"a": [1, 2], "b": "x"}"#);
    }

    #[test]
    fn tojson_takes_the_options_of_python() {
        let t = |options: &str| {
            let t = ChatTemplate::new(&format!("{{{{ {{'é': [1, '🙂']}} | tojson({options}) }}}}"), "", "").unwrap();
            t.render(&[], false, None).map_err(|e| e.code)
        };
        assert_eq!(t("ensure_ascii=false").unwrap(), r#"{"é": [1, "🙂"]}"#);
        assert_eq!(t("ensure_ascii=true").unwrap(), r#"{"\u00e9": [1, "\ud83d\ude42"]}"#);
        assert_eq!(t("separators=(',', ':')").unwrap(), r#"{"é":[1,"🙂"]}"#);
        assert_eq!(t("indent=2").unwrap(), "{\n  \"é\": [\n    1,\n    \"🙂\"\n  ]\n}");
        assert_eq!(t("colour=1").unwrap_err(), Code::Template);
    }

    #[test]
    fn floats_are_written_as_python_writes_them() {
        let source = "{% for x in [0.00001, 0.00000012, 0.0001, 2.0, 1000000000000000.0, 10000000000000000.0] %}\
                      {{ x }} {{ x | string }} {{ [x] | tojson }}|{% endfor %}{{ (-0.00001) | tojson(indent=1) }} {{ 3 }}";
        let t = ChatTemplate::new(source, "", "").unwrap();
        let wanted = ["1e-05", "1.2e-07", "0.0001", "2.0", "1000000000000000.0", "1e+16"];
        let wanted: String = wanted.iter().map(|x| format!("{x} {x} [{x}]|")).collect();
        assert_eq!(t.render(&[], false, None).unwrap(), format!("{wanted}-1e-05 3"));
    }

    #[test]
    fn everything_that_tojson_writes_counts() {
        let list = "{% set l = range(1000) | list %}{% set s = 'x' * 100000 %}";
        let nested = "{% set n = namespace(l=[1]) %}{% for i in range(40) %}{% set n.l = [n.l, n.l] %}{% endfor %}{% set l = n.l %}";
        for (before, options) in [
            (list, "separators=(s, '')"),
            (list, "separators=('', s), sort_keys=true"),
            (list, "indent=100000"),
            (list, "indent=9999999999999"),
            (nested, ""),
            (nested, "sort_keys=true"),
        ] {
            let l = if options.contains("('', s)") { "[dict(a=1)] * 1000" } else { "l" };
            // Nothing of the text is written, so only the filter can count it.
            let src = format!("{before}{{% set text = ({l}) | tojson({options}) %}}");
            let e = ChatTemplate::new(&src, "", "").unwrap().render(&[], false, None).unwrap_err();
            assert!(e.code == Code::Template && e.detail.contains("too much text"), "{options}: {e} {}", e.detail);
        }
    }

    #[test]
    fn generation_blocks_add_nothing() {
        let src = "{% for m in messages %}\n  {%- generation -%}\n  {{ m.content }}\n  {% endgeneration %}\n generation\n{% endfor %}";
        let t = ChatTemplate::new(src, "", "").unwrap();
        assert_eq!(t.render(&[Message::new("assistant", "hi")], false, None).unwrap(), "hi\n generation\n");
    }

    #[test]
    fn python_string_methods() {
        let t = ChatTemplate::new("{{ 'abc'.startswith('a') }}{{ ' x '.strip() }}", "", "").unwrap();
        assert_eq!(t.render(&[], false, None).unwrap(), "Truex");
    }

    #[test]
    fn civil_date() {
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(19723), (2024, 1, 1));
    }

    #[test]
    fn tojson_rejects_excessive_indent() {
        for n in [MAX_JSON_INDENT + 1, MAX_TEXT] {
            let src = format!("{{{{ [1, 2] | tojson(indent={n}) }}}}");
            let e = ChatTemplate::new(&src, "", "").unwrap().render(&[], false, None).unwrap_err();
            assert!(e.code == Code::Template && e.detail.contains("too much text"), "{n}: {e} {}", e.detail);
        }
    }

    #[test]
    fn tojson_rejects_deeply_nested_sort_keys() {
        let depth = MAX_JSON_DEPTH + 10;
        let nested = format!("{}{}", "[".repeat(depth), "]".repeat(depth));
        let src = format!("{{{{ {nested} | tojson(sort_keys=true) }}}}");
        let e = ChatTemplate::new(&src, "", "").unwrap().render(&[], false, None).unwrap_err();
        assert!(e.code == Code::Template && e.detail.contains("nested too deeply"), "{e} {}", e.detail);
    }

    #[test]
    fn tojson_escaped_respects_size_and_deadline() {
        let future = Instant::now() + Duration::from_secs(10);
        let e = escaped("🙂", 8, future).unwrap_err();
        assert!(e.to_string().contains(TOO_MUCH), "{e}");
        let past = Instant::now() - Duration::from_secs(1);
        let e = escaped("a", 64, past).unwrap_err();
        assert!(e.to_string().contains(TOO_LONG), "{e}");
    }
}
