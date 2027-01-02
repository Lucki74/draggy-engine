//! Tokenizers. `Tokenizer::from_gguf` reads the vocabulary embedded in a GGUF
//! (byte-level BPE, SentencePiece-style, the mix of both in Gemma 4, and WordPiece). Pre-tokenizer patterns follow
//! llama.cpp's `llama-vocab.cpp` (MIT).

use crate::error::{Code, Error, Result};
use crate::gguf::{Gguf, Value};
use crate::threads::both;
use crate::wordpiece;
use fancy_regex::Regex;
use std::cmp::Reverse;
use std::collections::hash_map::RandomState;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::hash::BuildHasher;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Model {
    Bpe,
    Spm,
    /// Merges like `Bpe`, over plain characters with spaces written like those of `Spm`.
    Gemma4,
    /// Holds the length of the longest token in bytes.
    WordPiece(usize),
}

pub struct Tokenizer {
    model: Model,
    pub tokens: Vec<String>,
    pub kinds: Vec<TokKind>,
    scores: Vec<f32>,
    ids: HashMap<String, u32>,
    /// Of each merge, written as in GGUF files: both halves with a space between them. Text to encode never holds a
    /// plain space at this point.
    ranks: HashMap<String, u32>,
    pre: Vec<Regex>,
    /// The longest first.
    specials: Vec<(String, u32)>,
    /// Stands for what no token can spell.
    unknown: Option<u32>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub eot: Option<u32>,
    pub pad: Option<u32>,
    /// Every token that ends an answer.
    ends: HashSet<u32>,
    pub add_bos: bool,
    pub add_eos: bool,
    add_space_prefix: bool,
    ignore_merges: bool,
    /// Cuts numbers into groups of three digits, counted from their end.
    numbers_in_threes: bool,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
}

const LLAMA3: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)";
const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// The same, but it keeps a number whole, which `in_threes` cuts afterwards.
const TEKKEN_NUM3: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const O200K: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const DEEPSEEK3: [&str; 3] = [
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
];

fn pre_patterns(pre: &str) -> Result<Vec<String>> {
    let v: Vec<&str> = match pre {
        "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "lfm2" | "smaug-bpe" | "dbrx" | "glm4" | "chatglm-bpe" => {
            vec![LLAMA3]
        }
        "qwen2" | "deepseek-r1-qwen" | "stablelm2" | "hunyuan" | "megrez" | "kormo" => vec![QWEN2],
        "qwen35" | "qwen4" => vec![QWEN35],
        // llama.cpp cuts numbers from the text first, so a space before one never counts as the start of what follows.
        "minicpm5" => vec![r"\p{N}{1,3}", LLAMA3],
        "gpt-2" | "gpt2" | "phi-2" | "olmo" | "mpt" | "jais" | "exaone4" | "trillion" | "jina-es" | "jina-de" | "mellum" => vec![GPT2],
        "smollm" | "starcoder" | "refact" | "command-r" | "codeshell" | "exaone" | "minerva-7b" => {
            vec![r"\p{N}", r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)"]
        }
        "tekken" | "pixtral" => vec![TEKKEN],
        "inkling2" => vec![O200K],
        "tekken-num3" => vec![TEKKEN_NUM3],
        "deepseek-v3" => DEEPSEEK3.to_vec(),
        "falcon" => {
            vec![r"[\p{P}\$\+<=>\^~\|`]+", r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)", r"[0-9][0-9][0-9]"]
        }
        // llama.cpp's DEFAULT pattern set
        "default" | "" => vec![r"[\r\n]", r"\s?\p{L}+", r"\s?\p{P}+", "[一-龥ࠀ-一가-퟿]+", r"\p{N}"],
        other => {
            return Err(Error::new(Code::MissingTokenizer, format!("unknown pre-tokenizer type: '{other}'")));
        }
    };
    Ok(v.into_iter().map(String::from).collect())
}

fn byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::new();
    for (b, c) in bs.iter().zip(&cs) {
        let ch = char::from_u32(*c).unwrap();
        enc[*b as usize] = ch;
        dec.insert(ch, *b as u8);
    }
    (enc, dec)
}

fn str_arr(v: &Value) -> Option<Vec<String>> {
    v.as_arr()?.iter().map(|x| x.as_str().map(String::from)).collect()
}

/// The ranks of the merges in a GGUF file.
fn ranks(merges: &[Value]) -> Option<HashMap<String, u32>> {
    let mut ranks = HashMap::with_capacity(merges.len());
    for (rank, m) in merges.iter().enumerate() {
        let m = m.as_str()?;
        if m.contains(' ') {
            ranks.insert(m.to_string(), rank as u32);
        }
    }
    Some(ranks)
}

/// Whether patterns from a file could take gigabytes once they are compiled. Each look-around cuts a pattern into parts, a part
/// can take 12 MB, and `{200}` makes one that large from a few characters. The patterns of models stay far below both limits.
fn too_large(patterns: &[String]) -> bool {
    const MOST_BYTES: usize = 4096;
    const MOST_REPEATS: usize = 1000;
    let mut repeats = 1usize;
    for p in patterns {
        let mut rest = p.chars();
        while let Some(c) = rest.next() {
            // The braces in `\x{4E00}` and `\p{N}` hold no count.
            let named = c == '\\' && matches!(rest.next(), Some('x' | 'u' | 'U' | 'p' | 'P')) && rest.as_str().starts_with('{');
            if named {
                rest.find(|c| *c == '}');
            } else if c == '{' {
                let count = rest.as_str().split('}').next().unwrap_or("");
                let count =
                    count.split(|c: char| !c.is_ascii_digit()).filter(|n| !n.is_empty()).map(|n| n.parse().unwrap_or(usize::MAX)).max();
                repeats = repeats.saturating_mul(count.unwrap_or(1).max(1));
            }
        }
    }
    repeats > MOST_REPEATS || patterns.iter().map(String::len).sum::<usize>() > MOST_BYTES
}

/// Splits `text` into characters and joins neighbours until `priority` allows no pair any more. The highest priority goes
/// first, and the leftmost pair among equals.
fn merge<P: Ord>(text: &str, priority: impl Fn(&str, &str) -> Option<P>) -> Vec<&str> {
    const NONE: usize = usize::MAX;
    struct Sym {
        start: usize,
        end: usize,
        prev: usize,
        next: usize,
    }
    let mut syms: Vec<Sym> = text
        .char_indices()
        .enumerate()
        .map(|(i, (at, c))| Sym { start: at, end: at + c.len_utf8(), prev: i.wrapping_sub(1), next: i + 1 })
        .collect();
    if let Some(last) = syms.last_mut() {
        last.next = NONE;
    }
    let pair = |syms: &[Sym], left: usize, right: usize| {
        let (l, r) = (&syms[left], &syms[right]);
        priority(&text[l.start..l.end], &text[r.start..r.end]).map(|p| (p, Reverse(left), right, r.end))
    };
    let mut pairs: BinaryHeap<_> = (1..syms.len()).filter_map(|i| pair(&syms, i - 1, i)).collect();
    while let Some((_, Reverse(left), right, end)) = pairs.pop() {
        // One of the two was joined to another symbol since. A joined right half is empty, so its end never matches.
        if syms[left].next != right || syms[right].end != end {
            continue;
        }
        let next = syms[right].next;
        syms[left].end = end;
        syms[left].next = next;
        syms[right].end = syms[right].start;
        syms[right].next = NONE;
        if next != NONE {
            syms[next].prev = left;
            pairs.extend(pair(&syms, left, next));
        }
        if syms[left].prev != NONE {
            pairs.extend(pair(&syms, syms[left].prev, left));
        }
    }
    syms.iter().filter(|s| s.end > s.start).map(|s| &text[s.start..s.end]).collect()
}

/// Orders like the score, with a total order for files that hold NaN.
fn score_order(score: f32) -> i32 {
    let bits = (score + 0.0).to_bits() as i32;
    bits ^ (((bits >> 31) as u32) >> 1) as i32
}

/// Finds the tokens that end an answer, by their text like llama.cpp does, because most files name only one of them. They
/// become control tokens. `named` are the ones the file does name, and `fim` those among them that end a fill-in-the-middle part.
fn end_tokens(ids: &HashMap<String, u32>, kinds: &mut [TokKind], pre: &str, named: &[Option<u32>], fim: [Option<u32>; 3]) -> HashSet<u32> {
    const ENDS: [&str; 26] = [
        "<|eot_id|>",
        "<|eot|>",
        "<|im_end|>",
        "<|end|>",
        "<|return|>",
        "<|call|>",
        "<|flush|>",
        "<|calls|>",
        "<end_of_turn>",
        "<|endoftext|>",
        "</s>",
        "<|eom_id|>",
        "<EOT>",
        "_<EOT>",
        "[EOT]",
        "[EOS]",
        "<|end_of_text|>",
        "<end_of_utterance>",
        "<eos>",
        "<turn|>",
        "<|tool_response>",
        "<｜end▁of▁sentence｜>",
        "[e~[",
        "<|ifm|im_end|>",
        "<|user|>",
        "<|observation|>",
    ];
    // The end of a fill-in-the-middle part: padding, repository and file separator. The first one a file has counts.
    const FIM: [&[&str]; 3] = [
        &["<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"],
        &["<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"],
        &["<|file_sep|>", "<|plamo:file_separator|>"],
    ];
    let id = |text: &str| ids.get(text).copied();
    // The last two start the next turn, which only this family uses as an end.
    let texts = &ENDS[..if pre == "flint" { ENDS.len() } else { ENDS.len() - 2 }];
    // Match llama.cpp f0eb2c123: `</s>` is EOG only when marked as a control token (e.g. PaddleOCR).
    let mut ends: HashSet<u32> = texts
        .iter()
        .filter_map(|t| {
            let id = id(t)?;
            (*t != "</s>" || kinds[id as usize] == TokKind::Control).then_some(id)
        })
        .collect();
    ends.extend(FIM.iter().zip(fim).filter(|(_, named)| named.is_none()).filter_map(|(texts, _)| texts.iter().find_map(|t| id(t))));
    for end in &ends {
        kinds[*end as usize] = TokKind::Control;
    }
    ends.extend(named.iter().chain(&fim).flatten());
    let has = |text: &str| id(text).is_some_and(|id| ends.contains(&id));
    // Models with channels write this between the parts of one answer.
    let part = (has("<|call|>") || has("<|calls|>")) && (has("<|return|>") || has("<|flush|>"));
    if part {
        if let Some(id) = id("<|end|>").filter(|id| ends.contains(id)) {
            ends.remove(&id);
            kinds[id as usize] = TokKind::UserDefined;
        }
    }
    ends
}

/// Finds the special tokens in `text`: where each one starts and ends, and which it is. `specials` begins with the longest,
/// and the first of them go first, as in llama.cpp. The text is read a few times for each length that they have, no matter
/// how many there are or in how many pieces the others have cut it. Those that `wanted` turns down are not looked for.
fn find_specials(specials: &[(String, u32)], text: &str, wanted: impl Fn(u32) -> bool) -> Vec<(usize, usize, u32)> {
    let mut taken = vec![false; text.len()];
    let mut found = Vec::new();
    for words in specials.chunk_by(|a, b| a.0.len() == b.0.len()) {
        let len = words[0].0.len();
        let mut places = occurrences(words, text);
        places.sort_unstable();
        for (word, start) in places {
            let end = start + len;
            // Those before it are at least as long, so one that is in the way covers its first or its last byte.
            if wanted(words[word].1) && !taken[start] && !taken[end - 1] && text.as_bytes()[start..end] == *words[word].0.as_bytes() {
                taken[start..end].fill(true);
                found.push((start, end, words[word].1));
            }
        }
    }
    found.sort_unstable();
    found
}

/// Which of `words`, all of the same length, may start where in `text`: every place where one does, and hardly another.
fn occurrences(words: &[(String, u32)], text: &str) -> Vec<(usize, usize)> {
    /// Searching for this many one by one is faster, as most do not occur.
    const FEW: usize = 8;
    /// Longer ones are not searched one by one, because each place where one starts costs its length again. A word of
    /// 100,000 bytes and a text that repeats it took 7 minutes per megabyte.
    const SHORT: usize = 64;
    let len = words[0].0.len();
    if words.len() <= FEW && len <= SHORT {
        let each = words.iter().enumerate().filter(|(_, (word, _))| text.contains(word.as_str()));
        return each.flat_map(|(i, (word, _))| starts(word, text).map(move |start| (i, start))).collect();
    }
    if len > text.len() {
        return Vec::new();
    }
    // The hash of the bytes in a window, which moves along the text: a number with a digit per byte, modulo a prime. The base
    // is another one each time, so a file can't hold many words that share a hash.
    const PRIME: u64 = (1 << 61) - 1;
    let modulo = |v: u128| {
        let v = (v as u64 & PRIME) + (v >> 61) as u64;
        if v >= PRIME {
            v - PRIME
        } else {
            v
        }
    };
    let base = 256 + RandomState::new().hash_one(0) % (PRIME - 256);
    let times = |a: u64, b: u64| modulo(a as u128 * b as u128);
    let add = |hash: u64, byte: u8| modulo(times(hash, base) as u128 + byte as u128 + 1);
    let hash = |bytes: &[u8]| bytes.iter().fold(0, |hash, b| add(hash, *b));
    let first = (1..len).fold(1, |power, _| times(power, base));
    let mut by_hash: HashMap<u64, Vec<usize>> = HashMap::with_capacity(words.len());
    for (i, (word, _)) in words.iter().enumerate() {
        let same = by_hash.entry(hash(word.as_bytes())).or_default();
        // Of two equal words only the first is ever found.
        if same.iter().all(|other| words[*other].0 != *word) {
            same.push(i);
        }
    }
    let text = text.as_bytes();
    let mut window = hash(&text[..len]);
    let mut places = Vec::new();
    for start in 0..=text.len() - len {
        if start > 0 {
            let gone = times(text[start - 1] as u64 + 1, first);
            window = add(modulo((window + PRIME - gone) as u128), text[start + len - 1]);
        }
        places.extend(by_hash.get(&window).into_iter().flatten().map(|word| (*word, start)));
    }
    places
}

/// Every place where `word` starts in `text`, also where two of them overlap.
fn starts<'a>(word: &'a str, text: &'a str) -> impl Iterator<Item = usize> + 'a {
    let mut from = 0;
    std::iter::from_fn(move || {
        let start = from + text[from..].find(word)?;
        from = start + word.chars().next().map_or(1, char::len_utf8);
        Some(start)
    })
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer> {
        let missing = |what: &str| Error::new(Code::MissingTokenizer, "model has no embedded tokenizer").with_detail(what.to_string());
        let model_name = g.get_str("tokenizer.ggml.model").ok_or_else(|| missing("tokenizer.ggml.model"))?;
        let no_tokens = || missing("tokenizer.ggml.tokens");
        let entry = g.get("tokenizer.ggml.tokens").ok_or_else(no_tokens)?;
        let raw = entry.as_arr().ok_or_else(no_tokens)?;
        let n = raw.len();
        let mut kinds: Vec<TokKind> = match g.get("tokenizer.ggml.token_type").and_then(Value::as_arr) {
            Some(a) if a.len() == n => a
                .iter()
                .map(|v| match v.as_i64().unwrap_or(1) {
                    2 => TokKind::Unknown,
                    3 => TokKind::Control,
                    4 => TokKind::UserDefined,
                    5 => TokKind::Unused,
                    6 => TokKind::Byte,
                    _ => TokKind::Normal,
                })
                .collect(),
            _ => vec![TokKind::Normal; n],
        };
        let scores: Vec<f32> = match g.get("tokenizer.ggml.scores").and_then(Value::as_arr) {
            Some(a) if a.len() == n => a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect(),
            _ => vec![0.0; n],
        };
        let gemma4 = model_name == "gemma4";
        let bpe = gemma4 || model_name == "gpt2";
        let merges = g.get("tokenizer.ggml.merges").and_then(Value::as_arr);
        // The tables take most of the time that a tokenizer needs, so the map of ids is built beside the others.
        let ids = || {
            let mut ids = HashMap::with_capacity(n);
            for (i, t) in raw.iter().filter_map(Value::as_str).enumerate() {
                ids.entry(t.to_string()).or_insert(i as u32);
            }
            ids
        };
        let (ids, (tokens, ranks)) = both("vocabulary", ids, || (str_arr(entry), merges.filter(|_| bpe).and_then(ranks)));
        let tokens = tokens.ok_or_else(no_tokens)?;
        let id_of = |k: &str| g.get_u64(k).filter(|v| (*v as usize) < n).map(|v| v as u32);
        let pre = g.get_str("tokenizer.ggml.pre").unwrap_or("default");
        let (eos, eot) = (id_of("tokenizer.ggml.eos_token_id"), id_of("tokenizer.ggml.eot_token_id"));
        let fim = ["fim_pad", "fim_rep", "fim_sep"].map(|name| id_of(&format!("tokenizer.ggml.{name}_token_id")));
        let ends = end_tokens(&ids, &mut kinds, pre, &[eos, eot, id_of("tokenizer.ggml.eom_token_id")], fim);
        let (byte_enc, byte_dec) = byte_tables();
        let specials: Vec<(String, u32)> = {
            let mut s: Vec<(String, u32)> = tokens
                .iter()
                .enumerate()
                .filter(|(i, t)| !t.is_empty() && matches!(kinds[*i], TokKind::Control | TokKind::UserDefined | TokKind::Unknown))
                .map(|(i, t)| (t.clone(), i as u32))
                .collect();
            s.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
            s
        };
        let mut tk = Tokenizer {
            model: Model::Bpe,
            unknown: kinds.iter().position(|k| *k == TokKind::Unknown).map(|i| i as u32),
            tokens,
            kinds,
            scores,
            ids,
            ranks: HashMap::new(),
            pre: Vec::new(),
            specials,
            bos: id_of("tokenizer.ggml.bos_token_id"),
            eos,
            eot,
            pad: id_of("tokenizer.ggml.padding_token_id"),
            ends,
            add_bos: false,
            add_eos: false,
            add_space_prefix: false,
            ignore_merges: false,
            numbers_in_threes: false,
            byte_enc,
            byte_dec,
        };
        match model_name {
            "gpt2" => {
                for p in pre_patterns(pre)? {
                    tk.pre.push(
                        Regex::new(&p)
                            .map_err(|e| Error::new(Code::TokenizerFailed, "bad pre-tokenizer pattern").with_detail(e.to_string()))?,
                    );
                }
                tk.ranks = ranks.ok_or_else(|| missing("tokenizer.ggml.merges"))?;
                tk.ignore_merges = matches!(
                    pre,
                    "llama3"
                        | "llama-v3"
                        | "llama-bpe"
                        | "tekken"
                        | "tekken-num3"
                        | "pixtral"
                        | "glm4"
                        | "lfm2"
                        | "falcon3"
                        | "qwen4"
                        | "minicpm5"
                        | "inkling2"
                );
                tk.add_bos = matches!(
                    pre,
                    "llama3" | "llama-v3" | "llama-bpe" | "tekken" | "tekken-num3" | "pixtral" | "lfm2" | "falcon3" | "falcon-h1"
                );
                tk.numbers_in_threes = pre == "tekken-num3";
            }
            "llama" => {
                tk.model = Model::Spm;
                tk.add_bos = true;
                tk.add_space_prefix = true;
            }
            "gemma4" => {
                tk.model = Model::Gemma4;
                tk.ranks = ranks.ok_or_else(|| missing("tokenizer.ggml.merges"))?;
                // What has no token at all is left out.
                tk.unknown = None;
            }
            "bert" => {
                tk.set_word_piece(g)?;
                return Ok(tk);
            }
            other => {
                return Err(Error::new(Code::MissingTokenizer, format!("tokenizer type '{other}' is not supported")));
            }
        }
        if let Some(b) = g.get("tokenizer.ggml.add_bos_token").and_then(Value::as_bool) {
            tk.add_bos = b;
        }
        // The first files of Gemma 4 say no by mistake.
        tk.add_bos |= gemma4;
        if let Some(b) = g.get("tokenizer.ggml.add_eos_token").and_then(Value::as_bool) {
            tk.add_eos = b;
        }
        if let Some(b) = g.get("tokenizer.ggml.add_space_prefix").and_then(Value::as_bool) {
            tk.add_space_prefix = b;
        }
        Ok(tk)
    }

    /// Makes this the tokenizer of a BERT model, with the defaults of llama.cpp. Such a model always gets a text between two
    /// special tokens, whatever the file says about adding them.
    fn set_word_piece(&mut self, g: &Gguf) -> Result<()> {
        for key in ["lowercase", "strip_accents"] {
            if g.get(&format!("tokenizer.ggml.normalizer.{key}")).and_then(Value::as_bool) == Some(false) {
                return Err(Error::new(Code::MissingTokenizer, "WordPiece vocabularies that keep case or accents are not supported"));
            }
        }
        let id = |name: &str, default: u64| {
            let id = g.get_u64(&format!("tokenizer.ggml.{name}_token_id")).filter(|id| *id < self.tokens.len() as u64).unwrap_or(default);
            let missing = || Error::new(Code::MissingTokenizer, "the vocabulary lacks a special token").with_detail(name.to_string());
            self.tokens.get(id as usize).filter(|text| !text.is_empty()).map(|_| id as u32).ok_or_else(missing)
        };
        // The files spell it like this.
        let (start, end, unknown) = (id("bos", 101)?, id("seperator", 102)?, id("unknown", 100)?);
        let longest = self.tokens.iter().map(String::len).max().unwrap_or(0);
        // Every piece of a word is looked up in all lengths up to this one.
        if longest > 1024 {
            return Err(Error::new(Code::MissingTokenizer, format!("a token of {longest} bytes is too long")));
        }
        self.model = Model::WordPiece(longest);
        (self.bos, self.eos, self.unknown) = (Some(start), Some(end), Some(unknown));
        (self.add_bos, self.add_eos) = (true, true);
        if !self.specials.iter().any(|(_, id)| *id == unknown) {
            self.specials.push((self.tokens[unknown as usize].clone(), unknown));
            self.specials.sort_by_key(|(word, _)| Reverse(word.len()));
        }
        Ok(())
    }

    /// Opens the tokenizer of a GGUF file or a Hugging Face model directory.
    pub fn open(path: &std::path::Path) -> Result<Tokenizer> {
        let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase());
        if path.is_dir() || matches!(ext.as_deref(), Some("safetensors") | Some("json")) {
            let dir = if path.is_dir() { path } else { path.parent().unwrap_or(std::path::Path::new(".")) };
            Self::from_hf_dir(dir, 0)
        } else {
            Self::from_gguf(&Gguf::open(path)?)
        }
    }

    /// Reads a byte-level BPE tokenizer from a Hugging Face model directory
    /// (`tokenizer.json` plus optional `tokenizer_config.json`). The vocabulary is padded
    /// to `n_vocab` entries when the checkpoint's embedding matrix is larger.
    pub fn from_hf_dir(dir: &std::path::Path, n_vocab: usize) -> Result<Tokenizer> {
        use std::io::Read;
        const MAX_JSON_FILE: u64 = 100 * 1024 * 1024;
        const MAX_PRETOK_DEPTH: usize = 32;
        let bad = |what: &str| Error::new(Code::MissingTokenizer, "tokenizer.json is not usable").with_detail(what.to_string());
        let read = |name: &str| -> Result<Option<serde_json::Value>> {
            let file = match std::fs::File::open(dir.join(name)) {
                Ok(f) => f,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(e.into()),
            };
            let mut b = Vec::new();
            file.take(MAX_JSON_FILE + 1).read_to_end(&mut b)?;
            if b.len() as u64 > MAX_JSON_FILE {
                return Err(bad(&format!("{name}: exceeds size limit")));
            }
            serde_json::from_slice(&b).map(Some).map_err(|e| bad(&format!("{name}: {e}")))
        };
        let tj = read("tokenizer.json")?.ok_or_else(|| bad("tokenizer.json not found"))?;
        let cfg = read("tokenizer_config.json")?.unwrap_or(serde_json::Value::Null);
        let m = tj.get("model").ok_or_else(|| bad("no model"))?;
        if m.get("type").and_then(|v| v.as_str()) != Some("BPE") {
            return Err(Error::new(Code::MissingTokenizer, "only byte-level BPE tokenizers are supported for safetensors models"));
        }
        let vocab = m.get("vocab").and_then(|v| v.as_object()).ok_or_else(|| bad("no vocab"))?;
        let added = tj.get("added_tokens").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        const MOST: usize = 4_000_000;
        if n_vocab > MOST {
            return Err(bad("vocabulary too large"));
        }
        // Without the weights of a model, nothing says how many tokens there are.
        let ids = if n_vocab > 0 { n_vocab } else { MOST } as u64;
        let mut size = n_vocab;
        for id in vocab.values().map(Some).chain(added.iter().map(|a| a.get("id"))) {
            let id = id.and_then(|v| v.as_u64()).filter(|id| *id < ids).ok_or_else(|| bad("a token has no possible id"))?;
            size = size.max(id as usize + 1);
        }
        let defined = vocab.len().saturating_add(added.len());
        if n_vocab == 0 && size > defined.saturating_mul(4).saturating_add(4096) {
            return Err(bad("vocabulary ids are too sparse"));
        }
        let mut tokens: Vec<String> = (0..size).map(|i| format!("<unused_{i}>")).collect();
        let mut kinds = vec![TokKind::Unused; size];
        for (t, id) in vocab {
            let i = id.as_u64().unwrap_or(0) as usize;
            tokens[i] = t.clone();
            kinds[i] = TokKind::Normal;
        }
        for a in &added {
            let i = a.get("id").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let c = a.get("content").and_then(|v| v.as_str()).ok_or_else(|| bad("added token without content"))?;
            tokens[i] = c.to_string();
            kinds[i] = if a.get("special").and_then(|v| v.as_bool()).unwrap_or(false) { TokKind::Control } else { TokKind::UserDefined };
        }
        let mut ids = HashMap::with_capacity(size);
        for (i, t) in tokens.iter().enumerate() {
            ids.entry(t.clone()).or_insert(i as u32);
        }
        let mut ranks = HashMap::new();
        if let Some(ms) = m.get("merges").and_then(|v| v.as_array()) {
            for (rank, e) in ms.iter().enumerate() {
                let pair = match e {
                    serde_json::Value::String(s) => s.contains(' ').then(|| s.clone()),
                    serde_json::Value::Array(a) if a.len() == 2 => {
                        Some(format!("{} {}", a[0].as_str().unwrap_or(""), a[1].as_str().unwrap_or("")))
                    }
                    _ => None,
                };
                if let Some(p) = pair {
                    ranks.insert(p, rank as u32);
                }
            }
        }
        // pre-tokenizer: collect Split regexes, Digits and ByteLevel in order
        let mut patterns: Vec<String> = Vec::new();
        fn walk(v: &serde_json::Value, out: &mut Vec<String>, depth: usize) -> Result<()> {
            if depth > MAX_PRETOK_DEPTH {
                return Err(Error::new(Code::MissingTokenizer, "tokenizer.json is not usable")
                    .with_detail("pre-tokenizer sequence is nested too deeply"));
            }
            match v.get("type").and_then(|t| t.as_str()) {
                Some("Sequence") => {
                    for c in v.get("pretokenizers").and_then(|p| p.as_array()).into_iter().flatten() {
                        walk(c, out, depth + 1)?;
                    }
                }
                Some("Split") => {
                    if let Some(r) = v.get("pattern").and_then(|p| p.get("Regex")).and_then(|r| r.as_str()) {
                        out.push(r.to_string());
                    }
                }
                Some("Digits") => out.push(if v.get("individual_digits").and_then(|b| b.as_bool()).unwrap_or(false) {
                    r"\p{N}".into()
                } else {
                    r"\p{N}+".into()
                }),
                Some("ByteLevel") if v.get("use_regex").and_then(|b| b.as_bool()).unwrap_or(true) => out.push(GPT2.to_string()),
                _ => {}
            }
            Ok(())
        }
        if let Some(p) = tj.get("pre_tokenizer").filter(|p| !p.is_null()) {
            walk(p, &mut patterns, 0)?;
        }
        if patterns.is_empty() {
            patterns.push(GPT2.to_string());
        }
        if too_large(&patterns) {
            return Err(bad("the pre-tokenizer patterns are too large"));
        }
        let mut pre = Vec::new();
        for p in &patterns {
            pre.push(Regex::new(p).map_err(|e| Error::new(Code::TokenizerFailed, "bad pre-tokenizer pattern").with_detail(e.to_string()))?);
        }
        let tok_str = |key: &str| -> Option<String> {
            match cfg.get(key)? {
                serde_json::Value::String(s) => Some(s.clone()),
                o => o.get("content").and_then(|c| c.as_str()).map(String::from),
            }
        };
        let by_name = |key: &str| tok_str(key).and_then(|s| ids.get(&s).copied());
        let eos = by_name("eos_token");
        let ends = end_tokens(&ids, &mut kinds, "", &[eos], [None; 3]);
        let specials: Vec<(String, u32)> = {
            let mut s: Vec<(String, u32)> = tokens
                .iter()
                .enumerate()
                .filter(|(i, t)| !t.is_empty() && matches!(kinds[*i], TokKind::Control | TokKind::UserDefined))
                .map(|(i, t)| (t.clone(), i as u32))
                .collect();
            s.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
            s
        };
        let (byte_enc, byte_dec) = byte_tables();
        let bos = by_name("bos_token");
        // Many folders, those of Llama 3 among them, only say it here.
        let starts = || tj.get("post_processor").and_then(first_special).and_then(|t| ids.get(t).copied());
        let add_bos = cfg.get("add_bos_token").and_then(|b| b.as_bool()).unwrap_or_else(|| bos.is_some() && starts() == bos);
        Ok(Tokenizer {
            model: Model::Bpe,
            unknown: None,
            tokens,
            kinds,
            scores: vec![0.0; size],
            ranks,
            pre,
            specials,
            bos,
            eos,
            eot: None,
            pad: by_name("pad_token"),
            ends,
            add_bos,
            add_eos: cfg.get("add_eos_token").and_then(|b| b.as_bool()).unwrap_or(false),
            add_space_prefix: false,
            ignore_merges: m.get("ignore_merges").and_then(|b| b.as_bool()).unwrap_or(false),
            numbers_in_threes: false,
            ids,
            byte_enc,
            byte_dec,
        })
    }

    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.ids.get(s).copied()
    }

    pub fn is_eog(&self, id: u32) -> bool {
        self.ends.contains(&id)
    }

    /// Encodes text. `parse_special` lets special-token text map to its id.
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_special && self.add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        // Added tokens that aren't control tokens are found in any text, as in llama.cpp.
        let specials = find_specials(&self.specials, text, |id| parse_special || self.kinds[id as usize] == TokKind::UserDefined);
        let mut at = 0;
        for (start, end, special) in specials.into_iter().map(|(start, end, id)| (start, end, Some(id))).chain([(text.len(), 0, None)]) {
            let part = &text[at..start];
            if !part.is_empty() {
                match self.model {
                    Model::Bpe => self.encode_bpe(part, &mut out),
                    // Each part gets the space, not only the first one.
                    Model::Spm if self.add_space_prefix => self.encode_spm(&format!(" {part}"), &mut out),
                    Model::Spm => self.encode_spm(part, &mut out),
                    Model::Gemma4 => self.encode_gemma4(part, &mut out),
                    Model::WordPiece(longest) => {
                        wordpiece::encode(part, &self.ids, longest, self.unknown.expect("set with the model"), &mut out)
                    }
                }
            }
            out.extend(special);
            at = end;
        }
        if add_special && self.add_eos {
            if let Some(e) = self.eos {
                out.push(e);
            }
        }
        out
    }

    fn pre_split<'a>(pre: &[Regex], text: &'a str) -> Vec<&'a str> {
        // each regex isolates its matches; the gaps go to the next regex
        let mut pieces: Vec<(usize, usize, bool)> = vec![(0, text.len(), false)];
        for re in pre {
            let mut next = Vec::new();
            for (s, e, done) in pieces {
                if done {
                    next.push((s, e, true));
                    continue;
                }
                let mut pos = s;
                // The search gives up on a run of a million characters and repeats that error for ever. What is left then
                // stays one piece.
                for m in re.find_iter(&text[s..e]).map_while(|m| m.ok()) {
                    let (ms, me) = (s + m.start(), s + m.end());
                    if me == ms {
                        continue;
                    }
                    if ms > pos {
                        next.push((pos, ms, false));
                    }
                    next.push((ms, me, true));
                    pos = me;
                }
                if pos < e {
                    next.push((pos, e, false));
                }
            }
            pieces = next;
        }
        pieces.into_iter().map(|(s, e, _)| &text[s..e]).collect()
    }

    fn encode_bpe(&self, text: &str, out: &mut Vec<u32>) {
        let mut pieces = Self::pre_split(&self.pre, text);
        if self.numbers_in_threes {
            pieces = pieces.into_iter().flat_map(in_threes).collect();
        }
        // Text repeats the same words over and over, so each is merged once: this is where its tokens are in `out`.
        let mut seen: HashMap<&str, (usize, usize)> = HashMap::new();
        for piece in pieces {
            if let Some(&(from, to)) = seen.get(piece) {
                out.extend_from_within(from..to);
                continue;
            }
            let from = out.len();
            let mapped: String = piece.bytes().map(|b| self.byte_enc[b as usize]).collect();
            if self.ignore_merges {
                if let Some(id) = self.ids.get(&mapped) {
                    out.push(*id);
                    continue;
                }
            }
            for s in self.merge_by_rank(&mapped) {
                match self.ids.get(s) {
                    Some(id) => out.push(*id),
                    None => {
                        // unmergeable symbol: fall back to its single-character tokens
                        for c in s.chars() {
                            if let Some(id) = self.ids.get(&c.to_string()) {
                                out.push(*id);
                            }
                        }
                    }
                }
            }
            seen.insert(piece, (from, out.len()));
        }
    }

    fn merge_by_rank<'a>(&self, text: &'a str) -> Vec<&'a str> {
        merge(text, |a, b| self.ranks.get(&[a, " ", b].concat()).map(|rank| Reverse(*rank)))
    }

    fn encode_gemma4(&self, text: &str, out: &mut Vec<u32>) {
        let text = text.replace(' ', "\u{2581}");
        let mut rest = text.as_str();
        while !rest.is_empty() {
            // Runs of line breaks and the text between them never join.
            let breaks = rest.starts_with('\n');
            let (piece, after) = rest.split_at(rest.find(|c| (c == '\n') != breaks).unwrap_or(rest.len()));
            match self.ids.get(piece).filter(|_| breaks) {
                Some(id) => out.push(*id),
                None => self.push_symbols(self.merge_by_rank(piece), out),
            }
            rest = after;
        }
    }

    fn encode_spm(&self, text: &str, out: &mut Vec<u32>) {
        // SentencePiece: escape spaces, greedy highest-score merge of adjacent symbols.
        let esc: String = text.replace(' ', "\u{2581}");
        let syms = merge(&esc, |a, b| {
            let id = *self.ids.get(&format!("{a}{b}"))?;
            Some(score_order(self.scores[id as usize]))
        });
        self.push_symbols(syms, out);
    }

    /// Adds the token of each symbol, or one for each of its bytes.
    fn push_symbols(&self, syms: Vec<&str>, out: &mut Vec<u32>) {
        for s in syms {
            if let Some(id) = self.ids.get(s) {
                out.push(*id);
            } else {
                for b in s.bytes() {
                    let t = format!("<0x{b:02X}>");
                    if let Some(id) = self.ids.get(&t) {
                        out.push(*id);
                    } else if let Some(u) = self.unknown {
                        out.push(u);
                    }
                }
            }
        }
    }

    /// Bytes of one token. Control tokens give their text when `special` is set.
    pub fn token_bytes(&self, id: u32, special: bool) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else { return Vec::new() };
        match self.kinds[id as usize] {
            TokKind::Control if self.model == Model::Bpe && !special => Vec::new(),
            TokKind::Control | TokKind::Unknown | TokKind::Unused if self.model != Model::Bpe => {
                if special {
                    t.as_bytes().to_vec()
                } else {
                    Vec::new()
                }
            }
            TokKind::Control | TokKind::UserDefined => t.as_bytes().to_vec(),
            TokKind::Byte => parse_byte_token(t).map(|b| vec![b]).unwrap_or_default(),
            _ => match self.model {
                Model::Bpe => t.chars().filter_map(|c| self.byte_dec.get(&c).copied()).collect(),
                Model::Spm | Model::Gemma4 | Model::WordPiece(_) => t.replace('\u{2581}', " ").into_bytes(),
            },
        }
    }

    /// Decodes ids to text. Incomplete UTF-8 at the end is replaced; use
    /// `Detok` for streaming.
    pub fn decode(&self, ids: &[u32], special: bool) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            bytes.extend(self.token_bytes(*id, special));
        }
        let s = String::from_utf8_lossy(&bytes).into_owned();
        if self.model == Model::Spm && self.add_space_prefix {
            return s.strip_prefix(' ').map(String::from).unwrap_or(s);
        }
        s
    }
}

/// Cuts a number into groups of three digits, counted from its end, and leaves other text whole. llama.cpp does this with
/// `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`, which looks at the rest of the number again for each group.
fn in_threes(piece: &str) -> Vec<&str> {
    if !piece.starts_with(char::is_numeric) {
        return vec![piece];
    }
    let starts: Vec<usize> = piece.char_indices().map(|(at, _)| at).chain([piece.len()]).collect();
    let digits = starts.len() - 1;
    let cuts: Vec<usize> = [0].into_iter().chain((1..=digits).filter(|i| (digits - i) % 3 == 0)).collect();
    cuts.windows(2).map(|c| &piece[starts[c[0]]..starts[c[1]]]).collect()
}

fn parse_byte_token(t: &str) -> Option<u8> {
    let h = t.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(h, 16).ok()
}

/// Streaming detokenizer: holds back incomplete UTF-8 sequences.
pub struct Detok {
    pending: Vec<u8>,
    first: bool,
}

impl Default for Detok {
    fn default() -> Self {
        Self::new()
    }
}

impl Detok {
    pub fn new() -> Self {
        Detok { pending: Vec::new(), first: true }
    }

    pub fn push(&mut self, tk: &Tokenizer, id: u32, special: bool) -> String {
        let mut b = tk.token_bytes(id, special);
        if self.first && !b.is_empty() {
            self.first = false;
            if tk.model == Model::Spm && tk.add_space_prefix && b[0] == b' ' {
                b.remove(0);
            }
        }
        self.pending.extend(b);
        let mut text = String::new();
        // What is left after it is at most the start of a character.
        while let Err(e) = std::str::from_utf8(&self.pending) {
            let (good, bad) = (e.valid_up_to(), e.error_len());
            text.push_str(&String::from_utf8_lossy(&self.pending[..good]));
            let Some(bad) = bad else {
                self.pending.drain(..good);
                return text;
            };
            text.push('\u{FFFD}');
            self.pending.drain(..good + bad);
        }
        text.push_str(&String::from_utf8_lossy(&self.pending));
        self.pending.clear();
        text
    }

    pub fn flush(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

/// The special token that the `post_processor` of a `tokenizer.json` writes before a text.
fn first_special(post: &serde_json::Value) -> Option<&str> {
    let all = post.get("processors").and_then(|p| p.as_array()).map_or(std::slice::from_ref(post), Vec::as_slice);
    let template = all.iter().find(|p| p.get("type").is_some_and(|t| t == "TemplateProcessing"))?;
    template.get("single")?.get(0)?.get("SpecialToken")?.get("id")?.as_str()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_unknown_pre_tokenizer_is_reported_in_llama_cpps_words() {
        // Draggy tells the user why a model doesn't load by looking for these words.
        assert_eq!(pre_patterns("tiktoken9").unwrap_err().message, "unknown pre-tokenizer type: 'tiktoken9'");
    }

    #[test]
    fn byte_table_is_bijective() {
        let (e, d) = byte_tables();
        for b in 0..256usize {
            assert_eq!(d[&e[b]] as usize, b);
        }
        assert_eq!(e[b' ' as usize], '\u{120}');
    }

    /// The first two are what the folders of Llama 3 and Gemma 3 say, and the others have no start token.
    #[test]
    fn a_folder_says_whether_a_text_gets_a_start_token() {
        let dir = std::env::temp_dir().join(format!("draggy-start-token-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let special = |t: &str| json!({ "SpecialToken": { "id": t, "type_id": 0 } });
        let text = json!({ "Sequence": { "id": "A", "type_id": 0 } });
        let template =
            |single: Vec<serde_json::Value>| json!({ "type": "TemplateProcessing", "single": single, "pair": [], "special_tokens": {} });
        let bytes = json!({ "type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true });
        for (bos, post, adds) in [
            (
                "<|begin_of_text|>",
                json!({ "type": "Sequence", "processors": [bytes, template(vec![special("<|begin_of_text|>"), text.clone()])] }),
                true,
            ),
            ("<bos>", template(vec![special("<bos>"), text.clone()]), true),
            ("<bos>", template(vec![text.clone(), special("<bos>")]), false),
            ("<bos>", template(vec![special("<other>"), text.clone(), special("<bos>")]), false),
            ("<bos>", bytes.clone(), false),
            ("<bos>", serde_json::Value::Null, false),
        ] {
            let added = [bos, "<other>"].into_iter().zip(1..).map(|(t, id)| json!({ "id": id, "content": t, "special": true }));
            let tokenizer = json!({
                "added_tokens": added.collect::<Vec<_>>(),
                "post_processor": post,
                "model": { "type": "BPE", "vocab": { "a": 0 }, "merges": [] },
            });
            std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
            for (says, adds) in [(None, adds), (Some(true), true), (Some(false), false)] {
                let mut config = json!({ "bos_token": bos });
                if let Some(says) = says {
                    config["add_bos_token"] = json!(says);
                }
                std::fs::write(dir.join("tokenizer_config.json"), config.to_string()).unwrap();
                let ids = Tokenizer::from_hf_dir(&dir, 0).unwrap().encode("a", true, true);
                assert_eq!(ids, if adds { vec![1, 0] } else { vec![0] }, "{bos} {post} {says:?}");
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_run_of_one_character_never_blocks_the_split() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for name in ["gpt2", "llama3", "qwen2", "qwen35", "minicpm5", "tekken", "tekken-num3", "inkling2", "deepseek-v3", "default"] {
                let pre: Vec<Regex> = pre_patterns(name).unwrap().iter().map(|p| Regex::new(p).unwrap()).collect();
                for c in [" ", "a", "!", "\n", "1", "é"] {
                    let text = format!("Hi {} there", c.repeat(1_200_000));
                    let pieces = Tokenizer::pre_split(&pre, &text);
                    assert!(pieces.concat() == text && pieces[0] == "Hi", "{name} {c:?}");
                    assert!(pieces.into_iter().flat_map(in_threes).collect::<String>() == text, "{name} {c:?}");
                }
            }
            tx.send(()).unwrap();
        });
        rx.recv_timeout(std::time::Duration::from_secs(60)).expect("it ends and loses no text");
    }

    #[test]
    fn numbers_are_cut_from_their_end() {
        for (number, groups) in [
            ("1", vec!["1"]),
            ("123", vec!["123"]),
            ("1234", vec!["1", "234"]),
            ("12345678", vec!["12", "345", "678"]),
            ("٣٤٥٦½", vec!["٣٤", "٥٦½"]),
            (" 1234", vec![" 1234"]),
            ("abcd", vec!["abcd"]),
        ] {
            assert_eq!(in_threes(number), groups);
        }
    }

    #[test]
    fn minicpm5_cuts_numbers_before_anything_else() {
        let split = |name: &str, text: &'static str| {
            let pre: Vec<Regex> = pre_patterns(name).unwrap().iter().map(|p| Regex::new(p).unwrap()).collect();
            Tokenizer::pre_split(&pre, text)
        };
        assert_eq!(split("minicpm5", "a  1234 b"), ["a", "  ", "123", "4", " b"]);
        // The other types leave the last space before a number on its own.
        assert_eq!(split("llama3", "a  1234 b"), ["a", " ", " ", "123", "4", " b"]);
    }

    #[test]
    fn inkling2_cuts_words_where_capitals_start() {
        let pre: Vec<Regex> = pre_patterns("inkling2").unwrap().iter().map(|p| Regex::new(p).unwrap()).collect();
        let split = |text: &'static str| Tokenizer::pre_split(&pre, text);
        assert_eq!(split("camelCase HTMLPage it's 12345"), ["camel", "Case", " HTMLPage", " it's", " ", "123", "45"]);
        // A slash on the line after punctuation still belongs to it.
        assert_eq!(split("x.\n/y"), ["x", ".\n/", "y"]);
    }

    #[test]
    fn merge_joins_the_best_leftmost_pair_first() {
        // What merging means, one full search per step.
        fn slow(text: &str, priority: impl Fn(&str, &str) -> Option<u32>) -> Vec<String> {
            let mut syms: Vec<String> = text.chars().map(String::from).collect();
            loop {
                let mut best: Option<(u32, usize)> = None;
                for i in 1..syms.len() {
                    if let Some(p) = priority(&syms[i - 1], &syms[i]) {
                        if best.is_none_or(|(b, _)| p > b) {
                            best = Some((p, i));
                        }
                    }
                }
                let Some((_, i)) = best else { return syms };
                let right = syms.remove(i);
                syms[i - 1].push_str(&right);
            }
        }
        let mut seed = 1u64;
        let mut next = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        for _ in 0..500 {
            let text: String = (0..next(40)).map(|_| ['a', 'b', 'é'][next(3) as usize]).collect();
            // Few levels, so that many pairs tie, and longest strings that cannot grow.
            let salt = next(1000) as usize;
            let priority = |a: &str, b: &str| {
                let sum = a.bytes().chain([7]).chain(b.bytes()).fold(salt, |h, b| h * 31 % 10007 + b as usize);
                (sum % 3 > 0 && a.len() + b.len() < 9).then_some(sum as u32 % 4)
            };
            assert_eq!(merge(&text, priority), slow(&text, priority), "{text}");
        }
    }

    #[test]
    fn merge_of_a_long_run_is_quick() {
        let text = "a".repeat(300_000);
        let start = std::time::Instant::now();
        let syms = merge(&text, |a, b| (a.len() == b.len() && a.len() < 16).then_some(Reverse(a.len())));
        assert_eq!(syms.len(), 300_000usize.div_ceil(16));
        assert!(start.elapsed().as_secs() < 5, "{:?}", start.elapsed());
    }

    #[test]
    fn scores_order_like_numbers() {
        let scores = [f32::NEG_INFINITY, -1e9, -2.0, -0.5, 0.0, 0.5, 3.0, f32::INFINITY];
        assert!(scores.windows(2).all(|w| score_order(w[0]) < score_order(w[1])));
        assert_eq!(score_order(-0.0), score_order(0.0));
    }

    /// The texts that end an answer in a vocabulary where every token but the one called `named` is marked as plain text.
    fn ends(vocab: &[&str], pre: &str, named: Option<&str>) -> (Vec<String>, Vec<TokKind>) {
        let ids: HashMap<String, u32> = vocab.iter().enumerate().map(|(i, t)| (t.to_string(), i as u32)).collect();
        let mut kinds = vec![TokKind::Normal; vocab.len()];
        let found = end_tokens(&ids, &mut kinds, pre, &[named.map(|t| ids[t])], [None; 3]);
        (vocab.iter().filter(|t| found.contains(&ids[**t])).map(|t| t.to_string()).collect(), kinds)
    }

    #[test]
    fn answers_end_where_llama_cpp_ends_them() {
        // Llama 3 ends a tool call with <|eom_id|>, and its files name only <|eot_id|>.
        let llama = ["a", "<|begin_of_text|>", "<|end_of_text|>", "<|eom_id|>", "<|eot_id|>", "<|python_tag|>"];
        let (found, kinds) = ends(&llama, "llama-bpe", Some("<|eot_id|>"));
        assert_eq!(found, ["<|end_of_text|>", "<|eom_id|>", "<|eot_id|>"]);
        assert_eq!((kinds[0], kinds[3]), (TokKind::Normal, TokKind::Control));
        assert_eq!(ends(&["a", "stop"], "", Some("stop")).0, ["stop"]);
        let qwen = ["<|im_end|>", "<|fim_prefix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "[PAD]"];
        assert_eq!(ends(&qwen, "qwen2", None).0, ["<|im_end|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"]);
        assert_eq!(ends(&["<|user|>", "<|observation|>"], "flint", None).0.len(), 2);
        assert_eq!(ends(&["<|user|>", "<|observation|>"], "glm4", None).0.len(), 0);
    }

    #[test]
    fn an_end_mark_inside_an_answer_does_not_end_it() {
        assert_eq!(ends(&["<|end|>"], "", None).0, ["<|end|>"]);
        for rest in [["<|return|>", "<|call|>"], ["<|calls|>", "<|flush|>"]] {
            let (found, kinds) = ends(&["<|end|>", rest[0], rest[1]], "", None);
            assert_eq!((found.as_slice(), kinds[0]), (&rest.map(String::from)[..], TokKind::UserDefined));
        }
        let (found, kinds) = ends(&["</s>"], "", None);
        assert!(found.is_empty());
        assert_eq!(kinds[0], TokKind::Normal);
        let ids: HashMap<String, u32> = [("</s>".to_string(), 0)].into_iter().collect();
        let mut ctrl_kinds = vec![TokKind::Control];
        assert!(end_tokens(&ids, &mut ctrl_kinds, "", &[None], [None; 3]).contains(&0));
        assert_eq!(ends(&["</s>"], "", Some("</s>")).0, ["</s>"]);
        let (found, kinds) = ends(&["</s>", "<|tool_response>"], "", None);
        assert_eq!((found.as_slice(), kinds[0]), (&["<|tool_response>".to_string()][..], TokKind::Normal));
        assert_eq!(ends(&["</s>", "<rfl:parameter name=\""], "", None).0.len(), 0);
    }

    fn one_after_the_other(specials: &[(String, u32)], text: &str) -> Vec<(usize, usize, u32)> {
        let mut parts = vec![(0, text.len(), None)];
        for (word, id) in specials {
            let mut next = Vec::new();
            for (mut start, end, special) in parts {
                while let Some(at) = text[start..end].find(word.as_str()).filter(|_| special.is_none()) {
                    next.extend([(start, start + at, None), (start + at, start + at + word.len(), Some(*id))]);
                    start += at + word.len();
                }
                next.push((start, end, special));
            }
            parts = next;
        }
        parts.into_iter().filter_map(|(start, end, special)| Some((start, end, special?))).collect()
    }

    #[test]
    fn special_tokens_are_found_like_splitting_at_one_after_the_other() {
        let words = ["aéb", "ébé", "aa", "éa", "ab", "b"];
        let specials: Vec<(String, u32)> = words.iter().zip(0..).map(|(w, id)| (w.to_string(), id)).collect();
        let mut seed = 3u64;
        for _ in 0..5000 {
            let mut next = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) as usize
            };
            let text: String = (0..next() % 20).map(|_| ['a', 'b', 'é', 'c'][next() % 4]).collect();
            // Some without the last ones, which are found nearly everywhere.
            let specials = &specials[..3 + next() % 4];
            assert_eq!(find_specials(specials, &text, |_| true), one_after_the_other(specials, &text), "{text}");
        }
    }

    #[test]
    fn special_tokens_that_look_alike_stay_apart() {
        // These two words of 2048 letters have the same hash modulo 2^64, whatever the base is.
        let word = |flip: u32| -> String { (0..2048u32).map(|i| if (i.count_ones() + flip) % 2 == 0 { 'a' } else { 'b' }).collect() };
        // Each of the 10 parts is one word or the other, which makes 1024 of them.
        let long = |n: u32| -> String { (0..10).map(|part| word(n >> part & 1)).collect() };
        let specials: Vec<(String, u32)> = (0..1024).map(|n| (long(n), n)).collect();
        let text = format!("{}c{}", long(1000), long(77));
        assert_eq!(occurrences(&specials, &text), [(1000, 0), (77, 20481)]);
    }

    #[test]
    fn many_special_tokens_of_one_length_are_found_too() {
        // All words of two and three letters, so nearly every place starts several.
        let letters = ["a", "b", "é"];
        let two: Vec<String> = letters.iter().flat_map(|a| letters.map(|b| format!("{a}{b}"))).collect();
        let three = two.iter().flat_map(|a| letters.map(|b| format!("{a}{b}")));
        let mut words: Vec<String> = three.chain(two.clone()).filter(|w| w != "aba" && w != "bb").chain(["aa".into()]).collect();
        words.sort_by_key(|w| Reverse(w.len()));
        let specials: Vec<(String, u32)> = words.into_iter().zip(0..).collect();
        let mut seed = 5u64;
        for _ in 0..5000 {
            let mut next = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) as usize
            };
            let text: String = (0..next() % 20).map(|_| ["a", "b", "é", "c"][next() % 4]).collect();
            assert_eq!(find_specials(&specials, &text, |_| true), one_after_the_other(&specials, &text), "{text}");
        }
    }

    #[test]
    fn many_special_tokens_and_unknown_bytes_take_little_time() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut tk = tokenizer((0..200_000).map(|i| format!("<{i}>")).collect());
            tk.specials = (0..200_000).rev().map(|i| (format!("<{i}>"), i)).collect();
            tk.specials.sort_by_key(|(word, _)| Reverse(word.len()));
            assert_eq!(tk.encode(&"<7>".repeat(1_000_000), false, true), vec![7; 1_000_000]);
            tk.model = Model::Spm;
            assert!(tk.encode(&"é".repeat(1_000_000), false, false).is_empty());
            tx.send(()).unwrap();
        });
        rx.recv_timeout(std::time::Duration::from_secs(20)).expect("it ends soon");
    }

    #[test]
    fn a_long_special_token_in_a_text_that_repeats_it_takes_little_time() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let word = "a".repeat(100_000);
            let found = find_specials(&[(word.clone(), 0)], &"a".repeat(1 << 20), |_| true);
            assert_eq!(found, (0..10).map(|i| (i * word.len(), (i + 1) * word.len(), 0)).collect::<Vec<_>>());
            tx.send(()).unwrap();
        });
        rx.recv_timeout(std::time::Duration::from_secs(20)).expect("it ends soon");
    }

    #[test]
    fn detok_writes_what_follows_bad_bytes_at_once() {
        let mut tk = tokenizer(["<0xFF>", "<0xC3>", "ab"].map(String::from).to_vec());
        tk.kinds = vec![TokKind::Byte, TokKind::Byte, TokKind::Normal];
        tk.byte_dec = [('a', b'a'), ('b', b'b')].into();
        let mut det = Detok::new();
        assert_eq!(det.push(&tk, 1, false), "");
        assert_eq!(det.push(&tk, 0, false), "\u{FFFD}\u{FFFD}");
        assert_eq!(det.push(&tk, 1, false), "");
        assert_eq!(det.push(&tk, 2, false), "\u{FFFD}ab");
        assert_eq!(det.flush(), "");
    }

    #[test]
    fn added_tokens_are_found_without_parsing_special_ones() {
        let mut tk = tokenizer(["a", "<think>", "<|end|>"].map(String::from).to_vec());
        tk.kinds = vec![TokKind::Normal, TokKind::UserDefined, TokKind::Control];
        tk.specials = vec![("<think>".into(), 1), ("<|end|>".into(), 2)];
        assert_eq!(tk.encode("a<think>a", false, false), [0, 1, 0]);
        assert_eq!(tk.encode("a<|end|>", false, true), [0, 2]);
        assert!(!tk.encode("a<|end|>", false, false).contains(&2));
    }

    /// As in llama.cpp, where a text after a special token gets its space like the first one.
    #[test]
    fn a_space_goes_in_front_of_every_text() {
        let mut tk = tokenizer(["\u{2581}", "a", "\u{2581}a", "<s>", "  "].map(String::from).to_vec());
        tk.model = Model::Spm;
        (tk.kinds[3], tk.kinds[4]) = (TokKind::Control, TokKind::UserDefined);
        tk.specials = vec![("<s>".into(), 3), ("  ".into(), 4)];
        for (space, with_specials, plain) in
            [(true, vec![2, 3, 2, 4, 2, 3, 3], vec![2, 4, 2]), (false, vec![1, 3, 1, 4, 1, 3, 3], vec![1, 4, 1])]
        {
            tk.add_space_prefix = space;
            assert_eq!(tk.encode("a<s>a  a<s><s>", false, true), with_specials);
            assert_eq!(tk.encode("a  a", false, false), plain);
        }
    }

    #[test]
    fn detok_holds_partial_utf8() {
        // minimal tokenizer with two byte tokens making the euro sign
        let (enc, _) = byte_tables();
        let tk = tokenizer("€".bytes().map(|b| enc[b as usize].to_string()).collect());
        let mut d = Detok::new();
        assert_eq!(d.push(&tk, 0, false), "");
        assert_eq!(d.push(&tk, 1, false), "");
        assert_eq!(d.push(&tk, 2, false), "€");
    }

    #[test]
    fn a_word_that_comes_again_gets_the_same_tokens() {
        let mut tk = tokenizer(["a", "b", "c", "ab", "\u{120}"].map(String::from).to_vec());
        tk.ranks.insert("a b".into(), 0);
        tk.pre = vec![Regex::new(r" ?[a-z]+| ").unwrap()];
        assert_eq!(tk.encode("abc ab abc ab abc", false, false), [3, 2, 4, 3, 4, 3, 2, 4, 3, 4, 3, 2]);
    }

    #[test]
    fn added_tokens_that_are_not_special_are_text() {
        let mut tk = tokenizer(vec!["<tool_call>".into(), "<|im_end|>".into()]);
        tk.kinds = vec![TokKind::UserDefined, TokKind::Control];
        assert_eq!(tk.decode(&[0, 1], false), "<tool_call>");
    }

    #[test]
    fn from_hf_dir_rejects_sparse_vocab_ids() {
        let dir = std::env::temp_dir().join(format!("draggy-tok-sparse-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let body = r#"{"model":{"type":"BPE","vocab":{"a":3999999},"merges":[]}}"#;
        std::fs::write(dir.join("tokenizer.json"), body).unwrap();
        let e = Tokenizer::from_hf_dir(&dir, 0).err().unwrap();
        assert!(e.detail.contains("too sparse"), "{e} {}", e.detail);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn from_hf_dir_rejects_patterns_that_need_much_memory() {
        let dir = std::env::temp_dir().join(format!("draggy-tok-patterns-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let load = |patterns: Vec<String>| {
            let split = |p: String| serde_json::json!({"type": "Split", "pattern": {"Regex": p}});
            let pre = serde_json::json!({"type": "Sequence", "pretokenizers": patterns.into_iter().map(split).collect::<Vec<_>>()});
            let body = serde_json::json!({"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}, "pre_tokenizer": pre});
            std::fs::write(dir.join("tokenizer.json"), body.to_string()).unwrap();
            Tokenizer::from_hf_dir(&dir, 0)
        };
        for patterns in [vec![r"(?=\w{50})".repeat(20)], vec![r"\w{50}".into(); 20], vec!["a".into(); 5000]] {
            let e = load(patterns).err().expect("the patterns are taken");
            assert!(e.detail.contains("too large"), "{e} {}", e.detail);
        }
        // The names of the patterns that models have, and one with classes written as numbers.
        for name in
            ["llama3", "qwen2", "qwen35", "gpt-2", "smollm", "tekken", "tekken-num3", "inkling2", "deepseek-v3", "falcon", "default"]
        {
            load(pre_patterns(name).unwrap().iter().map(|p| p.to_string()).collect()).unwrap();
        }
        load(vec![r"[\x{4E00}-\x{9FFF}]{1,8}|\p{N}{1,3}".into()]).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn from_hf_dir_rejects_deeply_nested_pretokenizer() {
        let dir = std::env::temp_dir().join(format!("draggy-tok-depth-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut pre = serde_json::json!({"type": "ByteLevel"});
        for _ in 0..40 {
            pre = serde_json::json!({"type": "Sequence", "pretokenizers": [pre]});
        }
        let body = serde_json::json!({"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}, "pre_tokenizer": pre});
        std::fs::write(dir.join("tokenizer.json"), body.to_string()).unwrap();
        let e = Tokenizer::from_hf_dir(&dir, 0).err().unwrap();
        assert!(e.detail.contains("nested too deeply"), "{e} {}", e.detail);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Knows these tokens and nothing about how they are joined.
    fn tokenizer(tokens: Vec<String>) -> Tokenizer {
        let (enc, dec) = byte_tables();
        Tokenizer {
            model: Model::Bpe,
            unknown: None,
            kinds: vec![TokKind::Normal; tokens.len()],
            scores: vec![0.0; tokens.len()],
            ids: tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect(),
            tokens,
            ranks: HashMap::new(),
            pre: vec![],
            specials: vec![],
            bos: None,
            eos: None,
            eot: None,
            pad: None,
            ends: HashSet::new(),
            add_bos: false,
            add_eos: false,
            add_space_prefix: false,
            ignore_merges: false,
            numbers_in_threes: false,
            byte_enc: enc,
            byte_dec: dec,
        }
    }
}
