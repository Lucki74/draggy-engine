//! Limits what a model may write to a grammar in GBNF, the notation of llama.cpp.
//!
//! The grammar is compiled to bytes, so a token that ends in the middle of a character needs no special care. A state
//! is the set of places the text so far can be at. States and the steps between them are kept, so text that stays in
//! one part of the grammar, such as a long string, costs one lookup per byte.

use crate::error::{Code, Error, Result};
use crate::tokenizer::{TokKind, Tokenizer};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// Parts a compiled grammar may have. A short text can ask for a huge one through nested repetitions.
const MAX_OPS: usize = 200_000;
/// The largest count in `{m,n}`, as in llama.cpp.
const MAX_REPEAT: usize = 2000;
const MAX_DEPTH: usize = 100;
/// Places in one step. A grammar that calls itself before it reads anything runs into this.
const MAX_CLOSURE: usize = 50_000;
/// Places in the first look at all rules together.
const MAX_CHECK: usize = 5_000_000;
const MAX_STATES: usize = 50_000;
/// What the places and states of one matcher may take, in steps of 8 bytes.
const MAX_STORED: usize = 5_000_000;
/// The same for one place, with its entry in the map.
const PLACE: usize = 5;
/// Places that one request may look at, and parts its grammars may be made of. This is a few seconds, and an ordinary schema
/// needs less than a hundredth of it.
const MAX_WORK: usize = 50_000_000;
/// Masks a matcher keeps. One takes a bit for every token.
const MAX_MASKS: usize = 64;

fn bad(message: impl Into<String>) -> Error {
    Error::new(Code::Invalid, format!("failed to parse grammar: {}", message.into()))
}

fn too_complex() -> Error {
    Error::new(Code::Invalid, "the grammar is too complex, or a rule calls itself before it reads anything")
}

/// What all grammars of one request may cost together, and whether anybody still waits for them.
#[derive(Clone)]
pub struct Meter {
    left: Arc<AtomicUsize>,
    cancel: Arc<AtomicBool>,
}

impl Default for Meter {
    fn default() -> Meter {
        Meter::new(Arc::default())
    }
}

impl Meter {
    /// Work ends with [`Code::Cancelled`] soon after `cancel` is set.
    pub fn new(cancel: Arc<AtomicBool>) -> Meter {
        Meter { left: Arc::new(MAX_WORK.into()), cancel }
    }

    /// Takes half of what is left into a meter of its own, for work that may fail.
    pub fn half(&self) -> Meter {
        let half = self.left() / 2;
        self.left.fetch_sub(half, Ordering::Relaxed);
        Meter { left: Arc::new(half.into()), cancel: self.cancel.clone() }
    }

    fn left(&self) -> usize {
        self.left.load(Ordering::Relaxed)
    }

    /// Only one thread at a time works on a request, so nothing comes between the two halves.
    fn spend(&self, work: usize) -> Result<()> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(Error::new(Code::Cancelled, "cancelled"));
        }
        let left = self.left();
        self.left.store(left.saturating_sub(work), Ordering::Relaxed);
        if work > left {
            return Err(too_complex());
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Op {
    /// One byte out of a class.
    Byte(u32),
    Rule(u32),
    End,
}

type Class = [u64; 4];

/// A compiled grammar.
pub struct Grammar {
    ops: Vec<Op>,
    classes: Vec<Class>,
    /// Where the alternatives of each rule start in `ops`.
    rules: Vec<Vec<u32>>,
    root: u32,
}

/// What a rule is made of before it is laid out in `ops`.
type Sequence = Vec<Op>;

struct Parser<'a> {
    text: &'a str,
    at: usize,
    names: HashMap<&'a str, u32>,
    classes: Vec<Class>,
    known: HashMap<Class, u32>,
    rules: Vec<Option<Vec<Sequence>>>,
    size: usize,
    meter: &'a Meter,
}

impl Grammar {
    /// How large the grammar is, to compare it with another.
    pub fn size(&self) -> usize {
        self.ops.len()
    }

    pub fn parse(text: &str) -> Result<Grammar> {
        Grammar::parse_within(text, &Meter::default())
    }

    /// Like [`Grammar::parse`], as part of a request.
    pub fn parse_within(text: &str, meter: &Meter) -> Result<Grammar> {
        let (names, known) = (HashMap::new(), HashMap::new());
        let mut p = Parser { text, at: 0, names, classes: Vec::new(), known, rules: Vec::new(), size: 0, meter };
        p.space(true);
        while p.at < text.len() {
            p.rule()?;
        }
        let root = *p.names.get("root").ok_or_else(|| bad("there is no rule 'root'"))?;
        if let Some((name, _)) = p.names.iter().find(|(_, id)| p.rules[**id as usize].is_none()) {
            return Err(bad(format!("the rule '{name}' is not defined")));
        }
        let mut g = Grammar { ops: Vec::new(), classes: p.classes, rules: Vec::new(), root };
        for rule in p.rules.into_iter().flatten() {
            let starts = rule.into_iter().map(|sequence| {
                let start = g.ops.len() as u32;
                g.ops.extend(sequence);
                g.ops.push(Op::End);
                start
            });
            let starts = starts.collect();
            g.rules.push(starts);
        }
        // Every place where a rule can start, so that a rule without end is found here and not in the middle of a reply.
        let mut m = Matcher::empty(g, meter.clone());
        let before = meter.left();
        for rule in 0..m.g.rules.len() {
            m.close(m.g.rules[rule].iter().map(|start| (*start, NONE)).collect())?;
            if before - meter.left() > MAX_CHECK {
                return Err(too_complex());
            }
        }
        Ok(m.g)
    }
}

fn single(bytes: impl Iterator<Item = u8>) -> Class {
    let mut c = [0; 4];
    bytes.for_each(|b| c[b as usize / 64] |= 1 << (b % 64));
    c
}

impl<'a> Parser<'a> {
    fn rest(&self) -> &'a str {
        &self.text[self.at..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn eat(&mut self, word: &str) -> bool {
        let found = self.rest().starts_with(word);
        self.at += if found { word.len() } else { 0 };
        found
    }

    fn next(&mut self) -> Result<char> {
        let c = self.peek().ok_or_else(|| bad("it ends too early"))?;
        self.at += c.len_utf8();
        Ok(c)
    }

    /// Skips white space and comments, and line breaks if they do not end the rule.
    fn space(&mut self, lines: bool) {
        while let Some(c) = self.peek() {
            match c {
                '#' => self.at += self.rest().find(['\n', '\r']).unwrap_or(self.rest().len()),
                ' ' | '\t' => self.at += 1,
                '\n' | '\r' if lines => self.at += 1,
                _ => break,
            }
        }
    }

    fn name(&mut self) -> Result<&'a str> {
        let rest = self.rest();
        let end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_')).unwrap_or(rest.len());
        if end == 0 {
            return Err(bad(format!("a name is missing at byte {}", self.at)));
        }
        self.at += end;
        Ok(&rest[..end])
    }

    fn id(&mut self, name: &'a str) -> u32 {
        let rules = &mut self.rules;
        *self.names.entry(name).or_insert_with(|| {
            rules.push(None);
            rules.len() as u32 - 1
        })
    }

    fn rule(&mut self) -> Result<()> {
        let name = self.name()?;
        let id = self.id(name);
        self.space(false);
        if !self.eat("::=") {
            return Err(bad(format!("'::=' is missing at byte {}", self.at)));
        }
        self.space(true);
        let body = self.alternatives(0)?;
        if self.rules[id as usize].replace(body).is_some() {
            return Err(bad(format!("the rule '{name}' is defined twice")));
        }
        if !matches!(self.peek(), None | Some('\n' | '\r')) {
            return Err(bad(format!("unexpected text at byte {}", self.at)));
        }
        self.space(true);
        Ok(())
    }

    fn alternatives(&mut self, depth: usize) -> Result<Vec<Sequence>> {
        if depth > MAX_DEPTH {
            return Err(bad("the groups are nested too deeply"));
        }
        let mut all = vec![self.sequence(depth)?];
        while self.eat("|") {
            self.space(true);
            all.push(self.sequence(depth)?);
        }
        Ok(all)
    }

    fn sequence(&mut self, depth: usize) -> Result<Sequence> {
        let mut out = Vec::new();
        // An empty one takes memory too.
        self.grow(1)?;
        loop {
            let item = match self.peek() {
                Some('"') => self.literal()?,
                Some('[') => self.class()?,
                Some('.') => {
                    self.at += 1;
                    self.characters(vec![(0, char::MAX as u32)])?
                }
                Some('(') => {
                    self.at += 1;
                    self.space(true);
                    let inner = self.alternatives(depth + 1)?;
                    if !self.eat(")") {
                        return Err(bad(format!("')' is missing at byte {}", self.at)));
                    }
                    vec![self.group(inner)?]
                }
                Some(c) if c.is_ascii_alphanumeric() => {
                    let name = self.name()?;
                    vec![Op::Rule(self.id(name))]
                }
                _ => return Ok(out),
            };
            let item = self.repeat(item)?;
            self.grow(item.len())?;
            out.extend(item);
            // Inside a group a line break is only white space.
            self.space(depth > 0);
        }
    }

    /// Counts the parts made so far.
    fn grow(&mut self, by: usize) -> Result<()> {
        self.size += by;
        if self.size > MAX_OPS {
            return Err(bad("it is too large"));
        }
        self.meter.spend(by)
    }

    /// A rule of its own for something with alternatives.
    fn group(&mut self, inner: Vec<Sequence>) -> Result<Op> {
        self.grow(inner.iter().map(|s| s.len() + 1).sum())?;
        self.rules.push(Some(inner));
        Ok(Op::Rule(self.rules.len() as u32 - 1))
    }

    /// `item` followed by itself any number of times, or by nothing.
    fn any_number(&mut self, item: &[Op]) -> Result<Op> {
        let this = Op::Rule(self.rules.len() as u32);
        self.group(vec![[item, &[this]].concat(), Vec::new()])
    }

    fn repeat(&mut self, item: Sequence) -> Result<Sequence> {
        let (least, most) = match self.peek() {
            Some('*') => (0, None),
            Some('+') => (1, None),
            Some('?') => (0, Some(1)),
            Some('{') => {
                let end = self.rest().find('}').ok_or_else(|| bad("'}' is missing"))?;
                let inside = &self.rest()[1..end];
                let count = |s: &str| match s.trim().parse::<usize>() {
                    Ok(n) if n <= MAX_REPEAT => Ok(n),
                    _ => Err(bad(format!("a repetition must be a number up to {MAX_REPEAT}"))),
                };
                let bounds = match inside.split_once(',') {
                    None => (count(inside)?, Some(count(inside)?)),
                    Some((least, most)) if most.trim().is_empty() => (count(least)?, None),
                    Some((least, most)) => (count(least)?, Some(count(most)?)),
                };
                if bounds.1.is_some_and(|most| most < bounds.0) {
                    return Err(bad("a repetition ends before it starts"));
                }
                self.at += end;
                bounds
            }
            _ => return Ok(item),
        };
        self.at += 1;
        self.grow(item.len().saturating_mul(least))?;
        let mut out = item.repeat(least);
        match most {
            None => out.push(self.any_number(&item)?),
            Some(most) => {
                // Each further one is only possible after the one before it.
                let mut more: Sequence = Vec::new();
                for _ in least..most {
                    more = vec![self.group(vec![[&item[..], &more].concat(), Vec::new()])?];
                }
                out.extend(more);
            }
        }
        Ok(out)
    }

    fn escaped(&mut self) -> Result<char> {
        let c = self.next()?;
        if c != '\\' {
            return Ok(c);
        }
        let digits = match self.next()? {
            'n' => return Ok('\n'),
            'r' => return Ok('\r'),
            't' => return Ok('\t'),
            c @ ('"' | '\\' | '[' | ']' | '-' | '^') => return Ok(c),
            'x' => 2,
            'u' => 4,
            'U' => 8,
            c => return Err(bad(format!("unknown escape '\\{c}'"))),
        };
        let hex = self.rest().get(..digits).filter(|s| s.bytes().all(|b| b.is_ascii_hexdigit()));
        let c = hex.and_then(|s| u32::from_str_radix(s, 16).ok()).and_then(char::from_u32);
        self.at += digits;
        c.ok_or_else(|| bad("an escape is not a character"))
    }

    fn literal(&mut self) -> Result<Sequence> {
        self.at += 1;
        let mut out = Vec::new();
        while self.peek() != Some('"') {
            let c = self.escaped()?;
            for b in c.encode_utf8(&mut [0; 4]).bytes() {
                out.push(self.byte(single([b].into_iter())));
            }
        }
        self.at += 1;
        Ok(out)
    }

    fn class(&mut self) -> Result<Sequence> {
        self.at += 1;
        let not = self.eat("^");
        let mut ranges = Vec::new();
        while self.peek() != Some(']') {
            let first = self.escaped()? as u32;
            let mut last = first;
            if self.rest().starts_with('-') && !self.rest().starts_with("-]") {
                self.at += 1;
                last = self.escaped()? as u32;
            }
            if last < first {
                return Err(bad("a range of characters ends before it starts"));
            }
            ranges.push((first, last));
        }
        self.at += 1;
        ranges.sort_unstable();
        // Ranges that overlap would be spelled out more than once.
        ranges.dedup_by(|next, last| {
            let joined = next.0 <= last.1;
            last.1 = if joined { last.1.max(next.1) } else { last.1 };
            joined
        });
        if not {
            let mut from = 0;
            let mut others = Vec::new();
            for (first, last) in ranges {
                if first > from {
                    others.push((from, first - 1));
                }
                from = from.max(last + 1);
            }
            if from <= char::MAX as u32 {
                others.push((from, char::MAX as u32));
            }
            ranges = others;
        }
        self.characters(ranges)
    }

    fn byte(&mut self, class: Class) -> Op {
        let classes = &mut self.classes;
        Op::Byte(*self.known.entry(class).or_insert_with(|| {
            classes.push(class);
            classes.len() as u32 - 1
        }))
    }

    /// One character out of `ranges`, as the bytes that spell it.
    fn characters(&mut self, ranges: Vec<(u32, u32)>) -> Result<Sequence> {
        let mut ascii = [0; 4];
        let mut wide = Vec::new();
        for (first, last) in ranges {
            for b in first..=last.min(0x7f) {
                ascii[b as usize / 64] |= 1 << (b % 64);
            }
            // The numbers between belong to UTF-16 and are no characters.
            for (from, to) in [(0x80, 0x7ff), (0x800, 0xd7ff), (0xe000, 0xffff), (0x10000, char::MAX as u32)] {
                if first.max(from) <= last.min(to) {
                    spell(first.max(from), last.min(to), &mut wide);
                }
            }
            if wide.len() > MAX_OPS {
                return Err(bad("it is too large"));
            }
        }
        if wide.is_empty() {
            return Ok(vec![self.byte(ascii)]);
        }
        let mut all: Vec<Sequence> = wide.into_iter().map(|s| s.into_iter().map(|(a, b)| self.byte(single(a..=b))).collect()).collect();
        all.push(vec![self.byte(ascii)]);
        Ok(vec![self.group(all)?])
    }
}

/// Splits characters whose UTF-8 has the same length into runs where each byte has a range of its own.
fn spell(first: u32, last: u32, out: &mut Vec<Vec<(u8, u8)>>) {
    let len = char::from_u32(first).map_or(1, char::len_utf8);
    for i in 1..len {
        let low = (1 << (6 * i)) - 1;
        if first & !low == last & !low {
            continue;
        }
        if first & low != 0 {
            spell(first, first | low, out);
            return spell((first | low) + 1, last, out);
        }
        if last & low != low {
            spell(first, (last & !low) - 1, out);
            return spell(last & !low, last, out);
        }
    }
    let bytes = |c: u32| {
        let mut buf = [0; 4];
        char::from_u32(c).map(|c| c.encode_utf8(&mut buf).as_bytes().to_vec()).unwrap_or_default()
    };
    out.push(bytes(first).into_iter().zip(bytes(last)).collect());
}

/// The text of every token a model may write under a grammar, sorted.
pub struct Vocab {
    /// Tells the masks of one vocabulary from those of another.
    number: u64,
    tokens: Vec<Token>,
    /// The bytes of each token that the one before it does not start with, one token after the other. A mask reads
    /// them from front to back, which the processor can fetch ahead, unlike a buffer of its own for each token.
    bytes: Vec<u8>,
    ends: Vec<u32>,
    /// Words of a mask that has room for every token.
    words: usize,
}

struct Token {
    id: u32,
    /// How many bytes it shares with the one before it.
    shared: u32,
    /// How many bytes it has after those.
    rest: u32,
}

impl Vocab {
    /// `written` tells whether a control token is part of the text.
    pub fn new(tok: &Tokenizer, written: impl Fn(u32) -> bool) -> Vocab {
        let ids = 0..tok.tokens.len() as u32;
        let ends: Vec<u32> = ids.clone().filter(|id| tok.is_eog(*id)).collect();
        let tokens = ids
            .filter(|id| match tok.kinds[*id as usize] {
                TokKind::Unknown | TokKind::Unused => false,
                _ => written(*id) && !tok.is_eog(*id),
            })
            .map(|id| (tok.token_bytes(id, true), id))
            .filter(|(bytes, _)| !bytes.is_empty())
            .collect();
        Vocab::of(tokens, ends)
    }

    fn of(mut sorted: Vec<(Vec<u8>, u32)>, ends: Vec<u32>) -> Vocab {
        sorted.sort_unstable();
        let (mut tokens, mut bytes) = (Vec::with_capacity(sorted.len()), Vec::new());
        let mut before: &[u8] = &[];
        for (text, id) in &sorted {
            let shared = before.iter().zip(text).take_while(|(a, b)| a == b).count();
            tokens.push(Token { id: *id, shared: shared as u32, rest: (text.len() - shared) as u32 });
            bytes.extend_from_slice(&text[shared..]);
            before = text;
        }
        let words = sorted.iter().map(|(_, id)| id).chain(&ends).max().map_or(0, |id| *id as usize / 64 + 1);
        Vocab { number: Vocab::number(), tokens, bytes, ends, words }
    }

    fn number() -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        NEXT.fetch_add(1, Ordering::Relaxed)
    }
}

const NONE: u32 = u32::MAX;
/// No text can continue from here.
const DEAD: u32 = 0;
const UNKNOWN: u32 = u32::MAX;

struct State {
    /// The places that wait for a byte.
    places: Box<[u32]>,
    /// The text may end here.
    ends: bool,
    next: Box<[u32; 256]>,
}

/// Follows a text through a grammar.
pub struct Matcher {
    g: Grammar,
    /// A part of the grammar and the place to go on from when its rule ends.
    places: Vec<(u32, u32)>,
    place_ids: HashMap<(u32, u32), u32>,
    states: Vec<State>,
    state_ids: HashMap<(Box<[u32]>, bool), u32>,
    at: u32,
    /// The tokens allowed in a state, one bit each, by vocabulary and state. A state always allows the same ones.
    masks: HashMap<(u64, u32), Arc<[u64]>>,
    /// What places and states take, see [`MAX_STORED`].
    stored: usize,
    meter: Meter,
}

impl Matcher {
    pub fn new(g: Grammar) -> Result<Matcher> {
        Matcher::within(g, Meter::default())
    }

    /// Like [`Matcher::new`], as part of a request.
    pub fn within(g: Grammar, meter: Meter) -> Result<Matcher> {
        let mut m = Matcher::empty(g, meter);
        let starts = m.g.rules[m.g.root as usize].iter().map(|start| (*start, NONE)).collect();
        m.at = m.close(starts)?;
        Ok(m)
    }

    fn empty(g: Grammar, meter: Meter) -> Matcher {
        let mut m = Matcher {
            g,
            places: Vec::new(),
            place_ids: HashMap::new(),
            states: Vec::new(),
            state_ids: HashMap::new(),
            at: DEAD,
            masks: HashMap::new(),
            stored: 0,
            meter,
        };
        m.state(Vec::new(), false);
        m
    }

    fn place(&mut self, op: u32, back: u32) -> u32 {
        let (places, stored) = (&mut self.places, &mut self.stored);
        *self.place_ids.entry((op, back)).or_insert_with(|| {
            *stored += PLACE;
            places.push((op, back));
            places.len() as u32 - 1
        })
    }

    fn state(&mut self, mut places: Vec<u32>, ends: bool) -> u32 {
        places.sort_unstable();
        let (states, stored) = (&mut self.states, &mut self.stored);
        *self.state_ids.entry((places.into_boxed_slice(), ends)).or_insert_with_key(|(places, ends)| {
            *stored += places.len();
            states.push(State { places: places.clone(), ends: *ends, next: Box::new([UNKNOWN; 256]) });
            states.len() as u32 - 1
        })
    }

    /// The state of all places that wait for a byte once rules are entered and left.
    fn close(&mut self, mut open: Vec<(u32, u32)>) -> Result<u32> {
        let mut seen: HashSet<(u32, u32)> = open.iter().copied().collect();
        let (mut waiting, mut ends, mut looked) = (Vec::new(), false, 0);
        while let Some((op, back)) = open.pop() {
            looked += 1;
            if looked % 1024 == 0 {
                self.meter.spend(1024)?;
            }
            if seen.len() > MAX_CLOSURE || self.states.len() > MAX_STATES || self.stored > MAX_STORED {
                return Err(too_complex());
            }
            let mut visit = |place| {
                if seen.insert(place) {
                    open.push(place);
                }
            };
            match self.g.ops[op as usize] {
                Op::Byte(_) => waiting.push(self.place(op, back)),
                Op::End if back == NONE => ends = true,
                Op::End => visit(self.places[back as usize]),
                Op::Rule(rule) => {
                    // The last part of a rule needs no way back, which keeps lists of any length flat.
                    let back = if matches!(self.g.ops[op as usize + 1], Op::End) { back } else { self.place(op + 1, back) };
                    self.g.rules[rule as usize].iter().for_each(|start| visit((*start, back)));
                }
            }
        }
        self.meter.spend(looked % 1024)?;
        Ok(self.state(waiting, ends))
    }

    fn step(&mut self, from: u32, byte: u8) -> Result<u32> {
        let state = &self.states[from as usize];
        let known = state.next[byte as usize];
        if known != UNKNOWN {
            return Ok(known);
        }
        self.meter.spend(state.places.len())?;
        let fits = |place: &u32| {
            let (op, back) = self.places[*place as usize];
            let Op::Byte(class) = self.g.ops[op as usize] else { return None };
            let class = &self.g.classes[class as usize];
            (class[byte as usize / 64] >> (byte % 64) & 1 == 1).then_some((op + 1, back))
        };
        let open: Vec<_> = state.places.iter().filter_map(fits).collect();
        let to = if open.is_empty() { DEAD } else { self.close(open)? };
        self.states[from as usize].next[byte as usize] = to;
        Ok(to)
    }

    fn run(&mut self, text: &[u8]) -> Result<u32> {
        let mut at = self.at;
        for b in text {
            at = self.step(at, *b)?;
        }
        Ok(at)
    }

    /// Whether `text` can come next.
    pub fn allows(&mut self, text: &[u8]) -> Result<bool> {
        Ok(self.run(text)? != DEAD)
    }

    /// Goes on past `text`. Returns false and stays when it does not fit.
    pub fn advance(&mut self, text: &[u8]) -> Result<bool> {
        let to = self.run(text)?;
        if to != DEAD {
            self.at = to;
        }
        Ok(to != DEAD)
    }

    /// Whether the text is complete.
    pub fn may_end(&self) -> bool {
        self.states[self.at as usize].ends
    }

    /// The tokens that can come next, one bit each.
    fn allowed(&mut self, vocab: &Vocab) -> Result<Arc<[u64]>> {
        let key = (vocab.number, self.at);
        if let Some(bits) = self.masks.get(&key) {
            // A request that nobody waits for ends here too.
            self.meter.spend(0)?;
            return Ok(bits.clone());
        }
        let mut bits = vec![0u64; vocab.words];
        let allow = |bits: &mut [u64], id: u32| bits[id as usize / 64] |= 1 << (id % 64);
        // The state after each byte of the token before, as far as it lived.
        let mut path = vec![self.at];
        let mut bytes = vocab.bytes.as_slice();
        for &Token { id, shared, rest } in &vocab.tokens {
            let (rest, later) = bytes.split_at(rest as usize);
            bytes = later;
            let shared = shared as usize;
            if path.len() <= shared {
                // It shares the byte that ended the one before.
                continue;
            }
            path.truncate(shared + 1);
            for b in rest {
                let to = self.step(path[path.len() - 1], *b)?;
                if to == DEAD {
                    break;
                }
                path.push(to);
            }
            if path.len() == shared + rest.len() + 1 {
                allow(&mut bits, id);
            }
        }
        if self.may_end() {
            vocab.ends.iter().for_each(|id| allow(&mut bits, *id));
        }
        let bits: Arc<[u64]> = bits.into();
        // Those of the states that come again are soon back.
        if self.masks.len() == MAX_MASKS {
            self.masks.clear();
        }
        self.masks.insert(key, bits.clone());
        Ok(bits)
    }

    /// Rules out every token that cannot come next. Returns false if none can.
    pub fn mask(&mut self, vocab: &Vocab, logits: &mut [f32]) -> Result<bool> {
        let bits = self.allowed(vocab)?;
        let mut any = false;
        for (at, block) in logits.chunks_mut(64).enumerate() {
            let word = bits.get(at).copied().unwrap_or(0);
            any |= word << (64 - block.len()) != 0;
            // Most tokens are allowed inside a string, and then there is nothing to do.
            if word == u64::MAX {
                continue;
            }
            for (i, l) in block.iter_mut().enumerate() {
                if word >> i & 1 == 0 {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
        Ok(any)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn whole(grammar: &str, text: &str) -> bool {
        let mut m = Matcher::new(Grammar::parse(grammar).unwrap()).unwrap();
        m.advance(text.as_bytes()).unwrap() && m.may_end()
    }

    #[test]
    fn follows_the_notation() {
        for (grammar, yes, no) in [
            ("root ::= \"a\" | \"bc\"", vec!["a", "bc"], vec!["", "b", "ab", "bcc"]),
            ("root ::= [a-c]* \"-\"? x+\nx ::= [^0-9]", vec!["x", "abc-é", "cc🙂🙂"], vec!["", "abc-1", "7"]),
            ("root ::= (\n \"a\" # one\n | \"b\"\n)\n# end\n", vec!["a", "b"], vec!["c"]),
            ("root ::= [0-9]{2,3} \"x\"{2} \"y\"{1,}", vec!["12xxy", "123xxyyy"], vec!["1xxy", "1234xxy", "12xy", "12xx"]),
            ("root ::= \"\\\"\\n\\x41\\u00e9\\\\\" .", vec!["\"\nAé\\z", "\"\nAé\\語"], vec!["\"\nAé\\"]),
            ("root ::= \"(\" root \")\" | \"\"", vec!["", "((()))"], vec!["(", "(()"]),
            ("root ::= [\\]\\-a]+", vec!["]-a"], vec!["b"]),
            ("root ::= [é-語]+", vec!["é", "語", "ก"], vec!["è", "誟", "e"]),
        ] {
            yes.iter().for_each(|t| assert!(whole(grammar, t), "{grammar} takes {t:?}"));
            no.iter().for_each(|t| assert!(!whole(grammar, t), "{grammar} refuses {t:?}"));
        }
    }

    #[test]
    fn every_character_is_spelled_right() {
        let mut m = Matcher::new(Grammar::parse("root ::= [\\x20-\\u07ff\\u1234-\\U0001f642]").unwrap()).unwrap();
        for c in (0..=char::MAX as u32).filter_map(char::from_u32) {
            let inside = matches!(c as u32, 0x20..=0x7ff | 0x1234..=0x1f642);
            assert_eq!(m.allows(c.encode_utf8(&mut [0; 4]).as_bytes()).unwrap(), inside, "{c:?}");
        }
        assert!(!m.allows(&[0xff]).unwrap());
    }

    /// Every token of an alphabet of pairs, so that a mask meets many states.
    fn pairs() -> Vocab {
        let letters = || b'a'..=b'z';
        let tokens = letters().flat_map(|a| letters().map(move |b| vec![a, b])).zip(0..).collect();
        Vocab::of(tokens, vec![])
    }

    fn random(seed: &mut u64) -> usize {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 40) as usize
    }

    /// Pairs of rules that all go on at once and change places at letters of their own, so nearly every text has a state of
    /// its own that holds a place in each pair.
    fn parallel(pairs: usize) -> Grammar {
        let mut seed = 1;
        let mut text = String::from("root ::= x0");
        (1..pairs).for_each(|i| text += &format!(" | x{i}"));
        for i in 0..pairs {
            let (stay, go): (Vec<char>, Vec<char>) = ('a'..='z').partition(|_| random(&mut seed) % 2 == 0);
            let (stay, go): (String, String) = (stay.iter().collect(), go.iter().collect());
            text += &format!("\nx{i} ::= [{stay}] x{i} | [{go}] y{i} | \"1\"\ny{i} ::= [{stay}] y{i} | [{go}] x{i} | \"2\"");
        }
        Grammar::parse(&text).unwrap()
    }

    #[test]
    fn one_request_can_take_only_so_much() {
        let mut m = Matcher::new(parallel(1500)).unwrap();
        let mut seed = 2;
        let end = (0..60_000).find_map(|_| m.advance(&[b'a' + (random(&mut seed) % 26) as u8]).err());
        assert_eq!(end.map(|e| e.code), Some(Code::Invalid));
        assert!(m.stored <= MAX_STORED + MAX_CLOSURE, "{}", m.stored);
        // Many places that lead to few states cost time in place of memory.
        let mut m = Matcher::new(parallel(1500)).unwrap();
        m.meter.left.store(1000, Ordering::Relaxed);
        assert_eq!(m.allows(b"a").unwrap_err().code, Code::Invalid);
        // Places that wait for the end of a rule belong to no state.
        let links: String = (0..1000).map(|i| format!("r{i} ::= r{} \"y\"\n", i + 1)).collect();
        let mut m = Matcher::new(Grammar::parse(&format!("root ::= r0\n{links}r1000 ::= \"x\" r0")).unwrap()).unwrap();
        assert_eq!(m.advance(&[b'x'; 10_000]).unwrap_err().code, Code::Invalid);
        assert!(m.places.len() * PLACE <= MAX_STORED + MAX_CLOSURE * PLACE, "{}", m.places.len());
    }

    #[test]
    fn grammars_of_one_request_share_what_they_may_cost() {
        let meter = Meter::default();
        let mut one = Matcher::within(parallel(500), meter.clone()).unwrap();
        let mut other = Matcher::within(parallel(500), meter.clone()).unwrap();
        assert!(one.advance(b"abc").unwrap());
        let part = meter.half();
        assert_eq!(part.left(), meter.left());
        part.spend(part.left()).unwrap();
        assert_eq!(part.spend(1).unwrap_err().code, Code::Invalid);
        meter.spend(meter.left()).unwrap();
        assert_eq!(other.advance(b"a").unwrap_err().code, Code::Invalid);
        assert_eq!(Grammar::parse_within("root ::= \"a\"", &meter).err().map(|e| e.code), Some(Code::Invalid));
    }

    #[test]
    fn a_mask_is_right_for_any_number_of_scores() {
        let vocab = pairs();
        let mut m = Matcher::new(Grammar::parse("root ::= [b-y] [a-z]").unwrap()).unwrap();
        let allowed: Vec<bool> = (0..676).map(|i| m.allows(&[b'a' + (i / 26) as u8, b'a' + (i % 26) as u8]).unwrap()).collect();
        // Twice, so that the kept mask is applied too, to fewer and more scores than there are tokens.
        for scores in [0, 1, 26, 27, 64, 100, 676, 700, 100] {
            let mut logits = vec![1.0; scores];
            let any = m.mask(&vocab, &mut logits).unwrap();
            for (id, l) in logits.iter().enumerate() {
                assert_eq!(l.is_finite(), allowed.get(id) == Some(&true), "{id} of {scores}");
            }
            assert_eq!(any, logits.iter().any(|l| l.is_finite()), "{scores}");
        }
        assert_eq!(m.masks.len(), 1);
        // Another vocabulary in the same state has a mask of its own.
        let other = Vocab::of(vec![(b"cc".to_vec(), 3)], vec![]);
        let mut logits = vec![1.0; 64];
        assert!(m.mask(&other, &mut logits).unwrap());
        assert_eq!(logits.iter().filter(|l| l.is_finite()).count(), 1);
    }

    #[test]
    fn a_long_text_still_keeps_masks() {
        let vocab = pairs();
        let mut m = Matcher::new(Grammar::parse("root ::= \"a\"{200} [b-y]*").unwrap()).unwrap();
        for _ in 0..200 {
            m.mask(&vocab, &mut [0.0; 676]).unwrap();
            assert!(m.masks.contains_key(&(vocab.number, m.at)) && m.masks.len() <= MAX_MASKS);
            assert!(m.advance(b"a").unwrap());
        }
    }

    #[test]
    fn a_mask_ends_when_nobody_waits() {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut m = Matcher::within(parallel(1000), Meter::new(cancel.clone())).unwrap();
        let vocab = pairs();
        cancel.store(true, Ordering::Relaxed);
        assert_eq!(m.mask(&vocab, &mut [0.0; 676]).unwrap_err().code, Code::Cancelled);
        assert_eq!(Grammar::parse_within("root ::= \"a\"", &Meter::new(cancel.clone())).err().map(|e| e.code), Some(Code::Cancelled));
        cancel.store(false, Ordering::Relaxed);
        assert!(m.mask(&vocab, &mut [0.0; 676]).unwrap());
    }

    #[test]
    fn bad_and_hostile_grammars_are_refused() {
        let nested = format!("root ::= {}\"a\"{}", "(".repeat(5000), ")".repeat(5000));
        for g in [
            "",
            "root",
            "root ::= x",
            "a ::= \"a\"",
            "root ::= \"a",
            "root ::= [a",
            "root ::= (\"a\"",
            "root ::= \"a\" )",
            "root ::= [z-a]",
            "root ::= \"\\q\"",
            "root ::= \"\\ud800\"",
            "root ::= \"a\"{3,2}",
            "root ::= \"a\"{99999999}",
            "root ::= \"a\"\nroot ::= \"b\"",
            &format!("root ::= \"{}\"{{2000}}", "a".repeat(200)),
            "root ::= root \"a\" | \"b\"",
            "root ::= \"x\" a\na ::= b? a \"y\"\nb ::= \"b\"",
            &nested,
        ] {
            assert_eq!(Grammar::parse(g).err().map(|e| e.code), Some(Code::Invalid), "{}", &g[..g.len().min(80)]);
        }
        // Empty alternatives take memory too, so the end of these is never read.
        let e = Grammar::parse(&format!("root ::= {} )", "|".repeat(MAX_OPS))).err().unwrap();
        assert!(e.message.contains("too large"), "{e}");
        // Calling itself at the end, or around nothing, is fine.
        assert!(whole("root ::= \"a\" root | \"\"", &"a".repeat(100_000)));
        assert!(whole("root ::= (\"a\"*)*", "aaa"));
        // The same characters named again and again take no more room.
        assert!(whole(&format!("root ::= [{}]", "é-語b-é".repeat(50_000)), "ü"));
    }

    #[test]
    fn damaged_grammars_never_panic() {
        let good = "root ::= (\"a\" | [^\\]b-é]{1,3} x*)+ # c\nx ::= \"\\u00e9\" | . root? | \"{\" x \"}\"\n";
        let mut seed = 7u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let mut worked = 0;
        for _ in 0..5000 {
            let mut text: Vec<char> = good.chars().collect();
            for _ in 0..1 + next(3) {
                let (from, to) = (next(text.len()), next(text.len()));
                match next(3) {
                    0 => text[to] = text[from],
                    1 if text.len() > 1 => drop(text.remove(from)),
                    _ => text.truncate(from.max(1)),
                }
            }
            let Ok(g) = Grammar::parse(&text.into_iter().collect::<String>()) else { continue };
            worked += 1;
            let mut m = Matcher::new(g).unwrap();
            for b in "aéx{a}".bytes().chain([0xff, 0]) {
                let _ = m.advance(&[b]);
            }
        }
        assert!(worked > 100, "{worked}");
    }

    #[test]
    fn text_in_one_place_needs_no_new_states() {
        let mut m = Matcher::new(Grammar::parse("root ::= \"[\" ([^\\]]* \",\")* \"]\"").unwrap()).unwrap();
        assert!(m.advance(b"[ab,").unwrap());
        let states = m.states.len();
        assert!(m.advance("cd,éf,".repeat(1000).as_bytes()).unwrap());
        assert!(m.states.len() < states + 10);
    }

    #[test]
    fn the_mask_is_what_each_token_would_be_told_alone() {
        let words = ["a", "ab", "abc", "abd", "b", "ba", "bb", "é", "c", "ca", "ab"];
        let mut tokens: Vec<(Vec<u8>, u32)> = words.iter().zip(0..).map(|(w, id)| (w.as_bytes().to_vec(), id)).collect();
        // The first half of a character.
        tokens.push((vec![0xc3], 11));
        let vocab = Vocab::of(tokens.clone(), vec![12]);
        for grammar in ["root ::= \"ab\" [cé]*", "root ::= [ab]+", "root ::= \"c\"?", "root ::= \"é\"", "root ::= \"x\""] {
            let mut m = Matcher::new(Grammar::parse(grammar).unwrap()).unwrap();
            for text in ["", "ab", "abc"] {
                if !m.allows(text.as_bytes()).unwrap() {
                    continue;
                }
                let before = m.at;
                m.advance(text.as_bytes()).unwrap();
                let mut logits: Vec<f32> = (0..13).map(|i| i as f32).collect();
                let any = m.mask(&vocab, &mut logits).unwrap();
                for (bytes, id) in &tokens {
                    let alone = m.allows(bytes).unwrap();
                    assert_eq!(logits[*id as usize].is_finite(), alone, "{grammar} after {text:?}: {bytes:?}");
                }
                assert_eq!(logits[12].is_finite(), m.may_end());
                assert_eq!(any, logits.iter().any(|l| l.is_finite()));
                // A second look comes from the mask that was kept.
                let mut again: Vec<f32> = (0..13).map(|i| i as f32).collect();
                assert_eq!((m.mask(&vocab, &mut again).unwrap(), again), (any, logits));
                m.at = before;
            }
        }
    }
}
