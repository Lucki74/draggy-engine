//! The tokenizer of BERT models: words are cut into the longest pieces that the vocabulary has. Follows
//! `llm_tokenizer_wpm_session` in llama.cpp's `llama-vocab.cpp` (MIT) for vocabularies that ignore case and accents.

use crate::word_chars::WORD_CHARS;
use std::collections::HashMap;

/// What a character does to the word before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Use {
    /// Ends it.
    Space,
    /// Nothing: accents and control characters.
    Drop,
    /// Ends it and is a word of its own: punctuation and Chinese characters.
    Alone,
    /// Belongs to it.
    Join,
}

/// The use of a character, and the one it becomes: a small letter without its accent.
fn look_up(c: char) -> (Use, char) {
    let c32 = c as u32;
    let row = WORD_CHARS.partition_point(|row| row.1 < c32);
    match WORD_CHARS.get(row) {
        Some((first, _, kind, to, along)) if *first <= c32 => {
            let to = if *along { to + (c32 - first) } else { *to };
            (*kind, char::from_u32(to).unwrap_or(c))
        }
        _ => (Use::Join, c),
    }
}

/// The words of a text, each after the mark that starts a word in the vocabulary.
fn words(text: &str) -> Vec<String> {
    const START: &str = "\u{2581}";
    let mut words = Vec::new();
    let mut word = String::from(START);
    let mut finish = |word: &mut String| {
        if word.len() > START.len() {
            words.push(std::mem::replace(word, START.into()));
        }
    };
    for c in text.chars() {
        let (kind, c) = look_up(c);
        if matches!(kind, Use::Space | Use::Alone) {
            finish(&mut word);
        }
        if matches!(kind, Use::Join | Use::Alone) {
            word.push(c);
        }
        if kind == Use::Alone {
            finish(&mut word);
        }
    }
    finish(&mut word);
    words
}

/// Adds the tokens of `text` to `out`. A word that can't be made of pieces becomes one `unknown`. `longest` is the length of
/// the longest token in bytes.
pub fn encode(text: &str, ids: &HashMap<String, u32>, longest: usize, unknown: u32, out: &mut Vec<u32>) {
    for word in words(text) {
        let start = out.len();
        let mut rest = &word[..];
        while !rest.is_empty() {
            let mut ends = (1..=rest.len().min(longest)).rev().filter(|end| rest.is_char_boundary(*end));
            let Some((end, id)) = ends.find_map(|end| Some((end, *ids.get(&rest[..end])?))) else {
                out.truncate(start);
                out.push(unknown);
                break;
            };
            out.push(id);
            rest = &rest[end..];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_in_order() {
        assert!(WORD_CHARS.iter().all(|row| row.0 <= row.1));
        assert!(WORD_CHARS.windows(2).all(|two| two[0].1 < two[1].0));
        let letters = WORD_CHARS.iter().filter(|row| matches!(row.2, Use::Join | Use::Alone));
        for (first, last, _, to, along) in letters {
            let end = if *along { to + (last - first) } else { *to };
            assert!(char::from_u32(*to).is_some() && char::from_u32(end).is_some(), "{first:x}");
        }
    }

    #[test]
    fn words_end_at_spaces_punctuation_and_chinese_characters() {
        let text = "Caf\u{e9} CAFE\u{301}\u{3000}don't \u{4f60}\u{597d}a+b \u{20ac}5 z\u{200d}w \u{130}\u{df}\n\u{0}";
        let want = ["cafe", "cafe", "don", "'", "t", "\u{4f60}", "\u{597d}", "a", "+", "b", "\u{20ac}5", "zw", "i\u{df}"];
        assert_eq!(words(text), want.map(|w| format!("\u{2581}{w}")));
        assert!(words(" \t\u{301}").is_empty());
        // llama.cpp keeps only the first part of a Korean syllable.
        assert_eq!(words("\u{d55c}\u{ae00}"), ["\u{2581}\u{1112}\u{1100}"]);
    }

    #[test]
    fn a_word_becomes_its_longest_pieces_or_one_unknown() {
        let ids: HashMap<String, u32> =
            ["\u{2581}un", "\u{2581}u", "n", "want", "wanted", "\u{2581}\u{e6}"].into_iter().map(String::from).zip(1..).collect();
        let encode = |text: &str| {
            let mut out = vec![9];
            encode(text, &ids, 6, 0, &mut out);
            out
        };
        assert_eq!(encode("Unwanted un"), [9, 1, 5, 1]);
        assert_eq!(encode("unwanting unn \u{c6}"), [9, 0, 1, 3, 6]);
        assert_eq!(encode(""), [9]);
    }
}
