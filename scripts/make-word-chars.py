"""Writes crates/infer-core/src/word_chars.rs from llama.cpp's Unicode tables, so that words split and lose their accents
exactly as in llama.cpp.

    python3 scripts/make-word-chars.py <llama.cpp source>/src/unicode-data.cpp crates/infer-core/src/word_chars.rs

It follows `llm_tokenizer_wpm_session::preprocess` in llama-vocab.cpp for models that ignore case and accents.
Needs only the Python standard library.
"""

import re
import sys

source = open(sys.argv[1]).read()


def table(name):
    start = source.index(name + " = {")
    lines = source[start : source.index("};", start)].splitlines()[1:]
    return [tuple(int(x, 16) for x in re.findall("0x[0-9A-Fa-f]+", line)) for line in lines if "0x" in line]


COUNT = 0x110000
ACCENT, PUNCTUATION, SYMBOL, CONTROL = 0x10, 0x20, 0x40, 0x80
CHINESE = [(0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF), (0x2A700, 0x2B73F), (0x2B740, 0x2B81F), (0x2B920, 0x2CEAF)]
CHINESE += [(0xF900, 0xFAFF), (0x2F800, 0x2FA1F)]

flags = [0] * COUNT
ranges = table("unicode_ranges_flags")
for (first, value), (end, _) in zip(ranges, ranges[1:]):
    flags[first:end] = [value] * (end - first)
spaces = {row[0] for row in table("unicode_set_whitespace")}
lower = dict(table("unicode_map_lowercase"))
base = list(range(COUNT))
for first, last, to in table("unicode_ranges_nfd"):
    base[first : last + 1] = [to] * (last + 1 - first)


def use(c):
    c = base[c]
    if c in spaces:
        return "Space", 0
    if c in (0, 0xFFFD) or flags[c] & (CONTROL | ACCENT):
        return "Drop", 0
    alone = flags[c] & PUNCTUATION or c < 0x7F and flags[c] & SYMBOL or any(a <= c <= b for a, b in CHINESE)
    return "Alone" if alone else "Join", lower.get(c, c)


rows = []
c = 0
while c < COUNT:
    kind, to = use(c)
    # Rust's `char` has no surrogates.
    if (kind, to) == ("Join", c) or 0xD800 <= c < 0xE000:
        c += 1
        continue

    # The longest run whose characters all become `to`, or `to` and those after it.
    def run(step):
        last = c
        while last + 1 < COUNT and use(last + 1) == (kind, to + step * (last + 1 - c)):
            last += 1
        return last

    same, along = run(0), run(1)
    rows.append((c, max(same, along), kind, to, along > same))
    c = rows[-1][1] + 1

with open(sys.argv[2], "w", newline="\n") as f:
    f.write("//! What a character does to a word in a WordPiece tokenizer that ignores case and accents. Written by\n")
    f.write("//! `scripts/make-word-chars.py` from llama.cpp's `unicode-data.cpp` (MIT). Do not edit it by hand.\n\n")
    f.write("use crate::wordpiece::Use::{self, *};\n\n")
    f.write("/// First and last character, their use, what the first one becomes, and whether the others become the characters after\n")
    f.write("/// that instead of the same one. A character that is in no row joins the word as it is.\n")
    f.write(f"pub static WORD_CHARS: [(u32, u32, Use, u32, bool); {len(rows)}] = [\n")
    line = "   "
    for first, last, kind, to, along in rows:
        row = f" (0x{first:X}, 0x{last:X}, {kind}, 0x{to:X}, {str(along).lower()}),"
        if len(line) + len(row) > 140:
            f.write(line + "\n")
            line = "   "
        line += row
    f.write(line + "\n];\n")
