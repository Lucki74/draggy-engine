//! A tiny model whose replies are known in advance.
//!
//! The model has one layer that adds nothing, so its output depends on the last token alone, and the output matrix is a
//! table of which token follows which. Each script below is one path through that table, started by the last word of the
//! prompt.

/// The word that starts a script, then the tokens of the reply. `@` repeats the last token without end, and `#` is a
/// token of [`WIDE`] characters.
pub const SCRIPTS: &[(&str, &[&str])] = &[
    ("hello", &["Hel", "lo", " wor", "ld"]),
    ("euro", &["<0xE2>", "<0x82>", "<0xAC>", "5"]),
    ("think", &["<think>", "\nHm", " ok", "</think>", "\n\nYes", " sir"]),
    ("loop", &["la", "@"]),
    ("flood", &["#", "@"]),
    ("call", &["On it.\n", "<tool_call>", "\n{\"name\": \"light\", ", "\"arguments\": {\"on\"", ": true}", "}\n", "</tool_call>"]),
    (
        "both",
        &[
            "<tool_call>{\"name\": \"light\", ",
            "\"arguments\": {\"on\": true}}</tool_call>",
            "<tool_call>{\"name\":\"light\",",
            "\"arguments\":{\"on\":false}}</tool_call>",
        ],
    ),
    // Written without the token for the tag, so this shares none with the script above.
    ("wrong", &["<tool", "_call>", "{\"name\": \"rocket\", \"arguments\": ", "{}}</tool", "_call> "]),
    ("almost", &["See <tool", "_ca"]),
    ("about", &["Type ", "<|message|>", " now"]),
    // A call in the format of Qwen 3.5 that begins while the model still reasons.
    (
        "tagged",
        &[
            "<think",
            ">Hm.\n<tool_",
            "call>",
            "\n<function=light>\n",
            "<parameter=on>\n",
            "true",
            "\n</parameter>\n",
            "</function>\n",
            "</tool_call>",
        ],
    ),
    // Gemma 4, with a call that begins while the model still reasons, and with an end mark that belongs to nothing.
    ("channel", &["<|channel>", "thou", "ght\nHmm", ".\n", "<|tool_call>", "call:li", "ght{on:", "true}", "<tool_call|>"]),
    ("ended", &["Fine", "<channel|>"]),
    ("quoted", &["<|tool_call>", "call:say{text:", "<|\"|>", "one", " \"two\"", "<|\"|>}", "<tool_call|>"]),
    ("mistral", &["[THINK]", "Well", ".", "[/THINK]", "Done", "!!"]),
    // Calls in a format that only the template shows.
    ("marked", &["Sure. ", "[TOOL_CALLS]", "light[ARGS]", "{\"on\": false}"]),
    // Muse Glimmer, whose reasoning and calls are messages of their own.
    (
        "muse",
        &[
            " to=self<|message|>",
            "Hm.",
            "<|eom|>",
            "<|start|>",
            "assistant to=light<|message|>",
            "<atem:function_calls>\n<atem:invoke name=\"light\">\n",
            "<atem:parameter name=\"on\">true</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>",
        ],
    ),
    ("sign", &["<s>", "!"]),
    ("turn", &["so", "<|eom_id|>", " on"]),
    // Command R7B, with a plan before the call. The second time the plan begins and ends in the middle of a token.
    (
        "command",
        &[
            "<|START_THINKING|>",
            "I look",
            " it up.",
            "<|END_THINKING|>",
            "<|START_ACTION|>",
            "[\n    {\"tool_call_id\": \"0\", ",
            "\"tool_name\": \"light\", ",
            "\"parameters\": {\"on\"",
            ": true}}\n",
            "]",
            "<|END_ACTION|>",
        ],
    ),
    (
        "planned",
        &[
            "<|START_THIN",
            "KING|>First <|END_",
            "of it.<|END",
            "_THINKING|><|START",
            "_ACTION|>[\n    {\"tool_call_id\": \"0\", \"tool",
            "_name\": \"light\", \"param",
            "eters\": {\"on\": tr",
            "ue}}\n]<|END",
            "_ACTION|>",
        ],
    ),
];
pub const WIDE: usize = 4000;
/// A script with two equally likely replies.
pub const COIN: (&str, [&str; 2]) = ("coin", ["heads", "tails"]);
/// Long enough that a reply of the "loop" script never ends during a test.
pub const LONG: usize = 200_000;

pub const TEMPLATE: &str = "{% if tools %}{% for t in tools %}{{ t.function.name }} {% endfor %}{\"name\": <function-name>, \"arguments\": <args-json-object>}\n{% endif %}{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% if m.tool_calls %}{{ m.tool_calls | tojson }}\n{% endif %}{% endfor %}\
    {% if add_generation_prompt %}{% if messages[-1].role == 'user' %}<|{{ messages[-1].content.split(' ')[-1] }}|>{% endif %}{% if not enable_thinking %}<think></think>{% endif %}{% endif %}";

/// The words with which the template asks for a call, and those of a template like the one of Qwen 3.5.
pub const ASKS: [&str; 2] = [
    "{\"name\": <function-name>, \"arguments\": <args-json-object>}",
    "<tool_call>\n<function=example>\n<parameter=example_1>\nvalue_1\n</parameter>",
];

/// How the template writes earlier calls.
pub const CALLS: &str = "{{ m.tool_calls | tojson }}";

fn text(v: &mut Vec<u8>, s: &str) {
    v.extend((s.len() as u64).to_le_bytes());
    v.extend(s.as_bytes());
}

pub fn model_file() -> Vec<u8> {
    model_with(TEMPLATE)
}

pub fn model_with(template: &str) -> Vec<u8> {
    model_and_numbers(template, &[])
}

/// A model whose file also holds these numbers.
pub fn model_and_numbers(template: &str, numbers: &[(&str, f32)]) -> Vec<u8> {
    model_of_width(template, numbers, 32)
}

/// A model whose attention head has this width, which sets how much the cache takes for each token.
pub fn model_of_width(template: &str, numbers: &[(&str, f32)], head: usize) -> Vec<u8> {
    model_with_all(&[("tokenizer.chat_template", template)], numbers, head)
}

/// A model with these chat templates, each under its own key.
pub fn model_with_all(templates: &[(&str, &str)], numbers: &[(&str, f32)], head: usize) -> Vec<u8> {
    const NORMAL: i32 = 1;
    const CONTROL: i32 = 3;
    let mut tokens: Vec<(String, i32)> = vec![("<unk>".into(), 2), ("<s>".into(), CONTROL), ("</s>".into(), CONTROL)];
    tokens.extend((0..256).map(|b| (format!("<0x{b:02X}>"), 6)));
    let end = 2;
    let mut follows: Vec<(usize, usize)> = Vec::new();
    for (word, reply) in SCRIPTS {
        tokens.push((format!("<|{word}|>"), CONTROL));
        let mut last = tokens.len() - 1;
        for piece in *reply {
            if *piece == "@" {
                follows.push((last, last));
                last = usize::MAX;
                break;
            }
            // Byte tokens have their own place in the vocabulary.
            let id = tokens.iter().position(|(t, _)| t == piece).unwrap_or_else(|| {
                let text = if *piece == "#" { "#".repeat(WIDE) } else { piece.to_string() };
                // Qwen 4 marks the tags of a call as control tokens too, and Qwen 3 as text.
                let tag = ["<think>", "</think>", "<tool_call>", "</tool_call>", "[TOOL_CALLS]"].contains(piece)
                    || ["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|\"|>", "[THINK]", "[/THINK]"].contains(piece)
                    || ["<|eom|>", "<|start|>"].contains(piece)
                    || ["<|START_THINKING|>", "<|END_THINKING|>", "<|START_ACTION|>", "<|END_ACTION|>"].contains(piece);
                tokens.push((text, if tag { CONTROL } else { NORMAL }));
                tokens.len() - 1
            });
            follows.push((last, id));
            last = id;
        }
        if last != usize::MAX {
            follows.push((last, end));
        }
    }
    tokens.push((format!("<|{}|>", COIN.0), CONTROL));
    let coin = tokens.len() - 1;
    for side in COIN.1 {
        tokens.push((side.into(), NORMAL));
        follows.push((coin, tokens.len() - 1));
        follows.push((tokens.len() - 1, end));
    }

    let n = tokens.len();
    let table = |cells: &[(usize, usize)]| {
        let mut v = vec![0u8; n * n * 4];
        for (from, to) in cells {
            v[(to * n + from) * 4..][..4].copy_from_slice(&1f32.to_le_bytes());
        }
        v
    };
    let ones = || 1f32.to_le_bytes().repeat(n);
    let zeros = || vec![0u8; n * head * 4];
    let same: Vec<_> = (0..n).map(|i| (i, i)).collect();
    let tensors: Vec<(&str, Vec<usize>, Vec<u8>)> = vec![
        ("token_embd.weight", vec![n, n], table(&same)),
        ("output.weight", vec![n, n], table(&follows)),
        ("output_norm.weight", vec![n], ones()),
        ("blk.0.attn_norm.weight", vec![n], ones()),
        ("blk.0.ffn_norm.weight", vec![n], ones()),
        ("blk.0.attn_q.weight", vec![n, head], zeros()),
        ("blk.0.attn_k.weight", vec![n, head], zeros()),
        ("blk.0.attn_v.weight", vec![n, head], zeros()),
        ("blk.0.attn_output.weight", vec![head, n], zeros()),
        ("blk.0.ffn_gate.weight", vec![n, head], zeros()),
        ("blk.0.ffn_up.weight", vec![n, head], zeros()),
        ("blk.0.ffn_down.weight", vec![head, n], zeros()),
    ];

    let mut keys = Vec::new();
    let mut count = 0u64;
    let mut key = |name: &str, kind: u32, value: &[u8]| {
        text(&mut keys, name);
        keys.extend(kind.to_le_bytes());
        keys.extend(value);
        count += 1;
    };
    let word = |s: &str| {
        let mut v = Vec::new();
        text(&mut v, s);
        v
    };
    key("general.architecture", 8, &word("llama"));
    key("tokenizer.ggml.model", 8, &word("llama"));
    for (name, template) in templates {
        key(name, 8, &word(template));
    }
    key("tokenizer.ggml.add_space_prefix", 7, &[0]);
    for (name, value) in numbers {
        key(name, 6, &value.to_le_bytes());
    }
    for (name, value) in [
        ("llama.block_count", 1),
        ("llama.embedding_length", n),
        ("llama.feed_forward_length", head),
        ("llama.attention.head_count", 1),
        ("llama.attention.head_count_kv", 1),
        ("llama.attention.key_length", head),
        ("llama.attention.value_length", head),
        ("llama.rope.dimension_count", head),
        ("llama.context_length", LONG),
        ("tokenizer.ggml.bos_token_id", 1),
        ("tokenizer.ggml.eos_token_id", end),
    ] {
        key(name, 4, &(value as u32).to_le_bytes());
    }
    let list = |kind: u32, items: Vec<Vec<u8>>| [kind.to_le_bytes().to_vec(), (n as u64).to_le_bytes().to_vec(), items.concat()].concat();
    key("tokenizer.ggml.tokens", 9, &list(8, tokens.iter().map(|(t, _)| word(t)).collect()));
    key("tokenizer.ggml.token_type", 9, &list(5, tokens.iter().map(|(_, k)| k.to_le_bytes().to_vec()).collect()));

    let mut v = b"GGUF".to_vec();
    v.extend(3u32.to_le_bytes());
    v.extend((tensors.len() as u64).to_le_bytes());
    v.extend(count.to_le_bytes());
    v.extend(keys);
    let mut at = 0u64;
    for (name, dims, data) in &tensors {
        text(&mut v, name);
        v.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| v.extend((*d as u64).to_le_bytes()));
        v.extend(0u32.to_le_bytes());
        v.extend(at.to_le_bytes());
        at += (data.len() as u64).next_multiple_of(32);
    }
    for (_, _, data) in tensors {
        v.resize(v.len().next_multiple_of(32), 0);
        v.extend(data);
    }
    v
}
