use super::super::format::Format;
use super::super::tagged;
use super::super::text::{Split, MARKS};
use super::*;
use infer_core::grammar::{Grammar, Matcher, Meter};
use infer_core::schema::Allowance;
use serde_json::json;
use std::sync::Arc;

fn listed(template: &str) -> Arc<Format> {
    Arc::new(Format::listed(template, &["<|tool_call_start|>".into()]).unwrap())
}

fn tags() -> Arc<Format> {
    listed(r#"{\"name\": <function-name>, \"arguments\": <args-json-object>}"#)
}

fn plain() -> Arc<Format> {
    listed(r#"{"name": function name, "parameters": dictionary of argument name and its value}"#)
}

/// Reads `reply` in pieces of `size` characters and joins the pieces of each kind.
fn read_calls(format: Arc<Format>, tools: &[Tool], reply: &str, size: usize) -> Vec<Out> {
    let mut reader = Reader::new(format, tools);
    let chars: Vec<char> = reply.chars().collect();
    let mut pieces: Vec<Out> = chars.chunks(size).flat_map(|c| reader.push(&c.iter().collect::<String>())).collect();
    pieces.extend(reader.push(""));
    pieces.extend(reader.finish());
    let mut out: Vec<Out> = Vec::new();
    for piece in pieces {
        match (out.last_mut(), piece) {
            (Some(Out::Text(a)), Out::Text(b)) | (Some(Out::Arguments(a)), Out::Arguments(b)) => a.push_str(&b),
            (_, piece) => out.push(piece),
        }
    }
    out
}

fn read(format: Arc<Format>, reply: &str, size: usize) -> Vec<Out> {
    read_calls(format, &[], reply, size)
}

/// How Qwen 4 is told to write a call.
fn tagged() -> Arc<Format> {
    listed("'<tool_call>\\n<function={function-name}>\\n<parameter={parameter-name}>\\n{parameter-value}\\n</parameter>'")
}

fn edit() -> Value {
    json!({ "type": "object", "properties": {
        "path": { "type": "string" },
        "mode": { "enum": ["all", "one"] },
        "line": { "type": "integer", "minimum": 1 },
        "text": { "type": ["string", "null"] },
        "more": { "type": "array", "items": { "type": "boolean" } },
    }, "required": ["path", "mode"] })
}

/// A tagged call without the words that open it.
fn call(name: &str, arguments: &[(&str, &str)]) -> String {
    let arguments: String = arguments.iter().map(|(k, v)| format!("<parameter={k}>\n{v}\n</parameter>\n")).collect();
    format!("\n<function={name}>\n{arguments}</function>\n</tool_call>")
}

#[test]
fn tagged_calls_become_json() {
    let schema = edit();
    let tools = [Tool { name: "edit", parameters: Some(&schema) }, Tool { name: "now", parameters: None }];
    let first = call("edit", &[("path", "a\"\n</parameter> \\é\n"), ("mode", "one"), ("line", "12"), ("text", "null"), ("more", "[true]")]);
    let second = call("now", &[("x", "[1]"), ("y", "yes: 1"), ("z", "")]);
    let reply = format!("Sure.\n<tool_call>{first}\n<tool_call>{second}");
    let expected = [
        json!({ "path": "a\"\n</parameter> \\é\n", "mode": "one", "line": 12, "text": null, "more": [true] }),
        json!({ "x": [1], "y": "yes: 1", "z": "" }),
    ];
    for size in 1..30 {
        let out = read_calls(tagged(), &tools, &reply, size);
        let [Out::Text(text), Out::Call(a), Out::Arguments(x), Out::Call(b), Out::Arguments(y)] = &out[..] else { panic!("{out:?}") };
        assert_eq!((text.as_str(), a.as_str(), b.as_str()), ("Sure.\n", "edit", "now"));
        assert_eq!([x, y].map(|json| serde_json::from_str::<Value>(json).unwrap()), expected, "{size}");
        assert_eq!(read_calls(tagged(), &tools, "<tool_call>\n<function=ed", size), [Out::Text("<tool_call>\n<function=ed".into())]);
        let empty = [Out::Call("now".into()), Out::Arguments("{}".into())];
        assert_eq!(read_calls(tagged(), &tools, &format!("<tool_call>{}", call("now", &[])), size), empty);
        // The schema allows a text here and no number.
        let text = [Out::Call("edit".into()), Out::Arguments("{\"text\": \"12\"}".into())];
        assert_eq!(read_calls(tagged(), &tools, &format!("<tool_call>{}", call("edit", &[("text", "12")])), size), text);
        // What was cut off is still there.
        let cut = "<tool_call>\n<function=edit>\n<parameter=path>\nab\n</par";
        let expected = [Out::Call("edit".into()), Out::Arguments("{\"path\": \"ab\\n</par".into())];
        assert_eq!(read_calls(tagged(), &tools, cut, size), expected);
    }
}

#[test]
fn a_tagged_text_is_passed_on_as_it_comes() {
    let schema = edit();
    let mut reader = Reader::new(tagged(), &[Tool { name: "edit", parameters: Some(&schema) }]);
    reader.push("<tool_call>");
    reader.push("\n<function=edit>\n<parameter=path>\n");
    assert_eq!(reader.push("one\ntwo\n"), [Out::Arguments("one\\ntwo".into())]);
    assert_eq!(reader.push("three"), [Out::Arguments("\\nthree".into())]);
}

#[test]
fn tagged_calls_keep_to_the_tools() {
    let schema = edit();
    let many: Vec<String> = (0..8).map(|i| format!("p{i}")).collect();
    let long = json!({ "properties": many.iter().map(|p| (p.clone(), json!({ "type": "string" }))).collect::<serde_json::Map<_, _>>(), "required": many });
    // Too many for a rule for each set of them.
    let some: Vec<String> = many.iter().map(|p| if p == "p0" { "path".into() } else { p.clone() }).collect();
    let some = json!({ "properties": some.iter().map(|p| (p.clone(), json!({ "type": "string" }))).collect::<serde_json::Map<_, _>>(), "required": ["path"] });
    let none = json!({ "type": "object", "properties": {} });
    let open = json!({ "type": "object" });
    let tool = |name, parameters| Tool { name, parameters };
    let tools = [
        tool("edit", Some(&schema)),
        tool("now", None),
        tool("long", Some(&long)),
        tool("some", Some(&some)),
        tool("none", Some(&none)),
        tool("open", Some(&open)),
    ];
    let m = |reply: &str| {
        let mut m = Matcher::new(tagged().grammar(&tools, Choice::Auto, false, &Split::off(), &Meter::default()).unwrap()).unwrap();
        m.advance(reply.as_bytes()).unwrap() && m.may_end()
    };
    let (path, mode) = (("path", "x\n</function>"), ("mode", "all"));
    for good in [
        call("edit", &[path, mode]),
        // Qwen does not always keep the order.
        call("edit", &[mode, ("line", "3"), path, ("text", "1")]),
        call("edit", &[path, mode, ("more", "[true, false]")]),
        call("now", &[]),
        call("now", &[("zone", "utc")]),
        call("none", &[]),
        call("open", &[path]),
        call("long", &many.iter().map(|p| (p.as_str(), "v")).collect::<Vec<_>>()),
        call("some", &[("p5", "v"), path, ("p1", "v")]),
    ] {
        assert!(m(&good), "{good}");
    }
    for bad in [
        call("edit", &[path]),
        call("edit", &[path, path]),
        call("edit", &[path, mode, ("line", "3"), ("line", "4")]),
        call("some", &[("p5", "v")]),
        call("some", &std::iter::once(path).chain([("p5", "v"); 8]).collect::<Vec<_>>()),
        call("edit", &[path, ("mode", "none")]),
        call("edit", &[path, mode, ("line", "0")]),
        call("edit", &[path, mode, ("other", "1")]),
        call("write", &[path, mode]),
        call("none", &[path]),
        call("long", &[("p0", "v")]),
    ] {
        assert!(!m(&bad), "{bad}");
    }
}

fn gemma() -> Arc<Format> {
    listed("'<|tool_call>call:' + name ... '<|\"|>'")
}

#[test]
fn calls_of_gemma_keep_to_the_tools() {
    let schema = json!({ "type": "object", "properties": {
        "zone": { "type": "string", "minLength": 2 },
        "Area": { "type": "object", "properties": { "b": { "type": "integer" }, "a": { "enum": ["x", 1, { "k": "v" }] } }, "required": ["b"] },
        "list": { "type": "array", "items": { "type": ["string", "null"] }, "maxItems": 2 },
        "odd: key": { "type": "boolean" },
        "day": { "type": "string", "format": "date" },
    }, "required": ["zone"] });
    let tools = [Tool { name: "set", parameters: Some(&schema) }, Tool { name: "set_all", parameters: None }];
    let takes = |reply: &str| {
        let reply = reply.replace('`', "<|\"|>");
        let mut m = Matcher::new(gemma().grammar(&tools, Choice::Auto, true, &Split::off(), &Meter::default()).unwrap()).unwrap();
        m.advance(reply.as_bytes()).unwrap() && m.may_end()
    };
    for good in [
        "call:set{zone:`a \"b\"\n<|x`}<tool_call|>",
        "call:set{Area:{a:`x`,b:-3},day:`2026-01-31`,list:[`a`,null],`odd: key`:true,zone:``}<tool_call|>",
        "call:set{Area:{a:{k:`v`},b:3},zone:`<`}<tool_call|>\n<|tool_call>call:set_all{}<tool_call|>",
        "call:set_all{any-thing:[1,{x:`y`}],`a b`:null}<tool_call|>",
    ] {
        assert!(takes(good), "{good}");
    }
    for bad in [
        "call:set{}<tool_call|>",
        "call:set{zone:\"a\"}<tool_call|>",
        "call:set{zone:1}<tool_call|>",
        // Its template sorts the names, so the model does as well.
        "call:set{zone:`a`,list:[]}<tool_call|>",
        "call:set{Area:{a:`x`},zone:`a`}<tool_call|>",
        "call:set{Area:{a:`y`,b:1},zone:`a`}<tool_call|>",
        "call:set{list:[``,``,``],zone:`a`}<tool_call|>",
        "call:set{other:1,zone:`a`}<tool_call|>",
        "call:unset{zone:`a`}<tool_call|>",
        "call:set{zone:`a}<tool_call|>",
    ] {
        assert!(!takes(bad), "{bad}");
    }
}

#[test]
fn calls_of_gemma_and_mistral_become_json() {
    let tools = [Tool { name: "set", parameters: None }, Tool { name: "set_all", parameters: None }];
    let mistral = listed("'[SYSTEM_PROMPT]' '[TOOL_CALLS]' + name + '[ARGS]'");
    let marked = "Ok [TOOL_CALLS]set_all[ARGS]{\"a\": \"[TOOL_CALLS] }\"}[TOOL_CALLS]set[ARGS]{}";
    let own = "Ok <|tool_call>call:set_all{a:<|\"|>[TOOL_CALLS] }<|\"|>}<tool_call|><|tool_call>call:set{}<tool_call|>";
    let (text, call, args) = (|s: &str| Out::Text(s.into()), |s: &str| Out::Call(s.into()), |s: &str| Out::Arguments(s.into()));
    for size in 1..40 {
        for (format, reply) in [(&mistral, marked), (&gemma(), own)] {
            let expected = [text("Ok "), call("set_all"), args("{\"a\": \"[TOOL_CALLS] }\"}"), call("set"), args("{}")];
            assert_eq!(read_calls(format.clone(), &tools, reply, size), expected, "{size}");
        }
        let cut = "<|tool_call>call:set{a:<|\"|>x\ny<|";
        assert_eq!(read_calls(gemma(), &tools, cut, size), [call("set"), args("{\"a\": \"x\\ny<|")]);
        assert_eq!(read_calls(gemma(), &tools, "<|tool_call>call:se", size), [text("<|tool_call>call:se")]);
    }
}

#[test]
fn a_tagged_number_can_be_larger_than_rust_holds() {
    let schema = json!({ "properties": { "n": { "type": "number" }, "l": { "type": "array" }, "s": { "type": ["string", "boolean"] } } });
    let tools = [Tool { name: "f", parameters: Some(&schema) }];
    let reply = format!("<tool_call>{}", call("f", &[("n", "1e400"), ("l", "[-1e999]"), ("s", "1e400")]));
    let expected = r#"{"n": 1e400, "l": [-1e999], "s": "1e400"}"#;
    assert_eq!(read_calls(tagged(), &tools, &reply, 5), [Out::Call("f".into()), Out::Arguments(expected.into())]);
}

#[test]
fn a_tagged_argument_that_comes_twice_counts_once() {
    let properties: Value = ('a'..='g').map(|c| (c.to_string(), json!({ "type": if c == 'b' { "integer" } else { "string" } }))).collect();
    let schema = json!({ "type": "object", "properties": properties });
    let tools = [Tool { name: "f", parameters: Some(&schema) }];
    // With more than six arguments, the grammar lets one come again.
    let twice = call("f", &[("a", "x"), ("b", "1"), ("a", "y\nz"), ("b", "2"), ("c", "z")]);
    let grammar = tagged().grammar(&tools, Choice::Auto, true, &Split::off(), &Meter::default()).unwrap();
    assert!(Matcher::new(grammar).unwrap().advance(twice.as_bytes()).unwrap());
    // Each call begins anew.
    let reply = format!("<tool_call>{twice}\n<tool_call>{}", call("f", &[("a", "y")]));
    let expected = [r#"{"a": "x", "b": 1, "c": "z"}"#, r#"{"a": "y"}"#];
    let expected = expected.map(|json| [Out::Call("f".into()), Out::Arguments(json.into())]);
    for size in 1..30 {
        assert_eq!(read_calls(tagged(), &tools, &reply, size), expected.as_flattened(), "{size}");
    }
    // A value that was cut off is left out as well.
    let cut = "<tool_call>\n<function=f>\n<parameter=a>\nx\n</parameter>\n<parameter=a>\ny";
    assert_eq!(read_calls(tagged(), &tools, cut, 4), [Out::Call("f".into()), Out::Arguments("{\"a\": \"x\"".into())]);
}

/// The arguments of `schemas`, one after the other, until they are too much together.
fn followed(schemas: &[Value]) -> usize {
    let mut left = Allowance::default();
    schemas.iter().take_while(|schema| tagged::arguments(schema, "t-", tagged().tags().unwrap(), &mut left).is_ok()).count()
}

#[test]
fn tagged_arguments_of_all_tools_share_one_allowance() {
    let properties = |n: usize, value: Value| (0..n).map(|i| (format!("p{i}"), value.clone())).collect::<serde_json::Map<_, _>>();
    // One long text for each of many arguments.
    let long = json!({ "$defs": { "e": { "enum": ["x".repeat(100_000)] } }, "properties": properties(50, json!({ "$ref": "#/$defs/e" })) });
    assert_eq!(followed(&[long]), 0);
    // Six arguments in any order take a rule for each set of them.
    let small = json!({ "properties": properties(6, json!({ "type": "string" })) });
    assert!((100..2000).contains(&followed(&vec![small; 5000])));
    let large = json!({ "properties": properties(2000, json!({})), "required": ["p0", "p1", "p2", "p3", "p4", "p5"] });
    assert_eq!(followed(&vec![large; 5]), 5);
}

#[test]
fn a_tagged_argument_that_is_required_twice_is_written_once() {
    let schema = json!({ "type": "object", "properties": { "a": { "type": "string" } }, "required": ["a", "a", "b", "b"] });
    let tools = [Tool { name: "f", parameters: Some(&schema) }];
    let fits = |arguments: &[(&str, &str)]| {
        let grammar = tagged().grammar(&tools, Choice::Auto, false, &Split::off(), &Meter::default()).unwrap();
        let mut m = Matcher::new(grammar).unwrap();
        m.advance(call("f", arguments).as_bytes()).unwrap() && m.may_end()
    };
    assert!(fits(&[("a", "x"), ("b", "y")]) && fits(&[("b", "y"), ("a", "x")]));
    assert!(!fits(&[("a", "x"), ("b", "y"), ("b", "y")]));
}

#[test]
fn calls_are_taken_out_of_the_text() {
    let (text, call, args) = (|s: &str| Out::Text(s.into()), |s: &str| Out::Call(s.into()), |s: &str| Out::Arguments(s.into()));
    let two = "Let me see.\n<tool_call>\n{\"name\": \"a\", \"arguments\": {\"x\": \"}\\\"{\", \"y\": [{}]}}\n</tool_call>\n<tool_call>\n{\"name\": \"b\", \"arguments\": {}}\n</tool_call>";
    let whole = "{\"name\": \"a\\u0062\", \"parameters\": {\"p\": {\"q\": 1}}}";
    for size in 1..12 {
        let expected = vec![text("Let me see.\n"), call("a"), args("{\"x\": \"}\\\"{\", \"y\": [{}]}"), call("b"), args("{}")];
        assert_eq!(read(tags(), two, size), expected, "{size}");
        assert_eq!(read(plain(), whole, size), [call("ab"), args("{\"p\": {\"q\": 1}}")]);
        assert_eq!(read(tags(), "1 <tool> <tool_cal", size), [text("1 <tool> <tool_cal")]);
        assert_eq!(read(plain(), &format!("See {whole}"), size), [text(&format!("See {whole}"))]);
        assert_eq!(read(plain(), "{\"nam", size), [text("{\"nam")]);
        for cut in ["<tool_call>", "<tool_call>\n{\"name\": \"a\"", "<tool_call>\n{\"name\": \"a\", \"arguments\":"] {
            assert_eq!(read(tags(), &format!("Now {cut}"), size), [text(&format!("Now {cut}"))]);
        }
        assert_eq!(read(plain(), "{\"name\": \"a\", ", size), [text("{\"name\": \"a\", ")]);
    }
}

#[test]
fn only_known_tools_with_fitting_arguments_can_be_called() {
    let path = json!({ "type": "object", "properties": { "path": { "type": "string" } }, "required": ["path"] });
    let odd = json!({ "type": "object", "properties": { "n": { "type": "integer", "multipleOf": 3 } } });
    let tools = [Tool { name: "read", parameters: Some(&path) }, Tool { name: "odd", parameters: Some(&odd) }];
    let fits = |format: Arc<Format>, choice, several, split: &Split, reply: &str| {
        let mut m = Matcher::new(format.grammar(&tools, choice, several, split, &Meter::default()).unwrap()).unwrap();
        m.advance(reply.as_bytes()).unwrap() && m.may_end()
    };
    let call = |name: &str, args: &str| format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {args}}}\n</tool_call>");
    let good = call("read", "{\"path\": \"a\"}");
    let (off, maybe, inside) = (Split::off(), Split::maybe(&MARKS[0]), Split::inside(&MARKS[0]));
    assert!(fits(tags(), Choice::Must, false, &off, &good));
    assert!(!fits(tags(), Choice::Must, false, &off, ""));
    assert!(!fits(tags(), Choice::Must, false, &off, &call("write", "{}")));
    assert!(!fits(tags(), Choice::Must, false, &off, &call("read", "{}")));
    // What the grammar cannot express is left to the model.
    assert!(fits(tags(), Choice::Must, false, &off, &call("odd", "{\"n\": 1}")));
    assert!(!fits(tags(), Choice::Must, false, &off, &call("odd", "{\"n\": \"x\"}")));
    assert!(!fits(tags(), Choice::Must, false, &off, &format!("{good}\n{good}")));
    assert!(fits(tags(), Choice::Must, true, &off, &format!("{good}\n{good}")));
    assert!(fits(tags(), Choice::Must, false, &maybe, &format!("<think>\na <</think </b></think>\n\n{good}")));
    assert!(fits(tags(), Choice::Must, false, &maybe, &good));
    assert!(fits(tags(), Choice::Must, false, &inside, &format!("hm</think>\n\n{good}")));
    assert!(!fits(tags(), Choice::Must, false, &inside, &good));
    assert!(fits(tags(), Choice::Auto, false, &off, good.strip_prefix("<tool_call>").unwrap()));
    let plain_call = "{\"name\": \"read\", \"parameters\": {\"path\": \"a\"}}";
    assert!(fits(plain(), Choice::Must, true, &off, plain_call));
    assert!(!fits(plain(), Choice::Must, true, &off, &format!("{plain_call}{plain_call}")));
}

#[test]
fn only_the_largest_schemas_are_left_out() {
    let texts = |n: usize| {
        let properties: serde_json::Map<_, _> = (0..n).map(|i| (format!("p{i}"), json!({ "type": "string", "maxLength": 2000 }))).collect();
        json!({ "type": "object", "properties": properties, "required": ["p0"] })
    };
    let small = json!({ "type": "object", "properties": { "path": { "type": "string" } }, "required": ["path"] });
    let (large, larger, invalid) = (texts(10), texts(20), json!({ "type": "object", "properties": 1 }));
    let tool = |name, parameters| Tool { name, parameters: Some(parameters) };
    // Each of these fits alone.
    let tools = [tool("read", &small), tool("larger", &larger), tool("large", &large), tool("odd", &invalid)];
    let split = Split::off();
    let checked = |tools: &[Tool], name: &str| {
        let mut m = Matcher::new(tags().grammar(tools, Choice::Must, false, &split, &Meter::default()).unwrap()).unwrap();
        let call = format!("<tool_call>{{\"name\": \"{name}\", \"arguments\": {{}}}}</tool_call>");
        !m.advance(call.as_bytes()).unwrap()
    };
    assert!(checked(&tools[1..2], "larger") && checked(&tools[2..3], "large"));
    assert_eq!(["read", "larger", "large", "odd"].map(|name| checked(&tools, name)), [true, false, true, false]);
}

#[test]
fn many_costly_tools_take_little_time_together() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let properties: serde_json::Map<_, _> = (0..1500).map(|i| (format!("a{i}"), json!({ "type": "integer" }))).collect();
        let costly = json!({ "type": "object", "properties": properties });
        let names: Vec<String> = (0..300).map(|i| format!("t{i}")).collect();
        let tools: Vec<Tool> = names.iter().map(|name| Tool { name, parameters: Some(&costly) }).collect();
        // A small schema with many parts brings in little text, but takes time.
        let twice = |i: usize| json!({ "allOf": [{ "properties": { "a": { "$ref": format!("#/$defs/a{i}") } } }], "x": i });
        let mut deep = json!({ "type": "object", "properties": { "a": twice(1) } });
        deep["$defs"] = (0..90).map(|i| (format!("a{i}"), twice(i + 1))).collect::<serde_json::Map<_, _>>().into();
        let short: Vec<Tool> = names.iter().map(|name| Tool { name, parameters: Some(&deep) }).collect();
        for tools in [tools, short] {
            let mut m = Matcher::new(tags().grammar(&tools, Choice::Must, false, &Split::off(), &Meter::default()).unwrap()).unwrap();
            assert!(m.advance(b"<tool_call>{\"name\": \"t299\", \"arguments\": {").unwrap());
        }
        tx.send(()).unwrap();
    });
    rx.recv_timeout(std::time::Duration::from_secs(120)).expect("it ends soon");
}

#[test]
fn trying_out_tools_counts_for_the_request() {
    let meter = Meter::default();
    let large = format!("root ::= {}", "[a-z]{0,2000} ".repeat(10));
    let times = (0..).take_while(|_| Grammar::parse_within(&large, &meter).is_ok()).count();
    assert!(times > 1, "{times}");
    let tool = Tool { name: "t", parameters: None };
    assert!(tags().grammar(&[tool], Choice::Must, false, &Split::off(), &meter).is_err());
}

#[test]
fn a_schema_can_follow_reasoning() {
    let fits = |split: &Split, reply: &str| {
        let mut m = Matcher::new(schema_grammar(&json!({ "type": "integer" }), split, &Meter::default()).unwrap()).unwrap();
        m.advance(reply.as_bytes()).unwrap() && m.may_end()
    };
    assert!(fits(&Split::off(), "12") && !fits(&Split::off(), "<think>a</think>12"));
    assert!(fits(&Split::maybe(&MARKS[0]), "12") && fits(&Split::maybe(&MARKS[0]), "<think>a</think>\n\n12"));
    assert!(fits(&Split::inside(&MARKS[0]), "a</think>12") && !fits(&Split::inside(&MARKS[0]), "12"));
    let muse = Split::maybe(&MARKS[3]);
    assert!(fits(&muse, " to=user<|message|>12") && !fits(&muse, "12"));
    assert!(fits(&muse, " to=self<|message|>a<|eom|><|start|>assistant to=user<|message|>12"));
}
