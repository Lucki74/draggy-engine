//! Talks to the real `chat --plain` command with a tiny model whose template refuses two messages of one side in a row.

#[allow(dead_code)]
mod tiny;

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

/// Fails on the message `bad`, and on a long one when the system message is gone. Ends in the word that starts a script of
/// the model.
const STRICT: &str = "{% for m in messages if m.role != 'system' %}{% if (m.role == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('roles') }}{% endif %}{{ m.content }}{% endfor %}\
    {% if messages[-1].content == 'bad' %}{{ raise_exception('bad') }}{% endif %}\
    {% if 'xxx' in messages[-1].content and messages[0].role != 'system' %}{{ raise_exception('system') }}{% endif %}<|{{ messages[-1].content.split(' ')[-1] }}|>";

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Chats in a folder of its own, with room for 256 tokens. Each string is what goes to the input in one run.
fn chat(name: &str, runs: &[&str]) -> Vec<Output> {
    chat_with(STRICT, name, runs)
}

fn chat_with(template: &str, name: &str, runs: &[&str]) -> Vec<Output> {
    chat_in(template, name, runs).1
}

fn chat_in(template: &str, name: &str, runs: &[&str]) -> (Dir, Vec<Output>) {
    let dir = Dir(std::env::temp_dir().join(format!("draggy-engine-chat-{name}-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    let model = dir.0.join("tiny.gguf");
    std::fs::write(&model, tiny::model_with(template)).unwrap();
    std::fs::write(dir.0.join("config.json"), r#"{"context": 256, "temperature": 0.0}"#).unwrap();
    let run = |input: &&str| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_draggy-engine"));
        command.args(["chat", "--plain", "--resume", "--threads", "2"]).arg(&model).env("DRAGGY_ENGINE_HOME", &dir.0);
        let mut child = command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
        child.wait_with_output().unwrap()
    };
    let outputs = runs.iter().map(run).collect();
    (dir, outputs)
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[test]
fn goes_on_after_a_message_without_a_reply() {
    let runs = chat("error", &["hello\nbad\nhello\n", "hello\n"]);
    let (out, err) = (text(&runs[0].stdout), text(&runs[0].stderr));
    assert_eq!(out.lines().collect::<Vec<_>>(), ["Hello world", "", "Hello world"], "{err}");
    assert!(err.contains("not answered: "), "{err}");
    assert!(!runs[0].status.success());
    // The message is not in the stored chat either.
    assert_eq!(text(&runs[1].stdout).trim(), "Hello world", "{}", text(&runs[1].stderr));
    assert!(runs[1].status.success());
}

/// The reply says whether the model read a message before this one.
#[test]
fn resume_goes_on_with_the_last_chat_that_has_messages() {
    let template = "<|{{ 'about' if messages|length > 1 else 'hello' }}|>";
    let runs = chat_with(template, "resume", &["hi\n", "", "/new\n", "hi\n"]);
    let out: Vec<String> = runs.iter().map(|r| text(&r.stdout)).collect();
    assert_eq!(out, ["Hello world\n", "", "", "Type <|message|> now\n"], "{}", text(&runs[3].stderr));
}

/// Not before, but with the system prompt from before.
#[test]
fn a_conversation_is_saved_with_its_first_answer() {
    let (dir, runs) = chat_in(STRICT, "saved", &["", "/system be kind\nbad\n", "/system be kind\nsay hello\nhello\n"]);
    assert_eq!(text(&runs[2].stdout), "Hello world\n".repeat(2), "{}", text(&runs[2].stderr));
    let db = rusqlite::Connection::open(dir.0.join("chats.db")).unwrap();
    let mut rows = db.prepare("SELECT title, system, model != '', (SELECT COUNT(*) FROM messages) FROM conversations").unwrap();
    let rows = rows.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))).unwrap();
    let rows: Vec<(String, String, bool, i64)> = rows.map(|r| r.unwrap()).collect();
    assert_eq!(rows, [("say hello".into(), "be kind".into(), true, 4)]);
}

/// Loading the model can take minutes. Here neither of the two can be read.
#[test]
fn a_broken_database_is_noticed_before_the_model_loads() {
    let dir = Dir(std::env::temp_dir().join(format!("draggy-engine-chat-database-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    let model = dir.0.join("tiny.gguf");
    for file in [&model, &dir.0.join("chats.db")] {
        std::fs::write(file, "neither a model nor a database ".repeat(40)).unwrap();
    }
    let mut command = Command::new(env!("CARGO_BIN_EXE_draggy-engine"));
    command.args(["chat", "--plain"]).arg(&model).env("DRAGGY_ENGINE_HOME", &dir.0);
    let out = command.stdin(Stdio::null()).output().unwrap();
    assert!(!out.status.success() && text(&out.stderr).contains("chat database error"), "{}", text(&out.stderr));
}

#[test]
fn a_chat_that_gets_too_long_keeps_whole_turns() {
    let long = format!("{} hello\n", "x".repeat(30)).repeat(12);
    let runs = chat("long", &[&format!("/system be kind\n{long}")]);
    assert_eq!(text(&runs[0].stdout), "Hello world\n".repeat(12), "{}", text(&runs[0].stderr));
}

/// The tags are control tokens in these replies, as in some files.
#[test]
fn reasoning_stays_out_of_the_answer() {
    for (end, word, answer) in [("</think>", "think", "Yes sir"), ("[/THINK]", "mistral", "Done!!"), ("<channel|>", "channel", "")] {
        let template = format!("{{# {end} #}}<|{{{{ messages[-1].content }}}}|>");
        let run = &chat_with(&template, word, &[&format!("{word}\n")])[0];
        assert_eq!(text(&run.stdout).trim(), answer, "{}", text(&run.stderr));
    }
}

/// A template without marks. A reply that writes about a tag keeps it.
#[test]
fn a_tag_in_an_answer_stays() {
    let run = &chat_with("<|{{ messages[-1].content }}|>", "about", &["about\n"])[0];
    assert_eq!(text(&run.stdout).trim(), "Type <|message|> now", "{}", text(&run.stderr));
}

#[test]
fn a_system_line_with_nothing_after_it_is_no_message() {
    let runs = chat("system", &["/system Be brief\n/system\n"]);
    let (out, err) = (text(&runs[0].stdout), text(&runs[0].stderr));
    assert_eq!(out, "", "{err}");
    assert!(err.contains("system prompt cleared"), "{err}");
}

#[test]
fn takes_the_backend_of_the_settings() {
    let dir = Dir(std::env::temp_dir().join(format!("draggy-engine-chat-backend-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    let model = dir.0.join("tiny.gguf");
    std::fs::write(&model, tiny::model_with(STRICT)).unwrap();
    std::fs::write(dir.0.join("config.json"), r#"{"default_backend": "no-such"}"#).unwrap();
    let run = |args: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_draggy-engine"));
        command.args(["chat", "--plain"]).args(args).arg(&model).env("DRAGGY_ENGINE_HOME", &dir.0).env_remove("DRAGGY_BACKEND");
        command.stdin(Stdio::null()).output().unwrap()
    };
    let out = run(&[]);
    assert!(!out.status.success() && text(&out.stderr).contains("no-such"), "{}", text(&out.stderr));
    // The option wins.
    let out = run(&["--backend", "cpu"]);
    assert!(out.status.success(), "{}", text(&out.stderr));
}
