//! `DRAGGY_EXPERT_LOG` with the real program and small made-up models.

#[path = "../../infer-core/tests/common/mod.rs"]
mod made_up;

use made_up::{decoder, gated, Gguf};
use std::path::PathBuf;
use std::process::{Command, Output};

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Runs a command with a model and the log `log` in a folder of its own. Returns what the log holds then, if it is there.
fn run(name: &str, model: &Gguf, log: &str, args: &[&str]) -> (Output, Option<String>) {
    let dir = Dir(std::env::temp_dir().join(format!("draggy-engine-experts-{name}-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    let (path, log) = (dir.0.join("tiny.gguf"), dir.0.join(log));
    std::fs::write(&path, model.bytes()).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_draggy-engine"));
    command.arg(args[0]).arg(&path).args(&args[1..]).env("DRAGGY_ENGINE_HOME", &dir.0).env("DRAGGY_EXPERT_LOG", &log);
    let out = command.output().unwrap();
    (out, std::fs::read_to_string(&log).ok())
}

#[test]
fn a_whole_text_gets_a_line_for_each_token_and_layer() {
    let (out, log) = run("whole", &gated::minicpm5(), "experts.txt", &["logits", "-p", "a cat and a cat", "--threads", "2"]);
    let (shown, err) = (String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap());
    assert!(out.status.success(), "{err}");
    let tokens = shown.lines().next().unwrap().split(',').count();
    assert!(tokens > 1, "{shown}");
    let first_two = |line: &str| line.split(' ').take(2).map(|n| n.parse().unwrap()).collect::<Vec<usize>>();
    let mut lines: Vec<Vec<usize>> = log.expect("the log is there").lines().map(first_two).collect();
    lines.sort();
    // The first layer of the four has no experts.
    let want: Vec<Vec<usize>> = (0..tokens).flat_map(|t| (1..4).map(move |layer| vec![t, layer])).collect();
    assert_eq!(lines, want);
}

#[test]
fn a_log_that_cannot_be_written_is_an_error() {
    let (out, _) = run("missing", &gated::minicpm5(), "missing/experts.txt", &["logits", "-p", "a cat"]);
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(!out.status.success() && err.contains("E1001") && err.contains("DRAGGY_EXPERT_LOG"), "{err}");
}

#[test]
fn a_model_without_experts_says_that_the_log_stays_empty() {
    let (out, log) = run("dense", &decoder::qwen3(), "experts.txt", &["logits", "-p", "a cat"]);
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success() && err.contains("no experts"), "{err}");
    assert_eq!(log.as_deref(), Some(""));
}
