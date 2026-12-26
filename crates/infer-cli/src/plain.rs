//! Line-based chat for pipes and terminals without a full-screen UI.

use crate::chat::Chat;
use infer_core::reasoning::Part;
use infer_core::Result;
use std::borrow::Cow;
use std::io::{BufRead, Write};

/// `text` as it may go to a terminal: without control codes, which could move the cursor or change settings there. Pipes
/// and files get the text as it is.
pub fn shown(text: &str, terminal: bool) -> Cow<'_, str> {
    let harmless = |c: char| !c.is_control() || c == '\n' || c == '\t';
    match terminal && !text.chars().all(harmless) {
        true => text.chars().filter(|c| harmless(*c)).collect::<String>().into(),
        false => text.into(),
    }
}

/// Reads lines from `input`, streams answers to `out` and reasoning to `err` when shown. `terminals` says for each of these
/// two whether it is a terminal. After a message that got no reply the chat goes on, and the first such error is the result.
pub fn run(chat: &mut Chat, input: impl BufRead, mut out: impl Write, mut err: impl Write, terminals: [bool; 2]) -> Result<()> {
    let show = chat.cfg.show_reasoning;
    let mut failed = Ok(());
    for line in input.lines() {
        let line = line?;
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        match t {
            "/quit" | "/exit" => break,
            "/new" => {
                chat.new_chat()?;
                writeln!(err, "new chat")?;
                continue;
            }
            _ => {}
        }
        // Alone, it takes the system prompt away, as in the full-screen chat.
        if let Some(s) = t.strip_prefix("/system").filter(|s| s.is_empty() || s.starts_with(' ')) {
            chat.set_system(s.trim())?;
            writeln!(err, "system prompt {}", if s.is_empty() { "cleared" } else { "set" })?;
            continue;
        }
        let st = chat.send(t, |p, s| match p {
            Part::Answer => {
                let _ = write!(out, "{}", shown(s, terminals[0]));
                let _ = out.flush();
            }
            Part::Reasoning if show => {
                let _ = write!(err, "{}", shown(s, terminals[1]));
                let _ = err.flush();
            }
            Part::Reasoning => {}
        });
        writeln!(out)?;
        match st {
            Ok(st) => writeln!(err, "[{} tokens, {:.1} tok/s]", st.new_tokens, st.decode_tps())?,
            Err(e) => {
                writeln!(err, "not answered: {}", shown(&e.to_string(), terminals[1]))?;
                failed = failed.and(Err(e));
            }
        }
    }
    failed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_codes_stay_out_of_a_terminal() {
        let text = "a\x1b[2J\x07\u{9b}1mb\r\n\té\x7f";
        assert_eq!(shown(text, true), "a[2J1mb\n\té");
        assert_eq!(shown(text, false), text);
    }
}
