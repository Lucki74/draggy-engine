//! Line-based chat for pipes and terminals without a full-screen UI.

use crate::chat::Chat;
use infer_core::reasoning::Part;
use infer_core::Result;
use std::io::{BufRead, Write};

/// Reads lines from `input`, streams answers to `out` and reasoning to `err` when shown.
pub fn run(chat: &mut Chat, input: impl BufRead, mut out: impl Write, mut err: impl Write) -> Result<()> {
    let show = chat.cfg.show_reasoning;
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
        if let Some(s) = t.strip_prefix("/system ") {
            chat.set_system(s.trim())?;
            writeln!(err, "system prompt set")?;
            continue;
        }
        let st = chat.send(t, |p, s| match p {
            Part::Answer => {
                let _ = write!(out, "{s}");
                let _ = out.flush();
            }
            Part::Reasoning if show => {
                let _ = write!(err, "{s}");
                let _ = err.flush();
            }
            Part::Reasoning => {}
        })?;
        writeln!(out)?;
        writeln!(err, "[{} tokens, {:.1} tok/s]", st.new_tokens, st.decode_tps())?;
    }
    Ok(())
}
