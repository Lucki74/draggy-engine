//! A line on the terminal that says how far a model has loaded.

use crossterm::cursor::MoveToColumn;
use crossterm::queue;
use crossterm::terminal::{Clear, ClearType};
use std::fmt::Arguments;
use std::io::{Stderr, Write};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// A model that loads faster than this shows no line.
const STEP: Duration = Duration::from_millis(100);

pub static STDERR: LazyLock<Screen<Stderr>> = LazyLock::new(|| Screen::new(std::io::stderr()));

/// Where the line is shown. Other lines go through it too, so that they don't end up in the same one.
pub struct Screen<W>(Mutex<State<W>>);

struct State<W> {
    out: W,
    /// The text of the line, if there is one.
    line: String,
}

impl<W: Write> State<W> {
    /// Writing to a terminal that is gone fails, and there is nobody to tell.
    fn show(&mut self, line: String) {
        if !self.line.is_empty() {
            let _ = queue!(self.out, MoveToColumn(0), Clear(ClearType::UntilNewLine));
        }
        let _ = write!(self.out, "{line}").and_then(|()| self.out.flush());
        self.line = line;
    }
}

impl<W: Write + Send> Screen<W> {
    fn new(out: W) -> Screen<W> {
        Screen(Mutex::new(State { out, line: String::new() }))
    }

    fn state(&self) -> MutexGuard<'_, State<W>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Writes a line that stays.
    pub fn say(&self, text: Arguments) {
        let mut state = self.state();
        state.show(String::new());
        let _ = writeln!(state.out, "{text}");
    }

    /// Shows how far `load` is, from 0 to 1 by `share`, until it returns.
    pub fn while_loading<T>(&self, share: impl Fn() -> f64 + Send, load: impl FnOnce() -> T) -> T {
        std::thread::scope(|s| {
            let (loading, ended) = channel::<()>();
            s.spawn(move || {
                while ended.recv_timeout(STEP) == Err(RecvTimeoutError::Timeout) {
                    let (line, mut state) = (with_share("loading the model…", share()), self.state());
                    if line != state.line {
                        state.show(line);
                    }
                }
                self.state().show(String::new());
            });
            let loaded = load();
            drop(loading);
            loaded
        })
    }
}

/// `text` with the share in percent. Once all weights are there it goes without, because some work can still follow.
pub fn with_share(text: &str, share: f64) -> String {
    match (share * 100.0) as u32 {
        percent @ 0..100 => format!("{text} {percent}%"),
        _ => text.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_follows_the_load_and_goes_away() {
        let screen = Screen::new(Vec::new());
        let text = |bytes: &[u8]| String::from_utf8(bytes.to_vec()).unwrap();
        let share = Mutex::new(0.0);
        let until = |shown: &str| {
            let start = std::time::Instant::now();
            while !text(&screen.state().out).ends_with(shown) {
                assert!(start.elapsed() < Duration::from_secs(60), "{:?}", text(&screen.state().out));
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        let loaded = screen.while_loading(
            || *share.lock().unwrap(),
            || {
                until("loading the model… 0%");
                screen.say(format_args!("backend: cpu"));
                until("\u{1b}[1G\u{1b}[Kbackend: cpu\nloading the model… 0%");
                *share.lock().unwrap() = 0.429;
                until("\u{1b}[1G\u{1b}[Kloading the model… 42%");
                *share.lock().unwrap() = 1.0;
                until("\u{1b}[1G\u{1b}[Kloading the model…");
                7
            },
        );
        assert_eq!(loaded, 7);
        until("loading the model…\u{1b}[1G\u{1b}[K");
        let before = screen.state().out.len();
        assert_eq!(screen.while_loading(|| 0.5, || 8), 8);
        assert_eq!(screen.state().out.len(), before, "a quick load shows nothing");
    }
}
