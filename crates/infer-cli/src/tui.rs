//! Keyboard-only terminal chat. Generation runs on a worker thread that owns the
//! `Chat`; the UI thread only draws and handles keys.

use crate::chat::Chat;
use crate::store::{Conversation, StoredMessage};
use crossterm::event::{self, Event as CtEvent, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen};
use crossterm::ExecutableCommand;
use infer_core::config::{Config, KeyMap};
use infer_core::reasoning::Part;
use infer_core::{Code, Error, Result};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, List, ListItem, ListState, Paragraph};
use ratatui::Frame;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::time::Duration;
use unicode_width::UnicodeWidthChar;

pub enum Cmd {
    Send(String),
    New,
    Open(i64),
    List,
    System(String),
    Export(Option<PathBuf>),
    Model(PathBuf),
    Temp(f32),
    Delete,
    Search(String),
    SetThinking(bool),
    Quit,
}

pub enum Ev {
    Reasoning(String),
    Answer(String),
    Done(String),
    Error(String),
    /// A message that got no reply, and why.
    Unanswered {
        text: String,
        why: String,
    },
    Loaded {
        history: Vec<StoredMessage>,
        title: String,
        model: String,
    },
    Chats(Vec<Conversation>),
    Info(String),
}

/// `path` is the file of the model that `chat` has.
fn worker(mut chat: Chat, mut path: PathBuf, rx: Receiver<Cmd>, tx: Sender<Ev>) {
    loaded(&chat, &tx);
    while let Ok(cmd) = rx.recv() {
        if matches!(cmd, Cmd::Quit) {
            break;
        }
        // It takes the chat apart, which `obey` can't.
        if let Cmd::Model(next) = cmd {
            match chat.switch_model(&path, &next, crate::load_model) {
                Ok((back, switched)) => {
                    chat = back;
                    match switched {
                        Ok(()) => {
                            path = next;
                            loaded(&chat, &tx);
                        }
                        Err(e) => {
                            let _ = tx.send(Ev::Error(e.to_string()));
                        }
                    }
                }
                Err(e) => {
                    let _ = tx.send(Ev::Error(format!("{e}. The old model did not load again, so restart the chat")));
                    break;
                }
            }
            continue;
        }
        if let Err(e) = obey(&mut chat, cmd, &tx) {
            let _ = tx.send(Ev::Error(e.to_string()));
        }
    }
}

/// Sends the screen the open chat as it is stored.
fn loaded(chat: &Chat, tx: &Sender<Ev>) {
    let title = chat.stored().and_then(|id| chat.store.conversation(id).ok().flatten()).map(|x| x.title).unwrap_or_default();
    let _ = tx.send(Ev::Loaded { history: chat.history().unwrap_or_default(), title, model: chat.model_name.clone() });
}

/// Carries out one command on the worker thread.
fn obey(chat: &mut Chat, cmd: Cmd, tx: &Sender<Ev>) -> Result<()> {
    let tell = |ev| {
        let _ = tx.send(ev);
    };
    match cmd {
        // The worker sees to these two.
        Cmd::Quit | Cmd::Model(_) => {}
        Cmd::Send(text) => {
            let r = chat.send(&text, |p, s| {
                tell(match p {
                    Part::Reasoning => Ev::Reasoning(s.to_string()),
                    Part::Answer => Ev::Answer(s.to_string()),
                });
            });
            tell(match r {
                Ok(st) => Ev::Done(format!(
                    "{} tokens, {:.1} tok/s, prompt {:.0} tok/s ({:?})",
                    st.new_tokens,
                    st.decode_tps(),
                    st.prefill_tps(),
                    st.stop
                )),
                Err(e) => Ev::Unanswered { text, why: e.to_string() },
            });
            // reload so the stored copy (trimmed text) is what the screen shows
            loaded(chat, tx);
        }
        Cmd::New => {
            chat.new_chat();
            loaded(chat, tx);
        }
        Cmd::Open(id) => {
            chat.open(id)?;
            loaded(chat, tx);
        }
        Cmd::List => tell(Ev::Chats(chat.store.conversations()?)),
        Cmd::Search(q) => tell(Ev::Chats(chat.store.search(&q)?)),
        Cmd::System(s) => {
            chat.set_system(&s)?;
            tell(Ev::Info(if s.is_empty() { "system prompt cleared".into() } else { "system prompt set".into() }));
        }
        Cmd::Temp(t) => {
            chat.cfg.temperature = t;
            tell(Ev::Info(format!("temperature {t}")));
        }
        Cmd::Delete => {
            if let Some(id) = chat.stored() {
                chat.store.delete_conversation(id)?;
            }
            chat.new_chat();
            tell(Ev::Info("chat deleted".into()));
            loaded(chat, tx);
        }
        Cmd::SetThinking(b) => chat.cfg.thinking = b,
        Cmd::Export(path) => {
            let id = chat.stored().ok_or_else(|| Error::new(Code::NotFound, "this chat has no messages yet"))?;
            let md = chat.store.export_markdown(id)?;
            let p = path.unwrap_or_else(|| infer_core::config::data_dir().join(format!("chat-{id}.md")));
            std::fs::write(&p, md).map_err(Error::from)?;
            tell(Ev::Info(format!("saved {}", p.display())));
        }
    }
    Ok(())
}

/// True when `key` is the shortcut written as `spec`, such as `ctrl-r`, `alt-x` or `f2`.
pub fn key_is(key: &KeyEvent, spec: &str) -> bool {
    let spec = spec.to_ascii_lowercase();
    let mut mods = KeyModifiers::NONE;
    let mut code = None;
    for part in spec.split('-') {
        match part {
            "ctrl" | "control" => mods |= KeyModifiers::CONTROL,
            "alt" => mods |= KeyModifiers::ALT,
            "shift" => mods |= KeyModifiers::SHIFT,
            "esc" => code = Some(KeyCode::Esc),
            "enter" => code = Some(KeyCode::Enter),
            "tab" => code = Some(KeyCode::Tab),
            f if f.len() > 1 && f.starts_with('f') && f[1..].parse::<u8>().is_ok() => code = Some(KeyCode::F(f[1..].parse().unwrap_or(1))),
            c if c.chars().count() == 1 => code = c.chars().next().map(KeyCode::Char),
            _ => return false,
        }
    }
    let Some(code) = code else { return false };
    let got = match key.code {
        KeyCode::Char(c) => KeyCode::Char(c.to_ascii_lowercase()),
        other => other,
    };
    got == code && key.modifiers.difference(KeyModifiers::SHIFT) == mods.difference(KeyModifiers::SHIFT)
}

/// Whether a key writes its character. Windows reports AltGr, which many keyboards need for `@` or `{`, as Ctrl and Alt.
fn typed(c: char, mods: KeyModifiers) -> bool {
    let (ctrl, alt) = (mods.contains(KeyModifiers::CONTROL), mods.contains(KeyModifiers::ALT));
    !ctrl && !alt || cfg!(windows) && ctrl && alt && !c.is_ascii_alphanumeric()
}

#[derive(PartialEq)]
enum Mode {
    Chat,
    Picker,
    Palette,
}

struct App {
    tx: Sender<Cmd>,
    cancel: Arc<AtomicBool>,
    keys: KeyMap,
    history: Vec<StoredMessage>,
    pending_user: Option<String>,
    live_reasoning: String,
    live_answer: String,
    busy: bool,
    show_reasoning: bool,
    thinking: bool,
    high_contrast: bool,
    input: Vec<char>,
    cursor: usize,
    scroll_up: usize,
    status: String,
    /// Another model is on its way.
    loading: bool,
    title: String,
    model: String,
    mode: Mode,
    chats: Vec<Conversation>,
    list: ListState,
    filter: String,
    quit: bool,
}

/// What a shortcut, a slash command or the palette can ask for.
#[derive(Clone, Copy)]
enum Action {
    New,
    Chats,
    Reasoning,
    Thinking,
    Export,
    System,
    Help,
    Quit,
}

struct PaletteEntry {
    name: &'static str,
    about: &'static str,
    action: Action,
}

const fn entry(name: &'static str, about: &'static str, action: Action) -> PaletteEntry {
    PaletteEntry { name, about, action }
}

const PALETTE: &[PaletteEntry] = &[
    entry("new", "Start a new chat", Action::New),
    entry("chats", "Open a saved chat", Action::Chats),
    entry("reasoning", "Show or hide the model's reasoning", Action::Reasoning),
    entry("thinking", "Turn model thinking on or off", Action::Thinking),
    entry("export", "Save this chat as Markdown", Action::Export),
    entry("system", "Clear the system prompt", Action::System),
    entry("help", "List shortcuts and commands", Action::Help),
    entry("quit", "Leave", Action::Quit),
];

const STILL_ANSWERING: &str = "still answering, press Esc to stop";
// Esc can't stop this one.
const STILL_LOADING: &str = "still loading the model";
const ENDED: &str = "the chat has stopped, so quit and start it again";

impl App {
    fn new(tx: Sender<Cmd>, cancel: Arc<AtomicBool>, cfg: &Config) -> App {
        App {
            tx,
            cancel,
            keys: cfg.keys.clone(),
            history: Vec::new(),
            pending_user: None,
            live_reasoning: String::new(),
            live_answer: String::new(),
            busy: false,
            show_reasoning: cfg.show_reasoning,
            thinking: cfg.thinking,
            high_contrast: cfg.high_contrast,
            input: Vec::new(),
            cursor: 0,
            scroll_up: 0,
            status: format!(
                "{} new  {} chats  {} palette  {} quit",
                cfg.keys.new_chat, cfg.keys.chat_picker, cfg.keys.palette, cfg.keys.quit
            ),
            loading: false,
            title: String::new(),
            model: String::new(),
            mode: Mode::Chat,
            chats: Vec::new(),
            list: ListState::default(),
            filter: String::new(),
            quit: false,
        }
    }

    fn dim(&self) -> Style {
        if self.high_contrast {
            Style::default().fg(Color::White)
        } else {
            Style::default().fg(Color::DarkGray)
        }
    }

    /// The worker ends when no model loads any more, or when it crashes.
    fn ask(&mut self, cmd: Cmd) {
        if self.tx.send(cmd).is_err() {
            self.ended();
        }
    }

    fn ended(&mut self) {
        self.loading = false;
        match self.pending_user.take() {
            Some(text) => self.on_event(Ev::Unanswered { text, why: ENDED.into() }),
            None => self.on_event(Ev::Error(ENDED.into())),
        }
    }

    fn send_text(&mut self, text: String) {
        let t = text.trim().to_string();
        if t.is_empty() {
            return;
        }
        if let Some(cmd) = t.strip_prefix('/') {
            self.slash(cmd);
            return;
        }
        if self.busy {
            self.status = self.why_busy().into();
            return;
        }
        self.pending_user = Some(t.clone());
        self.live_reasoning.clear();
        self.live_answer.clear();
        self.busy = true;
        self.scroll_up = 0;
        self.status = "thinking…".into();
        self.cancel.store(false, Ordering::Relaxed);
        self.ask(Cmd::Send(t));
    }

    /// The status, with the share of the model that is there while one loads.
    fn shown_status(&self, share: f64) -> String {
        if self.loading {
            crate::progress::with_share(&self.status, share)
        } else {
            self.status.clone()
        }
    }

    fn why_busy(&self) -> &'static str {
        match self.pending_user {
            Some(_) => STILL_ANSWERING,
            None => STILL_LOADING,
        }
    }

    fn slash(&mut self, cmd: &str) {
        let (name, arg) = cmd.split_once(' ').map(|(a, b)| (a, b.trim())).unwrap_or((cmd, ""));
        match name {
            "new" | "clear" => self.run_action(Action::New),
            "chats" => self.run_action(Action::Chats),
            "reasoning" => self.run_action(Action::Reasoning),
            "thinking" => self.run_action(Action::Thinking),
            "help" => self.run_action(Action::Help),
            "quit" | "exit" => self.run_action(Action::Quit),
            "delete" => {
                if self.busy {
                    self.status = self.why_busy().into();
                } else {
                    self.ask(Cmd::Delete);
                }
            }
            "search" if !arg.is_empty() => {
                self.filter.clear();
                self.ask(Cmd::Search(arg.to_string()));
            }
            "system" => {
                self.ask(Cmd::System(arg.to_string()));
            }
            "export" => {
                self.ask(Cmd::Export(if arg.is_empty() { None } else { Some(PathBuf::from(arg)) }));
            }
            "model" if !arg.is_empty() => {
                if self.busy {
                    self.status = self.why_busy().into();
                    return;
                }
                // Nothing else may start until the model is there, or its reply would be taken for over.
                self.busy = true;
                self.loading = true;
                self.status = "loading model…".into();
                self.ask(Cmd::Model(PathBuf::from(arg)));
            }
            "temp" => match arg.parse::<f32>() {
                Ok(t) if (0.0..=5.0).contains(&t) => {
                    self.ask(Cmd::Temp(t));
                }
                _ => self.status = "usage: /temp 0.0 to 5.0".into(),
            },
            _ => self.status = "commands: /new /chats /search /delete /system /temp /model /export /reasoning /thinking /help /quit".into(),
        }
    }

    fn run_action(&mut self, action: Action) {
        match action {
            Action::New => {
                if self.busy {
                    self.status = self.why_busy().into();
                } else {
                    self.ask(Cmd::New);
                }
            }
            Action::Chats => {
                self.filter.clear();
                self.ask(Cmd::List);
            }
            Action::Reasoning => {
                self.show_reasoning = !self.show_reasoning;
                self.status = if self.show_reasoning { "reasoning shown".into() } else { "reasoning hidden".into() };
            }
            Action::Thinking => {
                self.thinking = !self.thinking;
                self.ask(Cmd::SetThinking(self.thinking));
                self.status = if self.thinking { "thinking on".into() } else { "thinking off".into() };
            }
            Action::Export => {
                self.ask(Cmd::Export(None));
            }
            Action::System => {
                self.ask(Cmd::System(String::new()));
            }
            Action::Help => {
                self.status = format!(
                    "{} reasoning  {} thinking  {} new  {} chats  {} palette  {} quit  Esc stop  PgUp/PgDn scroll  Alt+Enter newline",
                    self.keys.toggle_reasoning,
                    self.keys.toggle_thinking,
                    self.keys.new_chat,
                    self.keys.chat_picker,
                    self.keys.palette,
                    self.keys.quit
                )
            }
            Action::Quit => self.quit = true,
        }
    }

    fn on_event(&mut self, ev: Ev) {
        match ev {
            Ev::Reasoning(s) => self.live_reasoning.push_str(&s),
            Ev::Answer(s) => {
                self.status = "answering…".into();
                self.live_answer.push_str(&s)
            }
            Ev::Done(s) => {
                self.busy = false;
                self.status = s;
            }
            Ev::Error(s) => {
                self.busy = false;
                self.loading = false;
                self.status = s;
            }
            Ev::Unanswered { text, why } => {
                self.busy = false;
                self.status = why;
                // Back to the input line, before what was typed since.
                let since = !self.input.is_empty();
                let text: Vec<char> = text.chars().chain(since.then_some('\n')).collect();
                self.cursor += text.len();
                self.input.splice(..0, text);
            }
            Ev::Loaded { history, title, model } => {
                self.history = history;
                self.title = title;
                self.model = model;
                self.pending_user = None;
                self.live_answer.clear();
                self.live_reasoning.clear();
                self.busy = false;
                if std::mem::take(&mut self.loading) {
                    self.status = "model loaded".into();
                }
                self.scroll_up = 0;
            }
            Ev::Chats(v) => {
                self.chats = v;
                self.list.select(Some(0));
                self.mode = Mode::Picker;
            }
            Ev::Info(s) => self.status = s,
        }
    }

    fn visible_chats(&self) -> Vec<&Conversation> {
        let f = self.filter.to_lowercase();
        self.chats.iter().filter(|c| f.is_empty() || c.title.to_lowercase().contains(&f)).collect()
    }

    fn visible_actions(&self) -> Vec<&'static PaletteEntry> {
        let f = self.filter.to_lowercase();
        PALETTE.iter().filter(|e| f.is_empty() || e.name.contains(&f) || e.about.to_lowercase().contains(&f)).collect()
    }

    fn on_key(&mut self, key: KeyEvent) {
        if key.kind != KeyEventKind::Press {
            return;
        }
        if key_is(&key, &self.keys.quit) {
            self.quit = true;
            return;
        }
        match self.mode {
            Mode::Picker | Mode::Palette => self.on_menu_key(key),
            Mode::Chat => self.on_chat_key(key),
        }
    }

    fn on_menu_key(&mut self, key: KeyEvent) {
        let n = if self.mode == Mode::Picker { self.visible_chats().len() } else { self.visible_actions().len() };
        match key.code {
            KeyCode::Esc => {
                self.mode = Mode::Chat;
                self.filter.clear();
            }
            KeyCode::Up => {
                let i = self.list.selected().unwrap_or(0);
                self.list.select(Some(i.saturating_sub(1)));
            }
            KeyCode::Down => {
                let i = self.list.selected().unwrap_or(0);
                self.list.select(Some((i + 1).min(n.saturating_sub(1))));
            }
            KeyCode::Backspace => {
                self.filter.pop();
                self.list.select(Some(0));
            }
            KeyCode::Enter => {
                let i = self.list.selected().unwrap_or(0);
                if self.mode == Mode::Picker {
                    if let Some(id) = self.visible_chats().get(i).map(|c| c.id) {
                        if self.busy {
                            self.status = self.why_busy().into();
                        } else {
                            self.ask(Cmd::Open(id));
                        }
                    }
                    self.mode = Mode::Chat;
                } else {
                    let act = self.visible_actions().get(i).map(|e| e.action);
                    self.mode = Mode::Chat;
                    if let Some(a) = act {
                        self.run_action(a);
                    }
                }
                self.filter.clear();
            }
            KeyCode::Char(c) if typed(c, key.modifiers) => {
                self.filter.push(c);
                self.list.select(Some(0));
            }
            _ => {}
        }
    }

    fn on_chat_key(&mut self, key: KeyEvent) {
        let k = &self.keys;
        let shortcuts = [
            (&k.toggle_reasoning, Action::Reasoning),
            (&k.toggle_thinking, Action::Thinking),
            (&k.new_chat, Action::New),
            (&k.chat_picker, Action::Chats),
        ];
        let pressed = shortcuts.into_iter().find(|(spec, _)| key_is(&key, spec)).map(|(_, action)| action);
        if let Some(action) = pressed {
            return self.run_action(action);
        }
        if key_is(&key, &self.keys.palette) {
            self.filter.clear();
            self.list.select(Some(0));
            self.mode = Mode::Palette;
            return;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => {
                // Only a reply can be stopped.
                if self.busy && self.pending_user.is_some() {
                    self.cancel.store(true, Ordering::Relaxed);
                    self.status = "stopping…".into();
                }
            }
            KeyCode::Enter if key.modifiers.intersects(KeyModifiers::ALT | KeyModifiers::SHIFT) => self.insert('\n'),
            KeyCode::Char('j') if ctrl => self.insert('\n'),
            KeyCode::Enter => {
                let text: String = self.input.iter().collect();
                // A message has to wait for the reply, so it stays in the input line. Commands don't.
                if self.busy && !text.trim().is_empty() && !text.trim_start().starts_with('/') {
                    self.status = self.why_busy().into();
                    return;
                }
                self.input.clear();
                self.cursor = 0;
                self.send_text(text);
            }
            KeyCode::PageUp => self.scroll_up += 10,
            KeyCode::PageDown => self.scroll_up = self.scroll_up.saturating_sub(10),
            KeyCode::Up if ctrl => self.scroll_up += 1,
            KeyCode::Down if ctrl => self.scroll_up = self.scroll_up.saturating_sub(1),
            KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Right => self.cursor = (self.cursor + 1).min(self.input.len()),
            KeyCode::Home => self.cursor = 0,
            KeyCode::End => self.cursor = self.input.len(),
            KeyCode::Backspace => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                    self.input.remove(self.cursor);
                }
            }
            KeyCode::Delete => {
                if self.cursor < self.input.len() {
                    self.input.remove(self.cursor);
                }
            }
            KeyCode::Char('u') if ctrl => {
                self.input.drain(..self.cursor);
                self.cursor = 0;
            }
            KeyCode::Char('w') if ctrl => {
                let mut i = self.cursor;
                while i > 0 && self.input[i - 1].is_whitespace() {
                    i -= 1;
                }
                while i > 0 && !self.input[i - 1].is_whitespace() {
                    i -= 1;
                }
                self.input.drain(i..self.cursor);
                self.cursor = i;
            }
            KeyCode::Char(c) if typed(c, key.modifiers) => self.insert(c),
            _ => {}
        }
    }

    fn insert(&mut self, c: char) {
        self.input.insert(self.cursor, c);
        self.cursor += 1;
    }
}

type Seg = (char, Style);

/// Greedy wrap of styled characters to `width` columns, preferring to break after a space.
fn wrap(chars: &[Seg], width: usize, indent: usize) -> Vec<Line<'static>> {
    let width = width.max(8);
    let mut rows: Vec<Vec<Seg>> = Vec::new();
    let mut row: Vec<Seg> = Vec::new();
    let mut w = 0;
    // A terminal leaves tabs out, which would take the indentation of code with them.
    let spaced = chars.iter().flat_map(|&(c, st)| match c {
        '\t' => vec![(' ', st); 4],
        c => vec![(c, st)],
    });
    for (c, st) in spaced {
        if c == '\n' {
            rows.push(std::mem::take(&mut row));
            w = 0;
            continue;
        }
        let cw = UnicodeWidthChar::width(c).unwrap_or(0);
        if w + cw > width {
            if let Some(sp) = row.iter().rposition(|(x, _)| *x == ' ').filter(|&i| i > 0) {
                let rest = row.split_off(sp + 1);
                rows.push(std::mem::take(&mut row));
                row = rest;
                w = row.iter().map(|(x, _)| UnicodeWidthChar::width(*x).unwrap_or(0)).sum();
            } else {
                rows.push(std::mem::take(&mut row));
                w = 0;
            }
            if indent > 0 {
                let pad = vec![(' ', Style::default()); indent];
                w += indent;
                let mut p = pad;
                p.extend(std::mem::take(&mut row));
                row = p;
            }
        }
        row.push((c, st));
        w += cw;
    }
    rows.push(row);
    rows.into_iter().map(to_line).collect()
}

fn to_line(row: Vec<Seg>) -> Line<'static> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut cur = String::new();
    let mut cur_style = None;
    for (c, st) in row {
        if cur_style != Some(st) && !cur.is_empty() {
            spans.push(Span::styled(std::mem::take(&mut cur), cur_style.unwrap_or_default()));
        }
        cur_style = Some(st);
        cur.push(c);
    }
    if !cur.is_empty() {
        spans.push(Span::styled(cur, cur_style.unwrap_or_default()));
    }
    Line::from(spans)
}

/// Styles Markdown lightly: headings, bold, inline code and fenced code blocks.
fn markdown(text: &str, base: Style) -> Vec<Seg> {
    let mut out: Vec<Seg> = Vec::new();
    let mut fenced = false;
    let code = Style::default().fg(Color::Green);
    for (n, line) in text.split('\n').enumerate() {
        if n > 0 {
            out.push(('\n', base));
        }
        if line.trim_start().starts_with("```") {
            fenced = !fenced;
            out.extend(line.chars().map(|c| (c, Style::default().fg(Color::DarkGray))));
            continue;
        }
        if fenced {
            out.extend(line.chars().map(|c| (c, code)));
            continue;
        }
        let (line, head) = match line.trim_start_matches('#') {
            rest if rest.len() < line.len() && rest.starts_with(' ') => (rest.trim_start(), true),
            _ => (line, false),
        };
        let line_style = if head { base.add_modifier(Modifier::BOLD) } else { base };
        let cs: Vec<char> = line.chars().collect();
        let (mut i, mut bold, mut tick) = (0, false, false);
        while i < cs.len() {
            if !tick && cs[i] == '*' && cs.get(i + 1) == Some(&'*') {
                bold = !bold;
                i += 2;
                continue;
            }
            if cs[i] == '`' {
                tick = !tick;
                i += 1;
                continue;
            }
            let st = if tick {
                code
            } else if bold {
                line_style.add_modifier(Modifier::BOLD)
            } else {
                line_style
            };
            out.push((cs[i], st));
            i += 1;
        }
    }
    out
}

fn build_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let you = Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD);
    let bot = Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD);
    let dim = app.dim().add_modifier(Modifier::ITALIC);
    let push_msg = |role: &str, reasoning: &str, content: &str, stats: Option<String>, lines: &mut Vec<Line<'static>>| {
        let is_user = role == "user";
        lines.push(Line::styled(if is_user { "you" } else { "model" }, if is_user { you } else { bot }));
        if !reasoning.is_empty() {
            if app.show_reasoning {
                let chars: Vec<Seg> = reasoning.chars().map(|c| (c, dim)).collect();
                lines.extend(wrap(&chars, width.saturating_sub(2), 2));
            } else {
                lines.push(Line::styled(format!("thinking… ({} to show)", app.keys.toggle_reasoning), dim));
            }
        }
        if !content.is_empty() {
            lines.extend(wrap(&markdown(content, Style::default()), width, 0));
        }
        if let Some(s) = stats {
            lines.push(Line::styled(s, app.dim()));
        }
        lines.push(Line::raw(""));
    };
    for m in &app.history {
        let stats = (m.role == "assistant" && m.tokens > 0).then(|| format!("{} tokens, {:.1} tok/s", m.tokens, m.tokens_per_second));
        push_msg(&m.role, &m.reasoning, &m.content, stats, &mut lines);
    }
    if let Some(u) = &app.pending_user {
        push_msg("user", "", u, None, &mut lines);
    }
    if app.busy && app.pending_user.is_some() {
        push_msg("assistant", app.live_reasoning.trim(), &app.live_answer, None, &mut lines);
    }
    if lines.is_empty() {
        lines.push(Line::styled("Type a message and press Enter. Ctrl+P opens the command palette.", app.dim()));
    }
    lines
}

fn wrap_input(app: &App, width: usize) -> (Vec<Line<'static>>, (u16, u16)) {
    let plain = Style::default();
    let mut rows: Vec<Vec<char>> = vec![Vec::new()];
    let (mut cx, mut cy) = (0usize, 0usize);
    let mut w = 0usize;
    for (i, &c) in app.input.iter().enumerate() {
        if i == app.cursor {
            cx = w;
            cy = rows.len() - 1;
        }
        if c == '\n' {
            rows.push(Vec::new());
            w = 0;
            continue;
        }
        let cw = UnicodeWidthChar::width(c).unwrap_or(0);
        if w + cw > width {
            rows.push(Vec::new());
            w = 0;
            if i == app.cursor {
                cx = 0;
                cy = rows.len() - 1;
            }
        }
        if let Some(r) = rows.last_mut() {
            r.push(c);
        }
        w += cw;
    }
    if app.cursor >= app.input.len() {
        cx = w;
        cy = rows.len() - 1;
    }
    // Behind a full row the cursor belongs on the next one, not on the border.
    if width > 0 && cx >= width {
        (cx, cy) = (0, cy + 1);
        if cy == rows.len() {
            rows.push(Vec::new());
        }
    }
    let lines = rows.into_iter().map(|r| Line::styled(r.into_iter().collect::<String>(), plain)).collect();
    (lines, (cx as u16, cy as u16))
}

fn draw(f: &mut Frame, app: &mut App) {
    let area = f.area();
    let inner_w = area.width.saturating_sub(2) as usize;
    let (input_lines, (cx, cy)) = wrap_input(app, inner_w.max(1));
    let input_h = (input_lines.len() as u16).clamp(1, 6) + 2;
    let [head, body, input, foot] =
        Layout::vertical([Constraint::Length(1), Constraint::Min(3), Constraint::Length(input_h), Constraint::Length(1)]).areas(area);

    let title = if app.title.is_empty() { "new chat" } else { &app.title };
    f.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(" draggy-engine ", Style::default().add_modifier(Modifier::REVERSED)),
            Span::raw(format!(" {title}  ·  {}", app.model)),
        ])),
        head,
    );

    let lines = build_lines(app, body.width.saturating_sub(1) as usize);
    let h = body.height as usize;
    let max_scroll = lines.len().saturating_sub(h);
    app.scroll_up = app.scroll_up.min(max_scroll);
    let top = max_scroll - app.scroll_up;
    f.render_widget(Paragraph::new(lines[top..(top + h).min(lines.len())].to_vec()), body);

    let blk = Block::default().borders(Borders::ALL).border_style(if app.busy { app.dim() } else { Style::default().fg(Color::Cyan) });
    let scroll_rows = input_lines.len().saturating_sub(input_h as usize - 2) as u16;
    let skip = (cy + 1).saturating_sub(input_h - 2).min(scroll_rows);
    f.render_widget(Paragraph::new(input_lines).block(blk).scroll((skip, 0)), input);
    if app.mode == Mode::Chat {
        f.set_cursor_position((input.x + 1 + cx, input.y + 1 + cy - skip));
    }

    let flags =
        format!("reasoning {}  thinking {}", if app.show_reasoning { "shown" } else { "hidden" }, if app.thinking { "on" } else { "off" });
    f.render_widget(
        Paragraph::new(Line::styled(format!(" {}  |  {}", app.shown_status(infer_core::loading::share()), flags), app.dim())),
        foot,
    );

    if app.mode != Mode::Chat {
        let popup = centered(area, 60, 14);
        f.render_widget(Clear, popup);
        let (title, items): (&str, Vec<ListItem>) = if app.mode == Mode::Picker {
            let v = app.visible_chats();
            (
                "Chats (type to filter, Enter opens, Esc closes)",
                v.iter().map(|c| ListItem::new(if c.title.is_empty() { "Untitled".to_string() } else { c.title.clone() })).collect(),
            )
        } else {
            let v = app.visible_actions();
            ("Commands (type to filter)", v.iter().map(|e| ListItem::new(format!("{:<10} {}", e.name, e.about))).collect())
        };
        let block = Block::default().borders(Borders::ALL).title(format!("{title}  > {}", app.filter));
        f.render_stateful_widget(
            List::new(items).block(block).highlight_style(Style::default().add_modifier(Modifier::REVERSED)),
            popup,
            &mut app.list,
        );
    }
}

fn centered(area: Rect, w: u16, h: u16) -> Rect {
    let w = w.min(area.width);
    let h = h.min(area.height);
    Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height - h) / 2, width: w, height: h }
}

struct Restore;
impl Drop for Restore {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = std::io::stdout().execute(LeaveAlternateScreen);
    }
}

pub fn run(chat: Chat, path: PathBuf) -> Result<()> {
    let cfg = chat.cfg.clone();
    let cancel = chat.cancel_flag();
    let (ctx, crx) = channel();
    let (etx, erx) = channel();
    let handle = std::thread::spawn(move || worker(chat, path, crx, etx));
    let mut app = App::new(ctx, cancel, &cfg);
    enable_raw_mode()?;
    std::io::stdout().execute(EnterAlternateScreen)?;
    let _restore = Restore;
    let mut term = ratatui::Terminal::new(ratatui::backend::CrosstermBackend::new(std::io::stdout()))?;
    while !app.quit {
        loop {
            let ev = match erx.try_recv() {
                Ok(ev) => ev,
                Err(TryRecvError::Disconnected) if app.busy => {
                    // A crash writes to stderr, over the screen.
                    term.clear()?;
                    app.ended();
                    break;
                }
                Err(_) => break,
            };
            // Loading a model writes to stderr, over the screen. Draw all of it again.
            if matches!(&ev, Ev::Loaded { model, .. } if *model != app.model) || matches!(ev, Ev::Error(_)) {
                term.clear()?;
            }
            app.on_event(ev);
        }
        term.draw(|f| draw(f, &mut app))?;
        if event::poll(Duration::from_millis(40))? {
            if let CtEvent::Key(k) = event::read()? {
                app.on_key(k);
            }
        }
    }
    app.cancel.store(true, Ordering::Relaxed);
    let _ = app.tx.send(Cmd::Quit);
    let _ = handle.join();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(code: KeyCode, mods: KeyModifiers) -> KeyEvent {
        KeyEvent::new(code, mods)
    }

    #[test]
    fn shortcut_specs_match() {
        assert!(key_is(&key(KeyCode::Char('r'), KeyModifiers::CONTROL), "ctrl-r"));
        assert!(key_is(&key(KeyCode::Char('R'), KeyModifiers::CONTROL | KeyModifiers::SHIFT), "ctrl-r"));
        assert!(!key_is(&key(KeyCode::Char('r'), KeyModifiers::NONE), "ctrl-r"));
        assert!(!key_is(&key(KeyCode::Char('r'), KeyModifiers::CONTROL | KeyModifiers::ALT), "ctrl-r"));
        assert!(key_is(&key(KeyCode::F(2), KeyModifiers::NONE), "f2"));
        assert!(key_is(&key(KeyCode::Esc, KeyModifiers::NONE), "esc"));
        assert!(!key_is(&key(KeyCode::Char('x'), KeyModifiers::NONE), "bogus-combo"));
    }

    #[test]
    fn altgr_characters_are_typed() {
        let altgr = KeyModifiers::CONTROL | KeyModifiers::ALT;
        let mut a = app(channel().0);
        for c in ['@', '{', '€', 'q'] {
            a.on_key(key(KeyCode::Char(c), altgr));
        }
        assert_eq!(a.input.iter().collect::<String>(), if cfg!(windows) { "@{€" } else { "" });
    }

    #[test]
    fn wrapping_respects_width_and_breaks_at_spaces() {
        let chars: Vec<Seg> = "hello wonderful world".chars().map(|c| (c, Style::default())).collect();
        let lines = wrap(&chars, 10, 0);
        let text: Vec<String> = lines.iter().map(|l| l.spans.iter().map(|s| s.content.to_string()).collect()).collect();
        assert!(text.iter().all(|l| UnicodeWidthChar::width('a').unwrap() * l.chars().count() <= 10));
        assert_eq!(text.join("").replace(' ', ""), "hellowonderfulworld");
        assert!(text[0].starts_with("hello"));
    }

    #[test]
    fn tabs_keep_code_indented() {
        let lines = wrap(&markdown("```\n\tx\n```", Style::default()), 20, 0);
        let row: String = lines[1].spans.iter().map(|s| s.content.to_string()).collect();
        assert_eq!(row, "    x");
    }

    #[test]
    fn markdown_styles_code_and_bold() {
        let segs = markdown("**hi** `x`\n```\ncode\n```", Style::default());
        let plain: String = segs.iter().map(|(c, _)| *c).collect();
        assert_eq!(plain, "hi x\n```\ncode\n```");
        assert!(segs[0].1.add_modifier.contains(Modifier::BOLD));
    }

    fn app(tx: Sender<Cmd>) -> App {
        App::new(tx, Arc::new(AtomicBool::new(false)), &Config::default())
    }

    #[test]
    fn nothing_is_sent_while_a_model_loads() {
        let (tx, commands) = channel();
        let mut app = app(tx);
        app.send_text("/model other.gguf".into());
        assert!(matches!(commands.try_recv(), Ok(Cmd::Model(_))) && app.busy);
        assert_eq!(app.shown_status(0.429), "loading model… 42%");
        app.send_text("hello".into());
        app.send_text("/model third.gguf".into());
        assert_eq!(app.shown_status(0.5), format!("{STILL_LOADING} 50%"));
        assert!(commands.try_recv().is_err() && app.status == STILL_LOADING);
        app.on_event(Ev::Loaded { history: Vec::new(), title: String::new(), model: "other".into() });
        assert!(!app.busy);
        assert_eq!(app.shown_status(0.5), "model loaded");
        app.send_text("/model third.gguf".into());
        app.on_event(Ev::Error("no such file".into()));
        assert_eq!(app.shown_status(0.5), "no such file");
    }

    #[test]
    fn a_message_without_a_reply_comes_back_to_the_input() {
        let mut model = Arc::into_inner(crate::chat::tests::model("none", "")).unwrap();
        model.template = None;
        let chat = Chat::new(Arc::new(model), crate::store::Store::memory().unwrap(), Default::default());
        let ((tx, commands), (events, seen)) = (channel(), channel());
        let mut app = app(tx);
        app.send_text("hello".into());
        app.input = "more".chars().collect();
        app.cursor = 2;
        app.tx.send(Cmd::Quit).unwrap();
        worker(chat, PathBuf::new(), commands, events);
        seen.iter().for_each(|ev| app.on_event(ev));
        assert_eq!((app.input.iter().collect::<String>(), app.cursor), ("hello\nmore".to_string(), 8));
        assert!(!app.busy && app.history.is_empty() && app.status.contains("no chat template"), "{}", app.status);
    }

    #[test]
    fn enter_during_a_reply_keeps_the_message() {
        let (tx, commands) = channel();
        let mut app = app(tx);
        app.busy = true;
        app.pending_user = Some("hello".into());
        app.input = "next".chars().collect();
        app.cursor = 2;
        app.on_key(key(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!((app.input.iter().collect::<String>(), app.cursor, app.status.as_str()), ("next".into(), 2, STILL_ANSWERING));
        assert!(commands.try_recv().is_err());
    }

    #[test]
    fn a_chat_from_the_list_waits_for_the_reply() {
        let (tx, commands) = channel();
        let mut app = app(tx);
        app.on_event(Ev::Chats(vec![Conversation { id: 7, title: "one".into(), model: "".into(), system: "".into(), updated: 0 }]));
        app.busy = true;
        for (asked, why) in [(None, STILL_LOADING), (Some("hello"), STILL_ANSWERING)] {
            app.pending_user = asked.map(String::from);
            for text in ["", "/delete", "next"] {
                app.mode = if text.is_empty() { Mode::Picker } else { Mode::Chat };
                app.input = text.chars().collect();
                app.status.clear();
                app.on_key(key(KeyCode::Enter, KeyModifiers::NONE));
                assert_eq!(app.status, why, "{text}");
            }
        }
        assert!(commands.try_recv().is_err());
        (app.busy, app.mode) = (false, Mode::Picker);
        app.on_key(key(KeyCode::Enter, KeyModifiers::NONE));
        assert!(matches!(commands.try_recv(), Ok(Cmd::Open(7))));
    }

    #[test]
    fn nobody_waits_for_a_worker_that_has_ended() {
        let mut app = app(channel().0);
        app.send_text("hello".into());
        assert_eq!((app.input.iter().collect::<String>(), app.status.as_str()), ("hello".into(), ENDED));
        assert!(!app.busy && app.pending_user.is_none());
        app.send_text("/model other.gguf".into());
        assert!(!app.busy && !app.loading && app.status == ENDED);
    }

    #[test]
    fn slash_commands_and_the_palette_run_the_same_actions() {
        let (tx, commands) = channel();
        let mut app = app(tx);
        app.send_text("/reasoning".into());
        assert!(app.show_reasoning);
        app.mode = Mode::Palette;
        app.filter = "reasoning".into();
        app.list.select(Some(0));
        app.on_key(key(KeyCode::Enter, KeyModifiers::NONE));
        assert!(!app.show_reasoning && app.mode == Mode::Chat);
        app.busy = true;
        app.pending_user = Some("hello".into());
        app.send_text("/clear".into());
        assert_eq!(app.status, STILL_ANSWERING);
        assert!(commands.try_recv().is_err());
        app.send_text("/exit".into());
        assert!(app.quit);
    }

    #[test]
    fn the_cursor_stays_inside_a_full_row() {
        let (tx, _rx) = channel();
        let mut app = app(tx);
        for (text, cursor, at) in [("ab漢字", 4, (0, 1)), ("abcdef\ng", 6, (0, 1)), ("abc", 3, (3, 0))] {
            app.input = text.chars().collect();
            app.cursor = cursor;
            let (rows, got) = wrap_input(&app, 6);
            assert_eq!(got, at, "{text}");
            assert!(usize::from(got.1) < rows.len());
        }
    }

    #[test]
    fn release_events_are_ignored() {
        let (tx, _rx) = channel();
        let mut app = app(tx);
        let mut k = key(KeyCode::Char('a'), KeyModifiers::NONE);
        k.kind = KeyEventKind::Release;
        app.on_key(k);
        assert!(app.input.is_empty());
        app.on_key(key(KeyCode::Char('a'), KeyModifiers::NONE));
        assert_eq!(app.input, vec!['a']);
        app.on_key(key(KeyCode::Char('r'), KeyModifiers::CONTROL));
        assert!(app.show_reasoning);
        app.on_key(key(KeyCode::Char('q'), KeyModifiers::CONTROL));
        assert!(app.quit);
    }
}
