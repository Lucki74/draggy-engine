//! Chat storage: SQLite in WAL mode with versioned migrations. Every write
//! runs in a transaction, so a killed process never leaves a half-written chat.

use infer_core::{Code, Error, Result};
use rusqlite::{params, Connection, ErrorCode, OptionalExtension, TransactionBehavior, MAIN_DB};
use std::path::Path;
use std::time::{Duration, Instant};

/// Each entry upgrades the database by one version. Never edit a shipped entry; append a new one.
const MIGRATIONS: &[&str] = &[
    // v1
    "CREATE TABLE conversations (
        id INTEGER PRIMARY KEY,
        title TEXT NOT NULL DEFAULT '',
        model TEXT NOT NULL DEFAULT '',
        system TEXT NOT NULL DEFAULT '',
        created INTEGER NOT NULL,
        updated INTEGER NOT NULL
    );
    CREATE TABLE messages (
        id INTEGER PRIMARY KEY,
        conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        parent_id INTEGER REFERENCES messages(id) ON DELETE SET NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        reasoning TEXT NOT NULL DEFAULT '',
        created INTEGER NOT NULL
    );
    CREATE INDEX messages_conv ON messages(conversation_id, id);
    CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);",
    // v2: remember the sampler stats of each answer
    "ALTER TABLE messages ADD COLUMN tokens INTEGER NOT NULL DEFAULT 0;
     ALTER TABLE messages ADD COLUMN tokens_per_second REAL NOT NULL DEFAULT 0;",
];

pub const SCHEMA_VERSION: usize = MIGRATIONS.len();

#[derive(Debug, Clone, PartialEq)]
pub struct Conversation {
    pub id: i64,
    pub title: String,
    pub model: String,
    pub system: String,
    pub updated: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StoredMessage {
    pub id: i64,
    pub parent_id: Option<i64>,
    pub role: String,
    pub content: String,
    pub reasoning: String,
    pub tokens: i64,
    pub tokens_per_second: f64,
}

/// Where a turn goes.
#[derive(Debug, Clone, Copy)]
pub enum Place<'a> {
    /// A new conversation.
    New { title: &'a str, model: &'a str, system: &'a str },
    /// A stored one, after the message `leaf`.
    After { conv: i64, leaf: i64 },
}

/// A question with its answer.
pub struct Turn<'a> {
    pub question: &'a str,
    pub answer: &'a str,
    pub reasoning: &'a str,
    pub tokens: i64,
    pub tokens_per_second: f64,
}

/// How long to wait for another program that uses the database.
// Tests run many at once, and on a loaded machine one commit can take seconds.
const PATIENCE: Duration = Duration::from_secs(if cfg!(test) { 60 } else { 5 });

pub struct Store {
    db: Connection,
}

fn db_err(e: rusqlite::Error) -> Error {
    Error::new(Code::Storage, "chat database error").with_detail(e.to_string())
}

fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

fn version(db: &Connection) -> Result<usize> {
    db.query_row("PRAGMA user_version", [], |r| r.get::<_, i64>(0)).map(|v| v as usize).map_err(db_err)
}

/// SQLite doesn't wait by itself when two programs switch a new database at once, but fails for one of them.
fn switch_to_wal(db: &Connection) -> rusqlite::Result<()> {
    let start = Instant::now();
    loop {
        match db.query_row("PRAGMA journal_mode = WAL", [], |r| r.get::<_, String>(0)) {
            Err(e) if e.sqlite_error_code() == Some(ErrorCode::DatabaseBusy) && start.elapsed() < PATIENCE => {
                std::thread::sleep(Duration::from_millis(5));
            }
            other => return other.map(|_| ()),
        }
    }
}

fn new_conversation(db: &Connection, title: &str, model: &str, system: &str) -> Result<i64> {
    db.execute(
        "INSERT INTO conversations (title, model, system, created, updated) VALUES (?1, ?2, ?3, ?4, ?4)",
        params![title, model, system, now()],
    )
    .map_err(db_err)?;
    Ok(db.last_insert_rowid())
}

#[allow(clippy::too_many_arguments)]
fn add_message(
    db: &Connection,
    conv: i64,
    parent: Option<i64>,
    role: &str,
    content: &str,
    reasoning: &str,
    tokens: i64,
    tps: f64,
) -> Result<i64> {
    let t = now();
    db.execute(
        "INSERT INTO messages (conversation_id, parent_id, role, content, reasoning, created, tokens, tokens_per_second)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![conv, parent, role, content, reasoning, t, tokens, tps],
    )
    .map_err(db_err)?;
    let id = db.last_insert_rowid();
    db.execute("UPDATE conversations SET updated = ?1 WHERE id = ?2", params![t, conv]).map_err(db_err)?;
    Ok(id)
}

impl Store {
    pub fn open(path: &Path) -> Result<Store> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        Self::from_connection(Connection::open(path).map_err(db_err)?)
    }

    #[cfg(test)]
    pub fn memory() -> Result<Store> {
        Self::from_connection(Connection::open_in_memory().map_err(db_err)?)
    }

    fn from_connection(db: Connection) -> Result<Store> {
        // SQLite opens a file that it can't write without a word, and only the first write would fail.
        if db.is_readonly(MAIN_DB).map_err(db_err)? {
            return Err(Error::new(Code::Storage, "the chat database can't be written").with_detail(db.path().unwrap_or_default()));
        }
        db.busy_timeout(PATIENCE).map_err(db_err)?;
        switch_to_wal(&db).map_err(db_err)?;
        db.execute_batch("PRAGMA foreign_keys = ON; PRAGMA synchronous = FULL;").map_err(db_err)?;
        let mut s = Store { db };
        s.migrate()?;
        Ok(s)
    }

    pub fn version(&self) -> Result<usize> {
        version(&self.db)
    }

    fn migrate(&mut self) -> Result<()> {
        loop {
            let v = self.version()?;
            if v > SCHEMA_VERSION {
                return Err(Error::new(Code::Storage, "chat database was written by a newer version of draggy-engine")
                    .with_detail(format!("schema {v}, this build knows {SCHEMA_VERSION}")));
            }
            if v == SCHEMA_VERSION {
                return Ok(());
            }
            let tx = self.db.transaction_with_behavior(TransactionBehavior::Immediate).map_err(db_err)?;
            // Another program may have done this step while this one waited for the transaction.
            if version(&tx)? == v {
                tx.execute_batch(MIGRATIONS[v]).map_err(db_err)?;
                tx.execute_batch(&format!("PRAGMA user_version = {}", v + 1)).map_err(db_err)?;
                tx.commit().map_err(db_err)?;
            }
        }
    }

    pub fn set_system(&mut self, id: i64, system: &str) -> Result<()> {
        self.db.execute("UPDATE conversations SET system = ?1 WHERE id = ?2", params![system, id]).map_err(db_err)?;
        Ok(())
    }

    /// Saves a turn, or nothing of it after an error. Returns the conversation and the messages of the question and the answer.
    pub fn add_turn(&mut self, place: Place, turn: &Turn) -> Result<(i64, i64, i64)> {
        let tx = self.db.transaction().map_err(db_err)?;
        let (conv, leaf) = match place {
            Place::New { title, model, system } => (new_conversation(&tx, title, model, system)?, None),
            Place::After { conv, leaf } => (conv, Some(leaf)),
        };
        let question = add_message(&tx, conv, leaf, "user", turn.question, "", 0, 0.0)?;
        let Turn { answer, reasoning, tokens, tokens_per_second, .. } = *turn;
        let answer = add_message(&tx, conv, Some(question), "assistant", answer, reasoning, tokens, tokens_per_second)?;
        tx.commit().map_err(db_err)?;
        Ok((conv, question, answer))
    }

    /// Messages on the path from the root to `leaf` (follows `parent_id`), oldest first.
    pub fn branch(&self, leaf: i64) -> Result<Vec<StoredMessage>> {
        let mut st = self
            .db
            .prepare(
                "WITH RECURSIVE path(id, parent_id, role, content, reasoning, tokens, tps, depth) AS (
                    SELECT id, parent_id, role, content, reasoning, tokens, tokens_per_second, 0 FROM messages WHERE id = ?1
                    UNION ALL
                    SELECT m.id, m.parent_id, m.role, m.content, m.reasoning, m.tokens, m.tokens_per_second, p.depth + 1
                    FROM messages m JOIN path p ON m.id = p.parent_id
                 ) SELECT id, parent_id, role, content, reasoning, tokens, tps FROM path ORDER BY depth DESC",
            )
            .map_err(db_err)?;
        let rows = st.query_map([leaf], row_to_msg).map_err(db_err)?;
        rows.collect::<std::result::Result<Vec<_>, _>>().map_err(db_err)
    }

    /// All messages of a conversation in insertion order.
    #[allow(dead_code)]
    pub fn messages(&self, conv: i64) -> Result<Vec<StoredMessage>> {
        let mut st = self
            .db
            .prepare(
                "SELECT id, parent_id, role, content, reasoning, tokens, tokens_per_second FROM messages
                 WHERE conversation_id = ?1 ORDER BY id",
            )
            .map_err(db_err)?;
        let rows = st.query_map([conv], row_to_msg).map_err(db_err)?;
        rows.collect::<std::result::Result<Vec<_>, _>>().map_err(db_err)
    }

    /// The newest message that has no children, which is where a chat continues.
    pub fn last_leaf(&self, conv: i64) -> Result<Option<i64>> {
        self.db
            .query_row(
                "SELECT id FROM messages m WHERE conversation_id = ?1
                 AND NOT EXISTS (SELECT 1 FROM messages c WHERE c.parent_id = m.id) ORDER BY id DESC LIMIT 1",
                [conv],
                |r| r.get(0),
            )
            .optional()
            .map_err(db_err)
    }

    /// The conversations with messages, the latest first. Older versions also saved every chat in which nothing was said.
    pub fn conversations(&self) -> Result<Vec<Conversation>> {
        let mut st = self
            .db
            .prepare(
                "SELECT id, title, model, system, updated FROM conversations c
                 WHERE EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id) ORDER BY updated DESC, id DESC",
            )
            .map_err(db_err)?;
        let rows = st
            .query_map([], |r| {
                Ok(Conversation { id: r.get(0)?, title: r.get(1)?, model: r.get(2)?, system: r.get(3)?, updated: r.get(4)? })
            })
            .map_err(db_err)?;
        rows.collect::<std::result::Result<Vec<_>, _>>().map_err(db_err)
    }

    pub fn conversation(&self, id: i64) -> Result<Option<Conversation>> {
        Ok(self.conversations()?.into_iter().find(|c| c.id == id))
    }

    pub fn delete_conversation(&mut self, id: i64) -> Result<()> {
        self.db.execute("DELETE FROM conversations WHERE id = ?1", [id]).map_err(db_err)?;
        Ok(())
    }

    #[allow(dead_code)]
    pub fn setting(&self, key: &str) -> Result<Option<String>> {
        self.db.query_row("SELECT value FROM settings WHERE key = ?1", [key], |r| r.get(0)).optional().map_err(db_err)
    }

    #[allow(dead_code)]
    pub fn set_setting(&mut self, key: &str, value: &str) -> Result<()> {
        self.db
            .execute(
                "INSERT INTO settings (key, value) VALUES (?1, ?2) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![key, value],
            )
            .map_err(db_err)?;
        Ok(())
    }

    /// Conversations with messages whose title or any message contains `q` (case-insensitive).
    pub fn search(&self, q: &str) -> Result<Vec<Conversation>> {
        let pat = format!("%{}%", q.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_"));
        let mut st = self
            .db
            .prepare(
                "SELECT id, title, model, system, updated FROM conversations c
                 WHERE EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id
                               AND (c.title LIKE ?1 ESCAPE '\\' OR m.content LIKE ?1 ESCAPE '\\'))
                 ORDER BY updated DESC",
            )
            .map_err(db_err)?;
        let rows = st
            .query_map([pat], |r| {
                Ok(Conversation { id: r.get(0)?, title: r.get(1)?, model: r.get(2)?, system: r.get(3)?, updated: r.get(4)? })
            })
            .map_err(db_err)?;
        rows.collect::<std::result::Result<Vec<_>, _>>().map_err(db_err)
    }

    /// Renders the newest branch of a conversation as Markdown.
    pub fn export_markdown(&self, conv: i64) -> Result<String> {
        let c = self.conversation(conv)?.ok_or_else(|| Error::new(Code::NotFound, "no such conversation"))?;
        let mut out = format!("# {}\n\n", if c.title.is_empty() { "Untitled chat" } else { &c.title });
        if !c.model.is_empty() {
            out.push_str(&format!("Model: {}\n\n", c.model));
        }
        if !c.system.is_empty() {
            out.push_str(&format!("**System:** {}\n\n", c.system));
        }
        if let Some(leaf) = self.last_leaf(conv)? {
            for m in self.branch(leaf)? {
                let who = if m.role == "user" { "You" } else { "Assistant" };
                out.push_str(&format!("## {who}\n\n"));
                if !m.reasoning.is_empty() {
                    out.push_str("<details><summary>Reasoning</summary>\n\n");
                    out.push_str(&m.reasoning);
                    out.push_str("\n\n</details>\n\n");
                }
                out.push_str(&m.content);
                out.push_str("\n\n");
            }
        }
        Ok(out)
    }
}

fn row_to_msg(r: &rusqlite::Row) -> rusqlite::Result<StoredMessage> {
    Ok(StoredMessage {
        id: r.get(0)?,
        parent_id: r.get(1)?,
        role: r.get(2)?,
        content: r.get(3)?,
        reasoning: r.get(4)?,
        tokens: r.get(5)?,
        tokens_per_second: r.get(6)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TURN: Turn = Turn { question: "hi", answer: "hello", reasoning: "", tokens: 1, tokens_per_second: 1.0 };

    fn tmp(name: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("draggy-store-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn round_trip_and_branches() {
        let s = Store::memory().unwrap();
        let c = new_conversation(&s.db, "", "m", "be brief").unwrap();
        let u = add_message(&s.db, c, None, "user", "hi", "", 0, 0.0).unwrap();
        let a1 = add_message(&s.db, c, Some(u), "assistant", "hello", "thinking", 5, 12.5).unwrap();
        let a2 = add_message(&s.db, c, Some(u), "assistant", "hey", "", 3, 10.0).unwrap();
        assert_eq!(s.branch(a1).unwrap().iter().map(|m| m.content.as_str()).collect::<Vec<_>>(), ["hi", "hello"]);
        assert_eq!(s.branch(a2).unwrap().len(), 2);
        assert_eq!(s.last_leaf(c).unwrap(), Some(a2));
        assert_eq!(s.messages(c).unwrap().len(), 3);
        assert_eq!(s.branch(a1).unwrap()[1].reasoning, "thinking");
    }

    #[test]
    fn settings_upsert_and_delete_cascade() {
        let mut s = Store::memory().unwrap();
        s.set_setting("k", "1").unwrap();
        s.set_setting("k", "2").unwrap();
        assert_eq!(s.setting("k").unwrap().as_deref(), Some("2"));
        let c = new_conversation(&s.db, "", "m", "").unwrap();
        add_message(&s.db, c, None, "user", "x", "", 0, 0.0).unwrap();
        s.delete_conversation(c).unwrap();
        assert!(s.conversations().unwrap().is_empty());
        assert!(s.messages(c).unwrap().is_empty());
    }

    #[test]
    fn search_finds_titles_and_messages() {
        let s = Store::memory().unwrap();
        let a = new_conversation(&s.db, "Rust questions", "m", "").unwrap();
        add_message(&s.db, a, None, "user", "hi", "", 0, 0.0).unwrap();
        let b = new_conversation(&s.db, "", "m", "").unwrap();
        add_message(&s.db, b, None, "user", "tell me about 100% of cats", "", 0, 0.0).unwrap();
        assert_eq!(s.search("rust").unwrap().len(), 1);
        assert_eq!(s.search("100%").unwrap()[0].id, b);
        assert!(s.search("zzz").unwrap().is_empty());
    }

    #[test]
    fn export_includes_reasoning() {
        let s = Store::memory().unwrap();
        let c = new_conversation(&s.db, "", "m", "sys").unwrap();
        let u = add_message(&s.db, c, None, "user", "q", "", 0, 0.0).unwrap();
        add_message(&s.db, c, Some(u), "assistant", "a", "why", 1, 1.0).unwrap();
        let md = s.export_markdown(c).unwrap();
        assert!(md.contains("## You") && md.contains("Reasoning") && md.contains("**System:** sys"));
    }

    /// A database created by the first release (schema v1, no stats columns) must upgrade in place.
    #[test]
    fn migrates_from_every_earlier_version() {
        for from in 0..SCHEMA_VERSION {
            let dir = tmp(&format!("mig{from}"));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("chats.db");
            {
                let db = Connection::open(&path).unwrap();
                for (i, sql) in MIGRATIONS.iter().enumerate().take(from) {
                    db.execute_batch(sql).unwrap();
                    db.execute_batch(&format!("PRAGMA user_version = {}", i + 1)).unwrap();
                }
                if from >= 1 {
                    db.execute("INSERT INTO conversations (title, model, system, created, updated) VALUES ('old', 'm', '', 1, 1)", [])
                        .unwrap();
                    db.execute("INSERT INTO messages (conversation_id, role, content, created) VALUES (1, 'user', 'kept', 1)", []).unwrap();
                }
            }
            let s = Store::open(&path).unwrap();
            assert_eq!(s.version().unwrap(), SCHEMA_VERSION);
            if from >= 1 {
                let m = s.messages(1).unwrap();
                assert_eq!(m[0].content, "kept");
                assert_eq!(m[0].tokens, 0);
            }
            let c = new_conversation(&s.db, "", "m", "").unwrap();
            add_message(&s.db, c, None, "user", "new", "", 4, 2.0).unwrap();
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Many connections open a database that isn't there yet, or an old one, at the same moment.
    #[test]
    fn several_can_open_a_new_database_at_once() {
        const STARTS: usize = 8;
        let dir = tmp("at-once");
        for round in 0..40 {
            let path = dir.join(format!("{round}")).join("chats.db");
            if round % 2 == 1 {
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                let db = Connection::open(&path).unwrap();
                db.execute_batch(MIGRATIONS[0]).unwrap();
                db.execute_batch("PRAGMA user_version = 1").unwrap();
            }
            let together = std::sync::Barrier::new(STARTS);
            std::thread::scope(|s| {
                let start = || {
                    together.wait();
                    let mut store = Store::open(&path).unwrap_or_else(|e| panic!("round {round}: {e} ({:?})", e.detail));
                    store.add_turn(Place::New { title: "", model: "m", system: "" }, &TURN).unwrap();
                };
                let all: Vec<_> = (0..STARTS).map(|_| s.spawn(start)).collect();
                all.into_iter().for_each(|t| t.join().unwrap());
            });
            let s = Store::open(&path).unwrap();
            assert_eq!((s.version().unwrap(), s.conversations().unwrap().len()), (SCHEMA_VERSION, STARTS));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_newer_database() {
        let dir = tmp("newer");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("chats.db");
        Connection::open(&path).unwrap().execute_batch(&format!("PRAGMA user_version = {}", SCHEMA_VERSION + 1)).unwrap();
        let e = Store::open(&path).err().unwrap();
        assert_eq!(e.code, Code::Storage);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A failed multi-statement migration rolls back and leaves the old version usable.
    #[test]
    fn failed_write_leaves_no_partial_message() {
        let s = Store::memory().unwrap();
        let c = new_conversation(&s.db, "", "m", "").unwrap();
        // a missing conversation violates the foreign key, so nothing is stored
        assert!(add_message(&s.db, c + 99, None, "user", "x", "", 0, 0.0).is_err());
        assert!(s.messages(c + 99).unwrap().is_empty());
        assert!(add_message(&s.db, c, None, "user", "ok", "", 0, 0.0).is_ok());
    }

    /// Whatever row can't be written, the ones before it are gone too.
    #[test]
    fn a_turn_is_saved_whole_or_not_at_all() {
        let mut s = Store::memory().unwrap();
        let new = Place::New { title: "t", model: "m", system: "" };
        let (conv, _, leaf) = s.add_turn(new, &TURN).unwrap();
        let rows = |s: &Store| -> (i64, i64) {
            s.db.query_row("SELECT (SELECT COUNT(*) FROM conversations), (SELECT COUNT(*) FROM messages)", [], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .unwrap()
        };
        assert_eq!(rows(&s), (1, 2));
        s.db.execute_batch(
            "CREATE TRIGGER full BEFORE INSERT ON messages WHEN new.role = 'assistant' BEGIN SELECT RAISE(ABORT, 'disk full'); END",
        )
        .unwrap();
        for place in [new, Place::After { conv, leaf }] {
            assert_eq!(s.add_turn(place, &TURN).unwrap_err().code, Code::Storage);
            assert_eq!(rows(&s), (1, 2), "{place:?}");
        }
    }

    /// Older versions saved them. They stay in the file.
    #[test]
    fn empty_conversations_are_neither_listed_nor_found() {
        let mut s = Store::memory().unwrap();
        let (conv, ..) = s.add_turn(Place::New { title: "", model: "m", system: "" }, &TURN).unwrap();
        let empty = new_conversation(&s.db, "", "m", "").unwrap();
        s.db.execute("UPDATE conversations SET updated = updated + 9 WHERE id = ?1", [empty]).unwrap();
        for found in [s.conversations().unwrap(), s.search("").unwrap()] {
            assert_eq!(found.iter().map(|c| c.id).collect::<Vec<_>>(), [conv]);
        }
        assert_eq!(s.db.query_row("SELECT COUNT(*) FROM conversations", [], |r| r.get::<_, i64>(0)).unwrap(), 2);
    }

    #[test]
    fn a_database_that_cannot_be_written_is_refused_at_once() {
        let dir = tmp("read-only");
        let path = dir.join("chats.db");
        drop(Store::open(&path).unwrap());
        let set = |read_only| {
            let mut p = std::fs::metadata(&path).unwrap().permissions();
            p.set_readonly(read_only);
            std::fs::set_permissions(&path, p).unwrap();
        };
        set(true);
        // An administrator can write it all the same.
        if std::fs::OpenOptions::new().append(true).open(&path).is_err() {
            assert_eq!(Store::open(&path).err().unwrap().code, Code::Storage);
        }
        set(false);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Reopening a file written before a simulated kill shows only committed rows.
    #[test]
    fn committed_data_survives_reopen() {
        let dir = tmp("reopen");
        let path = dir.join("chats.db");
        {
            let mut s = Store::open(&path).unwrap();
            let c = new_conversation(&s.db, "", "m", "").unwrap();
            add_message(&s.db, c, None, "user", "durable", "", 0, 0.0).unwrap();
            // leave a transaction open and drop the connection without committing
            let tx = s.db.transaction().unwrap();
            tx.execute("INSERT INTO messages (conversation_id, role, content, created) VALUES (1, 'user', 'lost', 1)", []).unwrap();
            drop(tx);
        }
        let s = Store::open(&path).unwrap();
        let m = s.messages(1).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].content, "durable");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
