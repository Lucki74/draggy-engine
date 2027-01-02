//! Data directory, config file and log file. Everything the program stores
//! lives under one directory that can be exported or wiped.

use crate::error::{Code, Error, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const APP_DIR: &str = "draggy-engine";
const MAX_CONFIG_BYTES: u64 = 1 << 20;

fn read_config(p: &Path) -> Result<Config> {
    use std::io::Read;
    let file = match std::fs::File::open(p) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Config::default()),
        Err(e) => return Err(e.into()),
    };
    let mut b = Vec::new();
    file.take(MAX_CONFIG_BYTES + 1).read_to_end(&mut b)?;
    if b.len() as u64 > MAX_CONFIG_BYTES {
        return Err(
            Error::new(Code::Config, "config file is too large").with_detail(format!("{}: exceeds {MAX_CONFIG_BYTES} bytes", p.display()))
        );
    }
    serde_json::from_slice(&b)
        .map_err(|e| Error::new(Code::Config, "config file is not valid").with_detail(format!("{}: {e}", p.display())))
}

/// `DRAGGY_ENGINE_HOME` overrides the platform default.
pub fn data_dir() -> PathBuf {
    if let Ok(p) = std::env::var("DRAGGY_ENGINE_HOME") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    dirs::data_local_dir().unwrap_or_else(|| PathBuf::from(".")).join(APP_DIR)
}

pub fn ensure_dir(p: &Path) -> Result<()> {
    std::fs::create_dir_all(p).map_err(Error::from)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Config {
    pub models_dir: Option<PathBuf>,
    pub default_backend: String,
    pub context: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub seed: Option<u64>,
    pub show_reasoning: bool,
    pub thinking: bool,
    pub high_contrast: bool,
    pub system_prompt: String,
    pub keys: KeyMap,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct KeyMap {
    pub toggle_reasoning: String,
    pub toggle_thinking: String,
    pub new_chat: String,
    pub chat_picker: String,
    pub palette: String,
    pub quit: String,
}

impl Default for KeyMap {
    fn default() -> Self {
        KeyMap {
            toggle_reasoning: "ctrl-r".into(),
            toggle_thinking: "ctrl-t".into(),
            new_chat: "ctrl-n".into(),
            chat_picker: "ctrl-o".into(),
            palette: "ctrl-p".into(),
            quit: "ctrl-q".into(),
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Config {
            models_dir: None,
            default_backend: "cpu".into(),
            context: 4096,
            temperature: 0.7,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.05,
            repeat_penalty: 1.0,
            seed: None,
            show_reasoning: false,
            thinking: true,
            high_contrast: false,
            system_prompt: String::new(),
            keys: KeyMap::default(),
        }
    }
}

impl Config {
    pub fn path() -> PathBuf {
        data_dir().join("config.json")
    }

    pub fn load() -> Result<Config> {
        read_config(&Self::path())
    }

    pub fn save(&self) -> Result<()> {
        ensure_dir(&data_dir())?;
        let tmp = data_dir().join("config.json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        std::fs::rename(&tmp, Self::path())?;
        Ok(())
    }

    pub fn models_dir(&self) -> PathBuf {
        self.models_dir.clone().unwrap_or_else(|| data_dir().join("models"))
    }
}

/// Minimal file logger. Detail lines go here, never to the terminal UI.
struct FileLogger {
    file: std::sync::Mutex<std::fs::File>,
}

impl log::Log for FileLogger {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.level() <= log::Level::Debug
    }
    fn log(&self, r: &log::Record) {
        use std::io::Write;
        if self.enabled(r.metadata()) {
            if let Ok(mut f) = self.file.lock() {
                let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
                let _ = writeln!(f, "{secs} {:5} {}", r.level(), r.args());
            }
        }
    }
    fn flush(&self) {}
}

/// Installs the file logger once. Failure to open the log is not fatal.
pub fn init_logging() {
    let dir = data_dir().join("logs");
    if ensure_dir(&dir).is_err() {
        return;
    }
    let path = dir.join("engine.log");
    if let Ok(meta) = std::fs::metadata(&path) {
        if meta.len() > 5 * 1024 * 1024 {
            let _ = std::fs::rename(&path, dir.join("engine.log.1"));
        }
    }
    if let Ok(f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        let logger = Box::leak(Box::new(FileLogger { file: std::sync::Mutex::new(f) }));
        if log::set_logger(logger).is_ok() {
            log::set_max_level(log::LevelFilter::Debug);
        }
    }
}

/// Copies the data directory (without model files) into `dest`.
pub fn export_data(dest: &Path) -> Result<u64> {
    export(&data_dir(), &Config::load().unwrap_or_default().models_dir(), dest)
}

fn export(src: &Path, models: &Path, dest: &Path) -> Result<u64> {
    let mut n = 0;
    fn walk(src: &Path, dst: &Path, skip: &Path, n: &mut u64) -> Result<()> {
        for e in std::fs::read_dir(src)? {
            let e = e?;
            let p = e.path();
            if p == skip {
                continue;
            }
            let t = dst.join(e.file_name());
            if e.file_type()?.is_dir() {
                std::fs::create_dir_all(&t)?;
                walk(&p, &t, skip, n)?;
            } else {
                std::fs::copy(&p, &t)?;
                *n += 1;
            }
        }
        Ok(())
    }
    if src.exists() {
        // A folder in there would be copied into itself without end, and copying a file onto itself can empty it.
        let src_folder = std::fs::canonicalize(src)?;
        let outside = |folder: &Path| match folder.starts_with(&src_folder) {
            true => Err(Error::new(Code::Invalid, format!("export to a folder outside {}", src.display()))),
            false => Ok(()),
        };
        // The part of the way that is there says it without leaving a new folder behind.
        let there = std::path::absolute(dest)?.ancestors().find_map(|p| std::fs::canonicalize(p).ok());
        there.as_deref().map_or(Ok(()), outside)?;
        ensure_dir(dest)?;
        outside(&std::fs::canonicalize(dest)?)?;
        walk(src, dest, models, &mut n)?;
    }
    Ok(n)
}

/// Deletes the data folder. The downloaded models are in there, unless `models_dir` keeps them somewhere else.
pub fn wipe_data() -> Result<()> {
    let d = data_dir();
    if d.exists() {
        std::fs::remove_dir_all(&d)?;
    }
    Ok(())
}

#[cfg(test)]
mod export_tests {
    use super::*;

    #[test]
    fn export_stays_out_of_the_folder_it_copies() {
        let root = std::env::temp_dir().join(format!("draggy-export-{}", std::process::id()));
        let (data, out) = (root.join("data"), root.join("out"));
        std::fs::create_dir_all(data.join("models")).unwrap();
        std::fs::write(data.join("config.json"), "{}").unwrap();
        for inside in [data.clone(), data.join("backup")] {
            assert_eq!(export(&data, &data.join("models"), &inside).unwrap_err().code, Code::Invalid);
        }
        assert!(!data.join("backup").exists());
        assert_eq!(std::fs::read_to_string(data.join("config.json")).unwrap(), "{}");
        assert_eq!(export(&data, &data.join("models"), &out).unwrap(), 1);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn load_rejects_oversized_config_file() {
        let path = std::env::temp_dir().join(format!("draggy-cfg-limit-{}.json", std::process::id()));
        std::fs::write(&path, vec![b' '; (MAX_CONFIG_BYTES + 1) as usize]).unwrap();
        let e = read_config(&path).unwrap_err();
        assert_eq!(e.code, Code::Config);
        assert!(e.detail.contains("exceeds"), "{e} {}", e.detail);
        let _ = std::fs::remove_file(&path);
    }
}
