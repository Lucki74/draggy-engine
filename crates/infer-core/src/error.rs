//! Error taxonomy: stable code, short human message, detail for the log.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Code {
    Io = 1001,
    NotFound = 1002,
    DiskFull = 1003,
    GgufCorrupt = 2001,
    SafetensorsCorrupt = 2002,
    UnsupportedArch = 2101,
    UnsupportedQuant = 2102,
    MissingTensor = 2103,
    OutOfMemory = 2201,
    ContextOverflow = 2202,
    MissingTokenizer = 2301,
    TokenizerFailed = 2302,
    Template = 2401,
    Backend = 3001,
    DeviceLost = 3002,
    Cancelled = 4001,
    Storage = 5001,
    Download = 6001,
    Checksum = 6002,
    Config = 7001,
    Invalid = 7002,
    Unsupported = 7003,
    Busy = 7004,
    Loading = 7005,
    Refused = 7006,
}

impl Code {
    pub fn as_str(self) -> String {
        format!("E{}", self as u16)
    }
}

#[derive(Debug, Clone)]
pub struct Error {
    pub code: Code,
    pub message: String,
    pub detail: String,
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn new(code: Code, message: impl Into<String>) -> Self {
        let message = message.into();
        Error { code, detail: message.clone(), message }
    }

    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = detail.into();
        self
    }

    /// Writes the detail line to the log and returns self.
    pub fn logged(self) -> Self {
        log::error!("{} {} | {}", self.code.as_str(), self.message, self.detail);
        self
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code.as_str(), self.message)
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        let code = match e.kind() {
            std::io::ErrorKind::NotFound => Code::NotFound,
            _ if e.raw_os_error() == Some(112) || e.raw_os_error() == Some(28) => Code::DiskFull,
            _ => Code::Io,
        };
        let message = match code {
            Code::NotFound => "file not found".to_string(),
            Code::DiskFull => "disk is full".to_string(),
            _ => "file read or write failed".to_string(),
        };
        Error { code, message, detail: e.to_string() }
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error { code: Code::Invalid, message: "invalid JSON".into(), detail: e.to_string() }
    }
}

pub fn gguf_err(detail: impl Into<String>) -> Error {
    Error::new(Code::GgufCorrupt, "model file is corrupt or not a GGUF file").with_detail(detail)
}

pub fn st_err(detail: impl Into<String>) -> Error {
    Error::new(Code::SafetensorsCorrupt, "model file is corrupt or not a safetensors file").with_detail(detail)
}
