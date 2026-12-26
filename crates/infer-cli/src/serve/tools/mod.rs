//! Tool calls: the grammar that keeps a call readable, and the reader that takes it out of the reply.

mod grammar;
mod reader;
#[cfg(test)]
mod tests;

pub use grammar::schema_grammar;
pub use reader::{Out, Reader};

use serde_json::Value;

/// A tool that the model may call.
pub struct Tool<'a> {
    pub name: &'a str,
    pub parameters: Option<&'a Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    /// The model decides.
    Auto,
    /// The reply has to be a call.
    Must,
}

/// The JSON of a text without its quotes, which can be made piece by piece.
pub fn inside(text: &str) -> String {
    let json = Value::from(text).to_string();
    json[1..json.len() - 1].to_string()
}
