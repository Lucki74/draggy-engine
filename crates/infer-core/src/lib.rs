//! draggy-engine core: model formats, tokenizer, chat templates and the CPU backend.
#![deny(unsafe_code)]

pub mod accel;
pub mod config;
pub mod cpu;
mod delta_net;
pub mod error;
pub mod generate;
pub mod gguf;
pub mod grammar;
pub mod graph;
pub mod hardware;
#[rustfmt::skip]
mod iq_tables;
pub mod mmap;
pub mod model;
pub mod plan;
pub mod quant;
pub mod reasoning;
pub mod safetensors;
pub mod sampler;
pub mod schema;
pub mod simd;
pub mod template;
pub mod threads;
pub mod tokenizer;

pub use error::{Code, Error, Result};
