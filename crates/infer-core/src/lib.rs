//! draggy-engine core: model formats, tokenizer, chat templates and the CPU backend.
#![deny(unsafe_code)]

pub mod accel;
mod block_index;
mod cohere2;
pub mod config;
pub mod cpu;
mod delta_net;
mod delta_product;
pub mod embed;
pub mod error;
mod gate;
mod gemma4;
pub mod generate;
pub mod gguf;
pub mod grammar;
pub mod graph;
pub mod hardware;
mod hyper;
#[rustfmt::skip]
mod iq_tables;
mod known;
mod lfm3;
pub mod loading;
mod memory;
mod minicpm;
mod minicpm5;
pub mod mmap;
pub mod model;
mod modern_bert;
mod muse_glimmer;
mod nemochonk;
mod ngram;
pub mod plan;
pub mod quant;
pub mod reasoning;
pub mod safetensors;
pub mod sampler;
pub mod schema;
mod short_conv;
pub mod simd;
pub mod template;
pub mod threads;
mod token_index;
pub mod tokenizer;
mod windows;
#[rustfmt::skip]
mod word_chars;
mod wordpiece;

pub use error::{Code, Error, Result};
