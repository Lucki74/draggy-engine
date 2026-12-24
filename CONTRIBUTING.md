# Contributing

Thanks for looking. This page covers what a change needs before it is merged.

## Setup

Install a stable Rust toolchain with rustfmt and clippy. Then:

```bash
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --release --workspace -q
```

All three must pass. Model tests need `DRAGGY_TEST_MODEL` set to a small Llama-family GGUF; they skip without it, so set it before you claim a change is tested.

For anything that touches numerics, run the parity check against llama.cpp and include the mean KL in your pull request:

```bash
cargo run --release -p infer-cli -- parity model.gguf --llama-dir path/to/llama.cpp
```

## Rules for code

- `infer-core` denies unsafe code. The only exceptions are `mmap.rs`, `simd.rs` and the kernels and threads in `cpu/`. A new `unsafe` block needs a comment saying why it is sound.
- GGUF, safetensors and chat templates come from strangers. Check every length and offset, return an `Error`, and never panic on bad input.
- Errors carry a code (`E####`) and a plain message that says what to do next.
- Quantization layouts and rounding must match ggml so results line up with llama.cpp. Do not hand-edit `iq_tables.rs`; it is generated from `ggml-common.h`.
- Every change comes with a test. Pick thresholds from measurements.
- No stubs, and no "later" comments in shipped code.

## Commits and pull requests

- The commit subject is short, has no commas, and no body.
- The pull request title follows the same rule. Fill in the description from the template, and tick the AI box if you used AI.
- Commits and pull requests carry no AI attribution anywhere else.
- Releases are tags named `b-1`, `b-2` and so on. Only maintainers tag.

## Hardware

Vulkan and CUDA changes are tested on a Windows machine with an AMD iGPU and an NVIDIA RTX 4070 with 8 GB. Metal changes cannot be run by the maintainers. If you have a Mac and can run the Metal tests, say so in an issue; that help is wanted.

## Reporting bugs

Open an issue with the model file name, quantization, the command you ran, and the full error line. Security problems go through `SECURITY.md` instead.
