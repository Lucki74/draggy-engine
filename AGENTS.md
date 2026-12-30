# draggy-engine

Rust inference engine for local LLMs. Own Cargo workspace and git repo, independent of the Draggy apps. `PLAN.md` is the spec.

## Layout

- `crates/infer-core`: formats (GGUF, safetensors), tokenizer, chat templates, quant kernels, model, sampler, memory planner, CPU backend.
- `crates/infer-cli`: the `draggy-engine` binary (probe, info, tokenize, run, logits, embed, bench, parity, serve, data). `src/serve` is the HTTP server. It answers like the llama-server build Draggy ships, so compare with that program before changing a reply.
- `crates/infer-vulkan`: wgpu matmul backend with WGSL kernels (Vulkan, and Metal on macOS), and `src/graph`, which runs whole tokens through `ash` with GLSL kernels ported from llama.cpp.
- `crates/infer-cuda`: CUDA driver backend. Loads `nvcuda` at run time and JIT-compiles generated PTX.
- `fuzz/`: cargo-fuzz targets for GGUF, safetensors, templates, grammars, tokenizers and HTTP request heads. Separate workspace.
- `.local/` (git-ignored): llama.cpp binaries in `.local/llama`, test models in `.local/models`, reference headers in `.local/ref`.

## Build and test

The sibling directory `../temp` (at the root of `draggy`) is reserved for running tests with cargo and scratch test outputs. Keep it clean after tests.

Cargo lives in `~/.cargo/bin`. In PowerShell: `$env:PATH += ";$env:USERPROFILE\.cargo\bin"`.

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all
cargo test --release --workspace -q
```

When code that only Windows builds has changed, run `scripts/check-windows.sh` on Linux before pushing. It runs clippy for Windows.
It needs `rustup target add x86_64-pc-windows-msvc` once (115 MB) and no Windows compiler. It links and runs nothing, so CI still has to pass.

The CPU backend picks its kernels when it starts: AVX-512, AVX-VNNI or AVX2 on x86-64, NEON with or without SDOT on 64-bit ARM, or plain code. `DRAGGY_CPU=avx512`, `avx-vnni`, `avx2`, `dotprod`, `neon` or `plain` picks one the processor has, and `probe` prints the choice. The tests in `src/cpu` run every level the processor has and compare it with the plain code.

Model tests read `DRAGGY_TEST_MODEL` (a small Llama-family GGUF, for example `.local/models/smollm2-Q8_0.gguf`). Without it they skip and print a note.

Parity against llama.cpp (the oracle):

```bash
cargo run --release -p infer-cli -- parity <model.gguf> --llama-dir .local/llama
```

`crates/infer-core/tests/qwen35.rs`, `options.rs`, `gated.rs` and `gemma4.rs` compare small made-up models with scores recorded from llama.cpp, so they need neither a model nor llama.cpp. After a change to the models in `tests/common`, record the scores again with `scripts/record-llama.py`, which says how.

`crates/infer-core/tests/embed.rs` does the same for `src/embed.rs`, which turns texts into vectors, and `crates/infer-cli/tests/embeddings` for the answers of `serve --embedding`. `src/word_chars.rs` is written by `scripts/make-word-chars.py` from llama.cpp's Unicode tables.

`parity --text` keeps llama.cpp's probabilities in a file in the temporary folder, about 130 MB per piece of text with a vocabulary of 250,000 tokens. llama-perplexity doesn't notice when a write fails, so error E3001 can mean that the folder is full. A user can have less room in `/tmp` than `df` shows, because systemd sets a quota there.

llama.cpp always runs on the CPU for this. Its extra flags go in `DRAGGY_PARITY_ARGS`. The run passes when the tokenizer matches, every step agrees on the top token (a flip counts when llama's own gap is under 0.1 nat) and mean KL stays under `--max-kl`.

The whole-token graph picks kernels by what the card supports. `DRAGGY_VULKAN_WITHOUT` leaves features out to test the other kernels on one card: a comma list of `subgroup-64`, `float-matrix`, `wide-attention`, `int-matrix`, `nv-matrix`, `decode-vector`, `half-sums`, `half-modes`, `nv-hardware`, `direct-reads`, `mapping`, `wide-vectors`, `float-vectors`, `large-groups`, `int-vectors`, `few-tokens`, `host-inputs`, `host-logits`, `tile-limit`, `polling`, `background`, `driver-cache` and `own-handles`. When a model loads, `src/graph/check.rs` runs the chosen matrix and attention kernels on random data, compares them with the CPU and leaves out those that are wrong, because Vulkan lets drivers order the elements of a cooperative matrix as they like. `tile-limit` adds a tile of 256 tokens to the integer matrix kernels, which stop at 128 without it because nobody has measured the larger one. It needs a card with those matrices and more than 32 KB of shared memory, so it changes nothing with AMD's Windows driver. `nv-hardware` runs the kernels for `VK_NV_cooperative_matrix2` on any card: `src/graph/emulate.rs` rewrites them to compute the same with ordinary shared code, about a hundred times slower. NVIDIA's driver needs half a minute to compile those kernels the first time, so `src/graph/late.rs` compiles and checks them in the background, and they take over between two batches. Passes of 2 to 8 tokens use the kernels for one token, made for that many, and beside the kernels for `VK_NV_cooperative_matrix2` only passes of 2 to 4, or 2 to 6 in a model at least 3072 values wide. `src/graph/few.rs` compiles and checks them in the background when the first pass of a size comes. Leaving out `background` makes loading and those passes wait for their kernels, which every measurement and most tests want. Where the driver can, every kernel asks for 16-bit floats that round to even and keep very small values (`with_half_modes` in `src/graph/spirv.rs`), and leaving out `half-modes` loads the kernels as they were compiled. Leaving out `driver-cache` changes a constant in every kernel, so that the driver compiles them all as on a first start. The rewritten kernels read no pointers, so they can't show a missing address flag or a wrong alignment. The experts of a mixture stay in RAM: the recording of a token is cut into legs, and between two of them the CPU computes the experts of a layer (`Experts` in `infer-core/src/graph.rs`). `bench --times` prints how long the GPU spends in each kernel and where the time outside the GPU goes, as medians. `bench --kernels` runs every matrix kernel on the shapes of the model, to see whether the best one is in use. `crates/infer-vulkan/tests/graph.rs` runs each one and skips without a GPU. `scripts/lavapipe-test.sh` runs it without one, on a driver that computes on the CPU, and CI does too. That driver has no 16 x 16 cooperative matrices and only subgroups of 8, so the kernels for those still need a card. After a change in `src/graph`, run that test under the Vulkan validation layer too. With its shader access heuristic the layer reports that `attention` writes the keys and values. The kernel declares them read-only, and the report stays with a full barrier before every step, so leave it.

GLSL lives in `crates/infer-vulkan/shaders/ggml`. After changing it run `crates/infer-vulkan/shaders/build.sh`, which needs `glslc` and, for the `mat_nv` kernels of Q4_K and Q6_K, `glslang` 16.4 or newer (`GLSLANG` can name it), and commit the `spv` files. A test fails when they don't match.

`scripts/gpu-test.ps1` compares speed and answers with llama.cpp on an NVIDIA card. It stops at the first lost device and always writes `report.md`. CI keeps it with a Windows build as the `gpu-test-windows` artifact.

`DRAGGY_EXPERT_LOG=<file>` makes every session on the CPU or `vulkan-graph` add a line to that file for each token and layer with experts: the position, the layer and the experts it chose. That shows how often a cache of some size would hold the right ones.

`scripts/cpu-test.ps1` compares the answers on the CPU with llama.cpp for a model file that is already there, such as Qwen4-35B-A3B. It checks the free memory first and stops at the first error or after 15 minutes. It is in the same artifact.

## Code rules

- `infer-core` is `#![deny(unsafe_code)]`. `unsafe` is allowed only in `mmap.rs`, `simd.rs` and `cpu/`, in `infer-cuda` for the driver FFI, and in `infer-vulkan/src/graph/vk/` for the Vulkan calls.
- Parsers (GGUF, safetensors, template) take untrusted input. Bounds-check everything, return `Error`, never panic. Keep the robustness tests and fuzz targets passing.
- Errors carry a code (`E####`) and a plain message. The CLI prints `E####: msg` to stderr and exits 1.
- Quant layouts and rounding follow ggml (MIT) so results match llama.cpp. Legacy blocks pair with Q8_0 activations, K-quants and IQ with Q8_K, F16/BF16/F32 with F32.
- Linear attention can't be cut back to any position. `Session::truncate` returns how many tokens are left, which may be fewer than asked for, and the caller reads the rest again.
- Lookup tables in `iq_tables.rs` are copied from ggml-common.h. Do not edit them by hand.
- Add a test with every change. Thresholds come from measurement, not guesses.
- No code signing. Prose files (README, CONTRIBUTING, SECURITY, NOTICE, DONATE) get rewritten with the humanizer skill before saving.
- No stubs or "later" notes in shipped code.

## Git

These rules follow the ones in the main Draggy repository.

- Start a change in a new git worktree on its own branch from an up-to-date `main`. The main checkout often holds the owner's uncommitted work.
- Name branches after the change, lowercase with hyphens, without a tool prefix such as `claude/` or `codex/`.
- When the owner sends an issue, restate what they asked, fix it, test it and open a pull request that names the issue. If a request doesn't say what is broken or what should change, ask before touching a file.
- Merge only after the tests pass, and only when the owner has asked for it. Squash merge. Never merge a fix you have not tested, and never force push.
- Pull request descriptions follow `.github/PULL_REQUEST_TEMPLATE.md`. Its AI box is the one place to say a change was made with AI. Commits, titles, comments and code carry no AI attribution, no `Co-Authored-By` line for a tool and no session links.
- Commits are authored by the person who asked for the change, with their GitHub noreply address if they want their email kept private.
- Keep keys, tokens, home folder paths, host names and other people's details out of files and commits. Look at `git status` before committing, because agent tools can leave files behind.
- Commit messages: subject line only, short, no commas, no body.
- Release tags are `b-1`, `b-2`, `b-3` and so on. Do not create `v*` tags. Tag only when asked.
- The release workflow runs on `b-*` tags.

## Working style

- Work end to end and autonomously. Do not stop at phase boundaries.
- Ask only when blocked, and ask before any download beyond what the user already approved.
- Report failures and unverified items faithfully. Metal cannot be verified here (no Mac), and macOS CI is paused, so Metal code is not compiled anywhere right now.
- Gate hardware: this Windows PC with an AMD iGPU (Vulkan) and an RTX 4070 with 8 GB (CUDA and Vulkan).
