# Plan: Draggy's own inference engine

Status: draft for review. The engine is meant to run text models inside the [Draggy](https://github.com/Lucki74/draggy) desktop app. It is still its own project, with its own repository and its own site at engine.draggy.org. Draggy does not use it yet. Section 13 lists what is decided and what is still open, and section 14 sets the bar for taking over from llama.cpp.

Research behind this plan came from Haiku 5.5 agents reading web sources in October 2026. Most speed numbers came from blogs and forum posts, not controlled benchmarks. Items marked (U) are unverified and need a check against primary sources before code depends on them.

## 1. Goal and scope

Build an inference engine in Rust that loads GGUF and safetensors models and runs them on CPU, Vulkan, Metal and CUDA, with no llama.cpp or ggml dependency at runtime. It is meant for the Draggy desktop app. Until Draggy uses it, the keyboard-only terminal chat tool is how people run it.

The engine is written in Rust. GPU kernels are the one exception and may be written in GLSL, Metal and CUDA.

This is a product, not a prototype. Every release installs and runs on Windows, macOS and Linux. Section 3 sets the product bar, and every phase in section 10 has to meet it before it ships.

In scope:

- GGUF and safetensors loading, including sharded checkpoints and the common quantization formats.
- Text decoder models across the major architecture families (section 6).
- Four backends: CPU, Vulkan, Metal, CUDA.
- SSD expert streaming for mixture-of-experts models too large for memory (section 9), built into the engine from the start. Colibri is not a dependency of the new engine.
- Model download, verification and management.
- Automatic hardware detection and configuration.
- A terminal UI with saved chats and a reasoning on/off switch.
- A test harness that proves each model and backend matches a reference.

Draggy uses these parts of llama.cpp for text chat today, so the engine needs them before Draggy can switch a model over:

- A local HTTP server with the API Draggy already calls. This is `draggy-engine serve`. Draggy does not start it yet.
- Tool calls whose output is limited to a fixed format. `serve` knows the formats of Qwen 2.5 to Qwen 4, LFM2, Llama 3.1, Gemma 4 and NemoChonk, and reads others from the chat template.
- A second small model running next to the chat model, for summaries and small sub-agents.

Text models only for now. Vision, audio, and image and video generation are outside this plan. Draggy uses llama.cpp for document search (embeddings) and for pictures in chat with local models, and section 13 lists what happens to those two as an open question.

## 2. Principles

- llama.cpp is MIT licensed. Its code, GPU kernels included, can be ported with the copyright notice kept. Each ported file names the upstream file and commit. Draggy is Apache-2.0, which is compatible. Treat llama.cpp as the specification and the test oracle, and port kernels from it where that is faster than inventing them.
- Correctness before speed. A backend is not "done" until it passes the parity suite in section 11.
- One architecture description format. A new model should be mostly data, not a new Rust module.
- Unsafe code stays in small, named modules. The workspace sets `unsafe_code = "forbid"` today, so the new crates opt out of the workspace lint and each unsafe module carries a short safety note.
- Add dependencies only where the alternative is writing a parser or codec by hand.
- Decode speed is bound by memory bandwidth. Tokens per second is roughly achieved bandwidth divided by the bytes read per token. Kernel work should target that bound first, and fancy features second.

## 3. Product requirements

These apply from the first release, not as a hardening pass at the end.

**Distribution**
- One unsigned binary per platform: Windows x64 and arm64, macOS arm64, Linux x86_64 and arm64. Each ships as a plain archive. There is no code signing or notarization.
- The engine never checks for updates by itself (Draggy's no-telemetry rule). Used on its own, the user updates it. Inside Draggy, the app is meant to install and update it, as it does with llama.cpp today.
- GPU libraries load at runtime. A missing CUDA driver, Vulkan loader or Metal device makes that backend unavailable and the next one is used, with the reason shown. It never crashes at start.
- Reproducible release pipeline in CI, with checksums published for every artifact.

**Reliability**
- Out-of-memory is handled before it happens. The engine estimates weights, KV cache and scratch space from the model and the device, and refuses or reduces the context with a plain message when it will not fit.
- Cancelling a generation takes effect within one token. A crashed or killed run never corrupts a chat: the database writes in transactions and the journal survives power loss.
- GPU device loss and driver resets are caught and reported. The session stays open and the user can retry on another backend.
- Every error has a short human message, a stable code and a log line with detail. No panics reach the user.

**Hardware and models**
- Automatic detection of CPU features, core topology, RAM, GPUs, VRAM and disk speed, then a chosen backend, layer split and context size. The `hardware_probe`, `vram_probe` and `cpu_topology` modules in the Draggy `engine` crate are a reference, and the new code ports their logic where it fits.
- Model management: search and download from Hugging Face with resume, SHA-256 verification, disk-space checks, a local library with sizes and quant types, and removal. Downloads happen only on explicit user action.
- A model that fails to load names the cause: unsupported architecture, unsupported quant, not enough memory, corrupt file, or missing tokenizer.

**Security and privacy**
- No telemetry, no accounts, no network access except user-requested model downloads.
- Model files are untrusted input. The GGUF and safetensors readers are bounds-checked, fuzzed in CI, and never execute code from a model (no pickle). Chat templates run in a sandboxed template engine with no file or network access. They run in a program of their own, which ends when a template takes too long or too much memory.
- Local data stays in one documented directory and can be exported or wiped with one command.

**Quality bars**
- Performance budgets per backend, checked in CI against recorded baselines, with a regression failing the build.
- A support matrix of OS, terminal, GPU vendor and driver version, tested before each release. For the terminal: Windows Terminal, conhost, PowerShell, macOS Terminal, iTerm2, and common Linux terminals.
- Accessibility: all features reachable by keyboard, a high-contrast theme, no color-only meaning, and a plain non-TUI mode for screen readers and pipes.
- Semantic versioning and a stable on-disk format for chats with migrations tested from every earlier version.

## 4. Crate layout

The project is its own Cargo workspace in `draggy-engine/`, separate from the Draggy apps and their `engine` crate. Draggy is meant to start it as its own program, the way it starts llama-server today:

| Crate | Contents | Unsafe |
| --- | --- | --- |
| `infer-core` | formats, tokenizer, chat templates, model specs, graph IR, memory planner, KV cache, sampler, CPU backend, expert streaming | mmap, SIMD and direct IO modules only |
| `infer-cuda` | CUDA backend | yes, isolated |
| `infer-vulkan` | Vulkan backend and SPIR-V shaders | yes, isolated |
| `infer-metal` | Metal backend and MSL shaders (macOS only) | yes, isolated |
| `infer-cli` | TUI, chat storage, command line, HTTP server | none |

Backends implement one trait defined in `infer-core`. They are compiled in behind Cargo features and detected at runtime, so one binary can carry several.

## 5. Engine design

### 5.1 Model loading

- One loader reads GGUF and safetensors. GGUF gives metadata and tensors in one file. Safetensors needs `config.json`, `tokenizer.json` and, for sharded repos, `model.safetensors.index.json` and its `weight_map`.
- A per-family tensor-name table maps checkpoint names onto the engine's names.
- GGUF header: magic `GGUF`, version 3, tensor count, metadata count, 13 metadata value types, alignment from `general.alignment` (default 32). All tensor offsets are aligned.
- The CPU uses the weights where the file is mapped. For a card, 4 threads read them from the file and copy them, while the kernels are checked on data of their own. The card is opened while the header and the tokenizer are read. The log says how long each part takes.
- Quantization is dispatched per linear layer. Dequantize-on-load is the fallback for any format without a native kernel.

### 5.2 Quantization formats

Native kernels, in priority order: F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, then MXFP4 and the IQ family. Block sizes confirmed from `ggml-common.h`: q4_0 is 18 bytes per 32 weights, q8_0 34 per 32, q4_K 144 per 256, q5_K 176 per 256, q6_K 210 per 256, iq4_nl 18 per 32, mxfp4 17 per 32.

Checkpoint formats from safetensors, added after GGUF works: FP8, MXFP4 (gpt-oss), GPTQ, AWQ and compressed-tensors. Config keys for GPTQ, AWQ and bitsandbytes were not researched (U).

### 5.3 Execution model

Static graph per batch shape, with a liveness-based arena allocator. This is how ggml works: build the graph, plan buffer reuse, assign nodes to devices, insert copies at device boundaries, run. Re-plan only when the shape changes. Decode (one token) and prefill (a batch of tokens) are two shapes.

The op set is small, about 25 ops: embedding lookup, RMSNorm, LayerNorm, quantized matmul, activation quantization to Q8_1, RoPE, KV write, flash attention (or matmul, softmax, matmul), softmax, scale, add, mul, SiLU, GELU, fused SwiGLU, concat, copy, cast, argmax, top-k, softcap, reduce, clamp. Views, reshapes and transposes cost nothing. Hybrid models add a convolution, a Mamba2 scan and a Gated DeltaNet recurrence.

### 5.4 Kernels

Strategy, per the kernel research:

- Quantized matvec for decode and quantized GEMM for prefill, both with dequantization in registers and an int8 dot product (dp4a on CUDA, SDOT or i8mm on ARM, VNNI on x86). This is the largest speed lever.
- Flash attention, with split-KV flash-decoding for long contexts.
- Fusion of norm, RoPE and activation where it removes memory traffic.
- Vulkan uses GLSL compiled to SPIR-V at build time, with `VK_KHR_cooperative_matrix` where the driver offers it, and `VK_NV_cooperative_matrix2` on NVIDIA cards.
- Vulkan does not define which invocation holds which element of a cooperative matrix, and the kernels rely on it. So every model load runs the matrix and attention kernels on random data and compares them with the CPU. Kernels that compute wrongly give way to others.
- On an RTX 4070 laptop with 8 GB the kernels for `VK_NV_cooperative_matrix2` read a prompt of 512 tokens at 16,976 [15,914-19,094] tokens per second, and the integer kernels at 6,582 [6,412-6,905]. In the same run llama.cpp read it at 15,149 [14,802-16,039] on Vulkan and at 16,104 [15,335-18,117] on CUDA. The answers were as close to llama.cpp on the CPU as those of its own GPU builds. (Llama 3.2 1B Q4_K_M, medians of 5 runs)
- NVIDIA's driver took 34 seconds to compile those kernels one after the other. They now compile in the background on 8 threads while the integer kernels answer. On that laptop this takes about 10 seconds, and the first token of a first start comes after 2,527 ms [2,485-2,757]. Without these kernels it comes after 2,581 ms [2,510-2,603].
- With its kernels in the driver's cache, the engine gives the first token of a prompt of 512 on that laptop after 1,712 ms [1,701-1,716]. In a separate run before the parts of a model loaded at the same time, it was 2,386 ms [2,364-2,388]. From the start of the program to the first text, the engine takes 1,722 ms [1,692-1,774], llama.cpp b13648 with Vulkan 2,092 [2,070-7,812] without its warm-up and 2,269 [2,240-2,346] with it, and with CUDA 1,655 [1,574-1,784] and 1,669 [1,657-1,680]. So the engine starts faster than the Vulkan build and about as fast as the CUDA build, which is slightly ahead in the median. Loading takes about 771 ms of that, and the log doesn't cover the other 900 or so yet. The 771 ms are the median of all starts in that run and the 1,712 ms the median of three, so the 900 ms are an estimate.
- WebGPU and WGSL are not used for hot paths. Cooperative matrices were still in progress in the spec as of mid-2026.

### 5.5 KV cache and attention

- Contiguous per-layer buffer, sized at load. Paging adds little for one user.
- KV quantization (q8_0, q4_0) as an option. It saves memory, not time, and q4_0 costs quality. Quantized V needs flash attention.
- Per-layer attention kinds: full, sliding window, local/global mix, attention sinks, softcap, MLA latent cache.
- Recurrent state cache for Mamba2 and Gated DeltaNet layers, checkpointed so a chat can resume without a full replay.
- Prefix reuse between turns: keep the cache for the shared prefix of the previous prompt and prefill only the new tokens.

### 5.6 Sampling

Pipeline order follows llama.cpp: penalties, DRY, top-n-sigma, top-k, typical, top-p, min-p, XTC, temperature. Mirostat is a standalone mode. Top-k runs on the device and only k logits cross to the CPU. Grammars and JSON schemas are followed by `grammar.rs` and `schema.rs` in `infer-core`. They check the sampled token, and rule out the tokens that do not fit only when it fails. llguidance was the first idea. Its Rust crate does not read GBNF, which is what Draggy sends.

### 5.7 Tokenizers and chat templates

- Tokenizers: the `tokenizers` crate for `tokenizer.json`, plus a reader for the vocabulary embedded in GGUF. Pitfalls from GGUF-embedded vocabularies are untested (U).
- Templates: `minijinja` with shims for the HF differences. `tojson` must match Python's `json.dumps` (sorted keys, spaces), `strftime_now` uses local time, and HF's `trim_blocks` and `lstrip_blocks` settings apply.
- A template that fails to render stops the chat with a clear error. It does not fall back to a guessed format.

### 5.8 Reasoning on and off

- Templates take a flag: `enable_thinking` for Qwen3 and relatives, `thinking` for DeepSeek hybrids, and a reasoning-effort line in the system message for gpt-oss. The flag set per family lives in the model spec.
- Output parsing is a streaming state machine with three input shapes: `<think>...</think>` spans, gpt-oss harmony channels (`analysis`, `commentary`, `final`), and a separate reasoning field. Reasoning text is stored apart from the answer.
- The TUI shows reasoning as a collapsed block. A key toggles it. A second setting turns thinking off at the template level so the model skips it.
- For gpt-oss, prior-turn analysis is dropped once a turn ends in `final`.

## 6. Architecture coverage

The matrix below groups families by the components they share. Each row is one implementation milestone. Values come from HF `config.json` files read by the research agent; Llama 4 and a few others were not verifiable (gated or secondary sources only).

| Step | Components added | Families unlocked |
| --- | --- | --- |
| A | GQA, RoPE (plain, YaRN, LongRoPE, partial, NoPE flag), RMSNorm, SwiGLU, tied/untied embeddings | Llama 3, Mistral, Ministral, Phi-4-mini, SmolLM3, Olmo 3 |
| B | QK-norm, per-layer sliding-window masks, dual RoPE, logit softcap, attention bias, sinks | Qwen3 dense, Gemma 2/3/4, GLM-4.5 attention, MiniMax-M2 attention, gpt-oss attention |
| C | MoE: softmax and sigmoid routing, shared experts, bias correction, group-limited routing, routed scale | Qwen3 MoE, GLM-4.5, MiniMax-M2, gpt-oss, Mixtral, Llama 4 (U) |
| D | MLA: low-rank Q and KV, decoupled RoPE | DeepSeek V3/V3.2, Kimi K2, GLM-5 (U) |
| E | Gated DeltaNet and its recurrent state | Qwen3-Next, Qwen3.5/3.6, Kimi Linear |
| F | Mamba2 and short convolution | Granite 4 hybrid, Nemotron-H, Falcon-H1, LFM2 |
| G | MTP heads, DeepSeek V4 compressors and hyper-connections, RWKV | speculative decoding, DeepSeek V4, RWKV |

Per-family notes the plan must carry:

- Gemma 4: 5:1 sliding/global mix (confirmed at 31B only), global head dim 512, dual RoPE bases, final softcap 30, GELU-tanh.
- gpt-oss: alternating sliding window 128 and full attention, YaRN, attention bias, `swiglu_limit` 7, 128 experts with top-4. Sinks and router activation need confirming (U).
- DeepSeek V3.2: 256 experts top-8 plus one shared, sigmoid routing with bias, 8 groups limit 4, routed scale 2.5, first 3 layers dense, DSA indexer, MTP.
- Qwen3.5: three Gated DeltaNet layers per full-attention layer, partial rotary 0.25, interleaved mRoPE sections, MTP head, vision tower.
- Granite 4 hybrid: 36 Mamba2 layers and 4 attention layers, NoPE, muP multipliers.
- DeepSeek V4: the most exotic spec seen. Compressed attention, hash routing in early layers, FP4 experts. It comes last.

Each model is a spec file: `model_type` and `architectures` select a composition of blocks, plus quirks (tensor remaps, template flags, special tokens). Adding a family that reuses existing blocks should take a spec and a parity test, not new kernels.

## 7. Backends

| Backend | Approach | Notes |
| --- | --- | --- |
| CPU | `std::arch` intrinsics with runtime dispatch (AVX2, AVX-VNNI, AVX-512, NEON and SDOT today, i8mm later), own threads, products in blocks of rows and tokens | Reference for the parity suite. `gemm` crate only for float GEMM. |
| Vulkan | `ash`, GLSL to SPIR-V at build time, cooperative matrix when profitable | The portable GPU path for AMD, Intel and NVIDIA on Windows and Linux. |
| Metal | `objc2-metal`, MSL compiled at build time on macOS, simdgroup matrices | Whether `objc2-metal` exposes simdgroup matrices is unverified (U). |
| CUDA | `cudarc` with dynamic loading, NVRTC or prebuilt cubin | No toolkit needed at build time. Never bundle `libcuda`; load the user's driver. Check the EULA's redistribution list before shipping NVRTC. |

Dense models that do not fit on the card keep some layers in RAM, with copies inserted at the boundary. Mixture-of-experts models are split by expert instead (section 9.4). Multi-GPU is not planned.

## 8. Terminal tool

`infer-cli`, keyboard only, no tools.

- Stack: `ratatui` (0.30.x seen) with its `crossterm` backend. On Windows, forward only `KeyEventKind::Press`, because crossterm also emits Release events there. Wrap each frame in synchronized-update escape codes to avoid flicker (U on whether ratatui already does this).
- Markdown: `tui-markdown` over `pulldown-cmark`, with `syntect` using the `default-fancy` feature to avoid building Oniguruma on Windows.
- Input: `tui-textarea`. Enter sends, Shift+Enter or Ctrl+J inserts a newline, Esc cancels generation.
- Layout: chat pane, input box, status line showing model, backend, tokens per second, context use and the reasoning setting.
- Keys, kept configurable: Ctrl+R toggle reasoning visibility, Ctrl+T toggle thinking on or off for the next turn, Ctrl+N new chat, Ctrl+O chat picker, Ctrl+P command palette, Ctrl+Q quit. Slash commands for `/model`, `/system`, `/temp`, `/export`, `/clear`.
- Async: a render loop on the main thread, the engine on its own thread, tokens delivered by channel.
- Storage: SQLite in WAL mode through `rusqlite` with the `bundled` feature. Tables for conversations, messages (`parent_id` for branches and regenerations, role, content, reasoning, created time) and settings. Full-text search through FTS5 if the bundled build enables it (U, check `compile_options`). Export to Markdown.

## 9. SSD expert streaming

Mixture-of-experts models far larger than memory run by keeping dense weights (attention, norms, embeddings, router, shared experts) resident and reading routed experts from disk as the router picks them. Colibri (a pure-C engine, v2.0.0) does this today as a separate process. The new engine builds it in, so streamed models use the same loader, backends, sampler, templates and TUI as every other model.

### 9.1 Speed ceiling

Tokens per second is at most disk bandwidth divided by (routed bytes per token times the miss rate). Using the colibri catalog's per-token figures and an 80 percent cache hit rate on a 7 GB/s drive:

| Model | Routed GB per token | 7 GB/s, 80% hit | 3 GB/s, 80% hit | 3 GB/s, no cache |
| --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | 1.6 | 22 | 9.4 | 1.9 |
| DeepSeek V4 Flash | 5.5 | 6.4 | 2.7 | 0.55 |
| GLM-5.2 | 11 | 3.2 | 1.4 | 0.27 |
| Kimi K3 | 25 | 1.4 | 0.6 | 0.12 |

This is arithmetic. It ignores compute limits (Apple's flash-streaming prototype was compute-bound near 4.4 tok/s), and consumer NVMe drives hit 7 GB/s only on large sequential reads; 4 KB random reads at queue depth 1 run near 70 to 80 MB/s. The catalog's Kimi K3 figure also conflicts with Colibri's own published timing (about 9.4 s per token at 6.3 GB/s implies roughly 59 GB per token, not 25). Several catalog values are flagged as estimates. The engine measures real bytes per token and hit rate and shows them, and no tok/s number appears in the UI or docs that was not measured.

### 9.2 Design

- **File layout.** A converter writes each layer's experts expert-major: every expert contiguous, 4 KB aligned, quantized (about 2.2 MB per Q4 expert). Dense weights and routers go in a separate resident file. For GGUF input, interleaved expert tensors cause heavy page amplification (one report measured 111 times), so the converter relays them out. Conversion is resumable, checks free disk space first, shows progress, and verifies a SHA-256 per shard.
- **Reads.** Windows: overlapped `ReadFile` with `FILE_FLAG_NO_BUFFERING`, queue depth 8 to 32, one batch per layer. DirectStorage is evaluated against this path; no head-to-head comparison was found (U). Linux: `O_DIRECT` with io_uring, falling back to `pread` threads. macOS: `F_NOCACHE` reads on a dispatch queue. mmap is not used for experts.
- **Overlap.** While layer L computes, layer L+1's experts load into a second buffer.
- **Prediction.** The previous layer's router output (or a pre-attention predictor) selects what to prefetch. A wrong guess falls back to exact routing and reads the missing experts, so output is never affected.
- **Cache.** Hot experts chosen by a calibration run are pinned in VRAM. The rest live in a RAM cache with an LFU and LRU hybrid. Sizes derive from the hardware probe. LFU beat LRU in one published table; the policy is tuned per model on real traces.
- **Exactness.** Routing is exact by default. Colibri's lossy mode (`CACHE_ROUTE` with `TOPP=0.7`, which cut disk reads by 30 to 40 percent) is an opt-in setting labelled as lossy.
- **Compute.** Experts run on whichever device holds them. The CPU backend runs cold experts directly, and the GPU backends run pinned ones. The same quantized matvec kernels from section 5.4 serve both.

### 9.3 Product behavior

- Before loading a streamed model, the app runs a short disk benchmark and shows an expected speed range. It warns when the drive is too slow to be usable and says so before a multi-hundred-gigabyte download.
- Minimum requirements are checked against colibri's published ones as a starting point: 8 GB RAM, 22 GB disk for the smallest catalog model.
- Network and external drives, and WSL paths under `/mnt/c`, are detected and flagged because they cripple throughput.
- `--stats` and the status line show hit rate, bytes per token, disk throughput and queue depth.
- Streamed output is tested bit-identical to the same model run fully in memory with exact routing.
- Disk errors during generation stop the turn with a clear message and keep the chat intact.

### 9.4 Weights on the card, in RAM and on the SSD

This is a fixed requirement. (Lucki, 2026-12-24) A model's weights can lie in three places at once: the card's memory first, then RAM, then the SSD. The GPU and the CPU both compute. Dense models that do not fit on the card overflow to RAM. Mixture-of-experts models stream their experts. The hot ones are cached on the card and the rest are read from RAM, or from the SSD when the model is larger than RAM.

Card and RAM together come first. The SSD comes second.

| Where the weights lie | What it needs | Compared with | Passes when (proposed) |
| --- | --- | --- | --- |
| All on the card | The whole-token GPU graph | llama.cpp on the same card, the faster of Vulkan and CUDA | Section 14 |
| Card and RAM, dense model | A split by layer that is chosen from measured free memory and measured speeds | llama.cpp with the arguments Draggy uses, which fit the layers automatically | Section 14 |
| Card and RAM, experts streamed | An expert cache on the card with a rule for what to evict. Prefetching the experts the next layer is likely to need. For each expert that is not on the card, a choice between copying it there and computing it on the CPU, made from measured copy and compute times | llama.cpp with `--moe-cache-fit` | Section 14. The aim is to be clearly faster |
| Card, RAM and SSD, experts streamed | All of the above, plus a second cache in RAM with its own eviction rule, and reads that bypass the system's file cache (section 9.2) | Colibri, and llama.cpp's own expert cache when it reads from the drive, whichever is faster | Section 14, and the output is identical to the same model run fully in memory |

No part of the engine may assume that all weights sit in one buffer or on one device. The Vulkan graph already takes a buffer and an offset for each matrix.

## 10. Phases and release gates

**Order of work.** Lucki set this order on 2026-12-24. Where it differs from the table below, this list wins.

1. **Whole tokens on the GPU through Vulkan**, for AMD cards and the NVIDIA 40 series. The first version runs one model type.
2. **A test on Lucki's RTX 4070 with 8 GB**, against llama.cpp on Vulkan and on CUDA. The result decides whether CUDA kernels are worth writing before anything else.
3. **The CPU.** Done for K-quants on x86-64. AVX2, AVX-VNNI and AVX-512 are detected at run time. On a Ryzen 9 PRO 8945HS with 8 threads, Llama 3.2 1B Q4_K_M reads a prompt of 512 tokens at 1,072 [1,061-1,073] tokens per second and generates at 63.0 [62.1-64.0]. llama.cpp's CPU build is fastest with `--repack 0` and does 888 [878-953] and 62.4 [49.3-63.3]. Its default does 652 [644-667] and 59.6 [55.9-62.3]. With AVX2 alone the engine does 679 [669-691] and 63.8 [61.0-64.1], and llama.cpp with `--repack 0` 550 [542-555] and 60.4 [58.9-62.1]. The mean KL against llama.cpp is 0.0029 over 2,295 tokens. llama.cpp's own AVX2 and Zen 4 builds differ by 0.0028. Memory speed limits generation in both.
4. **A large mixture-of-experts model that does not fit on the card**, with the card and RAM together (section 9.4). The target is Qwen4-35B-A3B in Q4 on 8 GB of video memory and 32 GB of RAM. Its type, `qwen4exp`, is the hardest on the list below. It runs on the CPU. The first run of the real file (UD-Q4_K_M, on a PC with too little free memory) gave the same 8 words as llama.cpp, with a mean KL of 0.025, and 0.013 to 0.015 over 255 tokens. The usual limit is 0.02, so it needs a second, longer run. The speed is not measured yet.
5. **The SSD** as the third place for weights.
6. **Every model on Draggy's suggested list** (below).
7. **The rest of what llama.cpp does for text generation and embeddings.** The model that Draggy searches documents with, nomic-embed-text v1.5 (`nomic-bert`), runs on the CPU through the library, `draggy-engine embed` and `serve --embedding`. ModernBERT models such as Bekko Embedding (`modern-bert`) run there too. Draggy uses neither yet.
8. **Following llama.cpp's updates.** A job on a low-cost model proposes a port when llama.cpp changes. A port is accepted only when the answers and the speed pass the tests in sections 11 and 14. This is a plan. Nothing is set up, and it needs its own decision on accounts, cost and where the GPU tests run.

Macs and older cards come after the speed work. Image generation (sd-server in Draggy) comes much later.

**Draggy's suggested models.** The list is in Draggy's `app/src/modelRecommendations.ts`, as proposed in [pull request 630](https://github.com/Lucki74/draggy/pull/630), and may still change. The types come from the files on Hugging Face on 2026-12-24. The missing parts come from reading llama.cpp's code for each type at commit 4ad6576. The engine runs seven of these eight types today, `qwen35`, `qwen4exp`, `minicpm5_moe`, `gemma4`, `nemochonk`, `lfm3` and `muse-glimmer`, on the CPU and for text only. Tiny made-up models of the first two and the text part of MiniCPM-OCR 1.0, which has the type `qwen35`, match llama.cpp. Qwen3.5-2B Q4_K_M does too. On an Intel Core i9-14900HX it chose the same token as llama.cpp b13648 in all 16 greedy steps with a mean KL of 0.0036, and over 510 tokens of text the mean KL was 0.0041. That was a build from before the CPU kernels were rewritten. The 4B file on this list has not been run yet. Qwen4-35B-A3B has had a first short run (item 4 above). The tokenizer and chat template of MiniCPM5 match llama.cpp. For `gemma4`, two made-up models, the tokenizer, the chat template and Gemma 4 E2B match llama.cpp. Nemotron 3.5 Bolt E4B itself has not been run. For `nemochonk`, three made-up models, the tokenizer and the chat template match llama.cpp. LFM3 1.7B Q4_K_M itself matches llama.cpp, with its tokenizer and chat template ([REFERENCE.md](REFERENCE.md#how-correctness-is-checked)). The tokenizer and chat template of Muse Glimmer match as well, but only made-up models of its type have run. The tokenizer and chat template of DeepSeek V4.1 Flash have not been checked.

| Model | Type | What the engine lacks |
| --- | --- | --- |
| Qwen4 35B-A3B (first, it is the pick for Lucki's PC) | `qwen4exp` | A GPU version, a split between the card and RAM, pictures, and the extra layer that guesses the next tokens |
| Qwen 3.5 4B | `qwen35` | A GPU version, pictures, and the extra layer that guesses the next tokens |
| NemoChonk Nano 95B-A7B | `nemochonk` | A GPU version, the extra layer that guesses the next tokens, and a run of the real file, whose smallest version is 21.5 GB. It runs on the CPU |
| LFM3 1.7B | `lfm3` | A GPU version. It runs on the CPU |
| Nemotron 3.5 Bolt E4B | `gemma4` | A GPU version, pictures and sound |
| MiniCPM5 15B-A2.5B | `minicpm5_moe` | A GPU version and a run of the real file, which is 9.1 GB. It runs on the CPU |
| Muse Glimmer 1.5 30B | `muse-glimmer` | A GPU version, reading its tool calls, and a run of the real file, whose smallest version is over 10 GB. It runs on the CPU |
| DeepSeek V4.1 Flash | `deepseek41` | Sparse attention with a cache shared between layers, hyper-connections, n-gram tables. It is larger than RAM and video memory on most PCs, so it also needs the SSD |

Qwen 3.5, NemoChonk and Qwen4 share the linear attention, so that is built once, on Qwen 3.5. It exists for the CPU (`crates/infer-core/src/delta_net.rs`), and so do the expert layers of Qwen 3.5 (`qwen35moe`), which Qwen4 has as well. What such layers remember of a text is in `memory.rs`, which the short convolutions of LFM3 (`short_conv.rs`) use as well. The parts that only Qwen4 has are in `hyper.rs`, `ngram.rs` and `block_index.rs` next to it. The linear attention of NemoChonk writes three times per token and has a file of its own (`delta_product.rs`), and so does its index (`token_index.rs`). LFM3, MiniCPM5 and Muse Glimmer share the gate (`gate.rs`). It has one value per head in LFM3 and one per element in the other two.

**What can be won.** When a model fits on the card, memory speed limits generation, and llama.cpp already gets close to that limit. Equal generation speed is the realistic result there. The gains to look for are the start, prompt reading, memory use, and mixture-of-experts models that do not fit on the card. The last one has not been measured. This plan promises no figure that has not been measured.


Every phase ends in a tagged release that meets section 3. There is no "internal prototype" step: a phase that cannot ship to users is split until it can. Effort figures assume one experienced engineer working full time with agent help. They are guesses; no source gave figures for comparable projects.

| Phase | Delivers | Release gate | Starts after | Effort |
| --- | --- | --- | --- | --- |
| 0 Foundation | Workspace crates and CI. Build and packaging pipeline for all five targets. Error taxonomy, logging, config and data directory. GGUF and safetensors readers with fuzz targets. Tokenizer and template engine. Hardware probe port. CPU decode for one Llama model. Parity harness and benchmark harness. | Archives unpack and run on all three OSes. Logits match llama.cpp on a 1B model. | none | 6 weeks |
| 1 CPU product | All native quant formats (F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, then MXFP4 and IQ). Step A architectures. Sampler. TUI, chat storage with migrations, reasoning toggle, plain mode. Model manager with verified downloads. | First public release. Step A models pass parity at every quant. Terminal support matrix passes. | 0 | 7 weeks |
| 2 MoE and models | Steps B and C: Qwen3, Gemma 2 to 4, gpt-oss, GLM-4.5, MiniMax-M2, Mixtral, MoE routing variants. | Parity on CPU for every listed family. | 1 | 8 weeks |
| 3 Streaming | Section 9 on CPU: expert converter, direct IO on three OSes, prediction, cache, disk benchmark, stats. | A model larger than RAM runs. Output identical to the in-memory path. Throughput within 20 percent of the section 9.1 ceiling for the measured hit rate. | 2 (needs step C) | 8 weeks |
| 4 Vulkan | Backend, kernels, cooperative matrix path, runtime micro-benchmark, driver quirk table. | Parity and speed target on at least one AMD, one Intel and one NVIDIA GPU. | 1 | 8 weeks |
| 5 Metal | Backend, MSL kernels, simdgroup matrices. | Parity and speed target on M-series Macs. | 1 | 7 weeks |
| 6 CUDA | Backend with CUDA graphs. | Parity and speed target on at least two NVIDIA generations. | 1 | 7 weeks |
| 7 GPU streaming | Pinned VRAM expert set and GPU compute for streamed experts on all three GPU backends. | Streamed models faster with a GPU than CPU only, on each backend. | 3 and 4, 5, 6 | 5 weeks |
| 8 Deep models | Step D (MLA), E (Gated DeltaNet), F (Mamba2 and convolution): DeepSeek, Kimi, Qwen3-Next and 3.5/3.6, Granite, Nemotron-H, Falcon-H1, LFM2. Runs on every backend and in streaming. | Parity on every backend. | 2 | 10 weeks |
| 9 Speed | Speculative decoding (n-gram, then MTP), reused command buffers and graphs, prefix cache tuning, KV quantization. | Documented gains against the recorded baselines, no parity regressions. | 4, 5, 6 | 6 weeks |
| 10 Long tail | Step G (MTP heads, DeepSeek V4, RWKV) and any family released since. | Per family. | 8 | open ended |

Phases 3 to 6 run in parallel after phase 2 stabilizes the backend trait. With two people the calendar time drops to about eight months; with one it is closer to fourteen. The release gates are what keep a long project honest: if the work stops after any phase, the result is still a shippable product.

Speed targets are set per backend after the first measurements, against llama.cpp on the same machine. Community reports put llama.cpp's Vulkan path at roughly 0.7 to 1.0 times its CUDA path, so parity with llama.cpp Vulkan is a realistic Vulkan target, and beating CUDA there is not.

## 11. Correctness and testing

- **Reference comparison.** Run each model in llama.cpp and in the new engine, dump final logits for fixed prompts, and compare. `llama-perplexity` can save base logits and report KL divergence, top-p agreement and RMS change (`--kl-divergence-base`). KL divergence per quantization type is the headline metric. Thresholds come from the first measurements, not guesses made now. The README lists the models compared so far.
- **Layer diffing.** Per-layer activation dumps for finding where a model diverges.
- **Golden tests.** Fixed prompt, greedy decoding, expected first N tokens, for every supported family.
- **Kernel tests.** Every kernel against the CPU reference on random inputs, per quant type and shape, in the spirit of llama.cpp's `test-backend-ops`.
- **Streaming tests.** Streamed run against the in-memory run, bit identical with exact routing. Fault injection for slow, failing and disappearing disks.
- **Parser fuzzing.** `cargo-fuzz` on the GGUF, safetensors, tokenizer and template inputs. Runs in CI on every change to those modules.
- **Storage tests.** Migration tests from every earlier chat database version, kill-during-write tests.
- **CI.** CPU tests on every push on all three OSes. GPU tests on self-hosted runners with at least one machine per vendor. Lavapipe (software Vulkan) covers Vulkan code paths without a GPU, though its cooperative-matrix support is unverified (U).
- **Benchmarks.** Prefill and decode tokens per second per model, quant and backend, recorded to a file. A regression beyond a set threshold fails the build.
- **Release checklist.** The support matrix from section 3 is run by hand on real machines before each tag.

## 12. Risks

- **Scope.** Matching llama.cpp across four backends and every family is a multi-year effort. The release gates mean each phase is a product, so stopping early still leaves something good.
- **Moving target.** New architectures keep arriving. The spec-driven design and the parity harness exist to make each one cheap.
- **Streaming performance.** The ceilings in section 9.1 are arithmetic and consumer SSDs vary. Prediction accuracy figures in the literature (93 to 97 percent) are self-reported. Phase 3 measures first and the UI only shows measured numbers.
- **Driver behavior.** Vulkan drivers vary, and some over-advertise cooperative matrices. Plan for per-driver quirks and a runtime micro-benchmark.
- **Licensing.** Keep llama.cpp's MIT notice with every ported file. Check the CUDA EULA redistribution list before bundling libraries. Do not bundle `libcuda`. Avoid GPL dependencies. Confirm the colibri license before porting any of its code.
- **Unsafe code.** GPU, SIMD and direct IO need it. Keeping it in small modules with safety notes limits the review surface.
- **Research quality.** Many findings rest on secondary sources. Items marked (U) are verified against primary sources before they drive a decision.

## 13. Decisions

### Decided

1. **What the engine is for.** It is meant for the Draggy desktop app. (Lucki, 2026-12-24) It covers text models only for now. It has its own repository, releases and site (engine.draggy.org), and moves into the main Draggy repository as `/engine` later, in one commit.
2. **Language.** GPU kernels may be written in GLSL, Metal and CUDA. The rest stays Rust. (Lucki, 2026-12-24)
3. **When the engine is good enough.** Equal speed is enough to replace llama.cpp if memory use and the time to the first token are better. Faster is the aim. Section 14 has the checks. (Lucki, 2026-12-24)
4. **Gate machines.** Lucki's Windows PC with its AMD integrated GPU (Vulkan, CPU), an NVIDIA RTX 4070 with 8 GB (CUDA and Vulkan) and 32 GB of DDR5 RAM. No Mac is available, so the phase 5 Metal gate needs a Mac before it can close. Intel Vulkan has no machine either.
5. **CUDA build.** No CUDA toolchain on build machines. Kernels load through `cudarc` at runtime, from prebuilt PTX/cubin files checked into the repo or compiled with NVRTC on the user's machine.
6. **Order of work and target.** AMD and NVIDIA 40 series cards and the CPU come first, then Qwen4-35B-A3B on 8 GB of video memory and 32 GB of RAM. Section 10 has the full order. (Lucki, 2026-12-24)
7. **Three places for weights.** The card, RAM and the SSD, used together by the GPU and the CPU. Section 9.4 has the details. (Lucki, 2026-12-24)

### Open

1. **Removing llama.cpp from Draggy.** Star has not agreed to it. Until Star and Lucki agree, llama.cpp stays in Draggy, whatever the measurements say.
2. **Removing Colibri from Draggy.** Star has not agreed to this either. Colibri stays until that is settled.
3. **Document search and pictures.** Both use llama.cpp in Draggy. The engine could learn them, llama.cpp could stay for them, or Draggy could drop them.
4. **Which small model types come before Qwen4-35B-A3B.** The proposal is Qwen 3.5 (`qwen35`), because Qwen4 shares its linear attention, and then Gemma 4 (`gemma4`).
5. **The exact numbers in section 14.** Lucki decided the rule. The numbers are proposals.
6. **Machines nobody has.** There is no tester for Macs, separate AMD cards or Intel cards. Hardware that nobody can test does not pass.
7. **Following llama.cpp's updates.** Lucki wants it after the ports are done. Nobody has decided which accounts it uses, what it may cost or where its GPU tests would run.
8. **Release platforms.** Not answered. The working assumption is all five targets from phase 0.

## 14. The bar for replacing llama.cpp

The comparison is made per pair, which means one model file on one kind of hardware. The opponent is the llama.cpp build that Draggy ships on the day of the test, started with the same arguments Draggy uses. A pair that has not passed keeps using llama.cpp. Passing this bar does not remove llama.cpp from Draggy. That is open question 1 in section 13.

The rule is decided: equal speed is enough if memory and first token are better, and faster is the aim. The numbers below are proposals.

| Check | Passes when |
| --- | --- |
| Generation speed | At least 0.97x llama.cpp. The aim is 1.03x or more. |
| Prompt reading at 512, 8,000 and 32,000 tokens | The same, at every length. |
| First token for a new prompt, a follow-up message and a cold start | At most 0.97x llama.cpp's time, with the whole 95% range below 1.00. |
| Peak memory (RAM and video memory) | Lower than llama.cpp. |
| Same answers | See below. |
| Stability | 2 hours of mixed chats without a crash or a wrong stop. |

**Models to test, proposed.** On the RTX 4070 with 8 GB, only the smallest of these fits on the card. File sizes are from Hugging Face on 2026-12-24. The last column is an estimate. It assumes about 2 GB of the card stays free for Windows, which is what Draggy reserves there. The KV cache needs room as well.

| Hardware | Model and file | File size | On an 8 GB card |
| --- | --- | --- | --- |
| RTX 4070 8 GB | Qwen3.5 9B, UD-Q4_K_XL | 5.6 GiB | Just fits, with a short context |
| RTX 4070 8 GB | Gemma 4 12B, UD-Q4_K_XL | 6.9 GiB | Does not fit whole. Some layers run on the CPU |
| RTX 4070 8 GB | gpt-oss 20B, MXFP4 | 11.3 GiB | Does not fit. Experts stay in RAM |
| RTX 4070 8 GB | Qwen3.6-35B-A3B, UD-Q4_K_XL | 20.8 GiB | Does not fit. Experts stay in RAM |
| AMD graphics through Vulkan | Qwen3.5 4B, Gemma 4 E4B, Qwen3.6-35B-A3B | | Shares system RAM |
| CPU only | Qwen3.5 2B and 4B, Gemma 4 E4B | | |

Qwen3.8-Flash-Next was on an earlier list. Its smallest file in Draggy's catalog is about 90 GB, more than the 40 GB of RAM and video memory in Lucki's PC together. It can only run there by reading experts from disk, so it belongs to section 9. The table has no fully offloaded test on NVIDIA apart from Qwen3.5 9B, so a smaller model such as Qwen3.5 4B should be added. The target Qwen4-35B-A3B joins the table once the engine can run its type.

**Measuring.** At least 10 pairs of runs with a fresh process each time, and the engine that goes first alternates. Take the ratio within each pair, then the median and a 95% bootstrap range. Repeat on a second day. Both days have to pass.

**Same answers.** First measure how far llama.cpp's CPU build and GPU build differ from each other on the same file. Over at least 2,000 tokens of varied text, the engine's mean KL divergence from llama.cpp may be at most twice that. The top choice has to agree as often as it does between the two llama.cpp builds, minus at most 0.5 percentage points. No speed counts without this check, because an engine that computes less is faster and wrong.

**Where a gain is likely.** On the one machine measured so far, a Ryzen 9 PRO 8945HS with Radeon 780M graphics, llama.cpp already uses about 90% of the CPU memory bandwidth when it generates. A model that fits in memory therefore leaves about 10% to win there. Large mixture-of-experts models that do not fit on the graphics card are where the engine could be clearly faster. That has not been tested.
