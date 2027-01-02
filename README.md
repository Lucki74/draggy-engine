<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/media/mark-dark.svg">
  <img src=".github/media/mark-light.svg" width="72" alt="The Draggy dragon">
</picture>

# draggy-engine

I make [Draggy](https://github.com/Lucki74/draggy), a desktop app that runs AI models on your own computer. The part that does the running is llama.cpp. This repository is my attempt at an engine of our own, written in Rust, that Draggy could use for text models.

It isn't there yet. Draggy still uses llama.cpp, and this is a beta you have to build yourself. It does work, though. You can chat with it in a terminal today:

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/media/chat-dark.png">
  <img src=".github/media/chat-light.png" width="720" alt="The terminal chat with Llama 3.2 1B Instruct answering a request for a haiku">
</picture>
</p>

## Why bother, when llama.cpp exists

llama.cpp is very good, and I'm not going to beat it everywhere. When a model fits in memory, the speed of that memory decides how fast it writes. On the one machine where I looked into this, llama.cpp already uses about 90% of what the memory can deliver. That leaves 10% to fight over.

Models that don't fit are another matter. A mixture of experts only uses a few of its parts for each token, so the busy parts could sit on the graphics card and the rest in RAM, or on the SSD if RAM is full too. That's where I think an engine could be clearly faster. My target is Qwen4-35B-A3B on my own PC, which has a card with 8 GB and 32 GB of RAM.

The `cuda` backend now runs Qwen4-35B-A3B IQ3_XXS with dense layers and a cached slice of experts on the card while the CPU computes misses. On an RTX 4070 Laptop GPU that reached 31.9 tokens/s during generation with F16 KV (29.5 tokens/s factual and 24.4 tokens/s prose over 128 tokens) and 0.0126 mean KL over 16 steps against llama.cpp CPU. That work is still in progress. `vulkan-graph` can already leave the experts of a model to the CPU while the card does the rest, but not for Qwen4.

There are smaller things to win on the way: a faster start, faster prompt reading and less memory.

## How I decide if it's good enough

llama.cpp is also the judge. The engine has a `parity` command that runs the same model in both and compares what they predict, token by token. It gives a number called KL divergence, where 0 means the two agree completely. I accept 0.02 at most.

Llama 3.2 1B in Q4_K_M gets 0.0013. LFM3 1.7B gets 0.0035. My first try with the big Qwen4 got 0.025, so that one hasn't passed. For a few other models, such as NemoChonk and Muse Glimmer, only tiny made-up versions have run, because nobody has tried the real files yet.

Before the engine replaces llama.cpp for a model, it needs to be about as fast, use less memory and give the first word sooner. That's checked per model and per kind of hardware. Even then, llama.cpp only leaves Draggy if everyone involved agrees.

On my numbers so far, a laptop CPU reads a prompt about 9% faster with draggy-engine than with llama.cpp at its best setting, and writing is a tie. [REFERENCE.md](REFERENCE.md#graphics-card-speed) has the graphics card results.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/media/speed-dark.svg">
  <img src=".github/media/speed-light.svg" width="720" alt="Bar charts of tokens per second on a Core i9-14900HX laptop. Reading a prompt: draggy-engine 516, llama.cpp by default 466, llama.cpp with --repack 0 381. Writing: 56.8, 54.0 and 55.8.">
</picture>

## Try it

You need [Rust](https://rustup.rs) 1.95 or newer and a C compiler, on Windows or Linux.

```bash
cargo build --release -j 4
./target/release/draggy-engine models pull bartowski/Llama-3.2-1B-Instruct-GGUF Llama-3.2-1B-Instruct-Q4_K_M.gguf
./target/release/draggy-engine chat
```

That model is about 0.8 GB. On Windows, `./start.ps1` in PowerShell 7 builds the engine and opens the chat in one step. Most of the well-known families load as GGUF: Llama, Mistral, Qwen, Gemma, Phi-3, Granite, MiniCPM, LFM3 and Command R7B. If yours doesn't, you get error `E2101`.

There's also a server for your own programs. It speaks the same format as llama.cpp's `llama-server`:

```bash
./target/release/draggy-engine serve -m model.gguf --port 8080 -c 4096
```

The word `serve` can be left out, so a program that starts `llama-server` with options can start the engine the same way.

With a Nomic Embed or ModernBERT embedding model and `--embedding`, the server turns texts into vectors for search by meaning.

The engine has no `q4_0` cache. If you start the server with `--cache-type-k q4_0 --cache-type-v q4_0`, it uses `q8_0`, which takes almost twice the memory, so you may get a smaller context than you asked for.

`run` and `chat` use the CPU unless you say otherwise. `serve` acts like llama-server when `-ngl` is left out and uses the graphics card by itself, but only if CUDA or `vulkan-graph` can run the whole model there, so on macOS it stays on the CPU. `-ngl 0` keeps it on the CPU, and `-ngl` above 0 uses the card even for part of the work. `--backend vulkan-graph` moves the whole model to the graphics card for Llama, Qwen 3, Qwen 3.5 and Gemma 3. On an NVIDIA card, `--backend cuda` now does the same for Llama, Qwen 3 and Gemma 3 models in common formats such as Q4_K_M, if they fit in the card's memory. Both are new. For other models, and always with `--backend vulkan`, only part of the work runs on the card, and that can end up slower than the CPU. `--backend auto` never picks a Vulkan driver that computes on the CPU, such as lavapipe.

[REFERENCE.md](REFERENCE.md) has every command, model family, backend and setting.

The engine has no telemetry and no accounts. It goes online when you search for or download a model, and at no other time.

## What I can't do alone

I don't have a Mac, so macOS isn't supported. CI builds the Metal code and runs its tests on a virtual Mac, but I can't try it on a real one. I also can't test Intel cards or separate AMD cards. What I have is a Windows PC with an RTX 4070 with 8 GB.

If you own something else, run `draggy-engine parity` or `draggy-engine bench` on it and send me what comes out. [CONTRIBUTING.md](CONTRIBUTING.md) covers code changes, and [SECURITY.md](SECURITY.md) covers security problems.

## Yes, it's made with AI

Almost all of the code comes out of Claude 5 and Gemini 4, and so does the documentation. Please don't call it [AI slop](https://en.wikipedia.org/wiki/AI_slop) because of that. People use that name for generated content nobody put effort into, with little quality or meaning, usually pumped out in bulk to get an edge, make money or fool someone.

I don't think that fits here. I also think this is a really cool project, but you can build it and judge for yourself.

## Thanks to llama.cpp

A lot of this engine is built on what the ggml authors worked out. The quantization formats, the tokenizer patterns and the model graphs follow [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp), and the shaders behind `vulkan-graph` are ported from there. Their code is under the MIT license, and [NOTICE](NOTICE) says what went where.

The engine itself is under [Apache 2.0](LICENSE).
