# draggy-engine reference

Commands, supported models, backends, settings, the HTTP server and the comparisons with llama.cpp. [README.md](README.md) says what the project is for.

## Status

> [!NOTE]
> This project is in beta. There are no release builds yet, so you build it from source, and flags or behavior may change.

| | Today |
| --- | --- |
| **CPU** | Works, and is the default |
| **NVIDIA and Vulkan GPUs** | Llama, Qwen 3 and Gemma 3 models in common formats such as Q4_K_M can run on the GPU as a whole, with `cuda` on NVIDIA cards or with `vulkan-graph`, which also takes Qwen 3.5. Both are new. `serve` picks them by itself when it gets neither `-ngl` nor a backend and the model fits, and other commands leave them off. Otherwise only the matrix products run on the GPU |
| **Windows and Linux on x86-64** | Built and tested in CI |
| **Linux on ARM** | Built and tested in CI. The CPU has NEON kernels for Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0, Q4_0, F16 and F32 and runs plain code for the rest |
| **macOS** | Not supported. CI builds and tests the Metal code, but only on a virtual Mac |

The engine runs text models only. You use it from the terminal, or from a program on the same computer through its [HTTP server](#http-server).

The goal is to run text models inside the [Draggy](https://github.com/Lucki74/draggy) desktop app. Draggy doesn't use it yet.

## Quick start

You need a stable [Rust](https://rustup.rs) toolchain, 1.95 or newer, and a C compiler, which builds the bundled SQLite. On Windows that is the C++ workload of Visual Studio or its Build Tools, and rustup [offers to install it](https://rust-lang.github.io/rustup/installation/windows-msvc.html).

```bash
cargo build --release -j 4
./target/release/draggy-engine chat path/to/model.gguf
```

With `-j 4` the first build took 1 minute 44 seconds on Linux with an AMD Ryzen 9 PRO 8945HS, up to 2.4 GB of memory and 1.1 GB of disk. That doesn't count downloading the dependencies, and nobody has measured it on Windows. `-j` sets how many jobs run at once. A lower number takes longer, but needs less memory and leaves cores free.

If you have no model yet, download one from Hugging Face. This one is about 0.8 GB:

```bash
./target/release/draggy-engine models pull bartowski/Llama-3.2-1B-Instruct-GGUF Llama-3.2-1B-Instruct-Q4_K_M.gguf
./target/release/draggy-engine chat
```

For a model that is split into several files, name the first (`…-00001-of-00003.gguf`), and `pull` fetches them all.

Without a path, `chat` opens the first chat model in your library. The commands work the same in PowerShell, where the file is `draggy-engine.exe`. With `target/release` on your `PATH`, `draggy-engine` is enough, and the rest of this page writes it that way.

On Windows, `./start.ps1` in PowerShell 7 builds the engine and opens the chat in one step. To limit its build, set `$env:CARGO_BUILD_JOBS = 4` first.

Models, chats and settings are stored in `~/.local/share/draggy-engine` on Linux and `%LOCALAPPDATA%\draggy-engine` on Windows. Set `DRAGGY_ENGINE_HOME` to use another folder.

## What it runs

### Models

| Family | Architecture names | Formats |
| --- | --- | --- |
| Llama, and models built like it such as SmolLM2 | `llama` | GGUF, safetensors |
| Mistral | `mistral`, `mistral3` | GGUF, safetensors (`mistral` only) |
| Qwen 2 and Qwen 3 | `qwen2`, `qwen3`, `qwen3moe` | GGUF, safetensors (not `qwen3moe`) |
| Qwen 3.5, text only | `qwen35`, `qwen35moe` | GGUF |
| Qwen4, text only | `qwen4exp` | GGUF |
| Gemma 2 and Gemma 3 | `gemma2`, `gemma3` | GGUF |
| Gemma 4 without experts, text only | `gemma4` | GGUF |
| MiniCPM 1, 2 and 4 without experts | `minicpm` | GGUF |
| Command R7B and Command A | `cohere2` | GGUF |
| MiniCPM5 with experts | `minicpm5_moe` | GGUF |
| LFM3 | `lfm3` | GGUF |
| Muse Glimmer, text only | `muse-glimmer` | GGUF |
| NemoChonk | `nemochonk` | GGUF |
| Phi-3 | `phi3` | GGUF |
| Granite | `granite`, `granitemoe` | GGUF |
| Nomic Embed Text, for `embed` and `serve --embedding` only | `nomic-bert` | GGUF |
| ModernBERT models such as Bekko Embedding, for the same two only | `modern-bert` | GGUF |

A large model may come in several files, such as `name-00001-of-00002.gguf`. Download all of them into one folder and open the first. `models rm` on the first deletes them all.

`draggy-engine info model.gguf` prints a file's architecture as `general.architecture`. Any other architecture stops with error `E2101`.

Llama 3.2, SmolLM2, Gemma 3, Gemma 4, Qwen 3, Qwen 3.5, Qwen4, LFM3 and MiniCPM4 have recorded [comparisons with llama.cpp](#how-correctness-is-checked) on real models. The code loads the other families and `qwen3moe` too, but this repo has no results with real models for them yet.

The Qwen 3.5 type has been run with Qwen3.5-2B and with the text part of MiniCPM-OCR 1.0, which is built the same way. The version with experts (`qwen35moe`) has only run small made-up models. Qwen4 (`qwen4exp`) has been run with Qwen4-35B-A3B on the CPU and with Qwen4-35B-A3B IQ3_XXS on the `cuda` backend using a hybrid GPU/CPU expert cache with global top-frequency warm-seeding (31.9 tokens/s generation with F16 KV, 29.5 tokens/s factual and 24.4 tokens/s prose over 128 tokens, 0.0126 mean KL over 16 steps against llama.cpp CPU on an RTX 4070 Laptop GPU). The `vulkan` backend can take over their matrix products, but nobody has tried that on a GPU. `vulkan-graph` runs Qwen 3.5 without experts. That has only been tested with small made-up models on a Vulkan driver that computes on the CPU, not on a graphics card.

MiniCPM5 with experts (`minicpm5_moe`) has only run small made-up models on the CPU, which match llama.cpp. The tokenizer and the chat template of MiniCPM5 15B-A2.5B match too. Nobody has run the 9 GB model itself yet. The engine reads its tool calls.

MiniCPM (`minicpm`) runs on the CPU, and MiniCPM4 0.5B matches llama.cpp there. Files without `logit_scale` are refused, as llama.cpp scales their scores the wrong way round.

LFM3 (`lfm3`) runs on the CPU, and LFM3 1.7B matches llama.cpp there. Most of its layers remember only the last few tokens in place of a cache, so cutting a chat back can mean that some of it is read again. The engine reads its tool calls. `vulkan-graph` doesn't support it, and no other backend has been tried.

Muse Glimmer (`muse-glimmer`) has only run small made-up models on the CPU, which match llama.cpp. The tokenizer and the chat template of Muse Glimmer 1.5 30B match too. Nobody has run the real model, whose smallest file is over 10 GB. The engine reads its reasoning and its tool calls, which are tested with made-up replies. It can't look at pictures.

Command R7B and Command A (`cohere2`) have only run small made-up models on the CPU, which match llama.cpp. The tokenizer and the chat templates of Command R7B match too. The engine reads its tool calls, but it doesn't let the model write the short plan that usually comes before one. Nobody has run a real one, whose smallest file is 3.1 GB.

ModernBERT (`modern-bert`) runs on the CPU, and two files of Bekko Embedding match llama.cpp there. The tokens are the same, and the vectors are as close as two ways of running llama.cpp are to each other.

NemoChonk (`nemochonk`) has only run small made-up models on the CPU, which match llama.cpp, and its tokenizer matches with the real vocabulary. Nobody has run the real model, whose smallest file is 21.5 GB. In texts of more than 2,048 tokens, an index picks the tokens that some of its layers look at. When several tokens fit equally well, the engine picks the same ones as llama.cpp built with GCC. Another build of llama.cpp may pick others. The prompts from its chat template match llama.cpp, and its tool calls are tested with made-up replies.

The small Gemma 4 models, such as E2B, hold a table with a vector for each token and layer. The engine reads one row of it per token from the file and never loads it as a whole. Most layers of Gemma 4 only look at the last tokens, 512 of them in E2B, so their cache holds little more than that, however long the chat is. When you cut a chat back by more than 512 tokens, the engine may have to read a part of it again. `gemma4` is tested on the CPU only, and `vulkan-graph` doesn't support it.

Qwen4 files hold a table of n-grams that is about half as large as the rest of the model (11.5 GB next to 23.7 GB for Qwen4-35B-A3B in UD-Q4_K_M). It is never loaded as a whole. The engine reads 16 short rows per token from the file, so an SSD helps.

### Weights

| | Types |
| --- | --- |
| **Float** | F32, F16, BF16 |
| **8-bit to 4-bit** | Q8_0, Q6_K, Q5_K, Q5_0, Q5_1, Q4_K, Q4_0, Q4_1, IQ4_NL, IQ4_XS, MXFP4 |
| **3-bit and smaller** | Q3_K, IQ3_S, IQ3_XXS, Q2_K, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S, TQ2_0, TQ1_0 |

These are the tensor types inside a file. Mixes such as Q4_K_M are made of them. Safetensors models have to be F32, F16 or BF16.

### Backends

Choose one with `--backend`, or set `DRAGGY_BACKEND`. For `chat`, `default_backend` in `config.json` sets it too, and the other two win over it.

`serve` also reads llama-server's `-ngl` (`--n-gpu-layers`). With neither `--backend` nor `DRAGGY_BACKEND`, a count other than 0, `auto` or `all` works like `--backend auto`: CUDA first, then Vulkan (Metal on macOS), then the CPU. The engine places no single layers, so the count only says whether to use the card. `-ngl 0` keeps the model on the CPU, whatever the backend.

With no `-ngl` and no backend, `serve` takes it as `auto`, like llama-server, but only uses a card that runs the whole model, which means CUDA or `vulkan-graph`. A model they cannot run goes to the CPU, and so does one whose weights or context do not fit on the card. macOS has no such backend yet, and `--embedding` always runs on the CPU.

When the whole model is on the card, the log has llama-server's line `load_tensors: offloaded N/N layers to GPU`, and `0/N` when a GPU was wanted, by `-ngl` or by leaving it out, and the model is on the CPU. A backend that only takes over matrix products writes no such line, and its `backend:` line says how much it took.

| Backend | Weights it takes | Notes |
| --- | --- | --- |
| `cpu` | Every type above | The default. Uses AVX-512, AVX-VNNI or AVX2 on x86-64 and NEON, with SDOT if present, on ARM |
| `cuda` | F32, F16, Q8_0, Q6_K, Q5_K, Q4_K, Q4_0 | Loads the NVIDIA driver at run time, so you don't need the CUDA toolkit |
| `vulkan` | The same, plus BF16 and Q5_0 | Uses Vulkan through [wgpu](https://github.com/gfx-rs/wgpu) |
| `vulkan-graph` | F32, BF16, Q8_0, Q6_K, Q5_K, Q4_K. F16, Q4_1 and Q5_1 take the room of F32 on the card. Q4_0, Q5_0, Q3_K, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0 and TQ2_0 take that of Q8_0. Only Llama, Qwen 3, Qwen 3.5 and Gemma 3 models | Runs the whole model on the GPU. If the model is a mixture of experts, the CPU computes those from RAM. Anything it can't run goes to `vulkan`, and the engine prints why |
| `auto` | | Tries CUDA, then Vulkan, then the CPU. Skips Vulkan drivers that compute on the CPU, such as lavapipe |

Add a number to pick a card, as in `cuda:1` or `vulkan-graph:0`. `vulkan-graph` also takes a part of the card's name, as in `vulkan-graph:4070`.

On a laptop with an Intel Core i9-14900HX and 24 threads, the `cpu` backend reads a prompt of 512 tokens at 516 tokens per second and generates 57 per second, with Llama 3.2 1B Q4_K_M. llama.cpp b13729 does 466 and 54 there with its default settings, and 381 and 56 with `--repack 0`. Each figure is the median of 10 runs, taken in turns at commit `1d4f131`. Over 2,295 tokens of text, the answers of the engine and llama.cpp have a mean KL of 0.0023. [How correctness is checked](#how-correctness-is-checked) explains that number.

The speeds ranged over 493-525 and 54.3-59.0 for this engine, 441-484 and 48.8-56.8 for llama.cpp by default, and 362-393 and 50.8-58.4 with `--repack 0`. Compared run by run, the engine read 9% faster than llama.cpp's default (95% range 8% to 12%) and generated 3% faster than `--repack 0` (0% to 5%), which I count as a tie. Other programs were using between 9% and 37% of the processor when the runs started.

On an NVIDIA card, `vulkan-graph` reads prompts slower at first. The driver compiles the fastest kernels the first time a model of that kind runs, and the engine switches to them when they are ready. On an RTX 4070 laptop that took about ten seconds. If you quit before that, the engine waits for the kernels it is compiling at that moment, which took about five seconds there.

`vulkan` takes over the matrix products and hands the results back to the CPU, which does the rest. Matrices the card has no room or kernel for stay on the CPU too. All that copying costs time, so a GPU isn't always faster here. `cuda` works the same way unless it can run the whole model, which it does for Llama, Qwen 3 and Gemma 3 models in F32, F16, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K or Q8_0 that fit in the card's memory. Run `bench` with each backend to see what your machine does.

### Graphics card speed

These numbers are medians of 3 runs on a Windows laptop with an RTX 4070 (8 GB). Values are tokens per second. Linux, AMD, Intel and Mac GPU numbers have not been measured.

`--backend cuda` ran at commit `b314681` with `DRAGGY_KV_F16=1` and no cuBLAS. `--backend vulkan-graph` ran at commit `de7d3a2` with `DRAGGY_VULKAN_WITHOUT=background`. The llama.cpp baseline is CUDA `b12032` with `-fa 1`.

| Model and backend | pp128 | pp512 | pp1024 | pp2048 | pp4096 | tg64@128 | tg128@512 | tg128@2048 | tg128@4096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| llama32-1b-Q4_K_M, llama.cpp CUDA | 6,834 | 13,039 | 13,741 | - | - | 185.0 | 191.6 | - | - |
| llama32-1b-Q4_K_M, `cuda` | 10,274 | 18,142 | 18,784 | 16,972 | 14,747 | 228.1 | 217.0 | - | 192.4 |
| llama32-1b-Q4_K_M, `vulkan-graph` | - | 15,010 | 16,593 | - | - | 209.7 | 216.1 | - | - |
| smollm2-Q4_K_M, `cuda` | - | 55,556 | 78,440 | - | - | 601.0 | - | - | - |
| smollm2-Q4_K_M, `vulkan-graph` | - | 54,414 | 51,536 | - | - | 597.0 | 568.1 | - | - |
| gemma3-270m-Q8_0, `cuda` | - | 44,783 | 67,611 | - | - | 425.5 | - | 422.5 | - |
| gemma3-270m-Q8_0, `vulkan-graph` | - | 42,621 | 37,413 | - | - | 371.6 | 391.0 | - | - |
| qwen3-0.6b-Q8_0, `cuda` | - | 23,192 | 24,167 | - | - | 219.2 | - | - | - |
| qwen3-0.6b-Q8_0, `vulkan-graph` | - | 25,482 | 24,495 | - | - | 233.9 | 229.3 | - | - |
| smollm2-f16, `cuda` | - | 55,349 | - | - | - | 375.3 | - | - | - |
| smollm2-Q5_K_M, `cuda` | - | 33,953 | - | - | - | 474.9 | - | - | - |
| smollm2-Q5_K_M, `vulkan-graph` | - | 23,470 | 21,850 | - | - | 407.7 | - | - | - |
| llama32-1b-Q8_0, `cuda` | - | - | 14,041 | - | - | 146.5 | - | - | - |
| llama32-1b-Q8_0, `vulkan-graph` | - | 17,072 | 16,401 | - | - | 149.1 | - | - | - |

In 16-step `parity` checks against llama.cpp CUDA `b12032`, mean KL stayed between 0.000874 and 0.004333 across these models.

An earlier run of 5 medians with Llama 3.2 1B Q4_K_M on the same laptop measured `vulkan-graph` startup and driver compile times. NVIDIA's driver took 34 seconds to compile the `VK_NV_cooperative_matrix2` kernels one after the other. They now compile in the background on 8 threads while the integer kernels answer, which takes about 10 seconds on that laptop. The first token of a first start comes after 2,527 ms [2,485-2,757], and after 2,581 ms [2,510-2,603] without these kernels.

With its kernels in the driver's cache, the engine gives the first token of a prompt of 512 after 1,712 ms [1,701-1,716]. A separate run, before the parts of a model loaded at the same time, took 2,386 ms [2,364-2,388].

| Start of the program to the first text | Time |
| --- | --- |
| This engine | 1,722 ms [1,692-1,774] |
| llama.cpp b13648, Vulkan, without its warm-up | 2,092 ms [2,070-7,812] |
| llama.cpp b13648, Vulkan, with its warm-up | 2,269 ms [2,240-2,346] |
| llama.cpp b13648, CUDA, without its warm-up | 1,655 ms [1,574-1,784] |
| llama.cpp b13648, CUDA, with its warm-up | 1,669 ms [1,657-1,680] |

The engine starts faster than the Vulkan build and about as fast as the CUDA build, which is slightly ahead in the median. Loading takes about 771 ms of the engine's time. The log doesn't cover the other 900 ms or so yet, and that figure is an estimate.

## Commands

| Command | What it does |
| --- | --- |
| `chat [model]` | Full-screen chat. `--resume` continues the last one, `--plain` reads lines from stdin |
| `run <model> -p "text"` | Continues a prompt. `--chat` wraps it in the model's chat template |
| `models` | `search`, `files`, `pull`, `list` and `rm` for models from Hugging Face |
| `info <model>` | Metadata, tensor types, and the longest context that fits in free memory |
| `tokenize <model> "text"` | Token ids for a text |
| `logits <model> -p "text"` | The most likely next tokens and their scores |
| `embed <model> "text"...` | One vector per text, for search by meaning. It runs on the CPU |
| `bench <model>` | Prompt and generation speed on your machine. `--repeat` measures several times in a row |
| `parity <model>` | Compares the engine with llama.cpp |
| `serve -m <model>` | Answers HTTP requests from programs on this computer |
| `probe` | CPU, memory and operating system |
| `data` | `path`, `export` and `wipe` for everything the engine stores |

Commands that run a model take `--threads 4` to use fewer CPU threads. The default is one per physical core. `draggy-engine help <command>` lists all options. Errors print as `E####: message` and exit with status 1.

<details>
<summary><b>Keys and commands in the chat</b></summary>
<br>

| Key | Action |
| --- | --- |
| `Ctrl+N` | New chat |
| `Ctrl+O` | Open a saved chat |
| `Ctrl+P` | Command palette |
| `Ctrl+R` | Show or hide the model's reasoning |
| `Ctrl+T` | Turn thinking on or off, for models whose template has the switch |
| `Alt+Enter` | New line |
| `Esc` | Stop the reply |
| `Ctrl+Q` | Quit |

You can also type `/new`, `/chats`, `/search`, `/delete`, `/system`, `/temp`, `/model`, `/export`, `/reasoning`, `/thinking`, `/help` and `/quit`.

</details>

<details>
<summary><b>Settings and files</b></summary>
<br>

`draggy-engine data path` prints the folder with the models, chats, settings and logs, and `config.json` in it holds the chat's settings, such as the context length, the temperature and the keys. The engine goes online only when you run `models search`, `models files` or `models pull`. Downloads can be resumed, and are checked against the SHA-256 that Hugging Face lists.

| Variable | Effect |
| --- | --- |
| `DRAGGY_BACKEND` | Same as `--backend` |
| `DRAGGY_CPU` | Kernels for the CPU: `avx512`, `avx-vnni`, `avx2`, `dotprod`, `neon` or `plain`. Without it the engine uses the fastest the processor has |
| `DRAGGY_ENGINE_HOME` | Uses another folder for models, chats and settings |
| `DRAGGY_VRAM_MB` | Most GPU memory that `cuda` and `vulkan` use for weights, in MiB. `vulkan-graph` doesn't read it |
| `DRAGGY_KV=q8_0` | Stores the KV cache in 8-bit blocks, about half the size of f16. `serve` takes `--cache-type-k` and `--cache-type-v` instead. `cuda` follows these settings when it runs the whole model, and `vulkan-graph` ignores them then |
| `DRAGGY_DRAFT=4` | Makes `chat`, `run` and `serve` guess up to 4 tokens ahead from the text so far, which can help with repetitive text. `serve` also takes `--draft 4`. It has no effect on Qwen 3.5, Qwen4, LFM3 and NemoChonk, which can't take back a wrong guess |
| `DRAGGY_CUDA_MTP=1` | Enables Qwen4 `blk.40` speculative drafting on CUDA with lossless DeltaNet rollback (`DRAGGY_CUDA_MTP_DEDUP=1` deduplicates cold `n=2` experts). Opt-in because on 8 GB GPUs the extra draft layer cuts static expert slots (`25.5` vs `26.5 t/s` repetitive, `12.6 t/s` prose), whereas high-VRAM GPUs benefit from the `1.89x` faster GPU path |
| `DRAGGY_CUDA_STATIC_MOE=1` | Uses first-K-layer static MoE expert placement on CUDA instead of global top-frequency warm-seeding after prefill (`DRAGGY_CUDA_NO_LFU_PROMOTE=1` keeps the global warm-seed but disables decode-time promotion) |
| `DRAGGY_ROPE` | Replaces the file's RoPE scaling: `linear:<factor>` or `yarn:<factor>:<original context>` |

</details>

## HTTP server

`serve` answers the requests that Draggy sends to llama.cpp's `llama-server`, in the same format. Start it with a model, then ask it something:

```bash
draggy-engine serve -m model.gguf --port 8080 -c 4096
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Say hi"}]}'
```

`llama-server` has no subcommands, so a command line that starts with an option runs `serve`: `draggy-engine -m model.gguf --port 8080`. Only `--backend` may come before `serve` or another command. `--help` lists the options of `serve` too, and `--version` prints `version: 0.1.0 (build N)`, where N is the number of the release, or 0 if you built the engine yourself. Draggy reads both.

An option given twice keeps its last value, as in `llama-server`, so options added after Draggy's own win. `--temp`, `--top-k`, `--top-p`, `--repeat-penalty`, `--min-p` and `--seed` set the defaults for requests that name none, and `--chat-template-kwargs` sets variables for the chat template, which a request can replace one by one. The engine takes `--mmap`, `--no-mmap`, `--mlock`, `--flash-attn` (`-fa`), `--warmup`, `--no-warmup`, `--no-webui`, `--cont-batching` (`-cb`), `--no-cont-batching` (`-nocb`), `--cache-ram` and `--verbose` (`-v`) and does nothing with them, as it does with `-b`, `-ub`, `-tb` and `--cache-reuse`. In `llama-server` they change speed, memory use or what it prints. An option the engine doesn't know stops it with an error.

Draggy reads some lines of the log, so they use `llama-server`'s words. They say when the model starts and finishes loading, how many layers are on the GPU (only if the whole model is there), which cached chat a prompt goes on from and how long the prompt took to read. A model or tokenizer the engine doesn't know is reported as an `unknown model architecture` or an `unknown pre-tokenizer type`. A part of a split model that isn't there is reported as a shard that was not found.

`--cache-type-k` and `--cache-type-v` take `f16` or `q8_0`, the same for both. The engine has no `q4_0` cache. If you ask for one, `serve` uses `q8_0`, which takes almost twice the memory, and makes the context smaller when it doesn't fit. `q8_0` needs heads with a multiple of 32 values. Other models get `f16`, and `serve` prints a line about it.

| Address | What it returns |
| --- | --- |
| `GET /health` | 200 when the model is loaded, 503 before that |
| `GET /status` | What the server is doing now: loading, ready, reading a prompt, writing or failed |
| `GET /props`, `GET /v1/models` | The model, its context length and the default settings |
| `GET /models/sse` | How far the model has loaded, then `loaded`, or `unloaded` with the error if it could not be loaded |
| `POST /v1/chat/completions` | A chat reply, whole or as a stream |
| `POST /v1/completions` | The continuation of a text |
| `POST /tokenize`, `POST /apply-template` | The tokens of a text, and the prompt made from a list of messages |

As in llama-server, `/v1/health`, `/models` and `/chat/completions` work too.

It writes one reply at a time. Up to 32 more requests wait their turn. When a client closes its connection, its reply stops.

`llama-server` has no `/status`. In the engine's answer, `state` is `loading`, `ready`, `processing_prompt`, `generating` or `error`. The answer also names the model, counts the requests that wait (`queued`) and gives the memory the server holds (`memory`), with `device_bytes` when a GPU backend runs the model. While the model loads there is `progress`, from 0 to 1, when the engine can tell. Once it has loaded there are `backend` and `n_ctx`, and `offload` when the GPU only takes over part of the work. A reply that is being written adds `task` with its token counts, and `error` says why the last reply failed or why the server can't go on.

For search by meaning, start a server of its own with an embedding model:

```bash
draggy-engine serve -m nomic-embed-text-v1.5.Q4_K_M.gguf --embedding --port 8081
curl http://127.0.0.1:8081/v1/embeddings -d '{"input": ["a cat", "a dog"]}'
```

It answers only `GET /health` and `POST /v1/embeddings`, and runs on the CPU. `input` is a text, a list of token ids, or a list of up to 2,048 of these. `encoding_format` can be `float` or `base64`. Vectors from the engine and from llama.cpp differ slightly, so don't mix them in one index.

The model answers one request at a time, and up to 32 others wait. A streamed chat request with `return_progress` that waits longer than a second gets `prompt_progress` events with an extra field, `waiting`. It says how many requests come first, counting the one that is running, and only goes down. `llama-server` sends nothing during the wait.

A request can limit what the model writes with a GBNF `grammar`, a JSON schema or `tools`. The engine then only picks tokens that fit, so a tool call always names a tool you sent and its arguments are valid JSON. As in `llama-server`, a model whose template can write several calls may make several, unless `parallel_tool_calls` is `false`. The formats of Qwen 2.5 to Qwen 4, LFM2 and LFM2.5, Llama 3.1 and later, Gemma 4, and NemoChonk are built in. For other models the server reads the format from the chat template, by letting it write a call. If that shows none, the model still sees the tools, but its calls stay in the text, and a request that demands a call gets `E7003`. If a model has a second chat template named `tool_use`, requests with tools use that one.

A schema is followed as far as `llama-server` follows it: types, properties, `required`, `enum`, `const`, `anyOf`, `allOf`, `$ref`, lengths, the limits of whole numbers, and the formats `date`, `time`, `date-time` and `uuid`. Other keywords, such as `multipleOf` and `pattern`, are left out, and the log names them. If the schemas of many tools are too large together, the largest ones aren't checked, and the log says how many.

The server only listens on this computer. It refuses requests from web pages and never writes the text of a request to the log. Any program on this computer can use it, unless you set a key with `--api-key` or, better, in the variable `LLAMA_API_KEY`, which other users can't read. Clients then send it as `Authorization: Bearer KEY`. Only `/health` and `/v1/health` answer without it. Images and more than one reply per request aren't supported. A request that asks for one of them gets error `E7003`.

## How correctness is checked

llama.cpp is the reference. The `parity` command starts its `llama-server` with the same model, compares the tokens, then follows a greedy reply one token at a time. At each step it measures the KL divergence between the two next-token distributions, where 0 means they are identical.

```bash
draggy-engine parity model.gguf --llama-dir path/to/llama.cpp/bin
```

With `--text file.txt` it compares the two over pieces of a text instead, using `llama-perplexity` from the same folder.

| Model | Mean KL |
| --- | --- |
| SmolLM2-135M F16 | 0.0001 |
| Llama-3.2-1B Q8_0 | 0.0004 |
| Llama-3.2-1B Q4_K_M | 0.0013 |
| MiniCPM-OCR 1.0 Q8_0 (`qwen35`, text only) | 0.0002 |
| SmolLM2-135M, other quantizations | 0.002 to 0.016 |
| Gemma 4 E2B, mostly Q4_0 | 0.0018 |
| LFM3 1.7B Q4_K_M | 0.0035 |
| MiniCPM4 0.5B Q8_0 | 0.0018 |
| Qwen4-35B-A3B UD-Q4_K_M | 0.025 |

Gemma 4 E2B ran on the CPU of an AMD Ryzen 9 PRO 8945HS. It chose the same token as llama.cpp in all 16 steps, and also in all 12 steps after a prompt of 1,347 tokens, which is longer than its window of 512. The mean KL there was 0.0024. Over 255 tokens of a text, 97.6% of the top choices were the same and the mean KL was 0.0015.

LFM3 1.7B ran on the same CPU with llama.cpp b13648. It chose the same token in all 16 steps. Over 510 tokens of a text, 98.8% of the top choices were the same when it read them in one batch, and 98.2% one by one. The mean KL was 0.0065 and 0.0070. llama.cpp with and without `--no-repack`, which use different kernels, are 0.0066 apart on the same text.

MiniCPM4 0.5B Q8_0 ran there too and chose the same token in all 16 steps. Over 510 tokens of a text, 99.0% of the top choices were the same with a mean KL of 0.0006, in one batch and one by one. A Q4_0 file of the same model had 99.6% and 0.0015.

The Qwen4 run, on the CPU of a Windows PC, is only a first look, and it is above the limit of 0.02 below. All 8 words were the same as in llama.cpp. Over 255 tokens of a text the mean KL was 0.013 to 0.015, and 95.7% of the top choices were the same. The first two words after a prompt of 2,975 tokens were the same too, with a KL of 0.020 and 0.168. Then the time was up. The PC had less free memory than the model needs, so its speed says nothing. After this run a rounding difference to llama.cpp in Q8_0 was fixed, and the file has not been run again since.

Six more models were compared on the CPU of a laptop, an Intel Core i9-14900HX with AVX2 and AVX-VNNI. The engine was a build of 24 December 2026 from before its CPU kernels were rewritten and before the rounding in Q8_0 was fixed. llama.cpp was b13648.

| Model | Same token in 16 steps | Mean KL | Same top choice in a text | Mean KL in the text |
| --- | --- | --- | --- | --- |
| Qwen3.5-2B Q4_K_M | 16 | 0.0036 | 93.9% | 0.0041 |
| Qwen3-4B Q8_0 | 16 | 0.0036 | 99.2% | 0.0006 |
| Qwen3-4B-Instruct-2507 Q4_K_M | 16 | 0.0012 | 94.5% | 0.0037 |
| Qwen3-0.6B Q8_0 | 16 | 0.0013 | 98.4% | 0.0016 |
| Qwen3 0.6B Instruct Q8_0 | 15, and one near tie | 0.0016 | 97.5% | 0.0017 |
| Gemma 3 270M Q8_0 | 16 | 0.0016 | 96.1% | 0.0028 |

The text columns cover 510 tokens of English text from one of the project's documents. Reading them in one batch and one by one gave the same results.

Two of the six were repeated with the current code on an AMD Ryzen 9 PRO 8945HS, with the same text and the same llama.cpp. Qwen3-0.6B Q8_0 chose the same token in all 16 steps with a mean KL of 0.0014. In the text, 97.3% of the top choices were the same and the mean KL was 0.0016. Gemma 3 270M Q8_0 chose the same token in 14 steps, and the other two were near ties. Its mean KL was 0.0014. In the text it was 96.3% and 0.0027. The other four haven't been repeated.

A run passes when the tokens match, both engines agree on the next token at every step (near ties count as agreeing), and the mean KL is at most 0.02. A run over a text only checks the mean KL. These runs are done by hand and aren't part of CI. They don't replace the test before a release, which needs 2,000 tokens or more ([Replacing llama.cpp](#replacing-llamacpp)).

CI compares thirty-one small models with answers recorded from llama.cpp. Four have the Qwen 3.5 types, two of those with experts, and two are Qwen4 models. Three have the MiniCPM5 type, three the LFM3 type, three the Muse Glimmer type, and two are Gemma 4 models. Three are NemoChonk models, one of which has a text long enough for its index. The other eleven are two Gemma 2 models, a Gemma 3, a Granite, a Mistral 3, two MiniCPM models, two Command models and two plain Llama models, one that splits numbers like NemoChonk and one with a SentencePiece vocabulary. The weights are made up, so they show that the math matches and not that the text is good.

A model with experts can differ more from llama.cpp in quantized types than one without. A rounding difference in the last digit sometimes picks another expert. The math is still the same: with F32 and F16 weights the KL of made-up `qwen35moe` and `qwen4exp` models is 0.000003 at most. In Qwen4 such a difference can also change which parts of the text a token attends to. For BF16, llama.cpp also rounds the other side of each product to BF16 and this engine doesn't. In a made-up model with the weight types of the Qwen4 file above, that alone doubles the KL from 0.0025 to 0.0049. Two builds of llama.cpp for different processors are 0.0025 apart there. Both engines are equally far from the result without rounding.

The ternary types TQ1_0 and TQ2_0 are only checked on single tensors, because in a small, fully ternary model the rounding differences grow until the comparison means nothing. MXFP4 has unit tests only.

## Replacing llama.cpp

The engine replaces llama.cpp only for a pair that passes this test, where a pair is one model file on one kind of hardware. The opponent is the llama.cpp build that Draggy ships on the day of the test, started with the arguments Draggy uses. Equal speed is enough if memory and first token are better, and faster is the aim. The numbers are proposals.

| Check | Passes when |
| --- | --- |
| Generation speed | At least 0.97x llama.cpp. The aim is 1.03x or more |
| Prompt reading at 512, 8,000 and 32,000 tokens | The same, at every length |
| First token for a new prompt, a follow-up message and a cold start | At most 0.97x llama.cpp's time, with the whole 95% range below 1.00 |
| Peak memory (RAM and video memory) | Lower than llama.cpp |
| Same answers | See below |
| Stability | 2 hours of mixed chats without a crash or a wrong stop |

Run at least 10 pairs with a fresh process each time, and alternate which engine goes first. Take the ratio within each pair, then the median and a 95% bootstrap range. Both of two days have to pass.

For the answers, first measure how far llama.cpp's CPU and GPU builds differ on the same file. Over at least 2,000 tokens of varied text, the engine's mean KL from llama.cpp may be at most twice that. Its top choice has to agree as often as between the two llama.cpp builds, minus at most 0.5 percentage points. No speed counts without this check.

## Tests

```bash
cargo test --release --workspace -q
```

Tests that need a model read its path from `DRAGGY_TEST_MODEL` and skip without it. A small GGUF such as SmolLM2-135M Q8_0 is enough. CI runs the tests with that model on Linux, Windows and Linux on ARM. It also fuzzes the GGUF, safetensors, chat template, grammar, tokenizer and HTTP head parsers.

| Crate | Contents |
| --- | --- |
| [`infer-core`](crates/infer-core) | File formats, tokenizer, chat templates, model, sampler and the CPU backend |
| [`infer-cuda`](crates/infer-cuda) | CUDA backend |
| [`infer-vulkan`](crates/infer-vulkan) | Vulkan backend |
| [`infer-cli`](crates/infer-cli) | The `draggy-engine` program and its chat |

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) says what a change needs before it's merged. Security problems go through [SECURITY.md](SECURITY.md), and [DONATE.md](DONATE.md) lists other ways to help.
