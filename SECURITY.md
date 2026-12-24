# Security

## Reporting a vulnerability

Use GitHub private vulnerability reporting: https://github.com/Lucki74/draggy-engine/security/advisories/new

Please do not open a public issue for a security problem. Include the model file or a minimal input that triggers it, the command you ran, and what you saw.

## What counts

The engine parses files it did not create: GGUF and safetensors models, tokenizer data and Jinja chat templates. These are in scope:

- A crash, hang or runaway allocation caused by a crafted model file or template.
- Memory-safety problems wherever the engine uses `unsafe`: the memory-mapped reader, the CPU kernels and threads, and the calls to GPU drivers.
- A downloaded model being accepted without its checksum matching.
- A web page or another computer getting an answer from `serve`, or a request that crashes it, makes it read a file or puts its text in the log.

A model that simply produces bad text is not a vulnerability.

## Supported versions

Only the latest `b-n` build is supported.

## Process

I read reports as they arrive and will reply with whether the issue is confirmed. Fixes ship in the next build, and I credit reporters in the build notes unless you ask me not to.
