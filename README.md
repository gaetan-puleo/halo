# halo

A compute stack and inference engines written for one machine: AMD Strix Halo (Radeon 8060S, `gfx1151`), Linux.
It talks to the GPU directly, generates part of its kernels as assembly, and refuses to run anywhere else.

| Engine | Model | Docs |
|---|---|---|
| `ink` | Inkling-2-Mini (`Inkling-2-Mini-UD-Q8_K_XL.gguf`) | [docs/INKLING.md](docs/INKLING.md) |
| `q38` | Qwen3.8-Flash-Next (`UD-Q4_K_XL`) | [docs/Q38.md](docs/Q38.md) |
| `q35` | Qwen3.5-0.8B (`Q8_0`), the first engine | `./q35-chat` |

Inkling-2-Mini, same machine, same GGUF, single session (2026-12-03, IOMMU off):

| tok/s | llama.cpp (ROCm v1.1.0) | halo | halo `INK_FAST=1` |
|---|---|---|---|
| prefill 512 tokens | 597 | 1817 | 1901 |
| prefill 2048 tokens | 432 | 2145 | 2248 |
| prefill ~11k tokens | 317 | 1952 | 2050 |
| decode | 22.4 | 46.5 | 46.5 |

The default mode gives the same greedy tokens as llama.cpp on the reference prompts; `INK_FAST=1` trades bit-identity
for about 5 % of prefill.

## Many sessions at once

One token of one session reads 4 GB of weights, and the memory bus is saturated doing it. So the engine never runs
sessions one after the other: every step is a single forward pass holding one decode row per active session plus a
piece of every pending prompt, and the weights are read once for all of them.

| sessions | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| decode, aggregate tok/s | 46.5 | 50.7 | 75.2 | 110 | 161 | 243 | 380 |
| decode, per session tok/s | 46.5 | 25.3 | 18.8 | 13.7 | 10.0 | 7.6 | 5.9 |
| prefill of all the prompts, tok/s | | | 1641 | 2184 | 2192 | 2185 | 2156 |

- 64 sessions together produce 8 times the tokens of one (380 against 46.5 tok/s); each session gets 5.9 tok/s.
- The prompts of 64 sessions (48 to 500 tokens each, 16 736 in total) are prefilled in shared batches at 2156 tok/s,
  2275 with `INK_FAST=1`: as fast as one long prompt.
- A session's tokens do not depend on the others in exact mode: alone or among 64, same output (checked by hash).
- Beyond ~32 sessions every expert of the model is touched at every step, so the aggregate rate grows more slowly.
- `./ink-serve --sessions 64` exposes this as an OpenAI-compatible server; each session costs about 0.6 GB at an
  8192-token context.

```sh
make ink
./ink-chat                      # interactive
./ink-serve --sessions 16       # OpenAI-compatible server on 127.0.0.1:8080
scripts/ink-test                # regression against the reference tokens (needs the reference files, see docs/METHOD.md)
```

Layout: `src/`, `include/` the runtime (`libhalo`); `kernels/` device header and microbenchmark kernels; `engine/` the
engines and the assembly generators; `scripts/` regression and benchmark scripts (`ink-test`, `ink-pp`, `ink-dump`,
`ink-fast`, `q38-test`); `tools/`, `tests/` microbenchmarks and probes; `npu/` direct NPU access.

- [docs/STRIX.md](docs/STRIX.md): the machine as measured (memory bus, caches, WMMA, NPU) and the dead ends.
- [docs/METHOD.md](docs/METHOD.md): how the engines were optimised, commands, traps.
- [docs/NPU.md](docs/NPU.md): direct access to the XDNA 2 NPU without XRT, and why it is not used.

Requirements: a Strix Halo with ROCm's LLVM in `/opt/rocm/llvm`, the model files, and a llama.cpp checkout for the
tokenizer of `q38`. No license has been chosen yet: all rights reserved until one is added.
