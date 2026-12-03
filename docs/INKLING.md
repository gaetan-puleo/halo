# Inkling-2-Mini on halo (Strix Halo, gfx1151)

Model: `Inkling-2-Mini-UD-Q8_K_XL.gguf` (inkling2_loop: 24 layers, layers 6-17 looped 3 times = 48 layer visits,
BF16 attention, NVFP4 experts in layers 0-19, BF16 experts in 20-23). Engine: `engine/ink.c`, kernels `engine/ink.hip`,
prefill dense GEMM in hand-written assembly (`engine/gen_gemm_asm.py` -> `build/ink_asm.hsaco`).

## Use

```sh
make ink
./ink-chat                       # interactive chat (thinking shown dimmed; --hide-think, --temp, --min-p, --effort, -s, -p, -n)
./ink-serve --sessions 16        # OpenAI-compatible server on 127.0.0.1:8080 (--port, --host, --sessions N (~0.6 GB each at --ctx 8192), --ctx 2048..32768)
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Bonjour"}],"stream":true,"max_tokens":512}'
```

Server: `/v1/chat/completions` (stream or not; `temperature` (default 0.7), `min_p` (0.05), `seed`, `max_tokens`,
`reasoning_effort` none/minimal/low/medium/high/xhigh/max or a number, default 0), `/v1/models`, `/health`.
Thinking goes to `reasoning_content`, the answer to `content`. One engine thread: new prompts are prefilled in
chunks interleaved with batched decode steps of every active session; a session keeps its state after its prompt, so a
follow-up request that extends the same conversation only prefills the new tokens (`usage.prompt_tokens_details.cached_tokens`).
With one active session the dedicated decode path is used (44 tok/s); `INK_SERVE_INVARIANT=1` keeps the batched path so
a request's output never depends on the other requests.

## State on 2026-12-03 (NPU mode: IOMMU on, GPU 5-9 % slower than the table below)

| | tok/s |
|---|---|
| prefill 512 / 2048 tokens, one session | 1528 / 1729 |
| prefill of a real 11010-token prompt | 1495 |
| prefill, 64 sessions with short prompts / 5 sessions with ~1770-token prompts | 1750 / 1623 |
| decode, one session | 42.3 |
| server, 16 / 64 parallel requests x 128 tokens | 175 / 425, first token 0.44 / 1.2 s |

Without the IOMMU the same build decodes at 44.4 tok/s. Method and tools: `docs/METHOD.md`; machine: `docs/STRIX.md`;
NPU: `docs/NPU.md`. Opt-in: `INK_MOE_AS=1` (expert GEMMs in assembly, bit-identical, no gain yet).

## Fast mode (`INK_FAST=1`, any binary: `ink`, `ink-serve`, `ink-chat`)

Opt-in. Results are close to the exact engine, not identical: tokens may diverge from llama.cpp, and a session's
output can depend on what else is in its batch. Acceptance: `./ink-fast` (top-1 of the exact engine kept on the 2241-
and 11010-token prompts, KL <= 0.02; token divergence on the references is reported). The default mode is unchanged.

What it does today: in the 128-row expert tiles the per-32 block scale is folded into f16 activations
(`k_q2hs`, `k_moe_gu_fs`, `k_moe_dn_fs` from `engine/gen_moe_asm.py`), so the WMMAs accumulate directly.

| tok/s (IOMMU on) | exact | fast |
|---|---|---|
| prefill 512 / 2048 | 1531 / 1732 | 1566 / 1825 |
| prompt 2241 / 11010 tokens | 1533 / 1487 | 1583 / 1545 |
| 64 sessions, prefill | 1805 | 1884 |

Measured deviation: KL 0.007 on the 2241-token prompt (margin of its top-1: 0.06), logits moved by up to 4.7 on the
11k prompt (top-1 margin 25). `INK_FAST_BF=1|2` are simulations of lower-precision operands, not optimisations.

## Results (strix-002, GPU at 2.56 GHz; llama.cpp ROCm b-v1.1.0 on the same GGUF in brackets)

| | halo | llama.cpp |
|---|---|---|
| prefill 512 / 2048 tokens | 1493 / 1636 tok/s | 595 / 431 |
| decode, short context | 44.4 tok/s | 22.3 |
| decode at 2.2k context | 41.7 tok/s | |
| 8 / 16 / 32 / 64 sessions, aggregate decode | 107 / 157 / 240 / 360 tok/s | |
| server, 64 parallel requests x 256 tokens | 324 tok/s aggregate | |
| server, 16 / 64 parallel requests x 128 tokens (mixed batches: the decode rows of the active sessions and a piece of every pending prompt in one forward of up to 2048 rows) | 188 / 450 tok/s, first token 0.43 / 1.2 s median (alternating prefill / decode: 168 / 338 tok/s, 1.0 / 3.5 s) | |
| multi-session prefill, 16 / 64 sessions, prompts of 48-500 tokens packed into shared batches (`INK_MS_VAR=1`) | 1730 / 1710 tok/s (per session: 1022 / 1040), identical logits | |
| 2nd chat turn over a 5.4k-token conversation | 109 ms to first token (4.4 s without the prompt cache) | |

Correctness: greedy tokens equal llama.cpp on the reference prompts except at near-ties where llama.cpp itself differs
between its batch and sequential paths. Every optimisation of the session was checked bit for bit against the previous
build (`./ink-dump`, `./ink-pp` hashes of the last-token dumps after 2241- and 11010-token prompts, `./ink-test`).
The batched multi-session decode is batch-invariant: a session gives exactly the same tokens alone or among 64.

## Where the time goes

- Decode (23 ms/token): BF16 attention weights packed losslessly to 12 bits (8.9 ms), NVFP4 experts (7.5 ms), packed BF16
  experts (1.7 ms), lm_head screened by a 5-bit + 3-bit copy with exact recompute of the candidates (1.5 ms), small kernels
  (~3.4 ms). The big kernels run at ~210-220 GB/s: the remaining headroom is the small kernels (~45-47 tok/s ceiling).
- Prefill (2048 tokens, 1.25 s): NVFP4 expert GEMMs with SITU + q8 fused in the epilogue (~0.5 s), flash attention
  (0.18 s), dense GEMM in assembly (0.18 s), relative-bias table (0.07 s), small kernels.
- Multi-session decode: bound by the expert weight reads (all experts are touched beyond ~32 sessions).

## Known issue

Since a GPU reset on 2026-12-03 the first command of a new process often faults in the command processor (GCVM permission
fault, client CPF, on the queue's rptr/wptr page, VMID 8). The runtime probes every new queue and re-executes the program
when it does not answer (`HALO_NO_REEXEC=1` disables it, `HALO_DEBUG=1` logs it). A reboot most likely clears it.

## Tools

`ink-test` (reference prompts + decode profile + prefill bench), `ink-dump` (bit-level dump comparison against
`~/dev/halo_base`), `ink-pp` (prefill dump hashes + benches), env: `INK_PP=n INK_PROF=1` (prefill profile), `INK_TG=1`
(decode profile, `INK_TGCTX=n` after a context), `INK_MS=S [INK_MS_CHECK=1] [INK_PROF=1]` (multi-session bench),
`INK_MARGINS=1`, `INK_SEQ=1`, `INK_DUMP=1` / `INK_DUMPLAST=1`.
