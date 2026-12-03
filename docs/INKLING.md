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

## Results (strix-002, 2026-12-03, `amd_iommu=off`; llama.cpp = ROCm build v1.1.0, same GGUF, `llama-bench -ngl 99`)

| tok/s | llama.cpp | halo | halo `INK_FAST=1` |
|---|---|---|---|
| prefill 512 / 2048 tokens | 597 / 432 | 1817 / 2145 | 1901 / 2248 |
| prompt of 2202 / 11010 tokens (llama.cpp: 11010 random tokens) | - / 317 | 1865 / 1952 | - / 2050 |
| decode, 255 tokens generated / after a 2202-token prompt | 22.4 / - | 46.5 / 43.5 | same kernels |
| 64 sessions, prompts of 48-500 tokens: prefill / aggregate decode | | 2164 / 380 | 2285 / 381 |

Sessions decoding together (`INK_MS=S INK_MS_VAR=1`, 32 steps, prompts of 48-500 tokens packed in shared batches):

| sessions | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| decode, aggregate tok/s | 46.5 | 50.7 | 75.2 | 110 | 161 | 243 | 380 |
| decode, per session tok/s | 46.5 | 25.3 | 18.8 | 13.7 | 10.0 | 7.6 | 5.9 |
| prefill of all the prompts, tok/s | | | 1641 | 2184 | 2192 | 2185 | 2156 |

One forward holds a decode row per session and a piece of every pending prompt, so the 4 GB of weights of a step are
read once for all. Beyond ~32 sessions every expert is touched at every step.

Measured before the optimisations of 2026-12-03, not re-measured: server with 16 / 64 parallel requests x 128 tokens
188 / 450 tok/s (first token 0.43 / 1.2 s); 2nd chat turn over a 5.4k-token conversation 109 ms to first token.
With the IOMMU on (needed by the NPU, see `docs/NPU.md`) the GPU is about 4 % slower: pp2048 2061, decode 44.8.

Correctness: greedy tokens equal llama.cpp on the reference prompts except at near-ties where llama.cpp itself differs
between its batch and sequential paths. Every optimisation was checked bit for bit against the previous build
(`scripts/ink-dump`, `scripts/ink-pp` hashes of the last-token dumps after 2241- and 11010-token prompts,
`scripts/ink-test`). The batched multi-session decode is batch-invariant: a session gives the same tokens alone or among 64.

## Fast mode (`INK_FAST=1`)

Opt-in: results close to the exact engine, not identical. Tokens may diverge from llama.cpp, and a session's output can
depend on what else is in its batch. Acceptance: `scripts/ink-fast` (top-1 of the exact engine on the 2241- and
11010-token prompts, KL <= 0.02; token divergence on the references is reported). The default mode never takes these paths.
- Expert products: the per-32 block scale is folded into f16 activations (`k_q2hs`, `k_moe_gu_fs` / `k_moe_dn_fs`, the
  `fast` knob of `engine/gen_moe_asm.py`), so the WMMAs accumulate directly. About +5 % of prefill.
- Relative table of the attention in f16 (`k_tab_h` / `k_fa_h`, `INK_FAST_TAB=0` turns it off): +0.3 to +0.6 %.
- Prompts under 64 tokens take the exact expert path.

Deviation: KL 0.0025 on the 2241-token prompt (whose top-1 margin is 0.06), logits moved by up to 3.6 on the 11k prompt
(margin 25); one short reference diverges after 26 of 256 tokens. Decode is unchanged. Not tested with `ink-serve` /
`ink-chat`. `INK_FAST_BF=1|2` are simulations of lower-precision operands, not optimisations.

## What makes it fast

- Decode (21.5 ms per token) is bound by the memory bus: a token reads 4.0 GB of weights at 218-225 GB/s. BF16 attention
  weights packed losslessly to 12 bits, NVFP4 experts, lm_head screened by a 5-bit + 3-bit copy with exact recompute of
  the candidates; small kernels ~2 ms (loads issued up front, mix + norm and conv + prep fused, code and inputs warmed).
- Prefill: expert GEMMs in generated assembly (weight decode through an LDS table, SITU + q8 in the epilogue, partial
  tiles in the same kernels), dense GEMM in assembly, flash attention with a relative table laid out in lane order,
  its LDS under 32 KB so two workgroups run per compute unit, batches of 160 rows.
- Sessions: decode rows and pieces of every pending prompt share one forward (the weights are read once per step);
  beyond ~32 sessions the decode is bound by the expert weight reads.
Details, numbers and dead ends: `docs/STRIX.md`; method: `docs/METHOD.md`.

## Known issue

After a GPU reset the first command of a new process often faults in the command processor (GCVM permission
fault, client CPF, on the queue's rptr/wptr page, VMID 8). The runtime probes every new queue and re-executes the program
when it does not answer (`HALO_NO_REEXEC=1` disables it, `HALO_DEBUG=1` logs it).

## Tools

| | |
|---|---|
| `scripts/ink-test` | reference prompts (`REFS`, `NOTG=1`), decode profile, prefill bench |
| `scripts/ink-pp` | prefill dump hashes (`LONG=1`) and benches (`PP="512 2048"`), `SCRATCH` check |
| `scripts/ink-dump` | bit-level layer dumps against the reference tree `~/dev/halo_base` |
| `scripts/ink-fast` | acceptance of the fast mode |
| `scripts/fax.sh "0 4 8"` | timing-only variants of the prefill attention (`FA_X`, `TAB_X` in `engine/ink.hip`) |

Environment of `build/ink`: `INK_PP=n` (prefill bench; `INK_PPFILE=file` on real tokens), `INK_PROF=2` (exact per-kernel
profile), `INK_PROFG=1` (per group), `INK_TG=1` (decode profile, `INK_TGCTX=n`), `INK_UB=1` (decode split; `INK_BW=1`,
`INK_MIXCHK=1`), `INK_MS=S` (sessions; `INK_MS_VAR`, `INK_MS_HASH`, `INK_MS_CHECK`), `INK_TILESTAT=1|2`, `INK_MARGINS=1`,
`INK_LOGOUT=file`, `INK_DUMP=1` / `INK_DUMPLAST=1`, `INK_SEQ=1`.
Switches back to older paths: `INK_MOE_AS=0` (compiled expert kernels; `=16` 16-wave shape; `INK_MOE_AMIN=n`),
`INK_MOE_THR=16` (16-row tiles), `INK_ABLK=n` / `INK_ABLK_FIXED=1` (attention batches), `INK_TAB_OLD=1`,
`INK_NOFUSE` / `INK_NOTOUCH` / `INK_RMS_OLD` / `INK_NO_G16` (decode small kernels).
Timing variants of the expert GEMM: `MOE_VARS="x1:nowmma;x2:nodec" make` then `INK_MOE_X=x1,x2`.
The reference files (`/tmp/iref*.txt`, `/tmp/ibase_*.txt`, `/tmp/p2241.txt`, `/tmp/p11k.txt`) are local to the test
machine (`cp -p ~/halo_tmp/* /tmp/` after a reboot).
