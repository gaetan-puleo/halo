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

## Without the NPU (`amd_iommu=off`, current boot setting since 2026-12-03 12:22)

| tok/s | exact | fast (`INK_FAST=1`) |
|---|---|---|
| prefill 512 / 2048 tokens | 1817 / 2145 | 1901 / 2248 |
| prompt of 2202 / 11010 tokens | 1865 / 1952 | n.m. / 2050 |
| 64 sessions: prefill / decode | 2164 / 380 | |
| decode, one session (255 tokens generated; after a 2202-token prompt) | 46.5; 43.5 | same kernels |

Against llama.cpp (ROCm build v1.1.0 in `~/dev/llama_upstream`, same GGUF, same boot, `llama-bench -ngl 99 -r 2`):
pp512 597, pp2048 432, pp11010 317 (random tokens), tg256 22.4 tok/s. halo exact: 3.0x / 5.0x / 6.2x / 2.1x.
No multi-session figure for llama.cpp (that build has no server or batched bench).

To get the NPU back: remove `amd_iommu=off` (`grubby --update-kernel=ALL --remove-args=amd_iommu=off`, `/etc/default/grub`,
`/etc/kernel/cmdline`; copies of the NPU-mode files: `*.bak-npu`) and reboot. After a reboot: `cp -p ~/halo_tmp/* /tmp/`.

## State on 2026-12-03 (exact mode; NPU mode: IOMMU on, which costs the GPU 5-9 %)

| tok/s | morning | now |
|---|---|---|
| prefill 512 / 2048 tokens | 1528 / 1729 | 1743 / 2062 |
| prompt of 2202 / 11010 tokens | 1528 / 1495 | 1796 / 1880 |
| 64 sessions: prefill / decode | 1805 / 355 | 2090 / 366 |
| decode, one session (255 tokens generated; after a 2202-token prompt) | 42.3; 39.6 | 44.8; 41.7 |

Server figures were not re-measured after the merges (morning: 16 / 64 parallel requests 175 / 425 tok/s, first token
0.44 / 1.2 s). What changed, all bit-identical (both prefill hashes, references, dumps, multi-session hash):
- expert GEMMs of the prefill in generated assembly by default (`INK_MOE_AS=0`: compiled kernels, `=16`: 16-wave shape):
  weight decode through an LDS table, leaner K loop, partial tiles in the same kernels;
- expert tiles: padded 16-row fragments skipped, no 16 x 256 tiles (`INK_MOE_THR=16` brings them back);
- prefill attention by batches of up to 208 rows in equal sizes (`INK_ABLK`, `INK_ABLK_FIXED=1`: old packing), K / V
  prefetch issued after the barrier, LDS under 32 KB (two workgroups per compute unit, batches of 160 rows), scores
  without masks for fully visible key blocks, table slots before position 0 not written: `k_fa_d` 125 -> 54 ms per
  2048 tokens, `k_tab_d` 27 -> 22;
- decode small kernels 3.26 -> 2.09 ms per token (`k_mixn` / `k_mix1`, `k_rmsn`, `k_prep2`, `k_touch`, `k_mv_h16`).
Method and tools: `docs/METHOD.md`; machine and dead ends: `docs/STRIX.md`; NPU: `docs/NPU.md`.

## Fast mode (`INK_FAST=1`)

Opt-in: results close to the exact engine, not identical (tokens may diverge, a session can depend on its batch).
Acceptance: `./ink-fast` (top-1 of the exact engine on the 2241- and 11010-token prompts, KL <= 0.02).
What it does: the per-32 block scale is folded into f16 activations (`k_q2hs`, `k_moe_gu_fs` / `k_moe_dn_fs`, the `fast`
knob of `engine/gen_moe_asm.py`), so the expert WMMAs accumulate directly. Prompts under 64 tokens take the exact path.
The relative table of the attention is stored in f16 (`k_tab_h` / `k_fa_h`, `INK_FAST_TAB=0` turns it off): alone it is
within noise (+0.3 %), with the expert path +0.3 % on pp2048 and +0.6 % on the 11k prompt.

| tok/s (IOMMU on) | exact | fast |
|---|---|---|
| prefill 512 / 2048 | 1754 / 2061 | 1830 / 2171 |
| prompt 2241 / 11010 tokens | 1796 (2202 tokens) / 1887 | 1883 / 1985 |
| 64 sessions, prefill | 2090 | n.m. (2134 before the last attention merge) |

Deviation: KL 0.0025 (0.0066 without the f16 table) on the 2241-token prompt (top-1 margin 0.06), logits moved by up to 4.6 on the 11k prompt (margin
25); the tokens of iref2 diverge after 59 of 64. `INK_FAST_BF=1|2` are simulations of lower-precision operands.
Not tested with `ink-serve` / `ink-chat`.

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
  (~3.3 -> 2.0 ms: fused mix + norm and conv + prep kernels with their loads up front, see docs/STRIX.md). The big kernels run at ~210-220 GB/s: the remaining headroom is the small kernels (~45-47 tok/s ceiling).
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
`ink-fast` (acceptance of the fast mode), `INK_LOGOUT=file` (all logits of the first step), `INK_PPFILE=file` (`INK_PP`
on real prompt tokens), `INK_TILESTAT=1|2`, `INK_UB=1` (decode split; with `INK_BW=1`, `INK_MIXCHK=1`), `INK_PROFG=1`.
NVFP4 expert GEMMs of the prefill in assembly (`engine/gen_moe_asm.py`, default; `INK_MOE_AS=0` disables):
512 / 2048 tokens 1669 / 1913 tok/s, 11k prompt 1625 tok/s (1525 / 1716 / 1490 without). `INK_MOE_AMIN=n`: smallest
remainder sent to them (default 1), `INK_MOE_AS=16`: 16-wave shape, `MOE_VARS=... make` + `INK_MOE_X=...`: timing variants
on scratch outputs, `build/wbench6` (`MOE_OCC=1 make build/ink_asm.hsaco build/wbench6`): waves per CU against VGPRs / LDS.
`./fax.sh "0 4 8 ..."` (timing-only variants of the prefill attention, `FA_X` in `engine/ink.hip`), `INK_ABLK=n` (attention batch rows).
