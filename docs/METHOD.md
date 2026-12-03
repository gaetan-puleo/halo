# How the engines were optimised (method, tools, traps)

Everything here was learned on the test machine (`strix-002`, reached by ssh from a workstation) on 2026-12-03. Read `docs/STRIX.md` for the machine facts.

## The loop

1. Measure with the exact profile. 2. Decompose the most expensive kernel with timing variants that run **next to** the
real kernel on scratch outputs (never instead of it). 3. Attack the biggest part. 4. Prove bit-identity.
5. Keep the change only if the end-to-end number moves. 6. Before building on a new device or a new arithmetic,
measure the two or three numbers that decide it (rate, feed, exactness) with throw-away probes.

## Commands

| Purpose | Command (on strix-002, in the repo copy) |
|---|---|
| Sync from the workstation | `tar c --exclude=build --exclude=.git . \| ssh strix-002 'tar x -C ~/dev/halo'` |
| NPU on / off | boot without / with `amd_iommu=off` (grubby, `/etc/default/grub`, `/etc/kernel/cmdline`), then `cp -p ~/halo_tmp/* /tmp/` |
| Build | `make ink` (after a change of `engine/gen_*.py`: `rm -f build/ink_asm.hsaco` first) |
| Prefill identity + bench | `LONG=1 PP="512 2048" scripts/ink-pp` (hashes f072baba / 84a47138; prints `SCRATCH` for kernels the loader will refuse) |
| References | `scripts/ink-test` (`REFS="iref1 iref3 iref2"`, `NOTG=1` skips the decode profile) |
| Exact profile | `INK_PP=2048 INK_PROF=2 flock ~/gpu.lock ./build/ink $M build/ink.hsaco 1 1` |
| Decode split | `INK_UB=1 ...` (all / all but head / streaming only / small kernels only, hot per-kernel times) |
| Real prompt | `flock ~/gpu.lock ./build/ink $M build/ink.hsaco 1 $(cat /tmp/p11k.txt)` |
| Sessions | `INK_MS=64 INK_MS_VAR=1 INK_MS_HASH=1 INK_MS_CHECK=1 ... 16 $(cat /tmp/p11k.txt)` (logits hash, tokens hash, batch invariance) |
| Server | `./ink-serve --sessions 64 --ctx 4096 --port 8093`, `python3 /tmp/load.py 8093 64 128`, `python3 /tmp/mixtest.py 8093` (needs `INK_SERVE_INVARIANT=1`) |
| Tile statistics | `INK_TILESTAT=1 ...` (rows per tile class, padding) |
| Machine benches | `build/wbench4` (dispatch / in-dispatch sync), `build/wbench5` (`cache`, `wg N`, `huge N`, sizes) |
| Timing variants of the expert GEMM | `MOE_VARS="x1:nowmma,nofmac;x2:nodec" make` then `INK_MOE_X=x1,x2` with `INK_PROF=2` (scratch outputs, routing untouched) |
| Profile on a real prompt | `INK_PPFILE=/tmp/p11k.txt INK_PP=11010 INK_PROF=2 ...` |
| Time per group of dispatches | `INK_PROFG=1` (no extra barriers) |
| Layer dumps | `scripts/ink-dump` (short and long context, against `~/dev/halo_base`) |
| Fast mode acceptance | `scripts/ink-fast` (`INK_FAST=1`: top-1 and KL of the logits against the exact engine; `KL=0.02`) |
| WMMA rounding | `build/wmma_round` (`WR_MAP=1`, `WR_DIAG=1`) |
| Waves per CU | `MOE_OCC=1 make build/ink_asm.hsaco build/wbench6` |
| NPU | `build/npu1` (run a design, loopback, `NPU_N` MAC bench), `build/npu2` (GEMM tiles); designs in `npu/designs/` |

Every GPU run goes through `flock ~/gpu.lock`. `/tmp` is a tmpfs: the reference files live in `~/halo_tmp` too.

## Traps (each one cost time)

- **Grouped dispatches are misattributed** by the default profile (`INK_PROF=1`): the timestamp after a dispatch without
  a barrier is taken at launch. Use `INK_PROF=2`.
- **Wrong outputs change the timings downstream**: anything that feeds the expert routing (a removed kernel, but also a
  timing knob inside the expert GEMM itself) moves the rows between tiles. "262 -> 182 ms without the loads" was this
  artefact and sent a whole day after operand traffic that costs nothing. Variants run beside the real kernel.
- **-ffast-math chooses the operations**: fma contractions, `v_rcp`, `v_rsq`, `v_fma_mixlo_f16` (one rounding to f16),
  the association of a 4-term sum. A rewrite of "the same expression" differs in the last bit. Read the assembly of the
  original and force each operation (`__builtin_fmaf`, value barriers `asm("" : "+v"(x))`, inline asm).
- **Both branches of a compiled `if`** can be computed and selected per lane: same values, no control flow.
- **16-bit results** (`v_cvt_f16_f32`) need a register below v128 in assembly.
- **`s_load_b128` / `b256` / `b512`** need a destination aligned on 4 SGPRs.
- **A bench that skips part of its reads** looks like a hardware effect (the "TLB" curve of the first read bench).
- **The runtime re-exec** after a start fault used to cut the command line at 4095 arguments (fixed).
- **Reference hashes are only as good as their last run**: re-derive them from the committed build before blaming a change.

- **Read the driver before the first experiment.** The NPU command format was guessed for hours; one reading of
  the driver's message code gave the right opcode, payload and buffer type.
- **A device may not see the CPU caches** (the NPU's DMA): results depend on sleeps and unrelated reads until the
  buffers are flushed. When an outcome changes with timing, suspect a cache or an asynchronous step, and vary one
  delay at a time to locate it.

- **A one-workgroup kernel is slow for its own reasons**: loads interleaved with stores are serialized (aliasing), its
  code is fetched cold after a weight-streaming kernel, and it reads cold memory at 18-40 GB/s.
- **Count what runs at once before tuning what runs.** The attention kernel was limited by LDS size (one workgroup
  per compute unit above 32 KB) and by batches larger or smaller than one full pass, not by any of its parts.
- **A variant that drops a part lets the compiler delete what fed it** (LDS stores, global loads). Keep every part alive.
- **A premise in a brief is a hypothesis.** Three of the five sub-agent briefs named a cause that measurement refuted
  (activation re-reads, dispatch latency, output round trip). Ask for the decomposition first.

## Parallel work (sub-agents)

One problem per agent, each in its own git worktree (`halo-wt/<name>`, branch `<name>`) and its own remote copy
(`~/dev/halo_<name>`), all GPU runs through `flock ~/gpu.lock`. The brief gives: files, measured facts, the identity
checks to pass, the numbers to report. The lead re-runs the checks on a clean export of the branch
(`git archive <branch> | ssh strix-002 'tar x -C ~/dev/halo_v_<name>'`), merges, and re-runs them on the merge.
Result on 2026-12-03: 4 of 5 merged (expert GEMMs: prefill +11 %; attention: +8 % more; decode +6 %; tiles +0.6 %),
1 dead end documented. Non-exact variants go behind `INK_FAST=1` only.

## Recipes that worked

- Share the weight reads: decode rows + prompt pieces of several sessions in one forward (`forward_v`).
- Keep an intermediate under ~24 MiB and reuse the same memory: it stays in the write-back cache.
- Order a GEMM grid so the operand that is re-read stays in the near caches.
- Replace gathers by contiguous loads by storing the data in the order the lanes consume it (diagonal relative table).
- Skip work whose result is never stored (waves of padding rows).
- Generated assembly when the compiler runs out of registers; transcribe the compiled epilogue instruction by instruction.
- Replace per-element VALU decode by a small LDS table built once per workgroup (NVFP4 scale codes).
- Issue every global load of a small kernel up front and keep the vectors in registers.
- Warm the code and inputs of a one-workgroup kernel from the group that precedes it (`k_touch`).
- Send the odd-sized remainders through the fast kernel with masked stores instead of keeping a second kernel class.

## What did not pay

See "Dead ends" in `docs/STRIX.md`. Decode streaming is bound by the bus; the prefill expert GEMM was bound by VALU
work around the WMMAs (decode, per-block scale), not by its loads. Do not assume which: measure each part.
