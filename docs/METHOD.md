# How the engines were optimised (method, tools, traps)

Everything here was learned on strix-002 on 2026-12-03. Read `docs/STRIX.md` for the machine facts.

## The loop

1. Measure with the exact profile. 2. Decompose the most expensive kernel by removing one part at a time (timing only).
3. Attack the biggest part. 4. Prove bit-identity. 5. Keep the change only if the end-to-end number moves.

## Commands

| Purpose | Command (on strix-002, in the repo copy) |
|---|---|
| Sync from the workstation | `tar c --exclude=build --exclude=.git . \| ssh strix-002 'tar x -C ~/dev/halo'` |
| Build | `make ink` (after a change of `engine/gen_*.py`: `rm -f build/ink_asm.hsaco` first) |
| Prefill identity + bench | `LONG=1 PP="512 2048" ./ink-pp` (hashes f072baba / 84a47138; prints `SCRATCH` for kernels the loader will refuse) |
| References | `./ink-test` (`REFS="iref1 iref3 iref2"`, `NOTG=1` skips the decode profile) |
| Exact profile | `INK_PP=2048 INK_PROF=2 flock ~/gpu.lock ./build/ink $M build/ink.hsaco 1 1` |
| Decode split | `INK_UB=1 ...` (all / all but head / streaming only / small kernels only, hot per-kernel times) |
| Real prompt | `flock ~/gpu.lock ./build/ink $M build/ink.hsaco 1 $(cat /tmp/p11k.txt)` |
| Sessions | `INK_MS=64 INK_MS_VAR=1 INK_MS_HASH=1 INK_MS_CHECK=1 ... 16 $(cat /tmp/p11k.txt)` (logits hash, tokens hash, batch invariance) |
| Server | `./ink-serve --sessions 64 --ctx 4096 --port 8093`, `python3 /tmp/load.py 8093 64 128`, `python3 /tmp/mixtest.py 8093` (needs `INK_SERVE_INVARIANT=1`) |
| Tile statistics | `INK_TILESTAT=1 ...` (rows per tile class, padding) |
| Machine benches | `build/wbench4` (dispatch / in-dispatch sync), `build/wbench5` (`cache`, `wg N`, `huge N`, sizes) |
| Assembly timing knobs | `MOE_EXP=nopre,nowmma,nodec,nofmac,nofrag,nostore,noepi make build/ink_asm.hsaco`, `GEMM_EXP=...` |

Every GPU run goes through `flock ~/gpu.lock`. `/tmp` is a tmpfs: the reference files live in `~/halo_tmp` too.

## Traps (each one cost time)

- **Grouped dispatches are misattributed** by the default profile (`INK_PROF=1`): the timestamp after a dispatch without
  a barrier is taken at launch. Use `INK_PROF=2`.
- **Removing a kernel changes the timings downstream** when it feeds the expert routing (garbage activations route
  everything to a few experts). Decompose inside the kernel instead.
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

## Recipes that worked

- Share the weight reads: decode rows + prompt pieces of several sessions in one forward (`forward_v`).
- Keep an intermediate under ~24 MiB and reuse the same memory: it stays in the write-back cache.
- Order a GEMM grid so the operand that is re-read stays in the near caches.
- Replace gathers by contiguous loads by storing the data in the order the lanes consume it (diagonal relative table).
- Skip work whose result is never stored (waves of padding rows).
- Generated assembly when the compiler runs out of registers; transcribe the compiled epilogue instruction by instruction.

## What did not pay

See "Dead ends" in `docs/STRIX.md`. The pattern: a kernel that looks slow is usually waiting for operands
(cache or DRAM traffic), not computing badly. Measure the loads before rewriting the arithmetic.
