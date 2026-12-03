# Strix Halo, measured

Facts measured by halo on strix-002 (gfx1151, 128 GB). Tools: `build/wbench4`, `build/wbench5`, `scripts/ink-test`, `scripts/ink-pp`.

| Fact | Number |
|---|---|
| RAM | 8 x 32-bit LPDDR5X channels at 8000 MT/s: 256 GB/s on paper |
| GPU read from DRAM | 218-225 GB/s, whatever the size, placement (GTT / VRAM) or page size |
| GPU + CPU readers | 230 GB/s in total: the CPU only takes from the GPU |
| GPU 32 MB last-level cache | <= 24 MiB: write 670-840, read 730-970 GB/s (write-back); 48 MiB: DRAM rate |
| WMMA | 28.7 T MAC/s peak; VALU does not overlap it |
| WMMA f16 rounding (`build/wmma_round`) | not exact: 1 ulp off on 30 % of sums of small integers that any IEEE order gets exactly |
| Dispatch + barrier | 0.43 us |
| Sync inside one dispatch | 8.8 us at 40 workgroups; plain cross-workgroup loads are stale |
| GPU -> CPU -> GPU round trip | 5.6 us |
| IOMMU on (NPU active) | GPU 4-9 % slower, cause not found (4 % on the last comparison: pp2048 2061 / 2145, decode 44.8 / 46.5) |
| Waves run at once per CU (`build/wbench6`) | 32 with <= 96 VGPRs and <= 16 KB of LDS per 8-wave workgroup; 16 with <= 192 VGPRs and <= 32 KB; 8 above (256 VGPRs or > 32 KB) |
| Workgroup launch | 0.4 ms for 180 000 workgroups that exit at once |
| One workgroup reading cold memory | 18 GB/s with 8 loads in flight per thread, 36-40 with 32 (16+ workgroups: 190); hot: 75-180 GB/s (`INK_BW=1 INK_UB=1`) |
| Kernel code after a weight-streaming matvec | cold: a 19 KB one-workgroup kernel loses ~1.6 us per dispatch (fetched at the one-workgroup rate) |
| Reading a vector another dispatch just wrote | no penalty (hot costs add up: conv 0.8 + mix 2.5 = 3.3 us) |
| LDS per compute unit | 64 KB: floor(65536 / LDS bytes of the kernel) workgroups run at once on a compute unit (35.8 KB: 1, <= 32768: 2, <= 21845: 3) |
| LDS access | lanes of one access whose addresses are equal modulo 256 bytes are served one after the other, ~6.4 SIMD cycles each (reads and stores); an access not aligned to its size costs as much as a full conflict |
| WMMA fragment from LDS | 32-byte read + WMMA: 38-46 cycles when aligned and conflict-free (WMMA alone: 32), 204 when the 16 rows are 256 bytes apart |
| A pass of workgroups | takes about the same time whatever its size up to the capacity (k_fa_d: 3.8 ms for 32 workgroups, 4.9 for 80); one workgroup more than the capacity costs almost a second pass |

## What works

- One forward for decode rows + pieces of every pending prompt: 64 requests 338 -> 450 tok/s, first token 3.5 -> 1.2 s.
- Prompts of several sessions packed in shared batches: 1040 -> 1750 tok/s.
- MoE GEMM grid ordered so one expert tile sweeps its output tiles: BF16 experts 67 -> 45 ms per 2048 tokens.
- Intermediates kept under ~24 MiB and reused stay in the cache (attention prep + flash attention by 128 rows).
- Relative-position table stored per (query tile, head) so a lane reads its 8 values of a key as two contiguous b128
  instead of 8 gathers: attention + prep 266 -> 178 ms per 2048 tokens, pp2048 1583 -> 1701 tok/s (IOMMU on).
- Profile with a barrier after every dispatch (`INK_PROF=2`). Without it, grouped dispatches are misattributed, and
  dropping a kernel (`INK_SKIPK`) changes the routing downstream: both misled the search for a while.

- Prefill attention (`k_fa_d`), 125 -> 54 ms per 2048 tokens: LDS brought from 35.8 to 31.8 KB (blocks of 32 bytes split by
  row parity instead of padded rows) so two workgroups run per compute unit, batches of exactly 160 rows = 80 workgroups =
  one full pass, K / V prefetch issued after the barrier (the compiler waits for pending loads at a barrier), scores
  without masks for the key blocks every query sees. Tools: `build/lbench` (LDS), `scripts/fax.sh` (timing variants `FA_X`).

## Decode: the small kernels (3.3 -> 2.0 ms of a 22.3 ms token)

They were never bound by the dispatch (0.43 us) but by what a single workgroup does between two barriers:
- Loads interleaved with stores (possible aliasing) are serialized by the compiler: one round trip per element. Issue
  every global load up front, keep the vectors in registers (`k_mixn` / `k_mix1`, `k_rmsn`, `k_prep2`).
- Less code: `k_mix1` (one query, 9 KB) against the 4-query kernel (19 KB), one workgroup per query.
- Fewer groups: K / V convs inside the attention prep (`k_prep2`), mix + norm in one kernel.
- `k_touch` (other workgroups pull lines into the cache) in the group that precedes a one-workgroup kernel: its code, and
  the K / V rows of the attention during the prep.
- Bus-bound steps read fewer bytes: router weights are f32 holding exact bf16 values (`k_mv_h16`).
- `-ffast-math` re-contracts a specialised kernel differently (softmax of the mix): pin every operation, compare kernels
  on real inputs (`INK_MIXCHK=1 INK_UB=1`). `INK_PROFG=1`: time per group of dispatches, without extra barriers.

## Expert GEMM in assembly (default; `INK_MOE_AS=0` for the compiled kernels)

`k_moe_gu_as` / `k_moe_dn_as` (`engine/gen_moe_asm.py`): 128-row tiles, full or partial, bit-identical, SITU + q8 epilogue
included. Per 2048 tokens (`INK_PROF=2`): gate_up 349 -> 276 ms, down 180 -> 136 ms against the compiled kernels (64-row +
16-row tiles); pp2048 1716 -> 1913, pp512 1525 -> 1669, the 11k prompt 1490 -> 1625 tok/s (IOMMU on).

What was measured on the way:

- The global loads cost nothing. Neither the activations (re-read by each of the 18 output tiles of a tile, 60 GB per
  pass from the caches) nor the weights (14 GB per pass from DRAM): loading one address in every thread, or block 0 of
  the thread's own rows in every block, leaves the time per row unchanged. The earlier "262 -> 182 ms without the loads"
  was the routing: wrong outputs change the expert routing of the next layers (82 % -> 64 % of the rows in full tiles).
  Timing variants must run next to the real kernel on scratch outputs (`MOE_VARS` + `INK_MOE_X`), never replace it.
- Weight decode through a 256-entry LDS table of the scale codes (one `ds_load_b128` instead of ~43 VALU operations
  per sub-block): gate_up 262 -> 238 ms, down 125 -> 113 ms.
- One row tile at a time in 181 VGPRs instead of a row pair in 256 (loads issued right behind the WMMAs that free
  their registers): 238 -> 207 ms, 113 -> 98 ms.
- Partial tiles (the remainder of each expert, 18 % of the rows at 2048 tokens, 35 % on the 11k prompt) in the same
  kernels instead of the compiled 64-row and 16-row ones: a wave runs only its row tiles that hold rows, stores are
  masked. 143 -> 108 ms for those rows. Under 64 tokens the compiled 16 x 256 tiles stay ~2 % faster.
- 16 waves x 256 columns per workgroup (`INK_MOE_AS=16`, one activation staging for twice the WMMAs, 16 waves per CU
  instead of 8): bit-identical, slower on full tiles (218 / 105 ms against 207 / 98) and on partial ones.
- More waves per CU do not help (declared LDS of 32 KB or 16 KB as a timing variant: same time), dropping one of the two
  barriers per K block gains 1 %, both 5-7 % (the cost is the waiting, not the instruction), hence no double staging.
- Left in the 128-row gate_up (207 ms for 82 % of the rows): WMMA at the peak rate ~109 ms; removing them alone gains
  63, the fmacs 24, the epilogue 16, the barriers 11, the decode 5, the fragment loads 4.
- Neutral: one 16-byte record per tile instead of four scalar loads in the prologue (10-12 ms per kernel when measured
  alone, nothing in place); full tiles on 8 waves with partial tiles on 16.

## NPU (XDNA 2), direct access

No XRT: DRM ioctls of `amdxdna` on `/dev/accel/accel0` (`npu/npu0.c`, `npu/npu1.c`). Needs the IOMMU.

| Fact | Value |
|---|---|
| Array | 8 columns x 6 rows: 4 rows of core tiles (32 cores), 1 of mem tiles, 1 of shim tiles |
| Clocks, capacity | 1800 MHz, 58 TOPS announced, firmware 1.1.2.65 |
| Toolchain | `mlir-aie` + `llvm-aie` wheels in `~/npu/venv`: `aiecc.py --no-xchesscc --no-xbridge --aie-generate-pdi --aie-generate-npu-insts` builds the PDI and the instruction stream on strix-002 |
| Device heap | one `DEV_HEAP` BO of 64 MiB, mapped at an address aligned on its size (else the context is refused) |
| Program | PDI in a `DEV` BO, `CONFIG_HWCTX` with one CU; context: `num_tiles` = columns x 4, `max_opc` 2048 |
| Command | `CMD` BO: header (state, word count, opcode), CU mask, payload; completion = state 4 in the header |
| Instruction stream | transaction: header, then ops (0 write32, 1 block write, 3 mask write, 0x80 wait for a DMA token, 0x81 address patch) |

| Data path | `SHARE` BOs addressed by their process address; **the NPU's DMA does not see the CPU caches** (clflush before a run) |
| Measured | run latency 60-100 us; one stream through a mem tile: ~12 GB/s (16 MiB loopback) |
| Compute | one core: 0.93 T int8 MAC/s (a 512-MAC product per cycle); 32 cores = 29.7 T MAC/s on paper, the GPU's WMMA peak |
| GEMM tiles on one core, operands streamed per tile | correct, 0.119 T MAC/s: feed-bound (5.6 GB/s into the core) |

Status: programs run and return correct data (`docs/NPU.md`). Nothing offloaded. In exact mode nothing can be: the
GPU's f16 matrix instruction is not exact, so no other device reproduces the engine's results. The fast mode
(`INK_FAST=1`) allows it; the work left is listed in `docs/NPU.md`. The machine boots with `amd_iommu=off` since
2026-12-03: the NPU is off and the GPU gets its 4 % back.

## Dead ends

- Flash attention: cheaper V^T staging (the u16 transposition stores are free: lanes at consecutive addresses do not
  conflict), fragment loads for 16 lanes only, table loads issued before the WMMAs, a 4-wide `k_tab_d`, an f16 table.
- Timing a kernel by dropping one of its parts: without the reads of an LDS array the compiler also deletes its stores
  and the loads that fed them. Variants must keep every part alive (`FA_X`).

- Megakernel (in-dispatch sync 20x a CP barrier).
- Lower-precision activations in the expert products (x block scale rounded to f16 or bf16): tokens diverge from the
  references after 26-64 tokens. Allowed only in the fast mode.
- More bandwidth for decode: CPU readers, VRAM carve-out, 1 GiB pages. A token reads 4.0 GB: 17.9 of 22.5 ms.
- MoE GEMM: 128-row tiles in the compiled kernel, double staging tile, 256-column tiles with 16 waves, cutting the
  activation or weight traffic (free). NVFP4 matvec: fatter workgroups, table-free decode.
- Skipping zero activations in the expert down projection (4 % zeros).
- Down-projection outputs (151 MB per layer) kept in the 32 MB cache by working per group of 256 output columns
  (branch `dn-out`, `INK_DNG=256`, bit-identical, not merged): the round trip is only worth ~21 ms of 1190 (stores 8,
  combine reads 13), and the column order costs the GEMM more (an expert tile no longer sweeps its outputs together,
  9 dispatch tails per layer). pp2048 1720 -> 1714, 11k prompt 1493 -> 1474, 64-session decode 354 -> 321.
- A 32-row expert tile class (32 x 256): a tile of 17-32 rows costs 20 us against 17 as a 64 x 128 tile with its padded
  waves skipped. A tile costs a fixed part (weight decode + staging) plus its busy waves, so smaller tile shapes do not
  help; the 16 x 256 tiles are no longer used either (`INK_MOE_THR=16` brings them back).
- Decode small kernels: warming the router / controller weights during one-workgroup kernels, warming code smaller than
  ~4 KB, a warm-up queued behind a streaming dispatch, the attention-output conv fused in front of the mix, 12-bit packed
  controller weights (bit-identical, 25 % fewer bytes, the decode costs what the bus saves): no gain.
- Attention prep in one wave / 16 tokens per wave, mix and rms norm with fewer barriers, transposed bias table: no gain
  (these kernels were never the cost; the table gathers in the flash attention were).
