# Strix Halo, measured

Facts measured by halo on strix-002 (gfx1151, 128 GB). Tools: `build/wbench4`, `build/wbench5`, `ink-test`, `ink-pp`.

| Fact | Number |
|---|---|
| RAM | 8 x 32-bit LPDDR5X channels at 8000 MT/s: 256 GB/s on paper |
| GPU read from DRAM | 218-225 GB/s, whatever the size, placement (GTT / VRAM) or page size |
| GPU + CPU readers | 230 GB/s in total: the CPU only takes from the GPU |
| GPU 32 MB last-level cache | <= 24 MiB: write 670-840, read 730-970 GB/s (write-back); 48 MiB: DRAM rate |
| WMMA | 28.7 T MAC/s peak; VALU does not overlap it |
| Dispatch + barrier | 0.43 us |
| Sync inside one dispatch | 8.8 us at 40 workgroups; plain cross-workgroup loads are stale |
| GPU -> CPU -> GPU round trip | 5.6 us |
| IOMMU on (NPU active) | GPU 5-9 % slower, cause not found |
| One workgroup reading cold memory | 18 GB/s with 8 loads in flight per thread, 36-40 with 32 (16+ workgroups: 190); hot: 75-180 GB/s (`INK_BW=1 INK_UB=1`) |
| Kernel code after a weight-streaming matvec | cold: a 19 KB one-workgroup kernel loses ~1.6 us per dispatch (fetched at the one-workgroup rate) |
| Reading a vector another dispatch just wrote | no penalty (hot costs add up: conv 0.8 + mix 2.5 = 3.3 us) |

## What works

- One forward for decode rows + pieces of every pending prompt: 64 requests 338 -> 450 tok/s, first token 3.5 -> 1.2 s.
- Prompts of several sessions packed in shared batches: 1040 -> 1750 tok/s.
- MoE GEMM grid ordered so one expert tile sweeps its output tiles: BF16 experts 67 -> 45 ms per 2048 tokens.
- Intermediates kept under ~24 MiB and reused stay in the cache (attention prep + flash attention by 128 rows).
- Relative-position table stored per (query tile, head) so a lane reads its 8 values of a key as two contiguous b128
  instead of 8 gathers: attention + prep 266 -> 178 ms per 2048 tokens, pp2048 1583 -> 1701 tok/s (IOMMU on).
- Profile with a barrier after every dispatch (`INK_PROF=2`). Without it, grouped dispatches are misattributed, and
  dropping a kernel (`INK_SKIPK`) changes the routing downstream: both misled the search for a while.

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

## Expert GEMM in assembly (opt-in, `INK_MOE_AS=1`)

`k_moe_gu_as` / `k_moe_dn_as` (`engine/gen_moe_asm.py`): full 128-row tiles, bit-identical, SITU + q8 epilogue included.
Their WMMA part runs at the peak rate, but pp2048 does not move: the kernels wait for their operands. A tile re-reads its
activations for each of its 18 output tiles (60 GB per 2048-token pass for gate_up, from the caches, in 64-byte pieces
of 128 different rows), plus 36 GB of weights from DRAM per pass. Without the loads gate_up drops from 262 to 182 ms.
Prefetching the weights two blocks ahead changes nothing.

## Dead ends

- Megakernel (in-dispatch sync 20x a CP barrier).
- More bandwidth for decode: CPU readers, VRAM carve-out, 1 GiB pages. A token reads 4.0 GB: 17.9 of 22.5 ms.
- MoE GEMM: 128-row tiles, double staging tile. NVFP4 matvec: fatter workgroups, table-free decode.
- Skipping zero activations in the expert down projection (4 % zeros).
- Decode small kernels: warming the router / controller weights during one-workgroup kernels, warming code smaller than
  ~4 KB, a warm-up queued behind a streaming dispatch, the attention-output conv fused in front of the mix, 12-bit packed
  controller weights (bit-identical, 25 % fewer bytes, the decode costs what the bus saves): no gain.
- Attention prep in one wave / 16 tokens per wave, mix and rms norm with fewer barriers, transposed bias table: no gain
  (these kernels were never the cost; the table gathers in the flash attention were).
