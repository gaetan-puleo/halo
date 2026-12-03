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

## What works

- One forward for decode rows + pieces of every pending prompt: 64 requests 338 -> 450 tok/s, first token 3.5 -> 1.2 s.
- Prompts of several sessions packed in shared batches: 1040 -> 1750 tok/s.
- MoE GEMM grid ordered so one expert tile sweeps its output tiles: BF16 experts 67 -> 45 ms per 2048 tokens.
- Intermediates kept under ~24 MiB and reused stay in the cache (attention prep + flash attention by 128 rows).
- Relative-position table stored per (query tile, head) so a lane reads its 8 values of a key as two contiguous b128
  instead of 8 gathers: attention + prep 266 -> 178 ms per 2048 tokens, pp2048 1583 -> 1701 tok/s (IOMMU on).
- Profile with a barrier after every dispatch (`INK_PROF=2`). Without it, grouped dispatches are misattributed, and
  dropping a kernel (`INK_SKIPK`) changes the routing downstream: both misled the search for a while.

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
- A 32-row expert tile class (32 x 256): a tile of 17-32 rows costs 20 us against 17 as a 64 x 128 tile with its padded
  waves skipped. A tile costs a fixed part (weight decode + staging) plus its busy waves, so smaller tile shapes do not
  help; the 16 x 256 tiles are no longer used either (`INK_MOE_THR=16` brings them back).
- Attention prep in one wave / 16 tokens per wave, mix and rms norm with fewer barriers, transposed bias table: no gain
  (these kernels were never the cost; the table gathers in the flash attention were).
