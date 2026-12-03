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
| Waves run at once per CU (`build/wbench6`) | 32 with <= 96 VGPRs and <= 16 KB of LDS per 8-wave workgroup; 16 with <= 192 VGPRs and <= 32 KB; 8 above (256 VGPRs or > 32 KB) |
| Workgroup launch | 0.4 ms for 180 000 workgroups that exit at once |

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

## Dead ends

- Megakernel (in-dispatch sync 20x a CP barrier).
- More bandwidth for decode: CPU readers, VRAM carve-out, 1 GiB pages. A token reads 4.0 GB: 17.9 of 22.5 ms.
- MoE GEMM: 128-row tiles in the compiled kernel, double staging tile, 256-column tiles with 16 waves, cutting the
  activation or weight traffic (free). NVFP4 matvec: fatter workgroups, table-free decode.
- Skipping zero activations in the expert down projection (4 % zeros).
- Attention prep in one wave / 16 tokens per wave, mix and rms norm with fewer barriers, transposed bias table: no gain
  (these kernels were never the cost; the table gathers in the flash attention were).
