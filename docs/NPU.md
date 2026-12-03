# NPU (XDNA 2) from scratch

Direct use of the Strix Halo NPU through the `amdxdna` accel driver (`/dev/accel/accel0`), without XRT.
Needs the IOMMU (no `amd_iommu=off`), which costs the GPU 4-5 % (measured again on 2026-12-03: pp2048 2061 -> 2145,
decode 44.8 -> 46.5 tok/s without it). The machine currently boots with `amd_iommu=off`: `/dev/accel/accel0` is absent.

## Build a program (on strix-002)

```sh
. ~/npu/venv/bin/activate                     # wheels: mlir_aie, llvm-aie (Peano)
P=~/npu/venv/lib/python3.12/site-packages/llvm-aie
$P/bin/clang++ --target=aie2p-none-unknown-elf -O2 -c kernel.cc -o kernel.o
python gen.py > aie.mlir                      # IRON: Kernel, ObjectFifo, Worker, Runtime, Program(NPU2(), rt)
aiecc.py --no-xchesscc --no-xbridge --peano=$P --aie-generate-pdi --pdi-name=x.pdi \
         --aie-generate-npu-insts --npu-insts-name=x_insts.bin aie.mlir
```
Example in `~/npu/pt` (one core, out = in + 1, 4096 bytes). The repo examples of mlir-aie HEAD need a newer wheel.

## Run it (`npu/npu.h`: `npu_open`, `npu_buf`, `npu_run`; `npu/npu1.c`, `npu/npu2.c`)

1. `CREATE_BO` type `DEV_HEAP`, 64 MiB; `GET_BO_INFO` gives the mmap offset. Map it at an address aligned on 64 MiB.
2. `CREATE_HWCTX`: qos pointer, `max_opc` 2048, `num_tiles` 32 (8 columns x 4 core rows).
3. PDI into a `DEV` BO (allocated in the heap, device address 0x4000000 + offset), `CONFIG_HWCTX` with one CU.
4. Instruction stream into a `DEV` BO, **unpatched**. Data in `SHARE` BOs: their device address is the process
   address (the device reaches the process memory through its PASID).
5. `clflush` the data buffers (see below).
6. `CMD` BO: `header = state | count << 12 | opcode << 23`, CU mask, payload. Opcode `ERT_START_CU` (0), payload =
   register map `{3 (transaction), 0, stream address lo, hi, stream words, buffer 0 lo, hi, buffer 1 lo, hi, ...}`.
   The firmware applies the address patches of the stream from this map. `EXEC_CMD` with the handles of the BOs used.
   Poll the state in the header: 4 completed, 5 error, 8 timeout.

```sh
make npu
./build/npu1 ~/npu/pt/pt.pdi ~/npu/pt/pt_insts.bin                                # out = in + 1 on a core, 4096 B
NPU_ADD=0 ./build/npu1 ~/npu/lb/b16777216/lb.pdi ~/npu/lb/b16777216/lb_insts.bin 16777216   # loopback
```

## Facts measured

| Fact | Value |
|---|---|
| Fixed cost of a run (submit to completion) | 60-100 us (a GPU dispatch + barrier: 0.43 us) |
| One stream, DRAM -> shim -> mem tile -> shim -> DRAM | 16 MiB in 1.4 ms: ~12 GB/s (checked with new data at every run) |
| One core, int8 x int8 -> int32 (`aie::mmul<8,8,8>`, operands in registers) | **0.93 T MAC/s**: one 512-MAC product per 1.8 GHz cycle. 32 cores: 29.7 T MAC/s, the announced 58 TOPS, and as much as the GPU's WMMA peak (28.7) |
| One core, real GEMM tiles fed by a stream (`npu/designs/gm.cc`, `build/npu2`: C[32][64] = A[32][256] x B[256][64] per call, operands re-sent for every tile) | 256 tiles in 1.12 ms, all results correct: 0.119 T MAC/s, input 5.6 GB/s. Feed-bound (13 % of the core's peak): 21 MACs per streamed byte. The 1-tile design returns zeros (not understood) |
| CPU caches | **not seen by the NPU's DMA** |

The cache trap: a line the CPU still holds in its caches is not read by the device (it reads the old DRAM content) and
is not replaced by what the device writes (the CPU keeps reading its copy, and its later write-back destroys the
result). Symptoms: output "never written", stale outputs, results that appear only after a sleep (an idle core flushes
its caches) or after reading 64 MiB of something else. `SYNC_BO` returns EINVAL on this kernel: flush in user space
(`_mm_clflush` over both buffers before each run). 1/10 correct runs without, 10/10 with.

What was wrong before (two days of guessing, found in one reading of `aie2_message.c`): `ERT_START_NPU` sends the
buffer as a DPU program, not as a transaction; the stream must not be patched by the host; `DEV` BOs are not usable
as shim DMA targets.

## Instruction stream (transaction)

Header: version / device words, `NumOps`, size in bytes. Ops, with the size field at a different place per op:

| Op | Layout (32-bit words) |
|---|---|
| 0 write32 | op, 0, register, 0, value, size |
| 1 block write | op, 0, register, size, payload |
| 3 mask write | op, 0, register, 0, value, mask, size |
| 0x80 wait for a DMA token | op, size, 0, column / row / channel |
| 0x81 address patch | op, size, 4 words, register, 0, argument index, 0, offset, 0 |

A shim DMA buffer descriptor is a block write of 8 words at 0x1d000 + 0x20 n: length in words, address low,
address high (low 16 bits), ...

## Cost model and verdict

- Decode: bound by the DRAM bus (218-225 GB/s, saturated by the GPU). The NPU reads through the same bus: no gain.
- Prefill, raw capacity: real. 32 cores match the GPU's WMMA peak on int8, and an expert product needs one streamed
  weight byte per ~128 MACs when 64 activation rows stay in the core: ~6 GB/s per core, within reach of the streams
  on paper (12 GB/s measured on one; several streams in parallel not measured).
- Prefill, exactness: **blocked.** `v_wmma_f32_16x16x16_f16` is not exact: on small integers, where every order of
  IEEE additions gives the exact sum, 30 % of its results are 1 ulp off (`build/wmma_round`, `WR_MAP=1` shows
  cases). The reference results of the engine are therefore defined by the GPU's own datapath; the NPU computes
  exact integers and cannot reproduce them. Doing the float tail (block scales, accumulation over K) on the NPU
  needs IEEE f32 it does not have; returning the integer partial sums to the GPU is 72 values per output.
- The only way in: redefine the expert products as exact integer sums on both devices (GPU with the int8 WMMA,
  scales applied per 16-wide step). It changes every hash of the engine, costs VALU work on the GPU, and the gain is
  bounded by the experts' share (about 40 % of the prefill after the assembly kernels) minus the 5-9 % of the IOMMU.
  Not planned: the fast mode below is the chosen way.

## Fast mode (`INK_FAST=1`, results close instead of bit-identical; acceptance `scripts/ink-fast`)

It removes the exactness block. What remains to make the NPU pay, in order:
1. MACs per streamed byte: keep the activation rows in the cores and stream each expert's weights once, to several
   cores at a time (128 MACs per byte and per core at 64 rows; 0.7 T MAC/s per core at 5.6 GB/s on paper).
2. The scales: one per 32 activations and one per 16 weights, so integer accumulation over K is not the same sum.
   Either bf16 operands on the NPU (weights exact in bf16, activations rounded to 8 bits: to be accepted by
   `scripts/ink-fast` first, simulated on the GPU), or int16 weights. Rate of the bf16 product on a core: not measured.
3. Outputs back to the GPU, and the split of the expert tiles between the two devices.

Simulation on the GPU (`INK_FAST=1 INK_FAST_BF=1|2 scripts/ink-fast`, on the build before the merges): activation x block
scale rounded to bf16 (8 bits) or f16 (11 bits) keeps the top-1 of the long prompts (KL 0.006-0.008 on the 2241-token
one, logits moved by 2-4) but the reference tokens diverge after 26-64 tokens: the model amplifies a 2e-4 relative
error, while it tolerates the 1-ulp noise of the WMMA. Decision of the owner: such divergence is allowed in the fast
mode and nowhere else. So bf16 operands on the NPU are acceptable there, and so is "no per-block scale" on the GPU
(measured for real: +5 % on pp2048 on the previous assembly kernels).
The earlier bounds from timing knobs ("no decode at all +15 %") replaced the real kernel and are not reliable.

Designs: `npu/designs/` (`lb_gen.py` loopback, `mb.cc` + `mb_gen.py` MAC bench, run with `NPU_N=<iterations>`).
