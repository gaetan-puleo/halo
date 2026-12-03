# NPU (XDNA 2) from scratch

Direct use of the Strix Halo NPU through the `amdxdna` accel driver (`/dev/accel/accel0`), without XRT.
Needs the IOMMU (no `amd_iommu=off`), which costs the GPU 5-9 %.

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

## Run it (`npu/npu1.c`)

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
NPU_CU=1 NPU_SHARE=1 ./build/npu1 ~/npu/pt/pt.pdi ~/npu/pt/pt_insts.bin            # out = in + 1 on a core, 4096 B
NPU_CU=1 NPU_SHARE=1 NPU_ADD=0 ./build/npu1 ~/npu/lb/b16777216/lb.pdi ~/npu/lb/b16777216/lb_insts.bin 16777216   # loopback
```

## Facts measured

| Fact | Value |
|---|---|
| Fixed cost of a run (submit to completion) | 60-100 us (a GPU dispatch + barrier: 0.43 us) |
| One stream, DRAM -> shim -> mem tile -> shim -> DRAM | 16 MiB in 1.4 ms: ~12 GB/s (checked with new data at every run) |
| One core, int8 x int8 -> int32 (`aie::mmul<8,8,8>`, operands in registers) | **0.93 T MAC/s**: one 512-MAC product per 1.8 GHz cycle. 32 cores: 29.7 T MAC/s, the announced 58 TOPS, and as much as the GPU's WMMA peak (28.7) |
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
  bounded by the experts' share (45 % of the prefill) minus the 5-9 % of the IOMMU. Not started: a decision for the
  owner of the "bit-identical" rule.

Designs: `npu/designs/` (`lb_gen.py` loopback, `mb.cc` + `mb_gen.py` MAC bench, run with `NPU_N=<iterations>`).
