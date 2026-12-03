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
4. Instruction stream into a `DEV` BO; data in `DEV` or `SHARE` BOs.
5. `CMD` BO: `header = state | count << 12 | opcode << 23`, CU mask, payload. `EXEC_CMD` with the handles of the BOs used.
   Poll the state in the header: 4 completed, 5 error, 8 timeout.

Payloads: `ERT_START_CU` (0): the register map `{3, 0, insts addr lo, hi, n, buffer addrs...}`;
`ERT_START_NPU` (20): `{insts addr (u64), size in bytes, 0}` then the register map.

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

## Status and open question

The stream is interpreted (a wrong token wait gives state 8, a bad opcode state 5) and the output DMA finishes, but
the output never appears in the buffer, whether the descriptor holds the device address, the process address or the heap
offset. One run with the address 0xdead0000 produced IOMMU page faults at 0x5ead0000 (4 x 1 KiB): the DMA does write
through the IOMMU, in a domain of its own; which address space it expects is not identified yet.
Next: read how the driver maps the heap for the device (IOVA of the heap), and query the DMA status registers.
