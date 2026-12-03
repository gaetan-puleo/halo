// Run a design on two byte buffers and check out[i] == in[i] + NPU_ADD (default 1; 0 for a loopback).
//   npu1 design.pdi insts.bin [bytes]
// NPU_N=<iterations>: compute bench (npu/designs/mb.cc): the first input word is the iteration count, nothing is checked.
#include "npu.h"
int main(int argc, char **argv) {
  if (argc < 3) DIE("usage: npu1 design.pdi insts.bin [bytes]");
  const size_t nb = argc > 3 ? (size_t)atoi(argv[3]) : 4096;
  const int add = getenv("NPU_ADD") ? atoi(getenv("NPU_ADD")) : 1;
  npu_open(argv[1], argv[2]);
  bo bin = npu_buf(nb), bout = npu_buf(nb);
  uint8_t *in = bin.ptr, *out = bout.ptr;
  double best = 1e9; size_t bad = 0;
  for (int it = 0; it < 5; it++) {   // new input every run, checked every run: a stale result cannot pass
    for (size_t i = 0; i < nb; i++) in[i] = (uint8_t)(i * 7 + 3 + it * 16);
    if (getenv("NPU_N")) { const uint32_t n = (uint32_t)strtoul(getenv("NPU_N"), NULL, 0); memcpy(in, &n, 4); }
    memset(out, 0xaa, nb);
    const double dt = npu_run(&bin, &bout); if (dt < best) best = dt;
    if (!getenv("NPU_N")) for (size_t i = 0; i < nb; i++) bad += out[i] != (uint8_t)(in[i] + add);
  }
  if (getenv("NPU_N")) { const int32_t *o = (const int32_t *)out; printf("bench: %.1f us, out words %d %d %d %d\n", best * 1e6, o[0], o[1], o[2], o[3]); return 0; }
  printf("run: %.1f us, %zu bytes, %.2f GB/s, %zu wrong bytes over 5 runs\n", best * 1e6, nb, (double)nb / best * 1e-9, bad);
  return bad != 0;
}
