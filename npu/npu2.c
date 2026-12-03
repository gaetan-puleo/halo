// GEMM tiles on one NPU core (npu/designs/gm.cc): per call C[32][64] (int32) = A[32][256] x B[256][64] (int8).
//   npu2 gm.pdi gm_insts.bin calls
#include "npu.h"
int main(int argc, char **argv) {
  if (argc < 4) DIE("usage: npu2 design.pdi insts.bin calls");
  const size_t calls = (size_t)atoi(argv[3]), ni = 24576 * calls, no = 8192 * calls;
  npu_open(argv[1], argv[2]);
  bo bin = npu_buf(ni), bout = npu_buf(no);
  int8_t *in = bin.ptr; int32_t *out = bout.ptr;
  uint32_t r = 12345; for (size_t i = 0; i < ni; i++) { r = r * 1664525u + 1013904223u; in[i] = (int8_t)(r >> 24); }
  memset(out, 0, no);
  double best = 1e9;
  for (int it = 0; it < 5; it++) { const double dt = npu_run(&bin, &bout); if (dt < best) best = dt; }
  size_t bad = 0;   // reference: operands and results as 8 x 8 row-major tiles (see gm.cc)
  for (size_t c = 0; c < calls; c++) {
    const int8_t *A = in + c * 24576, *B = A + 8192; const int32_t *C = out + c * 2048;
    for (int i = 0; i < 4; i++) for (int j = 0; j < 8; j++) for (int rr = 0; rr < 8; rr++) for (int cl = 0; cl < 8; cl++) {
      int32_t s = 0;
      for (int k = 0; k < 32; k++) for (int u = 0; u < 8; u++) s += (int32_t)A[(i * 32 + k) * 64 + rr * 8 + u] * B[(k * 8 + j) * 64 + u * 8 + cl];
      bad += s != C[(i * 8 + j) * 64 + rr * 8 + cl];
    }
  }
  printf("%zu calls: %.1f us, %.3f T MAC/s, in %.2f GB/s, %zu / %zu results wrong\n", calls, best * 1e6, 524288.0 * (double)calls / best * 1e-12, (double)ni / best * 1e-9, bad, calls * 2048);
  return bad != 0;
}
