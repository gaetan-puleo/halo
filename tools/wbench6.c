// occupancy probes of build/ink_asm.hsaco (MOE_OCC=1 make build/ink_asm.hsaco): waves run at once against VGPRs / LDS
#include "halo.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
  hd_dev *d = hd_open();
  hd_queue *q = hd_queue_create(d);
  hd_code *c = hd_load(d, argc > 1 ? argv[1] : "build/ink_asm.hsaco");
  const uint32_t blk = argc > 2 ? (uint32_t)atoi(argv[2]) : 256;   // threads per workgroup
  hd_buf tb; hd_alloc(d, 4096, HD_MEM_UNCACHED, &tb);
  uint64_t *ts = tb.ptr;
  const int vs[] = { 32, 64, 96, 128, 160, 192, 256 }, ls[] = { 0, 16, 32, 44, 64 };
  const uint32_t n = 2000, wgs = 4096 * 256 / blk;
  printf("waves at once (%u threads per workgroup); rows: VGPRs, columns: LDS KB 0 16 32 44 64\n", blk);
  for (int i = 0; i < 7; i++) {
    printf("%4d:", vs[i]);
    for (int j = 0; j < 5; j++) {
      char nm[64]; snprintf(nm, 64, "k_occ_%d_%d", vs[i], ls[j]);
      hd_kernel kk; if (hd_kernel_get(c, nm, &kk)) { fprintf(stderr, "no %s\n", nm); return 1; }
      struct { uint32_t n, pad; } a = { n, 0 };
      for (int r = 0; r < 2; r++) {
        hd_timestamp(q, &ts[0]);
        hd_dispatch(q, &kk, &a, sizeof a, wgs, 1, 1, blk, 1, 1);
        hd_barrier(q);
        hd_timestamp(q, &ts[1]);
        hd_finish(q);
      }
      const double us = (ts[1] - ts[0]) / hd_gpu_ticks_per_us();
      // one wave alone: n sleeps of t0; waves at once = waves * n * t0 / time (t0 from the ratio to the first cell)
      static double ref; if (!i && !j) ref = us;
      printf(" %9.0f us (x%.2f)", us, us / ref);
    }
    printf("\n");
  }
  return 0;
}
