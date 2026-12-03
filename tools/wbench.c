// runs kernels/wbench.hip: WMMA iu8 rate and VALU overlap
#include "halo.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
  hd_dev *d = hd_open();
  hd_queue *q = hd_queue_create(d);
  hd_code *c = hd_load(d, argc > 1 ? argv[1] : "build/wbench.hsaco");
  hd_buf ob, tb; hd_alloc(d, 4096, HD_MEM_UNCACHED, &ob); hd_alloc(d, 4096, HD_MEM_UNCACHED, &tb);
  uint64_t *ts = tb.ptr;
  const char *names[] = { "k_w0", "k_w1", "k_w2", "k_v2" };
  const uint32_t n = 20000, wgs = 40 * 8;
  for (int k = 0; k < 4; k++) {
    hd_kernel kk; if (hd_kernel_get(c, names[k], &kk)) { fprintf(stderr, "no %s\n", names[k]); return 1; }
    struct { uint32_t n; void *out; float s; } a = { n, ob.ptr, 1.0001f };
    for (int r = 0; r < 2; r++) {
      hd_timestamp(q, &ts[0]);
      hd_dispatch(q, &kk, &a, sizeof a, wgs, 1, 1, 256, 1, 1);
      hd_barrier(q);
      hd_timestamp(q, &ts[1]);
      hd_finish(q);
    }
    const double us = (ts[1] - ts[0]) / hd_gpu_ticks_per_us();
    const double wm = (double)wgs * 8 * n * 4;   // WMMAs (waves x iterations x 4)
    printf("%-5s %8.1f us | %.1f T int8 MAC/s if 4 WMMA/iter | %.2f ns per wave-iteration\n", names[k], us, wm * 4096 / us / 1e6,
           us * 1e3 / ((double)n) / (wgs * 8.0 / 80.0));
  }
  return 0;
}
