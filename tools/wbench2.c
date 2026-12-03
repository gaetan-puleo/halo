// VALU latency: 16 FMAs per iteration as 1, 4 or 8 independent chains, with W waves per SIMD
#include "halo.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
  hd_dev *d = hd_open();
  hd_queue *q = hd_queue_create(d);
  hd_code *c = hd_load(d, argc > 1 ? argv[1] : "build/wbench.hsaco");
  hd_buf ob, tb; hd_alloc(d, 4096, HD_MEM_UNCACHED, &ob); hd_alloc(d, 4096, HD_MEM_UNCACHED, &tb);
  uint64_t *ts = tb.ptr;
  const char *names[] = { "k_chain1", "k_chain4", "k_chain8" };
  const uint32_t n = 20000;
  for (int k = 0; k < 3; k++) {
    hd_kernel kk; if (hd_kernel_get(c, names[k], &kk)) { fprintf(stderr, "no %s\n", names[k]); return 1; }
    for (uint32_t wps = 1; wps <= 16; wps *= 2) {   // waves per SIMD: WGs of 256 = 8 waves = 4 per SIMD -> 40 * wps / 4 WGs
      const uint32_t wgs = wps >= 4 ? 40 * wps / 4 : 40, blk = wps >= 4 ? 256 : 64 * wps;
      struct { uint32_t n; void *out; float s; } a = { n, ob.ptr, 1.0001f };
      double cpu = 0;
      for (int r = 0; r < 2; r++) {
        hd_finish(q);
        const double t0 = now();
        hd_timestamp(q, &ts[0]);
        hd_dispatch(q, &kk, &a, sizeof a, wgs, 1, 1, blk, 1, 1);
        hd_barrier(q);
        hd_timestamp(q, &ts[1]);
        hd_finish(q);
        cpu = (now() - t0) * 1e6;
      }
      const double us = cpu;
      printf("  gpu ts %.1f us, cpu %.1f us | ", (ts[1] - ts[0]) / hd_gpu_ticks_per_us(), cpu);
      const double per_simd_inst = (double)n * 16 * wps;   // FMA instructions issued per SIMD
      printf("%-9s waves/SIMD %2u: %8.1f us | %.2f ns per FMA per SIMD | %.2f cycles @2.8GHz per dependent step\n", names[k], wps, us,
             us * 1e3 / per_simd_inst, us * 1e3 * 2.8 / ((double)n * 16 / (k == 0 ? 1 : k == 1 ? 4 : 8)));
    }
  }
  return 0;
}
