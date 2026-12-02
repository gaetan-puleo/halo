#include "halo.h"
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
  hd_dev *d = hd_open(); hd_queue *q = hd_queue_create(d); hd_code *c = hd_load(d, argv[1]);
  hd_buf sig; hd_alloc(d, 4096, HD_MEM_UNCACHED, &sig); uint64_t *ts = sig.ptr;
  size_t big = (size_t)8 << 30; hd_buf b; hd_alloc(d, big, HD_MEM_CACHED, &b); memset(b.ptr, 1, big);
  const char *ks[] = { "k_read", "k_read4c", "k_read8c", "k_read8n", "k_read16n" };
  uint32_t grids[] = { 320, 640, 1280, 2560, 5120, 10240 };
  for (int ki = 0; ki < 5; ki++) {
    hd_kernel k; hd_kernel_get(c, ks[ki], &k);
    printf("%-10s", ks[ki]);
    for (int gi = 0; gi < 6; gi++) {
      struct { void *s; uint64_t n, t; uint32_t *o; } a = { b.ptr, big / 16, (uint64_t)grids[gi] * 256, (uint32_t *)(ts + 8) };
      double best = 1e30;
      for (int r = 0; r < 5; r++) {
        hd_timestamp(q, &ts[0]); hd_dispatch(q, &k, &a, sizeof a, grids[gi], 1, 1, 256, 1, 1); hd_timestamp(q, &ts[1]); hd_finish(q);
        double us = (ts[1] - ts[0]) / hd_gpu_ticks_per_us(); if (us < best) best = us;
      }
      printf("  g%-5u %6.1f", grids[gi], big / (best * 1e-6) / 1e9);
    }
    printf("  GB/s\n");
  }
  return 0;
}
