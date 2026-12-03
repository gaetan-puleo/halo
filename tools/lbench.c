// LDS operand delivery for WMMA (kernels/lbench.hip): SIMD cycles per round (one 32-byte fragment load and / or one WMMA)
// usage: flock ~/gpu.lock build/lbench [build/lbench.hsaco]
#include "halo.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
  hd_dev *d = hd_open();
  hd_queue *q = hd_queue_create(d);
  hd_code *c = hd_load(d, argc > 1 ? argv[1] : "build/lbench.hsaco");
  hd_buf ob; hd_alloc(d, 1 << 22, HD_MEM_CACHED, &ob);
  const struct { int sz, nt; } cfg[] = { {35840, 96}, {16384, 96}, {16384, 32}, {35840, 192}, {63488, 192} };
  const uint32_t strides[] = { 272, 256, 80, 64, 32, 16 };
  const uint32_t woffs[] = { 5008, 5120, 5000, 0 };   // per-wave base offset: aligned, aligned and equal mod 256, 8 mod 16, same rows
  const char *only = getenv("LB_CFG");
  for (unsigned ci = 0; ci < sizeof cfg / sizeof *cfg; ci++) {
    if (only && atoi(only) != (int)ci) continue;
    if (!only && ci) continue;
    for (unsigned si = 0; si < (ci == 0 ? 6 : 2); si++)
      for (uint32_t half = 0; half < 2; half++) for (unsigned wi = 0; wi < (si == 0 ? 4 : 1); wi++) {
        printf("LDS %5d, %3d threads, stride %3u, wave offset %4u, %s:", cfg[ci].sz, cfg[ci].nt, strides[si], woffs[wi], half ? "16 lanes" : "32 lanes");
        for (int m = 0; m < 5; m++) {
          char nm[64]; snprintf(nm, sizeof nm, "k_lb%d_%d_%d", m, cfg[ci].sz, cfg[ci].nt);
          hd_kernel k; if (hd_kernel_get(c, nm, &k)) return 1;
          const uint32_t nwg = 4096, iters = 256;
          struct { uint32_t *out; uint32_t iters, stride, half, woff; } a = { ob.ptr, iters, strides[si], half, woffs[wi] };
          hd_dispatch(q, &k, &a, sizeof a, nwg, 1, 1, cfg[ci].nt, 1, 1); hd_finish(q);
          const double t0 = now();
          for (int r = 0; r < 4; r++) { hd_dispatch(q, &k, &a, sizeof a, nwg, 1, 1, cfg[ci].nt, 1, 1); hd_barrier(q); }
          hd_finish(q);
          const double rounds = 4.0 * nwg * (cfg[ci].nt / 32) * iters * 16;
          printf("  m%d %6.1f", m, (now() - t0) * 80 * 2.56e9 / rounds);
        }
        printf("\n");
      }
  }
  // stores: SIMD cycles per store instruction (32 lanes), by lane stride in bytes
  const uint32_t ss[] = { 2, 4, 8, 16, 18, 34, 32, 64, 256, 272 };
  for (unsigned si = 0; si < 10; si++) {
    printf("stores, 96 threads, lane stride %3u bytes:", ss[si]);
    for (int m = 5; m < 9; m++) {
      if ((m == 6 && ss[si] % 4 && ss[si] < 4) || (m == 7 && ss[si] < 16)) { printf("  m%d      -", m); continue; }
      char nm[64]; snprintf(nm, sizeof nm, "k_lb%d_35840_96", m);
      hd_kernel k; if (hd_kernel_get(c, nm, &k)) return 1;
      const uint32_t nwg = 4096, iters = 256;
      struct { uint32_t *out; uint32_t iters, stride, half, woff; } a = { ob.ptr, iters, ss[si], 0, 5008 };
      hd_dispatch(q, &k, &a, sizeof a, nwg, 1, 1, 96, 1, 1); hd_finish(q);
      const double t0 = now();
      for (int r = 0; r < 4; r++) { hd_dispatch(q, &k, &a, sizeof a, nwg, 1, 1, 96, 1, 1); hd_barrier(q); }
      hd_finish(q);
      printf("  m%d %6.1f", m, (now() - t0) * 80 * 2.56e9 / (4.0 * nwg * 3 * iters * 16));
    }
    printf("\n");
  }
  // barriers: SIMD cycles per iteration (16 WMMAs = 512 cycles)
  const struct { int sz, nt; } bc[] = { {12288, 96}, {16384, 96}, {20480, 96}, {21504, 96}, {24576, 96}, {28672, 96}, {31744, 96}, {32768, 96}, {35840, 96}, {43008, 96}, {63488, 96}, {16384, 32}, {21504, 192}, {32768, 192}, {35840, 192}, {63488, 192} };
  for (unsigned ci = 0; ci < 16; ci++) {
    printf("barriers, LDS %5d, %3d threads:", bc[ci].sz, bc[ci].nt);
    for (int m = 9; m < 13; m++) {
      char nm[64]; snprintf(nm, sizeof nm, "k_lb%d_%d_%d", m, bc[ci].sz, bc[ci].nt);
      hd_kernel k; if (hd_kernel_get(c, nm, &k)) return 1;
      const uint32_t nwg = getenv("LB_NWG") ? (uint32_t)atoi(getenv("LB_NWG")) : 4096, iters = 256;
      struct { uint32_t *out; uint32_t iters, stride, half, woff; } a = { ob.ptr, iters, 272, 0, 5008 };
      hd_dispatch(q, &k, &a, sizeof a, nwg, 1, 1, bc[ci].nt, 1, 1); hd_finish(q);
      const double t0 = now();
      for (int r = 0; r < 4; r++) { hd_dispatch(q, &k, &a, sizeof a, nwg, 1, 1, bc[ci].nt, 1, 1); hd_barrier(q); }
      hd_finish(q);
      printf("  m%d %7.1f", m, (now() - t0) * 80 * 2.56e9 / (4.0 * nwg * (bc[ci].nt / 32) * iters));
    }
    printf("\n");
  }
  return 0;
}
