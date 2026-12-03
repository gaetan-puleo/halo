// megakernel feasibility: phase synchronization inside one dispatch (see k_mega)
#include "halo.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
  hd_dev *d = hd_open();
  hd_queue *q = hd_queue_create(d);
  hd_code *c = hd_load(d, argc > 1 ? argv[1] : "build/wbench.hsaco");
  hd_buf fb, bb; hd_alloc(d, 65536, HD_MEM_UNCACHED, &fb); hd_alloc(d, 1 << 20, HD_MEM_CACHED, &bb);
  hd_kernel k; if (hd_kernel_get(c, "k_mega", &k)) return 1;
  const uint32_t gs[] = { 1, 8, 20, 40, 80 }, nph = 20000;
  for (int mode = 1; mode < 2; mode++)
    for (int i = 0; i < 5; i++) {
      const uint32_t G = gs[i]; uint32_t *f = fb.ptr;
      double best = 1e9; uint32_t bad = 0;
      for (int r = 0; r < 3; r++) {
        f[0] = 0; f[16] = 0; memset(bb.ptr, 0, 4096);
        struct { uint32_t *done, *buf, *bad; uint32_t nph, G, mode; } a = { f, bb.ptr, f + 16, nph, G, (uint32_t)mode };
        const double t0 = now();
        hd_dispatch(q, &k, &a, sizeof a, G, 1, 1, 256, 1, 1); hd_finish(q);
        const double dt = now() - t0; if (dt < best) best = dt; bad += f[16];
      }
      printf("%s loads, %2u workgroups: %.2f us / phase, %u stale reads\n", mode ? "atomic" : "plain ", G, best / nph * 1e6, bad);
    }
  hd_kernel k2, kn; if (hd_kernel_get(c, "k_mega2", &k2) || hd_kernel_get(c, "k_nop", &kn)) return 1;
  const uint32_t ncy = 5000;
  for (uint32_t nw = 0; nw <= 2000; nw += 2000)
  for (int i = 2; i < 5; i++) {
    const uint32_t G = gs[i] + 1; uint32_t *f = fb.ptr;
    for (uint32_t sl = 0; sl <= 4; sl += 2) {
      f[0] = 0; f[16] = 0;
      struct { uint32_t *go, *fin; uint32_t ncy, G, sl, nw; } a = { f, f + 16, ncy, G, sl, nw };
      const double t0 = now(); hd_dispatch(q, &k2, &a, sizeof a, G, 1, 1, 256, 1, 1); hd_finish(q);
      printf("hybrid work %u, 1 + %2u workgroups, sleep %u: %.2f us / cycle\n", nw, G - 1, sl, (now() - t0) / ncy * 1e6);
    }
    struct { uint32_t *go; uint32_t nw; } n = { f, 0 }, n2 = { f, nw };
    const double t0 = now();
    for (uint32_t r = 0; r < ncy; r++) { hd_dispatch(q, &kn, &n, sizeof n, 1, 1, 1, 256, 1, 1); hd_barrier(q); hd_dispatch(q, &kn, &n2, sizeof n2, G - 1, 1, 1, 256, 1, 1); hd_barrier(q); }
    hd_finish(q);
    printf("CP     work %u, 1 then %2u workgroups, 2 barriers: %.2f us / cycle\n", nw, G - 1, (now() - t0) / ncy * 1e6);
  }
  return 0;
}
