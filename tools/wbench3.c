// does hd_barrier order two dispatches? A (nwg workgroups, long) writes flags at its end, B copies them after a barrier
#include "halo.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
  hd_dev *d = hd_open();
  hd_queue *q = hd_queue_create(d);
  hd_code *c = hd_load(d, argc > 1 ? argv[1] : "build/wbench.hsaco");
  hd_buf fb, ob; hd_alloc(d, 65536, HD_MEM_UNCACHED, &fb); hd_alloc(d, 65536, HD_MEM_UNCACHED, &ob);
  hd_kernel ka, kb; if (hd_kernel_get(c, "k_bA", &ka) || hd_kernel_get(c, "k_bB", &kb)) return 1;
  const uint32_t ns[] = { 1, 8, 40, 80, 160 };
  for (int i = 0; i < 5; i++) {
    const uint32_t nwg = ns[i];
    int bad = 0;
    for (int r = 0; r < 20; r++) {
      memset(fb.ptr, 0, 4096); memset(ob.ptr, 0xff, 4096);
      struct { uint32_t n; void *f; float s; } a = { 200000, fb.ptr, 1.0001f };
      struct { void *f, *o; uint32_t n; } b = { fb.ptr, ob.ptr, nwg };
      hd_dispatch(q, &ka, &a, sizeof a, nwg, 1, 1, 256, 1, 1);
      hd_barrier(q);
      hd_dispatch(q, &kb, &b, sizeof b, 1, 1, 1, 256, 1, 1);
      hd_finish(q);
      uint32_t z = 0; for (uint32_t k = 0; k < nwg; k++) z += ((uint32_t *)ob.ptr)[k] != 1;
      if (z) bad++;
    }
    printf("A with %3u workgroups: B saw unfinished A in %d / 20 runs\n", nwg, bad);
  }
  return 0;
}
