// Strix Halo memory paths: GPU streaming read from GTT and from the VRAM carve-out, alone and next to CPU readers;
// GPU -> CPU -> GPU round trip on shared memory
#define _GNU_SOURCE
#include "halo.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <sys/mman.h>
#include <immintrin.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static volatile int stop; static uint8_t *cbuf; static size_t cbytes; static uint64_t cdone[64];
static void *reader(void *arg) {
  const long id = (long)arg; const size_t per = cbytes / 64 & ~(size_t)63; const uint8_t *p = cbuf + id * per;
  __m512i s = _mm512_setzero_si512();
  while (!stop) { for (size_t i = 0; i < per; i += 64) s = _mm512_xor_si512(s, _mm512_load_si512((const void *)(p + i))); cdone[id] += per; }
  return (void *)(long)_mm512_reduce_add_epi64(s);
}
int main(int argc, char **argv) {
  hd_dev *d = hd_open();
  hd_queue *q = hd_queue_create(d);
  hd_code *c = hd_load(d, argc > 1 ? argv[1] : "build/wbench.hsaco");
  hd_kernel krd, krt; if (hd_kernel_get(c, "k_rd", &krd) || hd_kernel_get(c, "k_rt", &krt)) return 1;
  hd_buf ob; hd_alloc(d, 1 << 22, HD_MEM_CACHED, &ob);
  const uint32_t nwg = 4096;
  if (argc > 3 && !strcmp(argv[2], "huge")) {   // N GiB of 1 GiB hugetlb pages registered as userptr, against GTT of the same size
    const size_t bytes = (size_t)atoi(argv[3]) << 30;
    for (int kind = 0; kind < 2; kind++) {
      hd_buf b; void *p = NULL;
      if (kind) { p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | (30 << 26), -1, 0);
                  if (p == MAP_FAILED) { perror("mmap 1G"); return 1; }
                  memset(p, 1, bytes);
                  const int e = hd_register(d, p, bytes, &b); if (e) { printf("register failed %d\n", e); return 1; } }
      else { if (hd_alloc(d, bytes, HD_MEM_CACHED, &b)) return 1; memset(b.ptr, 1, bytes); }
      const uint32_t per = (uint32_t)(bytes / 16 / nwg) & ~1023u;
      struct { void *p; uint32_t *o; uint32_t per; } a = { b.ptr, ob.ptr, per };
      for (int rep = 0; rep < 2; rep++) {
        const int reps = (int)(((size_t)64 << 30) / bytes) + 1;
        hd_dispatch(q, &krd, &a, sizeof a, nwg, 1, 1, 256, 1, 1); hd_finish(q);
        const double t0 = now();
        for (int r = 0; r < reps; r++) { hd_dispatch(q, &krd, &a, sizeof a, nwg, 1, 1, 256, 1, 1); hd_barrier(q); }
        hd_finish(q);
        printf("%s %zu GiB: %6.1f GB/s\n", kind ? "1G pages (userptr)" : "GTT               ", bytes >> 30, (double)per * 16 * nwg * reps / (now() - t0) / 1e9);
      }
      if (!kind) hd_free(d, &b);
    }
    return 0;
  }
  if (argc > 2 && !strcmp(argv[2], "cache")) {   // write then read the same buffer, by size: is the last-level cache write-back?
    hd_kernel kwr; if (hd_kernel_get(c, "k_wr", &kwr)) return 1;
    const double mbs[] = { 4, 12, 24, 48, 200, 1024 };
    for (int i = 0; i < 6; i++) {
      const size_t bytes = (size_t)(mbs[i] * 1048576);
      hd_buf b; if (hd_alloc(d, bytes, HD_MEM_CACHED, &b)) return 1; memset(b.ptr, 1, bytes);
      const uint32_t g = bytes >= ((size_t)64 << 20) ? 4096 : 256, per = (uint32_t)(bytes / 16 / g) & ~1023u;
      const int reps = (int)(((size_t)4 << 30) / bytes) + 1;
      double tm[3];
      for (int m = 0; m < 3; m++) {   // 0: writes only, 1: reads only, 2: write then read (two dispatches)
        struct { void *p; uint32_t *o; uint32_t per, mode; } a = { b.ptr, ob.ptr, per, 0 };
        const double t0 = now();
        for (int r = 0; r < reps; r++) {
          if (m != 1) { a.mode = 0; hd_dispatch(q, &kwr, &a, sizeof a, g, 1, 1, 256, 1, 1); hd_barrier(q); }
          if (m != 0) { a.mode = 1; hd_dispatch(q, &kwr, &a, sizeof a, g, 1, 1, 256, 1, 1); hd_barrier(q); }
        }
        hd_finish(q); tm[m] = (now() - t0) / reps;
      }
      const double gb = (double)per * 16 * g / 1e9;
      printf("%6.0f MiB: write %6.1f GB/s | read %6.1f GB/s | write + read %6.1f GB/s (per pass)\n", mbs[i], gb / tm[0], gb / tm[1], 2 * gb / tm[2]);
      hd_free(d, &b);
    }
    return 0;
  }
  if (argc > 3 && !strcmp(argv[2], "wg")) {   // fixed buffer (GiB), workgroup count sweep: bytes streamed per workgroup
    const size_t bytes = (size_t)atoi(argv[3]) << 30;
    hd_buf b, ob2; if (hd_alloc(d, bytes, HD_MEM_CACHED, &b) || hd_alloc(d, (size_t)1 << 28, HD_MEM_CACHED, &ob2)) return 1;
    memset(b.ptr, 1, bytes);
    for (uint32_t g = 256; g <= 262144; g *= 4) {
      const uint32_t per = (uint32_t)(bytes / 16 / g) & ~1023u;
      struct { void *p; uint32_t *o; uint32_t per; } a = { b.ptr, ob2.ptr, per };
      const int reps = 6;
      hd_dispatch(q, &krd, &a, sizeof a, g, 1, 1, 256, 1, 1); hd_finish(q);
      const double t0 = now();
      for (int r = 0; r < reps; r++) { hd_dispatch(q, &krd, &a, sizeof a, g, 1, 1, 256, 1, 1); hd_barrier(q); }
      hd_finish(q);
      printf("%zu GiB, %6u workgroups (%8.0f KB each): %6.1f GB/s\n", bytes >> 30, g, per * 16 / 1024.0, (double)per * 16 * g * reps / (now() - t0) / 1e9);
    }
    return 0;
  }
  if (argc > 2) {   // size sweep (GiB list): streaming read bandwidth against the buffer size (TLB reach)
    for (int i = 2; i < argc; i++) {
      const size_t bytes = (size_t)(atof(argv[i]) * 1024) << 20;
      hd_buf b; if (hd_alloc(d, bytes, HD_MEM_CACHED, &b)) { printf("alloc failed\n"); break; }
      memset(b.ptr, 1, bytes);
      const uint32_t per = (uint32_t)(bytes / 16 / nwg) & ~1023u;
      struct { void *p; uint32_t *o; uint32_t per; } a = { b.ptr, ob.ptr, per };
      const int reps = (int)(((size_t)48 << 30) / bytes) + 1;
      hd_dispatch(q, &krd, &a, sizeof a, nwg, 1, 1, 256, 1, 1); hd_finish(q);
      const double t0 = now();
      for (int r = 0; r < reps; r++) { hd_dispatch(q, &krd, &a, sizeof a, nwg, 1, 1, 256, 1, 1); hd_barrier(q); }
      hd_finish(q);
      printf("GTT %5.2f GiB: %6.1f GB/s\n", bytes / 1073741824.0, (double)per * 16 * nwg * reps / (now() - t0) / 1e9);
      hd_free(d, &b);
    }
    return 0;
  }
  for (int kind = 0; kind < 3; kind++) {   // GTT 8 GiB, VRAM 900 MiB, GTT 900 MiB
    const size_t bytes = kind ? (size_t)900 << 20 : (size_t)8 << 30;
    hd_buf b; if (hd_alloc(d, bytes, kind == 1 ? HD_MEM_VRAM : HD_MEM_CACHED, &b)) { printf("%s alloc failed\n", kind ? "VRAM" : "GTT"); continue; }
    memset(b.ptr, 1, bytes);
    const uint32_t per = (uint32_t)(bytes / 16 / nwg) & ~1023u;
    struct { void *p; uint32_t *o; uint32_t per; } a = { b.ptr, ob.ptr, per };
    for (int nt = 0; nt <= 16; nt = nt ? nt * 2 : (kind ? 99 : 2)) {
      if (nt == 99) break;
      pthread_t th[64]; stop = 0; memset(cdone, 0, sizeof cdone);
      if (nt) { if (!cbuf) { cbytes = (size_t)8 << 30; cbuf = aligned_alloc(1 << 21, cbytes); madvise(cbuf, cbytes, MADV_HUGEPAGE); memset(cbuf, 1, cbytes); }
                for (long i = 0; i < nt; i++) pthread_create(&th[i], NULL, reader, (void *)i); struct timespec ts = { 0, 300000000 }; nanosleep(&ts, NULL); }
      uint64_t c0 = 0; for (int i = 0; i < nt; i++) c0 += cdone[i];
      const int reps = kind ? 40 : 6;
      hd_dispatch(q, &krd, &a, sizeof a, nwg, 1, 1, 256, 1, 1); hd_finish(q);
      const double t0 = now();
      for (int r = 0; r < reps; r++) { hd_dispatch(q, &krd, &a, sizeof a, nwg, 1, 1, 256, 1, 1); hd_barrier(q); }
      hd_finish(q);
      const double dt = now() - t0;
      uint64_t c1 = 0; for (int i = 0; i < nt; i++) c1 += cdone[i];
      stop = 1; for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
      const double g = (double)per * 16 * nwg * reps / dt / 1e9, cg = (c1 - c0) / dt / 1e9;
      printf("%-4s GPU read %6.1f GB/s | %2d CPU readers %6.1f GB/s | total %6.1f GB/s\n", kind == 1 ? "VRAM" : kind ? "GTTs" : "GTT", g, nt, cg, g + cg);
    }
  }
  if (cbuf) {   // CPU alone
    for (int nt = 4; nt <= 32; nt *= 2) {
      pthread_t th[64]; stop = 0; memset(cdone, 0, sizeof cdone);
      for (long i = 0; i < nt; i++) pthread_create(&th[i], NULL, reader, (void *)i);
      struct timespec ts = { 0, 300000000 }; nanosleep(&ts, NULL);
      uint64_t c0 = 0; for (int i = 0; i < nt; i++) c0 += cdone[i];
      const double t0 = now(); struct timespec t1 = { 1, 0 }; nanosleep(&t1, NULL);
      uint64_t c1 = 0; for (int i = 0; i < nt; i++) c1 += cdone[i];
      const double dt = now() - t0; stop = 1; for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
      printf("CPU alone, %2d readers: %6.1f GB/s\n", nt, (c1 - c0) / dt / 1e9);
    }
  }
  {   // round trip: GPU kernel -> CPU reads its 9 KB output, writes the next input -> GPU kernel
    hd_buf xb; hd_alloc(d, 1 << 16, HD_MEM_CACHED, &xb); float *in = xb.ptr, *out = in + 4096; memset(in, 0, 1 << 16);
    struct { float *in, *out; } a = { in, out };
    const int N = 20000; double t0 = now();
    for (int i = 0; i < N; i++) { hd_dispatch(q, &krt, &a, sizeof a, 1, 1, 1, 256, 1, 1); hd_finish(q); for (int k = 0; k < 2304; k++) in[k] = out[k] * 0.5f; }
    const double rt = (now() - t0) / N * 1e6; t0 = now();
    for (int i = 0; i < N; i++) { hd_dispatch(q, &krt, &a, sizeof a, 1, 1, 1, 256, 1, 1); hd_barrier(q); }
    hd_finish(q);
    printf("round trip GPU -> CPU (9 KB read + write) -> GPU: %.2f us | GPU only (dispatch + barrier): %.2f us | out[5] %.3f\n", rt, (now() - t0) / N * 1e6, out[5]);
  }
  return 0;
}
