// halo smoke test + micro-benchmarks. Usage: smoke <kernels.hsaco> [file-to-mmap]
#define _GNU_SOURCE
#include "halo.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + t.tv_nsec * 1e-9; }
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); exit(1); } } while (0)

static hd_dev *d; static hd_queue *q;
static hd_kernel k_empty, k_fill, k_inc, k_read, k_write;
static uint64_t *ts;  // uncached timestamp slots

static double gpu_us(void) { return (double)(ts[1] - ts[0]) / hd_gpu_ticks_per_us(); }

static double bw_read(void *p, size_t bytes, uint32_t *out) {
  struct { void *src; uint64_t n16, nthreads; uint32_t *out; } a = { p, bytes / 16, 0, out };
  uint32_t blocks = 40 * 32;  // 40 CU x 32 waves-ish of 256 threads
  a.nthreads = (uint64_t)blocks * 256;
  double best = 1e30;
  for (int r = 0; r < 4; r++) {
    *out = 0;
    hd_timestamp(q, &ts[0]);
    hd_dispatch(q, &k_read, &a, sizeof a, blocks, 1, 1, 256, 1, 1);
    hd_timestamp(q, &ts[1]);
    hd_finish(q);
    if (gpu_us() < best) best = gpu_us();
  }
  return (double)bytes / (best * 1e-6) / 1e9;
}

static uint32_t cpu_xor(const void *p, size_t bytes) {
  const uint32_t *w = p; uint32_t x = 0;
  for (size_t i = 0; i < bytes / 4; i++) x ^= w[i];
  return x;
}

int main(int argc, char **argv) {
  CHECK(argc >= 2, "usage: smoke kernels.hsaco [file]");
  double t0 = now();
  d = hd_open();
  q = hd_queue_create(d);
  hd_code *c = hd_load(d, argv[1]);
  CHECK(!hd_kernel_get(c, "k_empty", &k_empty) && !hd_kernel_get(c, "k_fill", &k_fill) && !hd_kernel_get(c, "k_inc", &k_inc) &&
        !hd_kernel_get(c, "k_read", &k_read) && !hd_kernel_get(c, "k_write", &k_write), "kernel lookup");
  printf("init: %.1f ms (open+queue+load)\n", (now() - t0) * 1e3);

  hd_buf sig; hd_alloc(d, 4096, HD_MEM_UNCACHED, &sig); ts = sig.ptr;

  // ---- 1. correctness: fill -----------------------------------------------
  const uint32_t n = 1u << 20;
  hd_buf b; CHECK(!hd_alloc(d, n * 4, HD_MEM_CACHED, &b), "alloc");
  uint32_t *u = b.ptr; memset(u, 0xff, n * 4);
  struct { uint32_t *out; uint32_t v, n; } fa = { u, 7, n };
  hd_dispatch(q, &k_fill, &fa, sizeof fa, n / 256, 1, 1, 256, 1, 1);
  hd_finish(q);
  for (uint32_t i = 0; i < n; i++) CHECK(u[i] == 7 + i, "fill u[%u]=%u", i, u[i]);
  printf("fill: OK\n");

  // ---- 2. ordering: 1000 dependent increments with barriers -----------------
  struct { uint32_t *p; uint32_t n; } ia = { u, n };
  for (int i = 0; i < 1000; i++) { hd_dispatch(q, &k_inc, &ia, sizeof ia, n / 256, 1, 1, 256, 1, 1); hd_barrier(q); }
  hd_finish(q);
  for (uint32_t i = 0; i < n; i++) CHECK(u[i] == 1007 + i, "chain u[%u]=%u", i, u[i]);
  printf("chain x1000 with barriers: OK\n");

  // ---- 3. latency ------------------------------------------------------------
  for (int i = 0; i < 100; i++) { hd_dispatch(q, &k_empty, NULL, 0, 1, 1, 1, 32, 1, 1); hd_finish(q); }
  const int N = 5000;
  double t = now();
  for (int i = 0; i < N; i++) { hd_dispatch(q, &k_empty, NULL, 0, 1, 1, 1, 32, 1, 1); hd_finish(q); }
  printf("round trip (dispatch+submit+wait, empty kernel): %.2f us\n", (now() - t) / N * 1e6);

  t = now();
  hd_timestamp(q, &ts[0]);
  for (int i = 0; i < N; i++) { hd_dispatch(q, &k_empty, NULL, 0, 1, 1, 1, 32, 1, 1); hd_barrier(q); }
  hd_timestamp(q, &ts[1]);
  double cpu = now() - t;
  hd_finish(q);
  printf("serialized dispatch: GPU %.2f us/kernel, CPU record %.3f us/kernel\n", gpu_us() / N, cpu / N * 1e6);

  hd_timestamp(q, &ts[0]);
  for (int i = 0; i < N; i++) hd_dispatch(q, &k_empty, NULL, 0, 1, 1, 1, 32, 1, 1);
  hd_timestamp(q, &ts[1]);
  hd_finish(q);
  printf("independent dispatch (no barrier): GPU %.2f us/kernel\n", gpu_us() / N);

  // ---- 4. graph replay -------------------------------------------------------
  memset(u, 0, n * 4);
  hd_graph *g = hd_graph_begin(q);
  for (int i = 0; i < 1000; i++) { hd_dispatch(q, &k_inc, &ia, sizeof ia, n / 256, 1, 1, 256, 1, 1); hd_barrier(q); }
  hd_graph_end(q);
  hd_graph_launch(q, g); hd_finish(q);
  t = now();
  hd_timestamp(q, &ts[0]);
  for (int r = 0; r < 10; r++) hd_graph_launch(q, g);
  hd_timestamp(q, &ts[1]);
  double rec = now() - t;
  hd_finish(q);
  for (uint32_t i = 0; i < n; i++) CHECK(u[i] == 11000, "graph u[%u]=%u", i, u[i]);
  printf("graph: 10x1000 dependent 1M-elt kernels OK, GPU %.2f us/kernel, CPU %.3f us per graph launch\n", gpu_us() / 10000, rec / 10 * 1e6);
  hd_graph_destroy(d, g);

  // ---- 5. bandwidth --------------------------------------------------------
  size_t big = (size_t)8 << 30;
  hd_buf bb; CHECK(!hd_alloc(d, big, HD_MEM_CACHED, &bb), "alloc 8G");
  memset(bb.ptr, 0x5a, big);
  ((uint32_t *)bb.ptr)[12345] = 0xdeadbeef;
  uint32_t *out = (uint32_t *)ts + 64;
  double gbs = bw_read(bb.ptr, big, out);
  CHECK(*out == cpu_xor(bb.ptr, big), "read xor mismatch %08x", *out);
  printf("read  BW  GTT 8 GiB: %.1f GB/s (xor verified)\n", gbs);
  {
    struct { void *dst; uint64_t n16, nthreads; uint32_t v; } wa = { bb.ptr, big / 16, 1280ull * 256, 3 };
    double best = 1e30;
    for (int r = 0; r < 4; r++) {
      hd_timestamp(q, &ts[0]); hd_dispatch(q, &k_write, &wa, sizeof wa, 1280, 1, 1, 256, 1, 1); hd_timestamp(q, &ts[1]); hd_finish(q);
      if (gpu_us() < best) best = gpu_us();
    }
    printf("write BW  GTT 8 GiB: %.1f GB/s\n", (double)big / (best * 1e-6) / 1e9);
    CHECK(((uint32_t *)bb.ptr)[big / 4 - 1] == 3, "write check");
  }
  hd_free(d, &bb);

  // ---- 6. zero-copy: plain malloc memory -------------------------------------
  size_t hs = (size_t)2 << 30;
  void *hm = aligned_alloc(2 << 20, hs); memset(hm, 0x33, hs); ((uint32_t *)hm)[777] = 0x1234;
  hd_buf hb; CHECK(!hd_register(d, hm, hs, &hb), "register malloc");
  gbs = bw_read(hm, hs, out);
  CHECK(*out == cpu_xor(hm, hs), "userptr xor mismatch");
  printf("read  BW  malloc'd 2 GiB (userptr, zero copy): %.1f GB/s (verified)\n", gbs);
  hd_free(d, &hb); free(hm);

  // ---- 7. zero-copy: mmapped file (e.g. GGUF) --------------------------------
  if (argc >= 3) {
    int fd = open(argv[2], O_RDONLY); CHECK(fd >= 0, "open %s", argv[2]);
    struct stat st; fstat(fd, &st);
    size_t fs = (size_t)st.st_size & ~(size_t)4095;
    if (fs > ((size_t)16 << 30)) fs = (size_t)16 << 30;
    t = now();
    void *fm = mmap(NULL, fs, PROT_READ, MAP_SHARED | MAP_POPULATE, fd, 0); CHECK(fm != MAP_FAILED, "mmap");
    double tmap = now() - t; t = now();
    hd_buf fb; int r = hd_register(d, fm, fs, &fb);
    CHECK(!r, "register file mmap: %d", r);
    double treg = now() - t;
    gbs = bw_read(fm, fs, out);
    CHECK(*out == cpu_xor(fm, fs), "file xor mismatch");
    printf("file %.2f GiB: mmap+populate %.0f ms, register %.0f ms, GPU read %.1f GB/s (verified, zero copy)\n",
           fs / 1073741824.0, tmap * 1e3, treg * 1e3, gbs);
    hd_free(d, &fb); munmap(fm, fs); close(fd);
  }

  hd_queue_destroy(q);
  hd_close(d);
  printf("ALL OK\n");
  return 0;
}
