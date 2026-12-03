// How does v_wmma_f32_16x16x16_f16 round? Crafted trials against candidate models computed on the CPU.
//   wmma_round [wbench.hsaco]
#define _GNU_SOURCE
#include "halo.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#define NT 4096
static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
static uint16_t f2h(float f) { return (uint16_t)_cvtss_sh(f, 0); }
static float h2f(uint16_t h) { return _cvtsh_ss(h); }
int main(int argc, char **argv) {
  hd_dev *d = hd_open(); hd_queue *q = hd_queue_create(d);
  hd_code *c = hd_load(d, argc > 1 ? argv[1] : "build/wbench.hsaco");
  hd_kernel k; if (hd_kernel_get(c, "k_wmr", &k)) return 1;
  hd_buf bA, bB, bC, bD;
  hd_alloc(d, NT * 256 * 2, HD_MEM_CACHED, &bA); hd_alloc(d, NT * 256 * 2, HD_MEM_CACHED, &bB);
  hd_alloc(d, NT * 256 * 4, HD_MEM_CACHED, &bC); hd_alloc(d, NT * 256 * 4, HD_MEM_CACHED, &bD);
  uint16_t *A = bA.ptr, *B = bB.ptr; float *C = bC.ptr, *D = bD.ptr;
  // classes of trials: 0 small integers (everything exact), 1 integers x one power-of-two scale and a large C
  // (the sum is exact, C + sum is not: one rounding expected), 2 two scales in the same step, 3 random f16 with a
  // limited exponent range (the exact sum fits a double), 4 massive cancellation
  for (int t = 0; t < NT; t++) {
    const int cls = t % 5;
    for (int i = 0; i < 256; i++) {
      float a, b, cc;
      const int k = i % 16;
      switch (cls) {
      case 0: a = (float)((int)(rnd() % 255) - 127); b = (float)((int)(rnd() % 25) - 12); cc = (float)((int)(rnd() % 2001) - 1000); break;
      case 1: a = (float)((int)(rnd() % 255) - 127); b = (float)((int)(rnd() % 25) - 12) * 0.001953125f; cc = (float)(rnd() % 16777216) * (rnd() % 2 ? 1.0f : 0.0078125f); break;
      case 2: a = (float)((int)(rnd() % 255) - 127); b = (float)((int)(rnd() % 25) - 12) * (k < 8 ? 64.0f : 0.0009765625f); cc = (float)((int)(rnd() % 2001) - 1000) * 0.37f; break;
      case 3: a = h2f(f2h(((float)(rnd() % 65536) / 32768.0f - 1.0f) * 8.0f)); b = h2f(f2h(((float)(rnd() % 65536) / 32768.0f - 1.0f) * 8.0f)); cc = ((float)(rnd() % 65536) / 32768.0f - 1.0f) * 300.0f; break;
      default: a = h2f(f2h((k & 1 ? -1.0f : 1.0f) * (k < 14 ? 1000.0f : (float)(rnd() % 100) / 512.0f))); b = h2f(f2h(k < 14 ? 50.0f : 1.0f + (float)(rnd() % 100) / 1024.0f)); cc = (float)(rnd() % 1000) / 4096.0f; break;
      }
      A[t * 256 + i] = f2h(a); B[t * 256 + i] = f2h(b); C[t * 256 + i] = cc;
    }
  }
  if (getenv("WR_DIAG")) for (int i = 0; i < 256; i++) { const int r = i / 16, k = i % 16;
    A[i] = f2h(k == 0 ? (float)(r + 1) : 0.0f); B[i] = f2h(k == 0 ? (float)(r + 1) : 0.0f); C[i] = 0.0f;
    A[256 + i] = f2h(k == r ? 1.0f : 0.0f); B[256 + i] = f2h((float)(100 * r + k)); C[256 + i] = 0.0f;
    A[512 + i] = f2h(0.0f); B[512 + i] = f2h(0.0f); C[512 + i] = (float)i; }
  struct { void *A, *B, *C, *D; } a = { A, B, C, D };
  hd_dispatch(q, &k, &a, sizeof a, NT, 1, 1, 32, 1, 1); hd_finish(q);
  if (getenv("WR_DIAG")) { for (int t = 0; t < 3; t++) { printf("diag %d\n", t); for (int r = 0; r < 16; r++) { for (int cl = 0; cl < 16; cl++) printf("%5g", D[t * 256 + r * 16 + cl]); printf("\n"); } } return 0; }
  // models. Products of two f16 are exact in f32 (22 bits) when no underflow.
  const char *name[] = { "exact sum, one rounding", "c then k ascending, f32 adds", "c then k ascending, fma", "products k ascending in f32, then + c",
                         "pairwise tree of products, then + c", "c then k descending, f32 adds", "exact sum of products rounded, then + c" };
  enum { NM = 7 };
  long ok[5][NM] = { { 0 } }, tot[5] = { 0 };
  for (int t = 0; t < NT; t++)
    for (int r = 0; r < 16; r++)
      for (int cl = 0; cl < 16; cl++) {
        const uint16_t *ar = A + t * 256 + r * 16, *br = B + t * 256 + cl * 16; const float cc = C[t * 256 + r * 16 + cl], got = D[t * 256 + r * 16 + cl];
        float p[16]; __float128 ex = cc, exs = 0; for (int kk = 0; kk < 16; kk++) { p[kk] = h2f(ar[kk]) * h2f(br[kk]); ex += (__float128)h2f(ar[kk]) * h2f(br[kk]); exs += (__float128)h2f(ar[kk]) * h2f(br[kk]); }
        float m[NM];
        m[0] = (float)ex;
        { volatile float s = cc; for (int kk = 0; kk < 16; kk++) s = s + p[kk]; m[1] = s; }
        { float s = cc; for (int kk = 0; kk < 16; kk++) s = fmaf(h2f(ar[kk]), h2f(br[kk]), s); m[2] = s; }
        { volatile float s = 0; for (int kk = 0; kk < 16; kk++) s = s + p[kk]; m[3] = s + cc; }
        { volatile float u[16]; for (int kk = 0; kk < 16; kk++) u[kk] = p[kk]; for (int w = 16; w > 1; w /= 2) for (int kk = 0; kk < w / 2; kk++) u[kk] = u[2 * kk] + u[2 * kk + 1]; m[4] = u[0] + cc; }
        { volatile float s = cc; for (int kk = 15; kk >= 0; kk--) s = s + p[kk]; m[5] = s; }
        m[6] = (float)exs + cc;
        tot[t % 5]++;
        for (int j = 0; j < NM; j++) ok[t % 5][j] += memcmp(&m[j], &got, 4) == 0;
      }
  if (getenv("WR_MAP")) for (int t = 0; t < 10; t += 5) { printf("trial %d (x = differs from the exact sum)\n", t);
    for (int r = 0; r < 16; r++) { for (int cl = 0; cl < 16; cl++) { double ex = C[t * 256 + r * 16 + cl]; for (int kk = 0; kk < 16; kk++) ex += (double)h2f(A[t * 256 + r * 16 + kk]) * h2f(B[t * 256 + cl * 16 + kk]);
      printf("%c", (float)ex == D[t * 256 + r * 16 + cl] ? '.' : 'x'); } printf("   row %d: got %g want %g\n", r, D[t * 256 + r * 16], (double)C[t * 256 + r * 16]); } }
  if (getenv("WR_MAP")) { int shown = 0; for (int r = 0; r < 16 && shown < 3; r++) for (int cl = 0; cl < 16 && shown < 3; cl++) {
      double ex = C[r * 16 + cl]; for (int kk = 0; kk < 16; kk++) ex += (double)h2f(A[r * 16 + kk]) * h2f(B[cl * 16 + kk]);
      if ((float)ex == D[r * 16 + cl]) continue; shown++;
      printf("r %d c %d: C %g got %g want %g (diff %g)\n  a:", r, cl, (double)C[r * 16 + cl], (double)D[r * 16 + cl], ex, D[r * 16 + cl] - ex);
      for (int kk = 0; kk < 16; kk++) printf(" %g", (double)h2f(A[r * 16 + kk])); printf("\n  b:"); for (int kk = 0; kk < 16; kk++) printf(" %g", (double)h2f(B[cl * 16 + kk])); printf("\n"); } }
  const char *cn[] = { "small integers", "integers x 2^-9, large C", "two scales in one step", "random f16", "cancellation" };
  printf("%-42s", "model \\ trial class");
  for (int cls = 0; cls < 5; cls++) printf(" | %-24s", cn[cls]);
  printf("\n");
  for (int j = 0; j < NM; j++) { printf("%-42s", name[j]); for (int cls = 0; cls < 5; cls++) printf(" | %7.3f %%               ", 100.0 * (double)ok[cls][j] / (double)tot[cls]); printf("\n"); }
  return 0;
}
