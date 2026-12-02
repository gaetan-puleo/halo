// Same micro-benchmarks as smoke.c, through ROCm/HIP, for comparison.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("HIP error %s at %d\n", hipGetErrorString(e), __LINE__); return 1; } } while (0)
typedef unsigned int u32; typedef unsigned long long u64;
typedef u32 u32x4 __attribute__((ext_vector_type(4)));

__global__ void __launch_bounds__(32) k_empty() {}
__global__ void __launch_bounds__(256) k_inc(u32 *p, u32 n) { u32 i = blockIdx.x * 256 + threadIdx.x; if (i < n) p[i] += 1; }
__global__ void __launch_bounds__(256) k_read(const u32x4 *__restrict__ src, u64 n16, u64 s, u32 *out) {
  u64 i = (u64)blockIdx.x * 256 + threadIdx.x;
  u32x4 a = {0, 0, 0, 0}, b = a, c = a, d = a;
  for (; i + 3 * s < n16; i += 4 * s) {
    a ^= __builtin_nontemporal_load(src + i); b ^= __builtin_nontemporal_load(src + i + s);
    c ^= __builtin_nontemporal_load(src + i + 2 * s); d ^= __builtin_nontemporal_load(src + i + 3 * s);
  }
  for (; i < n16; i += s) a ^= __builtin_nontemporal_load(src + i);
  a ^= b ^ c ^ d;
  u32 x = a.x ^ a.y ^ a.z ^ a.w;
  for (int o = 16; o; o >>= 1) x ^= __shfl_xor(x, o, 32);
  if ((threadIdx.x & 31) == 0) atomicXor(out, x);
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main() {
  double t0 = now();
  CK(hipSetDevice(0)); CK(hipFree(nullptr));
  hipStream_t s; CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  printf("[hip] init: %.1f ms\n", (now() - t0) * 1e3);
  hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
  const int N = 5000; float ms;

  for (int i = 0; i < 100; i++) { k_empty<<<1, 32, 0, s>>>(); CK(hipStreamSynchronize(s)); }
  double t = now();
  for (int i = 0; i < N; i++) { k_empty<<<1, 32, 0, s>>>(); hipStreamSynchronize(s); }
  printf("[hip] round trip (launch+sync, empty kernel): %.2f us\n", (now() - t) / N * 1e6);

  t = now();
  CK(hipEventRecord(e0, s));
  for (int i = 0; i < N; i++) k_empty<<<1, 32, 0, s>>>();
  CK(hipEventRecord(e1, s));
  double cpu = now() - t;
  CK(hipEventSynchronize(e1)); CK(hipEventElapsedTime(&ms, e0, e1));
  printf("[hip] serialized stream launches: GPU %.2f us/kernel, CPU %.3f us/kernel\n", ms * 1e3 / N, cpu / N * 1e6);

  const u32 n = 1u << 20; u32 *u; CK(hipMalloc(&u, n * 4)); CK(hipMemset(u, 0, n * 4));
  hipGraph_t g; hipGraphExec_t ge;
  CK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
  for (int i = 0; i < 1000; i++) k_inc<<<n / 256, 256, 0, s>>>(u, n);
  CK(hipStreamEndCapture(s, &g)); CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
  CK(hipGraphLaunch(ge, s)); CK(hipStreamSynchronize(s));
  t = now();
  CK(hipEventRecord(e0, s));
  for (int r = 0; r < 10; r++) CK(hipGraphLaunch(ge, s));
  CK(hipEventRecord(e1, s));
  double rec = now() - t;
  CK(hipEventSynchronize(e1)); CK(hipEventElapsedTime(&ms, e0, e1));
  u32 h; CK(hipMemcpy(&h, u, 4, hipMemcpyDeviceToHost));
  printf("[hip] graph: 10x1000 dependent 1M-elt kernels (u[0]=%u), GPU %.2f us/kernel, CPU %.3f us per graph launch\n", h, ms * 1e3 / 10000, rec / 10 * 1e6);

  size_t big = (size_t)8 << 30; void *bb; CK(hipMalloc(&bb, big)); CK(hipMemset(bb, 0x5a, big));
  u32 *out; CK(hipMalloc(&out, 4));
  float best = 1e30f;
  for (int r = 0; r < 4; r++) {
    CK(hipEventRecord(e0, s)); k_read<<<1280, 256, 0, s>>>((const u32x4 *)bb, big / 16, 1280ull * 256, out); CK(hipEventRecord(e1, s));
    CK(hipEventSynchronize(e1)); CK(hipEventElapsedTime(&ms, e0, e1)); if (ms < best) best = ms;
  }
  printf("[hip] read BW hipMalloc 8 GiB: %.1f GB/s\n", big / (best * 1e-3) / 1e9);
  CK(hipFree(bb));

  size_t hs = (size_t)2 << 30; void *hm = aligned_alloc(2 << 20, hs); memset(hm, 0x33, hs);
  t = now(); CK(hipHostRegister(hm, hs, hipHostRegisterDefault)); double treg = now() - t;
  void *dp; CK(hipHostGetDevicePointer(&dp, hm, 0));
  best = 1e30f;
  for (int r = 0; r < 4; r++) {
    CK(hipEventRecord(e0, s)); k_read<<<1280, 256, 0, s>>>((const u32x4 *)dp, hs / 16, 1280ull * 256, out); CK(hipEventRecord(e1, s));
    CK(hipEventSynchronize(e1)); CK(hipEventElapsedTime(&ms, e0, e1)); if (ms < best) best = ms;
  }
  printf("[hip] read BW malloc'd 2 GiB (hipHostRegister %.0f ms): %.1f GB/s\n", treg * 1e3, hs / (best * 1e-3) / 1e9);
  return 0;
}
