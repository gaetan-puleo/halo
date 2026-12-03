// microbenchmarks: WMMA iu8 throughput, and how much VALU work overlaps with it
#include "halo_dev.h"
typedef i32 v4i __attribute__((ext_vector_type(4)));
typedef i32 v8i __attribute__((ext_vector_type(8)));
typedef f32 v8f __attribute__((ext_vector_type(8)));
HD_DEV v8i W(v4i a, v4i b, v8i c) { return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false); }
// NV = VALU ops (cvt + fma pairs on 8 lanes-values) per WMMA
template <int NV>
HD_DEV void body(u32 n, u32 *out, f32 s) {
  v4i a = { (i32)tid(), 1, 2, 3 }, b = { 3, (i32)lane(), 1, 0 };
  v8i c0 = {0,0,0,0,0,0,0,0}, c1 = c0, c2 = c0, c3 = c0;
  v8f f0 = {0,0,0,0,0,0,0,0}, f1 = f0;
  for (u32 it = 0; it < n; it++) {
    c0 = W(a, b, c0); c1 = W(b, a, c1); c2 = W(a, a, c2); c3 = W(b, b, c3);
    if constexpr (NV > 0) {
      #pragma unroll
      for (int v = 0; v < 8; v++) { f0[v] = __builtin_fmaf((f32)c0[v], s, f0[v]); }
    }
    if constexpr (NV > 1) {
      #pragma unroll
      for (int v = 0; v < 8; v++) { f1[v] = __builtin_fmaf((f32)c1[v], s * f0[v], f1[v]); }
    }
    a.x ^= (i32)it;
  }
  i32 r = 0; f32 fr = 0;
  for (int v = 0; v < 8; v++) { r += c0[v] + c1[v] + c2[v] + c3[v]; fr += f0[v] + f1[v]; }
  if (r == 12345 || fr == 1.2345f) out[0] = (u32)r;
}
HD_KERNEL HD_BLOCK(256) void k_w0(u32 n, u32 *out, f32 s) { body<0>(n, out, s); }
HD_KERNEL HD_BLOCK(256) void k_w1(u32 n, u32 *out, f32 s) { body<1>(n, out, s); }
HD_KERNEL HD_BLOCK(256) void k_w2(u32 n, u32 *out, f32 s) { body<2>(n, out, s); }
// VALU only: the same cvt / fma work without WMMA
HD_KERNEL HD_BLOCK(256) void k_v2(u32 n, u32 *out, f32 s) {
  v8i c0 = { (i32)tid(), 1, 2, 3, 4, 5, 6, 7 }, c1 = c0;
  v8f f0 = {0,0,0,0,0,0,0,0}, f1 = f0;
  for (u32 it = 0; it < n; it++) {
    #pragma unroll
    for (int v = 0; v < 8; v++) { f0[v] = __builtin_fmaf((f32)c0[v], s, f0[v]); }
    #pragma unroll
    for (int v = 0; v < 8; v++) { f1[v] = __builtin_fmaf((f32)c1[v], s * f0[v], f1[v]); }
    c0.x ^= (i32)it; c1.y += (i32)it;
  }
  f32 fr = 0; for (int v = 0; v < 8; v++) fr += f0[v] + f1[v];
  if (fr == 1.2345f) out[0] = 1;
}
// dependent FMA chain (1 accumulator) vs 4 independent chains, per wave
HD_KERNEL HD_BLOCK(256) void k_chain1(u32 n, u32 *out, f32 s) {
  f32 a = (f32)tid();
  for (u32 it = 0; it < n; it++) {
    #pragma unroll
    for (int k = 0; k < 16; k++) a = __builtin_fmaf(a, s, 0.5f);
  }
  if (a == 1.2345f) out[0] = 1;
}
HD_KERNEL HD_BLOCK(256) void k_chain4(u32 n, u32 *out, f32 s) {
  f32 a = (f32)tid(), b = a + 1, c = a + 2, d = a + 3;
  for (u32 it = 0; it < n; it++) {
    #pragma unroll
    for (int k = 0; k < 4; k++) { a = __builtin_fmaf(a, s, 0.5f); b = __builtin_fmaf(b, s, 0.5f); c = __builtin_fmaf(c, s, 0.5f); d = __builtin_fmaf(d, s, 0.5f); }
  }
  if (a + b + c + d == 1.2345f) out[0] = 1;
}
HD_KERNEL HD_BLOCK(256) void k_chain8(u32 n, u32 *out, f32 s) {
  f32 x[8]; for (int i = 0; i < 8; i++) x[i] = (f32)tid() + i;
  for (u32 it = 0; it < n; it++) {
    #pragma unroll
    for (int k = 0; k < 2; k++)
      #pragma unroll
      for (int i = 0; i < 8; i++) x[i] = __builtin_fmaf(x[i], s, 0.5f);
  }
  f32 r = 0; for (int i = 0; i < 8; i++) r += x[i];
  if (r == 1.2345f) out[0] = 1;
}
// barrier test: A spins (dependent FMAs) then writes flag[bid] = 1; B (after a barrier) copies the flags
HD_KERNEL HD_BLOCK(256) void k_bA(u32 n, u32 *flag, f32 s) {
  f32 a = (f32)tid();
  for (u32 it = 0; it < n; it++) a = __builtin_fmaf(a, s, 0.5f);
  if (tid() == 0) __hip_atomic_store(&flag[bid()], a == 1.2345f ? 2u : 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
HD_KERNEL HD_BLOCK(256) void k_bB(const u32 *flag, u32 *out, u32 nwg) {
  const u32 i = tid();
  if (i < nwg) out[i] = __hip_atomic_load(&flag[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
