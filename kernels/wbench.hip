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

// megakernel feasibility: one dispatch, G workgroups, nph phases synchronized through an atomic counter (no CP barrier).
// Even phase p: workgroup (p / 2) % G writes buf[0..1024) = p + 1. Odd phase: every workgroup checks buf == p (mode 0:
// plain loads, 1: atomic loads). A workgroup ends a phase with done += 1; phase p starts when done == p * G.
HD_KERNEL HD_BLOCK(256) void k_mega(u32 *done, u32 *buf, u32 *bad, u32 nph, u32 G, u32 mode) {
  const u32 t = tid(), b = bid();
  u32 nb = 0;
  for (u32 p = 0; p < nph; p++) {
    if (t == 0) while (__hip_atomic_load(done, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < p * G) { if (mode & 2) __builtin_amdgcn_s_sleep(2); }
    sync();
    if (!(p & 1)) { if (b == (p / 2) % G) for (u32 k = 0; k < 4; k++) buf[t + 256 * k] = p + 1; }
    else for (u32 k = 0; k < 4; k++) {
      const u32 v = mode & 1 ? __hip_atomic_load(&buf[t + 256 * k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : buf[t + 256 * k];
      nb += v != p;
    }
    sync();
    if (t == 0) __hip_atomic_fetch_add(done, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  if (nb) __hip_atomic_fetch_add(bad, nb, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// hybrid: workgroup 0 = coordinator (a small op per cycle, then go = cycle), the others = streamers: wait for go, work
// (nw dependent FMAs), fin += 1; the coordinator waits for fin == cycle * (G - 1). sl: s_sleep argument while polling.
HD_KERNEL HD_BLOCK(256) void k_mega2(u32 *go, u32 *fin, u32 ncy, u32 G, u32 sl, u32 nw) {
  const u32 t = tid(), b = bid();
  f32 a = (f32)t;
  for (u32 c = 1; c <= ncy; c++) {
    if (b == 0) {
      if (t == 0) { while (__hip_atomic_load(fin, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < (c - 1) * (G - 1)) { for (u32 z = 0; z < sl; z++) __builtin_amdgcn_s_sleep(2); }
                    __hip_atomic_store(go, c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
      sync();
    } else {
      if (t == 0) while (__hip_atomic_load(go, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < c) { for (u32 z = 0; z < sl; z++) __builtin_amdgcn_s_sleep(2); }
      sync();
      for (u32 i = 0; i < nw; i++) a = __builtin_fmaf(a, 1.0001f, 0.5f);
      sync();
      if (t == 0) __hip_atomic_fetch_add(fin, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
  if (a == 1.2345f) *go = 0;
}
HD_KERNEL HD_BLOCK(256) void k_nop(u32 *go, u32 nw) { f32 a = (f32)tid(); for (u32 i = 0; i < nw; i++) a = __builtin_fmaf(a, 1.0001f, 0.5f); if (a == 1.2345f) *go = 0; }

// streaming read: workgroup b reads vectors [b * per, (b + 1) * per) of p (16 bytes each), thread t the vectors t + 256 j
HD_KERNEL HD_BLOCK(256) void k_rd(const u32x4 *p, u32 *out, u32 per) {
  const u32x4 *q = p + (u64)bid() * per;
  u32x4 s = {0, 0, 0, 0};
  for (u32 j = tid(); j < per; j += 1024) { s ^= q[j]; s ^= q[j + 256]; s ^= q[j + 512]; s ^= q[j + 768]; }   // per % 1024 == 0: every vector once
  out[bid() * 256 + tid()] = s.x ^ s.y ^ s.z ^ s.w;
}
// CPU round trip: writes 2304 floats (in + 1)
HD_KERNEL HD_BLOCK(256) void k_rt(const f32 *in, f32 *out) { for (u32 i = tid(); i < 2304; i += 256) out[i] = in[i] + 1.0f; }

// streaming write / read-modify of the same layout as k_rd (mode 0: write, 1: read)
HD_KERNEL HD_BLOCK(256) void k_wr(u32x4 *p, u32 *out, u32 per, u32 mode) {
  u32x4 *q = p + (u64)bid() * per;
  u32x4 s = {bid(), 0, 0, 0};
  for (u32 j = tid(); j < per; j += 1024) {
    if (mode) { s ^= q[j]; s ^= q[j + 256]; s ^= q[j + 512]; s ^= q[j + 768]; }
    else { q[j] = s; q[j + 256] = s; q[j + 512] = s; q[j + 768] = s; }
  }
  if (mode) out[bid() * 256 + tid()] = s.x ^ s.y ^ s.z ^ s.w;
}
// rounding probe of v_wmma_f32_16x16x16_f16: D[r][c] = C[r][c] + sum_k A[r][k] B[c][k], one wave per workgroup (trial)
HD_KERNEL HD_BLOCK(32) void k_wmr(const u16 *A, const u16 *B, const f32 *C, f32 *D) {
  const u32 l = lane(), tr = bid();
  A += tr * 256; B += tr * 256; C += tr * 256; D += tr * 256;
  v8i a = *(const v8i *)(A + (l & 15) * 16), b = *(const v8i *)(B + (l & 15) * 16);
  v8f c;
  for (u32 v = 0; v < 8; v++) c[v] = C[(2 * v + (l >> 4)) * 16 + (l & 15)];
  asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b));
  for (u32 v = 0; v < 8; v++) D[(2 * v + (l >> 4)) * 16 + (l & 15)] = c[v];
}
