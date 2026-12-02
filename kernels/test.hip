#include "halo_dev.h"

HD_KERNEL HD_BLOCK(32) void k_empty() {}

HD_KERNEL HD_BLOCK(256) void k_fill(u32 *out, u32 v, u32 n) {
  u32 i = bid() * 256 + tid();
  if (i < n) out[i] = v + i;
}

HD_KERNEL HD_BLOCK(256) void k_inc(u32 *p, u32 n) {
  u32 i = bid() * 256 + tid();
  if (i < n) p[i] += 1;
}

// Streaming read bandwidth: grid-stride over n16 16-byte vectors, xor-reduce, one u32 per thread-block.
// nthreads = gridDim * 256, passed explicitly (no implicit kernargs).
HD_KERNEL HD_BLOCK(256) void k_read(const u32x4 *HD_RESTRICT src, u64 n16, u64 nthreads, u32 *HD_RESTRICT out) {
  u64 i = (u64)bid() * 256 + tid();
  u32x4 a = {0, 0, 0, 0}, b = a, c = a, d = a;
  u64 s = nthreads;
  for (; i + 3 * s < n16; i += 4 * s) {
    a ^= ld_nt(src + i); b ^= ld_nt(src + i + s); c ^= ld_nt(src + i + 2 * s); d ^= ld_nt(src + i + 3 * s);
  }
  for (; i < n16; i += s) a ^= ld_nt(src + i);
  a ^= b ^ c ^ d;
  u32 x = a.x ^ a.y ^ a.z ^ a.w;
  // wave32 xor-reduce then one atomic per wave
  for (int o = 16; o; o >>= 1) x ^= __builtin_amdgcn_ds_bpermute((int)((lane() ^ o) << 2), (int)x);
  if (lane() == 0) __hip_atomic_fetch_xor(out, x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Streaming write bandwidth.
HD_KERNEL HD_BLOCK(256) void k_write(u32x4 *HD_RESTRICT dst, u64 n16, u64 nthreads, u32 v) {
  u32x4 val = {v, v, v, v};
  for (u64 i = (u64)bid() * 256 + tid(); i < n16; i += nthreads) st_nt(dst + i, val);
}
