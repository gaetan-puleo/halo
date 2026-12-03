// LDS operand delivery for WMMA: what a ds_load_b128 pair + v_wmma round costs by row stride, lane mask, LDS size and
// load / WMMA interleaving (tools/lbench.c)
#include "halo_dev.h"
typedef i32 i32x8 __attribute__((ext_vector_type(8)));
typedef f32 v8f __attribute__((ext_vector_type(8)));
HD_DEV v8f wmma_f16(i32x8 a, i32x8 b, v8f c) { asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b)); return c; }
struct lb_args { u32 *out; u32 iters, stride, half, woff; };
// MODE 0: WMMA only; 1: loads only (xor); 2: load, WMMA, load, WMMA (one register set); 3: next fragment loaded before
// the WMMA of the current one (two register sets); 4: 4 fragments loaded, then 4 WMMAs
template <int MODE, int SZ, int NT> HD_DEV void lb_body(lb_args a) {
  HD_SHARED u8 buf[SZ];
  const u32 t = tid(), l = lane(), w = t / 32;
  for (u32 i = t; i < SZ / 4; i += NT) ((u32 *)buf)[i] = i * 2654435761u >> 28;
  sync();
  const u32 lim = (SZ - 16 * a.stride - 640) & ~15u;
  const u8 *base = buf + (l & 15) * a.stride + (w * a.woff) % lim;
  const bool on = !a.half || l < 16;
  auto ld = [&](u32 n) { i32x8 r = {0, 0, 0, 0, 0, 0, 0, 0}; if (on) r = *(const i32x8 *)(base + (n & 15) * 32); return r; };
  v8f c = {0, 0, 0, 0, 0, 0, 0, 0};
  i32x8 x = {1, 2, 3, 4, 5, 6, 7, 8};
  if constexpr (MODE == 0) { for (u32 it = 0; it < a.iters; it++) for (u32 n = 0; n < 16; n++) c = wmma_f16(x, x, c); }
  if constexpr (MODE == 1) { for (u32 it = 0; it < a.iters; it++) for (u32 n = 0; n < 16; n++) { x ^= ld(n); asm("" : "+v"(x)); } }
  if constexpr (MODE == 2) { for (u32 it = 0; it < a.iters; it++) for (u32 n = 0; n < 16; n++) { i32x8 f = ld(n); c = wmma_f16(f, f, c); } }
  if constexpr (MODE == 3) {
    i32x8 f = ld(0);
    for (u32 it = 0; it < a.iters; it++) for (u32 n = 0; n < 16; n++) { i32x8 g = ld(n + 1); asm("" : "+v"(g)); c = wmma_f16(f, f, c); f = g; }
  }
  if constexpr (MODE == 4) {
    for (u32 it = 0; it < a.iters; it++) for (u32 n = 0; n < 16; n += 4) {
      i32x8 f0 = ld(n), f1 = ld(n + 1), f2 = ld(n + 2), f3 = ld(n + 3);
      asm("" : "+v"(f0), "+v"(f1), "+v"(f2), "+v"(f3));
      c = wmma_f16(f0, f0, c); c = wmma_f16(f1, f1, c); c = wmma_f16(f2, f2, c); c = wmma_f16(f3, f3, c);
    }
  }
  // stores: 16 per round-group. 5: b16, lane l at byte l * stride (stride 2: 32 lanes in 64 bytes, as a transposing
  // scatter does); 6: b32; 7: b128 (stride >= 16); 8: mode 5 followed by a barrier-free load + WMMA (does a wave wait?)
  if constexpr (MODE >= 5) {
    u8 *sb = buf + (w * a.woff) % lim + l * a.stride;
    for (u32 it = 0; it < a.iters; it++) {
      u32 z = 0; asm("" : "+v"(z));   // opaque: the stores of an iteration are not dead
      for (u32 n = 0; n < 16; n++) {
        if constexpr (MODE == 5 || MODE == 8) *(u16 *)(sb + z + n * 80) = (u16)(x[0] + n);
        if constexpr (MODE == 6) *(u32 *)(sb + z + n * 80) = (u32)(x[0] + n);
        if constexpr (MODE == 7) *(u32x4 *)(sb + z + n * 80) = (u32x4){(u32)x[0], n, n, n};
      }
      if constexpr (MODE == 8) for (u32 n = 0; n < 16; n++) c = wmma_f16(x, x, c);
      asm("" : "+v"(x));
    }
  }
  // barriers: per iteration 16 WMMAs and 9: one sync; 10: two syncs; 11: one sync + 6 b128 stores before it and the
  // fragment loads after it (the staging pattern); 12: as 11 without the sync (wrong, timing only)
  if constexpr (MODE >= 9 && MODE <= 12) {
    for (u32 it = 0; it < a.iters; it++) {
      u32 z = 0; asm("" : "+v"(z));
      if constexpr (MODE >= 11) for (u32 n = 0; n < 6; n++) *(u32x4 *)(buf + ((t * 16 + n * NT * 16) % lim) + z) = (u32x4){(u32)x[0], n, n, n};
      if constexpr (MODE != 12) sync();
      if constexpr (MODE == 10) { asm("" : "+v"(x)); sync(); }
      for (u32 n = 0; n < 16; n++) { if constexpr (MODE >= 11) { i32x8 f = ld(n); c = wmma_f16(f, f, c); } else c = wmma_f16(x, x, c); }
    }
  }
  sync();
  a.out[(bid() * NT + t) & 0xffff] = __builtin_bit_cast(u32, c[0]) ^ (u32)x[0] ^ ((const u32 *)buf)[(t * 37) % (SZ / 4)];
}
#define LB(M, SZ, NT) HD_KERNEL HD_BLOCK(NT) void k_lb##M##_##SZ##_##NT(lb_args a) { lb_body<M, SZ, NT>(a); }
#define LBS(SZ, NT) LB(0, SZ, NT) LB(1, SZ, NT) LB(2, SZ, NT) LB(3, SZ, NT) LB(4, SZ, NT) LB(5, SZ, NT) LB(6, SZ, NT) LB(7, SZ, NT) LB(8, SZ, NT) LB(9, SZ, NT) LB(10, SZ, NT) LB(11, SZ, NT) LB(12, SZ, NT)
LBS(35840, 96) LBS(16384, 96) LBS(16384, 32) LBS(35840, 192) LBS(63488, 192)
LBS(32768, 96) LBS(31744, 96) LBS(28672, 96) LBS(24576, 96) LBS(21504, 96) LBS(20480, 96) LBS(12288, 96) LBS(43008, 96) LBS(63488, 96) LBS(32768, 192) LBS(21504, 192)
