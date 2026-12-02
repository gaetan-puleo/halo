// Qwen3.5-0.8B batched prefill kernels for gfx1151 (WMMA f16, chunks of up to Q35_PT tokens).
#include "../kernels/halo_dev.h"
#include "q35.h"

#define Q35_CONV_STRIDE (3u * Q35_GQKV)
#define Q35_S_STRIDE    (Q35_GH * Q35_GHD * Q35_GHD)
#define Q35_KV_STRIDE   (Q35_MAXCTX * Q35_AKV * Q35_AHD)

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef f32 v8f __attribute__((ext_vector_type(8)));
typedef i32 i32x4 __attribute__((ext_vector_type(4)));
typedef i32 i32x2 __attribute__((ext_vector_type(2)));
typedef i32 i32x8 __attribute__((ext_vector_type(8)));
// 16 halves from LDS as a WMMA operand without per-element shuffles
// WMMA on raw 32-bit register tuples: avoids the compiler's f16-lane repacking copies around the builtin.
// Safe w.r.t. the only required WMMA hazard (D of one WMMA feeding A/B of the next): A/B always come from LDS here.
HD_DEV i32x8 ldsi8(const f16 *p) { return *(const i32x8 *)p; }
HD_DEV v8f wmma_ii(i32x8 a, i32x8 b, v8f c) {
  asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b));
  return c;
}
HD_DEV v16h lds16(const f16 *p) {
  const i32x4 a = *(const i32x4 *)p, b = *(const i32x4 *)(p + 8);
  return __builtin_bit_cast(v16h, (i32x8){a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w});
}

HD_DEV f32 shfl_xor(f32 v, u32 m) {
  return __builtin_bit_cast(f32, __builtin_amdgcn_ds_bpermute((i32)((lane() ^ m) << 2), __builtin_bit_cast(i32, v)));
}
HD_DEV f32 wave_sum(f32 v) { for (u32 o = 16; o; o >>= 1) v += shfl_xor(v, o); return v; }
template <u32 NW> HD_DEV f32 block_sum(f32 v, f32 *red) {
  v = wave_sum(v);
  if (lane() == 0) red[tid() / 32] = v;
  sync();
  f32 s = 0;
  for (u32 i = 0; i < NW; i++) s += red[i];
  sync();
  return s;
}
HD_DEV f32 rsqrt_(f32 x) { return __builtin_amdgcn_rsqf(x); }
HD_DEV f32 exp_(f32 x) { return __builtin_expf(x); }
HD_DEV f32 silu(f32 x) { return x / (1.0f + exp_(-x)); }
HD_DEV f32 sigmoid(f32 x) { return 1.0f / (1.0f + exp_(-x)); }

// ======================================================================== GEMM
// Y[m][n] (=|+=) sum_k A[m][k] * W[n][k].  A: f16 [M][K] row-major.  W: Q8 repacked (qs int8 [N][K], sc f16 [N][K/32]).
// Tile BM=64 x BN, BK=32 (one Q8 block). 8 waves as 2 (M) x 4 (N); each wave 32 x BN/4 with 16x16x16 WMMA.
enum { EPI_STORE = 0, EPI_ADD = 1, EPI_SWIGLU = 2, EPI_NONE = 3 };  // SWIGLU: W rows interleaved gate/up -> f16 out[m][n/2]

template <u32 K, u32 BN, int EPI>
HD_DEV void gemm(const f16 *HD_RESTRICT A, const i8 *HD_RESTRICT qs, const f16 *HD_RESTRICT sc, void *HD_RESTRICT Yv,
                 u32 M, u32 N) {
  f32 *Y = (f32 *)Yv;
  constexpr u32 BM = 64, BK = 32, LD = BK + 8, NB = K / 32;
  constexpr u32 WN = BN / 4, TN = WN / 16;
  constexpr u32 BE = BN * BK / 256;            // int8 weights per thread per k-step: 16 (BN=128) or 8 (BN=64)
  HD_SHARED f16 As[BM * LD];
  HD_SHARED f16 Bs[BN * LD];
  const u32 t = tid(), w = t / 32, l = lane();
  const u32 m0 = bid() * BM, n0 = bidy() * BN;
  const u32 wm = w / 4, wn = w % 4;

  // global -> register staging
  const u32 ar = t / 4, ac = (t % 4) * 8;                    // A: 64 rows x 32 halves, 8 halves per thread
  const u32 br = t / (BK / BE), bc = (t % (BK / BE)) * BE;   // B: BN rows x 32 int8
  const bool bvalid = n0 + br < N;
  const f16 *ap = A + (u64)(m0 + ar) * K + ac;
  const i8 *bp = qs + (u64)(n0 + br) * K + bc;
  const f16 *sp = sc + (u64)(n0 + br) * NB;

  v8h ra; i32x4 rb4; i32x2 rb2; f16 rs;
  auto gload = [&](u32 kb) {
    ra = *(const v8h *)(ap + kb * BK);
    if constexpr (BE == 16) rb4 = bvalid ? *(const i32x4 *)(bp + kb * BK) : (i32x4){0, 0, 0, 0};
    else rb2 = bvalid ? *(const i32x2 *)(bp + kb * BK) : (i32x2){0, 0};
    rs = bvalid ? sp[kb] : (f16)0;
  };
  auto sstore = [&]() {
    *(v8h *)(As + ar * LD + ac) = ra;
    const f32 s = (f32)rs;
    if constexpr (BE == 16) {
      v16h o;
#pragma unroll
      for (u32 i = 0; i < 16; i++) o[i] = (f16)((f32)(i8)(rb4[i / 4] >> (8 * (i % 4))) * s);
      *(v8h *)(Bs + br * LD + bc) = o.lo;
      *(v8h *)(Bs + br * LD + bc + 8) = o.hi;
    } else {
      v8h o;
#pragma unroll
      for (u32 i = 0; i < 8; i++) o[i] = (f16)((f32)(i8)(rb2[i / 4] >> (8 * (i % 4))) * s);
      *(v8h *)(Bs + br * LD + bc) = o;
    }
  };

  v8f acc[2][TN];
#pragma unroll
  for (u32 i = 0; i < 2; i++)
#pragma unroll
    for (u32 j = 0; j < TN; j++) acc[i][j] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

  gload(0);
  for (u32 kb = 0; kb < NB; kb++) {
    sstore();
    sync();
    if (kb + 1 < NB) gload(kb + 1);
#pragma unroll
    for (u32 kk = 0; kk < BK; kk += 16) {
      v16h a[2], b[TN];
#pragma unroll
      for (u32 i = 0; i < 2; i++) {
        const f16 *p = As + (wm * 32 + i * 16 + (l & 15)) * LD + kk;
        a[i] = lds16(p);
      }
#pragma unroll
      for (u32 j = 0; j < TN; j++) {
        const f16 *p = Bs + (wn * WN + j * 16 + (l & 15)) * LD + kk;
        b[j] = lds16(p);
      }
#pragma unroll
      for (u32 i = 0; i < 2; i++)
#pragma unroll
        for (u32 j = 0; j < TN; j++) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b[j], acc[i][j]);
    }
    sync();
  }

  // D layout (gfx11 wave32): element v of lane l -> row 2v + (l >> 4), col l & 15
#pragma unroll
  for (u32 i = 0; i < 2; i++)
#pragma unroll
    for (u32 j = 0; j < TN; j++) {
      const u32 n = n0 + wn * WN + j * 16 + (l & 15);
#pragma unroll
      for (u32 v = 0; v < 8; v++) {
        const u32 m = m0 + wm * 32 + i * 16 + 2 * v + (l >> 4);
        if constexpr (EPI == EPI_SWIGLU) {
          const f32 up = shfl_xor(acc[i][j][v], 1);    // lane l^1 holds column n^1, same row
          if ((l & 1) == 0 && m < M && n < N) ((f16 *)Yv)[(u64)m * (N / 2) + n / 2] = (f16)(silu(acc[i][j][v]) * up);
        } else {
          if (n >= N || m >= M) continue;
          if constexpr (EPI == EPI_NONE) { if (acc[i][j][v] == 12345.678f) Y[0] = 1; }
          else if constexpr (EPI == EPI_STORE) Y[(u64)m * N + n] = acc[i][j][v];
          else Y[(u64)m * N + n] += acc[i][j][v];
        }
      }
    }
}

HD_KERNEL HD_BLOCK(256) void g_gdn_in(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm<1024, 128, EPI_STORE>(A, qs, sc, Y, M, Q35_GIN); }
HD_KERNEL HD_BLOCK(256) void g_attn_in(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm<1024, 128, EPI_STORE>(A, qs, sc, Y, M, Q35_AIN); }
HD_KERNEL HD_BLOCK(256) void g_gate_up(const f16 *A, const i8 *qs, const f16 *sc, f16 *Y, u32 M) { gemm<1024, 128, EPI_SWIGLU>(A, qs, sc, Y, M, 2 * Q35_FF); }
HD_KERNEL HD_BLOCK(256) void g_out(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm<2048, 64, EPI_ADD>(A, qs, sc, Y, M, Q35_D); }
HD_KERNEL HD_BLOCK(256) void g_down(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm<3584, 64, EPI_ADD>(A, qs, sc, Y, M, Q35_D); }
HD_KERNEL HD_BLOCK(256) void g_gdn_in64(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm<1024, 64, EPI_STORE>(A, qs, sc, Y, M, Q35_GIN); }
HD_KERNEL HD_BLOCK(256) void g_attn_in64(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm<1024, 64, EPI_STORE>(A, qs, sc, Y, M, Q35_AIN); }
HD_KERNEL HD_BLOCK(256) void g_gate_up64(const f16 *A, const i8 *qs, const f16 *sc, f16 *Y, u32 M) { gemm<1024, 64, EPI_SWIGLU>(A, qs, sc, Y, M, 2 * Q35_FF); }
HD_KERNEL HD_BLOCK(256) void gb_1024_128_s(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M, u32 N) { gemm<1024, 128, EPI_STORE>(A, qs, sc, Y, M, N); }
HD_KERNEL HD_BLOCK(256) void gb_1024_128_n(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M, u32 N) { gemm<1024, 128, EPI_NONE>(A, qs, sc, Y, M, N); }
HD_KERNEL HD_BLOCK(256) void gb_1024_64_s(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M, u32 N) { gemm<1024, 64, EPI_STORE>(A, qs, sc, Y, M, N); }
HD_KERNEL HD_BLOCK(256) void gb_1024_64_n(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M, u32 N) { gemm<1024, 64, EPI_NONE>(A, qs, sc, Y, M, N); }
HD_KERNEL HD_BLOCK(256) void gb_3584_64_n(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M, u32 N) { gemm<3584, 64, EPI_NONE>(A, qs, sc, Y, M, N); }
HD_KERNEL HD_BLOCK(256) void g_test(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm<1024, 128, EPI_STORE>(A, qs, sc, Y, M, Q35_GIN); }


#ifndef GX
#define GX 0
#endif
// ======================================================================== GEMM v2: BM x BN tiles, BK = 64 (two Q8 blocks per step)
// 8 waves as 2 (M) x 4 (N); wave tile (BM/2) x (BN/4) -> TM x TN WMMA 16x16 tiles.
template <u32 K, u32 BM, u32 BN, int EPI, u32 BK_ = 64, u32 WGM = 2, u32 WGN = 4>
HD_DEV void gemm2(const f16 *HD_RESTRICT A, const i8 *HD_RESTRICT qs, const f16 *HD_RESTRICT sc, void *HD_RESTRICT Yv,
                  u32 M, u32 N) {
  constexpr u32 BK = BK_, LD = BK + 8, NB = K / 32, NK = K / BK;
  constexpr u32 TM = BM / WGM / 16, TN = BN / WGN / 16;
  static_assert(WGM * WGN == 8, "8 waves");
  constexpr u32 EA = BM * BK / 256, EB = BN * BK / 256;     // halves / int8 per thread per step
  constexpr u32 RA = BK / EA, RB = BK / EB;                  // threads per row
  static_assert(K % BK == 0, "K");
  HD_SHARED f16 As[BM * LD];
  HD_SHARED f16 Bs[BN * LD];
  f32 *Y = (f32 *)Yv;
  const u32 t = tid(), w = t / 32, l = lane();
  const u32 m0 = bid() * BM, n0 = bidy() * BN;
  const u32 wm = w / WGN, wn = w % WGN;

  const u32 ar = t / RA, ac = (t % RA) * EA;
  const u32 br = t / RB, bc = (t % RB) * EB;
  const bool bvalid = n0 + br < N;
  const f16 *ap = A + (u64)(m0 + ar) * K + ac;
  const i8 *bp = qs + (u64)(n0 + br) * K + bc;
  const f16 *sp = sc + (u64)(n0 + br) * NB + bc / 32;

  v8h ra[EA / 8];
  i32x4 rb[EB / 16];
  f16 rs[(EB + 31) / 32];
  auto gload = [&](u32 ks) {
#pragma unroll
    for (u32 i = 0; i < EA / 8; i++) ra[i] = *(const v8h *)(ap + ks * BK + i * 8);
#pragma unroll
    for (u32 i = 0; i < EB / 16; i++) rb[i] = bvalid ? *(const i32x4 *)(bp + ks * BK + i * 16) : (i32x4){0, 0, 0, 0};
#pragma unroll
    for (u32 i = 0; i < (EB + 31) / 32; i++) rs[i] = bvalid ? sp[ks * (BK / 32) + i] : (f16)0;
  };
  auto sstore = [&]() {
#pragma unroll
    for (u32 i = 0; i < EA / 8; i++) *(v8h *)(As + ar * LD + ac + i * 8) = ra[i];
#pragma unroll
    for (u32 i = 0; i < EB / 16; i++) {
      // int8 -> f16 via byte permute: 0x64XX (f16) == 1024 + XX, XX = q + 128; subtract 1152 (exact), scale (one rounding)
      typedef f16 f16x2 __attribute__((ext_vector_type(2)));
      const f16 sh = rs[(i * 16) / 32];
      const f16x2 s2 = {sh, sh}, off = {(f16)1152.0f, (f16)1152.0f};
      u32 o[8];
#pragma unroll
      for (u32 wd = 0; wd < 4; wd++) {
        const u32 u = (u32)rb[i][wd] ^ 0x80808080u;
        const u32 lo = __builtin_amdgcn_perm(0x64646464u, u, 0x05010400u);
        const u32 hi = __builtin_amdgcn_perm(0x64646464u, u, 0x05030402u);
        const f16x2 a = (__builtin_bit_cast(f16x2, lo) - off) * s2, b = (__builtin_bit_cast(f16x2, hi) - off) * s2;
        o[wd * 2] = __builtin_bit_cast(u32, a); o[wd * 2 + 1] = __builtin_bit_cast(u32, b);
      }
      *(i32x4 *)(Bs + br * LD + bc + i * 16) = (i32x4){(i32)o[0], (i32)o[1], (i32)o[2], (i32)o[3]};
      *(i32x4 *)(Bs + br * LD + bc + i * 16 + 8) = (i32x4){(i32)o[4], (i32)o[5], (i32)o[6], (i32)o[7]};
    }
  };

  v8f acc[TM][TN];
#pragma unroll
  for (u32 i = 0; i < TM; i++)
#pragma unroll
    for (u32 j = 0; j < TN; j++) acc[i][j] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

  constexpr bool RAW = TM * TN >= 8;   // raw-register asm WMMA pays off only with enough independent accumulators
  typedef __attribute__((ext_vector_type(8))) i32 frag_t;
  frag_t a[TM], b[TN];
  gload(0);
  for (u32 ks = 0; ks < NK; ks++) {
    if ((GX != 4 && GX != 5 && GX != 6) || ks == 0) sstore();
    sync();
    if (GX != 1 && GX != 5 && GX != 6 && ks + 1 < NK) gload(ks + 1);
#pragma unroll
    for (u32 kk = 0; kk < BK; kk += 16) {
      if (GX != 6 || ks == 0)
#pragma unroll
      for (u32 i = 0; i < TM; i++) {
        const f16 *p = As + (wm * (BM / WGM) + i * 16 + (l & 15)) * LD + kk;
        a[i] = ldsi8(p);
      }
      if (GX != 6 || ks == 0)
#pragma unroll
      for (u32 j = 0; j < TN; j++) {
        const f16 *p = Bs + (wn * (BN / WGN) + j * 16 + (l & 15)) * LD + kk;
        b[j] = ldsi8(p);
      }
#pragma unroll
      for (u32 i = 0; i < TM; i++)
#pragma unroll
        for (u32 j = 0; j < TN; j++) {
          if constexpr (RAW) acc[i][j] = wmma_ii(a[i], b[j], acc[i][j]);
          else acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(v16h, a[i]), __builtin_bit_cast(v16h, b[j]), acc[i][j]); }
    }
    sync();
  }

#pragma unroll
  for (u32 i = 0; i < TM; i++)
#pragma unroll
    for (u32 j = 0; j < TN; j++) {
      const u32 n = n0 + wn * (BN / WGN) + j * 16 + (l & 15);
#pragma unroll
      for (u32 v = 0; v < 8; v++) {
        const u32 m = m0 + wm * (BM / WGM) + i * 16 + 2 * v + (l >> 4);
        if constexpr (EPI == EPI_SWIGLU) {
          const f32 up = shfl_xor(acc[i][j][v], 1);
          if ((l & 1) == 0 && m < M && n < N) ((f16 *)Yv)[(u64)m * (N / 2) + n / 2] = (f16)(silu(acc[i][j][v]) * up);
        } else {
          if (n >= N || m >= M) continue;
          if constexpr (EPI == EPI_NONE) { if (acc[i][j][v] == 12345.678f) Y[0] = 1; }
          else if constexpr (EPI == EPI_STORE) Y[(u64)m * N + n] = acc[i][j][v];
          else Y[(u64)m * N + n] += acc[i][j][v];
        }
      }
    }
}

#define GB2(K, BM, BN) HD_KERNEL HD_BLOCK(256) void g2_##K##_##BM##_##BN(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M, u32 N) \
  { gemm2<K, BM, BN, EPI_NONE>(A, qs, sc, Y, M, N); }
#define GB3(K, BM, BN) HD_KERNEL HD_BLOCK(256) void g3_##K##_##BM##_##BN(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M, u32 N) \
  { gemm2<K, BM, BN, EPI_NONE, 32>(A, qs, sc, Y, M, N); }
GB3(1024, 64, 128) GB3(1024, 128, 128) GB3(3584, 64, 128) GB3(3584, 128, 128)
GB2(1024, 64, 64) GB2(1024, 64, 128) GB2(1024, 128, 64) GB2(1024, 128, 128)
HD_KERNEL HD_BLOCK(256) void p_gdn_in(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm2<1024, 256, 128, EPI_STORE, 64, 4, 2>(A, qs, sc, Y, M, Q35_GIN); }
HD_KERNEL HD_BLOCK(256) void p_gdn_in_none(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm2<1024, 128, 64, EPI_NONE>(A, qs, sc, Y, M, Q35_GIN); }
HD_KERNEL HD_BLOCK(256) void p_attn_in(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm2<1024, 256, 128, EPI_STORE, 64, 4, 2>(A, qs, sc, Y, M, Q35_AIN); }
HD_KERNEL HD_BLOCK(256) void p_gate_up(const f16 *A, const i8 *qs, const f16 *sc, f16 *Y, u32 M) { gemm2<1024, 256, 128, EPI_SWIGLU, 64, 4, 2>(A, qs, sc, Y, M, 2 * Q35_FF); }
HD_KERNEL HD_BLOCK(256) void p_out(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm2<2048, 256, 128, EPI_ADD, 64, 4, 2>(A, qs, sc, Y, M, Q35_D); }
HD_KERNEL HD_BLOCK(256) void p_down(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm2<3584, 256, 128, EPI_ADD, 64, 4, 2>(A, qs, sc, Y, M, Q35_D); }
HD_KERNEL HD_BLOCK(256) void p_gdn_in_s(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm2<1024, 128, 128, EPI_STORE>(A, qs, sc, Y, M, Q35_GIN); }
HD_KERNEL HD_BLOCK(256) void p_attn_in_s(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm2<1024, 128, 128, EPI_STORE>(A, qs, sc, Y, M, Q35_AIN); }
HD_KERNEL HD_BLOCK(256) void p_gate_up_s(const f16 *A, const i8 *qs, const f16 *sc, f16 *Y, u32 M) { gemm2<1024, 128, 128, EPI_SWIGLU>(A, qs, sc, Y, M, 2 * Q35_FF); }
HD_KERNEL HD_BLOCK(256) void p_out_s(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm2<2048, 128, 128, EPI_ADD>(A, qs, sc, Y, M, Q35_D); }
HD_KERNEL HD_BLOCK(256) void p_down_s(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm2<3584, 128, 128, EPI_ADD>(A, qs, sc, Y, M, Q35_D); }
GB2(3584, 64, 64) GB2(3584, 64, 128) GB2(3584, 128, 64) GB2(3584, 128, 128)
#define GB5(K, BM, BN, WGM, WGN) HD_KERNEL HD_BLOCK(256) void g5_##K##_##BM##_##BN##_##WGM##x##WGN(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M, u32 N) \
  { gemm2<K, BM, BN, EPI_NONE, 64, WGM, WGN>(A, qs, sc, Y, M, N); }
#define GB5K(BM, BN, WGM, WGN) GB5(1024, BM, BN, WGM, WGN) GB5(3584, BM, BN, WGM, WGN)
GB5K(256, 128, 4, 2) GB5K(128, 256, 2, 4) GB5K(128, 128, 2, 4) GB5K(128, 128, 4, 2) GB5K(256, 64, 4, 2) GB5K(256, 64, 8, 1)


// ======================================================================== GEMM v3: double-buffered LDS, one barrier per K step,
// configurable wave grid. Per output element the WMMA chain (K ascending) and the dequant are identical to gemm2 -> bit-exact.
template <u32 K, u32 BM, u32 BN, int EPI, u32 BK, u32 WGM, u32 WGN>
HD_DEV void gemm3(const f16 *HD_RESTRICT A, const i8 *HD_RESTRICT qs, const f16 *HD_RESTRICT sc, void *HD_RESTRICT Yv,
                  u32 M, u32 N) {
  constexpr u32 NT = 32 * WGM * WGN, LD = BK + 8, NB = K / 32, NK = K / BK;
  constexpr u32 WTM = BM / WGM, WTN = BN / WGN, TM = WTM / 16, TN = WTN / 16;
  constexpr u32 EA = BM * BK / NT, EB = BN * BK / NT;
  constexpr u32 RA = BK / EA, RB = BK / EB;
  static_assert(K % BK == 0 && EA % 8 == 0 && EB % 16 == 0 && BK % EB == 0, "cfg");
  HD_SHARED f16 As[2][BM * LD];
  HD_SHARED f16 Bs[2][BN * LD];
  f32 *Y = (f32 *)Yv;
  const u32 t = tid(), w = t / 32, l = lane();
  const u32 m0 = bid() * BM, n0 = bidy() * BN;
  const u32 wm = w / WGN, wn = w % WGN;
  const u32 ar = t / RA, ac = (t % RA) * EA;
  const u32 br = t / RB, bc = (t % RB) * EB;
  const bool bvalid = n0 + br < N;
  const f16 *ap = A + (u64)(m0 + ar) * K + ac;
  const i8 *bp = qs + (u64)(n0 + br) * K + bc;
  const f16 *sp = sc + (u64)(n0 + br) * NB + bc / 32;
  v8h ra[EA / 8];
  i32x4 rb[EB / 16];
  f16 rs[(EB + 31) / 32];
  auto gload = [&](u32 ks) {
#pragma unroll
    for (u32 i = 0; i < EA / 8; i++) ra[i] = *(const v8h *)(ap + ks * BK + i * 8);
#pragma unroll
    for (u32 i = 0; i < EB / 16; i++) rb[i] = bvalid ? *(const i32x4 *)(bp + ks * BK + i * 16) : (i32x4){0, 0, 0, 0};
#pragma unroll
    for (u32 i = 0; i < (EB + 31) / 32; i++) rs[i] = bvalid ? sp[ks * (BK / 32) + i] : (f16)0;
  };
  auto sstore = [&](u32 bf) {
#pragma unroll
    for (u32 i = 0; i < EA / 8; i++) *(v8h *)(As[bf] + ar * LD + ac + i * 8) = ra[i];
    typedef f16 f16x2 __attribute__((ext_vector_type(2)));
    const f16x2 off = {(f16)1152.0f, (f16)1152.0f};
#pragma unroll
    for (u32 i = 0; i < EB / 16; i++) {
      const f16x2 s2 = {rs[(i * 16) / 32], rs[(i * 16) / 32]};
      u32 o[8];
#pragma unroll
      for (u32 wd = 0; wd < 4; wd++) {
        const u32 u = (u32)rb[i][wd] ^ 0x80808080u;
        const u32 lo = __builtin_amdgcn_perm(0x64646464u, u, 0x05010400u);
        const u32 hi = __builtin_amdgcn_perm(0x64646464u, u, 0x05030402u);
        const f16x2 a = (__builtin_bit_cast(f16x2, lo) - off) * s2, b = (__builtin_bit_cast(f16x2, hi) - off) * s2;
        o[wd * 2] = __builtin_bit_cast(u32, a); o[wd * 2 + 1] = __builtin_bit_cast(u32, b);
      }
      *(i32x4 *)(Bs[bf] + br * LD + bc + i * 16) = (i32x4){(i32)o[0], (i32)o[1], (i32)o[2], (i32)o[3]};
      *(i32x4 *)(Bs[bf] + br * LD + bc + i * 16 + 8) = (i32x4){(i32)o[4], (i32)o[5], (i32)o[6], (i32)o[7]};
    }
  };
  v8f acc[TM][TN];
#pragma unroll
  for (u32 i = 0; i < TM; i++)
#pragma unroll
    for (u32 j = 0; j < TN; j++) acc[i][j] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
  gload(0);
  sstore(0);
  sync();
  for (u32 ks = 0; ks < NK; ks++) {
    const u32 bf = ks & 1;
    if (ks + 1 < NK) gload(ks + 1);
#pragma unroll
    for (u32 kk = 0; kk < BK; kk += 16) {
      i32x8 a[TM], b[TN];
#pragma unroll
      for (u32 i = 0; i < TM; i++) a[i] = ldsi8(As[bf] + (wm * WTM + i * 16 + (l & 15)) * LD + kk);
#pragma unroll
      for (u32 j = 0; j < TN; j++) b[j] = ldsi8(Bs[bf] + (wn * WTN + j * 16 + (l & 15)) * LD + kk);
#pragma unroll
      for (u32 i = 0; i < TM; i++)
#pragma unroll
        for (u32 j = 0; j < TN; j++) {
          if constexpr (TM * TN >= 8) acc[i][j] = wmma_ii(a[i], b[j], acc[i][j]);
          else acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(v16h, a[i]), __builtin_bit_cast(v16h, b[j]), acc[i][j]);
        }
    }
    if (ks + 1 < NK) sstore(bf ^ 1);
    sync();
  }
#pragma unroll
  for (u32 i = 0; i < TM; i++)
#pragma unroll
    for (u32 j = 0; j < TN; j++) {
      const u32 n = n0 + wn * WTN + j * 16 + (l & 15);
#pragma unroll
      for (u32 v = 0; v < 8; v++) {
        const u32 m = m0 + wm * WTM + i * 16 + 2 * v + (l >> 4);
        if constexpr (EPI == EPI_SWIGLU) {
          const f32 up = shfl_xor(acc[i][j][v], 1);
          if ((l & 1) == 0 && m < M && n < N) ((f16 *)Yv)[(u64)m * (N / 2) + n / 2] = (f16)(silu(acc[i][j][v]) * up);
        } else {
          if (n >= N || m >= M) continue;
          if constexpr (EPI == EPI_NONE) { if (acc[i][j][v] == 12345.678f) Y[0] = 1; }
          else if constexpr (EPI == EPI_STORE) Y[(u64)m * N + n] = acc[i][j][v];
          else Y[(u64)m * N + n] += acc[i][j][v];
        }
      }
    }
}
// bench instances: g4_<K>_<BM>_<BN>_<BK>_<WGM>x<WGN>
#define GB4(K, BM, BN, BK, WGM, WGN) HD_KERNEL HD_BLOCK(32 * WGM * WGN) void g4_##K##_##BM##_##BN##_##BK##_##WGM##x##WGN( \
  const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M, u32 N) { gemm3<K, BM, BN, EPI_NONE, BK, WGM, WGN>(A, qs, sc, Y, M, N); }
#define GB4K(BM, BN, BK, WGM, WGN) GB4(1024, BM, BN, BK, WGM, WGN) GB4(3584, BM, BN, BK, WGM, WGN)
GB4K(128, 128, 32, 2, 4) GB4K(128, 128, 32, 2, 2) GB4K(64, 64, 32, 2, 2) GB4K(64, 128, 32, 2, 2)
GB4K(128, 64, 32, 2, 2) GB4K(256, 128, 32, 4, 2) GB4K(128, 256, 32, 2, 4) GB4K(64, 64, 64, 2, 2) GB4K(64, 128, 64, 2, 2) GB4K(128, 64, 64, 2, 2)

// ======================================================================== elementwise / per-token
// grid T
HD_KERNEL HD_BLOCK(256) void embed_b(const i8 *qs, const f16 *sc, const u32 *toks, f32 *X) {
  const u32 t = bid(), tok = toks[t];
  for (u32 i = tid(); i < Q35_D; i += 256) X[t * Q35_D + i] = (f32)qs[(u64)tok * Q35_D + i] * (f32)sc[(u64)tok * (Q35_D / 32) + i / 32];
}

// grid T: A[t] = f16(rmsnorm(X[t]) * w)
HD_KERNEL HD_BLOCK(256) void norm_f16(const f32 *X, const f32 *w, f16 *A) {
  HD_SHARED f32 red[8];
  const u32 t = bid(), i = tid() * 4;
  const f32x4 v = *(const f32x4 *)(X + t * Q35_D + i);
  const f32 r = rsqrt_(block_sum<8>(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w, red) * (1.0f / Q35_D) + Q35_EPS);
  const f32x4 g = *(const f32x4 *)(w + i);
  f16 *o = A + t * Q35_D + i;
  o[0] = (f16)(v.x * r * g.x); o[1] = (f16)(v.y * r * g.y); o[2] = (f16)(v.z * r * g.z); o[3] = (f16)(v.w * r * g.w);
}

// grid (T*FF/256): A3[t][i] = f16(silu(G[t][2i]) * G[t][2i+1])
HD_KERNEL HD_BLOCK(256) void swiglu_f16(const f32 *G, f16 *A) {
  const u32 e = bid() * 256 + tid();      // e < T*FF
  const f32 g = G[2 * e], u = G[2 * e + 1];
  A[e] = (f16)(silu(g) * u);
}

// ======================================================================== gated delta net, batched
// conv over the chunk: one thread per channel (6144), sequential in t.  Y rows have stride Q35_GIN.
HD_KERNEL HD_BLOCK(256) void conv_b(const f32 *HD_RESTRICT Y, const f32 *HD_RESTRICT conv_w, f32 *HD_RESTRICT conv_s,
                                    f32 *HD_RESTRICT C, u32 T) {
  const u32 c = bid() * 256 + tid();
  const f32x4 w = *(const f32x4 *)(conv_w + c * 4);
  f32 s0 = conv_s[c], s1 = conv_s[Q35_GQKV + c], s2 = conv_s[2 * Q35_GQKV + c];
  for (u32 t = 0; t < T; t++) {
    const f32 x = Y[(u64)t * Q35_GIN + c];
    C[(u64)t * Q35_GQKV + c] = silu(w.x * s0 + w.y * s1 + w.z * s2 + w.w * x);
    s0 = s1; s1 = s2; s2 = x;
  }
  conv_s[c] = s0; conv_s[Q35_GQKV + c] = s1; conv_s[2 * Q35_GQKV + c] = s2;
}

// grid (T, 16), 128 threads: l2-normalised q,k -> QK[t][h][256]; gate/beta -> EB[t][h][2]
HD_KERNEL HD_BLOCK(128) void gdn_prep_b(const f32 *HD_RESTRICT C, const f32 *HD_RESTRICT Y, const f32 *HD_RESTRICT dt_bias,
                                        const f32 *HD_RESTRICT ssm_a, f32 *HD_RESTRICT QK, f32 *HD_RESTRICT EB) {
  HD_SHARED f32 red[4];
  const u32 t = bid(), h = bidy(), j = tid();
  f32 q = C[(u64)t * Q35_GQKV + h * Q35_GHD + j], k = C[(u64)t * Q35_GQKV + Q35_GKD + h * Q35_GHD + j];
  q *= rsqrt_(block_sum<4>(q * q, red) + Q35_EPS);
  k *= rsqrt_(block_sum<4>(k * k, red) + Q35_EPS);
  f32 *o = QK + ((u64)t * Q35_GH + h) * 256;
  o[j] = q; o[128 + j] = k;
  if (j == 0) {
    const f32 a = Y[(u64)t * Q35_GIN + Q35_GQKV + Q35_GZ + Q35_GH + h] + dt_bias[h];
    const f32 sp = a > 20.0f ? a : __builtin_logf(1.0f + exp_(a));
    EB[((u64)t * Q35_GH + h) * 2] = exp_(sp * ssm_a[h]);
    EB[((u64)t * Q35_GH + h) * 2 + 1] = sigmoid(Y[(u64)t * Q35_GIN + Q35_GQKV + Q35_GZ + h]);
  }
}

// grid (16 heads, 4 column groups), 64 threads: column j = grp*32 + t/2, rows split in two halves of 64 (registers).
#define SCAN_TC 8
HD_KERNEL HD_BLOCK(64) void gdn_scan_b(const f32 *HD_RESTRICT QK, const f32 *HD_RESTRICT EB, const f32 *HD_RESTRICT C,
                                       f32 *HD_RESTRICT S, f32 *HD_RESTRICT O, u32 T) {
  HD_SHARED f32 qk[SCAN_TC][256];
  HD_SHARED f32 eb[SCAN_TC][2];
  const u32 h = bid(), t = tid(), j = bidy() * 32 + t / 2, i0 = (t & 1) * 64;
  f32 *Sh = S + (u64)h * Q35_GHD * Q35_GHD + (u64)i0 * Q35_GHD + j;
  f32 st[64];
#pragma unroll
  for (u32 i = 0; i < 64; i++) st[i] = Sh[i * Q35_GHD];
  for (u32 tc = 0; tc < T; tc += SCAN_TC) {
    const u32 n = T - tc < SCAN_TC ? T - tc : SCAN_TC;
    for (u32 e = t; e < n * 256; e += 64) qk[e / 256][e % 256] = QK[((u64)(tc + e / 256) * Q35_GH + h) * 256 + e % 256];
    if (t < 2 * n) eb[t / 2][t & 1] = EB[((u64)(tc + t / 2) * Q35_GH + h) * 2 + (t & 1)];
    f32 vv[SCAN_TC];
#pragma unroll
    for (u32 s = 0; s < SCAN_TC; s++) vv[s] = s < n ? C[(u64)(tc + s) * Q35_GQKV + 2 * Q35_GKD + h * Q35_GHD + j] : 0.0f;
    sync();
#pragma unroll
    for (u32 s = 0; s < SCAN_TC; s++) {
      if (s >= n) break;
      const f32 eg = eb[s][0], beta = eb[s][1];
      f32 kv = 0;
#pragma unroll
      for (u32 i = 0; i < 64; i++) kv += st[i] * qk[s][128 + i0 + i];
      kv = (kv + shfl_xor(kv, 1)) * eg;
      const f32 delta = (vv[s] - kv) * beta;
      f32 out = 0;
#pragma unroll
      for (u32 i = 0; i < 64; i++) { st[i] = st[i] * eg + qk[s][128 + i0 + i] * delta; out += st[i] * qk[s][i0 + i]; }
      out += shfl_xor(out, 1);
      if ((t & 1) == 0) O[(u64)(tc + s) * Q35_GZ + h * Q35_GHD + j] = out * 0.08838834764831845f;
    }
    sync();
  }
#pragma unroll
  for (u32 i = 0; i < 64; i++) Sh[i * Q35_GHD] = st[i];
}

// grid (T, 16), 128 threads: A2 = f16(rmsnorm_head(O) * w * silu(z))
HD_KERNEL HD_BLOCK(128) void gnorm_b(const f32 *HD_RESTRICT O, const f32 *HD_RESTRICT Y, const f32 *HD_RESTRICT w, f16 *HD_RESTRICT A) {
  HD_SHARED f32 red[4];
  const u32 t = bid(), h = bidy(), j = tid();
  const f32 o = O[(u64)t * Q35_GZ + h * Q35_GHD + j];
  const f32 r = rsqrt_(block_sum<4>(o * o, red) * (1.0f / Q35_GHD) + Q35_EPS);
  A[(u64)t * Q35_GZ + h * Q35_GHD + j] = (f16)(o * r * w[j] * silu(Y[(u64)t * Q35_GIN + Q35_GQKV + h * Q35_GHD + j]));
}

// ======================================================================== attention, batched
// grid (T, 10), 256 threads. Y rows stride Q35_AIN.
HD_KERNEL HD_BLOCK(256) void attn_prep_b(const f32 *HD_RESTRICT Y, const f32 *HD_RESTRICT qn, const f32 *HD_RESTRICT kn,
                                         f32 *HD_RESTRICT Qr, f16 *HD_RESTRICT kc, f16 *HD_RESTRICT vc, u32 pos0) {
  HD_SHARED f32 red[8];
  HD_SHARED f32 buf[Q35_AHD];
  const u32 tk = bid(), h = bidy(), t = tid(), pos = pos0 + tk;
  const f32 *ain = Y + (u64)tk * Q35_AIN;
  const bool isq = h < Q35_AQ;
  const u32 g = h - Q35_AQ;
  f32 x = isq ? ain[h * 512 + t] : ain[4096 + g * Q35_AHD + t];
  x *= rsqrt_(block_sum<8>(x * x, red) * (1.0f / Q35_AHD) + Q35_EPS) * (isq ? qn[t] : kn[t]);
  buf[t] = x;
  sync();
  if (t < Q35_AROT) {
    const u32 i = t & 31;
    const f32 theta = (f32)pos * __builtin_powf(Q35_THETA, -2.0f * (f32)i / (f32)Q35_AROT);
    const f32 c = __builtin_cosf(theta), s = __builtin_sinf(theta);
    x = t < 32 ? buf[t] * c - buf[t + 32] * s : buf[t] * c + buf[t - 32] * s;
  }
  if (isq) Qr[((u64)tk * Q35_AQ + h) * Q35_AHD + t] = x;
  else {
    const u64 off = ((u64)pos * Q35_AKV + g) * Q35_AHD + t;
    kc[off] = (f16)x;
    vc[off] = (f16)ain[4096 + 512 + g * Q35_AHD + t];
  }
}

// grid (ceil(T/32), 8 heads), 256 threads: 32 queries x 8 lanes (each lane 32 dims). Causal online softmax.
HD_KERNEL HD_BLOCK(256) void attn_b(const f32 *HD_RESTRICT Qr, const f32 *HD_RESTRICT Y, const f16 *HD_RESTRICT kc,
                                    const f16 *HD_RESTRICT vc, f16 *HD_RESTRICT A, u32 pos0, u32 T) {
  const u32 h = bidy(), t = tid(), qi = bid() * 32 + t / 8, sub = t & 7, g = h / (Q35_AQ / Q35_AKV);
  if (qi >= T) return;   // whole 8-lane groups exit together
  f32 q[32], acc[32];
  const f32 *qp = Qr + ((u64)qi * Q35_AQ + h) * Q35_AHD + sub * 32;
#pragma unroll
  for (u32 d = 0; d < 32; d++) { q[d] = qp[d] * 0.0625f; acc[d] = 0; }
  f32 m = -3.0e38f, lsum = 0;
  const u32 n = pos0 + qi + 1;
  for (u32 p = 0; p < n; p++) {
    const f16 *kp = kc + ((u64)p * Q35_AKV + g) * Q35_AHD + sub * 32;
    f32 s = 0;
#pragma unroll
    for (u32 d = 0; d < 32; d += 8) {
      const v8h k8 = *(const v8h *)(kp + d);
#pragma unroll
      for (u32 e = 0; e < 8; e++) s += q[d + e] * (f32)k8[e];
    }
    s += shfl_xor(s, 1); s += shfl_xor(s, 2); s += shfl_xor(s, 4);
    const f32 mn = __builtin_fmaxf(m, s), c = exp_(m - mn), pr = exp_(s - mn);
    lsum = lsum * c + pr;
    m = mn;
    const f16 *vp = vc + ((u64)p * Q35_AKV + g) * Q35_AHD + sub * 32;
#pragma unroll
    for (u32 d = 0; d < 32; d += 8) {
      const v8h v8 = *(const v8h *)(vp + d);
#pragma unroll
      for (u32 e = 0; e < 8; e++) acc[d + e] = acc[d + e] * c + pr * (f32)v8[e];
    }
  }
  const f32 il = 1.0f / lsum;
  const f32 *gate = Y + (u64)qi * Q35_AIN + h * 512 + Q35_AHD + sub * 32;
  f16 *o = A + (u64)qi * (Q35_AQ * Q35_AHD) + h * Q35_AHD + sub * 32;
#pragma unroll
  for (u32 d = 0; d < 32; d++) o[d] = (f16)(acc[d] * il * sigmoid(gate[d]));
}

// Fused GDN for a chunk: per head (grid 16), 256 threads. Column j = t/2, rows split in halves of 64 (registers).
// Per sub-chunk of TC tokens: l2-norm q/k, gate/beta, recurrence, gated rmsnorm -> A f16 [T][2048].
#define TC 16
HD_DEV void gdn_fused_impl(u32 h, const f32 *HD_RESTRICT conv_w, f32 *HD_RESTRICT conv_s, const f32 *HD_RESTRICT Y,
                                         const f32 *HD_RESTRICT dt_bias, const f32 *HD_RESTRICT ssm_a, const f32 *HD_RESTRICT ssm_norm,
                                         f32 *HD_RESTRICT S, f16 *HD_RESTRICT A, u32 T) {
  HD_SHARED f32 qk[TC][256];      // raw q | k
  HD_SHARED f32 vz[TC][256];      // v | z
  HD_SHARED f32 ob[TC][128];
  HD_SHARED f32 sc[TC][4];        // rq, rk, eg, beta
  const u32 t = tid(), w = t / 32, l = lane(), j = t >> 1, i0 = (t & 1) * 64;
  f32 *Sh = S + (u64)h * Q35_GHD * Q35_GHD + (u64)i0 * Q35_GHD + j;
  f32 st[64];
#pragma unroll
  for (u32 i = 0; i < 64; i++) st[i] = Sh[i * Q35_GHD];
  const f32 dtb = dt_bias[h], sa = ssm_a[h], nw = ssm_norm[t & 127];
  // conv channels owned by this thread: A = q (t<128) or k (t>=128); B = v (t<128 only)
  const u32 cA = t < 128 ? h * Q35_GHD + t : Q35_GKD + h * Q35_GHD + (t - 128), cB = 2 * Q35_GKD + h * Q35_GHD + (t & 127);
  const f32x4 wA = *(const f32x4 *)(conv_w + cA * 4), wB = *(const f32x4 *)(conv_w + cB * 4);
  f32 a0 = conv_s[cA], a1 = conv_s[Q35_GQKV + cA], a2 = conv_s[2 * Q35_GQKV + cA];
  f32 b0 = conv_s[cB], b1 = conv_s[Q35_GQKV + cB], b2 = conv_s[2 * Q35_GQKV + cB];

  for (u32 tc = 0; tc < T; tc += TC) {
    const u32 n = T - tc < TC ? T - tc : TC;
    {
      f32 xa[TC], xb[TC];   // all loads of the sub-chunk in flight at once
#pragma unroll
      for (u32 s = 0; s < TC; s++) {
        const u64 r = (u64)(tc + (s < n ? s : 0));
        xa[s] = Y[r * Q35_GIN + cA];
        xb[s] = t < 128 ? Y[r * Q35_GIN + cB] : Y[r * Q35_GIN + Q35_GQKV + h * Q35_GHD + (t - 128)];
      }
#pragma unroll
      for (u32 s = 0; s < TC; s++) {
        if (s >= n) break;
        qk[s][t] = silu(wA.x * a0 + wA.y * a1 + wA.z * a2 + wA.w * xa[s]);
        a0 = a1; a1 = a2; a2 = xa[s];
        if (t < 128) { vz[s][t] = silu(wB.x * b0 + wB.y * b1 + wB.z * b2 + wB.w * xb[s]); b0 = b1; b1 = b2; b2 = xb[s]; }
        else vz[s][t] = xb[s];
      }
    }
    if (t < n) {
      const u64 r = (u64)(tc + t);
      const f32 a = Y[r * Q35_GIN + Q35_GQKV + Q35_GZ + Q35_GH + h] + dtb;
      const f32 sp = a > 20.0f ? a : __builtin_logf(1.0f + exp_(a));
      sc[t][2] = exp_(sp * sa);
      sc[t][3] = sigmoid(Y[r * Q35_GIN + Q35_GQKV + Q35_GZ + h]);
    }
    sync();
    // l2 norms: wave w handles tokens w and w+8, q and k
#pragma unroll
    for (u32 s = w; s < TC; s += 8) {
      if (s >= n) break;
      f32 sq = 0, sk = 0;
#pragma unroll
      for (u32 i = 0; i < 4; i++) { const f32 a = qk[s][l + 32 * i], b = qk[s][128 + l + 32 * i]; sq += a * a; sk += b * b; }
      sq = wave_sum(sq); sk = wave_sum(sk);
      if (l == 0) { sc[s][0] = rsqrt_(sq + Q35_EPS); sc[s][1] = rsqrt_(sk + Q35_EPS); }
    }
    sync();
#pragma unroll
    for (u32 s = 0; s < TC; s++) {
      if (s >= n) break;
      const f32 rq = sc[s][0], rk = sc[s][1], eg = sc[s][2], beta = sc[s][3];
      f32 kv = 0;
#pragma unroll
      for (u32 i = 0; i < 64; i++) kv += st[i] * qk[s][128 + i0 + i];
      kv = (kv + shfl_xor(kv, 1)) * (eg * rk);
      const f32 dk = (vz[s][j] - kv) * beta * rk;         // delta * rk (k used unnormalised below)
      f32 out = 0;
#pragma unroll
      for (u32 i = 0; i < 64; i++) { st[i] = st[i] * eg + qk[s][128 + i0 + i] * dk; out += st[i] * qk[s][i0 + i]; }
      out += shfl_xor(out, 1);
      if ((t & 1) == 0) ob[s][j] = out * rq * 0.08838834764831845f;
    }
    sync();
    // gated rmsnorm: wave w handles tokens w, w+8
#pragma unroll
    for (u32 s = w; s < TC; s += 8) {
      if (s >= n) break;
      f32 o[4], ss = 0;
#pragma unroll
      for (u32 i = 0; i < 4; i++) { o[i] = ob[s][l + 32 * i]; ss += o[i] * o[i]; }
      const f32 r = rsqrt_(wave_sum(ss) * (1.0f / Q35_GHD) + Q35_EPS);
#pragma unroll
      for (u32 i = 0; i < 4; i++) {
        const u32 cidx = l + 32 * i;
        A[(u64)(tc + s) * Q35_GZ + h * Q35_GHD + cidx] = (f16)(o[i] * r * ssm_norm[cidx] * silu(vz[s][128 + cidx]));
      }
    }
    sync();
  }
  (void)nw;
#pragma unroll
  for (u32 i = 0; i < 64; i++) Sh[i * Q35_GHD] = st[i];
  conv_s[cA] = a0; conv_s[Q35_GQKV + cA] = a1; conv_s[2 * Q35_GQKV + cA] = a2;
  if (t < 128) { conv_s[cB] = b0; conv_s[Q35_GQKV + cB] = b1; conv_s[2 * Q35_GQKV + cB] = b2; }
}
HD_KERNEL HD_BLOCK(256) void gdn_fused_b(const f32 *HD_RESTRICT conv_w, f32 *HD_RESTRICT conv_s, const f32 *HD_RESTRICT Y,
                                         const f32 *HD_RESTRICT dt_bias, const f32 *HD_RESTRICT ssm_a, const f32 *HD_RESTRICT ssm_norm,
                                         f32 *HD_RESTRICT S, f16 *HD_RESTRICT A, u32 T) {
  gdn_fused_impl(bid(), conv_w, conv_s, Y, dt_bias, ssm_a, ssm_norm, S, A, T);
}

// ======================================================================== GDN v3: parallel pre-pass + register scan + parallel gated norm
// pre: grid (T, 16), 128 threads. Causal conv from raw Y (conv_s for t<3), silu, l2norm q/k.
//   P[t][h] = q(128) | k(128) | v(128), EG[t][h] = (exp(g), beta). conv_s is NOT updated here (scan does it).
HD_KERNEL HD_BLOCK(128) void gdn_pre_b(const f32 *HD_RESTRICT Y, const f32 *HD_RESTRICT conv_w, const f32 *HD_RESTRICT conv_s,
                                       const f32 *HD_RESTRICT dt_bias, const f32 *HD_RESTRICT ssm_a, f32 *HD_RESTRICT P,
                                       f32 *HD_RESTRICT EG) {
  HD_SHARED f32 red[4];
  const u32 t = bid(), h = bidy(), j = tid();
  f32 r3[3];
#pragma unroll
  for (u32 c3 = 0; c3 < 3; c3++) {
    const u32 c = c3 * Q35_GKD + h * Q35_GHD + j;
    const f32x4 w = *(const f32x4 *)(conv_w + c * 4);
    f32 x[4];
#pragma unroll
    for (u32 d = 0; d < 4; d++) {   // x[d] = input at token t-3+d
      const i32 tt = (i32)t - 3 + (i32)d;
      x[d] = tt >= 0 ? Y[(u64)tt * Q35_GIN + c] : conv_s[(u32)(3 + tt) * Q35_GQKV + c];
    }
    r3[c3] = silu(w.x * x[0] + w.y * x[1] + w.z * x[2] + w.w * x[3]);
  }
  const f32 q = r3[0] * rsqrt_(block_sum<4>(r3[0] * r3[0], red) + Q35_EPS);
  const f32 k = r3[1] * rsqrt_(block_sum<4>(r3[1] * r3[1], red) + Q35_EPS);
  f32 *o = P + ((u64)t * Q35_GH + h) * 384;
  o[j] = q; o[128 + j] = k; o[256 + j] = r3[2];
  if (j == 0) {
    const f32 a = Y[(u64)t * Q35_GIN + Q35_GQKV + Q35_GZ + Q35_GH + h] + dt_bias[h];
    const f32 sp = a > 20.0f ? a : __builtin_logf(1.0f + exp_(a));
    EG[((u64)t * Q35_GH + h) * 2] = exp_(sp * ssm_a[h]);
    EG[((u64)t * Q35_GH + h) * 2 + 1] = sigmoid(Y[(u64)t * Q35_GIN + Q35_GQKV + Q35_GZ + h]);
  }
}

// scan: grid (16 heads, 4 column groups), one wave each; lane owns a full state column (128 registers).
// q/k are wave-uniform -> scalar loads. Also rolls the conv state forward (wave (h, 0) handles its head's channels).
HD_KERNEL HD_BLOCK(32) void gdn_scan3_b(const f32 *HD_RESTRICT P, const f32 *HD_RESTRICT EG, f32 *HD_RESTRICT S,
                                        f32 *HD_RESTRICT O, const f32 *HD_RESTRICT Y, f32 *HD_RESTRICT conv_s, u32 T) {
  const u32 h = bid(), j = bidy() * 32 + lane();
  f32 *Sh = S + (u64)h * Q35_GHD * Q35_GHD + j;
  f32 st[Q35_GHD];
#pragma unroll
  for (u32 i = 0; i < Q35_GHD; i++) st[i] = Sh[i * Q35_GHD];
  for (u32 t = 0; t < T; t++) {
    const f32 *p = P + ((u64)t * Q35_GH + h) * 384;      // uniform
    const f32 eg = EG[((u64)t * Q35_GH + h) * 2], beta = EG[((u64)t * Q35_GH + h) * 2 + 1];
    const f32 v = p[256 + j];
    f32 kv0 = 0, kv1 = 0;
#pragma unroll
    for (u32 c = 0; c < Q35_GHD; c += 32) {     // 32 k values per block -> fits in SGPRs
      asm volatile("" ::: "memory");
      f32 kc[32];
#pragma unroll
      for (u32 i = 0; i < 32; i++) kc[i] = p[128 + c + i];
#pragma unroll
      for (u32 i = 0; i < 32; i += 2) { kv0 += st[c + i] * kc[i]; kv1 += st[c + i + 1] * kc[i + 1]; }
    }
    const f32 delta = (v - (kv0 + kv1) * eg) * beta;
    f32 o0 = 0, o1 = 0;
#pragma unroll
    for (u32 c = 0; c < Q35_GHD; c += 32) {
      asm volatile("" ::: "memory");
      f32 kc[32], qc[32];
#pragma unroll
      for (u32 i = 0; i < 32; i++) { kc[i] = p[128 + c + i]; qc[i] = p[c + i]; }
#pragma unroll
      for (u32 i = 0; i < 32; i += 2) {
        st[c + i] = st[c + i] * eg + kc[i] * delta;             o0 += st[c + i] * qc[i];
        st[c + i + 1] = st[c + i + 1] * eg + kc[i + 1] * delta; o1 += st[c + i + 1] * qc[i + 1];
      }
    }
    O[(u64)t * Q35_GZ + h * Q35_GHD + j] = (o0 + o1) * 0.08838834764831845f;
  }
#pragma unroll
  for (u32 i = 0; i < Q35_GHD; i++) Sh[i * Q35_GHD] = st[i];
  // conv state <- last 3 raw inputs (q, k, v channels of this head, 32 lanes x 12 channels)
  if (bidy() == 0) {
    for (u32 e = lane(); e < 3 * Q35_GHD; e += 32) {
      const u32 c = (e / Q35_GHD) * Q35_GKD + h * Q35_GHD + (e % Q35_GHD);
      const f32 o0 = conv_s[c], o1 = conv_s[Q35_GQKV + c], o2 = conv_s[2 * Q35_GQKV + c];
      // window = [o0, o1, o2, y0 .. y(T-1)]; new state = last 3 entries
      auto at = [&](i32 idx) -> f32 {   // idx into the window, 0..T+2
        return idx >= 3 ? Y[(u64)(idx - 3) * Q35_GIN + c] : (idx == 0 ? o0 : idx == 1 ? o1 : o2);
      };
      const i32 e0 = (i32)T;   // window length T+3, last three at T, T+1, T+2
      const f32 n0 = at(e0), n1 = at(e0 + 1), n2 = at(e0 + 2);
      conv_s[c] = n0; conv_s[Q35_GQKV + c] = n1; conv_s[2 * Q35_GQKV + c] = n2;
    }
  }
}

// ======================================================================== GDN scan v4
// One wave per (head, 32-column group); lane owns a full column of S (128 VGPRs).
// q/k are uniform: fetched 16 at a time into SGPRs with s_load_b512 (explicit, so the compiler cannot hoist/spill).
// S = gamma * St (deferred decay): update is one FMA per element; renormalised every 16 steps.
// out = eg * (S_old^T q) + (q.k) * delta.   P[t][h] = q | k | v (+ pad), EQ[t][h] = (eg, beta, q.k, 0)
typedef f32 v16f __attribute__((ext_vector_type(16)));
HD_DEV v16f sload16(const f32 *p) {
  v16f r;
  asm volatile("s_load_b512 %0, %1, 0x0\n\ts_waitcnt lgkmcnt(0)" : "=s"(r) : "s"(p) : "memory");
  return r;
}

HD_KERNEL HD_BLOCK(32) void gdn_scan4_b(const f32 *HD_RESTRICT P, const f32 *HD_RESTRICT EQ, f32 *HD_RESTRICT S,
                                        f32 *HD_RESTRICT O, const f32 *HD_RESTRICT Y, f32 *HD_RESTRICT conv_s, u32 T) {
  const u32 h = bid(), j = bidy() * 32 + lane();
  f32 *Sh = S + (u64)h * Q35_GHD * Q35_GHD + j;
  f32 st[Q35_GHD];
#pragma unroll
  for (u32 i = 0; i < Q35_GHD; i++) st[i] = Sh[i * Q35_GHD];
  f32 gam = 1.0f;
  for (u32 t = 0; t < T; t++) {
    const f32 *p = P + ((u64)t * Q35_GH + h) * 384;
    const f32x4 e = *(const f32x4 *)(EQ + ((u64)t * Q35_GH + h) * 4);   // uniform
    const f32 eg = e.x, beta = e.y, qk = e.z;
    const f32 v = p[256 + j];
    f32 kv0 = 0, kv1 = 0, a0 = 0, a1 = 0;
#pragma unroll
    for (u32 c = 0; c < Q35_GHD; c += 16) {
      const v16f kc = sload16(p + 128 + c), qc = sload16(p + c);
#pragma unroll
      for (u32 i = 0; i < 16; i += 2) {
        kv0 += st[c + i] * kc[i]; kv1 += st[c + i + 1] * kc[i + 1];
        a0 += st[c + i] * qc[i];  a1 += st[c + i + 1] * qc[i + 1];
      }
    }
    const f32 kv = (kv0 + kv1) * gam, a = (a0 + a1) * gam;     // S_old^T k, S_old^T q
    const f32 delta = (v - eg * kv) * beta;
    O[(u64)t * Q35_GZ + h * Q35_GHD + j] = (eg * a + qk * delta) * 0.08838834764831845f;
    gam *= eg;
    const f32 dg = delta / gam;
#pragma unroll
    for (u32 c = 0; c < Q35_GHD; c += 16) {
      const v16f kc = sload16(p + 128 + c);
#pragma unroll
      for (u32 i = 0; i < 16; i++) st[c + i] += kc[i] * dg;
    }
    if ((t & 15) == 15) {
#pragma unroll
      for (u32 i = 0; i < Q35_GHD; i++) st[i] *= gam;
      gam = 1.0f;
    }
  }
#pragma unroll
  for (u32 i = 0; i < Q35_GHD; i++) Sh[i * Q35_GHD] = st[i] * gam;
  if (bidy() == 0) {
    for (u32 e = lane(); e < 3 * Q35_GHD; e += 32) {
      const u32 c = (e / Q35_GHD) * Q35_GKD + h * Q35_GHD + (e % Q35_GHD);
      const f32 o0 = conv_s[c], o1 = conv_s[Q35_GQKV + c], o2 = conv_s[2 * Q35_GQKV + c];
      auto at = [&](i32 idx) -> f32 { return idx >= 3 ? Y[(u64)(idx - 3) * Q35_GIN + c] : (idx == 0 ? o0 : idx == 1 ? o1 : o2); };
      const f32 n0 = at((i32)T), n1 = at((i32)T + 1), n2 = at((i32)T + 2);
      conv_s[c] = n0; conv_s[Q35_GQKV + c] = n1; conv_s[2 * Q35_GQKV + c] = n2;
    }
  }
}

// pre-pass v4: as gdn_pre_b, plus q.k, EQ stride 4.
HD_KERNEL HD_BLOCK(128) void gdn_pre4_b(const f32 *HD_RESTRICT Y, const f32 *HD_RESTRICT conv_w, const f32 *HD_RESTRICT conv_s,
                                        const f32 *HD_RESTRICT dt_bias, const f32 *HD_RESTRICT ssm_a, f32 *HD_RESTRICT P,
                                        f32 *HD_RESTRICT EQ) {
  HD_SHARED f32 red[4];
  const u32 t = bid(), h = bidy(), j = tid();
  f32 r3[3];
#pragma unroll
  for (u32 c3 = 0; c3 < 3; c3++) {
    const u32 c = c3 * Q35_GKD + h * Q35_GHD + j;
    const f32x4 w = *(const f32x4 *)(conv_w + c * 4);
    f32 x[4];
#pragma unroll
    for (u32 d = 0; d < 4; d++) {
      const i32 tt = (i32)t - 3 + (i32)d;
      x[d] = tt >= 0 ? Y[(u64)tt * Q35_GIN + c] : conv_s[(u32)(3 + tt) * Q35_GQKV + c];
    }
    r3[c3] = silu(w.x * x[0] + w.y * x[1] + w.z * x[2] + w.w * x[3]);
  }
  const f32 q = r3[0] * rsqrt_(block_sum<4>(r3[0] * r3[0], red) + Q35_EPS);
  const f32 k = r3[1] * rsqrt_(block_sum<4>(r3[1] * r3[1], red) + Q35_EPS);
  const f32 qk = block_sum<4>(q * k, red);
  f32 *o = P + ((u64)t * Q35_GH + h) * 384;
  o[j] = q; o[128 + j] = k; o[256 + j] = r3[2];
  if (j == 0) {
    const f32 a = Y[(u64)t * Q35_GIN + Q35_GQKV + Q35_GZ + Q35_GH + h] + dt_bias[h];
    const f32 sp = a > 20.0f ? a : __builtin_logf(1.0f + exp_(a));
    f32 *e = EQ + ((u64)t * Q35_GH + h) * 4;
    e[0] = exp_(sp * ssm_a[h]);
    e[1] = sigmoid(Y[(u64)t * Q35_GIN + Q35_GQKV + Q35_GZ + h]);
    e[2] = qk; e[3] = sp * ssm_a[h];   // log decay
  }
}

// ======================================================================== GDN scan v5: v4 with the inner loops in inline asm
// pass A: 32 k + 32 q per scalar wait; pass B: 64 k per wait (6 waits per token).
HD_KERNEL HD_BLOCK(32) void gdn_scan5_b(const f32 *HD_RESTRICT P, const f32 *HD_RESTRICT EQ, f32 *HD_RESTRICT S,
                                        f32 *HD_RESTRICT O, const f32 *HD_RESTRICT Y, f32 *HD_RESTRICT conv_s, u32 T) {
  const u32 h = bid(), j = bidy() * 32 + lane();
  f32 *Sh = S + (u64)h * Q35_GHD * Q35_GHD + j;
  f32 st[Q35_GHD];
#pragma unroll
  for (u32 i = 0; i < Q35_GHD; i++) st[i] = Sh[i * Q35_GHD];
  f32 gam = 1.0f;
  for (u32 t = 0; t < T; t++) {
    const f32 *p = P + ((u64)t * Q35_GH + h) * 384;
    const f32x4 e = *(const f32x4 *)(EQ + ((u64)t * Q35_GH + h) * 4);
    const f32 eg = e.x, beta = e.y, qk = e.z;
    const f32 v = p[256 + j];
    f32 kv0 = 0, kv1 = 0, a0 = 0, a1 = 0;
#pragma unroll
    for (u32 c = 0; c < Q35_GHD; c += 32) {
      const f32 *pk = p + 128 + c, *pq = p + c;
      asm volatile("s_load_b512 s[40:55], %[pk], 0x0\n\ts_load_b512 s[56:71], %[pk], 0x40\n\ts_load_b512 s[72:87], %[pq], 0x0\n\ts_load_b512 s[88:103], %[pq], 0x40\n\ts_waitcnt lgkmcnt(0)\n\tv_fmac_f32 %[kv0], s40, %[s0]\n\tv_fmac_f32 %[a0], s72, %[s0]\n\tv_fmac_f32 %[kv1], s41, %[s1]\n\tv_fmac_f32 %[a1], s73, %[s1]\n\tv_fmac_f32 %[kv0], s42, %[s2]\n\tv_fmac_f32 %[a0], s74, %[s2]\n\tv_fmac_f32 %[kv1], s43, %[s3]\n\tv_fmac_f32 %[a1], s75, %[s3]\n\tv_fmac_f32 %[kv0], s44, %[s4]\n\tv_fmac_f32 %[a0], s76, %[s4]\n\tv_fmac_f32 %[kv1], s45, %[s5]\n\tv_fmac_f32 %[a1], s77, %[s5]\n\tv_fmac_f32 %[kv0], s46, %[s6]\n\tv_fmac_f32 %[a0], s78, %[s6]\n\tv_fmac_f32 %[kv1], s47, %[s7]\n\tv_fmac_f32 %[a1], s79, %[s7]\n\tv_fmac_f32 %[kv0], s48, %[s8]\n\tv_fmac_f32 %[a0], s80, %[s8]\n\tv_fmac_f32 %[kv1], s49, %[s9]\n\tv_fmac_f32 %[a1], s81, %[s9]\n\tv_fmac_f32 %[kv0], s50, %[s10]\n\tv_fmac_f32 %[a0], s82, %[s10]\n\tv_fmac_f32 %[kv1], s51, %[s11]\n\tv_fmac_f32 %[a1], s83, %[s11]\n\tv_fmac_f32 %[kv0], s52, %[s12]\n\tv_fmac_f32 %[a0], s84, %[s12]\n\tv_fmac_f32 %[kv1], s53, %[s13]\n\tv_fmac_f32 %[a1], s85, %[s13]\n\tv_fmac_f32 %[kv0], s54, %[s14]\n\tv_fmac_f32 %[a0], s86, %[s14]\n\tv_fmac_f32 %[kv1], s55, %[s15]\n\tv_fmac_f32 %[a1], s87, %[s15]\n\tv_fmac_f32 %[kv0], s56, %[s16]\n\tv_fmac_f32 %[a0], s88, %[s16]\n\tv_fmac_f32 %[kv1], s57, %[s17]\n\tv_fmac_f32 %[a1], s89, %[s17]\n\tv_fmac_f32 %[kv0], s58, %[s18]\n\tv_fmac_f32 %[a0], s90, %[s18]\n\tv_fmac_f32 %[kv1], s59, %[s19]\n\tv_fmac_f32 %[a1], s91, %[s19]\n\tv_fmac_f32 %[kv0], s60, %[s20]\n\tv_fmac_f32 %[a0], s92, %[s20]\n\tv_fmac_f32 %[kv1], s61, %[s21]\n\tv_fmac_f32 %[a1], s93, %[s21]\n\tv_fmac_f32 %[kv0], s62, %[s22]\n\tv_fmac_f32 %[a0], s94, %[s22]\n\tv_fmac_f32 %[kv1], s63, %[s23]\n\tv_fmac_f32 %[a1], s95, %[s23]\n\tv_fmac_f32 %[kv0], s64, %[s24]\n\tv_fmac_f32 %[a0], s96, %[s24]\n\tv_fmac_f32 %[kv1], s65, %[s25]\n\tv_fmac_f32 %[a1], s97, %[s25]\n\tv_fmac_f32 %[kv0], s66, %[s26]\n\tv_fmac_f32 %[a0], s98, %[s26]\n\tv_fmac_f32 %[kv1], s67, %[s27]\n\tv_fmac_f32 %[a1], s99, %[s27]\n\tv_fmac_f32 %[kv0], s68, %[s28]\n\tv_fmac_f32 %[a0], s100, %[s28]\n\tv_fmac_f32 %[kv1], s69, %[s29]\n\tv_fmac_f32 %[a1], s101, %[s29]\n\tv_fmac_f32 %[kv0], s70, %[s30]\n\tv_fmac_f32 %[a0], s102, %[s30]\n\tv_fmac_f32 %[kv1], s71, %[s31]\n\tv_fmac_f32 %[a1], s103, %[s31]"
                   : [kv0] "+v"(kv0), [kv1] "+v"(kv1), [a0] "+v"(a0), [a1] "+v"(a1)
                   : [s0] "v"(st[c + 0]), [s1] "v"(st[c + 1]), [s2] "v"(st[c + 2]), [s3] "v"(st[c + 3]), [s4] "v"(st[c + 4]), [s5] "v"(st[c + 5]), [s6] "v"(st[c + 6]), [s7] "v"(st[c + 7]), [s8] "v"(st[c + 8]), [s9] "v"(st[c + 9]), [s10] "v"(st[c + 10]), [s11] "v"(st[c + 11]), [s12] "v"(st[c + 12]), [s13] "v"(st[c + 13]), [s14] "v"(st[c + 14]), [s15] "v"(st[c + 15]), [s16] "v"(st[c + 16]), [s17] "v"(st[c + 17]), [s18] "v"(st[c + 18]), [s19] "v"(st[c + 19]), [s20] "v"(st[c + 20]), [s21] "v"(st[c + 21]), [s22] "v"(st[c + 22]), [s23] "v"(st[c + 23]), [s24] "v"(st[c + 24]), [s25] "v"(st[c + 25]), [s26] "v"(st[c + 26]), [s27] "v"(st[c + 27]), [s28] "v"(st[c + 28]), [s29] "v"(st[c + 29]), [s30] "v"(st[c + 30]), [s31] "v"(st[c + 31]), [pk] "s"(pk), [pq] "s"(pq)
                   : "s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", "s49", "s50", "s51", "s52", "s53", "s54", "s55", "s56", "s57", "s58", "s59", "s60", "s61", "s62", "s63", "s64", "s65", "s66", "s67", "s68", "s69", "s70", "s71", "s72", "s73", "s74", "s75", "s76", "s77", "s78", "s79", "s80", "s81", "s82", "s83", "s84", "s85", "s86", "s87", "s88", "s89", "s90", "s91", "s92", "s93", "s94", "s95", "s96", "s97", "s98", "s99", "s100", "s101", "s102", "s103", "memory");
    }
    const f32 kv = (kv0 + kv1) * gam, a = (a0 + a1) * gam;
    const f32 delta = (v - eg * kv) * beta;
    O[(u64)t * Q35_GZ + h * Q35_GHD + j] = (eg * a + qk * delta) * 0.08838834764831845f;
    gam *= eg;
    const f32 dg = delta / gam;
#pragma unroll
    for (u32 c = 0; c < Q35_GHD; c += 64) {
      const f32 *pk = p + 128 + c;
      asm volatile("s_load_b512 s[40:55], %[pk], 0x0\n\ts_load_b512 s[56:71], %[pk], 0x40\n\ts_load_b512 s[72:87], %[pk], 0x80\n\ts_load_b512 s[88:103], %[pk], 0xc0\n\ts_waitcnt lgkmcnt(0)\n\tv_fmac_f32 %[s0], s40, %[dg]\n\tv_fmac_f32 %[s1], s41, %[dg]\n\tv_fmac_f32 %[s2], s42, %[dg]\n\tv_fmac_f32 %[s3], s43, %[dg]\n\tv_fmac_f32 %[s4], s44, %[dg]\n\tv_fmac_f32 %[s5], s45, %[dg]\n\tv_fmac_f32 %[s6], s46, %[dg]\n\tv_fmac_f32 %[s7], s47, %[dg]\n\tv_fmac_f32 %[s8], s48, %[dg]\n\tv_fmac_f32 %[s9], s49, %[dg]\n\tv_fmac_f32 %[s10], s50, %[dg]\n\tv_fmac_f32 %[s11], s51, %[dg]\n\tv_fmac_f32 %[s12], s52, %[dg]\n\tv_fmac_f32 %[s13], s53, %[dg]\n\tv_fmac_f32 %[s14], s54, %[dg]\n\tv_fmac_f32 %[s15], s55, %[dg]\n\tv_fmac_f32 %[s16], s56, %[dg]\n\tv_fmac_f32 %[s17], s57, %[dg]\n\tv_fmac_f32 %[s18], s58, %[dg]\n\tv_fmac_f32 %[s19], s59, %[dg]\n\tv_fmac_f32 %[s20], s60, %[dg]\n\tv_fmac_f32 %[s21], s61, %[dg]\n\tv_fmac_f32 %[s22], s62, %[dg]\n\tv_fmac_f32 %[s23], s63, %[dg]\n\tv_fmac_f32 %[s24], s64, %[dg]\n\tv_fmac_f32 %[s25], s65, %[dg]\n\tv_fmac_f32 %[s26], s66, %[dg]\n\tv_fmac_f32 %[s27], s67, %[dg]\n\tv_fmac_f32 %[s28], s68, %[dg]\n\tv_fmac_f32 %[s29], s69, %[dg]\n\tv_fmac_f32 %[s30], s70, %[dg]\n\tv_fmac_f32 %[s31], s71, %[dg]\n\tv_fmac_f32 %[s32], s72, %[dg]\n\tv_fmac_f32 %[s33], s73, %[dg]\n\tv_fmac_f32 %[s34], s74, %[dg]\n\tv_fmac_f32 %[s35], s75, %[dg]\n\tv_fmac_f32 %[s36], s76, %[dg]\n\tv_fmac_f32 %[s37], s77, %[dg]\n\tv_fmac_f32 %[s38], s78, %[dg]\n\tv_fmac_f32 %[s39], s79, %[dg]\n\tv_fmac_f32 %[s40], s80, %[dg]\n\tv_fmac_f32 %[s41], s81, %[dg]\n\tv_fmac_f32 %[s42], s82, %[dg]\n\tv_fmac_f32 %[s43], s83, %[dg]\n\tv_fmac_f32 %[s44], s84, %[dg]\n\tv_fmac_f32 %[s45], s85, %[dg]\n\tv_fmac_f32 %[s46], s86, %[dg]\n\tv_fmac_f32 %[s47], s87, %[dg]\n\tv_fmac_f32 %[s48], s88, %[dg]\n\tv_fmac_f32 %[s49], s89, %[dg]\n\tv_fmac_f32 %[s50], s90, %[dg]\n\tv_fmac_f32 %[s51], s91, %[dg]\n\tv_fmac_f32 %[s52], s92, %[dg]\n\tv_fmac_f32 %[s53], s93, %[dg]\n\tv_fmac_f32 %[s54], s94, %[dg]\n\tv_fmac_f32 %[s55], s95, %[dg]\n\tv_fmac_f32 %[s56], s96, %[dg]\n\tv_fmac_f32 %[s57], s97, %[dg]\n\tv_fmac_f32 %[s58], s98, %[dg]\n\tv_fmac_f32 %[s59], s99, %[dg]\n\tv_fmac_f32 %[s60], s100, %[dg]\n\tv_fmac_f32 %[s61], s101, %[dg]\n\tv_fmac_f32 %[s62], s102, %[dg]\n\tv_fmac_f32 %[s63], s103, %[dg]"
                   : [s0] "+v"(st[c + 0]), [s1] "+v"(st[c + 1]), [s2] "+v"(st[c + 2]), [s3] "+v"(st[c + 3]), [s4] "+v"(st[c + 4]), [s5] "+v"(st[c + 5]), [s6] "+v"(st[c + 6]), [s7] "+v"(st[c + 7]), [s8] "+v"(st[c + 8]), [s9] "+v"(st[c + 9]), [s10] "+v"(st[c + 10]), [s11] "+v"(st[c + 11]), [s12] "+v"(st[c + 12]), [s13] "+v"(st[c + 13]), [s14] "+v"(st[c + 14]), [s15] "+v"(st[c + 15]), [s16] "+v"(st[c + 16]), [s17] "+v"(st[c + 17]), [s18] "+v"(st[c + 18]), [s19] "+v"(st[c + 19]), [s20] "+v"(st[c + 20]), [s21] "+v"(st[c + 21]), [s22] "+v"(st[c + 22]), [s23] "+v"(st[c + 23]), [s24] "+v"(st[c + 24]), [s25] "+v"(st[c + 25]), [s26] "+v"(st[c + 26]), [s27] "+v"(st[c + 27]), [s28] "+v"(st[c + 28]), [s29] "+v"(st[c + 29]), [s30] "+v"(st[c + 30]), [s31] "+v"(st[c + 31]), [s32] "+v"(st[c + 32]), [s33] "+v"(st[c + 33]), [s34] "+v"(st[c + 34]), [s35] "+v"(st[c + 35]), [s36] "+v"(st[c + 36]), [s37] "+v"(st[c + 37]), [s38] "+v"(st[c + 38]), [s39] "+v"(st[c + 39]), [s40] "+v"(st[c + 40]), [s41] "+v"(st[c + 41]), [s42] "+v"(st[c + 42]), [s43] "+v"(st[c + 43]), [s44] "+v"(st[c + 44]), [s45] "+v"(st[c + 45]), [s46] "+v"(st[c + 46]), [s47] "+v"(st[c + 47]), [s48] "+v"(st[c + 48]), [s49] "+v"(st[c + 49]), [s50] "+v"(st[c + 50]), [s51] "+v"(st[c + 51]), [s52] "+v"(st[c + 52]), [s53] "+v"(st[c + 53]), [s54] "+v"(st[c + 54]), [s55] "+v"(st[c + 55]), [s56] "+v"(st[c + 56]), [s57] "+v"(st[c + 57]), [s58] "+v"(st[c + 58]), [s59] "+v"(st[c + 59]), [s60] "+v"(st[c + 60]), [s61] "+v"(st[c + 61]), [s62] "+v"(st[c + 62]), [s63] "+v"(st[c + 63])
                   : [dg] "v"(dg), [pk] "s"(pk)
                   : "s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", "s49", "s50", "s51", "s52", "s53", "s54", "s55", "s56", "s57", "s58", "s59", "s60", "s61", "s62", "s63", "s64", "s65", "s66", "s67", "s68", "s69", "s70", "s71", "s72", "s73", "s74", "s75", "s76", "s77", "s78", "s79", "s80", "s81", "s82", "s83", "s84", "s85", "s86", "s87", "s88", "s89", "s90", "s91", "s92", "s93", "s94", "s95", "s96", "s97", "s98", "s99", "s100", "s101", "s102", "s103", "memory");
    }
    if ((t & 15) == 15) {
#pragma unroll
      for (u32 i = 0; i < Q35_GHD; i++) st[i] *= gam;
      gam = 1.0f;
    }
  }
#pragma unroll
  for (u32 i = 0; i < Q35_GHD; i++) Sh[i * Q35_GHD] = st[i] * gam;
  if (bidy() == 0) {
    for (u32 e = lane(); e < 3 * Q35_GHD; e += 32) {
      const u32 c = (e / Q35_GHD) * Q35_GKD + h * Q35_GHD + (e % Q35_GHD);
      const f32 o0 = conv_s[c], o1 = conv_s[Q35_GQKV + c], o2 = conv_s[2 * Q35_GQKV + c];
      auto at = [&](i32 idx) -> f32 { return idx >= 3 ? Y[(u64)(idx - 3) * Q35_GIN + c] : (idx == 0 ? o0 : idx == 1 ? o1 : o2); };
      const f32 n0 = at((i32)T), n1 = at((i32)T + 1), n2 = at((i32)T + 2);
      conv_s[c] = n0; conv_s[Q35_GQKV + c] = n1; conv_s[2 * Q35_GQKV + c] = n2;
    }
  }
}


// ======================================================================== flash attention (prefill), WMMA f16
// grid (ceil(T/32), 8 heads), 64 threads = 2 waves x 16 queries. Key tiles of 32 from the f16 KV cache.
HD_DEV void attn_fa_impl(u32 qt, const f32 *HD_RESTRICT Qr, const f32 *HD_RESTRICT Y, const f16 *HD_RESTRICT kc,
                                      const f16 *HD_RESTRICT vc, f16 *HD_RESTRICT A, u32 pos0, u32 T) {
  constexpr u32 BQ = 32, BK = 32, D = Q35_AHD, LDQ = D + 8, LDK = D + 8, LDV = BK + 8, LDP = BK + 8;
  HD_SHARED f16 Qs[BQ * LDQ];
  HD_SHARED f16 Ks[BK * LDK];
  HD_SHARED f16 VTs[D * LDV];
  HD_SHARED f16 Ps[2][16 * LDP];
  const u32 h = bidy(), t = tid(), w = t / 32, l = lane(), g = h / (Q35_AQ / Q35_AKV);
  const u32 q0 = qt * BQ;
  for (u32 e = t; e < BQ * D / 4; e += 64) {
    const u32 row = e / (D / 4), c = (e % (D / 4)) * 4;
    f32x4 v = {0, 0, 0, 0};
    if (q0 + row < T) v = *(const f32x4 *)(Qr + ((u64)(q0 + row) * Q35_AQ + h) * D + c);
    f16 *d = Qs + row * LDQ + c;
    d[0] = (f16)(v.x * 0.0625f); d[1] = (f16)(v.y * 0.0625f); d[2] = (f16)(v.z * 0.0625f); d[3] = (f16)(v.w * 0.0625f);
  }
  v8f o[16];
#pragma unroll
  for (u32 i = 0; i < 16; i++) o[i] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
  f32 m[8], ls[8];
#pragma unroll
  for (u32 v = 0; v < 8; v++) { m[v] = -__builtin_inff(); ls[v] = 0; }
  const u32 qlast = (q0 + BQ < T ? q0 + BQ : T) - 1;
  const u32 nkeys = pos0 + qlast + 1;

  for (u32 k0 = 0; k0 < nkeys; k0 += BK) {
    sync();
#ifndef FAX
#define FAX 0
#endif
    if (FAX != 1 || k0 == 0)
    for (u32 e = t; e < (BK / 2) * (D / 8); e += 64) {   // key pairs x 8-wide d chunks
      const u32 kp = e % (BK / 2), c = (e / (BK / 2)) * 8, ka = k0 + 2 * kp, kb = ka + 1;   // lanes walk key pairs: conflict-free V^T stores
      v8h k_a = {}, k_b = {}, v_a = {}, v_b = {};
      if (ka < nkeys) { k_a = *(const v8h *)(kc + ((u64)ka * Q35_AKV + g) * D + c); v_a = *(const v8h *)(vc + ((u64)ka * Q35_AKV + g) * D + c); }
      if (kb < nkeys) { k_b = *(const v8h *)(kc + ((u64)kb * Q35_AKV + g) * D + c); v_b = *(const v8h *)(vc + ((u64)kb * Q35_AKV + g) * D + c); }
      *(v8h *)(Ks + (2 * kp) * LDK + c) = k_a;
      *(v8h *)(Ks + (2 * kp + 1) * LDK + c) = k_b;
#pragma unroll
      for (u32 i = 0; i < 8; i++) {
        typedef f16 f16x2 __attribute__((ext_vector_type(2)));
        *(f16x2 *)(VTs + (c + i) * LDV + 2 * kp) = (f16x2){v_a[i], v_b[i]};
      }
    }
    sync();
    v8f sc[2] = {(v8f){0, 0, 0, 0, 0, 0, 0, 0}, (v8f){0, 0, 0, 0, 0, 0, 0, 0}};
#pragma unroll
    for (u32 d0 = 0; d0 < D; d0 += 16) {
      v16h a;
      const f16 *pa = Qs + (w * 16 + (l & 15)) * LDQ + d0;
      a = lds16(pa);
#pragma unroll
      for (u32 sub = 0; sub < 2; sub++) {
        v16h b;
        const f16 *pb = Ks + (sub * 16 + (l & 15)) * LDK + d0;
        b = lds16(pb);
        sc[sub] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, sc[sub]);
      }
    }
#pragma unroll
    for (u32 v = 0; v < 8; v++) {
      const u32 row = 2 * v + (l >> 4);
      const u32 qpos = pos0 + q0 + w * 16 + row;
      f32 s0 = sc[0][v], s1 = sc[1][v];
      if (k0 + (l & 15) > qpos) s0 = -__builtin_inff();
      if (k0 + 16 + (l & 15) > qpos) s1 = -__builtin_inff();
      f32 mx = __builtin_fmaxf(s0, s1);
      mx = __builtin_fmaxf(mx, shfl_xor(mx, 1)); mx = __builtin_fmaxf(mx, shfl_xor(mx, 2));
      mx = __builtin_fmaxf(mx, shfl_xor(mx, 4)); mx = __builtin_fmaxf(mx, shfl_xor(mx, 8));
      const f32 mn = __builtin_fmaxf(m[v], mx), alpha = exp_(m[v] - mn);
      const f32 p0 = exp_(s0 - mn), p1 = exp_(s1 - mn);
      f32 rs = p0 + p1;
      rs += shfl_xor(rs, 1); rs += shfl_xor(rs, 2); rs += shfl_xor(rs, 4); rs += shfl_xor(rs, 8);
      ls[v] = ls[v] * alpha + rs;
      m[v] = mn;
#pragma unroll
      for (u32 dt = 0; dt < 16; dt++) o[dt][v] *= alpha;
      Ps[w][row * LDP + (l & 15)] = (f16)p0;
      Ps[w][row * LDP + 16 + (l & 15)] = (f16)p1;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#pragma unroll
    for (u32 kc2 = 0; kc2 < (FAX == 2 ? 0 : 2); kc2++) {
      v16h a;
      const f16 *pa = Ps[w] + (l & 15) * LDP + kc2 * 16;
      a = lds16(pa);
#pragma unroll
      for (u32 dt = 0; dt < 16; dt++) {
        v16h b;
        const f16 *pb = VTs + (dt * 16 + (l & 15)) * LDV + kc2 * 16;
        b = lds16(pb);
        o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, o[dt]);
      }
    }
  }
#pragma unroll
  for (u32 v = 0; v < 8; v++) {
    const u32 row = 2 * v + (l >> 4), qi = q0 + w * 16 + row;
    if (qi >= T) continue;
    const f32 il = 1.0f / ls[v];
#pragma unroll
    for (u32 dt = 0; dt < 16; dt++) {
      const u32 d = dt * 16 + (l & 15);
      const f32 gate = Y[(u64)qi * Q35_AIN + h * 512 + Q35_AHD + d];
      A[(u64)qi * (Q35_AQ * Q35_AHD) + h * Q35_AHD + d] = (f16)(o[dt][v] * il * sigmoid(gate));
    }
  }
}
HD_KERNEL HD_BLOCK(64) void attn_fa_b(const f32 *HD_RESTRICT Qr, const f32 *HD_RESTRICT Y, const f16 *HD_RESTRICT kc,
                                      const f16 *HD_RESTRICT vc, f16 *HD_RESTRICT A, u32 pos0, u32 T) {
  attn_fa_impl(bid(), Qr, Y, kc, vc, A, pos0, T);
}
// grid (ntiles, 8 heads). tile[i] = (segment, query tile within segment); seg[s] = (row0, len, slot, pos0)
HD_KERNEL HD_BLOCK(64) void attn_fa_r(const f32 *HD_RESTRICT Qr, const f32 *HD_RESTRICT Y, const f16 *HD_RESTRICT kc,
                                      const f16 *HD_RESTRICT vc, f16 *HD_RESTRICT A, const u32 *HD_RESTRICT seg, const u32 *HD_RESTRICT tile) {
  const u32 sg = tile[bid() * 2], qt = tile[bid() * 2 + 1];
  const u32 r0 = seg[sg * 4], len = seg[sg * 4 + 1], slot = seg[sg * 4 + 2], pos0 = seg[sg * 4 + 3];
  attn_fa_impl(qt, Qr + (u64)r0 * Q35_AQ * Q35_AHD, Y + (u64)r0 * Q35_AIN, kc + (u64)slot * Q35_KV_STRIDE,
               vc + (u64)slot * Q35_KV_STRIDE, A + (u64)r0 * Q35_AQ * Q35_AHD, pos0, len);
}

// ======================================================================== chunked gated delta rule (C = 32)
// Per chunk (parallel over chunks and heads):
//   A_ij = b_i e^{G_i-G_j} k_i.k_j (j<i),  T = (I+A)^-1,  W = T diag(b e^G) K,  U = T diag(b) V,
//   M_ij = e^{G_i-G_j} q_i.k_j (j<=i),  gam_i = e^{G_i},  gend_j = e^{G_C-G_j}
// Sequential over chunks (parallel over heads x 16-column slices of S):
//   D = U - W S0,  O = diag(gam) Q S0 + M D,  S = gam_C S0 + K^T diag(gend) D
#define GC 32u
#define CHS (GC * 128 * 2 + GC * GC + 2 * GC)   // W | U | M | gam | gend

HD_KERNEL HD_BLOCK(256) void gdn_chunk_prep(const f32 *HD_RESTRICT P, const f32 *HD_RESTRICT EQ, f32 *HD_RESTRICT CH, u32 T) {
  HD_SHARED f32 Ks[GC][129], Qs[GC][129], Vs[GC][129];
  HD_SHARED f32 KK[GC][GC + 1], QK[GC][GC + 1], Tm[GC][GC + 1];
  HD_SHARED f32 G[GC], B[GC];
  const u32 c = bid(), h = bidy(), t = tid(), t0 = c * GC;
  for (u32 e = t; e < GC * 128; e += 256) {
    const u32 i = e / 128, d = e % 128;
    const bool ok = t0 + i < T;
    const f32 *p = P + ((u64)(t0 + i) * Q35_GH + h) * 384;
    Qs[i][d] = ok ? p[d] : 0.0f; Ks[i][d] = ok ? p[128 + d] : 0.0f; Vs[i][d] = ok ? p[256 + d] : 0.0f;
  }
  if (t < GC) {
    const bool ok = t0 + t < T;
    const f32 *e = EQ + ((u64)(t0 + t) * Q35_GH + h) * 4;
    G[t] = ok ? e[3] : 0.0f; B[t] = ok ? e[1] : 0.0f;
  }
  sync();
  if (t == 0) { f32 acc = 0; for (u32 i = 0; i < GC; i++) { acc += G[i]; G[i] = acc; } }
  for (u32 e = t; e < GC * GC; e += 256) {
    const u32 i = e / GC, j = e % GC;
    f32 kk = 0, qk = 0;
#pragma unroll 8
    for (u32 d = 0; d < 128; d++) { kk += Ks[i][d] * Ks[j][d]; qk += Qs[i][d] * Ks[j][d]; }
    KK[i][j] = kk; QK[i][j] = qk;
  }
  sync();
  f32 *ch = CH + ((u64)c * Q35_GH + h) * CHS;
  for (u32 e = t; e < GC * GC; e += 256) {
    const u32 i = e / GC, j = e % GC;
    const f32 r = exp_(G[i] - G[j]);
    KK[i][j] = j < i ? B[i] * r * KK[i][j] : 0.0f;              // A
    ch[GC * 128 * 2 + e] = j <= i ? r * QK[i][j] : 0.0f;         // M
  }
  sync();
  if (t < GC) {   // forward substitution, column t of T = (I+A)^-1
    f32 col[GC];
#pragma unroll
    for (u32 i = 0; i < GC; i++) {
      f32 v = (i == t) ? 1.0f : 0.0f;
#pragma unroll
      for (u32 j = 0; j < i; j++) v -= KK[i][j] * col[j];
      col[i] = v;
      Tm[i][t] = v;
    }
  }
  sync();
  {
    const u32 d = t % 128;
    for (u32 i = t / 128; i < GC; i += 2) {
      f32 w = 0, u = 0;
#pragma unroll 8
      for (u32 j = 0; j <= i; j++) { const f32 tb = Tm[i][j] * B[j]; w += tb * exp_(G[j]) * Ks[j][d]; u += tb * Vs[j][d]; }
      ch[i * 128 + d] = w;
      ch[GC * 128 + i * 128 + d] = u;
    }
  }
  if (t < GC) {
    ch[GC * 128 * 2 + GC * GC + t] = exp_(G[t]);
    ch[GC * 128 * 2 + GC * GC + GC + t] = exp_(G[GC - 1] - G[t]);
  }
}

// grid (16 heads, 8 column slices of 16), 256 threads.
HD_KERNEL HD_BLOCK(256) void gdn_chunk_scan(const f32 *HD_RESTRICT P, const f32 *HD_RESTRICT CH, f32 *HD_RESTRICT S,
                                            f32 *HD_RESTRICT O, const f32 *HD_RESTRICT Y, f32 *HD_RESTRICT conv_s, u32 T) {
  HD_SHARED f32 Ss[128][17];
  HD_SHARED f32 Dl[GC][17];
  const u32 h = bid(), cg = bidy(), t = tid();
  f32 *Sh = S + (u64)h * Q35_GHD * Q35_GHD + cg * 16;
  for (u32 e = t; e < 128 * 16; e += 256) Ss[e / 16][e % 16] = Sh[(e / 16) * Q35_GHD + e % 16];
  sync();
  const u32 nch = (T + GC - 1) / GC;
  for (u32 c = 0; c < nch; c++) {
    const u32 t0 = c * GC;
    const f32 *ch = CH + ((u64)c * Q35_GH + h) * CHS;
    const f32 *W = ch, *U = ch + GC * 128, *M = ch + GC * 128 * 2, *gam = M + GC * GC, *gend = gam + GC;
    f32 qs0[2];
#pragma unroll
    for (u32 r = 0; r < 2; r++) {      // entries (i, cc): D and Q S0
      const u32 e = t + r * 256, i = e / 16, cc = e % 16;
      const bool ok = t0 + i < T;
      const f32 *q = P + ((u64)(t0 + i) * Q35_GH + h) * 384;
      f32 ws = 0, qsum = 0;
#pragma unroll 8
      for (u32 d = 0; d < 128; d++) { const f32 sv = Ss[d][cc]; ws += W[i * 128 + d] * sv; qsum += (ok ? q[d] : 0.0f) * sv; }
      Dl[i][cc] = U[i * 128 + cg * 16 + cc] - ws;
      qs0[r] = qsum;
    }
    sync();
#pragma unroll
    for (u32 r = 0; r < 2; r++) {
      const u32 e = t + r * 256, i = e / 16, cc = e % 16;
      f32 o = gam[i] * qs0[r];
      for (u32 j = 0; j <= i; j++) o += M[i * GC + j] * Dl[j][cc];
      if (t0 + i < T) O[(u64)(t0 + i) * Q35_GZ + h * Q35_GHD + cg * 16 + cc] = o * 0.08838834764831845f;
    }
    const f32 gC = gam[GC - 1];
    for (u32 e = t; e < 128 * 16; e += 256) {
      const u32 d = e / 16, cc = e % 16;
      f32 sv = gC * Ss[d][cc];
#pragma unroll 8
      for (u32 j = 0; j < GC; j++) {
        const bool ok = t0 + j < T;
        const f32 kj = ok ? P[((u64)(t0 + j) * Q35_GH + h) * 384 + 128 + d] : 0.0f;
        sv += kj * gend[j] * Dl[j][cc];
      }
      Ss[d][cc] = sv;
    }
    sync();
  }
  for (u32 e = t; e < 128 * 16; e += 256) Sh[(e / 16) * Q35_GHD + e % 16] = Ss[e / 16][e % 16];
  if (cg == 0) {
    for (u32 e = t; e < 3 * Q35_GHD; e += 256) {
      const u32 c = (e / Q35_GHD) * Q35_GKD + h * Q35_GHD + (e % Q35_GHD);
      const f32 o0 = conv_s[c], o1 = conv_s[Q35_GQKV + c], o2 = conv_s[2 * Q35_GQKV + c];
      auto at = [&](i32 idx) -> f32 { return idx >= 3 ? Y[(u64)(idx - 3) * Q35_GIN + c] : (idx == 0 ? o0 : idx == 1 ? o1 : o2); };
      const f32 n0 = at((i32)T), n1 = at((i32)T + 1), n2 = at((i32)T + 2);
      conv_s[c] = n0; conv_s[Q35_GQKV + c] = n1; conv_s[2 * Q35_GQKV + c] = n2;
    }
  }
}

// ======================================================================== ragged multi-session batch
// rows: tokens of several sessions; segments: contiguous rows of one session (slot, start position).

// grid (16 heads, nseg)
HD_KERNEL HD_BLOCK(256) void gdn_fused_r(const f32 *HD_RESTRICT conv_w, f32 *HD_RESTRICT conv_s, const f32 *HD_RESTRICT Y,
                                         const f32 *HD_RESTRICT dt_bias, const f32 *HD_RESTRICT ssm_a, const f32 *HD_RESTRICT ssm_norm,
                                         f32 *HD_RESTRICT S, f16 *HD_RESTRICT A, const u32 *HD_RESTRICT seg) {
  const u32 sg = bidy(), r0 = seg[sg * 4], len = seg[sg * 4 + 1], slot = seg[sg * 4 + 2];
  gdn_fused_impl(bid(), conv_w, conv_s + (u64)slot * Q35_CONV_STRIDE, Y + (u64)r0 * Q35_GIN, dt_bias, ssm_a, ssm_norm,
                 S + (u64)slot * Q35_S_STRIDE, A + (u64)r0 * Q35_GZ, len);
}

// grid (nrows, 10). rowinfo[r] = (slot, pos)
HD_KERNEL HD_BLOCK(256) void attn_prep_r(const f32 *HD_RESTRICT Y, const f32 *HD_RESTRICT qn, const f32 *HD_RESTRICT kn,
                                         f32 *HD_RESTRICT Qr, f16 *HD_RESTRICT kc, f16 *HD_RESTRICT vc, const u32 *HD_RESTRICT rowinfo) {
  HD_SHARED f32 red[8];
  HD_SHARED f32 buf[Q35_AHD];
  const u32 tk = bid(), h = bidy(), t = tid(), slot = rowinfo[tk * 2], pos = rowinfo[tk * 2 + 1];
  const f32 *ain = Y + (u64)tk * Q35_AIN;
  const bool isq = h < Q35_AQ;
  const u32 g = h - Q35_AQ;
  f32 x = isq ? ain[h * 512 + t] : ain[4096 + g * Q35_AHD + t];
  x *= rsqrt_(block_sum<8>(x * x, red) * (1.0f / Q35_AHD) + Q35_EPS) * (isq ? qn[t] : kn[t]);
  buf[t] = x;
  sync();
  if (t < Q35_AROT) {
    const u32 i = t & 31;
    const f32 theta = (f32)pos * __builtin_powf(Q35_THETA, -2.0f * (f32)i / (f32)Q35_AROT);
    const f32 c = __builtin_cosf(theta), s = __builtin_sinf(theta);
    x = t < 32 ? buf[t] * c - buf[t + 32] * s : buf[t] * c + buf[t - 32] * s;
  }
  if (isq) Qr[((u64)tk * Q35_AQ + h) * Q35_AHD + t] = x;
  else {
    const u64 off = (u64)slot * Q35_KV_STRIDE + ((u64)pos * Q35_AKV + g) * Q35_AHD + t;
    kc[off] = (f16)x;
    vc[off] = (f16)ain[4096 + 512 + g * Q35_AHD + t];
  }
}

// grid nsamp: A[i] = f16(rmsnorm(X[rows[i]]) * w)
HD_KERNEL HD_BLOCK(256) void norm_rows_f16(const f32 *X, const f32 *w, f16 *A, const u32 *rows) {
  HD_SHARED f32 red[8];
  const u32 r = rows[bid()], i = tid() * 4;
  const f32x4 v = *(const f32x4 *)(X + (u64)r * Q35_D + i);
  const f32 rr = rsqrt_(block_sum<8>(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w, red) * (1.0f / Q35_D) + Q35_EPS);
  const f32x4 g = *(const f32x4 *)(w + i);
  f16 *o = A + (u64)bid() * Q35_D + i;
  o[0] = (f16)(v.x * rr * g.x); o[1] = (f16)(v.y * rr * g.y); o[2] = (f16)(v.z * rr * g.z); o[3] = (f16)(v.w * rr * g.w);
}
HD_KERNEL HD_BLOCK(256) void p_lm(const f16 *A, const i8 *qs, const f16 *sc, f32 *Y, u32 M) { gemm2<1024, 64, 64, EPI_STORE>(A, qs, sc, Y, M, Q35_V); }

// sampling per sample row. sp[i] = (temp f32, min_p f32, seed u32, pos u32). grid (SB blocks, nsamp)
#define SB ((Q35_V + 1023) / 1024)
HD_DEV u64 shfl_xor64(u64 v, u32 m) {
  const i32 a = (i32)((lane() ^ m) << 2);
  return ((u64)(u32)__builtin_amdgcn_ds_bpermute(a, (i32)(v >> 32)) << 32) | (u32)__builtin_amdgcn_ds_bpermute(a, (i32)(u32)v);
}
HD_DEV u64 block_max64(u64 v, u64 *red) {
  for (u32 o = 16; o; o >>= 1) { const u64 w = shfl_xor64(v, o); v = w > v ? w : v; }
  if (lane() == 0) red[tid() / 32] = v;
  sync();
  u64 b = red[0];
  for (u32 i = 1; i < 8; i++) b = red[i] > b ? red[i] : b;
  sync();
  return b;
}
HD_DEV u32 fkey(f32 f) { u32 u = __builtin_bit_cast(u32, f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
HD_DEV f32 funkey(u32 u) { return __builtin_bit_cast(f32, (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u); }
HD_DEV u32 hash3(u32 a, u32 b, u32 c) {
  u32 h = a * 0x9E3779B1u ^ b * 0x85EBCA77u ^ c * 0xC2B2AE3Du;
  h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
  return h;
}
// pass 1: argmax partials
HD_KERNEL HD_BLOCK(256) void samp_max_r(const f32 *HD_RESTRICT logits, u64 *HD_RESTRICT part) {
  HD_SHARED u64 red[8];
  const u32 i = bidy();
  const f32 *lg = logits + (u64)i * Q35_V;
  u64 best = 0;
  for (u32 e = 0; e < 4; e++) {
    const u32 v = bid() * 1024 + e * 256 + tid();
    if (v < Q35_V) { const u64 key = ((u64)fkey(lg[v]) << 32) | (0xffffffffu - v); best = key > best ? key : best; }
  }
  best = block_max64(best, red);
  if (tid() == 0) part[(u64)i * SB + bid()] = best;
}
// pass 2 (temperature > 0): gumbel-max over tokens with p >= min_p * p_max
HD_KERNEL HD_BLOCK(256) void samp_gumbel_r(const f32 *HD_RESTRICT logits, const u64 *HD_RESTRICT part, const u32 *HD_RESTRICT sp,
                                           u64 *HD_RESTRICT part2) {
  HD_SHARED u64 red[8];
  HD_SHARED f32 lmax_s;
  const u32 i = bidy();
  const f32 temp = __builtin_bit_cast(f32, sp[i * 4]), minp = __builtin_bit_cast(f32, sp[i * 4 + 1]);
  const u32 seed = sp[i * 4 + 2], pos = sp[i * 4 + 3];
  if (temp <= 0.0f) return;
  u64 m = 0;
  for (u32 e = tid(); e < SB; e += 256) { const u64 v = part[(u64)i * SB + e]; m = v > m ? v : m; }
  m = block_max64(m, red);
  if (tid() == 0) lmax_s = funkey((u32)(m >> 32));
  sync();
  const f32 it = 1.0f / temp, cut = lmax_s + temp * __builtin_logf(minp > 0 ? minp : 1e-30f);
  const f32 *lg = logits + (u64)i * Q35_V;
  u64 best = 0;
  for (u32 e = 0; e < 4; e++) {
    const u32 v = bid() * 1024 + e * 256 + tid();
    if (v >= Q35_V) break;
    const f32 l = lg[v];
    if (l < cut) continue;
    const f32 u = ((f32)(hash3(seed, pos, v) >> 8) + 0.5f) * (1.0f / 16777216.0f);
    const u64 key = ((u64)fkey(l * it - __builtin_logf(-__builtin_logf(u))) << 32) | (0xffffffffu - v);
    best = key > best ? key : best;
  }
  best = block_max64(best, red);
  if (tid() == 0) part2[(u64)i * SB + bid()] = best;
}
// pass 3: grid nsamp -> out[i]
HD_KERNEL HD_BLOCK(256) void samp_final_r(const u64 *HD_RESTRICT part, const u64 *HD_RESTRICT part2, const u32 *HD_RESTRICT sp,
                                          u32 *HD_RESTRICT out) {
  HD_SHARED u64 red[8];
  const u32 i = bid();
  const bool greedy = __builtin_bit_cast(f32, sp[i * 4]) <= 0.0f;
  const u64 *src = (greedy ? part : part2) + (u64)i * SB;
  u64 b = 0;
  for (u32 e = tid(); e < SB; e += 256) { const u64 v = src[e]; b = v > b ? v : b; }
  b = block_max64(b, red);
  if (tid() == 0) out[i] = 0xffffffffu - (u32)b;
}

// ======================================================================== GDN v7
// pre8: grid (ceil(T/8), 16), 128 threads: 8 tokens per workgroup (loads of all 8 tokens in flight).
HD_KERNEL HD_BLOCK(128) void gdn_pre8_b(const f32 *HD_RESTRICT Y, const f32 *HD_RESTRICT conv_w, const f32 *HD_RESTRICT conv_s,
                                        const f32 *HD_RESTRICT dt_bias, const f32 *HD_RESTRICT ssm_a, f32 *HD_RESTRICT P,
                                        f32 *HD_RESTRICT EQ, u32 T) {
  HD_SHARED f32 red[3][8][4];
  const u32 t0 = bid() * 8, h = bidy(), j = tid(), w = j / 32, l = lane();
  f32 r[3][8];
#pragma unroll
  for (u32 c3 = 0; c3 < 3; c3++) {
    const u32 c = c3 * Q35_GKD + h * Q35_GHD + j;
    const f32x4 wv = *(const f32x4 *)(conv_w + c * 4);
    f32 x[11];   // inputs t0-3 .. t0+7
#pragma unroll
    for (u32 d = 0; d < 11; d++) {
      const i32 tt = (i32)t0 - 3 + (i32)d;
      x[d] = tt < 0 ? conv_s[(u32)(3 + tt) * Q35_GQKV + c] : (tt < (i32)T ? Y[(u64)tt * Q35_GIN + c] : 0.0f);
    }
#pragma unroll
    for (u32 s_ = 0; s_ < 8; s_++) r[c3][s_] = silu(wv.x * x[s_] + wv.y * x[s_ + 1] + wv.z * x[s_ + 2] + wv.w * x[s_ + 3]);
  }
  // per token: |q|^2, |k|^2, q.k  -> wave partials -> LDS
#pragma unroll
  for (u32 s_ = 0; s_ < 8; s_++) {
    f32 a = wave_sum(r[0][s_] * r[0][s_]), b = wave_sum(r[1][s_] * r[1][s_]), cqk = wave_sum(r[0][s_] * r[1][s_]);
    if (l == 0) { red[0][s_][w] = a; red[1][s_][w] = b; red[2][s_][w] = cqk; }
  }
  sync();
#pragma unroll
  for (u32 s_ = 0; s_ < 8; s_++) {
    const u32 t = t0 + s_;
    if (t >= T) break;
    const f32 sq = red[0][s_][0] + red[0][s_][1] + red[0][s_][2] + red[0][s_][3];
    const f32 sk = red[1][s_][0] + red[1][s_][1] + red[1][s_][2] + red[1][s_][3];
    const f32 sqk = red[2][s_][0] + red[2][s_][1] + red[2][s_][2] + red[2][s_][3];
    const f32 rq = rsqrt_(sq + Q35_EPS), rk = rsqrt_(sk + Q35_EPS);
    f32 *o = P + ((u64)t * Q35_GH + h) * 384;
    o[j] = r[0][s_] * rq; o[128 + j] = r[1][s_] * rk; o[256 + j] = r[2][s_];
    if (j == 0) {
      const f32 a = Y[(u64)t * Q35_GIN + Q35_GQKV + Q35_GZ + Q35_GH + h] + dt_bias[h];
      const f32 sp = a > 20.0f ? a : __builtin_logf(1.0f + exp_(a));
      f32 *e = EQ + ((u64)t * Q35_GH + h) * 4;
      e[0] = exp_(sp * ssm_a[h]);
      e[1] = sigmoid(Y[(u64)t * Q35_GIN + Q35_GQKV + Q35_GZ + h]);
      e[2] = sqk * rq * rk; e[3] = sp * ssm_a[h];
    }
  }
}

// gnorm8: grid (ceil(T/8), 16), 128 threads
HD_KERNEL HD_BLOCK(128) void gnorm8_b(const f32 *HD_RESTRICT O, const f32 *HD_RESTRICT Y, const f32 *HD_RESTRICT w, f16 *HD_RESTRICT A, u32 T) {
  HD_SHARED f32 red[8][4];
  const u32 t0 = bid() * 8, h = bidy(), j = tid(), wv = j / 32, l = lane();
  f32 o[8], z[8];
#pragma unroll
  for (u32 s_ = 0; s_ < 8; s_++) {
    const u32 t = t0 + s_ < T ? t0 + s_ : T - 1;
    o[s_] = O[(u64)t * Q35_GZ + h * Q35_GHD + j];
    z[s_] = Y[(u64)t * Q35_GIN + Q35_GQKV + h * Q35_GHD + j];
  }
#pragma unroll
  for (u32 s_ = 0; s_ < 8; s_++) { const f32 a = wave_sum(o[s_] * o[s_]); if (l == 0) red[s_][wv] = a; }
  sync();
  const f32 ww = w[j];
#pragma unroll
  for (u32 s_ = 0; s_ < 8; s_++) {
    if (t0 + s_ >= T) break;
    const f32 r = rsqrt_((red[s_][0] + red[s_][1] + red[s_][2] + red[s_][3]) * (1.0f / Q35_GHD) + Q35_EPS);
    A[(u64)(t0 + s_) * Q35_GZ + h * Q35_GHD + j] = (f16)(o[s_] * r * ww * silu(z[s_]));
  }
}

// scan7: grid (16 heads, 4 column groups), one wave; lane = column (128 state registers).
// q,k of the current token are spread over lanes (4 values each) and broadcast with v_readlane.
HD_KERNEL HD_BLOCK(32) void gdn_scan7_b(const f32 *HD_RESTRICT P, const f32 *HD_RESTRICT EQ, f32 *HD_RESTRICT S,
                                        f32 *HD_RESTRICT O, const f32 *HD_RESTRICT Y, f32 *HD_RESTRICT conv_s, u32 T) {
  const u32 h = bid(), l = lane(), j = bidy() * 32 + l;
  f32 *Sh = S + (u64)h * Q35_GHD * Q35_GHD + j;
  f32 st[Q35_GHD];
#pragma unroll
  for (u32 i = 0; i < Q35_GHD; i++) st[i] = Sh[i * Q35_GHD];
  f32 gam = 1.0f;
  auto ld = [&](u32 t, f32 *kq, f32 &v, f32x4 &e) {
    const f32 *p = P + ((u64)t * Q35_GH + h) * 384;
#pragma unroll
    for (u32 c = 0; c < 4; c++) { kq[c] = p[c * 32 + l]; kq[4 + c] = p[128 + c * 32 + l]; }
    v = p[256 + j];
    e = *(const f32x4 *)(EQ + ((u64)t * Q35_GH + h) * 4);
  };
  f32 kq[8], v; f32x4 e;
  ld(0, kq, v, e);
  for (u32 t = 0; t < T; t++) {
    f32 kqn[8], vn; f32x4 en;
    ld(t + 1 < T ? t + 1 : t, kqn, vn, en);     // prefetch next token
    const f32 eg = e.x, beta = e.y, qk = e.z;
    f32 kv0 = 0, kv1 = 0, a0 = 0, a1 = 0;
#pragma unroll
    for (u32 i = 0; i < Q35_GHD; i += 2) {
      const f32 k0 = __builtin_bit_cast(f32, __builtin_amdgcn_readlane(__builtin_bit_cast(i32, kq[4 + i / 32]), i % 32));
      const f32 k1 = __builtin_bit_cast(f32, __builtin_amdgcn_readlane(__builtin_bit_cast(i32, kq[4 + i / 32]), (i + 1) % 32));
      const f32 q0 = __builtin_bit_cast(f32, __builtin_amdgcn_readlane(__builtin_bit_cast(i32, kq[i / 32]), i % 32));
      const f32 q1 = __builtin_bit_cast(f32, __builtin_amdgcn_readlane(__builtin_bit_cast(i32, kq[i / 32]), (i + 1) % 32));
      kv0 += st[i] * k0; kv1 += st[i + 1] * k1; a0 += st[i] * q0; a1 += st[i + 1] * q1;
    }
    const f32 kv = (kv0 + kv1) * gam, a = (a0 + a1) * gam;
    const f32 delta = (v - eg * kv) * beta;
    O[(u64)t * Q35_GZ + h * Q35_GHD + j] = (eg * a + qk * delta) * 0.08838834764831845f;
    gam *= eg;
    const f32 dg = delta / gam;
#pragma unroll
    for (u32 i = 0; i < Q35_GHD; i++)
      st[i] += __builtin_bit_cast(f32, __builtin_amdgcn_readlane(__builtin_bit_cast(i32, kq[4 + i / 32]), i % 32)) * dg;
    if ((t & 15) == 15) {
#pragma unroll
      for (u32 i = 0; i < Q35_GHD; i++) st[i] *= gam;
      gam = 1.0f;
    }
#pragma unroll
    for (u32 c = 0; c < 8; c++) kq[c] = kqn[c];
    v = vn; e = en;
  }
#pragma unroll
  for (u32 i = 0; i < Q35_GHD; i++) Sh[i * Q35_GHD] = st[i] * gam;
  if (bidy() == 0) {
    for (u32 ee = l; ee < 3 * Q35_GHD; ee += 32) {
      const u32 c = (ee / Q35_GHD) * Q35_GKD + h * Q35_GHD + (ee % Q35_GHD);
      const f32 o0 = conv_s[c], o1 = conv_s[Q35_GQKV + c], o2 = conv_s[2 * Q35_GQKV + c];
      auto at = [&](i32 idx) -> f32 { return idx >= 3 ? Y[(u64)(idx - 3) * Q35_GIN + c] : (idx == 0 ? o0 : idx == 1 ? o1 : o2); };
      const f32 n0 = at((i32)T), n1 = at((i32)T + 1), n2 = at((i32)T + 2);
      conv_s[c] = n0; conv_s[Q35_GQKV + c] = n1; conv_s[2 * Q35_GQKV + c] = n2;
    }
  }
}

// scan8: like scan7 but the per-token broadcast of q/k uses DPP row_share (lane reads lane N of its 16-lane row):
// kq[c] holds k[c*16 + (lane & 15)] (both rows identical), so element i = row_share(i % 16) of kq[i / 16].
#define DPP_ROW_SHARE(n) (0x150 + (n))
template <u32 N> HD_DEV f32 bshare(f32 v) {
  return __builtin_bit_cast(f32, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(i32, v), DPP_ROW_SHARE(N), 0xf, 0xf, true));
}
HD_KERNEL HD_BLOCK(32) void gdn_scan8_b(const f32 *HD_RESTRICT P, const f32 *HD_RESTRICT EQ, f32 *HD_RESTRICT S,
                                        f32 *HD_RESTRICT O, const f32 *HD_RESTRICT Y, f32 *HD_RESTRICT conv_s, u32 T) {
  const u32 h = bid(), l = lane(), j = bidy() * 32 + l, r = l & 15;
  f32 *Sh = S + (u64)h * Q35_GHD * Q35_GHD + j;
  f32 st[Q35_GHD];
#pragma unroll
  for (u32 i = 0; i < Q35_GHD; i++) st[i] = Sh[i * Q35_GHD];
  f32 gam = 1.0f;
  auto ld = [&](u32 t, f32 *qq, f32 *kk, f32 &v, f32x4 &e) {
    const f32 *p = P + ((u64)t * Q35_GH + h) * 384;
#pragma unroll
    for (u32 c = 0; c < 8; c++) { qq[c] = p[c * 16 + r]; kk[c] = p[128 + c * 16 + r]; }
    v = p[256 + j];
    e = *(const f32x4 *)(EQ + ((u64)t * Q35_GH + h) * 4);
  };
  f32 qq[8], kk[8], v; f32x4 e;
  for (u32 t = 0; t < T; t++) {
    ld(t, qq, kk, v, e);
    const f32 eg = e.x, beta = e.y, qk = e.z;
    f32 kv0 = 0, kv1 = 0, a0 = 0, a1 = 0;
    kv0 += st[0] * bshare<0>(kk[0]); kv1 += st[1] * bshare<1>(kk[0]); a0 += st[0] * bshare<0>(qq[0]); a1 += st[1] * bshare<1>(qq[0]);
    kv0 += st[2] * bshare<2>(kk[0]); kv1 += st[3] * bshare<3>(kk[0]); a0 += st[2] * bshare<2>(qq[0]); a1 += st[3] * bshare<3>(qq[0]);
    kv0 += st[4] * bshare<4>(kk[0]); kv1 += st[5] * bshare<5>(kk[0]); a0 += st[4] * bshare<4>(qq[0]); a1 += st[5] * bshare<5>(qq[0]);
    kv0 += st[6] * bshare<6>(kk[0]); kv1 += st[7] * bshare<7>(kk[0]); a0 += st[6] * bshare<6>(qq[0]); a1 += st[7] * bshare<7>(qq[0]);
    kv0 += st[8] * bshare<8>(kk[0]); kv1 += st[9] * bshare<9>(kk[0]); a0 += st[8] * bshare<8>(qq[0]); a1 += st[9] * bshare<9>(qq[0]);
    kv0 += st[10] * bshare<10>(kk[0]); kv1 += st[11] * bshare<11>(kk[0]); a0 += st[10] * bshare<10>(qq[0]); a1 += st[11] * bshare<11>(qq[0]);
    kv0 += st[12] * bshare<12>(kk[0]); kv1 += st[13] * bshare<13>(kk[0]); a0 += st[12] * bshare<12>(qq[0]); a1 += st[13] * bshare<13>(qq[0]);
    kv0 += st[14] * bshare<14>(kk[0]); kv1 += st[15] * bshare<15>(kk[0]); a0 += st[14] * bshare<14>(qq[0]); a1 += st[15] * bshare<15>(qq[0]);
    kv0 += st[16] * bshare<0>(kk[1]); kv1 += st[17] * bshare<1>(kk[1]); a0 += st[16] * bshare<0>(qq[1]); a1 += st[17] * bshare<1>(qq[1]);
    kv0 += st[18] * bshare<2>(kk[1]); kv1 += st[19] * bshare<3>(kk[1]); a0 += st[18] * bshare<2>(qq[1]); a1 += st[19] * bshare<3>(qq[1]);
    kv0 += st[20] * bshare<4>(kk[1]); kv1 += st[21] * bshare<5>(kk[1]); a0 += st[20] * bshare<4>(qq[1]); a1 += st[21] * bshare<5>(qq[1]);
    kv0 += st[22] * bshare<6>(kk[1]); kv1 += st[23] * bshare<7>(kk[1]); a0 += st[22] * bshare<6>(qq[1]); a1 += st[23] * bshare<7>(qq[1]);
    kv0 += st[24] * bshare<8>(kk[1]); kv1 += st[25] * bshare<9>(kk[1]); a0 += st[24] * bshare<8>(qq[1]); a1 += st[25] * bshare<9>(qq[1]);
    kv0 += st[26] * bshare<10>(kk[1]); kv1 += st[27] * bshare<11>(kk[1]); a0 += st[26] * bshare<10>(qq[1]); a1 += st[27] * bshare<11>(qq[1]);
    kv0 += st[28] * bshare<12>(kk[1]); kv1 += st[29] * bshare<13>(kk[1]); a0 += st[28] * bshare<12>(qq[1]); a1 += st[29] * bshare<13>(qq[1]);
    kv0 += st[30] * bshare<14>(kk[1]); kv1 += st[31] * bshare<15>(kk[1]); a0 += st[30] * bshare<14>(qq[1]); a1 += st[31] * bshare<15>(qq[1]);
    kv0 += st[32] * bshare<0>(kk[2]); kv1 += st[33] * bshare<1>(kk[2]); a0 += st[32] * bshare<0>(qq[2]); a1 += st[33] * bshare<1>(qq[2]);
    kv0 += st[34] * bshare<2>(kk[2]); kv1 += st[35] * bshare<3>(kk[2]); a0 += st[34] * bshare<2>(qq[2]); a1 += st[35] * bshare<3>(qq[2]);
    kv0 += st[36] * bshare<4>(kk[2]); kv1 += st[37] * bshare<5>(kk[2]); a0 += st[36] * bshare<4>(qq[2]); a1 += st[37] * bshare<5>(qq[2]);
    kv0 += st[38] * bshare<6>(kk[2]); kv1 += st[39] * bshare<7>(kk[2]); a0 += st[38] * bshare<6>(qq[2]); a1 += st[39] * bshare<7>(qq[2]);
    kv0 += st[40] * bshare<8>(kk[2]); kv1 += st[41] * bshare<9>(kk[2]); a0 += st[40] * bshare<8>(qq[2]); a1 += st[41] * bshare<9>(qq[2]);
    kv0 += st[42] * bshare<10>(kk[2]); kv1 += st[43] * bshare<11>(kk[2]); a0 += st[42] * bshare<10>(qq[2]); a1 += st[43] * bshare<11>(qq[2]);
    kv0 += st[44] * bshare<12>(kk[2]); kv1 += st[45] * bshare<13>(kk[2]); a0 += st[44] * bshare<12>(qq[2]); a1 += st[45] * bshare<13>(qq[2]);
    kv0 += st[46] * bshare<14>(kk[2]); kv1 += st[47] * bshare<15>(kk[2]); a0 += st[46] * bshare<14>(qq[2]); a1 += st[47] * bshare<15>(qq[2]);
    kv0 += st[48] * bshare<0>(kk[3]); kv1 += st[49] * bshare<1>(kk[3]); a0 += st[48] * bshare<0>(qq[3]); a1 += st[49] * bshare<1>(qq[3]);
    kv0 += st[50] * bshare<2>(kk[3]); kv1 += st[51] * bshare<3>(kk[3]); a0 += st[50] * bshare<2>(qq[3]); a1 += st[51] * bshare<3>(qq[3]);
    kv0 += st[52] * bshare<4>(kk[3]); kv1 += st[53] * bshare<5>(kk[3]); a0 += st[52] * bshare<4>(qq[3]); a1 += st[53] * bshare<5>(qq[3]);
    kv0 += st[54] * bshare<6>(kk[3]); kv1 += st[55] * bshare<7>(kk[3]); a0 += st[54] * bshare<6>(qq[3]); a1 += st[55] * bshare<7>(qq[3]);
    kv0 += st[56] * bshare<8>(kk[3]); kv1 += st[57] * bshare<9>(kk[3]); a0 += st[56] * bshare<8>(qq[3]); a1 += st[57] * bshare<9>(qq[3]);
    kv0 += st[58] * bshare<10>(kk[3]); kv1 += st[59] * bshare<11>(kk[3]); a0 += st[58] * bshare<10>(qq[3]); a1 += st[59] * bshare<11>(qq[3]);
    kv0 += st[60] * bshare<12>(kk[3]); kv1 += st[61] * bshare<13>(kk[3]); a0 += st[60] * bshare<12>(qq[3]); a1 += st[61] * bshare<13>(qq[3]);
    kv0 += st[62] * bshare<14>(kk[3]); kv1 += st[63] * bshare<15>(kk[3]); a0 += st[62] * bshare<14>(qq[3]); a1 += st[63] * bshare<15>(qq[3]);
    kv0 += st[64] * bshare<0>(kk[4]); kv1 += st[65] * bshare<1>(kk[4]); a0 += st[64] * bshare<0>(qq[4]); a1 += st[65] * bshare<1>(qq[4]);
    kv0 += st[66] * bshare<2>(kk[4]); kv1 += st[67] * bshare<3>(kk[4]); a0 += st[66] * bshare<2>(qq[4]); a1 += st[67] * bshare<3>(qq[4]);
    kv0 += st[68] * bshare<4>(kk[4]); kv1 += st[69] * bshare<5>(kk[4]); a0 += st[68] * bshare<4>(qq[4]); a1 += st[69] * bshare<5>(qq[4]);
    kv0 += st[70] * bshare<6>(kk[4]); kv1 += st[71] * bshare<7>(kk[4]); a0 += st[70] * bshare<6>(qq[4]); a1 += st[71] * bshare<7>(qq[4]);
    kv0 += st[72] * bshare<8>(kk[4]); kv1 += st[73] * bshare<9>(kk[4]); a0 += st[72] * bshare<8>(qq[4]); a1 += st[73] * bshare<9>(qq[4]);
    kv0 += st[74] * bshare<10>(kk[4]); kv1 += st[75] * bshare<11>(kk[4]); a0 += st[74] * bshare<10>(qq[4]); a1 += st[75] * bshare<11>(qq[4]);
    kv0 += st[76] * bshare<12>(kk[4]); kv1 += st[77] * bshare<13>(kk[4]); a0 += st[76] * bshare<12>(qq[4]); a1 += st[77] * bshare<13>(qq[4]);
    kv0 += st[78] * bshare<14>(kk[4]); kv1 += st[79] * bshare<15>(kk[4]); a0 += st[78] * bshare<14>(qq[4]); a1 += st[79] * bshare<15>(qq[4]);
    kv0 += st[80] * bshare<0>(kk[5]); kv1 += st[81] * bshare<1>(kk[5]); a0 += st[80] * bshare<0>(qq[5]); a1 += st[81] * bshare<1>(qq[5]);
    kv0 += st[82] * bshare<2>(kk[5]); kv1 += st[83] * bshare<3>(kk[5]); a0 += st[82] * bshare<2>(qq[5]); a1 += st[83] * bshare<3>(qq[5]);
    kv0 += st[84] * bshare<4>(kk[5]); kv1 += st[85] * bshare<5>(kk[5]); a0 += st[84] * bshare<4>(qq[5]); a1 += st[85] * bshare<5>(qq[5]);
    kv0 += st[86] * bshare<6>(kk[5]); kv1 += st[87] * bshare<7>(kk[5]); a0 += st[86] * bshare<6>(qq[5]); a1 += st[87] * bshare<7>(qq[5]);
    kv0 += st[88] * bshare<8>(kk[5]); kv1 += st[89] * bshare<9>(kk[5]); a0 += st[88] * bshare<8>(qq[5]); a1 += st[89] * bshare<9>(qq[5]);
    kv0 += st[90] * bshare<10>(kk[5]); kv1 += st[91] * bshare<11>(kk[5]); a0 += st[90] * bshare<10>(qq[5]); a1 += st[91] * bshare<11>(qq[5]);
    kv0 += st[92] * bshare<12>(kk[5]); kv1 += st[93] * bshare<13>(kk[5]); a0 += st[92] * bshare<12>(qq[5]); a1 += st[93] * bshare<13>(qq[5]);
    kv0 += st[94] * bshare<14>(kk[5]); kv1 += st[95] * bshare<15>(kk[5]); a0 += st[94] * bshare<14>(qq[5]); a1 += st[95] * bshare<15>(qq[5]);
    kv0 += st[96] * bshare<0>(kk[6]); kv1 += st[97] * bshare<1>(kk[6]); a0 += st[96] * bshare<0>(qq[6]); a1 += st[97] * bshare<1>(qq[6]);
    kv0 += st[98] * bshare<2>(kk[6]); kv1 += st[99] * bshare<3>(kk[6]); a0 += st[98] * bshare<2>(qq[6]); a1 += st[99] * bshare<3>(qq[6]);
    kv0 += st[100] * bshare<4>(kk[6]); kv1 += st[101] * bshare<5>(kk[6]); a0 += st[100] * bshare<4>(qq[6]); a1 += st[101] * bshare<5>(qq[6]);
    kv0 += st[102] * bshare<6>(kk[6]); kv1 += st[103] * bshare<7>(kk[6]); a0 += st[102] * bshare<6>(qq[6]); a1 += st[103] * bshare<7>(qq[6]);
    kv0 += st[104] * bshare<8>(kk[6]); kv1 += st[105] * bshare<9>(kk[6]); a0 += st[104] * bshare<8>(qq[6]); a1 += st[105] * bshare<9>(qq[6]);
    kv0 += st[106] * bshare<10>(kk[6]); kv1 += st[107] * bshare<11>(kk[6]); a0 += st[106] * bshare<10>(qq[6]); a1 += st[107] * bshare<11>(qq[6]);
    kv0 += st[108] * bshare<12>(kk[6]); kv1 += st[109] * bshare<13>(kk[6]); a0 += st[108] * bshare<12>(qq[6]); a1 += st[109] * bshare<13>(qq[6]);
    kv0 += st[110] * bshare<14>(kk[6]); kv1 += st[111] * bshare<15>(kk[6]); a0 += st[110] * bshare<14>(qq[6]); a1 += st[111] * bshare<15>(qq[6]);
    kv0 += st[112] * bshare<0>(kk[7]); kv1 += st[113] * bshare<1>(kk[7]); a0 += st[112] * bshare<0>(qq[7]); a1 += st[113] * bshare<1>(qq[7]);
    kv0 += st[114] * bshare<2>(kk[7]); kv1 += st[115] * bshare<3>(kk[7]); a0 += st[114] * bshare<2>(qq[7]); a1 += st[115] * bshare<3>(qq[7]);
    kv0 += st[116] * bshare<4>(kk[7]); kv1 += st[117] * bshare<5>(kk[7]); a0 += st[116] * bshare<4>(qq[7]); a1 += st[117] * bshare<5>(qq[7]);
    kv0 += st[118] * bshare<6>(kk[7]); kv1 += st[119] * bshare<7>(kk[7]); a0 += st[118] * bshare<6>(qq[7]); a1 += st[119] * bshare<7>(qq[7]);
    kv0 += st[120] * bshare<8>(kk[7]); kv1 += st[121] * bshare<9>(kk[7]); a0 += st[120] * bshare<8>(qq[7]); a1 += st[121] * bshare<9>(qq[7]);
    kv0 += st[122] * bshare<10>(kk[7]); kv1 += st[123] * bshare<11>(kk[7]); a0 += st[122] * bshare<10>(qq[7]); a1 += st[123] * bshare<11>(qq[7]);
    kv0 += st[124] * bshare<12>(kk[7]); kv1 += st[125] * bshare<13>(kk[7]); a0 += st[124] * bshare<12>(qq[7]); a1 += st[125] * bshare<13>(qq[7]);
    kv0 += st[126] * bshare<14>(kk[7]); kv1 += st[127] * bshare<15>(kk[7]); a0 += st[126] * bshare<14>(qq[7]); a1 += st[127] * bshare<15>(qq[7]);
    const f32 kv = (kv0 + kv1) * gam, a = (a0 + a1) * gam;
    const f32 delta = (v - eg * kv) * beta;
    O[(u64)t * Q35_GZ + h * Q35_GHD + j] = (eg * a + qk * delta) * 0.08838834764831845f;
    gam *= eg;
    const f32 dg = delta / gam;
#pragma unroll
    for (u32 c = 0; c < 8; c++) asm volatile("" : "+v"(kk[c]));   // no reuse of pass-A broadcasts (register pressure)
    st[0] += bshare<0>(kk[0]) * dg;
    st[1] += bshare<1>(kk[0]) * dg;
    st[2] += bshare<2>(kk[0]) * dg;
    st[3] += bshare<3>(kk[0]) * dg;
    st[4] += bshare<4>(kk[0]) * dg;
    st[5] += bshare<5>(kk[0]) * dg;
    st[6] += bshare<6>(kk[0]) * dg;
    st[7] += bshare<7>(kk[0]) * dg;
    st[8] += bshare<8>(kk[0]) * dg;
    st[9] += bshare<9>(kk[0]) * dg;
    st[10] += bshare<10>(kk[0]) * dg;
    st[11] += bshare<11>(kk[0]) * dg;
    st[12] += bshare<12>(kk[0]) * dg;
    st[13] += bshare<13>(kk[0]) * dg;
    st[14] += bshare<14>(kk[0]) * dg;
    st[15] += bshare<15>(kk[0]) * dg;
    st[16] += bshare<0>(kk[1]) * dg;
    st[17] += bshare<1>(kk[1]) * dg;
    st[18] += bshare<2>(kk[1]) * dg;
    st[19] += bshare<3>(kk[1]) * dg;
    st[20] += bshare<4>(kk[1]) * dg;
    st[21] += bshare<5>(kk[1]) * dg;
    st[22] += bshare<6>(kk[1]) * dg;
    st[23] += bshare<7>(kk[1]) * dg;
    st[24] += bshare<8>(kk[1]) * dg;
    st[25] += bshare<9>(kk[1]) * dg;
    st[26] += bshare<10>(kk[1]) * dg;
    st[27] += bshare<11>(kk[1]) * dg;
    st[28] += bshare<12>(kk[1]) * dg;
    st[29] += bshare<13>(kk[1]) * dg;
    st[30] += bshare<14>(kk[1]) * dg;
    st[31] += bshare<15>(kk[1]) * dg;
    st[32] += bshare<0>(kk[2]) * dg;
    st[33] += bshare<1>(kk[2]) * dg;
    st[34] += bshare<2>(kk[2]) * dg;
    st[35] += bshare<3>(kk[2]) * dg;
    st[36] += bshare<4>(kk[2]) * dg;
    st[37] += bshare<5>(kk[2]) * dg;
    st[38] += bshare<6>(kk[2]) * dg;
    st[39] += bshare<7>(kk[2]) * dg;
    st[40] += bshare<8>(kk[2]) * dg;
    st[41] += bshare<9>(kk[2]) * dg;
    st[42] += bshare<10>(kk[2]) * dg;
    st[43] += bshare<11>(kk[2]) * dg;
    st[44] += bshare<12>(kk[2]) * dg;
    st[45] += bshare<13>(kk[2]) * dg;
    st[46] += bshare<14>(kk[2]) * dg;
    st[47] += bshare<15>(kk[2]) * dg;
    st[48] += bshare<0>(kk[3]) * dg;
    st[49] += bshare<1>(kk[3]) * dg;
    st[50] += bshare<2>(kk[3]) * dg;
    st[51] += bshare<3>(kk[3]) * dg;
    st[52] += bshare<4>(kk[3]) * dg;
    st[53] += bshare<5>(kk[3]) * dg;
    st[54] += bshare<6>(kk[3]) * dg;
    st[55] += bshare<7>(kk[3]) * dg;
    st[56] += bshare<8>(kk[3]) * dg;
    st[57] += bshare<9>(kk[3]) * dg;
    st[58] += bshare<10>(kk[3]) * dg;
    st[59] += bshare<11>(kk[3]) * dg;
    st[60] += bshare<12>(kk[3]) * dg;
    st[61] += bshare<13>(kk[3]) * dg;
    st[62] += bshare<14>(kk[3]) * dg;
    st[63] += bshare<15>(kk[3]) * dg;
    st[64] += bshare<0>(kk[4]) * dg;
    st[65] += bshare<1>(kk[4]) * dg;
    st[66] += bshare<2>(kk[4]) * dg;
    st[67] += bshare<3>(kk[4]) * dg;
    st[68] += bshare<4>(kk[4]) * dg;
    st[69] += bshare<5>(kk[4]) * dg;
    st[70] += bshare<6>(kk[4]) * dg;
    st[71] += bshare<7>(kk[4]) * dg;
    st[72] += bshare<8>(kk[4]) * dg;
    st[73] += bshare<9>(kk[4]) * dg;
    st[74] += bshare<10>(kk[4]) * dg;
    st[75] += bshare<11>(kk[4]) * dg;
    st[76] += bshare<12>(kk[4]) * dg;
    st[77] += bshare<13>(kk[4]) * dg;
    st[78] += bshare<14>(kk[4]) * dg;
    st[79] += bshare<15>(kk[4]) * dg;
    st[80] += bshare<0>(kk[5]) * dg;
    st[81] += bshare<1>(kk[5]) * dg;
    st[82] += bshare<2>(kk[5]) * dg;
    st[83] += bshare<3>(kk[5]) * dg;
    st[84] += bshare<4>(kk[5]) * dg;
    st[85] += bshare<5>(kk[5]) * dg;
    st[86] += bshare<6>(kk[5]) * dg;
    st[87] += bshare<7>(kk[5]) * dg;
    st[88] += bshare<8>(kk[5]) * dg;
    st[89] += bshare<9>(kk[5]) * dg;
    st[90] += bshare<10>(kk[5]) * dg;
    st[91] += bshare<11>(kk[5]) * dg;
    st[92] += bshare<12>(kk[5]) * dg;
    st[93] += bshare<13>(kk[5]) * dg;
    st[94] += bshare<14>(kk[5]) * dg;
    st[95] += bshare<15>(kk[5]) * dg;
    st[96] += bshare<0>(kk[6]) * dg;
    st[97] += bshare<1>(kk[6]) * dg;
    st[98] += bshare<2>(kk[6]) * dg;
    st[99] += bshare<3>(kk[6]) * dg;
    st[100] += bshare<4>(kk[6]) * dg;
    st[101] += bshare<5>(kk[6]) * dg;
    st[102] += bshare<6>(kk[6]) * dg;
    st[103] += bshare<7>(kk[6]) * dg;
    st[104] += bshare<8>(kk[6]) * dg;
    st[105] += bshare<9>(kk[6]) * dg;
    st[106] += bshare<10>(kk[6]) * dg;
    st[107] += bshare<11>(kk[6]) * dg;
    st[108] += bshare<12>(kk[6]) * dg;
    st[109] += bshare<13>(kk[6]) * dg;
    st[110] += bshare<14>(kk[6]) * dg;
    st[111] += bshare<15>(kk[6]) * dg;
    st[112] += bshare<0>(kk[7]) * dg;
    st[113] += bshare<1>(kk[7]) * dg;
    st[114] += bshare<2>(kk[7]) * dg;
    st[115] += bshare<3>(kk[7]) * dg;
    st[116] += bshare<4>(kk[7]) * dg;
    st[117] += bshare<5>(kk[7]) * dg;
    st[118] += bshare<6>(kk[7]) * dg;
    st[119] += bshare<7>(kk[7]) * dg;
    st[120] += bshare<8>(kk[7]) * dg;
    st[121] += bshare<9>(kk[7]) * dg;
    st[122] += bshare<10>(kk[7]) * dg;
    st[123] += bshare<11>(kk[7]) * dg;
    st[124] += bshare<12>(kk[7]) * dg;
    st[125] += bshare<13>(kk[7]) * dg;
    st[126] += bshare<14>(kk[7]) * dg;
    st[127] += bshare<15>(kk[7]) * dg;
    if ((t & 15) == 15) {
#pragma unroll
      for (u32 i = 0; i < Q35_GHD; i++) st[i] *= gam;
      gam = 1.0f;
    }
  }
#pragma unroll
  for (u32 i = 0; i < Q35_GHD; i++) Sh[i * Q35_GHD] = st[i] * gam;
  if (bidy() == 0) {
    for (u32 ee = l; ee < 3 * Q35_GHD; ee += 32) {
      const u32 c = (ee / Q35_GHD) * Q35_GKD + h * Q35_GHD + (ee % Q35_GHD);
      const f32 o0 = conv_s[c], o1 = conv_s[Q35_GQKV + c], o2 = conv_s[2 * Q35_GQKV + c];
      auto at = [&](i32 idx) -> f32 { return idx >= 3 ? Y[(u64)(idx - 3) * Q35_GIN + c] : (idx == 0 ? o0 : idx == 1 ? o1 : o2); };
      const f32 n0 = at((i32)T), n1 = at((i32)T + 1), n2 = at((i32)T + 2);
      conv_s[c] = n0; conv_s[Q35_GQKV + c] = n1; conv_s[2 * Q35_GQKV + c] = n2;
    }
  }
}

// scan9: grid (16 heads, 4 column groups of 32), 64 threads = 2 waves; wave w owns rows [64w, 64w+64) of 32 columns.
// q/k broadcast by DPP row_share; the two row halves combine kv / S^T q through LDS (one barrier per token).
HD_KERNEL HD_BLOCK(64) void gdn_scan9_b(const f32 *HD_RESTRICT P, const f32 *HD_RESTRICT EQ, f32 *HD_RESTRICT S,
                                        f32 *HD_RESTRICT O, const f32 *HD_RESTRICT Y, f32 *HD_RESTRICT conv_s, u32 T) {
  HD_SHARED f32 part[2][2][2][32];   // [parity][wave][kv|a][lane]
  const u32 h = bid(), w = tid() / 32, l = lane(), j = bidy() * 32 + l, r = l & 15, i0 = w * 64;
  f32 *Sh = S + (u64)h * Q35_GHD * Q35_GHD + (u64)i0 * Q35_GHD + j;
  f32 st[64];
#pragma unroll
  for (u32 i = 0; i < 64; i++) st[i] = Sh[i * Q35_GHD];
  f32 gam = 1.0f;
  auto ld = [&](u32 t, f32 *qq, f32 *kk, f32 &v, f32x4 &e) {
    const f32 *p = P + ((u64)t * Q35_GH + h) * 384;
#pragma unroll
    for (u32 c = 0; c < 4; c++) { qq[c] = p[i0 + c * 16 + r]; kk[c] = p[128 + i0 + c * 16 + r]; }
    v = p[256 + j];
    e = *(const f32x4 *)(EQ + ((u64)t * Q35_GH + h) * 4);
  };
  f32 qq[4], kk[4], v; f32x4 e;
  ld(0, qq, kk, v, e);
  for (u32 t = 0; t < T; t++) {
    f32 qn[4], kn[4], vn; f32x4 en;
    ld(t + 1 < T ? t + 1 : t, qn, kn, vn, en);
    const f32 eg = e.x, beta = e.y, qk = e.z;
    f32 kv0 = 0, kv1 = 0, a0 = 0, a1 = 0;
      kv0 += st[0] * bshare<0>(kk[0]); kv1 += st[1] * bshare<1>(kk[0]); a0 += st[0] * bshare<0>(qq[0]); a1 += st[1] * bshare<1>(qq[0]);
      kv0 += st[2] * bshare<2>(kk[0]); kv1 += st[3] * bshare<3>(kk[0]); a0 += st[2] * bshare<2>(qq[0]); a1 += st[3] * bshare<3>(qq[0]);
      kv0 += st[4] * bshare<4>(kk[0]); kv1 += st[5] * bshare<5>(kk[0]); a0 += st[4] * bshare<4>(qq[0]); a1 += st[5] * bshare<5>(qq[0]);
      kv0 += st[6] * bshare<6>(kk[0]); kv1 += st[7] * bshare<7>(kk[0]); a0 += st[6] * bshare<6>(qq[0]); a1 += st[7] * bshare<7>(qq[0]);
      kv0 += st[8] * bshare<8>(kk[0]); kv1 += st[9] * bshare<9>(kk[0]); a0 += st[8] * bshare<8>(qq[0]); a1 += st[9] * bshare<9>(qq[0]);
      kv0 += st[10] * bshare<10>(kk[0]); kv1 += st[11] * bshare<11>(kk[0]); a0 += st[10] * bshare<10>(qq[0]); a1 += st[11] * bshare<11>(qq[0]);
      kv0 += st[12] * bshare<12>(kk[0]); kv1 += st[13] * bshare<13>(kk[0]); a0 += st[12] * bshare<12>(qq[0]); a1 += st[13] * bshare<13>(qq[0]);
      kv0 += st[14] * bshare<14>(kk[0]); kv1 += st[15] * bshare<15>(kk[0]); a0 += st[14] * bshare<14>(qq[0]); a1 += st[15] * bshare<15>(qq[0]);
      kv0 += st[16] * bshare<0>(kk[1]); kv1 += st[17] * bshare<1>(kk[1]); a0 += st[16] * bshare<0>(qq[1]); a1 += st[17] * bshare<1>(qq[1]);
      kv0 += st[18] * bshare<2>(kk[1]); kv1 += st[19] * bshare<3>(kk[1]); a0 += st[18] * bshare<2>(qq[1]); a1 += st[19] * bshare<3>(qq[1]);
      kv0 += st[20] * bshare<4>(kk[1]); kv1 += st[21] * bshare<5>(kk[1]); a0 += st[20] * bshare<4>(qq[1]); a1 += st[21] * bshare<5>(qq[1]);
      kv0 += st[22] * bshare<6>(kk[1]); kv1 += st[23] * bshare<7>(kk[1]); a0 += st[22] * bshare<6>(qq[1]); a1 += st[23] * bshare<7>(qq[1]);
      kv0 += st[24] * bshare<8>(kk[1]); kv1 += st[25] * bshare<9>(kk[1]); a0 += st[24] * bshare<8>(qq[1]); a1 += st[25] * bshare<9>(qq[1]);
      kv0 += st[26] * bshare<10>(kk[1]); kv1 += st[27] * bshare<11>(kk[1]); a0 += st[26] * bshare<10>(qq[1]); a1 += st[27] * bshare<11>(qq[1]);
      kv0 += st[28] * bshare<12>(kk[1]); kv1 += st[29] * bshare<13>(kk[1]); a0 += st[28] * bshare<12>(qq[1]); a1 += st[29] * bshare<13>(qq[1]);
      kv0 += st[30] * bshare<14>(kk[1]); kv1 += st[31] * bshare<15>(kk[1]); a0 += st[30] * bshare<14>(qq[1]); a1 += st[31] * bshare<15>(qq[1]);
      kv0 += st[32] * bshare<0>(kk[2]); kv1 += st[33] * bshare<1>(kk[2]); a0 += st[32] * bshare<0>(qq[2]); a1 += st[33] * bshare<1>(qq[2]);
      kv0 += st[34] * bshare<2>(kk[2]); kv1 += st[35] * bshare<3>(kk[2]); a0 += st[34] * bshare<2>(qq[2]); a1 += st[35] * bshare<3>(qq[2]);
      kv0 += st[36] * bshare<4>(kk[2]); kv1 += st[37] * bshare<5>(kk[2]); a0 += st[36] * bshare<4>(qq[2]); a1 += st[37] * bshare<5>(qq[2]);
      kv0 += st[38] * bshare<6>(kk[2]); kv1 += st[39] * bshare<7>(kk[2]); a0 += st[38] * bshare<6>(qq[2]); a1 += st[39] * bshare<7>(qq[2]);
      kv0 += st[40] * bshare<8>(kk[2]); kv1 += st[41] * bshare<9>(kk[2]); a0 += st[40] * bshare<8>(qq[2]); a1 += st[41] * bshare<9>(qq[2]);
      kv0 += st[42] * bshare<10>(kk[2]); kv1 += st[43] * bshare<11>(kk[2]); a0 += st[42] * bshare<10>(qq[2]); a1 += st[43] * bshare<11>(qq[2]);
      kv0 += st[44] * bshare<12>(kk[2]); kv1 += st[45] * bshare<13>(kk[2]); a0 += st[44] * bshare<12>(qq[2]); a1 += st[45] * bshare<13>(qq[2]);
      kv0 += st[46] * bshare<14>(kk[2]); kv1 += st[47] * bshare<15>(kk[2]); a0 += st[46] * bshare<14>(qq[2]); a1 += st[47] * bshare<15>(qq[2]);
      kv0 += st[48] * bshare<0>(kk[3]); kv1 += st[49] * bshare<1>(kk[3]); a0 += st[48] * bshare<0>(qq[3]); a1 += st[49] * bshare<1>(qq[3]);
      kv0 += st[50] * bshare<2>(kk[3]); kv1 += st[51] * bshare<3>(kk[3]); a0 += st[50] * bshare<2>(qq[3]); a1 += st[51] * bshare<3>(qq[3]);
      kv0 += st[52] * bshare<4>(kk[3]); kv1 += st[53] * bshare<5>(kk[3]); a0 += st[52] * bshare<4>(qq[3]); a1 += st[53] * bshare<5>(qq[3]);
      kv0 += st[54] * bshare<6>(kk[3]); kv1 += st[55] * bshare<7>(kk[3]); a0 += st[54] * bshare<6>(qq[3]); a1 += st[55] * bshare<7>(qq[3]);
      kv0 += st[56] * bshare<8>(kk[3]); kv1 += st[57] * bshare<9>(kk[3]); a0 += st[56] * bshare<8>(qq[3]); a1 += st[57] * bshare<9>(qq[3]);
      kv0 += st[58] * bshare<10>(kk[3]); kv1 += st[59] * bshare<11>(kk[3]); a0 += st[58] * bshare<10>(qq[3]); a1 += st[59] * bshare<11>(qq[3]);
      kv0 += st[60] * bshare<12>(kk[3]); kv1 += st[61] * bshare<13>(kk[3]); a0 += st[60] * bshare<12>(qq[3]); a1 += st[61] * bshare<13>(qq[3]);
      kv0 += st[62] * bshare<14>(kk[3]); kv1 += st[63] * bshare<15>(kk[3]); a0 += st[62] * bshare<14>(qq[3]); a1 += st[63] * bshare<15>(qq[3]);
    const u32 pb = t & 1;
    part[pb][w][0][l] = kv0 + kv1;
    part[pb][w][1][l] = a0 + a1;
    sync();
    const f32 kv = (part[pb][0][0][l] + part[pb][1][0][l]) * gam, a = (part[pb][0][1][l] + part[pb][1][1][l]) * gam;
    const f32 delta = (v - eg * kv) * beta;
    if (w == 0) O[(u64)t * Q35_GZ + h * Q35_GHD + j] = (eg * a + qk * delta) * 0.08838834764831845f;
    gam *= eg;
    const f32 dg = delta / gam;
#pragma unroll
    for (u32 c = 0; c < 4; c++) asm volatile("" : "+v"(kk[c]));
      st[0] += bshare<0>(kk[0]) * dg;
      st[1] += bshare<1>(kk[0]) * dg;
      st[2] += bshare<2>(kk[0]) * dg;
      st[3] += bshare<3>(kk[0]) * dg;
      st[4] += bshare<4>(kk[0]) * dg;
      st[5] += bshare<5>(kk[0]) * dg;
      st[6] += bshare<6>(kk[0]) * dg;
      st[7] += bshare<7>(kk[0]) * dg;
      st[8] += bshare<8>(kk[0]) * dg;
      st[9] += bshare<9>(kk[0]) * dg;
      st[10] += bshare<10>(kk[0]) * dg;
      st[11] += bshare<11>(kk[0]) * dg;
      st[12] += bshare<12>(kk[0]) * dg;
      st[13] += bshare<13>(kk[0]) * dg;
      st[14] += bshare<14>(kk[0]) * dg;
      st[15] += bshare<15>(kk[0]) * dg;
      st[16] += bshare<0>(kk[1]) * dg;
      st[17] += bshare<1>(kk[1]) * dg;
      st[18] += bshare<2>(kk[1]) * dg;
      st[19] += bshare<3>(kk[1]) * dg;
      st[20] += bshare<4>(kk[1]) * dg;
      st[21] += bshare<5>(kk[1]) * dg;
      st[22] += bshare<6>(kk[1]) * dg;
      st[23] += bshare<7>(kk[1]) * dg;
      st[24] += bshare<8>(kk[1]) * dg;
      st[25] += bshare<9>(kk[1]) * dg;
      st[26] += bshare<10>(kk[1]) * dg;
      st[27] += bshare<11>(kk[1]) * dg;
      st[28] += bshare<12>(kk[1]) * dg;
      st[29] += bshare<13>(kk[1]) * dg;
      st[30] += bshare<14>(kk[1]) * dg;
      st[31] += bshare<15>(kk[1]) * dg;
      st[32] += bshare<0>(kk[2]) * dg;
      st[33] += bshare<1>(kk[2]) * dg;
      st[34] += bshare<2>(kk[2]) * dg;
      st[35] += bshare<3>(kk[2]) * dg;
      st[36] += bshare<4>(kk[2]) * dg;
      st[37] += bshare<5>(kk[2]) * dg;
      st[38] += bshare<6>(kk[2]) * dg;
      st[39] += bshare<7>(kk[2]) * dg;
      st[40] += bshare<8>(kk[2]) * dg;
      st[41] += bshare<9>(kk[2]) * dg;
      st[42] += bshare<10>(kk[2]) * dg;
      st[43] += bshare<11>(kk[2]) * dg;
      st[44] += bshare<12>(kk[2]) * dg;
      st[45] += bshare<13>(kk[2]) * dg;
      st[46] += bshare<14>(kk[2]) * dg;
      st[47] += bshare<15>(kk[2]) * dg;
      st[48] += bshare<0>(kk[3]) * dg;
      st[49] += bshare<1>(kk[3]) * dg;
      st[50] += bshare<2>(kk[3]) * dg;
      st[51] += bshare<3>(kk[3]) * dg;
      st[52] += bshare<4>(kk[3]) * dg;
      st[53] += bshare<5>(kk[3]) * dg;
      st[54] += bshare<6>(kk[3]) * dg;
      st[55] += bshare<7>(kk[3]) * dg;
      st[56] += bshare<8>(kk[3]) * dg;
      st[57] += bshare<9>(kk[3]) * dg;
      st[58] += bshare<10>(kk[3]) * dg;
      st[59] += bshare<11>(kk[3]) * dg;
      st[60] += bshare<12>(kk[3]) * dg;
      st[61] += bshare<13>(kk[3]) * dg;
      st[62] += bshare<14>(kk[3]) * dg;
      st[63] += bshare<15>(kk[3]) * dg;
    if ((t & 15) == 15) {
#pragma unroll
      for (u32 i = 0; i < 64; i++) st[i] *= gam;
      gam = 1.0f;
    }
#pragma unroll
    for (u32 c = 0; c < 4; c++) { qq[c] = qn[c]; kk[c] = kn[c]; }
    v = vn; e = en;
  }
#pragma unroll
  for (u32 i = 0; i < 64; i++) Sh[i * Q35_GHD] = st[i] * gam;
  if (bidy() == 0) {
    for (u32 ee = tid(); ee < 3 * Q35_GHD; ee += 64) {
      const u32 c = (ee / Q35_GHD) * Q35_GKD + h * Q35_GHD + (ee % Q35_GHD);
      const f32 o0 = conv_s[c], o1 = conv_s[Q35_GQKV + c], o2 = conv_s[2 * Q35_GQKV + c];
      auto at = [&](i32 idx) -> f32 { return idx >= 3 ? Y[(u64)(idx - 3) * Q35_GIN + c] : (idx == 0 ? o0 : idx == 1 ? o1 : o2); };
      const f32 n0 = at((i32)T), n1 = at((i32)T + 1), n2 = at((i32)T + 2);
      conv_s[c] = n0; conv_s[Q35_GQKV + c] = n1; conv_s[2 * Q35_GQKV + c] = n2;
    }
  }
}

#ifndef FA2_ALWAYS
#define FA2_ALWAYS 0
#endif
#ifndef FA2_RAW
#define FA2_RAW 1
#endif
#ifndef FA2_NOPF
#define FA2_NOPF 1
#endif
#ifndef FA2_GRP
#define FA2_GRP 4
#endif
// ======================================================================== flash attention v2 (prefill)
// grid (ceil(T/16), Q35_AKV), 128 threads = 4 waves; wave w = query head g*4+w on the same 16 queries,
// so each K/V tile (16 keys) is loaded once for the whole GQA group. Next tile prefetched in registers.
HD_KERNEL HD_BLOCK(128) void attn_fa2_b(const f32 *HD_RESTRICT Qr, const f32 *HD_RESTRICT Y, const f16 *HD_RESTRICT kc,
                                        const f16 *HD_RESTRICT vc, f16 *HD_RESTRICT A, u32 pos0, u32 T) {
  constexpr u32 BQ = 16, BK = 16, D = Q35_AHD, LDQ = D + 8, LDK = D + 8, LDV = BK + 8, LDP = BK + 8;
  HD_SHARED f16 Qs[4][BQ * LDQ];
  HD_SHARED f16 Ks[BK * LDK];
  HD_SHARED f16 VTs[D * LDV];
  HD_SHARED f16 Ps[4][16 * LDP];
  const u32 g = bidy(), t = tid(), w = t / 32, l = lane(), h = g * (Q35_AQ / Q35_AKV) + w;
  const u32 q0 = bid() * BQ;
  for (u32 e = l; e < BQ * D / 4; e += 32) {
    const u32 row = e / (D / 4), c = (e % (D / 4)) * 4;
    f32x4 v = {0, 0, 0, 0};
    if (q0 + row < T) v = *(const f32x4 *)(Qr + ((u64)(q0 + row) * Q35_AQ + h) * D + c);
    f16 *d = Qs[w] + row * LDQ + c;
    d[0] = (f16)(v.x * 0.0625f); d[1] = (f16)(v.y * 0.0625f); d[2] = (f16)(v.z * 0.0625f); d[3] = (f16)(v.w * 0.0625f);
  }
  v8f o[16];
#pragma unroll
  for (u32 i = 0; i < 16; i++) o[i] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
  f32 m[8], ls[8];
#pragma unroll
  for (u32 v = 0; v < 8; v++) { m[v] = -__builtin_inff(); ls[v] = 0; }
  const u32 qlast = (q0 + BQ < T ? q0 + BQ : T) - 1;
  const u32 nkeys = pos0 + qlast + 1;
  // loader mapping: key pair kp = t % 8, d chunk c = (t / 8) * 8 + it * 128
  const u32 kp = t % (BK / 2), cb = (t / (BK / 2)) * 8;
  v8h ra[2][2];   // prefetched K (next tile)
  // keys >= nkeys are clamped to nkeys-1 (finite data); their scores are masked to -inf, so p = 0 exactly
  const f16 *kbase = kc + g * D + cb, *vbase = vc + g * D + cb;
  auto kidx = [&](u32 k) -> u32 { return (k < nkeys ? k : nkeys - 1) * (Q35_AKV * D); };
  auto load = [&](u32 k0) {
    const u32 oa = kidx(k0 + 2 * kp), ob = kidx(k0 + 2 * kp + 1);
#pragma unroll
    for (u32 it = 0; it < 2; it++) {
      ra[it][0] = *(const v8h *)(kbase + oa + it * 128);
      ra[it][1] = *(const v8h *)(kbase + ob + it * 128);
    }
  };
  load(0);
  for (u32 k0 = 0; k0 < nkeys; k0 += BK) {
    v8h vv[2][2];
    if (FA2_NOPF) load(k0);
    {
      const u32 oa = kidx(k0 + 2 * kp), ob = kidx(k0 + 2 * kp + 1);
#pragma unroll
      for (u32 it = 0; it < 2; it++) {
        vv[it][0] = *(const v8h *)(vbase + oa + it * 128);
        vv[it][1] = *(const v8h *)(vbase + ob + it * 128);
      }
    }
    sync();
#pragma unroll
    for (u32 it = 0; it < 2; it++) {
      const u32 c = cb + it * 128;
      *(v8h *)(Ks + (2 * kp) * LDK + c) = ra[it][0];
      *(v8h *)(Ks + (2 * kp + 1) * LDK + c) = ra[it][1];
#pragma unroll
      for (u32 i = 0; i < 8; i++) {
        typedef f16 f16x2 __attribute__((ext_vector_type(2)));
        *(f16x2 *)(VTs + (c + i) * LDV + 2 * kp) = (f16x2){vv[it][0][i], vv[it][1][i]};
      }
    }
    sync();
    v8f sc = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (u32 d0 = 0; d0 < D; d0 += 16) {
      sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds16(Qs[w] + (l & 15) * LDQ + d0), lds16(Ks + (l & 15) * LDK + d0), sc);
      if ((d0 / 16) % FA2_GRP == FA2_GRP - 1) asm volatile("" ::: "memory");   // bound load hoisting (VGPR pressure)
    }
    if (!FA2_NOPF && k0 + BK < nkeys) load(k0 + BK);
    f32 al[8];
    bool chg = false;
#pragma unroll
    for (u32 v = 0; v < 8; v++) {
      const u32 row = 2 * v + (l >> 4);
      const u32 qpos = pos0 + q0 + row;
      f32 s0 = sc[v];
      if (k0 + (l & 15) > qpos) s0 = -__builtin_inff();
      f32 mx = s0;
      mx = __builtin_fmaxf(mx, shfl_xor(mx, 1)); mx = __builtin_fmaxf(mx, shfl_xor(mx, 2));
      mx = __builtin_fmaxf(mx, shfl_xor(mx, 4)); mx = __builtin_fmaxf(mx, shfl_xor(mx, 8));
      const f32 mn = __builtin_fmaxf(m[v], mx);
      chg |= mn != m[v];
      al[v] = exp_(m[v] - mn);
      const f32 p0 = exp_(s0 - mn);
      ls[v] = ls[v] * al[v] + p0;   // per-lane partial row sum, reduced over the 16 lanes at the end
      m[v] = mn;
      Ps[w][row * LDP + (l & 15)] = (f16)p0;
    }
    if (FA2_ALWAYS || __builtin_amdgcn_ballot_w32(chg)) {   // alpha == 1 exactly when no max changed: skipping is exact
#pragma unroll
      for (u32 v = 0; v < 8; v++)
#pragma unroll
        for (u32 dt = 0; dt < 16; dt++) o[dt][v] *= al[v];
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    const i32x8 pa = FA2_RAW ? ldsi8(Ps[w] + (l & 15) * LDP) : i32x8{};
    const v16h pah = FA2_RAW ? v16h{} : lds16(Ps[w] + (l & 15) * LDP);
#pragma unroll
    for (u32 dt = 0; dt < 16; dt++) {
      if (FA2_RAW) o[dt] = wmma_ii(pa, ldsi8(VTs + (dt * 16 + (l & 15)) * LDV), o[dt]);
      else o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pah, lds16(VTs + (dt * 16 + (l & 15)) * LDV), o[dt]);
      if (dt % FA2_GRP == FA2_GRP - 1) asm volatile("" ::: "memory");
    }
  }
#pragma unroll
  for (u32 v = 0; v < 8; v++) {
    const u32 row = 2 * v + (l >> 4), qi = q0 + row;
    if (qi >= T) continue;
    f32 rs = ls[v];
    rs += shfl_xor(rs, 1); rs += shfl_xor(rs, 2); rs += shfl_xor(rs, 4); rs += shfl_xor(rs, 8);
    const f32 il = 1.0f / rs;
#pragma unroll
    for (u32 dt = 0; dt < 16; dt++) {
      const u32 d = dt * 16 + (l & 15);
      const f32 gate = Y[(u64)qi * Q35_AIN + h * 512 + Q35_AHD + d];
      A[(u64)qi * (Q35_AQ * Q35_AHD) + h * Q35_AHD + d] = (f16)(o[dt][v] * il * sigmoid(gate));
    }
  }
}

// WMMA peak probe: 8 independent accumulator chains per wave, registers only
HD_KERNEL HD_BLOCK(256) void wmma_peak(f32 *Y, u32 iters) {
  const u32 l = lane();
  v16h a, b;
#pragma unroll
  for (u32 i = 0; i < 16; i++) { a[i] = (f16)(0.001f * (l + i)); b[i] = (f16)(0.002f * (l ^ i)); }
  v8f acc[8];
#pragma unroll
  for (u32 j = 0; j < 8; j++) acc[j] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
  for (u32 it = 0; it < iters; it++) {
#pragma unroll
    for (u32 j = 0; j < 8; j++) acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[j]);
  }
  f32 sum = 0;
#pragma unroll
  for (u32 j = 0; j < 8; j++) sum += acc[j][0];
  if (sum == 12345.0f) Y[0] = sum;
}

#ifndef SX
#define SX 0
#endif
#ifndef SCAN_PF
#define SCAN_PF 4
#endif
// scan10: like scan9 with NW waves per (head, 32 columns); wave w owns rows [R*w, R*w+R).
HD_KERNEL HD_BLOCK(128) void gdn_scan10_b(const f32 *HD_RESTRICT P, const f32 *HD_RESTRICT EQ, f32 *HD_RESTRICT S,
                                          f32 *HD_RESTRICT O, const f32 *HD_RESTRICT Y, f32 *HD_RESTRICT conv_s, u32 T) {
  HD_SHARED f32 part[2][4][2][32];
  const u32 h = bid(), w = tid() / 32, l = lane(), j = bidy() * 32 + l, r = l & 15, i0 = w * 32;
  f32 *Sh = S + (u64)h * Q35_GHD * Q35_GHD + (u64)i0 * Q35_GHD + j;
  f32 st[32];
#pragma unroll
  for (u32 i = 0; i < 32; i++) st[i] = Sh[i * Q35_GHD];
  f32 gam = 1.0f;
  auto ld = [&](u32 t, f32 *qq, f32 *kk, f32 &v, f32x4 &e) {
    const f32 *p = P + ((u64)t * Q35_GH + h) * 384;
#pragma unroll
    for (u32 c = 0; c < 2; c++) { qq[c] = p[i0 + c * 16 + r]; kk[c] = p[128 + i0 + c * 16 + r]; }
    v = p[256 + j];
    e = *(const f32x4 *)(EQ + ((u64)t * Q35_GH + h) * 4);
  };
  constexpr u32 PF = SCAN_PF;   // tokens in flight
  f32 bq[PF][2], bk[PF][2], bv[PF]; f32x4 be[PF];
#pragma unroll
  for (u32 u = 0; u < PF; u++) ld(u < T ? u : T - 1, bq[u], bk[u], bv[u], be[u]);
  for (u32 t0 = 0; t0 < T; t0 += PF)
#pragma unroll
  for (u32 u = 0; u < PF; u++) {
    const u32 t = t0 + u;
    if (t >= T) break;
    f32 qq[2], kk[2], v = bv[u]; f32x4 e = be[u];
    qq[0] = bq[u][0]; qq[1] = bq[u][1]; kk[0] = bk[u][0]; kk[1] = bk[u][1];
    { const u32 tn = t + PF < T ? t + PF : T - 1; ld(tn, bq[u], bk[u], bv[u], be[u]); }
    const f32 eg = e.x, beta = e.y, qk = e.z;
    f32 kv0 = 0, kv1 = 0, a0 = 0, a1 = 0;
    if (SX != 3) {
      kv0 += st[0] * bshare<0>(kk[0]); kv1 += st[1] * bshare<1>(kk[0]); a0 += st[0] * bshare<0>(qq[0]); a1 += st[1] * bshare<1>(qq[0]);
      kv0 += st[2] * bshare<2>(kk[0]); kv1 += st[3] * bshare<3>(kk[0]); a0 += st[2] * bshare<2>(qq[0]); a1 += st[3] * bshare<3>(qq[0]);
      kv0 += st[4] * bshare<4>(kk[0]); kv1 += st[5] * bshare<5>(kk[0]); a0 += st[4] * bshare<4>(qq[0]); a1 += st[5] * bshare<5>(qq[0]);
      kv0 += st[6] * bshare<6>(kk[0]); kv1 += st[7] * bshare<7>(kk[0]); a0 += st[6] * bshare<6>(qq[0]); a1 += st[7] * bshare<7>(qq[0]);
      kv0 += st[8] * bshare<8>(kk[0]); kv1 += st[9] * bshare<9>(kk[0]); a0 += st[8] * bshare<8>(qq[0]); a1 += st[9] * bshare<9>(qq[0]);
      kv0 += st[10] * bshare<10>(kk[0]); kv1 += st[11] * bshare<11>(kk[0]); a0 += st[10] * bshare<10>(qq[0]); a1 += st[11] * bshare<11>(qq[0]);
      kv0 += st[12] * bshare<12>(kk[0]); kv1 += st[13] * bshare<13>(kk[0]); a0 += st[12] * bshare<12>(qq[0]); a1 += st[13] * bshare<13>(qq[0]);
      kv0 += st[14] * bshare<14>(kk[0]); kv1 += st[15] * bshare<15>(kk[0]); a0 += st[14] * bshare<14>(qq[0]); a1 += st[15] * bshare<15>(qq[0]);
      kv0 += st[16] * bshare<0>(kk[1]); kv1 += st[17] * bshare<1>(kk[1]); a0 += st[16] * bshare<0>(qq[1]); a1 += st[17] * bshare<1>(qq[1]);
      kv0 += st[18] * bshare<2>(kk[1]); kv1 += st[19] * bshare<3>(kk[1]); a0 += st[18] * bshare<2>(qq[1]); a1 += st[19] * bshare<3>(qq[1]);
      kv0 += st[20] * bshare<4>(kk[1]); kv1 += st[21] * bshare<5>(kk[1]); a0 += st[20] * bshare<4>(qq[1]); a1 += st[21] * bshare<5>(qq[1]);
      kv0 += st[22] * bshare<6>(kk[1]); kv1 += st[23] * bshare<7>(kk[1]); a0 += st[22] * bshare<6>(qq[1]); a1 += st[23] * bshare<7>(qq[1]);
      kv0 += st[24] * bshare<8>(kk[1]); kv1 += st[25] * bshare<9>(kk[1]); a0 += st[24] * bshare<8>(qq[1]); a1 += st[25] * bshare<9>(qq[1]);
      kv0 += st[26] * bshare<10>(kk[1]); kv1 += st[27] * bshare<11>(kk[1]); a0 += st[26] * bshare<10>(qq[1]); a1 += st[27] * bshare<11>(qq[1]);
      kv0 += st[28] * bshare<12>(kk[1]); kv1 += st[29] * bshare<13>(kk[1]); a0 += st[28] * bshare<12>(qq[1]); a1 += st[29] * bshare<13>(qq[1]);
      kv0 += st[30] * bshare<14>(kk[1]); kv1 += st[31] * bshare<15>(kk[1]); a0 += st[30] * bshare<14>(qq[1]); a1 += st[31] * bshare<15>(qq[1]);
    }
    const u32 pb = t & 1;
    part[pb][w][0][l] = kv0 + kv1;
    part[pb][w][1][l] = a0 + a1;
    if (SX != 1) sync();
    f32 skv = part[pb][0][0][l], sa = part[pb][0][1][l];
#pragma unroll
    for (u32 ww = 1; ww < 4; ww++) { skv += part[pb][ww][0][l]; sa += part[pb][ww][1][l]; }
    const f32 kv = skv * gam, a = sa * gam;
    const f32 delta = (v - eg * kv) * beta;
    if (SX != 4 && w == 0) O[(u64)t * Q35_GZ + h * Q35_GHD + j] = (eg * a + qk * delta) * 0.08838834764831845f;
    gam *= eg;
    const f32 dg = delta / gam;
#pragma unroll
    for (u32 c = 0; c < 2; c++) asm volatile("" : "+v"(kk[c]));
    if (SX != 2) {
      st[0] += bshare<0>(kk[0]) * dg;
      st[1] += bshare<1>(kk[0]) * dg;
      st[2] += bshare<2>(kk[0]) * dg;
      st[3] += bshare<3>(kk[0]) * dg;
      st[4] += bshare<4>(kk[0]) * dg;
      st[5] += bshare<5>(kk[0]) * dg;
      st[6] += bshare<6>(kk[0]) * dg;
      st[7] += bshare<7>(kk[0]) * dg;
      st[8] += bshare<8>(kk[0]) * dg;
      st[9] += bshare<9>(kk[0]) * dg;
      st[10] += bshare<10>(kk[0]) * dg;
      st[11] += bshare<11>(kk[0]) * dg;
      st[12] += bshare<12>(kk[0]) * dg;
      st[13] += bshare<13>(kk[0]) * dg;
      st[14] += bshare<14>(kk[0]) * dg;
      st[15] += bshare<15>(kk[0]) * dg;
      st[16] += bshare<0>(kk[1]) * dg;
      st[17] += bshare<1>(kk[1]) * dg;
      st[18] += bshare<2>(kk[1]) * dg;
      st[19] += bshare<3>(kk[1]) * dg;
      st[20] += bshare<4>(kk[1]) * dg;
      st[21] += bshare<5>(kk[1]) * dg;
      st[22] += bshare<6>(kk[1]) * dg;
      st[23] += bshare<7>(kk[1]) * dg;
      st[24] += bshare<8>(kk[1]) * dg;
      st[25] += bshare<9>(kk[1]) * dg;
      st[26] += bshare<10>(kk[1]) * dg;
      st[27] += bshare<11>(kk[1]) * dg;
      st[28] += bshare<12>(kk[1]) * dg;
      st[29] += bshare<13>(kk[1]) * dg;
      st[30] += bshare<14>(kk[1]) * dg;
      st[31] += bshare<15>(kk[1]) * dg;
    }
    if ((t & 15) == 15) {
#pragma unroll
      for (u32 i = 0; i < 32; i++) st[i] *= gam;
      gam = 1.0f;
    }
  }
#pragma unroll
  for (u32 i = 0; i < 32; i++) Sh[i * Q35_GHD] = st[i] * gam;
  if (bidy() == 0) {
    for (u32 ee = tid(); ee < 3 * Q35_GHD; ee += 128) {
      const u32 c = (ee / Q35_GHD) * Q35_GKD + h * Q35_GHD + (ee % Q35_GHD);
      const f32 o0 = conv_s[c], o1 = conv_s[Q35_GQKV + c], o2 = conv_s[2 * Q35_GQKV + c];
      auto at = [&](i32 idx) -> f32 { return idx >= 3 ? Y[(u64)(idx - 3) * Q35_GIN + c] : (idx == 0 ? o0 : idx == 1 ? o1 : o2); };
      const f32 n0 = at((i32)T), n1 = at((i32)T + 1), n2 = at((i32)T + 2);
      conv_s[c] = n0; conv_s[Q35_GQKV + c] = n1; conv_s[2 * Q35_GQKV + c] = n2;
    }
  }
}

// gdn_scan11_b: NW waves per (head, 32 columns), q/k broadcast fused into v_fmac_f32_dpp row_share (one VALU op per MAC).
HD_KERNEL HD_BLOCK(64) void gdn_scan11_b(const f32 *HD_RESTRICT P, const f32 *HD_RESTRICT EQ, f32 *HD_RESTRICT S,
                                  f32 *HD_RESTRICT O, const f32 *HD_RESTRICT Y, f32 *HD_RESTRICT conv_s, u32 T) {
  HD_SHARED f32 part[2][2][2][32];
  const u32 h = bid(), w = tid() / 32, l = lane(), j = bidy() * 32 + l, r = l & 15, i0 = w * 64;
  f32 *Sh = S + (u64)h * Q35_GHD * Q35_GHD + (u64)i0 * Q35_GHD + j;
  f32 st[64];
#pragma unroll
  for (u32 i = 0; i < 64; i++) st[i] = Sh[i * Q35_GHD];
  f32 gam = 1.0f;
  auto ld = [&](u32 t, f32 *qq, f32 *kk, f32 &v, f32x4 &e) {
    const f32 *p = P + ((u64)t * Q35_GH + h) * 384;
#pragma unroll
    for (u32 c = 0; c < 4; c++) { qq[c] = p[i0 + c * 16 + r]; kk[c] = p[128 + i0 + c * 16 + r]; }
    v = p[256 + j];
    e = *(const f32x4 *)(EQ + ((u64)t * Q35_GH + h) * 4);
  };
  f32 qq[4], kk[4], v; f32x4 e;
  ld(0, qq, kk, v, e);
  for (u32 t = 0; t < T; t++) {
    f32 qn[4], kn[4], vn; f32x4 en;
    ld(t + 1 < T ? t + 1 : t, qn, kn, vn, en);
    const f32 eg = e.x, beta = e.y, qk = e.z;
    f32 kv0 = 0, kv1 = 0, a0 = 0, a1 = 0;
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[0])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[1])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[0])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[1]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[2])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[3])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[2])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[3]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[4])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[5])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[4])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[5]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[6])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[7])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[6])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[7]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[8])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[9])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[8])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[9]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[10])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[11])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[10])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[11]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[12])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[13])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[12])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[13]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[14])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[15])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[14])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[15]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[16])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[17])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[16])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[17]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[18])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[19])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[18])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[19]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[20])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[21])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[20])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[21]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[22])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[23])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[22])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[23]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[24])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[25])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[24])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[25]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[26])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[27])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[26])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[27]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[28])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[29])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[28])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[29]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[30])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[31])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[30])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[31]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[2]), "v"(st[32])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[2]), "v"(st[33])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[2]), "v"(st[32])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[2]), "v"(st[33]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[2]), "v"(st[34])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[2]), "v"(st[35])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[2]), "v"(st[34])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[2]), "v"(st[35]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[2]), "v"(st[36])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[2]), "v"(st[37])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[2]), "v"(st[36])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[2]), "v"(st[37]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[2]), "v"(st[38])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[2]), "v"(st[39])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[2]), "v"(st[38])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[2]), "v"(st[39]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[2]), "v"(st[40])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[2]), "v"(st[41])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[2]), "v"(st[40])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[2]), "v"(st[41]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[2]), "v"(st[42])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[2]), "v"(st[43])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[2]), "v"(st[42])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[2]), "v"(st[43]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[2]), "v"(st[44])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[2]), "v"(st[45])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[2]), "v"(st[44])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[2]), "v"(st[45]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[2]), "v"(st[46])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[2]), "v"(st[47])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[2]), "v"(st[46])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[2]), "v"(st[47]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[3]), "v"(st[48])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[3]), "v"(st[49])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[3]), "v"(st[48])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[3]), "v"(st[49]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[3]), "v"(st[50])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[3]), "v"(st[51])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[3]), "v"(st[50])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[3]), "v"(st[51]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[3]), "v"(st[52])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[3]), "v"(st[53])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[3]), "v"(st[52])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[3]), "v"(st[53]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[3]), "v"(st[54])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[3]), "v"(st[55])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[3]), "v"(st[54])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[3]), "v"(st[55]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[3]), "v"(st[56])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[3]), "v"(st[57])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[3]), "v"(st[56])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[3]), "v"(st[57]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[3]), "v"(st[58])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[3]), "v"(st[59])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[3]), "v"(st[58])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[3]), "v"(st[59]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[3]), "v"(st[60])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[3]), "v"(st[61])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[3]), "v"(st[60])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[3]), "v"(st[61]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[3]), "v"(st[62])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[3]), "v"(st[63])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[3]), "v"(st[62])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[3]), "v"(st[63]));
    const u32 pb = t & 1;
    part[pb][w][0][l] = kv0 + kv1;
    part[pb][w][1][l] = a0 + a1;
    sync();
    f32 skv = part[pb][0][0][l], sa = part[pb][0][1][l];
#pragma unroll
    for (u32 ww = 1; ww < 2; ww++) { skv += part[pb][ww][0][l]; sa += part[pb][ww][1][l]; }
    const f32 kv = skv * gam, a = sa * gam;
    const f32 delta = (v - eg * kv) * beta;
    if (w == 0) O[(u64)t * Q35_GZ + h * Q35_GHD + j] = (eg * a + qk * delta) * 0.08838834764831845f;
    gam *= eg;
    const f32 dg = delta / gam;
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(st[0]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(st[1]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(st[2]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(st[3]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(st[4]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(st[5]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(st[6]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(st[7]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(st[8]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(st[9]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(st[10]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(st[11]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(st[12]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(st[13]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(st[14]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(st[15]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(st[16]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(st[17]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(st[18]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(st[19]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(st[20]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(st[21]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(st[22]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(st[23]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(st[24]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(st[25]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(st[26]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(st[27]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(st[28]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(st[29]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(st[30]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(st[31]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(st[32]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(st[33]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(st[34]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(st[35]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(st[36]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(st[37]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(st[38]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(st[39]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(st[40]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(st[41]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(st[42]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(st[43]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(st[44]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(st[45]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(st[46]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(st[47]) : "v"(kk[2]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(st[48]) : "v"(kk[3]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(st[49]) : "v"(kk[3]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(st[50]) : "v"(kk[3]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(st[51]) : "v"(kk[3]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(st[52]) : "v"(kk[3]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(st[53]) : "v"(kk[3]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(st[54]) : "v"(kk[3]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(st[55]) : "v"(kk[3]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(st[56]) : "v"(kk[3]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(st[57]) : "v"(kk[3]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(st[58]) : "v"(kk[3]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(st[59]) : "v"(kk[3]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(st[60]) : "v"(kk[3]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(st[61]) : "v"(kk[3]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(st[62]) : "v"(kk[3]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(st[63]) : "v"(kk[3]), "v"(dg));
    if ((t & 15) == 15) {
#pragma unroll
      for (u32 i = 0; i < 64; i++) st[i] *= gam;
      gam = 1.0f;
    }
#pragma unroll
    for (u32 c = 0; c < 4; c++) { qq[c] = qn[c]; kk[c] = kn[c]; }
    v = vn; e = en;
  }
#pragma unroll
  for (u32 i = 0; i < 64; i++) Sh[i * Q35_GHD] = st[i] * gam;
  if (bidy() == 0) {
    for (u32 ee = tid(); ee < 3 * Q35_GHD; ee += 64) {
      const u32 c = (ee / Q35_GHD) * Q35_GKD + h * Q35_GHD + (ee % Q35_GHD);
      const f32 o0 = conv_s[c], o1 = conv_s[Q35_GQKV + c], o2 = conv_s[2 * Q35_GQKV + c];
      auto at = [&](i32 idx) -> f32 { return idx >= 3 ? Y[(u64)(idx - 3) * Q35_GIN + c] : (idx == 0 ? o0 : idx == 1 ? o1 : o2); };
      const f32 n0 = at((i32)T), n1 = at((i32)T + 1), n2 = at((i32)T + 2);
      conv_s[c] = n0; conv_s[Q35_GQKV + c] = n1; conv_s[2 * Q35_GQKV + c] = n2;
    }
  }
}

// gdn_scan12_b: NW waves per (head, 32 columns), q/k broadcast fused into v_fmac_f32_dpp row_share (one VALU op per MAC).
HD_KERNEL HD_BLOCK(128) void gdn_scan12_b(const f32 *HD_RESTRICT P, const f32 *HD_RESTRICT EQ, f32 *HD_RESTRICT S,
                                  f32 *HD_RESTRICT O, const f32 *HD_RESTRICT Y, f32 *HD_RESTRICT conv_s, u32 T) {
  HD_SHARED f32 part[2][4][2][32];
  const u32 h = bid(), w = tid() / 32, l = lane(), j = bidy() * 32 + l, r = l & 15, i0 = w * 32;
  f32 *Sh = S + (u64)h * Q35_GHD * Q35_GHD + (u64)i0 * Q35_GHD + j;
  f32 st[32];
#pragma unroll
  for (u32 i = 0; i < 32; i++) st[i] = Sh[i * Q35_GHD];
  f32 gam = 1.0f;
  auto ld = [&](u32 t, f32 *qq, f32 *kk, f32 &v, f32x4 &e) {
    const f32 *p = P + ((u64)t * Q35_GH + h) * 384;
#pragma unroll
    for (u32 c = 0; c < 2; c++) { qq[c] = p[i0 + c * 16 + r]; kk[c] = p[128 + i0 + c * 16 + r]; }
    v = p[256 + j];
    e = *(const f32x4 *)(EQ + ((u64)t * Q35_GH + h) * 4);
  };
  f32 qq[2], kk[2], v; f32x4 e;
  ld(0, qq, kk, v, e);
  for (u32 t = 0; t < T; t++) {
    f32 qn[2], kn[2], vn; f32x4 en;
    ld(t + 1 < T ? t + 1 : t, qn, kn, vn, en);
    const f32 eg = e.x, beta = e.y, qk = e.z;
    f32 kv0 = 0, kv1 = 0, a0 = 0, a1 = 0;
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[0])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[1])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[0])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[1]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[2])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[3])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[2])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[3]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[4])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[5])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[4])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[5]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[6])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[7])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[6])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[7]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[8])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[9])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[8])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[9]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[10])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[11])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[10])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[11]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[12])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[13])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[12])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[13]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[14])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[15])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[14])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[15]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[16])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[17])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[16])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[17]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[18])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[19])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[18])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[19]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[20])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[21])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[20])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[21]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[22])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[23])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[22])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[23]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[24])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[25])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[24])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[25]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[26])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[27])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[26])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[27]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[28])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[29])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[28])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[29]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[30])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[31])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[30])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[31]));
    const u32 pb = t & 1;
    part[pb][w][0][l] = kv0 + kv1;
    part[pb][w][1][l] = a0 + a1;
    sync();
    f32 skv = part[pb][0][0][l], sa = part[pb][0][1][l];
#pragma unroll
    for (u32 ww = 1; ww < 4; ww++) { skv += part[pb][ww][0][l]; sa += part[pb][ww][1][l]; }
    const f32 kv = skv * gam, a = sa * gam;
    const f32 delta = (v - eg * kv) * beta;
    if (w == 0) O[(u64)t * Q35_GZ + h * Q35_GHD + j] = (eg * a + qk * delta) * 0.08838834764831845f;
    gam *= eg;
    const f32 dg = delta / gam;
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(st[0]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(st[1]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(st[2]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(st[3]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(st[4]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(st[5]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(st[6]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(st[7]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(st[8]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(st[9]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(st[10]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(st[11]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(st[12]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(st[13]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(st[14]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(st[15]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(st[16]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(st[17]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(st[18]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(st[19]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(st[20]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(st[21]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(st[22]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(st[23]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(st[24]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(st[25]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(st[26]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(st[27]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(st[28]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(st[29]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(st[30]) : "v"(kk[1]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(st[31]) : "v"(kk[1]), "v"(dg));
    if ((t & 15) == 15) {
#pragma unroll
      for (u32 i = 0; i < 32; i++) st[i] *= gam;
      gam = 1.0f;
    }
#pragma unroll
    for (u32 c = 0; c < 2; c++) { qq[c] = qn[c]; kk[c] = kn[c]; }
    v = vn; e = en;
  }
#pragma unroll
  for (u32 i = 0; i < 32; i++) Sh[i * Q35_GHD] = st[i] * gam;
  if (bidy() == 0) {
    for (u32 ee = tid(); ee < 3 * Q35_GHD; ee += 128) {
      const u32 c = (ee / Q35_GHD) * Q35_GKD + h * Q35_GHD + (ee % Q35_GHD);
      const f32 o0 = conv_s[c], o1 = conv_s[Q35_GQKV + c], o2 = conv_s[2 * Q35_GQKV + c];
      auto at = [&](i32 idx) -> f32 { return idx >= 3 ? Y[(u64)(idx - 3) * Q35_GIN + c] : (idx == 0 ? o0 : idx == 1 ? o1 : o2); };
      const f32 n0 = at((i32)T), n1 = at((i32)T + 1), n2 = at((i32)T + 2);
      conv_s[c] = n0; conv_s[Q35_GQKV + c] = n1; conv_s[2 * Q35_GQKV + c] = n2;
    }
  }
}

// gdn_scan13_b: NW waves per (head, 32 columns), q/k broadcast fused into v_fmac_f32_dpp row_share (one VALU op per MAC).
HD_KERNEL HD_BLOCK(256) void gdn_scan13_b(const f32 *HD_RESTRICT P, const f32 *HD_RESTRICT EQ, f32 *HD_RESTRICT S,
                                  f32 *HD_RESTRICT O, const f32 *HD_RESTRICT Y, f32 *HD_RESTRICT conv_s, u32 T) {
  HD_SHARED f32 part[2][8][2][32];
  const u32 h = bid(), w = tid() / 32, l = lane(), j = bidy() * 32 + l, r = l & 15, i0 = w * 16;
  f32 *Sh = S + (u64)h * Q35_GHD * Q35_GHD + (u64)i0 * Q35_GHD + j;
  f32 st[16];
#pragma unroll
  for (u32 i = 0; i < 16; i++) st[i] = Sh[i * Q35_GHD];
  f32 gam = 1.0f;
  auto ld = [&](u32 t, f32 *qq, f32 *kk, f32 &v, f32x4 &e) {
    const f32 *p = P + ((u64)t * Q35_GH + h) * 384;
#pragma unroll
    for (u32 c = 0; c < 1; c++) { qq[c] = p[i0 + c * 16 + r]; kk[c] = p[128 + i0 + c * 16 + r]; }
    v = p[256 + j];
    e = *(const f32x4 *)(EQ + ((u64)t * Q35_GH + h) * 4);
  };
  f32 qq[1], kk[1], v; f32x4 e;
  ld(0, qq, kk, v, e);
  for (u32 t = 0; t < T; t++) {
    f32 qn[1], kn[1], vn; f32x4 en;
    ld(t + 1 < T ? t + 1 : t, qn, kn, vn, en);
    const f32 eg = e.x, beta = e.y, qk = e.z;
    f32 kv0 = 0, kv1 = 0, a0 = 0, a1 = 0;
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[0])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[1])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[0])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[1]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[2])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[3])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[2])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[3]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[4])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[5])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[4])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[5]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[6])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[7])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[6])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[7]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[8])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[9])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[8])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[9]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[10])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[11])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[10])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[11]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[12])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[13])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[12])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[13]));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[14])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[15])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[14])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[15]));
    const u32 pb = t & 1;
    part[pb][w][0][l] = kv0 + kv1;
    part[pb][w][1][l] = a0 + a1;
    sync();
    f32 skv = part[pb][0][0][l], sa = part[pb][0][1][l];
#pragma unroll
    for (u32 ww = 1; ww < 8; ww++) { skv += part[pb][ww][0][l]; sa += part[pb][ww][1][l]; }
    const f32 kv = skv * gam, a = sa * gam;
    const f32 delta = (v - eg * kv) * beta;
    if (w == 0) O[(u64)t * Q35_GZ + h * Q35_GHD + j] = (eg * a + qk * delta) * 0.08838834764831845f;
    gam *= eg;
    const f32 dg = delta / gam;
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(st[0]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(st[1]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(st[2]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(st[3]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(st[4]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(st[5]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(st[6]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(st[7]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(st[8]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(st[9]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(st[10]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(st[11]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(st[12]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(st[13]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(st[14]) : "v"(kk[0]), "v"(dg));
      asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(st[15]) : "v"(kk[0]), "v"(dg));
    if ((t & 15) == 15) {
#pragma unroll
      for (u32 i = 0; i < 16; i++) st[i] *= gam;
      gam = 1.0f;
    }
#pragma unroll
    for (u32 c = 0; c < 1; c++) { qq[c] = qn[c]; kk[c] = kn[c]; }
    v = vn; e = en;
  }
#pragma unroll
  for (u32 i = 0; i < 16; i++) Sh[i * Q35_GHD] = st[i] * gam;
  if (bidy() == 0) {
    for (u32 ee = tid(); ee < 3 * Q35_GHD; ee += 256) {
      const u32 c = (ee / Q35_GHD) * Q35_GKD + h * Q35_GHD + (ee % Q35_GHD);
      const f32 o0 = conv_s[c], o1 = conv_s[Q35_GQKV + c], o2 = conv_s[2 * Q35_GQKV + c];
      auto at = [&](i32 idx) -> f32 { return idx >= 3 ? Y[(u64)(idx - 3) * Q35_GIN + c] : (idx == 0 ? o0 : idx == 1 ? o1 : o2); };
      const f32 n0 = at((i32)T), n1 = at((i32)T + 1), n2 = at((i32)T + 2);
      conv_s[c] = n0; conv_s[Q35_GQKV + c] = n1; conv_s[2 * Q35_GQKV + c] = n2;
    }
  }
}

// ======================================================================== GDN scan14: pre8 fused into scan12
// grid (16 heads, 4 column groups), 128 threads = 4 waves; wave w owns state rows [32w, 32w+32) of 32 columns and
// computes conv+silu of q/k rows [32w, +32) (same lanes/reduction tree as gdn_pre8_b) plus v of its 32 columns.
// Token t+1 is preprocessed during token t; its norm partials ride on the existing per-token barrier.
// conv_s is NOT updated here (other column groups may still read it): gnorm8c_b does it afterwards.
HD_DEV f32 xrow(f32 x) {   // lane l gets lane l^16's value
  return __builtin_bit_cast(f32, __builtin_amdgcn_permlanex16(__builtin_bit_cast(i32, x), __builtin_bit_cast(i32, x), 0x76543210u, 0xfedcba98u, false, false));
}
HD_KERNEL HD_BLOCK(128) void gdn_scan14_b(const f32 *HD_RESTRICT Y, const f32 *HD_RESTRICT conv_w, const f32 *HD_RESTRICT conv_s,
                                          const f32 *HD_RESTRICT dt_bias, const f32 *HD_RESTRICT ssm_a, f32 *HD_RESTRICT S,
                                          f32 *HD_RESTRICT O, u32 T) {
  HD_SHARED f32 part[2][4][2][32];
  HD_SHARED f32 red[2][3][4];
  const u32 h = bid(), w = tid() / 32, l = lane(), j = bidy() * 32 + l, i0 = w * 32;
  f32 *Sh = S + (u64)h * Q35_GHD * Q35_GHD + (u64)i0 * Q35_GHD + j;
  f32 st[32];
#pragma unroll
  for (u32 i = 0; i < 32; i++) st[i] = Sh[i * Q35_GHD];
  const u32 cq = h * Q35_GHD + i0 + l, ck = Q35_GKD + cq, cv = 2 * Q35_GKD + h * Q35_GHD + j;
  const f32x4 wq = *(const f32x4 *)(conv_w + cq * 4), wk = *(const f32x4 *)(conv_w + ck * 4), wv = *(const f32x4 *)(conv_w + cv * 4);
  const f32 dtb = dt_bias[h], sa = ssm_a[h];
  // conv window: x[0..2] = inputs t-3..t-1 for the next token to preprocess
  f32 xq[3], xk[3], xv[3];
#pragma unroll
  for (u32 d = 0; d < 3; d++) { xq[d] = conv_s[d * Q35_GQKV + cq]; xk[d] = conv_s[d * Q35_GQKV + ck]; xv[d] = conv_s[d * Q35_GQKV + cv]; }
  auto ldy = [&](u32 t, f32 &yq, f32 &yk, f32 &yv, f32 &ya, f32 &yb) {
    const f32 *y = Y + (u64)t * Q35_GIN;
    yq = y[cq]; yk = y[ck]; yv = y[cv];
    ya = y[Q35_GQKV + Q35_GZ + Q35_GH + h]; yb = y[Q35_GQKV + Q35_GZ + h];
  };
  // stage: conv+silu for the token whose raw inputs are given; writes norm partials to red[pb]
  f32 rq, rk, rv;
  auto stage = [&](f32 yq, f32 yk, f32 yv, u32 pb) {
    rq = silu(wq.x * xq[0] + wq.y * xq[1] + wq.z * xq[2] + wq.w * yq);
    rk = silu(wk.x * xk[0] + wk.y * xk[1] + wk.z * xk[2] + wk.w * yk);
    rv = silu(wv.x * xv[0] + wv.y * xv[1] + wv.z * xv[2] + wv.w * yv);
    xq[0] = xq[1]; xq[1] = xq[2]; xq[2] = yq;
    xk[0] = xk[1]; xk[1] = xk[2]; xk[2] = yk;
    xv[0] = xv[1]; xv[1] = xv[2]; xv[2] = yv;
    const f32 a = wave_sum(rq * rq), b = wave_sum(rk * rk), c = wave_sum(rq * rk);
    if (l == 0) { red[pb][0][w] = a; red[pb][1][w] = b; red[pb][2][w] = c; }
  };
  // finish: after the barrier, normalized operands + gates for that token
  f32 qq[2], kk[2], v, eg, beta, qk;
  auto finish = [&](u32 pb, f32 ya, f32 yb, f32 *q2, f32 *k2, f32 &v_, f32 &eg_, f32 &beta_, f32 &qk_) {
    const f32 sq = red[pb][0][0] + red[pb][0][1] + red[pb][0][2] + red[pb][0][3];
    const f32 sk = red[pb][1][0] + red[pb][1][1] + red[pb][1][2] + red[pb][1][3];
    const f32 sqk = red[pb][2][0] + red[pb][2][1] + red[pb][2][2] + red[pb][2][3];
    const f32 nq = rsqrt_(sq + Q35_EPS), nk = rsqrt_(sk + Q35_EPS);
    const f32 qn = rq * nq, kn = rk * nk, qx = xrow(qn), kx = xrow(kn);
    q2[0] = l < 16 ? qn : qx; q2[1] = l < 16 ? qx : qn;
    k2[0] = l < 16 ? kn : kx; k2[1] = l < 16 ? kx : kn;
    v_ = rv;
    const f32 a = ya + dtb;
    const f32 sp = a > 20.0f ? a : __builtin_logf(1.0f + exp_(a));
    eg_ = exp_(sp * sa);
    beta_ = sigmoid(yb);
    qk_ = sqk * nq * nk;
  };
  f32 y0q, y0k, y0v, y0a, y0b, y1q, y1k, y1v, y1a, y1b;
  ldy(0, y0q, y0k, y0v, y0a, y0b);
  ldy(T > 1 ? 1 : 0, y1q, y1k, y1v, y1a, y1b);
  stage(y0q, y0k, y0v, 0);
  sync();
  finish(0, y0a, y0b, qq, kk, v, eg, beta, qk);
  f32 gam = 1.0f;
  for (u32 t = 0; t < T; t++) {
    // raw inputs for t+2 in flight; preprocess t+1 now
    f32 y2q, y2k, y2v, y2a, y2b;
    ldy(t + 2 < T ? t + 2 : T - 1, y2q, y2k, y2v, y2a, y2b);
    const u32 pn = (t + 1) & 1;
    if (t + 1 < T) stage(y1q, y1k, y1v, pn);
    f32 kv0 = 0, kv1 = 0, a0 = 0, a1 = 0;
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[0])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[1])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[0])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[1]));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[2])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[3])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[2])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[3]));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[4])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[5])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[4])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[5]));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[6])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[7])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[6])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[7]));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[8])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[9])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[8])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[9]));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[10])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[11])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[10])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[11]));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[12])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[13])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[12])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[13]));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[0]), "v"(st[14])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[0]), "v"(st[15])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[0]), "v"(st[14])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[0]), "v"(st[15]));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[16])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[17])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[16])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[17]));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[18])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[19])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[18])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[19]));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[20])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[21])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[20])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[21]));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[22])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[23])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[22])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[23]));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[24])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[25])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[24])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[25]));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[26])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[27])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[26])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[27]));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[28])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[29])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[28])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[29]));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(kv0) : "v"(kk[1]), "v"(st[30])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(kv1) : "v"(kk[1]), "v"(st[31])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(a0) : "v"(qq[1]), "v"(st[30])); asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(a1) : "v"(qq[1]), "v"(st[31]));
    const u32 pb = t & 1;
    part[pb][w][0][l] = kv0 + kv1;
    part[pb][w][1][l] = a0 + a1;
    sync();
    f32 skv = part[pb][0][0][l], sa_ = part[pb][0][1][l];
#pragma unroll
    for (u32 ww = 1; ww < 4; ww++) { skv += part[pb][ww][0][l]; sa_ += part[pb][ww][1][l]; }
    const f32 kvv = skv * gam, av = sa_ * gam;
    const f32 delta = (v - eg * kvv) * beta;
    if (w == 0) O[(u64)t * Q35_GZ + h * Q35_GHD + j] = (eg * av + qk * delta) * 0.08838834764831845f;
    gam *= eg;
    const f32 dg = delta / gam;
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(st[0]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(st[1]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(st[2]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(st[3]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(st[4]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(st[5]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(st[6]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(st[7]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(st[8]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(st[9]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(st[10]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(st[11]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(st[12]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(st[13]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(st[14]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(st[15]) : "v"(kk[0]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:0 row_mask:0xf bank_mask:0xf" : "+v"(st[16]) : "v"(kk[1]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:1 row_mask:0xf bank_mask:0xf" : "+v"(st[17]) : "v"(kk[1]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:2 row_mask:0xf bank_mask:0xf" : "+v"(st[18]) : "v"(kk[1]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:3 row_mask:0xf bank_mask:0xf" : "+v"(st[19]) : "v"(kk[1]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:4 row_mask:0xf bank_mask:0xf" : "+v"(st[20]) : "v"(kk[1]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:5 row_mask:0xf bank_mask:0xf" : "+v"(st[21]) : "v"(kk[1]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:6 row_mask:0xf bank_mask:0xf" : "+v"(st[22]) : "v"(kk[1]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:7 row_mask:0xf bank_mask:0xf" : "+v"(st[23]) : "v"(kk[1]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:8 row_mask:0xf bank_mask:0xf" : "+v"(st[24]) : "v"(kk[1]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:9 row_mask:0xf bank_mask:0xf" : "+v"(st[25]) : "v"(kk[1]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:10 row_mask:0xf bank_mask:0xf" : "+v"(st[26]) : "v"(kk[1]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:11 row_mask:0xf bank_mask:0xf" : "+v"(st[27]) : "v"(kk[1]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:12 row_mask:0xf bank_mask:0xf" : "+v"(st[28]) : "v"(kk[1]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:13 row_mask:0xf bank_mask:0xf" : "+v"(st[29]) : "v"(kk[1]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:14 row_mask:0xf bank_mask:0xf" : "+v"(st[30]) : "v"(kk[1]), "v"(dg));
    asm("v_fmac_f32_dpp %0, %1, %2 row_share:15 row_mask:0xf bank_mask:0xf" : "+v"(st[31]) : "v"(kk[1]), "v"(dg));
    if ((t & 15) == 15) {
#pragma unroll
      for (u32 i = 0; i < 32; i++) st[i] *= gam;
      gam = 1.0f;
    }
    if (t + 1 < T) finish(pn, y1a, y1b, qq, kk, v, eg, beta, qk);
    y1q = y2q; y1k = y2k; y1v = y2v; y1a = y2a; y1b = y2b;
  }
#pragma unroll
  for (u32 i = 0; i < 32; i++) Sh[i * Q35_GHD] = st[i] * gam;
}

// gnorm8c: gnorm8 + conv state update (after the scan), grid (ceil(T/8), 16), 128 threads
HD_KERNEL HD_BLOCK(128) void gnorm8c_b(const f32 *HD_RESTRICT O, const f32 *HD_RESTRICT Y, const f32 *HD_RESTRICT w, f16 *HD_RESTRICT A,
                                       f32 *HD_RESTRICT conv_s, u32 T) {
  HD_SHARED f32 red[8][4];
  const u32 t0 = bid() * 8, h = bidy(), j = tid(), wv = j / 32, l = lane();
  if (bid() == 0) {
    for (u32 ee = j; ee < 3 * Q35_GHD; ee += 128) {
      const u32 c = (ee / Q35_GHD) * Q35_GKD + h * Q35_GHD + (ee % Q35_GHD);
      const f32 o0 = conv_s[c], o1 = conv_s[Q35_GQKV + c], o2 = conv_s[2 * Q35_GQKV + c];
      auto at = [&](i32 idx) -> f32 { return idx >= 3 ? Y[(u64)(idx - 3) * Q35_GIN + c] : (idx == 0 ? o0 : idx == 1 ? o1 : o2); };
      const f32 n0 = at((i32)T), n1 = at((i32)T + 1), n2 = at((i32)T + 2);
      conv_s[c] = n0; conv_s[Q35_GQKV + c] = n1; conv_s[2 * Q35_GQKV + c] = n2;
    }
  }
  f32 o[8], z[8];
#pragma unroll
  for (u32 s_ = 0; s_ < 8; s_++) {
    const u32 t = t0 + s_ < T ? t0 + s_ : T - 1;
    o[s_] = O[(u64)t * Q35_GZ + h * Q35_GHD + j];
    z[s_] = Y[(u64)t * Q35_GIN + Q35_GQKV + h * Q35_GHD + j];
  }
#pragma unroll
  for (u32 s_ = 0; s_ < 8; s_++) { const f32 a = wave_sum(o[s_] * o[s_]); if (l == 0) red[s_][wv] = a; }
  sync();
  const f32 ww = w[j];
#pragma unroll
  for (u32 s_ = 0; s_ < 8; s_++) {
    if (t0 + s_ >= T) break;
    const f32 r = rsqrt_((red[s_][0] + red[s_][1] + red[s_][2] + red[s_][3]) * (1.0f / Q35_GHD) + Q35_EPS);
    A[(u64)(t0 + s_) * Q35_GZ + h * Q35_GHD + j] = (f16)(o[s_] * r * ww * silu(z[s_]));
  }
}
