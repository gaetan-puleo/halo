// Inkling-2-Mini decode kernels (one token). Correctness-first v1.
#include "../kernels/halo_dev.h"
#include "ink.h"

typedef u16 bf16;
typedef u32 u32x2 __attribute__((ext_vector_type(2)));

HD_DEV f32 bf(u16 v) { return __builtin_bit_cast(f32, (u32)v << 16); }
HD_DEV f32 shfl_xor(f32 v, u32 m) {
  return __builtin_bit_cast(f32, __builtin_amdgcn_ds_bpermute((i32)((lane() ^ m) << 2), __builtin_bit_cast(i32, v)));
}
HD_DEV f32 wave_sum(f32 v) { for (u32 o = 16; o; o >>= 1) v += shfl_xor(v, o); return v; }
HD_DEV f32 wave_max(f32 v) { for (u32 o = 16; o; o >>= 1) v = __builtin_fmaxf(v, shfl_xor(v, o)); return v; }
HD_DEV f32 exp_(f32 x) { return __builtin_expf(x); }
HD_DEV f32 sigmoid(f32 x) { return 1.0f / (1.0f + exp_(-x)); }
HD_DEV f32 tanh_(f32 x) {   // no device libm: exp form, odd polynomial near 0 (avoids 1 - t cancellation)
  const f32 ax = __builtin_fabsf(x);
  if (ax < 0.0625f) { const f32 x2 = x * x; return x * (1.0f + x2 * (-1.0f / 3.0f + x2 * (2.0f / 15.0f + x2 * (-17.0f / 315.0f)))); }
  const f32 t = exp_(-2.0f * ax);
  const f32 r = (1.0f - t) / (1.0f + t);
  return x < 0 ? -r : r;
}

// block-wide sum (256 threads = 8 waves), result in all threads
HD_DEV f32 block_sum256(f32 v, f32 *red) {
  v = wave_sum(v);
  const u32 w = tid() / 32;
  sync();
  if (lane() == 0) red[w] = v;
  sync();
  f32 s = 0;
  for (u32 i = 0; i < 8; i++) s += red[i];
  return s;
}
HD_DEV f32 block_sum128(f32 v, f32 *red) {
  v = wave_sum(v);
  const u32 w = tid() / 32;
  sync();
  if (lane() == 0) red[w] = v;
  sync();
  return red[0] + red[1] + red[2] + red[3];
}

// ---------------------------------------------------------------- embedding: rms_norm(row) * w
HD_KERNEL HD_BLOCK(256) void k_embed(const bf16 *emb, const f32 *w, const u32 *tok, f32 *out) {
  HD_SHARED f32 red[8];
  const u32 t = tid();
  const bf16 *row = emb + (u64)tok[0] * INK_D;
  f32 x[9], ss = 0;
  for (u32 i = 0; i < 9; i++) { x[i] = bf(row[t + i * 256]); ss += x[i] * x[i]; }
  const f32 s = block_sum256(ss, red);
  const f32 sc = 1.0f / __builtin_sqrtf(s / INK_D + INK_EPS);
  for (u32 i = 0; i < 9; i++) out[t + i * 256] = (x[i] * sc) * w[t + i * 256];
}

// ---------------------------------------------------------------- rms_norm(x) * w
HD_KERNEL HD_BLOCK(256) void k_rmsnorm(const f32 *x, const f32 *w, f32 *y) {
  HD_SHARED f32 red[8];
  const u32 t = tid();
  f32 v[9], ss = 0;
  for (u32 i = 0; i < 9; i++) { v[i] = x[t + i * 256]; ss += v[i] * v[i]; }
  const f32 s = block_sum256(ss, red);
  const f32 sc = 1.0f / __builtin_sqrtf(s / INK_D + INK_EPS);
  for (u32 i = 0; i < 9; i++) y[t + i * 256] = (v[i] * sc) * w[t + i * 256];
}

// sum of the 8 per-wave partials in the association the reference build used (high to low)
HD_DEV f32 sum8r(const f32 *r) {
#pragma clang fp reassociate(off)
  return ((((((r[7] + r[6]) + r[5]) + r[4]) + r[3]) + r[2]) + r[1]) + r[0];
}
// ---------------------------------------------------------------- depth mix
// states (ns <= 7) in order [b_{n-1}, ..., b_0, cur]; queries [nq][D]; out [nq][D]
struct mix_args { const f32 *s[7]; const f32 *query; f32 *out; u32 ns, nq; };
HD_KERNEL HD_BLOCK(256) void k_mix(mix_args a) {
  // same accumulation order as the serial version (thread 9 elems -> wave tree -> 8 waves), all reductions at once
  HD_SHARED f32 red[28][8];
  HD_SHARED f32 p[4][7];
  const u32 t = tid(), w = t / 32, l = lane();
  for (u32 s = 0; s < 7; s++) if (s < a.ns) {
    const f32 v0 = a.s[s][t];
    f32 ss = v0 * v0;
    for (u32 i = 1; i < 9; i++) { const f32 v = a.s[s][t + i * 256]; ss = __builtin_fmaf(v, v, ss); }
    ss = wave_sum(ss);
    if (l == 0) red[s][w] = ss;
  }
  sync();
  f32 sc[7];
  for (u32 s = 0; s < 7; s++) {
    const f32 tot = sum8r(red[s]);
    sc[s] = 1.0f / __builtin_sqrtf(tot / INK_D + INK_EPS);
  }
  sync();
  for (u32 q = 0; q < 4; q++) if (q < a.nq)
    for (u32 s = 0; s < 7; s++) if (s < a.ns) {
      // explicit fma chain: element 0 rounded, then one fma per element (what the reference build did)
      f32 d = (a.s[s][t] * sc[s]) * a.query[q * INK_D + t];
      for (u32 i = 1; i < 9; i++) d = __builtin_fmaf(a.s[s][t + i * 256] * sc[s], a.query[q * INK_D + t + i * 256], d);
      d = wave_sum(d);
      if (l == 0) red[q * 7 + s][w] = d;
    }
  sync();
  if (t < a.nq) {
    const f32 scale = 1.0f / __builtin_sqrtf((f32)INK_D);
    f32 pv[7];
    f32 m = -3.0e38f;
    for (u32 s = 0; s < 7; s++) if (s < a.ns) {
      const f32 tot = sum8r(red[t * 7 + s]);
      pv[s] = tot;
      m = __builtin_fmaxf(m, tot * scale);
    }
    f32 sum = 0;
    for (u32 s = 0; s < 7; s++) if (s < a.ns) { const f32 e = exp_(pv[s] * scale - m); pv[s] = e; sum += e; }
    const f32 inv = 1.0f / sum;
    for (u32 s = 0; s < 7; s++) if (s < a.ns) p[t][s] = pv[s] * inv;
  }
  sync();
  for (u32 q = 0; q < 4; q++) if (q < a.nq)
    for (u32 i = 0; i < 9; i++) {
      f32 o = (sc[0] * p[q][0]) * a.s[0][t + i * 256];   // association of the reference build
      for (u32 s = 1; s < 7; s++) if (s < a.ns) o = __builtin_fmaf(sc[s] * p[q][s], a.s[s][t + i * 256], o);
      a.out[q * INK_D + t + i * 256] = o;
    }
}

// ---------------------------------------------------------------- loop controller
// out = cur - forget*cur + gain*msg; gate = down . [norm(cur); norm(msg)], gain/forget = tanh(W . gate)
HD_KERNEL HD_BLOCK(256) void k_control(const f32 *cur, const f32 *msg, const bf16 *down, const bf16 *gain, const bf16 *forget, f32 *out) {
  HD_SHARED f32 red[8];
  HD_SHARED f32 g[2 * INK_D];
  HD_SHARED f32 h[INK_RANK];
  const u32 t = tid(), w = t / 32, l = lane();
  f32 c[9], m[9], s1 = 0, s2 = 0;
  for (u32 i = 0; i < 9; i++) { c[i] = cur[t + i * 256]; m[i] = msg[t + i * 256]; s1 += c[i] * c[i]; s2 += m[i] * m[i]; }
  const f32 r1 = 1.0f / __builtin_sqrtf(block_sum256(s1, red) / INK_D + INK_EPS);
  const f32 r2 = 1.0f / __builtin_sqrtf(block_sum256(s2, red) / INK_D + INK_EPS);
  for (u32 i = 0; i < 9; i++) { g[t + i * 256] = c[i] * r1; g[INK_D + t + i * 256] = m[i] * r2; }
  sync();
  for (u32 r = w; r < INK_RANK; r += 8) {
    const bf16 *row = down + (u64)r * 2 * INK_D;
    f32 acc = 0;
    for (u32 k = l; k < 2 * INK_D; k += 32) acc += bf(row[k]) * g[k];
    acc = wave_sum(acc);
    if (l == 0) h[r] = acc;
  }
  sync();
  for (u32 i = 0; i < 9; i++) {
    const u32 n = t + i * 256;
    f32 a = 0, b = 0;
    for (u32 k = 0; k < INK_RANK; k++) { a += bf(gain[(u64)n * INK_RANK + k]) * h[k]; b += bf(forget[(u64)n * INK_RANK + k]) * h[k]; }
    const f32 ga = tanh_(a), fo = tanh_(b);
    out[n] = (c[i] - fo * c[i]) + ga * m[i];
  }
}

// split controller: k_ctl_h (grid 8, one down row per wave) then k_ctl_o (grid 9, one output per thread).
// Every float op is explicit (fma chains, rcp/rsq/sqrt, summation order) and reproduces bit for bit what the
// single-workgroup k_control compiled to, so the split does not move a single ulp.
HD_DEV f32 sum8f(const f32 *r) {
#pragma clang fp reassociate(off)
  return ((((((r[0] + r[1]) + r[2]) + r[3]) + r[4]) + r[5]) + r[6]) + r[7];
}
HD_DEV f32 tanh_ctl(f32 x) {
  const f32 ax = __builtin_fabsf(x);
  if (ax < 0.0625f) {
    const f32 x2 = x * x;
    f32 p = __builtin_fmaf(-17.0f / 315.0f, x2, 2.0f / 15.0f);
    p = __builtin_fmaf(p, x2, -1.0f / 3.0f);
    return __builtin_fmaf(p * x2, x, x);
  }
  const f32 t = exp_(ax * -2.0f);
  const f32 r = __builtin_fmaf(t, __builtin_amdgcn_rcpf(-1.0f - t), __builtin_amdgcn_rcpf(1.0f + t));
  return x < 0 ? -r : r;
}
HD_KERNEL HD_BLOCK(256) void k_ctl_h(const f32 *cur, const f32 *msg, const bf16 *down, f32 *h) {
  HD_SHARED f32 red[2][8];
  HD_SHARED f32 g[2 * INK_D];
  const u32 t = tid(), w = t / 32, l = lane();
  f32 c[9], m[9];
  for (u32 i = 0; i < 9; i++) { c[i] = cur[t + i * 256]; m[i] = msg[t + i * 256]; }
  f32 s1 = c[0] * c[0], s2 = m[0] * m[0];
  for (u32 i = 1; i < 9; i++) { s1 = __builtin_fmaf(c[i], c[i], s1); s2 = __builtin_fmaf(m[i], m[i], s2); }
  s1 = wave_sum(s1); s2 = wave_sum(s2);
  if (l == 0) { red[0][w] = s1; red[1][w] = s2; }
  sync();
  f32 sq = __builtin_amdgcn_sqrtf(__builtin_fmaf(sum8f(red[0]), 1.0f / INK_D, INK_EPS));
  asm("" : "+v"(sq));   // opaque: keep v_sqrt + v_rcp (the reference), do not let it fold into v_rsq
  const f32 r1 = __builtin_amdgcn_rcpf(sq);
  const f32 r2 = __builtin_amdgcn_rsqf(__builtin_fmaf(sum8f(red[1]), 1.0f / INK_D, INK_EPS));
  for (u32 i = 0; i < 9; i++) { g[t + i * 256] = c[i] * r1; g[INK_D + t + i * 256] = m[i] * r2; }
  sync();
  const u32 r = bid() * 8 + w;
  const bf16 *row = down + (u64)r * 2 * INK_D;
  f32 acc = 0;
  for (u32 k0 = 0; k0 < 2 * INK_D / 32; k0 += 16) {   // 16 loads issued together, same ascending chain
    u16 wv[16]; f32 gv[16];
    for (u32 i = 0; i < 16; i++) { wv[i] = row[l + (k0 + i) * 32]; gv[i] = g[l + (k0 + i) * 32]; }
    for (u32 i = 0; i < 16; i++) acc = __builtin_fmaf(bf(wv[i]), gv[i], acc);
  }
  acc = wave_sum(acc);
  if (l == 0) h[r] = acc;
}
HD_KERNEL HD_BLOCK(256) void k_ctl_o(const f32 *cur, const f32 *msg, const bf16 *gain, const bf16 *forget, const f32 *h, f32 *out) {
  HD_SHARED f32 hs[INK_RANK];
  const u32 t = tid(), n = bid() * 256 + t;
  if (t < INK_RANK) hs[t] = h[t];
  sync();
  // gain chain: the order the reference build's reassociation produced (forget chain is plain ascending)
  static constexpr u8 go[INK_RANK] = { 15, 7, 23, 31, 39, 47, 55, 63, 11, 3, 19, 27, 35, 43, 51, 59, 13, 5, 21, 29, 37, 45, 53, 61,
    9, 1, 17, 25, 33, 41, 49, 57, 14, 6, 22, 30, 38, 46, 54, 62, 10, 2, 18, 26, 34, 42, 50, 58, 12, 4, 20, 28, 36, 44, 52, 60,
    8, 0, 16, 24, 32, 40, 48, 56 };
  u16 gw[INK_RANK], fw[INK_RANK]; f32 hv[INK_RANK];   // whole rows loaded up front (8 x 16-byte loads each)
  for (u32 i = 0; i < INK_RANK / 8; i++) {
    const u32x4 gg = *(const u32x4 *)(gain + (u64)n * INK_RANK + i * 8), ff = *(const u32x4 *)(forget + (u64)n * INK_RANK + i * 8);
    const u32 gs[4] = { gg.x, gg.y, gg.z, gg.w }, fs[4] = { ff.x, ff.y, ff.z, ff.w };
    for (u32 j = 0; j < 4; j++) { gw[i * 8 + 2 * j] = (u16)gs[j]; gw[i * 8 + 2 * j + 1] = (u16)(gs[j] >> 16);
                                  fw[i * 8 + 2 * j] = (u16)fs[j]; fw[i * 8 + 2 * j + 1] = (u16)(fs[j] >> 16); }
  }
  for (u32 k = 0; k < INK_RANK; k++) hv[k] = hs[k];
  f32 a = 0, b = 0;
  for (u32 k = 0; k < INK_RANK; k++) {
    a = __builtin_fmaf(bf(gw[go[k]]), hv[go[k]], a);
    b = __builtin_fmaf(bf(fw[k]), hv[k], b);
  }
  const f32 ga = tanh_ctl(a), fo = tanh_ctl(b);
  const f32 c = cur[n], m = msg[n];
  out[n] = __builtin_fmaf(-c, fo, __builtin_fmaf(ga, m, c));
}

// ---------------------------------------------------------------- BF16 matvec: y[n] = sum_k W[n][k] x[k]; grid ceil(N/8), wave per row
HD_KERNEL HD_BLOCK(256) void k_mv_bf16(const bf16 *W, const f32 *x, f32 *y, u32 N, u32 K) {
  const u32 n = bid() * 8 + tid() / 32, l = lane();
  if (n >= N) return;
  const bf16 *row = W + (u64)n * K;
  f32 acc = 0;
  for (u32 k = l * 8; k < K; k += 256) {
    const u32x4 v = *(const u32x4 *)(row + k);
    const f32x4 x0 = *(const f32x4 *)(x + k), x1 = *(const f32x4 *)(x + k + 4);
    acc += __builtin_bit_cast(f32, v.x << 16) * x0.x; acc += __builtin_bit_cast(f32, v.x & 0xffff0000u) * x0.y;
    acc += __builtin_bit_cast(f32, v.y << 16) * x0.z; acc += __builtin_bit_cast(f32, v.y & 0xffff0000u) * x0.w;
    acc += __builtin_bit_cast(f32, v.z << 16) * x1.x; acc += __builtin_bit_cast(f32, v.z & 0xffff0000u) * x1.y;
    acc += __builtin_bit_cast(f32, v.w << 16) * x1.z; acc += __builtin_bit_cast(f32, v.w & 0xffff0000u) * x1.w;
  }
  acc = wave_sum(acc);
  if (l == 0) y[n] = acc;
}
// F32 matvec (router)
HD_KERNEL HD_BLOCK(256) void k_mv_f32(const f32 *W, const f32 *x, f32 *y, u32 N, u32 K) {
  const u32 n = bid() * 8 + tid() / 32, l = lane();
  if (n >= N) return;
  const f32 *row = W + (u64)n * K;
  // all loads first (the serial chain was latency-bound on one DRAM load per step), then the same ascending fma chain
  f32 wv[INK_D / 32], xv[INK_D / 32];
  for (u32 i = 0; i < INK_D / 32; i++) { wv[i] = row[l + i * 32]; xv[i] = x[l + i * 32]; }
  f32 acc = 0;
  for (u32 i = 0; i < INK_D / 32; i++) acc = __builtin_fmaf(xv[i], wv[i], acc);
  acc = wave_sum(acc);
  if (l == 0) y[n] = acc;
}

// ---------------------------------------------------------------- short causal conv with residual
// st: [C][3] past inputs (oldest first); dyn: [nh][4] taps (lag-major per head) or null
HD_KERNEL HD_BLOCK(256) void k_conv(const f32 *cur, const f32 *w, const f32 *dyn, f32 *st, f32 *out, u32 C, u32 nh, const f32 *res) {
  const u32 c = bid() * 256 + tid();
  if (c >= C) return;
  const f32 x0 = st[c * 3 + 0], x1 = st[c * 3 + 1], x2 = st[c * 3 + 2], x3 = cur[c];
  f32 o = 0;
  o += x0 * w[c * 4 + 0]; o += x1 * w[c * 4 + 1]; o += x2 * w[c * 4 + 2]; o += x3 * w[c * 4 + 3];
  f32 n = 5.0f;
  if (dyn) {
    const u32 h = c / (C / nh);
    o += x3 * dyn[h * 4 + 0]; o += x2 * dyn[h * 4 + 1]; o += x1 * dyn[h * 4 + 2]; o += x0 * dyn[h * 4 + 3];
    n = 9.0f;
  }
  f32 r = (x3 + o) * (1.0f / __builtin_sqrtf(n));
  if (res) { f32 rv = res[c]; asm("" : "+v"(r)); r = rv + r; }   // fused residual add (opaque: the conv value is rounded first)
  out[c] = r;
  st[c * 3 + 0] = x1; st[c * 3 + 1] = x2; st[c * 3 + 2] = x3;
}

// ---------------------------------------------------------------- attention prep: grid 24 (q heads), 128 threads
// Q clip (+tau), K clip, V rms -> f16 cache at pos; R clip (+tau); table[h][e] = relbias[e].R[h] (e < EXT), 0 (e = EXT); minus sink
struct prep_args {
  const f32 *Q, *K, *V, *R, *sink, *qclip, *relclip, *relbias;
  f32 *qo, *table; f16 *kc, *vc; u32 pos, full, msk;   // cache row of position p: p & msk (ring for sliding-window slots)
};
HD_KERNEL HD_BLOCK(128) void k_prep(prep_args a) {
  HD_SHARED f32 red[4];
  HD_SHARED f32 r[INK_NREL];
  const u32 h = bid(), d = tid();
  f32 tau = 1.0f;
  if (a.full) {
    f32 tt = (f32)a.pos * 1.0f + 1.0f;
    tt = tt * (1.0f / INK_LOGSF);
    tt = __builtin_fmaxf(tt, 1.0f);
    tau = __builtin_logf(tt) * INK_LOGA + 1.0f;
  }
  {
    const f32 q = a.Q[h * INK_HD + d] * a.qclip[h * INK_HD + d];
    const f32 n = __builtin_sqrtf(block_sum128(q * q, red));
    f32 v = q * (1.0f / __builtin_fmaxf(n, INK_QK_CLIP)) * INK_QK_CLIP;
    if (a.full) v *= tau;
    a.qo[h * INK_HD + d] = v;
  }
  if (h < INK_NKV) {
    const f32 k = a.K[h * INK_HD + d];
    const f32 n = __builtin_sqrtf(block_sum128(k * k, red));
    a.kc[(u64)(a.pos & a.msk) * INK_KVD + h * INK_HD + d] = (f16)(k * (1.0f / __builtin_fmaxf(n, INK_QK_CLIP)) * INK_QK_CLIP);
    const f32 v = a.V[h * INK_HD + d];
    const f32 s = block_sum128(v * v, red);
    a.vc[(u64)(a.pos & a.msk) * INK_KVD + h * INK_HD + d] = (f16)(v * (1.0f / __builtin_sqrtf(s / INK_HD + INK_EPS)));
  }
  {
    const f32 rv = d < INK_NREL ? a.R[h * INK_NREL + d] * a.relclip[h * INK_NREL + d] : 0.0f;
    const f32 n = __builtin_sqrtf(block_sum128(rv * rv, red));
    if (d < INK_NREL) {
      f32 v = rv * (1.0f / __builtin_fmaxf(n, INK_REL_CLIP)) * INK_REL_CLIP;
      if (a.full) v *= tau;
      r[d] = v;
    }
  }
  sync();
  const f32 sk = a.sink[h];
  for (u32 e = d; e <= INK_EXT; e += 128) {
    f32 v = 0;
    if (e < INK_EXT) for (u32 i = 0; i < INK_NREL; i++) v += a.relbias[e * INK_NREL + i] * r[i];
    a.table[h * (INK_EXT + 1) + e] = v - sk;
  }
}

// ---------------------------------------------------------------- attention (decode): grid 24 heads, 256 threads
struct attn_args { const f32 *q, *table; const f16 *kc, *vc; f32 *out; u32 pos, swa; const f32 *G; };   // G: fused output gate
HD_DEV void attn_body(const attn_args &a, u32 h) {
  HD_SHARED f32 s[INK_ATTN_LDS];
  HD_SHARED f32 qs[INK_HD];
  HD_SHARED f32 red[8];
  HD_SHARED f32 part[2][INK_HD];
  const u32 t = tid(), g = h / (INK_NH / INK_NKV);
  const u32 msk = a.swa ? a.swa : 0xffffffffu;   // swa = ring mask of the sliding-window cache, 0 = full attention
  const u32 lo = a.swa && a.pos >= INK_SWA ? a.pos - (INK_SWA - 1) : 0, n = a.pos + 1 - lo;
  if (t < INK_HD) qs[t] = a.q[h * INK_HD + t];
  sync();
  const f32 scale = 0.08838834764831845f;
  f32 mx = -3.0e38f;
  for (u32 j = t; j < n; j += 256) {
    const u32 kp = lo + j;
    const f16 *k = a.kc + (u64)(kp & msk) * INK_KVD + g * INK_HD;
    f32 d = 0;
    for (u32 i = 0; i < INK_HD; i++) d += qs[i] * (f32)k[i];
    const u32 dist = a.pos - kp;
    const f32 v = d * scale + a.table[h * (INK_EXT + 1) + (dist < INK_EXT ? dist : INK_EXT)];
    s[j] = v;
    mx = __builtin_fmaxf(mx, v);
  }
  mx = wave_max(mx);
  sync();
  if (lane() == 0) red[t / 32] = mx;
  sync();
  mx = red[0];
  for (u32 i = 1; i < 8; i++) mx = __builtin_fmaxf(mx, red[i]);
  mx = __builtin_fmaxf(mx, 0.0f);   // zero sink logit
  f32 sum = 0;
  for (u32 j = t; j < n; j += 256) { const f32 e = exp_(s[j] - mx); s[j] = e; sum += e; }
  sum = block_sum256(sum, red) + exp_(0.0f - mx);
  // output: 2 halves of keys x 128 dims
  const u32 d = t % INK_HD, hf = t / INK_HD;
  // same serial fma chain as before, but 16 loads issued together: one 2-byte load per step made it latency-bound
  f32 o = 0;
  u32 j = hf;
  for (; j + 30 < n; j += 32) {
    f32 sv[16]; f16 vv[16];
    for (u32 i = 0; i < 16; i++) { sv[i] = s[j + 2 * i]; vv[i] = a.vc[(u64)((lo + j + 2 * i) & msk) * INK_KVD + g * INK_HD + d]; }
    for (u32 i = 0; i < 16; i++) o = __builtin_fmaf(sv[i], (f32)vv[i], o);
  }
  for (; j < n; j += 2) o = __builtin_fmaf(s[j], (f32)a.vc[(u64)((lo + j) & msk) * INK_KVD + g * INK_HD + d], o);
  part[hf][d] = o;
  sync();
  if (t < INK_HD) {
    f32 ov = (part[0][t] + part[1][t]) / sum;
    if (a.G) { asm("" : "+v"(ov)); ov = ov * sigmoid(a.G[h * INK_HD + t]); }   // output gate (as k_gate)
    a.out[h * INK_HD + t] = ov;
  }
}
HD_KERNEL HD_BLOCK(256) void k_attn(attn_args a) { attn_body(a, bid()); }
// same kernel with the scores in a global buffer [head][MAXCTX] instead of the LDS: contexts above INK_ATTN_LDS keys
struct attng_args { const f32 *q, *table; const f16 *kc, *vc; f32 *out; u32 pos, swa; f32 *sbuf; const f32 *G; };
HD_DEV void attn_body_g(const attng_args &a, u32 h, f32 *s) {
  HD_SHARED f32 qs[INK_HD];
  HD_SHARED f32 red[8];
  HD_SHARED f32 part[2][INK_HD];
  const u32 t = tid(), g = h / (INK_NH / INK_NKV);
  const u32 msk = a.swa ? a.swa : 0xffffffffu;   // swa = ring mask of the sliding-window cache, 0 = full attention
  const u32 lo = a.swa && a.pos >= INK_SWA ? a.pos - (INK_SWA - 1) : 0, n = a.pos + 1 - lo;
  if (t < INK_HD) qs[t] = a.q[h * INK_HD + t];
  sync();
  const f32 scale = 0.08838834764831845f;
  f32 mx = -3.0e38f;
  for (u32 j = t; j < n; j += 256) {
    const u32 kp = lo + j;
    const f16 *k = a.kc + (u64)(kp & msk) * INK_KVD + g * INK_HD;
    f32 d = 0;
    for (u32 i = 0; i < INK_HD; i++) d += qs[i] * (f32)k[i];
    const u32 dist = a.pos - kp;
    const f32 v = d * scale + a.table[h * (INK_EXT + 1) + (dist < INK_EXT ? dist : INK_EXT)];
    s[j] = v;
    mx = __builtin_fmaxf(mx, v);
  }
  mx = wave_max(mx);
  sync();
  if (lane() == 0) red[t / 32] = mx;
  sync();
  mx = red[0];
  for (u32 i = 1; i < 8; i++) mx = __builtin_fmaxf(mx, red[i]);
  mx = __builtin_fmaxf(mx, 0.0f);   // zero sink logit
  f32 sum = 0;
  for (u32 j = t; j < n; j += 256) { const f32 e = exp_(s[j] - mx); s[j] = e; sum += e; }
  sum = block_sum256(sum, red) + exp_(0.0f - mx);
  // output: 2 halves of keys x 128 dims
  const u32 d = t % INK_HD, hf = t / INK_HD;
  // same serial fma chain as before, but 16 loads issued together: one 2-byte load per step made it latency-bound
  f32 o = 0;
  u32 j = hf;
  for (; j + 30 < n; j += 32) {
    f32 sv[16]; f16 vv[16];
    for (u32 i = 0; i < 16; i++) { sv[i] = s[j + 2 * i]; vv[i] = a.vc[(u64)((lo + j + 2 * i) & msk) * INK_KVD + g * INK_HD + d]; }
    for (u32 i = 0; i < 16; i++) o = __builtin_fmaf(sv[i], (f32)vv[i], o);
  }
  for (; j < n; j += 2) o = __builtin_fmaf(s[j], (f32)a.vc[(u64)((lo + j) & msk) * INK_KVD + g * INK_HD + d], o);
  part[hf][d] = o;
  sync();
  if (t < INK_HD) {
    f32 ov = (part[0][t] + part[1][t]) / sum;
    if (a.G) { asm("" : "+v"(ov)); ov = ov * sigmoid(a.G[h * INK_HD + t]); }   // output gate (as k_gate)
    a.out[h * INK_HD + t] = ov;
  }
}
HD_KERNEL HD_BLOCK(256) void k_attn_g(attng_args a) { attn_body_g(a, bid(), a.sbuf + (u64)bid() * INK_MAXCTX); }

// ---------------------------------------------------------------- elementwise
HD_KERNEL HD_BLOCK(256) void k_gate(f32 *o, const f32 *G, u32 n) {
  const u32 i = bid() * 256 + tid();
  if (i < n) o[i] = o[i] * sigmoid(G[i]);
}
HD_KERNEL HD_BLOCK(256) void k_add(const f32 *a, const f32 *b, f32 *y, u32 n) {
  const u32 i = bid() * 256 + tid();
  if (i < n) y[i] = a[i] + b[i];
}

// ---------------------------------------------------------------- MoE router: 1 WG
// probs = sigmoid(logits); select top-8 of probs + bias; weights = probs / (sum + 1e-20) * 8
HD_KERNEL HD_BLOCK(256) void k_router(const f32 *logits, const f32 *bias, u32 *sel, f32 *wout) {
  HD_SHARED f32 pr[INK_NE], sp[INK_NE];
  const u32 t = tid();
  if (t < INK_NE) { const f32 p = sigmoid(logits[t]); pr[t] = p; sp[t] = p + bias[t]; }
  sync();
  // rank of each expert = how many experts the serial "max, first index wins" scan would pick before it
  HD_SHARED u32 idxs[INK_TOPK];
  if (t < INK_NE) {
    const f32 my = sp[t];
    u32 rank = 0;
    for (u32 e = 0; e < INK_NE; e++) { const f32 o = sp[e]; rank += (o > my || (o == my && e < t)) ? 1u : 0u; }
    if (rank < INK_TOPK) idxs[rank] = t;
  }
  sync();
  if (t == 0) {
    u32 idx[INK_TOPK];
    for (u32 k = 0; k < INK_TOPK; k++) idx[k] = idxs[k];
    f32 sum = 0;
    for (u32 k = 0; k < INK_TOPK; k++) sum += pr[idx[k]];
    sum = sum * 1.0f + 1e-20f;
    for (u32 k = 0; k < INK_TOPK; k++) { sel[k] = idx[k]; wout[k] = (pr[idx[k]] / sum) * INK_EWS; }
  }
}

// ---------------------------------------------------------------- q8_1 activation quantization (per 32): grid n/256, 256 threads
HD_KERNEL HD_BLOCK(256) void k_q8(const f32 *x, i8 *q, f32 *d, u32 n) {
  const u32 i = bid() * 256 + tid();
  if (i >= n) return;
  const f32 v = x[i];
  const f32 am = wave_max(__builtin_fabsf(v));
  const f32 dd = am / 127.0f;
  q[i] = am == 0.0f ? (i8)0 : (i8)__builtin_roundf(v / dd);
  if (lane() == 0) d[i / 32] = dd;
}

HD_DEV f32 ue4m3(u32 x) {
  if (x == 0 || x == 0x7F) return 0.0f;
  const i32 e = (x >> 3) & 0xF, m = x & 7;
  const f32 raw = e == 0 ? __builtin_ldexpf((f32)m, -9) : __builtin_ldexpf(1.0f + (f32)m / 8.0f, e - 7);
  return raw / 2;
}
__attribute__((device)) static const i8 kfp4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

// NVFP4 expert matvec: out[e][n] = scale[sel[e]] * sum over K of W[sel[e]][n] . xq[e]
// grid (N/8, 8 experts), wave per row. xq/xd: per-expert input (stride xs elements) or shared (xs = 0)
struct mvx_args { const u8 *W; const u32 *sel; const f32 *escale; const i8 *xq; const f32 *xd; f32 *out; u32 N, K, xs; };
HD_KERNEL HD_BLOCK(256) void k_mv_nvfp4(mvx_args a) {
  const u32 n = bid() * 8 + tid() / 32, l = lane(), e = bidy();
  if (n >= a.N) return;
  const u32 ex = a.sel[e], nb = a.K / 64;
  const u8 *row = a.W + ((u64)ex * a.N + n) * nb * INK_NVB;
  const i8 *xq = a.xq + (u64)e * a.xs;
  const f32 *xd = a.xd + (u64)e * a.xs / 32;
  f32 sum = 0;
  for (u32 s = l; s < nb * 4; s += 32) {   // 16-value sub-blocks
    const u8 *blk = row + (s / 4) * INK_NVB;
    const u32 j = s % 4;
    const u8 *qs = blk + 4 + j * 8;
    const i8 *xv = xq + s * 16;
    i32 si = 0;
    for (u32 b = 0; b < 8; b++) {
      si += (i32)kfp4[qs[b] & 15] * (i32)xv[b];
      si += (i32)kfp4[qs[b] >> 4] * (i32)xv[b + 8];
    }
    sum += ue4m3(blk[j]) * xd[s / 2] * (f32)si;
  }
  sum = wave_sum(sum);
  if (l == 0) a.out[(u64)e * a.N + n] = sum * a.escale[ex];
}
// BF16 expert matvec: x per expert (stride xs) or shared
struct mvb_args { const bf16 *W; const u32 *sel; const f32 *x; f32 *out; u32 N, K, xs; };
HD_KERNEL HD_BLOCK(256) void k_mv_bf16x(mvb_args a) {
  const u32 n = bid() * 8 + tid() / 32, l = lane(), e = bidy();
  if (n >= a.N) return;
  const bf16 *row = a.W + ((u64)a.sel[e] * a.N + n) * a.K;
  const f32 *x = a.x + (u64)e * a.xs;
  f32 acc = 0;
  for (u32 k = l; k < a.K; k += 32) acc += bf(row[k]) * x[k];
  acc = wave_sum(acc);
  if (l == 0) a.out[(u64)e * a.N + n] = acc;
}

// SITU: a[e][i] = beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb); grid (FF/256, 8)
HD_KERNEL HD_BLOCK(256) void k_situ(const f32 *gu, f32 *act) {
  const u32 i = bid() * 256 + tid(), e = bidy();
  if (i >= INK_FF) return;
  const f32 g = gu[e * 2 * INK_FF + i], u = gu[e * 2 * INK_FF + INK_FF + i];
  const f32 a = tanh_(g * (1.0f / INK_SITU_B)) * INK_SITU_B * sigmoid(g);
  const f32 up = tanh_(u * (1.0f / INK_SITU_LB)) * INK_SITU_LB;
  act[e * INK_FF + i] = a * up;
}
// out = sum_e d[e] * w[e] in expert order
HD_KERNEL HD_BLOCK(256) void k_combine(const f32 *dn, const f32 *w, f32 *out) {
  const u32 i = bid() * 256 + tid();
  if (i >= INK_D) return;
  f32 o = dn[i] * w[0];
  for (u32 e = 1; e < INK_TOPK; e++) o = o + dn[e * INK_D + i] * w[e];
  out[i] = o;
}

// ---------------------------------------------------------------- lm head: softcap + argmax over the real vocab (1 WG 1024)
HD_DEV void argmax_body(f32 *logits, u32 *tok) {
  HD_SHARED f32 bv[32]; HD_SHARED u32 bi[32];
  const u32 t = tid();
  f32 best = -3.0e38f; u32 bidx = 0;
  for (u32 i = t; i < INK_VU; i += 1024) {
    const f32 v = tanh_(logits[i] * (1.0f / INK_SOFTCAP)) * INK_SOFTCAP;
    logits[i] = v;
    if (v > best) { best = v; bidx = i; }
  }
  for (u32 o = 16; o; o >>= 1) {
    const f32 ov = shfl_xor(best, o);
    const u32 oi = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane() ^ o) << 2), (i32)bidx);
    if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
  }
  if (lane() == 0) { bv[t / 32] = best; bi[t / 32] = bidx; }
  sync();
  if (t == 0) {
    for (u32 w = 1; w < 32; w++) if (bv[w] > best || (bv[w] == best && bi[w] < bidx)) { best = bv[w]; bidx = bi[w]; }
    for (u32 w = 0; w < 32; w++) if (bv[w] > best || (bv[w] == best && bi[w] < bidx)) { best = bv[w]; bidx = bi[w]; }
    tok[0] = bidx;
  }
}
HD_KERNEL HD_BLOCK(1024) void k_argmax(f32 *logits, u32 *tok) { argmax_body(logits, tok); }

// ======================================================================== batched (prefill) kernels
// per-token variants: grid.x or grid.y = token
HD_KERNEL HD_BLOCK(256) void k_embed_b(const bf16 *emb, const f32 *w, const u32 *tok, f32 *out) {
  HD_SHARED f32 red[8];
  const u32 t = tid(), r = bid();
  const bf16 *row = emb + (u64)tok[r] * INK_D;
  f32 x[9], ss = 0;
  for (u32 i = 0; i < 9; i++) { x[i] = bf(row[t + i * 256]); ss += x[i] * x[i]; }
  const f32 s = block_sum256(ss, red);
  const f32 sc = 1.0f / __builtin_sqrtf(s / INK_D + INK_EPS);
  for (u32 i = 0; i < 9; i++) out[(u64)r * INK_D + t + i * 256] = (x[i] * sc) * w[t + i * 256];
}
HD_KERNEL HD_BLOCK(256) void k_rmsnorm_b(const f32 *x, const f32 *w, f32 *y, u32 ldx) {
  HD_SHARED f32 red[8];
  const u32 t = tid(), r = bid();
  x += (u64)r * ldx; y += (u64)r * INK_D;
  f32 v[9], ss = 0;
  for (u32 i = 0; i < 9; i++) { v[i] = x[t + i * 256]; ss += v[i] * v[i]; }
  const f32 s = block_sum256(ss, red);
  const f32 sc = 1.0f / __builtin_sqrtf(s / INK_D + INK_EPS);
  for (u32 i = 0; i < 9; i++) y[t + i * 256] = (v[i] * sc) * w[t + i * 256];
}
// states token stride D; out [T][nq][D]
HD_KERNEL HD_BLOCK(256) void k_mix_b(mix_args a) {
  HD_SHARED f32 red[8];
  HD_SHARED f32 sc[7];
  HD_SHARED f32 p[4][7];
  const u32 t = tid(), r = bid();
  const u64 ro = (u64)r * INK_D;
  for (u32 s = 0; s < a.ns; s++) {
    f32 ss = 0;
    for (u32 i = 0; i < 9; i++) { const f32 v = a.s[s][ro + t + i * 256]; ss += v * v; }
    const f32 tot = block_sum256(ss, red);
    if (t == 0) sc[s] = 1.0f / __builtin_sqrtf(tot / INK_D + INK_EPS);
  }
  sync();
  for (u32 q = 0; q < a.nq; q++)
    for (u32 s = 0; s < a.ns; s++) {
      f32 d = 0;
      for (u32 i = 0; i < 9; i++) d += (a.s[s][ro + t + i * 256] * sc[s]) * a.query[q * INK_D + t + i * 256];
      const f32 tot = block_sum256(d, red);
      if (t == 0) p[q][s] = tot;
    }
  sync();
  if (t < a.nq) {
    const f32 scale = 1.0f / __builtin_sqrtf((f32)INK_D);
    f32 m = -3.0e38f;
    for (u32 s = 0; s < a.ns; s++) m = __builtin_fmaxf(m, p[t][s] * scale);
    f32 sum = 0;
    for (u32 s = 0; s < a.ns; s++) { const f32 e = exp_(p[t][s] * scale - m); p[t][s] = e; sum += e; }
    const f32 inv = 1.0f / sum;
    for (u32 s = 0; s < a.ns; s++) p[t][s] *= inv;
  }
  sync();
  for (u32 q = 0; q < a.nq; q++)
    for (u32 i = 0; i < 9; i++) {
      f32 o = 0;
      for (u32 s = 0; s < a.ns; s++) o += p[q][s] * (a.s[s][ro + t + i * 256] * sc[s]);
      a.out[((u64)r * a.nq + q) * INK_D + t + i * 256] = o;
    }
}
// cur/msg with token strides (elements); out [T][D]
HD_KERNEL HD_BLOCK(256) void k_control_b(const f32 *cur, const f32 *msg, const bf16 *down, const bf16 *gain, const bf16 *forget, f32 *out,
                                         u32 ldc, u32 ldm) {
  HD_SHARED f32 red[8];
  HD_SHARED f32 g[2 * INK_D];
  HD_SHARED f32 h[INK_RANK];
  const u32 t = tid(), w = t / 32, l = lane(), r = bid();
  cur += (u64)r * ldc; msg += (u64)r * ldm; out += (u64)r * INK_D;
  f32 c[9], m[9], s1 = 0, s2 = 0;
  for (u32 i = 0; i < 9; i++) { c[i] = cur[t + i * 256]; m[i] = msg[t + i * 256]; s1 += c[i] * c[i]; s2 += m[i] * m[i]; }
  const f32 r1 = 1.0f / __builtin_sqrtf(block_sum256(s1, red) / INK_D + INK_EPS);
  const f32 r2 = 1.0f / __builtin_sqrtf(block_sum256(s2, red) / INK_D + INK_EPS);
  for (u32 i = 0; i < 9; i++) { g[t + i * 256] = c[i] * r1; g[INK_D + t + i * 256] = m[i] * r2; }
  sync();
  for (u32 rr = w; rr < INK_RANK; rr += 8) {
    const bf16 *row = down + (u64)rr * 2 * INK_D;
    f32 acc = 0;
    for (u32 k = l; k < 2 * INK_D; k += 32) acc += bf(row[k]) * g[k];
    acc = wave_sum(acc);
    if (l == 0) h[rr] = acc;
  }
  sync();
  for (u32 i = 0; i < 9; i++) {
    const u32 n = t + i * 256;
    f32 a = 0, b = 0;
    for (u32 k = 0; k < INK_RANK; k++) { a += bf(gain[(u64)n * INK_RANK + k]) * h[k]; b += bf(forget[(u64)n * INK_RANK + k]) * h[k]; }
    const f32 ga = tanh_(a), fo = tanh_(b);
    out[n] = (c[i] - fo * c[i]) + ga * m[i];
  }
}

// ---- BF16 GEMM (WMMA): Y[t][n] = sum_k bf16(X[t][k]) * W[n][k]. X f32 (row stride ldx), Y f32 (row stride ldy).
// tile 128 (tokens) x 128 (outputs), BK = 32, 8 waves as 2 (M) x 4 (N), wave tile 64 x 32.
typedef i32 i32x4_ __attribute__((ext_vector_type(4)));
typedef i32 i32x8 __attribute__((ext_vector_type(8)));
typedef f32 v8f __attribute__((ext_vector_type(8)));
HD_DEV u32 f2bf(f32 x) { u32 u = __builtin_bit_cast(u32, x); u += 0x7fffu + ((u >> 16) & 1u); return u >> 16; }
HD_DEV v8f wmma_bf16(i32x8 a, i32x8 b, v8f c) {
  asm("v_wmma_f32_16x16x16_bf16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b));
  return c;
}
HD_KERNEL HD_BLOCK(256) void k_gemm_bf16(const f32 *X, const bf16 *Wt, f32 *Y, u32 T, u32 N, u32 K, u32 ldx, u32 ldy) {
  constexpr u32 BM = 128, BN = 128, BK = 32, LD = BK + 8;
  HD_SHARED u16 As[BM * LD];
  HD_SHARED u16 Bs[BN * LD];
  const u32 t = tid(), w = t / 32, l = lane(), wm = w / 4, wn = w % 4;
  const u32 m0 = bid() * BM, n0 = bidy() * BN;
  // loaders: A 128 x 32 f32 -> 16 per thread (row t/2, cols (t%2)*16..); B 128 x 32 bf16 -> 16 per thread
  const u32 ar = t / 2, ac = (t % 2) * 16;
  const bool av = m0 + ar < T, bv = n0 + ar < N;
  const f32 *ap = X + (u64)(m0 + ar) * ldx + ac;
  const bf16 *bp = Wt + (u64)(n0 + ar) * K + ac;
  v8f acc[4][2];
  for (u32 i = 0; i < 4; i++) for (u32 j = 0; j < 2; j++) acc[i][j] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
  for (u32 k0 = 0; k0 < K; k0 += BK) {
    f32x4 xa[4]; u32x4 wb[2];
    for (u32 i = 0; i < 4; i++) xa[i] = av ? *(const f32x4 *)(ap + k0 + i * 4) : (f32x4){0, 0, 0, 0};
    for (u32 i = 0; i < 2; i++) wb[i] = bv ? *(const u32x4 *)(bp + k0 + i * 8) : (u32x4){0, 0, 0, 0};
    sync();
    u32 pk[8];
    for (u32 i = 0; i < 4; i++) {
      pk[i * 2] = f2bf(xa[i].x) | (f2bf(xa[i].y) << 16);
      pk[i * 2 + 1] = f2bf(xa[i].z) | (f2bf(xa[i].w) << 16);
    }
    *(u32x4 *)(As + ar * LD + ac) = (u32x4){pk[0], pk[1], pk[2], pk[3]};
    *(u32x4 *)(As + ar * LD + ac + 8) = (u32x4){pk[4], pk[5], pk[6], pk[7]};
    *(u32x4 *)(Bs + ar * LD + ac) = wb[0];
    *(u32x4 *)(Bs + ar * LD + ac + 8) = wb[1];
    sync();
    for (u32 kk = 0; kk < BK; kk += 16) {
      i32x8 a[4], b[2];
      for (u32 i = 0; i < 4; i++) a[i] = *(const i32x8 *)(As + (wm * 64 + i * 16 + (l & 15)) * LD + kk);
      for (u32 j = 0; j < 2; j++) b[j] = *(const i32x8 *)(Bs + (wn * 32 + j * 16 + (l & 15)) * LD + kk);
      for (u32 i = 0; i < 4; i++) for (u32 j = 0; j < 2; j++) acc[i][j] = wmma_bf16(a[i], b[j], acc[i][j]);
    }
  }
  for (u32 i = 0; i < 4; i++)
    for (u32 j = 0; j < 2; j++) {
      const u32 n = n0 + wn * 32 + j * 16 + (l & 15);
      for (u32 v = 0; v < 8; v++) {
        const u32 m = m0 + wm * 64 + i * 16 + 2 * v + (l >> 4);
        if (m < T && n < N) Y[(u64)m * ldy + n] = acc[i][j][v];
      }
    }
}
// router logits: grid (NE/8, T)
HD_KERNEL HD_BLOCK(256) void k_mv_f32_b(const f32 *W, const f32 *x, f32 *y, u32 N, u32 K) {
  const u32 n = bid() * 8 + tid() / 32, l = lane(), r = bidy();
  const f32 *row = W + (u64)n * K, *xr = x + (u64)r * K;
  f32 wv[INK_D / 32], xv[INK_D / 32];   // loads first, then the same ascending fma chain
  for (u32 i = 0; i < INK_D / 32; i++) { wv[i] = row[l + i * 32]; xv[i] = xr[l + i * 32]; }
  f32 acc = 0;
  for (u32 i = 0; i < INK_D / 32; i++) acc = __builtin_fmaf(xv[i], wv[i], acc);
  acc = wave_sum(acc);
  if (l == 0) y[(u64)r * N + n] = acc;
}
// conv over T tokens (sequential per channel): cur [T][C] (stride ldc), dyn [T][ldd] or null, out [T][C] (stride C)
HD_KERNEL HD_BLOCK(256) void k_conv_b(const f32 *cur, const f32 *w, const f32 *dyn, f32 *st, f32 *out, u32 C, u32 nh, u32 T, u32 ldc, u32 ldd) {
  const u32 c = bid() * 256 + tid();
  if (c >= C) return;
  f32 x0 = st[c * 3 + 0], x1 = st[c * 3 + 1], x2 = st[c * 3 + 2];
  const f32 w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
  const u32 h = dyn ? c / (C / nh) : 0;
  for (u32 t = 0; t < T; t++) {
    const f32 x3 = cur[(u64)t * ldc + c];
    f32 o = 0;
    o += x0 * w0; o += x1 * w1; o += x2 * w2; o += x3 * w3;
    f32 n = 5.0f;
    if (dyn) {
      const f32 *dd = dyn + (u64)t * ldd + h * 4;
      o += x3 * dd[0]; o += x2 * dd[1]; o += x1 * dd[2]; o += x0 * dd[3];
      n = 9.0f;
    }
    out[(u64)t * C + c] = (x3 + o) * (1.0f / __builtin_sqrtf(n));
    x0 = x1; x1 = x2; x2 = x3;
  }
  st[c * 3 + 0] = x0; st[c * 3 + 1] = x1; st[c * 3 + 2] = x2;
}
// prep: grid (24, T); Q [T][ldq] (q at offset 0), K/V [T][KVD], R [T][ldr], sink [T][lds]; qo [T][QD]; table [T][24][EXT+1]
struct prepb_args {
  const f32 *Q, *K, *V, *R, *sink, *qclip, *relclip, *relbias;
  f32 *qo, *table; f16 *kc, *vc; u32 pos0, full, ldq, ldr, lds, msk, rro;   // rro: no table, the 16 relative features to table[(tk * NH + h) * NREL] (k_tab_d builds the table)
};
HD_DEV void prepb_body(const prepb_args &a, u32 tk) {
  HD_SHARED f32 red[4];
  HD_SHARED f32 r[INK_NREL];
  const u32 h = bid(), d = tid(), pos = a.pos0 + tk;
  f32 tau = 1.0f;
  if (a.full) {
    f32 tt = (f32)pos * 1.0f + 1.0f;
    tt = tt * (1.0f / INK_LOGSF);
    tt = __builtin_fmaxf(tt, 1.0f);
    tau = __builtin_logf(tt) * INK_LOGA + 1.0f;
  }
  {
    const f32 q = a.Q[(u64)tk * a.ldq + h * INK_HD + d] * a.qclip[h * INK_HD + d];
    const f32 n = __builtin_sqrtf(block_sum128(q * q, red));
    f32 v = q * (1.0f / __builtin_fmaxf(n, INK_QK_CLIP)) * INK_QK_CLIP;
    if (a.full) v *= tau;
    a.qo[(u64)tk * INK_QD + h * INK_HD + d] = v;
  }
  if (h < INK_NKV) {
    const f32 k = a.K[(u64)tk * INK_KVD + h * INK_HD + d];
    const f32 n = __builtin_sqrtf(block_sum128(k * k, red));
    a.kc[(u64)(pos & a.msk) * INK_KVD + h * INK_HD + d] = (f16)(k * (1.0f / __builtin_fmaxf(n, INK_QK_CLIP)) * INK_QK_CLIP);
    const f32 v = a.V[(u64)tk * INK_KVD + h * INK_HD + d];
    const f32 s = block_sum128(v * v, red);
    a.vc[(u64)(pos & a.msk) * INK_KVD + h * INK_HD + d] = (f16)(v * (1.0f / __builtin_sqrtf(s / INK_HD + INK_EPS)));
  }
  {
    const f32 rv = d < INK_NREL ? a.R[(u64)tk * a.ldr + h * INK_NREL + d] * a.relclip[h * INK_NREL + d] : 0.0f;
    const f32 n = __builtin_sqrtf(block_sum128(rv * rv, red));
    if (d < INK_NREL) {
      f32 v = rv * (1.0f / __builtin_fmaxf(n, INK_REL_CLIP)) * INK_REL_CLIP;
      if (a.full) v *= tau;
      r[d] = v;
    }
  }
  sync();
  if (a.rro) { if (d < INK_NREL) a.table[((u64)tk * INK_NH + h) * INK_NREL + d] = r[d]; return; }
  const f32 sk = a.sink[(u64)tk * a.lds + h];
  f32 *tb = a.table + ((u64)tk * INK_NH + h) * (INK_EXT + 1);
  for (u32 e = d; e <= INK_EXT; e += 128) {
    f32 v = 0;
    if (e < INK_EXT) for (u32 i = 0; i < INK_NREL; i++) v += a.relbias[e * INK_NREL + i] * r[i];
    tb[e] = v - sk;
  }
}
HD_KERNEL HD_BLOCK(128) void k_prep_b(prepb_args a) { prepb_body(a, bidy()); }
// attention: grid (24, T); same math as k_attn per query
struct attnb_args { const f32 *q, *table; const f16 *kc, *vc; f32 *out; u32 pos0, swa; };
HD_KERNEL HD_BLOCK(256) void k_attn_b(attnb_args a) {
  HD_SHARED f32 s[INK_ATTN_LDS];
  HD_SHARED f32 qs[INK_HD];
  HD_SHARED f32 red[8];
  HD_SHARED f32 part[2][INK_HD];
  const u32 h = bid(), t = tid(), g = h / (INK_NH / INK_NKV), tk = bidy(), pos = a.pos0 + tk;
  const u32 lo = a.swa && pos >= INK_SWA ? pos - (INK_SWA - 1) : 0, n = pos + 1 - lo;
  const f32 *table = a.table + ((u64)tk * INK_NH + h) * (INK_EXT + 1);
  if (t < INK_HD) qs[t] = a.q[(u64)tk * INK_QD + h * INK_HD + t];
  sync();
  const f32 scale = 0.08838834764831845f;
  f32 mx = -3.0e38f;
  for (u32 j = t; j < n; j += 256) {
    const u32 kp = lo + j;
    const f16 *k = a.kc + (u64)kp * INK_KVD + g * INK_HD;
    f32 d = 0;
    for (u32 i = 0; i < INK_HD; i++) d += qs[i] * (f32)k[i];
    const u32 dist = pos - kp;
    const f32 v = d * scale + table[dist < INK_EXT ? dist : INK_EXT];
    s[j] = v;
    mx = __builtin_fmaxf(mx, v);
  }
  mx = wave_max(mx);
  sync();
  if (lane() == 0) red[t / 32] = mx;
  sync();
  mx = red[0];
  for (u32 i = 1; i < 8; i++) mx = __builtin_fmaxf(mx, red[i]);
  mx = __builtin_fmaxf(mx, 0.0f);
  f32 sum = 0;
  for (u32 j = t; j < n; j += 256) { const f32 e = exp_(s[j] - mx); s[j] = e; sum += e; }
  sum = block_sum256(sum, red) + exp_(0.0f - mx);
  const u32 d = t % INK_HD, hf = t / INK_HD;
  f32 o = 0;
  for (u32 j = hf; j < n; j += 2) o += s[j] * (f32)a.vc[(u64)(lo + j) * INK_KVD + g * INK_HD + d];
  part[hf][d] = o;
  sync();
  if (t < INK_HD) a.out[(u64)tk * INK_QD + h * INK_HD + t] = (part[0][t] + part[1][t]) / sum;
}
// o[T][QD] *= sigmoid(G[T][ldg])
HD_KERNEL HD_BLOCK(256) void k_gate_b(f32 *o, const f32 *G, u32 ldg) {
  const u32 i = bid() * 256 + tid(), tk = bidy();
  o[(u64)tk * INK_QD + i] = o[(u64)tk * INK_QD + i] * sigmoid(G[(u64)tk * ldg + i]);
}
// router per token: grid T
HD_KERNEL HD_BLOCK(256) void k_router_b(const f32 *logits, const f32 *bias, u32 *sel, f32 *wout) {
  HD_SHARED f32 pr[INK_NE], sp[INK_NE];
  const u32 t = tid(), r = bid();
  if (t < INK_NE) { const f32 p = sigmoid(logits[(u64)r * INK_NE + t]); pr[t] = p; sp[t] = p + bias[t]; }
  sync();
  HD_SHARED u32 idxs[INK_TOPK];   // rank-based top-8, same order as the serial "max, first index wins" scan
  if (t < INK_NE) {
    const f32 my = sp[t];
    u32 rank = 0;
    for (u32 e = 0; e < INK_NE; e++) { const f32 o = sp[e]; rank += (o > my || (o == my && e < t)) ? 1u : 0u; }
    if (rank < INK_TOPK) idxs[rank] = t;
  }
  sync();
  if (t == 0) {
    u32 idx[INK_TOPK];
    for (u32 k = 0; k < INK_TOPK; k++) idx[k] = idxs[k];
    f32 sum = 0;
    for (u32 k = 0; k < INK_TOPK; k++) sum += pr[idx[k]];
    sum = sum * 1.0f + 1e-20f;
    for (u32 k = 0; k < INK_TOPK; k++) { sel[r * INK_TOPK + k] = idx[k]; wout[r * INK_TOPK + k] = (pr[idx[k]] / sum) * INK_EWS; }
  }
}
// deterministic grouping of the T*8 assignments by expert: off[e] .. off[e]+cnt[e] in lst (assignment ids a = t*8+k, ascending)
HD_KERNEL HD_BLOCK(128) void k_moe_sort(const u32 *sel, u32 *cnt, u32 *off, u32 *lst, u32 T) {
  HD_SHARED u32 c[INK_NE], o[INK_NE];
  const u32 e = tid(), na = T * INK_TOPK;
  u32 n = 0;
  for (u32 a = 0; a < na; a++) n += sel[a] == e;
  c[e] = n;
  sync();
  if (e == 0) { u32 s = 0; for (u32 i = 0; i < INK_NE; i++) { o[i] = s; s += c[i]; } }
  sync();
  cnt[e] = c[e]; off[e] = o[e];
  if (e == 0) off[INK_NE] = na;
  u32 p = o[e];
  for (u32 a = 0; a < na; a++) if (sel[a] == e) lst[p++] = a;
}
// grouped NVFP4 expert matvec: grid (N/8, NE); wave = output row of expert e, loops over its assignments.
// input q8 per token (xs = D, idx = a / 8) or per assignment (xs = FF, idx = a); out[a][N]. Same math as k_mv_nvfp4.
struct moeb_args { const u8 *W; const f32 *escale; const u32 *cnt, *off, *lst; const i8 *xq; const f32 *xd; f32 *out; u32 N, K, per_tok; };
HD_KERNEL HD_BLOCK(256) void k_moe_nvfp4_b(moeb_args a) {
  const u32 n = bid() * 8 + tid() / 32, l = lane(), e = bidy();
  const u32 ne = a.cnt[e];
  if (ne == 0 || n >= a.N) return;
  const u32 nb = a.K / 64, nsub = nb * 4;
  const u8 *row = a.W + ((u64)e * a.N + n) * nb * INK_NVB;
  // this lane's sub-blocks s = l + 32 i: weights (16 int8 as table values) + scale
  i32 wv[5][4]; f32 ws[5];
  for (u32 i = 0; i < 5; i++) {
    const u32 s = l + 32 * i;
    ws[i] = 0;
    for (u32 b = 0; b < 4; b++) wv[i][b] = 0;
    if (s < nsub) {
      const u8 *blk = row + (s / 4) * INK_NVB;
      const u8 *qs = blk + 4 + (s % 4) * 8;
      ws[i] = ue4m3(blk[s % 4]);
      u32 lo0 = 0, lo1 = 0, hi0 = 0, hi1 = 0;
      for (u32 b = 0; b < 4; b++) {
        lo0 |= (u32)(u8)kfp4[qs[b] & 15] << (8 * b); lo1 |= (u32)(u8)kfp4[qs[b + 4] & 15] << (8 * b);
        hi0 |= (u32)(u8)kfp4[qs[b] >> 4] << (8 * b); hi1 |= (u32)(u8)kfp4[qs[b + 4] >> 4] << (8 * b);
      }
      wv[i][0] = (i32)lo0; wv[i][1] = (i32)lo1; wv[i][2] = (i32)hi0; wv[i][3] = (i32)hi1;
    }
  }
  const f32 sc = a.escale[e];
  for (u32 j = 0; j < ne; j++) {
    const u32 as = a.lst[a.off[e] + j];
    const u32 xi = a.per_tok ? as / INK_TOPK : as;
    const i8 *xq = a.xq + (u64)xi * a.K;
    const f32 *xd = a.xd + (u64)xi * (a.K / 32);
    f32 sum = 0;
    for (u32 i = 0; i < 5; i++) {
      const u32 s = l + 32 * i;
      if (s >= nsub) break;
      const i32x4_ xv = *(const i32x4_ *)(xq + s * 16);
      i32 si = 0;
      si = __builtin_amdgcn_sudot4(true, wv[i][0], true, xv.x, si, false);
      si = __builtin_amdgcn_sudot4(true, wv[i][1], true, xv.y, si, false);
      si = __builtin_amdgcn_sudot4(true, wv[i][2], true, xv.z, si, false);
      si = __builtin_amdgcn_sudot4(true, wv[i][3], true, xv.w, si, false);
      sum += ws[i] * xd[s / 2] * (f32)si;
    }
    sum = wave_sum(sum);
    if (l == 0) a.out[(u64)as * a.N + n] = sum * sc;
  }
}
// grouped BF16 expert matvec (f32 activations): x per token (per_tok, stride K) or per assignment
struct moebb_args { const bf16 *W; const u32 *cnt, *off, *lst; const f32 *x; f32 *out; u32 N, K, per_tok; };
HD_KERNEL HD_BLOCK(256) void k_moe_bf16_b(moebb_args a) {
  const u32 n = bid() * 8 + tid() / 32, l = lane(), e = bidy();
  const u32 ne = a.cnt[e];
  if (ne == 0 || n >= a.N) return;
  const bf16 *row = a.W + ((u64)e * a.N + n) * a.K;
  for (u32 j = 0; j < ne; j++) {
    const u32 as = a.lst[a.off[e] + j];
    const f32 *x = a.x + (u64)(a.per_tok ? as / INK_TOPK : as) * a.K;
    f32 acc = 0;
    for (u32 k = l; k < a.K; k += 32) acc += bf(row[k]) * x[k];
    acc = wave_sum(acc);
    if (l == 0) a.out[(u64)as * a.N + n] = acc;
  }
}
// SITU per assignment: grid (5, T*8)
HD_KERNEL HD_BLOCK(256) void k_situ_b(const f32 *gu, f32 *act) {
  const u32 i = bid() * 256 + tid(), e = bidy();
  if (i >= INK_FF) return;
  const f32 g = gu[(u64)e * 2 * INK_FF + i], u = gu[(u64)e * 2 * INK_FF + INK_FF + i];
  const f32 a = tanh_(g * (1.0f / INK_SITU_B)) * INK_SITU_B * sigmoid(g);
  const f32 up = tanh_(u * (1.0f / INK_SITU_LB)) * INK_SITU_LB;
  act[(u64)e * INK_FF + i] = a * up;
}
// combine per token: grid (9, T)
HD_KERNEL HD_BLOCK(256) void k_combine_b(const f32 *dn, const f32 *w, f32 *out) {
  const u32 i = bid() * 256 + tid(), tk = bidy();
  const f32 *d = dn + (u64)tk * INK_TOPK * INK_D, *ww = w + tk * INK_TOPK;
  f32 o = d[i] * ww[0];
  for (u32 e = 1; e < INK_TOPK; e++) o = o + d[e * INK_D + i] * ww[e];
  out[(u64)tk * INK_D + i] = o;
}

// ======================================================================== grouped MoE GEMM (WMMA)
// tiles of 64 assignments of one expert x 128 output rows. tl[i] = (e << 16) | m0 for i < *ntl.
// two tile lists per layer: 64-row tiles while more than thr rows remain for the expert, then 16-row tiles
// (thr = 0, the default: 64-row tiles only).
// tl[i] = (e << 16) | m0; ntl[0] / ntl16[0] = number of tiles of each list.
// tl128 (when given): full 128-row tiles first (the per-block staging cost is shared by twice the WMMAs)
// tl128 (k_moe_*_as): 16-byte records { ((rows - 1) << 23) | (e << 16) | m0, off[e] + m0, gate_up scale, down scale },
// full 128-row tiles and the partial tiles of at least amin rows; the unused records up to cap have first = ~0
HD_KERNEL HD_BLOCK(128) void k_moe_tiles(const u32 *cnt, u32 *tl, u32 *ntl, u32 *tl16, u32 *ntl16, u32 thr, u32 *tl128, u32 *ntl128, u32 amin, u32 cap,
                                         const u32 *off, const u32 *gus, const u32 *dns) {
  if (tid() != 0) return;
  u32 n = 0, n16 = 0, n128 = 0;
  for (u32 e = 0; e < INK_NE; e++) {
    u32 m = 0;
    if (tl128) for (; m < cnt[e]; m += 128) {
      const u32 r = cnt[e] - m < 128 ? cnt[e] - m : 128;
      if (r < amin) break;
      tl128[4 * n128] = ((r - 1) << 23) | (e << 16) | m; tl128[4 * n128 + 1] = off[e] + m; tl128[4 * n128 + 2] = gus[e]; tl128[4 * n128 + 3] = dns[e];
      n128++;
    }
    for (; m + thr < cnt[e]; m += 64) tl[n++] = (e << 16) | m;
    for (; m < cnt[e]; m += 16) tl16[n16++] = (e << 16) | m;
  }
  ntl[0] = n; ntl16[0] = n16;
  if (tl128) { ntl128[0] = n128; for (; n128 < cap; n128++) tl128[4 * n128 + 1] = ~0u; }
}
HD_DEV v8f wmma_f16(i32x8 a, i32x8 b, v8f c) {
  asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b));
  return c;
}
// fp4 nibble -> f16 high byte (magnitudes 0,1,2,3,4,6,8,12 -> 0x00,3C,40,42,44,46,48,4A; bit 3 = sign)
HD_DEV u32 fp4_hi4(u32 nib4) {   // 4 nibbles in the low nibble of each byte -> 4 f16 high bytes
  const u32 mag = nib4 & 0x07070707u, sgn = (nib4 & 0x08080808u) << 4;
  return __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, mag) | sgn;
}
// NVFP4: weights decoded to f16 (exact: fp4 * ue4m3), activations q8 int8 -> f16 (exact), per-32 block x scale applied
// to the f32 partial of each 32-wide K block. BF16: bf16 weights, f32 activations rounded to bf16.
// out[a][n] for assignment a; x rows per token (a / 8) or per assignment.
// sw: grid (output tiles, expert tiles) instead of (expert tiles, output tiles): the output tiles of one expert tile run
// together (its activations stay in the near caches, the weights of the expert in L2 / the 32 MB last-level cache)
struct moemm_args { const void *W; const f32 *escale; const u32 *off, *lst, *tl, *ntl; const void *x; const f32 *xd; f32 *out; u32 N, K, per_tok; i8 *oq; f32 *od; u32 sw; };
// Tile = BM assignment rows of one expert x BN output rows. Per-element arithmetic is the same in every shape.
// Padding (rows past the expert's last assignment): a wave whose rows are all padding skips its WMMAs, and a wave whose
// second 16-row fragment is all padding only computes the first one. Measured on a real 11k prompt (NVFP4 gate_up, us
// per tile): full 64 x 128 tile 28, 33-63 rows 28, 17-32 rows 17, <= 16 rows 14 (17 as a 16 x 256 tile, 20 for 17-32
// rows as a 32 x 256 tile): a tile costs a fixed part (weight decode + staging of its K blocks) plus its busy waves,
// so every remainder goes to a 64-row tile and the 16 x 256 tiles are only kept as an option (INK_MOE_THR=16).
// 8 waves = WM x WN; a wave owns MI x 2 fragments of 16 x 16.
// NT = threads per workgroup. Measured dead ends: 128-row and 256-row tiles (no gain: the kernel is bound by its
// LDS-staged WMMA structure, ~23 TFLOP/s, not by the weight reads or the NVFP4 decode), direct global fragments (3x slower),
// 64 x 64 per wave in the dense GEMM (+5 % on the kernel at T = 2048, slower at T = 512).
// GU (gate_up of an NVFP4 layer): the tile holds BN/2 gate columns and the matching BN/2 up columns (B rows
// g0 + r and FF + g0 + r, g0 = bidy() * BN/2), and the epilogue applies SITU and the q8 quantization of the next GEMM's
// input (same expressions as k_situ_b and k_q8): the f32 gate_up and activation arrays are never written.
template <int F> struct ftag {};
template <int NV, int BM, int BN, int NT, int GU = 0, int EXP = 0, int DB = 0, int FS = 1>
HD_DEV void moe_mm(const moemm_args &a) {
  constexpr u32 BK = 64, LD = BK + 8, WN = BN / 32, WM = (NT / 32) / WN, MI = BM / (16 * WM), MP = MI < 2 ? MI : 2;
  constexpr u32 AT = BM >= 128 ? 2 : 4, AV = 64 / AT;        // A loader: AT threads per row, AV values each
  constexpr u32 BT = 256 / BN, BV = 64 / BT, BS = BV / 16;   // B loader: BT threads per row, BV values (BS sub-blocks) each (first 256 threads)
  // DB: two staging tiles; block k + 1 is stored while block k is read, one barrier per K block instead of two
  HD_SHARED u16 AB[(DB ? 2 : 1) * (BM + BN) * LD];
  u16 *As = AB, *Bs = AB + BM * LD;
  HD_SHARED f32 Xs2[DB ? 2 : 1][BM][2];
  f32 (*Xs)[2] = Xs2[0];
  HD_SHARED u32 rows[BM];
  const u32 bt = a.sw ? bidy() : bid(), bn = a.sw ? bid() : bidy();
  if (bt >= a.ntl[0]) return;
  const u32 tv = a.tl[bt], e = tv >> 16, m0 = tv & 0xffff;
  const u32 t = tid(), w = t / 32, l = lane(), wm = w / WN, wn = w % WN;
  const u32 n0 = bn * BN;
  const u32 ne = a.off[e + 1] - a.off[e];   // off has NE+1 entries
  const u32 nval = ne - m0 < BM ? ne - m0 : BM;   // valid rows of the tile
  if (t < BM) rows[t] = m0 + t < ne ? a.lst[a.off[e] + m0 + t] : 0xffffffffu;
  sync();
  v8f acc[MI][2];
  for (u32 i = 0; i < MI; i++) for (u32 j = 0; j < 2; j++) acc[i][j] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
  const bool aon = t < BM * AT;
  const bool bon = t < 256;
  const u32 ar = aon ? t / AT : 0, ac = (t % AT) * AV, br = bon ? t / BT : 0, bc = (t % BT) * BV;
  const u32 arow = rows[ar];
  const u32 xi = arow == 0xffffffffu ? 0 : (a.per_tok ? arow / INK_TOPK : arow);
  // raw loads of a K block, staged in registers. They are issued for block k0 + BK before the WMMAs of block k0, so
  // the memory latency overlaps the compute; the conversion / NVFP4 decode happens after, just before the barrier.
  typedef f16 f16x2 __attribute__((ext_vector_type(2)));
  i32x4_ ra_q[AV / 16]; f32x4 ra_f[AV / 4]; u32 rb_q[BS][2], rb_s[BS]; u32x4 rb_w[BV / 8]; f32 xsv = 0.0f; f32 xsa = 0.0f;
  const u32 brow = GU ? (br < BN / 2 ? bn * (BN / 2) + br : INK_FF + bn * (BN / 2) + br - BN / 2) : n0 + br;
  const bool bv = bon && brow < a.N, an = arow == 0xffffffffu;
  const u32 xrr = t < BM * 2 ? rows[t / 2] : 0xffffffffu;
  auto load = [&](u32 k0) {
    if constexpr (NV) {
      if (aon) { const i8 *xq = (const i8 *)a.x + (u64)xi * a.K + k0 + ac;
                 for (u32 c = 0; c < AV / 16; c++) ra_q[c] = an ? (i32x4_){0, 0, 0, 0} : *(const i32x4_ *)(xq + c * 16); }
      const u8 *blk = (const u8 *)a.W + (((u64)e * a.N + brow) * (a.K / 64) + k0 / 64) * INK_NVB;
      for (u32 sb = 0; sb < BS; sb++) {   // this thread's 16-value sub-blocks
        const u32 s = (t % BT) * BS + sb;
        rb_q[sb][0] = bv ? *(const u32 *)(blk + 4 + s * 8) : 0; rb_q[sb][1] = bv ? *(const u32 *)(blk + 8 + s * 8) : 0;
        rb_s[sb] = bv ? blk[s] : 0;
      }
      if (t < BM * 2) xsv = xrr == 0xffffffffu ? 0.0f : a.xd[(u64)(a.per_tok ? xrr / INK_TOPK : xrr) * (a.K / 32) + k0 / 32 + t % 2];
      if constexpr (EXP & 16) { if (aon) xsa = an ? 0.0f : a.xd[(u64)xi * (a.K / 32) + (k0 + ac) / 32]; if (t < BM * 2) xsv = 1.0f; }
    } else {
      if (aon) { const f32 *xr = (const f32 *)a.x + (u64)xi * a.K + k0 + ac;
                 for (u32 b = 0; b < AV / 4; b++) ra_f[b] = an ? (f32x4){0, 0, 0, 0} : *(const f32x4 *)(xr + b * 4); }
      const bf16 *wr = (const bf16 *)a.W + ((u64)e * a.N + n0 + br) * a.K + k0 + bc;
      for (u32 b = 0; b < BV / 8; b++) rb_w[b] = bv ? *(const u32x4 *)(wr + b * 8) : (u32x4){0, 0, 0, 0};
    }
  };
  load(0);
  u32 ap[AV / 2], bp[BV / 2];
  auto decode = [&]() {
  if constexpr (EXP & 4) {
    for (u32 c = 0; c < AV / 2; c++) ap[c] = (u32)ra_q[c / 8][c % 4];
    for (u32 c = 0; c < BV / 2; c++) bp[c] = rb_q[c / 8][c % 2];
  } else if constexpr (NV) {
    if (aon)
      for (u32 c = 0; c < AV / 16; c++)
        for (u32 b = 0; b < 4; b++) {
          const i32 d = ra_q[c][b];
          f16 h0 = (f16)(f32)(i8)(d), h1 = (f16)(f32)(i8)(d >> 8), h2 = (f16)(f32)(i8)(d >> 16), h3 = (f16)(f32)(i8)(d >> 24);
          if constexpr (EXP & 16) {   // fast-mode simulation: activation x block scale rounded to bf16 (what an NPU core would be fed)
            auto rb = [&](i32 q) { const f32 v = (f32)(i8)q * xsa; return (EXP & 32) ? (f16)v : (f16)__builtin_bit_cast(f32, (u32)f2bf(v) << 16); };
            h0 = rb(d); h1 = rb(d >> 8); h2 = rb(d >> 16); h3 = rb(d >> 24);
          }
          ap[c * 8 + b * 2] = (u32)__builtin_bit_cast(u16, h0) | ((u32)__builtin_bit_cast(u16, h1) << 16);
          ap[c * 8 + b * 2 + 1] = (u32)__builtin_bit_cast(u16, h2) | ((u32)__builtin_bit_cast(u16, h3) << 16);
        }
    for (u32 sb = 0; sb < BS; sb++) {
      const u32 q0 = rb_q[sb][0], q1 = rb_q[sb][1];
      // f16 bits of the sub-block scale ue4m3(x) / 2 = (8 + m) 2^(e-11), or m 2^-10 when e == 0 (exact in f16)
      const u32 x = rb_s[sb], e4 = (x >> 3) & 15u, m3 = x & 7u;
      u32 s16 = e4 ? (((e4 + 7u) << 10) | (m3 << 7)) : (u32)__builtin_bit_cast(u16, (f16)((f32)m3 * (1.0f / 1024.0f)));
      if (x == 0x7Fu || !bv) s16 = 0;
      const u32 t16 = (u32)__builtin_bit_cast(u16, (f16)(__builtin_bit_cast(f16, (u16)s16) * (f16)3.0f));   // 3 s, exact
      // weight = fp4 magnitude {0,1,2,3,4,6,8,12} x s = {0, s, 2s, 3s, 4s, 2(3s), 8s, 4(3s)}: s or 3s with an exponent bump.
      // Byte tables indexed by the 3-bit magnitude (low byte, high byte), looked up with v_perm: no multiply per weight.
      const u32 nz = s16 ? 0xffffffffu : 0u;
      const u32 sl = s16 & 0xffu, sh = s16 >> 8, tl = t16 & 0xffu, th = t16 >> 8;
      const u32 LBlo = sl * 0x00010100u + tl * 0x01000000u, LBhi = sl * 0x00010001u + tl * 0x01000100u;
      const u32 HBlo = (sh * 0x00010100u + th * 0x01000000u + 0x00040000u) & nz, HBhi = (sh * 0x00010001u + th * 0x01000100u + 0x080C0408u) & nz;
      // element j (0..7) = low nibble of byte j, element j+8 = high nibble of byte j
      const u32 srcs[4] = { q0 & 0x0f0f0f0fu, q1 & 0x0f0f0f0fu, (q0 >> 4) & 0x0f0f0f0fu, (q1 >> 4) & 0x0f0f0f0fu };   // elements 0-3, 4-7, 8-11, 12-15
      for (u32 c = 0; c < 4; c++) {
        const u32 mag = srcs[c] & 0x07070707u, sg = (srcs[c] & 0x08080808u) << 4;
        const u32 lob = __builtin_amdgcn_perm(LBhi, LBlo, mag), hib = __builtin_amdgcn_perm(HBhi, HBlo, mag) | sg;
        bp[sb * 8 + c * 2] = __builtin_amdgcn_perm(hib, lob, 0x05010400u);       // f16 pairs: [lo0 hi0 lo1 hi1]
        bp[sb * 8 + c * 2 + 1] = __builtin_amdgcn_perm(hib, lob, 0x07030602u);   //            [lo2 hi2 lo3 hi3]
      }
    }
  } else {
    if (aon)
      for (u32 b = 0; b < AV / 4; b++) {
        const f32x4 v = ra_f[b];
        ap[b * 2] = f2bf(v.x) | (f2bf(v.y) << 16);
        ap[b * 2 + 1] = f2bf(v.z) | (f2bf(v.w) << 16);
      }
    for (u32 b = 0; b < BV / 8; b++) { bp[b * 4] = rb_w[b].x; bp[b * 4 + 1] = rb_w[b].y; bp[b * 4 + 2] = rb_w[b].z; bp[b * 4 + 3] = rb_w[b].w; }
  }
  };
  auto stage = [&](u32 buf) {   // staged block -> LDS tile buf
    u16 *const A_ = AB + buf * (BM + BN) * LD, *const B_ = A_ + BM * LD;
    if (NV && t < BM * 2) Xs2[buf][t / 2][t % 2] = xsv;
    if (aon) for (u32 c = 0; c < AV / 8; c++) *(u32x4 *)(A_ + ar * LD + ac + c * 8) = (u32x4){ap[c * 4], ap[c * 4 + 1], ap[c * 4 + 2], ap[c * 4 + 3]};
    if (bon) for (u32 b = 0; b < BV / 8; b++) *(u32x4 *)(B_ + br * LD + bc + b * 8) = (u32x4){bp[b * 4], bp[b * 4 + 1], bp[b * 4 + 2], bp[b * 4 + 3]};
  };
  if constexpr (DB) { decode(); stage(0); if (BK < a.K) load(BK); }
  for (u32 k0 = 0; k0 < a.K; k0 += BK) {
    if constexpr (DB) {
      const u32 kb = k0 / BK;
      if (k0 + BK < a.K) decode();
      sync();   // block k0 is in tile kb & 1, nobody reads the other tile any more
      if (k0 + BK < a.K) stage((kb + 1) & 1);
      if (!(EXP & 8) && k0 + 2 * BK < a.K) load(k0 + 2 * BK);
      As = AB + (kb & 1) * (BM + BN) * LD; Bs = As + BM * LD; Xs = Xs2[kb & 1];
    } else {
      decode();
      sync();
      stage(0);
      sync();
      if (!(EXP & 8) && k0 + BK < a.K) load(k0 + BK);
    }
    const u32 mrow = wm * (MI * 16);
    // a wave whose rows are all padding (past the expert's last assignment) only keeps the barriers: no fragment
    // loads, no WMMA (its outputs are never stored). The padding of a 64-row tile costs at most 31 rows instead of 63.
    if (mrow >= nval) { } else
    if constexpr (EXP & 2) { } else if constexpr (EXP & 1) {
      for (u32 kk = 0; kk < BK; kk += 16) {
        i32x8 fa[MI], fb[2];
        for (u32 i = 0; i < MI; i++) fa[i] = *(const i32x8 *)(As + (mrow + i * 16 + (l & 15)) * LD + kk);
        for (u32 j = 0; j < 2; j++) fb[j] = *(const i32x8 *)(Bs + (wn * 32 + j * 16 + (l & 15)) * LD + kk);
        for (u32 i = 0; i < MI; i++) for (u32 j = 0; j < 2; j++) acc[i][j] = wmma_f16(fa[i], fb[j], acc[i][j]);
      }
    } else if constexpr (NV) {
      // F = fragments of 16 rows computed by this wave: MI, or 1 when the second one is all padding
      auto mmk = [&]<int F>(ftag<F>) {
      constexpr u32 FP = F < 2 ? F : 2;
      for (u32 h = 0; h < 2; h++)     // two 32-wide q8 blocks
        for (u32 i0 = 0; i0 < F; i0 += FP) {   // at most two A fragments at a time (VGPR budget)
          v8f part[FP][2];
          for (u32 i = 0; i < FP; i++) for (u32 j = 0; j < 2; j++) part[i][j] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
          for (u32 kk = h * 32; kk < h * 32 + 32; kk += 16) {
            i32x8 fa[FP], fb[2];
            for (u32 i = 0; i < FP; i++) fa[i] = *(const i32x8 *)(As + (mrow + (i0 + i) * 16 + (l & 15)) * LD + kk);
            for (u32 j = 0; j < 2; j++) fb[j] = *(const i32x8 *)(Bs + (wn * 32 + j * 16 + (l & 15)) * LD + kk);
            for (u32 i = 0; i < FP; i++) for (u32 j = 0; j < 2; j++) part[i][j] = wmma_f16(fa[i], fb[j], part[i][j]);
          }
          for (u32 i = 0; i < FP; i++)
            for (u32 v = 0; v < 8; v++) {
              const f32 xs = Xs[mrow + (i0 + i) * 16 + 2 * v + (l >> 4)][h];
              for (u32 j = 0; j < 2; j++) acc[i0 + i][j][v] += part[i][j][v] * xs;
            }
        }
      };
      if constexpr (MI == 2 && FS) { if (nval - mrow <= 16) mmk(ftag<1>{}); else mmk(ftag<2>{}); } else mmk(ftag<MI>{});
    } else {
      auto mmk = [&]<int F>(ftag<F>) {
      for (u32 kk = 0; kk < BK; kk += 16) {
        i32x8 fa[F], fb[2];
        for (u32 i = 0; i < F; i++) fa[i] = *(const i32x8 *)(As + (mrow + i * 16 + (l & 15)) * LD + kk);
        for (u32 j = 0; j < 2; j++) fb[j] = *(const i32x8 *)(Bs + (wn * 32 + j * 16 + (l & 15)) * LD + kk);
        for (u32 i = 0; i < F; i++) for (u32 j = 0; j < 2; j++) acc[i][j] = wmma_bf16(fa[i], fb[j], acc[i][j]);
      }
      };
      if constexpr (MI == 2 && FS) { if (nval - mrow <= 16) mmk(ftag<1>{}); else mmk(ftag<2>{}); } else mmk(ftag<MI>{});
    }
  }
  const f32 sc = NV ? a.escale[e] : 1.0f;
  if constexpr (GU) {
    constexpr u32 LE = BN + 1, P = (BM + BN) * LD / 2 / LE < BM ? 32 : BM, NB = BN / 2 / 32;   // rows per pass (Ep fits in AB)
    f32 *const Ep = (f32 *)AB;
    for (u32 p0 = 0; p0 < BM; p0 += P) {
      sync();
      for (u32 i = 0; i < MI; i++)
        for (u32 j = 0; j < 2; j++) {
          const u32 c = wn * 32 + j * 16 + (l & 15);
          for (u32 v = 0; v < 8; v++) {
            const u32 r = wm * (MI * 16) + i * 16 + 2 * v + (l >> 4);
            if (r >= p0 && r < p0 + P) Ep[(r - p0) * LE + c] = acc[i][j][v] * sc;
          }
        }
      sync();
      for (u32 u = w; u < P * NB; u += NT / 32) {
        const u32 r = p0 + u / NB, c = (u % NB) * 32 + l, rr = rows[r];
        const f32 g = Ep[(r - p0) * LE + c], uu = Ep[(r - p0) * LE + c + BN / 2];
        const f32 ga = tanh_(g * (1.0f / INK_SITU_B)) * INK_SITU_B * sigmoid(g);
        const f32 up = tanh_(uu * (1.0f / INK_SITU_LB)) * INK_SITU_LB;
        const f32 v = ga * up;
        const f32 am = wave_max(__builtin_fabsf(v));
        const f32 dd = am / 127.0f;
        if (rr != 0xffffffffu) {
          const u32 col = bn * (BN / 2) + c;
          a.oq[(u64)rr * INK_FF + col] = am == 0.0f ? (i8)0 : (i8)__builtin_roundf(v / dd);
          if (l == 0) a.od[(u64)rr * (INK_FF / 32) + col / 32] = dd;
        }
      }
    }
    return;
  }
  for (u32 i = 0; i < MI; i++)
    for (u32 j = 0; j < 2; j++) {
      const u32 n = n0 + wn * 32 + j * 16 + (l & 15);
      for (u32 v = 0; v < 8; v++) {
        const u32 r = wm * (MI * 16) + i * 16 + 2 * v + (l >> 4), rr = rows[r];
        if (rr != 0xffffffffu && n < a.N) a.out[(u64)rr * a.N + n] = acc[i][j][v] * sc;
      }
    }
}
HD_KERNEL HD_BLOCK(256) void k_moe_mm_nv(moemm_args a) { moe_mm<1, 64, 128, 256>(a); }
HD_KERNEL HD_BLOCK(256) void k_moe_mm_bf(moemm_args a) { moe_mm<0, 64, 128, 256>(a); }
HD_KERNEL HD_BLOCK(256) void k_moe_mm_nv16(moemm_args a) { moe_mm<1, 16, 256, 256>(a); }
HD_KERNEL HD_BLOCK(256) void k_moe_mm_bf16(moemm_args a) { moe_mm<0, 16, 256, 256>(a); }
HD_KERNEL HD_BLOCK(256) void k_moe_gu_nv(moemm_args a) { moe_mm<1, 64, 128, 256, 1>(a); }
HD_KERNEL HD_BLOCK(256) void k_moe_gu_nv16(moemm_args a) { moe_mm<1, 16, 256, 256, 1>(a); }
HD_KERNEL HD_BLOCK(256) void k_moe_mm_nvf(moemm_args a) { moe_mm<1, 64, 128, 256, 0, 16>(a); }
HD_KERNEL HD_BLOCK(256) void k_moe_mm_nvf16(moemm_args a) { moe_mm<1, 16, 256, 256, 0, 16>(a); }
HD_KERNEL HD_BLOCK(256) void k_moe_gu_nvf(moemm_args a) { moe_mm<1, 64, 128, 256, 1, 16>(a); }
HD_KERNEL HD_BLOCK(256) void k_moe_gu_nvf16(moemm_args a) { moe_mm<1, 16, 256, 256, 1, 16>(a); }
HD_KERNEL HD_BLOCK(256) void k_moe_mm_nvh(moemm_args a) { moe_mm<1, 64, 128, 256, 0, 48>(a); }
HD_KERNEL HD_BLOCK(256) void k_moe_mm_nvh16(moemm_args a) { moe_mm<1, 16, 256, 256, 0, 48>(a); }
HD_KERNEL HD_BLOCK(256) void k_moe_gu_nvh(moemm_args a) { moe_mm<1, 64, 128, 256, 1, 48>(a); }
HD_KERNEL HD_BLOCK(256) void k_moe_gu_nvh16(moemm_args a) { moe_mm<1, 16, 256, 256, 1, 48>(a); }
HD_KERNEL HD_BLOCK(256) void k_mmxf(moemm_args a) { moe_mm<1, 64, 128, 256, 0, 0, 0, 0>(a); }   // without the fragment skip
HD_KERNEL HD_BLOCK(256) void k_mmx1(moemm_args a) { moe_mm<1, 64, 128, 256, 0, 1>(a); }
HD_KERNEL HD_BLOCK(256) void k_mmx2(moemm_args a) { moe_mm<1, 64, 128, 256, 0, 2>(a); }
HD_KERNEL HD_BLOCK(256) void k_mmx4(moemm_args a) { moe_mm<1, 64, 128, 256, 0, 4>(a); }
HD_KERNEL HD_BLOCK(256) void k_mmx5(moemm_args a) { moe_mm<1, 64, 128, 256, 0, 5>(a); }
HD_KERNEL HD_BLOCK(256) void k_mmx8(moemm_args a) { moe_mm<1, 64, 128, 256, 0, 8>(a); }
HD_KERNEL HD_BLOCK(256) void k_mmx14(moemm_args a) { moe_mm<1, 64, 128, 256, 0, 14>(a); }
HD_KERNEL HD_BLOCK(256) void k_mmxd(moemm_args a) { moe_mm<1, 64, 128, 256, 0, 0, 1>(a); }
HD_KERNEL HD_BLOCK(256) void k_mmxd2(moemm_args a) { moe_mm<1, 64, 128, 256, 0, 2, 1>(a); }
// (128-row tiles: moe_mm<1, 128, 128, 256> needs more VGPRs than the compiler manages without scratch)

// q8 activations as f16 (exact) for the assembly expert GEMM (k_moe_dn_as)
HD_KERNEL HD_BLOCK(256) void k_q2h(const i8 *q, f16 *h, u32 n) {
  const u32 i = bid() * 256 + tid();
  if (i < n) h[i] = (f16)(f32)q[i];
}

// fast mode: q8 x block scale as f16 (rounded), for k_moe_gu_fs
HD_KERNEL HD_BLOCK(256) void k_q2hs(const i8 *q, f16 *h, u32 n, const f32 *d) {
  const u32 i = bid() * 256 + tid();
  if (i < n) h[i] = (f16)((f32)q[i] * d[i / 32]);
}

// ======================================================================== flash attention (prefill), WMMA f16
// grid (ceil(T/16), 8 kv groups), 96 threads = 3 waves = the 3 query heads of the group, 16 queries each.
// score = scale*q.k + table[q][h][min(dist, EXT)] (table holds -sink), causal, SWA window; the zero sink logit is the
// initial state of the online softmax (m = 0, l = 1).
struct fab_args { const f32 *q, *table; const f16 *kc, *vc; f32 *out; u32 pos0, T, swa; const f32 *G; bf16 *ob; };
// DG: the relative table comes "diagonal", per (query tile, head): slot i = key position - (first position of the tile
// - 1055), 16 floats [l >> 4][v] = the table values of the 16 queries for that key (the far value 0 - sink where the
// distance is >= EXT; slot 0 is far for every query). A lane reads its 8 values of a key as two b128 from consecutive
// memory instead of 8 single floats from 8 table rows (those gathers were 40 % of the kernel).
#define FA_DW 1104u
// FA_X: timing-only variants (bit mask, scripts/fax.sh; every part stays alive and every value finite, the results are wrong):
// 1 / 2: Q.K / P.V WMMAs replaced by xors of their operands; 4 / 8: their fragment reads dropped (WMMA on registers);
// 16: no K / V loads; 32: no table loads; 64 / 128 / 512: V^T / K / P stores for the first key block only;
// 256: softmax without exp and reductions; 1024: no workgroup barriers
#ifndef FA_X
#define FA_X 0
#endif
#ifndef FA_FM
#define FA_FM 1
#endif
template <int DG> HD_DEV void fa_body(fab_args a) {
  constexpr u32 BQ = 16, BK = 32, D = INK_HD;
  constexpr bool FM = FA_FM;
  // LDS: 31824 bytes. Two workgroups fit in the 64 KB of a compute unit only up to 32768 bytes each (with the padded
  // rows this kernel had 35840: one workgroup = 3 waves per compute unit). The LDS serves the lanes of an access one
  // after the other when their addresses are equal modulo 256 bytes, so the 16 rows a WMMA fragment reads must differ
  // modulo 256 without a padding per row: everything is stored as 32-byte blocks (16 f16 of one row), the blocks of
  // even rows in the first half of the LDS and those of odd rows in the second half, which starts at 16 modulo 32;
  // within a half the 8 rows of a fragment are 8 consecutive blocks. Block index within a half:
  //   Q  (head w, row r, 16 dims c)      w * 64 + c * 8 + r / 2
  //   K  (key k, 16 dims c)              192 + c * 16 + k / 2
  //   V^T (dim d, 16 keys kc)            320 + kc * 65 + d / 2   (65: the two key halves of a V^T store differ mod 256)
  //   P  (head w, row r, 16 keys kc)     449 + w * 16 + kc * 8 + r / 2
  constexpr u32 LH = 497, LO = LH * 32 + 16, LQ = 0, LK = 192, LV = 320, LP = 449;
  HD_SHARED u32x4 LS[(LO + LH * 32) / 16];
  u8 *const lsb = (u8 *)LS;
  auto blk = [&](u32 idx, u32 odd) { return lsb + odd * LO + idx * 32; };
  const u32 g = bidy(), t = tid(), w = t / 32, l = lane(), h = g * 3 + w;
  const u32 q0 = bid() * BQ;
  const u32 qlast = (q0 + BQ < a.T ? q0 + BQ : a.T) - 1;
  // Q -> f16
  for (u32 e = l; e < BQ * D / 4; e += 32) {
    const u32 r = e / (D / 4), c = (e % (D / 4)) * 4;
    f32x4 v = {0, 0, 0, 0};
    if (q0 + r < a.T) v = *(const f32x4 *)(a.q + (u64)(q0 + r) * INK_QD + h * D + c);
    u16 *d = (u16 *)blk(LQ + w * 64 + (c / 16) * 8 + r / 2, r & 1) + c % 16;
    d[0] = __builtin_bit_cast(u16, (f16)v.x); d[1] = __builtin_bit_cast(u16, (f16)v.y);
    d[2] = __builtin_bit_cast(u16, (f16)v.z); d[3] = __builtin_bit_cast(u16, (f16)v.w);
  }
  v8f o[8];
  for (u32 i = 0; i < 8; i++) o[i] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
  f32 m[8], ls[8];
  for (u32 v = 0; v < 8; v++) { m[v] = 0.0f; ls[v] = 1.0f; }   // zero sink logit
  const u32 pfirst = a.pos0 + q0, plast = a.pos0 + qlast;
  const u32 klo = a.swa && pfirst >= INK_SWA ? pfirst - (INK_SWA - 1) : 0;
  const u32 khi = plast + 1;
  const f32 scale = 0.08838834764831845f;
  // K / V of a key block staged in registers: the loads of block k0 + BK are issued before the WMMAs of block k0 (the
  // memory latency overlaps the compute), and go to LDS after the barrier that ends the reads of block k0.
  // They are issued after the barrier, not before: the compiler waits for every pending load at a barrier.
  constexpr u32 NS = (BK * (D / 8) + 95) / 96;
  u32x4 rk[NS], rv[NS];
  auto load = [&](u32 k0) {
    #pragma unroll
    for (u32 i = 0; i < NS; i++) {
      const u32 e = t + i * 96, kr = e % BK, c = (e / BK) * 8, kp = k0 + kr;
      rk[i] = (u32x4){0, 0, 0, 0}; rv[i] = (u32x4){0, 0, 0, 0};
      if (FA_X & 16) { rk[i] = (u32x4){e, e, e, e}; rv[i] = (u32x4){c, e, c, e}; asm("" : "+v"(rk[i]), "+v"(rv[i])); }
      else if (e < BK * (D / 8) && kp < khi) {
        const u64 kr = kp & (a.swa ? a.swa : 0xffffffffu);   // swa = ring mask, 0 = full attention
        rk[i] = *(const u32x4 *)(a.kc + kr * INK_KVD + g * D + c); rv[i] = *(const u32x4 *)(a.vc + kr * INK_KVD + g * D + c);
      }
    }
  };
  auto bar = [&]() { if (!(FA_X & 1024)) sync(); };
  auto xr = [&](i32x8 x, i32x8 y, v8f c) { return __builtin_bit_cast(v8f, (__builtin_bit_cast(i32x8, c) ^ x ^ y) & 0x3fffffff); };
  auto fin = [&](v8f c) { return __builtin_bit_cast(i32x8, c) & 0x3bff3bff; };   // finite f16 pairs
  load(klo);
  for (u32 k0 = klo; k0 < khi; k0 += BK) {
    bar();
    #pragma unroll
    for (u32 i = 0; i < NS; i++) {   // K rows and V^T
      const u32 e = t + i * 96, kr = e % BK, c = (e / BK) * 8;
      if (e < BK * (D / 8)) {
        if (!(FA_X & 128) || k0 == klo) *(u32x4 *)(blk(LK + (c / 16) * 16 + kr / 2, kr & 1) + (c % 16) * 2) = rk[i];
        if (!(FA_X & 64) || k0 == klo) {
          #pragma unroll
          for (u32 i2 = 0; i2 < 8; i2++) ((u16 *)blk(LV + (kr / 16) * 65 + (c + i2) / 2, i2 & 1))[kr % 16] = (u16)(rv[i][i2 / 2] >> (16 * (i2 & 1)));
        }
      }
    }
    bar();
    if (k0 + BK < khi) load(k0 + BK);
    v8f sc[2] = {(v8f){0, 0, 0, 0, 0, 0, 0, 0}, (v8f){0, 0, 0, 0, 0, 0, 0, 0}};
    i32x8 xa = fin(o[0]), xb = fin(o[1]);
    for (u32 d0 = 0; d0 < D; d0 += 16) {
      i32x8 fa = xa;
      if (!(FA_X & 4)) fa = *(const i32x8 *)blk(LQ + w * 64 + (d0 / 16) * 8 + (l & 15) / 2, l & 1);
      for (u32 j = 0; j < 2; j++) {
        i32x8 fb = xb;
        if (!(FA_X & 4)) fb = *(const i32x8 *)blk(LK + (d0 / 16) * 16 + j * 8 + (l & 15) / 2, l & 1);
        if (FA_X & 1) sc[j] = xr(fa, fb, sc[j]); else sc[j] = wmma_f16(fa, fb, sc[j]);
      }
    }
    f32 tv[2][8];
    if constexpr (DG) {
      const f32 *dgp = a.table + ((u64)bid() * INK_NH + h) * (FA_DW * 16);
      const i32 wbase = (i32)pfirst - 1055;
      #pragma unroll
      for (u32 j = 0; j < 2; j++) {
        const i32 i = (i32)(k0 + j * 16 + (l & 15)) - wbase;
        if constexpr (DG == 2) {   // fast mode: f16 table, the 8 values of a lane in one b128
          const u32x4 raw = *(const u32x4 *)((const f16 *)a.table + ((u64)bid() * INK_NH + h) * (FA_DW * 16) + (u64)(i < 0 ? 0 : i) * 16 + (l >> 4) * 8);
          #pragma unroll
          for (u32 n = 0; n < 4; n++) {
            tv[j][2 * n] = (f32)__builtin_bit_cast(f16, (u16)(raw[n] & 0xffffu));
            tv[j][2 * n + 1] = (f32)__builtin_bit_cast(f16, (u16)(raw[n] >> 16));
          }
          continue;
        }
        const f32 *p = dgp + (u64)(i < 0 ? 0 : i) * 16 + (l >> 4) * 8;
        f32x4 lo = {0.5f, 0.25f, 0.125f, 1.0f}, hi = {0.5f, 0.25f, 0.125f, 1.0f};
        if (FA_X & 32) asm("" : "+v"(lo), "+v"(hi)); else { lo = *(const f32x4 *)p; hi = *(const f32x4 *)(p + 4); }
        tv[j][0] = lo.x; tv[j][1] = lo.y; tv[j][2] = lo.z; tv[j][3] = lo.w; tv[j][4] = hi.x; tv[j][5] = hi.y; tv[j][6] = hi.z; tv[j][7] = hi.w;
      }
    }
    // scores. FA_FM: a block that every query of the tile sees entirely (causal, window, valid rows) needs no masks:
    // all the blocks of a tile but the last one or two (and the first ones of a sliding window)
    f32 s2[2][DG ? 8 : 1];
    if constexpr (DG) {
      if (FM && q0 + BQ <= a.T && k0 + BK - 1 <= pfirst && !(a.swa && plast - k0 >= INK_SWA)) {
        for (u32 v = 0; v < 8; v++) for (u32 j = 0; j < 2; j++) s2[j][v] = sc[j][v] * scale + tv[j][v];
      } else
        for (u32 v = 0; v < 8; v++) {
          const u32 r = 2 * v + (l >> 4), qi = q0 + r, pq = a.pos0 + qi;
          for (u32 j = 0; j < 2; j++) {
            const u32 kp = k0 + j * 16 + (l & 15);
            const bool ok = qi < a.T && kp <= pq && !(a.swa && pq - kp >= INK_SWA);
            s2[j][v] = ok ? sc[j][v] * scale + tv[j][v] : -3.0e38f;
          }
        }
    }
    f32 al[8];
    for (u32 v = 0; v < 8; v++) {
      f32 s0, s1;
      if constexpr (DG) { s0 = s2[0][v]; s1 = s2[1][v]; }
      else {   // gather form: the scores of a row pair just before its softmax (no registers for 16 scores at once)
        const u32 r = 2 * v + (l >> 4), qi = q0 + r, pq = a.pos0 + qi;
        const f32 *tb = a.table + ((u64)(qi < a.T ? qi : 0) * INK_NH + h) * (INK_EXT + 1);
        f32 sg[2];
        for (u32 j = 0; j < 2; j++) {
          const u32 kp = k0 + j * 16 + (l & 15);
          const bool ok = qi < a.T && kp <= pq && !(a.swa && pq - kp >= INK_SWA);
          const u32 dist = pq - kp;
          sg[j] = ok ? sc[j][v] * scale + tb[dist < INK_EXT ? dist : INK_EXT] : -3.0e38f;
        }
        s0 = sg[0]; s1 = sg[1];
      }
      f32 p0, p1;
      if (FA_X & 256) { al[v] = 0.5f; p0 = s0 > -1.0e30f ? 0.01f : 0.0f; p1 = s1 > -1.0e30f ? 0.01f : 0.0f; ls[v] += p0; m[v] += p1; }
      else {
        f32 mx = __builtin_fmaxf(s0, s1);
        mx = __builtin_fmaxf(mx, shfl_xor(mx, 1)); mx = __builtin_fmaxf(mx, shfl_xor(mx, 2));
        mx = __builtin_fmaxf(mx, shfl_xor(mx, 4)); mx = __builtin_fmaxf(mx, shfl_xor(mx, 8));
        const f32 mn = __builtin_fmaxf(m[v], mx);
        al[v] = exp_(m[v] - mn);
        p0 = exp_(s0 - mn); p1 = exp_(s1 - mn);
        f32 rs = p0 + p1;
        rs += shfl_xor(rs, 1); rs += shfl_xor(rs, 2); rs += shfl_xor(rs, 4); rs += shfl_xor(rs, 8);
        ls[v] = ls[v] * al[v] + rs;
        m[v] = mn;
      }
      if ((FA_X & 512) && k0 != klo) { o[0][v] += p0; o[1][v] += p1; }
      else {
        ((u16 *)blk(LP + w * 16 + v, l >> 4))[l & 15] = __builtin_bit_cast(u16, (f16)p0);   // row r = 2 v + (l >> 4): r / 2 = v, r & 1 = l >> 4
        ((u16 *)blk(LP + w * 16 + 8 + v, l >> 4))[l & 15] = __builtin_bit_cast(u16, (f16)p1);
      }
    }
    for (u32 v = 0; v < 8; v++) for (u32 dt = 0; dt < 8; dt++) o[dt][v] *= al[v];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    xa = fin(sc[0]); xb = fin(sc[1]);
    for (u32 kc2 = 0; kc2 < 2; kc2++) {
      i32x8 pa = xa;
      if (!(FA_X & 8)) pa = *(const i32x8 *)blk(LP + w * 16 + kc2 * 8 + (l & 15) / 2, l & 1);
      for (u32 dt = 0; dt < 8; dt++) {
        i32x8 fb = xb;
        if (!(FA_X & 8)) fb = *(const i32x8 *)blk(LV + kc2 * 65 + dt * 8 + (l & 15) / 2, l & 1);
        if (FA_X & 2) o[dt] = xr(pa, fb, o[dt]); else o[dt] = wmma_f16(pa, fb, o[dt]);
      }
    }
  }
  if (FA_X) {   // keep every LDS store of the variants alive
    sync();
    u32 z = t * 7; asm("" : "+v"(z));
    for (u32 i = 0; i < 4; i++) o[0][0] += (f32)(((const u16 *)lsb)[(z + i * 7919) % (LO + LH * 32) / 2] & 3);
  }
  for (u32 v = 0; v < 8; v++) {
    const u32 r = 2 * v + (l >> 4), qi = q0 + r;
    if (qi >= a.T) continue;
    const f32 il = 1.0f / ls[v];
    if (a.ob) {   // fused output gate (as k_gate_b) and bf16 conversion for the output projection (as k_f2bf_b)
      for (u32 dt = 0; dt < 8; dt++) {
        const u64 ix = (u64)qi * INK_QD + h * D + dt * 16 + (l & 15);
        f32 ov = o[dt][v] * il;
        asm("" : "+v"(ov));
        a.ob[ix] = (bf16)f2bf(ov * sigmoid(a.G[ix]));
      }
    } else
      for (u32 dt = 0; dt < 8; dt++) a.out[(u64)qi * INK_QD + h * D + dt * 16 + (l & 15)] = o[dt][v] * il;
  }
}

#if FA_X == 0
HD_KERNEL HD_BLOCK(96) void k_fa_b(fab_args a) { fa_body<0>(a); }
#else
HD_KERNEL HD_BLOCK(96) void k_fa_b(fab_args a) { }   // (a variant may need scratch in the gather form, which the loader refuses)
#endif
HD_KERNEL HD_BLOCK(96) void k_fa_d(fab_args a) { fa_body<1>(a); }
// fast mode (INK_FAST=1, not bit-identical): the diagonal table in f16 (k_tab_h), half the bytes written and read
HD_KERNEL HD_BLOCK(96) void k_fa_h(fab_args a) { fa_body<2>(a); }
// the diagonal table of a query tile x head: grid (tiles, NH). A thread owns one query (t % 16 = (l >> 4) * 8 + v) and
// walks the key slots; per value the chain of k_prep_b (mul, 15 fma in ascending feature order, minus the sink).
HD_DEV f32 nf(f32 x) { asm("" : "+v"(x)); return x; }   // value barrier: no contraction / re-association across it
struct tabd_args { const f32 *rr, *sink, *relbias; f32 *D; u32 pos0, T, lds; };
template <int H> HD_DEV void tabd_body(tabd_args a) {
  const u32 t = tid(), h = bidy(), q0 = bid() * 16, hv = t % 16, q = q0 + 2 * (hv % 8) + hv / 8;
  if (q >= a.T) return;
  f32 r[INK_NREL];
  #pragma unroll
  for (u32 i = 0; i < INK_NREL; i++) r[i] = a.rr[((u64)q * INK_NH + h) * INK_NREL + i];
  const f32 sk = a.sink[(u64)q * a.lds + h];
  const i32 pq = (i32)(a.pos0 + q), wbase = (i32)(a.pos0 + q0) - 1055;
  f32 *dg = a.D + ((u64)bid() * INK_NH + h) * (FA_DW * 16);
  f32 acc = 0.0f; (void)acc;
  for (u32 x = t; x < FA_DW * 16; x += 256) {
    const i32 kpos = wbase + (i32)(x / 16), e = pq - kpos;
    if (e < 0 || kpos < 0) continue;   // a key after the query, or before position 0 (never read: half of the slots of the first 1055 positions)
    f32 v = nf(0.0f);
#ifdef TAB_X   // timing only (scripts/fax.sh 0 with FAXD=-DTAB_X=n): 1 = the stores without the chains, 3 = the chains with one store per thread, 4 = every store to the same 1 KB
    if (TAB_X == 1) { dg[x] = nf((f32)e - sk); continue; }
#endif
    if (e < (i32)INK_EXT) {
      const f32 *b = a.relbias + (u32)e * INK_NREL;
      v = nf(b[0] * r[0]);
      #pragma unroll
      for (u32 i = 1; i < INK_NREL; i++) v = nf(__builtin_fmaf(b[i], r[i], v));
    }
#ifdef TAB_X
    if (TAB_X == 3) { acc = nf(acc + v); if (x == t) dg[x] = nf(acc - sk); continue; }   // the chains kept alive, one store per thread
    if (TAB_X == 4) { dg[x & 255] = nf(v - sk); continue; }   // every store to the same 1 KB
#endif
    if constexpr (H) ((f16 *)a.D)[((u64)bid() * INK_NH + h) * (FA_DW * 16) + x] = (f16)nf(v - sk); else dg[x] = nf(v - sk);
  }
#ifdef TAB_X
  if (TAB_X == 3) dg[t + 256] = acc;
#endif
}
HD_KERNEL HD_BLOCK(256) void k_tab_d(tabd_args a) { tabd_body<0>(a); }
HD_KERNEL HD_BLOCK(256) void k_tab_h(tabd_args a) { tabd_body<1>(a); }

// ======================================================================== lm_head screening (decode)
// The head is 926 MB of BF16 per token. Screen it with an int8 copy (half the bytes) and a rigorous per-row error
// bound, then recompute exactly (same op sequence as k_mv_bf16) only the rows that can still reach the sampling
// window. Every row that matters gets the bit-exact logit; the others are provably below the window.
// build (once at load): grid ceil(V/8), wave per row. q = round(w / s), s = amax / 127;
// bd = 1.02 * ||w - q s||_2 + 1e-3 * ||w||_2  (quantization error + float accumulation slack of both dot products)
// The int8 copy q is stored as two planes, q = 8 hi + lo: hi on 5 bits (signed), lo on 3 bits (unsigned), 8 weights per
// 5-byte / 3-byte group. Stage 1 reads only the hi plane (31 % of the BF16 bytes) with q ~ 8 hi + 3.5; stage 2 adds the
// lo plane for the rows stage 1 could not exclude; the exact pass recomputes what stage 2 could not exclude.
// (4 bits are not enough: the bound then excludes nothing.)
// bd1 / bd2 = 1.02 * ||w - approx||_2 + 1e-3 * ||w||_2 for the stage-1 / stage-2 approximation.
#define HEAD_HB (INK_D / 8 * 5)
#define HEAD_LB (INK_D / 8 * 3)
HD_KERNEL HD_BLOCK(256) void k_head_q(const bf16 *W, u8 *H, u8 *Lo, f32 *sc, f32 *bd1, f32 *bd2, f32 QL) {
  const u32 n = bid() * 8 + tid() / 32, l = lane();
  if (n >= INK_V) return;
  const bf16 *row = W + (u64)n * INK_D;
  f32 am = 0;
  for (u32 k = l * 8; k < INK_D; k += 256) for (u32 i = 0; i < 8; i++) am = __builtin_fmaxf(am, __builtin_fabsf(bf(row[k + i])));
  am = wave_max(am);
  const f32 s = am / QL, inv = am > 0 ? QL / am : 0.0f;
  f32 e1 = 0, e2 = 0, w2 = 0;
  for (u32 k = l * 8; k < INK_D; k += 256) {
    u64 ph = 0; u32 pl = 0;
    for (u32 i = 0; i < 8; i++) {
      const f32 w = bf(row[k + i]);
      f32 qf = __builtin_roundf(w * inv);
      qf = __builtin_fminf(__builtin_fmaxf(qf, -QL), QL);
      const i32 q = (i32)qf, hi = q >> 3, lo = q & 7;
      const f32 d2 = w - qf * s, d1 = w - ((f32)(8 * hi) + 3.5f) * s;
      e2 += d2 * d2; e1 += d1 * d1; w2 += w * w;
      ph |= (u64)((u32)hi & 31u) << (5 * i); pl |= (u32)lo << (3 * i);
    }
    u8 *h = H + (u64)n * HEAD_HB + k / 8 * 5, *lo = Lo + (u64)n * HEAD_LB + k / 8 * 3;
    *(u32 *)h = (u32)ph; h[4] = (u8)(ph >> 32);
    *(u16 *)lo = (u16)pl; lo[2] = (u8)(pl >> 16);
  }
  e1 = wave_sum(e1); e2 = wave_sum(e2); w2 = wave_sum(w2);
  if (l == 0) {
    sc[n] = s;
    bd1[n] = 1.02f * __builtin_sqrtf(e1) + 1.0e-3f * __builtin_sqrtf(w2);
    bd2[n] = 1.02f * __builtin_sqrtf(e2) + 1.0e-3f * __builtin_sqrtf(w2);
  }
}
// 8 signed 5-bit values of a hi group (two overlapping 4-byte loads: bits 0..31 and 24..55)
struct i8v { i32 v[8]; };
HD_DEV i8v head_hi(const u8 *g) {
  const u32 w0 = *(const u32 *)g, w1 = *(const u32 *)(g + 3);
  i8v r;
  for (u32 i = 0; i < 6; i++) r.v[i] = (i32)(w0 << (27 - 5 * i)) >> 27;
  r.v[6] = (i32)(w1 << 21) >> 27; r.v[7] = (i32)(w1 << 16) >> 27;
  return r;
}
// stage 1: ap[n] = 8 s sum_k hi x (the + 3.5 s sum x term is added by the users: thr[2] = 3.5 sum x)
HD_KERNEL HD_BLOCK(256) void k_head_s1(const u8 *H, const f32 *sc, const f32 *x, f32 *ap) {
  const u32 n = bid() * 8 + tid() / 32, l = lane();
  if (n >= INK_VU) return;
  const u8 *row = H + (u64)n * HEAD_HB;
  f32 acc = 0;
  for (u32 k = l * 8; k < INK_D; k += 256) {
    const i8v h = head_hi(row + k / 8 * 5);
    const f32x4 x0 = *(const f32x4 *)(x + k), x1 = *(const f32x4 *)(x + k + 4);
    const f32 xv[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
    for (u32 i = 0; i < 8; i++) acc += (f32)h.v[i] * xv[i];
  }
  acc = wave_sum(acc);
  if (l == 0) ap[n] = acc * (8.0f * sc[n]);
}
// stage-1 threshold: thr[0] = softcap(max (a1 - B1)) - delta - slack, thr[1] = ||x|| (rounded up), thr[2] = 3.5 sum x
HD_KERNEL HD_BLOCK(1024) void k_head_t1(const f32 *ap, const f32 *sc, const f32 *bd, const f32 *x, f32 *thr, f32 delta) {
  HD_SHARED f32 red[32], red2[32];
  const u32 t = tid(), w = t / 32;
  f32 ss = 0, sx = 0;
  for (u32 i = t; i < INK_D; i += 1024) { ss += x[i] * x[i]; sx += x[i]; }
  ss = wave_sum(ss); sx = wave_sum(sx);
  if (lane() == 0) { red[w] = ss; red2[w] = sx; }
  sync();
  f32 tot = 0, tx = 0;
  for (u32 i = 0; i < 32; i++) { tot += red[i]; tx += red2[i]; }
  const f32 xn = __builtin_sqrtf(tot) * 1.001f, sxm = 3.5f * tx;
  sync();
  f32 best = -3.0e38f;
  for (u32 i = t; i < INK_VU; i += 1024) best = __builtin_fmaxf(best, ap[i] + sc[i] * sxm - bd[i] * xn);
  best = wave_max(best);
  if (lane() == 0) red[w] = best;
  sync();
  if (t == 0) {
    for (u32 i = 1; i < 32; i++) best = __builtin_fmaxf(best, red[i]);
    thr[0] = tanh_(best * (1.0f / INK_SOFTCAP)) * INK_SOFTCAP - delta - 2.0e-3f;
    thr[1] = xn; thr[2] = sxm;
  }
}
// stage 2: rows stage 1 could not exclude get the full int8 approximation, the others -3e38 (never candidates again)
HD_KERNEL HD_BLOCK(256) void k_head_s2(const u8 *H, const u8 *Lo, const f32 *sc, const f32 *bd1, const f32 *x, const f32 *thr, f32 *ap) {
  const u32 n = bid() * 8 + tid() / 32, l = lane();
  if (n >= INK_VU) return;
  const f32 hi1 = ap[n] + sc[n] * thr[2] + bd1[n] * thr[1];
  if (!(tanh_(hi1 * (1.0f / INK_SOFTCAP)) * INK_SOFTCAP >= thr[0])) { if (l == 0) ap[n] = -3.0e38f; return; }
  const u8 *rh = H + (u64)n * HEAD_HB, *rl = Lo + (u64)n * HEAD_LB;
  f32 acc = 0;
  for (u32 k = l * 8; k < INK_D; k += 256) {
    const i8v h = head_hi(rh + k / 8 * 5);
    const u32 vl = *(const u32 *)(rl + k / 8 * 3);
    const f32x4 x0 = *(const f32x4 *)(x + k), x1 = *(const f32x4 *)(x + k + 4);
    const f32 xv[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
    for (u32 i = 0; i < 8; i++) acc += (f32)(h.v[i] * 8 + (i32)((vl >> (3 * i)) & 7u)) * xv[i];
  }
  acc = wave_sum(acc);
  if (l == 0) ap[n] = acc * sc[n];
}
// threshold: 1 WG of 1024. thr[0] = softcap(max_r (ap - B_r)) - delta - slack, thr[1] = ||x|| (rounded up); B_r = bd[r] * ||x||
HD_KERNEL HD_BLOCK(1024) void k_head_t(const f32 *ap, const f32 *bd, const f32 *x, f32 *thr, f32 delta) {
  HD_SHARED f32 red[32];
  const u32 t = tid(), w = t / 32;
  f32 ss = 0;
  for (u32 i = t; i < INK_D; i += 1024) ss += x[i] * x[i];
  ss = wave_sum(ss);
  if (lane() == 0) red[w] = ss;
  sync();
  f32 tot = 0;
  for (u32 i = 0; i < 32; i++) tot += red[i];
  const f32 xn = __builtin_sqrtf(tot) * 1.001f;
  sync();
  f32 best = -3.0e38f;
  for (u32 i = t; i < INK_VU; i += 1024) best = __builtin_fmaxf(best, ap[i] - bd[i] * xn);
  best = wave_max(best);
  if (lane() == 0) red[w] = best;
  sync();
  if (t == 0) {
    for (u32 i = 1; i < 32; i++) best = __builtin_fmaxf(best, red[i]);
    thr[0] = tanh_(best * (1.0f / INK_SOFTCAP)) * INK_SOFTCAP - delta - 2.0e-3f;
    thr[1] = xn;
  }
}
// exact pass: grid ceil(VU/8), wave per row. Candidate rows get the k_mv_bf16 dot product, the others -3e38.
HD_KERNEL HD_BLOCK(256) void k_head_x(const bf16 *W, const f32 *x, const f32 *ap, const f32 *bd, const f32 *thr, f32 *y, u8 *flag) {
  const u32 n = bid() * 8 + tid() / 32, l = lane();
  if (n >= INK_VU) return;
  const f32 hi = ap[n] + bd[n] * thr[1];
  const bool cand = tanh_(hi * (1.0f / INK_SOFTCAP)) * INK_SOFTCAP >= thr[0];
  if (l == 0) flag[n] = cand;
  if (!cand) { if (l == 0) y[n] = -3.0e38f; return; }
  const bf16 *row = W + (u64)n * INK_D;
  f32 acc = 0;
  for (u32 k = l * 8; k < INK_D; k += 256) {
    const u32x4 v = *(const u32x4 *)(row + k);
    const f32x4 x0 = *(const f32x4 *)(x + k), x1 = *(const f32x4 *)(x + k + 4);
    acc += __builtin_bit_cast(f32, v.x << 16) * x0.x; acc += __builtin_bit_cast(f32, v.x & 0xffff0000u) * x0.y;
    acc += __builtin_bit_cast(f32, v.y << 16) * x0.z; acc += __builtin_bit_cast(f32, v.y & 0xffff0000u) * x0.w;
    acc += __builtin_bit_cast(f32, v.z << 16) * x1.x; acc += __builtin_bit_cast(f32, v.z & 0xffff0000u) * x1.y;
    acc += __builtin_bit_cast(f32, v.w << 16) * x1.z; acc += __builtin_bit_cast(f32, v.w & 0xffff0000u) * x1.w;
  }
  acc = wave_sum(acc);
  if (l == 0) y[n] = acc;
}

// ======================================================================== lossless 12-bit BF16 (decode matvecs)
// A BF16 weight is sign(1) exp(8) mant(7). Within a row the exponents span < 15 binades for 99.9 % of the weights, so a
// weight is stored as c = [sign | e4 = exp - (rowmax - 15) | mant] on 12 bits, 8 weights per 12-byte group: 25 % fewer
// bytes from DRAM, the decoded f32 is bit-identical. A group holding a weight that does not fit (e4 outside 1..15, zero)
// has e4 == 0 in its first code and the index of its 16 raw bytes (overflow array) in its second word.
typedef u32 u32x3 __attribute__((ext_vector_type(3)));
struct g8 { u32 b[8]; };
HD_DEV g8 p12_decode(const u8 *grp, u32 base, const u8 *ovf) {
  const u32x3 w = *(const u32x3 *)grp;
  g8 r;
  u32 t[8];
  t[0] = w.x << 16; t[1] = w.x << 4; t[2] = (w.x >> 8) | (w.y << 24); t[3] = w.y << 12;
  t[4] = w.y; t[5] = (w.y >> 12) | (w.z << 20); t[6] = w.z << 8; t[7] = w.z >> 4;
  for (u32 i = 0; i < 8; i++) r.b[i] = (((t[i] & 0x07ff0000u) + base) | ((t[i] << 4) & 0x80000000u));
  if ((w.x & 0x780u) == 0) {   // rare: raw group
    const u32x4 v = *(const u32x4 *)(ovf + (u64)w.y * 16);
    r.b[0] = v.x << 16; r.b[1] = v.x & 0xffff0000u; r.b[2] = v.y << 16; r.b[3] = v.y & 0xffff0000u;
    r.b[4] = v.z << 16; r.b[5] = v.z & 0xffff0000u; r.b[6] = v.w << 16; r.b[7] = v.w & 0xffff0000u;
  }
  return r;
}
// dense: same lane/element mapping and fma chain as k_mv_bf16 (lane l: 8 contiguous weights at l*8 + 256 i)
HD_KERNEL HD_BLOCK(256) void k_mv_p12(const u8 *P, const u32 *rb, const u8 *ovf, const f32 *x, f32 *y, u32 N, u32 K) {
  const u32 n = bid() * 8 + tid() / 32, l = lane();
  if (n >= N) return;
  const u8 *row = P + (u64)n * (K / 8 * 12);
  const u32 base = rb[n];
  f32 acc = 0;
  for (u32 k = l * 8; k < K; k += 256) {
    const g8 g = p12_decode(row + (k / 8) * 12, base, ovf);
    const f32x4 x0 = *(const f32x4 *)(x + k), x1 = *(const f32x4 *)(x + k + 4);
    acc = __builtin_fmaf(x0.x, __builtin_bit_cast(f32, g.b[0]), acc); acc = __builtin_fmaf(x0.y, __builtin_bit_cast(f32, g.b[1]), acc);
    acc = __builtin_fmaf(x0.z, __builtin_bit_cast(f32, g.b[2]), acc); acc = __builtin_fmaf(x0.w, __builtin_bit_cast(f32, g.b[3]), acc);
    acc = __builtin_fmaf(x1.x, __builtin_bit_cast(f32, g.b[4]), acc); acc = __builtin_fmaf(x1.y, __builtin_bit_cast(f32, g.b[5]), acc);
    acc = __builtin_fmaf(x1.z, __builtin_bit_cast(f32, g.b[6]), acc); acc = __builtin_fmaf(x1.w, __builtin_bit_cast(f32, g.b[7]), acc);
  }
  acc = wave_sum(acc);
  if (l == 0) y[n] = acc;
}
// experts: same mapping and chain as k_mv_bf16x (lane l: weights l + 32 i, ascending). Groups are stored lane-strided:
// group (j, l) at (j * 32 + l) * 12 holds the weights l + 32 * (8 j + m), m = 0..7 (padded past K).
// x for k_mv_p12x, lane-contiguous: xp[e][l * (K / 32) + i] = x[e][l + 32 i]; grid ne * K / 256
HD_KERNEL HD_BLOCK(256) void k_xperm(const f32 *x, f32 *xp, u32 K, u32 n) {
  const u32 i = bid() * 256 + tid();
  if (i >= n) return;
  const u32 e = i / K, k = i % K;
  xp[e * K + (k % 32) * (K / 32) + k / 32] = x[i];
}
struct mvp_args { const u8 *P; const u32 *rb; const u8 *ovf; const u32 *sel; const f32 *xp; f32 *out; u32 N, K, xs; };
HD_KERNEL HD_BLOCK(256) void k_mv_p12x(mvp_args a) {
  const u32 n = bid() * 8 + tid() / 32, l = lane(), e = bidy();
  if (n >= a.N) return;
  const u32 per = a.K / 32, G = (per + 7) / 8;
  const u64 r = (u64)a.sel[e] * a.N + n;
  const u8 *row = a.P + r * (G * 32 * 12);
  const u32 base = a.rb[r];
  const f32 *x = a.xp + (u64)e * a.xs + l * per;
  f32 acc = 0;
  for (u32 j = 0; j < G; j++) {
    const g8 g = p12_decode(row + (j * 32 + l) * 12, base, a.ovf);
    const f32x4 x0 = *(const f32x4 *)(x + 8 * j), x1 = *(const f32x4 *)(x + 8 * j + 4);
    const f32 xv[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
    for (u32 m = 0; m < 8; m++) if (8 * j + m < per) acc = __builtin_fmaf(xv[m], __builtin_bit_cast(f32, g.b[m]), acc);
  }
  acc = wave_sum(acc);
  if (l == 0) a.out[(u64)e * a.N + n] = acc;
}

// ======================================================================== prefill: bf16 activations converted once
// xb[t][k] = bf16(x[t * ldx + k]); grid (ceil(K / 2048), T), 8 values per thread
HD_KERNEL HD_BLOCK(256) void k_f2bf_b(const f32 *x, bf16 *xb, u32 K, u32 ldx) {
  const u32 k = (bid() * 256 + tid()) * 8, t = bidy();
  if (k >= K) return;
  const f32 *p = x + (u64)t * ldx + k;
  const f32x4 a = *(const f32x4 *)p, b = *(const f32x4 *)(p + 4);
  *(u32x4 *)(xb + (u64)t * K + k) = (u32x4){ f2bf(a.x) | (f2bf(a.y) << 16), f2bf(a.z) | (f2bf(a.w) << 16),
                                             f2bf(b.x) | (f2bf(b.y) << 16), f2bf(b.z) | (f2bf(b.w) << 16) };
}
// k_gemm_bf16 with the activations already in bf16 ([T][K] dense): half the activation bytes, no conversion per tile
HD_KERNEL HD_BLOCK(256) void k_gemm_bb(const bf16 *Xb, const bf16 *Wt, f32 *Y, u32 T, u32 N, u32 K, u32 ldy) {
  // 64-wide K blocks (half the barriers of 32), and the next block's loads are issued before the WMMAs of the current
  // one so the memory latency overlaps the compute. Same accumulation order per element.
  constexpr u32 BM = 128, BN = 128, BK = 64, LD = BK + 8;
  HD_SHARED u16 As[BM * LD];
  HD_SHARED u16 Bs[BN * LD];
  const u32 t = tid(), w = t / 32, l = lane(), wm = w / 4, wn = w % 4;
  const u32 m0 = bid() * BM, n0 = bidy() * BN;
  const u32 ar = t / 2, ac = (t % 2) * 32;
  const bool av = m0 + ar < T, bv = n0 + ar < N;
  const bf16 *ap = Xb + (u64)(m0 + ar) * K + ac;
  const bf16 *bp = Wt + (u64)(n0 + ar) * K + ac;
  v8f acc[4][2];
  for (u32 i = 0; i < 4; i++) for (u32 j = 0; j < 2; j++) acc[i][j] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
  u32x4 xa[4], wb[4];
  for (u32 i = 0; i < 4; i++) { xa[i] = av ? *(const u32x4 *)(ap + i * 8) : (u32x4){0, 0, 0, 0}; wb[i] = bv ? *(const u32x4 *)(bp + i * 8) : (u32x4){0, 0, 0, 0}; }
  for (u32 k0 = 0; k0 < K; k0 += BK) {
#ifndef EXP_NOBAR
    sync();
#endif
    for (u32 i = 0; i < 4; i++) { *(u32x4 *)(As + ar * LD + ac + i * 8) = xa[i]; *(u32x4 *)(Bs + ar * LD + ac + i * 8) = wb[i]; }
#ifndef EXP_NOBAR
    sync();
#endif
#ifndef EXP_NOLOAD
    if (k0 + BK < K)
#else
    if (k0 == 0xffffffffu)
#endif
      for (u32 i = 0; i < 4; i++) {
        xa[i] = av ? *(const u32x4 *)(ap + k0 + BK + i * 8) : (u32x4){0, 0, 0, 0};
        wb[i] = bv ? *(const u32x4 *)(bp + k0 + BK + i * 8) : (u32x4){0, 0, 0, 0};
      }
    for (u32 kk = 0; kk < BK; kk += 16) {
      i32x8 a[4], b[2];
      for (u32 i = 0; i < 4; i++) a[i] = *(const i32x8 *)(As + (wm * 64 + i * 16 + (l & 15)) * LD + kk);
      for (u32 j = 0; j < 2; j++) b[j] = *(const i32x8 *)(Bs + (wn * 32 + j * 16 + (l & 15)) * LD + kk);
#ifndef EXP_NOWMMA
      for (u32 i = 0; i < 4; i++) for (u32 j = 0; j < 2; j++) acc[i][j] = wmma_bf16(a[i], b[j], acc[i][j]);
#else
      for (u32 i = 0; i < 4; i++) for (u32 j = 0; j < 2; j++) acc[i][j][0] += __builtin_bit_cast(f32, a[i][0] ^ b[j][1]);
#endif
    }
  }
  for (u32 i = 0; i < 4; i++)
    for (u32 j = 0; j < 2; j++) {
      const u32 n = n0 + wn * 32 + j * 16 + (l & 15);
      for (u32 v = 0; v < 8; v++) {
        const u32 m = m0 + wm * 64 + i * 16 + 2 * v + (l >> 4);
        if (m < T && n < N) Y[(u64)m * ldy + n] = acc[i][j][v];
      }
    }
}

// ======================================================================== prefill: split loop controller (per token = grid y)
HD_KERNEL HD_BLOCK(256) void k_ctl_h_b(const f32 *cur, const f32 *msg, const bf16 *down, f32 *h, u32 ldc, u32 ldm) {
  cur += (u64)bidy() * ldc; msg += (u64)bidy() * ldm; h += bidy() * INK_RANK;
  HD_SHARED f32 red[2][8];
  HD_SHARED f32 g[2 * INK_D];
  const u32 t = tid(), w = t / 32, l = lane();
  f32 c[9], m[9];
  for (u32 i = 0; i < 9; i++) { c[i] = cur[t + i * 256]; m[i] = msg[t + i * 256]; }
  f32 s1 = c[0] * c[0], s2 = m[0] * m[0];
  for (u32 i = 1; i < 9; i++) { s1 = __builtin_fmaf(c[i], c[i], s1); s2 = __builtin_fmaf(m[i], m[i], s2); }
  s1 = wave_sum(s1); s2 = wave_sum(s2);
  if (l == 0) { red[0][w] = s1; red[1][w] = s2; }
  sync();
  f32 sq = __builtin_amdgcn_sqrtf(__builtin_fmaf(sum8f(red[0]), 1.0f / INK_D, INK_EPS));
  asm("" : "+v"(sq));   // opaque: keep v_sqrt + v_rcp (the reference), do not let it fold into v_rsq
  const f32 r1 = __builtin_amdgcn_rcpf(sq);
  const f32 r2 = __builtin_amdgcn_rsqf(__builtin_fmaf(sum8f(red[1]), 1.0f / INK_D, INK_EPS));
  for (u32 i = 0; i < 9; i++) { g[t + i * 256] = c[i] * r1; g[INK_D + t + i * 256] = m[i] * r2; }
  sync();
  const u32 r = bid() * 8 + w;
  const bf16 *row = down + (u64)r * 2 * INK_D;
  f32 acc = 0;
  for (u32 k0 = 0; k0 < 2 * INK_D / 32; k0 += 16) {   // 16 loads issued together, same ascending chain
    u16 wv[16]; f32 gv[16];
    for (u32 i = 0; i < 16; i++) { wv[i] = row[l + (k0 + i) * 32]; gv[i] = g[l + (k0 + i) * 32]; }
    for (u32 i = 0; i < 16; i++) acc = __builtin_fmaf(bf(wv[i]), gv[i], acc);
  }
  acc = wave_sum(acc);
  if (l == 0) h[r] = acc;
}
HD_KERNEL HD_BLOCK(256) void k_ctl_o_b(const f32 *cur, const f32 *msg, const bf16 *gain, const bf16 *forget, const f32 *h, f32 *out, u32 ldc, u32 ldm) {
  cur += (u64)bidy() * ldc; msg += (u64)bidy() * ldm; h += bidy() * INK_RANK; out += (u64)bidy() * INK_D;
  HD_SHARED f32 hs[INK_RANK];
  const u32 t = tid(), n = bid() * 256 + t;
  if (t < INK_RANK) hs[t] = h[t];
  sync();
  // gain chain: the order the reference build's reassociation produced (forget chain is plain ascending)
  static constexpr u8 go[INK_RANK] = { 15, 7, 23, 31, 39, 47, 55, 63, 11, 3, 19, 27, 35, 43, 51, 59, 13, 5, 21, 29, 37, 45, 53, 61,
    9, 1, 17, 25, 33, 41, 49, 57, 14, 6, 22, 30, 38, 46, 54, 62, 10, 2, 18, 26, 34, 42, 50, 58, 12, 4, 20, 28, 36, 44, 52, 60,
    8, 0, 16, 24, 32, 40, 48, 56 };
  u16 gw[INK_RANK], fw[INK_RANK]; f32 hv[INK_RANK];   // whole rows loaded up front (8 x 16-byte loads each)
  for (u32 i = 0; i < INK_RANK / 8; i++) {
    const u32x4 gg = *(const u32x4 *)(gain + (u64)n * INK_RANK + i * 8), ff = *(const u32x4 *)(forget + (u64)n * INK_RANK + i * 8);
    const u32 gs[4] = { gg.x, gg.y, gg.z, gg.w }, fs[4] = { ff.x, ff.y, ff.z, ff.w };
    for (u32 j = 0; j < 4; j++) { gw[i * 8 + 2 * j] = (u16)gs[j]; gw[i * 8 + 2 * j + 1] = (u16)(gs[j] >> 16);
                                  fw[i * 8 + 2 * j] = (u16)fs[j]; fw[i * 8 + 2 * j + 1] = (u16)(fs[j] >> 16); }
  }
  for (u32 k = 0; k < INK_RANK; k++) hv[k] = hs[k];
  f32 a = 0, b = 0;
  for (u32 k = 0; k < INK_RANK; k++) {
    a = __builtin_fmaf(bf(gw[go[k]]), hv[go[k]], a);
    b = __builtin_fmaf(bf(fw[k]), hv[k], b);
  }
  const f32 ga = tanh_ctl(a), fo = tanh_ctl(b);
  const f32 c = cur[n], m = msg[n];
  out[n] = __builtin_fmaf(-c, fo, __builtin_fmaf(ga, m, c));
}

// ======================================================================== prefill: parallel short conv (+ fused combine / residual)
// The causal conv only depends on the INPUTS of the 3 previous tokens, so tokens are independent: grid
// (C / 256, ceil(T / 32)), a thread = one channel x 32 tokens, rolling window started 3 tokens before its tile
// (from the conv state for the first tile). Tile 0 also writes the new state (it is the only reader of the old one).
// x(t) = cur[t * ldc + c], or, when dn != null, the MoE combine of token t (same expression as k_combine_b).
// out[t * C + c] = conv(x) (same expression as k_conv_b), + res[t * C + c] when res != null (same as k_add).
struct convp_args { const f32 *cur, *w, *dyn; f32 *st, *out; const f32 *dn, *ew, *res; u32 C, nh, T, ldc, ldd; const u64 *stp; u32 soff; };
HD_DEV f32 convp_x(const convp_args &a, u32 c, i32 t) {
  if (t < 0) return a.st[c * 3 + (u32)(t + 3)];
  if (a.dn) {
    const f32 *d = a.dn + (u64)t * INK_TOPK * INK_D, *ww = a.ew + (u32)t * INK_TOPK;
    f32 o = d[c] * ww[0];
    for (u32 e = 1; e < INK_TOPK; e++) o = o + d[e * INK_D + c] * ww[e];
    return o;
  }
  return a.cur[(u64)t * a.ldc + c];
}
HD_KERNEL HD_BLOCK(256) void k_conv_p(convp_args a) {
  constexpr u32 TT = 32;
  const u32 c = bid() * 256 + tid();
  if (c >= a.C) return;
  const i32 t0 = (i32)(bidy() * TT), t1 = t0 + (i32)TT < (i32)a.T ? t0 + (i32)TT : (i32)a.T;
  const f32 w0 = a.w[c * 4 + 0], w1 = a.w[c * 4 + 1], w2 = a.w[c * 4 + 2], w3 = a.w[c * 4 + 3];
  const u32 h = a.dyn ? c / (a.C / a.nh) : 0;
  if (a.stp) {   // rows of different sequences (batched decode): one token each, with its own state (stp[t] + soff)
    for (i32 t = t0; t < t1; t++) {
      f32 *st = (f32 *)a.stp[t] + a.soff;
      const f32 x0 = st[c * 3 + 0], x1 = st[c * 3 + 1], x2 = st[c * 3 + 2], x3 = convp_x(a, c, t);
      f32 o = 0;
      o += x0 * w0; o += x1 * w1; o += x2 * w2; o += x3 * w3;
      f32 n = 5.0f;
      if (a.dyn) {
        const f32 *dd = a.dyn + (u64)t * a.ldd + h * 4;
        o += x3 * dd[0]; o += x2 * dd[1]; o += x1 * dd[2]; o += x0 * dd[3];
        n = 9.0f;
      }
      f32 r = (x3 + o) * (1.0f / __builtin_sqrtf(n));
      if (a.res) { const f32 rv = a.res[(u64)t * a.C + c]; asm("" : "+v"(r)); r = rv + r; }
      a.out[(u64)t * a.C + c] = r;
      st[c * 3 + 0] = x1; st[c * 3 + 1] = x2; st[c * 3 + 2] = x3;
    }
    return;
  }
  f32 x0 = convp_x(a, c, t0 - 3), x1 = convp_x(a, c, t0 - 2), x2 = convp_x(a, c, t0 - 1);
  for (i32 t = t0; t < t1; t++) {
    const f32 x3 = convp_x(a, c, t);
    f32 o = 0;
    o += x0 * w0; o += x1 * w1; o += x2 * w2; o += x3 * w3;
    f32 n = 5.0f;
    if (a.dyn) {
      const f32 *dd = a.dyn + (u64)t * a.ldd + h * 4;
      o += x3 * dd[0]; o += x2 * dd[1]; o += x1 * dd[2]; o += x0 * dd[3];
      n = 9.0f;
    }
    f32 r = (x3 + o) * (1.0f / __builtin_sqrtf(n));
    if (a.res) { const f32 rv = a.res[(u64)t * a.C + c]; asm("" : "+v"(r)); r = rv + r; }
    a.out[(u64)t * a.C + c] = r;
    x0 = x1; x1 = x2; x2 = x3;
  }
  if (bidy() == 0) {   // new state = inputs of the last 3 tokens (old state entries when T < 3)
    const i32 T = (i32)a.T;
    const f32 n0 = convp_x(a, c, T - 3), n1 = convp_x(a, c, T - 2), n2 = convp_x(a, c, T - 1);
    a.st[c * 3 + 0] = n0; a.st[c * 3 + 1] = n1; a.st[c * 3 + 2] = n2;
  }
}

// router logits for a token chunk: grid (NE / 16, ceil(T / 64)), a wave keeps 2 expert rows in registers and walks 64
// tokens (the f32 router matrix is read once per chunk instead of once per token). Per logit: the same lane chains
// (k = l + 32 i, ascending fma) and the same wave_sum as k_mv_f32_b: bit-identical.
HD_KERNEL HD_BLOCK(256) void k_router_mm(const f32 *W, const f32 *x, f32 *y, u32 T) {
  constexpr u32 KI = INK_D / 32, TT = 64;
  const u32 w = tid() / 32, l = lane();
  const u32 n0 = bid() * 16 + w * 2;
  f32 w0[KI], w1[KI];
  for (u32 i = 0; i < KI; i++) { w0[i] = W[(u64)n0 * INK_D + l + i * 32]; w1[i] = W[(u64)(n0 + 1) * INK_D + l + i * 32]; }
  const u32 t0 = bidy() * TT, t1 = t0 + TT < T ? t0 + TT : T;
  for (u32 r = t0; r < t1; r++) {
    const f32 *xr = x + (u64)r * INK_D;
    f32 xv[KI];
    for (u32 i = 0; i < KI; i++) xv[i] = xr[l + i * 32];
    f32 a0 = 0, a1 = 0;
    for (u32 i = 0; i < KI; i++) { a0 = __builtin_fmaf(xv[i], w0[i], a0); a1 = __builtin_fmaf(xv[i], w1[i], a1); }
    a0 = wave_sum(a0); a1 = wave_sum(a1);
    if (l == 0) { y[(u64)r * INK_NE + n0] = a0; y[(u64)r * INK_NE + n0 + 1] = a1; }
  }
}

// ======================================================================== prefill: parallel expert grouping
// Same output as k_moe_sort (lst = assignments sorted by expert, ascending assignment index within an expert), in three
// passes over chunks of 256 assignments: per-chunk counts, per-expert prefix over the chunks, scatter.
HD_KERNEL HD_BLOCK(256) void k_sort_count(const u32 *sel, u32 *cc, u32 na) {
  HD_SHARED u32 c[INK_NE];
  const u32 t = tid(), a = bid() * 256 + t;
  if (t < INK_NE) c[t] = 0;
  sync();
  if (a < na) __hip_atomic_fetch_add(&c[sel[a]], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  sync();
  if (t < INK_NE) cc[bid() * INK_NE + t] = c[t];
}
// one thread per expert: cc[chunk][e] -> exclusive offsets; cnt / off (NE + 1 entries) as k_moe_sort
HD_KERNEL HD_BLOCK(128) void k_sort_scan(u32 *cc, u32 *cnt, u32 *off, u32 nch, u32 na) {
  HD_SHARED u32 tot[INK_NE];
  const u32 e = tid();
  u32 s = 0;
  for (u32 ch = 0; ch < nch; ch++) { const u32 v = cc[ch * INK_NE + e]; cc[ch * INK_NE + e] = s; s += v; }
  tot[e] = s;
  sync();
  if (e == 0) { u32 o = 0; for (u32 i = 0; i < INK_NE; i++) { const u32 v = tot[i]; tot[i] = o; o += v; } }
  sync();
  cnt[e] = s; off[e] = tot[e];
  if (e == 0) off[INK_NE] = na;
  for (u32 ch = 0; ch < nch; ch++) cc[ch * INK_NE + e] += tot[e];
}
HD_KERNEL HD_BLOCK(256) void k_sort_scatter(const u32 *sel, const u32 *cc, u32 *lst, u32 na) {
  HD_SHARED u32 se[256];
  const u32 t = tid(), a = bid() * 256 + t;
  se[t] = a < na ? sel[a] : 0xffffffffu;
  sync();
  if (a >= na) return;
  const u32 e = se[t];
  u32 rk = 0;
  for (u32 i = 0; i < t; i++) rk += se[i] == e;
  lst[cc[bid() * INK_NE + e] + rk] = a;
}

// ======================================================================== prefill: loop controller, tiled (bit-identical to k_ctl_*_b)
// out for 32 tokens per thread (gain / forget rows kept in registers), same expressions as k_ctl_o_b
HD_KERNEL HD_BLOCK(256) void k_ctl_o_t(const f32 *cur, const f32 *msg, const bf16 *gain, const bf16 *forget, const f32 *h, f32 *out, u32 ldc, u32 ldm, u32 T) {
  constexpr u32 TT = 32;
  HD_SHARED f32 hs[TT][INK_RANK];
  const u32 t = tid(), n = bid() * 256 + t, tk0 = bidy() * TT;
  for (u32 e = t; e < TT * INK_RANK; e += 256) { const u32 a = e / INK_RANK; hs[a][e % INK_RANK] = tk0 + a < T ? h[(tk0 + a) * INK_RANK + e % INK_RANK] : 0.0f; }
  sync();
  static constexpr u8 go[INK_RANK] = { 15, 7, 23, 31, 39, 47, 55, 63, 11, 3, 19, 27, 35, 43, 51, 59, 13, 5, 21, 29, 37, 45, 53, 61,
    9, 1, 17, 25, 33, 41, 49, 57, 14, 6, 22, 30, 38, 46, 54, 62, 10, 2, 18, 26, 34, 42, 50, 58, 12, 4, 20, 28, 36, 44, 52, 60,
    8, 0, 16, 24, 32, 40, 48, 56 };
  u16 gw[INK_RANK], fw[INK_RANK];
  for (u32 i = 0; i < INK_RANK / 8; i++) {
    const u32x4 gg = *(const u32x4 *)(gain + (u64)n * INK_RANK + i * 8), ff = *(const u32x4 *)(forget + (u64)n * INK_RANK + i * 8);
    const u32 gs[4] = { gg.x, gg.y, gg.z, gg.w }, fs[4] = { ff.x, ff.y, ff.z, ff.w };
    for (u32 j = 0; j < 4; j++) { gw[i * 8 + 2 * j] = (u16)gs[j]; gw[i * 8 + 2 * j + 1] = (u16)(gs[j] >> 16);
                                  fw[i * 8 + 2 * j] = (u16)fs[j]; fw[i * 8 + 2 * j + 1] = (u16)(fs[j] >> 16); }
  }
  for (u32 a0 = 0; a0 < TT && tk0 + a0 < T; a0++) {
    const u32 tk = tk0 + a0;
    f32 a = 0, b = 0;
    for (u32 k = 0; k < INK_RANK; k++) {
      a = __builtin_fmaf(bf(gw[go[k]]), hs[a0][go[k]], a);
      b = __builtin_fmaf(bf(fw[k]), hs[a0][k], b);
    }
    const f32 ga = tanh_ctl(a), fo = tanh_ctl(b);
    const f32 c = cur[(u64)tk * ldc + n], m = msg[(u64)tk * ldm + n];
    out[(u64)tk * INK_D + n] = __builtin_fmaf(-c, fo, __builtin_fmaf(ga, m, c));
  }
}

// k_rmsnorm_b writing the bf16 copy the GEMMs read (same ops, then the f2bf rounding of k_f2bf_b)
HD_KERNEL HD_BLOCK(256) void k_rmsnorm_bb(const f32 *x, const f32 *w, bf16 *y, u32 ldx) {
  HD_SHARED f32 red[8];
  const u32 t = tid(), r = bid();
  x += (u64)r * ldx; y += (u64)r * INK_D;
  f32 v[9], ss = 0;
  for (u32 i = 0; i < 9; i++) { v[i] = x[t + i * 256]; ss += v[i] * v[i]; }
  const f32 s = block_sum256(ss, red);
  const f32 sc = 1.0f / __builtin_sqrtf(s / INK_D + INK_EPS);
  for (u32 i = 0; i < 9; i++) { f32 o = (v[i] * sc) * w[t + i * 256]; asm("" : "+v"(o)); y[t + i * 256] = (bf16)f2bf(o); }
}

// ======================================================================== batched decode of independent sequences
// Row r of the batch is one token of its own sequence: position posv[r], caches kct[r] / vct[r] (this slot).
struct prepm_args { prepb_args p; const u64 *kct, *vct; const u32 *posv; };
HD_KERNEL HD_BLOCK(128) void k_prep_m(prepm_args m) {
  const u32 r = bidy();
  prepb_args a = m.p;
  a.kc = (f16 *)m.kct[r]; a.vc = (f16 *)m.vct[r];
  a.pos0 = m.posv[r] - r;   // prepb_body uses pos0 + row
  prepb_body(a, r);
}
struct attnm_args { const f32 *q, *table; const u64 *kct, *vct; f32 *out; const u32 *posv; u32 swa; f32 *sbuf; u32 sctx; };
HD_KERNEL HD_BLOCK(256) void k_attn_m(attnm_args m) {
  const u32 r = bidy();
  const attn_args a = { m.q + (u64)r * INK_QD, m.table + (u64)r * INK_NH * (INK_EXT + 1), (const f16 *)m.kct[r], (const f16 *)m.vct[r],
                        m.out + (u64)r * INK_QD, m.posv[r], m.swa, nullptr };
  attn_body(a, bid());
}
HD_KERNEL HD_BLOCK(256) void k_attn_mg(attnm_args m) {   // scores in a global buffer: any context length
  const u32 r = bidy();
  const attng_args a = { m.q + (u64)r * INK_QD, m.table + (u64)r * INK_NH * (INK_EXT + 1), (const f16 *)m.kct[r], (const f16 *)m.vct[r],
                         m.out + (u64)r * INK_QD, m.posv[r], m.swa, m.sbuf, nullptr };
  attn_body_g(a, bid(), m.sbuf + ((u64)r * INK_NH + bid()) * m.sctx);
}
HD_KERNEL HD_BLOCK(1024) void k_argmax_m(f32 *logits, u32 *tok, u32 ld) { argmax_body(logits + (u64)bid() * ld, tok + bid()); }

// sampling candidates of row r (rows with delta >= 0): every token whose softcapped logit (written by k_argmax_m) is
// within delta of the row max. Collection order is arbitrary; the host sorts by token index.
HD_KERNEL HD_BLOCK(1024) void k_cand_m(const f32 *lg, const u32 *tok, const f32 *delta, u32 *cnt, u32 *ci, f32 *cv, u32 ld, u32 cmax) {
  HD_SHARED u32 n;
  const u32 r = bid(), t = tid();
  const f32 dl = delta[r];
  if (dl < 0.0f) { if (t == 0) cnt[r] = 0; return; }
  if (t == 0) n = 0;
  sync();
  const f32 *l = lg + (u64)r * ld;
  const f32 thr = l[tok[r]] - dl;
  for (u32 i = t; i < INK_VU; i += 1024) {
    const f32 v = l[i];
    if (v >= thr) {
      const u32 k = __hip_atomic_fetch_add(&n, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
      if (k < cmax) { ci[(u64)r * cmax + k] = i; cv[(u64)r * cmax + k] = v; }
    }
  }
  sync();
  if (t == 0) cnt[r] = n < cmax ? n : cmax;
}

// ======================================================================== skinny GEMM for small batches (T <= 64)
// Y[t][n] = sum_k Xb[t][k] W[n][k]: one workgroup of 2 waves per 32 output columns, MT (16 / 32 / 64) rows. Weights bf16
// (PK = 0) or lossless 12-bit packed (PK = 1, decoded to the same bf16). Every 16 x 16 output tile is the same chain of
// WMMAs (k ascending by 16 from zero) as in k_gemm_bb / k_gemm_as: identical results, so a batched session gives the same
// tokens whatever the batch size.
template <int MT, int PK>
HD_DEV void gemm_sk(const bf16 *Xb, const void *Wv, const u32 *rb, const u8 *ovf, f32 *Y, u32 T, u32 N, u32 K, u32 ldy) {
  constexpr u32 BK = 64, LD = BK + 8, MI = MT / 16;
  HD_SHARED u16 As[MT * LD];
  HD_SHARED u16 Bs[32 * LD];
  const u32 t = tid(), w = t / 32, l = lane();
  const u32 n0 = bid() * 32;
  v8f acc[MI];
  for (u32 i = 0; i < MI; i++) acc[i] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
  // A loader: MT rows x 64 bf16 = MT * 8 chunks of 16 B over 64 threads; B loader: 32 rows x 8 groups of 8 weights
  for (u32 k0 = 0; k0 < K; k0 += BK) {
    u32x4 av[MI * 2];
    for (u32 c = 0; c < MI * 2; c++) {
      const u32 e = c * 64 + t, r = e / 8, cc = (e % 8) * 8, rr = r < T ? r : T - 1;
      av[c] = *(const u32x4 *)(Xb + (u64)rr * K + k0 + cc);
    }
    u32x4 bv[4];
    for (u32 c = 0; c < 4; c++) {
      const u32 e = c * 64 + t, r = e / 8, g = e % 8, n = n0 + r < N ? n0 + r : N - 1;
      if constexpr (PK) {
        const g8 d = p12_decode((const u8 *)Wv + (u64)n * (K / 8 * 12) + (k0 / 8 + g) * 12, rb[n], ovf);
        bv[c] = (u32x4){ (d.b[0] >> 16) | (d.b[1] & 0xffff0000u), (d.b[2] >> 16) | (d.b[3] & 0xffff0000u),
                         (d.b[4] >> 16) | (d.b[5] & 0xffff0000u), (d.b[6] >> 16) | (d.b[7] & 0xffff0000u) };
      } else bv[c] = *(const u32x4 *)((const bf16 *)Wv + (u64)n * K + k0 + g * 8);
    }
    sync();
    for (u32 c = 0; c < MI * 2; c++) { const u32 e = c * 64 + t; *(u32x4 *)(As + (e / 8) * LD + (e % 8) * 8) = av[c]; }
    for (u32 c = 0; c < 4; c++) { const u32 e = c * 64 + t; *(u32x4 *)(Bs + (e / 8) * LD + (e % 8) * 8) = bv[c]; }
    sync();
    for (u32 kk = 0; kk < BK; kk += 16) {
      const i32x8 b = *(const i32x8 *)(Bs + (w * 16 + (l & 15)) * LD + kk);
      for (u32 i = 0; i < MI; i++) acc[i] = wmma_bf16(*(const i32x8 *)(As + (i * 16 + (l & 15)) * LD + kk), b, acc[i]);
    }
  }
  const u32 n = n0 + w * 16 + (l & 15);
  for (u32 i = 0; i < MI; i++)
    for (u32 v = 0; v < 8; v++) {
      const u32 m = i * 16 + 2 * v + (l >> 4);
      if (m < T && n < N) Y[(u64)m * ldy + n] = acc[i][v];
    }
}
struct gsk_args { const bf16 *x; const void *w; const u32 *rb; const u8 *ovf; f32 *y; u32 t, n, k, ldy; };
HD_KERNEL HD_BLOCK(64) void k_gemm_sk16(gsk_args a) { gemm_sk<16, 0>(a.x, a.w, a.rb, a.ovf, a.y, a.t, a.n, a.k, a.ldy); }
HD_KERNEL HD_BLOCK(64) void k_gemm_sk32(gsk_args a) { gemm_sk<32, 0>(a.x, a.w, a.rb, a.ovf, a.y, a.t, a.n, a.k, a.ldy); }
HD_KERNEL HD_BLOCK(64) void k_gemm_sk64(gsk_args a) { gemm_sk<64, 0>(a.x, a.w, a.rb, a.ovf, a.y, a.t, a.n, a.k, a.ldy); }
HD_KERNEL HD_BLOCK(64) void k_gemm_skp16(gsk_args a) { gemm_sk<16, 1>(a.x, a.w, a.rb, a.ovf, a.y, a.t, a.n, a.k, a.ldy); }
HD_KERNEL HD_BLOCK(64) void k_gemm_skp32(gsk_args a) { gemm_sk<32, 1>(a.x, a.w, a.rb, a.ovf, a.y, a.t, a.n, a.k, a.ldy); }
HD_KERNEL HD_BLOCK(64) void k_gemm_skp64(gsk_args a) { gemm_sk<64, 1>(a.x, a.w, a.rb, a.ovf, a.y, a.t, a.n, a.k, a.ldy); }

// ======================================================================== decode fusions (same expressions as the separate kernels)
// SITU + q8 of the 8 experts' activations: flat index i = e * FF + j, 32-wide q8 blocks never cross an expert
HD_KERNEL HD_BLOCK(256) void k_situ_q8(const f32 *gu, i8 *q, f32 *d) {
  const u32 i = bid() * 256 + tid();
  if (i >= INK_TOPK * INK_FF) return;
  const u32 e = i / INK_FF, j = i % INK_FF;
  const f32 g = gu[e * 2 * INK_FF + j], u = gu[e * 2 * INK_FF + INK_FF + j];
  const f32 a = tanh_(g * (1.0f / INK_SITU_B)) * INK_SITU_B * sigmoid(g);
  const f32 up = tanh_(u * (1.0f / INK_SITU_LB)) * INK_SITU_LB;
  f32 v = a * up;
  asm("" : "+v"(v));
  const f32 am = wave_max(__builtin_fabsf(v));
  const f32 dd = am / 127.0f;
  q[i] = am == 0.0f ? (i8)0 : (i8)__builtin_roundf(v / dd);
  if (lane() == 0) d[i / 32] = dd;
}
// MoE combine (as k_combine) + short conv with residual (as k_conv)
HD_KERNEL HD_BLOCK(256) void k_comb_conv(const f32 *dn, const f32 *ew, const f32 *w, f32 *st, f32 *out, const f32 *res) {
  const u32 c = bid() * 256 + tid();
  if (c >= INK_D) return;
  f32 x3 = dn[c] * ew[0];
  for (u32 e = 1; e < INK_TOPK; e++) x3 = x3 + dn[e * INK_D + c] * ew[e];
  asm("" : "+v"(x3));
  const f32 x0 = st[c * 3 + 0], x1 = st[c * 3 + 1], x2 = st[c * 3 + 2];
  // the chain in the order k_conv compiles to (x3, x1, x2, x0), then + x3 outside the chain
  f32 o = x3 * w[c * 4 + 3];
  o = __builtin_fmaf(x1, w[c * 4 + 1], o); o = __builtin_fmaf(x2, w[c * 4 + 2], o); o = __builtin_fmaf(x0, w[c * 4 + 0], o);
  asm("" : "+v"(o));
  f32 sq = 2.2360679774997896f;   // sqrt(5) rounded, then a runtime rcp: what k_conv compiles to
  asm("" : "+v"(sq));
  f32 r = (x3 + o) * __builtin_amdgcn_rcpf(sq);
  { f32 rv = res[c]; asm("" : "+v"(r)); r = rv + r; }
  out[c] = r;
  st[c * 3 + 0] = x1; st[c * 3 + 1] = x2; st[c * 3 + 2] = x3;
}

// batched decode attention, one workgroup per (kv group, row): the 3 query heads of a group share every K / V read
// (K rows as b128). Per head the arithmetic of attn_body: thread t owns keys t, t + 256, ...; each dot is the same
// sequential 128-term chain; the same max / sum reductions; values by halves of the keys with 16 loads in flight:
// identical results. NMAX: score capacity per head in LDS (1024 for the sliding window, 4096 for full layers).
template <u32 NMAX> HD_DEV void attn_m3(const attnm_args &m) {
  HD_SHARED f32 s[3][NMAX];
  HD_SHARED f32 qs[3][INK_HD];
  HD_SHARED f32 red[3][8];
  HD_SHARED f32 part[3][2][INK_HD];
  const u32 g = bid(), r = bidy(), t = tid();
  const f32 *q = m.q + (u64)r * INK_QD, *table = m.table + (u64)r * INK_NH * (INK_EXT + 1);
  const f16 *kc = (const f16 *)m.kct[r], *vc = (const f16 *)m.vct[r];
  f32 *out = m.out + (u64)r * INK_QD;
  const u32 pos = m.posv[r], msk = m.swa ? m.swa : 0xffffffffu;
  const u32 lo = m.swa && pos >= INK_SWA ? pos - (INK_SWA - 1) : 0, n = pos + 1 - lo;
  for (u32 i = t; i < 3 * INK_HD; i += 256) qs[i / INK_HD][i % INK_HD] = q[(g * 3 + i / INK_HD) * INK_HD + i % INK_HD];
  sync();
  const f32 scale = 0.08838834764831845f;
  f32 mx[3] = { -3.0e38f, -3.0e38f, -3.0e38f };
  for (u32 j = t; j < n; j += 256) {
    asm volatile("" ::: "memory");   // q of the 3 heads is re-read from LDS per key (hoisted, 384 values would spill)
    const u32 kp = lo + j;
    const f16 *k = kc + (u64)(kp & msk) * INK_KVD + g * INK_HD;
    f32 d[3] = { 0, 0, 0 };
    for (u32 i = 0; i < INK_HD; i += 8) {
      const u32x4 kv = *(const u32x4 *)(k + i);
      #pragma unroll
      for (u32 c = 0; c < 8; c++) {
        const f32 kf = (f32)__builtin_bit_cast(f16, (u16)(c & 1 ? kv[c / 2] >> 16 : kv[c / 2] & 0xffffu));
        #pragma unroll
        for (u32 hh = 0; hh < 3; hh++) d[hh] += qs[hh][i + c] * kf;
      }
    }
    const u32 dist = pos - kp, di = dist < INK_EXT ? dist : INK_EXT;
    #pragma unroll
    for (u32 hh = 0; hh < 3; hh++) {
      const f32 v = d[hh] * scale + table[(g * 3 + hh) * (INK_EXT + 1) + di];
      s[hh][j] = v;
      mx[hh] = __builtin_fmaxf(mx[hh], v);
    }
  }
  #pragma unroll
  for (u32 hh = 0; hh < 3; hh++) mx[hh] = wave_max(mx[hh]);
  sync();
  if (lane() == 0) { red[0][t / 32] = mx[0]; red[1][t / 32] = mx[1]; red[2][t / 32] = mx[2]; }
  sync();
  f32 sum[3];
  #pragma unroll
  for (u32 hh = 0; hh < 3; hh++) {
    f32 v = red[hh][0];
    for (u32 i = 1; i < 8; i++) v = __builtin_fmaxf(v, red[hh][i]);
    mx[hh] = __builtin_fmaxf(v, 0.0f);   // zero sink logit
    sum[hh] = 0;
  }
  for (u32 j = t; j < n; j += 256) {
    #pragma unroll
    for (u32 hh = 0; hh < 3; hh++) { const f32 e = exp_(s[hh][j] - mx[hh]); s[hh][j] = e; sum[hh] += e; }
  }
  #pragma unroll
  for (u32 hh = 0; hh < 3; hh++) sum[hh] = wave_sum(sum[hh]);
  sync();
  if (lane() == 0) { red[0][t / 32] = sum[0]; red[1][t / 32] = sum[1]; red[2][t / 32] = sum[2]; }
  sync();
  #pragma unroll
  for (u32 hh = 0; hh < 3; hh++) {
    f32 v = 0;
    for (u32 i = 0; i < 8; i++) v += red[hh][i];
    sum[hh] = v + exp_(0.0f - mx[hh]);
  }
  const u32 d = t % INK_HD, hf = t / INK_HD;
  f32 o[3] = { 0, 0, 0 };
  u32 j = hf;
  for (; j + 30 < n; j += 32) {
    f16 vv[16];
    #pragma unroll
    for (u32 i = 0; i < 16; i++) vv[i] = vc[(u64)((lo + j + 2 * i) & msk) * INK_KVD + g * INK_HD + d];
    #pragma unroll
    for (u32 i = 0; i < 16; i++)
      #pragma unroll
      for (u32 hh = 0; hh < 3; hh++) o[hh] = __builtin_fmaf(s[hh][j + 2 * i], (f32)vv[i], o[hh]);
  }
  for (; j < n; j += 2) {
    const f32 vf = (f32)vc[(u64)((lo + j) & msk) * INK_KVD + g * INK_HD + d];
    #pragma unroll
    for (u32 hh = 0; hh < 3; hh++) o[hh] = __builtin_fmaf(s[hh][j], vf, o[hh]);
  }
  #pragma unroll
  for (u32 hh = 0; hh < 3; hh++) part[hh][hf][d] = o[hh];
  sync();
  if (t < INK_HD) {
    #pragma unroll
    for (u32 hh = 0; hh < 3; hh++) out[(g * 3 + hh) * INK_HD + t] = (part[hh][0][t] + part[hh][1][t]) / sum[hh];
  }
}
HD_KERNEL HD_BLOCK(256) void k_attn_m3s(attnm_args m) { attn_m3<1024>(m); }
HD_KERNEL HD_BLOCK(256) void k_attn_m3f(attnm_args m) { attn_m3<4096>(m); }

// ======================================================================== decode chains in one workgroup
// The one-workgroup kernels of the decode chain are bound by load latency (cold data, one round of loads per step), so
// every global load of a fused kernel is issued up front and the intermediate vectors stay in registers.
// k_mixn = k_mix (same operations in the same order) + per output q an optional k_rmsnorm (w[q] != null -> y[q]).
// out (the mix outputs, [nq][D]) is optional.
typedef f32x4 f32x4u __attribute__((aligned(4)));
HD_DEV f32 conv_val(f32 x0, f32 x1, f32 x2, f32 x3, f32x4 w, bool dyn, f32x4 dw) {
  f32 o = x3 * w.w;
  o = __builtin_fmaf(x1, w.y, o); o = __builtin_fmaf(x2, w.z, o); o = __builtin_fmaf(x0, w.x, o);
  if (dyn) { o = __builtin_fmaf(dw.w, x0, o); o = __builtin_fmaf(dw.y, x2, o); o = __builtin_fmaf(dw.z, x1, o); o = __builtin_fmaf(dw.x, x3, o); }
  asm("" : "+v"(o));
  f32 sq = dyn ? 3.0f : 2.2360679774997896f;   // sqrt(9), sqrt(5) rounded, then a runtime rcp
  asm("" : "+v"(sq));
  f32 sm = o + x3; asm("" : "+v"(sm));
  return sm * __builtin_amdgcn_rcpf(sq);
}
// k_mix1: one query (the decode path dispatches one workgroup per query: far less code, which is fetched cold after
// every weight-streaming matvec). Every float operation is pinned (explicit fma / v_rsq / v_rcp, value barriers): left to
// -ffast-math, the two specialisations compiled to different contractions (measured: 690 of 1932 mixes differed).
struct mixn_args { const f32 *s[7]; const f32 *query; f32 *out; const f32 *w[3]; f32 *y[3]; u32 ns, nq; };
template <u32 NQ> HD_DEV void mixn_body(const mixn_args &a) {
  const u32 NW = NQ < 3 ? NQ : 3;
  HD_SHARED f32 red[NQ * 7][8];
  HD_SHARED f32 p[NQ][7];
  HD_SHARED f32 rn[NW][8];
  const u32 t = tid(), w = t / 32, l = lane();
  f32 v[7][9], qv[NQ][9], wv[NW][9];
  for (u32 s = 0; s < 7; s++) for (u32 i = 0; i < 9; i++) v[s][i] = 0;
  for (u32 q = 0; q < NQ; q++) for (u32 i = 0; i < 9; i++) qv[q][i] = 0;
  for (u32 q = 0; q < NW; q++) for (u32 i = 0; i < 9; i++) wv[q][i] = 0;
  for (u32 s = 0; s < 7; s++) if (s < a.ns) for (u32 i = 0; i < 9; i++) v[s][i] = a.s[s][t + i * 256];
  for (u32 q = 0; q < NQ; q++) if (q < a.nq) for (u32 i = 0; i < 9; i++) qv[q][i] = a.query[q * INK_D + t + i * 256];
  for (u32 q = 0; q < NW; q++) if (a.w[q]) for (u32 i = 0; i < 9; i++) wv[q][i] = a.w[q][t + i * 256];
  for (u32 s = 0; s < 7; s++) if (s < a.ns) {
    f32 ss = v[s][0] * v[s][0];
    for (u32 i = 1; i < 9; i++) ss = __builtin_fmaf(v[s][i], v[s][i], ss);
    ss = wave_sum(ss);
    if (l == 0) red[s][w] = ss;
  }
  sync();
  f32 sc[7];
  for (u32 s = 0; s < 7; s++) {
    const f32 tot = sum8r(red[s]);
    sc[s] = __builtin_amdgcn_rsqf(__builtin_fmaf(tot, 1.0f / INK_D, INK_EPS)); asm("" : "+v"(sc[s]));
  }
  sync();
  for (u32 q = 0; q < NQ; q++) if (q < a.nq)
    for (u32 s = 0; s < 7; s++) if (s < a.ns) {
      f32 vs[9];   // (state * its scale) rounded first: value barriers, the specialisations must not re-associate it
      for (u32 i = 0; i < 9; i++) { vs[i] = v[s][i] * sc[s]; asm("" : "+v"(vs[i])); }
      f32 d = vs[0] * qv[q][0];
      for (u32 i = 1; i < 9; i++) d = __builtin_fmaf(vs[i], qv[q][i], d);
      d = wave_sum(d);
      if (l == 0) red[q * 7 + s][w] = d;
    }
  sync();
  if (t < a.nq) {   // softmax over the states: every operation pinned (what k_mix compiles to), so each specialisation gives the same bits
    f32 scale = 1.0f / 48.0f;   // 1 / sqrt(D)
    asm("" : "+v"(scale));
    f32 tot[7], pv[7];
    f32 m = -3.0e38f;
    for (u32 s = 0; s < 7; s++) if (s < a.ns) {
      tot[s] = sum8r(red[t * 7 + s]); asm("" : "+v"(tot[s]));
      f32 ts = tot[s] * scale; asm("" : "+v"(ts));
      m = __builtin_fmaxf(m, ts); asm("" : "+v"(m));
    }
    f32 sum = 0;
    for (u32 s = 0; s < 7; s++) if (s < a.ns) {
      f32 x = __builtin_fmaf(scale, tot[s], -m); asm("" : "+v"(x));
      f32 e = exp_(x); asm("" : "+v"(e));
      pv[s] = e;
      if (s == 0) sum = e; else { sum = sum + e; asm("" : "+v"(sum)); }
    }
    f32 inv = __builtin_amdgcn_rcpf(sum); asm("" : "+v"(inv));
    for (u32 s = 0; s < 7; s++) if (s < a.ns) p[t][s] = pv[s] * inv;
  }
  sync();
  for (u32 q = 0; q < NQ; q++) if (q < a.nq) {
    f32 c[7], o[9];
    for (u32 s = 0; s < 7; s++) { c[s] = s < a.ns ? sc[s] * p[q][s] : 0.0f; asm("" : "+v"(c[s])); }
    for (u32 i = 0; i < 9; i++) {
      f32 x = c[0] * v[0][i];
      for (u32 s = 1; s < 7; s++) if (s < a.ns) x = __builtin_fmaf(c[s], v[s][i], x);
      asm("" : "+v"(x));
      o[i] = x;
    }
    if (a.out) for (u32 i = 0; i < 9; i++) a.out[q * INK_D + t + i * 256] = o[i];
    if (q < NW && a.w[q]) {   // k_rmsnorm as compiled: fma chain, waves summed low to high, v_rsq, (w * v) * sc
      f32 ss = o[0] * o[0];
      for (u32 i = 1; i < 9; i++) ss = __builtin_fmaf(o[i], o[i], ss);
      ss = wave_sum(ss);
      if (l == 0) rn[q][w] = ss;
      sync();
      const f32 r = __builtin_amdgcn_rsqf(__builtin_fmaf(sum8f(rn[q]), 1.0f / INK_D, INK_EPS));
      for (u32 i = 0; i < 9; i++) { f32 m = wv[q][i] * o[i]; asm("" : "+v"(m)); a.y[q][t + i * 256] = m * r; }
    }
  }
}
HD_KERNEL HD_BLOCK(256) void k_mixn(mixn_args a) { mixn_body<4>(a); }
HD_KERNEL HD_BLOCK(256) void k_mix1(mixn_args a) { mixn_body<1>(a); }

// k_rmsnorm with its loads issued up front (the original interleaves weight loads and output stores) and one barrier
HD_KERNEL HD_BLOCK(256) void k_rmsn(const f32 *x, const f32 *w, f32 *y) {
  HD_SHARED f32 rn[8];
  const u32 t = tid(), l = lane();
  f32 v[9], wv[9];
  for (u32 i = 0; i < 9; i++) { v[i] = x[t + i * 256]; wv[i] = w[t + i * 256]; }
  f32 ss = v[0] * v[0];
  for (u32 i = 1; i < 9; i++) ss = __builtin_fmaf(v[i], v[i], ss);
  ss = wave_sum(ss);
  if (l == 0) rn[t / 32] = ss;
  sync();
  const f32 r = __builtin_amdgcn_rsqf(__builtin_fmaf(sum8f(rn), 1.0f / INK_D, INK_EPS));
  for (u32 i = 0; i < 9; i++) { f32 m = wv[i] * v[i]; asm("" : "+v"(m)); y[t + i * 256] = m * r; }
}

// Router logits from a bf16 copy of the f32 weights (they are exact bf16 values: checked at load, else k_mv_f32):
// the same ascending fma chain per lane as k_mv_f32, half the bytes read.
HD_KERNEL HD_BLOCK(256) void k_mv_h16(const bf16 *W, const f32 *x, f32 *y, u32 N, u32 K) {
  const u32 n = bid() * 8 + tid() / 32, l = lane();
  if (n >= N) return;
  const bf16 *row = W + (u64)n * K;
  u16 wv[INK_D / 32]; f32 xv[INK_D / 32];
  for (u32 i = 0; i < INK_D / 32; i++) { wv[i] = row[l + i * 32]; xv[i] = x[l + i * 32]; }
  f32 acc = 0;
  for (u32 i = 0; i < INK_D / 32; i++) acc = __builtin_fmaf(xv[i], bf(wv[i]), acc);
  acc = wave_sum(acc);
  if (l == 0) y[n] = acc;
}

// k_touch: pulls up to 16 ranges into the cache (one 4-byte load per 64-byte line, 4 lines per thread). Dispatched in the
// group of an unrelated kernel, ahead of a one-workgroup kernel: a single workgroup reads cold memory at ~20-40 GB/s,
// the whole GPU at ~200. No effect on any value.
struct touch_args { const u8 *p[16]; u32 end[16]; u32 *sink; u32 nt, nj; };   // nj: lines per thread (multiple of 4)
HD_KERNEL HD_BLOCK(256) void k_touch(touch_args a) {
  const u32 g = bid() * 256 + tid();
  u32 acc = 0;
  for (u32 j0 = 0; j0 < a.nj; j0 += 4) {
    u32 v[4];
    for (u32 j = 0; j < 4; j++) {
      const u32 line = g + (j0 + j) * a.nt;
      const u8 *base = a.p[0]; u32 off = line;
      for (u32 r = 1; r < 16; r++) if (line >= a.end[r - 1]) { base = a.p[r]; off = line - a.end[r - 1]; }
      v[j] = 0;
      if (line < a.end[15]) v[j] = *(const u32 *)(base + (u64)off * 64);
    }
    for (u32 j = 0; j < 4; j++) acc += v[j];
  }
  if (acc == 0x9e3779b9u) a.sink[0] = acc;   // keeps the loads alive
}

// k_prep2 = the K and V short convs (k_conv, kv heads) + k_prep in one dispatch: grid 24 (q heads), 128 threads. Every
// global load is issued up front, the four norms share one pair of barriers. Each value is computed by the operations
// k_conv / k_prep compile to, in the same order (explicit fma chains, v_rcp / v_rsq / v_sqrt, value barriers).
HD_DEV f32 wave_sumsq(f32 x) {   // wave_sum(x * x) as compiled: lane l starts from fma(x_l, x_l, round(x_{l^16}^2))
  f32 m = x * x; asm("" : "+v"(m));
  f32 s = __builtin_fmaf(x, x, shfl_xor(m, 16));
  for (u32 o = 8; o; o >>= 1) s += shfl_xor(s, o);
  return s;
}
HD_DEV f32 sum4f(const f32 *r) {
#pragma clang fp reassociate(off)
  return ((r[0] + r[1]) + r[2]) + r[3];
}
HD_DEV u32 mul_f16(f32 x, f32 y) {   // (f16)(x * y) by the instruction the reference build uses
  u32 r; asm("v_fma_mixlo_f16 %0, %1, %2, neg(0)" : "=v"(r) : "v"(x), "v"(y)); return r;
}
struct prep2_args {
  const f32 *Q, *Kp, *Vp, *R, *sink, *qclip, *relclip, *relbias, *kconv, *vconv, *dynk, *dynv;
  f32 *stk, *stv, *qo, *table; f16 *kc, *vc; u32 pos, full, msk;
};
HD_KERNEL HD_BLOCK(128) void k_prep2(prep2_args a) {
  HD_SHARED f32 red[4][4];
  HD_SHARED f32 r[INK_NREL];
  const u32 h = bid(), d = tid(), w = d / 32, l = lane(), c = h * INK_HD + d;
  const bool kv = h < INK_NKV, rl = d < INK_NREL;
  f32 tau = 1.0f;
  if (a.full) {
    f32 tt = (f32)a.pos * 1.0f + 1.0f;
    tt = tt * (1.0f / INK_LOGSF);
    tt = __builtin_fmaxf(tt, 1.0f);
    tau = __builtin_logf(tt) * INK_LOGA + 1.0f;
  }
  // ---- loads
  const f32 Qv = a.Q[c], qc = a.qclip[c], sk = a.sink[h];
  f32 kx[4] = { 0, 0, 0, 0 }, vx[4] = { 0, 0, 0, 0 };
  f32x4 kw = { 0, 0, 0, 0 }, vw = kw, kd = kw, vd = kw;
  if (kv) {
    for (u32 i = 0; i < 3; i++) { kx[i] = a.stk[c * 3 + i]; vx[i] = a.stv[c * 3 + i]; }
    kx[3] = a.Kp[c]; vx[3] = a.Vp[c];
    kw = *(const f32x4u *)(a.kconv + c * 4); vw = *(const f32x4u *)(a.vconv + c * 4);
    if (a.dynk) { kd = *(const f32x4u *)(a.dynk + h * 4); vd = *(const f32x4u *)(a.dynv + h * 4); }
  }
  f32 Rv = 0, rcl = 0;
  if (rl) { Rv = a.R[h * INK_NREL + d]; rcl = a.relclip[h * INK_NREL + d]; }
  f32x4 rb[8][4];
  for (u32 k = 0; k < 8; k++) for (u32 i = 0; i < 4; i++) rb[k][i] = *(const f32x4u *)(a.relbias + (u64)(d + k * 128) * INK_NREL + i * 4);
  // ---- values and their sums of squares
  f32 qv = qc * Qv; asm("" : "+v"(qv));
  f32 k = 0, v = 0;
  if (kv) { k = conv_val(kx[0], kx[1], kx[2], kx[3], kw, a.dynk != nullptr, kd); v = conv_val(vx[0], vx[1], vx[2], vx[3], vw, a.dynk != nullptr, vd); }
  asm("" : "+v"(k)); asm("" : "+v"(v));
  f32 rv = rl ? rcl * Rv : 0.0f; asm("" : "+v"(rv));
  const f32 s0 = wave_sumsq(qv), s1 = wave_sumsq(k), s2 = wave_sumsq(v), s3 = wave_sumsq(rv);
  if (l == 0) { red[0][w] = s0; red[1][w] = s1; red[2][w] = s2; red[3][w] = s3; }
  sync();
  {
    f32 t1 = qv * INK_QK_CLIP; asm("" : "+v"(t1));
    f32 t2 = tau * t1; asm("" : "+v"(t2));
    const f32 n = __builtin_amdgcn_sqrtf(sum4f(red[0]));
    a.qo[c] = t2 * __builtin_amdgcn_rcpf(__builtin_fmaxf(n, INK_QK_CLIP));
  }
  if (kv) {
    const u64 row = (u64)(a.pos & a.msk) * INK_KVD + c;
    f32 t1 = k * INK_QK_CLIP; asm("" : "+v"(t1));
    const f32 n = __builtin_amdgcn_sqrtf(sum4f(red[1]));
    f32 rc = __builtin_amdgcn_rcpf(__builtin_fmaxf(n, INK_QK_CLIP)); asm("" : "+v"(rc));
    *(u16 *)(a.kc + row) = (u16)mul_f16(rc, t1);
    f32 rs = __builtin_amdgcn_rsqf(__builtin_fmaf(sum4f(red[2]), 1.0f / INK_HD, INK_EPS)); asm("" : "+v"(rs));
    *(u16 *)(a.vc + row) = (u16)mul_f16(v, rs);
    a.stk[c * 3 + 0] = kx[1]; a.stk[c * 3 + 1] = kx[2]; a.stk[c * 3 + 2] = kx[3];
    a.stv[c * 3 + 0] = vx[1]; a.stv[c * 3 + 1] = vx[2]; a.stv[c * 3 + 2] = vx[3];
  }
  if (rl) {
    f32 t1 = rv * INK_REL_CLIP; asm("" : "+v"(t1));
    f32 t2 = tau * t1; asm("" : "+v"(t2));
    const f32 n = __builtin_amdgcn_sqrtf(sum4f(red[3]));
    r[d] = t2 * __builtin_amdgcn_rcpf(__builtin_fmaxf(n, INK_REL_CLIP));
  }
  sync();
  f32 rr[INK_NREL];
  for (u32 i = 0; i < INK_NREL; i++) rr[i] = r[i];
  for (u32 kk = 0; kk < 8; kk++) {
    f32 b[16];
    for (u32 i = 0; i < 4; i++) { b[i * 4] = rb[kk][i].x; b[i * 4 + 1] = rb[kk][i].y; b[i * 4 + 2] = rb[kk][i].z; b[i * 4 + 3] = rb[kk][i].w; }
    f32 x = rr[0] * b[0];
    for (u32 i = 1; i < INK_NREL; i++) x = __builtin_fmaf(rr[i], b[i], x);
    asm("" : "+v"(x));
    a.table[h * (INK_EXT + 1) + d + kk * 128] = x - sk;
  }
  if (d == 0) { f32 z = 0.0f; asm("" : "+v"(z)); a.table[h * (INK_EXT + 1) + INK_EXT] = z - sk; }
}

// ---- bench: cold read bandwidth of G workgroups (each thread: nl b128 loads, F in flight), result xor-ed into out
template <int F, int ST> HD_DEV void bw_body(const u32x4 *src, u32 *out, u32 nl) {
  const u32 t = tid(), b = bid();
  u32 acc = 0;
  const u32x4 *p = src + (u64)b * nl * 256 * ST + t * ST;
  for (u32 i = 0; i < nl; i += F) {
    u32x4 v[F];
    for (u32 j = 0; j < F; j++) v[j] = p[(u64)(i + j) * 256 * ST];
    for (u32 j = 0; j < F; j++) acc ^= v[j].x ^ v[j].w;
  }
  if (acc == 0x12345678u) out[0] = acc;
}
HD_KERNEL HD_BLOCK(256) void k_bw(const u32x4 *src, u32 *out, u32 nl) { bw_body<8, 1>(src, out, nl); }
HD_KERNEL HD_BLOCK(256) void k_bw32(const u32x4 *src, u32 *out, u32 nl) { bw_body<32, 1>(src, out, nl); }
HD_KERNEL HD_BLOCK(256) void k_bw4(const u32x4 *src, u32 *out, u32 nl) { bw_body<8, 4>(src, out, nl); }   // one b128 per 64-byte line
