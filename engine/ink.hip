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

// ---------------------------------------------------------------- depth mix
// states (ns <= 7) in order [b_{n-1}, ..., b_0, cur]; queries [nq][D]; out [nq][D]
struct mix_args { const f32 *s[7]; const f32 *query; f32 *out; u32 ns, nq; };
HD_KERNEL HD_BLOCK(256) void k_mix(mix_args a) {
  HD_SHARED f32 red[8];
  HD_SHARED f32 sc[7];
  HD_SHARED f32 p[4][7];
  const u32 t = tid();
  for (u32 s = 0; s < a.ns; s++) {
    f32 ss = 0;
    for (u32 i = 0; i < 9; i++) { const f32 v = a.s[s][t + i * 256]; ss += v * v; }
    const f32 tot = block_sum256(ss, red);
    if (t == 0) sc[s] = 1.0f / __builtin_sqrtf(tot / INK_D + INK_EPS);
  }
  sync();
  for (u32 q = 0; q < a.nq; q++)
    for (u32 s = 0; s < a.ns; s++) {
      f32 d = 0;
      for (u32 i = 0; i < 9; i++) d += (a.s[s][t + i * 256] * sc[s]) * a.query[q * INK_D + t + i * 256];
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
      for (u32 s = 0; s < a.ns; s++) o += p[q][s] * (a.s[s][t + i * 256] * sc[s]);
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
  f32 acc = 0;
  for (u32 k = l; k < K; k += 32) acc += row[k] * x[k];
  acc = wave_sum(acc);
  if (l == 0) y[n] = acc;
}

// ---------------------------------------------------------------- short causal conv with residual
// st: [C][3] past inputs (oldest first); dyn: [nh][4] taps (lag-major per head) or null
HD_KERNEL HD_BLOCK(256) void k_conv(const f32 *cur, const f32 *w, const f32 *dyn, f32 *st, f32 *out, u32 C, u32 nh) {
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
  out[c] = (x3 + o) * (1.0f / __builtin_sqrtf(n));
  st[c * 3 + 0] = x1; st[c * 3 + 1] = x2; st[c * 3 + 2] = x3;
}

// ---------------------------------------------------------------- attention prep: grid 24 (q heads), 128 threads
// Q clip (+tau), K clip, V rms -> f16 cache at pos; R clip (+tau); table[h][e] = relbias[e].R[h] (e < EXT), 0 (e = EXT); minus sink
struct prep_args {
  const f32 *Q, *K, *V, *R, *sink, *qclip, *relclip, *relbias;
  f32 *qo, *table; f16 *kc, *vc; u32 pos, full;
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
    a.kc[(u64)a.pos * INK_KVD + h * INK_HD + d] = (f16)(k * (1.0f / __builtin_fmaxf(n, INK_QK_CLIP)) * INK_QK_CLIP);
    const f32 v = a.V[h * INK_HD + d];
    const f32 s = block_sum128(v * v, red);
    a.vc[(u64)a.pos * INK_KVD + h * INK_HD + d] = (f16)(v * (1.0f / __builtin_sqrtf(s / INK_HD + INK_EPS)));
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
struct attn_args { const f32 *q, *table; const f16 *kc, *vc; f32 *out; u32 pos, swa; };
HD_KERNEL HD_BLOCK(256) void k_attn(attn_args a) {
  HD_SHARED f32 s[INK_MAXCTX];
  HD_SHARED f32 qs[INK_HD];
  HD_SHARED f32 red[8];
  HD_SHARED f32 part[2][INK_HD];
  const u32 h = bid(), t = tid(), g = h / (INK_NH / INK_NKV);
  const u32 lo = a.swa && a.pos >= INK_SWA ? a.pos - (INK_SWA - 1) : 0, n = a.pos + 1 - lo;
  if (t < INK_HD) qs[t] = a.q[h * INK_HD + t];
  sync();
  const f32 scale = 0.08838834764831845f;
  f32 mx = -3.0e38f;
  for (u32 j = t; j < n; j += 256) {
    const u32 kp = lo + j;
    const f16 *k = a.kc + (u64)kp * INK_KVD + g * INK_HD;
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
  f32 o = 0;
  for (u32 j = hf; j < n; j += 2) o += s[j] * (f32)a.vc[(u64)(lo + j) * INK_KVD + g * INK_HD + d];
  part[hf][d] = o;
  sync();
  if (t < INK_HD) a.out[h * INK_HD + t] = (part[0][t] + part[1][t]) / sum;
}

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
  if (t == 0) {
    u32 idx[INK_TOPK];
    for (u32 k = 0; k < INK_TOPK; k++) {
      u32 b = 0; f32 bv = -3.0e38f;
      for (u32 e = 0; e < INK_NE; e++) if (sp[e] > bv) { bv = sp[e]; b = e; }
      idx[k] = b; sp[b] = -3.0e38f;
    }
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
HD_KERNEL HD_BLOCK(1024) void k_argmax(f32 *logits, u32 *tok) {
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
