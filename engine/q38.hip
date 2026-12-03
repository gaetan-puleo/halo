// Qwen3.8-Flash-Next decode kernels (one token). Numerics follow llama.cpp HIP: quantized weights x q8_1 activations
// (per-32 int8, scale and sum rounded to f16) with integer dot products, f32 everywhere else.
#include "../kernels/halo_dev.h"
#include "q38.h"

typedef i32 i32x4 __attribute__((ext_vector_type(4)));
typedef u32 u32x2 __attribute__((ext_vector_type(2)));

HD_DEV f32 shfl_xor(f32 v, u32 m) {
  return __builtin_bit_cast(f32, __builtin_amdgcn_ds_bpermute((i32)((lane() ^ m) << 2), __builtin_bit_cast(i32, v)));
}
HD_DEV f32 wave_sum(f32 v) { for (u32 o = 16; o; o >>= 1) v += shfl_xor(v, o); return v; }
HD_DEV f32 wave_max(f32 v) { for (u32 o = 16; o; o >>= 1) v = __builtin_fmaxf(v, shfl_xor(v, o)); return v; }
HD_DEV f32 exp_(f32 x) { return __builtin_expf(x); }
HD_DEV f32 sigmoid(f32 x) { return 1.0f / (1.0f + exp_(-x)); }
HD_DEV f32 silu(f32 x) { return x / (1.0f + exp_(-x)); }
HD_DEV f32 softplus(f32 x) { return x > 20.0f ? x : __builtin_logf(1.0f + exp_(x)); }
HD_DEV i32 dot4(i32 a, i32 b, i32 c) { return __builtin_amdgcn_sudot4(true, a, true, b, c, false); }
HD_DEV f32 h2f(const void *p) { return (f32)*(const f16 *)p; }

template <u32 NW> HD_DEV f32 block_sum(f32 v, f32 *red) {
  v = wave_sum(v);
  const u32 w = tid() / 32;
  sync();
  if (lane() == 0) red[w] = v;
  sync();
  f32 s = 0;
  for (u32 i = 0; i < NW; i++) s += red[i];
  return s;
}
template <u32 NW> HD_DEV f32 block_max(f32 v, f32 *red) {
  v = wave_max(v);
  const u32 w = tid() / 32;
  sync();
  if (lane() == 0) red[w] = v;
  sync();
  f32 s = red[0];
  for (u32 i = 1; i < NW; i++) s = __builtin_fmaxf(s, red[i]);
  return s;
}
// q8_1 of one 32-wide block held by a wave (lane = element): llama quantize_q8_1
HD_DEV void q81_store(f32 v, u32 i, i8 *q, f32 *d, f32 *s) {
  const f32 am = wave_max(__builtin_fabsf(v));
  const f32 sm = wave_sum(v);
  const f32 dd = am / 127.0f;
  q[i] = am == 0.0f ? (i8)0 : (i8)__builtin_roundf(v / dd);
  if (lane() == 0) { d[i / 32] = (f32)(f16)dd; s[i / 32] = (f32)(f16)sm; }
}

// ---------------------------------------------------------------- activations
HD_KERNEL HD_BLOCK(256) void k_q81(const f32 *x, i8 *q, f32 *d, f32 *s, u32 n) {
  const u32 i = bid() * 256 + tid();
  if (i >= n) return;   // n is a multiple of 32
  q81_store(x[i], i, q, d, s);
}
// embedding row (Q8_0 repacked: qs [V][D], d [V][D/32]) -> the 4 identical residual streams
HD_KERNEL HD_BLOCK(256) void k_embed(const i8 *qs, const f16 *dq, const u32 *tok, f32 *res) {
  const u32 t = tok[0];
  for (u32 i = tid(); i < Q38_D; i += 256) {
    const f32 v = (f32)qs[(u64)t * Q38_D + i] * (f32)dq[(u64)t * (Q38_D / 32) + i / 32];
    for (u32 s = 0; s < Q38_HC; s++) res[s * Q38_D + i] = v;
  }
}

// ---------------------------------------------------------------- hyper-connections
// xn[s] = rms_norm(res[s]) * w[s] for the 4 streams (grid 4), plus q8_1 of xn for hc_down
HD_KERNEL HD_BLOCK(256) void k_hcnorm(const f32 *res, const f32 *w, f32 *xn, i8 *xq, f32 *xd, f32 *xs) {
  HD_SHARED f32 red[8];
  const u32 s = bid(), t = tid();
  f32 v[10], ss = 0;
  for (u32 i = 0; i < 10; i++) { v[i] = res[s * Q38_D + t + 256 * i]; ss += v[i] * v[i]; }
  const f32 tot = block_sum<8>(ss, red);
  const f32 sc = 1.0f / __builtin_sqrtf(tot / Q38_D + Q38_EPS);
  for (u32 i = 0; i < 10; i++) {
    const u32 j = s * Q38_D + t + 256 * i;
    const f32 o = (v[i] * sc) * w[j];
    xn[j] = o;
    q81_store(o, j, xq, xd, xs);
  }
}
// mixed = (1/4) sum_s xn[s] * sigmoid(gate[s]) (grid 10), plus its q8_1
HD_KERNEL HD_BLOCK(256) void k_hcmix(const f32 *xn, const f32 *gate, f32 *mixed, i8 *q, f32 *d, f32 *s) {
  const u32 i = bid() * 256 + tid();
  f32 m = xn[i] * sigmoid(gate[i]);
  for (u32 c = 1; c < Q38_HC; c++) m = m + xn[c * Q38_D + i] * sigmoid(gate[c * Q38_D + i]);
  m = m * 0.25f;
  mixed[i] = m;
  q81_store(m, i, q, d, s);
}

// ---------------------------------------------------------------- matvecs (decode)
// epilogues: 0 store, 1 silu(acc / 4), 2 residual: res[s][n] += acc * 2 sigmoid(inj[s]) for the 4 streams
enum { EP_STORE = 0, EP_SILU4 = 1, EP_RES = 2, EP_SCALE4 = 3, EP_SIGMOID = 4 };
HD_DEV void epilogue(u32 mode, f32 acc, u32 n, f32 *y, f32 *res, const f32 *inj, u32 N) {
  if (mode == EP_STORE) y[n] = acc;
  else if (mode == EP_SILU4) y[n] = silu(acc * 0.25f);
  else if (mode == EP_SCALE4) y[n] = acc * 0.25f;
  else if (mode == EP_SIGMOID) y[n] = sigmoid(acc);
  else for (u32 s = 0; s < Q38_HC; s++) res[s * N + n] = res[s * N + n] + acc * (2.0f * sigmoid(inj[s]));
}
// Q8_0 repacked (qs [E][N][K] int8, d [E][N][K/32] f16) x q8_1. LPR lanes per row, 16-byte chunks.
// Expert form: grid y = slot e, weights of expert sel[e], input at e * xstride, output at e * N.
struct mvq_args { const i8 *qs; const f16 *d; const u32 *sel; const i8 *xq; const f32 *xd; f32 *y; f32 *res; const f32 *inj;
                  u32 N, K, xstride, mode; };
template <u32 LPR> HD_DEV void mvq8(const mvq_args &a) {
  const u32 w = tid() / 32, l = lane(), gl = l % LPR;
  const u32 n = (bid() * 8 + w) * (32 / LPR) + l / LPR, e = bidy();
  if (n >= a.N) return;
  const u64 ex = a.sel ? a.sel[e] : 0;
  const i8 *wq = a.qs + (ex * a.N + n) * a.K;
  const f16 *wd = a.d + (ex * a.N + n) * (a.K / 32);
  const i8 *xq = a.xq + (u64)e * a.xstride;
  const f32 *xd = a.xd + (u64)e * (a.xstride / 32);
  f32 acc = 0;
  for (u32 c = gl; c < a.K / 16; c += LPR) {
    const i32x4 wv = *(const i32x4 *)(wq + c * 16), xv = *(const i32x4 *)(xq + c * 16);
    i32 s = dot4(wv.x, xv.x, 0); s = dot4(wv.y, xv.y, s); s = dot4(wv.z, xv.z, s); s = dot4(wv.w, xv.w, s);
    acc += ((f32)wd[c / 2] * xd[c / 2]) * (f32)s;
  }
  for (u32 o = LPR / 2; o; o >>= 1) acc += shfl_xor(acc, o);
  if (gl == 0) epilogue(a.mode, acc, n, a.y + (u64)e * a.N, a.res, a.inj, a.N);
}
HD_KERNEL HD_BLOCK(256) void k_mvq8(mvq_args a) { mvq8<32>(a); }
HD_KERNEL HD_BLOCK(256) void k_mvq8_8(mvq_args a) { mvq8<8>(a); }
HD_KERNEL HD_BLOCK(256) void k_mvq8_4(mvq_args a) { mvq8<4>(a); }

// F32 weights x f32 activations (router, alpha / beta, inject, shared gate). Wave per row.
struct mvf_args { const f32 *W; const f32 *x; f32 *y; u32 N, K, mode; };
HD_KERNEL HD_BLOCK(256) void k_mvf(mvf_args a) {
  const u32 n = bid() * 8 + tid() / 32, l = lane();
  if (n >= a.N) return;
  const f32 *row = a.W + (u64)n * a.K;
  f32 acc = 0;
  for (u32 k = l * 4; k < a.K; k += 128) {
    const f32x4 w = *(const f32x4 *)(row + k), x = *(const f32x4 *)(a.x + k);
    acc += w.x * x.x; acc += w.y * x.y; acc += w.z * x.z; acc += w.w * x.w;
  }
  acc = wave_sum(acc);
  if (l == 0) epilogue(a.mode, acc, n, a.y, nullptr, nullptr, a.N);
}

// K-quants (Q4_K 144 B / Q5_K 176 B per 256) expert gate|up: grid (2 Nh / 8, TOPK). Row r < Nh: gate tensor, else up.
// Unit = (superblock, pair j, half h): 16 low nibbles of sub-block 2j and 16 high nibbles of sub-block 2j+1.
HD_DEV void scale_min_k4(u32 j, const u8 *q, u32 &d, u32 &m) {
  if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
  else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
struct mvk_args { const u8 *Wg, *Wu; const u32 *sel; const i8 *xq; const f32 *xd; f32 *y; u32 Nh, K; };
template <int Q5> HD_DEV void mvk(const mvk_args &a) {
  constexpr u32 SB = Q5 ? 176 : 144, QO = Q5 ? 48 : 16;
  const u32 w = tid() / 32, l = lane(), r = bid() * 8 + w, e = bidy();
  if (r >= 2 * a.Nh) return;
  const u64 ex = a.sel[e];
  const u8 *W = r < a.Nh ? a.Wg : a.Wu;
  const u32 rr = r < a.Nh ? r : r - a.Nh, nsb = a.K / 256;
  const u8 *row = W + (ex * a.Nh + rr) * nsb * SB;
  f32 acc = 0;
  for (u32 u = l; u < nsb * 8; u += 32) {
    const u32 sb = u / 8, j = (u / 2) % 4, h = u % 2;
    const u8 *b = row + sb * SB;
    const f32 d = h2f(b), dmin = h2f(b + 2);
    u32 scl, ml, sch, mh;
    scale_min_k4(2 * j, b + 4, scl, ml); scale_min_k4(2 * j + 1, b + 4, sch, mh);
    const u32x4 qv = *(const u32x4 *)(b + QO + j * 32 + h * 16);
    u32 lo[4], hi[4];
    for (u32 i = 0; i < 4; i++) { lo[i] = qv[i] & 0x0F0F0F0Fu; hi[i] = (qv[i] >> 4) & 0x0F0F0F0Fu; }
    if constexpr (Q5) {
      const u32x4 qh = *(const u32x4 *)(b + 16 + h * 16);
      for (u32 i = 0; i < 4; i++) { lo[i] |= ((qh[i] >> (2 * j)) & 0x01010101u) << 4; hi[i] |= ((qh[i] >> (2 * j + 1)) & 0x01010101u) << 4; }
    }
    const u32 xb = sb * 8 + 2 * j;
    const i8 *xa = a.xq + sb * 256 + j * 64 + h * 16;
    const i32x4 x0 = *(const i32x4 *)xa, x1 = *(const i32x4 *)(xa + 32);
    i32 dl = 0, dh = 0, ul = 0, uh = 0;
    for (u32 i = 0; i < 4; i++) {
      dl = dot4((i32)lo[i], x0[i], dl); dh = dot4((i32)hi[i], x1[i], dh);
      ul = dot4(0x01010101, x0[i], ul); uh = dot4(0x01010101, x1[i], uh);
    }
    const f32 dxl = a.xd[xb], dxh = a.xd[xb + 1];
    const f32 sumd = dxl * (f32)(dl * (i32)scl) + dxh * (f32)(dh * (i32)sch);
    const f32 summ = dxl * (f32)(ul * (i32)ml) + dxh * (f32)(uh * (i32)mh);
    acc += d * sumd - dmin * summ;
  }
  acc = wave_sum(acc);
  if (l == 0) a.y[(u64)e * 2 * a.Nh + r] = acc;
}
HD_KERNEL HD_BLOCK(256) void k_mvq4k(mvk_args a) { mvk<0>(a); }
HD_KERNEL HD_BLOCK(256) void k_mvq5k(mvk_args a) { mvk<1>(a); }

// Q5_1 (24 B per 32: d, m f16, qh u32, qs[16]) experts: grid (N / 8, TOPK), input per expert (K = 640).
// Unit = half block h: low nibbles of qs[8h..8h+7] (elements 8h..) and high nibbles (elements 16 + 8h..).
HD_DEV u32 bits4_to_bytes(u32 b) { return ((b & 1u) | ((b & 2u) << 7) | ((b & 4u) << 14) | ((b & 8u) << 21)) << 4; }
struct mv51_args { const u8 *W; const u32 *sel; const i8 *xq; const f32 *xd, *xs; f32 *y; u32 N, K, xstride; };
HD_KERNEL HD_BLOCK(256) void k_mvq51(mv51_args a) {
  const u32 w = tid() / 32, l = lane(), n = bid() * 8 + w, e = bidy();
  if (n >= a.N) return;
  const u32 nb = a.K / 32;
  const u8 *row = a.W + ((u64)a.sel[e] * a.N + n) * nb * 24;
  const i8 *xq = a.xq + (u64)e * a.xstride;
  const f32 *xd = a.xd + (u64)e * (a.xstride / 32), *xs = a.xs + (u64)e * (a.xstride / 32);
  f32 acc = 0;
  for (u32 u = l; u < nb * 2; u += 32) {
    const u32 bk = u / 2, h = u % 2;
    const u8 *b = row + bk * 24;
    const f32 d = h2f(b), m = h2f(b + 2);
    const u32 qh = *(const u32 *)(b + 4);
    const u32 q0 = *(const u32 *)(b + 8 + h * 8), q1 = *(const u32 *)(b + 12 + h * 8);
    const u32 l0 = (q0 & 0x0F0F0F0Fu) | bits4_to_bytes((qh >> (8 * h)) & 0xF);
    const u32 l1 = (q1 & 0x0F0F0F0Fu) | bits4_to_bytes((qh >> (8 * h + 4)) & 0xF);
    const u32 g0 = ((q0 >> 4) & 0x0F0F0F0Fu) | bits4_to_bytes((qh >> (16 + 8 * h)) & 0xF);
    const u32 g1 = ((q1 >> 4) & 0x0F0F0F0Fu) | bits4_to_bytes((qh >> (16 + 8 * h + 4)) & 0xF);
    const i8 *xb = xq + bk * 32;
    const u32x2 xl = *(const u32x2 *)(xb + 8 * h), xh = *(const u32x2 *)(xb + 16 + 8 * h);
    i32 s = dot4((i32)l0, (i32)xl.x, 0); s = dot4((i32)l1, (i32)xl.y, s);
    s = dot4((i32)g0, (i32)xh.x, s); s = dot4((i32)g1, (i32)xh.y, s);
    acc += d * xd[bk] * (f32)s + m * xs[bk] * 0.5f;
  }
  acc = wave_sum(acc);
  if (l == 0) a.y[(u64)e * a.N + n] = acc;
}

// ---------------------------------------------------------------- gated delta net (decode)
// causal conv (kernel 4, state = 3 previous inputs) + silu over the 10240 q|k|v channels
HD_KERNEL HD_BLOCK(256) void k_gconv(const f32 *x, const f32 *w, f32 *st, f32 *cv) {
  const u32 c = bid() * 256 + tid();
  const f32 s0 = st[c * 3], s1 = st[c * 3 + 1], s2 = st[c * 3 + 2], x3 = x[c];
  f32 o = 0.0f;
  o += s0 * w[c * 4 + 0]; o += s1 * w[c * 4 + 1]; o += s2 * w[c * 4 + 2]; o += x3 * w[c * 4 + 3];
  cv[c] = silu(o);
  st[c * 3] = s1; st[c * 3 + 1] = s2; st[c * 3 + 2] = x3;
}
// one v head per workgroup: l2-norm q, k (head h % 16), delta rule on the 128 x 128 state (stored S[col][row]),
// gated rms norm (sigmoid(z)), q8_1 of the output for ssm_out
struct grec_args { const f32 *cv, *alpha, *beta, *dt, *A; f32 *S; const f32 *z, *nw; i8 *yq; f32 *yd, *ys; };
HD_KERNEL HD_BLOCK(256) void k_grec(grec_args a) {
  HD_SHARED f32 qs[128], ks[128], ob[128], red[8];
  const u32 h = bid(), t = tid(), kh = h % Q38_GKH;
  {   // l2 norm: rms_norm(x, eps / 128) / sqrt(128)
    const f32 v = t < 128 ? a.cv[kh * 128 + t] : a.cv[Q38_GKH * 128 + kh * 128 + t - 128];
    const f32 ss = wave_sum(v * v);
    if (lane() == 0) red[t / 32] = ss;
    sync();
    const u32 b0 = t < 128 ? 0 : 4;
    const f32 tot = red[b0] + red[b0 + 1] + red[b0 + 2] + red[b0 + 3];
    const f32 o = (v * (1.0f / __builtin_sqrtf(tot / 128.0f + Q38_EPS / 128.0f))) * 0.08838834764831845f;
    if (t < 128) qs[t] = o; else ks[t - 128] = o;
  }
  sync();
  const f32 beta = sigmoid(a.beta[h]);
  const f32 ge = exp_(softplus(a.alpha[h] + a.dt[h]) * a.A[h]);
  const u32 col = t / 2, half = t % 2;
  f32 *sp = a.S + ((u64)h * 128 + col) * 128 + half * 64;
  f32 s[64];
  for (u32 i = 0; i < 64; i += 4) { const f32x4 v = *(const f32x4 *)(sp + i); s[i] = v.x; s[i + 1] = v.y; s[i + 2] = v.z; s[i + 3] = v.w; }
  f32 kv = 0;
  for (u32 i = 0; i < 64; i++) kv += s[i] * ks[half * 64 + i];
  kv += shfl_xor(kv, 1);
  const f32 delta = (a.cv[2 * Q38_GKH * 128 + h * 128 + col] - ge * kv) * beta;
  f32 at = 0;
  for (u32 i = 0; i < 64; i++) { s[i] = ge * s[i] + ks[half * 64 + i] * delta; at += s[i] * qs[half * 64 + i]; }
  at += shfl_xor(at, 1);
  for (u32 i = 0; i < 64; i += 4) *(f32x4 *)(sp + i) = (f32x4){ s[i], s[i + 1], s[i + 2], s[i + 3] };
  if (half == 0) ob[col] = at * 0.08838834764831845f;
  sync();
  if (t < 128) {   // gated rms norm over the head
    const f32 v = ob[t];
    const f32 ss = wave_sum(v * v);
    if (lane() == 0) red[t / 32] = ss;
  }
  sync();
  if (t < 128) {
    const f32 tot = red[0] + red[1] + red[2] + red[3];
    const f32 y = ((ob[t] * (1.0f / __builtin_sqrtf(tot / 128.0f + Q38_EPS))) * a.nw[t]) * sigmoid(a.z[h * 128 + t]);
    q81_store(y, h * 128 + t, a.yq, a.yd, a.ys);
  }
}

// ---------------------------------------------------------------- full attention (decode)
// grid 26: q heads 0..23 (norm + rope -> qr), kv heads 24, 25 (norm + rope -> K cache, V -> V cache); cs = cos[32] | sin[32]
struct aprep_args { const f32 *qf, *k, *v, *qn, *kn, *cs; f32 *qr; f16 *kc, *vc; u32 pos; };
HD_KERNEL HD_BLOCK(256) void k_aprep(aprep_args a) {
  HD_SHARED f32 red[8], xs[256];
  const u32 h = bid(), t = tid();
  const f32 x = h < Q38_AH ? a.qf[h * 512 + t] : a.k[(h - Q38_AH) * 256 + t];
  const f32 tot = block_sum<8>(x * x, red);
  f32 o = (x * (1.0f / __builtin_sqrtf(tot / 256.0f + Q38_EPS))) * (h < Q38_AH ? a.qn[t] : a.kn[t]);
  xs[t] = o;
  sync();
  if (t < Q38_AROT) {
    const u32 i = t % 32;
    const f32 x0 = xs[i], x1 = xs[i + 32], c = a.cs[i], s = a.cs[32 + i];
    o = t < 32 ? x0 * c - x1 * s : x0 * s + x1 * c;
  }
  if (h < Q38_AH) a.qr[h * 256 + t] = o;
  else {
    const u32 g = h - Q38_AH;
    a.kc[(u64)a.pos * 512 + g * 256 + t] = (f16)o;
    a.vc[(u64)a.pos * 512 + g * 256 + t] = (f16)a.v[g * 256 + t];
  }
}
// dense causal attention over n keys (scores in LDS), output gate sigmoid, q8_1 for attn_output. grid 24 heads.
struct adec_args { const f32 *qr; const f16 *kc, *vc; const f32 *qf; u32 n; i8 *oq; f32 *od, *os; };
HD_KERNEL HD_BLOCK(256) void k_adec(adec_args a) {
  HD_SHARED f32 q[256], sc[Q38_MAXCTX + 8], red[8];
  const u32 h = bid(), t = tid(), g = h / (Q38_AH / Q38_AKV);
  q[t] = a.qr[h * 256 + t];
  sync();
  f32 mx = -3.0e38f;
  for (u32 j = t; j < a.n; j += 256) {
    const f16 *k = a.kc + (u64)j * 512 + g * 256;
    f32 d = 0;
    for (u32 i = 0; i < 256; i++) d += q[i] * (f32)k[i];
    d *= 0.0625f;
    sc[j] = d;
    mx = __builtin_fmaxf(mx, d);
  }
  mx = block_max<8>(mx, red);
  f32 sum = 0;
  for (u32 j = t; j < a.n; j += 256) { const f32 e = exp_(sc[j] - mx); sc[j] = e; sum += e; }
  sum = block_sum<8>(sum, red);
  f32 o = 0;
  for (u32 j = 0; j < a.n; j++) o += sc[j] * (f32)a.vc[(u64)j * 512 + g * 256 + t];
  o = o / sum;
  const f32 y = o * sigmoid(a.qf[h * 512 + 256 + t]);
  q81_store(y, h * 256 + t, a.oq, a.od, a.os);
}

// ---------------------------------------------------------------- MoE
// softmax over 512 experts, top 10 (descending, lower index first on ties), weights normalized
HD_KERNEL HD_BLOCK(512) void k_route(const f32 *lg, u32 *sel, f32 *wsel) {
  HD_SHARED f32 red[16], pr[Q38_NE];
  HD_SHARED u32 idx[Q38_TOPK];
  const u32 t = tid();
  const f32 l = lg[t];
  const f32 mx = block_max<16>(l, red);
  const f32 e = exp_(l - mx);
  const f32 sum = block_sum<16>(e, red);
  const f32 p = e * (1.0f / sum);
  pr[t] = p;
  sync();
  u32 rank = 0;
  for (u32 i = 0; i < Q38_NE; i++) { const f32 o = pr[i]; rank += (o > p || (o == p && i < t)) ? 1u : 0u; }
  if (rank < Q38_TOPK) idx[rank] = t;
  sync();
  if (t == 0) {
    f32 ws = 0;
    for (u32 k = 0; k < Q38_TOPK; k++) ws += pr[idx[k]];
    ws = __builtin_fmaxf(ws, 6.103515625e-5f);
    for (u32 k = 0; k < Q38_TOPK; k++) { sel[k] = idx[k]; wsel[k] = pr[idx[k]] / ws; }
  }
}
// act = silu(gate) * up for the 10 experts (gu [10][1280]) and the shared expert (sg | su), q8_1 of each 640
HD_KERNEL HD_BLOCK(256) void k_moe_act(const f32 *gu, const f32 *shg, const f32 *shu, i8 *q, f32 *d, f32 *s) {
  const u32 i = bid() * 256 + tid();   // 0 .. 11 * 640 (whole waves past the end exit)
  if (i >= (Q38_TOPK + 1) * Q38_FF) return;
  const u32 e = i / Q38_FF, j = i % Q38_FF;
  f32 v;
  if (e < Q38_TOPK) v = silu(gu[e * 2 * Q38_FF + j]) * gu[e * 2 * Q38_FF + Q38_FF + j];
  else v = silu(shg[j]) * shu[j];
  q81_store(v, i, q, d, s);
}
// ffn out = sum_e w_e down_e (expert order) + shared * sigmoid(shared gate), then residual update with the ffn inject
HD_KERNEL HD_BLOCK(256) void k_moe_comb(const f32 *dn, const f32 *wsel, const f32 *sh, const f32 *sg, f32 *res, const f32 *inj) {
  const u32 d = bid() * 256 + tid();
  f32 o = dn[d] * wsel[0];
  for (u32 e = 1; e < Q38_TOPK; e++) o = o + dn[e * Q38_D + d] * wsel[e];
  o = o + sh[d] * sigmoid(sg[0]);
  for (u32 s = 0; s < Q38_HC; s++) res[s * Q38_D + d] = res[s * Q38_D + d] + o * (2.0f * sigmoid(inj[s]));
}

// ---------------------------------------------------------------- per-layer n-gram embeddings (layer 1)
// grid 4 (stream). key [10240], val [2560] from the gathered embedding; hist ring of 9 normalized conv inputs.
struct ple_args { const f32 *key, *val; f32 *res; const f32 *nk, *nq, *nc, *cw; f32 *hist; u32 pos; };
HD_KERNEL HD_BLOCK(256) void k_ple(ple_args a) {
  HD_SHARED f32 red[8];
  const u32 s = bid(), t = tid();
  f32 kv[10], qv[10], ks = 0, qs = 0;
  for (u32 i = 0; i < 10; i++) {
    kv[i] = a.key[s * Q38_D + t + 256 * i]; qv[i] = a.res[s * Q38_D + t + 256 * i];
    ks += kv[i] * kv[i]; qs += qv[i] * qv[i];
  }
  const f32 kr = 1.0f / __builtin_sqrtf(block_sum<8>(ks, red) / Q38_D + Q38_EPS);
  const f32 qr = 1.0f / __builtin_sqrtf(block_sum<8>(qs, red) / Q38_D + Q38_EPS);
  f32 dp = 0;
  for (u32 i = 0; i < 10; i++) { const u32 j = s * Q38_D + t + 256 * i; dp += ((kv[i] * kr) * a.nk[j]) * ((qv[i] * qr) * a.nq[j]); }
  const f32 sd = block_sum<8>(dp, red) * (1.0f / __builtin_sqrtf((f32)Q38_D));
  const f32 mag = __builtin_sqrtf(__builtin_fmaxf(__builtin_fabsf(sd), 1e-6f));
  const f32 gate = sigmoid((sd > 0 ? 1.0f : sd < 0 ? -1.0f : 0.0f) * mag);
  f32 gv[10], gs = 0;
  for (u32 i = 0; i < 10; i++) { gv[i] = a.val[t + 256 * i] * gate; gs += gv[i] * gv[i]; }
  const f32 gr = 1.0f / __builtin_sqrtf(block_sum<8>(gs, red) / Q38_D + Q38_EPS);
  const u32 p = a.pos;
  for (u32 i = 0; i < 10; i++) {
    const u32 c = s * Q38_D + t + 256 * i;
    const f32 nx = (gv[i] * gr) * a.nc[c];
    const f32 x9 = p >= 9 ? a.hist[((p - 9) % 9) * Q38_HCD + c] : 0.0f;
    const f32 x6 = p >= 6 ? a.hist[((p - 6) % 9) * Q38_HCD + c] : 0.0f;
    const f32 x3 = p >= 3 ? a.hist[((p - 3) % 9) * Q38_HCD + c] : 0.0f;
    f32 co = x9 * a.cw[c * 4 + 0];
    co = co + x6 * a.cw[c * 4 + 1];
    co = co + x3 * a.cw[c * 4 + 2];
    co = co + nx * a.cw[c * 4 + 3];
    a.hist[(p % 9) * Q38_HCD + c] = nx;
    a.res[c] = qv[i] + (gv[i] + silu(co));
  }
}

// ---------------------------------------------------------------- lm head argmax
HD_KERNEL HD_BLOCK(1024) void k_argmax(const f32 *lg, u32 *tok) {
  HD_SHARED f32 bv[32]; HD_SHARED u32 bi[32];
  const u32 t = tid();
  f32 best = -3.0e38f; u32 bidx = 0;
  for (u32 i = t; i < Q38_V; i += 1024) { const f32 v = lg[i]; if (v > best) { best = v; bidx = i; } }
  for (u32 o = 16; o; o >>= 1) {
    const f32 ov = shfl_xor(best, o);
    const u32 oi = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane() ^ o) << 2), (i32)bidx);
    if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
  }
  if (lane() == 0) { bv[t / 32] = best; bi[t / 32] = bidx; }
  sync();
  if (t == 0) {
    for (u32 w = 0; w < 32; w++) if (bv[w] > best || (bv[w] == best && bi[w] < bidx)) { best = bv[w]; bidx = bi[w]; }
    tok[0] = bidx;
  }
}

// ======================================================================== batched prefill (T tokens of one sequence)
typedef i32 v4i __attribute__((ext_vector_type(4)));
typedef i32 v8i __attribute__((ext_vector_type(8)));
// q8_1 of T rows of n values, plus the integer sum of each 32-block (K-quant min terms)
HD_KERNEL HD_BLOCK(256) void k_q81u(const f32 *x, i8 *q, f32 *d, f32 *s, f32 *u, u32 n) {
  const u32 i = bid() * 256 + tid();
  if (i >= n) return;
  const f32 v = x[i];
  const f32 am = wave_max(__builtin_fabsf(v));
  const f32 sm = wave_sum(v);
  const f32 dd = am / 127.0f;
  const i8 qv = am == 0.0f ? (i8)0 : (i8)__builtin_roundf(v / dd);
  q[i] = qv;
  const f32 us = wave_sum((f32)qv);
  if (lane() == 0) { d[i / 32] = (f32)(f16)dd; s[i / 32] = (f32)(f16)sm; u[i / 32] = us; }
}
HD_DEV void q81u_store(f32 v, u32 i, i8 *q, f32 *d, f32 *s, f32 *u) {
  const f32 am = wave_max(__builtin_fabsf(v));
  const f32 sm = wave_sum(v);
  const f32 dd = am / 127.0f;
  const i8 qv = am == 0.0f ? (i8)0 : (i8)__builtin_roundf(v / dd);
  q[i] = qv;
  const f32 us = wave_sum((f32)qv);
  if (lane() == 0) { d[i / 32] = (f32)(f16)dd; s[i / 32] = (f32)(f16)sm; u[i / 32] = us; }
}
HD_KERNEL HD_BLOCK(256) void k_embed_b(const i8 *qs, const f16 *dq, const u32 *tok, f32 *res) {
  const u32 t = tok[bid()];
  f32 *r = res + (u64)bid() * Q38_HCD;
  for (u32 i = tid(); i < Q38_D; i += 256) {
    const f32 v = (f32)qs[(u64)t * Q38_D + i] * (f32)dq[(u64)t * (Q38_D / 32) + i / 32];
    for (u32 s = 0; s < Q38_HC; s++) r[s * Q38_D + i] = v;
  }
}
// grid (4, T)
HD_KERNEL HD_BLOCK(256) void k_hcnorm_b(const f32 *res, const f32 *w, f32 *xn, i8 *xq, f32 *xd, f32 *xs, f32 *xu) {
  HD_SHARED f32 red[8];
  const u32 s = bid(), t = tid(), tk = bidy();
  const f32 *r = res + (u64)tk * Q38_HCD + s * Q38_D;
  f32 v[10], ss = 0;
  for (u32 i = 0; i < 10; i++) { v[i] = r[t + 256 * i]; ss += v[i] * v[i]; }
  const f32 tot = block_sum<8>(ss, red);
  const f32 sc = 1.0f / __builtin_sqrtf(tot / Q38_D + Q38_EPS);
  for (u32 i = 0; i < 10; i++) {
    const u32 j = s * Q38_D + t + 256 * i;
    const f32 o = (v[i] * sc) * w[j];
    const u64 g = (u64)tk * Q38_HCD + j;
    xn[g] = o;
    q81u_store(o, (u32)g, xq, xd, xs, xu);
  }
}
// grid (10, T)
HD_KERNEL HD_BLOCK(256) void k_hcmix_b(const f32 *xn, const f32 *gate, f32 *mixed, i8 *q, f32 *d, f32 *s, f32 *u) {
  const u32 i = bid() * 256 + tid(), tk = bidy();
  const f32 *x = xn + (u64)tk * Q38_HCD, *g = gate + (u64)tk * Q38_HCD;
  f32 m = x[i] * sigmoid(g[i]);
  for (u32 c = 1; c < Q38_HC; c++) m = m + x[c * Q38_D + i] * sigmoid(g[c * Q38_D + i]);
  m = m * 0.25f;
  mixed[(u64)tk * Q38_D + i] = m;
  q81u_store(m, tk * Q38_D + i, q, d, s, u);
}
// F32 weights x f32 rows: grid (N / 8, T), wave per (row, token)
struct mvfb_args { const f32 *W; const f32 *x; f32 *y; u32 N, K, mode, ldx; };
HD_KERNEL HD_BLOCK(256) void k_mvf_b(mvfb_args a) {
  const u32 n = bid() * 8 + tid() / 32, l = lane(), tk = bidy();
  if (n >= a.N) return;
  const f32 *row = a.W + (u64)n * a.K, *x = a.x + (u64)tk * a.ldx;
  f32 acc = 0;
  for (u32 k = l * 4; k < a.K; k += 128) {
    const f32x4 w = *(const f32x4 *)(row + k), xv = *(const f32x4 *)(x + k);
    acc += w.x * xv.x; acc += w.y * xv.y; acc += w.z * xv.z; acc += w.w * xv.w;
  }
  acc = wave_sum(acc);
  if (l == 0) epilogue(a.mode, acc, n, a.y + (u64)tk * a.N, nullptr, nullptr, a.N);
}

// ---------------------------------------------------------------- integer GEMM: q8_1 activations x quantized weights
// C[m][n] = sum_k A[m][k] W[n][k]. Per 32-block b: int32 dot of the int8 values (WMMA iu8), then
//   Q8_0: d_w dx sum         Q5_1: d_w dx sum + m_w sx         Q4_K / Q5_K: (d sc)_w dx sum - (dmin m)_w dx usum
// Tile BM x 128, K step 64 (two 32-blocks). Dense: A row m = token. Grouped (tl != 0): tile = (expert, first row of the
// expert's assignment list), A row = lst[...] / div (token for gate/up, assignment for down), output row = assignment.
enum { WT_Q8 = 0, WT_Q51 = 1, WT_Q4K = 2, WT_Q5K = 3 };
enum { GE_STORE = 0, GE_SILU4 = 1, GE_RES = 2 };
struct gq_args {
  const void *W; const f16 *Wd;                      // Q8_0: qs / d planes; others: blocks
  const i8 *xq; const f32 *xd, *xs, *xu;             // activations (row stride K)
  f32 *y; f32 *res; const f32 *inj;                  // output rows (stride ldy) / residual update
  const u32 *tl, *ntl, *off, *lst;                   // grouped mode
  u32 M, N, K, ldy, mode, div;
};
HD_DEV v8i wmma_iu8(v4i a, v4i b, v8i c) { return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false); }
template <int WT, int BM>
HD_DEV void gemm_q(const gq_args &a) {
  // 8 waves: WM (m) x WN (n); wave tile (BM / WM) x (BN / WN) = MI x NJ fragments of 16 x 16
  constexpr u32 BN = 128, BK = 64, LD = BK + 16, WM = BM >= 32 ? 2 : 1, WN = 8 / WM, MI = BM / WM / 16, NJ = BN / WN / 16;
  HD_SHARED i8 As[BM * LD];
  HD_SHARED i8 Bs[BN * LD];
  HD_SHARED f32 Ad[BM][2], Am[BM][2], Bd[BN][2], Bm[BN][2];
  HD_SHARED u32 rows[BM];
  const u32 t = tid(), w = t / 32, l = lane(), wm = w / WN, wn = w % WN;
  u32 m0, n0 = bidy() * BN, e = 0, cnt = a.M;
  if (a.tl) {
    if (bid() >= a.ntl[0]) return;
    const u32 tv = a.tl[bid()]; e = tv >> 16; m0 = tv & 0xffff;
    cnt = a.off[e + 1] - a.off[e];
    if (t < BM) rows[t] = m0 + t < cnt ? a.lst[a.off[e] + m0 + t] : 0xffffffffu;
  } else {
    m0 = bid() * BM;
    if (t < BM) rows[t] = m0 + t < a.M ? m0 + t : 0xffffffffu;
  }
  sync();
  const u32 nb = a.K / 32;
  f32 acc[MI][NJ][8];
  #pragma unroll
  for (u32 i = 0; i < MI; i++) for (u32 j = 0; j < NJ; j++) for (u32 v = 0; v < 8; v++) acc[i][j][v] = 0;
  // loaders: A: thread -> row t / 4 (BM = 64) or t / 16 (BM = 16), 16 bytes; B: thread -> row t / 2, one 32-block
  for (u32 k0 = 0; k0 < a.K; k0 += BK) {
    sync();
    for (u32 c = t; c < BM * 4; c += 256) {
      const u32 r = c / 4, kc = (c % 4) * 16, rr = rows[r];
      v4i v = {0, 0, 0, 0};
      if (rr != 0xffffffffu) v = *(const v4i *)(a.xq + (u64)(rr / a.div) * a.K + k0 + kc);
      *(v4i *)(As + r * LD + kc) = v;
    }
    if (t < BM * 2) {
      const u32 r = t / 2, h = t % 2, rr = rows[r];
      f32 dx = 0, mx = 0;
      if (rr != 0xffffffffu) {
        const u64 bi = (u64)(rr / a.div) * nb + k0 / 32 + h;
        dx = a.xd[bi];
        mx = WT == WT_Q51 ? a.xs[bi] : (WT == WT_Q8 ? 0.0f : a.xu[bi] * dx);
      }
      Ad[r][h] = dx; Am[r][h] = mx;
    }
    {
      const u32 r = t / 2, h = t % 2, n = n0 + r, blk = k0 / 32 + h;
      u32 qv[8]; f32 dw = 0, mw = 0;
      #pragma unroll
      for (u32 i = 0; i < 8; i++) qv[i] = 0;
      if (n < a.N) {
        if constexpr (WT == WT_Q8) {
          const u64 rowq = ((u64)e * a.N + n) * a.K;
          const u32x4 v0 = *(const u32x4 *)((const i8 *)a.W + rowq + blk * 32), v1 = *(const u32x4 *)((const i8 *)a.W + rowq + blk * 32 + 16);
          qv[0] = v0.x; qv[1] = v0.y; qv[2] = v0.z; qv[3] = v0.w; qv[4] = v1.x; qv[5] = v1.y; qv[6] = v1.z; qv[7] = v1.w;
          dw = (f32)a.Wd[((u64)e * a.N + n) * nb + blk];
        } else if constexpr (WT == WT_Q51) {
          const u8 *b = (const u8 *)a.W + (((u64)e * a.N + n) * nb + blk) * 24;
          dw = h2f(b); mw = h2f(b + 2);
          const u32 qh = *(const u32 *)(b + 4);
          #pragma unroll
          for (u32 i = 0; i < 4; i++) {
            const u32 qq = *(const u32 *)(b + 8 + 4 * i);
            qv[i] = (qq & 0x0F0F0F0Fu) | bits4_to_bytes((qh >> (4 * i)) & 0xF);
            qv[4 + i] = ((qq >> 4) & 0x0F0F0F0Fu) | bits4_to_bytes((qh >> (16 + 4 * i)) & 0xF);
          }
        } else {
          constexpr u32 SB = WT == WT_Q5K ? 176 : 144, QO = WT == WT_Q5K ? 48 : 16;
          const u8 *b = (const u8 *)a.W + (((u64)e * a.N + n) * (a.K / 256) + blk / 8) * SB;
          const u32 sbk = blk % 8, j = sbk / 2, hi = sbk % 2;
          u32 sc, mn; scale_min_k4(sbk, b + 4, sc, mn);
          dw = h2f(b) * (f32)sc; mw = h2f(b + 2) * (f32)mn;
          #pragma unroll
          for (u32 i = 0; i < 8; i++) {
            const u32 qq = *(const u32 *)(b + QO + j * 32 + 4 * i);
            u32 v = hi ? (qq >> 4) & 0x0F0F0F0Fu : qq & 0x0F0F0F0Fu;
            if constexpr (WT == WT_Q5K) v |= ((*(const u32 *)(b + 16 + 4 * i) >> sbk) & 0x01010101u) << 4;
            qv[i] = v;
          }
        }
      }
      #pragma unroll
      for (u32 i = 0; i < 2; i++) *(u32x4 *)(Bs + r * LD + h * 32 + i * 16) = (u32x4){ qv[4 * i], qv[4 * i + 1], qv[4 * i + 2], qv[4 * i + 3] };
      Bd[r][h] = dw; Bm[r][h] = mw;
    }
    sync();
    #pragma unroll
    for (u32 h = 0; h < 2; h++) {
      v8i part[MI][NJ];
      #pragma unroll
      for (u32 i = 0; i < MI; i++) for (u32 j = 0; j < NJ; j++) part[i][j] = (v8i){0, 0, 0, 0, 0, 0, 0, 0};
      for (u32 kk = h * 32; kk < h * 32 + 32; kk += 16) {
        v4i fa[MI], fb[NJ];
        #pragma unroll
        for (u32 i = 0; i < MI; i++) fa[i] = *(const v4i *)(As + (wm * (BM / WM) + i * 16 + (l & 15)) * LD + kk);
        #pragma unroll
        for (u32 j = 0; j < NJ; j++) fb[j] = *(const v4i *)(Bs + (wn * (BN / WN) + j * 16 + (l & 15)) * LD + kk);
        #pragma unroll
        for (u32 i = 0; i < MI; i++) for (u32 j = 0; j < NJ; j++) part[i][j] = wmma_iu8(fa[i], fb[j], part[i][j]);
      }
      #pragma unroll
      for (u32 j = 0; j < NJ; j++) {
        const u32 nn = wn * (BN / WN) + j * 16 + (l & 15);
        const f32 dw = Bd[nn][h], mw = Bm[nn][h];
        #pragma unroll
        for (u32 i = 0; i < MI; i++)
          #pragma unroll
          for (u32 v = 0; v < 8; v++) {
            const u32 mm = wm * (BM / WM) + i * 16 + 2 * v + (l >> 4);
            const f32 p = (f32)part[i][j][v] * (Ad[mm][h] * dw);
            acc[i][j][v] += WT == WT_Q8 ? p : WT == WT_Q51 ? p + Am[mm][h] * mw : p - Am[mm][h] * mw;
          }
      }
    }
  }
  #pragma unroll
  for (u32 i = 0; i < MI; i++)
    #pragma unroll
    for (u32 j = 0; j < NJ; j++) {
      const u32 n = n0 + wn * (BN / WN) + j * 16 + (l & 15);
      if (n >= a.N) continue;
      #pragma unroll
      for (u32 v = 0; v < 8; v++) {
        const u32 mm = wm * (BM / WM) + i * 16 + 2 * v + (l >> 4), rr = rows[mm];
        if (rr == 0xffffffffu) continue;
        const f32 x = acc[i][j][v];
        if (a.mode == GE_STORE) a.y[(u64)rr * a.ldy + n] = x;
        else if (a.mode == GE_SILU4) a.y[(u64)rr * a.ldy + n] = silu(x * 0.25f);
        else {
          f32 *r = a.res + (u64)rr * Q38_HCD;
          for (u32 s = 0; s < Q38_HC; s++) r[s * Q38_D + n] = r[s * Q38_D + n] + x * (2.0f * sigmoid(a.inj[rr * 4 + s]));
        }
      }
    }
}
HD_KERNEL HD_BLOCK(256) void k_gq8(gq_args a) { gemm_q<WT_Q8, 64>(a); }
HD_KERNEL HD_BLOCK(256) void k_gq8_16(gq_args a) { gemm_q<WT_Q8, 16>(a); }
HD_KERNEL HD_BLOCK(256) void k_gq51(gq_args a) { gemm_q<WT_Q51, 64>(a); }
HD_KERNEL HD_BLOCK(256) void k_gq51_16(gq_args a) { gemm_q<WT_Q51, 16>(a); }
HD_KERNEL HD_BLOCK(256) void k_gq4k(gq_args a) { gemm_q<WT_Q4K, 64>(a); }
HD_KERNEL HD_BLOCK(256) void k_gq4k_16(gq_args a) { gemm_q<WT_Q4K, 16>(a); }
HD_KERNEL HD_BLOCK(256) void k_gq5k(gq_args a) { gemm_q<WT_Q5K, 64>(a); }
HD_KERNEL HD_BLOCK(256) void k_gq5k_16(gq_args a) { gemm_q<WT_Q5K, 16>(a); }

// ---------------------------------------------------------------- gated delta net (prefill)
// conv + silu: grid (40, ceil(T / 32)); a thread = one channel x 32 tokens; tile 0 writes the new state
HD_KERNEL HD_BLOCK(256) void k_gconv_b(const f32 *x, const f32 *w, f32 *st, f32 *cv, u32 T) {
  const u32 c = bid() * 256 + tid();
  const i32 t0 = (i32)(bidy() * 32), t1 = t0 + 32 < (i32)T ? t0 + 32 : (i32)T;
  auto X = [&](i32 t) -> f32 { return t < 0 ? st[c * 3 + (u32)(t + 3)] : x[(u64)t * Q38_GQKV + c]; };
  const f32 w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
  f32 x0 = X(t0 - 3), x1 = X(t0 - 2), x2 = X(t0 - 1);
  for (i32 t = t0; t < t1; t++) {
    const f32 x3 = X(t);
    f32 o = 0.0f;
    o += x0 * w0; o += x1 * w1; o += x2 * w2; o += x3 * w3;
    cv[(u64)t * Q38_GQKV + c] = silu(o);
    x0 = x1; x1 = x2; x2 = x3;
  }
  if (bidy() == 0) {
    const i32 Ti = (i32)T;
    const f32 n0 = X(Ti - 3), n1 = X(Ti - 2), n2 = X(Ti - 1);   // only tile 0 reads the old state (same thread)
    st[c * 3] = n0; st[c * 3 + 1] = n1; st[c * 3 + 2] = n2;
  }
}
// l2 norm of the q / k heads in place: grid (32, T), 128 threads
HD_KERNEL HD_BLOCK(128) void k_gl2_b(f32 *cv) {
  HD_SHARED f32 red[4];
  const u32 hd = bid(), t = tid(), tk = bidy();
  f32 *p = cv + (u64)tk * Q38_GQKV + hd * 128;
  const f32 v = p[t];
  const f32 ss = wave_sum(v * v);
  if (lane() == 0) red[t / 32] = ss;
  sync();
  const f32 tot = red[0] + red[1] + red[2] + red[3];
  p[t] = (v * (1.0f / __builtin_sqrtf(tot / 128.0f + Q38_EPS / 128.0f))) * 0.08838834764831845f;
}
// delta rule over T tokens, one v head per workgroup, state in registers. o[t][h][128] (scaled)
struct gscan_args { const f32 *cv, *alpha, *beta, *dt, *A; f32 *S; f32 *o; u32 T; };
HD_KERNEL HD_BLOCK(256) void k_gscan(gscan_args a) {
  HD_SHARED f32 qs[2][128], ks[2][128];
  const u32 h = bid(), t = tid(), kh = h % Q38_GKH, col = t / 2, half = t % 2;
  f32 *sp = a.S + ((u64)h * 128 + col) * 128 + half * 64;
  f32 s[64];
  for (u32 i = 0; i < 64; i += 4) { const f32x4 v = *(const f32x4 *)(sp + i); s[i] = v.x; s[i + 1] = v.y; s[i + 2] = v.z; s[i + 3] = v.w; }
  const f32 dt = a.dt[h], A = a.A[h];
  for (u32 tk = 0; tk < a.T; tk++) {
    const f32 *c = a.cv + (u64)tk * Q38_GQKV;
    const u32 b = tk % 2;
    if (t < 128) qs[b][t] = c[kh * 128 + t]; else ks[b][t - 128] = c[Q38_GKH * 128 + kh * 128 + t - 128];
    sync();
    const f32 beta = sigmoid(a.beta[(u64)tk * Q38_GVH + h]);
    const f32 ge = exp_(softplus(a.alpha[(u64)tk * Q38_GVH + h] + dt) * A);
    f32 kv = 0;
    for (u32 i = 0; i < 64; i++) kv += s[i] * ks[b][half * 64 + i];
    kv += shfl_xor(kv, 1);
    const f32 delta = (c[2 * Q38_GKH * 128 + h * 128 + col] - ge * kv) * beta;
    f32 at = 0;
    for (u32 i = 0; i < 64; i++) { s[i] = ge * s[i] + ks[b][half * 64 + i] * delta; at += s[i] * qs[b][half * 64 + i]; }
    at += shfl_xor(at, 1);
    if (half == 0) a.o[((u64)tk * Q38_GVH + h) * 128 + col] = at * 0.08838834764831845f;
  }
  for (u32 i = 0; i < 64; i += 4) *(f32x4 *)(sp + i) = (f32x4){ s[i], s[i + 1], s[i + 2], s[i + 3] };
}
// gated rms norm + q8_1 for ssm_out: grid (48, T), 128 threads
HD_KERNEL HD_BLOCK(128) void k_gnorm_b(const f32 *o, const f32 *z, const f32 *nw, i8 *q, f32 *d, f32 *s, f32 *u) {
  HD_SHARED f32 red[4];
  const u32 h = bid(), t = tid(), tk = bidy();
  const f32 v = o[((u64)tk * Q38_GVH + h) * 128 + t];
  const f32 ss = wave_sum(v * v);
  if (lane() == 0) red[t / 32] = ss;
  sync();
  const f32 tot = red[0] + red[1] + red[2] + red[3];
  const f32 y = ((v * (1.0f / __builtin_sqrtf(tot / 128.0f + Q38_EPS))) * nw[t]) * sigmoid(z[(u64)tk * Q38_GZ + h * 128 + t]);
  q81u_store(y, tk * Q38_GZ + h * 128 + t, q, d, s, u);
}

// ---------------------------------------------------------------- full attention (prefill)
// grid (26, T): cs = cos[T][32] | sin[T][32]
struct aprepb_args { const f32 *qf, *k, *v, *qn, *kn, *cs; f32 *qr; f16 *kc, *vc; u32 pos0; };
HD_KERNEL HD_BLOCK(256) void k_aprep_b(aprepb_args a) {
  HD_SHARED f32 red[8], xs[256];
  const u32 h = bid(), t = tid(), tk = bidy();
  const f32 x = h < Q38_AH ? a.qf[(u64)tk * Q38_AQF + h * 512 + t] : a.k[(u64)tk * 512 + (h - Q38_AH) * 256 + t];
  const f32 tot = block_sum<8>(x * x, red);
  f32 o = (x * (1.0f / __builtin_sqrtf(tot / 256.0f + Q38_EPS))) * (h < Q38_AH ? a.qn[t] : a.kn[t]);
  xs[t] = o;
  sync();
  if (t < Q38_AROT) {
    const u32 i = t % 32;
    const f32 x0 = xs[i], x1 = xs[i + 32], c = a.cs[tk * 64 + i], s = a.cs[tk * 64 + 32 + i];
    o = t < 32 ? x0 * c - x1 * s : x0 * s + x1 * c;
  }
  if (h < Q38_AH) a.qr[(u64)tk * Q38_AH * 256 + h * 256 + t] = o;
  else {
    const u32 g = h - Q38_AH, p = a.pos0 + tk;
    a.kc[(u64)p * 512 + g * 256 + t] = (f16)o;
    a.vc[(u64)p * 512 + g * 256 + t] = (f16)a.v[(u64)tk * 512 + g * 256 + t];
  }
}
// grid (24, T): dense causal attention of query tk over positions 0 .. pos0 + tk, gate, q8_1
struct adecb_args { const f32 *qr; const f16 *kc, *vc; const f32 *qf; u32 pos0; i8 *oq; f32 *od, *os, *ou; };
HD_KERNEL HD_BLOCK(256) void k_adec_b(adecb_args a) {
  HD_SHARED f32 q[256], sc[Q38_MAXCTX + 8], red[8];
  const u32 h = bid(), t = tid(), tk = bidy(), g = h / (Q38_AH / Q38_AKV), n = a.pos0 + tk + 1;
  q[t] = a.qr[(u64)tk * Q38_AH * 256 + h * 256 + t];
  sync();
  f32 mx = -3.0e38f;
  for (u32 j = t; j < n; j += 256) {
    const f16 *k = a.kc + (u64)j * 512 + g * 256;
    f32 d = 0;
    for (u32 i = 0; i < 256; i += 8) {
      const u32x4 kv = *(const u32x4 *)(k + i);
      #pragma unroll
      for (u32 c = 0; c < 4; c++) {
        d += q[i + 2 * c] * (f32)__builtin_bit_cast(f16, (u16)(kv[c] & 0xffffu));
        d += q[i + 2 * c + 1] * (f32)__builtin_bit_cast(f16, (u16)(kv[c] >> 16));
      }
    }
    d *= 0.0625f;
    sc[j] = d;
    mx = __builtin_fmaxf(mx, d);
  }
  mx = block_max<8>(mx, red);
  f32 sum = 0;
  for (u32 j = t; j < n; j += 256) { const f32 e = exp_(sc[j] - mx); sc[j] = e; sum += e; }
  sum = block_sum<8>(sum, red);
  f32 o = 0;
  for (u32 j = 0; j < n; j++) o += sc[j] * (f32)a.vc[(u64)j * 512 + g * 256 + t];
  o = o / sum;
  const f32 y = o * sigmoid(a.qf[(u64)tk * Q38_AQF + h * 512 + 256 + t]);
  q81u_store(y, tk * Q38_AH * 256 + h * 256 + t, a.oq, a.od, a.os, a.ou);
}

// ---------------------------------------------------------------- MoE (prefill)
// grid T, 512 threads: softmax, top 10, normalized weights
HD_KERNEL HD_BLOCK(512) void k_route_b(const f32 *lg, u32 *sel, f32 *wsel) {
  HD_SHARED f32 red[16], pr[Q38_NE];
  HD_SHARED u32 idx[Q38_TOPK];
  const u32 t = tid(), tk = bid();
  const f32 l = lg[(u64)tk * Q38_NE + t];
  const f32 mx = block_max<16>(l, red);
  const f32 e = exp_(l - mx);
  const f32 sum = block_sum<16>(e, red);
  const f32 p = e * (1.0f / sum);
  pr[t] = p;
  sync();
  u32 rank = 0;
  for (u32 i = 0; i < Q38_NE; i++) { const f32 o = pr[i]; rank += (o > p || (o == p && i < t)) ? 1u : 0u; }
  if (rank < Q38_TOPK) idx[rank] = t;
  sync();
  if (t == 0) {
    f32 ws = 0;
    for (u32 k = 0; k < Q38_TOPK; k++) ws += pr[idx[k]];
    ws = __builtin_fmaxf(ws, 6.103515625e-5f);
    for (u32 k = 0; k < Q38_TOPK; k++) { sel[tk * Q38_TOPK + k] = idx[k]; wsel[tk * Q38_TOPK + k] = pr[idx[k]] / ws; }
  }
}
// expert grouping (lst = assignments sorted by expert, ascending assignment index), per-chunk counts / prefix / scatter
HD_KERNEL HD_BLOCK(256) void k_sort_count(const u32 *sel, u32 *cc, u32 na) {
  HD_SHARED u32 c[Q38_NE];
  const u32 t = tid(), a = bid() * 256 + t;
  for (u32 i = t; i < Q38_NE; i += 256) c[i] = 0;
  sync();
  if (a < na) __hip_atomic_fetch_add(&c[sel[a]], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  sync();
  for (u32 i = t; i < Q38_NE; i += 256) cc[bid() * Q38_NE + i] = c[i];
}
HD_KERNEL HD_BLOCK(512) void k_sort_scan(u32 *cc, u32 *off, u32 nch, u32 na) {
  HD_SHARED u32 tot[Q38_NE];
  const u32 e = tid();
  u32 s = 0;
  for (u32 ch = 0; ch < nch; ch++) { const u32 v = cc[ch * Q38_NE + e]; cc[ch * Q38_NE + e] = s; s += v; }
  tot[e] = s;
  sync();
  if (e == 0) { u32 o = 0; for (u32 i = 0; i < Q38_NE; i++) { const u32 v = tot[i]; tot[i] = o; o += v; } }
  sync();
  off[e] = tot[e];
  if (e == 0) off[Q38_NE] = na;
  for (u32 ch = 0; ch < nch; ch++) cc[ch * Q38_NE + e] += tot[e];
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
  lst[cc[bid() * Q38_NE + e] + rk] = a;
}
// tiles of 64 (> thr rows left) then 16 rows per expert
HD_KERNEL HD_BLOCK(64) void k_moe_tiles(const u32 *off, u32 *tl, u32 *ntl, u32 *tl16, u32 *ntl16, u32 thr) {
  if (tid() != 0) return;
  u32 n = 0, n16 = 0;
  for (u32 e = 0; e < Q38_NE; e++) {
    const u32 c = off[e + 1] - off[e];
    u32 m = 0;
    for (; m + thr < c; m += 64) tl[n++] = (e << 16) | m;
    for (; m < c; m += 16) tl16[n16++] = (e << 16) | m;
  }
  ntl[0] = n; ntl16[0] = n16;
}
// act = silu(gate) * up per assignment (gu [na][1280]) and per token for the shared expert, q8_1 with block sums
HD_KERNEL HD_BLOCK(256) void k_moe_act_b(const f32 *gu, const f32 *shg, const f32 *shu, u32 na, u32 T, i8 *q, f32 *d, f32 *s, f32 *u) {
  const u32 i = bid() * 256 + tid();
  if (i >= (na + T) * Q38_FF) return;
  const u32 r = i / Q38_FF, j = i % Q38_FF;
  f32 v;
  if (r < na) v = silu(gu[(u64)r * 2 * Q38_FF + j]) * gu[(u64)r * 2 * Q38_FF + Q38_FF + j];
  else v = silu(shg[(u64)(r - na) * Q38_FF + j]) * shu[(u64)(r - na) * Q38_FF + j];
  q81u_store(v, i, q, d, s, u);
}
// grid (10, T): moe = sum_k w dn (selection order) + shared * sigmoid(gate), residual update with the ffn inject
HD_KERNEL HD_BLOCK(256) void k_moe_comb_b(const f32 *dn, const f32 *wsel, const f32 *sh, const f32 *sg, f32 *res, const f32 *inj) {
  const u32 d = bid() * 256 + tid(), tk = bidy();
  const f32 *dd = dn + (u64)tk * Q38_TOPK * Q38_D, *w = wsel + tk * Q38_TOPK;
  f32 o = dd[d] * w[0];
  for (u32 e = 1; e < Q38_TOPK; e++) o = o + dd[e * Q38_D + d] * w[e];
  o = o + sh[(u64)tk * Q38_D + d] * sigmoid(sg[tk]);
  f32 *r = res + (u64)tk * Q38_HCD;
  for (u32 s = 0; s < Q38_HC; s++) r[s * Q38_D + d] = r[s * Q38_D + d] + o * (2.0f * sigmoid(inj[tk * 4 + s]));
}

// ---------------------------------------------------------------- per-layer n-gram embeddings (prefill)
// stage 1, grid (4, T): gated value and its normalized copy (conv input) nx[t][10240], gv[t][10240]
struct pleb_args { const f32 *key, *val; const f32 *res; const f32 *nk, *nq, *nc; f32 *nx, *gv; };
HD_KERNEL HD_BLOCK(256) void k_ple_b1(pleb_args a) {
  HD_SHARED f32 red[8];
  const u32 s = bid(), t = tid(), tk = bidy();
  const f32 *key = a.key + (u64)tk * Q38_HCD, *res = a.res + (u64)tk * Q38_HCD, *val = a.val + (u64)tk * Q38_D;
  f32 kv[10], qv[10], ks = 0, qs = 0;
  for (u32 i = 0; i < 10; i++) {
    kv[i] = key[s * Q38_D + t + 256 * i]; qv[i] = res[s * Q38_D + t + 256 * i];
    ks += kv[i] * kv[i]; qs += qv[i] * qv[i];
  }
  const f32 kr = 1.0f / __builtin_sqrtf(block_sum<8>(ks, red) / Q38_D + Q38_EPS);
  const f32 qr = 1.0f / __builtin_sqrtf(block_sum<8>(qs, red) / Q38_D + Q38_EPS);
  f32 dp = 0;
  for (u32 i = 0; i < 10; i++) { const u32 j = s * Q38_D + t + 256 * i; dp += ((kv[i] * kr) * a.nk[j]) * ((qv[i] * qr) * a.nq[j]); }
  const f32 sd = block_sum<8>(dp, red) * (1.0f / __builtin_sqrtf((f32)Q38_D));
  const f32 mag = __builtin_sqrtf(__builtin_fmaxf(__builtin_fabsf(sd), 1e-6f));
  const f32 gate = sigmoid((sd > 0 ? 1.0f : sd < 0 ? -1.0f : 0.0f) * mag);
  f32 gv[10], gs = 0;
  for (u32 i = 0; i < 10; i++) { gv[i] = val[t + 256 * i] * gate; gs += gv[i] * gv[i]; }
  const f32 gr = 1.0f / __builtin_sqrtf(block_sum<8>(gs, red) / Q38_D + Q38_EPS);
  for (u32 i = 0; i < 10; i++) {
    const u32 c = s * Q38_D + t + 256 * i;
    a.nx[(u64)tk * Q38_HCD + c] = (gv[i] * gr) * a.nc[c];
    a.gv[(u64)tk * Q38_HCD + c] = gv[i];
  }
}
// stage 2, grid (40, T): conv over positions p - 9, p - 6, p - 3, p (earlier ones from the history ring), residual update
struct pleb2_args { const f32 *nx, *gv, *cw; const f32 *hist; f32 *res; u32 pos0; };
HD_KERNEL HD_BLOCK(256) void k_ple_b2(pleb2_args a) {
  const u32 c = bid() * 256 + tid(), tk = bidy(), p = a.pos0 + tk;
  auto X = [&](u32 back) -> f32 {
    if (p < back) return 0.0f;
    const u32 q = p - back;
    return q >= a.pos0 ? a.nx[(u64)(q - a.pos0) * Q38_HCD + c] : a.hist[(q % 9) * Q38_HCD + c];
  };
  f32 co = X(9) * a.cw[c * 4 + 0];
  co = co + X(6) * a.cw[c * 4 + 1];
  co = co + X(3) * a.cw[c * 4 + 2];
  co = co + a.nx[(u64)tk * Q38_HCD + c] * a.cw[c * 4 + 3];
  f32 *r = a.res + (u64)tk * Q38_HCD;
  r[c] = r[c] + (a.gv[(u64)tk * Q38_HCD + c] + silu(co));
}
// history ring update after the chunk: the last min(9, T) conv inputs (grid 40)
HD_KERNEL HD_BLOCK(256) void k_ple_hist(const f32 *nx, f32 *hist, u32 pos0, u32 T) {
  const u32 c = bid() * 256 + tid();
  for (u32 tk = T > 9 ? T - 9 : 0; tk < T; tk++) hist[((pos0 + tk) % 9) * Q38_HCD + c] = nx[(u64)tk * Q38_HCD + c];
}

// first GPU touch of every 4 KB page (hd_probe)
HD_KERNEL HD_BLOCK(256) void k_touch(const u8 *p, u64 n) {
  const u64 i = ((u64)bid() * 256 + tid()) * 4096;
  if (i >= n) return;
  const u32 v = __builtin_nontemporal_load((const u32 *)(p + i));
  asm volatile("" :: "v"(v));
}

// ---------------------------------------------------------------- f32 GEMM (router, alpha / beta, inject, shared gate)
// Y[t][n] = sum_k X[t][k] W[n][k] (f32 weights, f32 activations, f32 accumulation in k order per 64-chunk).
// Tile 64 tokens x 64 rows, 256 threads x (4 x 4) outputs, K staged by 32 in LDS. Epilogue as k_mvf_b.
struct gf_args { const f32 *W; const f32 *x; f32 *y; u32 T, N, K, ldx, mode; };
HD_KERNEL HD_BLOCK(256) void k_gemm_f32(gf_args a) {
  HD_SHARED f32 Xs[32][64 + 4], Ws[32][64 + 4];
  const u32 t = tid(), tx = t % 16, ty = t / 16;
  const u32 m0 = bid() * 64, n0 = bidy() * 64;
  f32 acc[4][4];
  for (u32 i = 0; i < 4; i++) for (u32 j = 0; j < 4; j++) acc[i][j] = 0;
  for (u32 k0 = 0; k0 < a.K; k0 += 32) {
    sync();
    for (u32 e = t; e < 64 * 8; e += 256) {   // 64 rows x 32 k as f32x4
      const u32 r = e / 8, c = (e % 8) * 4;
      f32x4 xv = {0, 0, 0, 0}, wv = {0, 0, 0, 0};
      if (m0 + r < a.T) xv = *(const f32x4 *)(a.x + (u64)(m0 + r) * a.ldx + k0 + c);
      if (n0 + r < a.N) wv = *(const f32x4 *)(a.W + (u64)(n0 + r) * a.K + k0 + c);
      Xs[c][r] = xv.x; Xs[c + 1][r] = xv.y; Xs[c + 2][r] = xv.z; Xs[c + 3][r] = xv.w;
      Ws[c][r] = wv.x; Ws[c + 1][r] = wv.y; Ws[c + 2][r] = wv.z; Ws[c + 3][r] = wv.w;
    }
    sync();
    #pragma unroll 8
    for (u32 k = 0; k < 32; k++) {
      f32 xr[4], wr[4];
      for (u32 i = 0; i < 4; i++) { xr[i] = Xs[k][ty * 4 + i]; wr[i] = Ws[k][tx * 4 + i]; }
      for (u32 i = 0; i < 4; i++) for (u32 j = 0; j < 4; j++) acc[i][j] += xr[i] * wr[j];
    }
  }
  for (u32 i = 0; i < 4; i++)
    for (u32 j = 0; j < 4; j++) {
      const u32 m = m0 + ty * 4 + i, n = n0 + tx * 4 + j;
      if (m < a.T && n < a.N) epilogue(a.mode, acc[i][j], n, a.y + (u64)m * a.N, nullptr, nullptr, a.N);
    }
}
// l2 norm of the 32 q / k heads of a token in place: grid T, a wave per 4 heads (no barrier). Same expression as k_gl2_b.
HD_KERNEL HD_BLOCK(256) void k_gl2_t(f32 *cv) {
  const u32 w = tid() / 32, l = lane(), tk = bid();
  for (u32 hh = 0; hh < 4; hh++) {
    f32 *p = cv + (u64)tk * Q38_GQKV + (w * 4 + hh) * 128 + l * 4;
    const f32x4 v = *(const f32x4 *)p;
    const f32 tot = wave_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    const f32 sc = 1.0f / __builtin_sqrtf(tot / 128.0f + Q38_EPS / 128.0f);
    *(f32x4 *)p = (f32x4){ (v.x * sc) * 0.08838834764831845f, (v.y * sc) * 0.08838834764831845f,
                           (v.z * sc) * 0.08838834764831845f, (v.w * sc) * 0.08838834764831845f };
  }
}
