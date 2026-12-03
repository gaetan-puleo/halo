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
  HD_SHARED f32 q[256], sc[Q38_SEL + 13], red[8];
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
  if (t < Q38_TOPK) idx[t] = t;   // valid ids even if NaN logits leave a rank unclaimed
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
  u32 M, N, K, ldy, mode, div, nfast;                // nfast (dense v2): grid x = N tile instead of M tile
  f32 *part; u32 kspl;                               // split K (dense, M <= 64): grid z = K slice, raw sums to part[z][M][N]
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
  HD_SHARED f32 q[256], sc[Q38_SEL + 13], red[8];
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
  if (t < Q38_TOPK) idx[t] = t;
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
  if (a < na) __hip_atomic_fetch_add(&c[sel[a] & (Q38_NE - 1)], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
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
  se[t] = a < na ? sel[a] & (Q38_NE - 1) : 0xffffffffu;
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

// ---------------------------------------------------------------- integer GEMM v2 (same math as gemm_q)
// - the next K block is loaded into registers before the WMMAs of the current one (global latency hidden by compute);
// - 16-row fragments past the tile's valid rows are skipped (wave-uniform), so an expert tile of 1..64 rows costs its
//   16-row fragments only: one tile size for every expert;
// - K-quant weights read as 16-byte vectors (a thread = one row x one half of a 32-byte nibble chunk = 16 elements of
//   two sub-blocks); A scales stored so that a lane reads its 8 rows as two ds_read_b128.
template <int WT> struct braw;
template <> struct braw<WT_Q8> { u32x4 q0, q1; u32 d; };
template <> struct braw<WT_Q51> { u32x2 x0, x1, x2; };
template <> struct braw<WT_Q4K> { u32x4 hd, qs; };
template <> struct braw<WT_Q5K> { u32x4 hd, qh, qs; };
HD_DEV u32 kbyte(const u32x4 &hd, u32 i) {   // shifts, not a select of vector elements (that becomes a scratch-indexed load)
  const u64 x = ((u64)hd.z << 32) | hd.y;
  const u32 lo = (u32)(x >> (8 * (i & 7))), hi = hd.w >> (8 * (i & 3));
  return (i < 8 ? lo : hi) & 255u;
}
HD_DEV void kscale(const u32x4 &hd, u32 j, u32 &d, u32 &m) {   // scale_min_k4 on the 12 scale bytes held in hd.yzw
  if (j < 4) { d = kbyte(hd, j) & 63; m = kbyte(hd, j + 4) & 63; }
  else { d = (kbyte(hd, j + 4) & 0xF) | ((kbyte(hd, j - 4) >> 6) << 4); m = (kbyte(hd, j + 4) >> 4) | ((kbyte(hd, j) >> 6) << 4); }
}
HD_DEV f32 h16(u32 bits) { return (f32)__builtin_bit_cast(f16, (u16)bits); }
template <int WT> HD_DEV void bload(braw<WT> &b, const void *W, const f16 *Wd, u32 K, u64 rw, u32 k0, u32 h) {
  const u32 nb = K / 32;
  if constexpr (WT == WT_Q8) {
    const i8 *p = (const i8 *)W + rw * K + k0 + 32 * h;
    b.q0 = *(const u32x4 *)p; b.q1 = *(const u32x4 *)(p + 16); b.d = ((const u16 *)Wd)[rw * nb + k0 / 32 + h];
  } else if constexpr (WT == WT_Q51) {
    const u8 *p = (const u8 *)W + (rw * nb + k0 / 32 + h) * 24;
    b.x0 = *(const u32x2 *)p; b.x1 = *(const u32x2 *)(p + 8); b.x2 = *(const u32x2 *)(p + 16);
  } else {
    constexpr u32 SB = WT == WT_Q5K ? 176 : 144, QO = WT == WT_Q5K ? 48 : 16;
    const u8 *p = (const u8 *)W + (rw * (K / 256) + k0 / 256) * SB;
    const u32 j = (k0 / 64) % 4;
    b.hd = *(const u32x4 *)p; b.qs = *(const u32x4 *)(p + QO + j * 32 + 16 * h);
    if constexpr (WT == WT_Q5K) b.qh = *(const u32x4 *)(p + 16 + 16 * h);
  }
}
template <int WT> HD_DEV void bzero(braw<WT> &b) {
  if constexpr (WT == WT_Q8) { b.q0 = b.q1 = (u32x4){0, 0, 0, 0}; b.d = 0; }
  else if constexpr (WT == WT_Q51) { b.x0 = b.x1 = b.x2 = (u32x2){0, 0}; }
  else { b.hd = b.qs = (u32x4){0, 0, 0, 0}; if constexpr (WT == WT_Q5K) b.qh = b.hd; }
}
// LDS row r of the B tile (stride LD), scales Bd / Bm [2][128]
template <int WT> HD_DEV void bstore(const braw<WT> &b, i8 *row, f32 *bd, f32 *bm, u32 r, u32 k0, u32 h) {
  if constexpr (WT == WT_Q8) {
    *(u32x4 *)(row + 32 * h) = b.q0; *(u32x4 *)(row + 32 * h + 16) = b.q1;
    bd[h * 128 + r] = h16(b.d); bm[h * 128 + r] = 0.0f;
  } else if constexpr (WT == WT_Q51) {
    const u32 qh = b.x0.y, qq[4] = { b.x1.x, b.x1.y, b.x2.x, b.x2.y };
    u32 lo[4], hi[4];
    #pragma unroll
    for (u32 i = 0; i < 4; i++) {
      lo[i] = (qq[i] & 0x0F0F0F0Fu) | bits4_to_bytes((qh >> (4 * i)) & 0xF);
      hi[i] = ((qq[i] >> 4) & 0x0F0F0F0Fu) | bits4_to_bytes((qh >> (16 + 4 * i)) & 0xF);
    }
    *(u32x4 *)(row + 32 * h) = (u32x4){ lo[0], lo[1], lo[2], lo[3] };
    *(u32x4 *)(row + 32 * h + 16) = (u32x4){ hi[0], hi[1], hi[2], hi[3] };
    bd[h * 128 + r] = h16(b.x0.x & 0xffffu); bm[h * 128 + r] = h16(b.x0.x >> 16);
  } else {
    const u32 j = (k0 / 64) % 4;
    u32 lo[4], hi[4];
    #pragma unroll
    for (u32 i = 0; i < 4; i++) {
      lo[i] = b.qs[i] & 0x0F0F0F0Fu; hi[i] = (b.qs[i] >> 4) & 0x0F0F0F0Fu;
      if constexpr (WT == WT_Q5K) { lo[i] |= ((b.qh[i] >> (2 * j)) & 0x01010101u) << 4; hi[i] |= ((b.qh[i] >> (2 * j + 1)) & 0x01010101u) << 4; }
    }
    *(u32x4 *)(row + 16 * h) = (u32x4){ lo[0], lo[1], lo[2], lo[3] };        // sub-block 2j: elements 16h..16h+15
    *(u32x4 *)(row + 32 + 16 * h) = (u32x4){ hi[0], hi[1], hi[2], hi[3] };   // sub-block 2j + 1
    u32 sc, mn; kscale(b.hd, 2 * j + h, sc, mn);                               // this thread writes sub-block 2j + h's scales
    bd[h * 128 + r] = h16(b.hd.x & 0xffffu) * (f32)sc; bm[h * 128 + r] = h16(b.hd.x >> 16) * (f32)mn;
  }
}
// HC = 1: hyper-connection up projection fused with the stream mix (dense, N = 10240, Q8_0): tile nt covers dims
// 32 nt .. 32 nt + 31 of the 4 streams (column c -> weight row (c / 32) D + 32 nt + c % 32); the epilogue rebuilds
// xn = (res * rms scale) * norm weight, sums xn sigmoid(gate) over the streams in order, / 4 -> mixed + q8_1.
struct hcmix_args { const f32 *res, *hsc, *nw; f32 *mixed; i8 *q; f32 *d, *s, *u; };
// ACT = 1: gate | up fused (N = 1280 logical): tile nt covers ff 64 nt .. 64 nt + 63, columns 0..63 = gate rows (W),
// 64..127 = up rows (actx->W2); the epilogue forms silu(g) * u (k_moe_act_b expression) and its q8_1 with block sums,
// output row = the A row's output index + actx->row0 (assignment, or na + token for the shared expert).
struct act_args { const void *W2; const f16 *Wd2; i8 *q; f32 *d, *s, *u; u32 row0; };
template <int WT, int HC = 0, int ACT = 0>
HD_DEV void gemm_q2(const gq_args &a, const hcmix_args *hm = nullptr, const act_args *ax = nullptr) {
  constexpr u32 BM = 64, BN = 128, BK = 64, LD = BK + 16, WM = 2, WN = 4, MI = BM / WM / 16, NJ = BN / WN / 16;
  HD_SHARED i8 As[BM * LD];
  HD_SHARED i8 Bs[BN * LD];
  HD_SHARED f32 Ad[2 * BM], Am[2 * BM], Bd[2 * BN], Bm[2 * BN];
  HD_SHARED u32 rows[BM];
  const u32 t = tid(), l = lane();
  const u32 w = __builtin_amdgcn_readfirstlane(t / 32), wm = w / WN, wn = w % WN;
  // grouped: grid x = N tile (fastest), y = expert tile, so the N tiles of one expert tile run back to back and re-read
  // its A rows from L2; dense: x = M tile, y = N tile (the weight tile is the shared one)
  // HC: x = N tile too, so concurrent workgroups read whole residual rows (sequential) instead of 128 B of every row
  const bool nf = a.tl || HC || a.nfast;
  u32 m0, n0 = (nf ? bid() : bidy()) * BN, e = 0, nval;
  if (a.tl) {
    if (bidy() >= a.ntl[0]) return;
    const u32 tv = a.tl[bidy()]; e = tv >> 16; m0 = tv & 0xffff;
    const u32 cnt = a.off[e + 1] - a.off[e];
    nval = cnt - m0 < BM ? cnt - m0 : BM;
    if (t < BM) rows[t] = t < nval ? a.lst[a.off[e] + m0 + t] : 0xffffffffu;
  } else {
    m0 = (nf ? bidy() : bid()) * BM;
    nval = a.M - m0 < BM ? a.M - m0 : BM;
    if (t < BM) rows[t] = t < nval ? m0 + t : 0xffffffffu;
  }
  const u32 nfr = __builtin_amdgcn_readfirstlane((nval + 15) / 16);
  sync();
  const u32 nb = a.K / 32;
  // loaders: A chunk (row t / 4, 16 bytes at (t % 4) * 16); A scales (t < 128: row t / 2, block t % 2); B row t / 2, half t % 2
  const u32 ar = t / 4, akc = (t % 4) * 16, arr = rows[ar];
  const i8 *ap = arr != 0xffffffffu ? a.xq + (u64)(arr / a.div) * a.K + akc : nullptr;
  const u32 sr = t / 2, sh = t % 2;
  const u32 srr = t < 2 * BM ? rows[sr] : 0xffffffffu;
  const u64 sbase = srr != 0xffffffffu ? (u64)(srr / a.div) * nb + sh : ~0ull;
  const u32 sperm = (sr & ~15u) | ((sr & 1u) << 3) | ((sr & 15u) >> 1);   // fragment-interleaved row order for Ad / Am
  const u32 bn = HC ? (sr / 32) * Q38_D + (n0 / BN) * 32 + (sr % 32) : ACT ? (n0 / BN) * 64 + (sr % 64) : n0 + sr;
  const u64 rw = (u64)e * a.N + bn;
  const bool bok = bn < a.N;
  const void *bW = a.W; const f16 *bWd = a.Wd;   // ACT: the up rows (columns 64..127) read the second tensor
  if constexpr (ACT) { if (sr >= 64) { bW = ax->W2; bWd = ax->Wd2; } }
  v4i av; f32 adx = 0, amx = 0; braw<WT> bw;
  auto fetch = [&](u32 k0) {
    av = ap ? *(const v4i *)(ap + k0) : (v4i){0, 0, 0, 0};
    if (sbase != ~0ull) {
      const u64 bi = sbase + k0 / 32;
      adx = a.xd[bi];
      amx = WT == WT_Q51 ? a.xs[bi] : (WT == WT_Q8 ? 0.0f : a.xu[bi] * adx);
    }
    if (bok) bload<WT>(bw, bW, bWd, a.K, rw, k0, sh); else bzero<WT>(bw);
  };
  f32 acc[MI][NJ][8];
  #pragma unroll
  for (u32 i = 0; i < MI; i++) for (u32 j = 0; j < NJ; j++) for (u32 v = 0; v < 8; v++) acc[i][j][v] = 0;
  f32 xnr[HC ? MI : 1][HC ? NJ : 1][HC ? 8 : 1];   // HC: this lane's xn values (stream wn), loaded before the K loop
  if constexpr (HC) {
    const u32 d0 = (n0 / BN) * 32;
    #pragma unroll
    for (u32 i = 0; i < MI; i++)
      #pragma unroll
      for (u32 j = 0; j < NJ; j++) {
        const u32 dim = wn * Q38_D + d0 + j * 16 + (l & 15);
        const f32 w = hm->nw[dim];
        #pragma unroll
        for (u32 v = 0; v < 8; v++) {
          const u32 mm = (i * WM + wm) * 16 + 2 * v + (l >> 4), rr = rows[mm];
          if constexpr (HC == 3) xnr[i][j][v] = w; else
          xnr[i][j][v] = rr != 0xffffffffu ? (hm->res[(u64)rr * Q38_HCD + dim] * hm->hsc[rr * 4 + wn]) * w : 0.0f;
        }
      }
  }
  const u32 kb = a.part ? a.K / a.kspl : a.K, kbeg = a.part ? bidz() * kb : 0, kend = kbeg + kb;
  fetch(kbeg);
  for (u32 k0 = kbeg; k0 < kend; k0 += BK) {
    sync();
    *(v4i *)(As + ar * LD + akc) = av;
    if (t < 2 * BM) { Ad[sh * BM + sperm] = adx; Am[sh * BM + sperm] = amx; }
    bstore<WT>(bw, Bs + sr * LD, Bd, Bm, sr, k0, sh);
    sync();
    if (k0 + BK < kend) fetch(k0 + BK);
    #pragma unroll
    for (u32 h = 0; h < 2; h++) {
      v8i part[MI][NJ];
      #pragma unroll
      for (u32 i = 0; i < MI; i++) for (u32 j = 0; j < NJ; j++) part[i][j] = (v8i){0, 0, 0, 0, 0, 0, 0, 0};
      #pragma unroll
      for (u32 kk = 0; kk < 2; kk++) {
        v4i fb[NJ];
        #pragma unroll
        for (u32 j = 0; j < NJ; j++) fb[j] = *(const v4i *)(Bs + (wn * (BN / WN) + j * 16 + (l & 15)) * LD + h * 32 + kk * 16);
        #pragma unroll
        for (u32 i = 0; i < MI; i++) {
          if (i * WM + wm >= nfr) continue;
          const v4i fa = *(const v4i *)(As + ((i * WM + wm) * 16 + (l & 15)) * LD + h * 32 + kk * 16);
          #pragma unroll
          for (u32 j = 0; j < NJ; j++) part[i][j] = wmma_iu8(fa, fb[j], part[i][j]);
        }
      }
      f32 dw[NJ], mw[NJ];
      #pragma unroll
      for (u32 j = 0; j < NJ; j++) { const u32 nn = wn * (BN / WN) + j * 16 + (l & 15); dw[j] = Bd[h * BN + nn]; mw[j] = Bm[h * BN + nn]; }
      #pragma unroll
      for (u32 i = 0; i < MI; i++) {
        if (i * WM + wm >= nfr) continue;
        const u32 ab = h * BM + (i * WM + wm) * 16 + (l >> 4) * 8;
        const f32x4 d0 = *(const f32x4 *)(Ad + ab), d1 = *(const f32x4 *)(Ad + ab + 4);
        const f32 ad[8] = { d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w };
        f32 am[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        if constexpr (WT != WT_Q8) {
          const f32x4 m0v = *(const f32x4 *)(Am + ab), m1v = *(const f32x4 *)(Am + ab + 4);
          am[0] = m0v.x; am[1] = m0v.y; am[2] = m0v.z; am[3] = m0v.w; am[4] = m1v.x; am[5] = m1v.y; am[6] = m1v.z; am[7] = m1v.w;
        }
        #pragma unroll
        for (u32 j = 0; j < NJ; j++)
          #pragma unroll
          for (u32 v = 0; v < 8; v++) {
            const f32 p = (f32)part[i][j][v] * (ad[v] * dw[j]);
            acc[i][j][v] += WT == WT_Q8 ? p : WT == WT_Q51 ? p + am[v] * mw[j] : p - am[v] * mw[j];
          }
      }
    }
  }
  if constexpr (HC == 2) { if (acc[0][0][0] == 1.2345f) hm->mixed[0] = xnr[0][0][0]; return; }   // timing experiment
  if constexpr (ACT) {   // two passes of 32 rows through LDS (fragments 2 p + wm): up -> LDS, gate waves form act, q8_1 by rows
    f32 *ub = (f32 *)Bs;   // [32][65]
    const u32 ff0 = (n0 / BN) * 64;
    #pragma unroll
    for (u32 p = 0; p < MI; p++) {
      const bool live = p * WM + wm < nfr;
      sync();
      if (wn >= 2 && live) {
        #pragma unroll
        for (u32 j = 0; j < NJ; j++)
          #pragma unroll
          for (u32 v = 0; v < 8; v++) ub[(wm * 16 + 2 * v + (l >> 4)) * 65 + (wn - 2) * 32 + j * 16 + (l & 15)] = acc[p][j][v];
      }
      sync();
      if (wn < 2 && live) {
        #pragma unroll
        for (u32 j = 0; j < NJ; j++)
          #pragma unroll
          for (u32 v = 0; v < 8; v++) {
            f32 *u = &ub[(wm * 16 + 2 * v + (l >> 4)) * 65 + wn * 32 + j * 16 + (l & 15)];
            *u = silu(acc[p][j][v]) * *u;
          }
      }
      sync();
      for (u32 rr4 = 0; rr4 < 4; rr4++) {   // wave w: rows 4 w .. 4 w + 3 of the pass, lane = ff within a 32-block
        const u32 rl = (t / 32) * 4 + rr4, rr = rows[p * 32 + rl];
        if (rr == 0xffffffffu) continue;
        #pragma unroll
        for (u32 bb = 0; bb < 2; bb++) {
          const f32 x = ub[rl * 65 + bb * 32 + l];
          q81u_store(x, (rr + ax->row0) * Q38_FF + ff0 + bb * 32 + l, ax->q, ax->d, ax->s, ax->u);
        }
      }
    }
    return;
  }
  if constexpr (HC) {
    f32 *mb = (f32 *)Bs;   // [64 rows][33] partial stream sums (the B tile is no longer needed)
    const u32 d0 = (n0 / BN) * 32;
    (void)d0;
    #pragma unroll
    for (u32 st = 0; st < Q38_HC; st++) {
      sync();
      if (wn == st) {
        #pragma unroll
        for (u32 i = 0; i < MI; i++) {
          if (i * WM + wm >= nfr) continue;
          #pragma unroll
          for (u32 j = 0; j < NJ; j++) {
            const u32 dd = j * 16 + (l & 15);
            #pragma unroll
            for (u32 v = 0; v < 8; v++) {
              const u32 mm = (i * WM + wm) * 16 + 2 * v + (l >> 4);
              const f32 p = xnr[i][j][v] * sigmoid(acc[i][j][v]);
              mb[mm * 33 + dd] = st == 0 ? p : mb[mm * 33 + dd] + p;
            }
          }
        }
      }
    }
    sync();
    for (u32 rw8 = 0; rw8 < BM / 8; rw8++) {   // wave w: rows 8 w .. 8 w + 7, lane = dim in the 32-block
      const u32 mm = (t / 32) * (BM / 8) + rw8, rr = rows[mm];
      if (rr == 0xffffffffu) continue;
      const f32 m = mb[mm * 33 + l] * 0.25f;
      hm->mixed[(u64)rr * Q38_D + d0 + l] = m;
      q81u_store(m, rr * Q38_D + d0 + l, hm->q, hm->d, hm->s, hm->u);
    }
    return;
  }
  if (a.part) {   // split K: raw partial sums, k_gq_reduce applies the epilogue
    #pragma unroll
    for (u32 i = 0; i < MI; i++) {
      if (i * WM + wm >= nfr) continue;
      #pragma unroll
      for (u32 j = 0; j < NJ; j++) {
        const u32 n = n0 + wn * (BN / WN) + j * 16 + (l & 15);
        if (n >= a.N) continue;
        #pragma unroll
        for (u32 v = 0; v < 8; v++) {
          const u32 mm = (i * WM + wm) * 16 + 2 * v + (l >> 4), rr = rows[mm];
          if (rr != 0xffffffffu) a.part[((u64)bidz() * a.M + rr) * a.N + n] = acc[i][j][v];
        }
      }
    }
    return;
  }
  #pragma unroll
  for (u32 i = 0; i < MI; i++) {
    if (i * WM + wm >= nfr) continue;
    #pragma unroll
    for (u32 j = 0; j < NJ; j++) {
      const u32 n = n0 + wn * (BN / WN) + j * 16 + (l & 15);
      if (n >= a.N) continue;
      #pragma unroll
      for (u32 v = 0; v < 8; v++) {
        const u32 mm = (i * WM + wm) * 16 + 2 * v + (l >> 4), rr = rows[mm];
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
}
HD_KERNEL HD_BLOCK(256) void k_g2q8(gq_args a) { gemm_q2<WT_Q8>(a); }
struct gqhc_args { gq_args g; hcmix_args h; };
HD_KERNEL HD_BLOCK(256) void k_g2hcmix(gqhc_args a) { gemm_q2<WT_Q8, 1>(a.g, &a.h); }
HD_KERNEL HD_BLOCK(256) void k_g2hcmix_x(gqhc_args a) { gemm_q2<WT_Q8, 3>(a.g, &a.h); }
struct gqact_args { gq_args g; act_args x; };
HD_KERNEL HD_BLOCK(256) void k_g2act8(gqact_args a) { gemm_q2<WT_Q8, 0, 1>(a.g, nullptr, &a.x); }
HD_KERNEL HD_BLOCK(256) void k_g2act4k(gqact_args a) { gemm_q2<WT_Q4K, 0, 1>(a.g, nullptr, &a.x); }
HD_KERNEL HD_BLOCK(256) void k_g2act5k(gqact_args a) { gemm_q2<WT_Q5K, 0, 1>(a.g, nullptr, &a.x); }
HD_KERNEL HD_BLOCK(256) void k_g2q51(gq_args a) { gemm_q2<WT_Q51>(a); }
HD_KERNEL HD_BLOCK(256) void k_g2q4k(gq_args a) { gemm_q2<WT_Q4K>(a); }
HD_KERNEL HD_BLOCK(256) void k_g2q5k(gq_args a) { gemm_q2<WT_Q5K>(a); }

// ---------------------------------------------------------------- prefill attention v2 (f32 math, online softmax)
// grid (ceil(T / 8), 6): a workgroup = 8 queries x 4 heads of one kv group = 32 rows; a row = 8 lanes, lane s owns dims
// 32 s .. 32 s + 31 of q and o (registers). Key / value tiles of 32 positions staged in LDS as f16 (loaded one tile
// ahead), scores reduced over the 8 lanes with DPP8. Output: o / l * sigmoid(gate), q8_1 (a lane = one 32-block).
struct attnb_args { const f32 *qr; const f16 *kc, *vc; const f32 *qf; u32 pos0, T; i8 *oq; f32 *od, *os, *ou; };
constexpr u32 dpp8_xor(u32 m) { u32 s = 0; for (u32 i = 0; i < 8; i++) s |= (i ^ m) << (3 * i); return s; }
template <u32 SEL> HD_DEV f32 dpp8(f32 v) { return __builtin_bit_cast(f32, __builtin_amdgcn_mov_dpp8(__builtin_bit_cast(i32, v), SEL)); }
template <int X> HD_DEV void attn_b(const attnb_args &a) {
  HD_SHARED f16 ks[32 * 320], vs[32 * 320];   // row: 8 segments of 32 + 8 halfs (bank-conflict-free b128 reads)
  const u32 t = tid(), sg = t & 7, r = t >> 3;
  const u32 nqt = (a.T + 7) / 8, qt = nqt - 1 - bid();   // longest key ranges first
  const u32 h = bidy() * 4 + r / 8, g = bidy() / 3, qi = qt * 8 + (r & 7);
  const bool valid = qi < a.T;
  const u32 qlast = qt * 8 + 7 < a.T ? qt * 8 + 7 : a.T - 1;
  const u32 qpos = a.pos0 + (valid ? qi : qlast), kend = a.pos0 + qlast + 1;
  f32 qv[32], o[32];
  {
    const f32 *qp = a.qr + ((u64)(valid ? qi : qlast) * Q38_AH + h) * 256 + sg * 32;
    #pragma unroll
    for (u32 i = 0; i < 32; i += 4) { const f32x4 x = *(const f32x4 *)(qp + i); qv[i] = x.x; qv[i + 1] = x.y; qv[i + 2] = x.z; qv[i + 3] = x.w; }
  }
  #pragma unroll
  for (u32 i = 0; i < 32; i++) o[i] = 0;
  f32 M = -3.0e38f, Ls = 0;
  const u32 lk = t >> 3, lc = (t & 7) * 32;   // tile loader: key lk, halfs lc .. lc + 31 of K and V
  u32x4 kr[4], vr[4];
  auto fetch = [&](u32 k0) {
    const u32 p = k0 + lk < kend ? k0 + lk : kend - 1;   // past the end: a valid (finite) row, its weight is 0
    const u32x4 *kp = (const u32x4 *)(a.kc + (u64)p * 512 + g * 256 + lc), *vp = (const u32x4 *)(a.vc + (u64)p * 512 + g * 256 + lc);
    #pragma unroll
    for (u32 i = 0; i < 4; i++) { kr[i] = kp[i]; vr[i] = vp[i]; }
  };
  fetch(0);
  for (u32 k0 = 0; k0 < kend; k0 += 32) {
    sync();
    #pragma unroll
    for (u32 i = 0; i < 4; i++) { *(u32x4 *)(ks + lk * 320 + (t & 7) * 40 + 8 * i) = kr[i]; *(u32x4 *)(vs + lk * 320 + (t & 7) * 40 + 8 * i) = vr[i]; }
    sync();
    if (k0 + 32 < kend) fetch(k0 + 32);
    f32 s[32];
    if constexpr (X & 1) { for (u32 j = 0; j < 32; j++) s[j] = k0 + j <= qpos ? qv[j] : -3.0e38f; } else
    #pragma unroll
    for (u32 j0 = 0; j0 < 32; j0 += 4) {   // 4 keys: 4 independent chains
      f32 d[4] = { 0, 0, 0, 0 };
      #pragma unroll
      for (u32 i = 0; i < 32; i += 8) {
        u32x4 kk[4];
        #pragma unroll
        for (u32 jj = 0; jj < 4; jj++) kk[jj] = *(const u32x4 *)(ks + (j0 + jj) * 320 + sg * 40 + i);
        #pragma unroll
        for (u32 c = 0; c < 4; c++)
          #pragma unroll
          for (u32 jj = 0; jj < 4; jj++) {
            d[jj] = __builtin_fmaf(qv[i + 2 * c], (f32)__builtin_bit_cast(f16, (u16)(kk[jj][c] & 0xffffu)), d[jj]);
            d[jj] = __builtin_fmaf(qv[i + 2 * c + 1], (f32)__builtin_bit_cast(f16, (u16)(kk[jj][c] >> 16)), d[jj]);
          }
      }
      #pragma unroll
      for (u32 jj = 0; jj < 4; jj++) d[jj] += dpp8<dpp8_xor(1)>(d[jj]);
      #pragma unroll
      for (u32 jj = 0; jj < 4; jj++) d[jj] += dpp8<dpp8_xor(2)>(d[jj]);
      #pragma unroll
      for (u32 jj = 0; jj < 4; jj++) { d[jj] += dpp8<dpp8_xor(4)>(d[jj]); s[j0 + jj] = k0 + j0 + jj <= qpos ? d[jj] * 0.0625f : -3.0e38f; }
    }
    f32 mt = s[0];
    #pragma unroll
    for (u32 j = 1; j < 32; j++) mt = __builtin_fmaxf(mt, s[j]);
    const f32 Mn = __builtin_fmaxf(M, mt), sc = exp_(M - Mn);
    f32 ps = 0;
    #pragma unroll
    for (u32 j = 0; j < 32; j++) { s[j] = exp_(s[j] - Mn); ps += s[j]; }
    Ls = Ls * sc + ps; M = Mn;
    #pragma unroll
    for (u32 i = 0; i < 32; i++) o[i] *= sc;
    if constexpr (X & 2) { for (u32 j = 0; j < 32; j++) o[j] += s[j]; } else
    #pragma unroll
    for (u32 j = 0; j < 32; j++) {
      const f16 *vp = vs + j * 320 + sg * 40;
      #pragma unroll
      for (u32 i = 0; i < 32; i += 8) {
        const u32x4 vv = *(const u32x4 *)(vp + i);
        #pragma unroll
        for (u32 c = 0; c < 4; c++) {
          o[i + 2 * c] = __builtin_fmaf(s[j], (f32)__builtin_bit_cast(f16, (u16)(vv[c] & 0xffffu)), o[i + 2 * c]);
          o[i + 2 * c + 1] = __builtin_fmaf(s[j], (f32)__builtin_bit_cast(f16, (u16)(vv[c] >> 16)), o[i + 2 * c + 1]);
        }
      }
    }
  }
  if (!valid) return;
  const f32 *gp = a.qf + (u64)qi * Q38_AQF + h * 512 + 256 + sg * 32;
  f32 y[32], am = 0, sm = 0;
  const f32 il = 1.0f / Ls;
  #pragma unroll
  for (u32 i = 0; i < 32; i++) { y[i] = (o[i] * il) * sigmoid(gp[i]); am = __builtin_fmaxf(am, __builtin_fabsf(y[i])); sm += y[i]; }
  const f32 dd = am / 127.0f;
  const u64 base = ((u64)qi * Q38_AH + h) * 256 + sg * 32;
  f32 us = 0;
  u32 pk[8];
  #pragma unroll
  for (u32 i = 0; i < 32; i += 4) {
    u32 w = 0;
    #pragma unroll
    for (u32 c = 0; c < 4; c++) {
      const i32 qq = am == 0.0f ? 0 : (i32)__builtin_roundf(y[i + c] / dd);
      us += (f32)qq; w |= ((u32)qq & 255u) << (8 * c);
    }
    pk[i / 4] = w;
  }
  *(u32x4 *)(a.oq + base) = (u32x4){ pk[0], pk[1], pk[2], pk[3] };
  *(u32x4 *)(a.oq + base + 16) = (u32x4){ pk[4], pk[5], pk[6], pk[7] };
  a.od[base / 32] = (f32)(f16)dd; a.os[base / 32] = (f32)(f16)sm; a.ou[base / 32] = us;
}

HD_KERNEL HD_BLOCK(256) void k_attn_b(attnb_args a) { attn_b<0>(a); }
HD_KERNEL HD_BLOCK(256) void k_attn_b_x1(attnb_args a) { attn_b<1>(a); }
HD_KERNEL HD_BLOCK(256) void k_attn_b_x3(attnb_args a) { attn_b<3>(a); }

// delta rule v2: as k_gscan, the q / k / v / gate / beta of 16 tokens staged in LDS per step (next chunk loaded into
// registers during the current one), so the per-token chain no longer waits on global memory.
HD_KERNEL HD_BLOCK(256) void k_gscan2(gscan_args a) {
  HD_SHARED f32 qs[16][136], ks[16][136], vs[16][128], gl[16], bl[16];   // q / k: halves at 0 and 68
  const u32 h = bid(), t = tid(), kh = h % Q38_GKH, col = t / 2, half = t % 2;
  f32 *sp = a.S + ((u64)h * 128 + col) * 128 + half * 64;
  f32 s[64];
  for (u32 i = 0; i < 64; i += 4) { const f32x4 v = *(const f32x4 *)(sp + i); s[i] = v.x; s[i + 1] = v.y; s[i + 2] = v.z; s[i + 3] = v.w; }
  const f32 dt = a.dt[h], A = a.A[h];
  const u32 lt = t / 16, lq = (t % 16) * 16, lv = (t % 16) * 8;
  f32x4 rq[4], rv[2]; f32 ra = 0, rb = 0;
  auto fetch = [&](u32 c0) {
    const u32 tk = c0 + lt;
    if (tk < a.T) {
      const f32 *c = a.cv + (u64)tk * Q38_GQKV;
      const f32 *src = lq < 128 ? c + kh * 128 + lq : c + Q38_GKH * 128 + kh * 128 + (lq - 128);
      #pragma unroll
      for (u32 i = 0; i < 4; i++) rq[i] = *(const f32x4 *)(src + 4 * i);
      const f32 *vsrc = c + 2 * Q38_GKH * 128 + h * 128 + lv;
      rv[0] = *(const f32x4 *)vsrc; rv[1] = *(const f32x4 *)(vsrc + 4);
    }
    if (t < 16 && c0 + t < a.T) { ra = a.alpha[(u64)(c0 + t) * Q38_GVH + h]; rb = a.beta[(u64)(c0 + t) * Q38_GVH + h]; }
  };
  fetch(0);
  for (u32 c0 = 0; c0 < a.T; c0 += 16) {
    sync();
    f32 *qd = lq < 128 ? &qs[lt][lq + (lq >= 64 ? 4 : 0)] : &ks[lt][lq - 128 + (lq >= 192 ? 4 : 0)];
    #pragma unroll
    for (u32 i = 0; i < 4; i++) *(f32x4 *)(qd + 4 * i) = rq[i];
    *(f32x4 *)&vs[lt][lv] = rv[0]; *(f32x4 *)&vs[lt][lv + 4] = rv[1];
    if (t < 16) { bl[t] = sigmoid(rb); gl[t] = exp_(softplus(ra + dt) * A); }
    sync();
    if (c0 + 16 < a.T) fetch(c0 + 16);
    const u32 n = a.T - c0 < 16 ? a.T - c0 : 16;
    for (u32 j = 0; j < n; j++) {
      const f32 beta = bl[j], ge = gl[j];
      f32 kv = 0;   // same summation order as k_gscan / k_grec
      for (u32 i = 0; i < 64; i++) kv += s[i] * ks[j][half * 68 + i];
      kv += shfl_xor(kv, 1);
      const f32 delta = (vs[j][col] - ge * kv) * beta;
      f32 at = 0;
      for (u32 i = 0; i < 64; i++) { s[i] = ge * s[i] + ks[j][half * 68 + i] * delta; at += s[i] * qs[j][half * 68 + i]; }
      at += shfl_xor(at, 1);
      if (half == 0) a.o[((u64)(c0 + j) * Q38_GVH + h) * 128 + col] = at * 0.08838834764831845f;
    }
  }
  for (u32 i = 0; i < 64; i += 4) *(f32x4 *)(sp + i) = (f32x4){ s[i], s[i + 1], s[i + 2], s[i + 3] };
}

// hyper-connection norm of one token (4 streams) + q8_1 + the inject projection (4 x 10240 f32, / 4): grid T.
// Same xn / q8_1 expressions as k_hcnorm_b; the inject replaces an N = 4 tiled f32 GEMM (94 % padding).
HD_KERNEL HD_BLOCK(256) void k_hcnorm_inj(const f32 *res, const f32 *w, const f32 *injw, f32 *xn, i8 *xq, f32 *xd, f32 *xs, f32 *xu, f32 *inj, f32 *hsc) {
  HD_SHARED f32 red[4][8];
  const u32 t = tid(), tk = bid(), wv = t / 32;
  const f32 *r = res + (u64)tk * Q38_HCD;
  f32 v[40], ss[4] = { 0, 0, 0, 0 };
  #pragma unroll
  for (u32 i = 0; i < 40; i++) { v[i] = r[t + 256 * i]; ss[i / 10] += v[i] * v[i]; }
  #pragma unroll
  for (u32 s = 0; s < 4; s++) { const f32 x = wave_sum(ss[s]); if (lane() == 0) red[s][wv] = x; }
  sync();
  f32 sc[4];
  #pragma unroll
  for (u32 s = 0; s < 4; s++) {
    f32 tot = 0;
    for (u32 i = 0; i < 8; i++) tot += red[s][i];
    sc[s] = 1.0f / __builtin_sqrtf(tot / Q38_D + Q38_EPS);
  }
  if (hsc && t < 4) hsc[tk * 4 + t] = t == 0 ? sc[0] : t == 1 ? sc[1] : t == 2 ? sc[2] : sc[3];
  f32 ij[4] = { 0, 0, 0, 0 };
  #pragma unroll
  for (u32 i = 0; i < 40; i++) {
    const u32 j = t + 256 * i;
    const f32 o = (v[i] * sc[i / 10]) * w[j];
    const u64 g = (u64)tk * Q38_HCD + j;
    if (xn) xn[g] = o;
    q81u_store(o, (u32)g, xq, xd, xs, xu);
    if (injw) {
      #pragma unroll
      for (u32 s = 0; s < 4; s++) ij[s] = __builtin_fmaf(injw[s * Q38_HCD + j], o, ij[s]);
    }
  }
  if (!injw) return;
  sync();
  #pragma unroll
  for (u32 s = 0; s < 4; s++) { const f32 x = wave_sum(ij[s]); if (lane() == 0) red[s][wv] = x; }
  sync();
  if (t < 4) { f32 tot = 0; for (u32 i = 0; i < 8; i++) tot += red[t][i]; inj[tk * 4 + t] = tot * 0.25f; }
}

// ======================================================================== batched decode of independent sessions (MS)
// Row r = the next token of one session; per-row state pointers come from tables (u64 addresses, one per row).
// Same arithmetic per row as the decode kernels (k_gconv, k_grec, k_aprep, k_adec, k_ple, k_argmax).
HD_KERNEL HD_BLOCK(256) void k_gconv_m(const f32 *x, const f32 *w, const u64 *stp, f32 *cv) {
  const u32 c = bid() * 256 + tid(), r = bidy();
  f32 *st = (f32 *)stp[r];
  const f32 s0 = st[c * 3], s1 = st[c * 3 + 1], s2 = st[c * 3 + 2], x3 = x[(u64)r * Q38_GQKV + c];
  f32 o = 0.0f;
  o += s0 * w[c * 4 + 0]; o += s1 * w[c * 4 + 1]; o += s2 * w[c * 4 + 2]; o += x3 * w[c * 4 + 3];
  cv[(u64)r * Q38_GQKV + c] = silu(o);
  st[c * 3] = s1; st[c * 3 + 1] = s2; st[c * 3 + 2] = x3;
}
struct grecm_args { const f32 *cv, *alpha, *beta, *dt, *A; const u64 *Sp; const f32 *z, *nw; i8 *yq; f32 *yd, *ys; };
HD_KERNEL HD_BLOCK(256) void k_grec_m(grecm_args a) {
  HD_SHARED f32 qs[128], ks[128], ob[128], red[8];
  const u32 h = bid(), t = tid(), kh = h % Q38_GKH, r = bidy();
  const f32 *cv = a.cv + (u64)r * Q38_GQKV;
  {
    const f32 v = t < 128 ? cv[kh * 128 + t] : cv[Q38_GKH * 128 + kh * 128 + t - 128];
    const f32 ss = wave_sum(v * v);
    if (lane() == 0) red[t / 32] = ss;
    sync();
    const u32 b0 = t < 128 ? 0 : 4;
    const f32 tot = red[b0] + red[b0 + 1] + red[b0 + 2] + red[b0 + 3];
    const f32 o = (v * (1.0f / __builtin_sqrtf(tot / 128.0f + Q38_EPS / 128.0f))) * 0.08838834764831845f;
    if (t < 128) qs[t] = o; else ks[t - 128] = o;
  }
  sync();
  const f32 beta = sigmoid(a.beta[(u64)r * Q38_GVH + h]);
  const f32 ge = exp_(softplus(a.alpha[(u64)r * Q38_GVH + h] + a.dt[h]) * a.A[h]);
  const u32 col = t / 2, half = t % 2;
  f32 *sp = (f32 *)a.Sp[r] + ((u64)h * 128 + col) * 128 + half * 64;
  f32 s[64];
  for (u32 i = 0; i < 64; i += 4) { const f32x4 v = *(const f32x4 *)(sp + i); s[i] = v.x; s[i + 1] = v.y; s[i + 2] = v.z; s[i + 3] = v.w; }
  f32 kv = 0;
  for (u32 i = 0; i < 64; i++) kv += s[i] * ks[half * 64 + i];
  kv += shfl_xor(kv, 1);
  const f32 delta = (cv[2 * Q38_GKH * 128 + h * 128 + col] - ge * kv) * beta;
  f32 at = 0;
  for (u32 i = 0; i < 64; i++) { s[i] = ge * s[i] + ks[half * 64 + i] * delta; at += s[i] * qs[half * 64 + i]; }
  at += shfl_xor(at, 1);
  for (u32 i = 0; i < 64; i += 4) *(f32x4 *)(sp + i) = (f32x4){ s[i], s[i + 1], s[i + 2], s[i + 3] };
  if (half == 0) ob[col] = at * 0.08838834764831845f;
  sync();
  if (t < 128) {
    const f32 v = ob[t];
    const f32 ss = wave_sum(v * v);
    if (lane() == 0) red[t / 32] = ss;
  }
  sync();
  if (t < 128) {
    const f32 tot = red[0] + red[1] + red[2] + red[3];
    const f32 y = ((ob[t] * (1.0f / __builtin_sqrtf(tot / 128.0f + Q38_EPS))) * a.nw[t]) * sigmoid(a.z[(u64)r * Q38_GZ + h * 128 + t]);
    q81_store(y, r * Q38_GZ + h * 128 + t, a.yq, a.yd, a.ys);
  }
}
// grid (26, S): cs [S][64]; caches and positions per row
struct aprepm_args { const f32 *qf, *k, *v, *qn, *kn, *cs; f32 *qr; const u64 *kcp, *vcp; const u32 *pos; };
HD_KERNEL HD_BLOCK(256) void k_aprep_m(aprepm_args a) {
  HD_SHARED f32 red[8], xs[256];
  const u32 h = bid(), t = tid(), r = bidy();
  const f32 x = h < Q38_AH ? a.qf[(u64)r * Q38_AQF + h * 512 + t] : a.k[(u64)r * 512 + (h - Q38_AH) * 256 + t];
  const f32 tot = block_sum<8>(x * x, red);
  f32 o = (x * (1.0f / __builtin_sqrtf(tot / 256.0f + Q38_EPS))) * (h < Q38_AH ? a.qn[t] : a.kn[t]);
  xs[t] = o;
  sync();
  if (t < Q38_AROT) {
    const u32 i = t % 32;
    const f32 x0 = xs[i], x1 = xs[i + 32], c = a.cs[r * 64 + i], s = a.cs[r * 64 + 32 + i];
    o = t < 32 ? x0 * c - x1 * s : x0 * s + x1 * c;
  }
  if (h < Q38_AH) a.qr[(u64)r * Q38_AH * 256 + h * 256 + t] = o;
  else {
    const u32 g = h - Q38_AH, p = a.pos[r];
    ((f16 *)a.kcp[r])[(u64)p * 512 + g * 256 + t] = (f16)o;
    ((f16 *)a.vcp[r])[(u64)p * 512 + g * 256 + t] = (f16)a.v[(u64)r * 512 + g * 256 + t];
  }
}
// grid (24, S): row r attends to its keys 0 .. pos[r]
struct adecm_args { const f32 *qr; const u64 *kcp, *vcp; const f32 *qf; const u32 *pos; i8 *oq; f32 *od, *os; };
HD_KERNEL HD_BLOCK(256) void k_adec_m(adecm_args a) {
  HD_SHARED f32 q[256], sc[Q38_SEL + 13], red[8];
  const u32 h = bid(), t = tid(), r = bidy(), g = h / (Q38_AH / Q38_AKV), n = a.pos[r] + 1;
  const f16 *kc = (const f16 *)a.kcp[r], *vc = (const f16 *)a.vcp[r];
  q[t] = a.qr[(u64)r * Q38_AH * 256 + h * 256 + t];
  sync();
  f32 mx = -3.0e38f;
  for (u32 j = t; j < n; j += 256) {
    const f16 *k = kc + (u64)j * 512 + g * 256;
    f32 d = 0;
    for (u32 i = 0; i < 256; i++) d += q[i] * (f32)k[i];
    d *= 0.0625f;
    sc[j] = d;
    mx = __builtin_fmaxf(mx, d);
  }
  mx = block_max<8>(mx, red);
  f32 sum = 0;
  for (u32 j = t; j < n; j += 256) { const f32 e = exp_(sc[j] - mx); sc[j] = e; sum += e; }
  sum = block_sum<8>(sum, red);
  f32 o = 0;
  for (u32 j = 0; j < n; j++) o += sc[j] * (f32)vc[(u64)j * 512 + g * 256 + t];
  o = o / sum;
  const f32 y = o * sigmoid(a.qf[(u64)r * Q38_AQF + h * 512 + 256 + t]);
  q81_store(y, r * Q38_AH * 256 + h * 256 + t, a.oq, a.od, a.os);
}
// grid (4, S): per-layer n-gram embedding of one token per row, history ring per row
struct plem_args { const f32 *key, *val; f32 *res; const f32 *nk, *nq, *nc, *cw; const u64 *hp; const u32 *pos; };
HD_KERNEL HD_BLOCK(256) void k_ple_m(plem_args a) {
  HD_SHARED f32 red[8];
  const u32 s = bid(), t = tid(), r = bidy();
  const f32 *key = a.key + (u64)r * Q38_HCD, *val = a.val + (u64)r * Q38_D;
  f32 *res = a.res + (u64)r * Q38_HCD, *hist = (f32 *)a.hp[r];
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
  const u32 p = a.pos[r];
  for (u32 i = 0; i < 10; i++) {
    const u32 c = s * Q38_D + t + 256 * i;
    const f32 nx = (gv[i] * gr) * a.nc[c];
    const f32 x9 = p >= 9 ? hist[((p - 9) % 9) * Q38_HCD + c] : 0.0f;
    const f32 x6 = p >= 6 ? hist[((p - 6) % 9) * Q38_HCD + c] : 0.0f;
    const f32 x3 = p >= 3 ? hist[((p - 3) % 9) * Q38_HCD + c] : 0.0f;
    f32 co = x9 * a.cw[c * 4 + 0];
    co = co + x6 * a.cw[c * 4 + 1];
    co = co + x3 * a.cw[c * 4 + 2];
    co = co + nx * a.cw[c * 4 + 3];
    hist[(p % 9) * Q38_HCD + c] = nx;
    res[c] = qv[i] + (gv[i] + silu(co));
  }
}
HD_KERNEL HD_BLOCK(1024) void k_argmax_m(const f32 *lg, u32 *tok) {
  HD_SHARED f32 bv[32]; HD_SHARED u32 bi[32];
  const u32 t = tid(), r = bid();
  const f32 *l = lg + (u64)r * Q38_V;
  f32 best = -3.0e38f; u32 bidx = 0;
  for (u32 i = t; i < Q38_V; i += 1024) { const f32 v = l[i]; if (v > best) { best = v; bidx = i; } }
  for (u32 o = 16; o; o >>= 1) {
    const f32 ov = shfl_xor(best, o);
    const u32 oi = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane() ^ o) << 2), (i32)bidx);
    if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
  }
  if (lane() == 0) { bv[t / 32] = best; bi[t / 32] = bidx; }
  sync();
  if (t == 0) {
    for (u32 w = 0; w < 32; w++) if (bv[w] > best || (bv[w] == best && bi[w] < bidx)) { best = bv[w]; bidx = bi[w]; }
    tok[r] = bidx;
  }
}

// split-K reduction (slices summed in order) + the GEMM epilogue: grid (ceil(N / 256), M)
HD_KERNEL HD_BLOCK(256) void k_gq_reduce(const f32 *part, u32 M, u32 N, u32 kspl, u32 mode, f32 *y, u32 ldy, f32 *res, const f32 *inj) {
  const u32 n = bid() * 256 + tid(), rr = bidy();
  if (n >= N) return;
  f32 x = part[(u64)rr * N + n];
  for (u32 z = 1; z < kspl; z++) x += part[((u64)z * M + rr) * N + n];
  if (mode == GE_STORE) y[(u64)rr * ldy + n] = x;
  else if (mode == GE_SILU4) y[(u64)rr * ldy + n] = silu(x * 0.25f);
  else {
    f32 *r = res + (u64)rr * Q38_HCD;
    for (u32 s = 0; s < Q38_HC; s++) r[s * Q38_D + n] = r[s * Q38_D + n] + x * (2.0f * sigmoid(inj[rr * 4 + s]));
  }
}
// f32 weights x few rows (decode batches): grid (N / 8, ceil(T / 8)); a wave = one weight row (in registers, K = 2560)
// x 8 tokens. Same per-row sum order as k_mvf_b (lane-strided f32x4, wave tree).
struct mvfm_args { const f32 *W; const f32 *x; f32 *y; u32 N, K, mode, ldx, T; };
HD_KERNEL HD_BLOCK(256) void k_mvf_m(mvfm_args a) {
  const u32 n = bid() * 8 + tid() / 32, l = lane(), t0 = bidy() * 8;
  if (n >= a.N) return;
  const f32 *row = a.W + (u64)n * a.K;
  f32x4 w[20];
  #pragma unroll
  for (u32 i = 0; i < 20; i++) w[i] = *(const f32x4 *)(row + l * 4 + i * 128);
  for (u32 tk = t0; tk < t0 + 8 && tk < a.T; tk++) {
    const f32 *x = a.x + (u64)tk * a.ldx;
    f32 acc = 0;
    #pragma unroll
    for (u32 i = 0; i < 20; i++) {
      const f32x4 xv = *(const f32x4 *)(x + l * 4 + i * 128);
      acc += w[i].x * xv.x; acc += w[i].y * xv.y; acc += w[i].z * xv.z; acc += w[i].w * xv.w;
    }
    acc = wave_sum(acc);
    if (l == 0) epilogue(a.mode, acc, n, a.y + (u64)tk * a.N, nullptr, nullptr, a.N);
  }
}

// sampling candidates of row r: every token within delta[r] of the greedy one (delta < 0: none), unordered
HD_KERNEL HD_BLOCK(1024) void k_cand_m(const f32 *lg, const u32 *tok, const f32 *delta, u32 *cnt, u32 *ci, f32 *cv, u32 cmax) {
  HD_SHARED u32 n;
  const u32 r = bid(), t = tid();
  const f32 dl = delta[r];
  if (dl < 0.0f) { if (t == 0) cnt[r] = 0; return; }
  if (t == 0) n = 0;
  sync();
  const f32 *l = lg + (u64)r * Q38_V;
  const f32 thr = l[tok[r]] - dl;
  for (u32 i = t; i < Q38_V; i += 1024) {
    const f32 v = l[i];
    if (v >= thr) {
      const u32 k = __hip_atomic_fetch_add(&n, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
      if (k < cmax) { ci[(u64)r * cmax + k] = i; cv[(u64)r * cmax + k] = v; }
    }
  }
  sync();
  if (t == 0) cnt[r] = n < cmax ? n : cmax;
}

// ======================================================================== QSA indexer (full-attention layers)
// qk rows [T][640] = index q_proj (512 = 4 heads x 128) | k_proj (128), f32 from the BF16 weights.
// prep, grid (5, T), 128 threads: blocks 0..3 = q head h -> rms norm x q_norm, rope at its position -> qo [T][512];
// block 4 = the raw key -> f16 cache ck [pos][128] (no norm / rope: pooling comes first). cs = cos[32] | sin[32] per row.
struct idxp_args { const f32 *qk, *qn, *cs; f16 *ck; f32 *qo; u32 pos0; const u64 *ckp; const u32 *posv; };
HD_KERNEL HD_BLOCK(128) void k_idx_prep(idxp_args a) {
  HD_SHARED f32 red[4], xs[128];
  const u32 h = bid(), t = tid(), tk = bidy();
  const u32 pos = a.posv ? a.posv[tk] : a.pos0 + tk;
  const f32 x = a.qk[(u64)tk * 640 + h * 128 + t];
  if (h == 4) { f16 *ck = a.ckp ? (f16 *)a.ckp[tk] : a.ck; ck[(u64)pos * 128 + t] = (f16)x; return; }
  const f32 ss = wave_sum(x * x);
  if (lane() == 0) red[t / 32] = ss;
  sync();
  const f32 tot = red[0] + red[1] + red[2] + red[3];
  f32 o = (x * (1.0f / __builtin_sqrtf(tot / 128.0f + Q38_EPS))) * a.qn[t];
  xs[t] = o;
  sync();
  if (t < Q38_AROT) {
    const u32 i = t % 32;
    const f32 x0 = xs[i], x1 = xs[i + 32], c = a.cs[tk * 64 + i], s = a.cs[tk * 64 + 32 + i];
    o = t < 32 ? x0 * c - x1 * s : x0 * s + x1 * c;
  }
  a.qo[(u64)tk * 512 + h * 128 + t] = o;
}
// pooled key of block b: ((k0 + k1) + k2) + k3 from the f16 raw cache, * 1/4, rms norm x k_norm, rope at 4 b -> f16.
// grid nb (blocks b0 .. b0 + nb - 1), 128 threads; cs [nb][64] holds the rope of position 4 b.
struct idxpool_args { f16 *ck, *cp; const f32 *kn, *cs; u32 b0; const u64 *ckp, *cpp; const u32 *bv; };
HD_KERNEL HD_BLOCK(128) void k_idx_pool(idxpool_args a) {
  HD_SHARED f32 red[4], xs[128];
  const u32 t = tid(), r = bid(), b = a.bv ? a.bv[r] : a.b0 + r;
  const f16 *ck = a.ckp ? (const f16 *)a.ckp[r] : a.ck;
  f16 *cp = a.cpp ? (f16 *)a.cpp[r] : a.cp;
  if (b == 0xffffffffu) return;
  f32 v = (f32)ck[(u64)(4 * b) * 128 + t];
  v = v + (f32)ck[(u64)(4 * b + 1) * 128 + t];
  v = v + (f32)ck[(u64)(4 * b + 2) * 128 + t];
  v = v + (f32)ck[(u64)(4 * b + 3) * 128 + t];
  v = v * 0.25f;
  const f32 ss = wave_sum(v * v);
  if (lane() == 0) red[t / 32] = ss;
  sync();
  const f32 tot = red[0] + red[1] + red[2] + red[3];
  f32 o = (v * (1.0f / __builtin_sqrtf(tot / 128.0f + Q38_EPS))) * a.kn[t];
  xs[t] = o;
  sync();
  if (t < Q38_AROT) {
    const u32 i = t % 32;
    const f32 x0 = xs[i], x1 = xs[i + 32], c = a.cs[r * 64 + i], s = a.cs[r * 64 + 32 + i];
    o = t < 32 ? x0 * c - x1 * s : x0 * s + x1 * c;
  }
  cp[(u64)b * 128 + t] = (f16)o;
}
// scores of token rows against their visible blocks b < (pos + 1) / 4: sum_h relu(q_h . k_b) / sqrt(128).
// grid (ceil(nbmax / 256), T); sc [T][ldsc]. Rows with pos <= 2050 (every block selected) are skipped.
struct idxsc_args { const f32 *qo; const f16 *cp; f32 *sc; u32 pos0, ldsc; const u64 *cpp; const u32 *posv; };
HD_KERNEL HD_BLOCK(256) void k_idx_score(idxsc_args a) {
  HD_SHARED f32 qs[512];
  const u32 tk = bidy(), t = tid(), b = bid() * 256 + t;
  const u32 pos = a.posv ? a.posv[tk] : a.pos0 + tk, nvis = (pos + 1) / Q38_KP;
  if (nvis <= Q38_TOPP || bid() * 256 >= nvis) return;
  for (u32 i = t; i < 512; i += 256) qs[i] = a.qo[(u64)tk * 512 + i];
  sync();
  if (b >= nvis) return;
  const f16 *cp = (a.cpp ? (const f16 *)a.cpp[tk] : a.cp) + (u64)b * 128;
  f32 d[4] = { 0, 0, 0, 0 };
  for (u32 i = 0; i < 128; i += 8) {
    const u32x4 kv = *(const u32x4 *)(cp + i);
    #pragma unroll
    for (u32 c = 0; c < 4; c++) {
      const f32 k0 = (f32)__builtin_bit_cast(f16, (u16)(kv[c] & 0xffffu)), k1 = (f32)__builtin_bit_cast(f16, (u16)(kv[c] >> 16));
      #pragma unroll
      for (u32 h = 0; h < 4; h++) { d[h] += qs[h * 128 + i + 2 * c] * k0; d[h] += qs[h * 128 + i + 2 * c + 1] * k1; }
    }
  }
  f32 s = 0;
  #pragma unroll
  for (u32 h = 0; h < 4; h++) s += 0.08838834764831845f * __builtin_fmaxf(d[h], 0.0f);
  a.sc[(u64)tk * a.ldsc + b] = s;
}
// top 512 visible blocks of each row (pos > 2050), as an ascending cell list (4 cells per block) + the incomplete tail:
// sel [T][Q38_SEL + 1] (count first). The 512th largest score is found by a radix select on the f32 bits (scores >= 0),
// ties at the threshold go to the lower block indices. Rows with pos <= 2050: count = 0 (dense attention).
HD_KERNEL HD_BLOCK(1024) void k_idx_topk(const f32 *sc, u32 ldsc, u32 *sel, u32 pos0, const u32 *posv) {
  HD_SHARED u32 hist[256], pref, need, cnt_hi, base[1024 / 32 + 1];
  const u32 tk = bid(), t = tid(), pos = posv ? posv[tk] : pos0 + tk, nvis = (pos + 1) / Q38_KP;
  u32 *out = sel + (u64)tk * (Q38_SEL + 1);
  if (nvis <= Q38_TOPP) { if (t == 0) out[0] = 0; return; }
  const f32 *s = sc + (u64)tk * ldsc;
  if (t == 0) { pref = 0; need = Q38_TOPP; }
  for (int sh = 24; sh >= 0; sh -= 8) {   // most significant byte first: find the bits of the need-th largest
    for (u32 i = t; i < 256; i += 1024) hist[i] = 0;
    sync();
    const u32 mask = sh == 24 ? 0u : 0xffffffffu << (sh + 8);
    for (u32 b = t; b < nvis; b += 1024) {
      const u32 v = __builtin_bit_cast(u32, s[b]);
      if ((v & mask) == pref) __hip_atomic_fetch_add(&hist[(v >> sh) & 255], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    sync();
    if (t == 0) {
      u32 acc = 0, d = 255;
      for (;; d--) { if (acc + hist[d] >= need || d == 0) break; acc += hist[d]; }
      pref |= d << sh; need -= acc;
    }
    sync();
  }
  const u32 thr = pref, neq = need;   // take every score > thr and the first neq blocks with score == thr
  // pass 1: count per thread chunk (contiguous ranges keep the output ascending)
  const u32 per = (nvis + 1023) / 1024, b0 = t * per, b1 = b0 + per < nvis ? b0 + per : nvis;
  u32 cg = 0, ce = 0;
  for (u32 b = b0; b < b1; b++) { const u32 v = __builtin_bit_cast(u32, s[b]); cg += v > thr; ce += v == thr; }
  // exclusive prefix sums of the equal counts (to cap them at neq) and of the taken counts, over threads in order
  HD_SHARED u32 pe[1024], pt[1024];
  pe[t] = ce;
  sync();
  if (t == 0) { u32 a2 = 0; for (u32 i = 0; i < 1024; i++) { const u32 v = pe[i]; pe[i] = a2; a2 += v; } }
  sync();
  const u32 eq_before = pe[t];
  const u32 take_eq = eq_before >= neq ? 0 : (ce < neq - eq_before ? ce : neq - eq_before);
  pt[t] = cg + take_eq;
  sync();
  if (t == 0) { u32 a2 = 0; for (u32 i = 0; i < 1024; i++) { const u32 v = pt[i]; pt[i] = a2; a2 += v; } }
  sync();
  u32 o = pt[t], eq_left = take_eq;
  for (u32 b = b0; b < b1; b++) {
    const u32 v = __builtin_bit_cast(u32, s[b]);
    if (v > thr || (v == thr && eq_left)) {
      if (v == thr) eq_left--;
      for (u32 k = 0; k < Q38_KP; k++) out[1 + 4 * o + k] = 4 * b + k;
      o++;
    }
  }
  if (t == 0) {
    const u32 nt = (pos + 1) % Q38_KP;
    for (u32 k = 0; k < nt; k++) out[1 + 4 * Q38_TOPP + k] = pos - (nt - 1) + k;
    out[0] = 4 * Q38_TOPP + nt;
  }
  (void)cnt_hi; (void)base;
}
// decode attention over a cell list (QSA): as k_adec, keys / values of cells sel[1 .. sel[0]] (ascending); an empty
// list = dense over positions 0 .. pos (the row's position). Per-row caches (kcp / vcp) for batched sessions.
struct adecs_args { const f32 *qr; const f16 *kc, *vc; const f32 *qf; const u32 *sel; i8 *oq; f32 *od, *os; const u64 *kcp, *vcp; u32 ldsel;
                    const u32 *posv; u32 pos; };
HD_KERNEL HD_BLOCK(256) void k_adec_sel(adecs_args a) {
  HD_SHARED f32 q[256], sc[Q38_SEL + 13], red[8];
  const u32 h = bid(), t = tid(), r = bidy(), g = h / (Q38_AH / Q38_AKV);
  const u32 *sl = a.sel + (u64)r * a.ldsel;
  const bool dense = sl[0] == 0;
  const u32 n = dense ? (a.posv ? a.posv[r] : a.pos) + 1 : sl[0];
  #define CELL(j) (dense ? (j) : sl[1 + (j)])
  const f16 *kc = a.kcp ? (const f16 *)a.kcp[r] : a.kc, *vc = a.vcp ? (const f16 *)a.vcp[r] : a.vc;
  q[t] = a.qr[(u64)r * Q38_AH * 256 + h * 256 + t];
  sync();
  f32 mx = -3.0e38f;
  for (u32 j = t; j < n; j += 256) {
    const f16 *k = kc + (u64)CELL(j) * 512 + g * 256;
    f32 d = 0;
    for (u32 i = 0; i < 256; i++) d += q[i] * (f32)k[i];
    d *= 0.0625f;
    sc[j] = d;
    mx = __builtin_fmaxf(mx, d);
  }
  mx = block_max<8>(mx, red);
  f32 sum = 0;
  for (u32 j = t; j < n; j += 256) { const f32 e = exp_(sc[j] - mx); sc[j] = e; sum += e; }
  sum = block_sum<8>(sum, red);
  sync();
  f32 o = 0;
  for (u32 j = 0; j < n; j++) o += sc[j] * (f32)vc[(u64)CELL(j) * 512 + g * 256 + t];
  #undef CELL
  o = o / sum;
  const f32 y = o * sigmoid(a.qf[(u64)r * Q38_AQF + h * 512 + 256 + t]);
  q81_store(y, r * Q38_AH * 256 + h * 256 + t, a.oq, a.od, a.os);
}
// prefill attention of the rows with a cell list (pos > 2050): grid (24, T), q8_1 with block sums (prefill buffers)
struct asel_args { const f32 *qr; const f16 *kc, *vc; const f32 *qf; const u32 *sel; i8 *oq; f32 *od, *os, *ou; };
HD_KERNEL HD_BLOCK(256) void k_asel_b(asel_args a) {
  HD_SHARED f32 q[256], sc[Q38_SEL + 13], red[8];
  const u32 h = bid(), t = tid(), r = bidy(), g = h / (Q38_AH / Q38_AKV);
  const u32 *sl = a.sel + (u64)r * (Q38_SEL + 1);
  const u32 n = sl[0];
  if (n == 0) return;   // dense row: done by k_attn_b
  q[t] = a.qr[(u64)r * Q38_AH * 256 + h * 256 + t];
  sync();
  f32 mx = -3.0e38f;
  for (u32 j = t; j < n; j += 256) {
    const f16 *k = a.kc + (u64)sl[1 + j] * 512 + g * 256;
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
  sync();
  f32 o = 0;
  for (u32 j = 0; j < n; j++) o += sc[j] * (f32)a.vc[(u64)sl[1 + j] * 512 + g * 256 + t];
  o = o / sum;
  const f32 y = o * sigmoid(a.qf[(u64)r * Q38_AQF + h * 512 + 256 + t]);
  q81u_store(y, r * Q38_AH * 256 + h * 256 + t, a.oq, a.od, a.os, a.ou);
}

// decode hyper-connection up projection (Q8_0, N = 10240, K = 320) fused with the q8_1 of lo (each workgroup quantizes
// the 320 values in LDS, k_q81 expression) and the stream mix of 32 dims (k_hcmix expression). Workgroup = 32 dims x 4
// streams = 128 rows: 16 waves x 8 rows, 4 lanes per row with k_mvq8_4's chunk order and reduction. grid 80, 512 threads.
HD_KERNEL HD_BLOCK(512) void k_hcup_mix(const i8 *wqs, const f16 *wd, const f32 *lo, const f32 *xn, f32 *mixed, i8 *q, f32 *qd, f32 *qsum) {
  HD_SHARED i8 lq[Q38_HCR];
  HD_SHARED f32 ld[Q38_HCR / 32], g[128];
  const u32 t = tid(), w = t / 32, l = lane(), i0 = bid() * 32;
  if (t < Q38_HCR) {
    const f32 v = lo[t];
    const f32 am = wave_max(__builtin_fabsf(v));
    const f32 dd = am / 127.0f;
    lq[t] = am == 0.0f ? (i8)0 : (i8)__builtin_roundf(v / dd);
    if (l == 0) ld[t / 32] = (f32)(f16)dd;
  }
  sync();
  {
    const u32 rr = w * 8 + l / 4, gl = l % 4, n = (rr / 32) * Q38_D + i0 + rr % 32;
    const i8 *wq = wqs + (u64)n * Q38_HCR;
    const f16 *wdr = wd + (u64)n * (Q38_HCR / 32);
    f32 acc = 0;
    for (u32 c = gl; c < Q38_HCR / 16; c += 4) {
      const i32x4 wv = *(const i32x4 *)(wq + c * 16), xv = *(const i32x4 *)(lq + c * 16);
      i32 s = dot4(wv.x, xv.x, 0); s = dot4(wv.y, xv.y, s); s = dot4(wv.z, xv.z, s); s = dot4(wv.w, xv.w, s);
      acc += ((f32)wdr[c / 2] * ld[c / 2]) * (f32)s;
    }
    for (u32 o = 2; o; o >>= 1) acc += shfl_xor(acc, o);
    if (gl == 0) g[rr] = acc;
  }
  sync();
  if (w == 0) {
    const u32 i = i0 + l;
    f32 m = xn[i] * sigmoid(g[l]);
    for (u32 c = 1; c < Q38_HC; c++) m = m + xn[c * Q38_D + i] * sigmoid(g[c * 32 + l]);
    m = m * 0.25f;
    mixed[i] = m;
    q81_store(m, i, q, qd, qsum);
  }
}

// prefill attention of the rows with a cell list (pos > 2050), v2: workgroup = one row x one kv group (12 heads), 128
// threads = 16 rows of 8 lanes (rows 12..15 only load); K / V tiles of 16 selected cells staged in LDS once for the 12
// heads (bank-conflict-free segments as k_attn_b), loaded one tile ahead; online softmax; q8_1 with block sums.
HD_KERNEL HD_BLOCK(128) void k_asel2_b(asel_args a) {
  HD_SHARED f16 ks[16 * 320], vs[16 * 320];
  const u32 t = tid(), sg = t & 7, hr = t >> 3, r = bid(), g = bidy(), h = g * 12 + (hr < 12 ? hr : 11);
  const u32 *sl = a.sel + (u64)r * (Q38_SEL + 1);
  const u32 n = sl[0];
  if (n == 0) return;   // dense row: done by k_attn_b
  f32 qv[32], o[32];
  {
    const f32 *qp = a.qr + ((u64)r * Q38_AH + h) * 256 + sg * 32;
    #pragma unroll
    for (u32 i = 0; i < 32; i += 4) { const f32x4 x = *(const f32x4 *)(qp + i); qv[i] = x.x; qv[i + 1] = x.y; qv[i + 2] = x.z; qv[i + 3] = x.w; }
  }
  #pragma unroll
  for (u32 i = 0; i < 32; i++) o[i] = 0;
  f32 M = -3.0e38f, Ls = 0;
  // loader: thread t -> cell t / 8 of the tile, 32 halfs of K (segment t % 8) and of V
  const u32 lk = t >> 3, lc = (t & 7) * 32;
  u32x4 kr[4], vr[4];
  auto fetch = [&](u32 j0) {
    const u32 jj = j0 + lk < n ? j0 + lk : n - 1;   // past the end: a valid cell, its weight is 0
    const u32 cell = sl[1 + jj];
    const u32x4 *kp = (const u32x4 *)(a.kc + (u64)cell * 512 + g * 256 + lc), *vp = (const u32x4 *)(a.vc + (u64)cell * 512 + g * 256 + lc);
    #pragma unroll
    for (u32 i = 0; i < 4; i++) { kr[i] = kp[i]; vr[i] = vp[i]; }
  };
  fetch(0);
  for (u32 j0 = 0; j0 < n; j0 += 16) {
    sync();
    #pragma unroll
    for (u32 i = 0; i < 4; i++) { *(u32x4 *)(ks + lk * 320 + (t & 7) * 40 + 8 * i) = kr[i]; *(u32x4 *)(vs + lk * 320 + (t & 7) * 40 + 8 * i) = vr[i]; }
    sync();
    if (j0 + 16 < n) fetch(j0 + 16);
    f32 s[16];
    #pragma unroll
    for (u32 c0 = 0; c0 < 16; c0 += 4) {
      f32 d[4] = { 0, 0, 0, 0 };
      #pragma unroll
      for (u32 i = 0; i < 32; i += 8) {
        u32x4 kk[4];
        #pragma unroll
        for (u32 jj = 0; jj < 4; jj++) kk[jj] = *(const u32x4 *)(ks + (c0 + jj) * 320 + sg * 40 + i);
        #pragma unroll
        for (u32 c = 0; c < 4; c++)
          #pragma unroll
          for (u32 jj = 0; jj < 4; jj++) {
            d[jj] = __builtin_fmaf(qv[i + 2 * c], (f32)__builtin_bit_cast(f16, (u16)(kk[jj][c] & 0xffffu)), d[jj]);
            d[jj] = __builtin_fmaf(qv[i + 2 * c + 1], (f32)__builtin_bit_cast(f16, (u16)(kk[jj][c] >> 16)), d[jj]);
          }
      }
      #pragma unroll
      for (u32 jj = 0; jj < 4; jj++) d[jj] += dpp8<dpp8_xor(1)>(d[jj]);
      #pragma unroll
      for (u32 jj = 0; jj < 4; jj++) d[jj] += dpp8<dpp8_xor(2)>(d[jj]);
      #pragma unroll
      for (u32 jj = 0; jj < 4; jj++) { d[jj] += dpp8<dpp8_xor(4)>(d[jj]); s[c0 + jj] = j0 + c0 + jj < n ? d[jj] * 0.0625f : -3.0e38f; }
    }
    f32 mt = s[0];
    #pragma unroll
    for (u32 j = 1; j < 16; j++) mt = __builtin_fmaxf(mt, s[j]);
    const f32 Mn = __builtin_fmaxf(M, mt), sc = exp_(M - Mn);
    f32 ps = 0;
    #pragma unroll
    for (u32 j = 0; j < 16; j++) { s[j] = exp_(s[j] - Mn); ps += s[j]; }
    Ls = Ls * sc + ps; M = Mn;
    #pragma unroll
    for (u32 i = 0; i < 32; i++) o[i] *= sc;
    #pragma unroll
    for (u32 j = 0; j < 16; j++) {
      const f16 *vp = vs + j * 320 + sg * 40;
      #pragma unroll
      for (u32 i = 0; i < 32; i += 8) {
        const u32x4 vv = *(const u32x4 *)(vp + i);
        #pragma unroll
        for (u32 c = 0; c < 4; c++) {
          o[i + 2 * c] = __builtin_fmaf(s[j], (f32)__builtin_bit_cast(f16, (u16)(vv[c] & 0xffffu)), o[i + 2 * c]);
          o[i + 2 * c + 1] = __builtin_fmaf(s[j], (f32)__builtin_bit_cast(f16, (u16)(vv[c] >> 16)), o[i + 2 * c + 1]);
        }
      }
    }
  }
  if (hr >= 12) return;
  const f32 *gp = a.qf + (u64)r * Q38_AQF + h * 512 + 256 + sg * 32;
  f32 y[32], am = 0, sm = 0;
  const f32 il = 1.0f / Ls;
  #pragma unroll
  for (u32 i = 0; i < 32; i++) { y[i] = (o[i] * il) * sigmoid(gp[i]); am = __builtin_fmaxf(am, __builtin_fabsf(y[i])); sm += y[i]; }
  const f32 dd = am / 127.0f;
  const u64 base = ((u64)r * Q38_AH + h) * 256 + sg * 32;
  f32 us = 0;
  u32 pk[8];
  #pragma unroll
  for (u32 i = 0; i < 32; i += 4) {
    u32 w = 0;
    #pragma unroll
    for (u32 c = 0; c < 4; c++) {
      const i32 qq = am == 0.0f ? 0 : (i32)__builtin_roundf(y[i + c] / dd);
      us += (f32)qq; w |= ((u32)qq & 255u) << (8 * c);
    }
    pk[i / 4] = w;
  }
  *(u32x4 *)(a.oq + base) = (u32x4){ pk[0], pk[1], pk[2], pk[3] };
  *(u32x4 *)(a.oq + base + 16) = (u32x4){ pk[4], pk[5], pk[6], pk[7] };
  a.od[base / 32] = (f32)(f16)dd; a.os[base / 32] = (f32)(f16)sm; a.ou[base / 32] = us;
}

// ======================================================================== batched prefill of several sequences (varlen)
// Rows = the concatenated prompt pieces of several sessions (each piece contiguous, in position order). Per row:
// r0v = first row of its piece, state pointers from the row tables. Same arithmetic per sequence as the single-sequence
// kernels (k_gconv_b, k_gscan2, k_ple_b2, k_ple_hist).
// conv + silu, grid (40, ceil(T / 32)): the window restarts at each piece, inputs before it come from the piece's state
HD_KERNEL HD_BLOCK(256) void k_gconv_v(const f32 *x, const f32 *w, const u64 *stp, const u32 *r0v, f32 *cv, u32 T) {
  const u32 c = bid() * 256 + tid();
  const u32 t0 = bidy() * 32, t1 = t0 + 32 < T ? t0 + 32 : T;
  const f32 w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
  f32 x0 = 0, x1 = 0, x2 = 0; u32 cur = 0xffffffffu;
  for (u32 t = t0; t < t1; t++) {
    const u32 r0 = r0v[t];
    if (r0 != cur) {   // first row of the tile or of a new piece: window = the 3 previous inputs of this sequence
      cur = r0;
      const f32 *st = (const f32 *)stp[t];
      auto X = [&](i32 u) -> f32 { return u >= (i32)r0 ? x[(u64)u * Q38_GQKV + c] : st[c * 3 + (u32)(u - (i32)r0 + 3)]; };
      x0 = X((i32)t - 3); x1 = X((i32)t - 2); x2 = X((i32)t - 1);
    }
    const f32 x3 = x[(u64)t * Q38_GQKV + c];
    f32 o = 0.0f;
    o += x0 * w0; o += x1 * w1; o += x2 * w2; o += x3 * w3;
    cv[(u64)t * Q38_GQKV + c] = silu(o);
    x0 = x1; x1 = x2; x2 = x3;
  }
}
// conv states after the pieces: the last 3 inputs of each sequence (old state for pieces shorter than 3). grid (40, nseq)
HD_KERNEL HD_BLOCK(256) void k_gconv_vstate(const f32 *x, const u64 *stp, const u32 *sr0, const u32 *sn) {
  const u32 c = bid() * 256 + tid(), k = bidy(), r0 = sr0[k], n = sn[k];
  f32 *st = (f32 *)stp[r0];
  auto X = [&](i32 u) -> f32 { return u >= (i32)r0 ? x[(u64)u * Q38_GQKV + c] : st[c * 3 + (u32)(u - (i32)r0 + 3)]; };
  const i32 e = (i32)(r0 + n);
  const f32 n0 = X(e - 3), n1 = X(e - 2), n2 = X(e - 1);
  st[c * 3] = n0; st[c * 3 + 1] = n1; st[c * 3 + 2] = n2;
}
// delta rule per piece: grid (48 heads, nseq), as k_gscan2 over rows [sr0[k], sr0[k] + sn[k]) with that sequence's state
struct gscanv_args { const f32 *cv, *alpha, *beta, *dt, *A; const u64 *Sp; f32 *o; const u32 *sr0, *sn; };
HD_KERNEL HD_BLOCK(256) void k_gscan_v(gscanv_args a) {
  HD_SHARED f32 qs[16][136], ks[16][136], vs[16][128], gl[16], bl[16];
  const u32 h = bid(), t = tid(), kh = h % Q38_GKH, col = t / 2, half = t % 2, sq = bidy();
  const u32 R0 = a.sr0[sq], T = a.sn[sq];
  f32 *sp = (f32 *)a.Sp[R0] + ((u64)h * 128 + col) * 128 + half * 64;
  f32 s[64];
  for (u32 i = 0; i < 64; i += 4) { const f32x4 v = *(const f32x4 *)(sp + i); s[i] = v.x; s[i + 1] = v.y; s[i + 2] = v.z; s[i + 3] = v.w; }
  const f32 dt = a.dt[h], A = a.A[h];
  const u32 lt = t / 16, lq = (t % 16) * 16, lv = (t % 16) * 8;
  f32x4 rq[4], rv[2]; f32 ra = 0, rb = 0;
  auto fetch = [&](u32 c0) {
    const u32 tk = c0 + lt;
    if (tk < T) {
      const f32 *c = a.cv + (u64)(R0 + tk) * Q38_GQKV;
      const f32 *src = lq < 128 ? c + kh * 128 + lq : c + Q38_GKH * 128 + kh * 128 + (lq - 128);
      #pragma unroll
      for (u32 i = 0; i < 4; i++) rq[i] = *(const f32x4 *)(src + 4 * i);
      const f32 *vsrc = c + 2 * Q38_GKH * 128 + h * 128 + lv;
      rv[0] = *(const f32x4 *)vsrc; rv[1] = *(const f32x4 *)(vsrc + 4);
    }
    if (t < 16 && c0 + t < T) { ra = a.alpha[(u64)(R0 + c0 + t) * Q38_GVH + h]; rb = a.beta[(u64)(R0 + c0 + t) * Q38_GVH + h]; }
  };
  fetch(0);
  for (u32 c0 = 0; c0 < T; c0 += 16) {
    sync();
    f32 *qd = lq < 128 ? &qs[lt][lq + (lq >= 64 ? 4 : 0)] : &ks[lt][lq - 128 + (lq >= 192 ? 4 : 0)];
    #pragma unroll
    for (u32 i = 0; i < 4; i++) *(f32x4 *)(qd + 4 * i) = rq[i];
    *(f32x4 *)&vs[lt][lv] = rv[0]; *(f32x4 *)&vs[lt][lv + 4] = rv[1];
    if (t < 16) { bl[t] = sigmoid(rb); gl[t] = exp_(softplus(ra + dt) * A); }
    sync();
    if (c0 + 16 < T) fetch(c0 + 16);
    const u32 n = T - c0 < 16 ? T - c0 : 16;
    for (u32 j = 0; j < n; j++) {
      const f32 beta = bl[j], ge = gl[j];
      f32 kv = 0;
      for (u32 i = 0; i < 64; i++) kv += s[i] * ks[j][half * 68 + i];
      kv += shfl_xor(kv, 1);
      const f32 delta = (vs[j][col] - ge * kv) * beta;
      f32 at = 0;
      for (u32 i = 0; i < 64; i++) { s[i] = ge * s[i] + ks[j][half * 68 + i] * delta; at += s[i] * qs[j][half * 68 + i]; }
      at += shfl_xor(at, 1);
      if (half == 0) a.o[((u64)(R0 + c0 + j) * Q38_GVH + h) * 128 + col] = at * 0.08838834764831845f;
    }
  }
  for (u32 i = 0; i < 64; i += 4) *(f32x4 *)(sp + i) = (f32x4){ s[i], s[i + 1], s[i + 2], s[i + 3] };
}
// n-gram conv per row: positions p - 9, p - 6, p - 3 from the piece's rows or the session's history ring. grid (40, T)
struct pleb2v_args { const f32 *nx, *gv, *cw; const u64 *hp; f32 *res; const u32 *posv, *r0v; };
HD_KERNEL HD_BLOCK(256) void k_ple_b2_v(pleb2v_args a) {
  const u32 c = bid() * 256 + tid(), tk = bidy(), p = a.posv[tk], r0 = a.r0v[tk], p0 = a.posv[r0];
  const f32 *hist = (const f32 *)a.hp[tk];
  auto X = [&](u32 back) -> f32 {
    if (p < back) return 0.0f;
    const u32 q = p - back;
    return q >= p0 ? a.nx[(u64)(r0 + (q - p0)) * Q38_HCD + c] : hist[(q % 9) * Q38_HCD + c];
  };
  f32 co = X(9) * a.cw[c * 4 + 0];
  co = co + X(6) * a.cw[c * 4 + 1];
  co = co + X(3) * a.cw[c * 4 + 2];
  co = co + a.nx[(u64)tk * Q38_HCD + c] * a.cw[c * 4 + 3];
  f32 *r = a.res + (u64)tk * Q38_HCD;
  r[c] = r[c] + (a.gv[(u64)tk * Q38_HCD + c] + silu(co));
}
// history rings after the pieces: the last min(9, n) conv inputs of each sequence. grid (40, nseq)
HD_KERNEL HD_BLOCK(256) void k_ple_hist_v(const f32 *nx, const u64 *hp, const u32 *posv, const u32 *sr0, const u32 *sn) {
  const u32 c = bid() * 256 + tid(), k = bidy(), r0 = sr0[k], n = sn[k];
  f32 *h = (f32 *)hp[r0];
  for (u32 tk = n > 9 ? n - 9 : 0; tk < n; tk++) h[(posv[r0 + tk] % 9) * Q38_HCD + c] = nx[(u64)(r0 + tk) * Q38_HCD + c];
}

// BF16 weights x f32 activations (router, alpha / beta, shared gate, indexer: values that are exact in bf16): the
// lane-strided order and wave tree of k_mvf (identical results, half the bytes). grid ceil(N / 8).
struct mvbf_args { const u16 *W; const f32 *x; f32 *y; u32 N, K, mode; };
HD_KERNEL HD_BLOCK(256) void k_mvbf(mvbf_args a) {
  const u32 n = bid() * 8 + tid() / 32, l = lane();
  if (n >= a.N) return;
  const u16 *row = a.W + (u64)n * a.K;
  f32 acc = 0;
  for (u32 k = l * 4; k < a.K; k += 128) {
    const u32x2 w = *(const u32x2 *)(row + k);
    const f32x4 x = *(const f32x4 *)(a.x + k);
    acc += __builtin_bit_cast(f32, w.x << 16) * x.x; acc += __builtin_bit_cast(f32, w.x & 0xffff0000u) * x.y;
    acc += __builtin_bit_cast(f32, w.y << 16) * x.z; acc += __builtin_bit_cast(f32, w.y & 0xffff0000u) * x.w;
  }
  acc = wave_sum(acc);
  if (l == 0) epilogue(a.mode, acc, n, a.y, nullptr, nullptr, a.N);
}

// delta rule v3 (prefill): a workgroup = 32 v columns of one head (grid (48, 4)), 8 threads per column holding 16 state
// rows each (reductions over the 8 lanes with DPP8). q / k / v / gate / beta of 16 tokens staged in LDS per step (q and
// k segments padded to 20 floats: conflict-free b128 reads). The state of column col is S[h][col][0..128).
HD_KERNEL HD_BLOCK(256) void k_gscan3(gscan_args a) {
  HD_SHARED f32 qs[16][160], ks[16][160], vs[16][32], gl[16], bl[16];
  const u32 h = bid(), cg = bidy(), t = tid(), kh = h % Q38_GKH, c = t / 8, part = t % 8, col = cg * 32 + c;
  f32 *sp = a.S + ((u64)h * 128 + col) * 128 + part * 16;
  f32 s[16];
  #pragma unroll
  for (u32 i = 0; i < 16; i += 4) { const f32x4 v = *(const f32x4 *)(sp + i); s[i] = v.x; s[i + 1] = v.y; s[i + 2] = v.z; s[i + 3] = v.w; }
  const f32 dt = a.dt[h], A = a.A[h];
  // loader: q | k of 16 tokens = 16 x 256 floats: thread t -> token t / 16, 16 floats at (t % 16) * 16; v: 16 x 32 floats:
  // threads 0..127 -> token t / 8, 4 floats at (t % 8) * 4
  const u32 lt = t / 16, lq = (t % 16) * 16;
  f32x4 rq[4], rv; f32 ra = 0, rb = 0;
  auto fetch = [&](u32 c0) {
    const u32 tk = c0 + lt;
    if (tk < a.T) {
      const f32 *cv = a.cv + (u64)tk * Q38_GQKV;
      const f32 *src = lq < 128 ? cv + kh * 128 + lq : cv + Q38_GKH * 128 + kh * 128 + (lq - 128);
      #pragma unroll
      for (u32 i = 0; i < 4; i++) rq[i] = *(const f32x4 *)(src + 4 * i);
    }
    if (t < 128 && c0 + t / 8 < a.T) rv = *(const f32x4 *)(a.cv + (u64)(c0 + t / 8) * Q38_GQKV + 2 * Q38_GKH * 128 + h * 128 + cg * 32 + (t % 8) * 4);
    if (t < 16 && c0 + t < a.T) { ra = a.alpha[(u64)(c0 + t) * Q38_GVH + h]; rb = a.beta[(u64)(c0 + t) * Q38_GVH + h]; }
  };
  fetch(0);
  for (u32 c0 = 0; c0 < a.T; c0 += 16) {
    sync();
    {   // 128 q (or k) floats = 8 segments of 16 at stride 20
      const u32 e = lq % 128, seg = e / 16;
      f32 *dst = (lq < 128 ? &qs[lt][0] : &ks[lt][0]) + seg * 20;
      #pragma unroll
      for (u32 i = 0; i < 4; i++) *(f32x4 *)(dst + 4 * i) = rq[i];
    }
    if (t < 128) *(f32x4 *)&vs[t / 8][(t % 8) * 4] = rv;
    if (t < 16) { bl[t] = sigmoid(rb); gl[t] = exp_(softplus(ra + dt) * A); }
    sync();
    if (c0 + 16 < a.T) fetch(c0 + 16);
    const u32 n = a.T - c0 < 16 ? a.T - c0 : 16;
    for (u32 j = 0; j < n; j++) {
      const f32 beta = bl[j], ge = gl[j];
      f32 kk[16], qq[16];
      #pragma unroll
      for (u32 i = 0; i < 16; i += 4) {
        const f32x4 k4 = *(const f32x4 *)&ks[j][part * 20 + i], q4 = *(const f32x4 *)&qs[j][part * 20 + i];
        kk[i] = k4.x; kk[i + 1] = k4.y; kk[i + 2] = k4.z; kk[i + 3] = k4.w; qq[i] = q4.x; qq[i + 1] = q4.y; qq[i + 2] = q4.z; qq[i + 3] = q4.w;
      }
      f32 kv = 0;
      #pragma unroll
      for (u32 i = 0; i < 16; i++) kv += s[i] * kk[i];
      kv += dpp8<dpp8_xor(1)>(kv); kv += dpp8<dpp8_xor(2)>(kv); kv += dpp8<dpp8_xor(4)>(kv);
      const f32 delta = (vs[j][c] - ge * kv) * beta;
      f32 at = 0;
      #pragma unroll
      for (u32 i = 0; i < 16; i++) { s[i] = ge * s[i] + kk[i] * delta; at += s[i] * qq[i]; }
      at += dpp8<dpp8_xor(1)>(at); at += dpp8<dpp8_xor(2)>(at); at += dpp8<dpp8_xor(4)>(at);
      if (part == 0) a.o[((u64)(c0 + j) * Q38_GVH + h) * 128 + col] = at * 0.08838834764831845f;
    }
  }
  #pragma unroll
  for (u32 i = 0; i < 16; i += 4) *(f32x4 *)(sp + i) = (f32x4){ s[i], s[i + 1], s[i + 2], s[i + 3] };
}

// f32 GEMM v2 (router / indexer, N >= 128): tile 64 tokens x 128 rows, 256 threads x (4 x 8) outputs, K staged by 32 in
// LDS, operands read as b128. Same per-output order as k_gemm_f32 (k ascending, one FMA chain): identical results.
HD_KERNEL HD_BLOCK(256) void k_gemm_f32b(gf_args a) {
  HD_SHARED f32 Xs[32][64 + 4], Ws[32][128 + 4];
  const u32 t = tid(), tx = t % 16, ty = t / 16;
  const u32 m0 = bid() * 64, n0 = bidy() * 128;
  f32 acc[4][8];
  #pragma unroll
  for (u32 i = 0; i < 4; i++) for (u32 j = 0; j < 8; j++) acc[i][j] = 0;
  for (u32 k0 = 0; k0 < a.K; k0 += 32) {
    sync();
    for (u32 e = t; e < 64 * 8; e += 256) {
      const u32 r = e / 8, c = (e % 8) * 4;
      f32x4 xv = {0, 0, 0, 0};
      if (m0 + r < a.T) xv = *(const f32x4 *)(a.x + (u64)(m0 + r) * a.ldx + k0 + c);
      Xs[c][r] = xv.x; Xs[c + 1][r] = xv.y; Xs[c + 2][r] = xv.z; Xs[c + 3][r] = xv.w;
    }
    for (u32 e = t; e < 128 * 8; e += 256) {
      const u32 r = e / 8, c = (e % 8) * 4;
      f32x4 wv = {0, 0, 0, 0};
      if (n0 + r < a.N) wv = *(const f32x4 *)(a.W + (u64)(n0 + r) * a.K + k0 + c);
      Ws[c][r] = wv.x; Ws[c + 1][r] = wv.y; Ws[c + 2][r] = wv.z; Ws[c + 3][r] = wv.w;
    }
    sync();
    #pragma unroll 4
    for (u32 k = 0; k < 32; k++) {
      const f32x4 x4 = *(const f32x4 *)&Xs[k][ty * 4];
      const f32x4 w0 = *(const f32x4 *)&Ws[k][tx * 8], w1 = *(const f32x4 *)&Ws[k][tx * 8 + 4];
      const f32 xr[4] = { x4.x, x4.y, x4.z, x4.w }, wr[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
      #pragma unroll
      for (u32 i = 0; i < 4; i++)
        #pragma unroll
        for (u32 j = 0; j < 8; j++) acc[i][j] += xr[i] * wr[j];
    }
  }
  #pragma unroll
  for (u32 i = 0; i < 4; i++)
    #pragma unroll
    for (u32 j = 0; j < 8; j++) {
      const u32 m = m0 + ty * 4 + i, n = n0 + tx * 8 + j;
      if (m < a.T && n < a.N) epilogue(a.mode, acc[i][j], n, a.y + (u64)m * a.N, nullptr, nullptr, a.N);
    }
}
