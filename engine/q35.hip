// Qwen3.5-0.8B decode kernels for gfx1151. Batch 1, everything hard-wired.
#include "../kernels/halo_dev.h"
#include "q35.h"

typedef i32 i32x4 __attribute__((ext_vector_type(4)));

// ------------------------------------------------------------------ helpers
HD_DEV f32 shfl_xor(f32 v, u32 m) {
  return __builtin_bit_cast(f32, __builtin_amdgcn_ds_bpermute((i32)((lane() ^ m) << 2), __builtin_bit_cast(i32, v)));
}
HD_DEV f32 wave_sum(f32 v) {
  for (u32 o = 16; o; o >>= 1) v += shfl_xor(v, o);
  return v;
}
HD_DEV f32 wave_max(f32 v) {
  for (u32 o = 16; o; o >>= 1) v = __builtin_fmaxf(v, shfl_xor(v, o));
  return v;
}
template <u32 NW> HD_DEV f32 block_sum(f32 v, f32 *red) {
  v = wave_sum(v);
  if (lane() == 0) red[tid() / 32] = v;
  sync();
  f32 s = 0;
  for (u32 i = 0; i < NW; i++) s += red[i];
  sync();
  return s;
}
template <u32 NW> HD_DEV f32 block_max(f32 v, f32 *red) {
  v = wave_max(v);
  if (lane() == 0) red[tid() / 32] = v;
  sync();
  f32 s = red[0];
  for (u32 i = 1; i < NW; i++) s = __builtin_fmaxf(s, red[i]);
  sync();
  return s;
}
HD_DEV f32 rsqrt_(f32 x) { return __builtin_amdgcn_rsqf(x); }
HD_DEV f32 exp_(f32 x) { return __builtin_expf(x); }
HD_DEV f32 silu(f32 x) { return x / (1.0f + exp_(-x)); }
HD_DEV f32 sigmoid(f32 x) { return 1.0f / (1.0f + exp_(-x)); }
HD_DEV i32 dot4(i32 a, i32 b, i32 c) { return __builtin_amdgcn_sudot4(true, a, true, b, c, false); }

// ------------------------------------------------------------------ Q8_0 matvec
// W rows: qs int8 [N][K], sc f16 [N][K/32]. Lane l owns 32-wide blocks b = l + 32*j.
// The input vector is (optionally RMS-normalised and) quantised to int8 per block once per wave.
enum { MV_STORE = 0, MV_ADD = 1, MV_SWIGLU = 2, MV_ARGMAX = 3 };

template <u32 K, u32 R, bool NORM, int MODE, bool LF = false, bool SWIN = false>
HD_DEV void matvec(const i8 *HD_RESTRICT qs, const f16 *HD_RESTRICT sc, const f32 *HD_RESTRICT x,
                   const f32 *HD_RESTRICT nw, f32 *HD_RESTRICT y, u32 N, u64 *HD_RESTRICT part) {
  constexpr u32 NB = K / 32, J = (NB + 31) / 32;
  const u32 l = lane();
  const u32 wave = bid() * 8 + tid() / 32;
  const u32 r0 = wave * R;
  if (r0 >= N) return;

  i32x4 w[R][J][2];
  f16 s[R][J];
  auto load_w = [&]() {
  // ---- weights: issue all loads before touching x (R*J*32 bytes per lane in flight; latency overlaps the prologue)
#pragma unroll
  for (u32 r = 0; r < R; r++)
#pragma unroll
    for (u32 j = 0; j < J; j++) {
      const u32 b = l + 32 * j, row = r0 + r;
      if (b < NB && row < N) {
        const i32x4 *p = (const i32x4 *)(qs + (u64)row * K + b * 32);
        w[r][j][0] = ld_nt(p); w[r][j][1] = ld_nt(p + 1);
        s[r][j] = sc[(u64)row * NB + b];
      } else {
        w[r][j][0] = (i32x4){0, 0, 0, 0}; w[r][j][1] = w[r][j][0]; s[r][j] = (f16)0;
      }
    }
  };
  if constexpr (LF) load_w();
  // ---- input: load, optional rmsnorm, quantise to int8 per 32-block
  i32 xq[J][8];
  f32 xd[J];
  {
    f32 v[J][32];
    f32 ss = 0;
#pragma unroll
    for (u32 j = 0; j < J; j++) {
      const u32 b = l + 32 * j;
#pragma unroll
      for (u32 i = 0; i < 32; i += 4) {
        f32x4 t = {0, 0, 0, 0};
        if (b < NB) {
          if constexpr (SWIN) {   // x holds interleaved (gate, up) pairs: input = silu(gate) * up
            const f32x4 p0 = *(const f32x4 *)(x + 2 * (b * 32 + i)), p1 = *(const f32x4 *)(x + 2 * (b * 32 + i) + 4);
            t = (f32x4){silu(p0.x) * p0.y, silu(p0.z) * p0.w, silu(p1.x) * p1.y, silu(p1.z) * p1.w};
          } else {
            t = *(const f32x4 *)(x + b * 32 + i);
          }
        }
        v[j][i] = t.x; v[j][i + 1] = t.y; v[j][i + 2] = t.z; v[j][i + 3] = t.w;
        ss += t.x * t.x + t.y * t.y + t.z * t.z + t.w * t.w;
      }
    }
    if constexpr (NORM) {
      const f32 r = rsqrt_(wave_sum(ss) * (1.0f / K) + Q35_EPS);
#pragma unroll
      for (u32 j = 0; j < J; j++) {
        const u32 b = l + 32 * j;
#pragma unroll
        for (u32 i = 0; i < 32; i += 4) {
          f32x4 w = (b < NB) ? *(const f32x4 *)(nw + b * 32 + i) : (f32x4){0, 0, 0, 0};
          v[j][i] *= r * w.x; v[j][i + 1] *= r * w.y; v[j][i + 2] *= r * w.z; v[j][i + 3] *= r * w.w;
        }
      }
    }
#pragma unroll
    for (u32 j = 0; j < J; j++) {
      f32 amax = 0;
#pragma unroll
      for (u32 i = 0; i < 32; i++) amax = __builtin_fmaxf(amax, __builtin_fabsf(v[j][i]));
      const f32 d = amax * (1.0f / 127.0f), id = d > 0 ? 1.0f / d : 0.0f;
      xd[j] = d;
#pragma unroll
      for (u32 i = 0; i < 8; i++) {
        i32 p = 0;
#pragma unroll
        for (u32 k = 0; k < 4; k++) p |= ((i32)__builtin_rintf(v[j][i * 4 + k] * id) & 0xff) << (8 * k);
        xq[j][i] = p;
      }
    }
  }

  if constexpr (!LF) load_w();
  f32 acc[R];
#pragma unroll
  for (u32 r = 0; r < R; r++) {
    f32 a = 0;
#pragma unroll
    for (u32 j = 0; j < J; j++) {
      i32 t = 0;
      t = dot4(w[r][j][0].x, xq[j][0], t); t = dot4(w[r][j][0].y, xq[j][1], t);
      t = dot4(w[r][j][0].z, xq[j][2], t); t = dot4(w[r][j][0].w, xq[j][3], t);
      t = dot4(w[r][j][1].x, xq[j][4], t); t = dot4(w[r][j][1].y, xq[j][5], t);
      t = dot4(w[r][j][1].z, xq[j][6], t); t = dot4(w[r][j][1].w, xq[j][7], t);
      a += (f32)t * ((f32)s[r][j] * xd[j]);
    }
    acc[r] = wave_sum(a);
  }

  if (l != 0) return;
  if constexpr (MODE == MV_STORE) {
#pragma unroll
    for (u32 r = 0; r < R; r++) if (r0 + r < N) y[r0 + r] = acc[r];
  } else if constexpr (MODE == MV_ADD) {
#pragma unroll
    for (u32 r = 0; r < R; r++) if (r0 + r < N) y[r0 + r] += acc[r];
  } else if constexpr (MODE == MV_SWIGLU) {   // rows interleaved: 2i = gate, 2i+1 = up
#pragma unroll
    for (u32 r = 0; r < R; r += 2) if (r0 + r < N) y[(r0 + r) / 2] = silu(acc[r]) * acc[r + 1];
  } else {                                     // logits + per-wave argmax partial
    u64 best = 0;
#pragma unroll
    for (u32 r = 0; r < R; r++) {
      const u32 row = r0 + r;
      if (row >= N) continue;
      y[row] = acc[r];
      u32 u = __builtin_bit_cast(u32, acc[r]);
      u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
      const u64 key = ((u64)u << 32) | (0xffffffffu - row);
      best = key > best ? key : best;
    }
    part[wave] = best;
  }
}

HD_KERNEL HD_BLOCK(256) void mv_gdn_in(const i8 *qs, const f16 *sc, const f32 *x, const f32 *nw, f32 *y) {
  matvec<1024, 1, true, MV_STORE>(qs, sc, x, nw, y, Q35_GIN, nullptr);
}
HD_KERNEL HD_BLOCK(256) void mv_attn_in(const i8 *qs, const f16 *sc, const f32 *x, const f32 *nw, f32 *y) {
  matvec<1024, 1, true, MV_STORE>(qs, sc, x, nw, y, Q35_AIN, nullptr);
}
HD_KERNEL HD_BLOCK(256) void mv_out_add(const i8 *qs, const f16 *sc, const f32 *x, f32 *y) {   // ssm_out / attn_output
  matvec<2048, 1, false, MV_ADD>(qs, sc, x, nullptr, y, Q35_D, nullptr);
}
HD_KERNEL HD_BLOCK(256) void mv_gate_up(const i8 *qs, const f16 *sc, const f32 *x, const f32 *nw, f32 *y) {
  matvec<1024, 1, true, MV_STORE>(qs, sc, x, nw, y, 2 * Q35_FF, nullptr);  // interleaved gate/up
}
HD_KERNEL HD_BLOCK(256) void mv_down_add(const i8 *qs, const f16 *sc, const f32 *x, f32 *y) {
  matvec<3584, 1, false, MV_ADD, false, true>(qs, sc, x, nullptr, y, Q35_D, nullptr);  // swiglu fused on input
}
HD_KERNEL HD_BLOCK(256) void mv_lm_head(const i8 *qs, const f16 *sc, const f32 *x, const f32 *nw, f32 *y,
                                        const q35_step *st, u64 *part) {
  if (st->pos + 1 < st->n_prompt) return;  // still consuming the prompt: logits not needed
  matvec<1024, 2, true, MV_ARGMAX>(qs, sc, x, nw, y, Q35_V, part);
}

// ------------------------------------------------------------------ embedding (reads the repacked tied lm-head)
HD_KERNEL HD_BLOCK(256) void embed(const i8 *qs, const f16 *sc, const q35_step *st, f32 *x) {
  const u32 tok = st->token;
#pragma unroll
  for (u32 i = tid(); i < Q35_D; i += 256) x[i] = (f32)qs[(u64)tok * Q35_D + i] * (f32)sc[(u64)tok * (Q35_D / 32) + i / 32];
}

// ------------------------------------------------------------------ gated delta net step (one workgroup per head)
// gin: qkv[6144] | z[2048] | beta[16] | alpha[16]. conv state: [3][6144]. S: [16][128 i][128 j].
// 256 threads: column j = t/2, lane pair splits the 128 rows of S into two halves of 64 (kept in registers).
HD_KERNEL HD_BLOCK(256) void gdn_step(const f32 *HD_RESTRICT gin, const f32 *HD_RESTRICT conv_w, f32 *HD_RESTRICT conv_s,
                                      const f32 *HD_RESTRICT dt_bias, const f32 *HD_RESTRICT ssm_a,
                                      const f32 *HD_RESTRICT ssm_norm, f32 *HD_RESTRICT S, f32 *HD_RESTRICT o) {
  HD_SHARED f32 red[8];
  HD_SHARED f32 qs_[Q35_GHD], ks_[Q35_GHD], vs_[Q35_GHD];
  const u32 h = bid(), t = tid();

  // conv + silu: threads 0..127 handle q,k,v channel t of this head
  f32 q = 0, k = 0;
  if (t < Q35_GHD) {
    f32 r3[3];
#pragma unroll
    for (u32 c3 = 0; c3 < 3; c3++) {
      const u32 c = c3 * Q35_GKD + h * Q35_GHD + t;
      const f32x4 w = *(const f32x4 *)(conv_w + c * 4);
      const f32 s0 = conv_s[c], s1 = conv_s[Q35_GQKV + c], s2 = conv_s[2 * Q35_GQKV + c], xin = gin[c];
      conv_s[c] = s1; conv_s[Q35_GQKV + c] = s2; conv_s[2 * Q35_GQKV + c] = xin;
      r3[c3] = silu(w.x * s0 + w.y * s1 + w.z * s2 + w.w * xin);
    }
    q = r3[0]; k = r3[1]; vs_[t] = r3[2];
  }
  q *= rsqrt_(block_sum<8>(q * q, red) + Q35_EPS);
  k *= rsqrt_(block_sum<8>(k * k, red) + Q35_EPS);
  if (t < Q35_GHD) { qs_[t] = q; ks_[t] = k; }
  sync();

  const f32 a = gin[Q35_GQKV + Q35_GZ + Q35_GH + h] + dt_bias[h];
  const f32 sp = a > 20.0f ? a : __builtin_logf(1.0f + exp_(a));
  const f32 eg = exp_(sp * ssm_a[h]);
  const f32 beta = sigmoid(gin[Q35_GQKV + Q35_GZ + h]);

  const u32 j = t >> 1, i0 = (t & 1) * 64;
  f32 *Sh = S + (u64)h * Q35_GHD * Q35_GHD + (u64)i0 * Q35_GHD + j;
  f32 st[64];
  f32 kv = 0;
#pragma unroll
  for (u32 i = 0; i < 64; i++) { st[i] = Sh[i * Q35_GHD] * eg; kv += st[i] * ks_[i0 + i]; }
  kv += shfl_xor(kv, 1);
  const f32 delta = (vs_[j] - kv) * beta;
  f32 out = 0;
#pragma unroll
  for (u32 i = 0; i < 64; i++) { st[i] += ks_[i0 + i] * delta; out += st[i] * qs_[i0 + i]; Sh[i * Q35_GHD] = st[i]; }
  out += shfl_xor(out, 1);
  out *= 0.08838834764831845f;  // 1/sqrt(128)

  // gated rmsnorm over the head (each column counted twice -> divide by 256)
  const f32 r = rsqrt_(block_sum<8>(out * out, red) * (1.0f / (2 * Q35_GHD)) + Q35_EPS);
  if ((t & 1) == 0) o[h * Q35_GHD + j] = out * r * ssm_norm[j] * silu(gin[Q35_GQKV + h * Q35_GHD + j]);
}

// ------------------------------------------------------------------ attention
// ain: per q head [256 q | 256 gate] x8, then k[2][256], v[2][256]. 10 workgroups: 8 q heads, 2 kv heads.
HD_KERNEL HD_BLOCK(256) void attn_prep(const f32 *HD_RESTRICT ain, const f32 *HD_RESTRICT qn, const f32 *HD_RESTRICT kn,
                                       const q35_step *st, f32 *HD_RESTRICT qr, f16 *HD_RESTRICT kc, f16 *HD_RESTRICT vc) {
  HD_SHARED f32 red[8];
  HD_SHARED f32 buf[Q35_AHD];
  const u32 h = bid(), t = tid(), pos = st->pos;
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
  if (isq) {
    qr[h * Q35_AHD + t] = x;
  } else {
    const u64 off = ((u64)pos * Q35_AKV + g) * Q35_AHD + t;
    kc[off] = (f16)x;
    vc[off] = (f16)ain[4096 + 512 + g * Q35_AHD + t];
  }
}

HD_KERNEL HD_BLOCK(256) void attn_decode(const f32 *HD_RESTRICT qr, const f32 *HD_RESTRICT ain, const f16 *HD_RESTRICT kc,
                                         const f16 *HD_RESTRICT vc, const q35_step *st, f32 *HD_RESTRICT o) {
  HD_SHARED f32 red[8];
  HD_SHARED f32 q[Q35_AHD];
  HD_SHARED f32 sc[Q35_MAXCTX];
  const u32 h = bid(), t = tid(), g = h / (Q35_AQ / Q35_AKV), n = st->pos + 1;
  q[t] = qr[h * Q35_AHD + t];
  sync();
  f32 mx = -3.0e38f;
  for (u32 p = t; p < n; p += 256) {
    const f16 *kp = kc + ((u64)p * Q35_AKV + g) * Q35_AHD;
    f32 d = 0;
#pragma unroll 2
    for (u32 i = 0; i < Q35_AHD; i += 8) {
      typedef f16 f16x8 __attribute__((ext_vector_type(8)));
      const f16x8 kk = *(const f16x8 *)(kp + i);
#pragma unroll
      for (u32 e = 0; e < 8; e++) d += (f32)kk[e] * q[i + e];
    }
    d *= 0.0625f;  // 1/sqrt(256)
    sc[p] = d;
    mx = __builtin_fmaxf(mx, d);
  }
  mx = block_max<8>(mx, red);
  f32 sum = 0;
  for (u32 p = t; p < n; p += 256) { const f32 e = exp_(sc[p] - mx); sc[p] = e; sum += e; }
  sum = block_sum<8>(sum, red);
  f32 acc = 0;
#pragma unroll 4
  for (u32 p = 0; p < n; p++) acc += sc[p] * (f32)vc[((u64)p * Q35_AKV + g) * Q35_AHD + t];
  o[h * Q35_AHD + t] = acc / sum * sigmoid(ain[h * 512 + Q35_AHD + t]);
}

// ------------------------------------------------------------------ next token: argmax / temperature+min-p sampling, advance
HD_DEV u64 shfl_xor64(u64 v, u32 m) {
  const i32 a = (i32)((lane() ^ m) << 2);
  return ((u64)(u32)__builtin_amdgcn_ds_bpermute(a, (i32)(v >> 32)) << 32) | (u32)__builtin_amdgcn_ds_bpermute(a, (i32)(u32)v);
}
template <u32 NW> HD_DEV u64 block_max64(u64 v, u64 *red) {
  for (u32 o = 16; o; o >>= 1) { const u64 w = shfl_xor64(v, o); v = w > v ? w : v; }
  if (lane() == 0) red[tid() / 32] = v;
  sync();
  u64 b = red[0];
  for (u32 i = 1; i < NW; i++) b = red[i] > b ? red[i] : b;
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

HD_KERNEL HD_BLOCK(1024) void reduce_max(q35_step *st, const u64 *HD_RESTRICT part, u32 nparts) {
  HD_SHARED u64 red[32];
  if (st->pos + 1 < st->n_prompt) return;
  u64 best = 0;
  for (u32 i = tid(); i < nparts; i += 1024) { const u64 v = part[i]; best = v > best ? v : best; }
  best = block_max64<32>(best, red);
  if (tid() == 0) { st->amax = 0xffffffffu - (u32)best; st->lmax = funkey((u32)(best >> 32)); }
}

#define SAMPLE_BLOCKS ((Q35_V + 1023) / 1024)
HD_KERNEL HD_BLOCK(256) void sample(const f32 *HD_RESTRICT logits, const q35_step *st, u64 *HD_RESTRICT part) {
  HD_SHARED u64 red[8];
  if (st->pos + 1 < st->n_prompt || st->temp <= 0.0f) return;
  const f32 it = 1.0f / st->temp, cut = st->lmax + st->temp * __builtin_logf(st->min_p > 0 ? st->min_p : 1e-30f);
  const u32 seed = st->seed, pos = st->pos;
  u64 best = 0;
  for (u32 e = 0; e < 4; e++) {
    const u32 i = bid() * 1024 + e * 256 + tid();
    if (i >= Q35_V) break;
    const f32 l = logits[i];
    if (l < cut) continue;
    const f32 u = ((f32)(hash3(seed, pos, i) >> 8) + 0.5f) * (1.0f / 16777216.0f);
    const f32 score = l * it - __builtin_logf(-__builtin_logf(u));    // Gumbel-max == sampling from softmax(l/T)
    const u64 key = ((u64)fkey(score) << 32) | (0xffffffffu - i);
    best = key > best ? key : best;
  }
  best = block_max64<8>(best, red);
  if (tid() == 0) part[bid()] = best;
}

HD_KERNEL HD_BLOCK(256) void finalize(q35_step *st, const u64 *HD_RESTRICT part) {
  HD_SHARED u64 red[8];
  const u32 pos = st->pos;
  const bool forced = pos + 1 < st->n_prompt, greedy = st->temp <= 0.0f;
  u64 best = 0;
  if (!forced && !greedy)
    for (u32 i = tid(); i < SAMPLE_BLOCKS; i += 256) { const u64 v = part[i]; best = v > best ? v : best; }
  best = block_max64<8>(best, red);
  if (tid() == 0) {
    u32 next;
    if (forced) next = st->prompt[pos + 1];
    else {
      next = greedy ? st->amax : 0xffffffffu - (u32)best;
      st->out[st->n_done] = next;
      st->n_done = st->n_done + 1;
    }
    st->token = next;
    st->pos = pos + 1;
  }
}

// ------------------------------------------------------------------ tuning variants (benchmark only)
#define MVB(K, R, LF) \
  HD_KERNEL HD_BLOCK(256) void mvb_##K##_##R##_##LF(const i8 *qs, const f16 *sc, const f32 *x, const f32 *nw, f32 *y, u32 n) { \
    matvec<K, R, (K == 1024), MV_STORE, LF>(qs, sc, x, nw, y, n, nullptr); }
#define MVB4(K) MVB(K, 1, 0) MVB(K, 2, 0) MVB(K, 4, 0) MVB(K, 8, 0) MVB(K, 1, 1) MVB(K, 2, 1) MVB(K, 4, 1) MVB(K, 8, 1)
MVB4(1024)
MVB(2048, 1, 0) MVB(2048, 2, 0) MVB(2048, 4, 0) MVB(2048, 1, 1) MVB(2048, 2, 1) MVB(2048, 4, 1)
MVB(3584, 1, 0) MVB(3584, 2, 0) MVB(3584, 1, 1) MVB(3584, 2, 1)
