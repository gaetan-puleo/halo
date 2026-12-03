// Inkling-2-Mini (inkling2_loop) engine on halo (Strix Halo only). v1: correctness-first decode.
//   ink <model.gguf> <ink.hsaco> <n_gen> <tok0> <tok1> ...      greedy-generate from token ids
#define _GNU_SOURCE
#include "halo.h"
#include "ink.h"
#include "llama.h"
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <math.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + t.tv_nsec * 1e-9; }
#define DIE(...) do { fprintf(stderr, "ink: " __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

// ============================================================ GGUF
enum { GG_F32 = 0, GG_BF16 = 30, GG_NVFP4 = 40 };
typedef struct { const char *name; uint32_t nlen, type; uint64_t ne[4]; uint64_t off; } gtensor;
typedef struct { const uint8_t *base; size_t size, data_off; gtensor *t; uint64_t nt; char arch[32]; } gguf;

static const uint8_t *gp;
static uint64_t rd64(void) { uint64_t v; memcpy(&v, gp, 8); gp += 8; return v; }
static uint32_t rd32(void) { uint32_t v; memcpy(&v, gp, 4); gp += 4; return v; }
static void skip_val(uint32_t ty) {
  static const int sz[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
  if (ty == 8) { uint64_t n = rd64(); gp += n; }
  else if (ty == 9) { uint32_t et = rd32(); uint64_t n = rd64(); for (uint64_t i = 0; i < n; i++) skip_val(et); }
  else gp += sz[ty];
}
static void gguf_open(gguf *g, const char *path) {
  int fd = open(path, O_RDONLY); if (fd < 0) DIE("open %s", path);
  struct stat st; fstat(fd, &st); g->size = (size_t)st.st_size;
  g->base = mmap(NULL, g->size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
  if (g->base == MAP_FAILED || memcmp(g->base, "GGUF", 4)) DIE("not a gguf");
  gp = g->base + 8;
  g->nt = rd64(); uint64_t nkv = rd64();
  uint64_t align = 32;
  for (uint64_t i = 0; i < nkv; i++) {
    uint64_t kl = rd64(); const char *k = (const char *)gp; gp += kl;
    uint32_t ty = rd32();
    if (ty == 8 && kl == 20 && !memcmp(k, "general.architecture", 20)) {
      uint64_t n = rd64(); snprintf(g->arch, sizeof g->arch, "%.*s", (int)n, gp); gp += n;
    } else if (ty == 4 && kl == 17 && !memcmp(k, "general.alignment", 17)) align = rd32();
    else skip_val(ty);
  }
  g->t = calloc(g->nt, sizeof *g->t);
  for (uint64_t i = 0; i < g->nt; i++) {
    gtensor *t = &g->t[i];
    uint64_t nl = rd64(); t->name = (const char *)gp; t->nlen = (uint32_t)nl; gp += nl;
    uint32_t nd = rd32(); t->ne[1] = t->ne[2] = t->ne[3] = 1;
    for (uint32_t d = 0; d < nd; d++) t->ne[d] = rd64();
    t->type = rd32();
    t->off = rd64();
  }
  size_t off = (size_t)(gp - g->base); g->data_off = (off + align - 1) / align * align;
  if (strcmp(g->arch, "inkling2_loop")) DIE("arch '%s' is not inkling2_loop", g->arch);
}
static const gtensor *gt(gguf *g, const char *fmt, ...) {
  char name[128]; va_list ap; va_start(ap, fmt); vsnprintf(name, sizeof name, fmt, ap); va_end(ap);
  size_t n = strlen(name);
  for (uint64_t i = 0; i < g->nt; i++) if (g->t[i].nlen == n && !memcmp(g->t[i].name, name, n)) return &g->t[i];
  DIE("missing tensor %s", name);
}

// ============================================================ device memory
static hd_dev *dev; static hd_code *g_code;
static hd_queue *q;
static hd_buf arena; static size_t arena_off;
static uint8_t *wbase;   // model data section copied into the arena
static gguf G;
static void *dalloc(size_t n) {
  arena_off = (arena_off + 255) & ~(size_t)255;
  if (arena_off + n > arena.size) DIE("arena overflow");
  void *p = (uint8_t *)arena.ptr + arena_off; arena_off += n; return p;
}
static const void *W(int type, uint64_t n0, uint64_t n1, uint64_t n2, const char *fmt, ...) {
  char name[128]; va_list ap; va_start(ap, fmt); vsnprintf(name, sizeof name, fmt, ap); va_end(ap);
  const gtensor *t = gt(&G, "%s", name);
  if ((type >= 0 && t->type != (uint32_t)type) || t->ne[0] != n0 || t->ne[1] != n1 || t->ne[2] != n2)
    DIE("%s: type %u dims %lu x %lu x %lu (want %d %lu x %lu x %lu)", name, t->type, (unsigned long)t->ne[0], (unsigned long)t->ne[1],
        (unsigned long)t->ne[2], type, (unsigned long)n0, (unsigned long)n1, (unsigned long)n2);
  return wbase + t->off;
}

typedef struct { uint8_t *P; uint32_t *rb; uint8_t *ovf; } pk12;   // lossless 12-bit packed BF16 matrix (see ink.hip)
typedef struct {
  pk12 pq, pkk, pv, po, pgate, prel, pgu, pdn;
  const float *attn_norm, *q_norm, *k_norm, *v_norm, *ffn_norm, *attn_res_q, *ffn_res_q;
  const uint16_t *wq, *wk, *wv, *wo, *wgate, *wrel, *wsink, *kconvp, *vconvp;
  const float *qclip, *relclip, *relbias, *kconv, *vconv, *aconv, *fconv;
  const float *gate_inp, *probs_b, *gu_s, *dn_s; const uint16_t *gate16;   // gate16: bf16 copy of gate_inp when exact
  const void *gu, *dn; int exp_bf16;
  const float *msg_q; const uint16_t *cdown[4], *cgain[4], *cforget[4];   // loop core only
} layer;
static layer L[INK_NPHYS];
static const uint16_t *tok_embd, *lm_head;
static const float *tok_norm, *out_norm, *out_res_q;

// per cache slot state
static _Float16 *kc[INK_NSLOT], *vc[INK_NSLOT];
// sliding-window slots keep a ring of INK_SWR positions (window 1024 + one prefill chunk), full slots INK_MAXCTX
static uint32_t swr = 4096, sctx = INK_MAXCTX;   // ring size (power of 2 >= 1024 + prefill chunk), full-slot rows
static inline uint32_t ring_msk(uint32_t il) { return ink_is_swa(il) ? swr - 1 : 0; }
static float *cs[INK_NSLOT];

static void load_model(void) {
  tok_embd = W(GG_BF16, INK_D, INK_V, 1, "token_embd.weight");
  tok_norm = W(GG_F32, INK_D, 1, 1, "token_embd_norm.weight");
  lm_head = W(GG_BF16, INK_D, INK_V, 1, "output.weight");
  out_norm = W(GG_F32, INK_D, 1, 1, "output_norm.weight");
  out_res_q = W(GG_F32, INK_D, 1, 1, "output_res_query.weight");
  for (uint32_t l = 0; l < INK_NPHYS; l++) {
    layer *y = &L[l];
    const int full = !ink_is_swa(l);
    y->wq = W(GG_BF16, INK_D, INK_QD, 1, "blk.%u.attn_q.weight", l);
    y->wk = W(GG_BF16, INK_D, INK_KVD, 1, "blk.%u.attn_k.weight", l);
    y->wv = W(GG_BF16, INK_D, INK_KVD, 1, "blk.%u.attn_v.weight", l);
    y->wo = W(GG_BF16, INK_QD, INK_D, 1, "blk.%u.attn_output.weight", l);
    y->wgate = W(GG_BF16, INK_D, INK_QD, 1, "blk.%u.attn_gate.weight", l);
    y->wrel = W(GG_BF16, INK_D, INK_NREL * INK_NH, 1, "blk.%u.attn_rel.weight", l);
    y->wsink = W(GG_BF16, INK_D, INK_NH, 1, "blk.%u.attn_sink_proj.weight", l);
    y->qclip = W(GG_F32, INK_HD, INK_NH, 1, "blk.%u.attn_q_clip.weight", l);
    y->relclip = W(GG_F32, INK_NREL, INK_NH, 1, "blk.%u.attn_rel_clip.weight", l);
    y->relbias = W(GG_F32, INK_NREL, INK_EXT, 1, "blk.%u.attn_rel_bias.weight", l);
    y->kconv = W(GG_F32, INK_NCONV, INK_KVD, 1, "blk.%u.attn_k_conv.weight", l);
    y->vconv = W(GG_F32, INK_NCONV, INK_KVD, 1, "blk.%u.attn_v_conv.weight", l);
    y->aconv = W(GG_F32, INK_NCONV, INK_D, 1, "blk.%u.attn_post_conv.weight", l);
    y->fconv = W(GG_F32, INK_NCONV, INK_D, 1, "blk.%u.ffn_post_conv.weight", l);
    if (full) {
      y->q_norm = W(GG_F32, INK_D, 1, 1, "blk.%u.attn_q_inp_norm.weight", l);
      y->k_norm = W(GG_F32, INK_D, 1, 1, "blk.%u.attn_k_inp_norm.weight", l);
      y->v_norm = W(GG_F32, INK_D, 1, 1, "blk.%u.attn_v_inp_norm.weight", l);
      y->kconvp = W(GG_BF16, INK_D, INK_NCONV * INK_NKV, 1, "blk.%u.attn_k_conv_proj.weight", l);
      y->vconvp = W(GG_BF16, INK_D, INK_NCONV * INK_NKV, 1, "blk.%u.attn_v_conv_proj.weight", l);
    } else {
      y->attn_norm = W(GG_F32, INK_D, 1, 1, "blk.%u.attn_norm.weight", l);
    }
    if (l > 0) y->attn_res_q = W(GG_F32, INK_D, full ? 3 : 1, 1, "blk.%u.attn_res_query.weight", l);
    y->ffn_res_q = W(GG_F32, INK_D, 1, 1, "blk.%u.ffn_res_query.weight", l);
    y->ffn_norm = W(GG_F32, INK_D, 1, 1, "blk.%u.ffn_norm.weight", l);
    y->gate_inp = W(GG_F32, INK_D, INK_NE, 1, "blk.%u.ffn_gate_inp.weight", l);
    y->probs_b = W(GG_F32, INK_NE, 1, 1, "blk.%u.exp_probs_b.bias", l);
    const gtensor *gu = gt(&G, "blk.%u.ffn_gate_up_exps.weight", l);
    y->exp_bf16 = gu->type == GG_BF16;
    if (!y->exp_bf16 && gu->type != GG_NVFP4) DIE("layer %u experts: unsupported type %u", l, gu->type);
    y->gu = W(gu->type, INK_D, 2 * INK_FF, INK_NE, "blk.%u.ffn_gate_up_exps.weight", l);
    y->dn = W(gu->type, INK_FF, INK_D, INK_NE, "blk.%u.ffn_down_exps.weight", l);
    if (!y->exp_bf16) {
      y->gu_s = W(GG_F32, INK_NE, 1, 1, "blk.%u.ffn_gate_up_exps.scale", l);
      y->dn_s = W(GG_F32, INK_NE, 1, 1, "blk.%u.ffn_down_exps.scale", l);
    }
    if (l >= INK_LS && l < INK_LE) {
      static const char *cn[4] = { "q", "k", "v", "ffn" };
      y->msg_q = W(GG_F32, INK_D, 4, 1, "blk.%u.loop_msg_query.weight", l);
      for (int c = 0; c < 4; c++) {
        y->cdown[c] = W(GG_BF16, 2 * INK_D, INK_RANK, 1, "blk.%u.loop_%s_ctrl_down.weight", l, cn[c]);
        y->cgain[c] = W(GG_BF16, INK_RANK, INK_D, 1, "blk.%u.loop_%s_ctrl_gain.weight", l, cn[c]);
        y->cforget[c] = W(GG_BF16, INK_RANK, INK_D, 1, "blk.%u.loop_%s_ctrl_forget.weight", l, cn[c]);
      }
    }
  }
}

// ============================================================ kernels
static hd_kernel k_embed, k_rmsnorm, k_mix, k_control, k_mv_bf16, k_mv_f32, k_conv, k_prep, k_attn, k_gate, k_add,
                 k_router, k_q8, k_mv_nvfp4, k_mv_bf16x, k_situ, k_combine, k_argmax, k_ctl_h, k_ctl_o, k_head_q, k_head_s1, k_head_t1, k_head_s2, k_head_t, k_head_x, k_mv_p12, k_mv_p12x, k_xperm,
                 k_embed_b, k_rmsnorm_b, k_mix_b, k_control_b, k_gemm_bf16, k_mv_f32_b, k_conv_b, k_prep_b, k_attn_b, k_gate_b,
                 k_router_b, k_moe_sort, k_moe_nvfp4_b, k_moe_bf16_b, k_situ_b, k_combine_b, k_moe_tiles, k_moe_mm_nv, k_moe_mm_bf, k_fa_b, k_moe_mm_nv16, k_moe_mm_bf16, k_f2bf_b, k_gemm_bb, k_ctl_h_b, k_ctl_o_b, k_attn_g, k_gemm_as, k_conv_p, k_router_mm, k_sort_count, k_sort_scan, k_sort_scatter, k_ctl_o_t, k_moe_gu_nv, k_moe_gu_nv16, k_rmsnorm_bb, k_prep_m, k_attn_m, k_attn_mg, k_argmax_m, k_cand_m, k_gemm_sk16, k_gemm_sk32, k_gemm_sk64, k_gemm_skp16, k_gemm_skp32, k_gemm_skp64, k_situ_q8, k_comb_conv, k_attn_m3s, k_attn_m3f, k_fa_d, k_tab_d, k_q2h, k_moe_dn_as, k_moe_gu_as, k_mixn, k_touch, k_prep2, k_mv_h16, k_mix1, k_rmsn;
static hd_kernel k_moex[8][2], k_moe_gu_as16, k_moe_dn_as16; static int n_moex, moex16[8];
// INK_PROF: per-kernel GPU time (timestamp after every dispatch)
static uint64_t *prof_ts; static const char *prof_nm[65536]; static int prof_n = -1; static uint8_t prof_end[65536];   // prof_end: a barrier follows
// GB()..GE(): the dispatches in between are independent (no barrier between them, they overlap on the GPU)
static int grp;
static void GB(void) { grp = 1; }
static void GE(void) { grp = 0; hd_barrier(q); if (prof_n > 0) { prof_end[prof_n - 1] = 1; hd_timestamp(q, &prof_ts[prof_n]); } }   // re-stamped after the barrier: the group's own time
static int d_only;   // timing experiments (INK_ONLY): 1 = only the weight-streaming matvecs, 2 = everything else, 3 = neither + no head
static void D(hd_kernel *k, uint32_t gx, uint32_t gy, uint32_t blk, const void *a, uint32_t n) {
  if (d_only) {
    const int st = k == &k_mv_p12 || k == &k_mv_nvfp4 || k == &k_mv_p12x, hd = !strncmp(k->name, "k_head", 6) || k == &k_argmax;
    if (hd || (d_only == 1 && !st) || (d_only == 2 && st)) return;
  }
  static int strict = -1; if (strict < 0) strict = getenv("INK_PROF") && atoi(getenv("INK_PROF")) == 2;   // INK_PROF=2: a barrier after every dispatch (exact attribution, no overlap)
  hd_dispatch(q, k, a, n, gx, gy, 1, blk, 1, 1);
  if (!grp || strict) hd_barrier(q);
  if (prof_n >= 0 && prof_n < 65535) { prof_nm[prof_n] = k->name; prof_end[prof_n] = !grp || strict; hd_timestamp(q, &prof_ts[++prof_n]); }
}
static void prof_report(void) {
  if (getenv("INK_PROFG")) {   // per group of dispatches (between two barriers): the real time of each step of the chain
    static char gn[256][160]; double gt[256]; int gc[256], ng = 0; char cur[160] = ""; double t0 = 0, all = 0; int nd = 0;
    for (int i = 0; i < prof_n; i++) {
      const double us = (prof_ts[i + 1] - prof_ts[i]) / hd_gpu_ticks_per_us(); t0 += us; all += us;
      if (!strstr(cur, prof_nm[i]) && strlen(cur) + strlen(prof_nm[i]) + 10 < sizeof cur) { if (*cur) strcat(cur, "+"); strcat(cur, prof_nm[i]); }
      nd++;
      if (!prof_end[i] && i + 1 < prof_n) continue;
      { const size_t L_ = strlen(cur); snprintf(cur + L_, sizeof cur - L_, " [%d]", nd); nd = 0; }
      int j; for (j = 0; j < ng; j++) if (!strcmp(gn[j], cur)) break;
      if (j == ng && ng < 256) { strcpy(gn[ng], cur); gt[ng] = 0; gc[ng] = 0; ng++; }
      if (j < 256) { gt[j] += t0; gc[j]++; }
      cur[0] = 0; t0 = 0;
    }
    for (int a = 0; a < ng; a++) { int b = a; for (int c = a + 1; c < ng; c++) if (gt[c] > gt[b]) b = c;
      char tn[160]; strcpy(tn, gn[a]); strcpy(gn[a], gn[b]); strcpy(gn[b], tn); double x = gt[a]; gt[a] = gt[b]; gt[b] = x; int c2 = gc[a]; gc[a] = gc[b]; gc[b] = c2;
      fprintf(stderr, "  x%-4d %9.1f us (%5.2f each) %s\n", gc[a], gt[a], gt[a] / gc[a], gn[a]); }
    fprintf(stderr, "  total %.1f ms\n", all / 1000);
    return;
  }
  const char *nm[64]; double tt[64]; int cnt[64], nn = 0; double tot = 0;
  for (int i = 0; i < prof_n; i++) {
    const double us = (prof_ts[i + 1] - prof_ts[i]) / hd_gpu_ticks_per_us();
    int j; for (j = 0; j < nn; j++) if (!strcmp(nm[j], prof_nm[i])) break;
    if (j == nn) { nm[nn] = prof_nm[i]; tt[nn] = 0; cnt[nn] = 0; nn++; }
    tt[j] += us; cnt[j]++; tot += us;
  }
  if (getenv("INK_PROFK")) {   // per-call times of one kernel
    for (int i = 0; i < prof_n; i++) if (!strcmp(prof_nm[i], getenv("INK_PROFK"))) fprintf(stderr, "%.1f ", (prof_ts[i + 1] - prof_ts[i]) / hd_gpu_ticks_per_us());
    fprintf(stderr, "\n");
  }
  for (int a = 0; a < nn; a++) for (int b = a + 1; b < nn; b++) if (tt[b] > tt[a]) {
    double x = tt[a]; tt[a] = tt[b]; tt[b] = x; int c = cnt[a]; cnt[a] = cnt[b]; cnt[b] = c; const char *s2 = nm[a]; nm[a] = nm[b]; nm[b] = s2; }
  for (int a = 0; a < nn; a++) fprintf(stderr, "  %-16s x%-5d %9.1f us %5.1f%%\n", nm[a], cnt[a], tt[a], 100 * tt[a] / tot);
  fprintf(stderr, "  total %.1f ms\n", tot / 1000);
}

// ---- scratch
static float *xcur[INK_NSLOT + 2];   // layer-visit outputs (+ embedding)
static float *mixb, *inb[3], *nb[3], *Qb, *Kp, *Vp, *Kb, *Vb, *Rb, *Sb, *Gb, *dynk, *dynv, *qo, *table, *ob, *ab, *ffi, *mb, *mn;
static float *rlog, *ew, *gub, *actb, *dnb, *moe, *msgs, *logits;
static uint32_t *sel, *outtok;
static int8_t *xq; static float *xd, *xpb, *attn_s;

// pack rows x K BF16 into 12-bit groups. strided = 0: groups of 8 contiguous weights (k_mv_p12);
// strided = 1: group (j, l) = weights l + 32 (8 j + m) (k_mv_p12x).
static pk12 pack12(const uint16_t *w, size_t rows, size_t K, int strided) {
  const size_t per = K / 32, G = strided ? 32 * ((per + 7) / 8) : K / 8, rowb = G * 12;
  pk12 p; p.P = dalloc(rows * rowb + 64); p.rb = dalloc(rows * 4);
  const size_t cap = rows * G / 48 + 4096;
  p.ovf = dalloc(cap * 16);
  size_t novf = 0;
  #pragma omp parallel for schedule(static)
  for (size_t r = 0; r < rows; r++) {
    const uint16_t *row = w + r * K;
    int rmax = 16;
    for (size_t k = 0; k < K; k++) { const int e = (row[k] >> 7) & 0xff; if (e > rmax) rmax = e; }
    const int lo = rmax - 15;
    p.rb[r] = (uint32_t)lo << 23;
    uint8_t *out = p.P + r * rowb;
    for (size_t g = 0; g < G; g++) {
      uint16_t v[8]; uint32_t c[8]; int ok = 1;
      for (int m = 0; m < 8; m++) {
        const size_t k = strided ? (g % 32) + 32 * (8 * (g / 32) + (size_t)m) : g * 8 + (size_t)m;
        if (k >= K) { v[m] = 0; c[m] = 1u << 7; continue; }   // padding: any valid code, never read
        v[m] = row[k];
        const int e4 = (int)((v[m] >> 7) & 0xff) - lo;
        if (e4 < 1 || e4 > 15) ok = 0;
        c[m] = ((uint32_t)(v[m] >> 15) << 11) | ((uint32_t)(e4 & 15) << 7) | (v[m] & 0x7f);
      }
      uint32_t ww[3];
      if (ok) {
        ww[0] = c[0] | (c[1] << 12) | (c[2] << 24);
        ww[1] = (c[2] >> 8) | (c[3] << 4) | (c[4] << 16) | (c[5] << 28);
        ww[2] = (c[5] >> 4) | (c[6] << 8) | (c[7] << 20);
      } else {
        const size_t id = __atomic_fetch_add(&novf, 1, __ATOMIC_RELAXED);
        if (id >= cap) DIE("pack12: overflow area full");
        memcpy(p.ovf + id * 16, v, 16);
        ww[0] = 0; ww[1] = (uint32_t)id; ww[2] = 0;
      }
      memcpy(out + g * 12, ww, 12);
    }
  }
  return p;
}
static void mvp(const pk12 *p, const void *w, const float *x, float *y, uint32_t N, uint32_t K);
static void mv(const void *w, const float *x, float *y, uint32_t N, uint32_t K) {
  struct { const void *w; const float *x; float *y; uint32_t n, k; } a = { w, x, y, N, K };
  D(&k_mv_bf16, (N + 7) / 8, 1, 256, &a, sizeof a);
}
static void mvp(const pk12 *p, const void *w, const float *x, float *y, uint32_t N, uint32_t K) {
  if (!p->P) { mv(w, x, y, N, K); return; }
  struct { const uint8_t *P; const uint32_t *rb; const uint8_t *ovf; const float *x; float *y; uint32_t n, k; } a = { p->P, p->rb, p->ovf, x, y, N, K };
  D(&k_mv_p12, (N + 7) / 8, 1, 256, &a, sizeof a);
}
static void rms(const float *x, const float *w, float *y) {
  struct { const float *x, *w; float *y; } a = { x, w, y };
  static int old = -1; if (old < 0) old = getenv("INK_RMS_OLD") != NULL;
  D(old ? &k_rmsnorm : &k_rmsn, 1, 1, 256, &a, sizeof a);
}
// mix(blocks, cur, query): states [b_{n-1}, ..., b_0, cur]
static void mix(float *const *blocks, int nb_, const float *cur, const float *query, uint32_t nq, float *out) {
  struct { const float *s[7]; const float *query; float *out; uint32_t ns, nq; } a;
  memset(&a, 0, sizeof a);
  if (nb_ + 1 > 7) DIE("too many blocks");
  for (int i = 0; i < nb_; i++) a.s[i] = blocks[nb_ - 1 - i];
  a.s[nb_] = cur; a.query = query; a.out = out; a.ns = (uint32_t)nb_ + 1; a.nq = nq;
  D(&k_mix, 1, 1, 256, &a, sizeof a);
}
// cache warm-up of ranges a later one-workgroup kernel reads (see k_touch); queued with tq(), dispatched by tflush() inside
// the current group. INK_NOTOUCH disables it.
static struct { const uint8_t *p[16]; uint32_t end[16]; uint32_t *sink; uint32_t nt, nj; } tqa; static uint32_t tqn;
static uint32_t *tokb;
static void tflush(void);
static int warm = -1;
static void tq(const void *p, size_t bytes) {
  if (!p) return;
  if (tqn == 16) tflush();
  const uintptr_t a = (uintptr_t)p & ~(uintptr_t)63; const uint32_t lines = (uint32_t)(((uintptr_t)p + bytes + 63 - a) / 64);
  tqa.p[tqn] = (const uint8_t *)a; tqa.end[tqn] = (tqn ? tqa.end[tqn - 1] : 0) + lines; tqn++;
}
// the machine code of a kernel (pgm .. the next kernel of the code object), to warm it like data
static uint64_t kpgm[256]; static int nkpgm;
static void tqk(const hd_kernel *k) {
  static int on = -1; if (on < 0) on = getenv("INK_TK") ? atoi(getenv("INK_TK")) : 1;
  if (!on) return;
  uint64_t end = k->pgm + 65536;
  for (int i = 0; i < nkpgm; i++) if (kpgm[i] > k->pgm && kpgm[i] < end) end = kpgm[i];
  tq((const void *)(uintptr_t)k->pgm, (size_t)(end - k->pgm));
}
static void tflush(void) {
  static int off = -1; if (off < 0) off = getenv("INK_NOTOUCH") != NULL;
  if (tqn && !off) {
    const uint32_t tot = tqa.end[tqn - 1]; uint32_t g = (tot + 1023) / 1024; if (g > 32) g = 32;
    for (uint32_t r = tqn; r < 16; r++) { tqa.p[r] = tqa.p[0]; tqa.end[r] = tot; }
    tqa.sink = tokb + 48; tqa.nt = g * 256; tqa.nj = ((tot + tqa.nt - 1) / tqa.nt + 3) & ~3u;
    D(&k_touch, g, 1, 256, &tqa, sizeof tqa);
  }
  tqn = 0;
}
// mix + optional rms norm of each output (wn[q] -> yn[q]) in one kernel; out (the raw mix) optional. INK_NOFUSE: separate kernels
static void rms(const float *x, const float *w, float *y);
static int nofuse = -1;
static void mixn(float *const *blocks, int nb_, const float *cur, const float *query, uint32_t nq, float *out, const float *const *wn, float *const *yn) {
  if (nofuse < 0) nofuse = getenv("INK_NOFUSE") ? atoi(getenv("INK_NOFUSE")) : 0;
  if (nofuse & 1) {
    mix(blocks, nb_, cur, query, nq, out);
    if (wn) { const int g0 = grp; if (!g0) GB(); for (uint32_t j = 0; j < nq; j++) rms(out + j * INK_D, wn[j], yn[j]); if (!g0) GE(); }
    return;
  }
  struct { const float *s[7]; const float *query; float *out; const float *w[3]; float *y[3]; uint32_t ns, nq; } a;
  memset(&a, 0, sizeof a);
  if (nb_ + 1 > 7) DIE("too many blocks");
  for (int i = 0; i < nb_; i++) a.s[i] = blocks[nb_ - 1 - i];
  a.s[nb_] = cur; a.query = query; a.out = out; a.ns = (uint32_t)nb_ + 1; a.nq = nq;
  if (!(nofuse & 2)) {   // one workgroup per query (they are independent), single-query kernel
    const int g0 = grp; if (!g0 && nq > 1) GB();
    a.nq = 1;
    for (uint32_t j = 0; j < nq; j++) {
      a.query = query + j * INK_D; a.out = out ? out + j * INK_D : NULL;
      if (wn) { a.w[0] = wn[j]; a.y[0] = yn[j]; }
      D(&k_mix1, 1, 1, 256, &a, sizeof a);
    }
    if (!g0 && nq > 1) GE();
    return;
  }
  if (wn) for (uint32_t j = 0; j < nq; j++) { a.w[j] = wn[j]; a.y[j] = yn[j]; }
  D(&k_mixn, 1, 1, 256, &a, sizeof a);
}
static float *ctlh;
// n controllers (q/k/v or ffn) at once: h stage (grid 8) then output stage (grid 9)
static void control(const float *const *cur, const float *msg, const layer *y, int c0, int n, float *const *out) {
  GB();
  for (int j = 0; j < n; j++) {
    struct { const float *cur, *msg; const uint16_t *d; float *h; } a = { cur[j], msg + (c0 + j) * INK_D, y->cdown[c0 + j], ctlh + j * INK_RANK };
    D(&k_ctl_h, 8, 1, 256, &a, sizeof a);
  }
  GE(); GB();
  for (int j = 0; j < n; j++) {
    struct { const float *cur, *msg; const uint16_t *g, *f; const float *h; float *out; } a =
      { cur[j], msg + (c0 + j) * INK_D, y->cgain[c0 + j], y->cforget[c0 + j], ctlh + j * INK_RANK, out[j] };
    D(&k_ctl_o, INK_D / 256, 1, 256, &a, sizeof a);
  }
  GE();
}
static void conv_r(const float *cur, const float *w, const float *dyn, float *st, float *out, uint32_t C, uint32_t nh, const float *res) {
  struct { const float *cur, *w, *dyn; float *st, *out; uint32_t c, nh; const float *res; } a = { cur, w, dyn, st, out, C, nh, res };
  D(&k_conv, (C + 255) / 256, 1, 256, &a, sizeof a);
}
static void conv(const float *cur, const float *w, const float *dyn, float *st, float *out, uint32_t C, uint32_t nh) { conv_r(cur, w, dyn, st, out, C, nh, NULL); }
static void add(const float *x, const float *y, float *o, uint32_t n) {
  struct { const float *a, *b; float *y; uint32_t n; } a = { x, y, o, n };
  D(&k_add, (n + 255) / 256, 1, 256, &a, sizeof a);
}

// ---- debug: INK_DUMP=1 prints buffer sums like llama-eval-callback (first token only)
// Fast mode (INK_FAST=1): results need not be bit-identical to the exact engine. Kernels may reorder sums, change the
// rounding of intermediates or run on another device (NPU). Accepted when scripts/ink-fast passes: same tokens as the
// references, same top-1 and close logits on the long prompts. The default (exact) mode never takes these paths.
static int ink_fast, fast_as, fast_tab; static hd_kernel k_q2hs, k_tab_h, k_fa_h;
static int dump_on;
static void dsum(const char *name, uint32_t il, const float *p, uint32_t n) {
  if (!dump_on) return;
  hd_finish(q);
  double s = 0; uint32_t hh = 2166136261u; for (uint32_t i = 0; i < n; i++) { s += p[i]; uint32_t u; memcpy(&u, &p[i], 4); hh = (hh ^ u) * 16777619u; }
  printf("%s-%u | %f %08x\n", name, il, s, hh);
}
static void dsum16(const char *name, uint32_t il, const _Float16 *p, uint32_t n) {
  if (!dump_on) return;
  hd_finish(q);
  double s = 0; uint32_t hh = 2166136261u; for (uint32_t i = 0; i < n; i++) { s += (double)p[i]; uint16_t u; memcpy(&u, &p[i], 2); hh = (hh ^ u) * 16777619u; }
  printf("%s-%u | %f %08x\n", name, il, s, hh);
}

// ============================================================ one layer visit (single token)
typedef struct { float *b[8]; int n; } blist;

static struct { const layer *y; int msg, final; } nxt;   // the visit after the current one (cache warm-up only)
static blist g_bank; static float *g_bank_out;
// in the group of a visit's last kernel: the code and the inputs of the next visit's mixes (one workgroup each).
// Measured: a kernel's code is cold after every weight-streaming matvec, and k_mixn (19 KB) loses ~1.6 us to it.
// Warming smaller kernels, or queueing the warm-up behind a streaming dispatch, brings nothing. INK_WARM=0 disables it.
static void warm_next(const blist *bl) {
  if (warm < 0) warm = getenv("INK_WARM") ? atoi(getenv("INK_WARM")) : 1;
  if (!warm) return;
  tqk(nofuse & 2 ? &k_mixn : &k_mix1);
  for (int i = 0; i < bl->n; i++) tq(bl->b[i], INK_D * 4);
  if (nxt.final) { tq(out_res_q, INK_D * 4); tq(out_norm, INK_D * 4); }
  else {
    const layer *ny = nxt.y; const int nfull = ny->q_norm != NULL;
    tq(ny->attn_res_q, (nfull ? 3 : 1) * INK_D * 4);
    if (nxt.msg) { tq(ny->msg_q, 4 * INK_D * 4); for (int i = 0; i < g_bank.n; i++) tq(g_bank.b[i], INK_D * 4); tq(g_bank_out, INK_D * 4); }
    else if (nfull) { tq(ny->q_norm, INK_D * 4); tq(ny->k_norm, INK_D * 4); tq(ny->v_norm, INK_D * 4); }
    else tq(ny->attn_norm, INK_D * 4);
  }
  tflush();
}
static float *visit(uint32_t il, uint32_t slot, uint32_t ip, float *cur, blist *bl, const float *msg, float *out, uint32_t pos) {
  const layer *y = &L[il];
  const int swa = ink_is_swa(il);
  float *inpSA = cur;
  const float *in[3] = { cur, cur, cur };
  int normed = 0;
  if (y->attn_res_q) {
    if (!msg) {   // mix + norms in one kernel
      const float *wn[3] = { swa ? y->attn_norm : y->q_norm, y->k_norm, y->v_norm };
      mixn(bl->b, bl->n, cur, y->attn_res_q, swa ? 1 : 3, dump_on || (nofuse & 1) ? mixb : NULL, wn, nb);
      for (int j = 0; j < 3; j++) in[j] = nb[swa ? 0 : j];
      normed = 1;
    } else {
      mixn(bl->b, bl->n, cur, y->attn_res_q, swa ? 1 : 3, mixb, NULL, NULL);
      for (int j = 0; j < 3; j++) in[j] = mixb + (swa ? 0 : j) * INK_D;
    }
  }
  GE();   // closes the group opened by forward() around the loop message mix
  if (msg) { dsum("msg", slot, msg, 4 * INK_D); control(in, msg, y, 0, 3, inb); for (int j = 0; j < 3; j++) { in[j] = inb[j]; dsum("ctl", slot, inb[j], INK_D); } }
  if (!normed) {
    GB();
    if (swa && msg) { for (int j = 0; j < 3; j++) { rms(in[j], y->attn_norm, nb[j]); in[j] = nb[j]; } }
    else if (swa) { rms(in[0], y->attn_norm, nb[0]); in[0] = in[1] = in[2] = nb[0]; }
    else { rms(in[0], y->q_norm, nb[0]); rms(in[1], y->k_norm, nb[1]); rms(in[2], y->v_norm, nb[2]); in[0] = nb[0]; in[1] = nb[1]; in[2] = nb[2]; }
    GE();
  }

  dsum("norm", slot, in[0], INK_D);
  GB();
  mvp(&y->pq, y->wq, in[0], Qb, INK_QD, INK_D);
  mvp(&y->pkk, y->wk, in[1], Kp, INK_KVD, INK_D);
  mvp(&y->pv, y->wv, in[2], Vp, INK_KVD, INK_D);
  mvp(&y->prel, y->wrel, in[0], Rb, INK_NREL * INK_NH, INK_D);
  mv(y->wsink, in[0], Sb, INK_NH, INK_D);
  mvp(&y->pgate, y->wgate, in[0], Gb, INK_QD, INK_D);
  if (!swa) { mv(y->kconvp, in[1], dynk, INK_NCONV * INK_NKV, INK_D); mv(y->vconvp, in[2], dynv, INK_NCONV * INK_NKV, INK_D); }
  GE();
  if (nofuse & 4) {
    GB();
    conv(Kp, y->kconv, swa ? NULL : dynk, cs[slot] + INK_CS_K * 3, Kb, INK_KVD, INK_NKV);
    conv(Vp, y->vconv, swa ? NULL : dynv, cs[slot] + INK_CS_V * 3, Vb, INK_KVD, INK_NKV);
    GE();
    struct { const float *Q, *K, *V, *R, *sink, *qclip, *relclip, *relbias; float *qo, *table; _Float16 *kc, *vc; uint32_t pos, full, msk; } a =
      { Qb, Kb, Vb, Rb, Sb, y->qclip, y->relclip, y->relbias, qo, table, kc[slot], vc[slot], pos, (uint32_t)!swa, swa ? swr - 1 : 0xffffffffu };
    D(&k_prep, INK_NH, 1, 128, &a, sizeof a);
  } else {   // K / V convs + prep in one kernel; meanwhile the K / V rows the attention reads are pulled into the cache
    struct { const float *Q, *Kp, *Vp, *R, *sink, *qclip, *relclip, *relbias, *kconv, *vconv, *dynk, *dynv; float *stk, *stv, *qo, *table; _Float16 *kc, *vc; uint32_t pos, full, msk; } a =
      { Qb, Kp, Vp, Rb, Sb, y->qclip, y->relclip, y->relbias, y->kconv, y->vconv, swa ? NULL : dynk, swa ? NULL : dynv, cs[slot] + INK_CS_K * 3, cs[slot] + INK_CS_V * 3,
        qo, table, kc[slot], vc[slot], pos, (uint32_t)!swa, swa ? swr - 1 : 0xffffffffu };
    static int tkv = -1; if (tkv < 0) tkv = getenv("INK_TKV") ? atoi(getenv("INK_TKV")) : 512;   // rows warmed at most
    GB();
    D(&k_prep2, INK_NH, 1, 128, &a, sizeof a);
    if (tkv && pos) {
      const uint32_t lo = swa && pos >= INK_SWA ? pos - (INK_SWA - 1) : 0; uint32_t n = pos - lo; if (n > (uint32_t)tkv) n = (uint32_t)tkv;
      const uint32_t r0 = swa ? lo & (swr - 1) : lo, n1 = swa && r0 + n > swr ? swr - r0 : n;
      tq(kc[slot] + (size_t)r0 * INK_KVD, (size_t)n1 * INK_KVD * 2); tq(vc[slot] + (size_t)r0 * INK_KVD, (size_t)n1 * INK_KVD * 2);
      if (n1 < n) { tq(kc[slot], (size_t)(n - n1) * INK_KVD * 2); tq(vc[slot], (size_t)(n - n1) * INK_KVD * 2); }
      tflush();
    }
    GE();
  }
  dsum("Qcur", slot, qo, INK_QD); dsum16("Kcur", slot, kc[slot] + (size_t)(pos & (swa ? swr - 1 : 0xffffffffu)) * INK_KVD, INK_KVD);
  dsum16("Vcur", slot, vc[slot] + (size_t)(pos & (swa ? swr - 1 : 0xffffffffu)) * INK_KVD, INK_KVD);
  if (dump_on && getenv("INK_DUMPKV") && !swa) for (uint32_t c0 = 0; c0 <= pos; c0 += 256) {   // full-attention slots only   // cache hashes per 256 positions
    const uint32_t nn = (pos + 1 - c0 < 256 ? pos + 1 - c0 : 256) * INK_KVD; char nm[32];
    snprintf(nm, sizeof nm, "K@%u", c0); dsum16(nm, slot, kc[slot] + (size_t)c0 * INK_KVD, nn);
    snprintf(nm, sizeof nm, "V@%u", c0); dsum16(nm, slot, vc[slot] + (size_t)c0 * INK_KVD, nn);
  }
  dsum("Rcur(raw)", slot, Rb, INK_NREL * INK_NH); dsum("table", slot, table, INK_NH * (INK_EXT + 1));
  {
    static int force_g = -1; if (force_g < 0) force_g = getenv("INK_ATTN_G") != NULL;
    const uint32_t nkeys = swa && pos >= INK_SWA ? INK_SWA : pos + 1;
    if (nkeys > INK_ATTN_LDS || force_g) {   // long full attention: scores in a global buffer
      struct { const float *q, *table; const _Float16 *kc, *vc; float *out; uint32_t pos, swa; float *sbuf; const float *g; } a = { qo, table, kc[slot], vc[slot], ob, pos, ring_msk(il), attn_s, Gb };
      D(&k_attn_g, INK_NH, 1, 256, &a, sizeof a);
    } else {
      struct { const float *q, *table; const _Float16 *kc, *vc; float *out; uint32_t pos, swa; const float *g; } a = { qo, table, kc[slot], vc[slot], ob, pos, ring_msk(il), Gb };
      D(&k_attn, INK_NH, 1, 256, &a, sizeof a);
    }
  }
  dsum("kqv_out", slot, ob, INK_QD);
  // (output gate fused into the attention kernel)
  mvp(&y->po, y->wo, ob, ab, INK_D, INK_QD);
  // conv + residual add in one kernel (the attention-residual block start keeps the plain conv output)
  float *ffn_inp;
  // attention-output conv (+ residual, except at a block start) -> ffn mix -> (controller) -> norm. The conv group also warms
  // the code and the inputs of the mix. (The conv fused in front of the mix kernel was measured: no gain.)
  const int blk0 = ip % INK_BLK == 0;
  ffn_inp = blk0 ? ab : ffi;
  GB();
  conv_r(ab, y->aconv, NULL, cs[slot] + INK_CS_A * 3, ffn_inp, INK_D, 1, blk0 ? NULL : inpSA);
  if (blk0) bl->b[bl->n++] = inpSA;
  tqk(nofuse & 2 ? &k_mixn : &k_mix1);
  for (int i = 0; i < bl->n; i++) tq(bl->b[i], INK_D * 4);
  tq(y->ffn_res_q, INK_D * 4); tq(y->ffn_norm, INK_D * 4);
  tflush(); GE();
  if (msg) {
    mixn(bl->b, bl->n, ffn_inp, y->ffn_res_q, 1, mb, NULL, NULL);
    const float *ci[1] = { mb }; control(ci, msg, y, 3, 1, inb);
    rms(inb[0], y->ffn_norm, mn);
  } else { const float *wn[1] = { y->ffn_norm }; float *yn[1] = { mn }; mixn(bl->b, bl->n, ffn_inp, y->ffn_res_q, 1, (nofuse & 1) ? mb : NULL, wn, yn); }
  dsum("ffn_inp", slot, ffn_inp, INK_D); dsum("ffn_norm", slot, mn, INK_D);

  // MoE
  GB();
  { struct { const void *w; const float *x; float *y; uint32_t n, k; } a = { y->gate16 ? (const void *)y->gate16 : (const void *)y->gate_inp, mn, rlog, INK_NE, INK_D };
    D(y->gate16 ? &k_mv_h16 : &k_mv_f32, INK_NE / 8, 1, 256, &a, sizeof a); }
  if (!y->exp_bf16) { struct { const float *x; int8_t *q; float *d; uint32_t n; } a = { mn, xq, xd, INK_D }; D(&k_q8, INK_D / 256, 1, 256, &a, sizeof a); }
  GE();
  { struct { const float *l, *b; uint32_t *sel; float *w; } a = { rlog, y->probs_b, sel, ew }; D(&k_router, 1, 1, 256, &a, sizeof a); }
  if (y->exp_bf16) {
    if (y->pgu.P) { { struct { const float *x; float *xp; uint32_t k, n; } a = { mn, xpb, INK_D, INK_D }; D(&k_xperm, INK_D / 256, 1, 256, &a, sizeof a); }
      struct { const uint8_t *P; const uint32_t *rb; const uint8_t *ovf; const uint32_t *sel; const float *x; float *out; uint32_t n, k, xs; } a =
        { y->pgu.P, y->pgu.rb, y->pgu.ovf, sel, xpb, gub, 2 * INK_FF, INK_D, 0 }; D(&k_mv_p12x, 2 * INK_FF / 8, INK_TOPK, 256, &a, sizeof a); }
    else { struct { const void *w; const uint32_t *sel; const float *x; float *out; uint32_t n, k, xs; } a = { y->gu, sel, mn, gub, 2 * INK_FF, INK_D, 0 };
      D(&k_mv_bf16x, 2 * INK_FF / 8, INK_TOPK, 256, &a, sizeof a); }
    { struct { const float *gu; float *act; } a = { gub, actb }; D(&k_situ, INK_FF / 256 + (INK_FF % 256 != 0), INK_TOPK, 256, &a, sizeof a); }
    if (y->pdn.P) { { struct { const float *x; float *xp; uint32_t k, n; } a = { actb, xpb, INK_FF, INK_TOPK * INK_FF }; D(&k_xperm, INK_TOPK * INK_FF / 256, 1, 256, &a, sizeof a); }
      struct { const uint8_t *P; const uint32_t *rb; const uint8_t *ovf; const uint32_t *sel; const float *x; float *out; uint32_t n, k, xs; } a =
        { y->pdn.P, y->pdn.rb, y->pdn.ovf, sel, xpb, dnb, INK_D, INK_FF, INK_FF }; D(&k_mv_p12x, INK_D / 8, INK_TOPK, 256, &a, sizeof a); }
    else { struct { const void *w; const uint32_t *sel; const float *x; float *out; uint32_t n, k, xs; } a = { y->dn, sel, actb, dnb, INK_D, INK_FF, INK_FF };
      D(&k_mv_bf16x, INK_D / 8, INK_TOPK, 256, &a, sizeof a); }
  } else {
    { struct { const void *w; const uint32_t *sel; const float *s; const int8_t *xq; const float *xd; float *out; uint32_t n, k, xs; } a =
        { y->gu, sel, y->gu_s, xq, xd, gub, 2 * INK_FF, INK_D, 0 };
      D(&k_mv_nvfp4, 2 * INK_FF / 8, INK_TOPK, 256, &a, sizeof a); }
    { struct { const float *gu; int8_t *q; float *d; } a = { gub, xq, xd }; D(&k_situ_q8, INK_TOPK * INK_FF / 256, 1, 256, &a, sizeof a); }
    if (getenv("INK_XQSTAT")) { hd_finish(q); uint32_t z = 0, z1 = 0; for (uint32_t i = 0; i < INK_TOPK * INK_FF; i++) { z += xq[i] == 0; z1 += xq[i] >= -1 && xq[i] <= 1; }
      static uint64_t tz, tz1, tn; tz += z; tz1 += z1; tn += INK_TOPK * INK_FF; if (slot == 43) fprintf(stderr, "xq(act) zeros %.3f, |q|<=1 %.3f\n", (double)tz / tn, (double)tz1 / tn); }
    { struct { const void *w; const uint32_t *sel; const float *s; const int8_t *xq; const float *xd; float *out; uint32_t n, k, xs; } a =
        { y->dn, sel, y->dn_s, xq, xd, dnb, INK_D, INK_FF, INK_FF };
      D(&k_mv_nvfp4, INK_D / 8, INK_TOPK, 256, &a, sizeof a); }
  }
  dsum("ffn_moe_logits", slot, rlog, INK_NE);
  if (dump_on) { hd_finish(q); uint32_t ss = 0; for (int i = 0; i < 8; i++) ss += sel[i]; printf("ffn_moe_topk-%u | %u\n", slot, ss); }
  dsum("ffn_moe_weights_scaled", slot, ew, INK_TOPK);
  dsum("ffn_moe_gate_up", slot, gub, INK_TOPK * 2 * INK_FF); dsum("ffn_moe_situ", slot, actb, INK_TOPK * INK_FF); dsum("ffn_moe_down", slot, dnb, INK_TOPK * INK_D);
  {   // MoE combine + short conv + residual in one kernel; meanwhile the inputs of the next visit's mixes are pulled into the cache
    struct { const float *d, *ew, *w; float *st, *out; const float *res; } a = { dnb, ew, y->fconv, cs[slot] + INK_CS_F * 3, out, ffn_inp };
    GB();
    D(&k_comb_conv, INK_D / 256, 1, 256, &a, sizeof a);
    warm_next(bl);
    GE();
  }
  dsum("l_out", slot, out, INK_D);
  return out;
}

// lm_head. head_delta < 0: full matvec. Otherwise screened: int8 pass + exact recompute of the rows that can reach
// softcap(max) - head_delta (0 for greedy, temp * ln(1 / min_p) for min_p sampling). head_flag[r] marks exact rows.
static float head_delta = 0.0f; static uint8_t *head_h, *head_l; static float *head_sc, *head_bd1, *head_bd, *head_ap, *head_thr, *head_thr1; static uint8_t *head_flag;
static int head_all;   // 1 when logits[] holds every row (full path)
static void head_full(void) {
  mv(lm_head, mn, logits, INK_V, INK_D);
  { struct { float *l; uint32_t *t; } a = { logits, outtok }; D(&k_argmax, 1, 1, 1024, &a, sizeof a); }
  head_all = 1;
}
static void head_screen(int with_argmax) {
  { struct { const uint8_t *h; const float *sc, *x; float *ap; } a = { head_h, head_sc, mn, head_ap }; D(&k_head_s1, (INK_VU + 7) / 8, 1, 256, &a, sizeof a); }
  { struct { const float *ap, *sc, *bd, *x; float *thr; float delta; } a = { head_ap, head_sc, head_bd1, mn, head_thr1, head_delta }; D(&k_head_t1, 1, 1, 1024, &a, sizeof a); }
  { struct { const uint8_t *h, *l; const float *sc, *bd1, *x, *thr; float *ap; } a = { head_h, head_l, head_sc, head_bd1, mn, head_thr1, head_ap };
    D(&k_head_s2, (INK_VU + 7) / 8, 1, 256, &a, sizeof a); }
  { struct { const float *ap, *bd, *x; float *thr; float delta; } a = { head_ap, head_bd, mn, head_thr, head_delta }; D(&k_head_t, 1, 1, 1024, &a, sizeof a); }
  { struct { const void *w; const float *x, *ap, *bd, *thr; float *y; uint8_t *flag; } a = { lm_head, mn, head_ap, head_bd, head_thr, logits, head_flag };
    D(&k_head_x, (INK_VU + 7) / 8, 1, 256, &a, sizeof a); }
  if (with_argmax) { struct { float *l; uint32_t *t; } a = { logits, outtok }; D(&k_argmax, 1, 1, 1024, &a, sizeof a); }
  head_all = 0;
}
static void head(void) {
  static int mode = -1; static float *chk;
  if (mode < 0) { mode = getenv("INK_HEAD_FULL") ? 0 : getenv("INK_HEADCHK") ? 2 : 1; if (mode == 2) chk = malloc((size_t)INK_VU * 4); }
  if (head_delta < 0 || mode == 0) { head_full(); return; }
  if (mode == 2) {   // verification: screened rows must be bit-identical to the full head, dropped rows below the window
    head_screen(0); hd_finish(q);
    memcpy(chk, logits, (size_t)INK_VU * 4);
    static uint8_t fl[INK_VU]; memcpy(fl, head_flag, INK_VU);
    head_full(); hd_finish(q);   // logits now softcapped, all rows
    uint32_t nc = 0, bad = 0, miss = 0; const float mx = logits[outtok[0]];
    for (uint32_t i = 0; i < INK_VU; i++) {
      if (fl[i]) { nc++; const float v = tanhf(chk[i] * (1.0f / INK_SOFTCAP)) * INK_SOFTCAP; if (fabsf(v - logits[i]) > 1e-4f) bad++; }
      else if (logits[i] >= mx - head_delta) miss++;
    }
    fprintf(stderr, "headchk: %u candidates, %u value mismatches, %u missed rows\n", nc, bad, miss);
    if (bad || miss) DIE("head screening check failed");
    return;
  }
  head_screen(1);
}

// full forward of one token at pos; leaves the argmax in outtok[0]
static void forward(uint32_t tok, uint32_t pos) {
  tokb[0] = tok;
  { struct { const void *e; const float *w; const uint32_t *t; float *o; } a = { tok_embd, tok_norm, tokb, xcur[0] }; D(&k_embed, 1, 1, 256, &a, sizeof a); }
  float *cur = xcur[0];
  dsum("embd(norm)", 0, cur, INK_D);
  int v = 1;
  blist bl = { .n = 0 };
  // NX(il, msg): what follows the visit about to run
#define NX(IL, MSG) do { nxt.final = (IL) >= INK_NPHYS; nxt.y = &L[(IL) < INK_NPHYS ? (IL) : 0]; nxt.msg = (MSG); } while (0)
  for (uint32_t il = 0; il < INK_LS; il++) { NX(il + 1, 0); cur = visit(il, il, il, cur, &bl, NULL, xcur[v], pos); v++; }
  float *prelude = cur; const blist pre = bl;
  for (uint32_t pass = 0; pass < INK_NPASS; pass++) {
    blist bank = { .n = 0 }; float *bank_out = NULL;
    if (pass > 0) {
      for (int i = pre.n + 1; i < bl.n; i++) bank.b[bank.n++] = bl.b[i];
      bank_out = cur; cur = prelude; bl = pre;
      g_bank = bank; g_bank_out = bank_out;
    }
    for (uint32_t ip = INK_LS; ip < INK_LE; ip++) {
      const uint32_t slot = pass == 0 ? ip : INK_NPHYS + (pass - 1) * INK_NCORE + (ip - INK_LS);
      if (ip + 1 < INK_LE) NX(ip + 1, pass > 0); else if (pass + 1 < INK_NPASS) NX(INK_LS, 1); else NX(INK_LE, 0);
      if (pass == 0) { cur = visit(ip, slot, ip, cur, &bl, NULL, xcur[v], pos); v++; continue; }
      GB();
      mixn(bank.b, bank.n, bank_out, L[ip].msg_q, 4, msgs, NULL, NULL);
      cur = visit(ip, slot, ip, cur, &bl, msgs, xcur[v], pos); v++;
    }
  }
  for (uint32_t il = INK_LE; il < INK_NPHYS; il++) { NX(il + 1, 0); cur = visit(il, il, il, cur, &bl, NULL, xcur[v], pos); v++; }
#undef NX
  { const float *wn[1] = { out_norm }; float *yn[1] = { mn }; mixn(bl.b, bl.n, cur, out_res_q, 1, (nofuse & 1) ? mb : NULL, wn, yn); }
  head();
}

// ============================================================ batched prefill (chunks of PT tokens)
#ifndef PT
#define PT 2048u
#endif
static float *P_x[INK_NSLOT + 2], *P_mix, *P_msg, *P_in[3], *P_n[3], *P_Q, *P_Kp, *P_Vp, *P_K, *P_V, *P_R, *P_S, *P_G, *P_dk, *P_dv;
static float *P_qo, *P_tab, *P_o, *P_a, *P_ffi, *P_mb, *P_mn, *P_rl, *P_ew, *P_gu, *P_act, *P_dn, *P_moe, *P_xd;
static uint32_t *P_tok, *P_sel, *P_cnt, *P_off, *P_lst, *P_tl, *P_ntl, *P_tl16, *P_ntl16; static int8_t *P_xq;

static uint16_t *P_b[3], *P_ob; static float *P_ch, *P_crr, *P_xd2; static uint32_t *P_cc; static int8_t *P_xq2;
// activations to bf16 once ([T][K] dense), then every GEMM that reads them
static void f2bf_b(const float *X, uint32_t ldx, uint16_t *Xb, uint32_t T, uint32_t K) {
  struct { const float *x; uint16_t *xb; uint32_t k, ldx; } a = { X, Xb, K, ldx };
  D(&k_f2bf_b, (K + 2047) / 2048, T, 256, &a, sizeof a);
}
// small batches: skinny kernel (same WMMA chains, identical results), packed 12-bit weights when available
static void gemm_k(const uint16_t *Xb, const void *Wt, const pk12 *p, float *Y, uint32_t ldy, uint32_t T, uint32_t N, uint32_t K);
static void gemm(const uint16_t *Xb, const void *Wt, float *Y, uint32_t ldy, uint32_t T, uint32_t N, uint32_t K) { gemm_k(Xb, Wt, NULL, Y, ldy, T, N, K); }
static void gemm_k(const uint16_t *Xb, const void *Wt, const pk12 *p, float *Y, uint32_t ldy, uint32_t T, uint32_t N, uint32_t K) {
  static int sk = -1; if (sk < 0) sk = getenv("INK_NO_SKINNY") == NULL;
  if (sk && T <= 64 && K % 64 == 0) {
    const int pk = p && p->P;
    hd_kernel *k = T <= 16 ? (pk ? &k_gemm_skp16 : &k_gemm_sk16) : T <= 32 ? (pk ? &k_gemm_skp32 : &k_gemm_sk32) : (pk ? &k_gemm_skp64 : &k_gemm_sk64);
    struct { const uint16_t *x; const void *w; const uint32_t *rb; const uint8_t *ovf; float *y; uint32_t t, n, k, ldy; } a =
      { Xb, pk ? (const void *)p->P : Wt, pk ? p->rb : NULL, pk ? p->ovf : NULL, Y, T, N, K, ldy };
    D(k, (N + 31) / 32, 1, 64, &a, sizeof a);
    return;
  }
  struct { const uint16_t *x; const void *w; float *y; uint32_t t, n, k, ldy; } a = { Xb, Wt, Y, T, N, K, ldy };
  static int use_as = -1; if (use_as < 0) use_as = getenv("INK_GEMM_C") == NULL;   // hand-scheduled assembly GEMM (same bits)
  D(use_as && K % 128 == 0 ? &k_gemm_as : &k_gemm_bb, (T + 127) / 128, (N + 127) / 128, 256, &a, sizeof a);
}
static void rms_b(const float *x, uint32_t ldx, const float *w, float *y, uint32_t T) {
  struct { const float *x, *w; float *y; uint32_t ldx; } a = { x, w, y, ldx };
  D(&k_rmsnorm_b, T, 1, 256, &a, sizeof a);
}
static void mix_b(float *const *blocks, int nb_, const float *cur, const float *query, uint32_t nq, float *out, uint32_t T) {
  struct { const float *s[7]; const float *query; float *out; uint32_t ns, nq; } a;
  memset(&a, 0, sizeof a);
  for (int i = 0; i < nb_; i++) a.s[i] = blocks[nb_ - 1 - i];
  a.s[nb_] = cur; a.query = query; a.out = out; a.ns = (uint32_t)nb_ + 1; a.nq = nq;
  D(&k_mix_b, T, 1, 256, &a, sizeof a);
}
static void control_b(const float *cur, uint32_t ldc, const float *msg, uint32_t ldm, const layer *y, int c, float *out, uint32_t T) {
  if (getenv("INK_CTL_OLD")) {
    struct { const float *cur, *msg; const uint16_t *d, *g, *f; float *out; uint32_t ldc, ldm; } a = { cur, msg, y->cdown[c], y->cgain[c], y->cforget[c], out, ldc, ldm };
    D(&k_control_b, T, 1, 256, &a, sizeof a);
    return;
  }
  { struct { const float *cur, *msg; const uint16_t *d; float *h; uint32_t ldc, ldm; } a = { cur, msg, y->cdown[c], P_ch, ldc, ldm }; D(&k_ctl_h_b, 8, T, 256, &a, sizeof a); }
  { struct { const float *cur, *msg; const uint16_t *g, *f; const float *h; float *out; uint32_t ldc, ldm, t; } a = { cur, msg, y->cgain[c], y->cforget[c], P_ch, out, ldc, ldm, T };
    D(&k_ctl_o_t, INK_D / 256, (T + 31) / 32, 256, &a, sizeof a); }
}
static void conv_b(const float *cur, uint32_t ldc, const float *w, const float *dyn, float *st, float *out, uint32_t C, uint32_t nh, uint32_t T) {
  struct { const float *cur, *w, *dyn; float *st, *out; uint32_t c, nh, t, ldc, ldd; } a = { cur, w, dyn, st, out, C, nh, T, ldc, INK_NCONV * INK_NKV };
  D(&k_conv_b, (C + 255) / 256, 1, 256, &a, sizeof a);
}

// Rows of a batched forward: decode rows [0, B_nd) = one token of the sequence in session table entry r (per-row tables
// M_*), then B_ns prefill segments: rows [sg_r0[s], sg_r0[s] + sg_n[s]) = consecutive tokens of one sequence from
// position sg_p0[s], caches / conv states sg_kc[s][slot], sg_vc[s][slot], sg_cs[s][slot]. Every kernel but the attention
// and the short convs is row-wise (and batch-invariant): those two run per segment, with the kernels of the one-sequence
// prefill (identical results as long as the segments start at the same positions modulo the 16-query attention tiles).
#define MAXSEG 256u
#define FA_DW 1104u   // key slots of a diagonal relative table (ink.hip)
static uint32_t B_nd, B_ns, sg_r0[MAXSEG], sg_n[MAXSEG], sg_p0[MAXSEG];
static _Float16 **sg_kc[MAXSEG], **sg_vc[MAXSEG]; static float **sg_cs[MAXSEG];
static uint32_t SMAX, M_maxpos;
static uint64_t *M_kct, *M_vct, *M_cst; static uint32_t *M_pos, *M_tok; static float *M_lg, *M_sbuf;
// parallel conv over the tokens, optionally on the MoE combine (dn, ew) and plus a residual (res); out != cur.
// off = channel offset of this conv in the slot's conv state
static void conv_v(const float *cur, uint32_t ldc, const float *w, const float *dyn, uint32_t slot, uint32_t off, float *out, uint32_t C, uint32_t nh,
                   const float *dn, const float *ew, const float *res) {
  typedef struct { const float *cur, *w, *dyn; float *st, *out; const float *dn, *ew, *res; uint32_t c, nh, t, ldc, ldd; const uint64_t *stp; uint32_t soff; } ca;
  const uint32_t ldd = INK_NCONV * INK_NKV;
  const int g0 = grp; if (!g0) GB();
  if (B_nd) {   // decode rows: one token each, with its own state
    ca a = { cur, w, dyn, NULL, out, dn, ew, res, C, nh, B_nd, ldc, ldd, M_cst + (size_t)slot * SMAX, off * 3 };
    D(&k_conv_p, (C + 255) / 256, (B_nd + 31) / 32, 256, &a, sizeof a);
  }
  for (uint32_t s = 0; s < B_ns; s++) {
    const size_t r0 = sg_r0[s];
    ca a = { cur ? cur + r0 * ldc : NULL, w, dyn ? dyn + r0 * ldd : NULL, sg_cs[s][slot] + off * 3, out + r0 * C, dn ? dn + r0 * INK_TOPK * INK_D : NULL,
             ew ? ew + r0 * INK_TOPK : NULL, res ? res + r0 * C : NULL, C, nh, sg_n[s], ldc, ldd, NULL, 0 };
    D(&k_conv_p, (C + 255) / 256, (sg_n[s] + 31) / 32, 256, &a, sizeof a);
  }
  if (!g0) GE();
}
static float *visit_b(uint32_t il, uint32_t slot, uint32_t ip, float *cur, blist *bl, const float *msg, float *out, uint32_t T) {
  const layer *y = &L[il];
  const int swa = ink_is_swa(il);
  float *inpSA = cur;
  const float *in[3] = { cur, cur, cur }; uint32_t ldi[3] = { INK_D, INK_D, INK_D };
  if (y->attn_res_q) {
    const uint32_t nq = swa ? 1 : 3;
    mix_b(bl->b, bl->n, cur, y->attn_res_q, nq, P_mix, T);
    for (int j = 0; j < 3; j++) { in[j] = P_mix + (swa ? 0 : j) * INK_D; ldi[j] = nq * INK_D; }
  }
  if (msg) for (int j = 0; j < 3; j++) { control_b(in[j], ldi[j], msg + j * INK_D, 4 * INK_D, y, j, P_in[j], T); in[j] = P_in[j]; ldi[j] = INK_D; }
  // norms write the bf16 copies the projections read (k_rmsnorm_bb = k_rmsnorm_b + k_f2bf_b)
  const uint16_t *ib[3];
#define RMS_BB(X, LD, W, J) do { struct { const float *x, *w; uint16_t *y; uint32_t ldx; } a_ = { X, W, P_b[J], LD }; D(&k_rmsnorm_bb, T, 1, 256, &a_, sizeof a_); ib[J] = P_b[J]; } while (0)
  GB();
  if (swa && msg) { for (int j = 0; j < 3; j++) RMS_BB(in[j], ldi[j], y->attn_norm, j); }
  else if (swa) { RMS_BB(in[0], ldi[0], y->attn_norm, 0); ib[1] = ib[2] = ib[0]; }
  else { RMS_BB(in[0], ldi[0], y->q_norm, 0); RMS_BB(in[1], ldi[1], y->k_norm, 1); RMS_BB(in[2], ldi[2], y->v_norm, 2); }
#undef RMS_BB
  GE(); GB();
  gemm_k(ib[0], y->wq, &y->pq, P_Q, INK_QD, T, INK_QD, INK_D);
  gemm_k(ib[1], y->wk, &y->pkk, P_Kp, INK_KVD, T, INK_KVD, INK_D);
  gemm_k(ib[2], y->wv, &y->pv, P_Vp, INK_KVD, T, INK_KVD, INK_D);
  gemm_k(ib[0], y->wrel, &y->prel, P_R, INK_NREL * INK_NH, T, INK_NREL * INK_NH, INK_D);
  gemm(ib[0], y->wsink, P_S, INK_NH, T, INK_NH, INK_D);
  gemm_k(ib[0], y->wgate, &y->pgate, P_G, INK_QD, T, INK_QD, INK_D);
  if (!swa) { gemm(ib[1], y->kconvp, P_dk, 32, T, 32, INK_D); gemm(ib[2], y->vconvp, P_dv, 32, T, 32, INK_D); }
  GE();
  GB();
  conv_v(P_Kp, INK_KVD, y->kconv, swa ? NULL : P_dk, slot, INK_CS_K, P_K, INK_KVD, INK_NKV, NULL, NULL, NULL);
  conv_v(P_Vp, INK_KVD, y->vconv, swa ? NULL : P_dv, slot, INK_CS_V, P_V, INK_KVD, INK_NKV, NULL, NULL, NULL);
  GE();
  typedef struct { const float *Q, *K, *V, *R, *sink, *qclip, *relclip, *relbias; float *qo, *table; _Float16 *kc, *vc; uint32_t pos0, full, ldq, ldr, lds, msk, rro; } prepa;
  const uint32_t msk = swa ? swr - 1 : 0xffffffffu, ldt = INK_NH * (INK_EXT + 1);
  GB();   // q / k / v normalization, K / V into the caches, relative tables
  if (B_nd) {   // decode rows: per-row position and caches
    struct { prepa p; const uint64_t *kct, *vct; const uint32_t *posv; } a =
      { { P_Q, P_K, P_V, P_R, P_S, y->qclip, y->relclip, y->relbias, P_qo, P_tab, NULL, NULL, 0, (uint32_t)!swa, INK_QD, INK_NREL * INK_NH, INK_NH, msk, 0 },
        M_kct + (size_t)slot * SMAX, M_vct + (size_t)slot * SMAX, M_pos };
    D(&k_prep_m, INK_NH, B_nd, 128, &a, sizeof a);
  }
  GE(); GB();   // attention
  if (B_nd) {   // decode rows: decode attention per row (then gate + bf16 below)
    struct { const float *q, *table; const uint64_t *kct, *vct; float *out; const uint32_t *posv; uint32_t swa; float *sbuf; uint32_t sctx; } b =
      { P_qo, P_tab, M_kct + (size_t)slot * SMAX, M_vct + (size_t)slot * SMAX, P_o, M_pos, ring_msk(il), M_sbuf, sctx };
    static int m3 = -1; if (m3 < 0) m3 = getenv("INK_ATTN_OLD") == NULL;
    if (m3 && (swa || M_maxpos + 1 <= 4096)) D(swa ? &k_attn_m3s : &k_attn_m3f, INK_NKV, B_nd, 256, &b, sizeof b);   // 3 heads per K / V read
    else D(!swa && M_maxpos + 1 > INK_ATTN_LDS ? &k_attn_mg : &k_attn_m, INK_NH, B_nd, 256, &b, sizeof b);
  }
  GE();
  // Prefill segments, cache-blocked: q / k / v normalization + relative tables (98 KB per token) then the flash attention,
  // batch by batch of at most ablk rows. The scratch rows of P_qo / P_tab (after the decode rows) are reused by every
  // batch, so the tables never leave the 32 MB last-level cache (they were 201 MB per layer written to and read back from
  // DRAM). Pieces start at multiples of 16 rows of their segment: the attention tiles do not move.
  // Batch size: 160 rows = 80 workgroups of k_fa_d = what the GPU runs at once (40 compute units x 2 workgroups of
  // 31.8 KB of LDS). A pass of workgroups takes about the same time whatever their number (64 rows: 3.8 ms per 48
  // visits, 160 rows: 4.9 ms), so fewer, full passes win, and one workgroup more than the capacity costs a second
  // pass: 2048 tokens, k_fa_d ms by batch: 64: 122, 96: 93, 128: 72, 144: 70, 160: 64, 176: 95, 208: 91, 320: 107.
  // The relative tables (105 KB per row) of a batch also have to stay in the 32 MB cache (160 rows: 17 MB).
  // Batches are equal: ceil(rows / 160) of them. INK_ABLK=n sets the maximum, INK_ABLK_FIXED=1 fills batch after batch.
  static uint32_t ablk_max; if (!ablk_max) ablk_max = getenv("INK_ABLK") ? (uint32_t)atoi(getenv("INK_ABLK")) & ~15u : 160;
  uint32_t ablk = ablk_max;
  if (!getenv("INK_ABLK_FIXED")) {
    uint32_t tot = 0; for (uint32_t s = 0; s < B_ns; s++) tot += (sg_n[s] + 15) & ~15u;
    const uint32_t nb = (tot + ablk_max - 1) / ablk_max;
    if (nb) ablk = ((tot + nb - 1) / nb + 15) & ~15u;
  }
  for (uint32_t s = 0, g0 = 0; s < B_ns; ) {
    struct { uint32_t s, g0, n, x0; } pc[MAXSEG]; uint32_t np_ = 0, used = 0;
    while (s < B_ns && used < ablk && np_ < MAXSEG) {   // pieces of this batch
      const uint32_t left = sg_n[s] - g0, n = left < ablk - used ? left : ablk - used;
      pc[np_].s = s; pc[np_].g0 = g0; pc[np_].n = n; pc[np_].x0 = B_nd + used; np_++;
      used += (n + 15) & ~15u; g0 += n;
      if (g0 == sg_n[s]) { s++; g0 = 0; }
    }
    // diagonal relative tables (INK_TAB_OLD: per-query rows read by gathers): prep leaves the 16 relative features,
    // k_tab_d builds the table per (query tile, head), k_fa_d reads it
    static int dgon = -1; static float *P_rr, *P_dg;
    if (dgon < 0) { dgon = getenv("INK_TAB_OLD") == NULL; P_rr = dalloc((size_t)PT * INK_NH * INK_NREL * 4); P_dg = dalloc((size_t)(PT / 16 + 1) * INK_NH * FA_DW * 16 * 4); }
    const size_t ldd_ = (size_t)INK_NH * FA_DW * 16;
    GB();
    for (uint32_t i = 0; i < np_; i++) {
      const size_t r0 = sg_r0[pc[i].s] + pc[i].g0, x0 = pc[i].x0;
      prepa a = { P_Q + r0 * INK_QD, P_K + r0 * INK_KVD, P_V + r0 * INK_KVD, P_R + r0 * INK_NREL * INK_NH, P_S + r0 * INK_NH, y->qclip, y->relclip, y->relbias,
                  P_qo + x0 * INK_QD, dgon ? P_rr + x0 * INK_NH * INK_NREL : P_tab + x0 * ldt, sg_kc[pc[i].s][slot], sg_vc[pc[i].s][slot], sg_p0[pc[i].s] + pc[i].g0, (uint32_t)!swa,
                  INK_QD, INK_NREL * INK_NH, INK_NH, msk, (uint32_t)dgon };
      D(&k_prep_b, INK_NH, pc[i].n, 128, &a, sizeof a);
    }
    GE();
    if (dgon) {
      GB();
      for (uint32_t i = 0; i < np_; i++) {
        const size_t r0 = sg_r0[pc[i].s] + pc[i].g0, x0 = pc[i].x0;
        struct { const float *rr, *sink, *relbias; float *dg; uint32_t pos0, t, lds; } a =
          { P_rr + x0 * INK_NH * INK_NREL, P_S + r0 * INK_NH, y->relbias, P_dg + (x0 - B_nd) / 16 * ldd_ / (fast_tab ? 2 : 1), sg_p0[pc[i].s] + pc[i].g0, pc[i].n, INK_NH };
        D(fast_tab ? &k_tab_h : &k_tab_d, (pc[i].n + 15) / 16, INK_NH, 256, &a, sizeof a);   // fast mode: f16 table (tiles packed at half the stride)
      }
      GE();
    }
    GB();
    for (uint32_t i = 0; i < np_; i++) {   // flash attention, output gate + bf16 fused
      const size_t r0 = sg_r0[pc[i].s] + pc[i].g0, x0 = pc[i].x0;
      struct { const float *q, *table; const _Float16 *kc, *vc; float *out; uint32_t pos0, t, swa; const float *g; uint16_t *ob; } a =
        { P_qo + x0 * INK_QD, dgon ? P_dg + (x0 - B_nd) / 16 * ldd_ / (fast_tab ? 2 : 1) : P_tab + x0 * ldt, sg_kc[pc[i].s][slot], sg_vc[pc[i].s][slot], P_o + r0 * INK_QD, sg_p0[pc[i].s] + pc[i].g0, pc[i].n, ring_msk(il), P_G + r0 * INK_QD, P_ob + r0 * INK_QD };
      D(dgon ? fast_tab ? &k_fa_h : &k_fa_d : &k_fa_b, (pc[i].n + 15) / 16, INK_NKV, 96, &a, sizeof a);
    }
    GE();
  }
  if (B_nd) {
    { struct { float *o; const float *g; uint32_t ldg; } g = { P_o, P_G, INK_QD }; D(&k_gate_b, INK_QD / 256, B_nd, 256, &g, sizeof g); }
    f2bf_b(P_o, INK_QD, P_ob, B_nd, INK_QD);
  }

  gemm_k(P_ob, y->wo, &y->po, P_a, INK_D, T, INK_D, INK_QD);

  float *ffn_inp;
  if (ip % INK_BLK == 0) { conv_v(P_a, INK_D, y->aconv, NULL, slot, INK_CS_A, P_ffi, INK_D, 1, NULL, NULL, NULL); bl->b[bl->n++] = inpSA; ffn_inp = P_ffi; }
  else { conv_v(P_a, INK_D, y->aconv, NULL, slot, INK_CS_A, P_ffi, INK_D, 1, NULL, NULL, inpSA); ffn_inp = P_ffi; }
  mix_b(bl->b, bl->n, ffn_inp, y->ffn_res_q, 1, P_mb, T);
  const float *m = P_mb;
  if (msg) { control_b(P_mb, INK_D, msg + 3 * INK_D, 4 * INK_D, y, 3, P_in[0], T); m = P_in[0]; }
  rms_b(m, INK_D, y->ffn_norm, P_mn, T);

  { struct { const float *w, *x; float *y; uint32_t t; } a = { y->gate_inp, P_mn, P_rl, T }; D(&k_router_mm, INK_NE / 16, (T + 63) / 64, 256, &a, sizeof a); }
  { struct { const float *l, *b; uint32_t *sel; float *w; } a = { P_rl, y->probs_b, P_sel, P_ew }; D(&k_router_b, T, 1, 256, &a, sizeof a); }
  {   // expert grouping: counts per chunk of 256 assignments, prefix, scatter
    const uint32_t na_ = T * INK_TOPK, nch = (na_ + 255) / 256;
    { struct { const uint32_t *sel; uint32_t *cc; uint32_t na; } a = { P_sel, P_cc, na_ }; D(&k_sort_count, nch, 1, 256, &a, sizeof a); }
    { struct { uint32_t *cc, *cnt, *off; uint32_t nch, na; } a = { P_cc, P_cnt, P_off, nch, na_ }; D(&k_sort_scan, 1, 1, 128, &a, sizeof a); }
    { struct { const uint32_t *sel, *cc; uint32_t *lst; uint32_t na; } a = { P_sel, P_cc, P_lst, na_ }; D(&k_sort_scatter, nch, 1, 256, &a, sizeof a); }
  }
  const uint32_t na = T * INK_TOPK;
  // remainder above thr rows -> one more 64-row tile, else 16-row tiles. 0: 64-row tiles only (their padded waves and
  // 16-row fragments are skipped: cheaper than a 16 x 256 tile whatever the number of rows)
  static int thr = -1; if (thr < 0) thr = getenv("INK_MOE_THR") ? atoi(getenv("INK_MOE_THR")) : 0;
  { struct { const uint32_t *c; uint32_t *tl, *ntl, *tl16, *ntl16; uint32_t thr; uint32_t *tl128, *ntl128; uint32_t amin, cap; const uint32_t *off; const float *gus, *dns; } a = { P_cnt, P_tl, P_ntl, P_tl16, P_ntl16, (uint32_t)thr, NULL, NULL, 128, 0, NULL, NULL, NULL };
    D(&k_moe_tiles, 1, 1, 128, &a, sizeof a); }
  const uint32_t mt = na / 64 + INK_NE, mt16 = !thr ? 0 : na / 16 < 4 * INK_NE ? na / 16 + INK_NE : 4 * INK_NE;   // tile-count upper bounds
  if (getenv("INK_TILESTAT")) {   // rows per tile class for this layer visit
    hd_finish(q);
    static uint64_t r128, r64, r16, pad64, pad16, nv, n64, n16, q64[4];
    if (atoi(getenv("INK_TILESTAT")) == 2) { fprintf(stderr, "cnt:"); for (uint32_t e = 0; e < INK_NE; e++) fprintf(stderr, " %u", P_cnt[e]); fprintf(stderr, "\n"); }
    for (uint32_t e = 0; e < INK_NE; e++) {
      uint32_t c = P_cnt[e], m = 0;
      for (; m + 128 <= c; m += 128) { r128 += 128; n64 += 2; q64[3] += 2; }
      for (; m + thr < c; m += 64) { const uint32_t k = c - m < 64 ? c - m : 64; r64 += k; pad64 += 64 - k; n64++; q64[(k - 1) / 16]++; }
      for (; m < c; m += 16) { const uint32_t k = c - m < 16 ? c - m : 16; r16 += k; pad16 += 16 - k; n16++; }
    }
    const double tot = r128 + r64 + r16;
    if (++nv % 48 == 0) fprintf(stderr, "tiles: rows in full 128 %.1f %% | 64-row %.1f %% (+%.1f %% padding) | 16-row %.1f %% (+%.1f %% padding) | per visit: %.0f 64-row tiles (%.0f / %.0f / %.0f / %.0f with 1-16 / 17-32 / 33-48 / 49-64 rows), %.0f 16-row tiles\n",
      100.0 * r128 / tot, 100.0 * r64 / tot, 100.0 * pad64 / tot, 100.0 * r16 / tot, 100.0 * pad16 / tot, (double)n64 / nv, (double)q64[0] / nv, (double)q64[1] / nv, (double)q64[2] / nv, (double)q64[3] / nv, (double)n16 / nv);
  }
  if (getenv("INK_MOE_OLD")) {
  if (y->exp_bf16) {
    { struct { const void *w; const uint32_t *c, *o, *l; const float *x; float *out; uint32_t n, k, pt; } a = { y->gu, P_cnt, P_off, P_lst, P_mn, P_gu, 2 * INK_FF, INK_D, 1 };
      D(&k_moe_bf16_b, 2 * INK_FF / 8, INK_NE, 256, &a, sizeof a); }
    { struct { const float *gu; float *act; } a = { P_gu, P_act }; D(&k_situ_b, 5, na, 256, &a, sizeof a); }
    { struct { const void *w; const uint32_t *c, *o, *l; const float *x; float *out; uint32_t n, k, pt; } a = { y->dn, P_cnt, P_off, P_lst, P_act, P_dn, INK_D, INK_FF, 0 };
      D(&k_moe_bf16_b, INK_D / 8, INK_NE, 256, &a, sizeof a); }
  } else {
    { struct { const float *x; int8_t *q; float *d; uint32_t n; } a = { P_mn, P_xq, P_xd, T * INK_D }; D(&k_q8, T * INK_D / 256, 1, 256, &a, sizeof a); }
    { struct { const void *w; const float *s; const uint32_t *c, *o, *l; const int8_t *xq; const float *xd; float *out; uint32_t n, k, pt; } a =
        { y->gu, y->gu_s, P_cnt, P_off, P_lst, P_xq, P_xd, P_gu, 2 * INK_FF, INK_D, 1 };
      D(&k_moe_nvfp4_b, 2 * INK_FF / 8, INK_NE, 256, &a, sizeof a); }
    { struct { const float *gu; float *act; } a = { P_gu, P_act }; D(&k_situ_b, 5, na, 256, &a, sizeof a); }
    { struct { const float *x; int8_t *q; float *d; uint32_t n; } a = { P_act, P_xq, P_xd, na * INK_FF }; D(&k_q8, na * INK_FF / 256, 1, 256, &a, sizeof a); }
    { struct { const void *w; const float *s; const uint32_t *c, *o, *l; const int8_t *xq; const float *xd; float *out; uint32_t n, k, pt; } a =
        { y->dn, y->dn_s, P_cnt, P_off, P_lst, P_xq, P_xd, P_dn, INK_D, INK_FF, 0 };
      D(&k_moe_nvfp4_b, INK_D / 8, INK_NE, 256, &a, sizeof a); }
  }
  } else {
    typedef struct { const void *w; const float *s; const uint32_t *off, *lst, *tl, *ntl; const void *x; const float *xd; float *out; uint32_t n, k, pt; int8_t *oq; float *od; uint32_t sw; } mma;
    static int sw = -1; if (sw < 0) sw = getenv("INK_MOE_SW") ? atoi(getenv("INK_MOE_SW")) : 1;
#define DT(K, NT, NN, A) do { if (sw) D(K, NN, NT, 256, A, sizeof *(A)); else D(K, NT, NN, 256, A, sizeof *(A)); } while (0)
    // one grouped GEMM = 64-row tiles + 16-row tiles (disjoint output rows: no barrier between the two)
#define MOE_MM(K64, K16, W, S, X, XD, OUT, N, KK, PTK) do { \
      mma a_ = { W, S, P_off, P_lst, P_tl, P_ntl, X, XD, OUT, N, KK, PTK, NULL, NULL, (uint32_t)sw }; GB(); DT(K64, mt, (N) / 128, &a_); \
      if (mt16) { a_.tl = P_tl16; a_.ntl = P_ntl16; DT(K16, mt16, (N) / 256, &a_); } GE(); } while (0)
    if (y->exp_bf16) {
      MOE_MM(&k_moe_mm_bf, &k_moe_mm_bf16, y->gu, NULL, P_mn, NULL, P_gu, 2 * INK_FF, INK_D, 1);
      { struct { const float *gu; float *act; } a = { P_gu, P_act }; D(&k_situ_b, 5, na, 256, &a, sizeof a); }
      MOE_MM(&k_moe_mm_bf, &k_moe_mm_bf16, y->dn, NULL, P_act, NULL, P_dn, INK_D, INK_FF, 0);
    } else {
      { struct { const float *x; int8_t *q; float *d; uint32_t n; } a = { P_mn, P_xq, P_xd, T * INK_D }; D(&k_q8, T * INK_D / 256, 1, 256, &a, sizeof a); }
      static int das = -1; static uint32_t *P_tlB, *P_ntlB, *P_tl16B, *P_ntl16B, *P_tl128, *P_ntl128; static uint16_t *P_xh2, *P_xh;
      static int amin = 1;     // INK_MOE_AMIN: the remainder of an expert goes to the assembly kernels when it has at least this many rows (128: full tiles only)
      if (das < 0 && getenv("INK_MOE_AMIN")) amin = atoi(getenv("INK_MOE_AMIN"));
      const uint32_t nt128 = amin < 128 ? na / 128 + INK_NE : na / 128;   // tile-count upper bound
      if (das < 0) { das = getenv("INK_MOE_AS") ? (atoi(getenv("INK_MOE_AS")) == 16 ? 16 : atoi(getenv("INK_MOE_AS")) ? 1 : 0) : 1;   // 1: 8 waves x 128 columns, 16: 16 waves x 256 columns
        if (das) { P_tlB = dalloc((PT * INK_TOPK / 64 + INK_NE) * 4); P_ntlB = dalloc(64); P_tl16B = dalloc((5 * INK_NE) * 4); P_ntl16B = dalloc(64);
                   P_tl128 = dalloc((PT * INK_TOPK / 128 + INK_NE + 1) * 16); P_ntl128 = dalloc(64); P_xh2 = dalloc((size_t)PT * INK_TOPK * INK_FF * 2 + 64); P_xh = dalloc((size_t)PT * INK_D * 2 + 64); } }
      if (getenv("INK_GU_OLD")) {
        MOE_MM(&k_moe_mm_nv, &k_moe_mm_nv16, y->gu, y->gu_s, P_xq, P_xd, P_gu, 2 * INK_FF, INK_D, 1);
        { struct { const float *gu; float *act; } a = { P_gu, P_act }; D(&k_situ_b, 5, na, 256, &a, sizeof a); }
        { struct { const float *x; int8_t *q; float *d; uint32_t n; } a = { P_act, P_xq2, P_xd2, na * INK_FF }; D(&k_q8, na * INK_FF / 256, 1, 256, &a, sizeof a); }
      } else if (das && na >= 512) {   // 128-row tiles (full or partial) in assembly (k_moe_gu_as / k_moe_dn_as), what is left (INK_MOE_AMIN) as before on a second tiling; under 64 tokens the compiled 16 x 256 tiles are ~2 % faster
        { struct { const uint32_t *c; uint32_t *tl, *ntl, *tl16, *ntl16; uint32_t thr; uint32_t *tl128, *ntl128; uint32_t amin, cap; const uint32_t *off; const float *gus, *dns; } a = { P_cnt, P_tlB, P_ntlB, P_tl16B, P_ntl16B, (uint32_t)thr, P_tl128, P_ntl128, (uint32_t)amin, nt128, P_off, y->gu_s, y->dn_s };
          GB(); D(&k_moe_tiles, 1, 1, 128, &a, sizeof a);
          struct { const int8_t *q; uint16_t *h; uint32_t n; const float *d; } c = { P_xq, P_xh, T * INK_D, P_xd };
          if (fast_as) D(&k_q2hs, T * INK_D / 256, 1, 256, &c, sizeof c); else D(&k_q2h, T * INK_D / 256, 1, 256, &c, 20); GE(); }
        mma a_ = { y->gu, y->gu_s, P_off, P_lst, P_tlB, P_ntlB, P_xq, P_xd, NULL, 2 * INK_FF, INK_D, 1, P_xq2, P_xd2, (uint32_t)sw };
        struct { const void *w; const float *s; const uint32_t *off, *lst, *tl; const uint16_t *xh; const float *xd; int8_t *oq; float *od; uint16_t *oh; uint32_t k, pad; const uint32_t *ntl; } b =
          { y->gu, y->gu_s, P_off, P_lst, P_tl128, P_xh, P_xd, P_xq2, P_xd2, P_xh2, INK_D, 0, P_ntl128 };
        if (n_moex) { static int8_t *xq; static float *xd; static uint16_t *xh;
          if (!xq) { xq = dalloc((size_t)PT * INK_TOPK * INK_FF); xd = dalloc((size_t)PT * INK_TOPK * (INK_FF / 32) * 4); xh = dalloc((size_t)PT * INK_TOPK * INK_FF * 2 + 64); }
          __typeof__(b) c = b; c.oq = xq; c.od = xd; c.oh = xh;
          for (int i = 0; i < n_moex; i++) D(&k_moex[i][0], INK_FF / (moex16[i] ? 128 : 64), nt128, moex16[i] ? 512 : 256, &c, sizeof c); }
        GB(); if (das == 16) D(&k_moe_gu_as16, INK_FF / 128, nt128, 512, &b, sizeof b); else D(&k_moe_gu_as, INK_FF / 64, nt128, 256, &b, sizeof b);
        DT(&k_moe_gu_nv, mt, INK_FF / 64, &a_);
        if (mt16) { a_.tl = P_tl16B; a_.ntl = P_ntl16B; DT(&k_moe_gu_nv16, mt16, INK_FF / 128, &a_); } GE();
      } else {   // gate_up GEMM with SITU + q8 in its epilogue -> P_xq2 / P_xd2
        mma a_ = { y->gu, y->gu_s, P_off, P_lst, P_tl, P_ntl, P_xq, P_xd, NULL, 2 * INK_FF, INK_D, 1, P_xq2, P_xd2, (uint32_t)sw };
        GB(); DT(&k_moe_gu_nv, mt, INK_FF / 64, &a_);
        if (mt16) { a_.tl = P_tl16; a_.ntl = P_ntl16; DT(&k_moe_gu_nv16, mt16, INK_FF / 128, &a_); } GE();
      }
      static hd_kernel kx, *kxp; if (!kxp) { kxp = &k_moe_mm_nv; if (getenv("INK_MMX")) { char nm[32]; snprintf(nm, 32, "k_mmx%s", getenv("INK_MMX")); if (hd_kernel_get(g_code, nm, &kx)) DIE("mmx"); kxp = &kx; } }
      if (das && na >= 512) {   // down projection: full 128-row tiles in assembly (k_moe_dn_as), the rest as before, on a second tiling
        mma a_ = { y->dn, y->dn_s, P_off, P_lst, P_tlB, P_ntlB, P_xq2, P_xd2, P_dn, INK_D, INK_FF, 0, NULL, NULL, (uint32_t)sw };
        struct { const void *w; const float *s; const uint32_t *off, *lst, *tl; const uint16_t *xh; const float *xd; float *out; uint32_t n, k; const uint32_t *ntl; } b =
          { y->dn, y->dn_s, P_off, P_lst, P_tl128, P_xh2, P_xd2, P_dn, INK_D, INK_FF, P_ntl128 };
        if (n_moex) { static float *xo; if (!xo) xo = dalloc((size_t)PT * INK_TOPK * INK_D * 4);
          __typeof__(b) c = b; c.out = xo;
          for (int i = 0; i < n_moex; i++) D(&k_moex[i][1], INK_D / (moex16[i] ? 256 : 128), nt128, moex16[i] ? 512 : 256, &c, sizeof c); }
        GB(); if (das == 16) D(&k_moe_dn_as16, INK_D / 256, nt128, 512, &b, sizeof b); else D(&k_moe_dn_as, INK_D / 128, nt128, 256, &b, sizeof b);
        DT(kxp, mt, INK_D / 128, &a_);
        if (mt16) { a_.tl = P_tl16B; a_.ntl = P_ntl16B; DT(&k_moe_mm_nv16, mt16, INK_D / 256, &a_); } GE();
      } else
      { mma a_ = { y->dn, y->dn_s, P_off, P_lst, P_tl, P_ntl, P_xq2, P_xd2, P_dn, INK_D, INK_FF, 0, NULL, NULL, (uint32_t)sw }; GB(); DT(kxp, mt, INK_D / 128, &a_);
        if (mt16) { a_.tl = P_tl16; a_.ntl = P_ntl16; DT(&k_moe_mm_nv16, mt16, INK_D / 256, &a_); } GE(); }
    }
  }
  conv_v(NULL, 0, y->fconv, NULL, slot, INK_CS_F, out, INK_D, 1, P_dn, P_ew, ffn_inp);   // combine + conv + residual
  return out;
}

// batched forward of the rows P_tok[0..T) (see B_nd / B_ns); the decode rows end with logits in M_lg and the argmax in M_tok
static void forward_v(uint32_t T) {
  { struct { const void *e; const float *w; const uint32_t *t; float *o; } a = { tok_embd, tok_norm, P_tok, P_x[0] }; D(&k_embed_b, T, 1, 256, &a, sizeof a); }
  float *cur = P_x[0];
  int v = 1;
  blist bl = { .n = 0 };
  for (uint32_t il = 0; il < INK_LS; il++) { cur = visit_b(il, il, il, cur, &bl, NULL, P_x[v], T); v++; }
  float *prelude = cur; const blist pre = bl;
  for (uint32_t pass = 0; pass < INK_NPASS; pass++) {
    blist bank = { .n = 0 }; float *bank_out = NULL;
    if (pass > 0) {
      for (int i = pre.n + 1; i < bl.n; i++) bank.b[bank.n++] = bl.b[i];
      bank_out = cur; cur = prelude; bl = pre;
    }
    for (uint32_t ip = INK_LS; ip < INK_LE; ip++) {
      const uint32_t slot = pass == 0 ? ip : INK_NPHYS + (pass - 1) * INK_NCORE + (ip - INK_LS);
      if (pass == 0) { cur = visit_b(ip, slot, ip, cur, &bl, NULL, P_x[v], T); v++; continue; }
      mix_b(bank.b, bank.n, bank_out, L[ip].msg_q, 4, P_msg, T);
      cur = visit_b(ip, slot, ip, cur, &bl, P_msg, P_x[v], T); v++;
    }
  }
  for (uint32_t il = INK_LE; il < INK_NPHYS; il++) { cur = visit_b(il, il, il, cur, &bl, NULL, P_x[v], T); v++; }
  if (B_nd) {   // head of the decode rows (rows [0, B_nd))
    mix_b(bl.b, bl.n, cur, out_res_q, 1, P_mb, B_nd);
    rms_b(P_mb, INK_D, out_norm, P_mn, B_nd);
    f2bf_b(P_mn, INK_D, P_b[0], B_nd, INK_D);
    gemm(P_b[0], lm_head, M_lg, INK_V, B_nd, INK_V, INK_D);
    { struct { float *l; uint32_t *t; uint32_t ld; } a = { M_lg, M_tok, INK_V }; D(&k_argmax_m, B_nd, 1, 1024, &a, sizeof a); }
  }
}
static void prefill_chunk(const uint32_t *tk, uint32_t T, uint32_t pos0) {
  memcpy(P_tok, tk, T * 4);
  B_nd = 0; B_ns = 1; sg_r0[0] = 0; sg_n[0] = T; sg_p0[0] = pos0; sg_kc[0] = kc; sg_vc[0] = vc; sg_cs[0] = cs;
  forward_v(T);
}
static void prefill(const uint32_t *tk, uint32_t n, uint32_t pos0) {
  const uint32_t ch = PT < swr - 1024 ? PT : swr - 1024;   // the ring must hold the window + one chunk
  for (uint32_t off = 0; off < n; off += ch) { prefill_chunk(tk + off, n - off < ch ? n - off : ch, pos0 + off); hd_finish(q); }
}
static void prefill_alloc(void) {
  for (int i = 0; i < INK_NSLOT + 2; i++) P_x[i] = dalloc((size_t)PT * INK_D * 4);
  P_mix = dalloc((size_t)PT * 3 * INK_D * 4); P_msg = dalloc((size_t)PT * 4 * INK_D * 4);
  for (int j = 0; j < 3; j++) { P_in[j] = dalloc((size_t)PT * INK_D * 4); P_n[j] = dalloc((size_t)PT * INK_D * 4); }
  for (int j = 0; j < 3; j++) P_b[j] = dalloc((size_t)PT * INK_D * 2 + 64);
  P_ob = dalloc((size_t)PT * INK_QD * 2 + 64); P_ch = dalloc((size_t)PT * INK_RANK * 4); P_xq2 = dalloc((size_t)PT * INK_TOPK * INK_FF + 64); P_xd2 = dalloc((size_t)PT * INK_TOPK * INK_FF / 32 * 4 + 64); P_crr = dalloc((size_t)PT * 2 * 4); P_cc = dalloc((size_t)(PT * INK_TOPK / 256 + 1) * INK_NE * 4);
  P_Q = dalloc((size_t)PT * INK_QD * 4); P_Kp = dalloc((size_t)PT * INK_KVD * 4); P_Vp = dalloc((size_t)PT * INK_KVD * 4);
  P_K = dalloc((size_t)PT * INK_KVD * 4); P_V = dalloc((size_t)PT * INK_KVD * 4); P_R = dalloc((size_t)PT * 384 * 4); P_S = dalloc((size_t)PT * INK_NH * 4);
  P_G = dalloc((size_t)PT * INK_QD * 4); P_dk = dalloc((size_t)PT * 32 * 4); P_dv = dalloc((size_t)PT * 32 * 4);
  P_qo = dalloc((size_t)PT * INK_QD * 4); P_tab = dalloc((size_t)PT * INK_NH * (INK_EXT + 1) * 4); P_o = dalloc((size_t)PT * INK_QD * 4);
  P_a = dalloc((size_t)PT * INK_D * 4); P_ffi = dalloc((size_t)PT * INK_D * 4); P_mb = dalloc((size_t)PT * INK_D * 4); P_mn = dalloc((size_t)PT * INK_D * 4);
  P_rl = dalloc((size_t)PT * INK_NE * 4); P_ew = dalloc((size_t)PT * INK_TOPK * 4); P_sel = dalloc((size_t)PT * INK_TOPK * 4);
  P_cnt = dalloc(INK_NE * 4); P_off = dalloc((INK_NE + 1) * 4); P_tl = dalloc((PT * INK_TOPK / 64 + INK_NE) * 4); P_ntl = dalloc(64); P_tl16 = dalloc((5 * INK_NE) * 4); P_ntl16 = dalloc(64); P_lst = dalloc((size_t)PT * INK_TOPK * 4);
  P_gu = dalloc((size_t)PT * INK_TOPK * 2 * INK_FF * 4); P_act = dalloc((size_t)PT * INK_TOPK * INK_FF * 4);
  P_dn = dalloc((size_t)PT * INK_TOPK * INK_D * 4); P_moe = dalloc((size_t)PT * INK_D * 4);
  P_xq = dalloc((size_t)PT * INK_TOPK * INK_FF + (size_t)PT * INK_D); P_xd = dalloc(((size_t)PT * INK_TOPK * INK_FF + (size_t)PT * INK_D) / 32 * 4);
  hd_buf tb; if (hd_alloc(dev, PT * 4, HD_MEM_UNCACHED, &tb)) DIE("tok buf"); P_tok = tb.ptr;
}

static void reset_state(void) {
  for (uint32_t s = 0; s < INK_NSLOT; s++) memset(cs[s], 0, (size_t)INK_CS_N * 3 * 4);
}

// ============================================================ sessions (independent sequences) + batched decode
typedef struct { _Float16 *kc[INK_NSLOT], *vc[INK_NSLOT]; float *cs[INK_NSLOT]; uint32_t pos, pend; } sess;
static sess *SS; static uint32_t NSESS;
static size_t sess_bytes(void) { return ((size_t)40 * swr + (size_t)8 * sctx) * INK_KVD * 2 * 2 + (size_t)INK_NSLOT * (INK_CS_N * 3 * 4 + 256) + 4096; }
static void sess_alloc(uint32_t n) {
  SS = calloc(n, sizeof *SS); NSESS = n;
  for (uint32_t i = 0; i < n; i++)
    for (uint32_t s = 0; s < INK_NSLOT; s++) {
      const uint32_t il = s < INK_NPHYS ? s : INK_LS + (s - INK_NPHYS) % INK_NCORE, rows = ink_is_swa(il) ? swr : sctx;
      SS[i].kc[s] = dalloc((size_t)rows * INK_KVD * 2); SS[i].vc[s] = dalloc((size_t)rows * INK_KVD * 2);
      SS[i].cs[s] = dalloc((size_t)INK_CS_N * 3 * 4);
    }
}
static void sess_use(uint32_t i) { memcpy(kc, SS[i].kc, sizeof kc); memcpy(vc, SS[i].vc, sizeof vc); memcpy(cs, SS[i].cs, sizeof cs); }
static void sess_reset(uint32_t i) { for (uint32_t s = 0; s < INK_NSLOT; s++) memset(SS[i].cs[s], 0, (size_t)INK_CS_N * 3 * 4); SS[i].pos = 0; }
// prompt: all but the last token through the prefill; the last one is the pending input of the next decode step
static void sess_feed(uint32_t i, const uint32_t *tk, uint32_t n) {
  sess_use(i);
  if (n > 1) prefill(tk, n - 1, SS[i].pos);
  SS[i].pos += n - 1; SS[i].pend = tk[n - 1];
}
// decode rows [0, S) of the next batched forward: the pending tokens of the sessions sid[0..S)
static void set_decode_rows(const uint32_t *sid, uint32_t S) {
  M_maxpos = 0;
  for (uint32_t r = 0; r < S; r++) {
    const sess *e = &SS[sid[r]];
    P_tok[r] = e->pend; M_pos[r] = e->pos; if (e->pos > M_maxpos) M_maxpos = e->pos;
    for (uint32_t sl = 0; sl < INK_NSLOT; sl++) {
      M_kct[(size_t)sl * SMAX + r] = (uint64_t)(uintptr_t)e->kc[sl]; M_vct[(size_t)sl * SMAX + r] = (uint64_t)(uintptr_t)e->vc[sl];
      M_cst[(size_t)sl * SMAX + r] = (uint64_t)(uintptr_t)e->cs[sl];
    }
  }
  B_nd = S;
}
// prefill segment of session i after the rows already in the batch (T): n tokens tk[0..n) from its position
static uint32_t add_segment(uint32_t i, const uint32_t *tk, uint32_t n, uint32_t T) {
  if (B_ns >= MAXSEG) DIE("too many segments");
  memcpy(P_tok + T, tk, (size_t)n * 4);
  sg_r0[B_ns] = T; sg_n[B_ns] = n; sg_p0[B_ns] = SS[i].pos; sg_kc[B_ns] = SS[i].kc; sg_vc[B_ns] = SS[i].vc; sg_cs[B_ns] = SS[i].cs; B_ns++;
  SS[i].pos += n;
  return T + n;
}
static void forward_m(uint32_t S) { B_ns = 0; forward_v(S); }   // rows = sessions; P_tok / M_pos / tables set by set_decode_rows()
// one greedy decode step for the sessions sid[0..S): feeds each pending token, leaves the next one pending
static void step(const uint32_t *sid, uint32_t S) {
  set_decode_rows(sid, S);
  forward_m(S); hd_finish(q);
  for (uint32_t r = 0; r < S; r++) { sess *e = &SS[sid[r]]; e->pos++; e->pend = M_tok[r]; }
}
// prompts of the sessions sid[0..S) (tk[r], n[r] tokens, the last one left pending) through shared batches of up to PT
// rows: one segment per session and batch, at most the ring limit swr - 1024, a multiple of 16 unless it ends the prompt
// (the attention tiles then sit where the one-sequence prefill puts them)
static void prefill_multi(const uint32_t *sid, uint32_t S, const uint32_t *const *tk, const uint32_t *n) {
  uint32_t *fed = calloc(S, 4);
  for (;;) {
    uint32_t T = 0; B_nd = 0; B_ns = 0;
    for (uint32_t r = 0; r < S && T < PT && B_ns < MAXSEG; r++) {
      const uint32_t todo = n[r] - 1 - fed[r];
      if (!todo) continue;
      uint32_t k = todo < swr - 1024 ? todo : swr - 1024;
      if (k > PT - T) k = PT - T;
      if (k < todo) k &= ~15u;
      if (!k) continue;
      T = add_segment(sid[r], tk[r] + fed[r], k, T); fed[r] += k;
    }
    if (!T) break;
    forward_v(T); hd_finish(q);
  }
  for (uint32_t r = 0; r < S; r++) SS[sid[r]].pend = tk[r][n[r] - 1];
  free(fed);
}
static void ms_alloc(uint32_t smax) {
  SMAX = smax;
  hd_buf b; const size_t tb = (size_t)INK_NSLOT * smax * 8;
  if (hd_alloc(dev, 3 * tb + 2 * smax * 4 + 4096, HD_MEM_UNCACHED, &b)) DIE("ms tables");
  M_kct = b.ptr; M_vct = M_kct + (size_t)INK_NSLOT * smax; M_cst = M_vct + (size_t)INK_NSLOT * smax;
  M_pos = (uint32_t *)(M_cst + (size_t)INK_NSLOT * smax); M_tok = M_pos + smax;
  M_lg = dalloc((size_t)smax * INK_V * 4); M_sbuf = dalloc((size_t)smax * INK_NH * sctx * 4);
}


// ============================================================ chat
#define TOK_SYS 200002u
#define TOK_USER 200000u
#define TOK_MODEL 200001u
#define TOK_TEXT 200004u
#define TOK_THINK 200008u
#define TOK_END 200010u
#define TOK_EOS 200006u
static const struct llama_vocab *vocab;
static void quiet_log(enum ggml_log_level l, const char *t, void *u) { (void)l; (void)t; (void)u; }
static int tokenize(const char *text, uint32_t *out, int cap) {
  int n = llama_tokenize(vocab, text, (int32_t)strlen(text), (llama_token *)out, cap, false, true);
  if (n < 0) DIE("prompt too long");
  return n;
}
static uint64_t rng = 88172645463325252ull;
static double urand(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (rng >> 11) * (1.0 / 9007199254740992.0); }
// sample from the softcapped logits (k_argmax wrote them for i < VU); temp 0 -> argmax
static uint32_t sample(float temp, float min_p) {
  const uint32_t am = outtok[0];
  if (temp <= 0.0f) return am;
  const float mx = logits[am];
  static float pr[INK_VU];
  double sum = 0;
  const float thr = min_p > 0 ? logf(min_p) : -1e30f;   // p/pmax >= min_p  <=>  (l - mx)/temp >= log(min_p)
  for (uint32_t i = 0; i < INK_VU; i++) {
    const float z = (logits[i] - mx) / temp;
    pr[i] = z >= thr && (head_all || head_flag[i]) ? expf(z) : 0.0f;
    sum += pr[i];
  }
  double r = urand() * sum;
  for (uint32_t i = 0; i < INK_VU; i++) { r -= pr[i]; if (r <= 0) return i; }
  return am;
}
static uint32_t pos_c, pending;
static void turn(const uint32_t *toks, int n, int max_gen, int first, float temp, float min_p, int show_think) {
  static uint32_t P[INK_MAXCTX + 1];
  uint32_t np = 0;
  if (!first) P[np++] = pending;
  for (int i = 0; i < n; i++) P[np++] = toks[i];
  if (pos_c + np + (uint32_t)max_gen >= INK_MAXCTX) { printf("[context full — /reset]\n"); return; }
  double t0 = now();
  if (np > 1) prefill(P, np - 1, pos_c);
  pos_c += np - 1;
  forward(P[np - 1], pos_c++); hd_finish(q);
  double t1 = now();
  int ngen = 0, thinking = 0;
  char piece[256];
  for (;;) {
    const uint32_t t = sample(temp, min_p);
    ngen++;
    pending = t;
    if (t == TOK_EOS || ngen >= max_gen) break;
    if (t == TOK_THINK) { thinking = 1; if (show_think) { fputs("\033[2m", stdout); fflush(stdout); } }
    else if (t == TOK_END) { if (thinking && show_think) { fputs("\033[0m\n", stdout); fflush(stdout); } thinking = 0; }
    else if (t == TOK_TEXT || t == TOK_MODEL) { }
    else if (!thinking || show_think) {
      int k = llama_token_to_piece(vocab, (llama_token)t, piece, sizeof piece, 0, false);
      if (k > 0) { fwrite(piece, 1, (size_t)k, stdout); fflush(stdout); }
    }
    forward(t, pos_c++); hd_finish(q);
  }
  double t2 = now();
  fprintf(stderr, "\n\033[2m[prompt %u tok %.0f tok/s | gen %d tok %.1f tok/s | ctx %u]\033[0m\n", np,
          np / (t1 - t0), ngen, ngen > 1 ? (ngen - 1) / (t2 - t1) : 0.0, pos_c);
}
#include "ink_serve.h"

static void chat(int argc, char **argv) {
  float temp = 0.7f, min_p = 0.05f; int max_gen = 4096, show_think = 1; const char *once = NULL, *sys = NULL, *effort = "0";
  for (int i = 0; i < argc; i++) {
    if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--min-p") && i + 1 < argc) min_p = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--effort") && i + 1 < argc) effort = argv[++i];
    else if (!strcmp(argv[i], "--hide-think")) show_think = 0;
    else if (!strcmp(argv[i], "-n") && i + 1 < argc) max_gen = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-p") && i + 1 < argc) once = argv[++i];
    else if (!strcmp(argv[i], "-s") && i + 1 < argc) sys = argv[++i];
  }
  head_delta = temp <= 0 ? 0.0f : min_p > 0 ? temp * logf(1.0f / min_p) : -1.0f;   // sampling window for the head screening
  rng ^= (uint64_t)time(NULL) * 2654435761ull;
  static uint32_t toks[INK_MAXCTX];
  static char text[65536], line[16384];
  int first = 1;
  reset_state(); pos_c = 0;
  if (!once) fprintf(stderr, "halo chat — Inkling-2-Mini on Strix Halo (temp %.2f, min_p %.2f, effort %s). /reset, /quit\n", temp, min_p, effort);
  for (;;) {
    const char *msg = once;
    if (!msg) {
      fprintf(stderr, "\033[1m> \033[0m"); fflush(stderr);
      if (!fgets(line, sizeof line, stdin)) break;
      line[strcspn(line, "\n")] = 0;
      if (!strcmp(line, "/quit")) break;
      if (!strcmp(line, "/reset")) { reset_state(); pos_c = 0; first = 1; continue; }
      if (!line[0]) continue;
      msg = line;
    }
    int off = 0;
    if (first && sys) off += snprintf(text + off, sizeof text - off, "<|message_system|><|content_text|>%s<|end_message|>", sys);
    if (first) off += snprintf(text + off, sizeof text - off, "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>", effort);
    off += snprintf(text + off, sizeof text - off, "<|message_user|><|content_text|>%s<|end_message|><|message_model|>", msg);
    int n = tokenize(text, toks, INK_MAXCTX);
    turn(toks, n, max_gen, first, temp, min_p, show_think);
    first = 0;
    if (once) break;
  }
}

// INK_EXPSTAT: can the BF16 tensors be packed losslessly at 12 bits (sign, 4-bit exponent delta, 7-bit mantissa)?
static void expstat(const char *nm, const uint16_t *w, size_t rows, size_t K) {
  size_t nblk = 0, esc_row = 0, esc_blk = 0, esc_blk3 = 0, zeros = 0;
  for (size_t r = 0; r < rows; r++) {
    const uint16_t *row = w + r * K;
    int rmax = 0;
    for (size_t k = 0; k < K; k++) { const int e = (row[k] >> 7) & 0xff; if (e > rmax) rmax = e; }
    for (size_t b = 0; b + 32 <= K; b += 32) {
      int bmax = 0, er = 0, eb = 0, eb3 = 0;
      for (int i = 0; i < 32; i++) { const int e = (row[b + i] >> 7) & 0xff; if (e > bmax) bmax = e; }
      for (int i = 0; i < 32; i++) {
        const uint16_t v = row[b + i]; const int e = (v >> 7) & 0xff;
        if ((v & 0x7fff) == 0) { zeros++; continue; }
        if (rmax - e > 14) er = 1;
        if (bmax - e > 14) eb = 1;
        if (bmax - e > 6) eb3 = 1;
      }
      nblk++; esc_row += er; esc_blk += eb; esc_blk3 += eb3;
    }
  }
  const double fr = (double)esc_row / nblk, fb = (double)esc_blk / nblk, f3 = (double)esc_blk3 / nblk;
  fprintf(stderr, "%-22s zeros %.1e | row-base 4b: esc %.4f -> %.2f bits | blk-base 4b: esc %.4f -> %.2f bits | blk-base 3b: esc %.3f -> %.2f bits\n", nm,
          (double)zeros / (rows * K), fr, 12 * (1 - fr) + 16 * fr + 1.0 / 32, fb, 12.25 * (1 - fb) + 16.25 * fb, f3, 11.25 * (1 - f3) + 16.25 * f3);
}

int main(int argc, char **argv) {
  if (argc < 4) DIE("usage: ink model.gguf ink.hsaco chat [--temp T] [--min-p P] [--effort E] [--hide-think] [-n N] [-p prompt] [-s system]\n"
                    "       ink model.gguf ink.hsaco <n_gen> tok0 [tok1 ...]");
  gguf_open(&G, argv[1]);
  dev = hd_open();
  q = hd_queue_create(dev);
  const size_t wbytes = G.size - G.data_off;
  uint32_t ms_n = getenv("INK_MS") ? (uint32_t)atoi(getenv("INK_MS")) : 0;   // INK_MS=S: S independent sessions, batched decode
  if (ms_n) sctx = getenv("INK_SCTX") ? (uint32_t)atoi(getenv("INK_SCTX")) : 8192;
  const int serving = !strcmp(argv[3], "serve");
  if (serving) {   // serve [--sessions N] [--ctx C]
    ms_n = 16; sctx = 8192;
    for (int i = 4; i < argc; i++) {
      if (!strcmp(argv[i], "--sessions") && i + 1 < argc) ms_n = (uint32_t)atoi(argv[++i]);
      else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) sctx = (uint32_t)atoi(argv[++i]);
    }
    if (sctx < 2048 || sctx > INK_MAXCTX) DIE("--ctx must be in [2048, %u]", INK_MAXCTX);
    S_nsess = ms_n;
  }
  if (ms_n) { swr = 2048; if (ms_n > PT || ms_n < 1) DIE("sessions must be in [1, %u]", PT); }
  const size_t extra = ((size_t)40 * swr + (size_t)8 * sctx) * INK_KVD * 2 * 2 + ((size_t)1024 << 20) + (size_t)INK_V * INK_D + ((size_t)16 << 20) + ((size_t)9 << 30) + (size_t)PT * ((size_t)3 << 20);
  const size_t ms_extra = ms_n ? ms_n * sess_bytes() + (size_t)ms_n * INK_V * 4 + (size_t)ms_n * INK_NH * sctx * 4 + ((size_t)64 << 20) : 0;
  if (hd_alloc(dev, wbytes + extra + ms_extra, HD_MEM_CACHED, &arena)) DIE("arena alloc (%zu MiB)", (wbytes + extra) >> 20);
  double t0 = now();
  wbase = dalloc(wbytes);
  {   // copy the data section in chunks (page cache -> GTT)
    int fd = open(argv[1], O_RDONLY);
    const size_t CH = (size_t)256 << 20;
    for (size_t o = 0; o < wbytes; o += CH) {
      const size_t n = wbytes - o < CH ? wbytes - o : CH;
      ssize_t r = pread(fd, wbase + o, n, (off_t)(G.data_off + o));
      if (r != (ssize_t)n) DIE("read");
    }
    close(fd);
  }
  fprintf(stderr, "load: %.1f s (%.1f GiB)\n", now() - t0, wbytes / 1073741824.0);
  load_model();
  if (!getenv("INK_NO_P12")) {   // lossless 12-bit copies of the BF16 matrices read by decode
    const double tpk = now(); const size_t a0 = arena_off;
    for (uint32_t l = 0; l < INK_NPHYS; l++) {
      layer *y = &L[l];
      y->pq = pack12(y->wq, INK_QD, INK_D, 0); y->pgate = pack12(y->wgate, INK_QD, INK_D, 0); y->po = pack12(y->wo, INK_D, INK_QD, 0);
      y->pkk = pack12(y->wk, INK_KVD, INK_D, 0); y->pv = pack12(y->wv, INK_KVD, INK_D, 0); y->prel = pack12(y->wrel, INK_NREL * INK_NH, INK_D, 0);
      if (y->exp_bf16) { y->pgu = pack12(y->gu, (size_t)INK_NE * 2 * INK_FF, INK_D, 1); y->pdn = pack12(y->dn, (size_t)INK_NE * INK_D, INK_FF, 1); }
    }
    fprintf(stderr, "pack12: %.1f s (%.2f GiB)\n", now() - tpk, (arena_off - a0) / 1073741824.0);
  }
  if (!getenv("INK_NO_G16")) for (uint32_t l = 0; l < INK_NPHYS; l++) {   // router weights: f32 holding bf16 values -> a bf16 copy for decode
    const uint32_t *u = (const uint32_t *)L[l].gate_inp; const size_t n = (size_t)INK_NE * INK_D; size_t nz = 0;
    for (size_t i = 0; i < n; i++) nz += (u[i] & 0xffff) != 0;
    if (nz) continue;
    uint16_t *g = dalloc(n * 2); for (size_t i = 0; i < n; i++) g[i] = (uint16_t)(u[i] >> 16);
    L[l].gate16 = g;
  }
  if (getenv("INK_EXPSTAT")) {
    for (int l = 0; l < 24; l += 11) {
      char nm[32];
      snprintf(nm, 32, "L%d wq", l); expstat(nm, L[l].wq, INK_QD, INK_D);
      snprintf(nm, 32, "L%d wgate", l); expstat(nm, L[l].wgate, INK_QD, INK_D);
      snprintf(nm, 32, "L%d wo", l); expstat(nm, L[l].wo, INK_D, INK_QD);
      snprintf(nm, 32, "L%d wk", l); expstat(nm, L[l].wk, INK_KVD, INK_D);
      snprintf(nm, 32, "L%d wv", l); expstat(nm, L[l].wv, INK_KVD, INK_D);
    }
    expstat("L22 gate_up (4 exp)", L[22].gu, 4 * 2 * INK_FF, INK_D);
    expstat("L22 down (4 exp)", L[22].dn, 4 * INK_D, INK_FF);
    expstat("lm_head (20k rows)", lm_head, 20000, INK_D);
    return 0;
  }
  for (uint32_t s = 0; s < INK_NSLOT; s++) {
    const uint32_t il = s < INK_NPHYS ? s : INK_LS + (s - INK_NPHYS) % INK_NCORE, rows = ink_is_swa(il) ? swr : sctx;
    kc[s] = dalloc((size_t)rows * INK_KVD * 2);
    vc[s] = dalloc((size_t)rows * INK_KVD * 2);
    cs[s] = dalloc((size_t)INK_CS_N * 3 * 4);
  }
  for (int i = 0; i < INK_NSLOT + 2; i++) xcur[i] = dalloc(INK_D * 4);
  mixb = dalloc(4 * INK_D * 4); msgs = dalloc(4 * INK_D * 4); ctlh = dalloc(3 * INK_RANK * 4);
  for (int j = 0; j < 3; j++) { inb[j] = dalloc(INK_D * 4); nb[j] = dalloc(INK_D * 4); }
  Qb = dalloc(INK_QD * 4); Kp = dalloc(INK_KVD * 4); Vp = dalloc(INK_KVD * 4); Kb = dalloc(INK_KVD * 4); Vb = dalloc(INK_KVD * 4);
  Rb = dalloc(INK_NREL * INK_NH * 4); Sb = dalloc(INK_NH * 4); Gb = dalloc(INK_QD * 4); dynk = dalloc(32 * 4); dynv = dalloc(32 * 4);
  qo = dalloc(INK_QD * 4); table = dalloc(INK_NH * (INK_EXT + 1) * 4); ob = dalloc(INK_QD * 4); ab = dalloc(INK_D * 4);
  ffi = dalloc(INK_D * 4); mb = dalloc(INK_D * 4); mn = dalloc(INK_D * 4);
  rlog = dalloc(INK_NE * 4); ew = dalloc(INK_TOPK * 4); sel = dalloc(INK_TOPK * 4);
  gub = dalloc(INK_TOPK * 2 * INK_FF * 4); actb = dalloc(INK_TOPK * INK_FF * 4); dnb = dalloc(INK_TOPK * INK_D * 4); moe = dalloc(INK_D * 4);
  xq = dalloc(INK_TOPK * INK_FF + INK_D); xd = dalloc((INK_TOPK * INK_FF + INK_D) / 32 * 4);
  logits = dalloc((size_t)INK_V * 4);
  head_h = dalloc((size_t)INK_V * INK_D / 8 * 5 + 64); head_l = dalloc((size_t)INK_V * INK_D / 8 * 3 + 64); head_sc = dalloc((size_t)INK_V * 4);
  head_bd1 = dalloc((size_t)INK_V * 4); head_bd = dalloc((size_t)INK_V * 4);
  head_ap = dalloc((size_t)INK_V * 4); head_thr = dalloc(64); head_thr1 = dalloc(64); head_flag = dalloc(INK_V);
  xpb = dalloc((size_t)INK_TOPK * INK_FF * 4 + 4096); attn_s = dalloc((size_t)INK_NH * INK_MAXCTX * 4);
  hd_buf ub; if (hd_alloc(dev, 4096, HD_MEM_UNCACHED, &ub)) DIE("ub"); tokb = ub.ptr; outtok = tokb + 16;
  prefill_alloc();

  hd_code *code = hd_load(dev, argv[2]); g_code = code;
  struct { hd_kernel *k; const char *n; } ks[] = {
    { &k_embed, "k_embed" }, { &k_rmsnorm, "k_rmsnorm" }, { &k_mix, "k_mix" }, { &k_control, "k_control" }, { &k_mv_bf16, "k_mv_bf16" },
    { &k_mv_f32, "k_mv_f32" }, { &k_conv, "k_conv" }, { &k_prep, "k_prep" }, { &k_attn, "k_attn" }, { &k_gate, "k_gate" }, { &k_add, "k_add" },
    { &k_router, "k_router" }, { &k_q8, "k_q8" }, { &k_mv_nvfp4, "k_mv_nvfp4" }, { &k_mv_bf16x, "k_mv_bf16x" }, { &k_situ, "k_situ" },
    { &k_combine, "k_combine" }, { &k_argmax, "k_argmax" }, { &k_ctl_h, "k_ctl_h" }, { &k_ctl_o, "k_ctl_o" }, { &k_head_q, "k_head_q" }, { &k_head_s1, "k_head_s1" }, { &k_head_t1, "k_head_t1" }, { &k_head_s2, "k_head_s2" }, { &k_xperm, "k_xperm" }, { &k_head_t, "k_head_t" }, { &k_head_x, "k_head_x" }, { &k_mv_p12, "k_mv_p12" }, { &k_mv_p12x, "k_mv_p12x" },
    { &k_embed_b, "k_embed_b" }, { &k_rmsnorm_b, "k_rmsnorm_b" }, { &k_mix_b, "k_mix_b" }, { &k_control_b, "k_control_b" },
    { &k_gemm_bf16, "k_gemm_bf16" }, { &k_mv_f32_b, "k_mv_f32_b" }, { &k_conv_b, "k_conv_b" }, { &k_prep_b, "k_prep_b" },
    { &k_attn_b, "k_attn_b" }, { &k_gate_b, "k_gate_b" }, { &k_router_b, "k_router_b" }, { &k_moe_sort, "k_moe_sort" },
    { &k_moe_nvfp4_b, "k_moe_nvfp4_b" }, { &k_moe_bf16_b, "k_moe_bf16_b" }, { &k_situ_b, "k_situ_b" }, { &k_combine_b, "k_combine_b" }, { &k_moe_tiles, "k_moe_tiles" }, { &k_moe_mm_nv, "k_moe_mm_nv" }, { &k_moe_mm_bf, "k_moe_mm_bf" }, { &k_fa_b, "k_fa_b" }, { &k_moe_mm_nv16, "k_moe_mm_nv16" }, { &k_moe_mm_bf16, "k_moe_mm_bf16" },  { &k_f2bf_b, "k_f2bf_b" }, { &k_gemm_bb, "k_gemm_bb" }, { &k_ctl_h_b, "k_ctl_h_b" }, { &k_ctl_o_b, "k_ctl_o_b" }, { &k_attn_g, "k_attn_g" }, { &k_conv_p, "k_conv_p" }, { &k_router_mm, "k_router_mm" }, { &k_sort_count, "k_sort_count" }, { &k_sort_scan, "k_sort_scan" }, { &k_sort_scatter, "k_sort_scatter" }, { &k_ctl_o_t, "k_ctl_o_t" }, { &k_moe_gu_nv, "k_moe_gu_nv" }, { &k_moe_gu_nv16, "k_moe_gu_nv16" }, { &k_rmsnorm_bb, "k_rmsnorm_bb" }, { &k_prep_m, "k_prep_m" }, { &k_attn_m, "k_attn_m" }, { &k_attn_mg, "k_attn_mg" }, { &k_argmax_m, "k_argmax_m" }, { &k_cand_m, "k_cand_m" }, { &k_gemm_sk16, "k_gemm_sk16" }, { &k_gemm_sk32, "k_gemm_sk32" }, { &k_gemm_sk64, "k_gemm_sk64" }, { &k_gemm_skp16, "k_gemm_skp16" }, { &k_gemm_skp32, "k_gemm_skp32" }, { &k_gemm_skp64, "k_gemm_skp64" }, { &k_situ_q8, "k_situ_q8" }, { &k_comb_conv, "k_comb_conv" }, { &k_attn_m3s, "k_attn_m3s" }, { &k_attn_m3f, "k_attn_m3f" }, { &k_fa_d, "k_fa_d" }, { &k_tab_d, "k_tab_d" }, { &k_q2h, "k_q2h" }, { &k_mixn, "k_mixn" }, { &k_touch, "k_touch" }, { &k_prep2, "k_prep2" }, { &k_mv_h16, "k_mv_h16" }, { &k_mix1, "k_mix1" }, { &k_rmsn, "k_rmsn" } };
  for (size_t i = 0; i < sizeof ks / sizeof *ks; i++) { if (hd_kernel_get(code, ks[i].n, ks[i].k)) DIE("kernel %s missing", ks[i].n); kpgm[nkpgm++] = ks[i].k->pgm; }
  { static const char *more[] = { "k_bw", "k_bw32", "k_bw4", "k_mmx1", "k_mmx2", "k_mmx4", "k_mmx5", "k_mmx8", "k_mmx14", "k_mmxd", "k_mmxd2" };
    for (size_t i = 0; i < sizeof more / sizeof *more; i++) { hd_kernel t; if (!hd_kernel_get(code, more[i], &t)) kpgm[nkpgm++] = t.pgm; }
    if (getenv("INK_KSIZE")) for (size_t i = 0; i < sizeof ks / sizeof *ks; i++) { uint64_t end = ks[i].k->pgm + 65536; for (int j = 0; j < nkpgm; j++) if (kpgm[j] > ks[i].k->pgm && kpgm[j] < end) end = kpgm[j];
      fprintf(stderr, "%-16s %6lu bytes of code\n", ks[i].n, (unsigned long)(end - ks[i].k->pgm)); } }
  {   // hand-written assembly kernels: <dir>/ink_asm.hsaco next to ink.hsaco
    char ap[4096]; snprintf(ap, sizeof ap, "%s", argv[2]);
    char *sl = strrchr(ap, '/'); snprintf(sl ? sl + 1 : ap, sizeof ap - (size_t)(sl ? sl + 1 - ap : 0), "ink_asm.hsaco");
    hd_code *ac = hd_load(dev, ap);
    if (hd_kernel_get(ac, "k_gemm_as", &k_gemm_as)) DIE("kernel k_gemm_as missing in %s", ap);
    if (hd_kernel_get(ac, "k_moe_dn_as", &k_moe_dn_as) || hd_kernel_get(ac, "k_moe_gu_as", &k_moe_gu_as)) DIE("kernel k_moe_*_as missing in %s", ap);
    // fast mode: relative table in f16 (k_tab_h / k_fa_h), +0.3-0.6 % of prefill. INK_FAST_TAB=0 / 1 forces it off / on
    fast_tab = getenv("INK_FAST_TAB") ? atoi(getenv("INK_FAST_TAB")) != 0 : getenv("INK_FAST") != NULL;
    if (fast_tab && (hd_kernel_get(code, "k_tab_h", &k_tab_h) || hd_kernel_get(code, "k_fa_h", &k_fa_h))) DIE("k_tab_h / k_fa_h");
    fast_as = getenv("INK_FAST") && !getenv("INK_FAST_BF");   // fast mode: block scale folded into f16 activations (k_q2hs, k_moe_*_fs)
    if (fast_as && (hd_kernel_get(ac, "k_moe_dn_fs", &k_moe_dn_as) || hd_kernel_get(ac, "k_moe_gu_fs", &k_moe_gu_as) || hd_kernel_get(code, "k_q2hs", &k_q2hs))) DIE("fast kernels missing");
    if (hd_kernel_get(ac, "k_moe_dn_as16", &k_moe_dn_as16) || hd_kernel_get(ac, "k_moe_gu_as16", &k_moe_gu_as16)) DIE("kernel k_moe_*_as16 missing in %s", ap);
    if (getenv("INK_MOE_X")) {   // timing variants of the assembly expert GEMM (MOE_VARS of gen_moe_asm.py), run on scratch outputs
      char b[256]; snprintf(b, sizeof b, "%s", getenv("INK_MOE_X"));
      for (char *t = strtok(b, ","); t && n_moex < 8; t = strtok(NULL, ","), n_moex++) {
        char nm[64]; snprintf(nm, 64, "k_moe_gu_%s", t); if (hd_kernel_get(ac, nm, &k_moex[n_moex][0])) DIE("kernel %s missing", nm);
        snprintf(nm, 64, "k_moe_dn_%s", t); if (hd_kernel_get(ac, nm, &k_moex[n_moex][1])) DIE("kernel %s missing", nm);
        moex16[n_moex] = strlen(t) > 2 && !strcmp(t + strlen(t) - 2, "16"); }
    }
  }
  if (!getenv("INK_HEAD_FULL")) {   // int8 screening copy of the lm_head
    struct { const void *w; uint8_t *h, *l; float *sc, *bd1, *bd2; float ql; } a = { lm_head, head_h, head_l, head_sc, head_bd1, head_bd, 127.0f };
    D(&k_head_q, (INK_V + 7) / 8, 1, 256, &a, sizeof a); hd_finish(q);
  }
  if (getenv("INK_MARGINS")) head_delta = -1.0f;

  if (serving) {
    llama_log_set(quiet_log, NULL);
    struct llama_model_params mp = llama_model_default_params(); mp.vocab_only = true;
    struct llama_model *vm = llama_model_load_from_file(argv[1], mp);
    if (!vm) DIE("vocab load failed");
    vocab = llama_model_get_vocab(vm);
    serve(argc - 4, argv + 4);
    return 0;
  }
  if (ms_n) {   // multi-session benchmark: INK_MS=S ink model hsaco n_gen tok... (the tokens are a pool the prompts are cut from)
    const uint32_t S = ms_n, ng = (uint32_t)atoi(argv[3]), np = (uint32_t)(argc - 4);
    static uint32_t pool[INK_MAXCTX]; for (uint32_t i = 0; i < np; i++) pool[i] = (uint32_t)atoi(argv[4 + i]);
    sess_alloc(S); ms_alloc(S);
    uint32_t *off = calloc(S, 4), *len = calloc(S, 4), *outs = calloc((size_t)S * ng, 4), *sid = calloc(S, 4);
    for (uint32_t i = 0; i < S; i++) {   // prompt i: a slice of the pool (whole pool when S == 1)
      const uint32_t ml = getenv("INK_MS_LEN") ? (uint32_t)atoi(getenv("INK_MS_LEN")) : 0;   // fixed prompt length (- 8 (i % 5))
      if (ml) { len[i] = ml - 8 * (i % 5) < np ? ml - 8 * (i % 5) : np; off[i] = np > len[i] ? (i * 131) % (np - len[i] + 1) : 0; }
      else if (S == 1 || np < 600) { off[i] = 0; len[i] = np + ng + 8 < sctx ? np : sctx - ng - 8; }   // within the session context
      else { off[i] = (i * 131) % (np - 500); len[i] = 48 + (i * 53) % 448; }
      sid[i] = i;
    }
    double t0 = now(); uint64_t ptok = 0;
    if (getenv("INK_MS_VAR")) {   // prompts packed into shared batches
      const uint32_t **tk = calloc(S, sizeof *tk);
      for (uint32_t i = 0; i < S; i++) { sess_reset(i); tk[i] = pool + off[i]; ptok += len[i]; }
      prefill_multi(sid, S, tk, len);
      free(tk);
    } else for (uint32_t i = 0; i < S; i++) { sess_reset(i); sess_feed(i, pool + off[i], len[i]); ptok += len[i]; }
    double t1 = now();
    uint32_t lh = 2166136261u;
    for (uint32_t k = 0; k < ng; k++) {
      step(sid, S); for (uint32_t i = 0; i < S; i++) outs[(size_t)i * ng + k] = SS[i].pend;
      if (k == 0 && getenv("INK_MS_HASH")) {   // logits of every session after the first step: any state difference shows
        const uint32_t *u = (const uint32_t *)M_lg;
        for (size_t j = 0; j < (size_t)S * INK_V; j++) lh = (lh ^ u[j]) * 16777619u;
      }
    }
    double t2 = now();
    if (getenv("INK_MS_HASH")) {
      uint32_t th = 2166136261u; for (size_t j = 0; j < (size_t)S * ng; j++) th = (th ^ outs[j]) * 16777619u;
      fprintf(stderr, "hash: logits(step 0) %08x tokens(all sessions) %08x\n", lh, th);
    }
    if (getenv("INK_PROF")) {   // per-kernel profile of one more batched step
      hd_buf pb; if (hd_alloc(dev, 65536 * 8, HD_MEM_UNCACHED, &pb)) DIE("prof"); prof_ts = pb.ptr;
      prof_n = 0; hd_timestamp(q, &prof_ts[0]); step(sid, S); prof_report(); prof_n = -1;
    }
    fprintf(stderr, "sessions %u: prefill %lu tok %.1f ms (%.0f tok/s) | decode %u steps %.1f ms: %.1f tok/s aggregate, %.1f tok/s per session\n",
            S, (unsigned long)ptok, (t1 - t0) * 1e3, ptok / (t1 - t0), ng, (t2 - t1) * 1e3, S * ng / (t2 - t1), ng / (t2 - t1));
    printf("tokens:"); for (uint32_t k = 0; k < ng; k++) printf(" %u", outs[k]); printf("\n");   // session 0
    if (getenv("INK_MS_CHECK")) {   // batch invariance: sessions 0, S/2, S-1 alone must give the same tokens
      const uint32_t chk[3] = { 0, S / 2, S - 1 };
      for (int c = 0; c < 3; c++) {
        const uint32_t i = chk[c];
        sess_reset(i); sess_feed(i, pool + off[i], len[i]);
        uint32_t bad = 0xffffffffu;
        for (uint32_t k = 0; k < ng; k++) { step(&i, 1); if (bad == 0xffffffffu && SS[i].pend != outs[(size_t)i * ng + k]) bad = k; }
        if (bad == 0xffffffffu) fprintf(stderr, "session %u alone: IDENTICAL (%u tokens)\n", i, ng);
        else fprintf(stderr, "session %u alone: first difference at %u\n", i, bad);
      }
    }
    return 0;
  }
  ink_fast = getenv("INK_FAST") != NULL;
  if (ink_fast && getenv("INK_FAST_BF")) {   // simulation of NPU-fed expert products: activations x block scale rounded to bf16
    const int h = atoi(getenv("INK_FAST_BF")) == 2;   // 2: rounded to f16 (11 bits) instead of bf16 (8 bits)
    if (hd_kernel_get(g_code, h ? "k_moe_mm_nvh" : "k_moe_mm_nvf", &k_moe_mm_nv) || hd_kernel_get(g_code, h ? "k_moe_mm_nvh16" : "k_moe_mm_nvf16", &k_moe_mm_nv16) ||
        hd_kernel_get(g_code, h ? "k_moe_gu_nvh" : "k_moe_gu_nvf", &k_moe_gu_nv) || hd_kernel_get(g_code, h ? "k_moe_gu_nvh16" : "k_moe_gu_nvf16", &k_moe_gu_nv16)) DIE("fast kernels");
  }
  if (getenv("INK_PP")) {   // prefill benchmark: INK_PP=n tokens (+ INK_PROF for per-kernel time)
    const uint32_t n = (uint32_t)atoi(getenv("INK_PP"));
    static uint32_t tk[INK_MAXCTX]; for (uint32_t i = 0; i < n; i++) tk[i] = 1000 + (i * 7919) % 150000;
    if (getenv("INK_PPFILE")) { FILE *f = fopen(getenv("INK_PPFILE"), "r"); if (!f) DIE("ppfile"); for (uint32_t i = 0; i < n; i++) if (fscanf(f, "%u", &tk[i]) != 1) DIE("ppfile: too few tokens"); fclose(f); }   // real prompt tokens (realistic expert routing)
    hd_buf pb; if (hd_alloc(dev, 65536 * 8, HD_MEM_UNCACHED, &pb)) DIE("prof"); prof_ts = pb.ptr;
    for (int r = 0; r < 2; r++) {
      reset_state();
      const int prof = getenv("INK_PROF") && r == 1;
      if (prof) { prof_n = 0; hd_timestamp(q, &prof_ts[0]); }
      double t1 = now(); prefill(tk, n, 0); hd_finish(q); double t2 = now();
      fprintf(stderr, "prefill %u tok: %.1f ms -> %.1f tok/s\n", n, (t2 - t1) * 1e3, n / (t2 - t1));
      if (prof) { prof_report(); prof_n = -1; }
    }
    return 0;
  }
  if (getenv("INK_F32STAT")) {   // are the f32 router weights exactly bf16 values ?
    for (uint32_t l = 0; l < INK_NPHYS; l += 5) { const uint32_t *u = (const uint32_t *)L[l].gate_inp; size_t nz = 0; for (size_t i = 0; i < (size_t)INK_NE * INK_D; i++) nz += (u[i] & 0xffff) != 0;
      fprintf(stderr, "L%u gate_inp: %zu of %u values need more than 16 bits\n", l, nz, INK_NE * INK_D); }
    return 0;
  }
  if (getenv("INK_UB")) {   // microbench of the small decode kernels: N back-to-back dispatches each (hot data)
    reset_state();
    for (int i = 0; i < 8; i++) { forward(1000 + i, i); hd_finish(q); }
    if (getenv("INK_MIXCHK")) {   // k_mix1 against k_mixn on the same inputs: raw mix and normed output, bit for bit
      float *oa = dalloc(INK_D * 4), *ob_ = dalloc(INK_D * 4), *ya = dalloc(INK_D * 4), *yb = dalloc(INK_D * 4);
      int nbad = 0, ncase = 0;
      for (int ns = 1; ns <= 7; ns++) for (int li = 1; li < 24; li++) for (int rot = 0; rot < 12; rot++) {
        struct { const float *s[7]; const float *query; float *out; const float *w[3]; float *y[3]; uint32_t ns, nq; } a;
        memset(&a, 0, sizeof a);
        for (int i = 0; i < ns; i++) a.s[i] = xcur[1 + (i * 5 + rot * 3 + li) % 40];
        a.query = rot & 1 ? L[li].ffn_res_q : L[li].attn_res_q; a.ns = (uint32_t)ns; a.nq = 1; a.w[0] = L[li].ffn_norm;
        a.out = oa; a.y[0] = ya; D(&k_mixn, 1, 1, 256, &a, sizeof a);
        a.out = ob_; a.y[0] = yb; D(&k_mix1, 1, 1, 256, &a, sizeof a);
        hd_finish(q); ncase++;
        int d1 = 0, d2 = 0; uint32_t f = 0; for (uint32_t i = 0; i < INK_D; i++) { const int x = memcmp(oa + i, ob_ + i, 4) != 0; if (x && !d1) f = i; d1 += x; d2 += memcmp(ya + i, yb + i, 4) != 0; }
        if ((d1 || d2) && nbad++ < 12) fprintf(stderr, "mixchk ns %d layer %d rot %d: %d mix values differ, %d normed values differ (first at %u: %a %a)\n", ns, li, rot, d1, d2, f, (double)oa[f], (double)ob_[f]);
      }
      fprintf(stderr, "mixchk: %d of %d cases differ\n", nbad, ncase);
      fprintf(stderr, "mixchk done\n");
      return 0;
    }
    for (int m = 0; m < 4; m++) {   // whole-token time (3 = all but the head): all kernels, only the streaming matvecs, only the rest (head excluded from 1 / 2)
      static const int ord[4] = { 0, 3, 1, 2 };   // the garbage-producing modes last
      d_only = ord[m]; uint32_t pos = 8;
      for (int i = 0; i < 4; i++) forward(1000 + i, pos++);
      hd_finish(q); double ta = now();
      for (int i = 0; i < 32; i++) { forward(2000 + i, pos++); hd_finish(q); }
      fprintf(stderr, "INK_ONLY %d: %.2f ms / token\n", d_only, (now() - ta) / 32 * 1e3);
    }
    {   // per-kernel time of the small kernels alone (mode 2 still set)
      hd_buf pb; if (hd_alloc(dev, 65536 * 8, HD_MEM_UNCACHED, &pb)) DIE("prof"); prof_ts = pb.ptr;
      prof_n = 0; hd_timestamp(q, &prof_ts[0]); forward(3000, 60); hd_finish(q); prof_report(); prof_n = -1;
    }
    d_only = 0;
    if (getenv("INK_BW")) {   // read bandwidth against the number of workgroups (cold: a new region each time)
      static const char *kn[3] = { "k_bw", "k_bw32", "k_bw4" };
      for (int v = 0; v < 3; v++) for (int hot = 0; hot < 2; hot++) {
        hd_kernel k_bw; if (hd_kernel_get(g_code, kn[v], &k_bw)) DIE("k_bw");
        const uint32_t st = v == 2 ? 4 : 1;
        for (uint32_t kb = 128; kb <= 512; kb *= 4) for (uint32_t g = 1; g <= 8; g *= 8) {
          const uint32_t nl = kb * 1024 / g / 4096 / st / 32 * 32; size_t off = 0; const int n = 2000;
          if (!nl) continue;
          hd_finish(q); double t0 = now();
          for (int i = 0; i < n; i++) { struct { const void *s; uint32_t *o; uint32_t nl; } a = { wbase + (1u << 30) + off, tokb + 32, nl }; D(&k_bw, g, 1, 256, &a, sizeof a); if (!hot) off += (size_t)3 << 20; }
          hd_finish(q); const double us = (now() - t0) / n * 1e6;
          fprintf(stderr, "bw %-6s %s %4u KB grid %2u: %.2f us (%.0f GB/s)\n", kn[v], hot ? "hot " : "cold", nl * g * 4 * st, g, us, nl * g * 4096.0 * st / us / 1e3);
        }
      }
      {   // does a k_touch (other workgroups) make a cold region hot for a following one-workgroup reader ?
        hd_kernel k_bw; if (hd_kernel_get(g_code, "k_bw32", &k_bw)) DIE("k_bw");
        for (int mode = 0; mode < 3; mode++) {   // 0: reader alone (cold), 1: touch then reader, 2: touch alone
          size_t off = 0; const int n = 2000; const uint32_t nl = 32;
          hd_finish(q); double t0 = now();
          for (int i = 0; i < n; i++) {
            const uint8_t *src = wbase + (1u << 30) + off; off += (size_t)3 << 20;
            if (mode) { tq(src, nl * 4096); tflush(); }
            if (mode < 2) { struct { const void *s; uint32_t *o; uint32_t nl; } a = { src, tokb + 32, nl }; D(&k_bw, 1, 1, 256, &a, sizeof a); }
          }
          hd_finish(q); fprintf(stderr, "bw touch test mode %d: %.2f us\n", mode, (now() - t0) / n * 1e6);
        }
      }
      return 0;
    }
    const int N = 4000; const layer *y = &L[8]; double t0;
#define UB(NAME, ...) do { hd_finish(q); t0 = now(); for (int i_ = 0; i_ < N; i_++) { __VA_ARGS__; } hd_finish(q); fprintf(stderr, "%-12s %.2f us\n", NAME, (now() - t0) / N * 1e6); } while (0)
    { struct { uint32_t *go; uint32_t nw; } n = { tokb + 64, 0 }; (void)n; }
    UB("rmsnorm", rms(xcur[3], y->ffn_norm, mn));
    blist bl = { .n = 0 }; bl.b[bl.n++] = xcur[1]; bl.b[bl.n++] = xcur[2];
    UB("mix(3)", mix(bl.b, bl.n, xcur[3], y->ffn_res_q, 1, mb));
    {   // fresh-output experiment: mixn reading a vector the previous dispatch (9 workgroups) just wrote, or an old one
      float *st7[6]; for (int i = 0; i < 6; i++) st7[i] = xcur[1 + i];
      const float *wn[1] = { y->ffn_norm }; float *yn[1] = { mn };
      UB("conv alone", conv_r(ab, y->aconv, NULL, cs[8] + INK_CS_A * 3, ffi, INK_D, 1, xcur[9]));
      UB("mixn alone (old cur)", mixn(st7, 3, xcur[10], y->ffn_res_q, 1, NULL, wn, yn));
      UB("conv; mixn(fresh)", conv_r(ab, y->aconv, NULL, cs[8] + INK_CS_A * 3, ffi, INK_D, 1, xcur[9]); mixn(st7, 3, ffi, y->ffn_res_q, 1, NULL, wn, yn));
      UB("conv; mixn(old)", conv_r(ab, y->aconv, NULL, cs[8] + INK_CS_A * 3, ffi, INK_D, 1, xcur[9]); mixn(st7, 3, xcur[10], y->ffn_res_q, 1, NULL, wn, yn));
      UB("mixn; rms(fresh)", mixn(st7, 3, xcur[10], y->ffn_res_q, 1, mb, NULL, NULL); rms(mb, y->ffn_norm, mn));
      UB("mixn; rms(old)", mixn(st7, 3, xcur[10], y->ffn_res_q, 1, mb, NULL, NULL); rms(xcur[11], y->ffn_norm, mn));
      UB("rms alone", rms(xcur[11], y->ffn_norm, mn));
    }
    UB("mv_f32", { struct { const float *w, *x; float *y; uint32_t n, k; } a = { y->gate_inp, mn, rlog, INK_NE, INK_D }; D(&k_mv_f32, INK_NE / 8, 1, 256, &a, sizeof a); });
    UB("router", { struct { const float *l, *b; uint32_t *sel; float *w; } a = { rlog, y->probs_b, sel, ew }; D(&k_router, 1, 1, 256, &a, sizeof a); });
    UB("conv", conv(ab, y->aconv, NULL, cs[8] + INK_CS_A * 3, ffi, INK_D, 1));
    UB("q8", { struct { const float *x; int8_t *q; float *d; uint32_t n; } a = { mn, xq, xd, INK_D }; D(&k_q8, INK_D / 256, 1, 256, &a, sizeof a); });
    UB("ctl_h", { struct { const float *cur, *msg; const uint16_t *d; float *h; } a = { xcur[3], msgs, y->cdown[0], ctlh }; D(&k_ctl_h, 8, 1, 256, &a, sizeof a); });
    UB("ctl_o", { struct { const float *cur, *msg; const uint16_t *g, *f; const float *h; float *out; } a = { xcur[3], msgs, y->cgain[0], y->cforget[0], ctlh, inb[0] }; D(&k_ctl_o, INK_D / 256, 1, 256, &a, sizeof a); });
    UB("mv wsink", mv(y->wsink, mn, Sb, INK_NH, INK_D));
    UB("mvp wk", mvp(&y->pkk, y->wk, mn, Kp, INK_KVD, INK_D));
    UB("mvp wq", mvp(&y->pq, y->wq, mn, Qb, INK_QD, INK_D));
    return 0;
  }
  if (getenv("INK_TG")) {   // decode profile: INK_TG=n tokens after a short prompt
    hd_buf pb; if (hd_alloc(dev, 65536 * 8, HD_MEM_UNCACHED, &pb)) DIE("prof"); prof_ts = pb.ptr;
    reset_state();
    uint32_t pos = 0;
    if (getenv("INK_TGCTX")) {   // profile after a context of n tokens
      const uint32_t n = (uint32_t)atoi(getenv("INK_TGCTX"));
      static uint32_t tk[INK_MAXCTX]; for (uint32_t i = 0; i < n; i++) tk[i] = 1000 + (i * 7919) % 150000;
    if (getenv("INK_PPFILE")) { FILE *f = fopen(getenv("INK_PPFILE"), "r"); if (!f) DIE("ppfile"); for (uint32_t i = 0; i < n; i++) if (fscanf(f, "%u", &tk[i]) != 1) DIE("ppfile: too few tokens"); fclose(f); }   // real prompt tokens (realistic expert routing)
      prefill(tk, n, 0); hd_finish(q); pos = n;
    }
    if (argc > 6) {   // real context: tokens given on the command line, profile the token after them
      static uint32_t tk[INK_MAXCTX]; const uint32_t n = (uint32_t)(argc - 5);
      for (uint32_t i = 0; i < n; i++) tk[i] = (uint32_t)atoi(argv[4 + i]);
      prefill(tk, n, 0); hd_finish(q); pos = n; outtok[0] = (uint32_t)atoi(argv[argc - 1]);
    } else
    for (int i = 0; i < 8; i++) { forward(1000 + i, pos++); hd_finish(q); }
    prof_n = 0; hd_timestamp(q, &prof_ts[0]);
    forward(outtok[0], pos++); hd_finish(q);
    prof_report(); prof_n = -1;
    return 0;
  }
  if (!strcmp(argv[3], "chat")) {
    llama_log_set(quiet_log, NULL);
    struct llama_model_params mp = llama_model_default_params(); mp.vocab_only = true;
    struct llama_model *vm = llama_model_load_from_file(argv[1], mp);
    if (!vm) DIE("vocab load failed");
    vocab = llama_model_get_vocab(vm);
    chat(argc - 4, argv + 4);
    return 0;
  }
  const int n_gen = atoi(argv[3]);
  const int np = argc - 4;
  reset_state();
  uint32_t pos = 0;
  dump_on = getenv("INK_DUMP") != NULL;
  double tp = now();
  if (getenv("INK_SEQ") || dump_on) {
    const int dump_at = dump_on && getenv("INK_DUMPAT") ? atoi(getenv("INK_DUMPAT")) : 0, dump_req = dump_on;   // INK_DUMPAT=k: dump prompt token k
    for (int i = 0; i < np; i++) { dump_on = dump_req && i == dump_at; forward((uint32_t)atoi(argv[4 + i]), pos++); hd_finish(q); }
    dump_on = 0;
  } else {
    static uint32_t P[INK_MAXCTX];
    for (int i = 0; i < np; i++) P[i] = (uint32_t)atoi(argv[4 + i]);
    if (np > 1) prefill(P, np - 1, 0);
    pos = np - 1;
    dump_on = getenv("INK_DUMPLAST") != NULL;   // dump the last prompt token after a batched prefill
    forward(P[np - 1], pos++); hd_finish(q);
    dump_on = 0;
  }
  if (getenv("INK_LOGOUT")) {   // every logit of the first step, for the fast-mode comparison (tools/ink_fastcmp.py)
    const uint32_t keep = outtok[0];
    head_full(); hd_finish(q);
    FILE *f = fopen(getenv("INK_LOGOUT"), "wb"); if (f) { fwrite(logits, 4, INK_VU, f); fclose(f); }
    outtok[0] = keep;
  }
  const double t_prompt = now() - tp;
  printf("tokens:");
  double tg = now();
  for (int i = 0; i < n_gen; i++) {
    const uint32_t t = outtok[0];
    printf(" %u", t); fflush(stdout);
    if (getenv("INK_MARGINS")) {
      uint32_t b2 = t == 0 ? 1 : 0;
      for (uint32_t j = 0; j < INK_VU; j++) if (j != t && logits[j] > logits[b2]) b2 = j;
      fprintf(stderr, "step %d: %u %.4f | %u %.4f | margin %.4f\n", i, t, logits[t], b2, logits[b2], logits[t] - logits[b2]);
    }
    if (i + 1 == n_gen) break;
    forward(t, pos++); hd_finish(q);
  }
  printf("\n");
  fprintf(stderr, "prompt %d tok: %.1f ms (%.1f tok/s) | gen %d tok: %.1f ms (%.1f tok/s)\n", np, t_prompt * 1e3, np / t_prompt,
          n_gen - 1, (now() - tg) * 1e3, (n_gen - 1) / (now() - tg));
  return 0;
}
