// Qwen3.5-0.8B Q8_0 engine on halo (Strix Halo only).
//   q35 <model.gguf> <q35.hsaco> <n_gen> <tok0> <tok1> ...      greedy-generate from token ids
#define _GNU_SOURCE
#include "halo.h"
#include "q35.h"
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
#define DIE(...) do { fprintf(stderr, "q35: " __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

// ============================================================ GGUF (only what this model uses)
enum { GG_F32 = 0, GG_Q8_0 = 8 };
typedef struct { const char *name; uint32_t nlen, type; uint64_t ne[4]; const uint8_t *data; } gtensor;
typedef struct { const uint8_t *base; size_t size; gtensor *t; uint64_t nt; char arch[32]; } gguf;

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
  g->base = mmap(NULL, g->size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0); close(fd);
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
    t->data = (const uint8_t *)(uintptr_t)rd64();
  }
  size_t off = (size_t)(gp - g->base); off = (off + align - 1) / align * align;
  for (uint64_t i = 0; i < g->nt; i++) g->t[i].data = g->base + off + (uintptr_t)g->t[i].data;
  if (strcmp(g->arch, "qwen35")) DIE("arch '%s' is not qwen35", g->arch);
}

static const gtensor *gt(gguf *g, const char *fmt, ...) {
  char name[96]; va_list ap; va_start(ap, fmt); vsnprintf(name, sizeof name, fmt, ap); va_end(ap);
  size_t n = strlen(name);
  for (uint64_t i = 0; i < g->nt; i++) if (g->t[i].nlen == n && !memcmp(g->t[i].name, name, n)) return &g->t[i];
  DIE("missing tensor %s", name);
}

// ============================================================ device arena + repacking
static hd_dev *dev;
static hd_buf arena; static size_t arena_off;
static void *dalloc(size_t n) {
  arena_off = (arena_off + 255) & ~(size_t)255;
  if (arena_off + n > arena.size) DIE("arena overflow");
  void *p = (uint8_t *)arena.ptr + arena_off; arena_off += n; return p;
}

typedef struct { int8_t *qs; _Float16 *sc; uint32_t n, k; } qmat;

static qmat qalloc(uint32_t n, uint32_t k) { return (qmat){ dalloc((size_t)n * k), dalloc((size_t)n * (k / 32) * 2), n, k }; }

// copy rows [0, t->ne1) of a Q8_0 tensor into dst rows dst_row0 + i*stride
static void qput(qmat *m, const gtensor *t, uint32_t dst_row0, uint32_t stride) {
  if (t->type != GG_Q8_0 || t->ne[0] != m->k) DIE("%.*s: want Q8_0 with K=%u", (int)t->nlen, t->name, m->k);
  const uint32_t nb = m->k / 32;
  for (uint64_t r = 0; r < t->ne[1]; r++) {
    const uint8_t *src = t->data + r * nb * 34;
    const uint64_t dr = dst_row0 + r * stride;
    for (uint32_t b = 0; b < nb; b++) {
      memcpy(&m->sc[dr * nb + b], src + b * 34, 2);
      memcpy(&m->qs[dr * m->k + b * 32], src + b * 34 + 2, 32);
    }
  }
}
static float *fput(const gtensor *t, uint64_t n) {
  if (t->type != GG_F32 || t->ne[0] * t->ne[1] != n) DIE("%.*s: want F32[%lu]", (int)t->nlen, t->name, (unsigned long)n);
  float *p = dalloc(n * 4); memcpy(p, t->data, n * 4); return p;
}

typedef struct {
  float *attn_norm, *post_norm;
  qmat in, out, gate_up, down;
  float *conv_w, *dt_bias, *ssm_a, *ssm_norm, *conv_s, *S;   // gdn
  float *q_norm, *k_norm; _Float16 *kc, *vc;                 // attention
} layer;

static layer L[Q35_NL];
static qmat lm; static float *out_norm;

static void load_model(gguf *g) {
  for (uint32_t l = 0; l < Q35_NL; l++) {
    layer *y = &L[l];
    y->attn_norm = fput(gt(g, "blk.%u.attn_norm.weight", l), Q35_D);
    y->post_norm = fput(gt(g, "blk.%u.post_attention_norm.weight", l), Q35_D);
    y->gate_up = qalloc(2 * Q35_FF, Q35_D);
    qput(&y->gate_up, gt(g, "blk.%u.ffn_gate.weight", l), 0, 2);
    qput(&y->gate_up, gt(g, "blk.%u.ffn_up.weight", l), 1, 2);
    y->down = qalloc(Q35_D, Q35_FF); qput(&y->down, gt(g, "blk.%u.ffn_down.weight", l), 0, 1);
    if (q35_is_attn(l)) {
      y->in = qalloc(Q35_AIN, Q35_D);
      qput(&y->in, gt(g, "blk.%u.attn_q.weight", l), 0, 1);
      qput(&y->in, gt(g, "blk.%u.attn_k.weight", l), 4096, 1);
      qput(&y->in, gt(g, "blk.%u.attn_v.weight", l), 4608, 1);
      y->out = qalloc(Q35_D, 2048); qput(&y->out, gt(g, "blk.%u.attn_output.weight", l), 0, 1);
      y->q_norm = fput(gt(g, "blk.%u.attn_q_norm.weight", l), Q35_AHD);
      y->k_norm = fput(gt(g, "blk.%u.attn_k_norm.weight", l), Q35_AHD);
      y->kc = dalloc((size_t)Q35_MAXCTX * Q35_AKV * Q35_AHD * 2);
      y->vc = dalloc((size_t)Q35_MAXCTX * Q35_AKV * Q35_AHD * 2);
    } else {
      y->in = qalloc(Q35_GIN, Q35_D);
      qput(&y->in, gt(g, "blk.%u.attn_qkv.weight", l), 0, 1);
      qput(&y->in, gt(g, "blk.%u.attn_gate.weight", l), Q35_GQKV, 1);
      qput(&y->in, gt(g, "blk.%u.ssm_beta.weight", l), Q35_GQKV + Q35_GZ, 1);
      qput(&y->in, gt(g, "blk.%u.ssm_alpha.weight", l), Q35_GQKV + Q35_GZ + Q35_GH, 1);
      y->out = qalloc(Q35_D, Q35_GZ); qput(&y->out, gt(g, "blk.%u.ssm_out.weight", l), 0, 1);
      y->conv_w   = fput(gt(g, "blk.%u.ssm_conv1d.weight", l), 4 * Q35_GQKV);
      y->dt_bias  = fput(gt(g, "blk.%u.ssm_dt.bias", l), Q35_GH);
      y->ssm_a    = fput(gt(g, "blk.%u.ssm_a", l), Q35_GH);
      y->ssm_norm = fput(gt(g, "blk.%u.ssm_norm.weight", l), Q35_GHD);
      y->conv_s   = dalloc(3 * Q35_GQKV * 4);
      y->S        = dalloc((size_t)Q35_GH * Q35_GHD * Q35_GHD * 4);
    }
  }
  lm = qalloc(Q35_V, Q35_D); qput(&lm, gt(g, "token_embd.weight"), 0, 1);
  out_norm = fput(gt(g, "output_norm.weight"), Q35_D);
}

// ============================================================ forward graph
static hd_queue *q;
static hd_kernel k_embed, k_gdn_in, k_attn_in, k_out_add, k_gate_up, k_down_add, k_lm, k_gdn, k_prep, k_attn, k_rmax, k_sample, k_fin;
static float *x, *gin, *ob, *hb, *ain, *qr, *logits; static uint64_t *part, *part2;
static q35_step *st;

// ---- batched prefill
#ifndef PT
#define PT 512u
#endif
static hd_kernel p_embed, p_norm, p_swiglu, p_gdn_in, p_attn_in, p_gate_up, p_out, p_down, p_test,
                 p_conv, p_gprep, p_scan, p_gnorm, p_aprep, p_attn, p_gfused, p_test2, p_gpre, p_gscan3, p_gpre4, p_gscan4, p_gscan5, p_fa, p_cprep, p_cscan, p_gpre8, p_gscan7, p_gnorm8, p_gscan8, p_gscan9, p_fa2, p_gscan10, p_gscan11, p_gscan12, p_gscan13, p_gscan14, p_gnorm8c;
static uint32_t *ptoks; static float *Xb, *Yb, *Cb, *QKb, *EBb, *Ob, *Gb, *Qrb; static _Float16 *Ab, *Ab2; static float *CHb;
typedef struct { float *Xb, *Yb, *Cb, *QKb, *EBb, *Ob, *Gb, *Qrb, *CHb; _Float16 *Ab, *Ab2; } bufset;
static bufset bset[2];
static void use_set(int i) {
  const bufset *b = &bset[i];
  Xb = b->Xb; Yb = b->Yb; Cb = b->Cb; QKb = b->QKb; EBb = b->EBb; Ob = b->Ob; Gb = b->Gb; Qrb = b->Qrb; CHb = b->CHb; Ab = b->Ab; Ab2 = b->Ab2;
}

static uint64_t *pprof; static const char *pprof_name[1024]; static int pprof_n = -1;
static const char *skip_list;
typedef struct { hd_kernel *k; uint32_t gx, gy, blk, n; uint8_t a[72]; } rec_op;
#define REC_MAX 256
static rec_op *rec; static int rec_n;
static void disp(hd_kernel *k, uint32_t gx, uint32_t gy, uint32_t blk, const void *a, uint32_t n) {
  if (skip_list) {   // timing experiments: Q35_SKIP=name1,name2
    const char *p = strstr(skip_list, k->name); size_t kl = strlen(k->name);
    if (p && (p == skip_list || p[-1] == ',') && (p[kl] == 0 || p[kl] == ',')) return;
  }
  if (rec) {   // recording a chunk's op list for the pipelined prefill
    if (rec_n >= REC_MAX) { fprintf(stderr, "halo: op list overflow\n"); exit(1); }
    rec_op *o = &rec[rec_n++]; o->k = k; o->gx = gx; o->gy = gy; o->blk = blk; o->n = n; memcpy(o->a, a, n);
    return;
  }
  hd_dispatch(q, k, a, n, gx, gy, 1, blk, 1, 1);
  hd_barrier(q);
  if (pprof_n >= 0) { pprof_name[pprof_n] = k->name; hd_timestamp(q, &pprof[++pprof_n]); }
}

static uint32_t bn1024 = 128;
static hd_kernel p_gdn_in_s, p_attn_in_s, p_gate_up_s, p_out_s, p_down_s;
static int big_gemm(const char *nm) {   // 256x128 tiles only if listed in Q35_BIG (measured neutral in situ)
  const char *e = getenv("Q35_BIG"); return e && strstr(e, nm);
}
#define GDISP(k, T, N, a) do { if (big_gemm(#k)) disp(&k, ((T) + 255) / 256, ((N) + 127) / 128, 256, a, 36); \
                               else disp(&k##_s, ((T) + 127) / 128, ((N) + 127) / 128, 256, a, 36); } while (0)
static void prefill_chunk(const uint32_t *tk, uint32_t T, uint32_t pos0) {
  { struct { const void *qs, *sc, *tk; void *x; } a = { lm.qs, lm.sc, tk, Xb }; disp(&p_embed, T, 1, 256, &a, sizeof a); }
  for (uint32_t l = 0; l < Q35_NL; l++) {
    layer *y = &L[l];
    { struct { void *x; const void *w; void *a; } a = { Xb, y->attn_norm, Ab }; disp(&p_norm, T, 1, 256, &a, sizeof a); }
    if (q35_is_attn(l)) {
      { struct { void *a, *qs, *sc, *y; uint32_t m; } a = { Ab, y->in.qs, y->in.sc, Yb, T }; GDISP(p_attn_in, T, Q35_AIN, &a); }
      { struct { void *y, *qn, *kn, *qr, *kc, *vc; uint32_t pos0; } a = { Yb, y->q_norm, y->k_norm, Qrb, y->kc, y->vc, pos0 }; disp(&p_aprep, T, Q35_AQ + Q35_AKV, 256, &a, 52); }
      { struct { void *qr, *y, *kc, *vc, *a; uint32_t pos0, t; } a = { Qrb, Yb, y->kc, y->vc, Ab, pos0, T };
        if (!getenv("Q35_FA1") && !getenv("Q35_NOFA")) disp(&p_fa2, (T + 15) / 16, Q35_AKV, 128, &a, 48); else if (!getenv("Q35_NOFA")) disp(&p_fa, (T + 31) / 32, Q35_AQ, 64, &a, 48); else disp(&p_attn, (T + 31) / 32, Q35_AQ, 256, &a, 48); }
    } else {
      { struct { void *a, *qs, *sc, *y; uint32_t m; } a = { Ab, y->in.qs, y->in.sc, Yb, T }; GDISP(p_gdn_in, T, Q35_GIN, &a);
        if (getenv("Q35_EXP_DOUBLE")) disp(&p_test2, (T + 127) / 128, (Q35_GIN + 63) / 64, 256, &a, 36); }
      { struct { void *cw, *cs, *y, *dt, *sa, *nw, *s, *a; uint32_t t; } a = { y->conv_w, y->conv_s, Yb, y->dt_bias, y->ssm_a, y->ssm_norm, y->S, Ab, T }; if (!getenv("Q35_NOSCAN14") && !getenv("Q35_GDNF") && !getenv("Q35_GDNC") && !getenv("Q35_GDN3") && !getenv("Q35_GDN4") && !getenv("Q35_GDN5") && !getenv("Q35_SCAN9") && !getenv("Q35_SCAN10") && !getenv("Q35_SCAN11") && !getenv("Q35_SCAN13") && !getenv("Q35_SCAN7") && !getenv("Q35_SCAN8")) {   // default: scan14 (pre fused) + gnorm8c
          { struct { void *y, *cw, *cs, *dt, *sa, *s, *o; uint32_t t; } b = { Yb, y->conv_w, y->conv_s, y->dt_bias, y->ssm_a, y->S, Ob, T }; disp(&p_gscan14, Q35_GH, 4, 128, &b, 60); }
          { struct { void *o, *y, *w, *a, *cs; uint32_t t; } b = { Ob, Yb, y->ssm_norm, Ab, y->conv_s, T }; disp(&p_gnorm8c, (T + 7) / 8, Q35_GH, 128, &b, 44); }
        } else if (!getenv("Q35_GDNF") && !getenv("Q35_GDNC") && !getenv("Q35_GDN3") && !getenv("Q35_GDN4") && !getenv("Q35_GDN5")) {   // default: pre8 + scan12 + gnorm8
          { struct { void *y, *cw, *cs, *dt, *sa, *p, *eg; uint32_t t; } b = { Yb, y->conv_w, y->conv_s, y->dt_bias, y->ssm_a, Cb, EBb, T }; disp(&p_gpre8, (T + 7) / 8, Q35_GH, 128, &b, 60); }
          { struct { void *p, *eg, *s, *o, *y, *cs; uint32_t t; } b = { Cb, EBb, y->S, Ob, Yb, y->conv_s, T }; if (getenv("Q35_SCAN8")) disp(&p_gscan8, Q35_GH, 4, 32, &b, 52); else if (getenv("Q35_SCAN7")) disp(&p_gscan7, Q35_GH, 4, 32, &b, 52); else if (getenv("Q35_SCAN10")) disp(&p_gscan10, Q35_GH, 4, 128, &b, 52); else if (getenv("Q35_SCAN11")) disp(&p_gscan11, Q35_GH, 4, 64, &b, 52); else if (getenv("Q35_SCAN9")) disp(&p_gscan9, Q35_GH, 4, 64, &b, 52); else if (getenv("Q35_SCAN13")) disp(&p_gscan13, Q35_GH, 4, 256, &b, 52); else disp(&p_gscan12, Q35_GH, 4, 128, &b, 52); }
          { struct { void *o, *y, *w, *a; uint32_t t; } b = { Ob, Yb, y->ssm_norm, Ab, T }; disp(&p_gnorm8, (T + 7) / 8, Q35_GH, 128, &b, 36); }
        } else if (getenv("Q35_GDNC")) {   // chunked gated delta rule
          { struct { void *y, *cw, *cs, *dt, *sa, *p, *eg; } b = { Yb, y->conv_w, y->conv_s, y->dt_bias, y->ssm_a, Cb, EBb }; disp(&p_gpre4, T, Q35_GH, 128, &b, sizeof b); }
          { struct { void *p, *eq, *ch; uint32_t t; } b = { Cb, EBb, CHb, T }; disp(&p_cprep, (T + 31) / 32, Q35_GH, 256, &b, 28); }
          { struct { void *p, *ch, *s, *o, *y, *cs; uint32_t t; } b = { Cb, CHb, y->S, Ob, Yb, y->conv_s, T }; disp(&p_cscan, Q35_GH, 8, 256, &b, 52); }
          { struct { void *o, *y, *w, *a; } b = { Ob, Yb, y->ssm_norm, Ab }; disp(&p_gnorm, T, Q35_GH, 128, &b, sizeof b); }
        } else if (getenv("Q35_GDN4") || getenv("Q35_GDN5")) {
          { struct { void *y, *cw, *cs, *dt, *sa, *p, *eg; } b = { Yb, y->conv_w, y->conv_s, y->dt_bias, y->ssm_a, Cb, EBb }; disp(&p_gpre4, T, Q35_GH, 128, &b, sizeof b); }
          { struct { void *p, *eg, *s, *o, *y, *cs; uint32_t t; } b = { Cb, EBb, y->S, Ob, Yb, y->conv_s, T }; disp(getenv("Q35_GDN5") ? &p_gscan5 : &p_gscan4, Q35_GH, 4, 32, &b, 52); }
          { struct { void *o, *y, *w, *a; } b = { Ob, Yb, y->ssm_norm, Ab }; disp(&p_gnorm, T, Q35_GH, 128, &b, sizeof b); }
        } else if (!getenv("Q35_GDN3")) disp(&p_gfused, Q35_GH, 1, 256, &a, 68);   // Q35_GDNF: old fused path
        else {
          { struct { void *y, *cw, *cs, *dt, *sa, *p, *eg; } b = { Yb, y->conv_w, y->conv_s, y->dt_bias, y->ssm_a, Cb, EBb }; disp(&p_gpre, T, Q35_GH, 128, &b, sizeof b); }
          { struct { void *p, *eg, *s, *o, *y, *cs; uint32_t t; } b = { Cb, EBb, y->S, Ob, Yb, y->conv_s, T }; disp(&p_gscan3, Q35_GH, 4, 32, &b, 52); }
          { struct { void *o, *y, *w, *a; } b = { Ob, Yb, y->ssm_norm, Ab }; disp(&p_gnorm, T, Q35_GH, 128, &b, sizeof b); }
        } }
    }
    { struct { void *a, *qs, *sc, *y; uint32_t m; } a = { Ab, y->out.qs, y->out.sc, Xb, T }; GDISP(p_out, T, Q35_D, &a); }
    { struct { void *x; const void *w; void *a; } a = { Xb, y->post_norm, Ab }; disp(&p_norm, T, 1, 256, &a, sizeof a); }
    { struct { void *a, *qs, *sc, *y; uint32_t m; } a = { Ab, y->gate_up.qs, y->gate_up.sc, Ab2, T }; GDISP(p_gate_up, T, 2 * Q35_FF, &a); }
    { struct { void *a, *qs, *sc, *y; uint32_t m; } a = { Ab2, y->down.qs, y->down.sc, Xb, T }; GDISP(p_down, T, Q35_D, &a); }
  }
}

// Run tokens tk[0..n) at positions pos0.. through the trunk (KV cache + recurrent state updated, no logits).
// Several chunks: software-pipelined. Chunk c+1 runs LAG ops behind chunk c (about half the model), so two chunks are in
// flight and each phase pairs ops of different kinds (e.g. GDN scan with a GEMM) under one barrier. Every kernel computes
// exactly what it computes in sequential order: per-layer state (S, conv_s, KV rows) of chunk c is always produced
// LAG >= half a model earlier than chunk c+1 reads it.
static void prefill(const uint32_t *tk, uint32_t n, uint32_t pos0) {
  memcpy(ptoks, tk, n * 4);
  const uint32_t nc = (n + PT - 1) / PT;
  if (nc < 2 || !getenv("Q35_PIPE") || pprof_n >= 0) {   // pipelining measured neutral-to-worse: opt-in
    use_set(0);
    for (uint32_t off = 0; off < n; off += PT) prefill_chunk(ptoks + off, n - off < PT ? n - off : PT, pos0 + off);
    return;
  }
  static rec_op *ops[2]; static int nops[2];
  for (int i = 0; i < 2; i++) if (!ops[i]) ops[i] = malloc(sizeof(rec_op) * REC_MAX);
  const int lag_env = getenv("Q35_LAG") ? atoi(getenv("Q35_LAG")) : -1;
  int N = 0, lag = 0;
  int64_t start[64];   // phase at which chunk c starts
  // record chunk c lazily into slot c & 1 (its buffer set) right before it starts
  int next_rec = 0;
  for (int64_t ph = 0;; ph++) {
    // record chunks that start at this phase
    while (next_rec < (int)nc && (next_rec == 0 || ph >= start[next_rec])) {
      const int c = next_rec, sl = c & 1;
      const uint32_t off = (uint32_t)c * PT, T = n - off < PT ? n - off : PT;
      use_set(sl); rec = ops[sl]; rec_n = 0;
      prefill_chunk(ptoks + off, T, pos0 + off);
      rec = NULL; nops[sl] = rec_n;
      if (c == 0) {
        N = rec_n;
        lag = lag_env > 0 ? lag_env : ((N + 1) / 2 + 7) / 8 * 8 + 4;   // >= N/2 and == 4 (mod 8): pairs op k with op k+4 of a layer
        if (2 * lag < N) lag = (N + 1) / 2;
        start[0] = 0;
      }
      start[c] = (int64_t)c * lag;
      next_rec++;
      if (next_rec < (int)nc) start[next_rec] = (int64_t)next_rec * lag;
    }
    int any = 0;
    // older chunk first: its (latency-bound) op grabs CUs before the other chunk's GEMM floods them
    for (int c = 0; c < (int)nc; c++) {
      const int64_t i = ph - start[c];
      if (i < 0 || i >= nops[c & 1] || c >= next_rec) continue;
      const rec_op *o = &ops[c & 1][i];
      hd_dispatch(q, o->k, o->a, o->n, o->gx, o->gy, 1, o->blk, 1, 1);
      any = 1;
    }
    if (any) hd_barrier(q);
    if (!any && next_rec >= (int)nc && ph >= start[nc - 1] + nops[(nc - 1) & 1]) break;
  }
  use_set(0);
}

#define NPART (Q35_V / 2)
static uint32_t mv_blocks(uint32_t n, uint32_t r) { return (n / r + 7) / 8; }
static uint64_t *prof_ts; static const char *prof_name[512]; static int prof_n = -1;
static void prof_mark(const char *name) {
  if (prof_n < 0) return;
  prof_name[prof_n] = name; hd_timestamp(q, &prof_ts[prof_n + 1]); prof_n++;
}
static void launch(hd_kernel *k, uint32_t grid, uint32_t block, int n, ...) {
  const void *a[8]; va_list ap; va_start(ap, n);
  for (int i = 0; i < n; i++) a[i] = va_arg(ap, const void *);
  va_end(ap);
  hd_dispatch(q, k, a, (uint32_t)(n * 8), grid, 1, 1, block, 1, 1);
  hd_barrier(q);
  prof_mark(k->name);
}

static hd_graph *record_step(void) {
  hd_graph *g = hd_graph_begin(q);
  if (prof_n >= 0) hd_timestamp(q, &prof_ts[0]);
  launch(&k_embed, 1, 256, 4, lm.qs, lm.sc, st, x);
  for (uint32_t l = 0; l < Q35_NL; l++) {
    layer *y = &L[l];
    if (q35_is_attn(l)) {
      launch(&k_attn_in, mv_blocks(Q35_AIN, 1), 256, 5, y->in.qs, y->in.sc, x, y->attn_norm, ain);
      launch(&k_prep, Q35_AQ + Q35_AKV, 256, 7, ain, y->q_norm, y->k_norm, st, qr, y->kc, y->vc);
      launch(&k_attn, Q35_AQ, 256, 6, qr, ain, y->kc, y->vc, st, ob);
    } else {
      launch(&k_gdn_in, mv_blocks(Q35_GIN, 1), 256, 5, y->in.qs, y->in.sc, x, y->attn_norm, gin);
      launch(&k_gdn, Q35_GH, 256, 8, gin, y->conv_w, y->conv_s, y->dt_bias, y->ssm_a, y->ssm_norm, y->S, ob);
    }
    launch(&k_out_add, mv_blocks(Q35_D, 1), 256, 4, y->out.qs, y->out.sc, ob, x);
    launch(&k_gate_up, mv_blocks(2 * Q35_FF, 1), 256, 5, y->gate_up.qs, y->gate_up.sc, x, y->post_norm, hb);
    launch(&k_down_add, mv_blocks(Q35_D, 1), 256, 4, y->down.qs, y->down.sc, hb, x);
  }
  launch(&k_lm, mv_blocks(Q35_V, 2), 256, 7, lm.qs, lm.sc, x, out_norm, logits, st, part);
  {
    struct { void *st; void *part; uint32_t n; } a = { st, part, NPART };
    hd_dispatch(q, &k_rmax, &a, 20, 1, 1, 1, 1024, 1, 1); hd_barrier(q); prof_mark("reduce_max");
  }
  launch(&k_sample, (Q35_V + 1023) / 1024, 256, 3, logits, st, part2);
  launch(&k_fin, 1, 256, 2, st, part2);
  hd_graph_end(q);
  return g;
}

static void reset_state(void) {
  for (uint32_t l = 0; l < Q35_NL; l++)
    if (!q35_is_attn(l)) { memset(L[l].conv_s, 0, 3 * Q35_GQKV * 4); memset(L[l].S, 0, (size_t)Q35_GH * Q35_GHD * Q35_GHD * 4); }
}

// ============================================================ chat
#define TOK_IM_END 248046u
#define TOK_EOT    248044u

static hd_graph *g_step;
static void quiet_log(enum ggml_log_level l, const char *t, void *u) { (void)l; (void)t; (void)u; }
static const struct llama_vocab *vocab;

static int tokenize(const char *text, uint32_t *out, int cap) {
  int n = llama_tokenize(vocab, text, (int32_t)strlen(text), (llama_token *)out, cap, false, true);
  if (n < 0) DIE("prompt too long");
  return n;
}

// Feed tokens after the pending one (st->token at st->pos), then generate until end-of-turn. Streams text to stdout.
static void turn(const uint32_t *toks, int n, int max_gen, int first) {
  static uint32_t P[Q35_MAXCTX + 1];
  const uint32_t p = st->pos;
  uint32_t np = 0;
  if (!first) P[np++] = st->token;          // pending token (end of previous answer) not yet processed
  for (int i = 0; i < n; i++) P[np++] = toks[i];
  if (p + np + (uint32_t)max_gen >= Q35_MAXCTX) { printf("[context full — /reset]\n"); return; }
  double t0 = now();
  if (np > 1) prefill(P, np - 1, p);
  st->token = P[np - 1]; st->pos = p + np - 1; st->n_prompt = 0; st->n_done = 0;
  __sync_synchronize();
  hd_graph_launch(q, g_step);                // last prompt token: decode path samples the first answer token
  hd_finish(q);
  double t1 = now();
  int ngen = 0;
  char piece[256];
  for (;;) {
    uint32_t t = st->out[st->n_done - 1];
    ngen++;
    if (t == TOK_IM_END || t == TOK_EOT || ngen >= max_gen) break;
    int k = llama_token_to_piece(vocab, (llama_token)t, piece, sizeof piece, 0, false);
    if (k > 0) { fwrite(piece, 1, (size_t)k, stdout); fflush(stdout); }
    hd_graph_launch(q, g_step);
    hd_finish(q);
  }
  double t2 = now();
  fprintf(stderr, "\n\033[2m[prompt %u tok %.0f tok/s | gen %d tok %.1f tok/s | ctx %u]\033[0m\n", np,
          np / (t1 - t0), ngen, ngen > 1 ? (ngen - 1) / (t2 - t1) : 0.0, st->pos);
}

static void chat(int argc, char **argv) {
  float temp = 0.7f, min_p = 0.05f; int think = 0, max_gen = 2048; const char *once = NULL, *sys = NULL;
  for (int i = 0; i < argc; i++) {
    if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--min-p") && i + 1 < argc) min_p = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--think")) think = 1;
    else if (!strcmp(argv[i], "-n") && i + 1 < argc) max_gen = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-p") && i + 1 < argc) once = argv[++i];
    else if (!strcmp(argv[i], "-s") && i + 1 < argc) sys = argv[++i];
  }
  static uint32_t toks[Q35_MAXCTX];
  static char text[65536], line[16384];
  int first = 1;
  reset_state(); memset(st, 0, sizeof *st);
  st->temp = temp; st->min_p = min_p; st->seed = (uint32_t)time(NULL);
  if (!once) fprintf(stderr, "halo chat — Qwen3.5-0.8B on Strix Halo (temp %.2f, min_p %.2f%s). /reset, /quit\n", temp, min_p, think ? ", thinking" : "");
  for (;;) {
    const char *msg = once;
    if (!msg) {
      fprintf(stderr, "\033[1m> \033[0m"); fflush(stderr);
      if (!fgets(line, sizeof line, stdin)) break;
      line[strcspn(line, "\n")] = 0;
      if (!strcmp(line, "/quit")) break;
      if (!strcmp(line, "/reset")) { reset_state(); memset(st->prompt, 0, sizeof st->prompt); st->pos = 0; first = 1; continue; }
      if (!line[0]) continue;
      msg = line;
    }
    int off = 0;
    if (first && sys) off += snprintf(text + off, sizeof text - off, "<|im_start|>system\n%s<|im_end|>\n", sys);
    off += snprintf(text + off, sizeof text - off, "%s<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                    first ? "" : "\n", msg, think ? "<think>\n" : "<think>\n\n</think>\n\n");
    int n = tokenize(text, toks, Q35_MAXCTX);
    turn(toks, n, max_gen, first);
    first = 0;
    if (once) break;
  }
}

int main(int argc, char **argv) {
  if (argc < 4) DIE("usage: q35 model.gguf q35.hsaco chat [--temp T] [--min-p P] [--think] [-n N] [-p prompt] [-s system]\n"
                    "       q35 model.gguf q35.hsaco <n_gen> tok0 [tok1 ...]");
  const int chat_mode = !strcmp(argv[3], "chat");
  const uint32_t n_gen = chat_mode ? 0 : (uint32_t)atoi(argv[3]), n_prompt = chat_mode ? 0 : (uint32_t)(argc - 4);
  if (n_prompt + n_gen > Q35_MAXCTX) DIE("context too long");

  double t0 = now();
  gguf g; gguf_open(&g, argv[1]);
  dev = hd_open();
  q = hd_queue_create(dev);
  if (hd_alloc(dev, (size_t)1400 << 20, HD_MEM_CACHED, &arena)) DIE("arena alloc");
  load_model(&g);
  x = dalloc(Q35_D * 4); gin = dalloc(Q35_GIN * 4); ob = dalloc(2048 * 4); hb = dalloc(2 * Q35_FF * 4);
  ain = dalloc(Q35_AIN * 4); qr = dalloc(Q35_AQ * Q35_AHD * 4); logits = dalloc((size_t)Q35_V * 4); part = dalloc(NPART * 8); part2 = dalloc(256 * 8);
  hd_buf pbuf; if (hd_alloc(dev, (size_t)PT * 600 * 1024, HD_MEM_CACHED, &pbuf)) DIE("prefill alloc");
  {
    uint8_t *pp = pbuf.ptr;
#define PA(var, bytes) do { var = (void *)pp; pp += (((size_t)(bytes)) + 4095) & ~(size_t)4095; } while (0)
    PA(ptoks, Q35_MAXCTX * 4);
    for (int i = 0; i < 2; i++) {
      PA(Xb, PT * Q35_D * 4); PA(Yb, PT * Q35_GIN * 4); PA(Cb, PT * Q35_GH * 384 * 4);
      PA(QKb, PT * Q35_GH * 256 * 4); PA(EBb, PT * Q35_GH * 4 * 4); PA(Ob, PT * Q35_GZ * 4); PA(Gb, PT * 2 * Q35_FF * 4);
      PA(Qrb, PT * Q35_AQ * Q35_AHD * 4); PA(Ab, PT * Q35_FF * 2); PA(Ab2, PT * Q35_FF * 2); PA(CHb, (PT / 32) * Q35_GH * (32 * 128 * 2 + 32 * 32 + 64) * 4);
      bset[i] = (bufset){ Xb, Yb, Cb, QKb, EBb, Ob, Gb, Qrb, CHb, Ab, Ab2 };
    }
    use_set(0);
    if ((size_t)(pp - (uint8_t *)pbuf.ptr) > pbuf.size) DIE("prefill buffers too small");
  }
  hd_buf stb; if (hd_alloc(dev, sizeof(q35_step), HD_MEM_UNCACHED, &stb)) DIE("step alloc");
  st = stb.ptr;

  hd_code *c = hd_load(dev, argv[2]);
  struct { hd_kernel *k; const char *n; } ks[] = {
    { &k_embed, "embed" }, { &k_gdn_in, "mv_gdn_in" }, { &k_attn_in, "mv_attn_in" }, { &k_out_add, "mv_out_add" },
    { &k_gate_up, "mv_gate_up" }, { &k_down_add, "mv_down_add" }, { &k_lm, "mv_lm_head" }, { &k_gdn, "gdn_step" },
    { &k_prep, "attn_prep" }, { &k_attn, "attn_decode" }, { &k_rmax, "reduce_max" }, { &k_sample, "sample" },
    { &k_fin, "finalize" } };
  for (size_t i = 0; i < sizeof ks / sizeof *ks; i++) if (hd_kernel_get(c, ks[i].n, ks[i].k)) DIE("kernel %s", ks[i].n);
  {
    char pp[4096]; snprintf(pp, sizeof pp, "%s", argv[2]);
    char *dot = strstr(pp, "q35.hsaco"); if (!dot) DIE("kernel path must end with q35.hsaco");
    strcpy(dot, "q35p.hsaco");
    hd_code *cp = hd_load(dev, pp);
    struct { hd_kernel *k; const char *n; } kp[] = {
      { &p_embed, "embed_b" }, { &p_norm, "norm_f16" }, { &p_swiglu, "swiglu_f16" }, { &p_gdn_in, "p_gdn_in" },
      { &p_attn_in, "p_attn_in" }, { &p_gate_up, "p_gate_up" }, { &p_out, "p_out" }, { &p_down, "p_down" }, { &p_test, "g_test" },
      { &p_conv, "conv_b" }, { &p_gprep, "gdn_prep_b" }, { &p_scan, "gdn_scan_b" }, { &p_gnorm, "gnorm_b" },
      { &p_aprep, "attn_prep_b" }, { &p_attn, "attn_b" }, { &p_gfused, "gdn_fused_b" }, { &p_gpre, "gdn_pre_b" }, { &p_gscan3, "gdn_scan3_b" }, { &p_gpre4, "gdn_pre4_b" }, { &p_gscan4, "gdn_scan4_b" }, { &p_gscan5, "gdn_scan5_b" }, { &p_fa, "attn_fa_b" }, { &p_cprep, "gdn_chunk_prep" }, { &p_cscan, "gdn_chunk_scan" }, { &p_gpre8, "gdn_pre8_b" }, { &p_gscan7, "gdn_scan7_b" }, { &p_gnorm8, "gnorm8_b" }, { &p_gscan8, "gdn_scan8_b" }, { &p_gscan9, "gdn_scan9_b" }, { &p_fa2, "attn_fa2_b" }, { &p_gdn_in_s, "p_gdn_in_s" }, { &p_attn_in_s, "p_attn_in_s" }, { &p_gate_up_s, "p_gate_up_s" }, { &p_out_s, "p_out_s" }, { &p_down_s, "p_down_s" }, { &p_gscan10, "gdn_scan10_b" }, { &p_gscan11, "gdn_scan11_b" }, { &p_gscan12, "gdn_scan12_b" }, { &p_gscan13, "gdn_scan13_b" }, { &p_gscan14, "gdn_scan14_b" }, { &p_gnorm8c, "gnorm8c_b" } };
    for (size_t i = 0; i < sizeof kp / sizeof *kp; i++) if (hd_kernel_get(cp, kp[i].n, kp[i].k)) DIE("kernel %s", kp[i].n);
    hd_kernel_get(cp, "p_gdn_in_none", &p_test2);
    if (getenv("Q35_EXP_NOSTORE")) hd_kernel_get(cp, "p_gdn_in_none", &p_gdn_in);   // timing experiment only

  }
  hd_graph *step = record_step();
  g_step = step;
  if (chat_mode) {
    llama_log_set(quiet_log, NULL);
    struct llama_model_params mp = llama_model_default_params(); mp.vocab_only = true;
    struct llama_model *vm = llama_model_load_from_file(argv[1], mp);
    if (!vm) DIE("vocab load failed");
    vocab = llama_model_get_vocab(vm);
    fprintf(stderr, "\033[2mload: %.0f ms\033[0m\n", (now() - t0) * 1e3);
    chat(argc - 4, argv + 4);
    return 0;
  }
  fprintf(stderr, "load: %.0f ms (weights %.0f MiB)\n", (now() - t0) * 1e3, arena_off / 1048576.0);

  if (getenv("Q35_GEMMTEST")) {   // WMMA GEMM vs CPU on layer-0 gdn_in weights
    const uint32_t M = 100; layer *y = &L[0];
    for (uint32_t i = 0; i < M * Q35_D; i++) Ab[i] = (_Float16)((float)((i * 2654435761u) >> 20 & 1023) / 512.0f - 1.0f);
    struct { void *a, *qs, *sc, *y; uint32_t m; } a = { Ab, y->in.qs, y->in.sc, Yb, M };
    hd_dispatch(q, &p_test, &a, 36, (M + 63) / 64, (Q35_GIN + 127) / 128, 1, 256, 1, 1); hd_finish(q);
    double maxerr = 0, maxref = 0; int bad = 0, badm[2] = {0, 0}, badw[8] = {0}, badrow16[16] = {0};
    for (uint32_t m = 0; m < M; m++) for (uint32_t n = 0; n < Q35_GIN; n += 3) {
      double r = 0;
      for (uint32_t k = 0; k < Q35_D; k++) r += (double)Ab[m * Q35_D + k] * (double)y->in.qs[(size_t)n * Q35_D + k] * (double)y->in.sc[(size_t)n * 32 + k / 32];
      double e = fabs(r - Yb[(size_t)m * Q35_GIN + n]); if (fabs(r) > maxref) maxref = fabs(r); if (e > maxerr) maxerr = e;
      if (e > 0.01) { bad++; badm[m / 64]++; badw[(m % 64) / 32 * 4 + (n % 128) / 32]++; badrow16[m % 16]++; }
    }
    printf("  bad %d / %u  by m-tile %d %d | by wave", bad, M * Q35_GIN / 3, badm[0], badm[1]);
    for (int i = 0; i < 8; i++) printf(" %d", badw[i]);
    printf(" | by row%%16"); for (int i = 0; i < 16; i++) printf(" %d", badrow16[i]); printf("\n");
    printf("gemm test: max abs err %.5f (max |ref| %.3f) -> %s\n", maxerr, maxref, maxerr < 1e-2 * (maxref > 1 ? maxref : 1) ? "OK" : "FAIL");
  }
  skip_list = getenv("Q35_SKIP");
  if (getenv("Q35_PPROF")) {     // per-kernel profile of one prefill chunk
    const uint32_t N = (uint32_t)atoi(getenv("Q35_PPROF"));
    static uint32_t tk[Q35_MAXCTX]; for (uint32_t i = 0; i < N; i++) tk[i] = 1000 + (i * 7919) % 50000;
    hd_buf pb; hd_alloc(dev, 16384, HD_MEM_UNCACHED, &pb); pprof = pb.ptr;
    reset_state(); prefill(tk, N, 0); hd_finish(q);
    reset_state(); pprof_n = 0; hd_timestamp(q, &pprof[0]); prefill(tk, N, 0); hd_finish(q);
    double tot[32] = {0}; int cnt[32] = {0}; const char *names[32]; int nn = 0; double all = 0;
    for (int i = 0; i < pprof_n; i++) {
      int e = 0; while (e < nn && strcmp(names[e], pprof_name[i])) e++;
      if (e == nn) names[nn++] = pprof_name[i];
      double us = (double)(pprof[i + 1] - pprof[i]) / hd_gpu_ticks_per_us(); tot[e] += us; cnt[e]++; all += us;
    }
    for (int e = 0; e < nn; e++) printf("  %-12s x%-4d %8.1f us %5.1f%%  (%.1f us each)\n", names[e], cnt[e], tot[e], 100 * tot[e] / all, tot[e] / cnt[e]);
    printf("  total %.1f us for %u tokens -> %.0f tok/s\n", all, N, N / (all * 1e-6));
    pprof_n = -1;
  }
  if (getenv("Q35_GBENCH")) {    // GEMM shapes in isolation (M = 512), weights rotated over layers
    hd_buf pb; hd_alloc(dev, 4096, HD_MEM_UNCACHED, &pb); uint64_t *ts = pb.ptr;
    hd_code *cp2 = hd_load(dev, "build/q35p.hsaco");
    const uint32_t cfg[4][2] = { { 64, 64 }, { 64, 128 }, { 128, 64 }, { 128, 128 } };
    if (getenv("Q35_GBENCH_RAND")) { uint32_t r = 12345; for (size_t i = 0; i < (size_t)PT * Q35_FF; i++) { r = r * 1664525u + 1013904223u; Ab[i] = (_Float16)(((float)(r >> 9) / 8388608.0f - 1.0f) * 3.0f); } }
    for (int shp = 0; shp < 3; shp++) for (int ci = 0; ci < 4; ci++) {
      const uint32_t K = shp == 1 ? 3584 : 1024, bm = cfg[ci][0], bn = cfg[ci][1], M = 512;
      char kn[64]; snprintf(kn, sizeof kn, "%s_%u_%u_%u", getenv("Q35_GB3") ? "g3" : "g2", K, bm, bn);
      hd_kernel kk; if (hd_kernel_get(cp2, kn, &kk)) { printf("  %s missing\n", kn); continue; }
      double best = 1e30, fl = 0;
      for (int rep = 0; rep < 3; rep++) {
        fl = 0; hd_timestamp(q, &ts[0]);
        for (uint32_t l = 0; l < Q35_NL; l++) {
          qmat *m = shp == 1 ? &L[l].down : shp == 2 ? &L[l].in : &L[l].gate_up;
          if (shp == 2 && q35_is_attn(l)) continue;
          struct { void *a, *qs, *sc, *y; uint32_t m, n; } a = { Ab, m->qs, m->sc, Yb, M, m->n };
          hd_dispatch(q, &kk, &a, 40, M / bm, (m->n + bn - 1) / bn, 1, 256, 1, 1); hd_barrier(q);
          fl += 2.0 * M * m->n * m->k;
        }
        hd_timestamp(q, &ts[1]); hd_finish(q);
        double us = (ts[1] - ts[0]) / hd_gpu_ticks_per_us(); if (us < best) best = us;
      }
      printf("  %-16s %s: %7.1f us/call  %5.1f TFLOP/s\n", kn, shp == 1 ? "down 1024x3584" : shp == 2 ? "gdn_in 8224x1024" : "gate_up 7168x1024", best / (shp == 2 ? 18 : 24), fl / (best * 1e-6) / 1e12);
    }
  }
  if (getenv("Q35_G4")) {        // gemm3 configs: name list in Q35_G4 = "BMxBNxBKxWGMxWGN,..."
    hd_buf pb; hd_alloc(dev, 4096, HD_MEM_UNCACHED, &pb); uint64_t *ts = pb.ptr;
    hd_code *cp2 = hd_load(dev, "build/q35p.hsaco");
    uint32_t r = 12345; for (size_t i = 0; i < (size_t)PT * Q35_FF; i++) { r = r * 1664525u + 1013904223u; Ab[i] = (_Float16)(((float)(r >> 9) / 8388608.0f - 1.0f) * 3.0f); }
    char lst[512]; snprintf(lst, sizeof lst, "%s", getenv("Q35_G4"));
    for (char *tok = strtok(lst, ","); tok; tok = strtok(NULL, ",")) {
      uint32_t bm, bn, bk, wgm, wgn; if (sscanf(tok, "%ux%ux%ux%ux%u", &bm, &bn, &bk, &wgm, &wgn) != 5) continue;
      for (int shp = 0; shp < 3; shp++) {
        const uint32_t K = shp == 1 ? 3584 : 1024, M = 512;
        char kn[64]; if (bk == 0) snprintf(kn, sizeof kn, "g5_%u_%u_%u_%ux%u", K, bm, bn, wgm, wgn); else snprintf(kn, sizeof kn, "g4_%u_%u_%u_%u_%ux%u", K, bm, bn, bk, wgm, wgn);
        hd_kernel kk; if (hd_kernel_get(cp2, kn, &kk)) { printf("  %s missing\n", kn); continue; }
        double best = 1e30, fl = 0;
        for (int rep = 0; rep < 3; rep++) {
          fl = 0; hd_timestamp(q, &ts[0]);
          for (uint32_t l = 0; l < Q35_NL; l++) {
            qmat *m = shp == 1 ? &L[l].down : shp == 2 ? &L[l].in : &L[l].gate_up;
            if (shp == 2 && q35_is_attn(l)) continue;
            struct { void *a, *qs, *sc, *y; uint32_t m, n; } a = { Ab, m->qs, m->sc, Yb, M, m->n };
            hd_dispatch(q, &kk, &a, 40, (M + bm - 1) / bm, (m->n + bn - 1) / bn, 1, 32 * wgm * wgn, 1, 1); hd_barrier(q);
            fl += 2.0 * M * m->n * m->k;
          }
          hd_timestamp(q, &ts[1]); hd_finish(q);
          double us = (ts[1] - ts[0]) / hd_gpu_ticks_per_us(); if (us < best) best = us;
        }
        printf("  %-26s %s: %7.1f us/call  %5.1f TFLOP/s\n", kn, shp == 1 ? "down   " : shp == 2 ? "gdn_in " : "gate_up", best / (shp == 2 ? 18 : 24), fl / (best * 1e-6) / 1e12);
      }
    }
  }
  if (getenv("Q35_WPEAK")) {     // WMMA f16 peak probe
    hd_buf pb; hd_alloc(dev, 4096, HD_MEM_UNCACHED, &pb); uint64_t *ts = pb.ptr;
    hd_code *cp2 = hd_load(dev, "build/q35p.hsaco");
    hd_kernel kk; if (hd_kernel_get(cp2, "wmma_peak", &kk)) { printf("wmma_peak missing\n"); exit(1); }
    const uint32_t iters = 4096;
    for (uint32_t wg = 40; wg <= 640; wg *= 2) {
      struct { void *y; uint32_t it; } a = { Yb, iters };
      double best = 1e30;
      for (int rep = 0; rep < 3; rep++) {
        hd_timestamp(q, &ts[0]); hd_dispatch(q, &kk, &a, 12, wg, 1, 1, 256, 1, 1); hd_barrier(q); hd_timestamp(q, &ts[1]); hd_finish(q);
        double us = (ts[1] - ts[0]) / hd_gpu_ticks_per_us(); if (us < best) best = us;
      }
      printf("wmma peak: %u WGs x 8 waves: %.1f TFLOP/s\n", wg, (double)wg * 8 * iters * 8 * 8192.0 / (best * 1e-6) / 1e12);
    }
  }
  if (getenv("Q35_PP")) {        // prefill throughput: N tokens through the trunk
    const uint32_t N = (uint32_t)atoi(getenv("Q35_PP"));
    static uint32_t tk[Q35_MAXCTX]; for (uint32_t i = 0; i < N; i++) tk[i] = 1000 + (i * 7919) % 50000;
    for (int r = 0; r < 3; r++) {
      reset_state(); double t1 = now(); prefill(tk, N, 0); hd_finish(q); double t2 = now();
      printf("prefill %u tok: %.2f ms -> %.0f tok/s\n", N, (t2 - t1) * 1e3, N / (t2 - t1));
    }
  }
  const int old_path = getenv("Q35_NOPREFILL") != NULL;
  for (int run = 0; run < 2 && n_prompt; run++) {   // run 0 = warmup
    reset_state();
    memset(st, 0, sizeof *st);
    static uint32_t P[Q35_MAXCTX];
    for (uint32_t i = 0; i < n_prompt; i++) P[i] = st->prompt[i] = (uint32_t)atoi(argv[4 + i]);
    __sync_synchronize();
    double t1 = now();
    if (old_path) {
      st->n_prompt = n_prompt; st->token = P[0];
      for (uint32_t i = 0; i < n_prompt; i++) hd_graph_launch(q, step);    // last one emits out[0]
    } else {
      if (n_prompt > 1) prefill(P, n_prompt - 1, 0);
      st->token = P[n_prompt - 1]; st->pos = n_prompt - 1; st->n_prompt = 0;
      hd_graph_launch(q, step);
    }
    hd_finish(q);
    double t2 = now();
    for (uint32_t i = 1; i < n_gen; i++) hd_graph_launch(q, step);
    hd_finish(q);
    double t3 = now();
    if (run) {
      printf("tokens:");
      for (uint32_t i = 0; i < st->n_done; i++) printf(" %u", st->out[i]);
      printf("\nprompt %u tok: %.2f ms (%.1f tok/s) | gen %u tok: %.2f ms (%.1f tok/s)\n", n_prompt, (t2 - t1) * 1e3,
             n_prompt / (t2 - t1), n_gen - 1, (t3 - t2) * 1e3, (n_gen - 1) / (t3 - t2));
      int best[5] = { -1, -1, -1, -1, -1 };
      for (int r = 0; r < 5; r++)
        for (uint32_t i = 0; i < Q35_V; i++) {
          int used = 0; for (int e = 0; e < r; e++) used |= best[e] == (int)i;
          if (!used && (best[r] < 0 || logits[i] > logits[best[r]])) best[r] = (int)i;
        }
      printf("top5:"); for (int r = 0; r < 5; r++) printf(" %d:%.4f", best[r], logits[best[r]]); printf("\n");
    }
  }
  if (getenv("Q35_MVBENCH")) {   // tune matvec shapes, streaming each shape across all layers (no MALL reuse)
    hd_buf pb; hd_alloc(dev, 4096, HD_MEM_UNCACHED, &pb); uint64_t *ts = pb.ptr;
    struct { const char *nm; uint32_t k, n; int which; } shapes[] = {
      { "gdn_in  8224x1024", 1024, Q35_GIN, 0 }, { "gate_up 7168x1024", 1024, 2 * Q35_FF, 1 },
      { "out     1024x2048", 2048, Q35_D, 2 },   { "down    1024x3584", 3584, Q35_D, 3 }, { "lm 248320x1024", 1024, Q35_V, 4 } };
    for (int si = 0; si < 5; si++) {
      printf("%-20s", shapes[si].nm);
      for (int lf = 0; lf < 2; lf++) for (int r = 1; r <= 8; r *= 2) {
        char kn[64]; snprintf(kn, sizeof kn, "mvb_%u_%d_%d", shapes[si].k, r, lf);
        hd_kernel kk; if (hd_kernel_get(c, kn, &kk)) { printf("  R%d%s   ---   ", r, lf ? "L" : " "); continue; }
        double best = 1e30; int calls = 0; size_t bytes = 0;
        for (int rep = 0; rep < 5; rep++) {
          calls = 0; bytes = 0;
          hd_timestamp(q, &ts[0]);
          for (uint32_t l = 0; l < Q35_NL; l++) {
            qmat *m = NULL;
            if (si == 0 && !q35_is_attn(l)) m = &L[l].in;
            if (si == 1) m = &L[l].gate_up;
            if (si == 2) m = &L[l].out;
            if (si == 3) m = &L[l].down;
            if (si == 4 && l == 0) m = &lm;
            if (!m) continue;
            struct { void *qs, *sc, *x, *nw, *y; uint32_t n; } a = { m->qs, m->sc, x, out_norm, logits, m->n };
            hd_dispatch(q, &kk, &a, sizeof a, (m->n / r + 7) / 8, 1, 1, 256, 1, 1); hd_barrier(q);
            calls++; bytes += (size_t)m->n * m->k * 17 / 16;
          }
          hd_timestamp(q, &ts[1]); hd_finish(q);
          double us = (double)(ts[1] - ts[0]) / hd_gpu_ticks_per_us();
          if (us < best) best = us;
        }
        printf("  R%d%s %6.1fus %3.0fGB/s", r, lf ? "L" : " ", best / calls, bytes / (best * 1e-6) / 1e9);
      }
      printf("\n");
    }
    for (int i = 0; i < 4096 && x[0] != x[0]; i++) {}
  }
  if (getenv("Q35_PROF")) {   // one profiled step (generation position) with per-kernel GPU timestamps
    hd_buf pb; hd_alloc(dev, 8192, HD_MEM_UNCACHED, &pb); prof_ts = pb.ptr; prof_n = 0;
    hd_graph *pg = record_step();
    double tot[32] = {0}; int cnt[32] = {0}; const char *names[32]; int nn = 0;
    for (int rep = 0; rep < 20; rep++) {
      hd_graph_launch(q, pg); hd_finish(q);
      for (int i = 0; i < prof_n; i++) {
        int e = 0; while (e < nn && strcmp(names[e], prof_name[i])) e++;
        if (e == nn) names[nn++] = prof_name[i];
        tot[e] += (double)(prof_ts[i + 1] - prof_ts[i]) / hd_gpu_ticks_per_us(); cnt[e]++;
      }
    }
    double all = 0; for (int e = 0; e < nn; e++) all += tot[e] / 20;
    printf("\nper-token GPU time by kernel (avg of 20, incl. barrier):\n");
    for (int e = 0; e < nn; e++)
      printf("  %-12s x%-3d %8.1f us  %5.1f%%  (%.2f us each)\n", names[e], cnt[e] / 20, tot[e] / 20, 100 * tot[e] / 20 / all, tot[e] / cnt[e]);
    printf("  total %.1f us -> %.1f tok/s\n", all, 1e6 / all);
  }
  return 0;
}
