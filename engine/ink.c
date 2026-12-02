// Inkling-2-Mini (inkling2_loop) engine on halo (Strix Halo only). v1: correctness-first decode.
//   ink <model.gguf> <ink.hsaco> <n_gen> <tok0> <tok1> ...      greedy-generate from token ids
#define _GNU_SOURCE
#include "halo.h"
#include "ink.h"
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
static hd_dev *dev;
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

typedef struct {
  const float *attn_norm, *q_norm, *k_norm, *v_norm, *ffn_norm, *attn_res_q, *ffn_res_q;
  const uint16_t *wq, *wk, *wv, *wo, *wgate, *wrel, *wsink, *kconvp, *vconvp;
  const float *qclip, *relclip, *relbias, *kconv, *vconv, *aconv, *fconv;
  const float *gate_inp, *probs_b, *gu_s, *dn_s;
  const void *gu, *dn; int exp_bf16;
  const float *msg_q; const uint16_t *cdown[4], *cgain[4], *cforget[4];   // loop core only
} layer;
static layer L[INK_NPHYS];
static const uint16_t *tok_embd, *lm_head;
static const float *tok_norm, *out_norm, *out_res_q;

// per cache slot state
static _Float16 *kc[INK_NSLOT], *vc[INK_NSLOT];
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
                 k_router, k_q8, k_mv_nvfp4, k_mv_bf16x, k_situ, k_combine, k_argmax;
static void D(hd_kernel *k, uint32_t gx, uint32_t gy, uint32_t blk, const void *a, uint32_t n) {
  hd_dispatch(q, k, a, n, gx, gy, 1, blk, 1, 1);
  hd_barrier(q);
}

// ---- scratch
static float *xcur[INK_NSLOT + 2];   // layer-visit outputs (+ embedding)
static float *mixb, *inb[3], *nb[3], *Qb, *Kp, *Vp, *Kb, *Vb, *Rb, *Sb, *Gb, *dynk, *dynv, *qo, *table, *ob, *ab, *ffi, *mb, *mn;
static float *rlog, *ew, *gub, *actb, *dnb, *moe, *msgs, *logits;
static uint32_t *sel, *tokb, *outtok;
static int8_t *xq; static float *xd;

static void mv(const void *w, const float *x, float *y, uint32_t N, uint32_t K) {
  struct { const void *w; const float *x; float *y; uint32_t n, k; } a = { w, x, y, N, K };
  D(&k_mv_bf16, (N + 7) / 8, 1, 256, &a, sizeof a);
}
static void rms(const float *x, const float *w, float *y) {
  struct { const float *x, *w; float *y; } a = { x, w, y };
  D(&k_rmsnorm, 1, 1, 256, &a, sizeof a);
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
static void control(const float *cur, const float *msg, const layer *y, int c, float *out) {
  struct { const float *cur, *msg; const uint16_t *d, *g, *f; float *out; } a = { cur, msg, y->cdown[c], y->cgain[c], y->cforget[c], out };
  D(&k_control, 1, 1, 256, &a, sizeof a);
}
static void conv(const float *cur, const float *w, const float *dyn, float *st, float *out, uint32_t C, uint32_t nh) {
  struct { const float *cur, *w, *dyn; float *st, *out; uint32_t c, nh; } a = { cur, w, dyn, st, out, C, nh };
  D(&k_conv, (C + 255) / 256, 1, 256, &a, sizeof a);
}
static void add(const float *x, const float *y, float *o, uint32_t n) {
  struct { const float *a, *b; float *y; uint32_t n; } a = { x, y, o, n };
  D(&k_add, (n + 255) / 256, 1, 256, &a, sizeof a);
}

// ---- debug: INK_DUMP=1 prints buffer sums like llama-eval-callback (first token only)
static int dump_on;
static void dsum(const char *name, uint32_t il, const float *p, uint32_t n) {
  if (!dump_on) return;
  hd_finish(q);
  double s = 0; for (uint32_t i = 0; i < n; i++) s += p[i];
  printf("%s-%u | %f\n", name, il, s);
}
static void dsum16(const char *name, uint32_t il, const _Float16 *p, uint32_t n) {
  if (!dump_on) return;
  hd_finish(q);
  double s = 0; for (uint32_t i = 0; i < n; i++) s += (double)p[i];
  printf("%s-%u | %f\n", name, il, s);
}

// ============================================================ one layer visit (single token)
typedef struct { float *b[8]; int n; } blist;

static float *visit(uint32_t il, uint32_t slot, uint32_t ip, float *cur, blist *bl, const float *msg, float *out, uint32_t pos) {
  const layer *y = &L[il];
  const int swa = ink_is_swa(il);
  float *inpSA = cur;
  const float *in[3] = { cur, cur, cur };
  if (y->attn_res_q) {
    mix(bl->b, bl->n, cur, y->attn_res_q, swa ? 1 : 3, mixb);
    for (int j = 0; j < 3; j++) in[j] = mixb + (swa ? 0 : j) * INK_D;
  }
  if (msg) for (int j = 0; j < 3; j++) { control(in[j], msg + j * INK_D, y, j, inb[j]); in[j] = inb[j]; }
  if (swa && msg) { for (int j = 0; j < 3; j++) { rms(in[j], y->attn_norm, nb[j]); in[j] = nb[j]; } }
  else if (swa) { rms(in[0], y->attn_norm, nb[0]); in[0] = in[1] = in[2] = nb[0]; }
  else { rms(in[0], y->q_norm, nb[0]); rms(in[1], y->k_norm, nb[1]); rms(in[2], y->v_norm, nb[2]); in[0] = nb[0]; in[1] = nb[1]; in[2] = nb[2]; }

  dsum("norm", slot, in[0], INK_D);
  mv(y->wq, in[0], Qb, INK_QD, INK_D);
  mv(y->wk, in[1], Kp, INK_KVD, INK_D);
  mv(y->wv, in[2], Vp, INK_KVD, INK_D);
  mv(y->wrel, in[0], Rb, INK_NREL * INK_NH, INK_D);
  mv(y->wsink, in[0], Sb, INK_NH, INK_D);
  mv(y->wgate, in[0], Gb, INK_QD, INK_D);
  if (!swa) { mv(y->kconvp, in[1], dynk, INK_NCONV * INK_NKV, INK_D); mv(y->vconvp, in[2], dynv, INK_NCONV * INK_NKV, INK_D); }
  conv(Kp, y->kconv, swa ? NULL : dynk, cs[slot] + INK_CS_K * 3, Kb, INK_KVD, INK_NKV);
  conv(Vp, y->vconv, swa ? NULL : dynv, cs[slot] + INK_CS_V * 3, Vb, INK_KVD, INK_NKV);
  {
    struct { const float *Q, *K, *V, *R, *sink, *qclip, *relclip, *relbias; float *qo, *table; _Float16 *kc, *vc; uint32_t pos, full; } a =
      { Qb, Kb, Vb, Rb, Sb, y->qclip, y->relclip, y->relbias, qo, table, kc[slot], vc[slot], pos, (uint32_t)!swa };
    D(&k_prep, INK_NH, 1, 128, &a, sizeof a);
  }
  dsum("Qcur", slot, qo, INK_QD); dsum16("Kcur", slot, kc[slot] + (size_t)pos * INK_KVD, INK_KVD); dsum16("Vcur", slot, vc[slot] + (size_t)pos * INK_KVD, INK_KVD);
  dsum("Rcur(raw)", slot, Rb, INK_NREL * INK_NH); dsum("table", slot, table, INK_NH * (INK_EXT + 1));
  {
    struct { const float *q, *table; const _Float16 *kc, *vc; float *out; uint32_t pos, swa; } a = { qo, table, kc[slot], vc[slot], ob, pos, (uint32_t)swa };
    D(&k_attn, INK_NH, 1, 256, &a, sizeof a);
  }
  dsum("kqv_out", slot, ob, INK_QD);
  { struct { float *o; const float *g; uint32_t n; } a = { ob, Gb, INK_QD }; D(&k_gate, INK_QD / 256, 1, 256, &a, sizeof a); }
  mv(y->wo, ob, ab, INK_D, INK_QD);
  conv(ab, y->aconv, NULL, cs[slot] + INK_CS_A * 3, ab, INK_D, 1);
  dsum("attn_out", slot, ab, INK_D);

  float *ffn_inp;
  if (ip % INK_BLK == 0) { bl->b[bl->n++] = inpSA; ffn_inp = ab; }
  else { add(inpSA, ab, ffi, INK_D); ffn_inp = ffi; }

  mix(bl->b, bl->n, ffn_inp, y->ffn_res_q, 1, mb);
  const float *m = mb;
  if (msg) { control(mb, msg + 3 * INK_D, y, 3, inb[0]); m = inb[0]; }
  rms(m, y->ffn_norm, mn);
  dsum("ffn_inp", slot, ffn_inp, INK_D); dsum("ffn_norm", slot, mn, INK_D);

  // MoE
  { struct { const float *w, *x; float *y; uint32_t n, k; } a = { y->gate_inp, mn, rlog, INK_NE, INK_D }; D(&k_mv_f32, INK_NE / 8, 1, 256, &a, sizeof a); }
  { struct { const float *l, *b; uint32_t *sel; float *w; } a = { rlog, y->probs_b, sel, ew }; D(&k_router, 1, 1, 256, &a, sizeof a); }
  if (y->exp_bf16) {
    { struct { const void *w; const uint32_t *sel; const float *x; float *out; uint32_t n, k, xs; } a = { y->gu, sel, mn, gub, 2 * INK_FF, INK_D, 0 };
      D(&k_mv_bf16x, 2 * INK_FF / 8, INK_TOPK, 256, &a, sizeof a); }
    { struct { const float *gu; float *act; } a = { gub, actb }; D(&k_situ, INK_FF / 256 + (INK_FF % 256 != 0), INK_TOPK, 256, &a, sizeof a); }
    { struct { const void *w; const uint32_t *sel; const float *x; float *out; uint32_t n, k, xs; } a = { y->dn, sel, actb, dnb, INK_D, INK_FF, INK_FF };
      D(&k_mv_bf16x, INK_D / 8, INK_TOPK, 256, &a, sizeof a); }
  } else {
    { struct { const float *x; int8_t *q; float *d; uint32_t n; } a = { mn, xq, xd, INK_D }; D(&k_q8, INK_D / 256, 1, 256, &a, sizeof a); }
    { struct { const void *w; const uint32_t *sel; const float *s; const int8_t *xq; const float *xd; float *out; uint32_t n, k, xs; } a =
        { y->gu, sel, y->gu_s, xq, xd, gub, 2 * INK_FF, INK_D, 0 };
      D(&k_mv_nvfp4, 2 * INK_FF / 8, INK_TOPK, 256, &a, sizeof a); }
    { struct { const float *gu; float *act; } a = { gub, actb }; D(&k_situ, INK_FF / 256 + (INK_FF % 256 != 0), INK_TOPK, 256, &a, sizeof a); }
    { struct { const float *x; int8_t *q; float *d; uint32_t n; } a = { actb, xq, xd, INK_TOPK * INK_FF }; D(&k_q8, INK_TOPK * INK_FF / 256, 1, 256, &a, sizeof a); }
    { struct { const void *w; const uint32_t *sel; const float *s; const int8_t *xq; const float *xd; float *out; uint32_t n, k, xs; } a =
        { y->dn, sel, y->dn_s, xq, xd, dnb, INK_D, INK_FF, INK_FF };
      D(&k_mv_nvfp4, INK_D / 8, INK_TOPK, 256, &a, sizeof a); }
  }
  dsum("ffn_moe_logits", slot, rlog, INK_NE);
  if (dump_on) { hd_finish(q); uint32_t ss = 0; for (int i = 0; i < 8; i++) ss += sel[i]; printf("ffn_moe_topk-%u | %u\n", slot, ss); }
  dsum("ffn_moe_weights_scaled", slot, ew, INK_TOPK);
  dsum("ffn_moe_gate_up", slot, gub, INK_TOPK * 2 * INK_FF); dsum("ffn_moe_situ", slot, actb, INK_TOPK * INK_FF); dsum("ffn_moe_down", slot, dnb, INK_TOPK * INK_D);
  { struct { const float *d, *w; float *out; } a = { dnb, ew, moe }; D(&k_combine, (INK_D + 255) / 256, 1, 256, &a, sizeof a); }
  dsum("ffn_moe_out", slot, moe, INK_D);
  conv(moe, y->fconv, NULL, cs[slot] + INK_CS_F * 3, moe, INK_D, 1);
  dsum("ffn_out", slot, moe, INK_D);
  add(ffn_inp, moe, out, INK_D);
  dsum("l_out", slot, out, INK_D);
  return out;
}

// full forward of one token at pos; leaves the argmax in outtok[0]
static void forward(uint32_t tok, uint32_t pos) {
  tokb[0] = tok;
  { struct { const void *e; const float *w; const uint32_t *t; float *o; } a = { tok_embd, tok_norm, tokb, xcur[0] }; D(&k_embed, 1, 1, 256, &a, sizeof a); }
  float *cur = xcur[0];
  dsum("embd(norm)", 0, cur, INK_D);
  int v = 1;
  blist bl = { .n = 0 };
  for (uint32_t il = 0; il < INK_LS; il++) { cur = visit(il, il, il, cur, &bl, NULL, xcur[v], pos); v++; }
  float *prelude = cur; const blist pre = bl;
  for (uint32_t pass = 0; pass < INK_NPASS; pass++) {
    blist bank = { .n = 0 }; float *bank_out = NULL;
    if (pass > 0) {
      for (int i = pre.n + 1; i < bl.n; i++) bank.b[bank.n++] = bl.b[i];
      bank_out = cur; cur = prelude; bl = pre;
    }
    for (uint32_t ip = INK_LS; ip < INK_LE; ip++) {
      const uint32_t slot = pass == 0 ? ip : INK_NPHYS + (pass - 1) * INK_NCORE + (ip - INK_LS);
      if (pass == 0) { cur = visit(ip, slot, ip, cur, &bl, NULL, xcur[v], pos); v++; continue; }
      mix(bank.b, bank.n, bank_out, L[ip].msg_q, 4, msgs);
      cur = visit(ip, slot, ip, cur, &bl, msgs, xcur[v], pos); v++;
    }
  }
  for (uint32_t il = INK_LE; il < INK_NPHYS; il++) { cur = visit(il, il, il, cur, &bl, NULL, xcur[v], pos); v++; }
  mix(bl.b, bl.n, cur, out_res_q, 1, mb);
  rms(mb, out_norm, mn);
  mv(lm_head, mn, logits, INK_V, INK_D);
  { struct { float *l; uint32_t *t; } a = { logits, outtok }; D(&k_argmax, 1, 1, 1024, &a, sizeof a); }
}

static void reset_state(void) {
  for (uint32_t s = 0; s < INK_NSLOT; s++) memset(cs[s], 0, (size_t)INK_CS_N * 3 * 4);
}

int main(int argc, char **argv) {
  if (argc < 5) DIE("usage: ink model.gguf ink.hsaco <n_gen> tok0 [tok1 ...]");
  gguf_open(&G, argv[1]);
  dev = hd_open();
  q = hd_queue_create(dev);
  const size_t wbytes = G.size - G.data_off;
  const size_t extra = (size_t)INK_NSLOT * INK_MAXCTX * INK_KVD * 2 * 2 + ((size_t)512 << 20);
  if (hd_alloc(dev, wbytes + extra, HD_MEM_CACHED, &arena)) DIE("arena alloc (%zu MiB)", (wbytes + extra) >> 20);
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
  for (uint32_t s = 0; s < INK_NSLOT; s++) {
    kc[s] = dalloc((size_t)INK_MAXCTX * INK_KVD * 2);
    vc[s] = dalloc((size_t)INK_MAXCTX * INK_KVD * 2);
    cs[s] = dalloc((size_t)INK_CS_N * 3 * 4);
  }
  for (int i = 0; i < INK_NSLOT + 2; i++) xcur[i] = dalloc(INK_D * 4);
  mixb = dalloc(4 * INK_D * 4); msgs = dalloc(4 * INK_D * 4);
  for (int j = 0; j < 3; j++) { inb[j] = dalloc(INK_D * 4); nb[j] = dalloc(INK_D * 4); }
  Qb = dalloc(INK_QD * 4); Kp = dalloc(INK_KVD * 4); Vp = dalloc(INK_KVD * 4); Kb = dalloc(INK_KVD * 4); Vb = dalloc(INK_KVD * 4);
  Rb = dalloc(INK_NREL * INK_NH * 4); Sb = dalloc(INK_NH * 4); Gb = dalloc(INK_QD * 4); dynk = dalloc(32 * 4); dynv = dalloc(32 * 4);
  qo = dalloc(INK_QD * 4); table = dalloc(INK_NH * (INK_EXT + 1) * 4); ob = dalloc(INK_QD * 4); ab = dalloc(INK_D * 4);
  ffi = dalloc(INK_D * 4); mb = dalloc(INK_D * 4); mn = dalloc(INK_D * 4);
  rlog = dalloc(INK_NE * 4); ew = dalloc(INK_TOPK * 4); sel = dalloc(INK_TOPK * 4);
  gub = dalloc(INK_TOPK * 2 * INK_FF * 4); actb = dalloc(INK_TOPK * INK_FF * 4); dnb = dalloc(INK_TOPK * INK_D * 4); moe = dalloc(INK_D * 4);
  xq = dalloc(INK_TOPK * INK_FF + INK_D); xd = dalloc((INK_TOPK * INK_FF + INK_D) / 32 * 4);
  logits = dalloc((size_t)INK_V * 4);
  hd_buf ub; if (hd_alloc(dev, 4096, HD_MEM_UNCACHED, &ub)) DIE("ub"); tokb = ub.ptr; outtok = tokb + 16;

  hd_code *code = hd_load(dev, argv[2]);
  struct { hd_kernel *k; const char *n; } ks[] = {
    { &k_embed, "k_embed" }, { &k_rmsnorm, "k_rmsnorm" }, { &k_mix, "k_mix" }, { &k_control, "k_control" }, { &k_mv_bf16, "k_mv_bf16" },
    { &k_mv_f32, "k_mv_f32" }, { &k_conv, "k_conv" }, { &k_prep, "k_prep" }, { &k_attn, "k_attn" }, { &k_gate, "k_gate" }, { &k_add, "k_add" },
    { &k_router, "k_router" }, { &k_q8, "k_q8" }, { &k_mv_nvfp4, "k_mv_nvfp4" }, { &k_mv_bf16x, "k_mv_bf16x" }, { &k_situ, "k_situ" },
    { &k_combine, "k_combine" }, { &k_argmax, "k_argmax" } };
  for (size_t i = 0; i < sizeof ks / sizeof *ks; i++) if (hd_kernel_get(code, ks[i].n, ks[i].k)) DIE("kernel %s missing", ks[i].n);

  const int n_gen = atoi(argv[3]);
  const int np = argc - 4;
  reset_state();
  uint32_t pos = 0;
  dump_on = getenv("INK_DUMP") != NULL;
  double tp = now();
  for (int i = 0; i < np; i++) { forward((uint32_t)atoi(argv[4 + i]), pos++); hd_finish(q); dump_on = 0; }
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
