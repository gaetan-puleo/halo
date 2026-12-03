// Qwen3.8-Flash-Next (qwen4exp, 48 layers, 512 experts) engine on halo (Strix Halo only). v1: correctness-first decode.
//   q38 <model-00001-of-0000N.gguf> <q38.hsaco> <n_gen> tok0 tok1 ...      greedy generation from token ids
// The 28.8 GB per-layer n-gram embedding table stays in host memory (16 rows of 160 are gathered per token);
// every other tensor is copied to the GPU arena, Q8_0 tensors repacked as int8 values | f16 scales.
#define _GNU_SOURCE
#include "halo.h"
#include "q38.h"
#include "llama.h"   // tokenizer only (vocab_only model) for the server
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <signal.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + t.tv_nsec * 1e-9; }
#define DIE(...) do { fprintf(stderr, "q38: " __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

// ============================================================ GGUF (split files)
enum { GG_F32 = 0, GG_Q5_1 = 7, GG_Q8_0 = 8, GG_Q4_K = 12, GG_Q5_K = 13, GG_IQ4_NL = 20, GG_BF16 = 30 };
typedef struct { char name[96]; uint32_t type; uint64_t ne[4]; int sh; uint64_t off; size_t bytes; uint8_t *dev; } tens;
typedef struct { int fd; const uint8_t *map; size_t size, data_off; } shard;
static tens *T; static int NT;
static shard SH[16]; static int NSH;
static uint64_t ple_mult[3], ple_off[Q38_PLE_NH], ple_vs[Q38_PLE_NH];

static size_t tbytes(uint32_t ty, uint64_t n) {
  switch (ty) {
    case GG_F32: return n * 4; case GG_BF16: return n * 2;
    case GG_Q8_0: return n / 32 * 34; case GG_Q5_1: return n / 32 * 24; case GG_IQ4_NL: return n / 32 * 18;
    case GG_Q4_K: return n / 256 * 144; case GG_Q5_K: return n / 256 * 176;
  }
  DIE("unsupported tensor type %u", ty);
}
static const uint8_t *gp;
static uint64_t rd64(void) { uint64_t v; memcpy(&v, gp, 8); gp += 8; return v; }
static uint32_t rd32(void) { uint32_t v; memcpy(&v, gp, 4); gp += 4; return v; }
static uint64_t rdn(uint32_t ty) {   // integer scalar of any width
  switch (ty) { case 0: case 1: { uint8_t v = *gp; gp += 1; return v; } case 2: case 3: { uint16_t v; memcpy(&v, gp, 2); gp += 2; return v; }
                case 4: case 5: return rd32(); case 10: case 11: return rd64(); }
  DIE("bad integer type %u", ty);
}
static void skip_val(uint32_t ty) {
  static const int sz[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
  if (ty == 8) { uint64_t n = rd64(); gp += n; }
  else if (ty == 9) { uint32_t et = rd32(); uint64_t n = rd64(); for (uint64_t i = 0; i < n; i++) skip_val(et); }
  else gp += sz[ty];
}
static void read_arr(uint64_t *dst, uint32_t max) {
  const uint32_t et = rd32(); const uint64_t n = rd64();
  if (n > max) DIE("array too long");
  for (uint64_t i = 0; i < n; i++) dst[i] = rdn(et);
}
static void shard_open(int s, const char *path) {
  shard *h = &SH[s];
  h->fd = open(path, O_RDONLY); if (h->fd < 0) DIE("open %s", path);
  struct stat st; fstat(h->fd, &st); h->size = (size_t)st.st_size;
  h->map = mmap(NULL, h->size, PROT_READ, MAP_SHARED, h->fd, 0);   // page-aligned: expert ranges are registered with the GPU
  if (h->map == MAP_FAILED || memcmp(h->map, "GGUF", 4)) DIE("%s: not a gguf", path);
  gp = h->map + 8;
  const uint64_t nt = rd64(), nkv = rd64();
  uint64_t align = 32;
  for (uint64_t i = 0; i < nkv; i++) {
    const uint64_t kl = rd64(); const char *k = (const char *)gp; gp += kl;
    const uint32_t ty = rd32();
#define KEY(s) (kl == sizeof(s) - 1 && !memcmp(k, s, kl))
    if (KEY("general.architecture")) { const uint64_t n = rd64(); if (n != 8 || memcmp(gp, "qwen4exp", 8)) DIE("architecture is not qwen4exp"); gp += n; }
    else if (KEY("general.alignment")) align = rdn(ty);
    else if (KEY("qwen4exp.ple.layer_multipliers")) read_arr(ple_mult, 3);
    else if (KEY("qwen4exp.ple.head_offsets")) read_arr(ple_off, Q38_PLE_NH);
    else if (KEY("qwen4exp.ple.head_vocab_sizes")) read_arr(ple_vs, Q38_PLE_NH);
    else skip_val(ty);
#undef KEY
  }
  T = realloc(T, (NT + nt) * sizeof *T);
  for (uint64_t i = 0; i < nt; i++) {
    tens *t = &T[NT++];
    memset(t, 0, sizeof *t);
    const uint64_t nl = rd64(); snprintf(t->name, sizeof t->name, "%.*s", (int)nl, gp); gp += nl;
    const uint32_t nd = rd32(); t->ne[1] = t->ne[2] = t->ne[3] = 1;
    for (uint32_t d = 0; d < nd; d++) t->ne[d] = rd64();
    t->type = rd32(); t->off = rd64(); t->sh = s;
    t->bytes = tbytes(t->type, t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]);
  }
  const size_t off = (size_t)(gp - h->map); h->data_off = (off + align - 1) / align * align;
}
static tens *find(const char *fmt, ...) {
  char name[128]; va_list ap; va_start(ap, fmt); vsnprintf(name, sizeof name, fmt, ap); va_end(ap);
  for (int i = 0; i < NT; i++) if (!strcmp(T[i].name, name)) return &T[i];
  return NULL;
}
static tens *need(int type, uint64_t n0, uint64_t n1, uint64_t n2, const char *fmt, ...) {
  char name[128]; va_list ap; va_start(ap, fmt); vsnprintf(name, sizeof name, fmt, ap); va_end(ap);
  tens *t = find("%s", name);
  if (!t) DIE("missing tensor %s", name);
  if ((type >= 0 && t->type != (uint32_t)type) || t->ne[0] != n0 || t->ne[1] != n1 || t->ne[2] != n2)
    DIE("%s: type %u dims %lu x %lu x %lu (want %d %lu x %lu x %lu)", name, t->type, (unsigned long)t->ne[0], (unsigned long)t->ne[1],
        (unsigned long)t->ne[2], type, (unsigned long)n0, (unsigned long)n1, (unsigned long)n2);
  return t;
}

// ============================================================ device memory
static hd_dev *dev;
static hd_queue *q;
static hd_buf arena; static size_t arena_off;
static void *dalloc(size_t n) {
  arena_off = (arena_off + 255) & ~(size_t)255;
  if (arena_off + n > arena.size) DIE("arena overflow");
  void *p = (uint8_t *)arena.ptr + arena_off; arena_off += n; return p;
}
static void pread_all(int fd, void *dst, size_t n, off_t off) {
  uint8_t *d = dst;
  while (n) { const ssize_t r = pread(fd, d, n > ((size_t)1 << 30) ? ((size_t)1 << 30) : n, off); if (r <= 0) DIE("read"); d += r; n -= (size_t)r; off += r; }
}
// copy a tensor to its arena slot; Q8_0 is repacked as qs [rows][K] int8 | d [rows][K / 32] f16 (same size)
static void upload(tens *t) {
  const shard *h = &SH[t->sh];
  const off_t src = (off_t)(h->data_off + t->off);
  if (t->type != GG_Q8_0) { pread_all(h->fd, t->dev, t->bytes, src); return; }
  const uint64_t K = t->ne[0], rows = t->ne[1] * t->ne[2] * t->ne[3], nb = K / 32;
  int8_t *qs = (int8_t *)t->dev; uint16_t *dd = (uint16_t *)(t->dev + rows * K);
  const uint64_t CH = 4096;
  uint8_t *tmp = malloc(CH * nb * 34);
  for (uint64_t r0 = 0; r0 < rows; r0 += CH) {
    const uint64_t nr = rows - r0 < CH ? rows - r0 : CH;
    pread_all(h->fd, tmp, nr * nb * 34, src + (off_t)(r0 * nb * 34));
    for (uint64_t r = 0; r < nr; r++)
      for (uint64_t b = 0; b < nb; b++) {
        const uint8_t *blk = tmp + (r * nb + b) * 34;
        memcpy(&dd[(r0 + r) * nb + b], blk, 2);
        memcpy(&qs[(r0 + r) * K + b * 32], blk + 2, 32);
      }
  }
  free(tmp);
}

// ============================================================ weights
typedef struct { const int8_t *qs; const uint16_t *d; } q8w;
static q8w Q8(tens *t) { return (q8w){ (const int8_t *)t->dev, (const uint16_t *)(t->dev + t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]) }; }
typedef struct {
  const float *hca_norm, *hcf_norm, *hca_inj, *hcf_inj; q8w hca_down, hca_up, hcf_down, hcf_up;
  q8w qkv, z, ssm_out; const float *alpha, *beta, *conv1d, *dt, *A, *ssm_norm;     // gated delta net
  q8w wq, wk, wv, wo; const float *qn, *kn;                                          // full attention
  const float *iw, *iqn, *ikn;                                                       // QSA indexer: f32 [640][2560] = q | k
  const uint16_t *router_b, *alpha_b, *beta_b, *shinp_b, *iq_b, *ik_b;              // bf16 views (values exact in bf16)
  const float *router, *sh_inp; q8w sh_gate, sh_up, sh_down;                         // MoE
  const uint8_t *eg, *eu, *ed; int eg_q5, ed_q8; q8w ed8;
} layer;
static layer L[Q38_NL];
static q8w tok_embd, lm_head, ohc_down, ohc_up, ple_key, ple_val;
static const float *ohc_norm, *ple_nk, *ple_nq, *ple_nc, *ple_cw;
static const uint8_t *ple_tab;   // host: per_layer_token_embd (IQ4_NL [rows][160])

// Weights: every tensor but the n-gram table goes to one GPU buffer, in file order (Q8_0 repacked). The disk is slow
// (~0.5 GB/s for 77 GiB), so `q38 hold` loads it once and keeps it; other q38 processes import it as a dma-buf
// through the unix socket HOLD_SOCK (zero copy) and fall back to loading it themselves.
#include <sys/socket.h>
#include <sys/un.h>
#define HOLD_SOCK "/tmp/halo-q38.sock"
static hd_buf wbuf, hostbuf, phostbuf;
static int is_host(const tens *t) { return !strcmp(t->name, "per_layer_token_embd.weight"); }
static size_t layout(void) {   // offsets of the GPU tensors in the weight buffer
  size_t cur = 0;
  for (int i = 0; i < NT; i++) if (!is_host(&T[i])) { cur = (cur + 255) & ~(size_t)255; T[i].dev = (uint8_t *)cur; cur += T[i].bytes; }
  return cur;
}
static void fill_weights(void) {
  const double t0 = now();
  #pragma omp parallel for schedule(dynamic, 1)
  for (int i = 0; i < NT; i++) if (!is_host(&T[i])) upload(&T[i]);
  for (int s = 0; s < NSH; s++) posix_fadvise(SH[s].fd, 0, 0, POSIX_FADV_DONTNEED);   // the data now lives in the GPU buffer
  fprintf(stderr, "load: %.1f s\n", now() - t0);
}
static int hold_connect(void) {
  const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  struct sockaddr_un sa = { .sun_family = AF_UNIX }; snprintf(sa.sun_path, sizeof sa.sun_path, "%s", HOLD_SOCK);
  if (connect(fd, (struct sockaddr *)&sa, sizeof sa)) { close(fd); return -1; }
  char buf[64]; struct iovec io = { buf, sizeof buf };
  char cm[CMSG_SPACE(sizeof(int))]; struct msghdr m = { .msg_iov = &io, .msg_iovlen = 1, .msg_control = cm, .msg_controllen = sizeof cm };
  const ssize_t k = recvmsg(fd, &m, 0);
  close(fd);
  struct cmsghdr *c = CMSG_FIRSTHDR(&m);
  if (k <= 0 || !c || c->cmsg_type != SCM_RIGHTS) return -1;
  int dfd; memcpy(&dfd, CMSG_DATA(c), sizeof dfd);
  return dfd;
}
static void hold(void) {   // keep the weights, hand out the dma-buf
  signal(SIGPIPE, SIG_IGN);   // a client that re-execs before reading must not kill the holder
  const int dfd = hd_export(dev, &wbuf);
  if (dfd < 0) DIE("export: %s", strerror(-dfd));
  unlink(HOLD_SOCK);
  const int ls = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  struct sockaddr_un sa = { .sun_family = AF_UNIX }; snprintf(sa.sun_path, sizeof sa.sun_path, "%s", HOLD_SOCK);
  if (bind(ls, (struct sockaddr *)&sa, sizeof sa) || listen(ls, 16)) DIE("bind %s", HOLD_SOCK);
  fprintf(stderr, "holding %.1f GiB of weights on %s\n", wbuf.size / 1073741824.0, HOLD_SOCK);
  for (;;) {
    const int c = accept(ls, NULL, NULL);
    if (c < 0) continue;
    char buf[8] = "q38w"; struct iovec io = { buf, 4 };
    char cm[CMSG_SPACE(sizeof(int))]; memset(cm, 0, sizeof cm);
    struct msghdr m = { .msg_iov = &io, .msg_iovlen = 1, .msg_control = cm, .msg_controllen = sizeof cm };
    struct cmsghdr *h = CMSG_FIRSTHDR(&m); h->cmsg_level = SOL_SOCKET; h->cmsg_type = SCM_RIGHTS; h->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(h), &dfd, sizeof dfd);
    sendmsg(c, &m, MSG_NOSIGNAL);
    close(c);
  }
}
static void weights(int holding) {
  const size_t total = layout();
  if (!holding) {
    const int dfd = hold_connect();
    if (dfd >= 0 && hd_import(dev, dfd, total, &wbuf) == 0) {
      close(dfd);
      for (int i = 0; i < NT; i++) if (!is_host(&T[i])) T[i].dev = (uint8_t *)wbuf.ptr + (size_t)T[i].dev;
      fprintf(stderr, "weights: %.1f GiB imported from %s\n", total / 1073741824.0, HOLD_SOCK);
      return;
    }
  }
  if (hd_alloc(dev, total, HD_MEM_CACHED, &wbuf)) DIE("weight buffer (%zu MiB)", total >> 20);
  for (int i = 0; i < NT; i++) if (!is_host(&T[i])) T[i].dev = (uint8_t *)wbuf.ptr + (size_t)T[i].dev;
  fill_weights();
}
// bf16 copy of f32 weights whose values are exact in bf16 (checked: the run aborts otherwise)
static const uint16_t *to_bf16(const float *w, size_t n) {
  uint16_t *o = dalloc(n * 2);
  for (size_t i = 0; i < n; i++) {
    uint32_t v; memcpy(&v, &w[i], 4);
    if (v & 0xffffu) DIE("f32 weight not exact in bf16");
    o[i] = (uint16_t)(v >> 16);
  }
  return o;
}
static void load_model(int holding) {
  const uint64_t D = Q38_D;
  tens *pt = need(GG_IQ4_NL, Q38_PLE_HD, 320001536, 1, "per_layer_token_embd.weight");   // stays on the host
  ple_tab = SH[pt->sh].map + SH[pt->sh].data_off + pt->off;
  weights(holding);
  if (holding) return;
  if (hd_alloc(dev, (size_t)6 << 30, HD_MEM_CACHED, &arena)) DIE("state arena");
  tok_embd = Q8(need(GG_Q8_0, D, Q38_V, 1, "token_embd.weight"));
  lm_head = Q8(need(GG_Q8_0, D, Q38_V, 1, "output.weight"));
  ohc_norm = (const float *)need(GG_F32, Q38_HCD, 1, 1, "output_hc_norm.weight")->dev;   // flat [hc][D]
  ohc_down = Q8(need(GG_Q8_0, Q38_HCD, Q38_HCR, 1, "output_hc_down.weight"));
  ohc_up = Q8(need(GG_Q8_0, Q38_HCR, Q38_HCD, 1, "output_hc_up.weight"));
  ple_key = Q8(need(GG_Q8_0, D, Q38_HCD, 1, "blk.%u.ple_key.weight", Q38_PLE_L));
  ple_val = Q8(need(GG_Q8_0, D, D, 1, "blk.%u.ple_value.weight", Q38_PLE_L));
  ple_nk = (const float *)need(GG_F32, Q38_HCD, 1, 1, "blk.%u.ple_norm_key.weight", Q38_PLE_L)->dev;
  ple_nq = (const float *)need(GG_F32, Q38_HCD, 1, 1, "blk.%u.ple_norm_query.weight", Q38_PLE_L)->dev;
  ple_nc = (const float *)need(GG_F32, Q38_HCD, 1, 1, "blk.%u.ple_norm_conv.weight", Q38_PLE_L)->dev;
  ple_cw = (const float *)need(GG_F32, 4, Q38_HCD, 1, "blk.%u.ple_conv1d.weight", Q38_PLE_L)->dev;
  for (uint32_t l = 0; l < Q38_NL; l++) {
    layer *y = &L[l];
#define F32P(n0, n1, ...) (const float *)need(GG_F32, n0, n1, 1, __VA_ARGS__)->dev
    y->hca_norm = F32P(Q38_HCD, 1, "blk.%u.hc_attn_norm.weight", l);
    y->hcf_norm = F32P(Q38_HCD, 1, "blk.%u.hc_ffn_norm.weight", l);
    y->hca_inj = F32P(Q38_HCD, Q38_HC, "blk.%u.hc_attn_inject.weight", l);
    y->hcf_inj = F32P(Q38_HCD, Q38_HC, "blk.%u.hc_ffn_inject.weight", l);
    y->hca_down = Q8(need(GG_Q8_0, Q38_HCD, Q38_HCR, 1, "blk.%u.hc_attn_down.weight", l));
    y->hca_up = Q8(need(GG_Q8_0, Q38_HCR, Q38_HCD, 1, "blk.%u.hc_attn_up.weight", l));
    y->hcf_down = Q8(need(GG_Q8_0, Q38_HCD, Q38_HCR, 1, "blk.%u.hc_ffn_down.weight", l));
    y->hcf_up = Q8(need(GG_Q8_0, Q38_HCR, Q38_HCD, 1, "blk.%u.hc_ffn_up.weight", l));
    if (q38_is_attn(l)) {
      y->wq = Q8(need(GG_Q8_0, D, Q38_AQF, 1, "blk.%u.attn_q.weight", l));
      y->wk = Q8(need(GG_Q8_0, D, Q38_AKV * Q38_AHD, 1, "blk.%u.attn_k.weight", l));
      y->wv = Q8(need(GG_Q8_0, D, Q38_AKV * Q38_AHD, 1, "blk.%u.attn_v.weight", l));
      y->wo = Q8(need(GG_Q8_0, Q38_AH * Q38_AHD, D, 1, "blk.%u.attn_output.weight", l));
      y->qn = F32P(Q38_AHD, 1, "blk.%u.attn_q_norm.weight", l);
      y->kn = F32P(Q38_AHD, 1, "blk.%u.attn_k_norm.weight", l);
      y->iqn = F32P(Q38_IDXD, 1, "blk.%u.indexer.q_norm.weight", l);
      y->ikn = F32P(Q38_IDXD, 1, "blk.%u.indexer.k_norm.weight", l);
      {   // BF16 projections -> one f32 matrix (exact), rows 0..511 = q heads, 512..639 = k
        const tens *tq = need(GG_BF16, D, Q38_IDXH * Q38_IDXD, 1, "blk.%u.indexer.q_proj.weight", l);
        const tens *tk = need(GG_BF16, D, Q38_IDXD, 1, "blk.%u.indexer.k_proj.weight", l);
        float *w = dalloc((size_t)640 * D * 4);
        const uint16_t *bq = (const uint16_t *)tq->dev, *bk = (const uint16_t *)tk->dev;
        for (size_t i = 0; i < (size_t)512 * D; i++) { const uint32_t v = (uint32_t)bq[i] << 16; memcpy(&w[i], &v, 4); }
        for (size_t i = 0; i < (size_t)128 * D; i++) { const uint32_t v = (uint32_t)bk[i] << 16; memcpy(&w[512 * D + i], &v, 4); }
        y->iw = w;
        y->iq_b = bq; y->ik_b = bk;
      }
    } else {
      y->qkv = Q8(need(GG_Q8_0, D, Q38_GQKV, 1, "blk.%u.attn_qkv.weight", l));
      y->z = Q8(need(GG_Q8_0, D, Q38_GZ, 1, "blk.%u.attn_gate.weight", l));
      y->ssm_out = Q8(need(GG_Q8_0, Q38_GZ, D, 1, "blk.%u.ssm_out.weight", l));
      y->alpha = F32P(D, Q38_GVH, "blk.%u.ssm_alpha.weight", l);
      y->beta = F32P(D, Q38_GVH, "blk.%u.ssm_beta.weight", l);
      y->conv1d = F32P(4, Q38_GQKV, "blk.%u.ssm_conv1d.weight", l);
      y->dt = F32P(Q38_GVH, 1, "blk.%u.ssm_dt.bias", l);
      y->A = F32P(Q38_GVH, 1, "blk.%u.ssm_a", l);
      y->ssm_norm = F32P(Q38_GHD, 1, "blk.%u.ssm_norm.weight", l);
    }
    y->router = F32P(D, Q38_NE, "blk.%u.ffn_gate_inp.weight", l);
    y->sh_inp = F32P(D, 1, "blk.%u.ffn_gate_inp_shexp.weight", l);
    y->router_b = to_bf16(y->router, (size_t)Q38_NE * D); y->shinp_b = to_bf16(y->sh_inp, D);
    if (!q38_is_attn(l)) { y->alpha_b = to_bf16(y->alpha, (size_t)Q38_GVH * D); y->beta_b = to_bf16(y->beta, (size_t)Q38_GVH * D); }
    y->sh_gate = Q8(need(GG_Q8_0, D, Q38_FF, 1, "blk.%u.ffn_gate_shexp.weight", l));
    y->sh_up = Q8(need(GG_Q8_0, D, Q38_FF, 1, "blk.%u.ffn_up_shexp.weight", l));
    y->sh_down = Q8(need(GG_Q8_0, Q38_FF, D, 1, "blk.%u.ffn_down_shexp.weight", l));
    tens *g = need(-1, D, Q38_FF, Q38_NE, "blk.%u.ffn_gate_exps.weight", l), *u = need(-1, D, Q38_FF, Q38_NE, "blk.%u.ffn_up_exps.weight", l);
    if (g->type != u->type || (g->type != GG_Q4_K && g->type != GG_Q5_K)) DIE("layer %u: expert gate/up type %u/%u", l, g->type, u->type);
    y->eg = g->dev; y->eu = u->dev; y->eg_q5 = g->type == GG_Q5_K;
    tens *dn = need(-1, Q38_FF, D, Q38_NE, "blk.%u.ffn_down_exps.weight", l);
    if (dn->type == GG_Q8_0) { y->ed_q8 = 1; y->ed8 = Q8(dn); }
    else if (dn->type == GG_Q5_1) y->ed = dn->dev;
    else DIE("layer %u: expert down type %u", l, dn->type);
#undef F32P
  }
}

// ============================================================ kernels
static hd_kernel k_q81, k_embed, k_hcnorm, k_hcmix, k_mvq8, k_mvq8_8, k_mvq8_4, k_mvf, k_mvq4k, k_mvq5k, k_mvq51, k_gconv, k_grec,
                 k_aprep, k_adec, k_route, k_moe_act, k_moe_comb, k_ple, k_argmax,
                 k_q81u, k_embed_b, k_hcnorm_b, k_hcmix_b, k_mvf_b, k_gq8, k_gq8_16, k_gq51, k_gq51_16, k_gq4k, k_gq4k_16, k_gq5k, k_gq5k_16,
                 k_gconv_b, k_gl2_b, k_gscan, k_gnorm_b, k_aprep_b, k_adec_b, k_route_b, k_sort_count, k_sort_scan, k_sort_scatter,
                 k_moe_tiles, k_moe_act_b, k_moe_comb_b, k_ple_b1, k_ple_b2, k_ple_hist, k_touch, k_gemm_f32, k_gl2_t, k_g2q8, k_g2q51, k_g2q4k, k_g2q5k, k_attn_b, k_gscan2, k_attn_b_x1, k_attn_b_x3, k_hcnorm_inj, k_g2hcmix, k_g2hcmix_x,
                 k_gconv_m, k_grec_m, k_aprep_m, k_adec_m, k_ple_m, k_argmax_m, k_gq_reduce, k_mvf_m, k_cand_m,
                 k_idx_prep, k_idx_pool, k_idx_score, k_idx_topk, k_adec_sel, k_asel_b, k_hcup_mix, k_asel2_b, k_gconv_v, k_gconv_vstate, k_gscan_v, k_ple_b2_v, k_ple_hist_v, k_mvbf, k_gscan3, k_gemm_f32b, k_g2act8, k_g2act4k, k_g2act5k;
static int g1, old_att, old_scan;   // Q38_G1: first GEMM version (64 + 16-row expert tiles); Q38_OLDATT / Q38_OLDSCAN
static int grp;
static uint64_t *prof_ts; static const char *prof_nm[262144]; static int prof_n = -1;
static const char *grp_name; static char grp_names[64][80]; static int ngrp_names;
static int prof_nogrp;   // Q38_PROF=3: CPU-timed, every kernel on its own (no concurrent groups)
static int nobar;   // Q38_X_NOBAR (timing experiment, wrong results): no barriers inside a decode layer
static void GB(void) { if (nobar) return; if (prof_nogrp && prof_n >= 0) return; grp = 1; grp_name = NULL; }
static int prof_cpu; static double prof_t0;
static void prof_mark(const char *nm) {   // Q38_PROF=2: wall time per kernel (queue drained after each)
  hd_finish(q); const double t = now();
  prof_nm[prof_n] = nm; prof_ts[++prof_n] = (uint64_t)((t - prof_t0) * 1e9); 
}
static void GE(void) {
  if (nobar) return;
  if (prof_nogrp && prof_n >= 0) return;
  grp = 0; hd_barrier(q);
  if (prof_n >= 0 && prof_n < 262143) {   // a group shows as "first kernel+"
    char nm[80]; snprintf(nm, sizeof nm, "%s+", grp_name ? grp_name : "?");
    int i; for (i = 0; i < ngrp_names; i++) if (!strcmp(grp_names[i], nm)) break;
    if (i == ngrp_names && ngrp_names < 64) snprintf(grp_names[ngrp_names++], 80, "%s", nm);
    if (prof_cpu) prof_mark(grp_names[i < 64 ? i : 63]); else { prof_nm[prof_n] = grp_names[i < 64 ? i : 63]; hd_timestamp(q, &prof_ts[++prof_n]); }
  }
}
static const char *plabel;   // overrides the kernel name in the profile (set by the GEMM wrappers)
static char plabels[256][48]; static int nplabels;
static const char *mklabel(const char *k, uint32_t n, uint32_t kk) {
  char b[48]; snprintf(b, sizeof b, "%s %ux%u", k, n, kk);
  for (int i = 0; i < nplabels; i++) if (!strcmp(plabels[i], b)) return plabels[i];
  if (nplabels == 256) return "?";
  snprintf(plabels[nplabels], 48, "%s", b); return plabels[nplabels++];
}
static void D(hd_kernel *k, uint32_t gx, uint32_t gy, uint32_t blk, const void *a, uint32_t n) {
  hd_dispatch(q, k, a, n, gx, gy, 1, blk, 1, 1);
  const char *nm = plabel ? plabel : k->name; plabel = NULL;
  if (grp && !grp_name) grp_name = nm;
  if (!grp) {
    hd_barrier(q);
    if (prof_n >= 0 && prof_n < 262143) { if (prof_cpu) prof_mark(nm); else { prof_nm[prof_n] = nm; hd_timestamp(q, &prof_ts[++prof_n]); } }
  }
}
// Q38_PROF: per-kernel GPU time (a timestamp after every barrier; grouped launches show as "(group)")
static void prof_start(void) {
  static hd_buf pb; if (!pb.size && hd_alloc(dev, 262144 * 8, HD_MEM_UNCACHED, &pb)) DIE("prof"); prof_ts = pb.ptr;
  prof_n = 0;
  const int pm = getenv("Q38_PROF") ? atoi(getenv("Q38_PROF")) : 0;   // 1 GPU timestamps, 2 CPU, 3 CPU + no groups, 4 GPU + no groups
  prof_cpu = pm == 2 || pm == 3;
  prof_nogrp = pm == 3 || pm == 4;
  if (prof_cpu) { hd_finish(q); prof_t0 = now(); prof_ts[0] = 0; } else hd_timestamp(q, &prof_ts[0]);
}
static void prof_report(void) {
  const char *nm[160]; double tt[160]; int cnt[160], nn = 0; double tot = 0;
  for (int i = 0; i < prof_n; i++) {
    const double us = (prof_ts[i + 1] - prof_ts[i]) / (prof_cpu ? 1000.0 : hd_gpu_ticks_per_us());
    int j; for (j = 0; j < nn; j++) if (!strcmp(nm[j], prof_nm[i])) break;
    if (j == nn) { if (nn == 160) continue; nm[nn] = prof_nm[i]; tt[nn] = 0; cnt[nn] = 0; nn++; }
    tt[j] += us; cnt[j]++; tot += us;
  }
  for (int a = 0; a < nn; a++) for (int b = a + 1; b < nn; b++) if (tt[b] > tt[a]) {
    double x = tt[a]; tt[a] = tt[b]; tt[b] = x; int c = cnt[a]; cnt[a] = cnt[b]; cnt[b] = c; const char *s2 = nm[a]; nm[a] = nm[b]; nm[b] = s2; }
  for (int a = 0; a < nn; a++) fprintf(stderr, "  %-16s x%-6d %10.1f us %5.1f%%\n", nm[a], cnt[a], tt[a], 100 * tt[a] / tot);
  fprintf(stderr, "  total %.2f ms (%d dispatch groups)\n", tot / 1000, prof_n);
  prof_n = -1;
}
enum { EP_STORE = 0, EP_SILU4 = 1, EP_RES = 2, EP_SCALE4 = 3, EP_SIGMOID = 4 };
typedef struct { int8_t *q; float *d, *s; } q81;   // q8_1 activations
static q81 q81_alloc(size_t n) { return (q81){ dalloc(n), dalloc(n / 32 * 4), dalloc(n / 32 * 4) }; }

static void quant(const float *x, q81 o, uint32_t n) {
  struct { const float *x; int8_t *q; float *d, *s; uint32_t n; } a = { x, o.q, o.d, o.s, n };
  D(&k_q81, (n + 255) / 256, 1, 256, &a, sizeof a);
}
static void mvq(const q8w *w, const uint32_t *sel, q81 x, float *y, float *res, const float *inj, uint32_t N, uint32_t K, uint32_t xstride,
                uint32_t mode, uint32_t ne) {
  const uint32_t lpr = K >= 2048 ? 32 : K >= 640 ? 8 : 4, rpw = 8 * (32 / lpr);
  struct { const int8_t *qs; const uint16_t *d; const uint32_t *sel; const int8_t *xq; const float *xd; float *y, *res; const float *inj;
           uint32_t n, k, xstride, mode; } a = { w->qs, w->d, sel, x.q, x.d, y, res, inj, N, K, xstride, mode };
  D(lpr == 32 ? &k_mvq8 : lpr == 8 ? &k_mvq8_8 : &k_mvq8_4, (N + rpw - 1) / rpw, ne, 256, &a, sizeof a);
}
static void mvf(const float *w, const float *x, float *y, uint32_t N, uint32_t K, uint32_t mode) {
  struct { const float *w, *x; float *y; uint32_t n, k, mode; } a = { w, x, y, N, K, mode };
  D(&k_mvf, (N + 7) / 8, 1, 256, &a, sizeof a);
}
static void mvbf(const uint16_t *w, const float *x, float *y, uint32_t N, uint32_t K, uint32_t mode) {   // same results as mvf
  if (g1) DIE("mvbf");
  struct { const uint16_t *w; const float *x; float *y; uint32_t n, k, mode; } a = { w, x, y, N, K, mode };
  D(&k_mvbf, (N + 7) / 8, 1, 256, &a, sizeof a);
}

// ---- state and scratch
static float *res, *xn, *lo, *gate, *mixed, *inj_a, *inj_f, *qkv, *zb, *alb, *beb, *cvb, *qf, *kk, *vv, *qr, *lg, *gu, *shg, *shu, *dn, *shb, *sgb, *logits;
static float *keyb, *valb, *ple_hist, *rope_cs, *emb;
static q81 xnq, loq, mq, yq, oq, aq, embq;
static uint32_t *sel, *tokb, *outtok;
static float *wsel;
static float *gS[Q38_NL], *gC[Q38_NL];        // gated delta net: state [48][128][128], conv state [10240][3]
static _Float16 *kc[Q38_NL], *vc[Q38_NL];     // full attention caches [ctx][2][256]
static _Float16 *ik[Q38_NL], *ip[Q38_NL];     // QSA indexer caches: raw keys [ctx][128], pooled block keys [ctx / 4][128]
static float *d_iqk, *d_iq, *d_isc, *d_pcs; static uint32_t *d_isel;

static void alloc_state(void) {
  res = dalloc(Q38_HCD * 4); xn = dalloc(Q38_HCD * 4); lo = dalloc(Q38_HCR * 4); gate = dalloc(Q38_HCD * 4); mixed = dalloc(Q38_D * 4);
  inj_a = dalloc(64); inj_f = dalloc(64);
  xnq = q81_alloc(Q38_HCD); loq = q81_alloc(Q38_HCR); mq = q81_alloc(Q38_D); yq = q81_alloc(Q38_GZ); oq = q81_alloc(Q38_AH * Q38_AHD);
  aq = q81_alloc((Q38_TOPK + 1) * Q38_FF); embq = q81_alloc(Q38_D);
  qkv = dalloc(Q38_GQKV * 4); zb = dalloc(Q38_GZ * 4); alb = dalloc(256); beb = dalloc(256); cvb = dalloc(Q38_GQKV * 4);
  qf = dalloc(Q38_AQF * 4); kk = dalloc(512 * 4); vv = dalloc(512 * 4); qr = dalloc(Q38_AH * Q38_AHD * 4);
  lg = dalloc(Q38_NE * 4); gu = dalloc(Q38_TOPK * 2 * Q38_FF * 4); shg = dalloc(Q38_FF * 4); shu = dalloc(Q38_FF * 4);
  dn = dalloc(Q38_TOPK * Q38_D * 4); shb = dalloc(Q38_D * 4); sgb = dalloc(64);
  sel = dalloc(64); wsel = dalloc(64);
  logits = dalloc((size_t)Q38_V * 4);
  keyb = dalloc(Q38_HCD * 4); valb = dalloc(Q38_D * 4); ple_hist = dalloc((size_t)Q38_PLE_HIST * Q38_HCD * 4);
  for (uint32_t l = 0; l < Q38_NL; l++) {
    if (q38_is_attn(l)) {
      kc[l] = dalloc((size_t)Q38_MAXCTX * 512 * 2); vc[l] = dalloc((size_t)Q38_MAXCTX * 512 * 2);
      ik[l] = dalloc((size_t)Q38_MAXCTX * Q38_IDXD * 2); ip[l] = dalloc((size_t)Q38_MAXCTX / Q38_KP * Q38_IDXD * 2);
    }
    else { gS[l] = dalloc((size_t)Q38_GVH * 128 * 128 * 4); gC[l] = dalloc((size_t)Q38_GQKV * 3 * 4); }
  }
  if (hd_alloc(dev, 65536, HD_MEM_UNCACHED, &hostbuf)) DIE("host buffer");
  tokb = hostbuf.ptr; outtok = tokb + 16; rope_cs = (float *)(tokb + 64); emb = (float *)(tokb + 256); d_pcs = (float *)(tokb + 4096);
  d_iqk = dalloc(640 * 4); d_iq = dalloc(512 * 4); d_isc = dalloc((size_t)Q38_MAXCTX / Q38_KP * 4); d_isel = dalloc((Q38_SEL + 1) * 4);
}
static void reset_state(void) {
  for (uint32_t l = 0; l < Q38_NL; l++)
    if (!q38_is_attn(l)) { memset(gS[l], 0, (size_t)Q38_GVH * 128 * 128 * 4); memset(gC[l], 0, (size_t)Q38_GQKV * 3 * 4); }
  memset(ple_hist, 0, (size_t)Q38_PLE_HIST * Q38_HCD * 4);
}

// ---- per-layer n-gram embedding rows (host): hash of the token and its 2 predecessors, EOS cuts the window
#define Q38_EOS 248044u        // <|endoftext|>
#define Q38_IM_END 248046u     // <|im_end|>
#define Q38_THINK 248068u      // <think>
#define Q38_THINK_END 248069u  // </think>
static const int8_t kv_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
// The table is a file mapping (28.8 GB): a row not in the page cache is a random NVMe read, so callers gather many rows
// in parallel (OpenMP): 16 per token, one task per (token, head).
static void ple_head(const uint32_t *toks, uint32_t pos, uint32_t h, float *out) {
  int64_t ctx[3]; ctx[0] = toks[pos];
  int cut = 0;
  for (uint32_t s = 1; s < 3; s++) {
    const int64_t t = pos >= s ? (int64_t)toks[pos - s] : -1;
    cut = cut || t < 0 || t == Q38_EOS;
    ctx[s] = cut ? Q38_EOS : t;
  }
  {
    const uint32_t n = 2 + h / 8;
    uint64_t mx = (uint64_t)ctx[0] * ple_mult[0];
    for (uint32_t j = 1; j < n; j++) mx ^= (uint64_t)ctx[j] * ple_mult[j];
    {
      const uint64_t row = mx % ple_vs[h] + ple_off[h];
      const uint8_t *r = ple_tab + row * (Q38_PLE_HD / 32) * 18;
      for (uint32_t b = 0; b < Q38_PLE_HD / 32; b++) {
        _Float16 dh; memcpy(&dh, r + b * 18, 2); const float d = (float)dh;
        const uint8_t *qs = r + b * 18 + 2;
        for (uint32_t j = 0; j < 16; j++) {
          out[h * Q38_PLE_HD + b * 32 + j] = d * kv_iq4nl[qs[j] & 15];
          out[h * Q38_PLE_HD + b * 32 + j + 16] = d * kv_iq4nl[qs[j] >> 4];
        }
      }
    }
  }
}
static void ple_embed(const uint32_t *toks, uint32_t pos, float *out) {
  #pragma omp parallel for schedule(static, 1) num_threads(16)
  for (uint32_t h = 0; h < Q38_PLE_NH; h++) ple_head(toks, pos, h, out);
}
// rows r < n: token positions pos[r] of token arrays tk[r]
static void ple_embed_rows(const uint32_t *const *tk, const uint32_t *pos, uint32_t n, float *out) {
  #pragma omp parallel for schedule(dynamic, 4)
  for (uint32_t i = 0; i < n * Q38_PLE_NH; i++) ple_head(tk[i / Q38_PLE_NH], pos[i / Q38_PLE_NH], i % Q38_PLE_NH, out + (size_t)(i / Q38_PLE_NH) * Q38_D);
}

// ---- debug: Q38_DUMP=1 prints buffer sums (first token)
static int dump_on;
static void dsum(const char *name, int il, const float *p, uint32_t n) {
  if (!dump_on) return;
  hd_finish(q);
  double s = 0, a = 0; for (uint32_t i = 0; i < n; i++) { s += p[i]; a += fabs(p[i]); }
  printf("%s-%d | sum %f abs %f\n", name, il, s, a);
}


static void rope_row(uint32_t pos, float *cs) {   // cos[32] | sin[32] of a position (neox pairs over the 64 rotary dims)
  const float ts = powf(Q38_THETA, -2.0f / (float)Q38_AROT);
  for (uint32_t i = 0; i < Q38_AROT / 2; i++) { const float th = (float)pos * powf(ts, (float)i); cs[i] = cosf(th); cs[32 + i] = sinf(th); }
}
// ============================================================ batched prefill (chunks of PT tokens of one sequence)
#ifndef PT
#define PT 2048u   // prefill chunk (rows); 4096 is not faster (the expert GEMMs are compute-bound at 2048 rows)
#endif
typedef struct { int8_t *q; float *d, *s, *u; } q8u;   // q8_1 + integer block sums
static q8u q8u_alloc(size_t n) { return (q8u){ dalloc(n), dalloc(n / 32 * 4), dalloc(n / 32 * 4), dalloc(n / 32 * 4) }; }
static float *P_res, *P_xn, *P_lo, *P_gate, *P_mixed, *P_inj_a, *P_inj_f, *P_qkv, *P_z, *P_al, *P_be, *P_cv, *P_o, *P_qf, *P_k, *P_v, *P_qr;
static float *P_lg, *P_sg, *P_shg, *P_shu, *P_w, *P_gu, *P_dn, *P_sh, *P_key, *P_val, *P_nx, *P_gv, *P_cs, *P_emb, *P_hsc, *P_part;
static float *P_iqk, *P_iq, *P_isc, *P_pcs; static uint32_t *P_isel, *P_bv, *P_r0v, *P_sr0, *P_sn;
static uint32_t *P_tok, *P_sel, *P_cc, *P_off, *P_lst, *P_tl, *P_ntl, *P_tl16, *P_ntl16;
static q8u P_xq, P_loq, P_mq, P_yq, P_oq, P_aq, P_embq;
static void prefill_alloc(void) {
  const size_t T = PT, NA = (size_t)PT * Q38_TOPK;
  static hd_buf vb;
  if (getenv("Q38_VRAM_RES") && hd_alloc(dev, T * Q38_HCD * 4, HD_MEM_VRAM, &vb) == 0) { P_res = vb.ptr; fprintf(stderr, "P_res in VRAM\n"); }
  else P_res = dalloc(T * Q38_HCD * 4);
  P_xn = dalloc(T * Q38_HCD * 4); P_lo = dalloc(T * Q38_HCR * 4); P_gate = dalloc(T * Q38_HCD * 4);
  P_mixed = dalloc(T * Q38_D * 4); P_inj_a = dalloc(T * 16); P_inj_f = dalloc(T * 16); P_hsc = dalloc(T * 16);
  P_part = dalloc((size_t)192 * 64 * 128 * 4);   // split-K partial sums (M <= 64, slices x tiles <= 192)
  P_xq = q8u_alloc(T * Q38_HCD); P_loq = q8u_alloc(T * Q38_HCR); P_mq = q8u_alloc(T * Q38_D); P_yq = q8u_alloc(T * Q38_GZ);
  P_oq = q8u_alloc(T * Q38_AH * Q38_AHD); P_aq = q8u_alloc((NA + T) * Q38_FF); P_embq = q8u_alloc(T * Q38_D);
  P_qkv = dalloc(T * Q38_GQKV * 4); P_z = dalloc(T * Q38_GZ * 4); P_al = dalloc(T * Q38_GVH * 4); P_be = dalloc(T * Q38_GVH * 4);
  P_cv = dalloc(T * Q38_GQKV * 4); P_o = dalloc(T * Q38_GZ * 4);
  P_qf = dalloc(T * Q38_AQF * 4); P_k = dalloc(T * 512 * 4); P_v = dalloc(T * 512 * 4); P_qr = dalloc(T * Q38_AH * Q38_AHD * 4);
  P_lg = dalloc(T * Q38_NE * 4); P_sg = dalloc(T * 4); P_shg = dalloc(T * Q38_FF * 4); P_shu = dalloc(T * Q38_FF * 4);
  P_sel = dalloc(NA * 4); P_w = dalloc(NA * 4); P_cc = dalloc((NA / 256 + 1) * Q38_NE * 4); P_off = dalloc((Q38_NE + 1) * 4);
  P_lst = dalloc(NA * 4); P_tl = dalloc((NA / 64 + Q38_NE) * 4); P_ntl = dalloc(64); P_tl16 = dalloc((NA / 16 + Q38_NE) * 4); P_ntl16 = dalloc(64);
  P_gu = dalloc(NA * 2 * Q38_FF * 4); P_dn = dalloc(NA * Q38_D * 4); P_sh = dalloc(T * Q38_D * 4);
  P_key = dalloc(T * Q38_HCD * 4); P_val = dalloc(T * Q38_D * 4); P_nx = dalloc(T * Q38_HCD * 4); P_gv = dalloc(T * Q38_HCD * 4);
  if (hd_alloc(dev, T * 4 + T * 64 * 4 + T * Q38_D * 4 + T * 64 * 4 + T * 4 + T * 4 + 2 * 256 * 4 + 4096, HD_MEM_UNCACHED, &phostbuf)) DIE("prefill host buffer");
  P_tok = phostbuf.ptr; P_cs = (float *)(P_tok + T); P_emb = P_cs + T * 64; P_pcs = P_emb + T * Q38_D; P_bv = (uint32_t *)(P_pcs + T * 64);
  P_r0v = P_bv + T; P_sr0 = P_r0v + T; P_sn = P_sr0 + 256;
  P_iqk = dalloc(T * 640 * 4); P_iq = dalloc(T * 512 * 4); P_isc = dalloc(T * (Q38_MAXCTX / Q38_KP) * 4); P_isel = dalloc(T * (Q38_SEL + 1) * 4);
}
static void quant_u(const float *x, q8u o, uint32_t n) {
  struct { const float *x; int8_t *q; float *d, *s, *u; uint32_t n; } a = { x, o.q, o.d, o.s, o.u, n };
  D(&k_q81u, (n + 255) / 256, 1, 256, &a, sizeof a);
}
typedef struct { const void *w; const uint16_t *wd; const int8_t *xq; const float *xd, *xs, *xu; float *y, *res; const float *inj;
                 const uint32_t *tl, *ntl, *off, *lst; uint32_t m, n, k, ldy, mode, div, nfast; float *part; uint32_t kspl; } gqa;
enum { WT_Q8 = 0, WT_Q51 = 1, WT_Q4K = 2, WT_Q5K = 3 };
enum { GE_STORE = 0, GE_SILU4 = 1, GE_RES = 2 };
static hd_kernel *gq_kernel(int wt, int small) {
  if (!g1) return wt == WT_Q8 ? &k_g2q8 : wt == WT_Q51 ? &k_g2q51 : wt == WT_Q4K ? &k_g2q4k : &k_g2q5k;
  switch (wt) { case WT_Q8: return small ? &k_gq8_16 : &k_gq8; case WT_Q51: return small ? &k_gq51_16 : &k_gq51;
                case WT_Q4K: return small ? &k_gq4k_16 : &k_gq4k; default: return small ? &k_gq5k_16 : &k_gq5k; }
}
// dense GEMM of M rows
static void gq(int wt, const void *w, const uint16_t *wd, q8u x, float *y, uint32_t ldy, float *res, const float *inj,
               uint32_t M, uint32_t N, uint32_t K, uint32_t mode) {
  // grid order: Q38_NFAST = bit mask over modes (1 store, 2 silu, 4 residual) choosing N-tile-fastest
  static int nfm = -1; if (nfm < 0) nfm = getenv("Q38_NFAST") ? atoi(getenv("Q38_NFAST")) : 0;
  const uint32_t nfast = !g1 && ((nfm >> mode) & 1);
  gqa a = { w, wd, x.q, x.d, x.s, x.u, y, res, inj, NULL, NULL, NULL, NULL, M, N, K, ldy, mode, 1, nfast, NULL, 1 };
  const int small = g1 && M <= 16;
  if (prof_n >= 0) plabel = mklabel(wt == WT_Q8 ? "q8" : wt == WT_Q51 ? "q51" : wt == WT_Q4K ? "q4k" : "q5k", N, K);
  const uint32_t mt = (M + (small ? 15 : 63)) / (small ? 16 : 64), nt = (N + 127) / 128;
  if (!g1 && M <= 64 && !getenv("Q38_NOSPLIT")) {   // decode batch: split K so that ~160 workgroups stream the weights.
    uint32_t kspl = 1;                              // The split depends on (N, K) only: a row's result is batch-invariant.
    for (uint32_t d = 1; d <= K / 64; d++) if ((K / 64) % d == 0 && nt * d <= 192) kspl = d;
    if (kspl > 1) {
      a.part = P_part; a.kspl = kspl;
      GB();
      a.nfast = 1;   // grid x = N tile, y = the single M tile, z = K slice
      hd_dispatch(q, gq_kernel(wt, 0), &a, sizeof a, nt, 1, kspl, 256, 1, 1);
      GE();
      struct { const float *p; uint32_t m, n, kspl, mode; float *y; uint32_t ldy; float *res; const float *inj; } r = { P_part, M, N, kspl, mode, y, ldy, res, inj };
      if (prof_n >= 0) plabel = mklabel("splitK-reduce", N, K);
      D(&k_gq_reduce, (N + 255) / 256, M, 256, &r, sizeof r);
      return;
    }
  }
  if (nfast) D(gq_kernel(wt, small), nt, mt, 256, &a, sizeof a); else D(gq_kernel(wt, small), mt, nt, 256, &a, sizeof a);
}
static void gq8(const q8w *w, q8u x, float *y, uint32_t ldy, float *res, const float *inj, uint32_t M, uint32_t N, uint32_t K, uint32_t mode) {
  gq(WT_Q8, w->qs, w->d, x, y, ldy, res, inj, M, N, K, mode);
}
// grouped (expert) GEMM over the na assignments: 64-row tiles then 16-row tiles
static void gq_grouped(int wt, const void *w, const uint16_t *wd, q8u x, uint32_t div, float *y, uint32_t ldy, uint32_t N, uint32_t K, uint32_t na) {
  gqa a = { w, wd, x.q, x.d, x.s, x.u, y, NULL, NULL, P_tl, P_ntl, P_off, P_lst, na, N, K, ldy, GE_STORE, div, 0, NULL, 1 };
  GB();
  if (prof_n >= 0) plabel = mklabel(wt == WT_Q8 ? "moe-q8" : wt == WT_Q51 ? "moe-q51" : wt == WT_Q4K ? "moe-q4k" : "moe-q5k", N, K);
  if (g1) D(gq_kernel(wt, 0), na / 64 + Q38_NE, (N + 127) / 128, 256, &a, sizeof a);
  else D(gq_kernel(wt, 0), (N + 127) / 128, na / 64 + Q38_NE, 256, &a, sizeof a);
  if (g1) {
    a.tl = P_tl16; a.ntl = P_ntl16;
    D(gq_kernel(wt, 1), na / 16 + Q38_NE < 4 * Q38_NE ? na / 16 + Q38_NE : 4 * Q38_NE, (N + 127) / 128, 256, &a, sizeof a);
  }
  GE();
}
static void mvf_b(const float *w, const float *x, uint32_t ldx, float *y, uint32_t N, uint32_t K, uint32_t mode, uint32_t T) {
  if (!g1 && T <= 64 && K == 2560) {   // decode batches: a wave holds one weight row, 8 tokens per workgroup row
    struct { const float *w, *x; float *y; uint32_t n, k, mode, ldx, t; } a = { w, x, y, N, K, mode, ldx, T };
    D(&k_mvf_m, (N + 7) / 8, (T + 7) / 8, 256, &a, sizeof a);
    return;
  }
  if (T > 4 && N >= 32) {   // tiled f32 GEMM (64 x 128 tiles for N >= 128, else 64 x 64); N = 1 stays a wave per row
    struct { const float *w, *x; float *y; uint32_t t, n, k, ldx, mode; } a = { w, x, y, T, N, K, ldx, mode };
    if (N >= 128 && getenv("Q38_F32B")) D(&k_gemm_f32b, (T + 63) / 64, (N + 127) / 128, 256, &a, sizeof a);
    else D(&k_gemm_f32, (T + 63) / 64, (N + 63) / 64, 256, &a, sizeof a);
    return;
  }
  struct { const float *w, *x; float *y; uint32_t n, k, mode, ldx; } a = { w, x, y, N, K, mode, ldx };
  D(&k_mvf_b, (N + 7) / 8, T, 256, &a, sizeof a);
}
static void hc_mix_b(const float *nw, const q8w *down, const q8w *up, const float *injw, float *inj, uint32_t T) {
  if (g1) {
    { struct { const float *r, *w; float *xn; int8_t *q; float *d, *s, *u; } a = { P_res, nw, P_xn, P_xq.q, P_xq.d, P_xq.s, P_xq.u };
      D(&k_hcnorm_b, Q38_HC, T, 256, &a, sizeof a); }
    GB();
    gq8(down, P_xq, P_lo, Q38_HCR, NULL, NULL, T, Q38_HCR, Q38_HCD, GE_SILU4);
    if (injw) mvf_b(injw, P_xn, Q38_HCD, inj, Q38_HC, Q38_HCD, EP_SCALE4, T);
    GE();
  } else {   // norm + q8_1 + inject in one pass; the up projection rebuilds xn in its epilogue (fused stream mix)
    struct { const float *r, *w, *iw; float *xn; int8_t *q; float *d, *s, *u, *inj, *hsc; } a =
      { P_res, nw, injw, NULL, P_xq.q, P_xq.d, P_xq.s, P_xq.u, inj, P_hsc };
    D(&k_hcnorm_inj, T, 1, 256, &a, sizeof a);
    gq8(down, P_xq, P_lo, Q38_HCR, NULL, NULL, T, Q38_HCR, Q38_HCD, GE_SILU4);
    quant_u(P_lo, P_loq, T * Q38_HCR);
    struct { gqa g; const float *res, *hsc, *nw; float *mixed; int8_t *q; float *d, *s, *u; } b =
      { { up->qs, up->d, P_loq.q, P_loq.d, P_loq.s, P_loq.u, NULL, NULL, NULL, NULL, NULL, NULL, NULL, T, Q38_HCD, Q38_HCR, 0, GE_STORE, 1, 1, NULL, 1 },
        P_res, P_hsc, nw, P_mixed, P_mq.q, P_mq.d, P_mq.s, P_mq.u };
    if (prof_n >= 0) plabel = mklabel("q8+hcmix", Q38_HCD, Q38_HCR);
    D(getenv("Q38_X_HC") ? &k_g2hcmix_x : &k_g2hcmix, Q38_HCD / 128, (T + 63) / 64, 256, &b, sizeof b);
    return;
  }
  quant_u(P_lo, P_loq, T * Q38_HCR);
  gq8(up, P_loq, P_gate, Q38_HCD, NULL, NULL, T, Q38_HCD, Q38_HCR, GE_STORE);
  { struct { const float *xn, *g; float *m; int8_t *q; float *d, *s, *u; } a = { P_xn, P_gate, P_mixed, P_mq.q, P_mq.d, P_mq.s, P_mq.u };
    D(&k_hcmix_b, Q38_D / 256, T, 256, &a, sizeof a); }
}
static void gdn_b(uint32_t il, uint32_t T) {
  const layer *y = &L[il];
  GB();
  gq8(&y->qkv, P_mq, P_qkv, Q38_GQKV, NULL, NULL, T, Q38_GQKV, Q38_D, GE_STORE);
  gq8(&y->z, P_mq, P_z, Q38_GZ, NULL, NULL, T, Q38_GZ, Q38_D, GE_STORE);
  mvf_b(y->alpha, P_mixed, Q38_D, P_al, Q38_GVH, Q38_D, EP_STORE, T);
  mvf_b(y->beta, P_mixed, Q38_D, P_be, Q38_GVH, Q38_D, EP_STORE, T);
  GE();
  { struct { const float *x, *w; float *st, *cv; uint32_t t; } a = { P_qkv, y->conv1d, gC[il], P_cv, T }; D(&k_gconv_b, Q38_GQKV / 256, (T + 31) / 32, 256, &a, sizeof a); }
  if (!getenv("Q38_X_NOL2")) { float *cv = P_cv; D(&k_gl2_t, T, 1, 256, &cv, sizeof cv); }
  { struct { const float *cv, *al, *be, *dt, *A; float *S, *o; uint32_t t; } a = { P_cv, P_al, P_be, y->dt, y->A, gS[il], P_o, T };
    if (getenv("Q38_SCAN3")) D(&k_gscan3, Q38_GVH, 4, 256, &a, sizeof a);   // column-split variant: 7 % faster, other sum order
    else D(old_scan ? &k_gscan : &k_gscan2, Q38_GVH, 1, 256, &a, sizeof a); }
  { struct { const float *o, *z, *nw; int8_t *q; float *d, *s, *u; } a = { P_o, P_z, y->ssm_norm, P_yq.q, P_yq.d, P_yq.s, P_yq.u };
    D(&k_gnorm_b, Q38_GVH, T, 128, &a, sizeof a); }
  gq8(&y->ssm_out, P_yq, NULL, 0, P_res, P_inj_a, T, Q38_D, Q38_GZ, GE_RES);
}
// QSA indexer of a prefill chunk: raw keys / q heads, pooled keys of the blocks the chunk completes (P_pcs: their rope rows,
// filled once per chunk), then scores + top 512 for the rows past position 2050
static void idx_b(uint32_t il, uint32_t pos0, uint32_t T) {
  const layer *y = &L[il];
  { struct { const float *qk, *qn, *cs; _Float16 *ck; float *qo; uint32_t pos0; const uint64_t *ckp; const uint32_t *posv; } a =
      { P_iqk, y->iqn, P_cs, ik[il], P_iq, pos0, NULL, NULL };
    D(&k_idx_prep, 5, T, 128, &a, sizeof a); }
  const uint32_t b0 = pos0 / Q38_KP, b1 = (pos0 + T) / Q38_KP;
  if (b1 > b0) {
    struct { _Float16 *ck, *cp; const float *kn, *cs; uint32_t b0; const uint64_t *ckp, *cpp; const uint32_t *bv; } a =
      { ik[il], ip[il], y->ikn, P_pcs, b0, NULL, NULL, NULL };
    D(&k_idx_pool, b1 - b0, 1, 128, &a, sizeof a);
  }
  if (pos0 + T - 1 > 2050) {
    const uint32_t nb = (pos0 + T) / Q38_KP;
    struct { const float *qo; const _Float16 *cp; float *sc; uint32_t pos0, ldsc; const uint64_t *cpp; const uint32_t *posv; } a =
      { P_iq, ip[il], P_isc, pos0, Q38_MAXCTX / Q38_KP, NULL, NULL };
    D(&k_idx_score, (nb + 255) / 256, T, 256, &a, sizeof a);
    struct { const float *sc; uint32_t ldsc; uint32_t *sel; uint32_t pos0; const uint32_t *posv; } b = { P_isc, Q38_MAXCTX / Q38_KP, P_isel, pos0, NULL };
    D(&k_idx_topk, T, 1, 1024, &b, sizeof b);
  }
}
static void attn_b(uint32_t il, uint32_t pos0, uint32_t T) {
  const layer *y = &L[il];
  GB();
  gq8(&y->wq, P_mq, P_qf, Q38_AQF, NULL, NULL, T, Q38_AQF, Q38_D, GE_STORE);
  gq8(&y->wk, P_mq, P_k, 512, NULL, NULL, T, 512, Q38_D, GE_STORE);
  gq8(&y->wv, P_mq, P_v, 512, NULL, NULL, T, 512, Q38_D, GE_STORE);
  mvf_b(y->iw, P_mixed, Q38_D, P_iqk, 640, Q38_D, EP_STORE, T);
  GE();
  { struct { const float *qf, *k, *v, *qn, *kn, *cs; float *qr; _Float16 *kc, *vc; uint32_t pos0; } a =
      { P_qf, P_k, P_v, y->qn, y->kn, P_cs, P_qr, kc[il], vc[il], pos0 };
    D(&k_aprep_b, Q38_AH + Q38_AKV, T, 256, &a, sizeof a); }
  idx_b(il, pos0, T);
  const uint32_t td = pos0 > 2050 ? 0 : (2051 - pos0 < T ? 2051 - pos0 : T);   // rows attending densely (pos <= 2050)
  if (td && old_att) {
    struct { const float *qr; const _Float16 *kc, *vc; const float *qf; uint32_t pos0; int8_t *oq; float *od, *os, *ou; } a =
      { P_qr, kc[il], vc[il], P_qf, pos0, P_oq.q, P_oq.d, P_oq.s, P_oq.u };
    D(&k_adec_b, Q38_AH, td, 256, &a, sizeof a);
  } else if (td) {
    struct { const float *qr; const _Float16 *kc, *vc; const float *qf; uint32_t pos0, t; int8_t *oq; float *od, *os, *ou; } a =
      { P_qr, kc[il], vc[il], P_qf, pos0, td, P_oq.q, P_oq.d, P_oq.s, P_oq.u };
    D(&k_attn_b, (td + 7) / 8, Q38_AH / 4, 256, &a, sizeof a);
  }
  if (td < T) {   // the other rows: their selected cells
    struct { const float *qr; const _Float16 *kc, *vc; const float *qf; const uint32_t *sel; int8_t *oq; float *od, *os, *ou; } a =
      { P_qr, kc[il], vc[il], P_qf, P_isel, P_oq.q, P_oq.d, P_oq.s, P_oq.u };
    if (getenv("Q38_OLDSEL")) D(&k_asel_b, Q38_AH, T, 256, &a, sizeof a);
    else D(&k_asel2_b, T, Q38_AKV, 128, &a, sizeof a);
  }
  gq8(&y->wo, P_oq, NULL, 0, P_res, P_inj_a, T, Q38_D, Q38_AH * Q38_AHD, GE_RES);
}
static void moe_b(uint32_t il, uint32_t T) {
  const layer *y = &L[il];
  const uint32_t na = T * Q38_TOPK, nch = (na + 255) / 256;
  GB();
  mvf_b(y->router, P_mixed, Q38_D, P_lg, Q38_NE, Q38_D, EP_STORE, T);
  mvf_b(y->sh_inp, P_mixed, Q38_D, P_sg, 1, Q38_D, EP_STORE, T);
  if (!(T > 64 && !getenv("Q38_NOACT"))) {
    gq8(&y->sh_gate, P_mq, P_shg, Q38_FF, NULL, NULL, T, Q38_FF, Q38_D, GE_STORE);
    gq8(&y->sh_up, P_mq, P_shu, Q38_FF, NULL, NULL, T, Q38_FF, Q38_D, GE_STORE);
  }
  GE();
  { struct { const float *l; uint32_t *s; float *w; } a = { P_lg, P_sel, P_w }; D(&k_route_b, T, 1, 512, &a, sizeof a); }
  { struct { const uint32_t *sel; uint32_t *cc; uint32_t na; } a = { P_sel, P_cc, na }; D(&k_sort_count, nch, 1, 256, &a, sizeof a); }
  { struct { uint32_t *cc, *off; uint32_t nch, na; } a = { P_cc, P_off, nch, na }; D(&k_sort_scan, 1, 1, 512, &a, sizeof a); }
  { struct { const uint32_t *sel, *cc; uint32_t *lst; uint32_t na; } a = { P_sel, P_cc, P_lst, na }; D(&k_sort_scatter, nch, 1, 256, &a, sizeof a); }
  { struct { const uint32_t *off; uint32_t *tl, *ntl, *tl16, *ntl16; uint32_t thr; } a = { P_off, P_tl, P_ntl, P_tl16, P_ntl16, g1 ? 16u : 0u };
    D(&k_moe_tiles, 1, 1, 64, &a, sizeof a); }
  const int wt = y->eg_q5 ? WT_Q5K : WT_Q4K;
  if (T > 64 && !getenv("Q38_NOACT")) {   // gate | up fused GEMMs with silu(g) * u + q8_1 in the epilogue (experts, then shared)
    typedef struct { gqa g; const void *w2; const uint16_t *wd2; int8_t *q; float *d, *s, *u; uint32_t row0; } gact;
    gact x = { { y->eg, NULL, P_mq.q, P_mq.d, P_mq.s, P_mq.u, NULL, NULL, NULL, P_tl, P_ntl, P_off, P_lst, na, Q38_FF, Q38_D, 0, GE_STORE, Q38_TOPK, 0, NULL, 1 },
               y->eu, NULL, P_aq.q, P_aq.d, P_aq.s, P_aq.u, 0 };
    if (prof_n >= 0) plabel = mklabel(wt == WT_Q5K ? "moe-q5k+act" : "moe-q4k+act", 2 * Q38_FF, Q38_D);
    D(wt == WT_Q5K ? &k_g2act5k : &k_g2act4k, 2 * Q38_FF / 128, na / 64 + Q38_NE, 256, &x, sizeof x);
    gact s = { { y->sh_gate.qs, y->sh_gate.d, P_mq.q, P_mq.d, P_mq.s, P_mq.u, NULL, NULL, NULL, NULL, NULL, NULL, NULL, T, Q38_FF, Q38_D, 0, GE_STORE, 1, 0, NULL, 1 },
               y->sh_up.qs, y->sh_up.d, P_aq.q, P_aq.d, P_aq.s, P_aq.u, na };
    if (prof_n >= 0) plabel = mklabel("q8+act", 2 * Q38_FF, Q38_D);
    D(&k_g2act8, (T + 63) / 64, 2 * Q38_FF / 128, 256, &s, sizeof s);
  } else {
    gq_grouped(wt, y->eg, NULL, P_mq, Q38_TOPK, P_gu, 2 * Q38_FF, Q38_FF, Q38_D, na);
    gq_grouped(wt, y->eu, NULL, P_mq, Q38_TOPK, P_gu + Q38_FF, 2 * Q38_FF, Q38_FF, Q38_D, na);
    struct { const float *gu, *g, *u; uint32_t na, t; int8_t *q; float *d, *s, *uu; } a = { P_gu, P_shg, P_shu, na, T, P_aq.q, P_aq.d, P_aq.s, P_aq.u };
    D(&k_moe_act_b, ((na + T) * Q38_FF + 255) / 256, 1, 256, &a, sizeof a);
  }
  if (y->ed_q8) gq_grouped(WT_Q8, y->ed8.qs, y->ed8.d, P_aq, 1, P_dn, Q38_D, Q38_D, Q38_FF, na);
  else gq_grouped(WT_Q51, y->ed, NULL, P_aq, 1, P_dn, Q38_D, Q38_D, Q38_FF, na);
  const q8u shq = { P_aq.q + (size_t)na * Q38_FF, P_aq.d + (size_t)na * Q38_FF / 32, P_aq.s + (size_t)na * Q38_FF / 32, P_aq.u + (size_t)na * Q38_FF / 32 };
  gq8(&y->sh_down, shq, P_sh, Q38_D, NULL, NULL, T, Q38_D, Q38_FF, GE_STORE);
  { struct { const float *dn, *w, *sh, *sg; float *r; const float *inj; } a = { P_dn, P_w, P_sh, P_sg, P_res, P_inj_f };
    D(&k_moe_comb_b, Q38_D / 256, T, 256, &a, sizeof a); }
}
static void ple_b(const uint32_t *toks, uint32_t pos0, uint32_t T) {
  #pragma omp parallel for schedule(dynamic, 16)
  for (uint32_t i = 0; i < T * Q38_PLE_NH; i++) ple_head(toks, pos0 + i / Q38_PLE_NH, i % Q38_PLE_NH, P_emb + (size_t)(i / Q38_PLE_NH) * Q38_D);
  quant_u(P_emb, P_embq, T * Q38_D);
  GB();
  gq8(&ple_key, P_embq, P_key, Q38_HCD, NULL, NULL, T, Q38_HCD, Q38_D, GE_STORE);
  gq8(&ple_val, P_embq, P_val, Q38_D, NULL, NULL, T, Q38_D, Q38_D, GE_STORE);
  GE();
  { struct { const float *k, *v, *r, *nk, *nq, *nc; float *nx, *gv; } a = { P_key, P_val, P_res, ple_nk, ple_nq, ple_nc, P_nx, P_gv };
    D(&k_ple_b1, Q38_HC, T, 256, &a, sizeof a); }
  { struct { const float *nx, *gv, *cw, *h; float *r; uint32_t pos0; } a = { P_nx, P_gv, ple_cw, ple_hist, P_res, pos0 };
    D(&k_ple_b2, Q38_HCD / 256, T, 256, &a, sizeof a); }
  { struct { const float *nx; float *h; uint32_t pos0, t; } a = { P_nx, ple_hist, pos0, T }; D(&k_ple_hist, Q38_HCD / 256, 1, 256, &a, sizeof a); }
}
static void prefill_chunk(const uint32_t *toks, uint32_t pos0, uint32_t T) {
  memcpy(P_tok, toks + pos0, T * 4);
  const float ts = powf(Q38_THETA, -2.0f / (float)Q38_AROT);
  for (uint32_t t = 0; t < T; t++)
    for (uint32_t i = 0; i < Q38_AROT / 2; i++) {
      const float th = (float)(pos0 + t) * powf(ts, (float)i);
      P_cs[t * 64 + i] = cosf(th); P_cs[t * 64 + 32 + i] = sinf(th);
    }
  for (uint32_t b = pos0 / Q38_KP; b < (pos0 + T) / Q38_KP; b++) rope_row(Q38_KP * b, P_pcs + (size_t)(b - pos0 / Q38_KP) * 64);
  { struct { const int8_t *qs; const uint16_t *d; const uint32_t *t; float *r; } a = { tok_embd.qs, tok_embd.d, P_tok, P_res }; D(&k_embed_b, T, 1, 256, &a, sizeof a); }
  for (uint32_t il = 0; il < Q38_NL; il++) {
    const layer *y = &L[il];
    if (il == Q38_PLE_L) ple_b(toks, pos0, T);
    hc_mix_b(y->hca_norm, &y->hca_down, &y->hca_up, y->hca_inj, P_inj_a, T);
    if (q38_is_attn(il)) attn_b(il, pos0, T); else gdn_b(il, T);
    hc_mix_b(y->hcf_norm, &y->hcf_down, &y->hcf_up, y->hcf_inj, P_inj_f, T);
    moe_b(il, T);
    if (prof_n < 0) hd_submit(q);
  }
}
static void prefill(const uint32_t *toks, uint32_t pos0, uint32_t n) {
  for (uint32_t off = 0; off < n; off += PT) { prefill_chunk(toks, pos0 + off, n - off < PT ? n - off : PT); hd_finish(q); }
}


// ============================================================ sessions (independent sequences) + batched decode
// A session owns its recurrent states, caches, n-gram history and token history; sess_use() points the single-sequence
// globals at it (prefill / forward run unchanged). step() decodes the pending token of S sessions as S rows of the
// batched kernels: GEMMs / MoE shared, per-row state through pointer tables.
typedef struct { float *S[Q38_NL], *C[Q38_NL], *hist; _Float16 *kc[Q38_NL], *vc[Q38_NL], *ik[Q38_NL], *ip[Q38_NL]; uint32_t *toks; uint32_t pos, pend; } q38s;
static q38s *SS; static uint32_t NSESS, MCAP;   // MCAP: rows of the per-row tables (batched steps and varlen prefill)
static uint32_t sctx = 4096;   // session context (KV / indexer rows), Q38_SCTX or serve --ctx
static uint64_t *M_S, *M_C, *M_K, *M_V, *M_H, *M_IK, *M_IP; static uint32_t *M_pos, *M_tok; static float *M_lg;
static size_t sess_bytes(void) {
  return (size_t)36 * (Q38_GVH * 128 * 128 * 4 + Q38_GQKV * 3 * 4) + (size_t)12 * 2 * sctx * 512 * 2 + (size_t)12 * sctx * (Q38_IDXD * 2 + Q38_IDXD * 2 / Q38_KP) +
         (size_t)Q38_PLE_HIST * Q38_HCD * 4 + 65536;
}
static void sess_alloc(uint32_t n) {
  SS = calloc(n, sizeof *SS); NSESS = n;
  for (uint32_t i = 0; i < n; i++) {
    hd_buf b; if (hd_alloc(dev, sess_bytes(), HD_MEM_CACHED, &b)) DIE("session %u state (%zu MiB)", i, sess_bytes() >> 20);
    uint8_t *p = b.ptr;
    for (uint32_t l = 0; l < Q38_NL; l++) {
      if (q38_is_attn(l)) {
        SS[i].kc[l] = (_Float16 *)p; p += (size_t)sctx * 512 * 2; SS[i].vc[l] = (_Float16 *)p; p += (size_t)sctx * 512 * 2;
        SS[i].ik[l] = (_Float16 *)p; p += (size_t)sctx * Q38_IDXD * 2; SS[i].ip[l] = (_Float16 *)p; p += (size_t)sctx / Q38_KP * Q38_IDXD * 2;
      }
      else { SS[i].S[l] = (float *)p; p += (size_t)Q38_GVH * 128 * 128 * 4; SS[i].C[l] = (float *)p; p += (size_t)Q38_GQKV * 3 * 4; }
    }
    SS[i].hist = (float *)p;
    SS[i].toks = malloc((size_t)sctx * 4);
  }
  MCAP = PT;
  hd_buf tb; const size_t tsz = (size_t)Q38_NL * MCAP * 8;
  if (hd_alloc(dev, 6 * tsz + (size_t)MCAP * 8 + (size_t)MCAP * 8 + 4096, HD_MEM_UNCACHED, &tb)) DIE("session tables");
  M_S = tb.ptr; M_C = M_S + (size_t)Q38_NL * MCAP; M_K = M_C + (size_t)Q38_NL * MCAP; M_V = M_K + (size_t)Q38_NL * MCAP; M_IK = M_V + (size_t)Q38_NL * MCAP;
  M_IP = M_IK + (size_t)Q38_NL * MCAP; M_H = M_IP + (size_t)Q38_NL * MCAP;
  M_pos = (uint32_t *)(M_H + MCAP); M_tok = M_pos + MCAP;
  M_lg = dalloc((size_t)n * Q38_V * 4);
}
static void sess_use(uint32_t i) {
  for (uint32_t l = 0; l < Q38_NL; l++) { gS[l] = SS[i].S[l]; gC[l] = SS[i].C[l]; kc[l] = SS[i].kc[l]; vc[l] = SS[i].vc[l]; ik[l] = SS[i].ik[l]; ip[l] = SS[i].ip[l]; }
  ple_hist = SS[i].hist;
}
static void sess_reset(uint32_t i) {
  sess_use(i); reset_state(); SS[i].pos = 0;
}
// prompt: all but the last token through the prefill; the last one is the pending input of the next step
static void sess_feed(uint32_t i, const uint32_t *tk, uint32_t n) {
  sess_use(i);
  memcpy(SS[i].toks + SS[i].pos, tk, (size_t)n * 4);
  if (n > 1) { prefill(SS[i].toks, SS[i].pos, n - 1); }
  SS[i].pos += n - 1; SS[i].pend = tk[n - 1];
}
static uint32_t M_maxnvis;   // largest visible block count of the step's rows
static void forward_m(uint32_t S) {   // rows = sessions; P_tok, P_cs, P_emb, tables set by step()
  { struct { const int8_t *qs; const uint16_t *d; const uint32_t *t; float *r; } a = { tok_embd.qs, tok_embd.d, P_tok, P_res }; D(&k_embed_b, S, 1, 256, &a, sizeof a); }
  for (uint32_t il = 0; il < Q38_NL; il++) {
    const layer *y = &L[il];
    if (il == Q38_PLE_L) {
      quant_u(P_emb, P_embq, S * Q38_D);
      GB();
      gq8(&ple_key, P_embq, P_key, Q38_HCD, NULL, NULL, S, Q38_HCD, Q38_D, GE_STORE);
      gq8(&ple_val, P_embq, P_val, Q38_D, NULL, NULL, S, Q38_D, Q38_D, GE_STORE);
      GE();
      struct { const float *k, *v; float *r; const float *nk, *nq, *nc, *cw; const uint64_t *hp; const uint32_t *pos; } a =
        { P_key, P_val, P_res, ple_nk, ple_nq, ple_nc, ple_cw, M_H, M_pos };
      D(&k_ple_m, Q38_HC, S, 256, &a, sizeof a);
    }
    hc_mix_b(y->hca_norm, &y->hca_down, &y->hca_up, y->hca_inj, P_inj_a, S);
    if (q38_is_attn(il)) {
      GB();
      gq8(&y->wq, P_mq, P_qf, Q38_AQF, NULL, NULL, S, Q38_AQF, Q38_D, GE_STORE);
      gq8(&y->wk, P_mq, P_k, 512, NULL, NULL, S, 512, Q38_D, GE_STORE);
      gq8(&y->wv, P_mq, P_v, 512, NULL, NULL, S, 512, Q38_D, GE_STORE);
      mvf_b(y->iw, P_mixed, Q38_D, P_iqk, 640, Q38_D, EP_STORE, S);
      GE();
      { struct { const float *qf, *k, *v, *qn, *kn, *cs; float *qr; const uint64_t *kcp, *vcp; const uint32_t *pos; } a =
          { P_qf, P_k, P_v, y->qn, y->kn, P_cs, P_qr, M_K + (size_t)il * MCAP, M_V + (size_t)il * MCAP, M_pos };
        D(&k_aprep_m, Q38_AH + Q38_AKV, S, 256, &a, sizeof a); }
      const uint64_t *ikp = M_IK + (size_t)il * MCAP, *ipp = M_IP + (size_t)il * MCAP;
      { struct { const float *qk, *qn, *cs; _Float16 *ck; float *qo; uint32_t pos0; const uint64_t *ckp; const uint32_t *posv; } a =
          { P_iqk, y->iqn, P_cs, NULL, P_iq, 0, ikp, M_pos };
        D(&k_idx_prep, 5, S, 128, &a, sizeof a); }
      { struct { _Float16 *ck, *cp; const float *kn, *cs; uint32_t b0; const uint64_t *ckp, *cpp; const uint32_t *bv; } a =
          { NULL, NULL, y->ikn, P_pcs, 0, ikp, ipp, P_bv };
        D(&k_idx_pool, S, 1, 128, &a, sizeof a); }
      if (M_maxnvis > Q38_TOPP) {
        struct { const float *qo; const _Float16 *cp; float *sc; uint32_t pos0, ldsc; const uint64_t *cpp; const uint32_t *posv; } a =
          { P_iq, NULL, P_isc, 0, Q38_MAXCTX / Q38_KP, ipp, M_pos };
        D(&k_idx_score, (M_maxnvis + 255) / 256, S, 256, &a, sizeof a);
      }
      { struct { const float *sc; uint32_t ldsc; uint32_t *sel; uint32_t pos0; const uint32_t *posv; } b = { P_isc, Q38_MAXCTX / Q38_KP, P_isel, 0, M_pos };
        D(&k_idx_topk, S, 1, 1024, &b, sizeof b); }
      { struct { const float *qr; const _Float16 *kc, *vc; const float *qf; const uint32_t *sel; int8_t *oq; float *od, *os; const uint64_t *kcp, *vcp;
                 uint32_t ldsel; const uint32_t *posv; uint32_t pos; } a =
          { P_qr, NULL, NULL, P_qf, P_isel, P_oq.q, P_oq.d, P_oq.s, M_K + (size_t)il * MCAP, M_V + (size_t)il * MCAP, Q38_SEL + 1, M_pos, 0 };
        D(&k_adec_sel, Q38_AH, S, 256, &a, sizeof a); }
      gq8(&y->wo, P_oq, NULL, 0, P_res, P_inj_a, S, Q38_D, Q38_AH * Q38_AHD, GE_RES);
    } else {
      GB();
      gq8(&y->qkv, P_mq, P_qkv, Q38_GQKV, NULL, NULL, S, Q38_GQKV, Q38_D, GE_STORE);
      gq8(&y->z, P_mq, P_z, Q38_GZ, NULL, NULL, S, Q38_GZ, Q38_D, GE_STORE);
      mvf_b(y->alpha, P_mixed, Q38_D, P_al, Q38_GVH, Q38_D, EP_STORE, S);
      mvf_b(y->beta, P_mixed, Q38_D, P_be, Q38_GVH, Q38_D, EP_STORE, S);
      GE();
      { struct { const float *x, *w; const uint64_t *st; float *cv; } a = { P_qkv, y->conv1d, M_C + (size_t)il * MCAP, P_cv };
        D(&k_gconv_m, Q38_GQKV / 256, S, 256, &a, sizeof a); }
      { struct { const float *cv, *al, *be, *dt, *A; const uint64_t *Sp; const float *z, *nw; int8_t *yq; float *yd, *ys; } a =
          { P_cv, P_al, P_be, y->dt, y->A, M_S + (size_t)il * MCAP, P_z, y->ssm_norm, P_yq.q, P_yq.d, P_yq.s };
        D(&k_grec_m, Q38_GVH, S, 256, &a, sizeof a); }
      gq8(&y->ssm_out, P_yq, NULL, 0, P_res, P_inj_a, S, Q38_D, Q38_GZ, GE_RES);
    }
    hc_mix_b(y->hcf_norm, &y->hcf_down, &y->hcf_up, y->hcf_inj, P_inj_f, S);
    moe_b(il, S);
    if (prof_n < 0) hd_submit(q);
  }
  hc_mix_b(ohc_norm, &ohc_down, &ohc_up, NULL, NULL, S);
  gq8(&lm_head, P_mq, M_lg, Q38_V, NULL, NULL, S, Q38_V, Q38_D, GE_STORE);
  { struct { const float *l; uint32_t *t; } a = { M_lg, M_tok }; D(&k_argmax_m, S, 1, 1024, &a, sizeof a); }
}

// batched prefill of several sessions' prompt pieces in one chunk (varlen): piece k = session sid[k], its next n[k] tokens
// (already in SS[].toks). GEMMs / MoE / hyper-connections are shared by all rows; the recurrent parts run per piece, the
// attention and the indexer per row (row kernels of the batched decode). Sessions advance by n[k].
static void row_tables(uint32_t r, const q38s *e, uint32_t p) {
  for (uint32_t l = 0; l < Q38_NL; l++) {
    M_S[(size_t)l * MCAP + r] = (uint64_t)(uintptr_t)e->S[l]; M_C[(size_t)l * MCAP + r] = (uint64_t)(uintptr_t)e->C[l];
    M_K[(size_t)l * MCAP + r] = (uint64_t)(uintptr_t)e->kc[l]; M_V[(size_t)l * MCAP + r] = (uint64_t)(uintptr_t)e->vc[l];
    M_IK[(size_t)l * MCAP + r] = (uint64_t)(uintptr_t)e->ik[l]; M_IP[(size_t)l * MCAP + r] = (uint64_t)(uintptr_t)e->ip[l];
  }
  M_H[r] = (uint64_t)(uintptr_t)e->hist;
  M_pos[r] = p; rope_row(p, P_cs + (size_t)r * 64);
  if (p % Q38_KP == Q38_KP - 1) { P_bv[r] = p / Q38_KP; rope_row(p - (Q38_KP - 1), P_pcs + (size_t)r * 64); } else P_bv[r] = 0xffffffffu;
}
static void prefill_multi(const uint32_t *sid, const uint32_t *n, uint32_t ns) {
  static const uint32_t *tk[PT]; static uint32_t ps[PT];
  uint32_t T = 0, maxnvis = 0;
  for (uint32_t k = 0; k < ns; k++) {
    const q38s *e = &SS[sid[k]];
    P_sr0[k] = T; P_sn[k] = n[k];
    for (uint32_t i = 0; i < n[k]; i++, T++) {
      const uint32_t p = e->pos + i;
      P_tok[T] = e->toks[p]; P_r0v[T] = P_sr0[k]; tk[T] = e->toks; ps[T] = p;
      row_tables(T, e, p);
      if ((p + 1) / Q38_KP > maxnvis) maxnvis = (p + 1) / Q38_KP;
    }
  }
  if (!T) return;
  ple_embed_rows(tk, ps, T, P_emb);
  { struct { const int8_t *qs; const uint16_t *d; const uint32_t *t; float *r; } a = { tok_embd.qs, tok_embd.d, P_tok, P_res }; D(&k_embed_b, T, 1, 256, &a, sizeof a); }
  for (uint32_t il = 0; il < Q38_NL; il++) {
    const layer *y = &L[il];
    if (il == Q38_PLE_L) {
      quant_u(P_emb, P_embq, T * Q38_D);
      GB();
      gq8(&ple_key, P_embq, P_key, Q38_HCD, NULL, NULL, T, Q38_HCD, Q38_D, GE_STORE);
      gq8(&ple_val, P_embq, P_val, Q38_D, NULL, NULL, T, Q38_D, Q38_D, GE_STORE);
      GE();
      { struct { const float *k, *v, *r, *nk, *nq, *nc; float *nx, *gv; } a = { P_key, P_val, P_res, ple_nk, ple_nq, ple_nc, P_nx, P_gv };
        D(&k_ple_b1, Q38_HC, T, 256, &a, sizeof a); }
      { struct { const float *nx, *gv, *cw; const uint64_t *hp; float *r; const uint32_t *pos, *r0v; } a = { P_nx, P_gv, ple_cw, M_H, P_res, M_pos, P_r0v };
        D(&k_ple_b2_v, Q38_HCD / 256, T, 256, &a, sizeof a); }
      { struct { const float *nx; const uint64_t *hp; const uint32_t *pos, *sr0, *sn; } a = { P_nx, M_H, M_pos, P_sr0, P_sn };
        D(&k_ple_hist_v, Q38_HCD / 256, ns, 256, &a, sizeof a); }
    }
    hc_mix_b(y->hca_norm, &y->hca_down, &y->hca_up, y->hca_inj, P_inj_a, T);
    if (q38_is_attn(il)) {
      GB();
      gq8(&y->wq, P_mq, P_qf, Q38_AQF, NULL, NULL, T, Q38_AQF, Q38_D, GE_STORE);
      gq8(&y->wk, P_mq, P_k, 512, NULL, NULL, T, 512, Q38_D, GE_STORE);
      gq8(&y->wv, P_mq, P_v, 512, NULL, NULL, T, 512, Q38_D, GE_STORE);
      mvf_b(y->iw, P_mixed, Q38_D, P_iqk, 640, Q38_D, EP_STORE, T);
      GE();
      const uint64_t *kp = M_K + (size_t)il * MCAP, *vp = M_V + (size_t)il * MCAP, *ikp = M_IK + (size_t)il * MCAP, *ipp = M_IP + (size_t)il * MCAP;
      { struct { const float *qf, *k, *v, *qn, *kn, *cs; float *qr; const uint64_t *kcp, *vcp; const uint32_t *pos; } a =
          { P_qf, P_k, P_v, y->qn, y->kn, P_cs, P_qr, kp, vp, M_pos };
        D(&k_aprep_m, Q38_AH + Q38_AKV, T, 256, &a, sizeof a); }
      { struct { const float *qk, *qn, *cs; _Float16 *ck; float *qo; uint32_t pos0; const uint64_t *ckp; const uint32_t *posv; } a =
          { P_iqk, y->iqn, P_cs, NULL, P_iq, 0, ikp, M_pos };
        D(&k_idx_prep, 5, T, 128, &a, sizeof a); }
      { struct { _Float16 *ck, *cp; const float *kn, *cs; uint32_t b0; const uint64_t *ckp, *cpp; const uint32_t *bv; } a =
          { NULL, NULL, y->ikn, P_pcs, 0, ikp, ipp, P_bv };
        D(&k_idx_pool, T, 1, 128, &a, sizeof a); }
      if (maxnvis > Q38_TOPP) {
        struct { const float *qo; const _Float16 *cp; float *sc; uint32_t pos0, ldsc; const uint64_t *cpp; const uint32_t *posv; } a =
          { P_iq, NULL, P_isc, 0, Q38_MAXCTX / Q38_KP, ipp, M_pos };
        D(&k_idx_score, (maxnvis + 255) / 256, T, 256, &a, sizeof a);
      }
      { struct { const float *sc; uint32_t ldsc; uint32_t *sel; uint32_t pos0; const uint32_t *posv; } b = { P_isc, Q38_MAXCTX / Q38_KP, P_isel, 0, M_pos };
        D(&k_idx_topk, T, 1, 1024, &b, sizeof b); }
      { struct { const float *qr; const _Float16 *kc, *vc; const float *qf; const uint32_t *sel; int8_t *oq; float *od, *os; const uint64_t *kcp, *vcp;
                 uint32_t ldsel; const uint32_t *posv; uint32_t pos; } a = { P_qr, NULL, NULL, P_qf, P_isel, P_oq.q, P_oq.d, P_oq.s, kp, vp, Q38_SEL + 1, M_pos, 0 };
        D(&k_adec_sel, Q38_AH, T, 256, &a, sizeof a); }
      gq8(&y->wo, P_oq, NULL, 0, P_res, P_inj_a, T, Q38_D, Q38_AH * Q38_AHD, GE_RES);
    } else {
      GB();
      gq8(&y->qkv, P_mq, P_qkv, Q38_GQKV, NULL, NULL, T, Q38_GQKV, Q38_D, GE_STORE);
      gq8(&y->z, P_mq, P_z, Q38_GZ, NULL, NULL, T, Q38_GZ, Q38_D, GE_STORE);
      mvf_b(y->alpha, P_mixed, Q38_D, P_al, Q38_GVH, Q38_D, EP_STORE, T);
      mvf_b(y->beta, P_mixed, Q38_D, P_be, Q38_GVH, Q38_D, EP_STORE, T);
      GE();
      const uint64_t *cp = M_C + (size_t)il * MCAP, *sp = M_S + (size_t)il * MCAP;
      { struct { const float *x, *w; const uint64_t *st; const uint32_t *r0v; float *cv; uint32_t t; } a = { P_qkv, y->conv1d, cp, P_r0v, P_cv, T };
        D(&k_gconv_v, Q38_GQKV / 256, (T + 31) / 32, 256, &a, sizeof a); }
      { struct { const float *x; const uint64_t *st; const uint32_t *sr0, *sn; } a = { P_qkv, cp, P_sr0, P_sn };
        D(&k_gconv_vstate, Q38_GQKV / 256, ns, 256, &a, sizeof a); }
      { float *cv = P_cv; D(&k_gl2_t, T, 1, 256, &cv, sizeof cv); }
      { struct { const float *cv, *al, *be, *dt, *A; const uint64_t *Sp; float *o; const uint32_t *sr0, *sn; } a =
          { P_cv, P_al, P_be, y->dt, y->A, sp, P_o, P_sr0, P_sn };
        D(&k_gscan_v, Q38_GVH, ns, 256, &a, sizeof a); }
      { struct { const float *o, *z, *nw; int8_t *q; float *d, *s, *u; } a = { P_o, P_z, y->ssm_norm, P_yq.q, P_yq.d, P_yq.s, P_yq.u };
        D(&k_gnorm_b, Q38_GVH, T, 128, &a, sizeof a); }
      gq8(&y->ssm_out, P_yq, NULL, 0, P_res, P_inj_a, T, Q38_D, Q38_GZ, GE_RES);
    }
    hc_mix_b(y->hcf_norm, &y->hcf_down, &y->hcf_up, y->hcf_inj, P_inj_f, T);
    moe_b(il, T);
    if (prof_n < 0) hd_submit(q);
  }
  hd_finish(q);
  for (uint32_t k = 0; k < ns; k++) SS[sid[k]].pos += n[k];
}

// host inputs of a batched step: tokens, positions, rope rows, state tables, n-gram rows
static void step_begin(const uint32_t *sid, uint32_t S) {
  const float ts = powf(Q38_THETA, -2.0f / (float)Q38_AROT);
  M_maxnvis = 0;
  for (uint32_t r = 0; r < S; r++) {
    q38s *e = &SS[sid[r]];
    e->toks[e->pos] = e->pend;
    P_tok[r] = e->pend; M_pos[r] = e->pos;
    for (uint32_t i = 0; i < Q38_AROT / 2; i++) { const float th = (float)e->pos * powf(ts, (float)i); P_cs[r * 64 + i] = cosf(th); P_cs[r * 64 + 32 + i] = sinf(th); }
    for (uint32_t l = 0; l < Q38_NL; l++) {
      M_S[(size_t)l * MCAP + r] = (uint64_t)(uintptr_t)e->S[l]; M_C[(size_t)l * MCAP + r] = (uint64_t)(uintptr_t)e->C[l];
      M_K[(size_t)l * MCAP + r] = (uint64_t)(uintptr_t)e->kc[l]; M_V[(size_t)l * MCAP + r] = (uint64_t)(uintptr_t)e->vc[l];
      M_IK[(size_t)l * MCAP + r] = (uint64_t)(uintptr_t)e->ik[l]; M_IP[(size_t)l * MCAP + r] = (uint64_t)(uintptr_t)e->ip[l];
    }
    if (e->pos % Q38_KP == Q38_KP - 1) { P_bv[r] = e->pos / Q38_KP; rope_row(e->pos - (Q38_KP - 1), P_pcs + (size_t)r * 64); }
    else P_bv[r] = 0xffffffffu;
    if ((e->pos + 1) / Q38_KP > M_maxnvis) M_maxnvis = (e->pos + 1) / Q38_KP;
    M_H[r] = (uint64_t)(uintptr_t)e->hist;
  }
  { const uint32_t *tk[64]; uint32_t ps[64];
    for (uint32_t r = 0; r < S; r++) { tk[r] = SS[sid[r]].toks; ps[r] = SS[sid[r]].pos; }
    ple_embed_rows(tk, ps, S, P_emb); }
}
// one greedy step for the sessions sid[0..S): feeds each pending token, leaves the next one pending
static void step(const uint32_t *sid, uint32_t S) {
  step_begin(sid, S);
  forward_m(S); hd_finish(q);
  for (uint32_t r = 0; r < S; r++) { q38s *e = &SS[sid[r]]; e->pos++; e->pend = M_tok[r]; }
}

// ============================================================ forward (one token)
// hyper-connection mix: xn = per-stream rms norm, lo = silu(down xn / 4), gate = up lo, mixed = mean_s xn sigmoid(gate),
// inject = (w_inj xn) / 4
static void hc_mix(const float *nw, const q8w *down, const q8w *up, const float *injw, float *inj) {
  { struct { const float *r, *w; float *xn; int8_t *q; float *d, *s; } a = { res, nw, xn, xnq.q, xnq.d, xnq.s }; D(&k_hcnorm, Q38_HC, 1, 256, &a, sizeof a); }
  GB();
  mvq(down, NULL, xnq, lo, NULL, NULL, Q38_HCR, Q38_HCD, 0, EP_SILU4, 1);
  if (injw) mvf(injw, xn, inj, Q38_HC, Q38_HCD, EP_SCALE4);
  GE();
  if (g1) {
    quant(lo, loq, Q38_HCR);
    mvq(up, NULL, loq, gate, NULL, NULL, Q38_HCD, Q38_HCR, 0, EP_STORE, 1);
    { struct { const float *xn, *g; float *m; int8_t *q; float *d, *s; } a = { xn, gate, mixed, mq.q, mq.d, mq.s }; D(&k_hcmix, Q38_D / 256, 1, 256, &a, sizeof a); }
  } else {   // q8_1 of lo + up projection + stream mix in one kernel
    struct { const int8_t *qs; const uint16_t *d; const float *lo, *xn; float *m; int8_t *q; float *qd, *qs2; } a = { up->qs, up->d, lo, xn, mixed, mq.q, mq.d, mq.s };
    D(&k_hcup_mix, Q38_D / 32, 1, 512, &a, sizeof a);
  }
}
static void block_gdn(uint32_t il) {
  const layer *y = &L[il];
  GB();
  mvq(&y->qkv, NULL, mq, qkv, NULL, NULL, Q38_GQKV, Q38_D, 0, EP_STORE, 1);
  mvq(&y->z, NULL, mq, zb, NULL, NULL, Q38_GZ, Q38_D, 0, EP_STORE, 1);
  mvbf(y->alpha_b, mixed, alb, Q38_GVH, Q38_D, EP_STORE);
  mvbf(y->beta_b, mixed, beb, Q38_GVH, Q38_D, EP_STORE);
  GE();
  { struct { const float *x, *w; float *st, *cv; } a = { qkv, y->conv1d, gC[il], cvb }; D(&k_gconv, Q38_GQKV / 256, 1, 256, &a, sizeof a); }
  { struct { const float *cv, *al, *be, *dt, *A; float *S; const float *z, *nw; int8_t *yq; float *yd, *ys; } a =
      { cvb, alb, beb, y->dt, y->A, gS[il], zb, y->ssm_norm, yq.q, yq.d, yq.s };
    D(&k_grec, Q38_GVH, 1, 256, &a, sizeof a); }
  mvq(&y->ssm_out, NULL, yq, NULL, res, inj_a, Q38_D, Q38_GZ, 0, EP_RES, 1);
}
static void block_attn(uint32_t il, uint32_t pos) {
  const layer *y = &L[il];
  GB();
  mvq(&y->wq, NULL, mq, qf, NULL, NULL, Q38_AQF, Q38_D, 0, EP_STORE, 1);
  mvq(&y->wk, NULL, mq, kk, NULL, NULL, 512, Q38_D, 0, EP_STORE, 1);
  mvq(&y->wv, NULL, mq, vv, NULL, NULL, 512, Q38_D, 0, EP_STORE, 1);
  mvbf(y->iq_b, mixed, d_iqk, 512, Q38_D, EP_STORE);
  mvbf(y->ik_b, mixed, d_iqk + 512, 128, Q38_D, EP_STORE);
  GE();
  { struct { const float *qf, *k, *v, *qn, *kn, *cs; float *qr; _Float16 *kc, *vc; uint32_t pos; } a =
      { qf, kk, vv, y->qn, y->kn, rope_cs, qr, kc[il], vc[il], pos };
    D(&k_aprep, Q38_AH + Q38_AKV, 1, 256, &a, sizeof a); }
  { struct { const float *qk, *qn, *cs; _Float16 *ck; float *qo; uint32_t pos0; const uint64_t *ckp; const uint32_t *posv; } a =
      { d_iqk, y->iqn, rope_cs, ik[il], d_iq, pos, NULL, NULL };
    D(&k_idx_prep, 5, 1, 128, &a, sizeof a); }
  if (pos % Q38_KP == Q38_KP - 1) {   // this token completes block pos / 4 (d_pcs: rope of its first cell, set by forward)
    struct { _Float16 *ck, *cp; const float *kn, *cs; uint32_t b0; const uint64_t *ckp, *cpp; const uint32_t *bv; } a =
      { ik[il], ip[il], y->ikn, d_pcs, pos / Q38_KP, NULL, NULL, NULL };
    D(&k_idx_pool, 1, 1, 128, &a, sizeof a);
  }
  if (pos > 2050) {   // QSA: top 512 blocks + tail
    const uint32_t nvis = (pos + 1) / Q38_KP;
    { struct { const float *qo; const _Float16 *cp; float *sc; uint32_t pos0, ldsc; const uint64_t *cpp; const uint32_t *posv; } a =
        { d_iq, ip[il], d_isc, pos, Q38_MAXCTX / Q38_KP, NULL, NULL };
      D(&k_idx_score, (nvis + 255) / 256, 1, 256, &a, sizeof a); }
    { struct { const float *sc; uint32_t ldsc; uint32_t *sel; uint32_t pos0; const uint32_t *posv; } b = { d_isc, Q38_MAXCTX / Q38_KP, d_isel, pos, NULL };
      D(&k_idx_topk, 1, 1, 1024, &b, sizeof b); }
    { struct { const float *qr; const _Float16 *kc, *vc; const float *qf; const uint32_t *sel; int8_t *oq; float *od, *os; const uint64_t *kcp, *vcp;
               uint32_t ldsel; const uint32_t *posv; uint32_t pos; } a = { qr, kc[il], vc[il], qf, d_isel, oq.q, oq.d, oq.s, NULL, NULL, Q38_SEL + 1, NULL, pos };
      D(&k_adec_sel, Q38_AH, 1, 256, &a, sizeof a); }
  } else {
    struct { const float *qr; const _Float16 *kc, *vc; const float *qf; uint32_t n; int8_t *oq; float *od, *os; } a =
      { qr, kc[il], vc[il], qf, pos + 1, oq.q, oq.d, oq.s };
    D(&k_adec, Q38_AH, 1, 256, &a, sizeof a);
  }
  mvq(&y->wo, NULL, oq, NULL, res, inj_a, Q38_D, Q38_AH * Q38_AHD, 0, EP_RES, 1);
}
static void block_moe(uint32_t il) {
  const layer *y = &L[il];
  GB();
  mvbf(y->router_b, mixed, lg, Q38_NE, Q38_D, EP_STORE);
  mvbf(y->shinp_b, mixed, sgb, 1, Q38_D, EP_STORE);
  mvq(&y->sh_gate, NULL, mq, shg, NULL, NULL, Q38_FF, Q38_D, 0, EP_STORE, 1);
  mvq(&y->sh_up, NULL, mq, shu, NULL, NULL, Q38_FF, Q38_D, 0, EP_STORE, 1);
  GE();
  dsum("ffn_moe_logits", (int)il, lg, Q38_NE);
  { struct { const float *l; uint32_t *s; float *w; } a = { lg, sel, wsel }; D(&k_route, 1, 1, 512, &a, sizeof a); }
  { struct { const uint8_t *wg, *wu; const uint32_t *sel; const int8_t *xq; const float *xd; float *y; uint32_t nh, k; } a =
      { y->eg, y->eu, sel, mq.q, mq.d, gu, Q38_FF, Q38_D };
    D(y->eg_q5 ? &k_mvq5k : &k_mvq4k, 2 * Q38_FF / 8, Q38_TOPK, 256, &a, sizeof a); }
  { struct { const float *gu, *g, *u; int8_t *q; float *d, *s; } a = { gu, shg, shu, aq.q, aq.d, aq.s };
    D(&k_moe_act, ((Q38_TOPK + 1) * Q38_FF + 255) / 256, 1, 256, &a, sizeof a); }
  GB();
  if (y->ed_q8) mvq(&y->ed8, sel, aq, dn, NULL, NULL, Q38_D, Q38_FF, Q38_FF, EP_STORE, Q38_TOPK);
  else {
    struct { const uint8_t *w; const uint32_t *sel; const int8_t *xq; const float *xd, *xs; float *y; uint32_t n, k, xstride; } a =
      { y->ed, sel, aq.q, aq.d, aq.s, dn, Q38_D, Q38_FF, Q38_FF };
    D(&k_mvq51, Q38_D / 8, Q38_TOPK, 256, &a, sizeof a);
  }
  const q81 shq = { aq.q + Q38_TOPK * Q38_FF, aq.d + Q38_TOPK * Q38_FF / 32, aq.s + Q38_TOPK * Q38_FF / 32 };
  mvq(&y->sh_down, NULL, shq, shb, NULL, NULL, Q38_D, Q38_FF, 0, EP_STORE, 1);
  GE();
  { struct { const float *dn, *w, *sh, *sg; float *res; const float *inj; } a = { dn, wsel, shb, sgb, res, inj_f };
    D(&k_moe_comb, Q38_D / 256, 1, 256, &a, sizeof a); }
}
static void ple_block(const uint32_t *toks, uint32_t pos) {
  ple_embed(toks, pos, emb);
  quant(emb, embq, Q38_D);
  GB();
  mvq(&ple_key, NULL, embq, keyb, NULL, NULL, Q38_HCD, Q38_D, 0, EP_STORE, 1);
  mvq(&ple_val, NULL, embq, valb, NULL, NULL, Q38_D, Q38_D, 0, EP_STORE, 1);
  GE();
  struct { const float *k, *v; float *r; const float *nk, *nq, *nc, *cw; float *h; uint32_t pos; } a =
    { keyb, valb, res, ple_nk, ple_nq, ple_nc, ple_cw, ple_hist, pos };
  D(&k_ple, Q38_HC, 1, 256, &a, sizeof a);
}
static void rope_table(uint32_t pos) {
  const float ts = powf(Q38_THETA, -2.0f / (float)Q38_AROT);
  for (uint32_t i = 0; i < Q38_AROT / 2; i++) {
    const float th = (float)pos * powf(ts, (float)i);
    rope_cs[i] = cosf(th); rope_cs[32 + i] = sinf(th);
  }
}
static void forward(const uint32_t *toks, uint32_t pos) {
  tokb[0] = toks[pos];
  rope_table(pos);
  if (pos % Q38_KP == Q38_KP - 1) rope_row(pos - (Q38_KP - 1), d_pcs);
  { struct { const int8_t *qs; const uint16_t *d; const uint32_t *t; float *r; } a = { tok_embd.qs, tok_embd.d, tokb, res }; D(&k_embed, 1, 1, 256, &a, sizeof a); }
  for (uint32_t il = 0; il < Q38_NL; il++) {
    const layer *y = &L[il];
    if (il == Q38_PLE_L) ple_block(toks, pos);
    hc_mix(y->hca_norm, &y->hca_down, &y->hca_up, y->hca_inj, inj_a);
    if (q38_is_attn(il)) block_attn(il, pos); else block_gdn(il);
    dsum("attn_res", (int)il, res, Q38_HCD);
    hc_mix(y->hcf_norm, &y->hcf_down, &y->hcf_up, y->hcf_inj, inj_f);
    block_moe(il);
    dsum("l_out", (int)il, res, Q38_HCD);
    if (prof_n < 0) hd_submit(q);   // the GPU runs this layer while the host builds the next one
  }
  hc_mix(ohc_norm, &ohc_down, &ohc_up, NULL, NULL);
  dsum("result_norm", -1, mixed, Q38_D);
  mvq(&lm_head, NULL, mq, logits, NULL, NULL, Q38_V, Q38_D, 0, EP_STORE, 1);
  { struct { const float *l; uint32_t *t; } a = { logits, outtok }; D(&k_argmax, 1, 1, 1024, &a, sizeof a); }
}

static const struct llama_vocab *vocab;
static void quiet_log(enum ggml_log_level l, const char *t, void *u) { (void)l; (void)t; (void)u; }
#include "q38_serve.h"

int main(int argc, char **argv) {
  const int serving = argc >= 4 && !strcmp(argv[3], "serve");
  if (argc < 3 || (strcmp(argv[2], "hold") && argc < 5 && !serving))
    DIE("usage: q38 model-00001-of-0000N.gguf q38.hsaco <n_gen> tok0 [tok1 ...]\n       q38 model-00001-of-0000N.gguf hold   (keep the weights on the GPU for other q38 processes)");
  {   // shards: ...-00001-of-0000N.gguf
    const char *p = strstr(argv[1], "-00001-of-");
    if (!p) shard_open(NSH++, argv[1]);
    else {
      const int n = atoi(p + 10);
      for (int s = 0; s < n; s++) {
        char path[4096]; snprintf(path, sizeof path, "%.*s-%05d-of-%s", (int)(p - argv[1]), argv[1], s + 1, p + 10);
        shard_open(NSH++, path);
      }
    }
  }
  if (!ple_mult[0]) DIE("missing PLE hash parameters");
  dev = hd_open();
  if (!strcmp(argv[2], "hold")) { load_model(1); hold(); return 0; }
  q = hd_queue_create(dev);
  load_model(0);
  alloc_state();
  prefill_alloc();
  hd_code *code = hd_load(dev, argv[2]);
  struct { hd_kernel *k; const char *n; } ks[] = {
    { &k_q81, "k_q81" }, { &k_embed, "k_embed" }, { &k_hcnorm, "k_hcnorm" }, { &k_hcmix, "k_hcmix" }, { &k_mvq8, "k_mvq8" },
    { &k_mvq8_8, "k_mvq8_8" }, { &k_mvq8_4, "k_mvq8_4" }, { &k_mvf, "k_mvf" }, { &k_mvq4k, "k_mvq4k" }, { &k_mvq5k, "k_mvq5k" },
    { &k_mvq51, "k_mvq51" }, { &k_gconv, "k_gconv" }, { &k_grec, "k_grec" }, { &k_aprep, "k_aprep" }, { &k_adec, "k_adec" },
    { &k_route, "k_route" }, { &k_moe_act, "k_moe_act" }, { &k_moe_comb, "k_moe_comb" }, { &k_ple, "k_ple" }, { &k_argmax, "k_argmax" },
    { &k_q81u, "k_q81u" }, { &k_embed_b, "k_embed_b" }, { &k_hcnorm_b, "k_hcnorm_b" }, { &k_hcmix_b, "k_hcmix_b" }, { &k_mvf_b, "k_mvf_b" },
    { &k_gq8, "k_gq8" }, { &k_gq8_16, "k_gq8_16" }, { &k_gq51, "k_gq51" }, { &k_gq51_16, "k_gq51_16" }, { &k_gq4k, "k_gq4k" },
    { &k_gq4k_16, "k_gq4k_16" }, { &k_gq5k, "k_gq5k" }, { &k_gq5k_16, "k_gq5k_16" }, { &k_gconv_b, "k_gconv_b" }, { &k_gl2_b, "k_gl2_b" },
    { &k_gscan, "k_gscan" }, { &k_gnorm_b, "k_gnorm_b" }, { &k_aprep_b, "k_aprep_b" }, { &k_adec_b, "k_adec_b" }, { &k_route_b, "k_route_b" },
    { &k_sort_count, "k_sort_count" }, { &k_sort_scan, "k_sort_scan" }, { &k_sort_scatter, "k_sort_scatter" }, { &k_moe_tiles, "k_moe_tiles" },
    { &k_moe_act_b, "k_moe_act_b" }, { &k_moe_comb_b, "k_moe_comb_b" }, { &k_ple_b1, "k_ple_b1" }, { &k_ple_b2, "k_ple_b2" }, { &k_ple_hist, "k_ple_hist" }, { &k_touch, "k_touch" }, { &k_gemm_f32, "k_gemm_f32" }, { &k_gl2_t, "k_gl2_t" },
    { &k_g2q8, "k_g2q8" }, { &k_g2q51, "k_g2q51" }, { &k_g2q4k, "k_g2q4k" }, { &k_g2q5k, "k_g2q5k" }, { &k_attn_b, "k_attn_b" }, { &k_gscan2, "k_gscan2" }, { &k_attn_b_x1, "k_attn_b_x1" }, { &k_attn_b_x3, "k_attn_b_x3" }, { &k_hcnorm_inj, "k_hcnorm_inj" }, { &k_g2hcmix, "k_g2hcmix" }, { &k_g2hcmix_x, "k_g2hcmix_x" },
    { &k_gconv_m, "k_gconv_m" }, { &k_grec_m, "k_grec_m" }, { &k_aprep_m, "k_aprep_m" }, { &k_adec_m, "k_adec_m" }, { &k_ple_m, "k_ple_m" },
    { &k_argmax_m, "k_argmax_m" }, { &k_gq_reduce, "k_gq_reduce" }, { &k_mvf_m, "k_mvf_m" }, { &k_cand_m, "k_cand_m" },
    { &k_idx_prep, "k_idx_prep" }, { &k_idx_pool, "k_idx_pool" }, { &k_idx_score, "k_idx_score" }, { &k_idx_topk, "k_idx_topk" },
    { &k_adec_sel, "k_adec_sel" }, { &k_asel_b, "k_asel_b" }, { &k_hcup_mix, "k_hcup_mix" }, { &k_asel2_b, "k_asel2_b" },
    { &k_gconv_v, "k_gconv_v" }, { &k_gconv_vstate, "k_gconv_vstate" }, { &k_gscan_v, "k_gscan_v" }, { &k_ple_b2_v, "k_ple_b2_v" },
    { &k_ple_hist_v, "k_ple_hist_v" }, { &k_mvbf, "k_mvbf" }, { &k_gscan3, "k_gscan3" }, { &k_gemm_f32b, "k_gemm_f32b" },
    { &k_g2act8, "k_g2act8" }, { &k_g2act4k, "k_g2act4k" }, { &k_g2act5k, "k_g2act5k" } };
  for (size_t i = 0; i < sizeof ks / sizeof *ks; i++) if (hd_kernel_get(code, ks[i].n, ks[i].k)) DIE("kernel %s missing", ks[i].n);
  { const hd_buf b[5] = { wbuf, arena, hostbuf, phostbuf, *hd_code_mem(code) }; hd_probe(q, &k_touch, b, 5); }
  if (getenv("HALO_DEBUG")) fprintf(stderr, "arena: %.2f of %.2f GiB used\n", arena_off / 1073741824.0, arena.size / 1073741824.0);

  g1 = getenv("Q38_G1") != NULL; old_att = getenv("Q38_OLDATT") != NULL; old_scan = getenv("Q38_OLDSCAN") != NULL;
  if (serving) {
    llama_log_set(quiet_log, NULL);
    struct llama_model_params mp = llama_model_default_params(); mp.vocab_only = true;
    struct llama_model *vm = llama_model_load_from_file(argv[1], mp);
    if (!vm) DIE("tokenizer: cannot load the vocabulary of %s", argv[1]);
    vocab = llama_model_get_vocab(vm);
    {   // warm the page cache with the n-gram table (28.8 GB, random rows per token): asynchronous readahead
      const tens *pt = find("per_layer_token_embd.weight");
      const uintptr_t a0 = (uintptr_t)ple_tab & ~(uintptr_t)4095, a1 = (uintptr_t)ple_tab + pt->bytes;
      madvise((void *)a0, a1 - a0, MADV_WILLNEED);
    }
    serve(argc - 4, argv + 4);
    return 0;
  }
  if (getenv("Q38_KB")) {   // kernel micro-timings on the prefill buffers (T = Q38_KB)
    const uint32_t T = (uint32_t)atoi(getenv("Q38_KB"));
    memset(P_qr, 0, (size_t)T * Q38_AH * 256 * 4); memset(P_qf, 0, (size_t)T * Q38_AQF * 4);
    memset(kc[3], 0, (size_t)T * 512 * 2); memset(vc[3], 0, (size_t)T * 512 * 2);
    memset(P_cv, 0, (size_t)T * Q38_GQKV * 4); memset(P_al, 0, (size_t)T * Q38_GVH * 4); memset(P_be, 0, (size_t)T * Q38_GVH * 4);
    prof_start();
    for (int r = 0; r < 3; r++) {
      { struct { const float *qr; const _Float16 *kc, *vc; const float *qf; uint32_t pos0, t; int8_t *oq; float *od, *os, *ou; } a =
          { P_qr, kc[3], vc[3], P_qf, 0, T, P_oq.q, P_oq.d, P_oq.s, P_oq.u };
        D(&k_attn_b, (T + 7) / 8, Q38_AH / 4, 256, &a, sizeof a);
        D(&k_attn_b_x1, (T + 7) / 8, Q38_AH / 4, 256, &a, sizeof a);
        D(&k_attn_b_x3, (T + 7) / 8, Q38_AH / 4, 256, &a, sizeof a); }
      { struct { const float *cv, *al, *be, *dt, *A; float *S, *o; uint32_t t; } a = { P_cv, P_al, P_be, L[0].dt, L[0].A, gS[0], P_o, T };
        D(&k_gscan2, Q38_GVH, 1, 256, &a, sizeof a); }
      { struct { const float *cv, *al, *be, *dt, *A; float *S, *o; uint32_t t; } a = { P_cv, P_al, P_be, L[0].dt, L[0].A, gS[0], P_o, T };
        D(&k_gscan, Q38_GVH, 1, 256, &a, sizeof a); }
      { float *cv = P_cv; D(&k_gl2_t, T, 1, 256, &cv, sizeof cv); }
      { float *cv = P_cv; D(&k_gl2_b, 2 * Q38_GKH, T, 128, &cv, sizeof cv); }
      { struct { const float *x, *w; float *st, *cv; uint32_t t; } a = { P_qkv, L[0].conv1d, gC[0], P_cv, T }; D(&k_gconv_b, Q38_GQKV / 256, (T + 31) / 32, 256, &a, sizeof a); }
      { struct { const float *o, *z, *nw; int8_t *q; float *d, *s, *u; } a = { P_o, P_z, L[0].ssm_norm, P_yq.q, P_yq.d, P_yq.s, P_yq.u };
        D(&k_gnorm_b, Q38_GVH, T, 128, &a, sizeof a); }
      { struct { const float *xn, *g; float *m; int8_t *q; float *d, *s, *u; } a = { P_xn, P_gate, P_mixed, P_mq.q, P_mq.d, P_mq.s, P_mq.u };
        D(&k_hcmix_b, Q38_D / 256, T, 256, &a, sizeof a); }
    }
    hd_finish(q);
    for (int i = 0; i < prof_n; i++) fprintf(stderr, "  %-14s %8.1f us\n", prof_nm[i], (prof_ts[i + 1] - prof_ts[i]) / (prof_cpu ? 1000.0 : hd_gpu_ticks_per_us()));
    return 0;
  }
  if (getenv("Q38_PP")) {   // prefill benchmark: Q38_PP=n (+ Q38_PROF=1)
    const uint32_t n = (uint32_t)atoi(getenv("Q38_PP"));
    static uint32_t tk[Q38_MAXCTX]; for (uint32_t i = 0; i < n; i++) tk[i] = 1000 + (i * 7919) % 150000;
    for (int r = 0; r < 2; r++) {
      reset_state();
      const int prof = getenv("Q38_PROF") && r == 1;
      if (prof) prof_start();
      const double a = now(); prefill(tk, 0, n); hd_finish(q); const double b = now();
      uint64_t hh = 1469598103934665603ull;   // FNV of the last chunk's residual streams
      const uint32_t tl = n % PT ? n % PT : PT;
      for (size_t i = 0; i < (size_t)tl * Q38_HCD; i++) { uint32_t v; memcpy(&v, &P_res[i], 4); hh = (hh ^ v) * 1099511628211ull; }
      fprintf(stderr, "prefill %u tok: %.1f ms -> %.1f tok/s | res hash %016lx\n", n, (b - a) * 1e3, n / (b - a), (unsigned long)hh);
      if (prof) prof_report();
    }
    return 0;
  }
  if (getenv("Q38_SCTX")) sctx = (uint32_t)atoi(getenv("Q38_SCTX"));
  if (sctx < 64 || sctx > Q38_MAXCTX || sctx % 64) DIE("session context %u: 64 .. %u, multiple of 64", sctx, Q38_MAXCTX);
  if (getenv("Q38_MS")) {   // Q38_MS=S: S sessions with prompts cut from the given tokens, n_gen batched greedy steps
    const uint32_t S = (uint32_t)atoi(getenv("Q38_MS")), ng = (uint32_t)atoi(argv[3]), np = (uint32_t)(argc - 4);
    sess_alloc(S);
    static uint32_t pool[Q38_MAXCTX]; for (uint32_t i = 0; i < np && i < Q38_MAXCTX; i++) pool[i] = (uint32_t)atoi(argv[4 + i]);
    static uint32_t sid[64], plen[64]; static uint32_t outs[64][512];
    const double t0 = now();
    const uint32_t mlen = getenv("Q38_MS_LEN") ? (uint32_t)atoi(getenv("Q38_MS_LEN")) : 0;
    for (uint32_t i = 0; i < S; i++) {   // prompt i: pool[i % 7 ..] of length 16 + 8 (i % 5) (Q38_MS_LEN: that length - 8 (i % 5))
      const uint32_t want = mlen ? mlen - 8 * (i % 5) : 16 + 8 * (i % 5), off = i % 7, len = want < np - off ? want : np - off;
      sess_reset(i); sid[i] = i;
      if (getenv("Q38_MS_BATCH")) { memcpy(SS[i].toks, pool + off, (size_t)len * 4); SS[i].pend = pool[off + len - 1]; plen[i] = len; }
      else sess_feed(i, pool + off, len);
    }
    if (getenv("Q38_MS_BATCH")) {   // the prompts but their last token, as pieces packed into chunks of <= PT rows (server policy)
      uint32_t fed[64] = { 0 };
      for (;;) {
        uint32_t ids[64], nn[64], m = 0, rows = 0;
        for (uint32_t i = 0; i < S && rows < PT; i++) {
          const uint32_t todo = plen[i] - 1 - fed[i], n = todo < PT - rows ? todo : PT - rows;
          if (!n) continue;
          ids[m] = i; nn[m] = n; m++; rows += n;
        }
        if (!m) break;
        prefill_multi(ids, nn, m);
        for (uint32_t k = 0; k < m; k++) fed[ids[k]] += nn[k];
      }
    }
    hd_finish(q);
    const double t1 = now();
    for (uint32_t k = 0; k < ng && k < 512; k++) {
      const int prof = getenv("Q38_PROF") && k + 1 == ng;
      if (prof) prof_start();
      step(sid, S); for (uint32_t i = 0; i < S; i++) outs[i][k] = SS[i].pend;
      if (prof) prof_report();
    }
    const double t2 = now();
    fprintf(stderr, "MS %u sessions: prompts %.1f ms | %u steps %.1f ms -> %.1f tok/s aggregate (%.1f ms / step)\n", S, (t1 - t0) * 1e3, ng,
            (t2 - t1) * 1e3, S * ng / (t2 - t1), (t2 - t1) * 1e3 / ng);
    if (getenv("Q38_MS_CHECK")) {   // batch invariance: sessions 0, S/2, S-1 alone (S = 1 batched steps) give the same tokens
      const uint32_t chk[3] = { 0, S / 2, S - 1 };
      for (int c = 0; c < 3; c++) {
        const uint32_t i = chk[c], want = mlen ? mlen - 8 * (i % 5) : 16 + 8 * (i % 5), off = i % 7, len = want < np - off ? want : np - off;
        sess_reset(i); sess_feed(i, pool + off, len);
        uint32_t one = i, same = 1;
        for (uint32_t k = 0; k < ng && k < 512; k++) { step(&one, 1); if (SS[i].pend != outs[i][k]) { same = 0; fprintf(stderr, "session %u differs at step %u\n", i, k); break; } }
        fprintf(stderr, "session %u alone: %s\n", i, same ? "same tokens" : "DIFFERENT");
      }
    }
    if (getenv("Q38_MS_PRINT")) for (uint32_t i = 0; i < S; i++) { printf("s%u:", i); for (uint32_t k = 0; k < ng && k < 512; k++) printf(" %u", outs[i][k]); printf("\n"); }
    return 0;
  }
  if (getenv("Q38_TG")) {   // decode profile of one token after a context of Q38_TG tokens (prefilled)
    const uint32_t n = (uint32_t)atoi(getenv("Q38_TG")) < 9 ? 9 : (uint32_t)atoi(getenv("Q38_TG"));
    static uint32_t tk[Q38_MAXCTX]; for (uint32_t i = 0; i < n + 8; i++) tk[i] = 1000 + (i * 7919) % 150000;
    reset_state();
    prefill(tk, 0, n);
    for (uint32_t i = n; i < n + 4; i++) { forward(tk, i); hd_finish(q); }
    const double t0 = now(); for (uint32_t i = n + 4; i < n + 7; i++) { forward(tk, i); hd_finish(q); }
    fprintf(stderr, "decode at %u: %.2f ms / token\n", n + 4, (now() - t0) * 1e3 / 3);
    if (getenv("Q38_X_NOBAR")) {   // same, every kernel of a layer in one barrier-free group
      nobar = 1; grp = 1;
      const double t1 = now(); for (uint32_t i = n + 4; i < n + 7; i++) { forward(tk, i); hd_barrier(q); hd_finish(q); }
      fprintf(stderr, "without barriers inside layers: %.2f ms / token\n", (now() - t1) * 1e3 / 3);
      nobar = 0; grp = 0;
    }
    prof_start(); forward(tk, n + 7); hd_finish(q); prof_report();
    return 0;
  }
  if (getenv("Q38_JOBS")) {   // lines "name n_gen tok0 tok1 ...": greedy generation per line, one process
    FILE *f = fopen(getenv("Q38_JOBS"), "r"); if (!f) DIE("open %s", getenv("Q38_JOBS"));
    static char line[1 << 20]; static uint32_t tk[Q38_MAXCTX];
    while (fgets(line, sizeof line, f)) {
      char name[64]; int ng, off, n = 0;
      if (sscanf(line, "%63s %d%n", name, &ng, &off) != 2) continue;
      for (char *p = line + off;;) { char *e; const long v = strtol(p, &e, 10); if (e == p) break; if (n < (int)Q38_MAXCTX) tk[n++] = (uint32_t)v; p = e; }
      if (n + ng > (int)Q38_MAXCTX || n < 1) { printf("%s error: context\n", name); continue; }
      reset_state();
      const double t0 = now();
      if (n > 1) prefill(tk, 0, (uint32_t)n - 1);
      forward(tk, (uint32_t)n - 1); hd_finish(q);
      const double t1 = now();
      printf("%s tokens:", name);
      uint32_t pos = (uint32_t)n;
      for (int i = 0; i < ng; i++) {
        const uint32_t t = outtok[0];
        printf(" %u", t);
        uint32_t b2 = t == 0 ? 1 : 0;
        for (uint32_t j = 0; j < Q38_V; j++) if (j != t && logits[j] > logits[b2]) b2 = j;
        fprintf(stderr, "%s step %d: %u %.4f | %u %.4f | margin %.4f\n", name, i, t, logits[t], b2, logits[b2], logits[t] - logits[b2]);
        if (i + 1 == ng) break;
        tk[pos] = t; forward(tk, pos++); hd_finish(q);
      }
      const double t2 = now();
      printf("\n%s perf: prompt %d tok %.1f ms (%.1f tok/s) | gen %d tok %.1f ms (%.1f tok/s)\n", name, n, (t1 - t0) * 1e3, n / (t1 - t0),
             ng - 1, (t2 - t1) * 1e3, (ng - 1) / (t2 - t1));
      fflush(stdout);
    }
    return 0;
  }
  const int n_gen = atoi(argv[3]), np = argc - 4;
  static uint32_t toks[Q38_MAXCTX];
  if (np + n_gen > (int)Q38_MAXCTX) DIE("context limit %u", Q38_MAXCTX);
  for (int i = 0; i < np; i++) toks[i] = (uint32_t)atoi(argv[4 + i]);
  reset_state();
  dump_on = getenv("Q38_DUMP") != NULL;
  const double t0 = now();
  if (getenv("Q38_SEQ") || dump_on) { for (int i = 0; i < np; i++) { forward(toks, (uint32_t)i); hd_finish(q); dump_on = 0; } }
  else {   // all but the last prompt token through the batched prefill, the last one through the decode path
    if (np > 1) prefill(toks, 0, (uint32_t)np - 1);
    forward(toks, (uint32_t)np - 1); hd_finish(q);
  }
  const double t1 = now();
  printf("tokens:");
  uint32_t pos = (uint32_t)np;
  for (int i = 0; i < n_gen; i++) {
    const uint32_t t = outtok[0];
    printf(" %u", t); fflush(stdout);
    if (getenv("Q38_MARGINS")) {
      uint32_t b2 = t == 0 ? 1 : 0;
      for (uint32_t j = 0; j < Q38_V; j++) if (j != t && logits[j] > logits[b2]) b2 = j;
      fprintf(stderr, "step %d: %u %.4f | %u %.4f | margin %.4f\n", i, t, logits[t], b2, logits[b2], logits[t] - logits[b2]);
    }
    if (i + 1 == n_gen) break;
    toks[pos] = t;
    forward(toks, pos++); hd_finish(q);
  }
  const double t2 = now();
  printf("\n");
  fprintf(stderr, "prompt %d tok: %.1f ms (%.1f tok/s) | gen %d tok: %.1f ms (%.1f tok/s)\n", np, (t1 - t0) * 1e3, np / (t1 - t0),
          n_gen - 1, (t2 - t1) * 1e3, (n_gen - 1) / (t2 - t1));
  return 0;
}
