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
  uint32_t p = st->pos;
  if (first) { for (int i = 0; i < n; i++) st->prompt[i] = toks[i]; st->n_prompt = (uint32_t)n; st->token = toks[0]; }
  else { st->prompt[p] = st->token; for (int i = 0; i < n; i++) st->prompt[p + 1 + i] = toks[i]; st->n_prompt = p + 1 + (uint32_t)n; }
  if (st->n_prompt + (uint32_t)max_gen >= Q35_MAXCTX) { printf("[context full — /reset]\n"); return; }
  st->n_done = 0;
  __sync_synchronize();
  double t0 = now();
  for (uint32_t i = st->pos; i < st->n_prompt; i++) hd_graph_launch(q, g_step);   // prefill; last launch samples token 0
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
  fprintf(stderr, "\n\033[2m[prompt %u tok %.0f tok/s | gen %d tok %.1f tok/s | ctx %u]\033[0m\n", st->n_prompt - p,
          (st->n_prompt - p) / (t1 - t0), ngen, ngen > 1 ? (ngen - 1) / (t2 - t1) : 0.0, st->pos);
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
  hd_buf stb; if (hd_alloc(dev, sizeof(q35_step), HD_MEM_UNCACHED, &stb)) DIE("step alloc");
  st = stb.ptr;

  hd_code *c = hd_load(dev, argv[2]);
  struct { hd_kernel *k; const char *n; } ks[] = {
    { &k_embed, "embed" }, { &k_gdn_in, "mv_gdn_in" }, { &k_attn_in, "mv_attn_in" }, { &k_out_add, "mv_out_add" },
    { &k_gate_up, "mv_gate_up" }, { &k_down_add, "mv_down_add" }, { &k_lm, "mv_lm_head" }, { &k_gdn, "gdn_step" },
    { &k_prep, "attn_prep" }, { &k_attn, "attn_decode" }, { &k_rmax, "reduce_max" }, { &k_sample, "sample" },
    { &k_fin, "finalize" } };
  for (size_t i = 0; i < sizeof ks / sizeof *ks; i++) if (hd_kernel_get(c, ks[i].n, ks[i].k)) DIE("kernel %s", ks[i].n);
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

  for (int run = 0; run < 2; run++) {   // run 0 = warmup
    reset_state();
    memset(st, 0, sizeof *st);
    for (uint32_t i = 0; i < n_prompt; i++) st->prompt[i] = (uint32_t)atoi(argv[4 + i]);
    st->n_prompt = n_prompt; st->token = st->prompt[0];
    __sync_synchronize();

    double t1 = now();
    for (uint32_t i = 0; i < n_prompt; i++) hd_graph_launch(q, step);    // last one emits out[0]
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
