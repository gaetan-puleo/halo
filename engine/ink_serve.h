// OpenAI-compatible HTTP server for Inkling on halo: N sessions, batched decode, one engine thread.
// Included by ink.c (uses its statics: sessions, step machinery, tokenizer).
//   ink model.gguf ink.hsaco serve [--port 8080] [--host 127.0.0.1] [--sessions 16] [--ctx 8192]
// POST /v1/chat/completions  {messages, max_tokens, temperature, min_p, seed, stream, reasoning_effort}
// GET  /v1/models, /health
#include <pthread.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <signal.h>
#include <errno.h>

// ------------------------------------------------------------------ minimal JSON
enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ };
typedef struct jv { int t; double n; char *s; struct jv **a; char **k; int na; } jv;
static void jfree(jv *v) {
  if (!v) return;
  for (int i = 0; i < v->na; i++) { jfree(v->a[i]); if (v->k) free(v->k[i]); }
  free(v->a); free(v->k); free(v->s); free(v);
}
static void jws(const char **p) { while (**p == ' ' || **p == '\t' || **p == '\n' || **p == '\r') (*p)++; }
static void utf8_put(char **o, uint32_t c) {
  char *d = *o;
  if (c < 0x80) *d++ = (char)c;
  else if (c < 0x800) { *d++ = (char)(0xC0 | (c >> 6)); *d++ = (char)(0x80 | (c & 63)); }
  else if (c < 0x10000) { *d++ = (char)(0xE0 | (c >> 12)); *d++ = (char)(0x80 | ((c >> 6) & 63)); *d++ = (char)(0x80 | (c & 63)); }
  else { *d++ = (char)(0xF0 | (c >> 18)); *d++ = (char)(0x80 | ((c >> 12) & 63)); *d++ = (char)(0x80 | ((c >> 6) & 63)); *d++ = (char)(0x80 | (c & 63)); }
  *o = d;
}
static int hex4(const char *p, uint32_t *c) {
  *c = 0;
  for (int i = 0; i < 4; i++) {
    const char h = p[i]; uint32_t v;
    if (h >= '0' && h <= '9') v = (uint32_t)(h - '0'); else if (h >= 'a' && h <= 'f') v = (uint32_t)(h - 'a' + 10);
    else if (h >= 'A' && h <= 'F') v = (uint32_t)(h - 'A' + 10); else return -1;
    *c = *c * 16 + v;
  }
  return 0;
}
static char *jstr(const char **p) {   // at the opening quote
  const char *s = *p + 1; size_t cap = 64, n = 0;
  for (const char *e = s; *e && *e != '"'; e++) { if (*e == '\\') e++; if (!*e) break; cap++; }
  char *out = malloc(cap * 4 + 8), *o = out;
  while (*s && *s != '"') {
    if (*s != '\\') { *o++ = *s++; continue; }
    s++;
    switch (*s) {
      case 'n': *o++ = '\n'; s++; break; case 't': *o++ = '\t'; s++; break; case 'r': *o++ = '\r'; s++; break;
      case 'b': *o++ = '\b'; s++; break; case 'f': *o++ = '\f'; s++; break;
      case 'u': {
        uint32_t c; if (hex4(s + 1, &c)) { free(out); return NULL; }
        s += 5;
        if (c >= 0xD800 && c < 0xDC00 && s[0] == '\\' && s[1] == 'u') {
          uint32_t c2; if (!hex4(s + 2, &c2) && c2 >= 0xDC00 && c2 < 0xE000) { c = 0x10000 + ((c - 0xD800) << 10) + (c2 - 0xDC00); s += 6; }
        }
        utf8_put(&o, c); break;
      }
      case 0: free(out); return NULL;
      default: *o++ = *s++;
    }
  }
  (void)n;
  if (*s != '"') { free(out); return NULL; }
  *o = 0; *p = s + 1;
  return out;
}
static jv *jparse_v(const char **p, int depth) {
  if (depth > 64) return NULL;
  jws(p);
  jv *v = calloc(1, sizeof *v);
  const char c = **p;
  if (c == '{' || c == '[') {
    const int obj = c == '{';
    v->t = obj ? J_OBJ : J_ARR; (*p)++;
    int cap = 0;
    for (;;) {
      jws(p);
      if (**p == (obj ? '}' : ']')) { (*p)++; return v; }
      if (v->na) { if (**p != ',') goto bad; (*p)++; jws(p); }
      char *key = NULL;
      if (obj) {
        if (**p != '"' || !(key = jstr(p))) goto bad;
        jws(p); if (**p != ':') { free(key); goto bad; } (*p)++;
      }
      jv *e = jparse_v(p, depth + 1);
      if (!e) { free(key); goto bad; }
      if (v->na == cap) { cap = cap ? cap * 2 : 8; v->a = realloc(v->a, cap * sizeof *v->a); if (obj) v->k = realloc(v->k, cap * sizeof *v->k); }
      if (obj) v->k[v->na] = key;
      v->a[v->na++] = e;
    }
  }
  if (c == '"') { v->t = J_STR; if (!(v->s = jstr(p))) goto bad; return v; }
  if (!strncmp(*p, "true", 4)) { v->t = J_BOOL; v->n = 1; *p += 4; return v; }
  if (!strncmp(*p, "false", 5)) { v->t = J_BOOL; *p += 5; return v; }
  if (!strncmp(*p, "null", 4)) { v->t = J_NULL; *p += 4; return v; }
  if (c == '-' || (c >= '0' && c <= '9')) { char *e; v->t = J_NUM; v->n = strtod(*p, &e); if (e == *p) goto bad; *p = e; return v; }
bad:
  jfree(v); return NULL;
}
static jv *jparse(const char *s) { const char *p = s; jv *v = jparse_v(&p, 0); if (v) { jws(&p); if (*p) { jfree(v); v = NULL; } } return v; }
static jv *jget(const jv *o, const char *k) {
  if (!o || o->t != J_OBJ) return NULL;
  for (int i = 0; i < o->na; i++) if (!strcmp(o->k[i], k)) return o->a[i];
  return NULL;
}
static double jnum(const jv *o, const char *k, double d) { const jv *v = jget(o, k); return v && (v->t == J_NUM || v->t == J_BOOL) ? v->n : d; }

// growable string
typedef struct { char *p; size_t n, cap; } sbuf;
static void sb_add(sbuf *b, const char *s, size_t n) {
  if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2 + 256; b->p = realloc(b->p, b->cap); }
  memcpy(b->p + b->n, s, n); b->n += n; b->p[b->n] = 0;
}
static void sb_str(sbuf *b, const char *s) { sb_add(b, s, strlen(s)); }
static void sb_fmt(sbuf *b, const char *fmt, ...) {
  char tmp[1024]; va_list ap; va_start(ap, fmt); int k = vsnprintf(tmp, sizeof tmp, fmt, ap); va_end(ap);
  if (k > 0) sb_add(b, tmp, (size_t)k < sizeof tmp ? (size_t)k : sizeof tmp - 1);
}
static void sb_jesc(sbuf *b, const char *s, size_t n) {   // JSON string body
  for (size_t i = 0; i < n; i++) {
    const unsigned char c = (unsigned char)s[i];
    if (c == '"') sb_str(b, "\\\""); else if (c == '\\') sb_str(b, "\\\\");
    else if (c == '\n') sb_str(b, "\\n"); else if (c == '\r') sb_str(b, "\\r"); else if (c == '\t') sb_str(b, "\\t");
    else if (c < 0x20) sb_fmt(b, "\\u%04x", c);
    else sb_add(b, (const char *)&c, 1);
  }
}
// length of the longest prefix of s[0..n) that ends on a complete UTF-8 sequence
static size_t utf8_complete(const char *s, size_t n) {
  size_t i = n;
  for (int back = 0; back < 4 && i > 0; back++) {
    const unsigned char c = (unsigned char)s[i - 1];
    if ((c & 0xC0) == 0x80) { i--; continue; }
    const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
    return (n - (i - 1) >= need) ? n : i - 1;
  }
  return n;
}

// ------------------------------------------------------------------ requests
typedef struct req {
  uint32_t *toks; uint32_t ntok; uint32_t max_tokens; float temp, min_p; uint64_t rng; int stream;
  uint32_t fed, reused;             // prompt tokens already through the prefill (chunked), tokens reused from the cache
  int sess, done, finish;           // finish: 1 stop, 2 length
  int thinking; uint32_t ngen;
  sbuf think, text;                 // generated text (thinking channel / answer)
  double t0, t_prefill;
  pthread_cond_t cv;
  struct req *next;
} req;
static pthread_mutex_t S_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t S_ecv = PTHREAD_COND_INITIALIZER;
static req *S_queue, *S_qtail;
static req *S_act[PT];               // session -> request (decoding)
static req *S_pre[PT];               // session -> request (prefill in progress)
static uint32_t S_nsess;
// prompt cache: after its prompt, a session keeps a copy of the conv states and the prompt tokens; a later request whose
// prompt starts with them continues from there (the KV caches are still valid while the session generated <= 1024
// tokens since: the sliding-window rings hold 2048 positions).
typedef struct { uint32_t *toks; uint32_t n, gen; float *snap; double used; } pcache;
static pcache *S_pc;
#define SNAP_BYTES ((size_t)INK_NSLOT * INK_CS_N * 3 * 4)
static void snap_save(uint32_t i) { for (uint32_t s = 0; s < INK_NSLOT; s++) memcpy(S_pc[i].snap + (size_t)s * INK_CS_N * 3, SS[i].cs[s], (size_t)INK_CS_N * 3 * 4); }
static void snap_load(uint32_t i) { for (uint32_t s = 0; s < INK_NSLOT; s++) memcpy(SS[i].cs[s], S_pc[i].snap + (size_t)s * INK_CS_N * 3, (size_t)INK_CS_N * 3 * 4); }
#define PCHUNK 512u
static uint64_t S_served, S_gen_tokens;

// GPU candidates for sampling: rows with temp > 0 get every token within temp * ln(1 / min_p) of the max
#define CMAX 1024u
static float *M_delta, *M_cval; static uint32_t *M_cidx, *M_ccnt;
static uint64_t xs64(uint64_t *s) { uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x; }
static int cmp_u64(const void *a, const void *b) { const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return x < y ? -1 : x > y; }

// decode step of the sessions sid[0..S) with sampling; T > S: the batch also carries prefill segments (rows [S, T),
// added by the caller after step_rows())
static void step_rows(const uint32_t *sid, uint32_t S) { set_decode_rows(sid, S); B_ns = 0; }
static void step_sample(const uint32_t *sid, uint32_t S, uint32_t T) {
  int any = 0;
  for (uint32_t r = 0; r < S; r++) {
    const req *q_ = S_act[sid[r]];
    M_delta[r] = q_->temp > 0 ? q_->temp * logf(1.0f / (q_->min_p > 1e-6f ? q_->min_p : 1e-6f)) : -1.0f;
    any |= q_->temp > 0;
  }
  forward_v(T);
  if (any) {
    struct { const float *l; const uint32_t *t; const float *dl; uint32_t *cnt, *ci; float *cv; uint32_t ld, cmax; } a =
      { M_lg, M_tok, M_delta, M_ccnt, M_cidx, M_cval, INK_V, CMAX };
    D(&k_cand_m, S, 1, 1024, &a, sizeof a);
  }
  hd_finish(q);
  for (uint32_t r = 0; r < S; r++) {
    req *q_ = S_act[sid[r]];
    uint32_t t = M_tok[r];
    if (q_->temp > 0 && M_ccnt[r] > 1) {
      const uint32_t n = M_ccnt[r] < CMAX ? M_ccnt[r] : CMAX;
      static uint32_t ix[CMAX]; static float pv[CMAX];
      uint64_t key[CMAX];
      for (uint32_t i = 0; i < n; i++) key[i] = ((uint64_t)M_cidx[(size_t)r * CMAX + i] << 32) | i;   // deterministic order
      qsort(key, n, 8, cmp_u64);   // by token index: the sampling does not depend on the GPU collection order
      const float mx = M_lg[(size_t)r * INK_V + t];
      double sum = 0;
      for (uint32_t i = 0; i < n; i++) {
        const uint32_t c = (uint32_t)key[i];
        ix[i] = M_cidx[(size_t)r * CMAX + c];
        pv[i] = expf((M_cval[(size_t)r * CMAX + c] - mx) / q_->temp); sum += pv[i];
      }
      double u = (xs64(&q_->rng) >> 11) * (1.0 / 9007199254740992.0) * sum;
      for (uint32_t i = 0; i < n; i++) { u -= pv[i]; if (u <= 0) { t = ix[i]; break; } }
    }
    sess *e = &SS[sid[r]]; e->pos++; e->pend = t;
  }
}

// token -> request output; returns 1 when the request is finished
static int req_token(req *r, uint32_t t, uint32_t pos) {
  r->ngen++;
  if (t == TOK_EOS) { r->finish = 1; return 1; }
  if (t == TOK_THINK) r->thinking = 1;
  else if (t == TOK_END) r->thinking = 0;
  else if (t == TOK_TEXT || t == TOK_MODEL || t == TOK_SYS || t == TOK_USER) { }
  else {
    char piece[256];
    const int k = llama_token_to_piece(vocab, (llama_token)t, piece, sizeof piece, 0, false);
    if (k > 0) sb_add(r->thinking ? &r->think : &r->text, piece, (size_t)k);
  }
  if (r->ngen >= r->max_tokens || pos + 2 >= sctx) { r->finish = 2; return 1; }
  return 0;
}

static void *engine_thread(void *arg) {
  (void)arg;
  static uint32_t sid[PT];
  uint32_t rr = 0;
  for (;;) {
    pthread_mutex_lock(&S_mu);
    uint32_t nact = 0, npre = 0;
    for (uint32_t i = 0; i < S_nsess; i++) { if (S_act[i]) nact++; if (S_pre[i]) npre++; }
    while (!S_queue && nact == 0 && npre == 0) pthread_cond_wait(&S_ecv, &S_mu);
    while (S_queue && nact + npre < S_nsess) {   // admission (all that fit): the free session with the longest cached prompt prefix, else LRU
      req *nr = S_queue; S_queue = nr->next; if (!S_queue) S_qtail = NULL;
      int best = -1; uint32_t bm = 0; double bu = 1e300;
      for (uint32_t i = 0; i < S_nsess; i++) {
        if (S_act[i] || S_pre[i]) continue;
        const pcache *c = &S_pc[i];
        uint32_t m = 0;
        if (c->n && c->n < nr->ntok && c->gen <= 1024 && !memcmp(c->toks, nr->toks, (size_t)c->n * 4)) m = c->n;
        if (m > bm || (m == bm && (best < 0 || (bm == 0 && c->used < bu)))) { best = (int)i; bm = m; bu = c->used; }
      }
      nr->sess = best;
      if (bm) {   // continue after the cached prompt: conv states as they were then, pending = its last token
        snap_load((uint32_t)best);
        SS[best].pos = bm - 1; nr->fed = bm - 1; nr->reused = bm - 1;
      } else { sess_reset((uint32_t)best); nr->fed = 0; }
      S_pc[best].n = 0;
      S_pre[best] = nr;
      npre++;
    }
    pthread_mutex_unlock(&S_mu);
    // one batched forward: the decode rows of the active sessions, then a piece of every pending prompt (round robin)
    // up to PT rows (INK_SERVE_PBUDGET caps the prefill rows while sessions decode)
    uint32_t S = 0;
    for (uint32_t i = 0; i < S_nsess; i++) if (S_act[i]) sid[S++] = i;
    static int invariant = -1, pbud; if (invariant < 0) { invariant = getenv("INK_SERVE_INVARIANT") != NULL; pbud = getenv("INK_SERVE_PBUDGET") ? atoi(getenv("INK_SERVE_PBUDGET")) : (int)PT; }
    if (npre) {
      static uint32_t seg_s[MAXSEG], seg_n[MAXSEG]; uint32_t nseg = 0;
      step_rows(sid, S);
      uint32_t T = S;
      const uint32_t cap = S && S + (uint32_t)pbud < PT ? S + (uint32_t)pbud : PT, rstart = rr;
      for (uint32_t k = 0; k < S_nsess && T < cap && nseg < MAXSEG; k++) {
        const uint32_t i = (rstart + k) % S_nsess;
        req *r = S_pre[i];
        if (!r) continue;
        const uint32_t todo = r->ntok - 1 - r->fed;
        uint32_t n = todo < swr - 1024 ? todo : swr - 1024;
        if (n > cap - T) n = cap - T;
        if (n < todo) n &= ~15u;   // attention tiles where the one-sequence prefill puts them
        if (n) { T = add_segment(i, r->toks + r->fed, n, T); r->fed += n; }
        seg_s[nseg] = i; seg_n[nseg++] = n; rr = i + 1;
      }
      if (S) step_sample(sid, S, T); else if (T) { forward_v(T); hd_finish(q); }
      for (uint32_t k = 0; k < nseg; k++) {
        const uint32_t i = seg_s[k]; req *r = S_pre[i];
        if (r->fed != r->ntok - 1) continue;
        SS[i].pend = r->toks[r->ntok - 1];   // prompt done: the last token is the pending input of the first decode step
        snap_save(i);
        pcache *c = &S_pc[i];
        memcpy(c->toks, r->toks, (size_t)r->ntok * 4); c->n = r->ntok; c->gen = 0; c->used = now();
        r->t_prefill = now();
        pthread_mutex_lock(&S_mu); S_pre[i] = NULL; S_act[i] = r; pthread_mutex_unlock(&S_mu);
      }
      if (!S) continue;
    } else if (!S) continue;
    else if (S == 1 && !invariant) {   // a single active session: the dedicated decode path (packed matvecs, screened head)
      sess *e = &SS[sid[0]]; req *q_ = S_act[sid[0]];
      sess_use(sid[0]);
      head_delta = q_->temp <= 0 ? 0.0f : q_->temp * logf(1.0f / (q_->min_p > 1e-6f ? q_->min_p : 1e-6f));
      forward(e->pend, e->pos); hd_finish(q);
      const uint64_t keep = rng; rng = q_->rng;
      const uint32_t t = sample(q_->temp, q_->min_p);
      q_->rng = rng; rng = keep;
      e->pos++; e->pend = t;
    } else { step_rows(sid, S); step_sample(sid, S, S); }
    pthread_mutex_lock(&S_mu);
    for (uint32_t r = 0; r < S; r++) {
      req *q_ = S_act[sid[r]];
      const int fin = req_token(q_, SS[sid[r]].pend, SS[sid[r]].pos);
      S_pc[sid[r]].gen++;
      S_gen_tokens++;
      if (fin) { q_->done = 1; S_act[sid[r]] = NULL; S_served++; S_pc[sid[r]].used = now(); }
      pthread_cond_broadcast(&q_->cv);
    }
    pthread_mutex_unlock(&S_mu);
  }
  return NULL;
}

// ------------------------------------------------------------------ HTTP
static int send_all(int fd, const char *s, size_t n) {
  while (n) { ssize_t k = send(fd, s, n, MSG_NOSIGNAL); if (k <= 0) return -1; s += k; n -= (size_t)k; }
  return 0;
}
static void http_reply(int fd, int code, const char *ctype, const char *body) {
  char h[256];
  const int k = snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
                         code, code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" : "Error", ctype, strlen(body));
  send_all(fd, h, (size_t)k); send_all(fd, body, strlen(body));
}
static void http_error(int fd, int code, const char *msg) {
  sbuf b = {0}; sb_str(&b, "{\"error\":{\"message\":\""); sb_jesc(&b, msg, strlen(msg)); sb_str(&b, "\",\"type\":\"invalid_request_error\"}}");
  http_reply(fd, code, "application/json", b.p); free(b.p);
}
static const char *effort_str(const jv *body) {
  const jv *e = jget(body, "reasoning_effort");
  if (!e) { const jv *k = jget(body, "chat_template_kwargs"); e = jget(k, "reasoning_effort");
            const jv *et = jget(k, "enable_thinking"); if (!e && et && et->t == J_BOOL) return et->n ? "0.9" : "0"; }
  if (e && e->t == J_STR) {
    static const char *m[][2] = { {"none","0"}, {"minimal","0.1"}, {"low","0.2"}, {"medium","0.7"}, {"high","0.9"}, {"xhigh","0.99"}, {"max","0.99"} };
    for (size_t i = 0; i < sizeof m / sizeof *m; i++) if (!strcmp(e->s, m[i][0])) return m[i][1];
    return NULL;
  }
  if (e && e->t == J_NUM) { static __thread char b[32]; if (e->n <= 0) return "0"; snprintf(b, sizeof b, "%g", e->n > 0.99 ? 0.99 : e->n); return b; }
  return getenv("INK_EFFORT") ? getenv("INK_EFFORT") : "0";
}
// messages -> prompt text (same layout as the GGUF chat template, text-only)
static int build_prompt(const jv *body, sbuf *out, char *err, size_t errn) {
  const jv *msgs = jget(body, "messages");
  if (!msgs || msgs->t != J_ARR || !msgs->na) { snprintf(err, errn, "messages must be a non-empty array"); return -1; }
  const char *eff = effort_str(body);
  if (!eff) { snprintf(err, errn, "unknown reasoning_effort"); return -1; }
  int effort_done = 0;
  for (int i = 0; i < msgs->na; i++) {
    const jv *m = msgs->a[i];
    const jv *role = jget(m, "role"), *content = jget(m, "content");
    if (!role || role->t != J_STR) { snprintf(err, errn, "message %d: missing role", i); return -1; }
    const char *tok = !strcmp(role->s, "user") ? "<|message_user|>" : !strcmp(role->s, "assistant") ? "<|message_model|>" :
                      !strcmp(role->s, "system") || !strcmp(role->s, "developer") ? "<|message_system|>" : NULL;
    if (!tok) { snprintf(err, errn, "message %d: unsupported role %s", i, role->s); return -1; }
    if (!effort_done && strcmp(tok, "<|message_system|>")) {
      sb_fmt(out, "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>", eff); effort_done = 1;
    }
    if (content && content->t == J_STR) { sb_str(out, tok); sb_str(out, "<|content_text|>"); sb_str(out, content->s); sb_str(out, "<|end_message|>"); }
    else if (content && content->t == J_ARR) {
      for (int j = 0; j < content->na; j++) {
        const jv *part = content->a[j];
        const jv *txt = part->t == J_STR ? part : jget(part, "text");
        if (txt && txt->t == J_STR) { sb_str(out, tok); sb_str(out, "<|content_text|>"); sb_str(out, txt->s); sb_str(out, "<|end_message|>"); }
      }
    }
  }
  if (!effort_done) sb_fmt(out, "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>", eff);
  sb_str(out, "<|message_model|>");
  return 0;
}

static void handle_chat(int fd, const char *bodytxt) {
  jv *body = jparse(bodytxt);
  if (!body || body->t != J_OBJ) { jfree(body); http_error(fd, 400, "invalid JSON body"); return; }
  sbuf prompt = {0}; char err[256];
  if (build_prompt(body, &prompt, err, sizeof err)) { jfree(body); free(prompt.p); http_error(fd, 400, err); return; }
  req *r = calloc(1, sizeof *r);
  r->toks = malloc((size_t)sctx * 4);
  const int n = llama_tokenize(vocab, prompt.p, (int32_t)prompt.n, (llama_token *)r->toks, (int32_t)sctx, false, true);
  free(prompt.p);
  if (n <= 0 || (uint32_t)n + 8 >= sctx) { jfree(body); free(r->toks); free(r); http_error(fd, 400, "prompt too long for the session context"); return; }
  r->ntok = (uint32_t)n;
  const double mt = jnum(body, "max_completion_tokens", jnum(body, "max_tokens", 4096));
  r->max_tokens = mt < 1 ? 1 : (uint32_t)mt;
  r->temp = (float)jnum(body, "temperature", 0.7); r->min_p = (float)jnum(body, "min_p", 0.05);
  const jv *sd = jget(body, "seed");
  r->rng = sd && sd->t == J_NUM ? (uint64_t)sd->n * 2654435761ull + 88172645463325252ull : ((uint64_t)time(NULL) ^ (uint64_t)(uintptr_t)r) * 2654435761ull + 1;
  if (!r->rng) r->rng = 1;
  r->stream = jnum(body, "stream", 0) != 0;
  jfree(body);
  r->t0 = now();
  pthread_cond_init(&r->cv, NULL);
  char id[48]; snprintf(id, sizeof id, "chatcmpl-%016llx", (unsigned long long)xs64(&r->rng));
  const long created = (long)time(NULL);
  pthread_mutex_lock(&S_mu);
  if (S_qtail) S_qtail->next = r; else S_queue = r;
  S_qtail = r;
  pthread_cond_signal(&S_ecv);
  int fail = 0;
  if (r->stream) {
    static const char *hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    pthread_mutex_unlock(&S_mu);
    fail = send_all(fd, hdr, strlen(hdr));
    pthread_mutex_lock(&S_mu);
    size_t st = 0, sx = 0; int first = 1;
    for (;;) {
      while (!r->done && utf8_complete(r->think.p ? r->think.p : "", r->think.n) == st && utf8_complete(r->text.p ? r->text.p : "", r->text.n) == sx)
        pthread_cond_wait(&r->cv, &S_mu);
      const size_t et = utf8_complete(r->think.p ? r->think.p : "", r->think.n), ex = utf8_complete(r->text.p ? r->text.p : "", r->text.n);
      sbuf c = {0};
      if (et > st || ex > sx || first) {
        sb_fmt(&c, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"inkling-2-mini\",\"choices\":[{\"index\":0,\"delta\":{", id, created);
        int comma = 0;
        if (first) { sb_str(&c, "\"role\":\"assistant\""); comma = 1; first = 0; }
        if (et > st) { if (comma) sb_str(&c, ","); sb_str(&c, "\"reasoning_content\":\""); sb_jesc(&c, r->think.p + st, et - st); sb_str(&c, "\""); comma = 1; }
        if (ex > sx) { if (comma) sb_str(&c, ","); sb_str(&c, "\"content\":\""); sb_jesc(&c, r->text.p + sx, ex - sx); sb_str(&c, "\""); }
        sb_str(&c, "},\"finish_reason\":null}]}\n\n");
        st = et; sx = ex;
      }
      const int done = r->done;
      if (done) sb_fmt(&c, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"inkling-2-mini\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                          "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u}}\n\ndata: [DONE]\n\n",
                       id, created, r->finish == 1 ? "stop" : "length", r->ntok, r->ngen, r->ntok + r->ngen);
      pthread_mutex_unlock(&S_mu);
      if (!fail && c.n) fail = send_all(fd, c.p, c.n);
      free(c.p);
      pthread_mutex_lock(&S_mu);
      if (done) break;
    }
  } else {
    while (!r->done) pthread_cond_wait(&r->cv, &S_mu);
  }
  pthread_mutex_unlock(&S_mu);
  const double t1 = now();
  if (!r->stream) {
    sbuf b = {0};
    sb_fmt(&b, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"inkling-2-mini\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"", id, created);
    if (r->text.n) sb_jesc(&b, r->text.p, r->text.n);
    sb_str(&b, "\"");
    if (r->think.n) { sb_str(&b, ",\"reasoning_content\":\""); sb_jesc(&b, r->think.p, r->think.n); sb_str(&b, "\""); }
    sb_fmt(&b, "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,\"prompt_tokens_details\":{\"cached_tokens\":%u}},"
               "\"timings\":{\"prompt_ms\":%.1f,\"predicted_ms\":%.1f,\"predicted_per_second\":%.2f}}",
           r->finish == 1 ? "stop" : "length", r->ntok, r->ngen, r->ntok + r->ngen, r->reused,
           (r->t_prefill - r->t0) * 1e3, (t1 - r->t_prefill) * 1e3, r->ngen / (t1 - r->t_prefill + 1e-9));
    http_reply(fd, 200, "application/json", b.p); free(b.p);
  }
  fprintf(stderr, "[serve] prompt %u tok (%u reused, %.0f ms), %u generated, %.1f tok/s, finish %s\n", r->ntok, r->reused,
          (r->t_prefill - r->t0) * 1e3, r->ngen, r->ngen / (t1 - r->t_prefill + 1e-9), r->finish == 1 ? "stop" : "length");
  pthread_cond_destroy(&r->cv);
  free(r->toks); free(r->think.p); free(r->text.p); free(r);
}

static void *conn_thread(void *arg) {
  const int fd = (int)(intptr_t)arg;
  sbuf in = {0}; char buf[65536];
  size_t hdr_end = 0, clen = 0;
  for (;;) {   // read headers + body
    const ssize_t k = recv(fd, buf, sizeof buf, 0);
    if (k <= 0) { close(fd); free(in.p); return NULL; }
    sb_add(&in, buf, (size_t)k);
    if (!hdr_end) {
      char *e = strstr(in.p, "\r\n\r\n");
      if (!e) { if (in.n > (1u << 20)) { close(fd); free(in.p); return NULL; } continue; }
      hdr_end = (size_t)(e - in.p) + 4;
      for (char *l = in.p; l < e; l = strstr(l, "\r\n") + 2) {
        if (!strncasecmp(l, "Content-Length:", 15)) clen = (size_t)strtoul(l + 15, NULL, 10);
        if (!strstr(l, "\r\n")) break;
      }
      if (clen > (64u << 20)) { http_error(fd, 400, "body too large"); close(fd); free(in.p); return NULL; }
    }
    if (in.n >= hdr_end + clen) break;
  }
  char method[8] = {0}, path[256] = {0};
  sscanf(in.p, "%7s %255s", method, path);
  char *qm = strchr(path, '?'); if (qm) *qm = 0;
  if (!strcmp(method, "OPTIONS")) {
    static const char *r = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                           "Access-Control-Allow-Headers: *\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    send_all(fd, r, strlen(r));
  } else if (!strcmp(method, "GET") && (!strcmp(path, "/health") || !strcmp(path, "/v1/health"))) {
    char b[256];
    pthread_mutex_lock(&S_mu);
    uint32_t na = 0, nq = 0; for (uint32_t i = 0; i < S_nsess; i++) if (S_act[i] || S_pre[i]) na++;
    for (req *r = S_queue; r; r = r->next) nq++;
    snprintf(b, sizeof b, "{\"status\":\"ok\",\"sessions\":%u,\"active\":%u,\"queued\":%u,\"served\":%llu,\"generated_tokens\":%llu}",
             S_nsess, na, nq, (unsigned long long)S_served, (unsigned long long)S_gen_tokens);
    pthread_mutex_unlock(&S_mu);
    http_reply(fd, 200, "application/json", b);
  } else if (!strcmp(method, "GET") && !strcmp(path, "/v1/models")) {
    http_reply(fd, 200, "application/json", "{\"object\":\"list\",\"data\":[{\"id\":\"inkling-2-mini\",\"object\":\"model\",\"owned_by\":\"halo\"}]}");
  } else if (!strcmp(method, "POST") && (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/chat/completions"))) {
    handle_chat(fd, in.p + hdr_end);
  } else http_error(fd, 404, "not found");
  close(fd); free(in.p);
  return NULL;
}

static void serve(int argc, char **argv) {
  int port = 8080; const char *host = "127.0.0.1";
  for (int i = 0; i < argc; i++) {
    if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
  }
  sess_alloc(S_nsess); ms_alloc(S_nsess);
  S_pc = calloc(S_nsess, sizeof *S_pc);
  for (uint32_t i = 0; i < S_nsess; i++) { S_pc[i].toks = malloc((size_t)sctx * 4); S_pc[i].snap = malloc(SNAP_BYTES); }
  hd_buf b; if (hd_alloc(dev, (size_t)S_nsess * (4 + 4 + CMAX * 8) + 4096, HD_MEM_UNCACHED, &b)) DIE("serve buffers");
  M_delta = b.ptr; M_ccnt = (uint32_t *)(M_delta + S_nsess); M_cidx = M_ccnt + S_nsess; M_cval = (float *)(M_cidx + (size_t)S_nsess * CMAX);
  signal(SIGPIPE, SIG_IGN);
  const int ls = socket(AF_INET, SOCK_STREAM, 0);
  const int one = 1; setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  struct sockaddr_in sa = { .sin_family = AF_INET, .sin_port = htons((uint16_t)port) };
  if (inet_pton(AF_INET, host, &sa.sin_addr) != 1) DIE("bad --host %s", host);
  if (bind(ls, (struct sockaddr *)&sa, sizeof sa) || listen(ls, 256)) DIE("bind %s:%d: %s", host, port, strerror(errno));
  pthread_t et; pthread_create(&et, NULL, engine_thread, NULL);
  fprintf(stderr, "halo ink serve: http://%s:%d/v1/chat/completions — %u sessions x %u tokens\n", host, port, S_nsess, sctx);
  for (;;) {
    const int fd = accept(ls, NULL, NULL);
    if (fd < 0) continue;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    pthread_t t; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    pthread_create(&t, &at, conn_thread, (void *)(intptr_t)fd);
    pthread_attr_destroy(&at);
  }
}
