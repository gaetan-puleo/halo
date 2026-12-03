// Reference: llama.cpp greedy decoding for the same token ids, to validate the halo engine.
//   ref <model.gguf> <n_gen> "<prompt text>"      -> prints prompt token ids, generated ids, top-5 of last logits
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void top5(const float *l, int n) {
  std::vector<int> idx(n);
  for (int i = 0; i < n; i++) idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return l[a] > l[b]; });
  printf("top5:");
  for (int i = 0; i < 5; i++) printf(" %d:%.4f", idx[i], l[idx[i]]);
  printf("\n");
}

#include <string>
// one greedy run: prompt (batched, or one token at a time when seq), n_gen tokens -> file `out` (prompt/tokens/top5/text +
// margins of every step)
static void run(llama_context *ctx, const llama_vocab *vocab, const std::vector<llama_token> &toks, int n_gen, bool seq, FILE *o) {
  llama_memory_clear(llama_get_memory(ctx), true);
  fprintf(o, "prompt:");
  for (auto t : toks) fprintf(o, " %d", t);
  fprintf(o, "\n");
  std::vector<llama_token> tk = toks;
  if (seq) { for (size_t i = 0; i < tk.size(); i++) { llama_batch b1 = llama_batch_get_one(&tk[i], 1); if (llama_decode(ctx, b1)) { fprintf(stderr, "decode failed\n"); exit(1); } } }
  else { llama_batch b = llama_batch_get_one(tk.data(), (int)tk.size()); if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); exit(1); } }
  const int nv = llama_vocab_n_tokens(vocab);
  std::vector<llama_token> out; std::string mg;
  const float *last = nullptr;
  for (int i = 0; i < n_gen; i++) {
    const float *l = llama_get_logits_ith(ctx, -1);
    last = l;
    llama_token t = (llama_token)(std::max_element(l, l + nv) - l);
    out.push_back(t);
    int b2 = t == 0 ? 1 : 0;
    for (int j = 0; j < nv; j++) if (j != t && l[j] > l[b2]) b2 = j;
    char line[160]; snprintf(line, sizeof line, "step %d: %d %.4f | %d %.4f | margin %.4f\n", i, t, l[t], b2, l[b2], l[t] - l[b2]); mg += line;
    if (i + 1 == n_gen) break;
    llama_batch bb = llama_batch_get_one(&out.back(), 1);
    if (llama_decode(ctx, bb)) { fprintf(stderr, "decode failed\n"); exit(1); }
  }
  fprintf(o, "tokens:");
  for (auto t : out) fprintf(o, " %d", t);
  fprintf(o, "\n");
  std::vector<int> idx(nv); for (int i = 0; i < nv; i++) idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return last[a] > last[b]; });
  fprintf(o, "top5:"); for (int i = 0; i < 5; i++) fprintf(o, " %d:%.4f", idx[i], last[idx[i]]); fprintf(o, "\n");
  std::string text;
  for (auto t : out) { char buf[256]; int k = llama_token_to_piece(vocab, t, buf, sizeof buf, 0, true); text.append(buf, k > 0 ? k : 0); }
  fprintf(o, "text: %s\n%s", text.c_str(), mg.c_str());
}

int main(int argc, char **argv) {
  if (getenv("REF_BATCHFILE")) {   // ref model.gguf: prompts from the file, blocks "@@@ <out file> <n_gen> <seq 0|1>" + text
    llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    const llama_vocab *vocab = llama_model_get_vocab(model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = getenv("REF_CTX") ? atoi(getenv("REF_CTX")) : 8192; cp.n_batch = cp.n_ctx; cp.n_ubatch = 512;
    llama_context *ctx = llama_init_from_model(model, cp);
    FILE *f = fopen(getenv("REF_BATCHFILE"), "r");
    std::string all; char buf[65536]; size_t k; while ((k = fread(buf, 1, sizeof buf, f)) > 0) all.append(buf, k);
    size_t p = 0;
    while ((p = all.find("@@@ ", p)) != std::string::npos) {
      const size_t e = all.find('\n', p); const size_t nx = all.find("\n@@@ ", e);
      char name[512]; int ng = 0, seq = 0;
      sscanf(all.c_str() + p + 4, "%511s %d %d", name, &ng, &seq);
      std::string text = all.substr(e + 1, (nx == std::string::npos ? all.size() : nx) - e - 1);
      std::vector<llama_token> toks(cp.n_ctx);
      int n = llama_tokenize(vocab, text.c_str(), (int)text.size(), toks.data(), (int)toks.size(), false, true);
      toks.resize(n > 0 ? n : 0);
      FILE *o = fopen(name, "w");
      auto t0 = std::chrono::steady_clock::now();
      run(ctx, vocab, toks, ng, seq != 0, o);
      fclose(o);
      fprintf(stderr, "%s: %d prompt tokens, %d generated, %.1f s\n", name, n, ng, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      p = nx == std::string::npos ? all.size() : nx + 1;
    }
    return 0;
  }
  if (argc < 4) { fprintf(stderr, "usage: ref model.gguf n_gen prompt\n"); return 1; }
  const int n_gen = atoi(argv[2]);
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = 99;
  llama_model *model = llama_model_load_from_file(argv[1], mp);
  const llama_vocab *vocab = llama_model_get_vocab(model);
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = getenv("REF_CTX") ? atoi(getenv("REF_CTX")) : 4096; cp.n_batch = cp.n_ctx; cp.n_ubatch = 512;
  llama_context *ctx = llama_init_from_model(model, cp);

  std::vector<llama_token> toks(cp.n_ctx);
  if (getenv("REF_TOKENS")) {   // argv[3..] are token ids
    toks.clear();
    for (int i = 3; i < argc; i++) toks.push_back(atoi(argv[i]));
  } else {
    int n = llama_tokenize(vocab, argv[3], (int)strlen(argv[3]), toks.data(), (int)toks.size(), false, true);
    toks.resize(n);
  }
  printf("prompt:");
  for (auto t : toks) printf(" %d", t);
  printf("\n");

  if (getenv("REF_SEQ")) {   // prompt one token at a time (decode kernels only)
    for (size_t i = 0; i < toks.size(); i++) {
      llama_batch b1 = llama_batch_get_one(&toks[i], 1);
      if (llama_decode(ctx, b1)) { fprintf(stderr, "decode failed\n"); return 1; }
    }
  } else {
    llama_batch b = llama_batch_get_one(toks.data(), (int)toks.size());
    if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
  }
  const int nv = llama_vocab_n_tokens(vocab);
  std::vector<llama_token> out;
  const float *last = nullptr;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < n_gen; i++) {
    const float *l = llama_get_logits_ith(ctx, -1);
    last = l;
    llama_token t = (llama_token)(std::max_element(l, l + nv) - l);
    out.push_back(t);
    if (getenv("REF_MARGINS")) {
      int b2 = t == 0 ? 1 : 0;
      for (int j = 0; j < nv; j++) if (j != t && l[j] > l[b2]) b2 = j;
      fprintf(stderr, "step %d: %d %.4f | %d %.4f | margin %.4f\n", i, t, l[t], b2, l[b2], l[t] - l[b2]);
    }
    if (i + 1 == n_gen) break;
    llama_batch bb = llama_batch_get_one(&out.back(), 1);
    if (llama_decode(ctx, bb)) { fprintf(stderr, "decode failed\n"); return 1; }
  }
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("tokens:");
  for (auto t : out) printf(" %d", t);
  printf("\n");
  top5(last, nv);
  std::string text;
  for (auto t : out) { char buf[256]; int k = llama_token_to_piece(vocab, t, buf, sizeof buf, 0, true); text.append(buf, k > 0 ? k : 0); }
  printf("text: %s\n", text.c_str());
  printf("ref gen: %.1f tok/s\n", (n_gen - 1) / s);
  return 0;
}
