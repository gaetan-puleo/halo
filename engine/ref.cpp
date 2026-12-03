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

int main(int argc, char **argv) {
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
