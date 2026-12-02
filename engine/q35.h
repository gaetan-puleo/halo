// Qwen3.5-0.8B (arch "qwen35") — hard-wired dimensions shared by host and device code.
#pragma once

#define Q35_D        1024u      // hidden
#define Q35_FF       3584u      // ffn
#define Q35_NL       24u        // trunk layers (layer 24 = MTP, unused for now)
#define Q35_V        248320u    // vocab
#define Q35_EPS      1e-6f

// gated delta net (linear attention) layers
#define Q35_GH       16u        // heads (k heads == v heads)
#define Q35_GHD      128u       // head dim (k and v)
#define Q35_GKD      2048u      // key dim  = 16*128
#define Q35_GQKV     6144u      // q|k|v conv channels
#define Q35_GZ       2048u      // z gate
#define Q35_GIN      8224u      // fused input projection rows: qkv 6144 | z 2048 | beta 16 | alpha 16

// full attention layers (every 4th: 3,7,...,23)
#define Q35_AQ       8u
#define Q35_AKV      2u
#define Q35_AHD      256u
#define Q35_AROT     64u        // rotary dims (neox pairing)
#define Q35_THETA    10000000.0f
#define Q35_AIN      5120u      // fused rows: q+gate 4096 (per head: 256 q, 256 gate) | k 512 | v 512

#define Q35_MAXCTX   8192u      // v1 attention keeps scores in LDS

// per-step control block shared CPU <-> GPU (lives in uncached memory)
typedef struct {
  unsigned token;      // token being processed at `pos`
  unsigned pos;        // position of `token`
  unsigned n_prompt;   // tokens [0, n_prompt) are forced from prompt[]
  unsigned n_done;     // number of generated tokens written to out[]
  float    temp;       // 0 = greedy
  float    min_p;      // keep tokens with p >= min_p * p_max
  unsigned seed;
  unsigned amax;       // argmax of last logits (GPU scratch)
  float    lmax;       // max logit (GPU scratch)
  unsigned pad_[3];
  unsigned prompt[Q35_MAXCTX];
  unsigned out[Q35_MAXCTX];
} q35_step;

static inline int q35_is_attn(unsigned l) { return (l & 3u) == 3u; }
