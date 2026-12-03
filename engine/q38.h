// Qwen3.8-Flash-Next (qwen4exp, UD-Q4_K_XL) hard-wired dimensions. Shared by host (q38.c) and device (q38.hip).
#pragma once

#define Q38_D       2560u       // n_embd
#define Q38_HC      4u          // hyper-connection streams
#define Q38_HCD     10240u      // HC * D
#define Q38_HCR     320u        // hyper-connection low rank
#define Q38_NL      48u
#define Q38_V       248320u     // vocab (token_embd / output rows)
#define Q38_EPS     1e-6f

// gated delta net (36 layers)
#define Q38_GKH     16u         // q / k heads
#define Q38_GVH     48u         // v heads (v head h reads q / k head h % 16)
#define Q38_GHD     128u
#define Q38_GQKV    10240u      // conv channels: q 2048 | k 2048 | v 6144
#define Q38_GZ      6144u

// full attention (12 layers: il % 4 == 3)
#define Q38_AH      24u
#define Q38_AKV     2u
#define Q38_AHD     256u
#define Q38_AQF     12288u      // per head: 256 q | 256 gate
#define Q38_AROT    64u         // rotary dims (neox pairing)
#define Q38_THETA   10000000.0f

// MoE
#define Q38_NE      512u
#define Q38_TOPK    10u
#define Q38_FF      640u        // expert and shared expert width

// per-layer n-gram embeddings (layer 1)
#define Q38_PLE_L   1u
#define Q38_PLE_NH  16u
#define Q38_PLE_HD  160u
#define Q38_PLE_HIST 9u         // (conv kernel 4 - 1) * dilation 3

// QSA (full-attention layers): an indexer scores blocks of 4 cells; a token at position p attends to the cells of the
// top 512 visible blocks plus the (p + 1) % 4 cells of its incomplete block. Up to p = 2050 every block is selected
// (dense attention); beyond, at most Q38_SEL cells.
#define Q38_IDXH    4u          // indexer heads
#define Q38_IDXD    128u        // indexer head size
#define Q38_KP      4u          // cells per block
#define Q38_TOPP    512u        // selected blocks
#define Q38_SEL     2051u       // max attended cells (512 * 4 + 3)
#define Q38_MAXCTX  32768u      // single-sequence context (KV + indexer caches)

static inline int q38_is_attn(unsigned l) { return (l % 4u) == 3u; }
