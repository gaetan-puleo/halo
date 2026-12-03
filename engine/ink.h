// Inkling-2-Mini (inkling2_loop) hard-wired dimensions. Shared by host (ink.c) and device (ink.hip).
#pragma once

#define INK_D        2304u      // n_embd
#define INK_NH       24u        // query heads
#define INK_NKV      8u         // kv heads
#define INK_HD       128u       // head dim
#define INK_QD       (INK_NH * INK_HD)    // 3072
#define INK_KVD      (INK_NKV * INK_HD)   // 1024
#define INK_NE       128u       // experts
#define INK_TOPK     8u
#define INK_FF       1152u      // expert ffn
#define INK_V        201024u    // padded vocab (embedding / lm_head rows)
#define INK_VU       200058u    // real vocab
#define INK_NPHYS    24u        // stored layers
#define INK_LS       6u         // loop core [LS, LE)
#define INK_LE       18u
#define INK_NPASS    3u
#define INK_NCORE    (INK_LE - INK_LS)                         // 12
#define INK_NSLOT    (INK_NPHYS + (INK_NPASS - 1) * INK_NCORE)  // 48 cache slots / layer visits
#define INK_RANK     64u        // loop controller rank
#define INK_NREL     16u        // relative-position features per head
#define INK_EXT      1024u      // relative extent (full) == sliding window (swa)
#define INK_SWA      1024u
#define INK_NCONV    4u
#define INK_BLK      6u         // attention-residual block size
#define INK_EPS      1e-6f
#define INK_QK_CLIP  22.627416610717773f
#define INK_REL_CLIP 8.0f
#define INK_LOGSF    8192.0f
#define INK_LOGA     0.10000000149011612f
#define INK_SOFTCAP  30.0f
#define INK_SITU_B   4.0f
#define INK_SITU_LB  25.0f
#define INK_EWS      8.0f       // expert weights scale
#define INK_MAXCTX   32768u
#define INK_ATTN_LDS 8192u      // keys whose scores fit in the LDS of the decode attention; above, a global score buffer

// conv state channel offsets (per slot): K | V | attn out | ffn out, 3 past inputs each
#define INK_CS_K     0u
#define INK_CS_V     INK_KVD
#define INK_CS_A     (2u * INK_KVD)
#define INK_CS_F     (2u * INK_KVD + INK_D)
#define INK_CS_N     (2u * INK_KVD + 2u * INK_D)   // 6656 channels

// NVFP4: 64 values per 36-byte block (4 UE4M3 sub-block scales + 32 bytes of E2M1 nibbles)
#define INK_NVB      36u

static inline int ink_is_swa(unsigned l) { return (l % 6u) != 5u; }   // full attention at 5, 11, 17, 23
