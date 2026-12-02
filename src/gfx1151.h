// gfx1151 (Strix Halo, GC 11.5.1) — hardware constants. Nothing else is supported.
#pragma once
#include <stdint.h>

#define GFX1151_TARGET_VERSION 110501u
#define GFX1151_CU             40u
#define GFX1151_LDS_BYTES      65536u

// ---- PM4 type-3 packets -------------------------------------------------
#define PKT3(op, n) ((3u << 30) | (((op) & 0xffu) << 8) | (((uint32_t)(n) & 0x3fffu) << 16))
#define PKT3_NOP              0x10
#define PKT3_DISPATCH_DIRECT  0x15
#define PKT3_WRITE_DATA       0x37
#define PKT3_WAIT_REG_MEM     0x3c
#define PKT3_INDIRECT_BUFFER  0x3f
#define PKT3_EVENT_WRITE      0x46
#define PKT3_RELEASE_MEM      0x49
#define PKT3_ACQUIRE_MEM      0x58
#define PKT3_SET_SH_REG       0x76
#define SH_REG_BASE           0x2c00u

#define IB_VALID              (1u << 23)

// ---- compute SH registers (dword addresses) -----------------------------
#define R_COMPUTE_DISPATCH_INITIATOR 0x2e00u
#define R_COMPUTE_START_X            0x2e04u  // START_XYZ, NUM_THREAD_XYZ, PIPELINESTAT, PERFCOUNT
#define R_COMPUTE_PGM_LO             0x2e0cu  // PGM_LO, PGM_HI
#define R_COMPUTE_PGM_RSRC1          0x2e12u  // RSRC1, RSRC2
#define R_COMPUTE_RESOURCE_LIMITS    0x2e15u
#define R_COMPUTE_RESTART_X          0x2e1bu
#define R_COMPUTE_PGM_RSRC3          0x2e28u
#define R_COMPUTE_USER_DATA_0        0x2e40u

#define DISPATCH_INIT_W32 ((1u << 0) /*compute_shader_en*/ | (1u << 2) /*force_start_at_000*/ | (1u << 15) /*cs_w32_en*/)
#define RSRC1_PRIV        (1u << 20)   // required for CWSR on gfx11

// ---- events / cache control --------------------------------------------
#define EV_CS_PARTIAL_FLUSH        7u
#define EV_CACHE_FLUSH_AND_INV_TS  20u
#define EV_INDEX_PARTIAL_FLUSH     4u
#define EV_INDEX_END_OF_PIPE       5u

#define RM_EVENT_TYPE(x)  ((uint32_t)(x) << 0)
#define RM_EVENT_INDEX(x) ((uint32_t)(x) << 8)
#define RM_GCR_GLM_WB     (1u << 12)
#define RM_GCR_GLM_INV    (1u << 13)
#define RM_GCR_GLV_INV    (1u << 14)
#define RM_GCR_GL1_INV    (1u << 15)
#define RM_GCR_GL2_INV    (1u << 20)
#define RM_GCR_GL2_WB     (1u << 21)
#define RM_GCR_SEQ        (1u << 22)
#define RM_DATA_SEL(x)    ((uint32_t)(x) << 29)  // 1=32b 2=64b 3=gpu clock
#define RM_INT_SEL(x)     ((uint32_t)(x) << 24)
#define RM_DATA_64        2u
#define RM_DATA_CLOCK     3u

#define AM_GLI_INV (1u << 0)
#define AM_GLM_WB  (1u << 4)
#define AM_GLM_INV (1u << 5)
#define AM_GLK_WB  (1u << 6)
#define AM_GLK_INV (1u << 7)
#define AM_GLV_INV (1u << 8)
#define AM_GL1_INV (1u << 9)
#define AM_GL2_INV (1u << 14)
#define AM_GL2_WB  (1u << 15)

#define WRM_FUNC_GEQ  5u
#define WRM_MEM_SPACE (1u << 4)

// ---- kernel descriptor (AMDHSA, 64 bytes) -------------------------------
typedef struct {
  uint32_t group_segment_fixed_size;
  uint32_t private_segment_fixed_size;
  uint32_t kernarg_size;
  uint8_t  reserved0[4];
  int64_t  kernel_code_entry_byte_offset;
  uint8_t  reserved1[20];
  uint32_t compute_pgm_rsrc3;
  uint32_t compute_pgm_rsrc1;
  uint32_t compute_pgm_rsrc2;
  uint16_t kernel_code_properties;
  uint16_t kernarg_preload;
  uint8_t  reserved3[4];
} kd_t;
_Static_assert(sizeof(kd_t) == 64, "kernel descriptor");

#define KCP_PRIVATE_SEGMENT_BUFFER (1u << 0)
#define KCP_DISPATCH_PTR           (1u << 1)
#define KCP_QUEUE_PTR              (1u << 2)
#define KCP_KERNARG_SEGMENT_PTR    (1u << 3)
#define KCP_DISPATCH_ID            (1u << 4)
#define KCP_FLAT_SCRATCH_INIT      (1u << 5)
#define KCP_PRIVATE_SEGMENT_SIZE   (1u << 6)
#define KCP_WAVE32                 (1u << 10)
#define KCP_DYNAMIC_STACK          (1u << 11)
