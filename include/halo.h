// halo — bare-metal compute runtime for AMD Strix Halo (gfx1151) only.
// Talks to /dev/kfd directly: user-mode PM4 compute queue, unified memory, no HIP/ROCr/HSA.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hd_dev   hd_dev;
typedef struct hd_queue hd_queue;
typedef struct hd_code  hd_code;

typedef struct {
  void    *ptr;     // CPU address == GPU address (single unified VA)
  size_t   size;
  uint64_t handle;  // KFD handle
  int      owned;   // 1 if halo mapped the CPU side and must unmap it
} hd_buf;

typedef struct {
  uint64_t pgm;        // entry address
  uint32_t rsrc1, rsrc2, rsrc3;
  uint32_t lds;        // static group segment bytes
  uint32_t kernarg_size;
  uint16_t kcp;        // kernel_code_properties
  char     name[64];
} hd_kernel;

enum {
  HD_MEM_CACHED   = 0,  // GTT, GPU-cached (default for weights / activations)
  HD_MEM_UNCACHED = 1,  // GTT, coherent+uncached (signals, rings, CPU<->GPU mailboxes)
  HD_MEM_VRAM     = 2,  // the BIOS carve-out (1 GiB here), CPU-visible: physically contiguous chunks, fewer TLB misses
};

// ---- device ------------------------------------------------------------
hd_dev *hd_open(void);                       // aborts if the GPU is not gfx1151
void    hd_close(hd_dev *d);

// ---- memory (one VA space shared by CPU and GPU) -------------------------
int  hd_alloc(hd_dev *d, size_t size, int kind, hd_buf *out);
// Make existing process memory (malloc, anonymous or file mmap) GPU-visible, zero copy.
int  hd_register(hd_dev *d, void *ptr, size_t size, hd_buf *out);
void hd_free(hd_dev *d, hd_buf *b);

// ---- code objects --------------------------------------------------------
hd_code *hd_load(hd_dev *d, const char *path);
int      hd_kernel_get(hd_code *c, const char *name, hd_kernel *out);
void     hd_probe(hd_queue *q, const hd_kernel *touch, const hd_buf *bufs, int n);   // first-touch all pages, re-exec on a fault
void     hd_reexec(void);
const hd_buf *hd_code_mem(const hd_code *c);                                  // the GPU memory of a code object                                                       // restart the process (bounded, HALO_REEXEC)
int      hd_export(hd_dev *d, const hd_buf *b);                       // dma-buf fd of a buffer (share with another process)
int      hd_import(hd_dev *d, int fd, size_t size, hd_buf *out);      // map a dma-buf exported by another process

// ---- queue / command stream --------------------------------------------
hd_queue *hd_queue_create(hd_dev *d);
void      hd_queue_destroy(hd_queue *q);

// Record into the queue's pending stream (nothing reaches the GPU until hd_submit).
// args: explicit kernel arguments (copied). grid = workgroups count, block = threads per group.
void hd_dispatch(hd_queue *q, const hd_kernel *k, const void *args, uint32_t args_size,
                 uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz);
void hd_barrier(hd_queue *q);                // later dispatches see earlier writes
void hd_timestamp(hd_queue *q, uint64_t *slot); // slot must be in HD_MEM_UNCACHED memory

uint64_t hd_submit(hd_queue *q);             // returns fence value
void     hd_wait(hd_queue *q, uint64_t fence);
void     hd_finish(hd_queue *q);             // submit + wait

// ---- recorded streams (replay a whole forward pass with one ring write) ---
typedef struct hd_graph hd_graph;
hd_graph *hd_graph_begin(hd_queue *q);       // subsequent dispatch/barrier calls go to the graph
void      hd_graph_end(hd_queue *q);
void      hd_graph_launch(hd_queue *q, hd_graph *g); // adds one IB packet to the pending stream
void      hd_graph_destroy(hd_dev *d, hd_graph *g);

double hd_gpu_ticks_per_us(void);            // GPU timestamp clock

#ifdef __cplusplus
}
#endif
