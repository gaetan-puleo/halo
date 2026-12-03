// Direct access to the Strix Halo NPU (XDNA 2) through the amdxdna accel driver: no XRT, DRM ioctls only.
// Load a configuration (PDI) and an instruction stream built by aiecc, run it on an input and an output buffer.
// See docs/NPU.md. Needs the IOMMU (no amd_iommu=off).
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <time.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <emmintrin.h>
#include <drm/amdxdna_accel.h>

#define DIE(...) do { fprintf(stderr, "npu: " __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)
typedef struct { uint32_t handle; void *ptr; uint64_t addr; size_t size; } bo;
static int npu_fd; static void *heap_va; static uint64_t heap_addr;
static uint32_t npu_ctx; static bo npu_ins, npu_cmd; static size_t npu_nins;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static bo bo_create(uint32_t type, size_t size) {
  size = (size + 4095) & ~(size_t)4095;
  struct amdxdna_drm_create_bo c = { .size = size, .type = type };
  if (ioctl(npu_fd, DRM_IOCTL_AMDXDNA_CREATE_BO, &c)) DIE("create bo type %u size %zu: %s", type, size, strerror(errno));
  struct amdxdna_drm_get_bo_info i = { .handle = c.handle };
  if (ioctl(npu_fd, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &i)) DIE("bo info: %s", strerror(errno));
  bo b = { c.handle, NULL, i.xdna_addr, size };
  if (type == AMDXDNA_BO_DEV) b.ptr = i.vaddr ? (void *)(uintptr_t)i.vaddr : (uint8_t *)heap_va + (i.xdna_addr - heap_addr);
  else {
    void *want = NULL; int fl = MAP_SHARED;
    if (type == AMDXDNA_BO_DEV_HEAP) {   // the heap must sit at an address aligned on its size, else the context is refused
      uint8_t *r = mmap(NULL, 2 * size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
      if (r == MAP_FAILED) DIE("reserve heap va");
      want = (void *)(((uintptr_t)r + size - 1) & ~(uintptr_t)(size - 1)); fl |= MAP_FIXED;
    }
    b.ptr = mmap(want, size, PROT_READ | PROT_WRITE, fl, npu_fd, (off_t)i.map_offset);
    if (b.ptr == MAP_FAILED) DIE("mmap bo type %u: %s", type, strerror(errno));
    if (ioctl(npu_fd, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &i)) DIE("bo info: %s", strerror(errno));   // the device address exists once mapped
    b.addr = i.xdna_addr;
  }
  return b;
}
// The NPU's DMA does not see the CPU caches: a line the CPU still holds is neither read by the device (input) nor
// replaced by what the device writes (output, later overwritten by the stale line). Flush before every run.
// NPU_NOFLUSH=1 shows the failure.
static void bo_flush(const bo *b) {
  if (getenv("NPU_NOFLUSH")) return;
  for (size_t i = 0; i < b->size; i += 64) _mm_clflush((const char *)b->ptr + i);
  _mm_sfence();
}
static void *slurp(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb"); if (!f) DIE("open %s", p);
  fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); rewind(f);
  void *d = malloc(*n); if (fread(d, 1, *n, f) != *n) DIE("read %s", p); fclose(f); return d;
}
// device heap, hardware context, PDI as the compute unit, instruction stream (left unpatched: the firmware applies
// its address patches from the register map of the command)
static void npu_open(const char *pdi_path, const char *insts_path) {
  size_t npdi; uint8_t *pdi = slurp(pdi_path, &npdi); uint32_t *ins = slurp(insts_path, &npu_nins);
  npu_fd = open("/dev/accel/accel0", O_RDWR | O_CLOEXEC);
  if (npu_fd < 0) DIE("open /dev/accel/accel0: %s", strerror(errno));
  bo heap = bo_create(AMDXDNA_BO_DEV_HEAP, (size_t)64 << 20);
  heap_va = heap.ptr; heap_addr = heap.addr;
  struct amdxdna_qos_info qos = { .priority = AMDXDNA_QOS_NORMAL_PRIORITY };
  struct amdxdna_drm_create_hwctx h = { .qos_p = (uint64_t)(uintptr_t)&qos, .max_opc = 2048, .num_tiles = 32 };
  if (ioctl(npu_fd, DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &h)) DIE("create hwctx: %s", strerror(errno));
  npu_ctx = h.handle;
  bo bpdi = bo_create(AMDXDNA_BO_DEV, npdi); memcpy(bpdi.ptr, pdi, npdi);
  struct { struct amdxdna_hwctx_param_config_cu c; struct amdxdna_cu_config cu; } cc = { { .num_cus = 1 }, { .cu_bo = bpdi.handle, .cu_func = 0 } };
  struct amdxdna_drm_config_hwctx cfg = { .handle = h.handle, .param_type = DRM_AMDXDNA_HWCTX_CONFIG_CU, .param_val = (uint64_t)(uintptr_t)&cc, .param_val_size = sizeof cc };
  if (ioctl(npu_fd, DRM_IOCTL_AMDXDNA_CONFIG_HWCTX, &cfg)) DIE("config cu: %s", strerror(errno));
  npu_ins = bo_create(AMDXDNA_BO_DEV, npu_nins); memcpy(npu_ins.ptr, ins, npu_nins);
  npu_cmd = bo_create(AMDXDNA_BO_CMD, 4096);
  free(pdi); free(ins);
}
// data buffer: its device address is its process address (the device reaches the process memory through its PASID)
static bo npu_buf(size_t bytes) { return bo_create(AMDXDNA_BO_SHARE, bytes); }
// one run (ERT_START_CU, register map {3 = transaction, 0, stream address, words, buffer addresses}); seconds until
// the completion flag
static double npu_run(const bo *in, const bo *out) {
  uint32_t *cmd = npu_cmd.ptr;
  const uint32_t pay[] = { 3, 0, (uint32_t)npu_ins.addr, (uint32_t)(npu_ins.addr >> 32), (uint32_t)(npu_nins / 4),
                           (uint32_t)in->addr, (uint32_t)(in->addr >> 32), (uint32_t)out->addr, (uint32_t)(out->addr >> 32) };
  const uint32_t count = 1 + sizeof pay / 4;
  uint32_t hd[] = { npu_ins.handle, in->handle, out->handle };
  bo_flush(in); bo_flush(out);
  cmd[1] = 1; memcpy(cmd + 2, pay, sizeof pay);   // CU mask, payload
  cmd[0] = 1u /* state NEW */ | (count << 12) | (0u /* ERT_START_CU */ << 23);
  struct amdxdna_drm_exec_cmd x = { .hwctx = npu_ctx, .type = AMDXDNA_CMD_SUBMIT_EXEC_BUF, .cmd_handles = npu_cmd.handle,
                                    .args = (uint64_t)(uintptr_t)hd, .cmd_count = 1, .arg_count = 3 };
  const double t0 = now();
  if (ioctl(npu_fd, DRM_IOCTL_AMDXDNA_EXEC_CMD, &x)) DIE("exec: %s", strerror(errno));
  while ((*(volatile uint32_t *)cmd & 0xf) < 4 && now() - t0 < 20.0) { }
  const double dt = now() - t0;
  if ((cmd[0] & 0xf) != 4) DIE("command state %u (4 = completed, 5 error, 8 timeout)", cmd[0] & 0xf);
  return dt;
}
