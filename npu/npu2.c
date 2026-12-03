// Direct NPU access, step 2 (shares its helpers with npu1.c)
// Direct NPU access, step 1: load a configuration (PDI) and an instruction stream built by aiecc, run it on two buffers.
//   npu1 design.pdi insts.bin [bytes]
// No XRT: DRM ioctls of the amdxdna accel driver only.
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
static int fd;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
typedef struct { uint32_t handle; void *ptr; uint64_t addr; size_t size; } bo;
static void *heap_va; static uint64_t heap_addr;
static bo bo_create(uint32_t type, size_t size) {
  struct amdxdna_drm_create_bo c = { .size = size, .type = type };
  if (ioctl(fd, DRM_IOCTL_AMDXDNA_CREATE_BO, &c)) DIE("create bo type %u size %zu: %s", type, size, strerror(errno));
  struct amdxdna_drm_get_bo_info i = { .handle = c.handle };
  if (ioctl(fd, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &i)) DIE("bo info: %s", strerror(errno));
  bo b = { c.handle, NULL, i.xdna_addr, size };
  if (type == AMDXDNA_BO_DEV) b.ptr = i.vaddr ? (void *)(uintptr_t)i.vaddr : (uint8_t *)heap_va + (i.xdna_addr - heap_addr);
  else {
    void *want = NULL; int fl = MAP_SHARED;
    if (type == AMDXDNA_BO_DEV_HEAP) {   // the firmware maps the heap by its (process) address: aligned on its size
      uint8_t *r = mmap(NULL, 2 * size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
      if (r == MAP_FAILED) DIE("reserve heap va");
      want = (void *)(((uintptr_t)r + size - 1) & ~(uintptr_t)(size - 1)); fl |= MAP_FIXED;
    }
    b.ptr = mmap(want, size, PROT_READ | PROT_WRITE, fl, fd, (off_t)i.map_offset);
    if (b.ptr == MAP_FAILED) DIE("mmap bo type %u: %s", type, strerror(errno));
    if (type == AMDXDNA_BO_SHARE || type == AMDXDNA_BO_DEV_HEAP) {   // the device address may only exist once mapped
      if (ioctl(fd, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &i)) DIE("bo info: %s", strerror(errno));
      b.addr = i.xdna_addr;
    }
  }
  return b;
}
// The NPU's DMA does not snoop the CPU caches: a line the CPU still holds is neither seen by the device (input)
// nor replaced by what the device writes (output, later overwritten by the stale line). Flush before every run.
static void bo_flush(const bo *b) {
  if (getenv("NPU_NOFLUSH")) return;
  for (size_t i = 0; i < b->size; i += 64) _mm_clflush((const char *)b->ptr + i);
  _mm_sfence();
}
static void bo_sync(const bo *b, uint32_t dir) {
  struct amdxdna_drm_sync_bo s = { .handle = b->handle, .direction = dir, .offset = 0, .size = b->size };
  if (ioctl(fd, DRM_IOCTL_AMDXDNA_SYNC_BO, &s) && getenv("NPU_DEBUG")) fprintf(stderr, "sync bo %u dir %u: %s\n", b->handle, dir, strerror(errno));
}
static void *slurp(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb"); if (!f) DIE("open %s", p);
  fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); rewind(f);
  void *d = malloc(*n); if (fread(d, 1, *n, f) != *n) DIE("read %s", p); fclose(f); return d;
}
// GEMM tile bench on one NPU core (npu/designs/gm.cc): npu2 gm.pdi gm_insts.bin calls
int main(int argc, char **argv) {
  if (argc < 4) DIE("usage: npu2 design.pdi insts.bin calls");
  const size_t calls = (size_t)atoi(argv[3]), ni = 24576 * calls, no = 8192 * calls;
  size_t npdi, nins; uint8_t *pdi = slurp(argv[1], &npdi); uint32_t *ins = slurp(argv[2], &nins);
  fd = open("/dev/accel/accel0", O_RDWR | O_CLOEXEC);
  if (fd < 0) DIE("open /dev/accel/accel0: %s", strerror(errno));
  bo heap = bo_create(AMDXDNA_BO_DEV_HEAP, (size_t)64 << 20);
  heap_va = heap.ptr; heap_addr = heap.addr;
  struct amdxdna_qos_info qos = { .priority = AMDXDNA_QOS_NORMAL_PRIORITY };
  struct amdxdna_drm_create_hwctx h = { .qos_p = (uint64_t)(uintptr_t)&qos, .max_opc = 2048, .num_tiles = 32 };
  if (ioctl(fd, DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &h)) DIE("create hwctx: %s", strerror(errno));
  bo bpdi = bo_create(AMDXDNA_BO_DEV, (npdi + 4095) & ~(size_t)4095); memcpy(bpdi.ptr, pdi, npdi);
  struct { struct amdxdna_hwctx_param_config_cu c; struct amdxdna_cu_config cu; } cc = { { .num_cus = 1 }, { .cu_bo = bpdi.handle, .cu_func = 0 } };
  struct amdxdna_drm_config_hwctx cfg = { .handle = h.handle, .param_type = DRM_AMDXDNA_HWCTX_CONFIG_CU, .param_val = (uint64_t)(uintptr_t)&cc, .param_val_size = sizeof cc };
  if (ioctl(fd, DRM_IOCTL_AMDXDNA_CONFIG_HWCTX, &cfg)) DIE("config cu: %s", strerror(errno));
  bo bins = bo_create(AMDXDNA_BO_DEV, (nins + 4095) & ~(size_t)4095); memcpy(bins.ptr, ins, nins);
  bo bin = bo_create(AMDXDNA_BO_SHARE, (ni + 4095) & ~(size_t)4095), bout = bo_create(AMDXDNA_BO_SHARE, (no + 4095) & ~(size_t)4095);
  int8_t *in = bin.ptr; int32_t *out = bout.ptr;
  uint32_t r = 12345; for (size_t i = 0; i < ni; i++) { r = r * 1664525u + 1013904223u; in[i] = (int8_t)(r >> 24); }
  memset(out, 0, no);
  bo bcmd = bo_create(AMDXDNA_BO_CMD, 4096); uint32_t *cmd = bcmd.ptr;
  const uint32_t payc[] = { 3, 0, (uint32_t)bins.addr, (uint32_t)(bins.addr >> 32), (uint32_t)(nins / 4),
                            (uint32_t)bin.addr, (uint32_t)(bin.addr >> 32), (uint32_t)bout.addr, (uint32_t)(bout.addr >> 32) };
  const uint32_t count = 1 + sizeof payc / 4; cmd[1] = 1; memcpy(cmd + 2, payc, sizeof payc);
  uint32_t hd[] = { bins.handle, bin.handle, bout.handle };
  double best = 1e9;
  for (int it = 0; it < 5; it++) {
    bo_flush(&bin); bo_flush(&bout);
    cmd[0] = 1u | (count << 12);
    struct amdxdna_drm_exec_cmd x = { .hwctx = h.handle, .type = AMDXDNA_CMD_SUBMIT_EXEC_BUF, .cmd_handles = bcmd.handle,
                                      .args = (uint64_t)(uintptr_t)hd, .cmd_count = 1, .arg_count = 3 };
    const double t0 = now();
    if (ioctl(fd, DRM_IOCTL_AMDXDNA_EXEC_CMD, &x)) DIE("exec: %s", strerror(errno));
    while ((*(volatile uint32_t *)cmd & 0xf) < 4 && now() - t0 < 20.0) { }
    const double dt = now() - t0; if (dt < best) best = dt;
    if ((cmd[0] & 0xf) != 4) DIE("command state %u (4 = completed)", cmd[0] & 0xf);
  }
  size_t bad = 0;   // reference: tiles 8x8 row-major
  for (size_t c = 0; c < calls; c++) {
    const int8_t *A = in + c * 24576, *B = A + 8192; const int32_t *C = out + c * 2048;
    for (int i = 0; i < 4; i++) for (int j = 0; j < 8; j++) for (int rr = 0; rr < 8; rr++) for (int cl = 0; cl < 8; cl++) {
      int32_t s = 0;
      for (int k = 0; k < 32; k++) for (int u = 0; u < 8; u++) s += (int32_t)A[(i * 32 + k) * 64 + rr * 8 + u] * B[(k * 8 + j) * 64 + u * 8 + cl];
      bad += s != C[(i * 8 + j) * 64 + rr * 8 + cl];
    }
  }
  const double macs = 524288.0 * (double)calls;
  printf("%zu calls: %.1f us, %.3f T MAC/s, in %.2f GB/s, %zu / %zu results wrong\n", calls, best * 1e6, macs / best * 1e-12, (double)ni / best * 1e-9, bad, calls * 2048);
  return bad != 0;
}
