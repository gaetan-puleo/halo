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
int main(int argc, char **argv) {
  if (argc < 3) DIE("usage: npu1 design.pdi insts.bin [bytes]");
  const size_t nb = argc > 3 ? (size_t)atoi(argv[3]) : 4096;
  size_t npdi, nins; uint8_t *pdi = slurp(argv[1], &npdi); uint32_t *ins = slurp(argv[2], &nins);
  fd = open("/dev/accel/accel0", O_RDWR | O_CLOEXEC);
  if (fd < 0) DIE("open /dev/accel/accel0: %s", strerror(errno));
  bo heap = bo_create(AMDXDNA_BO_DEV_HEAP, (size_t)64 << 20);
  heap_va = heap.ptr; heap_addr = heap.addr;
  const uint32_t dty = getenv("NPU_SHARE") ? AMDXDNA_BO_SHARE : AMDXDNA_BO_DEV;   // data buffers: own mapping or device heap
  const int early = getenv("NPU_EARLY") != NULL; bo bin = { 0 }, bout = { 0 };
  if (early) { bin = bo_create(dty, (nb + 4095) & ~(size_t)4095); bout = bo_create(dty, (nb + 4095) & ~(size_t)4095); memset(bin.ptr, 1, nb); memset(bout.ptr, 1, nb); }
  struct amdxdna_qos_info qos = { .priority = AMDXDNA_QOS_NORMAL_PRIORITY };
  struct amdxdna_drm_create_hwctx h = { .qos_p = (uint64_t)(uintptr_t)&qos, .max_opc = 2048, .num_tiles = 32 };
  if (ioctl(fd, DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &h)) DIE("create hwctx: %s", strerror(errno));
  if (getenv("NPU_SLEEP_A")) usleep((useconds_t)atoi(getenv("NPU_SLEEP_A")));
  bo bpdi = bo_create(AMDXDNA_BO_DEV, (npdi + 4095) & ~(size_t)4095);
  memcpy(bpdi.ptr, pdi, npdi); bo_sync(&bpdi, SYNC_DIRECT_TO_DEVICE);
  struct { struct amdxdna_hwctx_param_config_cu c; struct amdxdna_cu_config cu; } cc = { { .num_cus = 1 }, { .cu_bo = bpdi.handle, .cu_func = 0 } };
  struct amdxdna_drm_config_hwctx cfg = { .handle = h.handle, .param_type = DRM_AMDXDNA_HWCTX_CONFIG_CU, .param_val = (uint64_t)(uintptr_t)&cc, .param_val_size = sizeof cc };
  if (ioctl(fd, DRM_IOCTL_AMDXDNA_CONFIG_HWCTX, &cfg)) DIE("config cu: %s", strerror(errno));
  if (getenv("NPU_SLEEP_B")) usleep((useconds_t)atoi(getenv("NPU_SLEEP_B")));
  bo bins = bo_create(AMDXDNA_BO_DEV, (nins + 4095) & ~(size_t)4095);
  memcpy(bins.ptr, ins, nins); bo_sync(&bins, SYNC_DIRECT_TO_DEVICE);
  if (!early) { bin = bo_create(dty, (nb + 4095) & ~(size_t)4095); bout = bo_create(dty, (nb + 4095) & ~(size_t)4095); }
  if (getenv("NPU_SLEEP_D")) usleep((useconds_t)atoi(getenv("NPU_SLEEP_D")));
  uint8_t *in = bin.ptr, *out = bout.ptr;
  for (size_t i = 0; i < nb; i++) { in[i] = (uint8_t)(i * 7 + 3); out[i] = 0xaa; }
  if (getenv("NPU_N")) { const uint32_t n = (uint32_t)strtoul(getenv("NPU_N"), NULL, 0); memcpy(in, &n, 4); }   // first word = iteration count of a bench kernel
  bo_sync(&bin, SYNC_DIRECT_TO_DEVICE);
  if (getenv("NPU_SLEEP_C")) usleep((useconds_t)atoi(getenv("NPU_SLEEP_C")));
  bo bcmd = bo_create(AMDXDNA_BO_CMD, 4096);
  fprintf(stderr, "heap 0x%lx, pdi 0x%lx (%zu B), insts 0x%lx (%zu B), in 0x%lx, out 0x%lx\n", (unsigned long)heap.addr, (unsigned long)bpdi.addr, npdi,
          (unsigned long)bins.addr, nins, (unsigned long)bin.addr, (unsigned long)bout.addr);
  // The buffer addresses are patched here into the transaction (the ddr-patch ops, 0x81, name a shim BD address
  // register and an argument index): address low at that register, high 16 bits in the next one; the op becomes a
  // no-op write of the same low word. Then ERT_START_NPU: instruction buffer, its size, no property, the register map.
  const int cu = getenv("NPU_CU") != NULL;   // ERT_START_CU: the firmware patches the addresses itself from the register map
  if (!cu) {
    uint32_t *w = bins.ptr; const uint32_t nops = w[2], total = w[3] / 4; const int va = getenv("NPU_VA") != NULL;   // which address space do the shim DMAs use?
    uint64_t args[2] = { va ? (uint64_t)(uintptr_t)bin.ptr : bin.addr, va ? (uint64_t)(uintptr_t)bout.ptr : bout.addr };
    if (getenv("NPU_OFF")) { args[0] = bin.addr - heap_addr; args[1] = bout.addr - heap_addr; }   // heap-relative
    if (getenv("NPU_FORCE_OUT")) args[1] = strtoull(getenv("NPU_FORCE_OUT"), NULL, 0);
    if (getenv("NPU_FORCE_IN")) args[0] = strtoull(getenv("NPU_FORCE_IN"), NULL, 0);
#define OPSZ(P) (((w[P] & 0xff) >= 0x80 ? w[(P) + 1] : (w[P] & 0xff) == 1 ? w[(P) + 3] : (w[P] & 0xff) == 3 ? w[(P) + 6] : w[(P) + 5]) / 4)
    uint32_t o = 4;
    for (uint32_t k = 0; k < nops && o < total; k++) {
      const uint32_t op = w[o] & 0xff, sz = OPSZ(o);
      if (op == 0x81) {
        const uint32_t reg = w[o + 6], ai = w[o + 8]; const uint64_t ad = args[ai] + w[o + 10];
        uint32_t p = 4;   // the block write of this BD (register base = reg - 4): its words 1 and 2 are the address
        for (uint32_t j = 0; j < k; j++) { if ((w[p] & 0xff) == 1 && w[p + 2] == reg - 4) { w[p + 5] = (uint32_t)ad; w[p + 6] = (w[p + 6] & 0xffff0000u) | (uint32_t)(ad >> 32); } p += OPSZ(p); }
        if (getenv("NPU_DEBUG")) fprintf(stderr, "patch arg %u -> BD at 0x%x: 0x%lx\n", ai, reg - 4, (unsigned long)ad);
        // the op becomes a write32 of the low word (same size: the stream layout is unchanged)
        for (uint32_t z = o; z < o + sz; z++) w[z] = 0;
        w[o + 2] = reg; w[o + 4] = (uint32_t)ad; w[o + 5] = sz * 4;
      }
      o += sz;
    }
  }
  uint32_t *cmd = bcmd.ptr;
  const uint32_t pay[] = { (uint32_t)bins.addr, (uint32_t)(bins.addr >> 32), (uint32_t)nins, 0,
                           3, 0, 0, 0, 0, (uint32_t)bin.addr, (uint32_t)(bin.addr >> 32), (uint32_t)bout.addr, (uint32_t)(bout.addr >> 32) };
  const uint32_t nw = getenv("NPU_NW") ? (uint32_t)atoi(getenv("NPU_NW")) : (uint32_t)(nins / 4);
  const uint32_t payc[] = { 3, 0, (uint32_t)bins.addr, (uint32_t)(bins.addr >> 32), nw,
                            (uint32_t)bin.addr, (uint32_t)(bin.addr >> 32), (uint32_t)bout.addr, (uint32_t)(bout.addr >> 32) };
  const uint32_t count = 1 + (cu ? sizeof payc : sizeof pay) / 4;
  cmd[1] = 1; if (cu) memcpy(cmd + 2, payc, sizeof payc); else memcpy(cmd + 2, pay, sizeof pay);
  uint32_t hd[] = { bins.handle, bin.handle, bout.handle };
  uint8_t *snap = NULL; if (getenv("NPU_SCAN")) { snap = malloc((size_t)64 << 20); memcpy(snap, heap_va, (size_t)64 << 20); }
  if (getenv("NPU_SLEEP")) usleep((useconds_t)atoi(getenv("NPU_SLEEP")));
  if (getenv("NPU_REW")) { const int m = atoi(getenv("NPU_REW")); if (m & 1) for (size_t i = 0; i < nb; i++) in[i] = (uint8_t)(i * 7 + 3); if (m & 2) memset(out, 0xaa, nb);
                           if (m & 4) { volatile uint8_t x = 0; for (size_t i = 0; i < nb; i++) x += in[i] + out[i]; (void)x; } }
  if (getenv("NPU_TOUCH")) { volatile uint8_t sum = 0; const size_t lim = strtoull(getenv("NPU_TOUCH"), NULL, 0); for (size_t i = 0; i < lim; i += 4096) sum += ((uint8_t *)heap_va)[i]; }
  double best = 1e9;
  for (int it = 0; it < 5; it++) {
    if (getenv("NPU_ITS")) {   // per-iteration probe: optional sleep, new input values, what came out
      if (it) { size_t bad = 0; for (size_t i = 0; i < nb; i++) bad += out[i] != (uint8_t)(in[i] + (getenv("NPU_ADD") ? atoi(getenv("NPU_ADD")) : 1)); fprintf(stderr, "it %d: %zu wrong, out[0] = %u (in[0] = %u)\n", it - 1, bad, out[0], in[0]); }
      const int m = atoi(getenv("NPU_ITS"));
      if (m & 1) for (size_t i = 0; i < nb; i++) in[i] = (uint8_t)(i * 7 + 3 + it * 16);
      if (m & 2) memset(out, 0xaa, nb);
      if (m & 4) usleep(400000);
    }
    bo_flush(&bin); bo_flush(&bout);
    cmd[0] = 1u /* NEW */ | (count << 12) | ((cu ? 0u /* ERT_START_CU */ : 20u /* ERT_START_NPU */) << 23);
    struct amdxdna_drm_exec_cmd x = { .hwctx = h.handle, .type = AMDXDNA_CMD_SUBMIT_EXEC_BUF, .cmd_handles = bcmd.handle,
                                      .args = (uint64_t)(uintptr_t)hd, .cmd_count = 1, .arg_count = 3 };
    const double t0 = now();
    if (ioctl(fd, DRM_IOCTL_AMDXDNA_EXEC_CMD, &x)) DIE("exec: %s", strerror(errno));
    while ((*(volatile uint32_t *)cmd & 0xf) < 4 && now() - t0 < 5.0) { }
    const double dt = now() - t0; if (dt < best) best = dt;
    if (getenv("NPU_ITS")) fprintf(stderr, "it %d: done after %.1f us\n", it, dt * 1e6);
    if (getenv("NPU_LAT")) {   // when does the data really land?
      const int add = getenv("NPU_ADD") ? atoi(getenv("NPU_ADD")) : 1; double t1 = -1, t2 = -1;
      while (now() - t0 < 2.0) {
        if (t1 < 0 && out[0] == (uint8_t)(in[0] + add)) t1 = now() - t0;
        if (out[nb - 1] == (uint8_t)(in[nb - 1] + add)) { t2 = now() - t0; break; }
      }
      fprintf(stderr, "it %d: done flag %.1f us, first byte %.1f us, last byte %.1f us\n", it, dt * 1e6, t1 * 1e6, t2 * 1e6);
      memset(out, 0xaa, nb);
    }
    if ((cmd[0] & 0xf) != 4) DIE("command state %u (4 = completed)", cmd[0] & 0xf);
  }
  bo_sync(&bout, SYNC_DIRECT_FROM_DEVICE);
  if (getenv("NPU_WAIT")) {   // does the data land after the completion?
    const int add = getenv("NPU_ADD") ? atoi(getenv("NPU_ADD")) : 1; const double t0 = now(); size_t bad = nb, b0 = 0;
    while (bad && now() - t0 < 3.0) { bad = 0; for (size_t i = 0; i < nb; i++) bad += out[i] != (uint8_t)(in[i] + add); if (b0 == 0) b0 = bad; }
    fprintf(stderr, "after completion: %zu wrong at once, %zu wrong after %.1f ms\n", b0, bad, (now() - t0) * 1e3);
  }
  if (snap) {   // where did the output go? every heap byte the run changed
    const uint8_t *hp = heap_va; size_t nch = 0, first = 0, last = 0;
    for (size_t i = 0; i < ((size_t)64 << 20); i++) if (hp[i] != snap[i]) { if (!nch) first = i; last = i; nch++; }
    fprintf(stderr, "heap bytes changed by the run: %zu (0x%zx .. 0x%zx)", nch, first, last);
    if (nch) { fprintf(stderr, ", first values:"); for (size_t i = first; i < first + 8; i++) fprintf(stderr, " %u", hp[i]); }
    fputc('\n', stderr);
  }
  if (getenv("NPU_DEBUG")) {
    size_t ch = 0; for (size_t i = 0; i < nb; i++) ch += in[i] != (uint8_t)(i * 7 + 3);
    fprintf(stderr, "in changed: %zu bytes (in[0..3] = %u %u %u %u); insts changed: %d; cmd words: %08x %08x %08x %08x\n", ch, in[0], in[1], in[2], in[3],
            memcmp(bins.ptr, ins, nins) != 0, cmd[0], cmd[1], cmd[2], cmd[3]);
    size_t nz = 0, first = 0; for (size_t i = 0; i < nb; i++) if (out[i]) { if (!nz) first = i; nz++; }
    fprintf(stderr, "out: %zu non-zero bytes, first at %zu\n", nz, first);
  }
  size_t bad = 0; for (size_t i = 0; i < nb; i++) bad += out[i] != (uint8_t)(in[i] + (getenv("NPU_ADD") ? atoi(getenv("NPU_ADD")) : 1));
  if (getenv("NPU_N")) { printf("bench: %.1f us, out words %d %d %d %d\n", best * 1e6, ((int32_t *)out)[0], ((int32_t *)out)[1], ((int32_t *)out)[2], ((int32_t *)out)[3]); return 0; }
  printf("run: %.1f us, %zu / %zu bytes wrong (out[0..3] = %u %u %u %u)\n", best * 1e6, bad, nb, out[0], out[1], out[2], out[3]);
  return bad != 0;
}
