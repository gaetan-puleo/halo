// halo runtime — gfx1151 / Strix Halo only. See include/halo.h.
#define _GNU_SOURCE
#include "gfx1151.h"
#include "../include/halo.h"

#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <linux/kfd_ioctl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define RING_BYTES   (1u << 20)          // 256K dwords
#define KARG_BYTES   (64u << 20)         // per-queue kernarg arena
#define GRAPH_IB     (2u << 20)
#define GRAPH_KARG   (32u << 20)
#define PAGE         4096ul
#define HUGE         (2ul << 20)
#define EM_AMDGPU_   224
#define MACH_GFX1151 0x04a
#define R_AMDGPU_RELATIVE64_ 13

static _Noreturn void die(const char *fmt, ...) {
  va_list ap; va_start(ap, fmt);
  fputs("halo: ", stderr); vfprintf(stderr, fmt, ap); fputc('\n', stderr);
  va_end(ap); abort();
}
static inline size_t rup(size_t x, size_t a) { return (x + a - 1) & ~(a - 1); }

static int kio(int fd, unsigned long req, void *arg) {
  int r;
  do r = ioctl(fd, req, arg); while (r == -1 && (errno == EINTR || errno == EAGAIN));
  return r;
}

// =========================================================================
// device
// =========================================================================
struct hd_dev {
  int kfd, drm;
  uint32_t gpu_id;
  uint32_t cwsr_size, ctl_stack_size, debug_mem;
  int code_dirty;                        // instruction cache must be invalidated
};

static uint64_t prop(const char *txt, const char *key) {
  size_t kl = strlen(key);
  for (const char *p = txt; *p; ) {
    if (!strncmp(p, key, kl) && p[kl] == ' ') return strtoull(p + kl + 1, NULL, 10);
    p = strchr(p, '\n'); if (!p) break; p++;
  }
  die("topology property '%s' missing", key);
}

static int slurp(const char *path, char *buf, size_t n) {
  int fd = open(path, O_RDONLY | O_CLOEXEC); if (fd < 0) return -1;
  ssize_t r = read(fd, buf, n - 1); close(fd);
  if (r < 0) return -1;
  buf[r] = 0;
  return 0;
}

hd_dev *hd_open(void) {
  hd_dev *d = calloc(1, sizeof *d);
  char path[256], txt[8192];
  int node = -1;
  for (int i = 0; i < 16; i++) {
    snprintf(path, sizeof path, "/sys/class/kfd/kfd/topology/nodes/%d/properties", i);
    if (slurp(path, txt, sizeof txt)) break;
    if (strstr(txt, "gfx_target_version ") && prop(txt, "gfx_target_version") == GFX1151_TARGET_VERSION) { node = i; break; }
  }
  if (node < 0) die("no gfx1151 (Strix Halo) GPU found — this runtime only supports Strix Halo");
  if (prop(txt, "simd_count") / prop(txt, "simd_per_cu") != GFX1151_CU) die("unexpected CU count (want %u)", GFX1151_CU);
  if (prop(txt, "wave_front_size") != 32 || prop(txt, "num_xcc") != 1) die("unexpected wave/xcc config");
  d->cwsr_size      = (uint32_t)prop(txt, "cwsr_size");
  d->ctl_stack_size = (uint32_t)prop(txt, "ctl_stack_size");
  uint64_t waves    = prop(txt, "simd_count") * prop(txt, "max_waves_per_simd");
  d->debug_mem      = (uint32_t)rup(waves * 32, 64);
  uint64_t minor    = prop(txt, "drm_render_minor");

  snprintf(path, sizeof path, "/sys/class/kfd/kfd/topology/nodes/%d/gpu_id", node);
  if (slurp(path, txt, sizeof txt)) die("gpu_id");
  d->gpu_id = (uint32_t)strtoul(txt, NULL, 10);

  d->kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
  if (d->kfd < 0) die("open /dev/kfd: %s", strerror(errno));
  snprintf(path, sizeof path, "/dev/dri/renderD%lu", (unsigned long)minor);
  d->drm = open(path, O_RDWR | O_CLOEXEC);
  if (d->drm < 0) die("open %s: %s", path, strerror(errno));

  struct kfd_ioctl_get_version_args ver = {0};
  if (kio(d->kfd, AMDKFD_IOC_GET_VERSION, &ver) || ver.major_version != 1 || ver.minor_version < 14)
    die("KFD ioctl version %u.%u unsupported", ver.major_version, ver.minor_version);

  struct kfd_ioctl_acquire_vm_args avm = { .drm_fd = (uint32_t)d->drm, .gpu_id = d->gpu_id };
  if (kio(d->kfd, AMDKFD_IOC_ACQUIRE_VM, &avm)) die("ACQUIRE_VM: %s", strerror(errno));

  struct kfd_ioctl_runtime_enable_args rt = {0};
  kio(d->kfd, AMDKFD_IOC_RUNTIME_ENABLE, &rt);    // best effort (debugger interop only)
  return d;
}

void hd_close(hd_dev *d) { close(d->drm); close(d->kfd); free(d); }

// =========================================================================
// memory
// =========================================================================
static void map_gpu(hd_dev *d, uint64_t handle) {
  uint32_t ids[1] = { d->gpu_id };
  struct kfd_ioctl_map_memory_to_gpu_args m = { .handle = handle, .device_ids_array_ptr = (uint64_t)(uintptr_t)ids, .n_devices = 1 };
  if (kio(d->kfd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &m) || m.n_success != 1) die("MAP_MEMORY_TO_GPU: %s", strerror(errno));
}

// Reserve a VA range aligned to `align` (2 MiB for big buffers -> GPU huge-page fragments).
static void *reserve_va(size_t size, size_t align) {
  uint8_t *p = mmap(NULL, size + align, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) return NULL;
  uint8_t *a = (uint8_t *)rup((uintptr_t)p, align);
  if (a > p) munmap(p, (size_t)(a - p));
  size_t tail = (size_t)((p + size + align) - (a + size));
  if (tail) munmap(a + size, tail);
  return a;
}

int hd_alloc(hd_dev *d, size_t size, int kind, hd_buf *out) {
  size = rup(size, PAGE);
  // every buffer gets its own 2 MiB-aligned VA region (no two GPU mappings share a 2 MiB page-table fragment)
  void *va = reserve_va(size, size >= HUGE ? HUGE : PAGE);
  if (!va) return -ENOMEM;
  uint32_t flags = (kind == HD_MEM_VRAM ? KFD_IOC_ALLOC_MEM_FLAGS_VRAM : KFD_IOC_ALLOC_MEM_FLAGS_GTT) | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                   KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
  if (kind == HD_MEM_UNCACHED) flags |= KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
  struct kfd_ioctl_alloc_memory_of_gpu_args a = { .va_addr = (uint64_t)(uintptr_t)va, .size = size, .gpu_id = d->gpu_id, .flags = flags };
  if (kio(d->kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a)) { int e = -errno; munmap(va, size); return e; }
  if (mmap(va, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, d->drm, (off_t)a.mmap_offset) != va)
    die("mmap GTT: %s", strerror(errno));
  map_gpu(d, a.handle);
  *out = (hd_buf){ .ptr = va, .size = size, .handle = a.handle, .owned = 1 };
  return 0;
}

int hd_register(hd_dev *d, void *ptr, size_t size, hd_buf *out) {
  if ((uintptr_t)ptr & (PAGE - 1)) return -EINVAL;
  size = rup(size, PAGE);
  uint32_t base = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
                  KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
  // writable first; read-only mappings (e.g. a GGUF mmapped PROT_READ) fall back to read-only GPU access
  for (int w = 1; w >= 0; w--) {
    struct kfd_ioctl_alloc_memory_of_gpu_args a = { .va_addr = (uint64_t)(uintptr_t)ptr, .size = size, .gpu_id = d->gpu_id,
      .flags = base | (w ? KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE : 0), .mmap_offset = (uint64_t)(uintptr_t)ptr };
    if (kio(d->kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a) == 0) {
      map_gpu(d, a.handle);
      *out = (hd_buf){ .ptr = ptr, .size = size, .handle = a.handle, .owned = 0 };
      return 0;
    }
  }
  return -errno;
}

// Share a buffer with another process: export it as a dma-buf fd (send it with SCM_RIGHTS), import it there.
int hd_export(hd_dev *d, const hd_buf *b) {
  struct kfd_ioctl_export_dmabuf_args a = { .handle = b->handle, .flags = O_CLOEXEC };
  if (kio(d->kfd, AMDKFD_IOC_EXPORT_DMABUF, &a)) return -errno;
  return (int)a.dmabuf_fd;
}
int hd_import(hd_dev *d, int fd, size_t size, hd_buf *out) {
  size = rup(size, PAGE);
  void *va = reserve_va(size, size >= HUGE ? HUGE : PAGE);
  if (!va) return -ENOMEM;
  struct kfd_ioctl_import_dmabuf_args a = { .va_addr = (uint64_t)(uintptr_t)va, .gpu_id = d->gpu_id, .dmabuf_fd = (uint32_t)fd };
  if (kio(d->kfd, AMDKFD_IOC_IMPORT_DMABUF, &a)) { int e = -errno; munmap(va, size); return e; }
  // CPU view through the dma-buf (best effort: GPU-only use works without it)
  if (mmap(va, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0) == MAP_FAILED)
    mmap(va, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
  map_gpu(d, a.handle);
  *out = (hd_buf){ .ptr = va, .size = size, .handle = a.handle, .owned = 1 };
  return 0;
}

void hd_free(hd_dev *d, hd_buf *b) {
  if (!b->size) return;
  uint32_t ids[1] = { d->gpu_id };
  struct kfd_ioctl_unmap_memory_from_gpu_args u = { .handle = b->handle, .device_ids_array_ptr = (uint64_t)(uintptr_t)ids, .n_devices = 1 };
  kio(d->kfd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &u);
  struct kfd_ioctl_free_memory_of_gpu_args f = { .handle = b->handle };
  kio(d->kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f);
  if (b->owned) munmap(b->ptr, b->size);
  memset(b, 0, sizeof *b);
}

// =========================================================================
// code objects
// =========================================================================
struct hd_code {
  hd_buf    mem;
  uint8_t  *base;
  int       nk;
  hd_kernel k[];
};

hd_code *hd_load(hd_dev *d, const char *path) {
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) die("open %s: %s", path, strerror(errno));
  struct stat st; fstat(fd, &st);
  uint8_t *f = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (f == MAP_FAILED) die("mmap %s", path);

  const Elf64_Ehdr *eh = (const void *)f;
  if (memcmp(eh->e_ident, ELFMAG, SELFMAG) || eh->e_machine != EM_AMDGPU_ || eh->e_type != ET_DYN)
    die("%s: not an AMDGPU shared code object", path);
  if ((eh->e_flags & 0xff) != MACH_GFX1151) die("%s: built for mach 0x%x, need gfx1151", path, eh->e_flags & 0xff);

  const Elf64_Phdr *ph = (const void *)(f + eh->e_phoff);
  size_t span = 0;
  for (int i = 0; i < eh->e_phnum; i++)
    if (ph[i].p_type == PT_LOAD && ph[i].p_vaddr + ph[i].p_memsz > span) span = ph[i].p_vaddr + ph[i].p_memsz;

  const Elf64_Shdr *sh = (const void *)(f + eh->e_shoff);
  const Elf64_Sym *syms = NULL; size_t nsyms = 0; const char *strs = NULL;
  int nk = 0;
  for (int i = 0; i < eh->e_shnum; i++)
    if (sh[i].sh_type == SHT_SYMTAB || (sh[i].sh_type == SHT_DYNSYM && !syms)) {
      syms = (const void *)(f + sh[i].sh_offset); nsyms = sh[i].sh_size / sizeof *syms;
      strs = (const char *)(f + sh[sh[i].sh_link].sh_offset);
    }
  if (!syms) die("%s: no symbols", path);
  for (size_t i = 0; i < nsyms; i++) { const char *n = strs + syms[i].st_name; size_t l = strlen(n); if (l > 3 && !strcmp(n + l - 3, ".kd")) nk++; }

  hd_code *c = calloc(1, sizeof *c + (size_t)nk * sizeof(hd_kernel));
  if (hd_alloc(d, span, HD_MEM_CACHED, &c->mem)) die("alloc code");
  c->base = c->mem.ptr;
  memset(c->base, 0, c->mem.size);
  for (int i = 0; i < eh->e_phnum; i++)
    if (ph[i].p_type == PT_LOAD) memcpy(c->base + ph[i].p_vaddr, f + ph[i].p_offset, ph[i].p_filesz);

  for (int i = 0; i < eh->e_shnum; i++) {
    if (sh[i].sh_type != SHT_RELA) continue;
    const Elf64_Rela *r = (const void *)(f + sh[i].sh_offset);
    for (size_t j = 0; j < sh[i].sh_size / sizeof *r; j++) {
      if (ELF64_R_TYPE(r[j].r_info) != R_AMDGPU_RELATIVE64_) die("%s: unsupported reloc %lu", path, (unsigned long)ELF64_R_TYPE(r[j].r_info));
      *(uint64_t *)(c->base + r[j].r_offset) = (uint64_t)(uintptr_t)c->base + (uint64_t)r[j].r_addend;
    }
  }

  for (size_t i = 0; i < nsyms; i++) {
    const char *n = strs + syms[i].st_name; size_t l = strlen(n);
    if (l <= 3 || strcmp(n + l - 3, ".kd")) continue;
    const kd_t *kd = (const kd_t *)(c->base + syms[i].st_value);
    hd_kernel *k = &c->k[c->nk++];
    snprintf(k->name, sizeof k->name, "%.*s", (int)(l - 3), n);
    const uint16_t bad = KCP_PRIVATE_SEGMENT_BUFFER | KCP_QUEUE_PTR | KCP_DISPATCH_ID | KCP_FLAT_SCRATCH_INIT |
                         KCP_PRIVATE_SEGMENT_SIZE | KCP_DYNAMIC_STACK;
    if (kd->private_segment_fixed_size || (kd->kernel_code_properties & bad))
      die("kernel %s uses scratch/queue ptr (props 0x%x, scratch %u) — not allowed on halo", k->name,
          kd->kernel_code_properties, kd->private_segment_fixed_size);
    if (!(kd->kernel_code_properties & KCP_WAVE32)) die("kernel %s is not wave32", k->name);
    if (kd->group_segment_fixed_size > GFX1151_LDS_BYTES) die("kernel %s: LDS %u too large", k->name, kd->group_segment_fixed_size);
    k->pgm   = (uint64_t)(uintptr_t)kd + (uint64_t)kd->kernel_code_entry_byte_offset;
    if (k->pgm & 0xff) die("kernel %s entry not 256B aligned", k->name);
    k->rsrc1 = kd->compute_pgm_rsrc1 | RSRC1_PRIV;
    k->rsrc2 = kd->compute_pgm_rsrc2;
    k->rsrc3 = kd->compute_pgm_rsrc3;
    k->lds   = kd->group_segment_fixed_size;
    k->kernarg_size = kd->kernarg_size;
    k->kcp   = kd->kernel_code_properties;
  }
  munmap(f, (size_t)st.st_size);
  d->code_dirty = 1;
  return c;
}

const hd_buf *hd_code_mem(const hd_code *c) { return &c->mem; }
int hd_kernel_get(hd_code *c, const char *name, hd_kernel *out) {
  for (int i = 0; i < c->nk; i++) if (!strcmp(c->k[i].name, name)) { *out = c->k[i]; return 0; }
  return -ENOENT;
}

// =========================================================================
// queue
// =========================================================================
struct hd_graph {
  hd_buf   ib, karg;
  uint32_t dw;          // dwords recorded
  size_t   koff;
};

struct hd_queue {
  hd_dev   *d;
  hd_buf    ring, gart, eop, cwsr, karg, sig;
  int       probe;              // hd_probe in progress: hd_wait returns on a hang instead of dying
  uint32_t *rp;                 // ring dwords
  uint64_t  rmask;              // ring dwords - 1
  volatile uint64_t *rptr, *wptr, *doorbell;
  void     *db_page;
  uint32_t  queue_id;
  uint64_t  put;                // dwords written into ring (not yet visible until submit)
  uint64_t  committed;          // dwords handed to the CP
  volatile uint64_t *fence_mem; // GPU writes completed fence here
  uint64_t  fence;              // last fence submitted
  size_t    koff;               // kernarg arena bump
  int       open;               // stream has an acquire at its head
  hd_graph *rec;                // recording target or NULL
  // redundant-state elision
  uint64_t  s_pgm; uint32_t s_rsrc1, s_rsrc2, s_rsrc3, s_bx, s_by, s_bz; int s_valid;
};

// --- emitting into ring or graph -----------------------------------------
static inline void kick(hd_queue *q) {   // publish written packets to the CP (no fence)
  _mm_sfence();
  *q->wptr = q->put;
  _mm_sfence();
  *q->doorbell = q->put;
  q->committed = q->put;
}

// The CP reports rptr as a dword index wrapped to the ring size: compute occupancy modulo the ring.
static inline uint64_t ring_used(hd_queue *q) { return (q->put - *q->rptr) & q->rmask; }

static inline void ring_room(hd_queue *q, uint32_t n) {
  uint64_t cap = q->rmask + 1;
  if (ring_used(q) + n <= cap - 64) return;
  if (q->committed != q->put) kick(q);   // let the CP drain what we have so far
  for (uint64_t spin = 0; ring_used(q) + n > cap - 64; spin++) {
    _mm_pause();
    if (spin == (1ull << 28)) die("ring stuck: put %lu rptr %lu", (unsigned long)q->put, (unsigned long)*q->rptr);
  }
}

static inline void emit(hd_queue *q, const uint32_t *w, uint32_t n) {
  if (q->rec) {
    hd_graph *g = q->rec;
    if ((size_t)(g->dw + n) * 4 > g->ib.size) die("graph IB overflow");
    memcpy((uint32_t *)g->ib.ptr + g->dw, w, n * 4u);
    g->dw += n;
    return;
  }
  ring_room(q, n);
  for (uint32_t i = 0; i < n; i++) q->rp[(q->put + i) & q->rmask] = w[i];
  q->put += n;
}

static void stream_open(hd_queue *q) {
  if (q->open || q->rec) return;
  q->open = 1;
  // invalidate GPU read caches (not GL2: CPU-written kernargs land in memory, GL2 was invalidated at last fence)
  uint32_t gcr = AM_GLK_INV | AM_GLV_INV | AM_GL1_INV | AM_GLM_INV | AM_GLM_WB;
  if (q->d->code_dirty) { gcr |= AM_GLI_INV | AM_GL2_INV | AM_GL2_WB; q->d->code_dirty = 0; }
  uint32_t p[8] = { PKT3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffffu, 0xffffffu, 0, 0, 0, gcr };
  emit(q, p, 8);
}

static void set_sh(uint32_t **w, uint32_t reg, const uint32_t *v, uint32_t n) {
  uint32_t *p = *w;
  *p++ = PKT3(PKT3_SET_SH_REG, n);
  *p++ = reg - SH_REG_BASE;
  for (uint32_t i = 0; i < n; i++) *p++ = v[i];
  *w = p;
}

static void *karg_alloc(hd_queue *q, size_t n) {
  n = rup(n, 64);
  if (q->rec) {
    hd_graph *g = q->rec;
    if (g->koff + n > g->karg.size) die("graph kernarg overflow");
    void *p = (uint8_t *)g->karg.ptr + g->koff; g->koff += n; return p;
  }
  if (q->koff + n > q->karg.size) { hd_finish(q); q->koff = 0; stream_open(q); }
  void *p = (uint8_t *)q->karg.ptr + q->koff; q->koff += n; return p;
}

void hd_dispatch(hd_queue *q, const hd_kernel *k, const void *args, uint32_t args_size,
                 uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz) {
  stream_open(q);
  // kernargs: explicit args + COV5 hidden block_count/group_size + optional fake AQL packet for dispatch_ptr
  uint32_t kas = k->kernarg_size > args_size ? k->kernarg_size : args_size;
  int dptr = (k->kcp & KCP_DISPATCH_PTR) != 0;
  uint8_t *ka = karg_alloc(q, rup(kas, 64) + (dptr ? 64 : 0));
  if (args_size) memcpy(ka, args, args_size);
  uint32_t h = (uint32_t)rup(args_size, 8);
  if (k->kernarg_size >= h + 24) {
    memset(ka + h, 0, k->kernarg_size - h);
    uint32_t bc[3] = { gx, gy, gz }; uint16_t gs[3] = { (uint16_t)bx, (uint16_t)by, (uint16_t)bz };
    memcpy(ka + h, bc, 12); memcpy(ka + h + 12, gs, 6);
  }
  uint32_t ud[4], nud = 0;
  if (dptr) {
    uint8_t *pk = ka + rup(kas, 64);
    memset(pk, 0, 64);
    uint16_t setup = 3, wg[3] = { (uint16_t)bx, (uint16_t)by, (uint16_t)bz };
    uint32_t grid[3] = { gx * bx, gy * by, gz * bz }, gseg = k->lds;
    uint64_t kaddr = (uint64_t)(uintptr_t)ka;
    memcpy(pk + 2, &setup, 2); memcpy(pk + 4, wg, 6); memcpy(pk + 12, grid, 12);
    memcpy(pk + 28, &gseg, 4); memcpy(pk + 40, &kaddr, 8);
    uint64_t a = (uint64_t)(uintptr_t)pk; ud[nud++] = (uint32_t)a; ud[nud++] = (uint32_t)(a >> 32);
  }
  if (k->kcp & KCP_KERNARG_SEGMENT_PTR) { uint64_t a = (uint64_t)(uintptr_t)ka; ud[nud++] = (uint32_t)a; ud[nud++] = (uint32_t)(a >> 32); }

  uint32_t buf[64], *w = buf;
  uint32_t rsrc2 = k->rsrc2 | (((k->lds + 511) / 512) << 15);
  if (!q->s_valid || q->s_pgm != k->pgm) {
    uint32_t v[2] = { (uint32_t)(k->pgm >> 8), (uint32_t)(k->pgm >> 40) };
    set_sh(&w, R_COMPUTE_PGM_LO, v, 2);
  }
  if (!q->s_valid || q->s_rsrc1 != k->rsrc1 || q->s_rsrc2 != rsrc2) {
    uint32_t v[2] = { k->rsrc1, rsrc2 }; set_sh(&w, R_COMPUTE_PGM_RSRC1, v, 2);
  }
  if (!q->s_valid || q->s_rsrc3 != k->rsrc3) set_sh(&w, R_COMPUTE_PGM_RSRC3, &k->rsrc3, 1);
  if (!q->s_valid) {
    uint32_t z3[3] = { 0, 0, 0 }, z1 = 0;
    set_sh(&w, R_COMPUTE_RESOURCE_LIMITS, &z1, 1);
    set_sh(&w, R_COMPUTE_RESTART_X, z3, 3);
  }
  if (nud) set_sh(&w, R_COMPUTE_USER_DATA_0, ud, nud);
  if (!q->s_valid || q->s_bx != bx || q->s_by != by || q->s_bz != bz) {
    uint32_t v[6] = { 0, 0, 0, bx, by, bz }; set_sh(&w, R_COMPUTE_START_X, v, 6);
  }
  *w++ = PKT3(PKT3_DISPATCH_DIRECT, 3); *w++ = gx; *w++ = gy; *w++ = gz; *w++ = DISPATCH_INIT_W32;
  emit(q, buf, (uint32_t)(w - buf));
  q->s_valid = 1; q->s_pgm = k->pgm; q->s_rsrc1 = k->rsrc1; q->s_rsrc2 = rsrc2; q->s_rsrc3 = k->rsrc3;
  q->s_bx = bx; q->s_by = by; q->s_bz = bz;
}

void hd_barrier(hd_queue *q) {
  stream_open(q);
  static int noinv = -1; if (noinv < 0) noinv = getenv("HALO_X_NOINV") != NULL;   // timing experiment only (unsafe)
  uint32_t p[10] = {
    PKT3(PKT3_EVENT_WRITE, 0), EV_CS_PARTIAL_FLUSH | (EV_INDEX_PARTIAL_FLUSH << 8),
    PKT3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffffu, 0xffffffu, 0, 0, 0, AM_GLK_INV | AM_GLV_INV | AM_GL1_INV,
  };
  emit(q, p, noinv ? 2 : 10);
}

void hd_timestamp(hd_queue *q, uint64_t *slot) {
  stream_open(q);
  uint64_t a = (uint64_t)(uintptr_t)slot;
  static int eop = -1; if (eop < 0) eop = getenv("HALO_TS_EOP") != NULL;
  if (!eop) {   // COPY_DATA of the GPU clock, executed by the CP in order: after a barrier = when the previous work ended
    // (an end-of-pipe RELEASE_MEM timestamp is written early on this compute queue when the grid fits on the GPU)
    uint32_t p[6] = { PKT3(0x40 /* COPY_DATA */, 4), 9u /* src: GPU clock */ | (5u << 8) /* dst: memory */ | (1u << 16) /* 64 bit */ | (1u << 20) /* confirm */,
                      0, 0, (uint32_t)a, (uint32_t)(a >> 32) };
    emit(q, p, 6);
    return;
  }
  uint32_t p[8] = { PKT3(PKT3_RELEASE_MEM, 6),
    RM_EVENT_TYPE(EV_CACHE_FLUSH_AND_INV_TS) | RM_EVENT_INDEX(EV_INDEX_END_OF_PIPE),
    RM_DATA_SEL(RM_DATA_CLOCK) | RM_INT_SEL(0), (uint32_t)a, (uint32_t)(a >> 32), 0, 0, 0 };
  emit(q, p, 8);
}

uint64_t hd_submit(hd_queue *q) {
  if (q->rec) die("hd_submit while recording a graph");
  if (q->put == q->committed) return q->fence;
  uint64_t f = ++q->fence, a = (uint64_t)(uintptr_t)q->fence_mem;
  uint32_t p[8] = { PKT3(PKT3_RELEASE_MEM, 6),
    RM_EVENT_TYPE(EV_CACHE_FLUSH_AND_INV_TS) | RM_EVENT_INDEX(EV_INDEX_END_OF_PIPE) |
      RM_GCR_GLV_INV | RM_GCR_GL1_INV | RM_GCR_GL2_INV | RM_GCR_GL2_WB | RM_GCR_GLM_WB | RM_GCR_GLM_INV | RM_GCR_SEQ,
    RM_DATA_SEL(RM_DATA_64) | RM_INT_SEL(0), (uint32_t)a, (uint32_t)(a >> 32), (uint32_t)f, (uint32_t)(f >> 32), 0 };
  emit(q, p, 8);
  kick(q);
  q->open = 0;
  q->s_valid = 0;
  return f;
}

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + t.tv_nsec * 1e-9; }

void hd_wait(hd_queue *q, uint64_t fence) {
  if (*q->fence_mem >= fence) goto done;
  double t0 = now_s();
  for (uint32_t spin = 0; *q->fence_mem < fence; spin++) {
    _mm_pause();
    if ((spin & 0xfffff) == 0 && now_s() - t0 > (q->probe ? 0.5 : 5.0)) {
      if (q->probe) return;   // hd_probe: the caller decides
      die("GPU hang: fence %lu waiting %lu, rptr %lu put %lu", (unsigned long)*q->fence_mem, (unsigned long)fence,
          (unsigned long)*q->rptr, (unsigned long)q->put);
    }
  }
done:
  if (fence >= q->fence && q->put == q->committed) q->koff = 0;  // queue idle -> recycle kernargs
}

void hd_finish(hd_queue *q) { hd_wait(q, hd_submit(q)); }

static hd_queue *queue_create1(hd_dev *d) {
  hd_queue *q = calloc(1, sizeof *q);
  q->d = d;
  // rptr / wptr live in an extra page of the ring buffer (a separate 4 KB buffer was the page the CP faulted on at the
  // first submission after the 2026-12-03 GPU reset); HALO_SEP_GART=1 restores the separate page
  const int sep = getenv("HALO_EMBED_GART") == NULL;   // KFD wants the wptr in its own one-page buffer
  if (hd_alloc(d, RING_BYTES + (sep ? 0 : PAGE), HD_MEM_UNCACHED, &q->ring)) die("ring alloc");
  if (sep) { if (hd_alloc(d, PAGE, HD_MEM_UNCACHED, &q->gart)) die("gart alloc"); }
  else q->gart = (hd_buf){ .ptr = (uint8_t *)q->ring.ptr + RING_BYTES, .size = 0, .handle = 0, .owned = 0 };   // size 0: not freed separately
  if (hd_alloc(d, PAGE, HD_MEM_CACHED, &q->eop)) die("eop alloc");
  if (hd_alloc(d, rup((size_t)d->cwsr_size + d->debug_mem, PAGE), HD_MEM_CACHED, &q->cwsr)) die("cwsr alloc");
  if (hd_alloc(d, KARG_BYTES, HD_MEM_CACHED, &q->karg)) die("kernarg alloc");
  if (hd_alloc(d, PAGE, HD_MEM_UNCACHED, &q->sig)) die("signal alloc");
  memset(q->ring.ptr, 0, q->ring.size);
  memset(q->gart.ptr, 0, PAGE);
  memset(q->sig.ptr, 0, PAGE);
  q->rp = q->ring.ptr;
  q->rmask = RING_BYTES / 4 - 1;
  q->rptr = (volatile uint64_t *)q->gart.ptr;
  q->wptr = (volatile uint64_t *)((uint8_t *)q->gart.ptr + 64);
  q->fence_mem = (volatile uint64_t *)q->sig.ptr;

  if (getenv("HALO_QDELAY")) usleep((useconds_t)atoi(getenv("HALO_QDELAY")));   // experiment: let page-table updates land
  struct kfd_ioctl_create_queue_args c = {
    .ring_base_address = (uint64_t)(uintptr_t)q->ring.ptr, .ring_size = RING_BYTES,
    .write_pointer_address = (uint64_t)(uintptr_t)q->wptr, .read_pointer_address = (uint64_t)(uintptr_t)q->rptr,
    .gpu_id = d->gpu_id, .queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE,
    .queue_percentage = KFD_MAX_QUEUE_PERCENTAGE, .queue_priority = KFD_MAX_QUEUE_PRIORITY,
    .eop_buffer_address = (uint64_t)(uintptr_t)q->eop.ptr, .eop_buffer_size = PAGE,
    .ctx_save_restore_address = (uint64_t)(uintptr_t)q->cwsr.ptr, .ctx_save_restore_size = d->cwsr_size,
    .ctl_stack_size = d->ctl_stack_size,
  };
  if (kio(d->kfd, AMDKFD_IOC_CREATE_QUEUE, &c)) die("CREATE_QUEUE: %s", strerror(errno));
  q->queue_id = c.queue_id;
  uint64_t dbase = c.doorbell_offset & ~(uint64_t)0x1fff;
  q->db_page = mmap(NULL, 0x2000, PROT_READ | PROT_WRITE, MAP_SHARED, d->kfd, (off_t)dbase);
  if (q->db_page == MAP_FAILED) die("doorbell mmap: %s", strerror(errno));
  q->doorbell = (volatile uint64_t *)((uint8_t *)q->db_page + (c.doorbell_offset - dbase));
  if (getenv("HALO_DEBUG"))
    fprintf(stderr, "halo queue %u: ring %p+%zx gart %p eop %p cwsr %p+%zx karg %p+%zx sig %p\n", q->queue_id, q->ring.ptr, q->ring.size,
            q->gart.ptr, q->eop.ptr, q->cwsr.ptr, q->cwsr.size, q->karg.ptr, q->karg.size, q->sig.ptr);
  return q;
}

static void queue_destroy1(hd_queue *q) {
  struct kfd_ioctl_destroy_queue_args x = { .queue_id = q->queue_id };
  kio(q->d->kfd, AMDKFD_IOC_DESTROY_QUEUE, &x);
  munmap(q->db_page, 0x2000);
  hd_buf *bufs[] = { &q->ring, &q->gart, &q->eop, &q->cwsr, &q->karg, &q->sig };
  for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) hd_free(q->d, bufs[i]);
  free(q);
}
// The first command of a fresh queue sometimes faults in the CP on the rptr/wptr page (kernel 7.2 / gfx1151 after a GPU
// reset: GCVM permission fault from client CPF on VMID 8, dead queue). It is decided per process (every later queue of the
// process faults too), so probe the queue with a fence and, when it does not come back, re-exec the program: a new
// process gets a working VM most of the time. HALO_NO_REEXEC=1 disables it.
void hd_reexec(void);
static void reexec_self(void) { hd_reexec(); }
void hd_reexec(void) {
  const char *c = getenv("HALO_REEXEC");
  const int n = c ? atoi(c) : 0;
  if (n >= 100 || getenv("HALO_NO_REEXEC")) return;
  int fd = open("/proc/self/cmdline", O_RDONLY | O_CLOEXEC);   // the whole command line, any length / argument count
  if (fd < 0) return;
  size_t cap = 1 << 16, k = 0; char *buf = malloc(cap);
  for (;;) {
    const ssize_t r = read(fd, buf + k, cap - k - 1);
    if (r <= 0) break;
    k += (size_t)r;
    if (k + 1 >= cap) { cap *= 2; buf = realloc(buf, cap); }
  }
  close(fd);
  if (!k) return;
  buf[k] = 0;
  size_t na = 0, nc = 0; for (size_t i = 0; i < k; i++) nc += buf[i] == 0;
  char **av = malloc((nc + 2) * sizeof *av);
  for (char *p = buf; p < buf + k; p += strlen(p) + 1) av[na++] = p;
  av[na] = NULL;
  char v[16]; snprintf(v, sizeof v, "%d", n + 1); setenv("HALO_REEXEC", v, 1);
  if (getenv("HALO_DEBUG")) fprintf(stderr, "halo: queue faulted at start, re-exec %d\n", n + 1);
  execv("/proc/self/exe", av);
}
hd_queue *hd_queue_create(hd_dev *d) {
  hd_queue *q = queue_create1(d);
  if (getenv("HALO_QDELAY")) usleep((useconds_t)atoi(getenv("HALO_QDELAY")));
  hd_barrier(q);
  const uint64_t f = hd_submit(q);
  const double t0 = now_s();
  while (*q->fence_mem < f && now_s() - t0 < 0.25) _mm_pause();
  if (*q->fence_mem < f) {
    if (getenv("HALO_KEEP_DEAD")) { fprintf(stderr, "halo: queue faulted, holding its VMID\n"); for (;;) pause(); }   // tools/vmid_hog
    reexec_self(); die("the GPU queue does not answer (CP fault at start; see dmesg)");
  }
  q->koff = 0;
  return q;
}
// First GPU touch of every 4 KB page of the buffers (and of the queue's kernarg arena) with the caller's kernel
// touch(const void *p, uint64_t bytes) (one thread per page). A page fault there re-executes the process (see
// hd_queue_create): after the 2026-12-03 GPU reset, first accesses to fresh mappings sometimes fault.
void hd_probe(hd_queue *q, const hd_kernel *touch, const hd_buf *bufs, int n) {
  for (int i = -1; i < n; i++) {
    const hd_buf *b = i < 0 ? &q->karg : &bufs[i];
    if (!b->size) continue;
    struct { const void *p; uint64_t n; } a = { b->ptr, b->size };
    const uint64_t pages = (b->size + 4095) / 4096;
    hd_dispatch(q, touch, &a, sizeof a, (uint32_t)((pages + 255) / 256), 1, 1, 256, 1, 1);
  }
  const uint64_t f = hd_submit(q);
  q->probe = 1; hd_wait(q, f); q->probe = 0;
  if (*q->fence_mem < f) { hd_reexec(); die("GPU page fault while probing the buffers (see dmesg)"); }
}

void hd_queue_destroy(hd_queue *q) {
  hd_finish(q);
  struct kfd_ioctl_destroy_queue_args x = { .queue_id = q->queue_id };
  kio(q->d->kfd, AMDKFD_IOC_DESTROY_QUEUE, &x);
  munmap(q->db_page, 0x2000);
  hd_buf *bufs[] = { &q->ring, &q->gart, &q->eop, &q->cwsr, &q->karg, &q->sig };
  for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) hd_free(q->d, bufs[i]);
  free(q);
}

// =========================================================================
// graphs
// =========================================================================
hd_graph *hd_graph_begin(hd_queue *q) {
  if (q->rec) die("nested graph");
  hd_graph *g = calloc(1, sizeof *g);
  if (hd_alloc(q->d, GRAPH_IB, HD_MEM_UNCACHED, &g->ib)) die("graph ib");
  if (hd_alloc(q->d, GRAPH_KARG, HD_MEM_CACHED, &g->karg)) die("graph karg");
  q->rec = g;
  q->s_valid = 0;
  return g;
}

void hd_graph_end(hd_queue *q) {
  hd_graph *g = q->rec;
  // pad to 8 dwords (CP fetch granularity)
  while (g->dw & 7) { uint32_t nop = PKT3(PKT3_NOP, 0x3fff); emit(q, &nop, 1); }
  q->rec = NULL;
  q->s_valid = 0;
}

void hd_graph_launch(hd_queue *q, hd_graph *g) {
  stream_open(q);
  uint64_t a = (uint64_t)(uintptr_t)g->ib.ptr;
  uint32_t p[4] = { PKT3(PKT3_INDIRECT_BUFFER, 2), (uint32_t)a, (uint32_t)(a >> 32), g->dw | IB_VALID };
  emit(q, p, 4);
  q->s_valid = 0;
}

void hd_graph_destroy(hd_dev *d, hd_graph *g) { hd_free(d, &g->ib); hd_free(d, &g->karg); free(g); }

double hd_gpu_ticks_per_us(void) { return 100.0; }
