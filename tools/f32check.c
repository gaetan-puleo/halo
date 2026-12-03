// which F32 tensors of a split GGUF hold bf16-exact values (low 16 bits zero)? f32check model-00001-of-0000N.gguf
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const uint8_t *gp;
static uint64_t rd64(void) { uint64_t v; memcpy(&v, gp, 8); gp += 8; return v; }
static uint32_t rd32(void) { uint32_t v; memcpy(&v, gp, 4); gp += 4; return v; }
static void skip(uint32_t ty) {
  static const int sz[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
  if (ty == 8) { uint64_t n = rd64(); gp += n; }
  else if (ty == 9) { uint32_t et = rd32(); uint64_t n = rd64(); for (uint64_t i = 0; i < n; i++) skip(et); }
  else gp += sz[ty];
}
int main(int argc, char **argv) {
  const char *p = strstr(argv[1], "-00001-of-"); const int ns = atoi(p + 10);
  for (int s = 0; s < ns; s++) {
    char path[4096]; snprintf(path, sizeof path, "%.*s-%05d-of-%s", (int)(p - argv[1]), argv[1], s + 1, p + 10);
    FILE *f = fopen(path, "rb"); static uint8_t hdr[64 << 20]; fread(hdr, 1, sizeof hdr, f); gp = hdr + 8;
    const uint64_t nt = rd64(), nkv = rd64(); uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; i++) { uint64_t kl = rd64(); const char *k = (const char *)gp; gp += kl; uint32_t ty = rd32();
      if (kl == 17 && !memcmp(k, "general.alignment", 17)) { align = rd32(); } else skip(ty); }
    struct { char n[96]; uint64_t cnt, off; uint32_t ty; } *T = calloc(nt, sizeof *T);
    for (uint64_t i = 0; i < nt; i++) { uint64_t nl = rd64(); snprintf(T[i].n, 96, "%.*s", (int)nl, gp); gp += nl; uint32_t nd = rd32(); T[i].cnt = 1;
      for (uint32_t d = 0; d < nd; d++) T[i].cnt *= rd64(); T[i].ty = rd32(); T[i].off = rd64(); }
    const uint64_t base = ((uint64_t)(gp - hdr) + align - 1) / align * align;
    for (uint64_t i = 0; i < nt; i++) {
      if (T[i].ty != 0 || T[i].cnt < 1024) continue;
      if (!strstr(T[i].n, "blk.3.") && !strstr(T[i].n, "blk.4.")) continue;
      uint32_t *a = malloc(T[i].cnt * 4); fseek(f, (long)(base + T[i].off), SEEK_SET); fread(a, 4, T[i].cnt, f);
      uint64_t nz = 0; for (uint64_t j = 0; j < T[i].cnt; j++) nz += (a[j] & 0xffff) != 0;
      printf("%-40s %9lu values, %9lu not bf16-exact\n", T[i].n, (unsigned long)T[i].cnt, (unsigned long)nz);
      free(a);
    }
    fclose(f);
  }
  return 0;
}
