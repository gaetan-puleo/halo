// Which mmap flavours of a file can be made GPU-visible via KFD userptr?
#define _GNU_SOURCE
#include "halo.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

int main(int argc, char **argv) {
  hd_dev *d = hd_open();
  int fd = open(argv[1], O_RDONLY);
  size_t sz = 256ul << 20;
  struct { const char *name; int prot, flags; } v[] = {
    { "SHARED  PROT_READ", PROT_READ, MAP_SHARED },
    { "PRIVATE PROT_READ", PROT_READ, MAP_PRIVATE },
    { "PRIVATE PROT_RW  ", PROT_READ | PROT_WRITE, MAP_PRIVATE },
  };
  for (unsigned i = 0; i < 3; i++) {
    void *p = mmap(NULL, sz, v[i].prot, v[i].flags | MAP_POPULATE, fd, 0);
    hd_buf b; int r = hd_register(d, p, sz, &b);
    printf("%s -> %d (%s)\n", v[i].name, r, r ? strerror(-r) : "ok");
    if (!r) hd_free(d, &b);
    munmap(p, sz);
  }
  return 0;
}
