// Keeps a GPU process whose first queue faulted alive (HALO_KEEP_DEAD), so that its VMID is not handed to other
// processes. Exit status 0 = this process got a working queue (caller retries), it never returns otherwise.
#include "halo.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int main(void) {
  setenv("HALO_KEEP_DEAD", "1", 1); setenv("HALO_NO_REEXEC", "1", 1);
  hd_dev *d = hd_open();
  hd_queue *q = hd_queue_create(d);   // a faulting queue never returns (the library holds it)
  (void)q;
  return 0;                            // this process got a working queue: nothing to hold
}
