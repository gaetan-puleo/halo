// Direct access to the Strix Halo NPU (XDNA 2) through the amdxdna accel driver: no XRT. Step 0: what the device is.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <sys/ioctl.h>
#include <drm/amdxdna_accel.h>

static int fd;
static int get_info(uint32_t param, void *buf, uint32_t size) {
  struct amdxdna_drm_get_info a = { .param = param, .buffer_size = size, .buffer = (uint64_t)(uintptr_t)buf };
  return ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &a) ? -errno : 0;
}
int main(void) {
  fd = open("/dev/accel/accel0", O_RDWR | O_CLOEXEC);
  if (fd < 0) { perror("open /dev/accel/accel0"); return 1; }
  struct amdxdna_drm_query_aie_metadata m; int e;
  if ((e = get_info(DRM_AMDXDNA_QUERY_AIE_METADATA, &m, sizeof m))) printf("metadata: %s\n", strerror(-e));
  else printf("array: %u columns x %u rows (column size 0x%x), aie version %u.%u\n"
              "  core tiles: %u rows from row %u, %u dma channels, %u locks\n  mem tiles:  %u rows from row %u, %u dma channels, %u locks\n"
              "  shim tiles: %u rows from row %u, %u dma channels, %u locks\n", m.cols, m.rows, m.col_size, m.version.major, m.version.minor,
              m.core.row_count, m.core.row_start, m.core.dma_channel_count, m.core.lock_count, m.mem.row_count, m.mem.row_start, m.mem.dma_channel_count, m.mem.lock_count,
              m.shim.row_count, m.shim.row_start, m.shim.dma_channel_count, m.shim.lock_count);
  struct amdxdna_drm_query_clock_metadata c;
  if (!get_info(DRM_AMDXDNA_QUERY_CLOCK_METADATA, &c, sizeof c)) printf("clocks: %s %u MHz, %s %u MHz\n", c.mp_npu_clock.name, c.mp_npu_clock.freq_mhz, c.h_clock.name, c.h_clock.freq_mhz);
  struct amdxdna_drm_query_firmware_version f;
  if (!get_info(DRM_AMDXDNA_QUERY_FIRMWARE_VERSION, &f, sizeof f)) printf("firmware: %u.%u.%u.%u\n", f.major, f.minor, f.patch, f.build);
  struct amdxdna_drm_get_power_mode p;
  if (!get_info(DRM_AMDXDNA_GET_POWER_MODE, &p, sizeof p)) printf("power mode: %u (0 default, 1 low, 2 medium, 3 high, 4 turbo)\n", p.power_mode);
  struct amdxdna_drm_get_resource_info r;
  if ((e = get_info(DRM_AMDXDNA_QUERY_RESOURCE_INFO, &r, sizeof r))) printf("resource info: %s\n", strerror(-e));
  else printf("resources: clock max %lu, tops max %lu (current %lu), tasks max %lu (current %lu)\n", (unsigned long)r.npu_clk_max, (unsigned long)r.npu_tops_max,
              (unsigned long)r.npu_tops_curr, (unsigned long)r.npu_task_max, (unsigned long)r.npu_task_curr);
  struct amdxdna_drm_query_sensor s;
  if (!get_info(DRM_AMDXDNA_QUERY_SENSORS, &s, sizeof s)) printf("sensor: %s = %u %s (10^%d)\n", s.label, s.input, s.units, s.unitm);
  return 0;
}
