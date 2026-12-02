# halo — Strix Halo (gfx1151) only.
CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -march=znver5 -Iinclude
GPUCC   ?= /opt/rocm/llvm/bin/clang
GPUFLAGS = -x hip --cuda-device-only --offload-arch=gfx1151 -nogpulib -nogpuinc --no-gpu-bundle-output \
           -O3 -std=c++20 -ffast-math -fgpu-flush-denormals-to-zero -mcode-object-version=5

B := build

all: $(B)/libhalo.a $(B)/smoke $(B)/test.hsaco

$(B):
	mkdir -p $(B)

$(B)/halo.o: src/halo.c src/gfx1151.h include/halo.h | $(B)
	$(CC) $(CFLAGS) -c $< -o $@

$(B)/libhalo.a: $(B)/halo.o
	ar rcs $@ $^

$(B)/smoke: tests/smoke.c $(B)/libhalo.a
	$(CC) $(CFLAGS) $< -L$(B) -lhalo -o $@

$(B)/%.hsaco: kernels/%.hip kernels/halo_dev.h | $(B)
	$(GPUCC) $(GPUFLAGS) $< -o $@

$(B)/%.s: kernels/%.hip kernels/halo_dev.h | $(B)
	$(GPUCC) $(GPUFLAGS) -S $< -o $@

clean:
	rm -rf $(B)

.PHONY: all clean
