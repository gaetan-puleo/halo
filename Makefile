# halo — Strix Halo (gfx1151) only.
CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -march=znver5 -Iinclude
GPUCC   ?= /opt/rocm/llvm/bin/clang
GPUFLAGS = -x hip --cuda-device-only --offload-arch=gfx1151 -nogpulib -nogpuinc --no-gpu-bundle-output \
           -O3 -std=c++20 -ffast-math -fgpu-flush-denormals-to-zero -mcode-object-version=5 \
           -Xclang -target-feature -Xclang -real-true16

B := build
LLAMA_UP ?= $(HOME)/dev/llama_upstream

all: $(B)/libhalo.a $(B)/smoke $(B)/test.hsaco engine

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

# ---- engine: Qwen3.5-0.8B
LLAMA ?= $(HOME)/dev/wt_master
engine: $(B)/q35 $(B)/q35.hsaco $(B)/q35p.hsaco $(B)/ref

$(B)/q35: engine/q35.c engine/q35.h $(B)/libhalo.a
	$(CC) $(CFLAGS) $(Q35DEFS) -Iengine -I$(LLAMA)/include -I$(LLAMA)/ggml/include $< -L$(B) -lhalo -lm -L$(LLAMA)/build/bin -lllama -Wl,-rpath,$(LLAMA)/build/bin -o $@

$(B)/vmid_hog: tools/vmid_hog.c $(B)/libhalo.a
	$(CC) $(CFLAGS) $< -L$(B) -lhalo -lm -o $@

q38: $(B)/q38 $(B)/q38.hsaco

$(B)/q38: engine/q38.c engine/q38.h engine/q38_serve.h $(B)/libhalo.a
	$(CC) $(CFLAGS) -fopenmp -pthread -Iengine -I$(LLAMA_UP)/include -I$(LLAMA_UP)/ggml/include $< -L$(B) -lhalo -lm -L$(LLAMA_UP)/build/bin -lllama -Wl,-rpath,$(LLAMA_UP)/build/bin -o $@

$(B)/q38.hsaco: engine/q38.hip engine/q38.h kernels/halo_dev.h | $(B)
	$(GPUCC) $(GPUFLAGS) $< -o $@

$(B)/q35.hsaco: engine/q35.hip engine/q35.h kernels/halo_dev.h | $(B)
	$(GPUCC) $(GPUFLAGS) $< -o $@

$(B)/q35p.hsaco: engine/q35p.hip engine/q35.h kernels/halo_dev.h | $(B)
	$(GPUCC) $(GPUFLAGS) $< -o $@

$(B)/ref_up: engine/ref.cpp | $(B)
	g++ -O2 -I$(LLAMA_UP)/include -I$(LLAMA_UP)/ggml/include $< -L$(LLAMA_UP)/build/bin -lllama -Wl,-rpath,$(LLAMA_UP)/build/bin -o $@

$(B)/ref: engine/ref.cpp | $(B)
	g++ -O2 -I$(LLAMA)/include -I$(LLAMA)/ggml/include $< -L$(LLAMA)/build/bin -lllama -Wl,-rpath,$(LLAMA)/build/bin -o $@

# ---- engine: Inkling-2-Mini (inkling2_loop)
ink: $(B)/ink $(B)/ink.hsaco $(B)/ink_asm.hsaco $(B)/ref_up

$(B)/ink: engine/ink.c engine/ink.h engine/ink_serve.h $(B)/libhalo.a
	$(CC) $(CFLAGS) -fopenmp -pthread -Iengine -I$(LLAMA_UP)/include -I$(LLAMA_UP)/ggml/include $< -L$(B) -lhalo -lm -L$(LLAMA_UP)/build/bin -lllama -Wl,-rpath,$(LLAMA_UP)/build/bin -o $@

$(B)/ink_asm.hsaco: engine/gen_gemm_asm.py engine/gen_moe_asm.py | $(B)
	python3 engine/gen_moe_asm.py $(B)/ink_moe.s $(B)/ink_moe.meta
	python3 engine/gen_gemm_asm.py $(B)/ink_gemm.s $(B)/ink_moe.s $(B)/ink_moe.meta
	$(GPUCC) -target amdgcn-amd-amdhsa -mcpu=gfx1151 -nostdlib $(B)/ink_gemm.s -o $@

$(B)/ink.hsaco: engine/ink.hip engine/ink.h kernels/halo_dev.h | $(B)
	$(GPUCC) $(GPUFLAGS) $< -o $@

$(B)/wbench: tools/wbench.c $(B)/libhalo.a
	$(CC) $(CFLAGS) $< -L$(B) -lhalo -lm -o $@

$(B)/wbench2: tools/wbench2.c $(B)/libhalo.a
	$(CC) $(CFLAGS) $< -L$(B) -lhalo -lm -o $@

$(B)/wbench3: tools/wbench3.c $(B)/libhalo.a
	$(CC) $(CFLAGS) $< -L$(B) -lhalo -lm -o $@

$(B)/wbench4: tools/wbench4.c $(B)/libhalo.a
	$(CC) $(CFLAGS) $< -L$(B) -lhalo -lm -o $@

$(B)/wmma_round: tools/wmma_round.c $(B)/libhalo.a
	$(CC) $(CFLAGS) -mf16c -mfma $< -L$(B) -lhalo -lm -o $@

$(B)/wbench6: tools/wbench6.c $(B)/libhalo.a
	$(CC) $(CFLAGS) $< -L$(B) -lhalo -lm -o $@

$(B)/lbench: tools/lbench.c $(B)/libhalo.a kernels/lbench.hip kernels/halo_dev.h
	$(CC) $(CFLAGS) $< -L$(B) -lhalo -lm -o $@
	$(GPUCC) $(GPUFLAGS) kernels/lbench.hip -o $(B)/lbench.hsaco

$(B)/wbench5: tools/wbench5.c $(B)/libhalo.a
	$(CC) $(CFLAGS) -mavx512f $< -L$(B) -lhalo -lm -lpthread -o $@

# NPU tools (need the amdxdna driver headers and the IOMMU; see docs/NPU.md)
npu: $(B)/npu0 $(B)/npu1 $(B)/npu2
$(B)/npu0: npu/npu0.c | $(B)
	$(CC) -O2 -Wall $< -o $@
$(B)/npu%: npu/npu%.c npu/npu.h | $(B)
	$(CC) -O2 -Wall $< -o $@
