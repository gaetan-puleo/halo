// Device-side header for halo kernels. Compiled as HIP device-only with no HIP headers/runtime:
//   clang -x hip --cuda-device-only --offload-arch=gfx1151 -nogpulib -nogpuinc
// Kernels must not use scratch (the loader refuses them) and are always wave32.
#pragma once

#define HD_KERNEL       extern "C" __attribute__((global)) __attribute__((visibility("default")))
#define HD_BLOCK(n)     __attribute__((amdgpu_flat_work_group_size(n, n)))
#define HD_DEV          __attribute__((device)) static inline __attribute__((always_inline))
#define HD_SHARED       __attribute__((shared))
#define HD_RESTRICT     __restrict__

typedef signed char        i8;
typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef int                i32;
typedef _Float16           f16;
typedef float              f32;
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
typedef f32 f32x4 __attribute__((ext_vector_type(4)));

HD_DEV u32 tid()  { return __builtin_amdgcn_workitem_id_x(); }
HD_DEV u32 tidy() { return __builtin_amdgcn_workitem_id_y(); }
HD_DEV u32 bid()  { return __builtin_amdgcn_workgroup_id_x(); }
HD_DEV u32 bidy() { return __builtin_amdgcn_workgroup_id_y(); }
HD_DEV u32 bidz() { return __builtin_amdgcn_workgroup_id_z(); }
HD_DEV u32 lane() { return __builtin_amdgcn_mbcnt_lo(~0u, 0u); }   // wave32
HD_DEV void sync() {   // == __syncthreads: release LDS/global writes, barrier, acquire
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

template <typename T> HD_DEV T ld_nt(const T *p) { return __builtin_nontemporal_load(p); }
template <typename T> HD_DEV void st_nt(T *p, T v) { __builtin_nontemporal_store(v, p); }
