#!/usr/bin/env python3
"""Generate engine/ink_gemm.s: the prefill dense GEMM in hand-scheduled gfx1151 assembly.

k_gemm_as(const bf16 *Xb, const bf16 *Wt, f32 *Y, u32 T, u32 N, u32 K, u32 ldy)
  Y[m][n] = sum_k Xb[m][k] * Wt[n][k]   (Xb: [T][K] bf16, Wt: [N][K] bf16, Y: f32 with row stride ldy)
Same tiling and the same per-element accumulation order as k_gemm_bb (ink.hip), so the result is bit-identical:
128 x 128 tile per 256-thread workgroup, 8 waves of 64 x 32, K blocks of 64 staged in LDS, one WMMA 16x16x16 per
(16-row, 16-col, 16-k) step in increasing k.

What the hand scheduling changes (the compiler kept 40 fragments live, 160 VGPRs, so it could only prefetch one block):
  - global prefetch two K blocks ahead (two register sets of 8 x b128), so the DRAM latency is covered by two blocks
    of WMMA instead of one;
  - LDS fragments double-buffered per 16-k step (48 + 48 VGPRs): the reads of step s+1 run under the WMMAs of step s;
  - rows past T / N are clamped to the last row instead of predicated (their outputs are never stored): no exec
    branching in the loop; the prefetch past the last block re-reads block 0 (valid memory, unused).
Requires K % 128 == 0 (two K blocks per loop iteration).
"""
import sys

BK = 64
LDW = BK + 8                 # LDS row stride in bf16 (same padding as k_gemm_bb)
ROWB = LDW * 2               # 144 bytes
BOFF = 128 * ROWB            # B tile after A tile: 18432
LDS = 2 * BOFF               # 36864

# VGPR map
ACC = 0                      # v[0:63]: acc(i, j) = v[(i*2+j)*8 : +8], i = 0..3 (16-row frags), j = 0..1 (16-col frags)
F = [64, 112]                # two fragment sets: A0..A3 at +0,+8,+16,+24, B0,B1 at +32,+40
R = [160, 192]               # two global prefetch sets: A data +0..15 (4 x b128), B data +16..31
VS, VFA, VFB, VGA, VGB, VT, VM, VY, VX = 224, 225, 226, 227, 228, 229, 230, 231, 232
NVGPR = 240

# SGPR map
# s[0:1] kernarg ptr, s2 wg x, s3 wg y
# s[4:5] Xb, s[6:7] Wt, s[8:9] Y, s10 T, s11 N, s12 K, s13 ldy
# s[14:15] next A block to prefetch, s[16:17] next B block, s18 index of the block to prefetch, s19 nb (K / 64)
# s[20:21] / s[22:23] prefetch bases (selected), s24 loop count, s25 m0, s26 n0, s27 2*ldy*4, s28 / s29 n-valid masks
NSGPR = 32

out = []
def e(x=""): out.append(x)

def afrag(fs, i): return F[fs] + i * 8
def bfrag(fs, j): return F[fs] + 32 + j * 8
def acc(i, j): return ACC + (i * 2 + j) * 8
def vr(a, n): return f"v[{a}:{a + n - 1}]"

import os
EXP = set(os.environ.get("GEMM_EXP", "").split(","))
NFL = 6 if "half" in EXP else 12   # ds loads per fragment set (experiment: half = wrong results, timing only)

def load_frags(fs, kk):
    if "nolds" in EXP: return
    # 12 x ds_load_b128: A_i rows (wm*64 + i*16 + l&15), B_j rows (wn*32 + j*16 + l&15), k = kk..kk+15
    for i in range(4):
        o = i * 16 * ROWB + kk * 2
        e(f"\tds_load_b128 {vr(afrag(fs, i), 4)}, v{VFA} offset:{o}")
        if "half" not in EXP: e(f"\tds_load_b128 {vr(afrag(fs, i) + 4, 4)}, v{VFA} offset:{o + 16}")
    for j in range(2):
        o = j * 16 * ROWB + kk * 2
        e(f"\tds_load_b128 {vr(bfrag(fs, j), 4)}, v{VFB} offset:{o}")
        if "half" not in EXP: e(f"\tds_load_b128 {vr(bfrag(fs, j) + 4, 4)}, v{VFB} offset:{o + 16}")

def mma(fs):
    if "nowmma" in EXP: return
    for i in range(4):
        for j in range(2):
            a = acc(i, j)
            e(f"\tv_wmma_f32_16x16x16_bf16 {vr(a, 8)}, {vr(afrag(fs, i), 8)}, {vr(bfrag(fs, j), 8)}, {vr(a, 8)}")

def gload(rs, sa, sb):
    for c in range(4):
        e(f"\tglobal_load_b128 {vr(R[rs] + c * 4, 4)}, v{VGA}, s[{sa}:{sa + 1}] offset:{c * 16}")
    for c in range(4):
        e(f"\tglobal_load_b128 {vr(R[rs] + 16 + c * 4, 4)}, v{VGB}, s[{sb}:{sb + 1}] offset:{c * 16}")

def block(rs):
    e(f"\t; ---- K block from prefetch set {rs}")
    e("\ts_waitcnt vmcnt(8)" if "noload" not in EXP else "\ts_waitcnt vmcnt(0)")   # this set has arrived (the other set may still be in flight)
    if "nobar" not in EXP: e("\ts_barrier")       # every wave is done reading the previous block from LDS
    for c in range(4):
        e(f"\tds_store_b128 v{VS}, {vr(R[rs] + c * 4, 4)} offset:{c * 16}")
    for c in range(4):
        e(f"\tds_store_b128 v{VS}, {vr(R[rs] + 16 + c * 4, 4)} offset:{BOFF + c * 16}")
    e("\ts_waitcnt lgkmcnt(0)")                # stores done: the set registers are free, the tile is in LDS
    # prefetch block s18 into this set (block 0 again once past the end: valid memory, never used)
    e("\ts_cmp_lt_u32 s18, s19")
    e("\ts_cselect_b64 s[20:21], s[14:15], s[4:5]")
    e("\ts_cselect_b64 s[22:23], s[16:17], s[6:7]")
    if "noload" not in EXP: gload(rs, 20, 22)
    e("\ts_add_u32 s14, s14, 128")
    e("\ts_addc_u32 s15, s15, 0")
    e("\ts_add_u32 s16, s16, 128")
    e("\ts_addc_u32 s17, s17, 0")
    e("\ts_add_u32 s18, s18, 1")
    if "nobar" not in EXP: e("\ts_barrier")       # the tile is visible to every wave
    load_frags(0, 0)
    load_frags(1, 16)
    e(f"\ts_waitcnt lgkmcnt({0 if 'nolds' in EXP else NFL})")
    mma(0)
    load_frags(0, 32)
    e(f"\ts_waitcnt lgkmcnt({0 if 'nolds' in EXP else NFL})")
    mma(1)
    load_frags(1, 48)
    e(f"\ts_waitcnt lgkmcnt({0 if 'nolds' in EXP else NFL})")
    mma(0)
    e("\ts_waitcnt lgkmcnt(0)")
    mma(1)

name = "k_gemm_as"
e('\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"')
e("\t.amdhsa_code_object_version 6")
e("\t.text")
e(f"\t.globl {name}")
e("\t.p2align 8")
e(f"\t.type {name},@function")
e(f"{name}:")
# ---- prologue
e("\ts_load_b256 s[4:11], s[0:1], 0x0")
e("\ts_load_b64 s[12:13], s[0:1], 0x20")
e(f"\tv_and_b32 v{VT}, 0x3ff, v0")
e("\ts_waitcnt lgkmcnt(0)")
e("\ts_lshl_b32 s25, s2, 7")                   # m0
e("\ts_lshl_b32 s26, s3, 7")                   # n0
if "cached" in EXP:   # experiment: every workgroup reads tile (0, 0) (all cache hits), wrong results
    e("\ts_mov_b32 s25, 0")
    e("\ts_mov_b32 s26, 0")
e("\ts_lshr_b32 s19, s12, 6")                  # nb = K / 64
# LDS store address: (t/2) * 144 + (t%2) * 64
e(f"\tv_lshrrev_b32 v{VX}, 1, v{VT}")
e(f"\tv_mul_u32_u24 v{VS}, {ROWB}, v{VX}")
e(f"\tv_and_b32 v{VM}, 1, v{VT}")
e(f"\tv_lshl_add_u32 v{VS}, v{VM}, 6, v{VS}")
# global A offset: min(m0 + t/2, T-1) * K * 2 + (t%2) * 64 ; B: min(n0 + t/2, N-1) * K * 2 + (t%2) * 64
e("\ts_sub_u32 s20, s10, 1")
e("\ts_sub_u32 s21, s11, 1")
e("\ts_lshl_b32 s22, s12, 1")                  # K * 2
e(f"\tv_add_nc_u32 v{VGA}, s25, v{VX}")
e(f"\tv_min_u32 v{VGA}, s20, v{VGA}")
e(f"\tv_mul_lo_u32 v{VGA}, v{VGA}, s22")
e(f"\tv_lshl_add_u32 v{VGA}, v{VM}, 6, v{VGA}")
e(f"\tv_add_nc_u32 v{VGB}, s26, v{VX}")
e(f"\tv_min_u32 v{VGB}, s21, v{VGB}")
e(f"\tv_mul_lo_u32 v{VGB}, v{VGB}, s22")
e(f"\tv_lshl_add_u32 v{VGB}, v{VM}, 6, v{VGB}")
# fragment bases: A (wm*64 + l&15) * 144, B 18432 + (wn*32 + l&15) * 144 ; w = t/32, wm = w/4, wn = w%4
e(f"\tv_and_b32 v{VX}, 15, v{VT}")               # l & 15
e(f"\tv_lshrrev_b32 v{VM}, 7, v{VT}")            # wm = (t / 32) / 4
e(f"\tv_lshl_add_u32 v{VFA}, v{VM}, 6, v{VX}")
e(f"\tv_mul_u32_u24 v{VFA}, {ROWB}, v{VFA}")
e(f"\tv_lshrrev_b32 v{VM}, 5, v{VT}")
e(f"\tv_and_b32 v{VM}, 3, v{VM}")                # wn
e(f"\tv_lshl_add_u32 v{VFB}, v{VM}, 5, v{VX}")
e(f"\tv_mul_u32_u24 v{VFB}, {ROWB}, v{VFB}")
e(f"\tv_add_nc_u32 v{VFB}, {BOFF}, v{VFB}")
# prefetch blocks 0 and 1, then s[14:15] / s[16:17] -> block 2, s18 = 2
gload(0, 4, 6)
e("\ts_add_u32 s20, s4, 128")
e("\ts_addc_u32 s21, s5, 0")
e("\ts_add_u32 s22, s6, 128")
e("\ts_addc_u32 s23, s7, 0")
gload(1, 20, 22)
e("\ts_add_u32 s14, s4, 256")
e("\ts_addc_u32 s15, s5, 0")
e("\ts_add_u32 s16, s6, 256")
e("\ts_addc_u32 s17, s7, 0")
e("\ts_mov_b32 s18, 2")
e("\ts_lshr_b32 s24, s19, 1")                  # loop count = nb / 2
for r in range(ACC, ACC + 64):
    e(f"\tv_mov_b32 v{r}, 0")
e(".Lloop:")
block(0)
block(1)
e("\ts_sub_u32 s24, s24, 1")
e("\ts_cmp_lg_u32 s24, 0")
e("\ts_cbranch_scc1 .Lloop")
e("\ts_waitcnt vmcnt(0)")
# ---- epilogue: row m = m0 + wm*64 + (l>>4) + 2*idx (idx = i*8 + v), col n = n0 + wn*32 + (l&15) + 16*j
e(f"\tv_lshrrev_b32 v{VX}, 7, v{VT}")            # wm
e(f"\tv_lshl_add_u32 v{VM}, v{VX}, 6, s25")
e(f"\tv_bfe_u32 v{VX}, v{VT}, 4, 1")             # (l >> 4) = bit 4 of t
e(f"\tv_add_nc_u32 v{VM}, v{VM}, v{VX}")         # m for idx 0
e(f"\tv_lshrrev_b32 v{VX}, 5, v{VT}")
e(f"\tv_and_b32 v{VX}, 3, v{VX}")                # wn
e(f"\tv_lshl_add_u32 v{VX}, v{VX}, 5, s26")
e(f"\tv_and_b32 v{VY}, 15, v{VT}")
e(f"\tv_add_nc_u32 v{VX}, v{VX}, v{VY}")         # n for j = 0
e(f"\tv_cmp_gt_u32 vcc_lo, s11, v{VX}")
e("\ts_mov_b32 s28, vcc_lo")
e(f"\tv_add_nc_u32 v{VY}, 16, v{VX}")
e(f"\tv_cmp_gt_u32 vcc_lo, s11, v{VY}")
e("\ts_mov_b32 s29, vcc_lo")
e("\ts_lshl_b32 s20, s13, 2")                  # ldy * 4
e("\ts_lshl_b32 s27, s13, 3")                  # 2 rows
e(f"\tv_mul_lo_u32 v{VY}, v{VM}, s20")
e(f"\tv_lshl_add_u32 v{VY}, v{VX}, 2, v{VY}")    # byte offset of (m, n)
for idx in range(0 if "nostore" in EXP else 32):
    i, v = idx // 8, idx % 8
    e(f"\tv_cmp_gt_u32 vcc_lo, s10, v{VM}")
    e("\ts_and_b32 exec_lo, vcc_lo, s28")
    e(f"\tglobal_store_b32 v{VY}, v{acc(i, 0) + v}, s[8:9]")
    e("\ts_and_b32 exec_lo, vcc_lo, s29")
    e(f"\tglobal_store_b32 v{VY}, v{acc(i, 1) + v}, s[8:9] offset:64")
    e("\ts_mov_b32 exec_lo, -1")
    e(f"\tv_add_nc_u32 v{VM}, 2, v{VM}")
    e(f"\tv_add_nc_u32 v{VY}, s27, v{VY}")
e("\ts_endpgm")
e(f".Lfunc_end_{name}:")
e(f"\t.size {name}, .Lfunc_end_{name}-{name}")
e("")
e("\t.rodata")
e("\t.p2align 6")
e(f"\t.amdhsa_kernel {name}")
for k, v in [("group_segment_fixed_size", LDS), ("private_segment_fixed_size", 0), ("kernarg_size", 40),
             ("user_sgpr_count", 2), ("user_sgpr_kernarg_segment_ptr", 1), ("wavefront_size32", 1),
             ("system_sgpr_workgroup_id_x", 1), ("system_sgpr_workgroup_id_y", 1), ("system_vgpr_workitem_id", 0),
             ("next_free_vgpr", NVGPR), ("next_free_sgpr", NSGPR), ("reserve_vcc", 1),
             ("float_denorm_mode_32", 3), ("float_denorm_mode_16_64", 3), ("workgroup_processor_mode", 1),
             ("memory_ordered", 1), ("forward_progress", 1)]:
    e(f"\t\t.amdhsa_{k} {v}")
e("\t.end_amdhsa_kernel")
e("")
e("\t.amdgpu_metadata")
e("---")
e("amdhsa.kernels:")
e("  - .args:")
for off, kind in [(0, "global_buffer"), (8, "global_buffer"), (16, "global_buffer")]:
    e(f"      - .address_space: global\n        .offset: {off}\n        .size: 8\n        .value_kind: {kind}")
for off in (24, 28, 32, 36):
    e(f"      - .offset: {off}\n        .size: 4\n        .value_kind: by_value")
e(f"""    .group_segment_fixed_size: {LDS}
    .kernarg_segment_align: 8
    .kernarg_segment_size: 40
    .max_flat_workgroup_size: 256
    .name: {name}
    .private_segment_fixed_size: 0
    .sgpr_count: {NSGPR}
    .symbol: {name}.kd
    .vgpr_count: {NVGPR}
    .wavefront_size: 32
    .workgroup_processor_mode: 1
amdhsa.target: amdgcn-amd-amdhsa--gfx1151
amdhsa.version:
  - 1
  - 2
...""")
e("\t.end_amdgpu_metadata")

text = "\n".join(out) + "\n"
if len(sys.argv) > 3:   # more kernels for the same code object (gen_moe_asm.py): their text, their metadata entries
    text = text.replace("\t.amdgpu_metadata\n", open(sys.argv[2]).read() + "\t.amdgpu_metadata\n").replace("amdhsa.target:", open(sys.argv[3]).read() + "amdhsa.target:")
open(sys.argv[1] if len(sys.argv) > 1 else "engine/ink_gemm.s", "w").write(text)
