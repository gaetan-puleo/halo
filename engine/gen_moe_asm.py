#!/usr/bin/env python3
"""Generate the NVFP4 expert GEMM of the prefill in hand-scheduled gfx1151 assembly (appended to the asm code object).

k_moe_dn_as / k_moe_gu_as: full 128-row tiles of one expert x C output rows, waves of 64 x 32.
  WN = 4: C = 128, 256 threads = 8 waves (names ..._as);  WN = 8: C = 256, 512 threads = 16 waves (names ..._as16)
  out[row][n] = escale[e] * sum over 32-wide K blocks of xd[row][block] * (sum_k xh[row][k] * w[n][k])
Same per-element arithmetic as moe_mm<1, ...> of ink.hip (bit-identical): weights decoded to f16 (exact), activations as
f16 (exact copies of the q8 values), per 32-wide block two WMMA f16 steps from a zero accumulator, then acc += part * xd
(fused), in increasing k; the result times the expert scale. gate_up: SITU + q8 in the epilogue.

What decides the speed is the number of waves a compute unit runs at once (tools/wbench6.c): a workgroup of 8 waves runs
4 at once per CU with <= 96 VGPRs and <= 16 KB of LDS, 2 with <= 192 VGPRs and <= 32 KB, 1 above. With few waves the
barriers and the LDS latencies are idle time. Hence: 181 VGPRs (the decode buffers alias the registers of the compute
phase), and with WN = 8 one staging of the activations serves 16 waves (61 KB of LDS: 16 waves per CU instead of 8).

args: W, escale, off, lst, tl, xh, xd, out, N, K, ntl      (xh: f16 [assignment][K], xd: f32 [assignment][K / 32];
      tl: the 16-byte tile records of k_moe_tiles; escale, off, ntl are not read)
"""
import sys, os
# Timing experiments (wrong results): MOE_VARS="x1:nowmma,nofmac;x16:nodec" adds the kernels k_moe_gu_x1, k_moe_dn_x1, ...
# built with those knobs (a name ending in 16: the 16-wave shape); INK_MOE_X=x1,x16 runs them before the real kernels on
# scratch outputs (the routing is unchanged: knobs applied to the real kernels change the results, hence the routing of
# the next layers and the number of full tiles, which once made the loads look expensive).
# knobs: nowmma nodec nofmac nobar nobar1 nofrag nofraga nofragb noxs nostage nostore noepi lds=N
EXP = set()

BK = 64
ROWB = (BK + 8) * 2          # 144 bytes per LDS row
LE_PAD = 1
NVB = 36

# acc(i, j): 64; part of one row tile: 16; B fragments of the two 16-k steps of a half: 32; A fragments of one row tile,
# two steps: 16; zero: 8; block scales of one row tile: 8
ACC, PART, FRB, FRA, ZERO, XS = 0, 64, 80, 112, 128, 136
RQ, RS = 144, 148            # nibbles / scale bytes of the next block
VT, VS, VSB, VXS, VFA, VFB, VXL, VGA, VGB, VXD, VRR, VZ, VWM, PC1, PC2 = range(149, 164)
RA, RX = 164, 180            # activations / block scale of the next block (loaded under the compute phase)
NVGPR = 181
# outside the compute phase its registers are free: decoded weights, temporaries
BP, TMP = FRB, FRB + 16
VC3 = TMP + 15
NSGPR = 58
# SGPR: s[0:1] kernarg, s2 n-tile, s3 tile
# s[4:5] W, s[6:7] escale, s[8:9] off, s[10:11] lst, s[12:13] tl, s[14:15] xh, s[16:17] xd, s[18:19] out, s20 N, s21 K, s[22:23] ntl
# s24 nb, s25 tv / e, s26 m0 / tmp, s27 off[e] + m0, s28 escale bits, s29 next block
# s[30:31] / s[32:33] / s[34:35] A, B, xd bases of the next block, s[36:41] selected, s42 loop, s43 n0, s44 N * 4
# s50 rows of the tile (1..128), s51 row tiles of the wave with rows (0..4), s56 row group of the wave in the gate_up epilogue

out = []
def e(x=""): out.append(x)
def vr(a, n): return f"v[{a}:{a + n - 1}]"
def acc(i, j): return ACC + (i * 2 + j) * 8
def part(j): return PART + j * 8
T = lambda k: f"v{TMP + k}"

class Pending:
    """LDS loads return in order: wait for a tag = lgkmcnt(number of loads issued after it)"""
    def __init__(self): self.q = []
    def issue(self, tag, n): self.q.append((tag, n))
    def need(self, *tags):
        idx = max([i for i, (t, _) in enumerate(self.q) if t in tags], default=-1)
        if idx < 0: return
        e("\ts_waitcnt lgkmcnt(%d)" % sum(n for (_, n) in self.q[idx + 1:]))
        self.q = self.q[idx + 1:]

def lut_entry(x):
    """scale code x (register T(0)) -> byte tables LBlo, LBhi, HBlo, HBhi in T(10..13): the low / high bytes of the f16
    values {0, s, 2s, 3s, 4s, 6s, 8s, 12s} indexed by the magnitude code (s or 3s with an exponent bump)"""
    x, e4, m3, s16, t16, nz, sl, sh, tl, th, LBlo, LBhi, HBlo, HBhi, tmp = [T(k) for k in range(15)]
    e(f"\tv_bfe_u32 {e4}, {x}, 3, 4")
    e(f"\tv_and_b32 {m3}, 7, {x}")
    # normal: ((e4 + 7) << 10) | (m3 << 7); e4 == 0: m3 * 2^-10 as f16 (high byte from a table); 0x7f: 0
    e(f"\tv_add_nc_u32 {s16}, 7, {e4}")
    e(f"\tv_lshlrev_b32 {s16}, 10, {s16}")
    e(f"\tv_lshlrev_b32 {tmp}, 7, {m3}")
    e(f"\tv_or_b32 {s16}, {s16}, {tmp}")
    e(f"\tv_mov_b32 {tmp}, 0x1a181400")
    e(f"\tv_mov_b32 {t16}, 0x1f1e1d1c")
    e(f"\tv_perm_b32 {tmp}, {t16}, {tmp}, {m3}")
    e(f"\tv_and_b32 {tmp}, 0xff, {tmp}")
    e(f"\tv_lshlrev_b32 {tmp}, 8, {tmp}")
    e(f"\tv_cmp_eq_u32 vcc_lo, 0, {e4}")
    e(f"\tv_cndmask_b32 {s16}, {s16}, {tmp}, vcc_lo")
    e(f"\tv_cmp_eq_u32 vcc_lo, 0x7f, {x}")
    e(f"\tv_cndmask_b32 {s16}, {s16}, v{VZ}, vcc_lo")
    e(f"\tv_mul_f16 {t16}, {s16}, v{VC3}")            # 3 s, exact
    e(f"\tv_and_b32 {t16}, 0xffff, {t16}")
    e(f"\tv_cmp_eq_u32 vcc_lo, 0, {s16}")
    e(f"\tv_cndmask_b32 {nz}, -1, v{VZ}, vcc_lo")
    e(f"\tv_and_b32 {sl}, 0xff, {s16}")
    e(f"\tv_lshrrev_b32 {sh}, 8, {s16}")
    e(f"\tv_and_b32 {tl}, 0xff, {t16}")
    e(f"\tv_lshrrev_b32 {th}, 8, {t16}")
    for (lo, hi, a_, b_, addlo, addhi) in ((LBlo, LBhi, sl, tl, None, None), (HBlo, HBhi, sh, th, 0x00040000, 0x080C0408)):
        e(f"\tv_lshlrev_b32 {tmp}, 8, {a_}")
        e(f"\tv_lshl_or_b32 {lo}, {a_}, 16, {tmp}")
        e(f"\tv_lshl_or_b32 {lo}, {b_}, 24, {lo}")
        e(f"\tv_lshl_or_b32 {hi}, {a_}, 16, {a_}")
        e(f"\tv_lshlrev_b32 {tmp}, 8, {b_}")
        e(f"\tv_or_b32 {hi}, {hi}, {tmp}")
        e(f"\tv_lshl_or_b32 {hi}, {b_}, 24, {hi}")
        if addlo is not None:
            e(f"\tv_add_nc_u32 {lo}, {addlo:#x}, {lo}")
            e(f"\tv_add_nc_u32 {hi}, {addhi:#x}, {hi}")
            e(f"\tv_and_b32 {lo}, {lo}, {nz}")
            e(f"\tv_and_b32 {hi}, {hi}, {nz}")


def decode():
    """the weights of the block (two sub-blocks: 4 dwords of nibbles, 2 scale bytes) -> BP: 16 dwords of f16 pairs.
    The byte tables of a sub-block come from the LDS table of its scale code (built once per workgroup)."""
    if "nodec" in EXP: return
    t, mag, sg, lob, hib, ad = [T(k) for k in range(8, 14)]
    for sb in range(2):
        e(f"\tv_bfe_u32 {ad}, v{RS}, {8 * sb}, 8")
        e(f"\tv_lshlrev_b32 {ad}, 4, {ad}")
        e(f"\tds_load_b128 {vr(TMP + 4 * sb, 4)}, {ad} offset:{LUTOFF}")
    e("\ts_waitcnt lgkmcnt(0)")
    for sb in range(2):
        LBlo, LBhi, HBlo, HBhi = [T(4 * sb + k) for k in range(4)]
        for c in range(4):
            q = f"v{RQ + 2 * sb + c % 2}"
            if c < 2:
                e(f"\tv_and_b32 {mag}, 0x07070707, {q}")
                e(f"\tv_lshlrev_b32 {t}, 4, {q}")
                e(f"\tv_and_b32 {sg}, 0x80808080, {t}")
            else:
                e(f"\tv_lshrrev_b32 {t}, 4, {q}")
                e(f"\tv_and_b32 {mag}, 0x07070707, {t}")
                e(f"\tv_and_b32 {sg}, 0x80808080, {q}")
            e(f"\tv_perm_b32 {lob}, {LBhi}, {LBlo}, {mag}")
            e(f"\tv_perm_b32 {hib}, {HBhi}, {HBlo}, {mag}")
            e(f"\tv_or_b32 {hib}, {hib}, {sg}")
            e(f"\tv_perm_b32 v{BP + sb * 8 + c * 2}, {hib}, {lob}, v{PC1}")
            e(f"\tv_perm_b32 v{BP + sb * 8 + c * 2 + 1}, {hib}, {lob}, v{PC2}")

def load_a(pq, i, st, kk):
    """A fragment of row tile i for the 16-k step at kk into slot st"""
    if "nofrag" in EXP or "nofraga" in EXP: return
    o = i * 16 * ROWB + kk * 2
    e(f"\tds_load_b128 {vr(FRA + st * 8, 4)}, v{VFA} offset:{o}")
    e(f"\tds_load_b128 {vr(FRA + st * 8 + 4, 4)}, v{VFA} offset:{o + 16}")
    pq.issue(("A", i, st), 2)

def load_b(pq, st, kk):
    if "nofrag" in EXP or "nofragb" in EXP: return
    for j in range(2):
        o = BOFF + j * 16 * ROWB + kk * 2
        e(f"\tds_load_b128 {vr(FRB + st * 16 + j * 8, 4)}, v{VFB} offset:{o}")
        e(f"\tds_load_b128 {vr(FRB + st * 16 + j * 8 + 4, 4)}, v{VFB} offset:{o + 16}")
    pq.issue("B", 4)

def load_xs(pq, h, i):
    if "noxs" in EXP or "fast" in EXP: return
    o = XOFF + h * 512 + i * 16 * 4
    e(f"\tds_load_b128 {vr(XS, 4)}, v{VXL} offset:{o}")
    e(f"\tds_load_b128 {vr(XS + 4, 4)}, v{VXL} offset:{o + 16}")
    pq.issue(("X", i), 2)

def mma(st, first, i=0):
    if "nowmma" in EXP: return
    for j in range(2):
        c = ZERO if first else part(j)
        d = part(j)
        if "fast" in EXP: c = d = acc(i, j)     # fast mode: the activations carry their block scale, no partial sum
        e(f"\tv_wmma_f32_16x16x16_f16 {vr(d, 8)}, {vr(FRA + st * 8, 8)}, {vr(FRB + st * 16 + j * 8, 8)}, {vr(c, 8)}")

def prefetch(sa, sb, sx):
    """activations, block scale and weights of a block into RA / RX / RQ, RS"""
    for c in range(NA):
        e(f"\tglobal_load_b128 {vr(RA + c * 4, 4)}, v{VGA}, s[{sa}:{sa + 1}] offset:{c * 16}")
    if "fast" not in EXP: e(f"\tglobal_load_b32 v{RX}, v{VXD}, s[{sx}:{sx + 1}]")
    e(f"\tglobal_load_b128 {vr(RQ, 4)}, v{VGB}, s[{sb}:{sb + 1}] offset:4")
    e(f"\tglobal_load_u16 v{RS}, v{VRR}, s[{sb}:{sb + 1}]")   # VRR = scale offset after the prologue

def block():
    e("\ts_waitcnt vmcnt(0)")             # activations, block scale and weights of this block (loaded under the previous one)
    decode()
    if "nobar" not in EXP and "nobar1" not in EXP: e("\ts_barrier")     # every wave is done reading the previous block
    if "nostage" not in EXP:
        for c in range(NA):
            e(f"\tds_store_b128 v{VS}, {vr(RA + c * 4, 4)} offset:{c * 16}")
        for c in range(4):
            e(f"\tds_store_b128 v{VSB}, {vr(BP + c * 4, 4)} offset:{BOFF + c * 16}")
    if "fast" not in EXP: e(f"\tds_store_b32 v{VXS}, v{RX}")
    e("\ts_waitcnt lgkmcnt(0)")
    # the next block (block 0 again past the end: valid memory, never used)
    e("\ts_cmp_lt_u32 s29, s24")
    e("\ts_cselect_b64 s[36:37], s[30:31], s[14:15]")
    e("\ts_cselect_b64 s[38:39], s[32:33], s[4:5]")
    e("\ts_cselect_b64 s[40:41], s[34:35], s[16:17]")
    prefetch(36, 38, 40)
    for (lo, hi, inc) in ((30, 31, 128), (32, 33, NVB), (34, 35, 8)):
        e(f"\ts_add_u32 s{lo}, s{lo}, {inc}")
        e(f"\ts_addc_u32 s{hi}, s{hi}, 0")
    e("\ts_add_u32 s29, s29, 1")
    if "nobar" not in EXP: e("\ts_barrier")                       # the tile is visible to every wave
    # Per half (32 k): B fragments of both steps once, then per row tile: step 0 (C = zero), step 1, acc += part * xd.
    # The loads of the next row tile are issued as soon as the WMMAs / fmacs reading their registers are.
    # A wave with fewer than 4 row tiles of real rows (partial tile) runs the out-of-line copy that stops after them.
    global UID
    for h in range(2):
        UID += 1
        u = UID
        e("\ts_cmp_lg_u32 s51, 4")
        e(f"\ts_cbranch_scc1 .Lpart{u}")
        half(h, None)
        e(f".Ljoin{u}:")
        e("\ts_waitcnt lgkmcnt(0)")
        save = out[:]; del out[:]
        e(f".Lpart{u}:")
        half(h, f".Ljoin{u}")
        e(f"\ts_branch .Ljoin{u}")
        LATE.extend(out); del out[:]; out.extend(save)

UID = 0
LATE = []
def half(h, skip):
    pq = Pending()
    kk = h * 32
    if skip:
        e("\ts_cmp_eq_u32 s51, 0")
        e(f"\ts_cbranch_scc1 {skip}")
    load_b(pq, 0, kk); load_b(pq, 1, kk + 16); load_a(pq, 0, 0, kk); load_a(pq, 0, 1, kk + 16); load_xs(pq, h, 0)
    for i in range(4):
        if skip and i:
            e(f"\ts_cmp_le_u32 s51, {i}")
            e(f"\ts_cbranch_scc1 {skip}")
        pq.need("B", ("A", i, 0))
        mma(0, True, i)
        if i < 3: load_a(pq, i + 1, 0, kk)
        pq.need(("A", i, 1))
        mma(1, False, i)
        if i < 3: load_a(pq, i + 1, 1, kk + 16)
        pq.need(("X", i))
        for j in range(2):
            for v in range(8):
                if "nofmac" not in EXP and "fast" not in EXP: e(f"\tv_fmac_f32 v{acc(i, j) + v}, v{part(j) + v}, v{XS + v}")
        if i < 3: load_xs(pq, h, i + 1)

def kernel(GU, sfx="as", exp=""):
  global EXP, WN, C, TH, AT, NA, BOFF, XOFF, ROFF, ROFF2, LUTOFF, LDS, LE
  EXP = set(exp.split(","))
  WN = 8 if sfx.endswith("16") else 4          # 32-column groups of the tile
  C, TH = 32 * WN, 64 * WN                     # output rows of the tile, threads
  AT = TH // 128                               # threads staging one activation row
  NA = 128 // AT // 16                         # b128 loads of a thread for its piece of the row
  LAT, LTH2, LC2 = AT.bit_length() - 1, (TH // 2).bit_length() - 1, (C // 2).bit_length() - 1
  BOFF = 128 * ROWB            # B tile (C rows)
  XOFF = BOFF + C * ROWB       # xd of the block: [half][slot] f32, slot(r) = (r & ~15) + (r & 1) * 8 + ((r & 15) >> 1)
  ROFF = XOFF + 1024           # output row of each tile row, same slot order
  ROFF2 = ROFF + 512           # the same in plain row order (gate_up epilogue)
  LUTOFF = ROFF2 + 512         # decode tables of the 256 scale codes: 4 dwords each (see lut_entry)
  LDS = LUTOFF + 4096
  LE = C + LE_PAD              # row stride (f32) of the epilogue tile
  name = ("k_moe_gu_" if GU else "k_moe_dn_") + sfx
  KA = 96 if GU else 80
  if 1:
    e("\t.text")
    e(f"\t.globl {name}")
    e("\t.p2align 8")
    e(f"\t.type {name},@function")
    e(f"{name}:")
    e("\ts_load_b512 s[4:19], s[0:1], 0x0")
    if GU:   # W, escale, off, lst, tl, xh, xd, oq | od, oh | K, pad | ntl
        e("\ts_load_b128 s[52:55], s[0:1], 0x40")
        e("\ts_load_b32 s21, s[0:1], 0x50")
        e("\ts_load_b64 s[22:23], s[0:1], 0x58")
        e("\ts_mov_b32 s20, 2304")           # rows per expert in the gate_up tensor (2 FF)
    else:
        e("\ts_load_b128 s[20:23], s[0:1], 0x40")
    if "x0" in EXP: e("\ts_endpgm")           # knob: the launch of the workgroups alone
    e(f"\tv_and_b32 v{VT}, 0x3ff, v0")
    e(f"\tv_mov_b32 v{VZ}, 0")
    e("\ts_waitcnt lgkmcnt(0)")
    # the tile record: (rows - 1) << 23 | e << 16 | m0, first assignment (off[e] + m0; ~0: no tile), gate_up / down scale of e
    e("\ts_lshl_b32 s46, s3, 4")
    e("\ts_add_u32 s36, s12, s46")
    e("\ts_addc_u32 s37, s13, 0")
    e(f"\tglobal_load_b128 {vr(RA, 4)}, v{VZ}, s[36:37]")
    # meanwhile: zeros, and the decode table: thread t builds the entry of the scale code t & 255
    for r in range(ZERO, ZERO + 8): e(f"\tv_mov_b32 v{r}, 0")
    for r in range(ACC, ACC + 64): e(f"\tv_mov_b32 v{r}, 0")
    e(f"\tv_mov_b32 v{VC3}, 0x4200")          # 3.0 (f16)
    e(f"\tv_and_b32 {T(0)}, 0xff, v{VT}")
    e(f"\tv_lshlrev_b32 v{VS}, 4, {T(0)}")
    lut_entry(T(0))
    e(f"\tds_store_b128 v{VS}, {vr(TMP + 10, 4)} offset:{LUTOFF}")
    e("\ts_waitcnt vmcnt(0)")
    e(f"\tv_readfirstlane_b32 s27, v{RA + 1}")            # first assignment of the tile in lst
    e("\ts_cmp_eq_u32 s27, -1")
    e(f"\ts_cbranch_scc1 .Lend_{name}")
    e(f"\tv_readfirstlane_b32 s25, v{RA}")
    e(f"\tv_readfirstlane_b32 s28, v{RA + (2 if GU else 3)}")   # escale[e] (bits)
    e("\ts_lshr_b32 s50, s25, 23")
    e("\ts_add_u32 s50, s50, 1")              # rows of the tile
    for x in EXP:
        if x.startswith("rows="): e(f"\ts_mov_b32 s50, {int(x[5:])}")     # knob: timing of a partial tile
    e("\ts_lshr_b32 s25, s25, 16")
    e("\ts_and_b32 s25, s25, 0x7f")           # e
    e("\ts_lshr_b32 s24, s21, 6")             # nb = K / 64
    e(f"\ts_lshl_b32 s43, s2, {LC2 if GU else LC2 + 1}")   # n0 (gate_up: C / 2 gate columns per tile, and the matching up columns)
    e("\ts_lshl_b32 s44, s20, 2")             # N * 4
    # activation rows: thread t stages piece t % AT of row t / AT; rr = lst[off[e] + m0 + t / AT]
    e(f"\tv_lshrrev_b32 {T(0)}, {LAT}, v{VT}")          # r
    e(f"\tv_and_b32 {T(1)}, {AT - 1}, v{VT}")           # piece
    e("\ts_sub_u32 s46, s50, 1")
    e(f"\tv_min_u32 {T(2)}, s46, {T(0)}")              # the rows past the end of a partial tile repeat its last row (never stored)
    e(f"\tv_add_nc_u32 {T(2)}, s27, {T(2)}")
    e(f"\tv_lshlrev_b32 {T(2)}, 2, {T(2)}")
    e(f"\tglobal_load_b32 v{VRR}, {T(2)}, s[10:11]")
    # LDS store address of the A row piece: r * 144 + piece * (128 / AT)
    e(f"\tv_mul_u32_u24 v{VS}, {ROWB}, {T(0)}")
    e(f"\tv_lshl_add_u32 v{VS}, {T(1)}, {7 - LAT}, v{VS}")
    # slot(r) = (r & ~15) + (r & 1) * 8 + ((r & 15) >> 1)
    e(f"\tv_and_b32 {T(3)}, 0x70, {T(0)}")
    e(f"\tv_and_b32 {T(4)}, 1, {T(0)}")
    e(f"\tv_lshl_add_u32 {T(3)}, {T(4)}, 3, {T(3)}")
    e(f"\tv_bfe_u32 {T(4)}, {T(0)}, 1, 3")
    e(f"\tv_add_nc_u32 {T(3)}, {T(3)}, {T(4)}")         # slot
    e(f"\tv_lshlrev_b32 {T(3)}, 2, {T(3)}")
    e(f"\tv_and_b32 {T(5)}, 1, {T(1)}")                 # the 32-k half whose block scale the thread stages
    e(f"\tv_lshl_add_u32 v{VXS}, {T(5)}, 9, {T(3)}")    # + half * 512
    e(f"\tv_add_nc_u32 v{VXS}, {XOFF}, v{VXS}")
    e("\ts_waitcnt vmcnt(0)")
    # output rows to LDS (piece 0 threads), same slots
    e(f"\tv_cmp_eq_u32 vcc_lo, 0, {T(1)}")
    e("\ts_mov_b32 s45, exec_lo")
    e("\ts_and_b32 exec_lo, exec_lo, vcc_lo")
    e(f"\tds_store_b32 {T(3)}, v{VRR} offset:{ROFF}")
    e(f"\tv_lshlrev_b32 {T(14)}, 2, {T(0)}")
    e(f"\tds_store_b32 {T(14)}, v{VRR} offset:{ROFF2}")
    e("\ts_mov_b32 exec_lo, s45")
    # global offsets: A = rr * K * 2 + piece * (128 / AT); xd = (rr * (K / 32) + half) * 4
    if GU: e(f"\tv_lshrrev_b32 {T(12)}, 3, v{VRR}")      # token of the assignment (x per token)
    else: e(f"\tv_mov_b32 {T(12)}, v{VRR}")
    e("\ts_lshl_b32 s46, s21, 1")
    e(f"\tv_mul_lo_u32 v{VGA}, {T(12)}, s46")
    e(f"\tv_lshl_add_u32 v{VGA}, {T(1)}, {7 - LAT}, v{VGA}")
    e("\ts_lshr_b32 s46, s21, 5")
    e(f"\tv_mul_lo_u32 v{VXD}, {T(12)}, s46")
    e(f"\tv_add_nc_u32 v{VXD}, v{VXD}, {T(5)}")
    e(f"\tv_lshlrev_b32 v{VXD}, 2, v{VXD}")
    # weights: thread t decodes half t % 2 of tile row t / 2: B = row * (K / 64) * 36 + (t % 2) * 16 (+ 4 for the nibbles),
    # its two scale bytes at row + (t % 2) * 2
    e(f"\tv_lshrrev_b32 {T(0)}, 1, v{VT}")              # tile row
    e(f"\tv_and_b32 {T(1)}, 1, v{VT}")                  # half
    e(f"\tv_mul_u32_u24 v{VSB}, {ROWB}, {T(0)}")
    e(f"\tv_lshl_add_u32 v{VSB}, {T(1)}, 6, v{VSB}")
    e(f"\ts_mul_i32 s46, s24, {NVB}")                   # bytes per weight row
    if GU:
        e(f"\tv_cmp_le_u32 vcc_lo, {C // 2}, {T(0)}")
        e(f"\tv_add_nc_u32 {T(13)}, {1152 - C // 2}, {T(0)}")
        e(f"\tv_cndmask_b32 {T(13)}, {T(0)}, {T(13)}, vcc_lo")
        e(f"\tv_mul_lo_u32 v{VGB}, {T(13)}, s46")
    else: e(f"\tv_mul_lo_u32 v{VGB}, {T(0)}, s46")
    e(f"\tv_lshl_add_u32 v{VGB}, {T(1)}, 4, v{VGB}")    # + (t % 2) * 16: nibbles of the thread's two sub-blocks at + 4
    e(f"\tv_mul_u32_u24 {T(5)}, 14, {T(1)}")
    e(f"\tv_sub_nc_u32 v{VRR}, v{VGB}, {T(5)}")          # VRR reused as the scale offset (rows are in LDS now)
    # B base = W + (e * N + n0) * bytes per row
    e("\ts_mul_i32 s47, s25, s20")
    e("\ts_add_u32 s47, s47, s43")
    e("\ts_mul_i32 s47, s47, s46")
    e("\ts_add_u32 s4, s4, s47")
    e("\ts_addc_u32 s5, s5, 0")
    # fragment bases
    e(f"\tv_and_b32 {T(6)}, 15, v{VT}")                 # l & 15
    e(f"\tv_lshrrev_b32 {T(7)}, {LTH2}, v{VT}")         # wm
    e(f"\tv_mov_b32 v{VWM}, {T(7)}")
    e(f"\tv_readfirstlane_b32 s51, {T(7)}")            # row tiles of the wave with rows: clamp(ceil((rows - wm * 64) / 16), 0, 4)
    e("\ts_lshl_b32 s51, s51, 6")
    e("\ts_sub_i32 s51, s50, s51")
    e("\ts_add_i32 s51, s51, 15")
    e("\ts_ashr_i32 s51, s51, 4")
    e("\ts_max_i32 s51, s51, 0")
    e("\ts_min_i32 s51, s51, 4")
    e(f"\tv_lshl_add_u32 v{VFA}, {T(7)}, 6, {T(6)}")
    e(f"\tv_mul_u32_u24 v{VFA}, {ROWB}, v{VFA}")
    e(f"\tv_bfe_u32 {T(8)}, v{VT}, 5, {WN.bit_length() - 1}")   # wn
    e(f"\tv_lshl_add_u32 v{VFB}, {T(8)}, 5, {T(6)}")
    e(f"\tv_mul_u32_u24 v{VFB}, {ROWB}, v{VFB}")
    # xd / row slots of the wave: (wm * 64 + (l >> 4) * 8) * 4
    e(f"\tv_bfe_u32 {T(9)}, v{VT}, 4, 1")               # l >> 4
    e(f"\tv_lshlrev_b32 v{VXL}, 6, {T(7)}")
    e(f"\tv_lshl_add_u32 v{VXL}, {T(9)}, 3, v{VXL}")
    e(f"\tv_lshlrev_b32 v{VXL}, 2, v{VXL}")
    # block 0; bases of block 1
    prefetch(14, 4, 16)
    e("\ts_add_u32 s30, s14, 128")
    e("\ts_addc_u32 s31, s15, 0")
    e(f"\ts_add_u32 s32, s4, {NVB}")
    e("\ts_addc_u32 s33, s5, 0")
    e("\ts_add_u32 s34, s16, 8")
    e("\ts_addc_u32 s35, s17, 0")
    e("\ts_mov_b32 s29, 1")
    e("\ts_mov_b32 s42, s24")
    e(f"\tv_mov_b32 v{PC1}, 0x05010400")
    e(f"\tv_mov_b32 v{PC2}, 0x07030602")
    e("\ts_waitcnt lgkmcnt(0)")
    e("\ts_barrier")                         # the decode table is visible to every wave
    if "x1" in EXP: e("\ts_waitcnt vmcnt(0)"); e("\ts_endpgm")   # knob: launch + prologue
    e(f".Lloop_{name}:")
    block()
    e("\ts_sub_u32 s42, s42, 1")
    e("\ts_cmp_lg_u32 s42, 0")
    e(f"\ts_cbranch_scc1 .Lloop_{name}")
    e("\ts_waitcnt vmcnt(0)")

    def situ_tanh(X, scale_hex):
        A, Bv, C, Lg, S2, Q, Sm = T(4), T(5), T(6), T(7), T(8), T(9), T(10)
        e(f"\tv_mul_f32_e32 {X}, {scale_hex}, {X}")
        e(f"\tv_mul_f32_e64 {A}, |{X}|, -2.0")
        e(f"\tv_fma_f32 {Bv}, |{X}|, -2.0, 0x42800000")
        e(f"\tv_cmp_gt_f32_e64 s46, 0xc2aeac50, {A}")
        e(f"\tv_cndmask_b32_e64 {A}, {A}, {Bv}, s46")
        e(f"\tv_mul_f32_e32 {A}, 0x3fb8aa3b, {A}")
        e(f"\tv_exp_f32_e32 {A}, {A}")
        e(f"\tv_mul_f32_e32 {Bv}, 0x114b4ea4, {A}")
        e(f"\tv_cndmask_b32_e64 {A}, {A}, {Bv}, s46")
        e(f"\tv_cmp_gt_f32_e64 s46, 0, {X}")
        e(f"\tv_add_f32_e32 {Bv}, 1.0, {A}")
        e(f"\tv_sub_f32_e32 {C}, -1.0, {A}")
        e(f"\tv_rcp_f32_e32 {Bv}, {Bv}")
        e(f"\tv_rcp_f32_e32 {C}, {C}")
        e(f"\tv_fmac_f32_e32 {Bv}, {A}, {C}")
        e(f"\tv_cndmask_b32_e64 {Lg}, {Bv}, -{Bv}, s46")
        e(f"\tv_mul_f32_e32 {S2}, {X}, {X}")
        e(f"\tv_fmaak_f32 {Q}, s47, {S2}, 0x3e088889")
        e(f"\tv_fmaak_f32 {Q}, {Q}, {S2}, 0xbeaaaaab")
        e(f"\tv_mul_f32_e32 {S2}, {Q}, {S2}")
        e(f"\tv_mov_b32_e32 {Sm}, {X}")
        e(f"\tv_fmac_f32_e32 {Sm}, {S2}, {X}")
        e(f"\tv_cmp_le_f32_e64 s46, 0x3d800000, |{X}|")
        e(f"\tv_cndmask_b32_e64 {X}, {Sm}, {Lg}, s46")
    if GU:
        # ---- SITU + q8 of the tile, 4 passes of 32 rows through LDS, the instruction sequence of moe_mm's epilogue
        # (tanh / sigmoid / rounding as compiled there; the two tanh branches are both computed and selected per lane)
        G, U, RRV = T(0), T(1), T(2)
        NCB = WN // 2                                      # 32-column blocks of the activation per tile
        e("\ts_mov_b32 s47, 0xbd5d0dd1")
        e("\ts_mov_b32 s48, 0x76543210")
        e(f"\tv_and_b32 {T(14)}, 15, v{VT}")
        e(f"\tv_bfe_u32 {T(15)}, v{VT}, 5, {WN.bit_length() - 1}")   # wn
        e(f"\tv_lshl_add_u32 {T(14)}, {T(15)}, 5, {T(14)}")  # wn * 32 + (l & 15)
        e(f"\tv_bfe_u32 {T(15)}, v{VT}, 4, 1")             # l >> 4
        e(f"\tv_mul_u32_u24 {T(15)}, {LE}, {T(15)}")
        e(f"\tv_add_nc_u32 {T(14)}, {T(14)}, {T(15)}")
        e(f"\tv_lshlrev_b32 v{VS}, 2, {T(14)}")            # VS: Ep store base ((l >> 4) * LE + wn * 32 + (l & 15)) * 4
        e(f"\tv_lshrrev_b32 {T(14)}, 5, v{VT}")            # w
        e(f"\tv_and_b32 {T(15)}, {NCB - 1}, {T(14)}")      # cb = w % NCB
        e(f"\tv_lshrrev_b32 {T(16)}, {NCB.bit_length() - 1}, {T(14)}")   # row group w / NCB (0..3)
        e(f"\tv_and_b32 {T(17)}, 31, v{VT}")               # l
        e(f"\tv_lshl_add_u32 {T(17)}, {T(15)}, 5, {T(17)}")  # cb * 32 + l
        e(f"\tv_mul_u32_u24 {T(18)}, {LE * 4}, {T(16)}")
        e(f"\tv_lshl_add_u32 v{VXS}, {T(17)}, 2, {T(18)}")   # VXS: Ep read base ((w / NCB) * LE + cb * 32 + l) * 4
        e(f"\tv_lshlrev_b32 v{VXL}, 2, {T(16)}")           # VXL: plain row table base (w / NCB) * 4
        e(f"\tv_lshl_add_u32 v{VFA}, s2, {LC2}, {T(17)}")  # VFA: output column bn * (C / 2) + cb * 32 + l
        e(f"\ts_lshl_b32 s46, s2, {NCB.bit_length() - 1}")
        e(f"\tv_add_nc_u32 v{VFB}, s46, {T(15)}")          # VFB: scale block bn * NCB + cb
        e(f"\tv_lshlrev_b32 v{VFB}, 2, v{VFB}")
        e(f"\tv_readfirstlane_b32 s56, {T(16)}")
        for P in range(0 if "noepi" in EXP else 4):
            if P:                                          # no row left for this pass (the same for every wave)
                e(f"\ts_cmp_le_u32 s50, {P * 32}")
                e(f"\ts_cbranch_scc1 .Lend_{name}")
            e("\ts_barrier")
            e(f"\tv_cmp_eq_u32 vcc_lo, {P // 2}, v{VWM}")
            e("\ts_mov_b32 s45, exec_lo")
            e("\ts_and_b32 exec_lo, exec_lo, vcc_lo")
            for q in range(2):
                i = 2 * (P % 2) + q
                for j in range(2):
                    for v in range(8):
                        e(f"\tv_mul_f32 {T(3)}, s28, v{acc(i, j) + v}")
                        e(f"\tds_store_b32 v{VS}, {T(3)} offset:{(q * 16 + 2 * v) * LE * 4 + j * 64}")
            e("\ts_mov_b32 exec_lo, s45")
            e("\ts_waitcnt lgkmcnt(0)")
            e("\ts_barrier")
            for n in range(8):
                e(f"\ts_sub_i32 s57, s50, {P * 32 + 4 * n}")    # the wave's row P * 32 + 4 n + group is past the end of the tile
                e("\ts_cmp_le_i32 s57, s56")
                e(f"\ts_cbranch_scc1 .Lrow_{name}_{P}_{n}")
                e(f"\tds_load_b32 {G}, v{VXS} offset:{n * 4 * LE * 4}")
                e(f"\tds_load_b32 {U}, v{VXS} offset:{n * 4 * LE * 4 + C * 2}")
                e(f"\tds_load_b32 {RRV}, v{VXL} offset:{ROFF2 + 4 * (P * 32 + 4 * n)}")
                e("\ts_waitcnt lgkmcnt(0)")
                X = T(3)
                e(f"\tv_mov_b32_e32 {X}, {G}")
                situ_tanh(X, "0x3e800000")                # tanh(g / 4)
                situ_tanh(U, "0x3d23d70a")                # tanh(u / 25)
                W_, H_ = T(11), T(12)
                e(f"\tv_cmp_lt_f32_e64 s46, 0x42aeac50, {G}")
                e(f"\tv_mul_f32_e32 {X}, 0x42c80000, {X}")
                e(f"\tv_add_f32_e32 {W_}, 0xc2800000, {G}")
                e(f"\tv_mul_f32_e32 {U}, {X}, {U}")
                e(f"\tv_cndmask_b32_e64 {G}, {G}, {W_}, s46")
                e(f"\tv_mul_f32_e32 {G}, 0xbfb8aa3b, {G}")
                e(f"\tv_exp_f32_e32 {G}, {G}")
                e(f"\tv_mul_f32_e32 {W_}, 0x114b4ea4, {G}")
                e(f"\tv_cndmask_b32_e64 {G}, {G}, {W_}, s46")
                e(f"\tv_add_f32_e32 {G}, 1.0, {G}")
                e(f"\tv_rcp_f32_e32 {G}, {G}")
                e(f"\tv_mul_f32_e32 {U}, {G}, {U}")        # the activation
                e(f"\tv_and_b32_e32 {G}, 0x7fffffff, {U}")
                e(f"\tv_permlanex16_b32 {G}, {G}, s48, 0xfedcba98")
                e(f"\tv_max_f32_e64 {G}, |{U}|, {G}")
                e(f"\tv_max_f32_dpp {G}, {G}, {G} row_ror:8 row_mask:0xf bank_mask:0xf bound_ctrl:1")
                e(f"\tv_max_f32_dpp {G}, {G}, {G} row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1")
                e(f"\tv_max_f32_dpp {G}, {G}, {G} quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1")
                e(f"\tv_mov_b32_dpp {X}, {G} quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1")
                e(f"\tv_max_f32_e32 {X}, {G}, {X}")        # amax of the 32 values
                e(f"\tv_mul_f32_e32 {G}, 0x3c010204, {X}")  # d = amax / 127
                e(f"\tv_cmp_lg_f32_e64 s46, 0, {X}")
                e(f"\tv_rcp_f32_e32 {X}, {G}")
                e(f"\tv_mul_f32_e32 {W_}, {X}, {U}")
                e(f"\tv_trunc_f32_e32 {H_}, {W_}")
                e(f"\tv_fma_f32 {U}, {X}, {U}, -{H_}")
                e(f"\tv_cmp_ge_f32_e64 s49, |{U}|, 0.5")
                e(f"\tv_cndmask_b32_e64 {U}, 0, 1.0, s49")
                e(f"\tv_bfi_b32 {U}, 0x7fffffff, {U}, {W_}")
                e(f"\tv_add_f32_e32 {U}, {H_}, {U}")
                e(f"\tv_cvt_i32_f32_e32 {X}, {U}")
                e(f"\tv_cndmask_b32_e64 {X}, 0, {X}, s46")   # 0 when amax == 0
                # oq[row * FF + col] (i8), oh (the same as f16, for k_moe_dn_as), od[row * (FF / 32) + col / 32] = d (lane 0)
                e("\ts_mov_b32 s46, 1152")
                e(f"\tv_mul_lo_u32 {W_}, {RRV}, s46")
                e(f"\tv_add_nc_u32 {W_}, {W_}, v{VFA}")
                e(f"\tglobal_store_b8 {W_}, {X}, s[18:19]")
                e(f"\tv_cvt_f32_i32_e32 v{PART}, {X}")        # (16-bit results need a register below v128)
                if "fast" in EXP: e(f"\tv_mul_f32_e32 v{PART}, v{PART}, {G}")   # q x d: the activation with its block scale
                e(f"\tv_cvt_f16_f32_e32 v{PART}, v{PART}")
                e(f"\tv_lshlrev_b32 {W_}, 1, {W_}")
                e(f"\tglobal_store_b16 {W_}, v{PART}, s[54:55]")
                e("\ts_mov_b32 s46, 144")
                e(f"\tv_mul_lo_u32 {W_}, {RRV}, s46")
                e(f"\tv_add_nc_u32 {W_}, {W_}, v{VFB}")
                e("\ts_mov_b32 s45, exec_lo")
                e("\ts_mov_b32 exec_lo, 1")
                e(f"\tglobal_store_b32 {W_}, {G}, s[52:53]")
                e("\ts_mov_b32 exec_lo, s45")
                e(f".Lrow_{name}_{P}_{n}:")
    else:
        # epilogue: out[row][n0 + wn * 32 + j * 16 + (l & 15)] = acc * escale
        e(f"\tv_and_b32 {T(10)}, 15, v{VT}")
        e(f"\tv_bfe_u32 {T(11)}, v{VT}, 5, {WN.bit_length() - 1}")
        e(f"\tv_lshl_add_u32 {T(10)}, {T(11)}, 5, {T(10)}")
        e(f"\tv_add_nc_u32 {T(10)}, s43, {T(10)}")
        e(f"\tv_lshlrev_b32 {T(10)}, 2, {T(10)}")           # column byte offset (j = 0)
        e(f"\tv_bfe_u32 {T(11)}, v{VT}, 4, 1")
        e(f"\tv_lshl_add_u32 {T(11)}, v{VWM}, 6, {T(11)}")
        e(f"\tv_sub_nc_u32 {T(11)}, s50, {T(11)}")          # rows left from the lane's first row (wm * 64 + (l >> 4)), signed
        for i in range(4):
            o = ROFF + i * 16 * 4
            e(f"\tds_load_b128 {vr(TMP, 4)}, v{VXL} offset:{o}")
            e(f"\tds_load_b128 {vr(TMP + 4, 4)}, v{VXL} offset:{o + 16}")
            e("\ts_waitcnt lgkmcnt(0)")
            for v in range(8):
                e(f"\tv_cmp_lt_i32 vcc_lo, {i * 16 + 2 * v}, {T(11)}")   # rows past the end of a partial tile are not stored
                e("\ts_mov_b32 exec_lo, vcc_lo")
                e(f"\tv_mul_lo_u32 {T(12)}, v{TMP + v}, s44")
                e(f"\tv_add_nc_u32 {T(12)}, {T(12)}, {T(10)}")
                for j in range(2):
                    e(f"\tv_mul_f32 {T(13)}, s28, v{acc(i, j) + v}")
                    if "nostore" not in EXP: e(f"\tglobal_store_b32 {T(12)}, {T(13)}, s[18:19]" + (" offset:64" if j else ""))
                e("\ts_mov_b32 exec_lo, -1")
    e(f".Lend_{name}:")
    e("\ts_endpgm")
    out.extend(LATE); del LATE[:]
    e(f".Lfunc_end_{name}:")
    e(f"\t.size {name}, .Lfunc_end_{name}-{name}")
    e("")
    e("\t.rodata")
    e("\t.p2align 6")
    e(f"\t.amdhsa_kernel {name}")
    for k, v in [("group_segment_fixed_size", lds_of(EXP)), ("private_segment_fixed_size", 0), ("kernarg_size", KA),
                 ("user_sgpr_count", 2), ("user_sgpr_kernarg_segment_ptr", 1), ("wavefront_size32", 1),
                 ("system_sgpr_workgroup_id_x", 1), ("system_sgpr_workgroup_id_y", 1), ("system_vgpr_workitem_id", 0),
                 ("next_free_vgpr", NVGPR), ("next_free_sgpr", NSGPR), ("reserve_vcc", 1),
                 ("float_denorm_mode_32", 3), ("float_denorm_mode_16_64", 3), ("workgroup_processor_mode", 1),
                 ("memory_ordered", 1), ("forward_progress", 1)]:
        e(f"\t\t.amdhsa_{k} {v}")
    e("\t.end_amdhsa_kernel")
    e("")
    METAS.append(meta(name, KA, ([8] * 10 + [4, 4, 8]) if GU else ([8] * 8 + [4, 4, 8])))

def lds_of(exp):   # knob lds=N: declared LDS size (timing: out-of-range LDS accesses are dropped)
    for x in exp:
        if x.startswith("lds="): return int(x[4:])
    return LDS

METAS = []
def meta(name, ka, sizes):
    m = "  - .args:\n"
    off = 0
    for sz in sizes:
        if sz == 8: m += f"      - .address_space: global\n        .offset: {off}\n        .size: 8\n        .value_kind: global_buffer\n"
        else: m += f"      - .offset: {off}\n        .size: 4\n        .value_kind: by_value\n"
        off += sz
    return m + f"""    .group_segment_fixed_size: {lds_of(EXP)}
    .kernarg_segment_align: 8
    .kernarg_segment_size: {ka}
    .max_flat_workgroup_size: {TH}
    .name: {name}
    .private_segment_fixed_size: 0
    .sgpr_count: {NSGPR}
    .symbol: {name}.kd
    .vgpr_count: {NVGPR}
    .wavefront_size: 32
    .workgroup_processor_mode: 1
"""

for sfx in ("as", "as16"): kernel(0, sfx); kernel(1, sfx)
kernel(0, "fs", "fast"); kernel(1, "fs", "fast")   # fast mode (INK_FAST=1): not bit-identical to the exact kernels
VARS = [v.split(":") for v in os.environ.get("MOE_VARS", "").split(";") if v]
for (n_, x_) in VARS: kernel(0, n_, x_); kernel(1, n_, x_)
# occupancy probes (tools/wbench6.c): k_occ_<vgprs>_<lds KB> sleeps n times; the time of a dispatch is inversely
# proportional to the number of waves the hardware runs at once with that register / LDS footprint
OCC = [(v, l) for v in (32, 64, 96, 128, 160, 192, 256) for l in (0, 16, 32, 44, 64)] if os.environ.get("MOE_OCC") else []
OCCMETA = ""
for (v, l) in OCC:
    name = f"k_occ_{v}_{l}"
    e("\t.text"); e(f"\t.globl {name}"); e("\t.p2align 8"); e(f"\t.type {name},@function"); e(f"{name}:")
    e("\ts_load_b32 s4, s[0:1], 0x0"); e("\ts_waitcnt lgkmcnt(0)")
    e(f".L{name}:"); e("\ts_sleep 16"); e("\ts_sub_u32 s4, s4, 1"); e("\ts_cmp_lg_u32 s4, 0"); e(f"\ts_cbranch_scc1 .L{name}")
    e("\ts_endpgm"); e(f".Lfunc_end_{name}:"); e(f"\t.size {name}, .Lfunc_end_{name}-{name}"); e("")
    e("\t.rodata"); e("\t.p2align 6"); e(f"\t.amdhsa_kernel {name}")
    for k_, v_ in [("group_segment_fixed_size", l * 1024), ("private_segment_fixed_size", 0), ("kernarg_size", 8),
                 ("user_sgpr_count", 2), ("user_sgpr_kernarg_segment_ptr", 1), ("wavefront_size32", 1),
                 ("system_sgpr_workgroup_id_x", 1), ("system_sgpr_workgroup_id_y", 1), ("system_vgpr_workitem_id", 0),
                 ("next_free_vgpr", v), ("next_free_sgpr", 16), ("reserve_vcc", 1), ("workgroup_processor_mode", 1),
                 ("memory_ordered", 1), ("forward_progress", 1)]:
        e(f"\t\t.amdhsa_{k_} {v_}")
    e("\t.end_amdhsa_kernel"); e("")
    OCCMETA += f"""  - .args:
      - .offset: 0
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: {l * 1024}
    .kernarg_segment_align: 8
    .kernarg_segment_size: 8
    .max_flat_workgroup_size: 256
    .name: {name}
    .private_segment_fixed_size: 0
    .sgpr_count: 16
    .symbol: {name}.kd
    .vgpr_count: {v}
    .wavefront_size: 32
    .workgroup_processor_mode: 1
"""
text = "\n".join(out) + "\n"
if __name__ == "__main__":
    open(sys.argv[1], "w").write(text)
    open(sys.argv[2], "w").write("".join(METAS) + OCCMETA)
