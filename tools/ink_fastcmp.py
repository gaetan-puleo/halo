#!/usr/bin/env python3
# Compare the logits of the exact and the fast engine (files written with INK_LOGOUT). Exit 1 when they are too far.
#   ink_fastcmp.py exact.bin fast.bin [max_kl]
import sys, numpy as np
a = np.fromfile(sys.argv[1], dtype=np.float32).astype(np.float64); b = np.fromfile(sys.argv[2], dtype=np.float32).astype(np.float64)
lim = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
assert a.size == b.size and a.size > 0
def lsm(x): x = x - x.max(); return x - np.log(np.exp(x).sum())
la, lb = lsm(a), lsm(b)
kl = float((np.exp(la) * (la - lb)).sum())
ta, tb = np.argsort(-a)[:10], np.argsort(-b)[:10]
top = np.argsort(-a)[:50]
print(f"top-1 {'same' if ta[0] == tb[0] else 'DIFFERENT'} ({ta[0]} / {tb[0]}), top-10 common {len(set(ta) & set(tb))}, "
      f"max |d| {np.abs(a - b).max():.3g} (top-50: {np.abs(a[top] - b[top]).max():.3g}), KL {kl:.3g}, "
      f"margin exact {a[ta[0]] - a[ta[1]]:.3g}")
sys.exit(0 if ta[0] == tb[0] and kl <= lim else 1)
