# Build the learned small-board table from self-play counts and write it into uttt.cpp.
# usage: python3 fit.py K counts1.bin [counts2.bin ...]
import sys, numpy as np, re
K = float(sys.argv[1])
cnt = sum(np.fromfile(f, dtype=np.uint64).reshape(1 << 18, 3).astype(np.float64) for f in sys.argv[2:])
LN = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
WIN = [any(all(m >> c & 1 for c in l) for l in LN) for m in range(512)]
def sym(k, c):  # 8 symmetries of the 3x3 grid
    r, q = divmod(c, 3)
    for _ in range(k % 4): r, q = q, 2 - r
    if k >= 4: q = 2 - q
    return r * 3 + q
PERM = [[sym(k, c) for c in range(9)] for k in range(8)]
P3 = [3 ** c for c in range(9)]
def i3(b0, b1, p=range(9)):
    return sum(P3[p[c]] * (1 if b0 >> c & 1 else 2 if b1 >> c & 1 else 0) for c in range(9))
def nonterm(b0, b1): return not (b0 & b1) and not WIN[b0] and not WIN[b1] and (b0 | b1) != 511
def prior(b0, b1):  # the hand-made formula (EW1=1, EW2=4, ED=2)
    f = [0.0, 0.0]
    for p in range(2):
        me, op = (b0, b1) if p == 0 else (b1, b0)
        for l in LN:
            lm = sum(1 << c for c in l)
            if op & lm: continue
            c = bin(me & lm).count('1')
            f[p] += 1 if c == 0 else 2 if c == 1 else 6
    return f[0] / (f[0] + f[1] + 2) if f[0] + f[1] > 0 else 0
agg = {}
for b0 in range(512):
    for b1 in range(512):
        if not nonterm(b0, b1): continue
        can = min(i3(b0, b1, PERM[k]) for k in range(8))
        a = agg.setdefault(can, [0.0, 0.0, 0.0, b0, b1])
        a[0] += cnt[b0 << 9 | b1][0]; a[1] += cnt[b0 << 9 | b1][1]; a[2] += cnt[b0 << 9 | b1][2]
keys = sorted(agg)
AL = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+/"
out, tot, dev = [], 0, 0
for k in keys:
    n0, n1, n2, b0, b1 = agg[k]
    n = n0 + n1 + n2; tot += n
    pr = prior(b0, b1)
    v = (n0 + K * pr) / (n + K)
    dev += abs(v - pr)
    q = max(0, min(4095, round(v * 4095)))
    out.append(AL[q >> 6] + AL[q & 63])
s = "".join(out)
print(f"{len(keys)} canonical states, {tot:.0f} observations, mean |learned-prior| {dev/len(keys):.3f}", file=sys.stderr)
src = open("../uttt.cpp").read()
src = re.sub(r'static const char \*PBT = "[^"]*";', 'static const char *PBT = "' + s + '";', src)
open("../uttt.cpp", "w").write(src)
