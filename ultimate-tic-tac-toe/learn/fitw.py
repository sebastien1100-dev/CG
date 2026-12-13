# Fit the macro-level weights W by logistic regression on self-play positions.
# usage: python3 fitw.py feats1.bin [feats2.bin ...]   (writes W into ../uttt.cpp)
import sys, re, numpy as np
NF = 10
D = np.concatenate([np.fromfile(f, dtype=np.float32).reshape(-1, NF + 1) for f in sys.argv[1:]]).astype(np.float64)
X, y = D[:, :NF], D[:, NF]
n = len(y); idx = np.random.default_rng(0).permutation(n); tr, te = idx[: n * 9 // 10], idx[n * 9 // 10:]
def fit(cols):
    w = np.zeros(len(cols)); A = X[tr][:, cols]; t = y[tr]
    for _ in range(30):  # Newton steps with a little L2
        p = 1 / (1 + np.exp(-A @ w))
        g = A.T @ (p - t) / len(t) + 1e-4 * w
        H = (A * (p * (1 - p))[:, None]).T @ A / len(t) + 1e-4 * np.eye(len(cols))
        w -= np.linalg.solve(H, g)
    return w
def loss(cols, w):
    p = np.clip(1 / (1 + np.exp(-X[te][:, cols] @ w)), 1e-6, 1 - 1e-6); t = y[te]
    return -np.mean(t * np.log(p) + (1 - t) * np.log(1 - p))
names = ["macro", "sum", "turn", "free", "canWin", "nextBoard", "center", "corners", "edges", "twos"]
base = [0, 1]; wb = fit(base)
print(f"{n} positions; baseline (macro,sum) w={np.round(wb,2)} test loss {loss(base, wb):.4f}")
allc = list(range(NF)); w = fit(allc)
print(f"all features test loss {loss(allc, w):.4f}")
for nm, v in zip(names, w): print(f"  {nm:10s} {v:+.3f}")
src = open("../uttt.cpp").read()
src = re.sub(r"float W\[NF\] = \{[^}]*\};", "float W[NF] = {" + ", ".join(f"{v:.4f}f" for v in w) + "};", src)
open("../uttt.cpp", "w").write(src)
