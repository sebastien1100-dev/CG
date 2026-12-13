#!/usr/bin/env python3
"""Train the value network on raw self-play positions and write its weights into ../uttt.cpp.
usage: train_nn.py PB.bin EPOCHS rec1.bin [rec2.bin ...]"""
import sys, re, numpy as np
rng = np.random.default_rng(1)
PB = np.fromfile(sys.argv[1], dtype=np.float32)
EPOCHS = int(sys.argv[2])
REC = np.dtype([("b", "<u2", (2, 9)), ("next", "i1"), ("turn", "i1"), ("pad", "i1", (2,)), ("y", "<f4"), ("q", "<f4")])
R = np.concatenate([np.fromfile(f, dtype=REC) for f in sys.argv[3:]])
N = len(R); print(N, "positions", flush=True)
LN = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
WIN = np.array([any(all(m >> c & 1 for c in l) for l in LN) for m in range(512)])
def sym(k, c):
    r, q = divmod(c, 3)
    for _ in range(k % 4): r, q = q, 2 - r
    if k >= 4: q = 2 - q
    return r * 3 + q
PERM = np.array([[sym(k, c) for c in range(9)] for k in range(8)])
PM = np.zeros((8, 512), dtype=np.int64)
for k in range(8):
    for m in range(512): PM[k, m] = sum(1 << PERM[k, c] for c in range(9) if m >> c & 1)
BITS = (np.arange(512)[:, None] >> np.arange(9)[None, :]) & 1  # 512 x 9
def feats(b, nxt, turn):
    """b: (n,2,9) masks; returns X (n,196) from the side to move's view."""
    n = len(b); ar = np.arange(n)
    me = b[ar, turn]; op = b[ar, 1 - turn]  # (n,9)
    X = np.zeros((n, 196), dtype=np.float32)
    X[:, :81] = BITS[me].reshape(n, 81); X[:, 81:162] = BITS[op].reshape(n, 81)
    wm, wo = WIN[me], WIN[op]
    full = (me | op) == 511
    closed = wm | wo | full
    pm = PB[(me << 9) | op]; po = PB[(op << 9) | me]
    Pm = np.where(wm, 1.0, np.where(wo, 0.0, np.where(closed, 0.0, pm))).astype(np.float32)
    Po = np.where(wo, 1.0, np.where(wm, 0.0, np.where(closed, 0.0, po))).astype(np.float32)
    X[:, 162:171] = Pm; X[:, 171:180] = Po
    forced = (nxt >= 0) & ~closed[ar, np.clip(nxt, 0, 8)]
    X[ar[forced], 180 + nxt[forced]] = 1
    X[:, 189] = ~forced
    nm = np.ones(n, np.float32); no = np.ones(n, np.float32); tm = np.zeros(n, np.float32); to = np.zeros(n, np.float32)
    for a, bb, c in LN:
        A, B_, C = Pm[:, a], Pm[:, bb], Pm[:, c]; Xa, Y, Z = Po[:, a], Po[:, bb], Po[:, c]
        nm *= 1 - A * B_ * C; no *= 1 - Xa * Y * Z
        tm += A * B_ * (1 - Z) + A * C * (1 - Y) + B_ * C * (1 - Xa)
        to += Xa * Y * (1 - C) + Xa * Z * (1 - B_) + Y * Z * (1 - A)
    X[:, 190] = 1 - nm; X[:, 191] = 1 - no; X[:, 192] = tm / 8; X[:, 193] = to / 8
    X[:, 194] = Pm.sum(1) / 9; X[:, 195] = Po.sum(1) / 9
    return X
def batch(idx, k=None):
    r = R[idx]; b = r["b"].astype(np.int64); nxt = r["next"].astype(np.int64); turn = r["turn"].astype(np.int64)
    if k is None: k = rng.integers(0, 8, len(idx))
    else: k = np.full(len(idx), k)
    # apply symmetry k to boards and cells
    nb = np.zeros_like(b)
    for p in range(2):
        for g in range(9):
            nb[np.arange(len(idx)), p, PERM[k, g]] = PM[k, b[:, p, g]]
    nn = np.where(nxt >= 0, PERM[k, np.clip(nxt, 0, 8)], -1)
    X = feats(nb, nn, turn)
    ym = np.where(turn == 0, r["y"], 1 - r["y"]); qm = np.where(turn == 0, r["q"], 1 - r["q"])
    return X, (0.5 * ym + 0.5 * qm).astype(np.float32)
H = 32
W1 = (rng.standard_normal((196, H)) * np.sqrt(2 / 60)).astype(np.float32); B1 = np.zeros(H, np.float32)
W2 = (rng.standard_normal(H) * np.sqrt(1 / H)).astype(np.float32); B2 = np.float32(0)
params = [W1, B1, W2]; mom = [np.zeros_like(p) for p in params] + [0.0]; vel = [np.zeros_like(p) for p in params] + [0.0]
nval = N // 20; tr = np.arange(N - nval); va = np.arange(N - nval, N)
def fwd(X):
    h = np.maximum(X @ W1 + B1, 0); o = h @ W2 + B2
    return h, 1 / (1 + np.exp(-o))
def vloss():
    s = 0
    for i in range(0, nval, 8192):
        X, t = batch(va[i:i + 8192], 0); _, p = fwd(X); p = np.clip(p, 1e-6, 1 - 1e-6)
        s += -np.sum(t * np.log(p) + (1 - t) * np.log(1 - p))
    return s / nval
print("val loss before", round(vloss(), 4), flush=True)
lr, step, BS = 1e-3, 0, 1024
for ep in range(EPOCHS):
    rng.shuffle(tr)
    for i in range(0, len(tr) - BS + 1, BS):
        X, t = batch(tr[i:i + BS]); h, p = fwd(X)
        d = (p - t) / BS  # dBCE/dlogit
        gW2 = h.T @ d; gB2 = d.sum(); dh = np.outer(d, W2) * (h > 0)
        gW1 = X.T @ dh; gB1 = dh.sum(0)
        step += 1
        for j, (prm, g) in enumerate(zip([W1, B1, W2], [gW1, gB1, gW2])):
            mom[j] = 0.9 * mom[j] + 0.1 * g; vel[j] = 0.999 * vel[j] + 0.001 * g * g
            prm -= lr * (mom[j] / (1 - 0.9 ** step)) / (np.sqrt(vel[j] / (1 - 0.999 ** step)) + 1e-8)
        mom[3] = 0.9 * mom[3] + 0.1 * gB2; vel[3] = 0.999 * vel[3] + 0.001 * gB2 * gB2
        B2 -= lr * (mom[3] / (1 - 0.9 ** step)) / (np.sqrt(vel[3] / (1 - 0.999 ** step)) + 1e-8)
    lr *= 0.5
    print(f"epoch {ep + 1} val loss {vloss():.4f}", flush=True)
AL = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+/"
def enc(v):
    q = int(np.clip(round(float(v) * 4096), -(1 << 17), (1 << 17) - 1)) + (1 << 17)
    return AL[q >> 12] + AL[(q >> 6) & 63] + AL[q & 63]
s = "".join(enc(v) for v in list(W1.ravel()) + list(B1) + list(W2) + [B2])
src = open("../uttt.cpp").read()
src = re.sub(r'static const char \*NNW = "[^"]*";', 'static const char *NNW = "' + s + '";', src)
open("../uttt.cpp", "w").write(src)
np.save("/tmp/claude-0/s/125182042818/scratchpad/nn_check.npy", fwd(batch(np.arange(5), 0)[0])[1])
print("written", len(s), "chars; first predictions", np.round(np.load("/tmp/claude-0/s/125182042818/scratchpad/nn_check.npy"), 4))
