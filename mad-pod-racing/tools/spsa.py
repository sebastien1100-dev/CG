#!/usr/bin/env python3
"""SPSA tuning by self-play: spsa.py BOT ITER TS [workers]. Logs theta every 25 iterations."""
import subprocess, sys, random, threading, os
from concurrent.futures import ThreadPoolExecutor
BOT, ITERS, TS = sys.argv[1], int(sys.argv[2]), sys.argv[3]
WK = int(sys.argv[4]) if len(sys.argv) > 4 else 4
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "referee.py")
# name: (start, perturbation c, lo, hi). P0..P5 are evaluation weights (passed through CG_P).
PR = {"P0": (10, 2, 2, 40), "P1": (3, 0.6, 0, 15), "P2": (1.0, 0.2, 0.1, 5), "P3": (2, 0.4, 0, 10), "P4": (3, 0.6, 0, 15),
      "P5": (0.05, 0.02, 0, 0.5), "CG_OSW": (0.3, 0.08, 0, 0.8), "CG_OSF": (0.25, 0.06, 0.02, 0.8),
      "CG_ROBUST": (0.3, 0.08, 0, 0.8), "CG_URG": (45, 8, 10, 120), "CG_URGW": (3, 0.6, 0, 10)}
th = {k: v[0] for k, v in PR.items()}
R = 0.06
lock = threading.Lock(); done = [0]; hist = []
def cmd(t):
    p = ",".join(f"{t['P%d' % i]:.4f}" for i in range(6))
    return f"env CG_TS={TS} CG_P={p} " + " ".join(f"{k}={t[k]:.4f}" for k in t if k.startswith("CG_")) + " " + BOT
def game(seed, a, b):
    w = int(subprocess.run(["python3", REF, str(seed), a, b], capture_output=True, text=True).stdout.split()[0])
    return 0.5 if w == -1 else float(w == 0)
def it(i):
    with lock: t = dict(th)
    d = {k: random.choice((-1, 1)) for k in PR}
    tp = {k: min(PR[k][3], max(PR[k][2], t[k] + PR[k][1] * d[k])) for k in PR}
    tm = {k: min(PR[k][3], max(PR[k][2], t[k] - PR[k][1] * d[k])) for k in PR}
    seed = random.randrange(1 << 30)
    s = game(seed, cmd(tp), cmd(tm)) + (1 - game(seed, cmd(tm), cmd(tp)))
    g = s - 1.0
    with lock:
        for k in PR: th[k] = min(PR[k][3], max(PR[k][2], th[k] + R * PR[k][1] * g * d[k]))
        done[0] += 1; hist.append(dict(th))
        if done[0] % 25 == 0:
            half = hist[len(hist) // 2:]
            avg = {k: sum(h[k] for h in half) / len(half) for k in PR}
            print(done[0], "avg2nd:", " ".join(f"{k.replace('CG_', '')}={avg[k]:.3f}" for k in PR), flush=True)
with ThreadPoolExecutor(WK) as ex: list(ex.map(it, range(ITERS)))
