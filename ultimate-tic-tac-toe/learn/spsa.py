#!/usr/bin/env python3
"""SPSA tuning by self-play: spsa.py BOT ITER TS [workers]. Logs theta to stdout."""
import subprocess, sys, random, threading, os
from concurrent.futures import ThreadPoolExecutor
BOT, ITERS, TS = sys.argv[1], int(sys.argv[2]), sys.argv[3]
WK = int(sys.argv[4]) if len(sys.argv) > 4 else 4
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "referee.py")
# name: (start, perturbation c, lo, hi)
P = {"U_C": (0.4, 0.1, 0.05, 2), "U_EK": (5, 1.0, 0.5, 20), "U_EK2": (1, 0.5, -3, 6), "U_IMB": (0.5, 0.1, 0, 0.95),
     "U_EF": (0, 0.3, -2, 2), "U_EB": (0, 0.3, -2, 2), "U_ET": (0, 1.0, -5, 10), "U_ETURN": (0, 0.2, -2, 2)}
th = {k: v[0] for k, v in P.items()}
R = 0.06
lock = threading.Lock(); done = [0]; hist = []
def cmd(t): return "env U_TS=" + TS + " " + " ".join(f"{k}={v:.4f}" for k, v in t.items()) + " " + BOT
def game(seed, a, b):
    w = int(subprocess.run(["python3", REF, str(seed), a, b], capture_output=True, text=True).stdout.split()[0])
    return 0.5 if w == -1 else float(w == 0)
def it(i):
    with lock: t = dict(th)
    d = {k: random.choice((-1, 1)) for k in P}
    tp = {k: min(P[k][3], max(P[k][2], t[k] + P[k][1] * d[k])) for k in P}
    tm = {k: min(P[k][3], max(P[k][2], t[k] - P[k][1] * d[k])) for k in P}
    seed = random.randrange(1 << 30) * 2
    s = game(seed, cmd(tp), cmd(tm)) + (1 - game(seed, cmd(tm), cmd(tp)))  # score of tp over 2 games
    g = (s - 1.0)  # in [-1, 1]
    with lock:
        for k in P: th[k] = min(P[k][3], max(P[k][2], th[k] + R * P[k][1] * g * d[k]))
        done[0] += 1; hist.append(dict(th))
        if done[0] % 50 == 0:
            n = len(hist); half = hist[n // 2:]
            avg = {k: sum(h[k] for h in half) / len(half) for k in P}
            print(done[0], " ".join(f"{k[2:]}={th[k]:.3f}" for k in P), "| avg2nd:", " ".join(f"{k[2:]}={avg[k]:.3f}" for k in P), flush=True)
with ThreadPoolExecutor(WK) as ex: list(ex.map(it, range(ITERS)))
