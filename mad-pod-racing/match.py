#!/usr/bin/env python3
"""match.py N "cmdA" "cmdB" -> win rate of A over N seeds (both seat orders)."""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
N = int(sys.argv[1]); A = sys.argv[2]; B = sys.argv[3]; start = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
def play(args):
    seed, swap = args
    a, b = (B, A) if swap else (A, B)
    out = subprocess.run(["python3", "referee.py", str(seed), a, b], capture_output=True, text=True).stdout.split()
    w = int(out[0])
    if w == -1: return 0.5
    return float((w == 0) != swap)
jobs = [(start + i, s) for i in range(N) for s in (0, 1)]
with ThreadPoolExecutor(4) as ex:
    res = list(ex.map(play, jobs))
print(f"A wins {sum(res)}/{len(res)} = {sum(res)/len(res):.2f}")
