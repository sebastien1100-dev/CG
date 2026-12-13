#!/usr/bin/env python3
"""match.py N cmdA cmdB [seed]: A's score over N seeds x 2 seat orders."""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
N = int(sys.argv[1]); A, B = sys.argv[2], sys.argv[3]; s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 1
def play(a):
    seed, sw = a
    x, y = (B, A) if sw else (A, B)
    w = int(subprocess.run(["python3", "referee.py", str(seed), x, y], capture_output=True, text=True).stdout.split()[0])
    if w == -1: return 0.5
    return float((w == 0) != sw)
jobs = [(s0 + i, sw) for i in range(N) for sw in (0, 1)]  # same seed (same first seat) with both seat orders
with ThreadPoolExecutor(2) as ex: r = list(ex.map(play, jobs))
print(f"A {sum(r)}/{len(r)} = {sum(r)/len(r):.2f}")
