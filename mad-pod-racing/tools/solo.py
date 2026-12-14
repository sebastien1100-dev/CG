#!/usr/bin/env python3
"""solo.py N cmd [seed0]: per-seed finishing turn of cmd vs a slow passive opponent (pure racing speed)."""
import subprocess, sys, statistics
from concurrent.futures import ThreadPoolExecutor
N = int(sys.argv[1]); A = sys.argv[2]; s0 = int(sys.argv[3]) if len(sys.argv) > 3 else 100
OPP = "python3 /tmp/claude-0/s/125182042818/scratchpad/idle.py"
def play(seed):
    w, t = subprocess.run(["python3", "referee.py", str(seed), A, OPP], capture_output=True, text=True, env=dict(__import__("os").environ, SOLO="1")).stdout.split()
    return int(t) if int(w) == 0 else 400
with ThreadPoolExecutor(4) as ex: res = list(ex.map(play, range(s0, s0 + N)))
print("median %.1f mean %.1f" % (statistics.median(res), statistics.mean(res)), res)
