#!/usr/bin/env python3
"""fintime.py N "cmdA" "cmdOpp" [seed]: A's win rate and mean finishing turn against an opponent."""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
N = int(sys.argv[1]); A = sys.argv[2]; B = sys.argv[3]; s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 100
def play(seed):
    w, t = subprocess.run(["python3", "referee.py", str(seed), A, B], capture_output=True, text=True).stdout.split()
    return int(w), int(t)
with ThreadPoolExecutor(4) as ex: res = list(ex.map(play, range(s0, s0 + N)))
wins = [t for w, t in res if w == 0]
print(f"wins {len(wins)}/{N}  mean finish {sum(wins)/max(1,len(wins)):.1f}  max {max(wins) if wins else 0}")
