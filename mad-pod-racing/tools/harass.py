#!/usr/bin/env python3
"""harass.py LOG... : share of turns where each team's racer is near (<2000) / in contact (<900) with the enemy blocker."""
import math, re, sys
res = {0: [0, 0, 0], 1: [0, 0, 0]}
for f in sys.argv[1:]:
    for m in re.finditer(r'\n\s+S ([-0-9 ]+)\n', open(f).read()):
        v = list(map(int, m.group(1).split()))
        if len(v) != 24: continue
        pods = [v[6 * k:6 * k + 6] for k in range(4)]
        for team in (0, 1):
            racer = min((pods[2 * team], pods[2 * team + 1]), key=lambda p: 0)  # refined below
            # racer = pod of the team closest to its next checkpoint is unknown here; use the faster pod
            racer = max((pods[2 * team], pods[2 * team + 1]), key=lambda p: math.hypot(p[2], p[3]))
            o = 1 - team
            hunter = min((pods[2 * o], pods[2 * o + 1]), key=lambda p: math.hypot(p[2], p[3]))
            d = math.hypot(racer[0] - hunter[0], racer[1] - hunter[1])
            res[team][0] += d < 900; res[team][1] += d < 2000; res[team][2] += 1
for t in (0, 1):
    n = max(1, res[t][2])
    print('team %d racer: contact %.3f near %.3f (n=%d)' % (t, res[t][0] / n, res[t][1] / n, n))
