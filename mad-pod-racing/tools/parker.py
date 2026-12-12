#!/usr/bin/env python3
"""Test opponent: heuristic racer + a blocker that parks in front of the enemy racer's next checkpoint."""
import sys, math
laps = int(input()); n = int(input())
cps = [tuple(map(int, input().split())) for _ in range(n)]
passed = [0] * 4; last = [None] * 4
def prog(i, p): return passed[i] * 50000 - math.dist((p[0], p[1]), cps[p[5]])
while True:
    pods = [list(map(int, input().split())) for _ in range(4)]
    for i, p in enumerate(pods):
        if last[i] is not None and p[5] != last[i]: passed[i] += 1
        last[i] = p[5]
    r = 0 if prog(0, pods[0]) >= prog(1, pods[1]) else 1
    e = 2 if prog(2, pods[2]) >= prog(3, pods[3]) else 3
    out = [None, None]
    # racer
    p = pods[r]; cx, cy = cps[p[5]]
    tx, ty = cx - 3 * p[2], cy - 3 * p[3]
    ang = math.degrees(math.atan2(ty - p[1], tx - p[0])); da = abs((ang - p[4] + 540) % 360 - 180)
    out[r] = f"{int(tx)} {int(ty)} {0 if da > 90 else 200}"
    # parker
    b = pods[1 - r]; en = pods[e]
    c = en[5]; cx, cy = cps[c]
    de = math.dist((en[0], en[1]), (cx, cy)); db = math.dist((b[0], b[1]), (cx, cy))
    if db > de + 500:  # too late for this one: the next checkpoint
        c = (c + 1) % n; cx, cy = cps[c]; de = math.dist((en[0], en[1]), (cx, cy))
    ux, uy = (en[0] - cx) / max(de, 1), (en[1] - cy) / max(de, 1)
    px, py = cx + ux * 1200, cy + uy * 1200
    if math.dist((b[0], b[1]), (en[0], en[1])) < 1800:
        out[1 - r] = f"{int(en[0] + 2 * en[2])} {int(en[1] + 2 * en[3])} 200"
    else:
        d = math.dist((b[0], b[1]), (px, py))
        if d < 400:
            out[1 - r] = f"{en[0]} {en[1]} 0"
        else:
            th = int(min(200, d / 5))
            out[1 - r] = f"{int(px - 3 * b[2])} {int(py - 3 * b[3])} {th}"
    print(out[0]); print(out[1]); sys.stdout.flush()
