#!/usr/bin/env python3
"""fitrac.py DS.pkl : fit the heuristic opponent-racer model (heurMove) to real ranked games."""
import pickle, math, random, sys
G = pickle.load(open(sys.argv[1], 'rb'))
random.seed(2)
rows = []
for g in G:
    cps = g['cps']; n = g['n']; cd = [0] * 4; T = g['turns']
    for k in range(1, len(T)):
        tr = T[k]; ri, oi = tr['roles']; r = 2 + oi
        th = tr['cmd'][r][2]; incd = cd[r] > 0
        for i in range(4):
            if tr['cmd'][i][2] == 'S': cd[i] = 3
            elif cd[i] > 0: cd[i] -= 1
        P = tr['pods'][r]
        if P[4] is None or incd or th in ('B', 'S'): continue
        # only free racing (no pod within 2000)
        if min(math.hypot(P[0] - o[0], P[1] - o[1]) for j, o in enumerate(tr['pods']) if j != r) < 2000: continue
        a = math.radians(tr['newang'][r])
        rows.append((P, cps[P[5]], cps[(P[5] + 1) % n], math.cos(a) * th, math.sin(a) * th))
random.shuffle(rows); TR = rows[:30000]; TE = rows[30000:60000]
print(len(rows), 'rows')
def model(p, P, c1, c2):
    x, y, vx, vy, ang = P[:5]
    tx, ty = c1[0] - p['L'] * vx, c1[1] - p['L'] * vy
    fx, fy = x + vx * p['PRE'], y + vy * p['PRE']
    if (fx - c1[0]) ** 2 + (fy - c1[1]) ** 2 < p['PR'] ** 2: tx, ty = c2[0] - p['L'] * vx, c2[1] - p['L'] * vy
    want = math.degrees(math.atan2(ty - y, tx - x)); da = (want - ang + 540) % 360 - 180
    rot = max(-18, min(18, da)); rest = abs(da) - abs(rot)
    t = 0 if rest > p['ANG'] else 200 if rest < p['ANG2'] else p['TM']
    na = math.radians(ang + rot)
    return math.cos(na) * t, math.sin(na) * t
def err(p, rows):
    return sum(math.hypot(px - ax, py - ay) for (P, c1, c2, ax, ay) in rows for px, py in [model(p, P, c1, c2)]) / len(rows)
cur = dict(L=5, PRE=3, PR=550, ANG=60, ANG2=60, TM=200)
print('current', err(cur, TE))
steps = dict(L=[2, 2.5, 3, 3.5, 4], PRE=[1, 1.5, 2, 2.5, 3], PR=[1300, 1600, 2000, 2500, 3000, 4000], ANG=[30, 45, 60, 90, 120, 180], ANG2=[0, 10, 20, 30, 45, 60], TM=[50, 100, 150, 200])
p = dict(cur); best = err(p, TR)
for rnd in range(3):
    for k, vals in steps.items():
        for v in vals:
            q = dict(p); q[k] = v; e = err(q, TR)
            if e < best: best, p = e, q
    print('round', rnd, round(best, 1), p)
print('fitted', err(p, TE))
