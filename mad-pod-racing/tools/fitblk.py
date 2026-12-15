#!/usr/bin/env python3
"""fitblk.py DS.pkl : fit a parametric opponent-blocker model to real ranked games (accel-vector error)."""
import pickle, math, random, sys
G = pickle.load(open(sys.argv[1], 'rb'))
random.seed(1)
rows = []
for g in G:
    cps = g['cps']; n = g['n']; cd = [0] * 4
    T = g['turns']
    for k in range(1, len(T)):
        tr = T[k]; ri, oi = tr['roles']; b = 2 + 1 - oi
        th = tr['cmd'][b][2]
        incd = cd[b] > 0
        for i in range(4):
            if tr['cmd'][i][2] == 'S': cd[i] = 3
            elif cd[i] > 0: cd[i] -= 1
        B = tr['pods'][b]
        if B[4] is None or incd or th == 'B': continue
        R = tr['pods'][ri]
        a = math.radians(tr['newang'][b]); t = 0 if th == 'S' else th
        rows.append((B, R, cps[R[5]], cps[(R[5] + 1) % n], th == 'S', math.cos(a) * t, math.sin(a) * t))
random.shuffle(rows)
TR = rows[:40000]; TE = rows[40000:80000]
print(len(rows), 'rows')

def model(p, B, R, c1, c2):
    bx, by, bvx, bvy, bang = B[0], B[1], B[2], B[3], B[4]
    dR = math.hypot(R[0] - bx, R[1] - by)
    ahead = math.hypot(bx - c1[0], by - c1[1]) < math.hypot(R[0] - c1[0], R[1] - c1[1])
    if ahead:
        if dR < p['SWA']: tx, ty = R[0] + p['LA'] * R[2], R[1] + p['LA'] * R[3]; tt = p['TA']
        else: tx, ty = c1[0] + (R[0] - c1[0]) * p['PK'], c1[1] + (R[1] - c1[1]) * p['PK']; tt = p['TF']
    else:
        if dR < p['SWB']: tx, ty = R[0] + p['LB'] * R[2], R[1] + p['LB'] * R[3]; tt = p['TB']
        else: tx, ty = c2[0], c2[1]; tt = p['TF']
    tx -= p['K'] * bvx; ty -= p['K'] * bvy
    want = math.degrees(math.atan2(ty - by, tx - bx))
    da = (want - bang + 540) % 360 - 180
    rot = max(-18, min(18, da)); na = math.radians(bang + rot)
    if abs(da) - abs(rot) > p['ANG']: tt *= p['SLOW']
    # shield when about to collide with the racer
    nx = bx + bvx - R[0] - R[2]; ny = by + bvy - R[1] - R[3]
    if nx * nx + ny * ny < p['SHD'] ** 2: return 0, 0, True
    return math.cos(na) * tt, math.sin(na) * tt, False

def err(p, rows):
    e = 0; sh = 0
    for B, R, c1, c2, s, ax, ay in rows:
        px, py, ps = model(p, B, R, c1, c2)
        e += math.hypot(px - ax, py - ay); sh += (ps != s)
    return e / len(rows), sh / len(rows)

# current bot model (hunterMove): ahead & far (>3000) -> cp1, else racer+4v; thrust 140 (0.7), 40 if |da|>90; shield <850
cur = dict(SWA=3000, LA=4, TA=140, PK=0, TF=140, SWB=1e9, LB=4, TB=140, K=2, ANG=72, SLOW=40/140, SHD=850)
print('current model', err(cur, TE))
p = dict(cur)
steps = dict(SWA=[1500, 2000, 2500, 3000, 4000, 5000], LA=[0, 1, 2, 3, 4, 6, 8], TA=[100, 120, 140, 160, 180, 200], PK=[0, 0.2, 0.4, 0.6],
             TF=[100, 120, 140, 160, 180, 200], SWB=[0, 1000, 2000, 3000, 5000, 1e9], LB=[0, 2, 4, 8], TB=[100, 140, 180, 200],
             K=[0, 1, 2, 3, 4, 5], ANG=[30, 45, 60, 90, 120, 180], SLOW=[0, 0.25, 0.5, 0.75], SHD=[0, 600, 700, 850, 1000, 1200])
best = err(p, TR)[0]
for rnd in range(3):
    for k, vals in steps.items():
        for v in vals:
            q = dict(p); q[k] = v
            e = err(q, TR)[0]
            if e < best: best, p = e, q
    print('round', rnd, round(best, 1), p)
print('fitted model', err(p, TE))
