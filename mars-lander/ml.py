import math
G = 3.711
n = int(input())
pts = [tuple(map(int, input().split())) for _ in range(n)]
for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
    if y1 == y2 and x2 - x1 >= 1000:
        LX1, LX2, LY = x1, x2, y1
        break
GO = round(math.degrees(math.acos(G / 4)))  # ~22: max tilt keeping altitude
M = 200  # safety margin inside the landing zone
while True:
    x, y, hs, vs, fuel, rot, pw = map(int, input().split())
    if x < LX1 + M:
        d, dist = 1, LX1 + M - x
    elif x > LX2 - M:
        d, dist = -1, x - (LX2 - M)
    else:
        d, dist = 0, 0
    over = LX1 + 30 < x < LX2 - 30
    lo, hi = (min(x, LX1), max(x, LX2))
    hmax = max([py for px, py in pts if lo <= px <= hi] + [LY]) if not over else LY
    alt = y - hmax
    tgt = d * min(55, math.sqrt(2 * 1.0 * dist))
    err = hs - tgt
    if over and alt < 80 + 4 * abs(vs) and abs(hs) <= 18:
        a, p = 0, (4 if vs < -33 else 3)          # final descent
        if alt > 30 + 2 * abs(vs) and abs(hs) > 5:
            a = round(max(-10, min(10, hs * 1.5)))
    else:
        if alt < 250 + 5 * max(0, -vs) or vs < -45: lim = 12
        elif alt > 1000 and vs > -40: lim = 60
        elif alt > 500 and vs > -30: lim = 40
        else: lim = GO
        a = round(max(-lim, min(lim, err * 2.0)))
        if abs(err) < 3 and not (d == 0 and over): a = 0
        p = 4
        if d == 0 and abs(err) < 5:
            p = 4 if vs < -33 else (3 if vs < -20 else 2)
            a = round(max(-lim, min(lim, err * 2.0)))
        elif abs(a) < 15 and vs > 0 and alt > 300:
            p = 3
        if y + 6 * vs > 2850 and alt > 300:
            p = 2
    print(a, p)
