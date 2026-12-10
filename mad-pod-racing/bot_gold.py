import sys, math, time

laps = int(input())
n = int(input())
cps = [tuple(map(int, input().split())) for _ in range(n)]
total_cps = laps * n
boost_left = 1
turn = 0
R2 = 590 * 590
ROT = [-18, -9, 0, 9, 18]
THR = [0, 60, 100]


def read_pod():
    x, y, vx, vy, ang, ncp = map(int, input().split())
    return [x, y, vx, vy, ang, ncp]


def step(x, y, vx, vy, ang, rot, thrust):
    ang = ang + rot
    r = math.radians(ang)
    vx += math.cos(r) * thrust
    vy += math.sin(r) * thrust
    x = round(x + vx)
    y = round(y + vy)
    vx = int(vx * 0.85)
    vy = int(vy * 0.85)
    return x, y, vx, vy, ang


def evaluate(passed, x, y, vx, vy, ang, ncp):
    cx, cy = cps[ncp]
    d = math.hypot(cx - x, cy - y)
    # small bonus for facing the checkpoint
    want = math.degrees(math.atan2(cy - y, cx - x))
    da = abs((want - ang + 180) % 360 - 180)
    return passed * 30000 - d - da * 8


def search(p, passed0, depth=3):
    x, y, vx, vy, ang, ncp = p
    best = (-1e18, 0, 100)
    for r1 in ROT:
        for t1 in THR:
            s = step(x, y, vx, vy, ang, r1, t1)
            n1, pa1 = ncp, passed0
            if (cps[n1][0] - s[0]) ** 2 + (cps[n1][1] - s[1]) ** 2 < R2:
                n1 = (n1 + 1) % n
                pa1 += 1
            b1 = -1e18
            for r2 in ROT:
                for t2 in (0, 100):
                    s2 = step(*s, r2, t2)
                    n2, pa2 = n1, pa1
                    if (cps[n2][0] - s2[0]) ** 2 + (cps[n2][1] - s2[1]) ** 2 < R2:
                        n2 = (n2 + 1) % n
                        pa2 += 1
                    # third step: greedy straight to checkpoint at full thrust
                    cx, cy = cps[n2]
                    want = math.degrees(math.atan2(cy - s2[1], cx - s2[0]))
                    da = (want - s2[4] + 180) % 360 - 180
                    r3 = max(-18, min(18, da))
                    s3 = step(*s2, r3, 100 if abs(da) < 60 else 0)
                    n3, pa3 = n2, pa2
                    if (cps[n3][0] - s3[0]) ** 2 + (cps[n3][1] - s3[1]) ** 2 < R2:
                        n3 = (n3 + 1) % n
                        pa3 += 1
                    v = evaluate(pa3, *s3, n3)
                    if v > b1:
                        b1 = v
            if b1 > best[0]:
                best = (b1, r1, t1)
    return best


passed = [0, 0, 0, 0]
last = [None] * 4


def upd(i, p):
    if last[i] is not None and p[5] != last[i]:
        passed[i] += 1
    last[i] = p[5]


def target_of(p, rot):
    a = math.radians(p[4] + rot)
    return int(p[0] + math.cos(a) * 10000), int(p[1] + math.sin(a) * 10000)


def blocker(p, lead):
    cx, cy = cps[(lead[5] + 1) % n] if math.hypot(lead[0] - p[0], lead[1] - p[1]) > 3000 else (lead[0] + 2 * lead[2], lead[1] + 2 * lead[3])
    tx, ty = cx - 3 * p[2], cy - 3 * p[3]
    want = math.degrees(math.atan2(ty - p[1], tx - p[0]))
    da = abs((want - p[4] + 180) % 360 - 180)
    thr = 0 if da > 90 else int(100 * math.cos(math.radians(da)))
    d = math.hypot(cx - p[0], cy - p[1])
    if d < 1500 and math.hypot(lead[0] - p[0], lead[1] - p[1]) > 3000:
        thr = min(thr, 20)
    nd = math.hypot(p[0] + p[2] - lead[0] - lead[2], p[1] + p[3] - lead[1] - lead[3])
    if nd < 850 and math.hypot(p[2] - lead[2], p[3] - lead[3]) > 300:
        thr = "SHIELD"
    return int(tx), int(ty), thr


MODE = sys.argv[1] if len(sys.argv) > 1 else "block"
while True:
    pods = [read_pod() for _ in range(4)]
    for i, p in enumerate(pods):
        upd(i, p)
    if turn == 0:
        for p in pods[:2]:
            cx, cy = cps[p[5]]
            p[4] = math.degrees(math.atan2(cy - p[1], cx - p[0]))
    prog = [passed[i] * 100000 - math.hypot(cps[p[5]][0] - p[0], cps[p[5]][1] - p[1]) for i, p in enumerate(pods)]
    runner = 0 if prog[0] >= prog[1] else 1
    lead = pods[2] if prog[2] >= prog[3] else pods[3]
    out = [None, None]
    for i in range(2):
        p = pods[i]
        if i != runner and MODE == "block" and turn > 0:
            out[i] = blocker(p, lead)
            continue
        if turn == 0:
            out[i] = (cps[p[5]][0], cps[p[5]][1], 100)
            continue
        _, rot, thr = search(p, passed[i])
        tx, ty = target_of(p, rot)
        cx, cy = cps[p[5]]
        d = math.hypot(cx - p[0], cy - p[1])
        want = math.degrees(math.atan2(cy - p[1], cx - p[0]))
        da = abs((want - p[4] + 180) % 360 - 180)
        if i == runner and boost_left and thr == 100 and da < 5 and d > 5000:
            thr = "BOOST"
            boost_left = 0
        out[i] = (tx, ty, thr)
    for o in out:
        print(*o)
    print(f"t={turn}", file=sys.stderr)
    turn += 1
