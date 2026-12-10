import sys, math

px = py = None
boost_used = False
cps = []          # checkpoints in order, learned during lap 1
lap_known = False
last_cp = None

while True:
    x, y, cx, cy, dist, angle = map(int, input().split())
    ox, oy = map(int, input().split())
    vx, vy = (0, 0) if px is None else (x - px, y - py)
    px, py = x, y
    cp = (cx, cy)
    if cp != last_cp:
        if cp in cps:
            lap_known = True
        else:
            cps.append(cp)
        last_cp = cp
    speed = math.hypot(vx, vy)
    a = abs(angle)

    tx, ty = cx - 3 * vx, cy - 3 * vy
    if a >= 90:
        thrust = 0
    else:
        thrust = 100 * math.cos(math.radians(a))
        if dist < 1200:
            thrust *= dist / 1200
        thrust = max(20, min(100, int(thrust)))

    # Drift into the checkpoint and already turn toward the next one
    if lap_known and speed > 0 and dist < 4 * speed and a < 30:
        i = cps.index(cp)
        nx, ny = cps[(i + 1) % len(cps)]
        tx, ty = nx - 3 * vx, ny - 3 * vy
        thrust = 0 if dist < 2.5 * speed else 50

    # Boost on the longest leg once known, else on a long straight
    if not boost_used and a < 5:
        ok = False
        if lap_known:
            i = cps.index(cp)
            legs = [math.dist(cps[j - 1], cps[j]) for j in range(len(cps))]
            ok = legs[i] == max(legs) and dist > 4000
        ok = ok or (dist > 7000 and len(cps) >= 3 and not lap_known and False)
        if ok:
            boost_used = True
            thrust = "BOOST"
    print(int(tx), int(ty), thrust)
