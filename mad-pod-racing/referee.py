#!/usr/bin/env python3
"""Local Mad Pod Racing referee (Gold rules, 2 pods per player).

Usage: referee.py SEED "cmd bot A" "cmd bot B" [-v]
Prints: winner index (0/1, or -1 for draw) and turns.
"""
import math, os, random, subprocess, sys

R_CP = 600
R_POD = 400


def gen_map(rng):
    while True:
        n = rng.randint(3, 8)
        cps = []
        tries = 0
        while len(cps) < n and tries < 1000:
            tries += 1
            x, y = rng.randint(1000, 15000), rng.randint(1000, 8000)
            if all(math.hypot(x - a, y - b) > 2500 for a, b in cps):
                cps.append((x, y))
        if len(cps) == n:
            return cps


class Pod:
    def __init__(s, x, y):
        s.x, s.y, s.vx, s.vy = float(x), float(y), 0.0, 0.0
        s.ang = -1.0
        s.ncp = 1
        s.passed = 0
        s.shield_cd = 0
        s.shield = False


def col_time(dx, dy, dvx, dvy, r2, lim):
    a = dvx * dvx + dvy * dvy
    c = dx * dx + dy * dy - r2
    if c <= 0:
        return 0.0 if dx * dvx + dy * dvy < 0 else None
    if a < 1e-9:
        return None
    b = 2 * (dx * dvx + dy * dvy)
    if b >= 0:
        return None
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    t = (-b - math.sqrt(disc)) / (2 * a)
    if t < 0 or t > lim:
        return None
    return t


def bounce(a, b):
    m1 = 10 if a.shield else 1
    m2 = 10 if b.shield else 1
    mc = (m1 + m2) / (m1 * m2)
    nx, ny = a.x - b.x, a.y - b.y
    nn = max(1.0, nx * nx + ny * ny)
    dvx, dvy = a.vx - b.vx, a.vy - b.vy
    pr = nx * dvx + ny * dvy
    fx, fy = nx * pr / (nn * mc), ny * pr / (nn * mc)
    a.vx -= fx / m1; a.vy -= fy / m1; b.vx += fx / m2; b.vy += fy / m2
    imp = math.hypot(fx, fy)
    if 0 < imp < 120:
        fx *= 120 / imp; fy *= 120 / imp
    a.vx -= fx / m1; a.vy -= fy / m1; b.vx += fx / m2; b.vy += fy / m2


def main():
    seed = int(sys.argv[1])
    cmds = [sys.argv[2], sys.argv[3]]
    verbose = "-v" in sys.argv
    global SOLO; SOLO = os.environ.get("SOLO") == "1"
    rng = random.Random(seed)
    cps = gen_map(rng)
    laps = 3
    n = len(cps)
    total = laps * n
    # start positions on line through cp0 perpendicular to cp0->cp1
    x0, y0 = cps[0]
    dx, dy = cps[1][0] - x0, cps[1][1] - y0
    d = math.hypot(dx, dy)
    px, py = -dy / d, dx / d
    offs = [500, -1500, -500, 1500] if seed % 2 == 0 else [-500, 1500, 500, -1500]
    pods = [Pod(round(x0 + px * o), round(y0 + py * o)) for o in offs]
    for p in pods:
        p.ncp = 1 % n
    procs = [subprocess.Popen(c, shell=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True, bufsize=1) for c in cmds]
    for pr in procs:
        pr.stdin.write(f"{laps}\n{n}\n" + "".join(f"{x} {y}\n" for x, y in cps))
    boost = [1, 1]
    timeout = [100, 100]
    winner = None
    turn = 0
    for turn in range(500):
        for pl in range(2):
            pr = procs[pl]
            lines = []
            for i in (2 * pl, 2 * pl + 1, 2 * (1 - pl), 2 * (1 - pl) + 1):
                p = pods[i]
                ang = -1 if turn == 0 else int(round(p.ang)) % 360
                lines.append(f"{int(p.x)} {int(p.y)} {int(p.vx)} {int(p.vy)} {ang} {p.ncp}\n")
            try:
                pr.stdin.write("".join(lines)); pr.stdin.flush()
            except BrokenPipeError:
                pass
        for pl in range(2):
            pr = procs[pl]
            for k in range(2):
                p = pods[2 * pl + k]
                line = pr.stdout.readline().split()
                if len(line) != 3:
                    winner = 1 - pl
                    break
                tx, ty, th = int(line[0]), int(line[1]), line[2]
                # rotation
                if tx != p.x or ty != p.y:
                    want = math.degrees(math.atan2(ty - p.y, tx - p.x)) % 360
                    if turn == 0:
                        p.ang = want
                    else:
                        da = (want - p.ang + 540) % 360 - 180
                        da = max(-18, min(18, da))
                        p.ang = (p.ang + da) % 360
                p.shield = False
                if th == "SHIELD":
                    p.shield = True; p.shield_cd = 3; t = 0
                elif p.shield_cd > 0:
                    p.shield_cd -= 1; t = 0
                elif th == "BOOST":
                    if boost[pl] > 0:
                        boost[pl] -= 1; t = 650
                    else:
                        t = 200
                else:
                    t = max(0, min(200, int(th)))
                r = math.radians(p.ang)
                p.vx += math.cos(r) * t
                p.vy += math.sin(r) * t
            if winner is not None:
                break
        if winner is not None:
            break
        # movement
        tcur = 0.0
        last = None
        for _ in range(20):
            lim = 1 - tcur
            best = None
            for i in range(4):
                a = pods[i]
                for j in range(i + 1, 4):
                    if last == (i, j) or (SOLO and j >= 2):
                        continue
                    b = pods[j]
                    ct = col_time(a.x - b.x, a.y - b.y, a.vx - b.vx, a.vy - b.vy, 640000.0, lim)
                    if ct is not None and (best is None or ct < best[0]):
                        best = (ct, i, j)
                c = a.ncp
                ct = col_time(a.x - cps[c][0], a.y - cps[c][1], a.vx, a.vy, R_CP * R_CP, lim)
                if ct is not None and (best is None or ct < best[0]):
                    best = (ct, i, 4)
            if best is None:
                for p in pods:
                    p.x += p.vx * lim; p.y += p.vy * lim
                break
            ct, i, j = best
            for p in pods:
                p.x += p.vx * ct; p.y += p.vy * ct
            tcur += ct
            if j == 4:
                a = pods[i]
                a.ncp = (a.ncp + 1) % n
                a.passed += 1
                timeout[i // 2] = 101
                last = None
                if a.passed >= total and winner is None:
                    winner = i // 2
            else:
                bounce(pods[i], pods[j])
                last = (i, j)
        for p in pods:
            p.x = round(p.x); p.y = round(p.y)
            p.vx = math.trunc(p.vx * 0.85); p.vy = math.trunc(p.vy * 0.85)
        if verbose:
            print(turn, [(int(p.x), int(p.y), p.passed) for p in pods], file=sys.stderr)
        if winner is not None:
            break
        for pl in range(2):
            timeout[pl] -= 1
        if SOLO: timeout[1] = 100
        if timeout[0] <= 0 and timeout[1] <= 0:
            winner = -1
            break
        if timeout[0] <= 0:
            winner = 1; break
        if timeout[1] <= 0:
            winner = 0; break
    if winner is None:
        s = [max(pods[0].passed, pods[1].passed), max(pods[2].passed, pods[3].passed)]
        winner = 0 if s[0] > s[1] else 1 if s[1] > s[0] else -1
    for pr in procs:
        try:
            pr.kill()
        except Exception:
            pass
    print(winner, turn)


if __name__ == "__main__":
    main()
