import sys, math

laps = int(input())
n = int(input())
cps = [tuple(map(int, input().split())) for _ in range(n)]
boost_used = False
turn = 0


def norm_angle(a):
    while a > 180:
        a -= 360
    while a < -180:
        a += 360
    return a


def read_pod():
    x, y, vx, vy, ang, ncp = map(int, input().split())
    return dict(x=x, y=y, vx=vx, vy=vy, ang=ang, ncp=ncp)


def angle_to(p, tx, ty):
    want = math.degrees(math.atan2(ty - p["y"], tx - p["x"]))
    return norm_angle(want - p["ang"])


passed = {}  # pod index -> checkpoints passed (progress)
last_ncp = {}


def progress(key, p):
    if key not in last_ncp:
        last_ncp[key] = p["ncp"]
        passed[key] = 0
    elif p["ncp"] != last_ncp[key]:
        passed[key] += 1
        last_ncp[key] = p["ncp"]
    cx, cy = cps[p["ncp"]]
    return passed[key] * 100000 - math.hypot(cx - p["x"], cy - p["y"])


def race(p):
    global boost_used
    cx, cy = cps[p["ncp"]]
    nx, ny = cps[(p["ncp"] + 1) % n]
    dist = math.hypot(cx - p["x"], cy - p["y"])
    speed = math.hypot(p["vx"], p["vy"])
    tx, ty = cx - 3 * p["vx"], cy - 3 * p["vy"]
    a = abs(angle_to(p, cx, cy))
    if a >= 90:
        thrust = 0
    else:
        thrust = 100 * math.cos(math.radians(a))
        if dist < 1200:
            thrust *= dist / 1200
        thrust = max(20, min(100, int(thrust)))
    if speed > 0 and dist < 4 * speed and a < 30:
        tx, ty = nx - 3 * p["vx"], ny - 3 * p["vy"]
        thrust = 0 if dist < 2.5 * speed else 50
    if not boost_used and turn > 0 and a < 5 and dist > 5000:
        boost_used = True
        thrust = "BOOST"
    return int(tx), int(ty), thrust


def block(p, target, opps):
    # Wait at / drive to the checkpoint after the leading opponent's next one
    cx, cy = cps[(target["ncp"] + 1) % n]
    d_opp = math.hypot(target["x"] - p["x"], target["y"] - p["y"])
    if d_opp < 2500:
        tx, ty = target["x"] + 2 * target["vx"] - 2 * p["vx"], target["y"] + 2 * target["vy"] - 2 * p["vy"]
    else:
        tx, ty = cx - 3 * p["vx"], cy - 3 * p["vy"]
    a = abs(angle_to(p, tx, ty))
    thrust = 0 if a >= 90 else max(20, int(100 * math.cos(math.radians(a))))
    if d_opp > 2500 and math.hypot(cx - p["x"], cy - p["y"]) < 1500:
        thrust = min(thrust, 30)
    for o in opps:
        nd = math.hypot(p["x"] + p["vx"] - o["x"] - o["vx"], p["y"] + p["vy"] - o["y"] - o["vy"])
        rel = math.hypot(p["vx"] - o["vx"], p["vy"] - o["vy"])
        if nd < 850 and rel > 300:
            thrust = "SHIELD"
    return int(tx), int(ty), thrust


while True:
    me = [read_pod() for _ in range(2)]
    op = [read_pod() for _ in range(2)]
    if turn == 0:
        # angle is -1 on the first turn: face the first checkpoint
        for p in me:
            cx, cy = cps[p["ncp"]]
            p["ang"] = math.degrees(math.atan2(cy - p["y"], cx - p["x"]))
    pm = [progress(("m", i), p) for i, p in enumerate(me)]
    po = [progress(("o", i), p) for i, p in enumerate(op)]
    runner = 0 if pm[0] >= pm[1] else 1
    leader = op[0] if po[0] >= po[1] else op[1]
    out = [None, None]
    out[runner] = race(me[runner])
    out[1 - runner] = block(me[1 - runner], leader, op)
    for o in out:
        print(*o)
    turn += 1
