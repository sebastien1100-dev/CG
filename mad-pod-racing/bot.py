import sys, math

px = py = None
while True:
    x, y, cx, cy = map(int, input().split())
    vx, vy = (0, 0) if px is None else (x - px, y - py)
    px, py = x, y
    # Compensate drift: aim ahead of the checkpoint against current velocity
    tx, ty = cx - 3 * vx, cy - 3 * vy
    dx, dy = cx - x, cy - y
    dist = math.hypot(dx, dy)
    speed = math.hypot(vx, vy)
    thrust = 100
    if speed > 0 and dist > 0:
        cos = (vx * dx + vy * dy) / (speed * dist)
        # Brake when moving away from the target
        if cos < 0:
            thrust = 40
    print(int(tx), int(ty), thrust)
