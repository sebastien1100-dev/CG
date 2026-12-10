import sys, math

px = py = None
while True:
    x, y, cx, cy, dist, angle = map(int, input().split())
    ox, oy = map(int, input().split())
    vx, vy = (0, 0) if px is None else (x - px, y - py)
    px, py = x, y
    # Aim ahead of the checkpoint to cancel drift
    tx, ty = cx - 3 * vx, cy - 3 * vy
    a = abs(angle)
    if a >= 90:
        thrust = 0
    else:
        thrust = 100 * math.cos(math.radians(a))
        if dist < 1200:
            thrust *= dist / 1200
        thrust = max(20, min(100, int(thrust)))
    print(int(tx), int(ty), thrust)
