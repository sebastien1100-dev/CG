import math, sys, subprocess
G = 3.711
MAPS = {
1: ([(0,100),(1000,500),(1500,1500),(3000,1000),(4000,150),(5500,150),(6999,800)], (2500,2700,0,0,550,0,0)),
2: ([(0,100),(1000,500),(1500,100),(3000,100),(3500,500),(3700,200),(5000,1500),(5800,300),(6000,1000),(6999,2000)], (6500,2800,-100,0,600,90,0)),
3: ([(0,100),(1000,500),(1500,1500),(3000,1000),(4000,150),(5500,150),(6999,800)], (6500,2800,-90,0,750,90,0)),
4: ([(0,1000),(300,1500),(350,1400),(500,2000),(800,1800),(1000,2500),(1200,2100),(1500,2400),(2000,1000),(2200,500),(2500,100),(2900,800),(3000,500),(3200,1000),(3500,2000),(3800,800),(4000,200),(5000,200),(5500,1500),(6999,2800)], (500,2700,100,0,800,-90,0)),
5: ([(0,1000),(300,1500),(350,1400),(500,2100),(1500,2100),(2000,200),(2500,500),(2900,300),(3000,200),(3200,1000),(3500,500),(3800,800),(4000,200),(4200,800),(4800,600),(5000,1200),(5500,900),(6000,500),(6500,300),(6999,500)], (6500,2700,-50,0,1000,90,0)),
}
def ground(pts, x):
    for (x1,y1),(x2,y2) in zip(pts, pts[1:]):
        if x1 <= x <= x2: return y1 + (y2-y1)*(x-x1)/(x2-x1), y1 == y2
    return -1e9, False
def run(prog, k, verbose=False):
    pts, (x,y,vx,vy,fuel,rot,pw) = MAPS[k]
    x,y,vx,vy = float(x),float(y),float(vx),float(vy)
    p = subprocess.Popen([sys.executable, prog], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    p.stdin.write(f"{len(pts)}\n" + "".join(f"{a} {b}\n" for a,b in pts))
    for t in range(500):
        p.stdin.write(f"{round(x)} {round(y)} {round(vx)} {round(vy)} {fuel} {rot} {pw}\n"); p.stdin.flush()
        ra, pa = map(int, p.stdout.readline().split())
        rot += max(-15, min(15, ra - rot)); pw += max(-1, min(1, pa - pw))
        if pw > fuel: pw = fuel
        fuel -= pw
        r = math.radians(rot); ax = -pw*math.sin(r); ay = pw*math.cos(r) - G
        nx, ny = x + vx + ax/2, y + vy + ay/2
        vx += ax; vy += ay
        if verbose: print(t, round(nx), round(ny), round(vx), round(vy), fuel, rot, pw)
        if not (0 <= nx < 7000 and 0 <= ny < 3000): p.kill(); return f"out at {round(nx)},{round(ny)}"
        # check crossing ground (sample along path)
        for s in range(1, 11):
            px, py = x + (nx-x)*s/10, y + (ny-y)*s/10
            gy, flat = ground(pts, px)
            if py <= gy:
                p.kill()
                ok = flat and rot == 0 and abs(vy) <= 40 and abs(vx) <= 20
                return ("OK fuel=%d" % fuel) if ok else f"CRASH x={round(px)} flat={flat} rot={rot} vx={vx:.0f} vy={vy:.0f}"
        x, y = nx, ny
    p.kill(); return "timeout"
if __name__ == "__main__":
    prog = sys.argv[1]
    ks = [int(a) for a in sys.argv[2:]] or [1,2,3,4,5]
    for k in ks: print(k, run(prog, k, verbose=len(sys.argv) > 2 and len(ks) == 1 and False))
