import random, sim, sys
random.seed(int(sys.argv[2]) if len(sys.argv)>2 else 1)
base = dict(sim.MAPS); fails = 0; tot = 0; fuel = 0
for k in range(1, 6):
    pts, st = base[k]
    for r in range(12):
        x,y,vx,vy,f,ro,pw = st
        s2 = (min(6900,max(100,x+random.randint(-200,200))), min(2900,y+random.randint(-200,100)), vx+random.randint(-10,10), vy+random.randint(-5,5), f, ro, pw)
        sim.MAPS[k] = (pts, s2)
        res = sim.run(sys.argv[1], k); tot += 1
        if not res.startswith('OK'): fails += 1; print(k, s2, res)
        else: fuel += int(res.split('=')[1])
print(fails, '/', tot, 'fuel', fuel)
