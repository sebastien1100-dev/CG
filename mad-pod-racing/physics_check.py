import re, math, sys
sys.argv = ['x']
src = open('/home/user/CG/mad-pod-racing/referee.py').read().split('def main')[0]
exec(src)
log = open('/tmp/claude-0/s/125182042818/scratchpad/vs_2582858_41.log').read()
m = re.search(r'map=([0-9 ]+)', log); c = list(map(int, m.group(1).split())); cps = list(zip(c[::2], c[1::2])); n = len(cps)
frames = re.split(r'\nframe ', log)
turns = []  # (state, myout, oppout)
cur = None
for fr in frames:
    head = fr.split('\n')[0]
    st = re.search(r'\n\s+S ([-0-9 ]+)\n', fr)
    outs = re.search(r'stdout: (.*)\n\s+(.*)', fr)
    if 'agent 0' in head and st and len(st.group(1).split()) == 24:
        mt = re.search(r't=(\d+) it', fr)
        if not mt: continue
        tn = int(mt.group(1))
        cur = {'S': list(map(int, st.group(1).split())), 'me': [outs.group(1).strip(), outs.group(2).strip()], 't': tn}
    elif 'agent 1' in head and cur is not None and outs:
        cur['op'] = [outs.group(1).strip(), outs.group(2).strip()]
        turns.append(cur); cur = None
import os
MASSMODE=int(os.environ.get('MM','0'))
byt0 = {tr['t']: tr for tr in turns}
errs = []
for t in range(1, len(turns) - 1):
    if turns[t + 1]['t'] != turns[t]['t'] + 1: continue
    S = turns[t]['S']; N = turns[t + 1]['S']
    pods = []
    for k in range(4):
        x, y, vx, vy, a, nc = S[6 * k:6 * k + 6]
        p = Pod(x, y); p.vx, p.vy, p.ang, p.ncp = float(vx), float(vy), float(a), nc
        pods.append(p)
    cmds = turns[t]['me'] + turns[t]['op']
    for k, cmd in enumerate(cmds):
        p = pods[k]; tx, ty, th = cmd.split()[:3]; tx = int(tx); ty = int(ty)
        want = math.degrees(math.atan2(ty - p.y, tx - p.x)) % 360
        da = (want - p.ang + 540) % 360 - 180; da = max(-18, min(18, da)); p.ang = (p.ang + da) % 360
        T = turns[t]['t']
        recent = [byt0.get(T - d) for d in (1, 2, 3)]
        cd = any(r is not None and (r['me'] + r['op'])[k].split()[2] == 'SHIELD' for r in recent)
        p.shield = th == 'SHIELD' or (MASSMODE == 1 and cd)
        tt = 0 if (th == 'SHIELD' or cd) else (650 if th == 'BOOST' else int(th))
        r = math.radians(p.ang); p.vx += math.cos(r) * tt; p.vy += math.sin(r) * tt
    # move
    tcur = 0.0; last = None
    collided = False
    for _ in range(20):
        lim = 1 - tcur; best = None
        for i in range(4):
            a = pods[i]
            for j in range(i + 1, 4):
                if last == (i, j): continue
                b = pods[j]
                ct = col_time(a.x - b.x, a.y - b.y, a.vx - b.vx, a.vy - b.vy, 640000.0, lim)
                if ct is not None and (best is None or ct < best[0]): best = (ct, i, j)
        if best is None:
            for p in pods: p.x += p.vx * lim; p.y += p.vy * lim
            break
        ct, i, j = best
        for p in pods: p.x += p.vx * ct; p.y += p.vy * ct
        tcur += ct; bounce(pods[i], pods[j]); last = (i, j); collided = True
    for p in pods:
        p.x = round(p.x); p.y = round(p.y); p.vx = math.trunc(p.vx * 0.85); p.vy = math.trunc(p.vy * 0.85)
    for k in range(4):
        x, y, vx, vy = N[6 * k:6 * k + 4]
        e = abs(pods[k].x - x) + abs(pods[k].y - y) + abs(pods[k].vx - vx) + abs(pods[k].vy - vy)
        errs.append((e, collided, t, k, cmds[k], (pods[k].x, pods[k].y, pods[k].vx, pods[k].vy), (x, y, vx, vy)))
nc = [e for e in errs if not e[1]]; co = [e for e in errs if e[1]]
print('turns', len(turns), 'no-collision err>2:', sum(1 for e in nc if e[0] > 2), '/', len(nc), ' collision err>2:', sum(1 for e in co if e[0] > 2), '/', len(co))
for e in sorted(co, key=lambda e: -e[0])[:8]: print(e)
print('--- non-collision errors')
for e in sorted(nc, key=lambda e: -e[0])[:12]: print(e)
