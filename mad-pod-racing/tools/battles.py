#!/usr/bin/env python3
"""battles.py OUT.pkl DIR... : turn-by-turn dataset from ranked battle logs (our stderr P lines + both players' commands).

Each game: dict(cps, laps, turns=[...]); each turn: pods[4] = [x, y, vx, vy, ang, ncp, passed] (0,1 ours, 2,3 theirs;
ang = facing before this turn's rotation, tracked from the commands), cmd[4] = (tx, ty, thr) with thr int, 'S' or 'B',
roles = (racerIdx, oppRacerIdx) as our bot saw them, opp = opponent nickname, win = our win.
"""
import glob, math, pickle, re, sys

def parse(path):
    t = open(path).read()
    m = re.search(r'map=([0-9 ]+)', t)
    if not m: return None
    c = list(map(int, m.group(1).split())); cps = list(zip(c[::2], c[1::2])); n = len(cps)
    me = int(re.search(r'  (\d) \S+ \(me', t).group(1))
    rk = re.search(r'ranking \(agent indexes, winner first\): (\d)', t)
    opp = [x for x in re.findall(r'  (\d) (\S+) \((?:me, )?agent_id', t) if int(x[0]) != me][0][1]
    frames = re.findall(r'frame \d+ agent (\d)\n(.*?)(?=\nframe |\nresult)', t, re.S)
    turns = []; pend = {}
    for a, body in frames:
        a = int(a)
        so = re.search(r'stdout: (.*?)(?=\n  \S|\Z)', body, re.S)
        if not so: continue
        lines = [l.split() for l in so.group(1).split('\n') if l.strip()][:2]
        cmds = []
        for l in lines:
            if len(l) < 3: break
            try: int(l[0]); int(l[1])
            except ValueError: break
            th = l[2]; th = 'S' if th == 'SHIELD' else 'B' if th == 'BOOST' else int(float(th)) if th.lstrip('-').replace('.','').isdigit() else None
            if th is None: break
            cmds.append((int(l[0]), int(l[1]), th))
        if len(cmds) != 2: continue
        if a == me:
            P = re.search(r'stderr: P (\S+) (\S+) (\S+) (\S+) R(\d)(\d)', body)
            if not P: continue
            pos = [tuple(map(int, p.replace(',c', ',').split(','))) for p in P.groups()[:4]]
            turns.append(dict(pos=pos, roles=(int(P.group(5)), int(P.group(6))), cmd=cmds + [None, None]))
        else:
            if turns and turns[-1]['cmd'][2] is None and (me == 0): turns[-1]['cmd'][2:] = cmds
            else: pend[len(turns)] = cmds
    # when the opponent plays first (me == 1), its command of turn k precedes our frame of turn k
    if me == 1:
        for k, tr in enumerate(turns):
            if k in pend: tr['cmd'][2:] = pend[k]
    turns = [tr for tr in turns if len(tr['cmd']) == 4 and None not in tr['cmd']]
    # velocities and angles
    ang = [None] * 4; prev = None; out = []
    for k, tr in enumerate(turns):
        pods = []
        for i in range(4):
            x, y, passed = tr['pos'][i]
            if prev is None: vx = vy = 0
            else: vx = math.trunc((x - prev[i][0]) * 0.85); vy = math.trunc((y - prev[i][1]) * 0.85)
            pods.append([x, y, vx, vy, ang[i], (passed + 1) % n, passed])
        for i in range(4):
            tx, ty, th = tr['cmd'][i]; x, y = pods[i][0], pods[i][1]
            if (tx, ty) != (x, y):
                want = math.degrees(math.atan2(ty - y, tx - x)) % 360
                if ang[i] is None: ang[i] = want
                else:
                    da = (want - ang[i] + 540) % 360 - 180
                    ang[i] = (ang[i] + max(-18, min(18, da))) % 360
        out.append(dict(pods=pods, cmd=tr['cmd'], roles=tr['roles'], newang=list(ang)))
        prev = tr['pos']
    return dict(cps=cps, n=n, opp=opp, win=(rk and int(rk.group(1)) == me), turns=out)

games = []
for d in sys.argv[2:]:
    for f in sorted(glob.glob(d.rstrip('/') + '/g*.txt')):
        g = parse(f)
        if g and len(g['turns']) > 20: games.append(g)
pickle.dump(games, open(sys.argv[1], 'wb'))
print(len(games), 'games', sum(len(g['turns']) for g in games), 'turns')
