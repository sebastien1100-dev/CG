#!/usr/bin/env python3
"""Extract a dataset from CodinGame test-game logs played with FULLDBG (stderr 'S' state lines).

Usage: extract.py OUT.txt LOG...
Output, one block per game:
  G <laps> <ncp> <cpx cpy>...
  T <t> then 4 pods: x y vx vy ang ncp passed shieldCd   then 4 commands: tx ty thr
  (thr is an integer, S for SHIELD, B for BOOST)
  E
"""
import re
import sys


def parse(path):
    txt = open(path).read()
    m = re.search(r'map=([0-9 ]+)', txt)
    if not m:
        return None
    c = list(map(int, m.group(1).split()))
    cps = list(zip(c[::2], c[1::2]))
    frames = re.split(r'\nframe ', txt)
    turns = {}
    cur = None
    for fr in frames:
        head = fr.split('\n')[0]
        outs = re.search(r'stdout: (.*)\n\s+(.*)', fr)
        if 'agent 0' in head:
            st = re.search(r'\n\s+S ([-0-9 ]+)\n', fr)
            mt = re.search(r't=(\d+) it', fr)
            if st and mt and outs and len(st.group(1).split()) == 24:
                cur = {'t': int(mt.group(1)), 'S': list(map(int, st.group(1).split())),
                       'me': [outs.group(1).strip(), outs.group(2).strip()]}
            else:
                cur = None
        elif 'agent 1' in head and cur is not None and outs:
            cur['op'] = [outs.group(1).strip(), outs.group(2).strip()]
            turns[cur['t']] = cur
            cur = None
    return cps, turns


def main():
    out = open(sys.argv[1], 'w')
    ngames = nturns = 0
    for path in sys.argv[2:]:
        r = parse(path)
        if not r:
            continue
        cps, turns = r
        if len(turns) < 20:
            continue
        laps = 3
        out.write('G %d %d %s\n' % (laps, len(cps), ' '.join('%d %d' % p for p in cps)))
        passed = [0, 0, 0, 0]
        last = [None] * 4
        shield_cd = [0, 0, 0, 0]
        for t in sorted(turns):
            tr = turns[t]
            S = tr['S']
            cmds = tr['me'] + tr['op']
            pods = []
            for k in range(4):
                x, y, vx, vy, a, nc = S[6 * k:6 * k + 6]
                if last[k] is not None and nc != last[k]:
                    passed[k] += 1
                last[k] = nc
                pods.append('%d %d %d %d %d %d %d %d' % (x, y, vx, vy, a, nc, passed[k], shield_cd[k]))
            cs = []
            for k, cmd in enumerate(cmds):
                p = cmd.split()
                th = p[2]
                code = 'S' if th == 'SHIELD' else 'B' if th == 'BOOST' else str(int(th))
                cs.append('%s %s %s' % (p[0], p[1], code))
                # shield cooldown bookkeeping (state for the next turn)
                if shield_cd[k] > 0:
                    shield_cd[k] -= 1
                if code == 'S':
                    shield_cd[k] = 3
            out.write('T %d %s %s\n' % (t, ' '.join(pods), ' '.join(cs)))
            nturns += 1
        out.write('E\n')
        ngames += 1
    print('games', ngames, 'turns', nturns)


if __name__ == '__main__':
    main()
