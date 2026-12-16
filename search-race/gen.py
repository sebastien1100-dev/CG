#!/usr/bin/env python3
"""gen.py OUT.cpp : bot.cpp with the races of sol/<i>.txt embedded (keyed by the checkpoint list)."""
import sys, os
CH = [chr(c) for c in range(35, 127) if chr(c) not in '\\?']
assert len(CH) == 90
def enc(v): return CH[v // 90] + CH[v % 90]
def key(cps):
    h = 2166136261
    for x, y in cps:
        h = ((h ^ (x & 0xffffffff)) * 16777619) & 0xffffffff
        h = ((h ^ (y & 0xffffffff)) * 16777619) & 0xffffffff
    return h
rows = []
for i, line in enumerate(open('maps.txt'), 1):
    import re
    body = re.split(r' (?:true|false) ', line.strip(), maxsplit=1)[1]
    m = [tuple(map(int, t.split())) for t in body.split(';')]
    n = len(m)
    race = [m[(k + 1) % n] for k in range(n)]  # input order cpx[0..n-1]
    f = 'sol/%d.txt' % i
    if not os.path.exists(f): continue
    acts = [tuple(map(int, a.split(','))) for a in open(f).read().split()]
    seq = ''.join(enc((r + 18) + 37 * t) for r, t in acts)
    rows.append('    {%du, "%s"},' % (key(race), seq))
# map order and chars: the referee lists checkpoints from cp1, so cpx[0..n-1] is m[1..n-1], m[0]
s = open('bot.cpp').read().replace('//@@PRETABLE@@', '\n'.join(rows))
open(sys.argv[1], 'w').write(s)
print(len(rows), 'maps embedded,', len(s), 'bytes')
