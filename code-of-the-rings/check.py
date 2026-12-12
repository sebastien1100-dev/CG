import sys, random, subprocess
def run(prog):
    cells = [0]*30; p = 0; res = []; i = 0; steps = 0
    while i < len(prog):
        c = prog[i]; steps += 1
        if c == '>': p = (p+1) % 30
        elif c == '<': p = (p-1) % 30
        elif c == '+': cells[p] = (cells[p]+1) % 27
        elif c == '-': cells[p] = (cells[p]-1) % 27
        elif c == '.': res.append(' ' if cells[p] == 0 else chr(64+cells[p]))
        i += 1
    return ''.join(res), steps
random.seed(1); tot = 0
for t in range(200):
    n = random.randint(1, 500); s = ''.join(random.choice(' ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:random.randint(2,27)]) for _ in range(n))
    o = subprocess.run(['python3', 'cotr.py'], input=s, capture_output=True, text=True).stdout.strip()
    r, st = run(o); tot += len(o)
    assert r == s and st <= 4000, (s, st)
print('ok', tot)
