s = input()
N, A = 30, 27
val = lambda c: 0 if c == ' ' else ord(c) - 64
cells = [0] * N
pos = 0
out = []
for ch in s:
    v = val(ch)
    best = None
    for c in range(N):
        mv = (c - pos) % N
        mv = mv if mv <= N - mv else mv - N
        dv = (v - cells[c]) % A
        dv = dv if dv <= A - dv else dv - A
        cost = abs(mv) + abs(dv)
        if best is None or cost < best[0]:
            best = (cost, c, mv, dv)
    _, c, mv, dv = best
    out.append(('>' * mv if mv > 0 else '<' * -mv) + ('+' * dv if dv > 0 else '-' * -dv) + '.')
    pos, cells[c] = c, v
print(''.join(out))
