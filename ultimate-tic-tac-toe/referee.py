#!/usr/bin/env python3
"""referee.py SEED cmd0 cmd1 -> prints winner (0/1, -1 draw). Full Ultimate Tic-Tac-Toe, CG protocol."""
import sys, subprocess, random
LN = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
def won(cells, p): return any(all(cells[i] == p for i in l) for l in LN)
def main():
    seed = int(sys.argv[1]); cmds = sys.argv[2:4]
    random.seed(seed)
    procs = [subprocess.Popen(c, shell=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1) for c in cmds]
    g = [[0]*9 for _ in range(9)]; macro = [0]*9; nxt = -1
    # random opening move for variety (made by player 0 is not allowed: instead pre-place nothing, seed selects first player)
    first = seed % 2
    order = [first, 1 - first]
    last = (-1, -1); p = 0; winner = None
    for turn in range(81):
        who = order[turn % 2]; mark = who + 1
        if nxt >= 0 and macro[nxt] == 0: boards = [nxt]
        else: boards = [b for b in range(9) if macro[b] == 0]
        va = []
        for b in boards:
            for c in range(9):
                if g[b][c] == 0: va.append(((b//3)*3 + c//3, (b%3)*3 + c%3))
        if not va: break
        pr = procs[who]
        try:
            pr.stdin.write(f"{last[0]} {last[1]}\n{len(va)}\n" + "".join(f"{r} {c}\n" for r, c in va)); pr.stdin.flush()
            r, c = map(int, pr.stdout.readline().split())
        except Exception:
            winner = 1 - who; break
        if (r, c) not in va: winner = 1 - who; break
        b = (r//3)*3 + c//3; ce = (r%3)*3 + c%3
        g[b][ce] = mark
        if won(g[b], mark): macro[b] = mark
        elif all(g[b]): macro[b] = 3
        if won(macro, mark): winner = who; break
        if all(macro):
            a, bb = macro.count(1), macro.count(2)
            winner = 0 if a > bb else 1 if bb > a else -1; break
        nxt = ce; last = (r, c)
    for pr in procs:
        try: pr.kill()
        except Exception: pass
    print(winner if winner is not None else -1)
main()
