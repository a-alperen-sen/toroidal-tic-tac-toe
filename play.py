#!/usr/bin/env python3
"""Toroidal 4x4 tic-tac-toe vs an optimal (minimax) opponent.

Board is (Z/4Z)^2: rows/cols wrap. A winning line is any 4 cells
{p + k*v : k=0..3} for a step v of order 4. The 6 direction classes give
24 lines (incl. slope 2 and slope 1/2). First player has a forced win.
"""
from functools import lru_cache

def idx(x, y): return (x % 4) + 4 * (y % 4)
def xy(c): return (c % 4, c // 4)

DIRS = [(1, 0), (0, 1), (1, 1), (1, 3), (1, 2), (2, 1)]
_lines = set()
for a, b in DIRS:
    for px in range(4):
        for py in range(4):
            L = frozenset(idx(px + k * a, py + k * b) for k in range(4))
            if len(L) == 4:
                _lines.add(L)
LINES = [tuple(sorted(L)) for L in _lines]
LM = [sum(1 << c for c in L) for L in LINES]
FULL = (1 << 16) - 1

def wins(mask): return any((mask & l) == l for l in LM)

def won_line(mask):
    for L, lm in zip(LINES, LM):
        if (mask & lm) == lm:
            return L
    return None

import sys
sys.setrecursionlimit(100000)

@lru_cache(maxsize=None)
def solve(xm, om, turn):
    """Return (value, dist) for the side to move. value: 1 win / 0 draw / -1 loss.
    dist = plies until the result is realized (small=win fast, large=lose slow)."""
    occ = xm | om
    if occ == FULL:
        return (0, 0)
    my = xm if turn == 0 else om
    best = None
    for c in range(16):
        bit = 1 << c
        if occ & bit:
            continue
        nm = my | bit
        if wins(nm):
            cand = (1, 1)
        else:
            sub = solve(nm, om, 1) if turn == 0 else solve(xm, nm, 0)
            cand = (-sub[0], sub[1] + 1)
        if best is None:
            best = cand
            continue
        bv, bd = best
        cv, cd = cand
        if cv > bv:
            best = cand
        elif cv == bv:
            take = (cd < bd) if cv == 1 else (cd > bd) if cv == -1 else (cd < bd)
            if take:
                best = cand
    return best

def best_move(xm, om, turn):
    """Optimal move for `turn`: maximize value, then win fast / lose slow."""
    occ = xm | om
    my = xm if turn == 0 else om
    best = None
    bm = None
    for c in range(16):
        bit = 1 << c
        if occ & bit:
            continue
        nm = my | bit
        if wins(nm):
            cand = (1, 1)
        else:
            sub = solve(nm, om, 1) if turn == 0 else solve(xm, nm, 0)
            cand = (-sub[0], sub[1] + 1)
        if best is None:
            best, bm = cand, c
            continue
        bv, bd = best
        cv, cd = cand
        if cv > bv:
            best, bm = cand, c
        elif cv == bv:
            take = (cd < bd) if cv == 1 else (cd > bd) if cv == -1 else (cd < bd)
            if take:
                best, bm = cand, c
    return bm, best

def render(xm, om, win=None):
    glyph = {}
    for c in range(16):
        if xm & (1 << c):
            glyph[c] = "X"
        elif om & (1 << c):
            glyph[c] = "O"
        else:
            glyph[c] = "."
    hl = set(win) if win else set()
    print("\n     x=0 1 2 3")
    print("    +--------+")
    for y in range(4):
        row = []
        for x in range(4):
            c = idx(x, y)
            g = glyph[c]
            row.append(f"({g})" if c in hl else f" {g} ")
        print(f"y={y} |" + "".join(row).replace("  ", " ") + "|")
    print("    +--------+")

def parse(s):
    s = s.replace(",", " ").split()
    if len(s) != 2:
        return None
    try:
        x, y = int(s[0]), int(s[1])
    except ValueError:
        return None
    if not (0 <= x < 4 and 0 <= y < 4):
        return None
    return idx(x, y)

def main():
    print(__doc__)
    while True:
        ans = input("Do you want to go first? [Y/n] ").strip().lower()
        if ans in ("", "y", "yes"):
            human = 0  # human is X
            break
        if ans in ("n", "no"):
            human = 1  # human is O
            break
        print("Please answer y or n.")
    hsym = "X" if human == 0 else "O"
    print(f"\nYou are {hsym}. Enter moves as 'x y' (0..3). Board wraps (toroidal).")

    xm = om = 0
    turn = 0
    while True:
        win = won_line(xm) or won_line(om)
        if win is not None:
            render(xm, om, win)
            winner = "X" if won_line(xm) else "O"
            print(f"\n{winner} wins on line {[xy(c) for c in win]}.")
            print("You win!" if (winner == hsym) else "Computer wins.")
            break
        if (xm | om) == FULL:
            render(xm, om)
            print("\nDraw.")
            break

        render(xm, om)
        if turn == human:
            v = solve(xm, om, turn)
            print(f"[your position value: {v[0]:+d}]")
            while True:
                mv = parse(input(f"{hsym} move > "))
                if mv is None:
                    print("Bad input. Use 'x y' with 0..3.")
                    continue
                if (xm | om) & (1 << mv):
                    print("Occupied. Pick an empty cell.")
                    continue
                break
        else:
            mv, val = best_move(xm, om, turn)
            print(f"Computer plays {xy(mv)}  (value {val[0]:+d}, dist {val[1]}).")
        if turn == 0:
            xm |= 1 << mv
        else:
            om |= 1 << mv
        turn ^= 1

if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nBye.")
