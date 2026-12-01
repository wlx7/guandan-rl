"""How a model values and uses straight flushes (the checks of issue #2).

    python scripts/sf_diag.py python/guandan/models/guandan-medium.pt [--rounds 400]

1. Holding the same 22 cards plus five more, after the opponent leads the spade A: the network's
   value of passing with a natural straight flush (diamond 4-8) against a plain straight, a
   4-card bomb (6666 + one card) and a 5-card bomb. A straight flush beats 4- and 5-card bombs
   and can also be played as a straight, so it should be worth at least as much as each.
2. Answering 8888 while holding 9999, five 10s and the diamond 3-7: how often the network keeps
   the straight flush (plays a bomb) rather than spending it.
3. Self-play with the network alone: of the players dealt a natural straight flush (or one a
   wild card completes), how many play a straight flush during the round; how often a plain
   move breaks the last straight flush of a hand; and, when a straight flush and a 4- or
   5-card bomb are both legal and one of the two is played, how often it is the straight flush.
"""
from __future__ import annotations

import argparse

import numpy as np

from guandan import _core
from guandan.agents import build_fastnet
from guandan.npnet import load_numpy_model


def ct(rank, suit):  # rank 2..14, suit 0 = spades, 1 = hearts, 2 = clubs, 3 = diamonds
    return (rank - 2) * 4 + suit


def sf_windows(hand_types, level):
    """(natural windows, windows completable with the hand's wild cards)"""
    wt = level * 4 + 1
    cnt = np.zeros(54, int)
    for t in hand_types:
        cnt[t] += 1
    nat = reach = 0
    for s in range(4):
        for p in range(10):
            miss = 0
            for i in range(5):
                r = 12 if p + i == 0 else p + i - 1
                t = r * 4 + s
                if t == wt or cnt[t] == 0:
                    miss += 1
            nat += miss == 0
            reach += miss <= cnt[wt]
    return nat, reach


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--rounds", type=int, default=400)
    args = ap.parse_args()
    model, _ = load_numpy_model(args.model)
    f = build_fastnet(model)

    # 1. values of five kept cards (same other 22 cards), playing 2, after the spade A is led
    pool = {ct(r, s) for r in range(4, 9) for s in range(4)} | {ct(2, 1)}
    sa = ct(14, 0)
    pk = {"plain": [ct(4, 0), ct(5, 2), ct(6, 1), ct(7, 3), ct(8, 0)],
          "sf": [ct(4, 3), ct(5, 3), ct(6, 3), ct(7, 3), ct(8, 3)],
          "b4": [ct(6, 0), ct(6, 1), ct(6, 2), ct(6, 3), ct(8, 3)],
          "b5": [ct(6, 0), ct(6, 1), ct(6, 2), ct(6, 3), ct(6, 0)]}
    vals = {k: [] for k in pk}
    rng = np.random.default_rng(2026)
    for trial in range(80):
        other = [t for t in range(54) for _ in range(2) if t not in pool]
        other.remove(sa)
        rng.shuffle(other)
        base22, rem = other[:22], other[22:]
        full = [t for t in pool for _ in range(2)]
        for name, cards in pk.items():
            rest = rem + list(full)
            for c in cards:
                rest.remove(c)
            np.random.default_rng(7777 + trial).shuffle(rest)
            g = _core.Game(30000 + trial)
            g.set_view([0, 0], 0, 0, [base22 + cards, rest[:27], rest[27:54], [sa] + rest[54:80]], 3)
            g.apply(1, 12, [sa])
            mv, q, _ = f.evaluate_game(g, False)
            vals[name].append(q[next(i for i, m in enumerate(mv) if m[0] == 0)] * 3)
    print("1. value of passing, kept straight flush minus kept ... (levels; share of deals where the SF is worth more)")
    for b in ("plain", "b4", "b5"):
        d = np.array(vals["sf"]) - np.array(vals[b])
        print(f"   {b:5s}: {d.mean():+.3f}  ({(d > 0).mean() * 100:.0f}%)")

    # 2. answering 8888
    keep4 = keep5 = 0
    n = 60
    for trial in range(n):
        mine = [ct(3, 3), ct(4, 3), ct(5, 3), ct(6, 3), ct(7, 3)] + [ct(9, s) for s in range(4)] + [ct(10, s) for s in range(4)] + [ct(10, 0)]
        opp = [ct(8, s) for s in range(4)]
        full = [t for t in range(54) for _ in range(2)]
        for c in mine + opp:
            full.remove(c)
        np.random.default_rng(8000 + trial).shuffle(full)
        g = _core.Game(70000 + trial)
        g.set_view([0, 0], 0, 0, [mine + full[:13], full[13:40], full[40:67], opp + full[67:90]], 3)
        g.apply(8, 6, opp)
        mv, q, _ = f.evaluate_game(g, False)
        qb4 = next(v for m, v in zip(mv, q) if m[0] == 8 and len(m[2]) == 4 and m[1] == 7)
        qb5 = next(v for m, v in zip(mv, q) if m[0] == 8 and len(m[2]) == 5 and m[1] == 8)
        qsf = next(v for m, v in zip(mv, q) if m[0] == 9 and m[1] == 2)
        keep4 += qb4 > qsf
        keep5 += qb5 > qsf
    print(f"2. answering 8888, keeps the straight flush: with 9999 {keep4 / n * 100:.0f}%, with five 10s {keep5 / n * 100:.0f}%")

    # 3. self-play: straight flushes dealt vs played
    dealt_nat = played_nat = dealt_w = played_w = 0
    sf_plays = sf_on_plain = 0
    breaks_nat = breaks_w = 0  # non-bomb moves that leave fewer straight flushes in the mover's hand
    both_sf = both_bomb = 0  # a straight flush and a 4-/5-card bomb legal: which one is played
    for r in range(args.rounds):
        g = _core.Game(900000 + r)
        lv = g.level
        hands = [g.hand(p) for p in range(4)]
        info = [sf_windows(h, lv) for h in hands]
        played = [False] * 4
        for _ in range(400):
            if g.phase != 1:
                break
            p = g.current
            last = g.last_move()
            mv, q, _ = f.evaluate_game(g, False)
            m = mv[int(np.argmax(q))]
            if m[0] in (8, 9) and any(x[0] == 9 for x in mv) and any(x[0] == 8 and len(x[2]) <= 5 for x in mv):
                both_sf += m[0] == 9
                both_bomb += m[0] == 8 and len(m[2]) <= 5
            if m[0] == 9:
                played[p] = True
                sf_plays += 1
                sf_on_plain += last is not None and last[0] not in (8, 9, 10)
            before = sf_windows(g.hand(p), lv) if m[0] not in (0, 8, 9, 10) else None
            g.apply(m[0], m[1], list(m[2]))
            if before is not None and len(g.hand(p)) > 0:
                after = sf_windows(g.hand(p), lv)
                breaks_nat += after[0] == 0 < before[0]
                breaks_w += before[0] == 0 and after[1] == 0 < before[1]
        for p in range(4):
            nat, reach = info[p]
            if nat:
                dealt_nat += 1
                played_nat += played[p]
            elif reach:
                dealt_w += 1
                played_w += played[p]
    print(f"3. self-play {args.rounds} rounds: dealt a natural straight flush {dealt_nat}, played one {played_nat / max(1, dealt_nat) * 100:.0f}%; "
          f"dealt one a wild card completes {dealt_w}, played one {played_w / max(1, dealt_w) * 100:.0f}%; "
          f"straight flushes played on a non-bomb {sf_on_plain}/{sf_plays}")
    print(f"   non-bomb moves that break the last natural straight flush in hand: {breaks_nat}; "
          f"that break the last one a wild card completes: {breaks_w}")
    print(f"   a straight flush and a 4-/5-card bomb both legal, one of them played: the straight flush "
          f"{both_sf} times, the bomb {both_bomb} times ({both_sf / max(1, both_sf + both_bomb) * 100:.0f}% straight flush)")


if __name__ == "__main__":
    main()
