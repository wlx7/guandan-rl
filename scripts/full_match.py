"""Full matches between two models, both playing as the app's default AI (network + search):
from 2 until one team passes A, with tribute. Every starting seed is played twice with the
teams swapped.

    python scripts/full_match.py new.pt old.pt --matches 100 --seed 1
    python scripts/full_match.py m.pt m.pt --opponent-endgame fast:worlds=28:early_worlds=16:mid_worlds=20
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from guandan import _core
from guandan.agents import GameAgent, search_config


def play(agents, seed, swap):
    """agents[0] plays team `swap`. Returns (agents[0] won the match, its round wins, rounds)."""
    g = _core.Game(seed)
    wins = rounds = 0
    while True:
        ph = g.phase
        if ph in (0, 1):
            m = agents[(g.current % 2) ^ swap].choose(g)
            g.apply(m[0], m[1], list(m[2]))
        else:
            rounds += 1
            wins += (g.finished[0] % 2) == swap
            if ph == 3:
                return g.winner == swap, wins, rounds
            g.next_round()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("opponent")
    ap.add_argument("--matches", type=int, default=100, help="starting seeds; each is played twice")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--endgame", default="fast", help="search settings of the model, e.g. fast or fast:mid_worlds=32")
    ap.add_argument("--opponent-endgame", default="fast", help="search settings of the opponent")
    args = ap.parse_args()
    agents = [GameAgent(p, "cpu", endgame=search_config(s))
              for p, s in ((args.model, args.endgame), (args.opponent, args.opponent_endgame))]
    won = n = rw = rn = 0
    t0 = time.time()
    for i in range(args.matches):
        for swap in (0, 1):
            w, a, b = play(agents, args.seed * 1_000_003 + i, swap)
            won += w
            n += 1
            rw += a
            rn += b
        p = won / n
        print(f"{n} matches: won {won} ({p * 100:.2f}% ± {np.sqrt(p * (1 - p) / n) * 100:.2f}), "
              f"rounds won {rw}/{rn} ({rw / rn * 100:.2f}%)  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
