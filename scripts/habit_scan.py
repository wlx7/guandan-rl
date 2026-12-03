"""Which kinds of moves does a network play too often or too rarely?

The same network sits on both sides of duplicate deals; on one side the values of one class
of moves are shifted by `delta` levels (negative: discouraged, positive: encouraged), so it
plays that class less or more often. If the shifted side wins, the network misjudges the
class by about that much. This is how the straight-flush / small-bomb habit of v1.15.0 was
found (`sf_keep_test.py`); here the same test runs over many classes.

    python scripts/habit_scan.py model.pt --list
    python scripts/habit_scan.py model.pt --classes all --delta -0.1,0.1 --deals 20000
    python scripts/habit_scan.py model.pt --classes lead_single,pass_opp --part 0/3

A class is a condition on the move (kind, size, wild cards, what it breaks) and on the
decision (leading or following, who holds the trick, how many cards the players hold); see
CLASSES. With many classes some will look good by chance: confirm a hit on another `--seed`.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from guandan.agents import segment_argmax, subset_obs
from guandan.duplicate import NetPlayer, duplicate_match
from guandan.model import ACTION_DIM, ACTION_DIM_V1, SF_DIM, load_checkpoint

# offsets in the action features (features.rs encode_action)
A_KIND, A_LEN, A_WILD, A_LEFT, A_BROKEN = 108, 136, 147, 380, 409
A_SF_BRK = ACTION_DIM_V1 + SF_DIM
# offsets in the state features (features.rs encode_state)
S_CNT_NEXT, S_CNT_MATE, S_CNT_PREV, S_CNT_ME = 784, 812, 840, 868
S_LEAD, S_LAST_KIND, S_LAST_WHO, S_RETURN = 954, 1063, 1102, 1542
PASS, SINGLE, PAIR, TRIPLE, FULL, STRAIGHT, TUBE, PLATE, BOMB, SFLUSH, JOKERS, TRIBUTE = range(12)


class Ctx:
    """The decisions of one batch: `s` one row per decision, `a` one row per legal move,
    `seg` the decision of every move."""

    def __init__(self, s, a, off):
        self.s, self.a, self.off = s, a, off
        self.seg = np.repeat(np.arange(len(off) - 1), np.diff(off))

    def per_move(self, x):
        return x[self.seg]

    def kind(self, *ks):
        return self.a[:, [A_KIND + k for k in ks]].any(1)

    def length(self, lo, hi=None):
        n = self.a[:, A_LEN:A_LEN + 11].argmax(1)
        return (n >= lo) & (n <= (lo if hi is None else hi))

    @property
    def play(self):  # a move of the play phase (not returning tribute)
        return ~self.kind(TRIBUTE)

    @property
    def any_bomb(self):
        return self.kind(BOMB, SFLUSH, JOKERS)

    @property
    def plain(self):
        return self.kind(SINGLE, PAIR, TRIPLE, FULL, STRAIGHT, TUBE, PLATE)

    @property
    def lead(self):
        return self.per_move(self.s[:, S_LEAD] > 0)

    def held_by(self, who):  # 1 next opponent, 2 partner, 3 previous opponent
        return self.per_move((self.s[:, S_LEAD] == 0) & (self.s[:, S_LAST_WHO + who] > 0))

    @property
    def opp(self):
        return self.held_by(1) | self.held_by(3)

    def last_kind(self, *ks):
        return self.per_move(self.s[:, [S_LAST_KIND + k for k in ks]].any(1))

    def count(self, base):  # cards a player holds
        return self.per_move(self.s[:, base:base + 28].argmax(1))

    @property
    def opp_min(self):  # cards of the opponent with fewer cards (0 = already out)
        a, b = self.count(S_CNT_NEXT), self.count(S_CNT_PREV)
        a, b = np.where(a == 0, 99, a), np.where(b == 0, 99, b)
        return np.minimum(a, b)

    @property
    def wild(self):
        return self.a[:, A_WILD + 1:A_WILD + 3].any(1)

    @property
    def breaks_bomb(self):
        return self.a[:, A_BROKEN + 1:A_BROKEN + 4].any(1)

    @property
    def top_card(self):  # a single / pair of the level rank or a joker (key 13..15)
        return self.a[:, 120 + 13:120 + 16].any(1)


def _lead(k):
    return lambda c: c.lead & c.kind(k)


def _follow(k):
    return lambda c: c.opp & c.kind(k)


CLASSES = {
    # what to lead
    "lead_single": _lead(SINGLE),
    "lead_pair": _lead(PAIR),
    "lead_triple": _lead(TRIPLE),
    "lead_full": _lead(FULL),
    "lead_straight": _lead(STRAIGHT),
    "lead_tube": _lead(TUBE),
    "lead_plate": _lead(PLATE),
    "lead_bomb": lambda c: c.lead & c.any_bomb,
    "lead_top": lambda c: c.lead & c.kind(SINGLE, PAIR) & c.top_card,
    "lead_wild": lambda c: c.lead & c.plain & c.wild,
    "lead_break_bomb": lambda c: c.lead & c.breaks_bomb,
    "lead_single_early": lambda c: c.lead & c.kind(SINGLE) & (c.count(S_CNT_ME) >= 18),
    "lead_single_late": lambda c: c.lead & c.kind(SINGLE) & (c.count(S_CNT_ME) <= 8),
    "lead_small_to_opp_few": lambda c: c.lead & c.kind(SINGLE, PAIR) & (c.opp_min <= 2),
    # passing
    "pass_mate": lambda c: c.held_by(2) & c.kind(PASS),
    "pass_opp": lambda c: c.opp & c.kind(PASS) & c.last_kind(SINGLE, PAIR, TRIPLE, FULL, STRAIGHT, TUBE, PLATE),
    "pass_opp_bomb": lambda c: c.opp & c.kind(PASS) & c.last_kind(BOMB, SFLUSH),
    "pass_opp_few": lambda c: c.opp & c.kind(PASS) & (c.opp_min <= 5),
    "pass_next_opp": lambda c: c.held_by(1) & c.kind(PASS),
    "pass_prev_opp": lambda c: c.held_by(3) & c.kind(PASS),
    "pass_opp_single": lambda c: c.opp & c.kind(PASS) & c.last_kind(SINGLE),
    "pass_opp_pair": lambda c: c.opp & c.kind(PASS) & c.last_kind(PAIR),
    # following an opponent without a bomb
    "follow_single": _follow(SINGLE),
    "follow_pair": _follow(PAIR),
    "follow_triple": lambda c: c.opp & c.kind(TRIPLE, FULL),
    "follow_long": lambda c: c.opp & c.kind(STRAIGHT, TUBE, PLATE),
    "follow_top": lambda c: c.opp & c.kind(SINGLE, PAIR) & c.top_card,
    "follow_wild": lambda c: c.opp & c.plain & c.wild,
    "follow_break_bomb": lambda c: c.opp & c.breaks_bomb,
    "over_mate": lambda c: c.held_by(2) & c.plain,
    "over_mate_bomb": lambda c: c.held_by(2) & c.any_bomb,
    # bombs
    "bomb_on_plain": lambda c: c.opp & c.any_bomb & c.last_kind(SINGLE, PAIR, TRIPLE, FULL, STRAIGHT, TUBE, PLATE),
    "bomb_on_bomb": lambda c: c.opp & c.any_bomb & c.last_kind(BOMB, SFLUSH),
    "bomb_early": lambda c: c.opp & c.any_bomb & (c.opp_min >= 15),
    "bomb_late": lambda c: c.opp & c.any_bomb & (c.opp_min <= 6),
    "bomb_on_single": lambda c: c.opp & c.any_bomb & c.last_kind(SINGLE, PAIR),
    "bomb4": lambda c: c.play & c.kind(BOMB) & c.length(4),
    "bomb5": lambda c: c.play & c.kind(BOMB) & c.length(5),
    "bomb6": lambda c: c.play & c.kind(BOMB) & c.length(6, 10),
    "bomb_sf": lambda c: c.play & c.kind(SFLUSH),
    "bomb_jokers": lambda c: c.play & c.kind(JOKERS),
    "bomb_wild": lambda c: c.play & c.kind(BOMB, SFLUSH) & c.wild,
    # wider classes, to confirm what the narrow ones hint at
    "any_bomb": lambda c: c.play & c.any_bomb,
    "take_from_mate": lambda c: c.held_by(2) & ~c.kind(PASS),
    "bomb_or_take": lambda c: (c.play & c.any_bomb) | (c.held_by(2) & ~c.kind(PASS)),
    # anything
    "wild_plain": lambda c: c.plain & c.wild,
    "break_bomb": lambda c: c.play & c.breaks_bomb,
    "break_sf": lambda c: c.plain & c.a[:, [A_SF_BRK + 1, A_SF_BRK + 2]].any(1),
    "sf_spent": lambda c: c.a[:, ACTION_DIM - 1] > 0,
    "go_out": lambda c: c.play & (c.a[:, A_LEFT] > 0) & ~c.kind(PASS),
}


class ShiftPlayer(NetPlayer):
    """The network with the values of one class of moves shifted by `delta` levels."""

    def __init__(self, model, device, cls, delta):
        super().__init__(model, device)
        self.cls, self.delta = CLASSES[cls], delta / 3.0
        self.n = self.base_hits = self.changed = 0

    def act(self, ro, obs, rows):
        _, _, s, h, a, off = obs
        ss, hh, aa, oo = subset_obs(s, h, a, off, rows)
        q = self.policy.q_values(ss, hh, aa, oo)
        flag = self.cls(Ctx(ss, aa, oo))
        base = segment_argmax(q, oo)
        ch = segment_argmax(q + self.delta * flag, oo)
        self.n += len(ch)
        self.base_hits += int(flag[oo[:-1] + base].sum())
        self.changed += int((ch != base).sum())
        return ch


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("--classes", default="all")
    ap.add_argument("--delta", default="-0.1,0.1", help="shifts in levels (negative discourages the class)")
    ap.add_argument("--deals", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=616161)
    ap.add_argument("--part", default="0/1", help="i/n: every n-th class starting at i (to run in parallel)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        print("\n".join(CLASSES))
        return
    torch.set_grad_enabled(False)
    model, _ = load_checkpoint(args.model, args.device)
    model.eval()
    names = list(CLASSES) if args.classes == "all" else args.classes.split(",")
    i, n = (int(x) for x in args.part.split("/"))
    for name in names[i::n]:
        for d in (float(x) for x in args.delta.split(",")):
            p = ShiftPlayer(model, args.device, name, d)
            r = duplicate_match(p, NetPlayer(model, args.device), deals=args.deals, seed=args.seed,
                                batch=args.batch, log=lambda t: None)
            z = r["score"] / max(r["score_se"], 1e-9)
            print(f"{name:22s} {d:+.2f}: score {r['score']:+.4f} ± {r['score_se']:.4f} ({z:+.1f} SE), "
                  f"win {r['win_rate'] * 100:.2f}% ± {r['win_rate_se'] * 100:.2f}; class played "
                  f"{p.base_hits / r['rounds']:.2f}/round, {p.changed / r['rounds']:.3f} moves/round changed "
                  f"({r['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
