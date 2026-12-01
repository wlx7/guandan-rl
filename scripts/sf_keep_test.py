"""Does keeping straight flushes win? The same network on both sides of duplicate deals; one
side's values of non-bomb moves that break its last straight flush are lowered by `delta`
levels (nat: the last natural one; reach: also the last one its wild cards complete; bomb:
instead, playing a straight flush while a 4- or 5-card bomb is also legal; both: nat + bomb).

    python scripts/sf_keep_test.py model.pt --mode nat,bomb --delta 0.05,0.15,0.4,3 --deals 10000

`--mode both --delta 0.05+0.15` lowers breaking by 0.05 and spending by 0.15.
"""
import argparse

import numpy as np
import torch

from guandan import _core
from guandan.agents import segment_argmax, subset_obs
from guandan.duplicate import NetPlayer, duplicate_match
from guandan.model import ACTION_DIM_V1, SF_DIM, load_checkpoint

V1, BRK = ACTION_DIM_V1, ACTION_DIM_V1 + SF_DIM
KIND = 108  # offset of the move-kind one-hot


class SfKeepPlayer(NetPlayer):
    def __init__(self, model, device, delta, mode, delta_bomb=None):
        super().__init__(model, device)
        self.delta, self.mode = delta / 3.0, mode
        self.delta_bomb = self.delta if delta_bomb is None else delta_bomb / 3.0
        self.n = self.hits = self.changed = 0

    def act(self, ro, obs, rows):
        _, _, s, h, a, off = obs
        ss, hh, aa, oo = subset_obs(s, h, a, off, rows)
        q = self.policy.q_values(ss, hh, aa, oo)
        k = aa[:, KIND:KIND + 12]
        plain = (k[:, 1:8].sum(1) > 0)
        flag = np.zeros(len(aa), bool)
        if self.mode in ("nat", "reach", "both"):
            flag |= plain & ((aa[:, BRK + 1] | aa[:, BRK + 2]) > 0) & (aa[:, V1] == 0)
        if self.mode == "reach":
            none_left = (aa[:, V1] | aa[:, V1 + 3] | aa[:, V1 + 5]) == 0
            flag |= plain & ((aa[:, BRK + 4] | aa[:, BRK + 5]) > 0) & none_left
        pen = self.delta * flag
        if self.mode in ("bomb", "both"):
            small = (k[:, 8] > 0) & ((aa[:, 136 + 4] | aa[:, 136 + 5]) > 0)
            has_small = np.add.reduceat(small.astype(np.int64), oo[:-1]) > 0
            fb = (k[:, 9] > 0) & np.repeat(has_small, np.diff(oo))
            pen = pen + self.delta_bomb * fb
            flag = flag | fb
        base = segment_argmax(q, oo)
        ch = segment_argmax(q - pen, oo)
        self.n += len(ch)
        self.hits += int(flag[oo[:-1] + base].sum())
        self.changed += int((ch != base).sum())
        return ch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--opponent", default="")
    ap.add_argument("--delta", default="0.05,0.15,0.4,3")
    ap.add_argument("--mode", default="nat,reach")
    ap.add_argument("--deals", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=515151)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    m, _ = load_checkpoint(args.model, args.device)
    o = m if not args.opponent else load_checkpoint(args.opponent, args.device)[0]
    for mode in args.mode.split(","):
        for ds in args.delta.split(","):
            d, db = (float(x) for x in ds.split("+")) if "+" in ds else (float(ds), None)
            a = SfKeepPlayer(m, args.device, d, mode, db)
            r = duplicate_match(a, NetPlayer(o, args.device), deals=args.deals, seed=args.seed, batch=args.batch,
                                log=lambda t: None)
            print(f"{mode:5s} delta {ds}: score {r['score']:+.4f} ± {r['score_se']:.4f} levels/round, "
                  f"win {r['win_rate'] * 100:.2f}% ± {r['win_rate_se'] * 100:.2f}; network alone would break "
                  f"{a.hits} times in {r['rounds']} rounds, {a.changed} moves changed ({r['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
