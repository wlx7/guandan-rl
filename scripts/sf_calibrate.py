"""Correct a network's habit of spending a straight flush while a 4- or 5-card bomb would do.

`sf_keep_test.py --mode bomb` measures the habit: on duplicate deals a network whose value of
such a straight flush is lowered by 0.15-0.3 levels beats itself (+0.012 levels per round for
v1.15.0). Ordinary self-play does not unlearn it in reasonable time, because the network
never plays the smaller bomb there and so never sees how it turns out.

Such moves have a feature of their own (the last action feature). This script sets the
weights of that one input so that the network's value of these moves drops by `--delta`
levels; no other weight changes, so every other move keeps exactly its value.

    python scripts/sf_calibrate.py collect model.pt data_0.npz --seed 0 --decisions 50000
    python scripts/sf_calibrate.py train model.pt out.pt data_*.npz

`collect` plays the corrected policy and keeps the moves in question: all of those the
correction can change (the straight flush is the network's best move or within `--delta` of
it) and a sample of the others. `widen` first gives a network trained before the feature
existed (445 action features) the new input, with weights 0.

Check the result with `sf_keep_test.py --mode bomb` (lowering the value further should gain
nothing any more) and against the original network on duplicate deals.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from guandan import _core
from guandan.agents import HIST_DIM, HIST_LEN, BatchPolicy, choose_from_q, sf_spent_flags, unpack_obs
from guandan.model import ACTION_DIM, load_checkpoint, save_checkpoint


def widen(src, dst):
    """445 -> 446 action features: a zero column for the new input of the scoring head."""
    obj = torch.load(src, map_location="cpu", weights_only=False)
    w = obj["state_dict"]["head.0.0.weight"]
    obj["state_dict"]["head.0.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], 1, dtype=w.dtype)], dim=1)
    obj["state_dict"] = {k: v for k, v in obj["state_dict"].items() if not k.startswith("oracle_head.")}
    if isinstance(obj.get("config"), dict):
        obj["config"]["oracle_head"] = False
    torch.save(obj, dst)
    print(f"{dst}: head.0.0.weight {tuple(w.shape)} -> {tuple(obj['state_dict']['head.0.0.weight'].shape)}")


def collect(args):
    torch.set_grad_enabled(False)
    model, _ = load_checkpoint(args.model, args.device)
    model.eval()
    pol = BatchPolicy(model, args.device)
    env = _core.VecEnv(args.envs, 77_000_000 + args.seed * 7919, True)
    rng = np.random.default_rng(args.seed)
    S, H, A, Q, C = [], [], [], [], []
    n_crit = seen = 0
    t0 = time.time()
    while n_crit < args.decisions:
        _, s, h, a, off = unpack_obs(env.observe())
        q = pol.q_values(s, h, a, off)
        f = a[:, ACTION_DIM - 1] > 0
        assert (f == sf_spent_flags(a, off)).all(), "the engine's feature differs from its definition"
        best = np.repeat(np.maximum.reduceat(q, off[:-1]), np.diff(off))
        crit = f & (q >= best - args.delta / 3.0)
        keep = crit | (f & (rng.random(len(f)) < args.others))
        dec = np.repeat(np.arange(len(off) - 1), np.diff(off))
        for j in np.nonzero(keep)[0]:
            S.append(s[dec[j]].copy())
            H.append(np.packbits(h[dec[j]].reshape(-1)))
            A.append(a[j].copy())
            Q.append(q[j])
            C.append(bool(crit[j]))
        n_crit += int(crit.sum())
        seen += len(off) - 1
        env.step(choose_from_q(q - (args.delta / 3.0) * f, off, 0.005, rng, 3, 0.015).tolist(), False)
    np.savez(args.out, s=np.stack(S), h=np.stack(H), a=np.stack(A), q=np.asarray(Q, np.float32), c=np.asarray(C))
    print(f"{args.out}: {n_crit} moves the correction can change, {len(C) - n_crit} others, "
          f"from {seen:,} decisions ({time.time() - t0:.0f}s)", flush=True)


def train(args):
    dev = args.device
    parts = [np.load(p) for p in args.data]
    s, h, a, q, c = (np.concatenate([p[k] for p in parts]) for k in "shaqc")
    print(f"{len(q):,} moves ({int(c.sum()):,} the correction can change)", flush=True)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(q))
    n_val = max(1, len(q) // 20)
    val, trn = perm[:n_val], perm[n_val:]

    model, meta = load_checkpoint(args.model, dev)
    model.eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    for p in model.parameters():
        p.requires_grad_(False)
    first = model.head[0][0]
    w = first.weight
    col = w[:, -1].clone().requires_grad_(True)  # the new input's weights
    opt = torch.optim.Adam([col], lr=args.lr)

    def batch(rows):
        st = torch.from_numpy(s[rows]).to(dev).float()
        ht = torch.from_numpy(np.unpackbits(h[rows], axis=1)[:, :HIST_LEN * HIST_DIM]).to(dev).float()
        return (st, ht.view(len(rows), HIST_LEN, HIST_DIM), torch.from_numpy(a[rows]).to(dev).float(),
                torch.from_numpy(q[rows]).to(dev))

    def values(st, ht, at):
        """the network with `col` as the weights of the last action feature"""
        with torch.no_grad():
            z = model.encode_state(st, ht)
            pre = torch.nn.functional.linear(torch.cat([z, at[:, :-1]], dim=-1), w[:, :-1], first.bias)
        x = pre + col * at[:, -1:]
        for layer in list(model.head[0])[1:]:
            x = layer(x)
        return model.head[1](x).squeeze(-1)

    @torch.no_grad()
    def validate():
        d = []
        for i in range(0, len(val), 2048):
            st, ht, at, qt = batch(val[i:i + 2048])
            d.append((values(st, ht, at) - qt) * 3.0)
        d = torch.cat(d)
        cc = torch.from_numpy(c[val]).to(dev)
        return (f"change of value: {d[cc].mean():+.3f} ± {d[cc].std():.3f} levels where it matters, "
                f"{d[~cc].mean():+.3f} ± {d[~cc].std():.3f} elsewhere (target {-args.delta:+.2f})")

    st, ht, at, qt = batch(val[:256])
    with torch.no_grad():
        assert float((values(st, ht, at) - model(st, ht, at)).abs().max()) < 1e-4, "values() differs from the network"
    print("before:", validate(), flush=True)
    steps = args.epochs * len(trn) // args.batch
    t0 = time.time()
    for step in range(steps):
        rows = trn[rng.integers(0, len(trn), args.batch)]
        st, ht, at, qt = batch(rows)
        for g in opt.param_groups:
            g["lr"] = args.lr * 0.5 * (1 + np.cos(np.pi * step / steps))
        loss = ((values(st, ht, at) - (qt - args.delta / 3.0)) * 3.0).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % max(1, steps // 6) == 0 or step + 1 == steps:
            print(f"step {step + 1}/{steps} ({time.time() - t0:.0f}s):", validate(), flush=True)
    with torch.no_grad():
        w[:, -1] = col
    after = model.state_dict()
    changed = [k for k in after if not torch.equal(after[k], before[k])]
    same = torch.equal(after["head.0.0.weight"][:, :-1], before["head.0.0.weight"][:, :-1])
    print(f"changed tensors: {changed}; the other columns of that tensor unchanged: {same}", flush=True)
    assert changed == ["head.0.0.weight"] and same
    for p in model.parameters():
        p.requires_grad_(True)
    save_checkpoint(args.out, model, dict(meta, sf_calibrate={"delta": args.delta, "moves": int(len(q)),
                                                               "base": args.model}), half=True)
    print(f"wrote {args.out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    wd = sub.add_parser("widen")
    wd.add_argument("model")
    wd.add_argument("out")
    c = sub.add_parser("collect")
    c.add_argument("model")
    c.add_argument("out")
    c.add_argument("--decisions", type=int, default=50000, help="moves the correction can change to collect")
    c.add_argument("--others", type=float, default=0.3, help="share kept of the other such straight flushes")
    c.add_argument("--envs", type=int, default=1024)
    t = sub.add_parser("train")
    t.add_argument("model")
    t.add_argument("out")
    t.add_argument("data", nargs="+")
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--batch", type=int, default=2048)
    t.add_argument("--lr", type=float, default=2e-3)
    for p in (c, t):
        p.add_argument("--delta", type=float, default=0.3, help="levels the straight flush is lowered by")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.cmd == "widen":
        widen(args.model, args.out)
    else:
        (collect if args.cmd == "collect" else train)(args)


if __name__ == "__main__":
    main()
