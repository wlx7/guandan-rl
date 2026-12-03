"""Complete GuanDan matches (level 2 through A) between our AI and DanLM's agents, refereed by
DanLM's own game engine (dashidhy/DanLM, compiled for macOS ARM64 / Python 3.12).

Opponents (from the DanLM repository):
    danlm   DanLM V1, causal-transformer Q-network, #1 on the Botzone GuanDan ranking
    v1t     DanZero V1T, DanLM's enhanced DanZero reproduction (stronger than DanZero)

Our AI joins DanLM's table as an EvalAgent. It is fed exactly what DanLM gives the bots it wraps:
its own hand, the public moves, the tribute records and the card counts. Internally it reuses
`our_client.Player` (written for the national competition referee): the shadow game of our
engine is rebuilt from that public information with placeholder hands for the others.

Duplicate format: each match seed is played twice with the two sides swapping seats; within a
match, round k of both plays is dealt from the same seed, so the first round of each pair is a
true duplicate deal.

    cd ext/DanLM && PYTHONPATH=. python /path/to/danlm_arena.py --opp danlm --pairs 20 \
        --workers 3 --out results/danlm
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RANKS = "23456789TJQKA"
SEQ_LEN = {"Straight": 5, "StraightFlush": 5, "ThreePair": 3, "TwoTrips": 2}

OPPONENTS = {
    "danlm": "ckpts/DanLM_v1/dansformer_v1_best_eval.pt",
    "v1t": "ckpts/DanZero_v3_rep_v1t/best_eval_001.pt",
}


def ref_action(play):
    """DanLM 80-dim play -> referee [type, rank, cards]; sequences named by their lowest rank
    (the national referee's convention, which our_client expects), DanLM names the highest."""
    from danzero.eval.baseline_adapter import _play_to_action
    t, r, cs = _play_to_action(play)
    if t in SEQ_LEN and r in RANKS:
        lo = RANKS.index(r) - (SEQ_LEN[t] - 1)
        r = "A" if lo < 0 else RANKS[lo]
    return [t, r, cs if isinstance(cs, str) else list(cs)]


def vec_cards(vec) -> list[str]:
    from danzero.engine.cards import CARD_INT_TO_STR
    out = []
    for c, n in enumerate(np.asarray(vec)):
        out += [CARD_INT_TO_STR[c]] * int(n)
    return out


class OursAgent:
    """Our AI (network + full search) as a DanLM EvalAgent, via our_client.Player."""

    def __init__(self, game_agent, log_path, name):
        from our_client import Player
        self.player = Player(game_agent, log_path, name)
        self.pid = None
        self.levels = None   # (own team level, opp team level, round level), DanLM 2..14
        self.trick = None    # (pos, action) of the move to beat in the current trick
        self.times = []

    # -- helpers
    def _ranks(self):
        own, opp, lv = self.levels
        return {"selfRank": RANKS[own - 2], "oppoRank": RANKS[opp - 2], "curRank": RANKS[lv - 2]}

    def set_levels(self, team_levels, level):
        me = self.pid & 1
        self.levels = (team_levels[me], team_levels[1 - me], level)

    # -- EvalAgent interface
    def reset(self, player_id, level):
        self.pid = player_id
        self.trick = None
        self.player.on_message({"type": "notify", "stage": "beginning", "myPos": player_id})

    def select_tribute_give(self, hand, legal_cards, is_double, receiver):
        return legal_cards[0]  # all of the same rank; as against the national referee

    def notify_gives(self, records):
        for r in records:
            self.player.tribute.append((r.giver, r.receiver, _our_card(r.card), False))

    def select_tribute_back(self, hand, legal_cards, back_to, give_records):
        from danzero.engine.cards import CARD_INT_TO_STR
        msg = {"type": "act", "stage": "back", "handCards": vec_cards(hand),
               "actionList": [["back", "back", [CARD_INT_TO_STR[c]]] for c in legal_cards], **self._ranks()}
        t = time.time()
        i = self.player.act_back(msg)
        self.times.append(time.time() - t)
        return legal_cards[i]

    def notify_tribute(self, records, anti_tribute_abs=None):
        gives = []
        p = self.player
        p.tribute = []
        for r in records:
            if r.card < 0:  # anti-tribute marker
                continue
            back = any(g.giver == r.receiver and g.receiver == r.giver for g in gives)
            if not back:
                gives.append(r)
            p.tribute.append((r.giver, r.receiver, _our_card(r.card), back))
        p.anti = anti_tribute_abs is not None

    def notify_start(self, hand):
        pass

    def observe_action(self, player, play, new_trick_after):
        a = ref_action(play)
        if a[0] != "PASS":
            self.trick = (player, a)
        self.player.on_message({"type": "notify", "stage": "play", "curPos": player, "curAction": a})
        if new_trick_after:
            self.trick = None

    def select_play(self, obs, rnd):
        actions = [ref_action(p) for p in obs.legal_plays]
        if len(actions) == 1:
            return 0
        rest = [int(np.sum(h)) for h in rnd.state.hands]  # card counts are public
        gp, ga = (-1, None) if (obs.is_leading or self.trick is None) else self.trick
        msg = {"type": "act", "stage": "play", "actionList": actions, "handCards": vec_cards(obs.hand),
               "publicInfo": [{"rest": n} for n in rest], "greaterPos": gp, "greaterAction": ga, **self._ranks()}
        t = time.time()
        i = self.player.act_play(msg)
        self.times.append(time.time() - t)
        return i

    def round_over(self, finish_order):
        self.player.on_message({"type": "notify", "stage": "episodeOver", "order": list(finish_order),
                                "curRank": RANKS[self.levels[2] - 2]})

    def game_over(self):
        self.player.banker, self.player.a_fail = -1, [0, 0]


def _our_card(c: int) -> int:
    from danzero.engine.cards import CARD_INT_TO_STR
    from our_client import card
    return card(CARD_INT_TO_STR[c])


def play_match(agents, ours_team, seed, max_rounds=200):
    """One match from level 2 until a team passes A (same rules as DanLM's
    scripts/evaluate_game.py, plus per-round records and hooks for our agent)."""
    from danzero.engine.cards import BIG_JOKER, deal_hands, single_card_power
    from danzero.engine.game import NUM_PLAYERS, TEAM_PAIRS, GuanDanRound, compute_level_up
    from danzero.engine.tribute import (TributeRecord, perform_tribute, transfer_card,
                                        tribute_back_legal_cards, tribute_give_legal_cards)

    team_levels = [2, 2]
    fails = [0, 0]
    last = None
    rng = np.random.default_rng(seed)
    rounds = []
    ours = [a for a in agents.values() if isinstance(a, OursAgent)]

    def set_levels(level):
        for a in ours:
            a.set_levels(team_levels, level)

    for ri in range(max_rounds):
        hands = deal_hands(seed=seed + ri * 1000)
        anti_abs = None
        if last is None:
            first = int(rng.integers(NUM_PLAYERS))
            level = team_levels[first % 2]
            records = []
        else:
            level = team_levels[last[0] % 2]
            p1, p2, p3, p4 = last
            same = (p3 - p4) % 4 == 2
            anti = (hands[p4][BIG_JOKER] + hands[p3][BIG_JOKER] >= 2) if same else hands[p4][BIG_JOKER] >= 2
            if anti:
                anti_abs = np.zeros((4, 54), dtype=np.float32)
                anti_abs[p4, BIG_JOKER] = float(hands[p4][BIG_JOKER])
                if same:
                    anti_abs[p3, BIG_JOKER] = float(hands[p3][BIG_JOKER])
                records, first = perform_tribute(hands, last, level)
            else:
                records = []
                givers, receivers = ([p4, p3], [None, None]) if same else ([p4], [p1])
                for pid, a in agents.items():
                    a.reset(pid, level)
                set_levels(level)
                for gi, g in enumerate(givers):
                    legal = tribute_give_legal_cards(hands[g], level)
                    c = legal[0] if len(legal) == 1 else agents[g].select_tribute_give(hands[g], legal, same, receivers[gi])
                    records.append(TributeRecord(giver=g, receiver=-1, card=c))
                if same:
                    c4, c3 = records[0].card, records[1].card
                    w4, w3 = single_card_power(c4, level), single_card_power(c3, level)
                    if w4 == w3:
                        r4, r3 = (p4 + 3) % 4, (p3 + 3) % 4
                    elif w4 > w3:
                        r4, r3 = p1, p2
                    else:
                        r4, r3 = p2, p1
                    records[0].receiver, records[1].receiver = r4, r3
                    receivers = [r4, r3]
                    transfer_card(hands, p4, r4, c4)
                    transfer_card(hands, p3, r3, c3)
                    first = p4 if r4 == p1 else p3
                else:
                    records[0].receiver = receivers[0]
                    transfer_card(hands, givers[0], receivers[0], records[0].card)
                    first = givers[0]
                gives = list(records)
                for a in ours:
                    a.notify_gives(gives)
                for bi, ret in enumerate(receivers):
                    to = givers[bi]
                    legal = tribute_back_legal_cards(hands[ret], level)
                    c = legal[0] if len(legal) == 1 else agents[ret].select_tribute_back(hands[ret], legal, to, gives)
                    records.append(TributeRecord(giver=ret, receiver=to, card=c))
                    transfer_card(hands, ret, to, c)

        for pid, a in agents.items():
            a.reset(pid, level)
        set_levels(level)
        for a in agents.values():
            a.notify_tribute(records, anti_tribute_abs=anti_abs)
        rnd = GuanDanRound(level=level, hands=hands, first_player=first, team_levels=tuple(team_levels))
        for pid, a in agents.items():
            a.notify_start(rnd.state.hands[pid].copy())
        obs = rnd.get_observation()
        for _ in range(3000):
            if rnd.done or obs is None:
                break
            p = obs.player
            k = agents[p].select_play(obs, rnd)
            play = obs.legal_plays[k].copy()
            obs = rnd.step(k)
            nt = obs is not None and obs.is_leading
            for a in agents.values():
                a.observe_action(p, play, nt)
        assert rnd.done
        fo = list(rnd.finish_order)
        for a in ours:
            a.round_over(fo)
        owner_team = (last[0] if last is not None else fo[0]) % 2
        last = fo
        wt = fo[0] % 2
        up = compute_level_up(fo)
        rounds.append({"level": level, "levels_before": list(team_levels), "first": first, "order": fo,
                       "win": wt == ours_team, "gain": up if wt == ours_team else -up,
                       "tribute": len([r for r in records]) , "anti": anti_abs is not None})
        team_levels[wt] = min(14, team_levels[wt] + up)
        if level == 14:
            owners = TEAM_PAIRS[owner_team]
            if fo[0] in owners and fo[-1] not in owners:
                return {"winner": owner_team, "ours_win": owner_team == ours_team, "rounds": rounds,
                        "final_levels": list(team_levels)}
            fails[owner_team] += 1
            if fails[owner_team] >= 3:
                team_levels[owner_team] = 2
                fails[owner_team] = 0
    w = int(np.argmax(team_levels)) if team_levels[0] != team_levels[1] else -1
    return {"winner": w, "ours_win": w == ours_team, "rounds": rounds, "final_levels": list(team_levels),
            "timeout": True}


def worker(job):
    wid, seeds, opp, out, no_search, threads = job
    import torch
    torch.set_num_threads(1)
    from danzero.eval.agents import create_agent
    from guandan.agents import ENDGAME_FAST, GameAgent
    from guandan.paths import default_model

    random.seed(wid * 7919 + 17)
    eg = None if no_search else dict(ENDGAME_FAST, threads=threads)
    ga = GameAgent(str(default_model()), "cpu", endgame=eg)
    opp_agent = create_agent(OPPONENTS[opp], "cpu")
    log = os.path.join(out, f"client_{wid}.jsonl")
    res_path = os.path.join(out, f"matches_{wid}.jsonl")
    for s in seeds:
        for ours_team in (0, 1):
            o0 = OursAgent(ga, log, f"w{wid}s{s}t{ours_team}p0")
            o1 = OursAgent(ga, log, f"w{wid}s{s}t{ours_team}p1")
            if ours_team == 0:
                agents = {0: o0, 1: opp_agent, 2: o1, 3: copy.copy(opp_agent)}
            else:
                agents = {0: opp_agent, 1: o0, 2: copy.copy(opp_agent), 3: o1}
            t = time.time()
            r = play_match(agents, ours_team, s)
            st = {k: o0.player.stats[k] + o1.player.stats[k] for k in o0.player.stats}
            times = o0.times + o1.times
            r.update(seed=s, ours_team=ours_team, opp=opp, secs=round(time.time() - t, 1), stats=st,
                     our_decisions=len(times), our_think=round(sum(times), 1))
            with open(res_path, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"[w{wid}] seed {s} team {ours_team}: {'WIN' if r['ours_win'] else 'loss'} "
                  f"{len(r['rounds'])} rounds {r['secs']}s think {r['our_think']}s {st}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opp", choices=list(OPPONENTS), required=True)
    ap.add_argument("--pairs", type=int, default=10, help="match seeds; each is played twice (seat swap)")
    ap.add_argument("--seed0", type=int, default=20261203)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2, help="search threads per worker")
    ap.add_argument("--no-search", action="store_true", help="our network only")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = [args.seed0 + i * 100_003 for i in range(args.pairs)]
    chunks = [seeds[i::args.workers] for i in range(args.workers)]
    jobs = [(i, c, args.opp, args.out, args.no_search, args.threads) for i, c in enumerate(chunks) if c]
    if len(jobs) == 1:
        worker(jobs[0])
        return
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        pool.map(worker, jobs)


if __name__ == "__main__":
    main()
