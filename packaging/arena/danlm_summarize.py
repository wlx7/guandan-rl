"""Summarize danlm_arena.py results: python danlm_summarize.py results/danlm [results/v1t ...]"""
import glob
import json
import math
import os
import sys


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summarize(d):
    ms = [json.loads(l) for f in sorted(glob.glob(os.path.join(d, "matches_*.jsonl"))) for l in open(f)]
    rounds = [r for m in ms for r in m["rounds"]]
    n, k = len(rounds), sum(r["win"] for r in rounds)
    g = [r["gain"] for r in rounds]
    mean = sum(g) / n
    # standard error clustered by match (rounds within a match are not independent)
    per = [sum(r["gain"] for r in m["rounds"]) for m in ms]
    cnt = [len(m["rounds"]) for m in ms]
    se = math.sqrt(sum((s - mean * c) ** 2 for s, c in zip(per, cnt))) / n
    mw = sum(m["ours_win"] for m in ms)
    seat = {t: [r["win"] for m in ms if m["ours_team"] == t for r in m["rounds"]] for t in (0, 1)}
    first = [m["rounds"][0]["gain"] for m in ms]
    st = {k2: sum(m["stats"][k2] for m in ms) for k2 in ms[0]["stats"]} if ms else {}
    dec = sum(m["our_decisions"] for m in ms)
    think = sum(m["our_think"] for m in ms)
    out = {
        "dir": d, "opp": ms[0]["opp"] if ms else None, "matches": len(ms), "match_wins": mw,
        "match_win_rate": mw / len(ms), "match_ci": wilson(mw, len(ms)),
        "rounds": n, "round_win_rate": k / n, "round_ci": wilson(k, n),
        "levels_per_round": mean, "levels_se": se,
        "round_win_seat02": sum(seat[0]) / max(1, len(seat[0])), "round_win_seat13": sum(seat[1]) / max(1, len(seat[1])),
        "first_round_dup_gain": sum(first) / len(first), "avg_rounds_per_match": n / len(ms),
        "timeouts": sum(1 for m in ms if m.get("timeout")),
        "double_wins_ours": sum(1 for r in rounds if r["gain"] == 3), "double_wins_opp": sum(1 for r in rounds if r["gain"] == -3),
        "decisions": dec, "desync": st.get("desync", 0) // 1, "fallback": st.get("fallback", 0),
        "secs_per_decision": think / max(1, dec),
    }
    return out


if __name__ == "__main__":
    res = [summarize(d) for d in sys.argv[1:]]
    for r in res:
        print(f"{r['dir']}: matches {r['match_wins']}/{r['matches']} = {r['match_win_rate']:.1%} "
              f"({r['match_ci'][0]:.1%}-{r['match_ci'][1]:.1%}); rounds {r['round_win_rate']:.1%} of {r['rounds']} "
              f"({r['round_ci'][0]:.1%}-{r['round_ci'][1]:.1%}); {r['levels_per_round']:+.3f} ± {r['levels_se']:.3f} lv/round; "
              f"seat02 {r['round_win_seat02']:.1%} seat13 {r['round_win_seat13']:.1%}; first-round dup {r['first_round_dup_gain']:+.2f}; "
              f"double wins {r['double_wins_ours']} vs {r['double_wins_opp']}; desync {r['desync']} fallback {r['fallback']} "
              f"of {r['decisions']}; {r['secs_per_decision']:.2f}s/decision; timeouts {r['timeouts']}")
    print(json.dumps(res, indent=1, default=str))
