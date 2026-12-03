#!/usr/bin/env python3
"""Tune the draft model on a validation split and save draftlab/weights.json.

Split by date: train = oldest 60%, validation = next 20%. The newest 20% stays untouched
for pipeline/evaluate.py. Policy weights maximise the log-likelihood of the pros' actual
picks/bans; value smoothing minimises log loss on match results. Coordinate search.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import draftlab.model as dm  # noqa: E402
from draftlab.model import DEFAULT_PARAMS, DRAFT_ORDER, W_BAN, W_PICK, DraftModel, DraftState  # noqa: E402


def load_games():
    data = json.loads((ROOT / "cache" / "drafts.json").read_text(encoding="utf-8"))
    games = [g for g in data["games"] if g["valid"] and g["winner"] and len(g["actions"]) == 20]
    games = [g for g in games if [a["side"] for a in g["actions"]] == [s for _, s in DRAFT_ORDER]]
    return data["champions"], games


def policy_features(model: DraftModel, games: list[dict]):
    """For each validation action: (kind, list of feature dicts, index of the actual champion)."""
    rows = []
    for g in games:
        teams = {"blue": g["blue"]["id"], "red": g["red"]["id"]}
        champs = [a["champ"] for a in g["actions"]]
        for i, actual in enumerate(champs):
            cands = model.score_actions(DraftState(champs[:i], teams), set(champs[:i]))
            idx = next((j for j, c in enumerate(cands) if c["champ"] == actual), None)
            if idx is not None:
                rows.append((DRAFT_ORDER[i][0], [c["features"] for c in cands], idx))
    return rows


def policy_ll(rows, kind: str, w: dict) -> float:
    tot = 0.0
    n = 0
    for k, feats, idx in rows:
        if k != kind:
            continue
        scores = [sum(w[f] * v for f, v in fd.items()) for fd in feats]
        m = max(scores)
        z = sum(math.exp(s - m) for s in scores)
        tot += scores[idx] - m - math.log(z)
        n += 1
    return tot / max(n, 1)


def value_ll(model: DraftModel, games: list[dict]) -> float:
    ll = 0.0
    for g in games:
        st = DraftState([a["champ"] for a in g["actions"]])
        p = model.win_prob(st.picks("blue"), st.picks("red"))
        ll -= math.log(p if g["winner"] == "blue" else 1 - p)
    return ll / len(games)


def coord_search(f, start: dict, grid: dict, rounds: int = 2, maximize: bool = True):
    best = dict(start)
    best_v = f(best)
    sign = 1 if maximize else -1
    for _ in range(rounds):
        for key, values in grid.items():
            for v in values:
                trial = {**best, key: v}
                val = f(trial)
                if sign * val > sign * best_v:
                    best, best_v = trial, val
    return best, best_v


def main() -> None:
    dm.load_tuned = lambda: {}  # tune from the defaults, not from a previous run
    champions, games = load_games()
    a, b = int(len(games) * 0.6), int(len(games) * 0.8)
    train, val = games[:a], games[a:b]
    print(f"train {len(train)}, validation {len(val)} games (test {len(games) - b} kept aside)")

    # Recency: pick the half-life that best predicts validation picks with default weights.
    best_hl, best_ll = None, -1e9
    for hl in (14, 30, 45, 90):
        m = DraftModel({"champions": champions, "games": train}, params={"half_life": hl})
        rows = policy_features(m, val)
        ll = policy_ll(rows, "pick", W_PICK) + policy_ll(rows, "ban", W_BAN)
        print(f"  half-life {hl:3d}d: policy log-lik {ll:.4f}")
        if ll > best_ll:
            best_hl, best_ll, best_rows, best_model = hl, ll, rows, m

    scale = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    w_pick, ll_pick = coord_search(lambda w: policy_ll(best_rows, "pick", w), W_PICK, {k: scale for k in W_PICK})
    w_ban, ll_ban = coord_search(lambda w: policy_ll(best_rows, "ban", w), W_BAN, {k: scale for k in W_BAN})
    uniform = -math.log(len(best_model.champions) - 10)
    print(f"  pick log-lik {policy_ll(best_rows, 'pick', W_PICK):.3f} -> {ll_pick:.3f} (uniform {uniform:.3f})  {w_pick}")
    print(f"  ban  log-lik {policy_ll(best_rows, 'ban', W_BAN):.3f} -> {ll_ban:.3f}  {w_ban}")

    def vloss(p):
        return value_ll(DraftModel({"champions": champions, "games": train}, params={**p, "half_life": best_hl}), val)

    grid = {"w_str": [0, 0.25, 0.5, 1.0], "k_wr": [10, 30, 60, 120, 250, 500], "k_pair": [8, 30, 100, 300], "w_syn": [0, 0.1, 0.25, 0.5],
            "w_ctr": [0, 0.1, 0.25, 0.5]}
    start = {k: DEFAULT_PARAMS[k] for k in grid}
    params, vl = coord_search(vloss, start, grid, rounds=2, maximize=False)
    print(f"  value log loss {vloss(start):.4f} -> {vl:.4f}  {params}")

    out = {"params": {**params, "half_life": best_hl}, "w_pick": w_pick, "w_ban": w_ban}
    (ROOT / "draftlab" / "weights.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Saved draftlab/weights.json")


if __name__ == "__main__":
    main()
