#!/usr/bin/env python3
"""Evaluate the draft model on the most recent games it has not seen.

Policy: how often is the pros' actual pick/ban in the model's top 1 / 5 / 10?
Value:  log loss and accuracy of the blue win probability on complete drafts.
Both are compared with simple baselines.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from draftlab.model import DRAFT_ORDER, DraftModel, DraftState  # noqa: E402


def load():
    data = json.loads((ROOT / "cache" / "drafts.json").read_text(encoding="utf-8"))
    games = [g for g in data["games"] if g["valid"] and g["winner"] and len(g["actions"]) == 20]
    games = [g for g in games if [a["side"] for a in g["actions"]] == [s for _, s in DRAFT_ORDER]]
    return data["champions"], games


def evaluate(champions, train, test, label: str) -> None:
    # Rolling: retrain at the start of each month on every game played before it.
    months = sorted({g["date"][:7] for g in test})
    hits = {k: {"model": [0, 0, 0], "popular": [0, 0, 0], "n": 0} for k in ("pick", "ban")}
    ll = ll0 = acc = 0.0
    n_games = 0
    for month in months:
        past = train + [g for g in test if g["date"][:7] < month]
        model = DraftModel({"champions": champions, "games": past})
        popular = sorted(model.champions, key=lambda c: -(model.pick[c] + model.ban[c]))
        p0 = sum(g["winner"] == "blue" for g in past) / len(past)
        for g in (g for g in test if g["date"][:7] == month):
            teams = {"blue": g["blue"]["id"], "red": g["red"]["id"]}
            champs = [a["champ"] for a in g["actions"]]
            for i, actual in enumerate(champs):
                used = set(champs[:i])
                ranked = [o["champ"] for o in model.score_actions(DraftState(champs[:i], teams), used)]
                pop = [c for c in popular if c not in used]
                h = hits[DRAFT_ORDER[i][0]]
                h["n"] += 1
                for name, lst in (("model", ranked), ("popular", pop)):
                    for j, k in enumerate((1, 5, 10)):
                        h[name][j] += actual in lst[:k]
            st = DraftState(champs)
            p = model.win_prob(st.picks("blue"), st.picks("red"))
            y = g["winner"] == "blue"
            ll -= math.log(p if y else 1 - p)
            ll0 -= math.log(p0 if y else 1 - p0)
            acc += (p > 0.5) == y
            n_games += 1
    print(f"{label}: {len(test)} test games, {test[0]['date'][:10]} .. {test[-1]['date'][:10]}, "
          f"retrained monthly ({len(months)} models)")
    for kind, h in hits.items():
        n = h["n"]
        fmt = lambda v: " / ".join(f"{x / n:5.1%}" for x in v)  # noqa: E731
        print(f"  {kind:4s} top-1/5/10   model {fmt(h['model'])}    most-popular baseline {fmt(h['popular'])}")
    print(f"  value  log loss {ll / n_games:.4f} (side-only baseline {ll0 / n_games:.4f}), "
          f"accuracy {acc / n_games:.1%}")


def main(test_frac: float = 0.2) -> None:
    t0 = time.time()
    champions, games = load()
    cut = int(len(games) * (1 - test_frac))
    evaluate(champions, games[:cut], games[cut:], "Held-out newest 20%")
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
