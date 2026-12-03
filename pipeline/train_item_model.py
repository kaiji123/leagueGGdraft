#!/usr/bin/env python3
"""Train a conditional item-purchase outcome model from local GRID caches."""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.train_models import fit_item_and_evaluate, fit_item_deployment  # noqa: E402


def build_examples(games: list[dict], cache: dict) -> list[dict]:
    """One example per first surviving player/item purchase, with whole-game weights."""
    eligible = {}
    for game in games:
        try:
            day = date.fromisoformat(game.get("date", "")[:10]).isoformat()
        except (ValueError, TypeError):
            continue
        if (game.get("valid") and game.get("winner") in ("blue", "red")
                and len(game.get("actions") or []) == 20 and game.get("game_id")
                and game.get("series_id")):
            eligible[str(game["game_id"])] = (game, day)

    groups = defaultdict(dict)
    for row in cache.get("matchups", []):
        game_id = str(row.get("game_id", ""))
        if game_id not in eligible:
            continue
        game, day = eligible[game_id]
        role = row.get("role")
        roles = game.get("roles") or {}
        if isinstance(role, bool) or not isinstance(role, int) or not 0 <= role < 5:
            continue
        if any(len(roles.get(side) or []) != 5 or roles[side][role] != row.get(side)
               or not row.get(side) for side in ("blue", "red")):
            continue
        for side, other in (("blue", "red"), ("red", "blue")):
            for item in row.get(f"{side}_items", []):
                item_id, seconds = item.get("id"), item.get("seconds")
                if (not item_id or isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                        or not math.isfinite(seconds) or seconds < 0):
                    continue
                key = (role, str(item_id))
                example = {
                    "game_id": game_id, "series_id": str(game["series_id"]), "date": day,
                    "side": side, "role": role, "champion": row[side], "opponent": row[other],
                    "item_id": str(item_id), "seconds": seconds, "won": int(game["winner"] == side),
                }
                previous = groups[(game_id, side)].get(key)
                if previous is None or seconds < previous["seconds"]:
                    groups[(game_id, side)][key] = example

    examples = []
    for game_id in eligible:
        if not groups[(game_id, "blue")] or not groups[(game_id, "red")]:
            continue
        for side in ("blue", "red"):
            rows = groups[(game_id, side)].values()
            weight = 0.5 / len(rows)
            examples.extend({**row, "weight": weight} for row in rows)
    return examples


def split_games(examples: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Chronological day split; drop series crossing a boundary rather than leak them."""
    days_by_game = {r["game_id"]: r["date"] for r in examples}
    days = sorted(days_by_game.values())
    if len(days) < 10:
        raise ValueError("Need at least 10 eligible games for a chronological split.")
    val_day, test_day = days[int(len(days) * 0.64)], days[int(len(days) * 0.8)]
    if val_day == test_day:
        raise ValueError("Not enough distinct dates for a chronological split.")
    def partition(day):
        return 0 if day < val_day else 1 if day < test_day else 2
    series_parts = defaultdict(set)
    for row in examples:
        series_parts[row["series_id"]].add(partition(row["date"]))
    splits = ([], [], [])
    for row in examples:
        if len(series_parts[row["series_id"]]) == 1:
            splits[partition(row["date"])].append(row)
    if any(not rows for rows in splits):
        raise ValueError("Chronological split has an empty partition.")
    return splits


def main() -> None:
    draft_path = ROOT / "cache" / "drafts.json"
    item_path = ROOT / "cache" / "item-timings.json"
    if not draft_path.exists() or not item_path.exists():
        sys.exit("Run pipeline/extract.py and pipeline/extract_items.py first.")
    games = json.loads(draft_path.read_text(encoding="utf-8"))["games"]
    cache = json.loads(item_path.read_text(encoding="utf-8"))
    examples = build_examples(games, cache)
    train, validation, test = split_games(examples)
    c, test_loss = fit_item_and_evaluate(train, validation, test, True)
    _, no_timing_loss = fit_item_and_evaluate(train, validation, test, False)
    model = fit_item_deployment(examples, c)
    model["metrics"] = {
        "test_log_loss": test_loss, "no_timing_log_loss": no_timing_loss,
        "baseline_log_loss": math.log(2),
        "test_games": len({r["game_id"] for r in test}),
        "train_games": len({r["game_id"] for r in train}),
        "validation_games": len({r["game_id"] for r in validation}),
        "test_start": min(r["date"] for r in test), "test_end": max(r["date"] for r in test),
    }
    output = ROOT / "cache" / "models" / "item-win.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(model), encoding="utf-8")
    metrics = model["metrics"]
    print(f"Test games: {metrics['test_games']} ({metrics['test_start']}–{metrics['test_end']}); "
          f"log loss: timing {test_loss:.4f}, without timing {no_timing_loss:.4f}, "
          f"50% baseline {math.log(2):.4f}. Refit artifact saved locally.")


if __name__ == "__main__":
    main()