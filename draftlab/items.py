"""Historical item purchase timing summaries for completed drafts."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from draftlab.item_win import predict_item_win
from draftlab.model import DRAFT_ORDER, ROLES


MIN_MATCHUP_GAMES = 5
ITEMS_PER_CHAMPION = 4


def load_item_cache(path: Path) -> dict | None:
    """Load the local derived item cache, returning None when it is absent or unreadable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("matchups"), list) else None


def _game_rows(cache: dict, role: int, side: str, champion: str) -> list[dict]:
    rows = {}
    for index, row in enumerate(cache.get("matchups", [])):
        if row.get("role") != role or row.get(side) != champion:
            continue
        game_id = row.get("game_id")
        if game_id is not None:
            rows[str(game_id)] = row
    return list(rows.values())


def _summarize(cache: dict, role: int, side: str, champion: str | None,
               opponent: str | None, min_exact_games: int, games: dict, model: dict | None) -> dict:
    if not champion:
        return {"source": "none", "games": 0, "items": []}
    all_rows = _game_rows(cache, role, side, champion)
    other_side = "red" if side == "blue" else "blue"
    exact_rows = [row for row in all_rows if opponent and row.get(other_side) == opponent]
    if len(exact_rows) >= min_exact_games:
        selected, source = exact_rows, "matchup"
    elif all_rows:
        selected, source = all_rows, "champion_role"
    else:
        return {"source": "none", "games": 0, "items": []}

    item_times = {}
    for row in selected:
        game_id = str(row["game_id"])
        for item in row.get(f"{side}_items", []):
            item_id = str(item.get("id", ""))
            seconds = item.get("seconds")
            if not item_id or isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
                continue
            if not math.isfinite(seconds) or seconds < 0:
                continue
            group = item_times.setdefault(item_id, {"name": str(item.get("name") or item_id), "times": {}, "outcomes": {}})
            old = group["times"].get(game_id)
            if old is None or seconds < old:
                group["times"][game_id] = seconds
            game = games.get(game_id) or {}
            game_roles = game.get("roles") or {}
            if (game.get("valid") and game.get("winner") in ("blue", "red")
                    and all(len(game_roles.get(s) or []) == 5 and game_roles[s][role] == row.get(s)
                            for s in ("blue", "red"))):
                group["outcomes"][game_id] = game["winner"] == side

    items = []
    for item_id, group in item_times.items():
        times = list(group["times"].values())
        outcome_games = len(group["outcomes"])
        wins = sum(group["outcomes"].values())
        median_seconds = statistics.median(times)
        items.append({
            "id": item_id,
            "name": group["name"],
            "median_seconds": median_seconds,
            "games": len(times),
            "share": len(times) / len(selected),
            "wins": wins,
            "outcome_games": outcome_games,
            "observed_win_rate": wins / outcome_games if outcome_games else None,
            "ml_win_probability": predict_item_win(model, side, role, champion, opponent, item_id, median_seconds),
        })
    items.sort(key=lambda item: (-item["games"], item["median_seconds"], item["name"].lower()))
    return {
        "source": source,
        "games": len(selected),
        "items": items[:ITEMS_PER_CHAMPION],
    }


def analyze_item_timings(cache: dict | None, actions: list[str], roles: dict,
                         min_exact_games: int = MIN_MATCHUP_GAMES, games: dict | None = None,
                         model: dict | None = None) -> dict:
    """Summarize each completed role matchup, using champion/role history when sparse."""
    complete = len(actions) == len(DRAFT_ORDER)
    response = {
        "available": cache is not None,
        "complete": complete,
        "minimum_matchup_games": min_exact_games,
        "message": "",
        "matchups": [],
        "model": ({"available": True, "message": "", **model["metrics"]} if model else {
            "available": False,
            "message": "Run .venv/bin/python pipeline/train_item_model.py to train the item model.",
        }),
    }
    if cache is None:
        response["message"] = "Run .venv/bin/python pipeline/extract_items.py after pipeline/extract.py to build local item timings."
        return response
    if not complete:
        response["message"] = "Complete all 20 draft actions to see historical item timings."
        return response

    picks_by_role = {side: {} for side in ("blue", "red")}
    for index, (kind, side) in enumerate(DRAFT_ORDER):
        if kind != "pick":
            continue
        champion = actions[index]
        role = (roles.get(side) or {}).get(champion)
        if isinstance(role, int) and not isinstance(role, bool) and 0 <= role < len(ROLES):
            picks_by_role[side][role] = champion

    for role, role_name in enumerate(ROLES):
        blue = picks_by_role["blue"].get(role)
        red = picks_by_role["red"].get(role)
        response["matchups"].append({
            "role": role_name,
            "role_index": role,
            "blue_champ": blue,
            "red_champ": red,
            "blue": _summarize(cache, role, "blue", blue, red, min_exact_games, games or {}, model),
            "red": _summarize(cache, role, "red", red, blue, min_exact_games, games or {}, model),
        })
    return response