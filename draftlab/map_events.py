"""Historical role-matched kill and objective summaries for completed drafts."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from draftlab.model import DRAFT_ORDER, ROLES


MIN_MATCHUP_GAMES = 5
MAP_BINS = 30


def load_map_cache(path: Path) -> dict | None:
    """Load local derived map-event data, returning None when it is unavailable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("matchups"), list) else None


def _game_rows(cache: dict, role: int, side: str, champion: str) -> list[dict]:
    rows = {}
    for row in cache.get("matchups", []):
        if row.get("role") == role and row.get(side) == champion and row.get("game_id") is not None:
            rows[str(row["game_id"])] = row
    return list(rows.values())


def _valid_seconds(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def _percentile(values: list[float], fraction: float) -> float | None:
    """Linearly interpolate between sorted observations, including single samples."""
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _location_summary(rows: list[dict], side: str) -> tuple[list[dict], int, int]:
    counts = {}
    location_games = 0
    for row in rows:
        bins = row.get(f"{side}_lane_kill_bins") or []
        if not isinstance(bins, list):
            continue
        row_has_location = False
        for cell in bins:
            if not isinstance(cell, dict):
                continue
            x, y, count = cell.get("x"), cell.get("y"), cell.get("count")
            if (not isinstance(x, int) or isinstance(x, bool) or not 0 <= x < MAP_BINS
                    or not isinstance(y, int) or isinstance(y, bool) or not 0 <= y < MAP_BINS
                    or not isinstance(count, int) or isinstance(count, bool) or count <= 0):
                continue
            counts[(x, y)] = counts.get((x, y), 0) + count
            row_has_location = True
        location_games += int(row_has_location)
    locations = [
        {"x": round((x + 0.5) * 100 / MAP_BINS, 2),
         "y": round((y + 0.5) * 100 / MAP_BINS, 2), "count": count}
        for (x, y), count in sorted(counts.items(), key=lambda item: (-item[1], item[0][1], item[0][0]))
    ]
    return locations, location_games, sum(counts.values())


def _jungle_location_summary(rows: list[dict], side: str) -> tuple[list[dict], int, int]:
    counts = {}
    location_games = 0
    for row in rows:
        bins = row.get(f"{side}_jungle_kill_bins") or []
        if not isinstance(bins, list):
            continue
        row_has_location = False
        for cell in bins:
            if not isinstance(cell, dict):
                continue
            x, y, count, victim_role = (cell.get(key) for key in ("x", "y", "count", "victim_role"))
            if (not isinstance(x, int) or isinstance(x, bool) or not 0 <= x < MAP_BINS
                    or not isinstance(y, int) or isinstance(y, bool) or not 0 <= y < MAP_BINS
                    or not isinstance(count, int) or isinstance(count, bool) or count <= 0
                    or not isinstance(victim_role, int) or isinstance(victim_role, bool)
                    or victim_role not in (0, 2, 3, 4)):
                continue
            key = (x, y, victim_role)
            counts[key] = counts.get(key, 0) + count
            row_has_location = True
        location_games += int(row_has_location)
    locations = [
        {"x": round((x + 0.5) * 100 / MAP_BINS, 2),
         "y": round((y + 0.5) * 100 / MAP_BINS, 2), "count": count, "victim_role": victim_role}
        for (x, y, victim_role), count in sorted(
            counts.items(), key=lambda item: (-item[1], item[0][1], item[0][0], item[0][2]))
    ]
    return locations, location_games, sum(counts.values())


def _summarize(cache: dict, role: int, side: str, champion: str | None,
               opponent: str | None, min_exact_games: int) -> dict:
    empty = {"source": "none", "games": 0, "kill_games": 0, "map_locations": [],
             "location_games": 0, "location_kills": 0, "first_baron_seconds": None,
             "first_baron_p25_seconds": None, "first_baron_p75_seconds": None,
             "first_baron_games": 0, "first_baron_secured_games": 0,
             "jungle_kill_locations": [], "jungle_location_games": 0, "jungle_location_kills": 0}
    if not champion:
        return empty
    all_rows = _game_rows(cache, role, side, champion)
    other_side = "red" if side == "blue" else "blue"
    exact_rows = [row for row in all_rows if opponent and row.get(other_side) == opponent]
    if len(exact_rows) >= min_exact_games:
        selected, source = exact_rows, "matchup"
    elif all_rows:
        selected, source = all_rows, "champion_role"
    else:
        return empty

    kill_rows = [row for row in selected if row.get("kill_observed") is True]
    lane_kills = sum(row.get(f"{side}_lane_kills", 0) for row in kill_rows)
    lane_deaths = sum(row.get(f"{other_side}_lane_kills", 0) for row in kill_rows)
    dragon_rows = [row for row in selected if _valid_seconds(row.get("first_dragon_seconds"))]
    dragon_times = [row["first_dragon_seconds"] for row in dragon_rows]
    baron_rows = [row for row in selected if _valid_seconds(row.get("first_baron_seconds"))]
    baron_times = [row["first_baron_seconds"] for row in baron_rows]
    gank_key = f"{side}_jungle_laner_kill_seconds"
    gank_times = [row[gank_key] for row in kill_rows if _valid_seconds(row.get(gank_key))]
    map_locations, location_games, location_kills = _location_summary(selected, side)
    jungle_locations, jungle_location_games, jungle_location_kills = (
        _jungle_location_summary(selected, side) if role == 1 else ([], 0, 0)
    )
    return {
        "source": source,
        "games": len(selected),
        "kill_games": len(kill_rows),
        "lane_kills": lane_kills if kill_rows else None,
        "lane_deaths": lane_deaths if kill_rows else None,
        "lane_kills_per_game": lane_kills / len(kill_rows) if kill_rows else None,
        "lane_deaths_per_game": lane_deaths / len(kill_rows) if kill_rows else None,
        "first_dragon_seconds": statistics.median(dragon_times) if dragon_times else None,
        "first_dragon_games": len(dragon_times),
        "first_dragon_secured_games": sum(row.get("first_dragon_side") == side for row in dragon_rows),
        "first_baron_seconds": statistics.median(baron_times) if baron_times else None,
        "first_baron_p25_seconds": _percentile(baron_times, 0.25),
        "first_baron_p75_seconds": _percentile(baron_times, 0.75),
        "first_baron_games": len(baron_times),
        "first_baron_secured_games": sum(row.get("first_baron_side") == side for row in baron_rows),
        "first_jungle_laner_kill_seconds": statistics.median(gank_times) if gank_times else None,
        "jungle_laner_kill_games": len(gank_times),
        "map_locations": map_locations,
        "location_games": location_games,
        "location_kills": location_kills,
        "location_coverage": location_kills / lane_kills if lane_kills else None,
        "jungle_kill_locations": jungle_locations,
        "jungle_location_games": jungle_location_games,
        "jungle_location_kills": jungle_location_kills,
        "gank_success_probability": None,
    }


def analyze_map_events(cache: dict | None, actions: list[str], roles: dict,
                       min_exact_games: int = MIN_MATCHUP_GAMES) -> dict:
    """Summarize role matchups only after a complete draft has been selected."""
    complete = len(actions) == len(DRAFT_ORDER)
    response = {
        "available": cache is not None,
        "map_locations_available": bool(
            cache is not None and isinstance(cache.get("version"), int)
            and not isinstance(cache.get("version"), bool) and cache.get("version", 0) >= 2
        ),
        "baron_events_available": bool(
            cache is not None and isinstance(cache.get("version"), int)
            and not isinstance(cache.get("version"), bool) and cache.get("version", 0) >= 3
        ),
        "jungle_locations_available": bool(
            cache is not None and isinstance(cache.get("version"), int)
            and not isinstance(cache.get("version"), bool) and cache.get("version", 0) >= 4
        ),
        "complete": complete,
        "minimum_matchup_games": min_exact_games,
        "message": "",
        "matchups": [],
        "limitations": {
            "gank_success_probability": None,
            "jungle_clear_seconds": None,
        },
    }
    if cache is None:
        response["message"] = "Run .venv/bin/python pipeline/extract_map_events.py after pipeline/extract.py to build local map events."
        return response
    if not complete:
        response["message"] = "Complete all 20 draft actions to see historical map events."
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
            "blue": _summarize(cache, role, "blue", blue, red, min_exact_games),
            "red": _summarize(cache, role, "red", red, blue, min_exact_games),
        })
    return response