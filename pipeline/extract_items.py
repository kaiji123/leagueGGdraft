#!/usr/bin/env python3
"""Extract local, role-matched item purchase timings from GRID game feeds.

Reads the GRID starter data and cache/drafts.json, then writes only derived
champion/role/matchup timings to cache/item-timings.json. The cache is licensed
derived data and must never be committed or redistributed.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

try:  # Python 3.14+
    from compression import zstd

    def open_zst(path):
        return zstd.open(path, "rb")
except ImportError:  # pip install zstandard
    import zstandard

    def open_zst(path):
        return io.BufferedReader(zstandard.open(path, "rb"))

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("STL_DATA_DIR", ROOT.parent / "stl-hackathon-2026-grid-starter"))
DRAFT_CACHE = ROOT / "cache" / "drafts.json"
OUT = ROOT / "cache" / "item-timings.json"


def _event_game_id(event: dict) -> str | None:
    delta_games = (event.get("seriesStateDelta") or {}).get("games") or []
    state_games = (event.get("seriesState") or {}).get("games") or []
    delta_ids = [str(g["id"]) for g in delta_games if g.get("id") is not None]
    state_ids = [str(g["id"]) for g in state_games if g.get("id") is not None]
    if len(delta_ids) == 1:
        return delta_ids[0]
    actor_game = (event.get("actor") or {}).get("state", {}).get("game")
    if actor_game is not None:
        actor_game = str(actor_game)
        if actor_game in delta_ids or actor_game in state_ids:
            return actor_game
    shared = set(delta_ids) & set(state_ids)
    if len(shared) == 1:
        return next(iter(shared))
    if len(state_ids) == 1:
        return state_ids[0]
    return None


def _event_seconds(event: dict, game_id: str) -> int | float | None:
    games = (event.get("seriesState") or {}).get("games") or []
    game = next((g for g in games if str(g.get("id")) == game_id), None)
    if game is None:
        return None
    value = (game.get("clock") or {}).get("currentSeconds")
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return int(seconds) if seconds.is_integer() else seconds


def parse_item_events(envelopes) -> dict[str, list[dict]]:
    """Keep timed purchases except those explicitly reverted by a later event."""
    purchases = {}
    event_keys = {}
    for envelope in envelopes:
        for event in envelope.get("events", []):
            kind = event.get("type")
            if kind == "player-!purchased-item":
                reverted_id = event.get("revertedEventId")
                if reverted_id is not None:
                    reverted_id = str(reverted_id)
                    key = event_keys.get(reverted_id)
                    if key is None:
                        game_id = _event_game_id(event)
                        key = (game_id, reverted_id) if game_id is not None else None
                    if key is not None:
                        purchases.pop(key, None)
                    event_keys.pop(reverted_id, None)
                continue
            if kind != "player-purchased-item":
                continue
            game_id = _event_game_id(event)
            event_id = event.get("id")
            player_id = (event.get("actor") or {}).get("id")
            item = (event.get("target") or {}).get("state") or {}
            item_id = item.get("id")
            seconds = _event_seconds(event, game_id) if game_id is not None else None
            if None in (game_id, event_id, player_id, item_id, seconds):
                continue
            event_id, player_id, item_id = str(event_id), str(player_id), str(item_id)
            key = (game_id, event_id)
            if key not in purchases:
                purchases[key] = {
                    "game_id": game_id, "event_id": event_id, "player_id": player_id,
                    "item_id": item_id, "item_name": str(item.get("name") or item_id),
                    "seconds": seconds,
                }
                event_keys[event_id] = key

    by_game = defaultdict(list)
    for record in purchases.values():
        by_game[record["game_id"]].append({k: v for k, v in record.items() if k != "game_id"})
    return {gid: sorted(rows, key=lambda x: (x["seconds"], x["event_id"])) for gid, rows in by_game.items()}


def read_item_events(path: str) -> dict[str, list[dict]]:
    """Read purchase events from one compressed series feed without retaining raw feeds."""
    def envelopes():
        with open_zst(path) as stream:
            for line in stream:
                if b"purchased-item" not in line:
                    continue
                yield json.loads(line)

    return parse_item_events(envelopes())


def _active_rosters(rows: list[dict]) -> list[dict]:
    active = [r for r in rows if r.get("participation_status", "") in ("active", "")]
    return active or rows


def build_item_cache(games: list[dict], rosters, purchases_by_game: dict[str, list[dict]]) -> dict:
    """Join purchases to role champions and same-role opponents without guessing ambiguous rosters."""
    roster_by_game_team = defaultdict(list)
    for row in rosters:
        if row.get("title", "lol") == "lol":
            roster_by_game_team[(str(row.get("game_id", "")), str(row.get("team_id", "")))].append(row)

    matchups = []
    for game in games:
        game_id = str(game.get("game_id", ""))
        roles = game.get("roles") or {}
        if not game.get("valid") or len(game.get("actions") or []) != 20:
            continue
        if not game_id or any(len(roles.get(side) or []) != 5 for side in ("blue", "red")):
            continue
        if any(not c for side in ("blue", "red") for c in roles[side]) or any(
            len(set(roles[side])) != 5 for side in ("blue", "red")
        ):
            continue

        players_by_side = {side: {} for side in ("blue", "red")}
        for side in ("blue", "red"):
            team_id = str((game.get(side) or {}).get("id", ""))
            candidates = _active_rosters(roster_by_game_team.get((game_id, team_id), []))
            for role, champion in enumerate(roles[side]):
                matched = [r for r in candidates if r.get("character_id") == champion and r.get("player_id")]
                if len(matched) == 1:
                    players_by_side[side][role] = str(matched[0]["player_id"])

        player_counts = defaultdict(int)
        for role_players in players_by_side.values():
            for player_id in role_players.values():
                player_counts[player_id] += 1
        for side in ("blue", "red"):
            players_by_side[side] = {
                role: player_id for role, player_id in players_by_side[side].items()
                if player_counts[player_id] == 1
            }

        player_roles = {
            player_id: (side, role)
            for side in ("blue", "red")
            for role, player_id in players_by_side[side].items()
        }
        items_by_role = {role: {"blue": {}, "red": {}} for role in range(5)}
        for event in purchases_by_game.get(game_id, []):
            location = player_roles.get(str(event.get("player_id", "")))
            if location is None:
                continue
            side, role = location
            item_id = str(event.get("item_id", ""))
            seconds = event.get("seconds")
            if not item_id or not isinstance(seconds, (int, float)) or not math.isfinite(seconds):
                continue
            previous = items_by_role[role][side].get(item_id)
            if previous is None or seconds < previous["seconds"]:
                items_by_role[role][side][item_id] = {
                    "id": item_id, "name": str(event.get("item_name") or item_id), "seconds": seconds,
                }

        for role in range(5):
            if role not in players_by_side["blue"] or role not in players_by_side["red"]:
                continue
            matchups.append({
                "game_id": game_id, "role": role,
                "blue": roles["blue"][role], "red": roles["red"][role],
                "blue_items": sorted(items_by_role[role]["blue"].values(), key=lambda x: (x["seconds"], x["id"])),
                "red_items": sorted(items_by_role[role]["red"].values(), key=lambda x: (x["seconds"], x["id"])),
            })

    games_with_matchups = {row["game_id"] for row in matchups}
    games_with_timings = {
        row["game_id"] for row in matchups if row["blue_items"] or row["red_items"]
    }
    return {
        "version": 1,
        "games": len(games_with_matchups),
        "timed_games": len(games_with_timings),
        "matchups": matchups,
    }


def main() -> None:
    if not DRAFT_CACHE.exists():
        sys.exit("cache/drafts.json is missing. Run: .venv/bin/python pipeline/extract.py")
    series_path = DATA_DIR / "lol" / "series.csv"
    if not series_path.exists():
        sys.exit(f"GRID data not found at {DATA_DIR}. Set STL_DATA_DIR.")

    with series_path.open(encoding="utf-8") as f:
        series = list(csv.DictReader(f))
    with (DATA_DIR / "meta" / "rosters.csv").open(encoding="utf-8") as f:
        rosters = [r for r in csv.DictReader(f) if r["title"] == "lol"]
    games = json.loads(DRAFT_CACHE.read_text(encoding="utf-8"))["games"]

    t0 = time.time()
    purchases_by_game = defaultdict(list)
    paths = [str(DATA_DIR / row["file"]) for row in series if row.get("file")]
    with ProcessPoolExecutor() as pool:
        for i, events in enumerate(pool.map(read_item_events, paths, chunksize=4), 1):
            for game_id, rows in events.items():
                purchases_by_game[game_id].extend(rows)
            if i % 100 == 0 or i == len(paths):
                print(f"  {i}/{len(paths)} series  ({time.time() - t0:.0f}s)", flush=True)

    cache = build_item_cache(games, rosters, purchases_by_game)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(cache), encoding="utf-8")
    print(f"Wrote role-matched item timings for {cache['games']} games ({cache['timed_games']} with timed purchases) "
          f"to {OUT}; derived data remains local.")


if __name__ == "__main__":
    main()