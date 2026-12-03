#!/usr/bin/env python3
"""Extract local, role-matched kill and objective summaries from GRID feeds."""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.extract_items import _event_game_id, _event_seconds, open_zst

DATA_DIR = Path(os.environ.get("STL_DATA_DIR", ROOT.parent / "stl-hackathon-2026-grid-starter"))
DRAFT_CACHE = ROOT / "cache" / "drafts.json"
OUT = ROOT / "cache" / "map-events.json"
MAP_SIZE = 15000
MAP_BINS = 30
MAP_BIN_SIZE = MAP_SIZE / MAP_BINS
ELEMENTAL_DRAGON_EVENTS = {
    "player-completed-slayDragon",  # Legacy feeds
    *(f"player-completed-slay{name}Drake" for name in (
        "Cloud", "Infernal", "Mountain", "Ocean", "Hextech", "Chemtech"
    )),
}


def _event_position(event: dict, game_id: str, player_id: str) -> dict | None:
    """Return a validated player position from the event's matching game snapshot."""
    games = (event.get("seriesState") or {}).get("games") or []
    game = next((row for row in games if str(row.get("id")) == game_id), None)
    if game is None:
        return None
    for team in game.get("teams") or []:
        for player in team.get("players") or []:
            if str(player.get("id")) != player_id:
                continue
            position = player.get("position") or {}
            if not isinstance(position, dict):
                return None
            x, y = position.get("x"), position.get("y")
            if any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or not 0 <= value <= MAP_SIZE for value in (x, y)):
                return None
            return {"x": x, "y": y}
    return None


def _position_bin(position: dict | None) -> tuple[int, int] | None:
    if not isinstance(position, dict):
        return None
    x, y = position.get("x"), position.get("y")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or not 0 <= value <= MAP_SIZE for value in (x, y)):
        return None
    return min(int(x / MAP_BIN_SIZE), MAP_BINS - 1), min(int(y / MAP_BIN_SIZE), MAP_BINS - 1)


def parse_map_events(envelopes) -> dict[str, dict[str, list[dict]]]:
    """Keep player kills and objective completions, applying explicit reversals."""
    retained = {}
    event_keys = defaultdict(set)
    for envelope in envelopes:
        for event in envelope.get("events", []):
            kind = str(event.get("type", ""))
            if "!" in kind:
                reverted_id = event.get("revertedEventId")
                if reverted_id is not None:
                    reverted_id = str(reverted_id)
                    game_id = _event_game_id(event)
                    keys = event_keys.get(reverted_id, set())
                    key = ((game_id, reverted_id) if game_id is not None
                           else next(iter(keys)) if len(keys) == 1 else None)
                    if key in keys:
                        retained.pop(key, None)
                        keys.remove(key)
                        if not keys:
                            event_keys.pop(reverted_id, None)
                continue

            is_kill = kind == "player-killed-player"
            is_dragon = kind in ELEMENTAL_DRAGON_EVENTS
            is_baron = kind == "player-completed-slayBaron"
            if not (is_kill or is_dragon or is_baron):
                continue
            game_id = _event_game_id(event)
            event_id = event.get("id")
            actor_id = (event.get("actor") or {}).get("id")
            target_id = (event.get("target") or {}).get("id") if is_kill else None
            if game_id is None or event_id is None or actor_id is None or (is_kill and target_id is None):
                continue
            seconds = _event_seconds(event, game_id)
            if seconds is not None and (isinstance(seconds, bool) or not math.isfinite(seconds) or seconds < 0):
                seconds = None
            event_id = str(event_id)
            key = (game_id, event_id)
            if key in retained:
                continue
            record = {"kind": "kill" if is_kill else "dragon" if is_dragon else "baron",
                      "actor_id": str(actor_id), "seconds": seconds}
            if is_kill:
                record["target_id"] = str(target_id)
                position = _event_position(event, game_id, str(target_id))
                if position is not None:
                    record["victim_position"] = position
            retained[key] = record
            event_keys[event_id].add(key)

    by_game = defaultdict(lambda: {"kills": [], "dragons": [], "barons": []})
    for (game_id, _), record in retained.items():
        entry = {key: value for key, value in record.items() if key != "kind"}
        by_game[game_id][{"kill": "kills", "dragon": "dragons", "baron": "barons"}[record["kind"]]].append(entry)
    for events in by_game.values():
        for rows in events.values():
            rows.sort(key=lambda row: (row["seconds"] is None, row["seconds"] or 0))
    return dict(by_game)


def read_map_events(path: str) -> dict[str, dict[str, list[dict]]]:
    """Read kill, objective and reversal envelopes from one compressed series feed."""
    def envelopes():
        with open_zst(path) as stream:
            for line in stream:
                lower = line.lower()
                if not any(term in lower for term in (b"killed-player", b"dragon", b"drake", b"baron", b"revertedeventid")):
                    continue
                yield json.loads(line)

    return parse_map_events(envelopes())


def _active_rosters(rows: list[dict]) -> list[dict]:
    active = [row for row in rows if row.get("participation_status", "") in ("active", "")]
    return active or rows


def build_map_cache(games: list[dict], rosters, events_by_game: dict[str, dict]) -> dict:
    """Aggregate attributable opposing-role kills and timed objective proxies."""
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
        if any(not champion for side in ("blue", "red") for champion in roles[side]) or any(
            len(set(roles[side])) != 5 for side in ("blue", "red")
        ):
            continue

        players_by_side = {side: {} for side in ("blue", "red")}
        for side in ("blue", "red"):
            team_id = str((game.get(side) or {}).get("id", ""))
            candidates = _active_rosters(roster_by_game_team.get((game_id, team_id), []))
            for role, champion in enumerate(roles[side]):
                matched = [row for row in candidates if row.get("character_id") == champion and row.get("player_id")]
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

        lane_kills = {side: [0] * 5 for side in ("blue", "red")}
        lane_kill_bins = {side: [defaultdict(int) for _ in range(5)] for side in ("blue", "red")}
        gank_times = {side: [] for side in ("blue", "red")}
        jungle_kill_bins = {side: defaultdict(int) for side in ("blue", "red")}
        attributable_kill = False
        game_events = events_by_game.get(game_id) or {}
        for event in game_events.get("kills", []):
            killer = player_roles.get(str(event.get("actor_id", "")))
            victim = player_roles.get(str(event.get("target_id", "")))
            if killer is None or victim is None or killer[0] == victim[0]:
                continue
            attributable_kill = True
            killer_side, killer_role = killer
            victim_side, victim_role = victim
            if killer_role == victim_role:
                lane_kills[killer_side][killer_role] += 1
                cell = _position_bin(event.get("victim_position"))
                if cell is not None:
                    lane_kill_bins[killer_side][killer_role][cell] += 1
            seconds = event.get("seconds")
            if (killer_role == 1 and victim_role != 1 and isinstance(seconds, (int, float))
                    and not isinstance(seconds, bool) and math.isfinite(seconds) and 0 <= seconds < 900):
                gank_times[killer_side].append(seconds)
                cell = _position_bin(event.get("victim_position"))
                if cell is not None:
                    jungle_kill_bins[killer_side][(*cell, victim_role)] += 1

        first_objectives = {}
        for objective in ("dragon", "baron"):
            timed = [
                event for event in game_events.get(f"{objective}s", [])
                if isinstance(event.get("seconds"), (int, float)) and not isinstance(event.get("seconds"), bool)
                and math.isfinite(event["seconds"]) and event["seconds"] >= 0
            ]
            first = min(timed, key=lambda event: event["seconds"]) if timed else None
            owner = player_roles.get(str(first.get("actor_id", ""))) if first else None
            first_objectives[objective] = (first["seconds"] if first else None, owner[0] if owner else None)

        for role in range(5):
            if role not in players_by_side["blue"] or role not in players_by_side["red"]:
                continue
            matchups.append({
                "game_id": game_id,
                "role": role,
                "blue": roles["blue"][role],
                "red": roles["red"][role],
                "kill_observed": attributable_kill,
                "blue_lane_kills": lane_kills["blue"][role],
                "red_lane_kills": lane_kills["red"][role],
                "blue_lane_kill_bins": [
                    {"x": x, "y": y, "count": count}
                    for (x, y), count in sorted(lane_kill_bins["blue"][role].items())
                ],
                "red_lane_kill_bins": [
                    {"x": x, "y": y, "count": count}
                    for (x, y), count in sorted(lane_kill_bins["red"][role].items())
                ],
                "first_dragon_seconds": first_objectives["dragon"][0],
                "first_dragon_side": first_objectives["dragon"][1],
                "first_baron_seconds": first_objectives["baron"][0],
                "first_baron_side": first_objectives["baron"][1],
                "blue_jungle_laner_kill_seconds": min(gank_times["blue"]) if gank_times["blue"] else None,
                "red_jungle_laner_kill_seconds": min(gank_times["red"]) if gank_times["red"] else None,
            })
            if role == 1:
                for side in ("blue", "red"):
                    matchups[-1][f"{side}_jungle_kill_bins"] = [
                        {"x": x, "y": y, "victim_role": victim_role, "count": count}
                        for (x, y, victim_role), count in sorted(jungle_kill_bins[side].items())
                    ]

    games_with_matchups = {row["game_id"] for row in matchups}
    games_with_kills = {row["game_id"] for row in matchups if row["kill_observed"]}
    return {
        "version": 4,
        "games": len(games_with_matchups),
        "attributable_kill_games": len(games_with_kills),
        "matchups": matchups,
    }


def main() -> None:
    if not DRAFT_CACHE.exists():
        sys.exit("cache/drafts.json is missing. Run: .venv/bin/python pipeline/extract.py")
    series_path = DATA_DIR / "lol" / "series.csv"
    if not series_path.exists():
        sys.exit(f"GRID data not found at {DATA_DIR}. Set STL_DATA_DIR.")

    with series_path.open(encoding="utf-8") as stream:
        series = list(csv.DictReader(stream))
    with (DATA_DIR / "meta" / "rosters.csv").open(encoding="utf-8") as stream:
        rosters = [row for row in csv.DictReader(stream) if row["title"] == "lol"]
    games = json.loads(DRAFT_CACHE.read_text(encoding="utf-8"))["games"]

    t0 = time.time()
    events_by_game = defaultdict(lambda: {"kills": [], "dragons": [], "barons": []})
    paths = [str(DATA_DIR / row["file"]) for row in series if row.get("file")]
    with ProcessPoolExecutor() as pool:
        for index, events in enumerate(pool.map(read_map_events, paths, chunksize=4), 1):
            for game_id, groups in events.items():
                for kind in ("kills", "dragons", "barons"):
                    events_by_game[game_id][kind].extend(groups[kind])
            if index % 100 == 0 or index == len(paths):
                print(f"  {index}/{len(paths)} series  ({time.time() - t0:.0f}s)", flush=True)

    cache = build_map_cache(games, rosters, events_by_game)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(cache), encoding="utf-8")
    print(f"Wrote local map-event summaries for {cache['games']} games to {OUT}")


if __name__ == "__main__":
    main()