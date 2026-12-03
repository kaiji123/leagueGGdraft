#!/usr/bin/env python3
"""Extract every League of Legends draft from the GRID starter data.

Reads the hackathon data repo (STL_DATA_DIR, default ../stl-hackathon-2026-grid-starter)
and writes cache/drafts.json: one record per game with its ordered picks and bans,
sides, winner, patch and role-ordered champions.

The output is derived from licensed hackathon data. It lives in cache/ (gitignored)
and must never be committed or published.
"""
from __future__ import annotations

import csv
import io
import json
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
OUT = ROOT / "cache" / "drafts.json"


EARLY = (90, 600)  # seconds of game clock used to infer roles (laning phase)


def _zone(x: float, y: float) -> str:
    if x + y < 4500 or x + y > 27500:
        return "base"
    if abs(x - y) < 1600:
        return "mid"
    if x < 2600 or y < 2600 or x > 13600 or y > 13600:
        return "side"
    return "jungle"


def infer_roles(snaps: list[dict], money: dict[str, float], team: list[str]) -> list[str] | None:
    """Order one team's 5 player ids as [top, jungle, mid, bot, support] from early-game movement.

    Lane-swap proof: mid hugs the diagonal, jungle avoids the side lanes, the bot duo is the
    pair that moves together, top is the remaining solo laner, and the bot carry out-earns support.
    """
    if len(team) != 5:
        return None
    zones = {p: defaultdict(int) for p in team}
    for s in snaps:
        for p in team:
            if p in s:
                zones[p][_zone(*s[p])] += 1
    if any(sum(z.values()) < 10 for z in zones.values()):
        return None

    def frac(p, z):
        tot = sum(v for k, v in zones[p].items() if k != "base") or 1
        return zones[p][z] / tot

    mid = max(team, key=lambda p: frac(p, "mid"))
    rest = [p for p in team if p != mid]
    jungle = min(rest, key=lambda p: frac(p, "side") - frac(p, "jungle"))
    rest = [p for p in rest if p != jungle]

    def apart(a, b):
        d = [((s[a][0] - s[b][0]) ** 2 + (s[a][1] - s[b][1]) ** 2) ** 0.5 for s in snaps if a in s and b in s]
        return sum(d) / len(d) if d else 1e9

    pairs = [(rest[i], rest[j]) for i in range(3) for j in range(i + 1, 3)]
    duo = min(pairs, key=lambda ab: apart(*ab))
    top = next(p for p in rest if p not in duo)
    bot, sup = sorted(duo, key=lambda p: -money.get(p, 0))
    return [top, jungle, mid, bot, sup]


def read_draft(path: str) -> dict:
    """Return the draft of every game in one series file.

    {"drafts": {game_id: [{type, team, champ}, ...]}, "roles": {game_id: {team_id: [top, jg, mid, bot, sup] player ids}}}
    Draft actions are in feed order with `!` reversals undone.
    """
    games: dict[str, list[dict]] = defaultdict(list)
    clock: dict[str, float] = {}
    snaps: dict[str, list[dict]] = defaultdict(list)
    money: dict[str, dict[str, float]] = defaultdict(dict)
    members: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    with open_zst(path) as f:
        for line in f:
            is_draft = b'-character"' in line
            if not is_draft and b'"position"' not in line and b'"clock"' not in line:
                continue
            env = json.loads(line)
            for e in env["events"]:
                for g in (e.get("seriesState") or {}).get("games") or []:
                    gid = g.get("id")
                    c = (g.get("clock") or {}).get("currentSeconds")
                    if c is not None:
                        clock[gid] = c
                    ck = clock.get(gid)
                    if ck is None or not (EARLY[0] <= ck <= EARLY[1]):
                        continue
                    snap = {}
                    for t in g.get("teams") or []:
                        for pl in t.get("players") or []:
                            members[gid][t["id"]].add(pl["id"])
                            if pl.get("position"):
                                snap[pl["id"]] = (pl["position"]["x"], pl["position"]["y"])
                            if "totalMoneyEarned" in pl:
                                money[gid][pl["id"]] = pl["totalMoneyEarned"]
                    if len(snap) >= 8:
                        snaps[gid].append(snap)
            if not is_draft:
                continue
            for e in env["events"]:
                t = e["type"]
                if not (t.startswith("team-") and t.endswith("-character")):
                    continue
                action = e["action"]  # banned | picked | !banned | !picked
                kind = "ban" if "banned" in action else "pick"
                team = e["actor"]["id"]
                champ = e["target"]["id"]
                gid = None
                for g in (e.get("seriesStateDelta") or {}).get("games") or []:
                    gid = g.get("id")
                if gid is None:
                    for g in (e.get("seriesState") or {}).get("games") or []:
                        gid = g.get("id")
                if gid is None:
                    continue
                acts = games[gid]
                if action.startswith("!"):
                    for i in range(len(acts) - 1, -1, -1):
                        a = acts[i]
                        if a["type"] == kind and a["team"] == team and a["champ"] == champ:
                            del acts[i]
                            break
                    continue
                if any(a["champ"] == champ and a["type"] == kind for a in acts):
                    continue  # replayed in a second feed session
                acts.append({"type": kind, "team": team, "champ": champ})
    roles = {}
    for gid in games:
        roles[gid] = {
            team: infer_roles(snaps.get(gid, []), money.get(gid, {}), sorted(pids))
            for team, pids in members.get(gid, {}).items()
        }
    return {"drafts": dict(games), "roles": roles}


def main() -> None:
    if not (DATA_DIR / "lol" / "series.csv").exists():
        sys.exit(f"GRID data not found at {DATA_DIR}. Set STL_DATA_DIR.")

    series = {r["series_id"]: r for r in csv.DictReader(open(DATA_DIR / "lol" / "series.csv", encoding="utf-8"))}
    meta = DATA_DIR / "meta"
    games_meta = {
        r["game_id"]: r
        for r in csv.DictReader(open(meta / "games.csv", encoding="utf-8"))
        if r["title"] == "lol"
    }
    rosters: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in csv.DictReader(open(meta / "rosters.csv", encoding="utf-8")):
        if r["title"] == "lol":
            rosters[(r["game_id"], r["team_id"])].append(r)
    champions = [
        {"id": r["character_id"], "name": r["name"]}
        for r in csv.DictReader(open(meta / "characters.csv", encoding="utf-8"))
        if r["title"] == "lol"
    ]

    paths = [str(DATA_DIR / s["file"]) for s in series.values()]
    t0 = time.time()
    drafts: dict[str, list[dict]] = {}
    inferred: dict[str, dict[str, list[str] | None]] = {}
    with ProcessPoolExecutor() as pool:
        for i, result in enumerate(pool.map(read_draft, paths, chunksize=4), 1):
            drafts.update(result["drafts"])
            inferred.update(result["roles"])
            if i % 100 == 0 or i == len(paths):
                print(f"  {i}/{len(paths)} series  ({time.time() - t0:.0f}s)", flush=True)

    # A player's role barely changes, so smooth per-game inference with each player's usual role.
    usual = defaultdict(lambda: [0] * 5)
    for teams in inferred.values():
        for order in teams.values():
            for r, pid in enumerate(order or []):
                usual[pid][r] += 1
    usual_role = {pid: max(range(5), key=lambda r: v[r]) for pid, v in usual.items()}

    def role_order(gid: str, team_id: str) -> list[dict]:
        rows = rosters.get((gid, team_id), [])
        rows = [r for r in rows if r["participation_status"] in ("active", "")] or rows
        if len(rows) != 5:
            return rows
        by_usual = sorted(rows, key=lambda r: usual_role.get(r["player_id"], 9))
        if sorted(usual_role.get(r["player_id"], 9) for r in rows) == [0, 1, 2, 3, 4]:
            return by_usual
        order = (inferred.get(gid) or {}).get(team_id)
        if order and set(order) == {r["player_id"] for r in rows}:
            return sorted(rows, key=lambda r: order.index(r["player_id"]))
        return rows

    out_games = []
    skipped = flipped = 0
    for gid, acts in drafts.items():
        g = games_meta.get(gid)
        if not g or not g["team1_side"] or not acts:
            skipped += 1
            continue
        side_of = {g["team1_id"]: g["team1_side"], g["team2_id"]: g["team2_side"]}
        if set(side_of.values()) != {"blue", "red"}:
            skipped += 1
            continue
        # Blue always bans first in pro drafts; some feeds label the sides the other way round.
        if side_of.get(acts[0]["team"]) == "red":
            side_of = {t: ("red" if sd == "blue" else "blue") for t, sd in side_of.items()}
            flipped += 1
        names = {g["team1_id"]: g["team1_name"], g["team2_id"]: g["team2_name"]}
        team_of = {sd: {"id": t, "name": names[t]} for t, sd in side_of.items()}
        s = series.get(g["series_id"], {})
        roles, players = {}, {}
        for side, team in team_of.items():
            rows = role_order(gid, team["id"])
            roles[side] = [r["character_id"] for r in rows]
            players[side] = [r["player_name"] for r in rows]
        out_games.append({
            "series_id": g["series_id"],
            "game_id": gid,
            "game_number": int(g["game_number"] or 0),
            "event": s.get("event", ""),
            "stage": s.get("stage", ""),
            "date": g["started_at"] or s.get("scheduled_start", ""),
            "patch": g["patch"],
            "valid": g["session_valid"] == "True" and g["finished"] == "True",
            "blue": team_of["blue"],
            "red": team_of["red"],
            "winner": side_of.get(g["winner_team_id"]),
            "actions": [{"type": a["type"], "side": side_of.get(a["team"]), "champ": a["champ"]} for a in acts],
            "roles": roles,  # champion ids ordered top, jungle, mid, bot, support
            "players": players,
        })

    out_games.sort(key=lambda x: (x["date"], x["series_id"], x["game_number"]))
    complete = sum(1 for x in out_games if len(x["actions"]) == 20)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"champions": champions, "games": out_games}), encoding="utf-8")
    print(f"Wrote {len(out_games)} games ({complete} with all 20 draft actions, {skipped} skipped, "
          f"{flipped} side labels corrected) to {OUT}")


if __name__ == "__main__":
    main()
