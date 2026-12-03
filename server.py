#!/usr/bin/env python3
"""DraftLab local server: serves the web UI and the draft model API.

    python3 pipeline/extract.py   # once: builds cache/drafts.json from the GRID data
    python3 server.py             # then open http://localhost:8777

Standard library only. Data stays on this machine (see the hackathon data license).
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from draftlab.methods import load_methods  # noqa: E402
from draftlab.items import analyze_item_timings, load_item_cache  # noqa: E402
from draftlab.item_win import load_item_model  # noqa: E402
from draftlab.map_events import analyze_map_events, load_map_cache  # noqa: E402
from draftlab.model import DRAFT_ORDER, ROLES, DraftModel, DraftState  # noqa: E402

CACHE = ROOT / "cache" / "drafts.json"
if not CACHE.exists():
    sys.exit("cache/drafts.json is missing. Run: python3 pipeline/extract.py")

DATA = json.loads(CACHE.read_text(encoding="utf-8"))
MODEL = DraftModel(DATA)
METHODS, METHOD_STATUS = load_methods(MODEL)
ALL_GAMES = DATA["games"]
ITEM_DATA = load_item_cache(ROOT / "cache" / "item-timings.json")
ITEM_MODEL = load_item_model(ROOT / "cache" / "models" / "item-win.json")
MAP_DATA = load_map_cache(ROOT / "cache" / "map-events.json")
GAMES_BY_ID = {str(g["game_id"]): g for g in ALL_GAMES if g.get("game_id")}


def build_meta() -> dict:
    m = MODEL
    tot = max(m.total, 1e-9)
    champs = []
    for cid, name in m.champions.items():
        champs.append({
            "id": cid, "name": name,
            "roles": [round(x, 3) for x in m.role_dist[cid]],
            "pickRate": m.pick[cid] / tot, "banRate": m.ban[cid] / tot, "winRate": m.wr[cid],
        })
    champs.sort(key=lambda c: c["name"])
    teams: dict[str, dict] = {}
    for g in ALL_GAMES:
        for s in ("blue", "red"):
            t = teams.setdefault(g[s]["id"], {"id": g[s]["id"], "name": g[s]["name"], "games": 0, "last": ""})
            t["games"] += 1
            if g["date"] >= t["last"]:
                t["last"], t["name"] = g["date"], g[s]["name"]
    series: dict[str, dict] = {}
    for g in ALL_GAMES:
        if len(g["actions"]) != 20:
            continue
        s = series.setdefault(g["series_id"], {
            "id": g["series_id"], "event": g["event"], "stage": g["stage"], "date": g["date"][:10],
            "teams": sorted({g["blue"]["name"], g["red"]["name"]}), "games": 0,
        })
        s["games"] += 1
    return {
        "champions": champs,
        "teams": sorted(teams.values(), key=lambda t: t["name"].lower()),
        "series": sorted(series.values(), key=lambda s: s["date"], reverse=True),
        "order": [{"type": k, "side": s} for k, s in DRAFT_ORDER],
        "roles": ROLES,
        "methods": METHOD_STATUS,
        "info": {"games": MODEL.n_games, "from": MODEL.date_range[0], "to": MODEL.date_range[1]},
    }


META = build_meta()
BY_SERIES: dict[str, list[dict]] = defaultdict(list)
for _g in ALL_GAMES:
    BY_SERIES[_g["series_id"]].append(_g)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "web"), **kwargs)

    def log_message(self, fmt, *args):  # quieter console
        if os.environ.get("DRAFTLAB_LOG"):
            super().log_message(fmt, *args)

    def _json(self, obj, status: int = 200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/meta":
            return self._json(META)
        if url.path == "/api/series":
            sid = parse_qs(url.query).get("id", [""])[0]
            games = sorted(BY_SERIES.get(sid, []), key=lambda g: g["game_number"])
            out = [{
                "game_number": g["game_number"], "blue": g["blue"], "red": g["red"], "winner": g["winner"],
                "patch": g["patch"], "date": g["date"][:10], "event": g["event"], "stage": g["stage"],
                "actions": [a["champ"] for a in g["actions"]], "players": g["players"],
            } for g in games if len(g["actions"]) == 20]
            return self._json({"id": sid, "games": out})
        return super().do_GET()

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/api/analyze":
            return self._json({"error": "not found"}, 404)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            actions = [c for c in req.get("actions", []) if c in MODEL.champions][: len(DRAFT_ORDER)]
            teams = {s: req.get("teams", {}).get(s) or None for s in ("blue", "red")}
            locked = {c for c in req.get("locked", []) if c in MODEL.champions}
            width = max(2, min(int(req.get("width", 5)), 8))
            depth = max(1, min(int(req.get("depth", 2)), 3))
            method = req.get("method") or "stats"
            if method not in METHODS:
                return self._json({"error": f"method '{method}' is not available: "
                                   f"{METHOD_STATUS.get(method, {}).get('reason', 'unknown method')}"}, 400)
            result = MODEL.analyze(DraftState(actions, teams), locked, width=width, depth=depth,
                                   value=METHODS[method])
            result["method"] = method
            result["itemTimings"] = analyze_item_timings(ITEM_DATA, actions, result["roles"],
                                                         games=GAMES_BY_ID, model=ITEM_MODEL)
            result["mapEvents"] = analyze_map_events(MAP_DATA, actions, result["roles"])
            return self._json(result)
        except Exception as e:  # report bad requests to the UI instead of dropping the connection
            return self._json({"error": str(e)}, 400)


def main() -> None:
    port = int(os.environ.get("PORT", 8777))
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"DraftLab: {MODEL.n_games} pro games ({MODEL.date_range[0]} .. {MODEL.date_range[1]})")
    print("Methods: " + ", ".join(f"{k}{'' if v['available'] else ' (unavailable)'}"
                                  for k, v in METHOD_STATUS.items() if not k.startswith("_")))
    print(f"Open http://localhost:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
