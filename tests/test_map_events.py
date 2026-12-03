from copy import deepcopy
import os
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from draftlab.map_events import analyze_map_events
from draftlab.model import DRAFT_ORDER
from pipeline.extract_map_events import build_map_cache, parse_map_events


def test_supplied_minimap_is_local_and_historical_markers_overlay_playable_area():
    root = Path(__file__).resolve().parents[1]
    image = (root / "web" / "rift-minimap.png").read_bytes()
    width, height = struct.unpack(">II", image[16:24])
    markup = (root / "web" / "index.html").read_text(encoding="utf-8")

    assert (width, height) == (586, 588)
    assert 'href="rift-minimap.png"' in markup
    assert markup.index('<image class="rift-map-art"') < markup.index('<g id="map-kill-points"')
    assert 'transform="translate(90 70) scale(0.825 0.852)"' in markup
    assert 'id="map-event-svg" viewBox="0 0 1000 1000" role="group"' in markup
    assert 'id="map-mark-details" role="status" aria-live="polite"' in markup
    assert 'id="map-mark-list" role="group"' in markup
    assert "static structures and icons" in markup


def game(game_id="g1", blue="blue-team", red="red-team", blue_champs=None, red_champs=None):
    blue_champs = blue_champs or [f"b{i}" for i in range(5)]
    red_champs = red_champs or [f"r{i}" for i in range(5)]
    return {
        "game_id": game_id,
        "valid": True,
        "blue": {"id": blue},
        "red": {"id": red},
        "roles": {"blue": blue_champs, "red": red_champs},
        "actions": [{"type": "pick"}] * 10 + [{"type": "ban"}] * 10,
    }


def roster_rows(g):
    return [
        {
            "title": "lol", "game_id": g["game_id"], "team_id": g[side]["id"],
            "player_id": f"{side}-p{role}", "character_id": champion,
            "participation_status": "active",
        }
        for side in ("blue", "red")
        for role, champion in enumerate(g["roles"][side])
    ]


def event(event_id, kind, actor, target=None, seconds=300, game_id="g1", victim_position=None):
    state = {"id": game_id}
    if seconds is not None:
        state["clock"] = {"currentSeconds": seconds}
    if target is not None and victim_position is not None:
        state["teams"] = [{"players": [{"id": target, "position": victim_position}]}]
    result = {
        "id": event_id,
        "type": kind,
        "actor": {"id": actor},
        "seriesStateDelta": {"games": [{"id": game_id}]},
        "seriesState": {"games": [state]},
    }
    if target is not None:
        result["target"] = {"id": target}
    return result


def reversal(event_id, reverted_id, game_id="g1"):
    return {
        "id": event_id,
        "type": "player-!killed-player",
        "revertedEventId": reverted_id,
        "seriesStateDelta": {"games": [{"id": game_id}]},
        "seriesState": {"games": [{"id": game_id}]},
    }


def complete_draft():
    selected = {side: [f"{side}{role}" for role in range(5)] for side in ("blue", "red")}
    role_lookup = {side: {champion: role for role, champion in enumerate(champs)}
                   for side, champs in selected.items()}
    positions = {side: 0 for side in selected}
    actions = []
    for index, (kind, side) in enumerate(DRAFT_ORDER):
        if kind == "pick":
            actions.append(selected[side][positions[side]])
            positions[side] += 1
        else:
            actions.append(f"ban-{index}")
    return actions, role_lookup


def test_parser_deduplicates_reversals_excludes_elder_and_keeps_untimed_kills():
    parsed = parse_map_events([{"events": [
        event("k1", "player-killed-player", "blue-p0", "red-p0", 120),
        event("k1", "player-killed-player", "blue-p0", "red-p0", 120),
        event("k2", "player-killed-player", "red-p0", "blue-p0", 150),
        reversal("undo-k2", "k2"),
        event("k3", "player-killed-player", "blue-p1", "red-p2", None),
        event("d1", "player-completed-slayDragon", "red-p1", seconds=480),
        event("d2", "player-completed-slayElderDragon", "blue-p1", seconds=1200),
    ]}])

    assert parsed["g1"]["kills"] == [
        {"actor_id": "blue-p0", "seconds": 120, "target_id": "red-p0"},
        {"actor_id": "blue-p1", "seconds": None, "target_id": "red-p2"},
    ]
    assert parsed["g1"]["dragons"] == [{"actor_id": "red-p1", "seconds": 480}]


def test_parser_extracts_only_finite_in_bounds_victim_positions():
    parsed = parse_map_events([{"events": [
        event("valid", "player-killed-player", "blue-p0", "red-p0", victim_position={"x": 4717, "y": 9282}),
        event("outside", "player-killed-player", "blue-p0", "red-p1", victim_position={"x": 15001, "y": 9282}),
        event("boolean", "player-killed-player", "blue-p0", "red-p2", victim_position={"x": True, "y": 9282}),
    ]}])

    assert parsed["g1"]["kills"][0]["victim_position"] == {"x": 4717, "y": 9282}
    assert parsed["g1"]["kills"][1].get("victim_position") is None
    assert parsed["g1"]["kills"][2].get("victim_position") is None


def test_cache_bins_direct_role_kills_and_omits_invalid_positions():
    g = game()
    cache = build_map_cache([g], roster_rows(g), {"g1": {"kills": [
        {"actor_id": "blue-p0", "target_id": "red-p0", "seconds": 100,
         "victim_position": {"x": 4717, "y": 9282}},
        {"actor_id": "blue-p0", "target_id": "red-p0", "seconds": 200,
         "victim_position": {"x": 15001, "y": 9282}},
        {"actor_id": "red-p0", "target_id": "blue-p0", "seconds": 300,
         "victim_position": {"x": 14999, "y": 500}},
    ], "dragons": []}})
    top = next(row for row in cache["matchups"] if row["role"] == 0)

    assert cache["version"] >= 2
    assert top["blue_lane_kills"] == 2
    assert top["blue_lane_kill_bins"] == [{"x": 9, "y": 18, "count": 1}]
    assert top["red_lane_kill_bins"] == [{"x": 29, "y": 1, "count": 1}]


def test_cache_attributes_opposing_role_kills_jungle_proxy_and_first_dragon_side():
    g = game()
    rows = roster_rows(g)
    events = {"g1": {
        "kills": [
            {"actor_id": "blue-p0", "target_id": "red-p0", "seconds": 250},
            {"actor_id": "blue-p1", "target_id": "red-p0", "seconds": 820},
            {"actor_id": "red-p1", "target_id": "blue-p2", "seconds": 500},
            {"actor_id": "blue-p1", "target_id": "red-p4", "seconds": 910},
        ],
        "dragons": [
            {"actor_id": "red-p1", "seconds": 600},
            {"actor_id": "blue-p1", "seconds": 720},
        ],
    }}

    cache = build_map_cache([g], rows, events)
    top = next(row for row in cache["matchups"] if row["role"] == 0)
    jungle = next(row for row in cache["matchups"] if row["role"] == 1)

    assert top["blue_lane_kills"] == 1
    assert top["red_lane_kills"] == 0
    assert top["kill_observed"] is True
    assert top["first_dragon_seconds"] == 600
    assert top["first_dragon_side"] == "red"
    assert jungle["blue_jungle_laner_kill_seconds"] == 820
    assert jungle["red_jungle_laner_kill_seconds"] == 500


def test_ambiguous_roster_is_not_attributed_as_lane_kill():
    g = game()
    rows = roster_rows(g)
    rows.append({**deepcopy(rows[0]), "player_id": "ambiguous-top-player"})

    cache = build_map_cache([g], rows, {"g1": {"kills": [
        {"actor_id": "blue-p0", "target_id": "red-p0", "seconds": 120},
    ], "dragons": []}})

    assert not any(row["role"] == 0 for row in cache["matchups"])
    invalid_game = {**g, "valid": False}
    assert build_map_cache([invalid_game], roster_rows(invalid_game), {})["matchups"] == []


def test_exact_matchup_falls_back_to_champion_role_and_omits_missing_telemetry():
    actions, roles = complete_draft()
    rows = [
        {"game_id": f"exact-{i}", "role": 0, "blue": "blue0", "red": "red0",
         "kill_observed": True, "blue_lane_kills": 1, "red_lane_kills": 2,
         "first_dragon_seconds": 500 + i * 10, "first_dragon_side": "blue",
         "blue_jungle_laner_kill_seconds": None, "red_jungle_laner_kill_seconds": 400}
        for i in range(2)
    ]
    rows.append({"game_id": "other", "role": 0, "blue": "blue0", "red": "red1",
                 "kill_observed": False, "blue_lane_kills": 0, "red_lane_kills": 0,
                 "first_dragon_seconds": None, "first_dragon_side": None})
    rows[0]["blue_lane_kill_bins"] = [{"x": 9, "y": 18, "count": 1}]
    rows[1]["blue_lane_kill_bins"] = [{"x": 9, "y": 18, "count": 1}]
    cache = {"version": 2, "matchups": rows}

    fallback = analyze_map_events(cache, actions, roles, min_exact_games=3)
    exact = analyze_map_events(cache, actions, roles, min_exact_games=2)
    fallback_blue = fallback["matchups"][0]["blue"]
    exact_blue = exact["matchups"][0]["blue"]

    assert fallback_blue["source"] == "champion_role"
    assert fallback_blue["games"] == 3
    assert fallback_blue["kill_games"] == 2
    assert fallback_blue["lane_kills"] == 2
    assert fallback_blue["lane_kills_per_game"] == 1
    assert fallback_blue["first_dragon_games"] == 2
    assert fallback_blue["first_dragon_seconds"] == 505
    assert fallback_blue["first_dragon_secured_games"] == 2
    assert fallback_blue["gank_success_probability"] is None
    assert exact_blue["source"] == "matchup"
    assert exact_blue["games"] == 2
    assert fallback["map_locations_available"] is True
    assert fallback_blue["location_games"] == 2
    assert fallback_blue["location_kills"] == 2
    assert fallback_blue["map_locations"] == [{"x": 31.67, "y": 61.67, "count": 2}]


def test_missing_cache_partial_draft_and_empty_history_are_explicit():
    actions, roles = complete_draft()

    missing = analyze_map_events(None, actions, roles)
    partial = analyze_map_events({"matchups": []}, actions[:-1], roles)
    empty = analyze_map_events({"matchups": []}, actions, roles)

    assert missing["available"] is False
    assert "extract_map_events.py" in missing["message"]
    assert partial["complete"] is False
    assert partial["matchups"] == []
    assert empty["matchups"][0]["blue"]["source"] == "none"
    assert empty["map_locations_available"] is False


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for the frontend harness")
def test_map_event_rendering_is_completed_draft_only_and_escapes_role_text():
    app = (Path(__file__).resolve().parents[1] / "web" / "app.js").read_text(encoding="utf-8")
    app = app.removesuffix("boot();\n")
    harness = r"""
const vm = require('node:vm');
const assert = require('node:assert/strict');
const nodes = new Map();
const makeNode = () => ({textContent: '', innerHTML: '', value: '', dataset: {}, listeners: {}, markers: [], classList: {
  values: new Set(['hidden']), add(value) { this.values.add(value); },
  remove(...values) { values.forEach((value) => this.values.delete(value)); }, contains(value) { return this.values.has(value); },
  toggle(value, force) {
    if (force === undefined) force = !this.values.has(value);
    if (force) this.values.add(value); else this.values.delete(value);
    return force;
  },
}, addEventListener(type, handler) { this.listeners[type] = handler; },
querySelectorAll() { return this.markers; }});
for (const selector of ['#map-events', '#item-timings', '#map-events-note', '#map-event-matchups',
  '#map-role', '#map-view', '#map-event-map-panel', '#map-event-svg', '#map-kill-points', '#map-popup', '#map-location-note',
  '#map-group', '#map-mark-details', '#map-mark-list', '#map-objectives', '#map-legend', '#map-legend-blue', '#map-legend-red']) nodes.set(selector, makeNode());
const document = {querySelector: (selector) => nodes.get(selector)};
const sandbox = {document, console, Map, Set, URLSearchParams, fetch: () => new Promise(() => {})};
const source = process.env.DRAFTLAB_APP + `\nglobalThis.testApi = {S, analyze, renderMapEvents, setupMapMarkInteractions, stateKey};`;
vm.createContext(sandbox);
vm.runInContext(source, sandbox);
const {S, analyze, renderMapEvents, setupMapMarkInteractions, stateKey} = sandbox.testApi;
S.actions = Array.from({length: 20}, () => 'champ');
S.analysis = {step: 20, mapEvents: {available: true, complete: true, map_locations_available: true, baron_events_available: true, jungle_locations_available: true, matchups: [{
  role: '<img src=x>', role_index: 1, blue_champ: null, red_champ: null,
  blue: {source: 'matchup', games: 5, kill_games: 3, lane_kills: 2, lane_deaths: 1,
    lane_kills_per_game: 0.67, lane_deaths_per_game: 0.33, first_dragon_seconds: 480,
    first_dragon_games: 4, first_dragon_secured_games: 2, first_baron_seconds: 1500,
    first_baron_games: 4, first_baron_secured_games: 2, first_baron_p25_seconds: 1350, first_baron_p75_seconds: 1650,
    jungle_location_games: 2, jungle_kill_locations: [{x: 40, y: 60, count: 2, victim_role: 2}, {x: 50, y: 50, count: 1, victim_role: 0}],
    first_jungle_laner_kill_seconds: 500, jungle_laner_kill_games: 2,
    map_locations: [{x: 25, y: 75, count: 3}, {x: 0, y: 100, count: 1},
      {x: 100, y: 0, count: 1}, {x: -1, y: 50, count: 99}], location_games: 4, location_kills: 5},
  red: {source: 'champion_role', games: 8, location_games: 3, location_kills: 6,
    map_locations: [{x: 50, y: 50, count: 4}, {x: 52, y: 51, count: 2}]},
}]}};
S.analysisKey = stateKey();
nodes.get('#map-role').value = '1';
nodes.get('#map-view').value = 'estimate';
renderMapEvents();
const section = nodes.get('#map-events');
const list = nodes.get('#map-event-matchups');
assert.equal(section.classList.contains('hidden'), false);
assert.match(list.innerHTML, /&lt;img src=x&gt;/);
assert.doesNotMatch(list.innerHTML, /<img src=x>/);
assert.match(list.innerHTML, /Direct lane kills \/ deaths/);
assert.match(list.innerHTML, /First elemental dragon/);
assert.match(list.innerHTML, /First Baron/);
assert.match(nodes.get('#map-objectives').innerHTML, /25:00/);
assert.match(nodes.get('#map-objectives').innerHTML, /middle 50% 22:30–27:30/);
assert.match(nodes.get('#map-objectives').innerHTML, /No timed observations/);
assert.match(nodes.get('#map-objectives').innerHTML, /not a validated future prediction/);
assert.doesNotMatch(nodes.get('#map-objectives').innerHTML, /<img src=x>/);
assert.match(list.innerHTML, /success probability unavailable/);
const map = nodes.get('#map-kill-points');
const mapView = nodes.get('#map-view');
const mapPanel = nodes.get('#map-event-map-panel');
const details = nodes.get('#map-mark-details');
const marks = nodes.get('#map-mark-list');
assert.match(map.innerHTML, /<g class="map-hotspot blue map-mark"/);
assert.match(map.innerHTML, /<g class="map-hotspot red map-mark"/);
assert.match(map.innerHTML, /cx="300" cy="300"/,
  'estimated regions group observed 500-unit bins and invert the map y-axis');
assert.match(map.innerHTML, /aria-label="Kill hotspot in /);
assert.match(nodes.get('#map-location-note').innerHTML, /title="Blue: 5 kills with positions in 4 games/);
assert.match(nodes.get('#map-location-note').innerHTML, /title="Red: 6 kills with positions in 3 games/);
assert.equal([...map.innerHTML.matchAll(/class="map-hotspot blue map-mark"/g)].length, 3,
  'estimated mode shows at most the top three regions for each side');
assert.equal(mapPanel.classList.contains('hidden'), false);
assert.match(marks.innerHTML, /data-map-mark=/);
assert.match(marks.innerHTML, /class="map-mark-option group blue"/);
assert.match(marks.innerHTML, /Kill hotspot in/);
assert.equal(details.textContent, '');

setupMapMarkInteractions();
const markNodes = () => Object.keys(S.mapMarks).map((id) => ({
  dataset: {mapMark: id}, attributes: {}, tagName: 'g',
  closest(selector) { return selector === '[data-map-mark]' ? this : null; },
  setAttribute(name, value) { this.attributes[name] = value; },
}));
mapPanel.markers = markNodes();
const trigger = (type, target, extra = {}) => mapPanel.listeners[type]({target, relatedTarget: null,
  preventDefault() {}, ...extra});
const blueHotspot = mapPanel.markers.find((mark) => S.mapMarks[mark.dataset.mapMark].side === 'blue');
trigger('pointerover', blueHotspot);
assert.match(details.textContent, /Kill hotspot in/);
assert.match(details.textContent, /<img src=x>/,
  'details expose role text as text rather than interpreting it as markup');
assert.match(nodes.get('#map-popup').innerHTML, /exact matchup, 5 games/);
assert.match(nodes.get('#map-popup').innerHTML, /3 of 5 kills/);
trigger('click', blueHotspot);
assert.equal(S.mapMarkPinned, blueHotspot.dataset.mapMark);
assert.equal(blueHotspot.attributes['aria-pressed'], 'true');
const redHotspot = mapPanel.markers.find((mark) => S.mapMarks[mark.dataset.mapMark].side === 'red');
trigger('pointerover', redHotspot);
assert.match(details.textContent, /Kill hotspot in/);
assert.match(nodes.get('#map-popup').innerHTML, /champion history, 8 games/);
trigger('pointerout', redHotspot);
assert.match(details.textContent, /Kill hotspot in/, 'leaving a preview restores the pinned mark details');
trigger('keydown', blueHotspot, {key: 'Escape'});
assert.equal(S.mapMarkPinned, null);
assert.equal(blueHotspot.attributes['aria-pressed'], 'false');
assert.equal(details.textContent, '');
trigger('focusin', redHotspot);
assert.match(details.textContent, /Kill hotspot in/);
trigger('keydown', redHotspot, {key: 'Enter'});
assert.equal(S.mapMarkPinned, redHotspot.dataset.mapMark,
  'keyboard activation pins an SVG mark');

mapView.value = 'history';
renderMapEvents();
assert.equal(S.mapMarkPinned, null, 'changing views clears the previous mark selection');
assert.match(map.innerHTML, /class="map-mark map-group-mark historical"/);
assert.match(map.innerHTML, /translate\(250\.0 250\.0\)/,
  'historical mode maps source coordinates onto the SVG with an inverted y-axis');
const historicalPoints = Object.values(S.mapMarks).flatMap((mark) => mark.points);
assert.equal(historicalPoints.length, 5, 'invalid source coordinates are excluded');
assert.ok(historicalPoints.some((point) => point.side === 'blue'));
assert.ok(historicalPoints.some((point) => point.side === 'red'));
assert.match(marks.innerHTML, /data-map-mark=/);
assert.match(marks.innerHTML, /map-mark-option group/);
assert.match(nodes.get('#map-legend').innerHTML, /Blue/);
assert.match(nodes.get('#map-legend').innerHTML, /Red/);
mapPanel.markers = markNodes();
const blueHistory = mapPanel.markers.find((mark) => S.mapMarks[mark.dataset.mapMark].side === 'blue');
trigger('pointerover', blueHistory);
assert.match(details.textContent, /Lane kills in Top river/);
assert.ok(S.mapMarks[blueHistory.dataset.mapMark].points.some((point) => point.source === 'matchup'));
assert.equal(S.mapMarks[blueHistory.dataset.mapMark].points[0].games, 5);
trigger('click', blueHistory);
assert.equal(S.mapMarkPinned, blueHistory.dataset.mapMark);

const baseMatchup = S.analysis.mapEvents.matchups[0];
S.analysis.mapEvents.matchups.push({...baseMatchup, role: 'Alternate role', role_index: 2});
nodes.get('#map-role').value = 'all';
renderMapEvents();
const allRoleMarks = Object.values(S.mapMarks);
assert.deepEqual(new Set(allRoleMarks.map((mark) => mark.role)), new Set(['<img src=x>', 'Alternate role']));
assert.equal(allRoleMarks.flatMap((mark) => mark.points).length, 10,
  'grouped historical marks retain every location for both matchups');
assert.match(nodes.get('#map-location-note').innerHTML, /Role samples may overlap/);
mapView.value = 'gank';
renderMapEvents();
assert.equal(Object.keys(S.mapMarks).length, 2);
assert.ok(Object.values(S.mapMarks).some((mark) => mark.points.some((point) => point.victimRole === 'Alternate role')),
  'grouped gank marks preserve the selected victim-role data');
assert.match(nodes.get('#map-location-note').innerHTML, /not gank routes or attempts/);
mapPanel.markers = markNodes();
trigger('pointerover', mapPanel.markers[0]);
assert.match(details.textContent, /Early jungler kills in/);
assert.match(nodes.get('#map-popup').innerHTML, /Past games, not a forecast/);
nodes.get('#map-role').value = '2';
renderMapEvents();
assert.equal(Object.keys(S.mapMarks).length, 1, 'gank proxy role selection filters the victim role');
assert.ok(Object.values(S.mapMarks)[0].points.every((point) => point.victimRole === 'Alternate role'));
mapView.value = 'history';
nodes.get('#map-role').value = '2';
renderMapEvents();
assert.equal(S.mapMarkPinned, null, 'changing the selected role clears the previous mark selection');
assert.equal(S.mapMarks[Object.keys(S.mapMarks)[0]].role, 'Alternate role');
S.analysis.mapEvents.matchups.pop();
nodes.get('#map-role').value = '1';

mapView.value = 'estimate';
renderMapEvents();
S.analysis.mapEvents.matchups[0].blue.location_games = 2;
renderMapEvents();
assert.doesNotMatch(map.innerHTML, /class="map-hotspot blue map-mark"/,
  'sides below the three-game threshold do not get estimated markers');
assert.match(nodes.get('#map-location-note').innerHTML, /title="Blue: 5 kills with positions in 2 games \(too little data: needs 5 kills in 3 games\)"/);
assert.match(map.innerHTML, /class="map-hotspot red map-mark"/,
  'one side can have sufficient coverage while the other does not');

S.analysis.mapEvents = undefined;
renderMapEvents();
assert.match(nodes.get('#map-events-note').innerHTML, /older server/i);
assert.match(nodes.get('#map-events-note').innerHTML, /PORT=18981 \.venv\/bin\/python server\.py/);
assert.match(nodes.get('#map-events-note').innerHTML, /<a href="http:\/\/127\.0\.0\.1:18981">http:\/\/127\.0\.0\.1:18981<\/a>/);
assert.equal(map.innerHTML, '');
assert.equal(mapPanel.classList.contains('hidden'), true,
  'old API hides the decorative-only map until refreshed from a current server');
assert.equal(marks.innerHTML, '');
assert.equal(nodes.get('#map-objectives').innerHTML, '');
S.analysis.mapEvents = {available: true, complete: true, map_locations_available: false, matchups: [{
  role: 'Top', role_index: 0, blue: {source: 'none'}, red: {source: 'none'},
}]};
renderMapEvents();
assert.match(nodes.get('#map-location-note').textContent, /rebuild/i);
assert.match(nodes.get('#map-objectives').innerHTML, /Rebuild map cache and restart server/);
assert.equal(mapPanel.classList.contains('hidden'), false,
  'missing-location guidance remains visible in the panel');
assert.equal(nodes.get('#map-event-svg').classList.contains('hidden'), true,
  'an empty decorative minimap is hidden when location data is unavailable');
S.analysis.mapEvents = {available: true, complete: true, map_locations_available: true, matchups: [{
  role: 'Top', role_index: 0, blue: {map_locations: [{x: 25, y: 75, count: 1}], location_games: 1},
  red: {map_locations: [], location_games: 0},
}]};
S.analysisKey = stateKey();
mapView.value = 'history';
renderMapEvents();
assert.notEqual(map.innerHTML, '', 'the map is restored when matching current API data arrives');
assert.equal(nodes.get('#map-event-svg').classList.contains('hidden'), false);
S.actions[0] = 'changed-champion';
analyze();
assert.equal(section.classList.contains('hidden'), true);
assert.equal(map.innerHTML, '', 'stale map markers are removed before the next API request completes');
assert.equal(marks.innerHTML, '', 'stale selectable marks are removed with map markers');
assert.equal(details.textContent, '');
"""
    result = subprocess.run(
        [shutil.which("node"), "-e", harness],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "DRAFTLAB_APP": app},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr