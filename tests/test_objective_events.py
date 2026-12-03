import io
import json

import pytest

from draftlab.map_events import analyze_map_events
from draftlab.model import DRAFT_ORDER
from pipeline.extract_map_events import build_map_cache, parse_map_events, read_map_events


def objective(event_id, kind, actor="blue-p1", seconds=1200, game_id="g1"):
    state = {"id": game_id, "clock": {"currentSeconds": seconds}}
    return {"id": event_id, "type": kind, "actor": {"id": actor},
            "seriesStateDelta": {"games": [{"id": game_id}]},
            "seriesState": {"games": [state]}}


def game_and_rosters():
    game = {"game_id": "g1", "valid": True, "actions": [{}] * 20,
            "blue": {"id": "blue-team"}, "red": {"id": "red-team"},
            "roles": {side: [f"{side}{i}" for i in range(5)] for side in ("blue", "red")}}
    rosters = [{"title": "lol", "game_id": "g1", "team_id": f"{side}-team",
                "player_id": f"{side}-p{role}", "character_id": champion,
                "participation_status": "active"}
               for side in ("blue", "red") for role, champion in enumerate(game["roles"][side])]
    return game, rosters


def draft():
    roles = {side: {f"{side}{i}": i for i in range(5)} for side in ("blue", "red")}
    indexes = {"blue": 0, "red": 0}
    actions = []
    for index, (kind, side) in enumerate(DRAFT_ORDER):
        if kind == "pick":
            actions.append(f"{side}{indexes[side]}")
            indexes[side] += 1
        else:
            actions.append(f"ban{index}")
    return actions, roles


def test_parser_exact_objective_types_deduplication_reversal_and_clock():
    baron = objective("b1", "player-completed-slayBaron", seconds="1250.5")
    reverted = objective("undo", "player-!completed-slayBaron")
    reverted["revertedEventId"] = "b1"
    events = [baron, baron, reverted,
              objective("b2", "player-completed-slayBaron", "red-p1", 1400),
              objective("b3", "player-completed-slayBaron", seconds=None),
              objective("b4", "player-killed-STierNPC", seconds=1000),
              objective("b5", "player-completed-slayBaronBuff", seconds=1001),
              objective("d1", "player-completed-slayMountainDrake", seconds=500),
              objective("d2", "player-completed-slayDragon", seconds=600),
              objective("d3", "player-completed-slayElderDragon", seconds=700)]
    parsed = parse_map_events([{"events": events}])["g1"]

    assert parsed["barons"] == [{"actor_id": "red-p1", "seconds": 1400},
                                 {"actor_id": "blue-p1", "seconds": None}]
    assert parsed["dragons"] == [{"actor_id": "blue-p1", "seconds": 500},
                                  {"actor_id": "blue-p1", "seconds": 600}]


@pytest.mark.parametrize("name", ["Cloud", "Infernal", "Mountain", "Ocean", "Hextech", "Chemtech"])
def test_recognizes_each_elemental_drake(name):
    events = parse_map_events([{"events": [objective("1", f"player-completed-slay{name}Drake")]}])
    assert len(events["g1"]["dragons"]) == 1


def test_reader_includes_drakes_barons_and_generic_reversals(monkeypatch):
    baron = objective("b1", "player-completed-slayBaron")
    undo = objective("undo", "player-!completed-something")
    undo["revertedEventId"] = "b1"
    drake = objective("d1", "player-completed-slayOceanDrake", seconds=600)
    payload = b"\n".join(json.dumps({"events": [row]}).encode() for row in (baron, undo, drake))
    monkeypatch.setattr("pipeline.extract_map_events.open_zst", lambda path: io.BytesIO(payload))

    events = read_map_events("unused")["g1"]
    assert events["barons"] == []
    assert events["dragons"] == [{"actor_id": "blue-p1", "seconds": 600}]


def test_reversal_is_scoped_to_game_and_ambiguous_gameless_reversal_is_ignored():
    first = objective("same", "player-completed-slayBaron", game_id="g1")
    second = objective("same", "player-completed-slayBaron", game_id="g2")
    ambiguous = {"type": "player-!completed-slayBaron", "revertedEventId": "same"}
    undo_first = objective("undo", "player-!completed-slayBaron", game_id="g1")
    undo_first["revertedEventId"] = "same"
    events = parse_map_events([{"events": [first, second, ambiguous, undo_first]}])
    assert "g1" not in events
    assert events["g2"]["barons"] == [{"actor_id": "blue-p1", "seconds": 1200}]
    events = parse_map_events([{"events": [first, ambiguous]}])
    assert events == {}


def test_cache_first_timed_objective_and_unknown_owner():
    game, rosters = game_and_rosters()
    events = {"g1": {"barons": [
        {"actor_id": "red-p1", "seconds": 1500},
        {"actor_id": "unknown", "seconds": 1300},
        {"actor_id": "blue-p1", "seconds": None},
        {"actor_id": "blue-p1", "seconds": -1},
        {"actor_id": "blue-p1", "seconds": True},
        {"actor_id": "blue-p1", "seconds": float("nan")},
    ], "dragons": [{"actor_id": "red-p1", "seconds": 500}]}}
    cache = build_map_cache([game], rosters, events)
    assert cache["version"] == 4
    assert len(cache["matchups"]) == 5
    for row in cache["matchups"]:
        assert row["first_baron_seconds"] == 1300
        assert row["first_baron_side"] is None
        assert row["first_dragon_seconds"] == 500
        assert row["first_dragon_side"] == "red"


def test_summary_exact_fallback_percentiles_sample_counts_and_invalid_values():
    actions, roles = draft()
    rows = [{"game_id": str(i), "role": 0, "blue": "blue0", "red": "red0",
             "first_baron_seconds": time, "first_baron_side": side}
            for i, (time, side) in enumerate([(1200, "blue"), (1400, "red"), (1600, None), (1800, "blue")])]
    rows.extend([
        {"game_id": "other", "role": 0, "blue": "blue0", "red": "red1",
         "first_baron_seconds": 2000, "first_baron_side": "red"},
        *[{"game_id": f"invalid-{i}", "role": 0, "blue": "blue0", "red": "red1",
           "first_baron_seconds": value, "first_baron_side": "blue"}
          for i, value in enumerate((True, -1, float("nan"), float("inf"), "1400", None))],
    ])
    cache = {"version": 3, "matchups": rows}
    exact = analyze_map_events(cache, actions, roles, min_exact_games=4)
    blue, red = exact["matchups"][0]["blue"], exact["matchups"][0]["red"]
    assert exact["baron_events_available"] is True
    assert blue["source"] == red["source"] == "matchup"
    assert blue["first_baron_games"] == red["first_baron_games"] == 4
    assert blue["first_baron_secured_games"] == 2
    assert red["first_baron_secured_games"] == 1
    assert (blue["first_baron_seconds"], blue["first_baron_p25_seconds"],
            blue["first_baron_p75_seconds"]) == (1500, 1350, 1650)
    fallback = analyze_map_events(cache, actions, roles, min_exact_games=5)["matchups"][0]["blue"]
    assert fallback["source"] == "champion_role"
    assert fallback["games"] == 11
    assert fallback["first_baron_games"] == 5
    assert fallback["first_baron_seconds"] == 1600


def test_old_cache_empty_and_single_sample_behave_explicitly():
    actions, roles = draft()
    row = {"game_id": "g1", "role": 0, "blue": "blue0", "red": "red0"}
    result = analyze_map_events({"version": 2, "matchups": [row]}, actions, roles)
    blue = result["matchups"][0]["blue"]
    assert result["baron_events_available"] is False
    assert blue["first_baron_games"] == blue["first_baron_secured_games"] == 0
    assert blue["first_baron_seconds"] is blue["first_baron_p25_seconds"] is blue["first_baron_p75_seconds"] is None
    empty = result["matchups"][1]["blue"]
    assert empty["source"] == "none" and empty["first_baron_games"] == 0
    single = analyze_map_events({"version": 3, "matchups": [{**row, "first_baron_seconds": 1200}]}, actions, roles)
    blue = single["matchups"][0]["blue"]
    assert blue["first_baron_games"] == 1 and blue["first_baron_secured_games"] == 0
    assert blue["first_baron_seconds"] == blue["first_baron_p25_seconds"] == blue["first_baron_p75_seconds"] == 1200


def jungle_kill(event_id, actor, victim, seconds=100, position=None):
    event = objective(event_id, "player-killed-player", actor, seconds)
    event["target"] = {"id": victim}
    if position is not None:
        event["seriesState"]["games"][0]["teams"] = [
            {"players": [{"id": victim, "position": position}]}
        ]
    return event


def test_early_jungle_kill_locations_reuse_parser_deduplication_and_reversals():
    game, rosters = game_and_rosters()
    valid = jungle_kill("b1", "blue-p1", "red-p0", 100, {"x": 100, "y": 600})
    undo = objective("undo", "player-!killed-player")
    undo["revertedEventId"] = "remove"
    events = [valid, valid,
              jungle_kill("b2", "blue-p1", "red-p0", 899, {"x": 200, "y": 700}),
              jungle_kill("b3", "blue-p1", "red-p2", 200, {"x": 200, "y": 700}),
              jungle_kill("r1", "red-p1", "blue-p4", 0, {"x": 15000, "y": 0}),
              jungle_kill("remove", "blue-p1", "red-p3", 100, {"x": 0, "y": 0}), undo,
              jungle_kill("late", "blue-p1", "red-p3", 900, {"x": 0, "y": 0}),
              jungle_kill("untimed", "blue-p1", "red-p3", None, {"x": 0, "y": 0}),
              jungle_kill("invalid-clock", "blue-p1", "red-p3", True, {"x": 0, "y": 0}),
              jungle_kill("invalid-position", "blue-p1", "red-p3", 100, {"x": -1, "y": 0}),
              jungle_kill("missing-position", "blue-p1", "red-p3", 100),
              jungle_kill("non-jungler", "blue-p0", "red-p3", 100, {"x": 0, "y": 0}),
              jungle_kill("jungle-victim", "blue-p1", "red-p1", 100, {"x": 0, "y": 0}),
              jungle_kill("teammate", "blue-p1", "blue-p3", 100, {"x": 0, "y": 0}),
              jungle_kill("unknown", "blue-p1", "unknown", 100, {"x": 0, "y": 0})]
    parsed = parse_map_events([{"events": events}])
    cache = build_map_cache([game], rosters, parsed)
    jungle = next(row for row in cache["matchups"] if row["role"] == 1)

    assert jungle["blue_jungle_kill_bins"] == [
        {"x": 0, "y": 1, "victim_role": 0, "count": 2},
        {"x": 0, "y": 1, "victim_role": 2, "count": 1},
    ]
    assert jungle["red_jungle_kill_bins"] == [{"x": 29, "y": 0, "victim_role": 4, "count": 1}]
    assert all("blue_jungle_kill_bins" not in row and "red_jungle_kill_bins" not in row
               for row in cache["matchups"] if row["role"] != 1)
    assert jungle["blue_jungle_laner_kill_seconds"] == 100
    actions, roles = draft()
    result = analyze_map_events(cache, actions, roles, min_exact_games=1)
    blue, red = result["matchups"][1]["blue"], result["matchups"][1]["red"]
    assert blue["jungle_kill_locations"] == [
        {"x": 1.67, "y": 5.0, "count": 2, "victim_role": 0},
        {"x": 1.67, "y": 5.0, "count": 1, "victim_role": 2},
    ]
    assert (blue["jungle_location_games"], blue["jungle_location_kills"]) == (1, 3)
    assert red["jungle_kill_locations"] == [{"x": 98.33, "y": 1.67, "count": 1, "victim_role": 4}]


def test_jungle_location_summary_exact_and_side_specific_fallback():
    actions, roles = draft()
    first = {"game_id": "1", "role": 1, "blue": "blue1", "red": "red1",
             "blue_jungle_kill_bins": [{"x": 0, "y": 1, "count": 2, "victim_role": 0},
                                        {"x": 0, "y": 1, "count": 1, "victim_role": 2}],
             "red_jungle_kill_bins": [{"x": 29, "y": 0, "count": 1, "victim_role": 4}]}
    second = {"game_id": "2", "role": 1, "blue": "blue1", "red": "red1",
              "blue_jungle_kill_bins": [{"x": 0, "y": 1, "count": 1, "victim_role": 0}],
              "red_jungle_kill_bins": []}
    fallback_blue = {"game_id": "3", "role": 1, "blue": "blue1", "red": "other-red",
                     "blue_jungle_kill_bins": [{"x": 2, "y": 3, "count": 5, "victim_role": 3}]}
    fallback_red = {"game_id": "4", "role": 1, "blue": "other-blue", "red": "red1",
                    "red_jungle_kill_bins": [{"x": 4, "y": 5, "count": 2, "victim_role": 2}]}
    malformed = {"game_id": "5", "role": 1, "blue": "blue1", "red": "other-red",
                 "blue_jungle_kill_bins": [None, {"x": True, "y": 1, "count": 1, "victim_role": 0},
                    {"x": 0, "y": 1, "count": -1, "victim_role": 0},
                    {"x": 0, "y": 1, "count": 1, "victim_role": 1},
                    {"x": 30, "y": 1, "count": 1, "victim_role": 0},
                    {"x": 0, "y": 1, "count": 1, "victim_role": True}]}
    # Repeated game rows count once, matching the existing matchup selection.
    cache = {"version": 4, "matchups": [first, first, second, fallback_blue, fallback_red, malformed]}
    exact = analyze_map_events(cache, actions, roles, min_exact_games=2)
    blue, red = exact["matchups"][1]["blue"], exact["matchups"][1]["red"]
    assert exact["jungle_locations_available"] is True
    assert blue["source"] == red["source"] == "matchup"
    assert blue["jungle_kill_locations"] == [
        {"x": 1.67, "y": 5.0, "count": 3, "victim_role": 0},
        {"x": 1.67, "y": 5.0, "count": 1, "victim_role": 2},
    ]
    assert (blue["jungle_location_games"], blue["jungle_location_kills"]) == (2, 4)
    assert red["jungle_kill_locations"] == [{"x": 98.33, "y": 1.67, "count": 1, "victim_role": 4}]
    assert (red["jungle_location_games"], red["jungle_location_kills"]) == (1, 1)
    fallback = analyze_map_events(cache, actions, roles, min_exact_games=3)["matchups"][1]
    assert fallback["blue"]["source"] == fallback["red"]["source"] == "champion_role"
    assert (fallback["blue"]["jungle_location_games"], fallback["blue"]["jungle_location_kills"]) == (3, 9)
    assert (fallback["red"]["jungle_location_games"], fallback["red"]["jungle_location_kills"]) == (2, 3)
    assert fallback["blue"]["jungle_kill_locations"][0] == {"x": 8.33, "y": 11.67, "count": 5, "victim_role": 3}


def test_jungle_locations_old_cache_missing_cache_and_non_jungle_rows():
    actions, roles = draft()
    row = {"game_id": "1", "role": 1, "blue": "blue1", "red": "red1"}
    result = analyze_map_events({"version": 3, "matchups": [row]}, actions, roles)
    assert result["jungle_locations_available"] is False
    for side in ("blue", "red"):
        summary = result["matchups"][1][side]
        assert summary["jungle_kill_locations"] == []
        assert summary["jungle_location_games"] == summary["jungle_location_kills"] == 0
        assert result["matchups"][0][side]["jungle_kill_locations"] == []
    assert analyze_map_events(None, actions, roles)["jungle_locations_available"] is False
    assert analyze_map_events({"version": True, "matchups": []}, actions, roles)["jungle_locations_available"] is False