from copy import deepcopy

from draftlab.model import DRAFT_ORDER
from draftlab.items import analyze_item_timings
from pipeline.extract_items import build_item_cache, parse_item_events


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
    rows = []
    for side in ("blue", "red"):
        team = g[side]["id"]
        for role, champ in enumerate(g["roles"][side]):
            rows.append({
                "title": "lol", "game_id": g["game_id"], "team_id": team,
                "player_id": f"{side}-p{role}", "character_id": champ,
                "participation_status": "active",
            })
    return rows


def purchase(event_id, player_id, item_id, item_name, seconds, game_id="g1"):
    state_games = [{"id": game_id}]
    if seconds is not None:
        state_games[0]["clock"] = {"currentSeconds": seconds}
    return {
        "id": event_id,
        "type": "player-purchased-item",
        "actor": {"id": player_id},
        "target": {"state": {"id": item_id, "name": item_name}},
        "seriesStateDelta": {"games": [{"id": game_id}]},
        "seriesState": {"games": state_games},
    }


def reversal(event_id, original_id, game_id="g1"):
    return {
        "id": event_id,
        "type": "player-!purchased-item",
        "revertedEventId": original_id,
        "seriesStateDelta": {"games": [{"id": game_id}]},
        "seriesState": {"games": [{"id": game_id}]},
    }


def complete_actions():
    picks = {"blue": [f"b{i}" for i in range(5)], "red": [f"r{i}" for i in range(5)]}
    offsets = {"blue": 0, "red": 0}
    actions = []
    roles = {side: {champ: i for i, champ in enumerate(picks[side])} for side in picks}
    for index, (kind, side) in enumerate(DRAFT_ORDER):
        if kind == "pick":
            actions.append(picks[side][offsets[side]])
            offsets[side] += 1
        else:
            actions.append(f"ban-{index}")
    return actions, roles


def test_purchase_parser_removes_reversals_and_skips_missing_clocks():
    events = [
        purchase("e1", "blue-p0", "item-a", "Item A", 300),
        purchase("e2", "blue-p0", "item-b", "Item B", 400),
        reversal("undo-e2", "e2"),
        purchase("e3", "blue-p0", "item-c", "Item C", None),
    ]

    parsed = parse_item_events([{"events": events}])

    assert parsed == {"g1": [{
        "event_id": "e1", "player_id": "blue-p0", "item_id": "item-a",
        "item_name": "Item A", "seconds": 300,
    }]}


def test_cache_attributes_items_to_role_matchup_and_keeps_earliest_repeat():
    g = game()
    events = parse_item_events([{"events": [
        purchase("e1", "blue-p2", "item-a", "Item A", 310),
        purchase("e2", "blue-p2", "item-a", "Item A", 285),
        purchase("e3", "red-p2", "item-b", "Item B", 330),
    ]}])

    cache = build_item_cache([g], roster_rows(g), events)
    matchup = next(row for row in cache["matchups"] if row["role"] == 2)

    assert matchup["blue"] == "b2"
    assert matchup["red"] == "r2"
    assert matchup["blue_items"] == [{"id": "item-a", "name": "Item A", "seconds": 285}]
    assert matchup["red_items"] == [{"id": "item-b", "name": "Item B", "seconds": 330}]


def test_ambiguous_character_roster_is_not_guessed():
    g = game()
    rows = roster_rows(g)
    ambiguous = deepcopy(rows[0])
    ambiguous["player_id"] = "second-player-for-same-champion"
    rows.append(ambiguous)

    cache = build_item_cache([g], rows, {})

    assert not any(row["role"] == 0 for row in cache["matchups"])


def test_exact_matchup_falls_back_to_champion_role_when_sparse():
    actions, roles = complete_actions()
    matchups = [
        {"game_id": f"exact-{i}", "role": 0, "blue": "b0", "red": "r0",
         "blue_items": [{"id": "item-a", "name": "Item A", "seconds": 600}], "red_items": []}
        for i in range(2)
    ]
    matchups.append({
        "game_id": "other-lane-opponent", "role": 0, "blue": "b0", "red": "r1",
        "blue_items": [{"id": "item-b", "name": "Item B", "seconds": 720}], "red_items": [],
    })
    cache = {"matchups": matchups}

    sparse = analyze_item_timings(cache, actions, roles, min_exact_games=3)
    sufficient = analyze_item_timings(cache, actions, roles, min_exact_games=2)

    assert sparse["matchups"][0]["blue"]["source"] == "champion_role"
    assert sparse["matchups"][0]["blue"]["games"] == 3
    assert sufficient["matchups"][0]["blue"]["source"] == "matchup"
    assert sufficient["matchups"][0]["blue"]["items"][0]["median_seconds"] == 600


def test_missing_cache_is_reported_and_partial_draft_has_no_matchups():
    actions, roles = complete_actions()

    missing = analyze_item_timings(None, actions, roles)
    partial = analyze_item_timings({"matchups": []}, actions[:19], roles)

    assert missing["available"] is False
    assert "extract_items.py" in missing["message"]
    assert partial["complete"] is False
    assert partial["matchups"] == []