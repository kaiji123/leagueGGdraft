import json
import math
from datetime import date, timedelta

import pytest
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from draftlab.item_win import item_features, load_item_model, predict_item_win, support_key
from draftlab.items import analyze_item_timings
from pipeline.train_item_model import build_examples, split_games
from pipeline.train_models import fit_item_and_evaluate, fit_item_deployment
from test_items import complete_actions, game


def make_dataset(n=30):
    games, matchups = [], []
    for i in range(n):
        g = game(game_id=f"game-{i}")
        g.update({"date": (date(2025, 1, 1) + timedelta(days=i)).isoformat(),
                  "series_id": f"series-{i}", "winner": "blue" if i % 2 else "red"})
        games.append(g)
        matchups.append({"game_id": g["game_id"], "role": 0, "blue": "b0", "red": "r0",
                         "blue_items": [{"id": "item", "seconds": 400 if i % 2 else 900}],
                         "red_items": [{"id": "item", "seconds": 900 if i % 2 else 400}]})
    return games, {"matchups": matchups}


def test_examples_label_deduplicate_and_weight_sides_and_exclude_missing():
    games, cache = make_dataset(2)
    cache["matchups"][0]["blue_items"].append({"id": "item", "seconds": 100})
    cache["matchups"][0]["red_items"].append({"id": "bad", "seconds": float("nan")})
    games[1]["winner"] = None
    rows = build_examples(games, cache)
    assert len(rows) == 2
    assert sum(r["weight"] for r in rows) == 1
    assert next(r for r in rows if r["side"] == "blue")["seconds"] == 100
    assert {r["side"]: r["won"] for r in rows} == {"blue": 0, "red": 1}
    games[0]["roles"]["blue"][0] = "different-champion"
    assert not build_examples(games, cache)


def test_split_keeps_games_and_series_apart_and_respects_days():
    games, cache = make_dataset()
    games[18]["series_id"] = games[19]["series_id"]
    rows = build_examples(games, cache)
    train, val, test = split_games(rows)
    sets = [{r["game_id"] for r in part} for part in (train, val, test)]
    assert not sets[0] & sets[1] and not sets[1] & sets[2] and not sets[0] & sets[2]
    assert "game-18" not in set.union(*sets) and "game-19" not in set.union(*sets)
    assert max(r["date"] for r in train) < min(r["date"] for r in val)
    assert max(r["date"] for r in val) < min(r["date"] for r in test)
    assert not {r["series_id"] for r in train} & {r["series_id"] for r in val}


def test_model_training_and_standard_library_inference_match(tmp_path):
    games, cache = make_dataset()
    rows = build_examples(games, cache)
    train, val, test = split_games(rows)
    c, loss = fit_item_and_evaluate(train, val, test, True)
    _, no_timing_loss = fit_item_and_evaluate(train, val, test, False)
    assert math.isfinite(loss) and c in (0.1, 1.0, 10.0)
    assert loss < no_timing_loss
    model = fit_item_deployment(rows, c)
    model["metrics"] = {}
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model))
    loaded = load_item_model(path)
    r = rows[0]
    vectorizer = DictVectorizer()
    x = vectorizer.fit_transform([item_features(q["side"], q["role"], q["champion"], q["opponent"],
                                               q["item_id"], q["seconds"]) for q in rows])
    sklearn_model = LogisticRegression(C=c, max_iter=500, random_state=0)
    sklearn_model.fit(x, [q["won"] for q in rows], sample_weight=[q["weight"] for q in rows])
    assert predict_item_win(loaded, r["side"], r["role"], r["champion"], r["opponent"], r["item_id"], r["seconds"]) == pytest.approx(sklearn_model.predict_proba(x)[0, 1])
    assert predict_item_win(loaded, "blue", 0, "unknown", "r0", "item", 400) is None
    assert predict_item_win(loaded, "blue", 0, "b0", None, "item", 400) is None
    assert predict_item_win(loaded, "blue", 0, "b0", "r0", "item", float("nan")) is None
    assert load_item_model(tmp_path / "absent") is None
    path.write_text('{"version": 1, "coefficients": {}, "support": {}, "metrics": {}, "intercept": "bad"}')
    assert load_item_model(path) is None
    path.write_text('{"version": 1, "coefficients": {}, "support": {"x": "bad"}, "metrics": {}, "intercept": 0}')
    assert load_item_model(path) is None


def test_item_win_rates_and_hypothetical_timing_predictions():
    games, cache = make_dataset(3)
    games[1]["winner"] = None
    games[2]["roles"]["blue"][0] = "stale"
    actions, roles = complete_actions()
    model = {"intercept": 0, "coefficients": {"clock": 1},
             "support": {support_key("b0", 0, "item"): 10}, "metrics": {}}
    result = analyze_item_timings(cache, actions, roles, min_exact_games=1,
                                  games={g["game_id"]: g for g in games}, model=model)
    item = result["matchups"][0]["blue"]["items"][0]
    assert item["games"] == 3
    assert item["outcome_games"] == 1 and item["wins"] == 0 and item["observed_win_rate"] == 0
    assert item["ml_win_probability"] == pytest.approx(1 / (1 + math.exp(-item["median_seconds"] / 1200)))
    assert result["model"]["available"] is True
    missing = analyze_item_timings(cache, actions, roles)
    assert missing["matchups"][0]["blue"]["items"][0]["observed_win_rate"] is None
    assert not missing["model"]["available"]
    assert analyze_item_timings(cache, actions[:-1], roles, model=model)["matchups"] == []