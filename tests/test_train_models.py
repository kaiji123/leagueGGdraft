from datetime import date, timedelta

import numpy as np

from draftlab.methods import ChampIndex, LinearMethod, linear_features
from draftlab.model import DRAFT_ORDER
from pipeline.train_models import (
    chronological_split,
    evaluate_prefixes,
    fit_logistic,
    predict_linear,
    recency_sample_weights,
    rows,
)


def game(day, winner="blue"):
    actions = [
        {"type": kind, "side": side, "champ": f"champ-{i}"}
        for i, (kind, side) in enumerate(DRAFT_ORDER)
    ]
    return {"date": day, "winner": winner, "actions": actions}


def test_chronological_split_sorts_before_partitioning():
    games = [game((date(2024, 1, 1) + timedelta(days=i)).isoformat()) for i in reversed(range(10))]

    train, validation, test = chronological_split(games)

    assert [g["date"] for g in train] == [f"2024-01-{i:02d}" for i in range(1, 7)]
    assert validation[0]["date"] == "2024-01-07"
    assert test[0]["date"] == "2024-01-09"
    assert test[-1]["date"] == "2024-01-10"


def test_recency_weights_are_grouped_by_game_and_normalized():
    games = [game("2020-12-31"), game("2021-12-31")]

    weights = recency_sample_weights(games, (2, 4), half_life_days=365)

    assert len(weights) == 4
    assert np.isclose(weights[:2].sum() / weights[2:].sum(), 0.5)
    assert np.isclose(weights.sum(), len(games))


def test_sample_weights_change_logistic_fit_and_linear_inference_matches():
    X = np.zeros((3, 2))
    y = np.array([0.0, 0.0, 1.0])
    _, unweighted_bias, _ = fit_logistic(X, y, l2=1)
    w, weighted_bias, _ = fit_logistic(X, y, l2=1, sample_weight=np.array([100.0, 1.0, 1.0]))
    assert weighted_bias < unweighted_bias

    art = {"champs": ["a", "b"], "w": w, "b": weighted_bias, "cov": None}
    method = LinearMethod("draftlr", art)
    idx = ChampIndex(art["champs"])
    X_eval = np.stack([linear_features(np, idx, ["a"], ["b"]), linear_features(np, idx, [], [])])
    expected = predict_linear(w, weighted_bias, None, X_eval)
    actual = [method.win_prob(["a"], ["b"]), method.win_prob([], [])]
    assert np.allclose(actual, expected)


def test_prefix_evaluation_reports_each_stage_and_aggregate():
    games = [game("2024-01-01", "blue"), game("2024-01-02", "red")]
    training_rows = rows(games, prefixes=(2, 4, 6, 8, 10))

    scores = evaluate_prefixes(lambda samples: [0.75] * len(samples), games)

    assert len(training_rows) == 10
    assert set(scores["by_prefix"]) == {"2", "4", "6", "8"}
    assert scores["log_loss"] == scores["by_prefix"]["2"]["log_loss"]