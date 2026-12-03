import pickle

import numpy as np

from draftlab import methods


class Baseline:
    def win_prob(self, blue, red):
        return 0.5


def test_missing_draft_model_keeps_baseline_available(monkeypatch, tmp_path):
    monkeypatch.setattr(methods, "MODELS_DIR", tmp_path)

    loaded, status = methods.load_methods(Baseline())

    assert loaded["stats"].win_prob([], []) == 0.5
    assert status["draftlr"]["available"] is False
    assert "train_models.py" in status["draftlr"]["reason"]


def test_draft_model_artifact_loads_through_linear_predictor(monkeypatch, tmp_path):
    monkeypatch.setattr(methods, "MODELS_DIR", tmp_path)
    artifact = {"champs": ["a", "b"], "w": np.array([0.3, -0.2]), "b": 0.1, "cov": None}
    (tmp_path / "draftlr.pkl").write_bytes(pickle.dumps(artifact))

    loaded, status = methods.load_methods(Baseline())

    assert status["draftlr"]["available"] is True
    assert loaded["draftlr"].win_prob(["a"], ["b"]) > 0.5