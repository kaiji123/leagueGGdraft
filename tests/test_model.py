import json

from draftlab import model


def build_model(monkeypatch, tmp_path):
    monkeypatch.setattr(model, "WEIGHTS_FILE", tmp_path / "weights.json")
    return model.DraftModel({"champions": [], "games": []})


def test_generic_policy_defaults_when_local_weights_are_missing(monkeypatch, tmp_path):
    draft_model = build_model(monkeypatch, tmp_path)

    assert draft_model.w_pick == {key: 1.0 for key in model.W_PICK}
    assert draft_model.w_ban == {key: 1.0 for key in model.W_BAN}


def test_locally_tuned_policy_weights_are_loaded(monkeypatch, tmp_path):
    weights_file = tmp_path / "weights.json"
    weights_file.write_text(json.dumps({"w_pick": {"role": 2.5}, "w_ban": {"need": 0.5}}))
    monkeypatch.setattr(model, "WEIGHTS_FILE", weights_file)

    draft_model = model.DraftModel({"champions": [], "games": []})

    assert draft_model.w_pick["role"] == 2.5
    assert draft_model.w_ban["need"] == 0.5
    assert draft_model.w_pick["meta"] == 1.0
    assert draft_model.w_ban["meta"] == 1.0