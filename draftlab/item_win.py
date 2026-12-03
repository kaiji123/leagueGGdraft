"""Standard-library inference for historical item-purchase outcome associations."""
from __future__ import annotations

import json
import math
from pathlib import Path


MIN_SUPPORT = 10


def support_key(champion: str, role: int, item_id: str) -> str:
    return json.dumps([champion, role, item_id], separators=(",", ":"))


def item_features(side: str, role: int, champion: str, opponent: str,
                  item_id: str, seconds: float, include_timing: bool = True) -> dict:
    features = {
        f"side={side}": 1.0,
        f"role={role}": 1.0,
        f"champion={champion}": 1.0,
        f"opponent={opponent}": 1.0,
        f"item={item_id}": 1.0,
        f"champion_role_item={support_key(champion, role, item_id)}": 1.0,
    }
    if include_timing:
        clock = seconds / 1200.0
        features["clock"] = clock
        features[f"item_clock={item_id}"] = clock
    return features


def load_item_model(path: Path) -> dict | None:
    try:
        model = json.loads(path.read_text(encoding="utf-8"))
        if (model.get("version") != 1 or not isinstance(model.get("coefficients"), dict)
                or not isinstance(model.get("support"), dict) or not isinstance(model.get("metrics"), dict)
                or isinstance(model.get("intercept"), bool) or not isinstance(model.get("intercept"), (int, float))
                or not math.isfinite(model["intercept"])
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                       for v in model["coefficients"].values())
                or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in model["support"].values())):
            return None
        return model
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def predict_item_win(model: dict | None, side: str, role: int, champion: str | None,
                     opponent: str | None, item_id: str, seconds: float) -> float | None:
    if not model or not champion or not opponent:
        return None
    if model["support"].get(support_key(champion, role, item_id), 0) < MIN_SUPPORT:
        return None
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        return None
    features = item_features(side, role, champion, opponent, item_id, seconds)
    score = float(model["intercept"]) + sum(float(model["coefficients"].get(k, 0)) * v for k, v in features.items())
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, score))))