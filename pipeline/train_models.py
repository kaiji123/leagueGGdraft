#!/usr/bin/env python3
"""Train and compare every win-prediction method, then refit them on all games for the app.

    .venv/bin/python pipeline/train_models.py

Protocol (same for every method):
  * games sorted by date; the newest 20% is the TEST set, never used for choices;
  * the last 20% of the remaining games is VALIDATION, used to pick hyperparameters;
  * metrics.json reports complete-draft and 2/4/6/8-pick test metrics next to a side-only baseline;
  * the final artifacts are refit on every game with the chosen hyperparameters.

Partial drafts: tree, GNN and prefix-logistic training see each game cut after 2, 4, 6 and 8
picks (same label). The classic linear and Bayesian methods remain complete-draft benchmarks.

Outputs go to cache/models/ (derived from licensed data: never commit).
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from draftlab.methods import (  # noqa: E402
    MODELS_DIR, ChampIndex, LinearMethod, build_gnn, gnn_slots, linear_features, perspective_features,
)
from draftlab.model import DRAFT_ORDER, DraftModel  # noqa: E402
from draftlab.item_win import item_features, support_key  # noqa: E402

PICK_STEPS = [i for i, (k, _) in enumerate(DRAFT_ORDER) if k == "pick"]
PARTIAL_PREFIXES = (2, 4, 6, 8)
TRAIN_PREFIXES = (*PARTIAL_PREFIXES, 10)


def item_training_features(rows, timing):
    return [item_features(r["side"], r["role"], r["champion"], r["opponent"],
                          r["item_id"], r["seconds"], timing) for r in rows]


def fit_item_and_evaluate(train, validation, test, timing):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss

    vectorizer = DictVectorizer()
    x_train = vectorizer.fit_transform(item_training_features(train, timing))
    x_val = vectorizer.transform(item_training_features(validation, timing))
    x_test = vectorizer.transform(item_training_features(test, timing))
    def values(rows):
        return np.array([r["won"] for r in rows]), np.array([r["weight"] for r in rows])
    y_train, w_train = values(train)
    y_val, w_val = values(validation)
    y_test, w_test = values(test)
    candidates = []
    for c in (0.1, 1.0, 10.0):
        model = LogisticRegression(C=c, max_iter=500, random_state=0)
        model.fit(x_train, y_train, sample_weight=w_train)
        loss = log_loss(y_val, model.predict_proba(x_val)[:, 1], sample_weight=w_val, labels=[0, 1])
        candidates.append((loss, c, model))
    _, c, model = min(candidates, key=lambda x: x[0])
    test_loss = log_loss(y_test, model.predict_proba(x_test)[:, 1], sample_weight=w_test, labels=[0, 1])
    return c, float(test_loss)


def fit_item_deployment(rows, c):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    vectorizer = DictVectorizer()
    x = vectorizer.fit_transform(item_training_features(rows, True))
    model = LogisticRegression(C=c, max_iter=500, random_state=0)
    model.fit(x, [r["won"] for r in rows], sample_weight=[r["weight"] for r in rows])
    support = Counter()
    for key in {(r["game_id"], support_key(r["champion"], r["role"], r["item_id"])) for r in rows}:
        support[key[1]] += 1
    return {"version": 1, "intercept": float(model.intercept_[0]),
            "coefficients": dict(zip(vectorizer.get_feature_names_out(), model.coef_[0].tolist())),
            "support": dict(support)}


def load():
    data = json.loads((ROOT / "cache" / "drafts.json").read_text(encoding="utf-8"))
    games = [g for g in data["games"] if g["valid"] and g["winner"] and len(g["actions"]) == 20]
    games = [g for g in games if [a["side"] for a in g["actions"]] == [s for _, s in DRAFT_ORDER]]
    return data["champions"], sorted(games, key=lambda g: g["date"])


def chronological_split(games):
    """Sort by date, keep the newest 20% for test, then hold out 20% of dev for validation."""
    games = sorted(games, key=lambda g: g["date"])
    cut = int(len(games) * 0.8)
    dev, test = games[:cut], games[cut:]
    vcut = int(len(dev) * 0.8)
    return dev[:vcut], dev[vcut:], test


def picks_after(g, n_picks: int):
    """Blue and red picks after the first n_picks picks of the draft."""
    blue, red = [], []
    for i in PICK_STEPS[:n_picks]:
        a = g["actions"][i]
        (blue if a["side"] == "blue" else red).append(a["champ"])
    return blue, red


def rows(games, prefixes=(10,)):
    out = []
    for g in games:
        y = 1.0 if g["winner"] == "blue" else 0.0
        for k in prefixes:
            b, r = picks_after(g, k)
            out.append((b, r, y))
    return out


def metrics(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    acc = float(np.mean((p > 0.5) == (y == 1)))
    brier = float(np.mean((p - y) ** 2))
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y, p))
    except Exception:
        auc = float("nan")
    return {"log_loss": ll, "accuracy": acc, "brier": brier, "auc": auc}


def evaluate_prefixes(predict, games, prefixes=PARTIAL_PREFIXES):
    """Return aggregate and per-prefix metrics for a batched predictor over games."""
    probabilities, labels, by_prefix = [], [], {}
    for prefix in prefixes:
        samples = rows(games, (prefix,))
        y = [target for _, _, target in samples]
        p = np.asarray(predict(samples), dtype=float)
        if len(p) != len(y):
            raise ValueError(f"predictor returned {len(p)} values for {len(y)} games")
        probabilities.extend(p.tolist())
        labels.extend(y)
        by_prefix[str(prefix)] = metrics(p, y)
    return {**metrics(probabilities, labels), "by_prefix": by_prefix}


# ----------------------------------------------------------------------------- linear / Bayesian
def fit_logistic(X, y, l2: float, iters: int = 50, sample_weight=None):
    """Newton's method for L2-regularised logistic regression with an unpenalised intercept.

    With a Gaussian prior N(0, 1/l2) on the weights this is the Bayesian MAP estimate, and the
    inverse Hessian at the optimum is the Laplace approximation of the posterior covariance.
    """
    Xb = np.hstack([X, np.ones((len(X), 1))])
    d = Xb.shape[1]
    sample_weight = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
    if sample_weight.shape != (len(y),) or np.any(sample_weight < 0) or not np.isfinite(sample_weight).all():
        raise ValueError("sample_weight must be a finite, non-negative value for every row")
    if sample_weight.sum() <= 0:
        raise ValueError("sample_weight must have a positive sum")
    reg = np.full(d, l2)
    reg[-1] = 1e-4
    w = np.zeros(d)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Xb @ w)))
        grad = Xb.T @ (sample_weight * (p - y)) + reg * w
        H = (Xb * (sample_weight * p * (1 - p))[:, None]).T @ Xb + np.diag(reg)
        step = np.linalg.solve(H, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    p = 1 / (1 + np.exp(-(Xb @ w)))
    H = (Xb * (sample_weight * p * (1 - p))[:, None]).T @ Xb + np.diag(reg)
    return w[:-1], float(w[-1]), np.linalg.inv(H)


def recency_sample_weights(games, prefixes, half_life_days):
    """Give newer games exponentially more weight, with equal total weight per game."""
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    if not games or not prefixes:
        return np.array([], dtype=float)
    dates = [date.fromisoformat(g["date"][:10]) for g in games]
    anchor = max(dates)
    age_days = np.asarray([(anchor - day).days for day in dates], dtype=float)
    game_weights = np.power(0.5, age_days / half_life_days)
    game_weights /= game_weights.mean()
    return np.repeat(game_weights / len(prefixes), len(prefixes))


def linear_X(idx, data):
    X = np.stack([linear_features(np, idx, b, r) for b, r, _ in data])
    y = np.array([t for _, _, t in data])
    return X, y


def predict_linear(w, b, cov, X):
    mu = X @ w + b
    if cov is None:
        return 1 / (1 + np.exp(-mu))
    Xb = np.hstack([X, np.ones((len(X), 1))])
    var = np.einsum("ij,jk,ik->i", Xb, cov, Xb)
    return 1 / (1 + np.exp(-mu / np.sqrt(1 + np.pi * var / 8)))


# ----------------------------------------------------------------------------- trees
def tree_X(idx, data):
    X, y = [], []
    for b, r, t in data:
        X.append(perspective_features(np, idx, b, r, True))
        y.append(t)
        X.append(perspective_features(np, idx, r, b, False))
        y.append(1 - t)
    return np.stack(X), np.array(y)


def predict_tree(clf, idx, data):
    X, _ = tree_X(idx, data)
    p = clf.predict_proba(X)[:, 1]
    return (p[0::2] + 1 - p[1::2]) / 2


# ----------------------------------------------------------------------------- GNN
def train_gnn(idx, train_rows, val_rows=None, epochs=None, dim=32, lr=3e-3, wd=1e-3, seed=0):
    import torch

    # xgboost and torch each ship an OpenMP runtime; a multi-threaded torch op after xgboost
    # has run deadlocks on macOS. The GNN is tiny, so one thread costs nothing.
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = build_gnn(idx.n, dim, 0.2)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    Xtr = torch.tensor([gnn_slots(idx, b, r) for b, r, _ in train_rows])
    ytr = torch.tensor([t for _, _, t in train_rows], dtype=torch.float32)
    if val_rows is not None:
        Xva = torch.tensor([gnn_slots(idx, b, r) for b, r, _ in val_rows])
        yva = torch.tensor([t for _, _, t in val_rows], dtype=torch.float32)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best = (1e9, 0, None)
    max_epochs = epochs or 120
    for ep in range(1, max_epochs + 1):
        net.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 128):
            bi = perm[i:i + 128]
            opt.zero_grad()
            loss = loss_fn(net(Xtr[bi]), ytr[bi])
            loss.backward()
            opt.step()
        if val_rows is not None:
            net.eval()
            with torch.no_grad():
                vl = float(loss_fn(net(Xva), yva))
            if vl < best[0]:
                best = (vl, ep, {k: v.clone() for k, v in net.state_dict().items()})
            elif ep - best[1] >= 15:
                break
    if val_rows is not None:
        net.load_state_dict(best[2])
        return net, best[1]
    return net, max_epochs


def predict_gnn(net, idx, data):
    import torch

    net.eval()
    with torch.no_grad():
        X = torch.tensor([gnn_slots(idx, b, r) for b, r, _ in data])
        return torch.sigmoid(net(X)).numpy()


# ----------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    champions, games = load()
    idx = ChampIndex([c["id"] for c in champions])
    tr, va, test = chronological_split(games)
    dev = tr + va
    aug = (2, 4, 6, 8, 10)
    test_rows = rows(test)
    y_test = [t for _, _, t in test_rows]
    print(f"{len(games)} games: train {len(tr)}, validation {len(va)}, test {len(test)} "
          f"({test[0]['date'][:10]} .. {test[-1]['date'][:10]})")

    results, chosen = {}, {}
    p_side = sum(g["winner"] == "blue" for g in dev) / len(dev)
    results["_baseline"] = {**metrics([p_side] * len(test), y_test), "name": "Blue-side rate only"}
    results["_baseline"]["partial"] = evaluate_prefixes(
        lambda samples: [p_side] * len(samples), test,
    )

    stats = DraftModel({"champions": champions, "games": dev})
    results["stats"] = metrics([stats.win_prob(b, r) for b, r, _ in test_rows], y_test)
    results["stats"]["partial"] = evaluate_prefixes(
        lambda samples: [stats.win_prob(b, r) for b, r, _ in samples], test,
    )

    # Logistic regression and Bayesian logistic regression
    Xtr, ytr = linear_X(idx, rows(tr))
    Xva, yva = linear_X(idx, rows(va))
    Xdev, ydev = linear_X(idx, rows(dev))
    Xte, _ = linear_X(idx, test_rows)
    for key in ("logreg", "bayes"):
        best = None
        for l2 in (1, 3, 10, 30, 100, 300):
            w, b, cov = fit_logistic(Xtr, ytr, l2)
            p = predict_linear(w, b, cov if key == "bayes" else None, Xva)
            ll = metrics(p, yva)["log_loss"]
            if best is None or ll < best[0]:
                best = (ll, l2)
        l2 = best[1]
        w, b, cov = fit_logistic(Xdev, ydev, l2)
        results[key] = metrics(predict_linear(w, b, cov if key == "bayes" else None, Xte), y_test)
        use_cov = cov if key == "bayes" else None
        results[key]["partial"] = evaluate_prefixes(
            lambda samples, w=w, b=b, cov=use_cov: predict_linear(
                w, b, cov, linear_X(idx, samples)[0],
            ), test,
        )
        chosen[key] = {"l2": l2, "prior_sd": round(1 / math.sqrt(l2), 3)}

    # Prefix-trained, recency-weighted logistic regression. Tune only on chronological validation games.
    Xtr_prefix, ytr_prefix = linear_X(idx, rows(tr, TRAIN_PREFIXES))
    Xva_prefix, yva_prefix = linear_X(idx, rows(va, TRAIN_PREFIXES))
    best = None
    for half_life in (90, 180, 365, 730):
        sample_weight = recency_sample_weights(tr, TRAIN_PREFIXES, half_life)
        for l2 in (1, 3, 10, 30, 100, 300):
            w, b, _ = fit_logistic(Xtr_prefix, ytr_prefix, l2, sample_weight=sample_weight)
            ll = metrics(predict_linear(w, b, None, Xva_prefix), yva_prefix)["log_loss"]
            if best is None or ll < best[0]:
                best = (ll, half_life, l2)
    chosen["draftlr"] = {"half_life_days": best[1], "l2": best[2]}
    Xdev_prefix, ydev_prefix = linear_X(idx, rows(dev, TRAIN_PREFIXES))
    draftlr_weights = recency_sample_weights(dev, TRAIN_PREFIXES, best[1])
    draftlr_w, draftlr_b, _ = fit_logistic(
        Xdev_prefix, ydev_prefix, best[2], sample_weight=draftlr_weights,
    )
    draftlr = LinearMethod("draftlr", {"champs": idx.ids, "w": draftlr_w, "b": draftlr_b, "cov": None})
    results["draftlr"] = metrics([draftlr.win_prob(b, r) for b, r, _ in test_rows], y_test)
    results["draftlr"]["partial"] = evaluate_prefixes(
        lambda samples: predict_linear(draftlr_w, draftlr_b, None, linear_X(idx, samples)[0]), test,
    )

    # Decision tree and XGBoost
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    Xtr_t, ytr_t = tree_X(idx, rows(tr, aug))
    Xdev_t, ydev_t = tree_X(idx, rows(dev, aug))
    va_rows = rows(va)
    best = None
    for depth in (2, 3, 4, 6, 8):
        for leaf in (25, 50, 100, 200):
            clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(Xtr_t, ytr_t)
            ll = metrics(predict_tree(clf, idx, va_rows), yva)["log_loss"]
            if best is None or ll < best[0]:
                best = (ll, depth, leaf)
    tree_params = {"max_depth": best[1], "min_samples_leaf": best[2]}
    clf = DecisionTreeClassifier(**tree_params, random_state=0).fit(Xdev_t, ydev_t)
    results["tree"] = metrics(predict_tree(clf, idx, test_rows), y_test)
    results["tree"]["partial"] = evaluate_prefixes(lambda samples: predict_tree(clf, idx, samples), test)
    chosen["tree"] = tree_params

    best = None
    Xva_t, yva_t = tree_X(idx, va_rows)
    for depth in (2, 3, 4):
        for lr in (0.03, 0.1):
            clf = XGBClassifier(n_estimators=600, max_depth=depth, learning_rate=lr, subsample=0.8,
                                colsample_bytree=0.5, reg_lambda=5.0, min_child_weight=5,
                                early_stopping_rounds=40, eval_metric="logloss", n_jobs=4, random_state=0)
            clf.fit(Xtr_t, ytr_t, eval_set=[(Xva_t, yva_t)], verbose=False)
            ll = metrics(predict_tree(clf, idx, va_rows), yva)["log_loss"]
            if best is None or ll < best[0]:
                best = (ll, depth, lr, max(clf.best_iteration + 1, 1))
    xgb_params = {"max_depth": best[1], "learning_rate": best[2], "n_estimators": best[3]}
    xgb_kw = dict(subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, min_child_weight=5,
                  eval_metric="logloss", n_jobs=4, random_state=0)
    clf = XGBClassifier(**xgb_params, **xgb_kw).fit(Xdev_t, ydev_t, verbose=False)
    results["xgb"] = metrics(predict_tree(clf, idx, test_rows), y_test)
    results["xgb"]["partial"] = evaluate_prefixes(lambda samples: predict_tree(clf, idx, samples), test)
    chosen["xgb"] = xgb_params

    # GNN
    best = None
    for dim in (16, 32):
        for wd in (1e-3, 1e-2):
            net, ep = train_gnn(idx, rows(tr, aug), va_rows, dim=dim, wd=wd)
            ll = metrics(predict_gnn(net, idx, va_rows), yva)["log_loss"]
            if best is None or ll < best[0]:
                best = (ll, dim, wd, ep)
    gnn_params = {"dim": best[1], "weight_decay": best[2], "epochs": best[3]}
    net, _ = train_gnn(idx, rows(dev, aug), epochs=best[3], dim=best[1], wd=best[2])
    results["gnn"] = metrics(predict_gnn(net, idx, test_rows), y_test)
    results["gnn"]["partial"] = evaluate_prefixes(lambda samples: predict_gnn(net, idx, samples), test)
    chosen["gnn"] = gnn_params

    # Refit everything on all games for the app
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    champs = idx.ids
    Xall, yall = linear_X(idx, rows(games))
    for key in ("logreg", "bayes"):
        w, b, cov = fit_logistic(Xall, yall, chosen[key]["l2"])
        art = {"champs": champs, "w": w, "b": b, "cov": cov if key == "bayes" else None}
        (MODELS_DIR / f"{key}.pkl").write_bytes(pickle.dumps(art))
    Xall_prefix, yall_prefix = linear_X(idx, rows(games, TRAIN_PREFIXES))
    draftlr_weights = recency_sample_weights(games, TRAIN_PREFIXES, chosen["draftlr"]["half_life_days"])
    draftlr_w, draftlr_b, _ = fit_logistic(
        Xall_prefix, yall_prefix, chosen["draftlr"]["l2"], sample_weight=draftlr_weights,
    )
    (MODELS_DIR / "draftlr.pkl").write_bytes(pickle.dumps({
        "champs": champs, "w": draftlr_w, "b": draftlr_b, "cov": None,
    }))
    Xall_t, yall_t = tree_X(idx, rows(games, aug))
    tree = DecisionTreeClassifier(**tree_params, random_state=0).fit(Xall_t, yall_t)
    (MODELS_DIR / "tree.pkl").write_bytes(pickle.dumps({"champs": champs, "clf": tree}))
    xgb = XGBClassifier(**xgb_params, **xgb_kw).fit(Xall_t, yall_t, verbose=False)
    (MODELS_DIR / "xgb.pkl").write_bytes(pickle.dumps({"champs": champs, "clf": xgb}))
    import torch
    net, _ = train_gnn(idx, rows(games, aug), epochs=gnn_params["epochs"], dim=gnn_params["dim"],
                       wd=gnn_params["weight_decay"])
    torch.save(net.state_dict(), MODELS_DIR / "gnn.pt")
    (MODELS_DIR / "gnn.pkl").write_bytes(pickle.dumps({"champs": champs, "dim": gnn_params["dim"]}))

    for k, v in chosen.items():
        results[k]["params"] = v
    results["_protocol"] = {
        "train": len(tr), "validation": len(va), "test": len(test),
        "test_from": test[0]["date"][:10], "test_to": test[-1]["date"][:10],
        "partial_prefixes": list(PARTIAL_PREFIXES),
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(results, indent=2))

    print(f"\n{'method':10s} {'log loss':>9s} {'accuracy':>9s} {'Brier':>7s} {'AUC':>6s} {'partial LL':>11s}   chosen")
    for k in ("_baseline", "stats", "logreg", "draftlr", "bayes", "tree", "xgb", "gnn"):
        m = results[k]
        print(f"{k:10s} {m['log_loss']:9.4f} {m['accuracy']:9.1%} {m['brier']:7.4f} {m['auc']:6.3f} "
              f"{m['partial']['log_loss']:11.4f}   "
              f"{m.get('params', '')}")
    print(f"\nSaved models to {MODELS_DIR} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
