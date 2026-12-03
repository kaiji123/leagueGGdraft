"""Selectable win-prediction ("value") methods.

Every method answers the same question - given the champions each side has picked so far,
how likely is blue to win? - so any of them can drive the search tree in DraftModel.analyze.

    stats     baseline statistics (draftlab/model.py), no dependencies
    logreg    logistic regression on champion one-hots
    draftlr   recency-weighted logistic regression trained on partial-draft prefixes
    bayes     Bayesian logistic regression (Gaussian prior, Laplace approximation) with credible intervals
    tree      single decision tree
    xgb       gradient-boosted trees (XGBoost)
    gnn       graph neural network over the draft graph (ally and enemy edges between picked champions)

Trained artifacts live in cache/models/ (built by pipeline/train_models.py from the licensed data,
so they stay out of git like everything else in cache/).
"""
from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "cache" / "models"

METHODS = {
    "stats": {"name": "Baseline statistics", "short": "Stats",
              "about": "Shrunken champion win rates plus pair synergy and matchups. Transparent and dependency-free."},
    "logreg": {"name": "Logistic regression", "short": "LogReg",
               "about": "One weight per champion (blue minus red) plus a side bias. The classic linear benchmark."},
    "draftlr": {"name": "Prefix logistic regression", "short": "Draft LR",
                "about": "A recency-weighted linear model trained on 2, 4, 6, 8 and 10-pick prefixes."},
    "bayes": {"name": "Bayesian logistic regression", "short": "Bayes",
              "about": "Same features with a Gaussian prior; the Laplace posterior gives a 90% credible interval, "
                       "so you see how sure the model is."},
    "tree": {"name": "Decision tree", "short": "Tree",
             "about": "A single shallow tree over who-picked-what. Easy to read, usually the weakest."},
    "xgb": {"name": "XGBoost", "short": "XGBoost",
            "about": "Gradient-boosted trees that can learn champion combinations."},
    "gnn": {"name": "Graph neural network", "short": "GNN",
            "about": "Each draft is a graph: picked champions are nodes linked by ally and enemy edges. "
                     "Two rounds of message passing learn synergy and counters from the graph."},
}


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


class ChampIndex:
    def __init__(self, champ_ids: list[str]):
        self.ids = list(champ_ids)
        self.pos = {c: i for i, c in enumerate(self.ids)}
        self.n = len(self.ids)


# ----------------------------------------------------------------------------- feature builders
def linear_features(np, idx: ChampIndex, blue: list[str], red: list[str]):
    """+1 for each blue pick, -1 for each red pick (antisymmetric)."""
    x = np.zeros(idx.n)
    for c in blue:
        if c in idx.pos:
            x[idx.pos[c]] += 1
    for c in red:
        if c in idx.pos:
            x[idx.pos[c]] -= 1
    return x


def perspective_features(np, idx: ChampIndex, own: list[str], opp: list[str], is_blue: bool):
    """[own one-hot | opponent one-hot | is_blue]. Used by trees, with both perspectives per game."""
    x = np.zeros(2 * idx.n + 1)
    for c in own:
        if c in idx.pos:
            x[idx.pos[c]] = 1
    for c in opp:
        if c in idx.pos:
            x[idx.n + idx.pos[c]] = 1
    x[-1] = 1.0 if is_blue else 0.0
    return x


# ----------------------------------------------------------------------------- predictors
class StatsMethod:
    key = "stats"

    def __init__(self, model):
        self.model = model

    def win_prob(self, blue, red):
        return self.model.win_prob(blue, red)

    def interval(self, blue, red):
        return None


class LinearMethod:
    """Logistic regression or Bayesian logistic regression (same features, numpy only at predict time)."""

    def __init__(self, key: str, art: dict):
        import numpy as np

        self.np = np
        self.key = key
        self.idx = ChampIndex(art["champs"])
        self.w = np.asarray(art["w"])
        self.b = float(art["b"])
        self.cov = np.asarray(art["cov"]) if art.get("cov") is not None else None

    def _mu_var(self, blue, red):
        x = linear_features(self.np, self.idx, blue, red)
        mu = float(x @ self.w + self.b)
        if self.cov is None:
            return mu, 0.0
        xb = self.np.append(x, 1.0)
        return mu, float(xb @ self.cov @ xb)

    def win_prob(self, blue, red):
        mu, var = self._mu_var(blue, red)
        # Probit approximation of the posterior predictive (MacKay 1992).
        return sigmoid(mu / math.sqrt(1 + math.pi * var / 8))

    def interval(self, blue, red):
        if self.cov is None:
            return None
        mu, var = self._mu_var(blue, red)
        sd = math.sqrt(var)
        return sigmoid(mu - 1.645 * sd), sigmoid(mu + 1.645 * sd)


class TreeMethod:
    """Decision tree or XGBoost, symmetrised: average blue's view and (1 - red's view)."""

    def __init__(self, key: str, art: dict):
        import numpy as np

        self.np = np
        self.key = key
        self.idx = ChampIndex(art["champs"])
        self.clf = art["clf"]

    def win_prob(self, blue, red):
        np = self.np
        X = np.stack([
            perspective_features(np, self.idx, blue, red, True),
            perspective_features(np, self.idx, red, blue, False),
        ])
        p = self.clf.predict_proba(X)[:, 1]
        return float((p[0] + 1 - p[1]) / 2)

    def interval(self, blue, red):
        return None


def build_gnn(n_champs: int, dim: int = 32, dropout: float = 0.2):
    """Relational message passing over the draft graph (ally edges and enemy edges)."""
    import torch
    from torch import nn

    class DraftGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(n_champs + 1, dim, padding_idx=n_champs)  # last index = empty slot
            self.layers = nn.ModuleList()
            for _ in range(2):
                self.layers.append(nn.ModuleDict({
                    "self": nn.Linear(dim, dim), "ally": nn.Linear(dim, dim, bias=False),
                    "enemy": nn.Linear(dim, dim, bias=False),
                }))
            self.drop = nn.Dropout(dropout)
            self.readout = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))
            self.side = nn.Parameter(torch.zeros(1))
            team = torch.tensor([0] * 5 + [1] * 5)
            same = (team[:, None] == team[None, :]).float()
            self.register_buffer("ally_adj", same - torch.eye(10))
            self.register_buffer("enemy_adj", 1 - same)

        def forward(self, champs):  # champs: (B, 10) blue slots 0-4, red slots 5-9
            mask = (champs != n_champs).float()  # (B, 10)
            pair = mask[:, :, None] * mask[:, None, :]
            ally = self.ally_adj * pair
            enemy = self.enemy_adj * pair
            ally = ally / ally.sum(-1, keepdim=True).clamp(min=1)
            enemy = enemy / enemy.sum(-1, keepdim=True).clamp(min=1)
            h = self.emb(champs)
            for layer in self.layers:
                msg = layer["self"](h) + ally @ layer["ally"](h) + enemy @ layer["enemy"](h)
                h = self.drop(torch.relu(msg)) * mask[:, :, None]
            def pool(sl):
                m = mask[:, sl]
                return (h[:, sl] * m[:, :, None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
            blue = self.readout(pool(slice(0, 5))).squeeze(-1)
            red = self.readout(pool(slice(5, 10))).squeeze(-1)
            return blue - red + self.side  # logit of blue winning; antisymmetric apart from side bias

    return DraftGNN()


def gnn_slots(idx: ChampIndex, blue: list[str], red: list[str]) -> list[int]:
    pad = idx.n
    b = [idx.pos[c] for c in blue if c in idx.pos][:5]
    r = [idx.pos[c] for c in red if c in idx.pos][:5]
    return b + [pad] * (5 - len(b)) + r + [pad] * (5 - len(r))


class GNNMethod:
    key = "gnn"

    def __init__(self, art: dict, state_path: Path):
        import torch

        self.torch = torch
        self.idx = ChampIndex(art["champs"])
        self.net = build_gnn(self.idx.n, art["dim"], 0.0)
        self.net.load_state_dict(torch.load(state_path, map_location="cpu"))
        self.net.eval()
        torch.set_num_threads(1)

    def win_prob(self, blue, red):
        with self.torch.no_grad():
            x = self.torch.tensor([gnn_slots(self.idx, blue, red)])
            return float(self.torch.sigmoid(self.net(x))[0])

    def interval(self, blue, red):
        return None


# ----------------------------------------------------------------------------- registry
def load_methods(stats_model) -> tuple[dict, dict]:
    """Return ({key: predictor}, {key: status}) for every method; missing ones report why."""
    loaded = {"stats": StatsMethod(stats_model)}
    status = {k: {**v, "key": k, "available": False, "reason": ""} for k, v in METHODS.items()}
    status["stats"]["available"] = True
    metrics_path = MODELS_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for k in status:
        status[k]["metrics"] = metrics.get(k)
    status["_baseline"] = metrics.get("_baseline")
    status["_protocol"] = metrics.get("_protocol")
    for key in ("logreg", "draftlr", "bayes", "tree", "xgb", "gnn"):
        art_path = MODELS_DIR / f"{key}.pkl"
        if not art_path.exists():
            status[key]["reason"] = "not trained yet: run pipeline/train_models.py"
            continue
        try:
            art = pickle.loads(art_path.read_bytes())
            if key in ("logreg", "draftlr", "bayes"):
                loaded[key] = LinearMethod(key, art)
            elif key in ("tree", "xgb"):
                loaded[key] = TreeMethod(key, art)
            else:
                loaded[key] = GNNMethod(art, MODELS_DIR / "gnn.pt")
            status[key]["available"] = True
        except ImportError as e:
            status[key]["reason"] = f"missing library ({e.name}): run the server with .venv/bin/python"
        except Exception as e:  # corrupt or incompatible artifact
            status[key]["reason"] = f"failed to load: {e}"
    return loaded, status
