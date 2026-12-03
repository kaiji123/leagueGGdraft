"""Draft model: a policy (what would pros do next?), a value (who wins this draft?) and a
small search tree over the next few draft actions.

Baseline, transparent statistics learned from the pro drafts in cache/drafts.json:

* policy  - a conditional-logit style score per available champion built from meta priority,
            team habits, open roles, synergy and counters, turned into probabilities with a softmax.
* value   - blue win probability from shrunken champion strength, pair synergy and matchups
            (a stand-in for a trained model such as logistic regression or XGBoost).
* search  - expectimax: expand the most likely actions, score leaves with the value model and
            back the expected win probability up the tree. The tree is what the UI draws.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from itertools import permutations
from pathlib import Path

ROLES = ["Top", "Jungle", "Mid", "Bot", "Support"]

# Standard pro draft: (action, side) for the 20 steps.
DRAFT_ORDER: list[tuple[str, str]] = (
    [("ban", s) for s in ["blue", "red", "blue", "red", "blue", "red"]]
    + [("pick", s) for s in ["blue", "red", "red", "blue", "blue", "red"]]
    + [("ban", s) for s in ["red", "blue", "red", "blue"]]
    + [("pick", s) for s in ["red", "blue", "blue", "red"]]
)

OTHER = {"blue": "red", "red": "blue"}


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _parse_date(s: str) -> datetime:
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return datetime(2025, 1, 1, tzinfo=timezone.utc)


# Value-model smoothing: larger k = more shrinkage towards 50% / "no effect".
DEFAULT_PARAMS = {"half_life": 180.0, "k_wr": 10.0, "k_pair": 8.0, "w_syn": 0.5, "w_ctr": 0.5, "w_str": 1.0}

# Generic policy weights; GRID-tuned weights can be generated locally.
W_PICK = {"meta": 1.0, "team": 1.0, "role": 1.0, "phase": 1.0, "syn": 1.0, "counter": 1.0}
W_BAN = {"meta": 1.0, "team": 1.0, "own": 1.0, "phase": 1.0, "need": 1.0}


WEIGHTS_FILE = Path(__file__).with_name("weights.json")


def load_tuned() -> dict:
    """Load optional locally tuned weights generated from GRID data."""
    if WEIGHTS_FILE.exists():
        return json.loads(WEIGHTS_FILE.read_text(encoding="utf-8"))
    return {}


class DraftModel:
    def __init__(self, data: dict, half_life_days: float = 180.0, params: dict | None = None,
                 w_pick: dict | None = None, w_ban: dict | None = None):
        tuned = load_tuned()
        self.p = {**DEFAULT_PARAMS, **tuned.get("params", {}), **(params or {})}
        self.w_pick = {**W_PICK, **tuned.get("w_pick", {}), **(w_pick or {})}
        self.w_ban = {**W_BAN, **tuned.get("w_ban", {}), **(w_ban or {})}
        half_life_days = self.p.get("half_life", half_life_days)
        self.champions = {c["id"]: c["name"] for c in data["champions"]}
        games = [g for g in data["games"] if g["valid"] and g["winner"] and len(g["actions"]) == 20]
        self.games = games
        latest = max((_parse_date(g["date"]) for g in games), default=datetime.now(timezone.utc))

        dd = lambda: defaultdict(float)  # noqa: E731
        self.total = 0.0
        self.pick, self.ban, self.win = dd(), dd(), dd()
        self.early_pick, self.ban1 = dd(), dd()
        self.role = defaultdict(lambda: [0.0] * 5)
        self.team_games = dd()
        self.team_pick, self.team_ban, self.banned_vs = dd(), dd(), dd()
        self.pair, self.pair_win = dd(), dd()
        self.vs, self.vs_win = dd(), dd()
        self.blue_wins = 0.0

        for g in games:
            w = 0.5 ** ((latest - _parse_date(g["date"])).days / half_life_days)
            self.total += w
            self.blue_wins += w * (g["winner"] == "blue")
            team = {s: g[s]["id"] for s in ("blue", "red")}
            for s in ("blue", "red"):
                self.team_games[team[s]] += w
            picks = {"blue": [], "red": []}
            n_pick = n_ban = 0
            for a in g["actions"]:
                c, s = a["champ"], a["side"]
                if a["type"] == "ban":
                    self.ban[c] += w
                    if n_ban < 6:
                        self.ban1[c] += w
                    n_ban += 1
                    self.team_ban[(team[s], c)] += w
                    self.banned_vs[(team[OTHER[s]], c)] += w
                else:
                    self.pick[c] += w
                    if n_pick < 6:
                        self.early_pick[c] += w
                    n_pick += 1
                    self.team_pick[(team[s], c)] += w
                    picks[s].append(c)
                    if g["winner"] == s:
                        self.win[c] += w
            for s in ("blue", "red"):
                for r, c in enumerate(g["roles"][s][:5]):
                    if len(g["roles"][s]) == 5:
                        self.role[c][r] += w
                won = g["winner"] == s
                ps = picks[s]
                for i in range(len(ps)):
                    for j in range(i + 1, len(ps)):
                        k = tuple(sorted((ps[i], ps[j])))
                        self.pair[k] += w
                        self.pair_win[k] += w * won
                for c in ps:
                    for e in picks[OTHER[s]]:
                        self.vs[(c, e)] += w
                        self.vs_win[(c, e)] += w * won

        self.side_bias = logit((self.blue_wins + 10) / (self.total + 20))
        # Shrunken win rates: champions with few games sit near 50%.
        k = self.p["k_wr"]
        self.wr = {c: (self.win[c] + k * 0.5) / (self.pick[c] + k) for c in self.champions}
        self.strength = {c: logit(p) for c, p in self.wr.items()}
        self.role_dist = {}
        for c in self.champions:
            r = self.role[c]
            tot = sum(r)
            # Unknown champions get a flat prior so they stay pickable.
            self.role_dist[c] = [(x + 0.2) / (tot + 1.0) for x in r]
        self.n_games = len(games)
        self.date_range = (games[0]["date"][:10], games[-1]["date"][:10]) if games else ("", "")

    # ------------------------------------------------------------------ value model
    def synergy(self, a: str, b: str) -> float:
        k = tuple(sorted((a, b)))
        n = self.pair.get(k, 0.0)
        if n == 0:
            return 0.0
        exp = (self.wr[a] + self.wr[b]) / 2
        kp = self.p["k_pair"]
        p = (self.pair_win[k] + kp * exp) / (n + kp)
        return logit(p) - logit(exp)

    def counter(self, a: str, b: str) -> float:
        """How much better `a` does against `b` than their strengths predict (log-odds)."""
        n = self.vs.get((a, b), 0.0)
        if n == 0:
            return 0.0
        exp = sigmoid(self.strength[a] - self.strength[b])
        kp = self.p["k_pair"]
        p = (self.vs_win[(a, b)] + kp * exp) / (n + kp)
        return logit(p) - logit(exp)

    def side_score(self, picks: list[str], enemy: list[str]) -> float:
        s = self.p["w_str"] * sum(self.strength[c] for c in picks)
        for i in range(len(picks)):
            for j in range(i + 1, len(picks)):
                s += self.p["w_syn"] * self.synergy(picks[i], picks[j])
        for c in picks:
            for e in enemy:
                s += self.p["w_ctr"] * self.counter(c, e)
        return s

    def win_prob(self, blue: list[str], red: list[str]) -> float:
        return sigmoid(self.side_bias + self.side_score(blue, red) - self.side_score(red, blue))

    # ------------------------------------------------------------------ roles
    def assign_roles(self, picks: list[str]) -> dict[str, int]:
        """Most likely role for each pick, one champion per role."""
        if not picks:
            return {}
        best, best_p = None, -1.0
        for roles in permutations(range(5), len(picks)):
            p = 1.0
            for c, r in zip(picks, roles):
                p *= self.role_dist[c][r]
            if p > best_p:
                best, best_p = roles, p
        return dict(zip(picks, best))

    def open_roles(self, picks: list[str]) -> list[int]:
        taken = set(self.assign_roles(picks).values())
        return [r for r in range(5) if r not in taken]

    def role_fit(self, c: str, open_roles: list[int]) -> tuple[float, int | None]:
        if not open_roles:
            return 0.0, None
        best = max(open_roles, key=lambda r: self.role_dist[c][r])
        return sum(self.role_dist[c][r] for r in open_roles), best

    # ------------------------------------------------------------------ policy
    def _rate(self, x: float) -> float:
        return (x + 0.5) / (self.total + 1.0)

    def _team_lift(self, team: str | None, counts: dict, c: str, base: float) -> float:
        if not team or self.team_games.get(team, 0) == 0:
            return 0.0
        n = self.team_games[team]
        return math.log((counts.get((team, c), 0.0) + 3 * base) / ((n + 3) * base))

    def score_actions(self, state: "DraftState", unavailable: set[str]) -> list[dict]:
        """Score every available champion for the next action. Returns dicts sorted by probability."""
        step = len(state.actions)
        if step >= len(DRAFT_ORDER):
            return []
        kind, side = DRAFT_ORDER[step]
        enemy = OTHER[side]
        own_picks, enemy_picks = state.picks(side), state.picks(enemy)
        team, enemy_team = state.teams.get(side), state.teams.get(enemy)
        own_open = self.open_roles(own_picks)
        enemy_open = self.open_roles(enemy_picks)
        out = []
        for c in self.champions:
            if c in unavailable:
                continue
            f: dict[str, float] = {}
            if kind == "pick":
                base = self._rate(self.pick[c])
                f["meta"] = math.log(self._rate(self.pick[c] + self.ban[c]))
                f["team"] = self._team_lift(team, self.team_pick, c, base)
                fit, role = self.role_fit(c, own_open)
                f["role"] = math.log(fit + 1e-3)
                early = (self.early_pick[c] + 1) / (self.pick[c] + 2)
                f["phase"] = math.log(early if step < 12 else 1 - early)
                f["syn"] = sum(self.synergy(c, a) for a in own_picks)
                f["counter"] = sum(self.counter(c, e) for e in enemy_picks)
                score = sum(self.w_pick[k] * v for k, v in f.items())
            else:
                base = self._rate(self.pick[c])
                f["meta"] = math.log(self._rate(self.pick[c] + self.ban[c]))
                f["team"] = self._team_lift(enemy_team, self.team_pick, c, base)
                f["own"] = self._team_lift(team, self.team_ban, c, self._rate(self.ban[c]))
                b1 = (self.ban1[c] + 1) / (self.ban[c] + 2)
                f["phase"] = math.log(b1 if step < 6 else 1 - b1)
                fit, role = self.role_fit(c, enemy_open)
                f["need"] = math.log(fit + 1e-3) if step >= 6 else 0.0
                score = sum(self.w_ban[k] * v for k, v in f.items())
            out.append({"champ": c, "score": score, "features": f, "role": role})
        if not out:
            return []
        m = max(o["score"] for o in out)
        z = sum(math.exp(o["score"] - m) for o in out)
        for o in out:
            o["prior"] = math.exp(o["score"] - m) / z
        out.sort(key=lambda o: -o["prior"])
        return out

    # ------------------------------------------------------------------ explanation
    def explain(self, state: "DraftState", cand: dict) -> list[str]:
        c = cand["champ"]
        step = len(state.actions)
        kind, side = DRAFT_ORDER[step]
        enemy = OTHER[side]
        why = []
        presence = (self.pick[c] + self.ban[c]) / max(self.total, 1)
        why.append(f"Presence {presence:.0%} (pick {self.pick[c] / max(self.total, 1):.0%}, "
                   f"ban {self.ban[c] / max(self.total, 1):.0%}), win rate {self.wr[c]:.0%}")
        team = state.teams.get(side)
        enemy_team = state.teams.get(enemy)
        if kind == "pick":
            if team and self.team_pick.get((team, c), 0) / max(self.team_games.get(team, 0), 1e-9) >= 0.05:
                why.append(f"Team pick habit: {self.team_pick[(team, c)] / max(self.team_games[team], 1e-9):.0%} of their games")
            if cand.get("role") is not None:
                why.append(f"Fills open role: {ROLES[cand['role']]}")
            syn = sorted(((self.synergy(c, a), a) for a in state.picks(side)), reverse=True)
            if syn and syn[0][0] > 0.05:
                why.append(f"Synergy with {self.champions[syn[0][1]]}")
            ctr = sorted(((self.counter(c, e), e) for e in state.picks(enemy)), reverse=True)
            if ctr and ctr[0][0] > 0.05:
                why.append(f"Good into {self.champions[ctr[0][1]]}")
            if ctr and ctr[-1][0] < -0.05:
                why.append(f"Risky into {self.champions[ctr[-1][1]]}")
        else:
            if enemy_team and self.team_pick.get((enemy_team, c), 0) / max(self.team_games.get(enemy_team, 0), 1e-9) >= 0.05:
                why.append(f"Opponent picks it in {self.team_pick[(enemy_team, c)] / max(self.team_games[enemy_team], 1e-9):.0%} of their games")
            if team and self.team_ban.get((team, c), 0) / max(self.team_games.get(team, 0), 1e-9) >= 0.05:
                why.append(f"Team ban habit: {self.team_ban[(team, c)] / max(self.team_games[team], 1e-9):.0%} of their games")
            if step >= 6 and cand.get("role") is not None:
                why.append(f"Opponent still needs a {ROLES[cand['role']]}")
        return why

    # ------------------------------------------------------------------ search
    def analyze(self, state: "DraftState", locked: set[str], width: int = 6, depth: int = 2,
                n_candidates: int = 12, value=None) -> dict:
        """Score the next action and build the decision tree shown in the network view.

        `value` is any object with win_prob(blue_picks, red_picks) (see draftlab/methods.py);
        the policy (which alternatives to show) always comes from this model.
        """
        nodes = 0
        memo: dict[tuple, float] = {}
        raw = value.win_prob if value is not None else self.win_prob

        def vp(blue: list[str], red: list[str]) -> float:
            key = (tuple(sorted(blue)), tuple(sorted(red)))
            if key not in memo:
                memo[key] = raw(blue, red)
            return memo[key]

        def unavailable(st: DraftState) -> set[str]:
            return locked | {a["champ"] for a in st.actions}

        def blue_wp(st: DraftState) -> float:
            return vp(st.picks("blue"), st.picks("red"))

        def impact(st: DraftState, cand: dict) -> float:
            """Win-probability change for the acting side (picks), or what a ban denies the enemy."""
            kind, side = DRAFT_ORDER[len(st.actions)]
            base = blue_wp(st)
            if kind == "pick":
                after = blue_wp(st.apply(cand["champ"]))
                return (after - base) if side == "blue" else (base - after)
            enemy = OTHER[side]
            picks = {s: st.picks(s) for s in ("blue", "red")}
            picks[enemy] = picks[enemy] + [cand["champ"]]
            after = vp(picks["blue"], picks["red"])
            return (after - base) if enemy == "blue" else (base - after)

        def expand(st: DraftState, d: int, w: int) -> dict:
            nonlocal nodes
            nodes += 1
            node = {"winProb": blue_wp(st), "children": []}
            if d == 0 or len(st.actions) >= len(DRAFT_ORDER):
                node["expected"] = node["winProb"]
                return node
            cands = self.score_actions(st, unavailable(st))[:w]
            total = sum(c["prior"] for c in cands) or 1.0
            kind, side = DRAFT_ORDER[len(st.actions)]
            exp = 0.0
            for c in cands:
                child_state = st.apply(c["champ"])
                child = expand(child_state, d - 1, max(2, w // 2))
                child.update({
                    "champ": c["champ"], "name": self.champions[c["champ"]], "type": kind, "side": side,
                    "step": len(st.actions), "prior": c["prior"], "role": c["role"],
                    "impact": impact(st, c), "why": self.explain(st, c),
                })
                exp += c["prior"] / total * child["expected"]
                node["children"].append(child)
            node["expected"] = exp if cands else node["winProb"]
            return node

        step = len(state.actions)
        tree = expand(state, depth, width)
        tree.update({"step": step, "root": True})
        cands = []
        if step < len(DRAFT_ORDER):
            kind, side = DRAFT_ORDER[step]
            for c in self.score_actions(state, unavailable(state))[:n_candidates]:
                cands.append({
                    "champ": c["champ"], "name": self.champions[c["champ"]], "prior": c["prior"],
                    "role": c["role"], "impact": impact(state, c), "why": self.explain(state, c),
                })
        roles = {s: {c: r for c, r in self.assign_roles(state.picks(s)).items()} for s in ("blue", "red")}
        return {
            "step": step,
            "next": ({"type": DRAFT_ORDER[step][0], "side": DRAFT_ORDER[step][1]} if step < len(DRAFT_ORDER) else None),
            "winProb": blue_wp(state),
            "interval": (value.interval(state.picks("blue"), state.picks("red"))
                         if value is not None and hasattr(value, "interval") else None),
            "roles": roles,
            "candidates": cands,
            "tree": tree,
            "nodes": nodes,
        }


class DraftState:
    """Ordered draft actions so far; the action type and side come from DRAFT_ORDER."""

    def __init__(self, actions: list[str], teams: dict[str, str | None] | None = None):
        self.champs = list(actions)
        self.teams = teams or {}
        self.actions = [
            {"type": DRAFT_ORDER[i][0], "side": DRAFT_ORDER[i][1], "champ": c} for i, c in enumerate(self.champs)
        ]

    def apply(self, champ: str) -> "DraftState":
        return DraftState(self.champs + [champ], self.teams)

    def picks(self, side: str) -> list[str]:
        return [a["champ"] for a in self.actions if a["type"] == "pick" and a["side"] == side]
