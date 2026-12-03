# DraftLab


Demo: https://frosty-unit-c7bc.kaigets123.workers.dev/





A League of Legends pro draft tool for the Cloud9 x JetBrains "Sky's The Limit" 2026 hackathon (Category 2).
Pick and ban on a draft board, see what pros are likely to do next, and explore the draft as a
**decision network**: every decision shows the alternatives that were on the table, and the next few
steps are expanded as a tree with likelihoods and win chances. Supports **Fearless** series and
replaying real pro games step by step.

## Run it

```bash
# 1. Data: clone the official GRID starter repo NEXT TO this project (LoL only is enough)
git clone --filter=blob:none --sparse https://github.com/cloud9esports/stl-hackathon-2026-grid-starter.git ../stl-hackathon-2026-grid-starter
git -C ../stl-hackathon-2026-grid-starter sparse-checkout set lol meta

# 2. Python env with the ML libraries (Python 3.12)
uv venv --python 3.12 .venv && VIRTUAL_ENV=.venv uv pip install -r requirements.txt

# 3. Build local caches, train the prediction methods, start the app
.venv/bin/python pipeline/extract.py        # ~5 s: every draft, side, winner, patch and inferred roles
.venv/bin/python pipeline/extract_items.py  # in-game item purchase clocks joined to champion-role matchups
.venv/bin/python pipeline/extract_map_events.py # role-matched kill and elemental dragon summaries
.venv/bin/python pipeline/train_models.py   # ~10 s: trains and compares all methods
.venv/bin/python pipeline/train_item_model.py # evaluates and trains the conditional item model
.venv/bin/python server.py                  # open http://localhost:8777
```

Set `STL_DATA_DIR` if the data repo lives elsewhere, `PORT` to change the port.

## How it works

| Part | What it does |
|---|---|
| `pipeline/extract.py` | Streams every GRID series feed and pulls out the ordered picks/bans (`team-picked-character` / `team-banned-character`, with `!` reversals undone). Fixes feeds whose side labels are swapped (blue always bans first). Infers roles from early-game movement (lane-swap proof: mid hugs the diagonal, jungle avoids lanes, the bot duo moves together, the carry out-earns support). |
| `pipeline/extract_items.py`, `draftlab/items.py` | Extracts surviving item-purchase events with their event-time game clock, joins each player to the champion and inferred role in the existing draft cache, and summarizes same-role opponents. Writes only derived, local data to `cache/item-timings.json`; ambiguous roster joins and purchases without a game clock are omitted. |
| `pipeline/extract_map_events.py`, `draftlab/map_events.py` | Extracts player-kill and elemental-dragon events, applies explicit event reversals, joins unambiguous player rosters to inferred champions/roles, and writes only derived local summaries to `cache/map-events.json`. |
| `pipeline/train_item_model.py`, `draftlab/item_win.py` | Joins item purchases with known game outcomes, evaluates a conditional item-and-timing model and saves its local coefficients. Inference uses only the standard library. |
| `draftlab/model.py` | **Policy**: how likely pros are to pick/ban each champion now (meta priority with recency weighting, team habits, open roles, draft phase). **Search**: expands the most likely actions a few steps ahead and backs up expected win chances (expectimax); this tree is the network in the UI. |
| `draftlab/methods.py` | Selectable **win-prediction methods**: baseline statistics, complete-draft logistic regression, a recency-weighted prefix logistic model, Bayesian logistic regression (with 90% credible intervals), decision tree, XGBoost, and a graph neural network. More complex models are candidates, not presumed improvements. |
| `pipeline/train_models.py` | Sorts games by date, tunes on an earlier validation slice, evaluates on the newest 20%, reports both complete-draft and 2/4/6/8-pick metrics, then refits app artifacts on all games. |
| `pipeline/tune.py`, `pipeline/evaluate.py` | Tune pick/ban policy weights on validation games and evaluate next-action predictions on the newest games. |
| `server.py`, `web/` | Standard-library HTTP server and a dependency-free web UI (vanilla JS + SVG). |

The committed draft-policy coefficients are generic equal-weight defaults, not GRID-trained parameters. After building
`cache/drafts.json`, run `.venv/bin/python pipeline/tune.py` to create the optional local `draftlab/weights.json`; it is
ignored by Git because it is derived from licensed match data. The policy metrics below document an earlier locally
tuned configuration and are not measurements of the committed defaults.

The **Model lab** button in the app header opens the benchmark: it highlights the lowest complete-draft and pooled partial-draft log loss, then compares every evaluated method with per-prefix scores and the blue-side-only reference. It uses the held-out results in `cache/models/metrics.json`; models with scores remain in the historical ranking even if their artifacts cannot currently load, but unavailable methods cannot be selected. The prefix logistic model gives every training game equal total weight across its five observed prefixes, then weights games exponentially by age. Its half-life and L2 regularization are selected using validation log loss only. The classic logistic and Bayesian models remain useful complete-draft benchmarks; the prefix model is specifically intended to make early-draft probabilities less dependent on an estimator trained only on completed lineups. Partial log loss pools the four 2/4/6/8-pick stages, while the separate prefix columns show each stage.

After all 20 draft actions, the board can show historical in-game item timings for the five inferred role matchups. For each champion, it lists the four most frequently observed item types, with the median game clock of that item's earliest surviving purchase per historical game and the number of games represented. Exact champion-vs-champion role and side history is used when it has at least five games; otherwise the display labels its broader champion/role/side fallback. These are descriptive purchase events (including components and consumables), not items selected during champion draft or build recommendations; inferred roles can be wrong, item systems vary by patch, and the historical data is mixed across patches. Rebuild the timing cache after rebuilding `cache/drafts.json`.

The completed-draft map-event panel appears after all 20 draft actions. It uses the supplied League of Legends minimap artwork and defaults to **historical kills** for all roles; use the role selector to focus on one matchup. Marks show observed blue/red 500-unit bins from separate role-and-side samples; those samples can overlap and are not counts of distinct games across the map. Select **Estimated hotspots** to see the top three five-by-five regions by observed frequency for each side and role, when that sample has at least five positioned direct role-matchup kills across at least three games. Labels show each region's share of that side's mapped kills. This is an empirical summary conditional on a kill having a recorded position—not a trained or validated model, a probability of a future kill/gank, a precise location forecast, or evidence of causality; the current replay may also be in the history. Static towers and other icons are part of the background artwork, not historical event data. Locations are victim event-state snapshots, not exact kill coordinates, pathing, or gank attempts. Positionless kills still contribute to kill summaries but are not plotted, and missing telemetry is unknown, not zero. The panel also summarizes direct kills/deaths with total and per-attributable-kill-game counts, plus objective timing in observed games. Exact role matchup history uses a five-game minimum; sparse results fall back to the same champion/role/side and are labeled. Kills/deaths include only events whose player IDs join unambiguously to cached rosters; missing timestamps and unmatched telemetry are excluded rather than counted as zero. The first recorded jungler kill on an enemy laner before 15:00 is shown only as a **kill proxy** for timing: the feed does not reveal routes, failed or non-kill gank attempts, so gank paths and success probability cannot be estimated. Likewise, the available events do not establish jungle camp clear speed. Roles are inferred, patches and feed coverage vary, and the app does not claim predictive accuracy for the hotspot display. Build this cache after `cache/drafts.json`; it is local and ignored. If the panel reports an older server, run `PORT=18980 .venv/bin/python server.py` from the project root and open `http://127.0.0.1:18980` (choose a different unused port if needed); complete the draft again. If it asks to rebuild map locations, rerun `.venv/bin/python pipeline/extract_map_events.py` and restart the server.

Map marks reveal their aggregate details on hover or keyboard focus; click or tap a mark to keep the details visible, and press Escape to clear the selection. The selectable list below the map offers the same details for overlapping marks. Each detail identifies the side, role and draft matchup, exact or fallback history source, mapped-game coverage, and the hotspot share or historical bin count; no individual game, kill time, or exact kill coordinate is inferred.

Select **Early jungler kills (proxy)** to map victim snapshots from recorded jungler kills on an enemy laner before 15:00, grouped into 500-unit bins by victim role. These use the selected jungler's side-specific history, not the selected laner's history. The role filter chooses the victim role; All roles or Jungle shows every laner. Mapped-game coverage counts games across all victim roles even when the map is filtered. These snapshots are not paths, individual gank attempts or success rates; missed, non-kill, positionless and later events are not plotted. The objective panel shows the median first *timed recorded* elemental dragon and Baron across either team's objective takes, separately for the selected role's blue and red history samples; All roles defaults to the jungler samples. For Baron, the middle 50% is shown with at least four timed games. Games without a timed event are excluded, not counted as objectives that never occurred; an earlier untimed objective might be missed. These historical medians are not validated draft-time forecasts, and role/side samples may overlap or differ. Regenerate the map cache and restart the server to obtain Baron and jungler-location data.

Each item's historical win rate counts wins only among selected games with a known outcome and a recorded surviving purchase of that item, at **any** time; the outcome sample can differ from the timing sample. The separate experimental logistic model estimates the probability of the purchaser's team winning **conditional on the champion, inferred role, opponent, side, item and a hypothetical purchase at the displayed median clock**. It is not a draft-only forecast or an effect of buying an item: game state, player skill, gold, duration, and team compositions confound the association; successful teams may simply buy items sooner or survive long enough to buy them. Known purchase reversals are removed retrospectively using later events, so the model is not a real-time in-game forecast either. Estimates require at least 10 champion/role/item games across either side and otherwise show a dash; this threshold does not guarantee reliability. Unseen opponents may fall back to the model's other features. Timing and outcome summaries can include games later used to refit the model and are not independent predictions for replayed games.

Item-model evaluation groups all purchases from each game into the same date-based partition; whole calendar days stay together and series crossing a boundary are omitted from evaluation. Regularization is chosen on earlier validation games, with the newest approximately 20% held out. Log loss scores observed purchases (not the hypothetical median scenarios) and weights each game and side equally, comparing the timing model with a separately tuned no-timing model and a 50% baseline. Missing/ambiguous telemetry is excluded, and role smoothing in the draft cache uses all games, including future games. Only after evaluation is the deployment model refit on all eligible games; its artifact and metrics remain in ignored `cache/models/`. Retrain it after changing either cache and restart the server; missing artifacts leave historical summaries available.

## Results (newest 20% of games, never used for training)

Win-prediction results from the current date-based split (1,679 eligible games; 1,074 train, 269 validation, 336 test; test dates 2026-02-16–2026-10-13):

| Method | Complete log loss | Accuracy | AUC | Partial log loss (2/4/6/8 picks) |
|---|---:|---:|---:|---:|
| Side-rate baseline | 0.6940 | 50.0% | 0.500 | 0.6940 |
| Baseline statistics | 0.7077 | 47.3% | 0.454 | 0.6998 |
| Logistic regression | 0.6929 | 50.3% | 0.534 | 0.6930 |
| Prefix logistic (recency-weighted) | 0.7018 | 47.0% | 0.476 | 0.6982 |
| Bayesian logistic regression | 0.6928 | 50.3% | 0.533 | 0.6930 |
| Decision tree | 0.6962 | 50.6% | 0.511 | 0.6972 |
| XGBoost | 0.6932 | 48.8% | 0.512 | 0.6942 |
| Graph neural network | 0.6999 | 49.1% | 0.502 | 0.7064 |

On this test window, Bayesian and plain logistic regression improve complete-draft log loss over the baseline by only 0.0012 and 0.0011; the prefix model does **not** beat the baseline, and its test AUC is below 0.5. Keep it as a benchmark, not a recommended upgrade. These results are one date window, not a guarantee of future performance. The newest 20% is reserved for evaluation and must not be used to select model settings. The split is by game date, so games on one calendar day or in one series may cross a partition boundary. Evaluated candidates use train+validation data; after metrics are collected, app artifacts are refit on all games and therefore are not independent held-out predictors. Players, form and execution decide most pro games, so all win probabilities are draft-only signals, not match forecasts. The pipeline also reports per-prefix scores in `cache/models/metrics.json`; regenerate after updating local GRID data.

In the separate conditional item evaluation, the 337-game test window (2026-02-16–2026-10-13) gave log loss **0.6929** with timing, **0.6930** without timing, and **0.6931** for the 50% baseline. These tiny differences on one window are not evidence of a practically useful gain. This evaluation concerns post-draft purchase observations and cannot be compared directly to the draft-only scores above.

Pick/ban policy is measured separately by `pipeline/evaluate.py` on the same held-out split. Its top-10 accuracy is 54.3% for picks versus a 34.2% most-popular baseline, and 60.5% for bans versus 49.1%. However, its winner-value log loss is 0.6995 versus a 0.6941 side-only baseline (54.2% accuracy), so better action ranking has **not** translated into better calibrated win prediction.

## Data and licensing

Match data: GRID esports data from the hackathon starter repository, used locally under its hackathon license.
**The data and anything built from it (including `cache/` and `draftlab/weights.json`) must never be committed**:
`.gitignore` covers these local outputs.
Champion portraits and item icons are loaded at runtime from Riot's Data Dragon; item names are matched exactly after
normalizing punctuation against the latest item catalog, so historical or ambiguous items may show a placeholder.
DraftLab isn't endorsed by Riot Games and doesn't
reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games
properties. Riot Games and all associated properties are trademarks or registered trademarks of Riot Games, Inc.
