# Junie Work Log

This is a fuller record of the DraftLab work covered by the Junie session and its follow-ups. It describes what was reviewed, what was added or changed, how the features fit together, the evidence recorded during validation, and the limitations that matter when interpreting the results. It contains no GRID source records or derived match records.

## Scope and pre-existing project behavior

DraftLab was already a pro-draft application with champion pick/ban recommendations, draft search/decision-tree visualization, Fearless-series support, and real-game draft replay. The project also already contained multiple draft win-prediction candidates and local GRID extraction infrastructure. The work summarized here reviewed and extended those systems and then added item and map-event analysis; it did not create the entire DraftLab application or establish that every existing model was useful.

The requested work grew through several follow-ups: review the draft models and add satisfying animation; analyze items and outcomes by completed-draft matchup; add historical map/event data; show map marks on a supplied minimap and explain them interactively; add objective timing and more location marks; improve the visible model benchmark; and document the work. The sections below separate those deliverables rather than treating them as one prediction feature.

## 1. Draft win prediction and model review

### Model candidate and evaluation

- Reviewed the available draft win-prediction methods in `draftlab/methods.py`: baseline statistics, logistic regression, Bayesian logistic regression, decision tree, XGBoost, and graph neural network. More complex methods were treated as candidates to evaluate, not automatic upgrades.
- Added a recency-weighted prefix logistic candidate (`draftlr`) for early drafts. Its training examples include 2-, 4-, 6-, 8-, and 10-pick prefixes; each game contributes a controlled total weight across its prefixes, then older games receive less weight. Half-life and regularization are selected using validation data, not the held-out test data.
- Extended `pipeline/train_models.py` to evaluate complete drafts as well as 2/4/6/8-pick partial drafts, and to retain a blue-side/reference baseline for comparison. Data is chronologically sorted; the recorded split is 1,074 train, 269 validation, and 336 test games, with test dates 2026-02-16 through 2026-10-13.
- Training produces locally stored artifacts and metrics under ignored `cache/models/`. The deployment artifacts are refit on all eligible games after evaluation. Therefore, the deployed files are not independent held-out test models, even though the reported evaluation metrics come from the earlier test split.
- Added loading/inference support for the prefix model and improved browser handling when a selected method is unavailable. The UI can fall back to baseline statistics when the Bayesian model artifact is missing; a metric in the historical benchmark does not imply that its artifact is currently loadable.

### Model Lab and measured results

The **Model Lab** button opens a benchmark view in the web app. It presents separate best complete-draft and pooled partial-draft log-loss results, ranks methods, shows individual partial-prefix scores and other available metrics, and includes the side-rate reference. Ranking uses the measured metric values, while model availability is displayed separately. The pooled partial score combines the 2/4/6/8-pick stages; it should not be confused with any one prefix.

Held-out complete / pooled-partial log losses from the recorded benchmark:

| Method | Complete | Partial (2/4/6/8 picks) |
|---|---:|---:|
| Side-rate baseline | 0.6940 | 0.6940 |
| Baseline statistics | 0.7077 | 0.6998 |
| Logistic regression | 0.6929 | 0.6930 |
| Recency-weighted prefix logistic | 0.7018 | 0.6982 |
| Bayesian logistic regression | **0.6928** | **0.6930** |
| Decision tree | 0.6962 | 0.6972 |
| XGBoost | 0.6932 | 0.6942 |
| Graph neural network | 0.6999 | 0.7064 |

Bayesian logistic has the lowest complete-draft loss in this test window, but improves on the side-rate baseline by only about 0.0012; plain logistic is nearly tied. The prefix model does not beat the baseline on this holdout. These small differences in one time window are not evidence of durable superiority or a guarantee of match outcomes. The split is by game date, not by entire series, so a series can straddle partitions. Draft-only predictions also omit player form, execution, and many in-game factors.

Pick/ban policy evaluation is a separate task from predicting the winner. The recorded policy result had top-10 accuracy of 54.3% for picks versus a 34.2% most-popular baseline, and 60.5% for bans versus 49.1%. Its winner-value log loss was 0.6995 versus a 0.6941 side-only reference. Better next-action ranking therefore did not make its winner estimates better calibrated.

## 2. Draft-board animation and interaction feedback

The board now provides small feedback animations for changed pick/ban slots and hover affordances. Rendering reuses stable slot elements and animates only an action that actually changed, rather than replaying motion during unchanged analysis redraws. This avoids distracting repeated movement when asynchronous analysis completes. The implementation respects the browser's `prefers-reduced-motion` setting. These changes are in `web/app.js` and `web/style.css`; the app remains dependency-free vanilla JavaScript and SVG.

## 3. Item timing, outcome rates, and conditional model

### Extraction and historical summaries

- `pipeline/extract_items.py` reads GRID feeds outside the project, uses purchase-event game clocks, resolves player IDs against the cached game roster, and joins to the existing inferred champion/role assignments. Ambiguous player joins and purchases without a usable clock are not guessed.
- Purchase reversals are processed using later feed events. The timing summary counts the earliest surviving purchase of an item for a player/game, avoiding multiple counts for repeated acquisitions in one game where the input allows that distinction.
- The extractor writes only a local derived cache, `cache/item-timings.json`. `draftlab/items.py` aggregates it for the five inferred role matchups after all 20 draft actions. It prefers exact champion-vs-champion, role, and side history with at least five games; sparse matchups fall back to champion/role/side history and the source is labeled.
- The panel lists the four most frequent item types for each champion, their median first surviving purchase time, and game coverage. These are in-game purchases, not items selected during champion draft; item lists can include components and consumables. Mixed patches and inferred-role errors affect comparisons.
- The recorded extraction covered 745 series and 1,677 games, producing 8,385 role rows. An earlier feed audit counted 497,788 purchase events with clocks and 12,476 reversal events with references. These are processing/coverage counts, not item recommendations or model performance scores.

### Historical outcome rate versus ML estimate

The UI shows two different quantities for each item:

1. **Observed historical win rate**: wins among games with a known outcome in which that side bought the item at any recorded time. The UI also gives the outcome sample size; it can differ from timing coverage.
2. **Conditional ML estimate**: the trained model's probability of a purchaser-side win conditional on a hypothetical purchase at the item's historical median time for that champion, inferred role, opponent, side, and item. Each item reports `outcome_games`, `wins`, `observed_win_rate`, and `ml_win_probability` where available.

The API also exposes whether the item model is available, a backend-provided unavailability message, and its test, no-timing, and 50%-baseline log losses when present. Sparse or missing model values are displayed as unavailable rather than fabricated. An estimate requires at least 10 champion/role/item games; that threshold does not make it reliable.

The conditional model is **not** a draft-time forecast, a real-time forecast, evidence that buying an item causes a win, or a build recommendation. Player skill, game state, gold, duration, team compositions, and survival to late purchases can confound the association. Reversals can only be removed retrospectively when a later event identifies them. In the recorded 337-game item test window (2026-02-16 through 2026-10-13), log loss was 0.6929 with timing, 0.6930 without timing, and 0.6931 for the 50% baseline. The difference is negligible and this post-draft evaluation is not comparable to the draft-only benchmark.

The item evaluation keeps each game's item examples together, uses chronological dates and removes series crossing a partition boundary. It tunes on validation and evaluates the newest approximately 20%; it scores observed purchases, not hypothetical median-time scenarios. It compares timing and no-timing models with a 50% baseline and weights game/side examples to avoid allowing games with many item rows to dominate. Role smoothing in the draft cache uses all games, and the final deployment model is refit on all eligible data, so historical summaries or replayed games are not independent future predictions.

### Item artwork

Item icons load from Riot Data Dragon's latest item catalog. Matching is by exact normalized item name, not by assuming GRID item IDs equal Riot IDs. Missing names, ambiguous matches, historical items absent from the latest catalog, offline fetches, or broken images use a placeholder instead of a guessed icon. This external artwork source is disclosed in the app footer and `README.md`; it is not a GRID match-data source.

## 4. Historical map, locations, and objective timing

### Event extraction and matchup selection

- `pipeline/extract_map_events.py` streams the local GRID series feeds, handles known event reversals/deduplication, and joins event game/player identifiers to unambiguous roster entries from the draft cache. Roles are inferred, not official ground truth. The derived cache is `cache/map-events.json`.
- `draftlab/map_events.py` and `/api/analyze` summarize data only for a complete draft. The five selected role matchups are built from the picked champions and inferred roles. For each side, the server uses exact opponent matchup rows when at least five games exist; otherwise it falls back to that side's champion/role history. Blue and red can therefore have separate sample sizes and sources.
- Missing telemetry is unknown, not zero. Kill averages use games with observed attributable kill telemetry; objective medians use games with a timed observed objective. A missing event does not establish that the event never happened.

### Map display, historical marks, and estimated hotspots

- Added the supplied minimap artwork as `web/rift-minimap.png`; the repository had no map image before it was added. The SVG/UI places data marks over an approximate playable-area alignment. Static icons printed in the artwork are visual background, not event data.
- The completed-draft panel includes role filtering and a historical-kills view. Direct lane matchup events count recorded kills between selected opposing-role players. Location marks aggregate the victim's reported position snapshot into bins; the snapshot is not guaranteed to be the exact point of death.
- The default estimated-hotspot view groups existing side-specific mapped kill bins into map regions and shows up to three frequent regions per side when there are at least five mapped kills across at least three games. Each share is conditional on the selected sample's recorded, mapped direct-role kills. This is a descriptive frequency projection—not a trained model, validated forecast, gank probability, or probability that a particular point will see a future kill. Historical marks remain available in a separate view.
- Marks can be hovered or keyboard-focused to preview details, clicked/tapped to pin details, and cleared with Escape. A selectable accessible list exposes details for overlapping marks. Details include side, role, selected matchup/source, coverage, and the bin count or hotspot share; they do not claim individual game identities, event clocks, or exact kill positions. Map state is cleared when the draft/selection changes so stale results are not presented as current.
- An earlier cache rebuild processed 745 series into 1,677 games and 10,202 mapped direct-role kills. Later schema additions require a compatible regenerated cache before their data will be present; historical API availability flags allow the UI to distinguish an old cache from a current one.

### Early jungler kills: location proxy, not gank routes

The later jungle view plots the victim position for an attributable jungler kill on an enemy laner before 15:00, with a game-clock and valid-position requirement. Events are binned and can retain the victim role. The API fields for each side of the Jungle matchup are `jungle_kill_locations` (entries with `x`, `y`, `count`, and `victim_role`), `jungle_location_games`, and `jungle_location_kills`. These locations are selected from the jungler's side-specific matchup/fallback history, not from the selected laner's sample. `jungle_locations_available` indicates whether the local map cache is version 4 or newer.

These are early jungler **kill** locations, not paths or even all gank attempts. GRID events sampled for this work did not provide reliable movement/path, failed-gank, attack, or damage labels. The app deliberately leaves gank routes, gank success probability, and jungle clear duration unavailable rather than infer them from kills alone. A kill can be a proxy for a successful gank, but does not identify the path or prove the preceding play was a gank.

### Dragon and Baron

The objective panel summarizes the first timed recorded elemental dragon and Baron observations separately for blue and red role samples. It reports a median clock, the timed-game sample count, and which side secured the event; Baron can additionally show the 25th and 75th percentiles when data is available. The added Baron contract includes `first_baron_seconds`, `first_baron_p25_seconds`, `first_baron_p75_seconds`, `first_baron_games`, and `first_baron_secured_games`; `baron_events_available` signals a cache version 3 or newer. The timing describes historical objective events in the selected samples; it is not a validated prediction of when the current draft will take an objective. Untimed or missing objective events are not counted as "never" events, and an earlier untimed take may be missed.

The event samples did not contain reliable neutral-objective coordinates: in a sample of 20 series, 25 Baron and 96 elemental-dragon completion targets lacked such coordinates. Player positions are not objective positions, so no dragon/Baron marker is fabricated on the map. This data also cannot substantiate gank paths.

## 5. Server, API, and older-instance troubleshooting

The standard-library server exposes draft analysis through `/api/analyze`; completed drafts receive item and map-event sections, while partial drafts show completion guidance. The benchmark uses model metrics from `/api/meta`. If the browser says that a server is old or does not return map-event data, refreshing the browser cannot add backend code or cache fields: run the current project server, use that server's actual port, and refresh. Rebuild the relevant cache when a versioned cache flag reports missing newer fields.

The recorded startup uses an alternate port because 8777 was already occupied during the prior work. A later health check returned HTTP 200 from `/api/meta` on ports 18981, 18980, and 8777. HTTP 200 only confirms an endpoint responds; it does not prove that the process is running the newest code or serving the newest cache. This log cannot guarantee those processes are still running.

## 6. Files added or changed

The work touched these areas (not every pre-existing behavior in these files originated in this work):

- `draftlab/methods.py`, `pipeline/train_models.py`: prefix-model training/inference integration, chronological evaluation, and metrics.
- `draftlab/items.py`, `draftlab/item_win.py`, `pipeline/extract_items.py`, `pipeline/train_item_model.py`: item aggregation, extraction, conditional inference, and training/evaluation.
- `draftlab/map_events.py`, `pipeline/extract_map_events.py`: historical event parsing, joins, location summaries, version compatibility, and objective statistics.
- `server.py`: analysis API integration and local cache/model loading.
- `web/app.js`, `web/index.html`, `web/style.css`: model benchmark, item presentation, minimap, selectors/markers/details, stale-state handling, animation, and responsive/reduced-motion behavior.
- `web/rift-minimap.png`: supplied minimap artwork used as the map background.
- `tests/test_methods.py`, `tests/test_train_models.py`, `tests/test_items.py`, `tests/test_item_win.py`, `tests/test_item_ui.py`, `tests/test_map_events.py`, `tests/test_objective_events.py`, `tests/test_benchmark_ui.py`: model, extraction/aggregation, UI and edge-case coverage.
- `README.md`, `requirements.txt`: usage, evaluation, limitations, data provenance, and test dependency documentation. This file, `juniedoc.md`, is the longer session record.

## 7. Data handling, commands, and validation record

The GRID starter data remains outside this repository, normally at `../stl-hackathon-2026-grid-starter` or the path configured by `STL_DATA_DIR`. Extractors read it by path. Keep `cache/`, model artifacts, raw feeds, and anything derived from GRID local and ignored; do not commit, print in full, or redistribute them. The external Riot Data Dragon source is limited to icons and is disclosed in the app and README. Use the project's Python 3.12 virtual environment:

```bash
.venv/bin/python pipeline/extract.py
.venv/bin/python pipeline/extract_items.py
.venv/bin/python pipeline/extract_map_events.py
.venv/bin/python pipeline/train_models.py
.venv/bin/python pipeline/train_item_model.py
PORT=18981 .venv/bin/python server.py
```

Run the relevant extractor after rebuilding the draft cache; train the applicable models after their inputs change; restart the server to reload code and artifacts. Open `http://127.0.0.1:18981` or choose another free port. Do not use an older process just because it responds on the default port.

Validation recorded across the work:

- An earlier full-suite run reported `.venv/bin/python -m pytest -q`: 41 passed, covering synthetic extraction/model and frontend behavior at that point.
- The later Baron/jungle backend work reported 24 focused tests passing; the preceding Baron-focused combination reported 21 passing. These are targeted results, not a full-suite result for every later change.
- The item UI work passed `node --check web/app.js` and a focused DOM harness. Earlier checkpoints also reported Python compilation, JavaScript syntax, and whitespace checks passing.
- Earlier map cache/API smoke tests reported five role matchups, map location summaries, and an updated server response. The latest jungle-location implementation did not run a full data extraction; regenerate `cache/map-events.json` using the command above before expecting version-4 jungle location data locally.
- This documentation-only update does not rerun application tests or training. Its final validation is the planned Markdown/whitespace review; see the task result for the exact check performed.

For detailed user-facing behavior and interpretation, see `README.md`; this log explains the broader sequence and scope of work.