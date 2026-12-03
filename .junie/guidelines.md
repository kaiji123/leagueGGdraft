# DraftLab: guidelines for Junie

DraftLab is a League of Legends pro draft tool (Cloud9 x JetBrains "Sky's The Limit" 2026, Category 2).
See README.md for what each file does.

## Data license: hard rules
- The GRID match data lives OUTSIDE this repo, in `../stl-hackathon-2026-grid-starter` (or `$STL_DATA_DIR`).
  Read it by path; never copy it into the project.
- Never commit, print in full, or redistribute the data or anything built from it: `cache/`, `*.zst`, `*.jsonl`,
  `*.parquet`, `*.sqlite`, `*.duckdb`, trained models. `.gitignore` covers these; do not weaken it.
- Before any commit, run `git diff --cached --name-only` and make sure only source, docs and config are staged.
- Any new external data source (e.g. Riot Data Dragon) must be disclosed in the app footer and README.

## Environment
- Always use the project venv: `.venv/bin/python` (Python 3.12). System `python3` lacks the ML libraries.
- Install packages with `VIRTUAL_ENV=.venv uv pip install <pkg>` and add them to `requirements.txt`.
- Port 8765 is used by another process on this machine; the app runs on 8777 (`PORT` env var).

## Build, run, test
```bash
.venv/bin/python pipeline/extract.py        # GRID feeds -> cache/drafts.json
.venv/bin/python pipeline/train_models.py   # trains win-prediction methods -> cache/models/
.venv/bin/python pipeline/evaluate.py       # pick/ban and win-prediction accuracy on newest 20% of games
.venv/bin/python server.py                  # http://localhost:8777
```
- Evaluate on the date-based split (newest 20% = test). Never tune on test games.
- If you add tests, put them in `tests/` and run them with `.venv/bin/python -m pytest`.

## Code style
- Server and extraction use only the Python standard library; ML libraries stay in `draftlab/methods.py`
  and `pipeline/train_models.py`.
- Front end is dependency-free vanilla JS + SVG in `web/`; no build step, no frameworks.
- Keep `torch.set_num_threads(1)` in GNN code (avoids an OpenMP deadlock with XGBoost on macOS).
- Report model results honestly, including when a method does no better than the baseline.
