# Equity Analyst Ratings (CS439)

**Do sell-side analyst upgrades/downgrades and price-target revisions follow past price moves or predict future ones?**

By Jason Ganeline and Jonathan Dereka (Fall 2026).

## For graders (primary path — offline, no API keys)

**Important: download `datasets/` from GitHub before running.**  
If this Codebench / submission package does not already include the `datasets/` folder, get it from the public repo:

- **Repo:** https://github.com/JasonGaneline/Equity-Analyst-Ratings  
- **Zip download:** https://github.com/JasonGaneline/Equity-Analyst-Ratings/archive/refs/heads/main.zip  

Place the `datasets/` folder in the project root so it sits next to `run_analysis.py` and `analysis/`. Graded analysis uses those frozen CSVs only. **Do not require live Yahoo Finance or API keys.**

Working directory must be the project root (same folder as `run_analysis.py`, next to `analysis/` and `datasets/`).

### How to run

1. Make sure `datasets/` is present (download from GitHub if needed — see above).  
2. Install once (shell), or use the first cell of the notebook:

```bash
pip install -r requirements.txt
```

Working directory must be the project root. Then use any of these:

**1. Run From Shell / terminal**

```bash
python run_analysis.py
```

**2. Run From Jupyter notebook**

Open `run_analysis.ipynb` and **Run All**. It installs deps (optional cell) then runs:

```python
import run_analysis
code = run_analysis.main()
```

**3. Run From Codebench / IPython console**

If you already see an `In [ ]:` prompt, do **not** type `python run_analysis.py` (that is a shell command and raises `SyntaxError`). Prefer:

```python
import run_analysis
run_analysis.main()
```

Or:

```python
%run -e run_analysis.py
```

(`-e` ignores the normal script `sys.exit` so IPython does not show it as an error.)

### What happens when you run it

`run_analysis.py` is the only entrypoint. It checks that required files exist under `datasets/`, then imports and runs three modules from `analysis/` in order:

1. **`analysis/event_study.py` (event study)** — Compares sign-adjusted stock moves *before* vs *after* analyst upgrades/downgrades at 10 / 30 / 60 trading days (30-day primary). Tests whether prices move more before the rating than after (follow vs predict).
2. **`analysis/experiment1.py` (Exp 1)** — Uses recent pre-rating returns to predict whether the rating day is an upgrade or downgrade. Fits majority baseline, logistic regression, and random forest on a chronological train/test split.
3. **`analysis/experiment2.py` (Exp 2)** — Predicts whether the stock goes up or down *after* the rating. Compares a price-only model to the same model plus analyst features (direction + price-target change). Again majority / logistic regression / random forest, with a leakage guard so training outcomes do not overlap the test period.

Shared paths live in `analysis/paths.py`. Input is mainly `datasets/events_with_returns.csv`.

### Where results are written

All outputs are overwritten under `results/`:

| Output | Contents |
|---|---|
| `results/reproducibility_status.json` | PASS/FAIL for each step + overall (`PASS` expected) |
| `results/event_study_*.csv/.txt/.json` | Event-study tables and summary |
| `results/experiment1_*.csv/.txt/.json` | Exp 1 metrics and summary |
| `results/experiment2_*.csv/.txt/.json` | Exp 2 metrics and summary |
| `results/figures/` | Event-study plots (`event_study_before_after.png`, `signed_cumulative_paths_ci.png`) |

The console also prints each step’s PASS/FAIL and ends with `OVERALL: PASS` when successful.

### Dependencies
See `requirements.txt` (`pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`).  
`yfinance` is **optional** and only needed for the data-rebuild scripts below.

### Data
- Graded inputs: `datasets/` only (as-of **2026-12-04**)
- If `datasets/` is missing from the local package, download it from https://github.com/JasonGaneline/Equity-Analyst-Ratings (or the zip link above) and put it in the project root
- Incomplete post windows are excluded per horizon inside the analysis (no future prices required)
- No API keys

---

## Codebase map

The repo has four layers: **(1) graded analysis**, **(2) frozen data**, **(3) optional data rebuild**, and **(4) report / misc docs**.

### 1. Graded analysis (what graders run)

| File | Role |
|---|---|
| `run_analysis.py` | Single offline entrypoint. Checks `datasets/`, runs event study + Exp 1 + Exp 2, writes `results/`, prints PASS/FAIL. |
| `run_analysis.ipynb` | Same pipeline for Jupyter/Codebench (calls `run_analysis.main()`). |
| `requirements.txt` | Python dependencies for the graded path. |
| `analysis/paths.py` | Shared paths to `datasets/` and `results/`. |
| `analysis/event_study.py` | Sign-adjusted pre vs post tests at 10/30/60 days; ticker-clustered CIs; clean-before/after robustness; figures. |
| `analysis/experiment1.py` | Predict analyst-event direction from pre-report returns (majority / logistic regression / random forest; chronological split). |
| `analysis/experiment2.py` | Predict post-return sign; price-only vs analyst-augmented features; leakage guard on train windows; logistic regression / random forest. |

### 2. Frozen data and outputs

| Path | Role |
|---|---|
| `datasets/` | **Only** copy of graded analysis inputs (no duplicates elsewhere). |
| `datasets/events_with_returns.csv` | Main analysis table: one row per stock–day event with returns, completeness flags, overlap flags. |
| `datasets/event_days.csv` | Collapsed directional events (ticker × event_day). |
| `datasets/actions_week2_final.csv` | Cleaned analyst actions + descriptive rating tiers. |
| `datasets/prices_daily.csv` | Daily adjusted closes for 36 tickers + SPY. |
| `datasets/price_cutoffs.csv` / `price_metadata.json` | As-of date and last complete event_day per horizon. |
| `datasets/coverage_by_ticker.csv` | Per-ticker analyst coverage summary. |
| `datasets/return_missingness_by_horizon.csv` | How many events have complete pre/post windows. |
| `datasets/qa_reconciliation.csv` | Stage-by-stage row counts from cleaning. |
| `results/` | Tables/figures produced by `run_analysis.py` (overwritten each run). |
| `results/reproducibility_status.json` | PASS/FAIL summary for the graded run. |

### 3. Optional data rebuild (NOT required to grade)

Scripts under `scripts/` show how `datasets/` was built from Yahoo. They need network access and `yfinance`. Graders should **not** need them if `datasets/` is present.

| File | Role |
|---|---|
| `scripts/verify_analyst_data.py` | Pull Yahoo analyst actions; clean to 2023–2026; assign event days; collapse same-day reports; write intermediates + `datasets/event_days.csv`. |
| `scripts/finalize_analyst.py` | Add descriptive rating tiers; write `datasets/actions_week2_final.csv`; direction-0 audit + QA text under `data_check/`. |
| `scripts/build_prices.py` | Download daily prices; write `datasets/prices_daily.csv` and cutoff metadata; coverage diagnostic under `data_check/`. |
| `scripts/build_returns.py` | Join events to prices; compute return features and flags → `datasets/events_with_returns.csv`. |
| `scripts/eda_week2.py` | Descriptive EDA only; writes plots/tables under `data_check/` (not the graded formal analysis). |
| `scripts/check_prices.py` | Early Week 1 price-calendar diagnostic (superseded by `build_prices.py`; kept for reference). |
| `data_check/` | Rebuild intermediates and EDA/audits only (`yahoo_raw_*`, `actions_2023_on_clean`, `direction0_audit`, `eda_*`, etc.). |

Refresh order (optional):

```powershell
pip install yfinance requests
python scripts/verify_analyst_data.py
python scripts/finalize_analyst.py
python scripts/build_prices.py
python scripts/build_returns.py
python scripts/eda_week2.py
```

Reported graded results are defined by the frozen `datasets/` files shipped with the submission.

### 4. Report and course docs

| Path | Role |
|---|---|
| `report/CONTRIBUTION_STATEMENT.md` | Individual contributions (group requirement). |
| `report/` | Report packaging folder (final PDF goes here). |
| `report/CS439 Interim Report.pdf` | Interim submission draft. |
| `report/Prosposal - CS439.pdf` | Original project proposal. |
| `report/InterimReport.pdf` | Course interim-report guidelines. |
| `report/Data_Science_Project_Evaluation_Rubric.pdf` | Final project rubric / Codebench checklist. |
| `report/render_report.py` | Helper used to render an interim Markdown report to PDF (not part of graded analysis). |

---

## Research design (short)

- **Event study:** sign-adjusted pre vs post returns at 10/30/60 trading sessions (30-day primary).
- **Experiment 1:** pre returns → analyst action direction (+/−); majority baseline; logistic regression + random forest; chronological split.
- **Experiment 2:** post-return sign; price-only baseline vs analyst features; logistic regression + random forest; chronological split with label-window leakage guard (`train spy_pos + k < first_test_spy_pos`).
- Same-day reports collapsed to one stock-day event; overlap handled via clustered SEs + clean-before/after robustness cuts.

## Universe
36 tickers: hyperscalers (MSFT, GOOGL, AMZN, META), AI hardware (16), software (16). Analyst actions 2023-01-01 … 2026-10-31; prices through 2026-12-04 in the frozen file.
