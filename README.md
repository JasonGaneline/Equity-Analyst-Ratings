# Equity Analyst Ratings (CS439)

**Do sell-side analyst upgrades/downgrades and price-target revisions follow past price moves or predict future ones?**

By Jason Ganeline and Jonathan Dereka (Fall 2026).

## For graders (primary path — offline, no API keys)

Frozen CSVs in `datasets/` are sufficient. **Do not require live Yahoo Finance.**

```powershell
pip install -r requirements.txt
python run_analysis.py
```

This runs:
1. Formal event-study (sign-adjusted pre vs post returns, clustered CIs)
2. Experiment 1 — predict analyst direction from pre-report returns (majority / logistic regression / random forest)
3. Experiment 2 — predict post-return sign; price-only vs analyst-augmented (majority / logistic regression / random forest)

Outputs land in `results/` (tables + `results/figures/`).  
Status file: `results/reproducibility_status.json` (`overall: PASS` expected).

### Dependencies
See `requirements.txt` (`pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`).  
`yfinance` is **optional** and only needed for the data-rebuild scripts below.

### Data
- Graded inputs: `datasets/` only (as-of **2026-12-04**)
- Incomplete post windows are excluded per horizon inside the analysis (no future prices required)
- No API keys

---

## Codebase map

The repo has four layers: **(1) graded analysis**, **(2) frozen data**, **(3) optional data rebuild**, and **(4) report / misc docs**.

### 1. Graded analysis (what graders run)

| File | Role |
|---|---|
| `run_analysis.py` | Single offline entrypoint. Checks `datasets/`, runs event study + Exp 1 + Exp 2, writes `results/`, prints PASS/FAIL. |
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
