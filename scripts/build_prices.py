"""
build_prices.py -- Week 2 daily price pipeline (CS439)

Downloads daily adjusted closes for the 36-ticker universe + SPY and saves
a tidy price panel. This replaces the diagnostic-only check_prices.py as the
real price source for Weeks 2-4.

CRITICAL as-of handling (see README.md):
  The requested end date is far in the future (2027-03-31), but Yahoo only
  returns data through the latest actual close. On 2026-12-04 the file
  therefore ends in early Dec 2026 -- Q1 2027 prices do not exist yet and
  are never fabricated. The script records the as-of date (latest session
  actually returned) and computes, for each horizon k in {10,30,60}, the
  last event_day with a COMPLETE +k post window. Downstream code must
  exclude/flag incomplete windows; the final analysis must re-pull after
  the +60 buffer matures (late Jan 2027 for late-Oct 2026 events) or
  disclose the truncated sample.

Outputs:
  datasets/prices_daily.csv     ticker, date, adj_close, volume (36 tickers + SPY)
  datasets/price_cutoffs.csv    horizon k, as_of_date, last_complete_event_day_k
  datasets/price_metadata.json  requested window, as-of date, ticker list, row counts
  data_check/price_coverage.csv per-ticker n / first / last / missing vs SPY / nulls

Usage:
  pip install yfinance pandas
  python scripts/build_prices.py
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from verify_analyst_data import GROUPS

ROOT = Path(__file__).resolve().parents[1]
START_DATE = "2023-01-01"
REQUESTED_END = "2027-03-31"  # deliberately in the future; Yahoo returns only actuals
DATASETS = ROOT / "datasets"  # graded analysis inputs
BUILD = ROOT / "data_check"   # rebuild diagnostics only
HORIZONS = [10, 30, 60]


def download_one(ticker):
    import yfinance as yf

    h = yf.Ticker(ticker).history(start=START_DATE, end=REQUESTED_END, auto_adjust=True)
    if h is None or len(h) == 0:
        return pd.DataFrame(columns=["ticker", "date", "adj_close", "volume"])
    idx = h.index.tz_localize(None).normalize() if h.index.tz is not None else h.index.normalize()
    out = pd.DataFrame({
        "ticker": ticker,
        "date": idx,
        "adj_close": pd.to_numeric(h["Close"], errors="coerce").to_numpy(),
        "volume": pd.to_numeric(h["Volume"], errors="coerce").to_numpy() if "Volume" in h.columns else pd.NA,
    })
    return out


def main():
    DATASETS.mkdir(exist_ok=True)
    BUILD.mkdir(exist_ok=True)
    tickers = [t for ts in GROUPS.values() for t in ts]
    all_tickers = tickers + ["SPY"]

    frames, failures = [], []
    for t in all_tickers:
        try:
            df = download_one(t)
            if len(df) == 0:
                failures.append((t, "empty"))
            else:
                frames.append(df)
        except Exception as e:  # noqa: BLE001
            failures.append((t, repr(e)[:160]))
        time.sleep(0.2)  # be polite to Yahoo

    prices = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if prices.empty:
        raise SystemExit("No price data returned. Check connection / yfinance version.")

    prices = prices.sort_values(["ticker", "date"]).reset_index(drop=True)
    prices["date"] = pd.to_datetime(prices["date"]).dt.date.astype(str)
    prices.to_csv(DATASETS / "prices_daily.csv", index=False)

    # Trading calendar = SPY dates actually returned (never assumed future dates)
    spy = prices[prices["ticker"] == "SPY"]["date"]
    cal = pd.DatetimeIndex(pd.to_datetime(spy)).sort_values()
    as_of = cal.max()
    cal_set = set(cal)

    rows = []
    for t in all_tickers:
        sub = prices[prices["ticker"] == t]
        if len(sub) == 0:
            rows.append({"ticker": t, "n": 0, "first": None, "last": None,
                         "missing_vs_SPY": None, "null_adj_close": None,
                         "missing_examples": ""})
            continue
        dates = pd.DatetimeIndex(pd.to_datetime(sub["date"]))
        missing = cal.difference(dates)
        rows.append({
            "ticker": t,
            "n": len(sub),
            "first": str(dates.min().date()),
            "last": str(dates.max().date()),
            "missing_vs_SPY": len(missing),
            "null_adj_close": int(sub["adj_close"].isna().sum()),
            "missing_examples": ",".join(str(d.date()) for d in missing[:5]),
        })
    cov = pd.DataFrame(rows)
    cov.to_csv(BUILD / "price_coverage.csv", index=False)

    # Dynamic completeness cutoffs: last event_day with a full +k window
    cut_rows = []
    for k in HORIZONS:
        if len(cal) > k:
            cutoff = cal[len(cal) - 1 - k]
        else:
            cutoff = cal.min()
        cut_rows.append({
            "horizon_k": k,
            "as_of_date": str(as_of.date()),
            "last_complete_event_day": str(cutoff.date()),
            "note": f"event_day + {k} sessions must be <= as_of_date (SPY calendar actually returned)",
        })
    cutoffs = pd.DataFrame(cut_rows)
    cutoffs.to_csv(DATASETS / "price_cutoffs.csv", index=False)

    meta = {
        "requested_start": START_DATE,
        "requested_end": REQUESTED_END,
        "as_of_date": str(as_of.date()),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tickers": all_tickers,
        "n_tickers": len(all_tickers),
        "failures": failures,
        "n_price_rows": int(len(prices)),
        "spy_n_sessions": int(len(cal)),
        "spy_first": str(cal.min().date()),
        "spy_last": str(cal.max().date()),
        "cutoffs": cut_rows,
        "warning": "Requested end is in the future; Yahoo returns only actual closes. "
                   "Post windows beyond as_of_date do not exist yet and must be flagged, not filled.",
    }
    (DATASETS / "price_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Tickers: {len(all_tickers)} | failures: {failures if failures else 'none'}")
    print(f"Price rows: {len(prices):,} | SPY sessions: {len(cal):,} "
          f"({cal.min().date()} .. {cal.max().date()})  <-- as-of date")
    print("\nPer-ticker coverage (tail):")
    print(cov.tail(8).to_string(index=False))
    print("\nCompleteness cutoffs (last event_day with a full +k window):")
    print(cutoffs.to_string(index=False))
    print(f"\nWrote datasets/prices_daily.csv, price_cutoffs.csv, price_metadata.json")
    print(f"Wrote data_check/price_coverage.csv")


if __name__ == "__main__":
    main()
