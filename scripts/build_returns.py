"""
build_returns.py -- Week 2 event-return features (CS439)

Joins stock-day events (datasets/event_days.csv) to daily adjusted closes
(datasets/prices_daily.csv) and computes, for day 0 = event_day with
P0 = adjusted close on event_day:

  Pre-k  = P0 / P(-k) - 1      ("did analysts follow?")
  Post-k = P(+k) / P0 - 1      ("did analysts predict?")   for k in {10,30,60}
  + matched SPY returns, excess returns, sign-adjusted returns
    (net_direction * return; NaN when net_direction == 0)
  + cumulative path P(t)/P0 - 1 for t = -60..+60 (for Weeks 3-4 plots)
  + pre-window volatility (stdev of daily returns over prior 30 sessions)
  + overlap flags: sessions since/until the neighboring event for the same
    ticker and horizon-matched clean-before / clean-after indicators
  + completeness flags per horizon (post windows for recent events are
    incomplete because Q1 2027 prices do not exist yet -- see build_prices.py)

No lookahead: pre features use only prices on/before event_day; post
returns are outcomes only. Missing windows are NaN + flag, never filled.

Outputs:
  datasets/events_with_returns.csv
  datasets/return_missingness_by_horizon.csv

Usage:
  python scripts/build_returns.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
HORIZONS = [10, 30, 60]
PATH = range(-60, 61)


def path_col(t):
    return f"cum_ret_{'m' if t < 0 else 'p'}{abs(t)}" if t != 0 else "cum_ret_0"


def ret(prices, pos, k, side):
    """side=+1 -> prices[pos+k]/prices[pos]-1 ; side=-1 -> prices[pos]/prices[pos-k]-1."""
    if pos is None or (isinstance(pos, float) and np.isnan(pos)):
        return np.nan, False
    pos = int(pos)
    if side == 1:
        j = pos + k
        if j >= len(prices) or np.isnan(prices[pos]) or np.isnan(prices[j]) or prices[pos] == 0:
            return np.nan, False
        return float(prices[j] / prices[pos] - 1), True
    j = pos - k
    if j < 0 or np.isnan(prices[pos]) or np.isnan(prices[j]) or prices[j] == 0:
        return np.nan, False
    return float(prices[pos] / prices[j] - 1), True


def main():
    DATASETS.mkdir(exist_ok=True)
    events = pd.read_csv(DATASETS / "event_days.csv")
    prices = pd.read_csv(DATASETS / "prices_daily.csv")
    events["event_day"] = pd.to_datetime(events["event_day"])
    prices["date"] = pd.to_datetime(prices["date"])

    # Per-ticker price arrays + date->position maps
    px = {}
    for t, g in prices.groupby("ticker"):
        g = g.sort_values("date")
        dates = pd.DatetimeIndex(g["date"])
        px[t] = {
            "dates": dates,
            "prices": g["adj_close"].to_numpy(dtype=float),
            "pos_of": {d: i for i, d in enumerate(dates)},
        }
    spy = px["SPY"]
    cal = spy["dates"]  # trading calendar actually returned

    # Overlap gaps on the SPY calendar (sessions), per ticker
    ev = events.copy()
    ev["spy_pos"] = cal.searchsorted(ev["event_day"].values)
    # searchsorted lands on event_day only if it is a session; verify:
    ev["event_is_session"] = cal[ev["spy_pos"].clip(upper=len(cal) - 1)] == ev["event_day"].values
    ev = ev.sort_values(["ticker", "spy_pos"]).reset_index(drop=True)
    ev["gap_prev"] = ev.groupby("ticker")["spy_pos"].diff()
    ev["gap_next"] = -ev.groupby("ticker")["spy_pos"].diff(-1)
    ev["min_gap"] = ev[["gap_prev", "gap_next"]].min(axis=1)

    rows = []
    for _, r in ev.iterrows():
        t = r["ticker"]
        ed = r["event_day"]
        info = px.get(t)
        p = info["pos_of"].get(ed) if info is not None else None
        sp = int(r["spy_pos"]) if bool(r["event_is_session"]) else None
        tp = info["prices"] if info is not None else np.array([])
        spp = spy["prices"]
        p0 = float(tp[p]) if p is not None and len(tp) > p else np.nan

        out = dict(r)
        out["price_pos"] = p if p is not None else np.nan
        out["event_day_in_prices"] = p is not None
        out["p0_adj_close"] = p0

        for k in HORIZONS:
            pre, pre_ok = ret(tp, p, k, -1)
            post, post_ok = ret(tp, p, k, +1)
            spre, spre_ok = ret(spp, sp, k, -1)
            spost, spost_ok = ret(spp, sp, k, +1)
            nd = int(r["net_direction"])
            out[f"pre_ret_{k}"] = pre
            out[f"post_ret_{k}"] = post
            out[f"spy_pre_ret_{k}"] = spre
            out[f"spy_post_ret_{k}"] = spost
            out[f"excess_pre_ret_{k}"] = pre - spre if (pre_ok and spre_ok) else np.nan
            out[f"excess_post_ret_{k}"] = post - spost if (post_ok and spost_ok) else np.nan
            out[f"sign_pre_ret_{k}"] = nd * pre if nd != 0 and pre_ok else np.nan
            out[f"sign_post_ret_{k}"] = nd * post if nd != 0 and post_ok else np.nan
            out[f"pre_complete_{k}"] = pre_ok
            out[f"post_complete_{k}"] = post_ok

        # Cumulative path -60..+60
        for tt in PATH:
            j = (p + tt) if p is not None else None
            if j is not None and 0 <= j < len(tp) and not np.isnan(p0) and p0 != 0 and not np.isnan(tp[j]):
                out[path_col(tt)] = float(tp[j] / p0 - 1)
            else:
                out[path_col(tt)] = np.nan

        # Pre-30 volatility: stdev of 30 daily returns ending at day 0
        if p is not None and p >= 30 and not np.isnan(p0):
            window = tp[p - 30:p + 1]
            daily = window[1:] / window[:-1] - 1
            out["vol_pre30"] = float(np.std(daily, ddof=1)) if len(daily) == 30 and not np.isnan(daily).any() else np.nan
        else:
            out["vol_pre30"] = np.nan

        # Overlap / cleanliness flags
        out["gap_prev_sessions"] = r["gap_prev"]
        out["gap_next_sessions"] = r["gap_next"]
        out["min_gap_sessions"] = r["min_gap"]
        for k in HORIZONS:
            out[f"clean_before_{k}"] = bool(pd.isna(r["gap_prev"]) or r["gap_prev"] > k)
            out[f"clean_after_{k}"] = bool(pd.isna(r["gap_next"]) or r["gap_next"] > k)
        rows.append(out)

    res = pd.DataFrame(rows)

    # Stable column order: event cols, positions, returns, path, vol, overlap
    base = ["ticker", "event_day", "n_reports", "n_pos", "n_neg", "n_rating_changes",
            "median_pt_chg", "group", "net_direction", "mixed",
            "spy_pos", "price_pos", "event_day_in_prices", "event_is_session", "p0_adj_close"]
    ret_cols = [c for c in res.columns if c not in base and not c.startswith("cum_ret_")
                and c not in ("gap_prev_sessions", "gap_next_sessions", "min_gap_sessions",
                              "vol_pre30") and not c.startswith("clean_")]
    path_cols = [path_col(t) for t in PATH]
    over_cols = ["gap_prev_sessions", "gap_next_sessions", "min_gap_sessions", "vol_pre30"] + \
                [c for c in res.columns if c.startswith("clean_")]
    res = res[base + ret_cols + path_cols + over_cols]
    res.to_csv(DATASETS / "events_with_returns.csv", index=False)

    # Missingness summary per horizon
    mrows = []
    for k in HORIZONS:
        mrows.append({
            "horizon_k": k,
            "n_events": len(res),
            "n_pre_complete": int(res[f"pre_complete_{k}"].sum()),
            "n_post_complete": int(res[f"post_complete_{k}"].sum()),
            "pct_post_complete": float(res[f"post_complete_{k}"].mean()),
            "n_both_complete": int((res[f"pre_complete_{k}"] & res[f"post_complete_{k}"]).sum()),
        })
    miss = pd.DataFrame(mrows)
    miss.to_csv(DATASETS / "return_missingness_by_horizon.csv", index=False)

    print(f"Events: {len(res):,} | event_day in ticker prices: {int(res['event_day_in_prices'].sum()):,}"
          f" | event_day is SPY session: {int(res['event_is_session'].sum()):,}")
    print("\nCompleteness by horizon:")
    print(miss.to_string(index=False))
    print("\nClean-flag counts (no neighbor within k sessions):")
    for k in HORIZONS:
        print(f"  k={k}: clean_before={int(res[f'clean_before_{k}'].sum()):,} "
              f"clean_after={int(res[f'clean_after_{k}'].sum()):,}")
    print(f"\nWrote events_with_returns.csv ({res.shape[0]:,} x {res.shape[1]}) "
          f"and return_missingness_by_horizon.csv")


if __name__ == "__main__":
    main()
