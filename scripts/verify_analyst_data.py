"""
verify_analyst_data.py  --  CS439 data-access check (Week 1)

Answers the professor's question: can we get enough historical analyst actions,
with timestamps and price-target revisions, for free?

What it does
  1. Pulls Yahoo Finance analyst actions (yfinance `upgrades_downgrades`) for every
     ticker in the universe and keeps 2023-01-01 .. END_DATE.
  2. Reports, per ticker and per group:
       - number of actions, and how many are true upgrades/downgrades
       - % with a usable price target (new AND prior, so % change can be computed)
       - timestamp quality: % with a real time-of-day, and pre-market / intraday /
         after-hours split (US/Eastern)
       - duplicates and same-stock-same-day clustering
  3. Optionally probes Finnhub and Massive (Benzinga) if API keys are set, so you
     can record exactly what each source returns on your account.
  4. Prints a PASS / FALLBACK verdict and writes CSVs to ./data_check/

Usage
  pip install yfinance pandas requests
  python scripts/verify_analyst_data.py
  # optional probes:
  FINNHUB_API_KEY=xxx MASSIVE_API_KEY=yyy python scripts/verify_analyst_data.py
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
START_DATE = "2023-01-01"
END_DATE = "2026-10-31"          # leave room for +60 trading-day post windows
OUT = ROOT / "data_check"        # rebuild intermediates (raw/clean)
DATASETS = ROOT / "datasets"     # graded analysis inputs (no duplicates)

# --- Universe (edit to match your final list; chosen by business type as of Jan 2023) ---
GROUPS = {
    "hyperscaler": ["MSFT", "GOOGL", "AMZN", "META"],
    "ai_hardware": ["NVDA", "AMD", "AVGO", "MU", "MRVL", "TSM", "AMAT", "LRCX",
                    "KLAC", "QCOM", "INTC", "ANET", "SMCI", "DELL", "VRT", "CSCO"],
    "software":    ["CRM", "NOW", "ADBE", "SNOW", "WDAY", "INTU", "DDOG", "MDB",
                    "TEAM", "HUBS", "ZS", "CRWD", "PANW", "OKTA", "PLTR", "ORCL"],
}

# Thresholds for the verdict (tune if you like)
MIN_TOTAL_ACTIONS = 3000          # all actions incl. maintains/reiterates
MIN_RATING_CHANGES = 300          # true upgrades + downgrades (the fallback sample)
MIN_PT_COVERAGE = 0.60            # share of actions with new AND prior target


# ----------------------------------------------------------------------------------
# Pulling
# ----------------------------------------------------------------------------------
def pull_yahoo(tickers):
    import yfinance as yf
    frames, failures = [], []
    for t in tickers:
        try:
            df = yf.Ticker(t).upgrades_downgrades
            if df is None or len(df) == 0:
                failures.append((t, "empty"))
                continue
            df = df.reset_index()
            df["ticker"] = t
            frames.append(df)
        except Exception as e:                       # noqa: BLE001
            failures.append((t, repr(e)[:120]))
        time.sleep(0.4)                              # be polite to Yahoo
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return raw, failures


def normalize_yahoo(raw):
    """Yahoo columns -> one tidy schema shared with any other source."""
    df = raw.rename(columns={
        "GradeDate": "ts", "Firm": "firm", "ToGrade": "to_grade",
        "FromGrade": "from_grade", "Action": "action",
        "priceTargetAction": "pt_action", "currentPriceTarget": "pt_new",
        "priorPriceTarget": "pt_prior",
    })
    for c in ["pt_action", "pt_new", "pt_prior"]:
        if c not in df.columns:
            df[c] = pd.NA
    ts = pd.to_datetime(df["ts"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")                # Yahoo epochs are UTC
    ts = ts.dt.tz_convert("UTC")
    # A stamp at exactly 00:00:00 UTC is almost certainly date-only. Converting it to
    # Eastern would turn it into ~8pm the PREVIOUS day and misfile it as after-close,
    # so keep the UTC calendar date and flag it instead.
    df["date_only"] = (ts.dt.hour == 0) & (ts.dt.minute == 0) & (ts.dt.second == 0)
    et = ts.dt.tz_convert("America/New_York")
    as_date = ts.dt.tz_localize(None).dt.normalize().dt.tz_localize("America/New_York")
    df["ts_et"] = et.where(~df["date_only"], as_date)
    df["pt_new"] = pd.to_numeric(df["pt_new"], errors="coerce").where(lambda s: s > 0)
    df["pt_prior"] = pd.to_numeric(df["pt_prior"], errors="coerce").where(lambda s: s > 0)
    df["source"] = "yahoo"
    keep = ["source", "ticker", "ts_et", "date_only", "firm", "action", "from_grade", "to_grade",
            "pt_action", "pt_prior", "pt_new"]
    return df[keep]


# ----------------------------------------------------------------------------------
# Event construction helpers (reuse these in the real pipeline)
# ----------------------------------------------------------------------------------
def classify_direction(df):
    """+1 / -1 / 0 using the proposal's rule: rating change beats target change."""
    a = df["action"].astype(str).str.lower()
    rating = a.map({"up": 1, "down": -1}).fillna(0)
    pt_chg = (df["pt_new"] / df["pt_prior"] - 1)
    pt_sign = pt_chg.apply(lambda x: 0 if pd.isna(x) or x == 0 else (1 if x > 0 else -1))
    out = rating.where(rating != 0, pt_sign)
    return out.astype(int), pt_chg


def session_bucket(ts_et, date_only):
    """Where in the US trading day the report landed."""
    t = ts_et.dt.hour * 60 + ts_et.dt.minute
    has_time = ~date_only
    bucket = pd.Series("no_time", index=ts_et.index)
    bucket[has_time & (t < 9 * 60 + 30)] = "pre_market"
    bucket[has_time & (t >= 9 * 60 + 30) & (t < 16 * 60)] = "intraday"
    bucket[has_time & (t >= 16 * 60)] = "after_close"
    return bucket


def assign_event_day(df, trading_days):
    """
    Day 0 = first session whose CLOSE could reflect the report.
      pre_market / intraday / no_time -> same calendar day (rolled forward if not a session)
      after_close                     -> next session
    For no_time and intraday rows we later treat [0, +1] as a buffer (see README notes).
    """
    td = pd.DatetimeIndex(sorted(trading_days)).normalize()
    d = df["ts_et"].dt.tz_localize(None).dt.normalize()
    d = d + pd.to_timedelta((df["session"] == "after_close").astype(int), unit="D")
    idx = td.searchsorted(d.values, side="left")
    idx = idx.clip(max=len(td) - 1)
    return pd.Series(td[idx], index=df.index)


def collapse_to_event_days(ev):
    """
    One row per (ticker, event_day). Multiple reports on the same stock-day are
    merged so a pile-on after earnings counts once, not ten times.
    """
    g = ev.groupby(["ticker", "event_day"])
    out = g.agg(
        n_reports=("direction", "size"),
        n_pos=("direction", lambda s: (s > 0).sum()),
        n_neg=("direction", lambda s: (s < 0).sum()),
        n_rating_changes=("action", lambda s: s.astype(str).str.lower().isin(["up", "down"]).sum()),
        median_pt_chg=("pt_chg", "median"),
        group=("group", "first"),
    ).reset_index()
    net = out["n_pos"] - out["n_neg"]
    out["net_direction"] = net.clip(-1, 1)
    out["mixed"] = (out["n_pos"] > 0) & (out["n_neg"] > 0)
    return out


def overlap_stats(event_days, trading_days, window=30):
    """Share of event-days that have another event for the same stock within +/- window sessions."""
    td = pd.DatetimeIndex(sorted(trading_days)).normalize()
    pos = pd.Series(td.searchsorted(event_days["event_day"].values), index=event_days.index)
    ed = event_days.assign(pos=pos).sort_values(["ticker", "pos"])
    gap_prev = ed.groupby("ticker")["pos"].diff()
    gap_next = -ed.groupby("ticker")["pos"].diff(-1)
    overlapped = (gap_prev <= window) | (gap_next <= window)
    isolated_prior = gap_prev.isna() | (gap_prev > window)
    return overlapped.mean(), isolated_prior.sum()


# ----------------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------------
def coverage_report(df):
    a = df["action"].astype(str).str.lower()
    rep = df.assign(
        is_rating_change=a.isin(["up", "down"]),
        has_pt_new=df["pt_new"].notna(),
        has_pt_both=df["pt_new"].notna() & df["pt_prior"].notna(),
        has_time=df["session"] != "no_time",
    ).groupby(["group", "ticker"]).agg(
        n_actions=("firm", "size"),
        n_rating_changes=("is_rating_change", "sum"),
        pct_pt_new=("has_pt_new", "mean"),
        pct_pt_both=("has_pt_both", "mean"),
        pct_has_time=("has_time", "mean"),
        first=("ts_et", "min"),
        last=("ts_et", "max"),
    )
    return rep


def probe_finnhub(key):
    import requests
    r = requests.get("https://finnhub.io/api/v1/stock/upgrade-downgrade",
                     params={"symbol": "NVDA", "from": START_DATE, "to": END_DATE, "token": key},
                     timeout=20)
    body = r.text[:200].replace("\n", " ")
    n = len(r.json()) if r.ok and r.text.startswith("[") else 0
    return f"HTTP {r.status_code}, rows={n}, body starts: {body}"


def probe_massive(key):
    import requests
    r = requests.get("https://api.massive.com/benzinga/v1/ratings",
                     params={"ticker": "NVDA", "date.gte": START_DATE, "limit": 5, "apiKey": key},
                     timeout=20)
    return f"HTTP {r.status_code}, body starts: {r.text[:200]}"


def main():
    OUT.mkdir(exist_ok=True)
    DATASETS.mkdir(exist_ok=True)
    tickers = [t for ts in GROUPS.values() for t in ts]
    group_of = {t: g for g, ts in GROUPS.items() for t in ts}

    print(f"Pulling Yahoo analyst actions for {len(tickers)} tickers ...")
    raw, failures = pull_yahoo(tickers)
    if raw.empty:
        sys.exit("No data returned from Yahoo. Check your connection / yfinance version "
                 "(pip install -U yfinance) and rerun.")
    raw.to_csv(OUT / "yahoo_raw_all_history.csv", index=False)
    print("Raw Yahoo columns:", list(raw.columns))

    df = normalize_yahoo(raw)
    df = df[(df["ts_et"] >= pd.Timestamp(START_DATE, tz="America/New_York")) &
            (df["ts_et"] <= pd.Timestamp(END_DATE, tz="America/New_York") + pd.Timedelta(days=1))]
    df["group"] = df["ticker"].map(group_of)
    df["session"] = session_bucket(df["ts_et"], df["date_only"])

    n_before = len(df)
    df = df.drop_duplicates(subset=["ticker", "firm", "ts_et", "action", "to_grade", "pt_new"])
    n_dupes = n_before - len(df)

    df["direction"], df["pt_chg"] = classify_direction(df)

    # Trading calendar from SPY
    import yfinance as yf
    spy = yf.Ticker("SPY").history(start=START_DATE, end="2027-03-31", auto_adjust=True)
    trading_days = spy.index.tz_localize(None).normalize()
    df["event_day"] = assign_event_day(df, trading_days)
    df.to_csv(OUT / "actions_2023_on_clean.csv", index=False)

    rep = coverage_report(df)
    rep.to_csv(DATASETS / "coverage_by_ticker.csv")

    usable = df[df["direction"] != 0]
    ev = collapse_to_event_days(usable)
    ev.to_csv(DATASETS / "event_days.csv", index=False)
    overlap30, isolated30 = overlap_stats(ev, trading_days, window=30)

    # ---------------- Summary ----------------
    n_total = len(df)
    n_rc = df["action"].astype(str).str.lower().isin(["up", "down"]).sum()
    pt_both = (df["pt_new"].notna() & df["pt_prior"].notna()).mean()
    print("\n================ SUMMARY ================")
    print(f"Window: {START_DATE} .. {END_DATE}")
    print(f"Tickers with no data: {failures if failures else 'none'}")
    print(f"Actions (all types):            {n_total:,}")
    print(f"  true upgrades/downgrades:     {n_rc:,}")
    print(f"  usable (rating or PT moved):  {len(usable):,}")
    print(f"  exact duplicates removed:     {n_dupes:,}")
    print(f"Price target new+prior present: {pt_both:.1%}")
    print("Action mix:\n" + df["action"].value_counts().to_string())
    print("Timestamp / session mix:\n" + df["session"].value_counts(normalize=True).round(3).to_string())
    print(f"\nEvent-days (stock x day):       {len(ev):,}")
    print(f"  reports per event-day (mean): {ev['n_reports'].mean():.2f}")
    print(f"  event-days with >1 report:    {(ev['n_reports'] > 1).mean():.1%}")
    print(f"  mixed-direction event-days:   {ev['mixed'].mean():.1%}")
    print(f"  overlap w/ another event +/-30 sessions: {overlap30:.1%}")
    print(f"  event-days with no prior event in 30 sessions: {isolated30:,}")
    print("\nBy group:")
    print(rep.groupby("group")[["n_actions", "n_rating_changes"]].sum().to_string())
    print(ev.groupby("group")["n_reports"].agg(["size", "mean"]).rename(
        columns={"size": "event_days", "mean": "reports_per_day"}).round(2).to_string())

    print("\nEarliest action per ticker (check history reaches Jan 2023):")
    print(rep["first"].dt.date.sort_values().to_string())

    # ---------------- Optional probes ----------------
    for name, env, fn in [("Finnhub", "FINNHUB_API_KEY", probe_finnhub),
                          ("Massive/Benzinga", "MASSIVE_API_KEY", probe_massive)]:
        key = os.environ.get(env)
        if key:
            try:
                print(f"\n{name} probe: {fn(key)}")
            except Exception as e:                   # noqa: BLE001
                print(f"\n{name} probe failed: {e!r}")

    # ---------------- Verdict ----------------
    print("\n================ VERDICT ================")
    if n_total >= MIN_TOTAL_ACTIONS and pt_both >= MIN_PT_COVERAGE:
        print("PASS: run the full design (ratings + price-target revisions) on Yahoo data.")
    elif n_rc >= MIN_RATING_CHANGES:
        print("FALLBACK: price targets too sparse -> run the upgrade/downgrade-only design.")
    else:
        print("BLOCKED: too few rating changes -> widen universe or buy 1 month of Benzinga via Massive.")
    print(f"Intermediates written to {OUT.resolve()}")
    print(f"Graded inputs written to {DATASETS.resolve()}")


if __name__ == "__main__":
    main()
