import yfinance as yf
import pandas as pd

GROUPS = {
    "hyperscaler": ["MSFT", "GOOGL", "AMZN", "META"],
    "ai_hardware": ["NVDA", "AMD", "AVGO", "MU", "MRVL", "TSM", "AMAT", "LRCX",
                    "KLAC", "QCOM", "INTC", "ANET", "SMCI", "DELL", "VRT", "CSCO"],
    "software": ["CRM", "NOW", "ADBE", "SNOW", "WDAY", "INTU", "DDOG", "MDB",
                 "TEAM", "HUBS", "ZS", "CRWD", "PANW", "OKTA", "PLTR", "ORCL"],
}
tickers = [t for ts in GROUPS.values() for t in ts]

spy = yf.Ticker("SPY").history(start="2023-01-01", end="2026-11-14", auto_adjust=True)
cal = spy.index.tz_localize(None).normalize()
cal_days = (pd.Timestamp("2026-11-13") - pd.Timestamp("2023-01-01")).days + 1
print(f"SPY trading days 2023-01-01 .. 2026-11-13: {len(cal)}")
print(f"first={cal.min().date()} last={cal.max().date()}")
print(f"Calendar days in range: {cal_days} (includes weekends/holidays)")

rows = []
for t in tickers:
    h = yf.Ticker(t).history(start="2023-01-01", end="2026-11-14", auto_adjust=True)
    if len(h) == 0:
        rows.append({"ticker": t, "n": 0, "first": None, "last": None,
                     "missing_vs_SPY": None, "null_close": None, "missing_examples": ""})
        continue
    idx = h.index.tz_localize(None).normalize()
    missing = cal.difference(idx)
    rows.append({
        "ticker": t,
        "n": len(h),
        "first": str(idx.min().date()),
        "last": str(idx.max().date()),
        "missing_vs_SPY": len(missing),
        "null_close": int(h["Close"].isna().sum()),
        "missing_examples": ",".join(str(d.date()) for d in missing[:5]),
    })

rep = pd.DataFrame(rows)
print("\nPer ticker:")
print(rep.to_string(index=False))
print("\nTickers with any missing trading days vs SPY:", int((rep["missing_vs_SPY"] > 0).sum()))
print("Tickers with null closes:", int((rep["null_close"] > 0).sum()))
print("All end on 2026-11-13?", bool((rep["last"] == "2026-11-13").all()))
print("All start on/before first trading day 2023-01-03?",
      bool((pd.to_datetime(rep["first"]) <= pd.Timestamp("2023-01-03")).all()))
