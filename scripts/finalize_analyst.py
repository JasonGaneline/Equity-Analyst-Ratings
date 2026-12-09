"""
finalize_analyst.py -- Week 2 analyst cleaning finalization (CS439)

Reads Week 1 intermediates in data_check/ and produces the final Week 2
analyst layer WITHOUT re-pulling from Yahoo:

  datasets/actions_week2_final.csv   all cleaned actions + standardized tiers
  datasets/qa_reconciliation.csv     stage-by-stage row reconciliation
  data_check/direction0_audit.csv    actions with direction == 0 (excluded from events)
  data_check/qa_summary.txt          human-readable QA summary

Decisions (see README.md):
  - Event direction is NOT redefined here. It stays as in verify_analyst_data.py:
    Yahoo Action (up/down) beats price-target sign; direction==0 means neither moved.
  - Standardized rating tiers are a descriptive layer only. They do not define
    upgrades/downgrades (that would invent cross-firm comparisons). Raw labels
    (from_grade / to_grade) are always preserved.
  - Ambiguous labels (Mixed, missing) are flagged, never forced into a tier.

Usage:
  python scripts/finalize_analyst.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "data_check"   # rebuild intermediates / audits
DATASETS = ROOT / "datasets"  # graded analysis inputs

# --- Deterministic rating-label -> tier map (descriptive only) ---
BULLISH = {
    "Strong Buy", "Buy", "Overweight", "Outperform", "Outperformer",
    "Sector Outperform", "Market Outperform", "Positive", "Accumulate",
}
NEUTRAL = {
    "Hold", "Neutral", "Equal-Weight", "Market Perform", "Sector Perform",
    "In-Line", "Peer Perform", "Perform", "Sector Weight",
}
BEARISH = {
    "Sell", "Underweight", "Underperform", "Market Underperform",
    "Reduce", "Negative",
}
TIER_SCORE = {"bullish": 1, "neutral": 0, "bearish": -1}


def to_tier(label):
    if pd.isna(label):
        return "missing"
    s = str(label).strip()
    if s in BULLISH:
        return "bullish"
    if s in NEUTRAL:
        return "neutral"
    if s in BEARISH:
        return "bearish"
    return "ambiguous"  # e.g. Mixed; never forced


def main():
    BUILD.mkdir(exist_ok=True)
    DATASETS.mkdir(exist_ok=True)

    raw = pd.read_csv(BUILD / "yahoo_raw_all_history.csv")
    clean = pd.read_csv(BUILD / "actions_2023_on_clean.csv")
    events = pd.read_csv(DATASETS / "event_days.csv")

    df = clean.copy()
    df["to_grade_tier"] = df["to_grade"].map(to_tier)
    df["from_grade_tier"] = df["from_grade"].map(to_tier)
    df["to_tier_score"] = df["to_grade_tier"].map(TIER_SCORE)
    df["from_tier_score"] = df["from_grade_tier"].map(TIER_SCORE)
    df["tier_change"] = df["to_tier_score"] - df["from_tier_score"]
    df["has_pt_both"] = df["pt_new"].notna() & df["pt_prior"].notna()
    df["has_pt_new"] = df["pt_new"].notna()
    df["in_analysis"] = df["direction"] != 0

    df.to_csv(DATASETS / "actions_week2_final.csv", index=False)

    audit = df[df["direction"] == 0].copy()
    audit.to_csv(BUILD / "direction0_audit.csv", index=False)

    # --- QA: unmapped labels must be only Mixed/missing ---
    all_labels = set(df["to_grade"].dropna().unique()) | set(df["from_grade"].dropna().unique())
    mapped = BULLISH | NEUTRAL | BEARISH
    unmapped = sorted(all_labels - mapped)
    assert unmapped == ["Mixed"], f"Unexpected unmapped labels: {unmapped}"

    n_raw = len(raw)
    n_clean = len(df)
    n_directional = int(df["in_analysis"].sum())
    n_zero = int((df["direction"] == 0).sum())
    n_events = len(events)
    n_rating_changes = int(df["action"].astype(str).str.lower().isin(["up", "down"]).sum())
    pt_both = float(df["has_pt_both"].mean())

    recon = pd.DataFrame([
        {"stage": "raw_yahoo_rows", "count": n_raw,
         "note": "yahoo_raw_all_history.csv (full Yahoo history, pre-window)"},
        {"stage": "cleaned_window_rows", "count": n_clean,
         "note": "actions_2023_on_clean.csv (2023-01-01..2026-10-31, deduped in verify_analyst_data.py)"},
        {"stage": "directional_actions", "count": n_directional,
         "note": "direction != 0 (rating change or price-target move)"},
        {"stage": "direction_zero_actions", "count": n_zero,
         "note": "direction == 0; kept in direction0_audit.csv, excluded from event sample"},
        {"stage": "true_rating_changes", "count": n_rating_changes,
         "note": "action in {up, down} (fallback sample)"},
        {"stage": "event_days", "count": n_events,
         "note": "event_days.csv: one row per (ticker, event_day) from directional actions"},
    ])
    recon.to_csv(DATASETS / "qa_reconciliation.csv", index=False)

    lines = []
    lines.append("Week 2 analyst QA summary")
    lines.append("==========================")
    lines.append(f"Raw Yahoo rows:              {n_raw:,}")
    lines.append(f"Cleaned window rows:         {n_clean:,}")
    lines.append(f"Directional actions:         {n_directional:,} ({n_directional / n_clean:.1%})")
    lines.append(f"Direction == 0 (audit file): {n_zero:,} ({n_zero / n_clean:.1%})")
    lines.append(f"True upgrades/downgrades:    {n_rating_changes:,}")
    lines.append(f"Event-days (stock x day):    {n_events:,}")
    lines.append(f"Price target new+prior:      {pt_both:.1%}")
    lines.append(f"Date-only timestamps:        {int(df['date_only'].sum()):,} (session=no_time)")
    lines.append("")
    lines.append("Action mix:")
    lines.append(df["action"].value_counts().to_string())
    lines.append("")
    lines.append("Session mix:")
    lines.append(df["session"].value_counts(normalize=True).round(3).to_string())
    lines.append("")
    lines.append("Direction mix:")
    lines.append(df["direction"].value_counts().to_string())
    lines.append("")
    lines.append("To-grade tier mix:")
    lines.append(df["to_grade_tier"].value_counts().to_string())
    lines.append("")
    lines.append("From-grade tier mix:")
    lines.append(df["from_grade_tier"].value_counts().to_string())
    lines.append("")
    lines.append(f"Unmapped labels (must be Mixed only): {unmapped}")
    lines.append(f"Ambiguous to_grade rows: {int((df['to_grade_tier'] == 'ambiguous').sum())}")
    lines.append(f"Missing from_grade rows: {int((df['from_grade_tier'] == 'missing').sum())}")
    (BUILD / "qa_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"\nWrote: datasets/actions_week2_final.csv ({len(df):,} rows), "
          f"data_check/direction0_audit.csv ({len(audit):,} rows), "
          f"datasets/qa_reconciliation.csv, data_check/qa_summary.txt")


if __name__ == "__main__":
    main()
