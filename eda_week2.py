"""
eda_week2.py -- Week 2 exploratory analysis (CS439)

Descriptive only: coverage, timestamps/sessions, clustering/overlap, price
missingness, and preliminary sign-adjusted before/after means by group.
Formal significance tests, confidence intervals, final plots, and ML models
belong to Weeks 3-4 and are NOT done here.

Outputs (data_check/):
  eda_summary.txt                  narrative summary (also printed)
  eda_coverage_by_group.csv        actions/events/rating-changes/PT coverage by group
  eda_before_after_by_group.csv    descriptive sign-adjusted pre/post means by group x horizon
  eda_overlap_summary.csv          gap distribution + clean-flag counts
  eda_price_missingness.csv        return completeness by horizon
  figures/*.png                    descriptive charts (if matplotlib available)

Usage:
  python eda_week2.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data_check")
FIG = OUT / "figures"
HORIZONS = [10, 30, 60]


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)

    actions = pd.read_csv(OUT / "actions_week2_final.csv")
    events = pd.read_csv(OUT / "event_days.csv")
    evr = pd.read_csv(OUT / "events_with_returns.csv")
    missing = pd.read_csv(OUT / "return_missingness_by_horizon.csv")
    cutoffs = pd.read_csv(OUT / "price_cutoffs.csv")

    # ---- Coverage by group ----
    cov = actions.groupby("group").agg(
        n_actions=("firm", "size"),
        n_rating_changes=("action", lambda s: s.astype(str).str.lower().isin(["up", "down"]).sum()),
        pct_pt_both=("has_pt_both", "mean"),
        pct_directional=("in_analysis", "mean"),
    ).reset_index()
    ev_g = events.groupby("group").agg(
        n_event_days=("ticker", "size"),
        mean_reports_per_day=("n_reports", "mean"),
        pct_mixed=("mixed", "mean"),
    ).reset_index()
    cov = cov.merge(ev_g, on="group", how="left")
    cov.to_csv(OUT / "eda_coverage_by_group.csv", index=False)

    # ---- Descriptive before/after (sign-adjusted), by group x horizon ----
    ba_rows = []
    for (grp, k), g in [(("all", k), evr[evr[f"pre_complete_{k}"] & evr[f"post_complete_{k}"]]) for k in HORIZONS]:
        pass  # placeholder to keep structure clear; real loop below
    for grp in ["all"] + sorted(evr["group"].unique()):
        sub_all = evr if grp == "all" else evr[evr["group"] == grp]
        for k in HORIZONS:
            g = sub_all[sub_all[f"pre_complete_{k}"] & sub_all[f"post_complete_{k}"]]
            ba_rows.append({
                "group": grp,
                "horizon_k": k,
                "n_both_complete": len(g),
                "mean_sign_pre": float(g[f"sign_pre_ret_{k}"].mean()) if len(g) else np.nan,
                "mean_sign_post": float(g[f"sign_post_ret_{k}"].mean()) if len(g) else np.nan,
                "mean_pre": float(g[f"pre_ret_{k}"].mean()) if len(g) else np.nan,
                "mean_post": float(g[f"post_ret_{k}"].mean()) if len(g) else np.nan,
                "mean_spy_pre": float(g[f"spy_pre_ret_{k}"].mean()) if len(g) else np.nan,
                "mean_spy_post": float(g[f"spy_post_ret_{k}"].mean()) if len(g) else np.nan,
            })
    ba = pd.DataFrame(ba_rows)
    ba.to_csv(OUT / "eda_before_after_by_group.csv", index=False)

    # ---- Overlap summary ----
    gap = evr["min_gap_sessions"].dropna()
    orows = [{"stat": "min_gap_sessions", "value": v} for v in [
        f"median={gap.median():.0f}", f"mean={gap.mean():.2f}",
        f"p90={gap.quantile(0.9):.0f}", f"max={gap.max():.0f}",
        f"n_events={len(gap):,}"]]
    for k in HORIZONS:
        orows.append({"stat": f"clean_before_{k}", "value": int(evr[f"clean_before_{k}"].sum())})
        orows.append({"stat": f"clean_after_{k}", "value": int(evr[f"clean_after_{k}"].sum())})
    orows.append({"stat": "n_reports_mean", "value": float(evr["n_reports"].mean())})
    orows.append({"stat": "pct_multi_report_day", "value": float((evr["n_reports"] > 1).mean())})
    orows.append({"stat": "pct_mixed_day", "value": float(evr["mixed"].mean())})
    overlap = pd.DataFrame(orows)
    overlap.to_csv(OUT / "eda_overlap_summary.csv", index=False)
    missing.to_csv(OUT / "eda_price_missingness.csv", index=False)

    # ---- Figures (descriptive) ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # 1. Sign-adjusted before vs after by group (30-day focus + all horizons in title)
        plot_df = ba[ba["group"] != "all"].copy()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = np.arange(len(plot_df))
        w = 0.38
        ax.bar(x - w / 2, plot_df["mean_sign_pre"] * 100, w, label="Sign-adjusted pre")
        ax.bar(x + w / 2, plot_df["mean_sign_post"] * 100, w, label="Sign-adjusted post")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r.group}\nk={r.horizon_k}" for r in plot_df.itertuples()], fontsize=8)
        ax.set_ylabel("Mean sign-adjusted return (%)")
        ax.set_title("Descriptive sign-adjusted before/after means by group x horizon (EDA only)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIG / "sign_before_after_by_group.png", dpi=130)
        plt.close(fig)

        # 2. Reports per event-day distribution
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(evr["n_reports"].clip(upper=30), bins=30)
        ax.set_xlabel("Reports on stock-day (clipped at 30)")
        ax.set_ylabel("Event-days")
        ax.set_title("Same-day clustering: reports per event-day")
        fig.tight_layout()
        fig.savefig(FIG / "n_reports_distribution.png", dpi=130)
        plt.close(fig)

        # 3. Gap to nearest neighboring event
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(gap.clip(upper=60), bins=30)
        ax.set_xlabel("Sessions to nearest other event, same ticker (clipped at 60)")
        ax.set_ylabel("Event-days")
        ax.set_title("Overlap: gap to nearest neighboring event")
        fig.tight_layout()
        fig.savefig(FIG / "gap_distribution.png", dpi=130)
        plt.close(fig)

        # 4. Mean signed cumulative path by group (descriptive)
        signed = evr[evr["net_direction"] != 0].copy()
        path_cols = [c for c in evr.columns if c.startswith("cum_ret_")]
        ts = np.arange(-60, 61)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for grp, g in signed.groupby("group"):
            means = (g[path_cols].to_numpy() * g[["net_direction"]].to_numpy()).mean(axis=0) * 100
            ax.plot(ts, means, label=grp)
        ax.axhline(0, color="gray", lw=0.8)
        ax.axvline(0, color="gray", lw=0.8)
        ax.set_xlabel("Trading days relative to event_day (0)")
        ax.set_ylabel("Mean signed cumulative return (%)")
        ax.set_title("Descriptive signed cumulative paths by group (EDA only)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIG / "signed_cumulative_paths_by_group.png", dpi=130)
        plt.close(fig)
        fig_note = "4 figures written to data_check/figures/"
    except Exception as e:  # noqa: BLE001
        fig_note = f"figures skipped ({e!r})"

    # ---- Narrative summary ----
    L = []
    L.append("Week 2 EDA summary (descriptive only -- no significance tests yet)")
    L.append("=====================================================================")
    L.append(f"Cleaned actions: {len(actions):,} | Event-days: {len(events):,} | "
             f"Events with returns: {len(evr):,}")
    L.append(f"As-of price date: {cutoffs['as_of_date'].iloc[0]} | "
             f"Last complete event_day: +10={cutoffs.loc[cutoffs.horizon_k == 10, 'last_complete_event_day'].iloc[0]}, "
             f"+30={cutoffs.loc[cutoffs.horizon_k == 30, 'last_complete_event_day'].iloc[0]}, "
             f"+60={cutoffs.loc[cutoffs.horizon_k == 60, 'last_complete_event_day'].iloc[0]}")
    L.append("")
    L.append("Coverage by group:")
    L.append(cov.to_string(index=False))
    L.append("")
    L.append("Descriptive sign-adjusted before/after means (all groups):")
    L.append(ba[ba["group"] == "all"][["horizon_k", "n_both_complete", "mean_sign_pre", "mean_sign_post"]].to_string(index=False))
    L.append("")
    L.append("Overlap: median gap to nearest event = "
             f"{gap.median():.0f} sessions; clean-before/after at k=60: "
             f"{int(evr['clean_before_60'].sum())} events each side. "
             f"Multi-report days: {(evr['n_reports'] > 1).mean():.1%}; mixed days: {evr['mixed'].mean():.1%}.")
    L.append("")
    L.append("Price/return completeness by horizon:")
    L.append(missing.to_string(index=False))
    L.append("")
    L.append("Timestamps: pre-market "
             f"{(actions['session'] == 'pre_market').mean():.1%}, intraday "
             f"{(actions['session'] == 'intraday').mean():.1%}, after-close "
             f"{(actions['session'] == 'after_close').mean():.1%}; "
             f"date-only {int(actions['date_only'].sum()):,} rows.")
    L.append("")
    L.append(fig_note)
    L.append("NOTE: before/after numbers above are EDA descriptives. Formal tests, CIs,")
    L.append("and ML models are Weeks 3-4.")
    (OUT / "eda_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
