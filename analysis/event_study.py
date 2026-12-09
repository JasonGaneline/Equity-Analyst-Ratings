"""
Formal event-study: sign-adjusted pre vs post returns.

Offline only: reads datasets/events_with_returns.csv.
Excludes incomplete windows per horizon. Reports ticker-clustered SEs.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .paths import EVENTS, FIGURES, HORIZONS, PRIMARY_HORIZON, RESULTS


def _clustered_mean_se(values: pd.Series, clusters: pd.Series):
    """Mean and ticker-clustered SE of a paired difference."""
    df = pd.DataFrame({"v": values, "c": clusters}).dropna()
    if len(df) == 0:
        return np.nan, np.nan, 0, 0
    overall = df["v"].mean()
    # cluster means, weighted by cluster size for SE of overall mean via CRVE-lite:
    # use mean of cluster means (equal weight by ticker) for robustness summary,
    # and also size-weighted overall with cluster sandwich SE.
    g = df.groupby("c")["v"]
    n_c = g.size()
    m_c = g.mean()
    n = len(df)
    g_count = len(m_c)
    # sandwich for mean: score = v_i - mu; sum by cluster; SE = sqrt(sum(s_c^2) / n^2) * finite-sample
    score = df["v"] - overall
    s_c = score.groupby(df["c"]).sum()
    var = float((s_c ** 2).sum()) / (n ** 2)
    if g_count > 1:
        var *= g_count / (g_count - 1)
    se = float(np.sqrt(var))
    return float(overall), se, int(n), int(g_count)


def _ci(mean, se, alpha=0.05):
    z = stats.norm.ppf(1 - alpha / 2)
    return mean - z * se, mean + z * se


def load_events():
    df = pd.read_csv(EVENTS)
    df["event_day"] = pd.to_datetime(df["event_day"])
    return df


def horizon_sample(df, k, require_clean=None):
    """Complete pre+post windows; optional one-sided clean cut."""
    g = df[df[f"pre_complete_{k}"] & df[f"post_complete_{k}"]].copy()
    g = g[g["net_direction"] != 0]
    if require_clean == "before":
        g = g[g[f"clean_before_{k}"]]
    elif require_clean == "after":
        g = g[g[f"clean_after_{k}"]]
    return g


def analyze_horizon(df, k, subset_name="full"):
    pre = df[f"sign_pre_ret_{k}"]
    post = df[f"sign_post_ret_{k}"]
    diff = pre - post  # positive => more follow than predict
    mean_pre = float(pre.mean())
    mean_post = float(post.mean())
    mean_diff, se_diff, n, n_tickers = _clustered_mean_se(diff, df["ticker"])
    lo, hi = _ci(mean_diff, se_diff)
    # paired t on event level (naive; clustered SE is preferred)
    t_stat, p_val = stats.ttest_rel(pre.dropna(), post.loc[pre.dropna().index].dropna())
    return {
        "subset": subset_name,
        "horizon_k": k,
        "n_events": n,
        "n_tickers": n_tickers,
        "mean_sign_pre": mean_pre,
        "mean_sign_post": mean_post,
        "mean_diff_pre_minus_post": mean_diff,
        "se_diff_clustered": se_diff,
        "ci95_low": lo,
        "ci95_high": hi,
        "paired_t_stat": float(t_stat) if np.isfinite(t_stat) else np.nan,
        "paired_t_pvalue": float(p_val) if np.isfinite(p_val) else np.nan,
        "diff_ci_excludes_zero": bool(lo > 0 or hi < 0),
    }


def by_group(df, k):
    rows = []
    for grp, g in df.groupby("group"):
        rows.append(analyze_horizon(g, k, subset_name=f"group:{grp}"))
    return rows


def cumulative_plot(df, out_path: Path):
    """Signed cumulative path mean +/- 1.96 SE across events with net_direction != 0."""
    signed = df[df["net_direction"] != 0].copy()
    # need both-complete 60 for full path display where possible
    signed = signed[signed["pre_complete_60"] & signed["post_complete_60"]]
    ts = np.arange(-60, 61)
    cols = [f"cum_ret_{'m' if t < 0 else 'p'}{abs(t)}" if t != 0 else "cum_ret_0" for t in ts]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for grp, g in signed.groupby("group"):
        mat = g[cols].to_numpy(dtype=float) * g["net_direction"].to_numpy(dtype=float)[:, None]
        mean = np.nanmean(mat, axis=0) * 100
        se = np.nanstd(mat, axis=0, ddof=1) / np.sqrt(np.sum(~np.isnan(mat), axis=0).clip(min=1)) * 100
        ax.plot(ts, mean, label=grp)
        ax.fill_between(ts, mean - 1.96 * se, mean + 1.96 * se, alpha=0.15)
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("Trading days relative to event_day (0)")
    ax.set_ylabel("Mean signed cumulative return (%)")
    ax.set_title("Signed cumulative paths by group (mean ± 95% pointwise CI)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def bar_plot(summary: pd.DataFrame, out_path: Path):
    primary = summary[summary["subset"] == "full"].copy()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(primary))
    w = 0.35
    ax.bar(x - w / 2, primary["mean_sign_pre"] * 100, w, label="Sign-adj pre")
    ax.bar(x + w / 2, primary["mean_sign_post"] * 100, w, label="Sign-adj post")
    ax.set_xticks(x)
    ax.set_xticklabels([f"k={int(k)}" for k in primary["horizon_k"]])
    ax.set_ylabel("Mean sign-adjusted return (%)")
    ax.set_title("Formal event-study: sign-adjusted before vs after")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def run():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_events()
    rows = []
    for k in HORIZONS:
        full = horizon_sample(df, k)
        rows.append(analyze_horizon(full, k, "full"))
        rows.extend(by_group(full, k))
        cb = horizon_sample(df, k, require_clean="before")
        ca = horizon_sample(df, k, require_clean="after")
        rows.append(analyze_horizon(cb, k, "clean_before"))
        rows.append(analyze_horizon(ca, k, "clean_after"))

    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "event_study_summary.csv", index=False)

    primary = summary[(summary["subset"] == "full") & (summary["horizon_k"] == PRIMARY_HORIZON)].iloc[0]
    narrative = [
        "Event-study summary (offline, frozen datasets/)",
        "===============================================",
        f"Primary horizon k={PRIMARY_HORIZON}: n={int(primary['n_events'])} events, "
        f"{int(primary['n_tickers'])} tickers.",
        f"Mean sign-pre={primary['mean_sign_pre']:.4f}, sign-post={primary['mean_sign_post']:.4f}, "
        f"diff(pre-post)={primary['mean_diff_pre_minus_post']:.4f} "
        f"(clustered 95% CI [{primary['ci95_low']:.4f}, {primary['ci95_high']:.4f}]).",
        f"CI excludes zero: {primary['diff_ci_excludes_zero']}; "
        f"paired t p={primary['paired_t_pvalue']:.4g}.",
        "Positive diff supports the lag/follow hypothesis (pre moves exceed post moves).",
    ]
    (RESULTS / "event_study_summary.txt").write_text("\n".join(narrative) + "\n", encoding="utf-8")

    cumulative_plot(df, FIGURES / "signed_cumulative_paths_ci.png")
    bar_plot(summary, FIGURES / "event_study_before_after.png")

    meta = {
        "source": str(EVENTS),
        "horizons": list(HORIZONS),
        "primary_horizon": PRIMARY_HORIZON,
        "note": "Incomplete windows excluded per horizon; SE clustered by ticker.",
    }
    (RESULTS / "event_study_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\n".join(narrative))
    return summary


if __name__ == "__main__":
    run()
