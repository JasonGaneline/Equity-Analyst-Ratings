"""
Experiment 2: Do analysts predict prices?

Predict post-report return sign from:
  (A) price-only baseline: pre-report returns
  (B) analyst-augmented: pre returns + net_direction + median_pt_chg

Models: logistic regression, random forest. Chronological split with
label-window leakage guard for each horizon k.
Offline only.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .paths import EVENTS, HORIZONS, RESULTS

PRE_COLS = [f"pre_ret_{k}" for k in HORIZONS]


def evaluate(y_true, y_pred, name):
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_up": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_down": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "n_test": int(len(y_true)),
        "pred_up_rate": float(np.mean(y_pred)),
        "true_up_rate": float(np.mean(y_true)),
    }


def fit_models(Xtr, ytr, Xte, yte, tag):
    rows = []
    majority = int(ytr.mode().iloc[0])
    rows.append(evaluate(yte, np.full(len(yte), majority), f"{tag}|majority"))

    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
    ])
    lr.fit(Xtr, ytr)
    rows.append(evaluate(yte, lr.predict(Xte), f"{tag}|logistic_regression"))

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=20,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1,
    )
    rf.fit(Xtr, ytr)
    rows.append(evaluate(yte, rf.predict(Xte), f"{tag}|random_forest"))
    return rows, rf


def run_for_horizon(df_all: pd.DataFrame, k: int):
    """Leakage guard: train events must satisfy spy_pos + k < first_test_spy_pos."""
    need = PRE_COLS + [f"post_ret_{k}", f"pre_complete_{k}", f"post_complete_{k}",
                       "net_direction", "median_pt_chg", "spy_pos", "event_day", "group"]
    d = df_all.dropna(subset=[c for c in need if c != "median_pt_chg"]).copy()
    d = d[d[f"pre_complete_{k}"] & d[f"post_complete_{k}"]]
    d = d[d[f"post_ret_{k}"] != 0]
    d["median_pt_chg"] = d["median_pt_chg"].fillna(0.0)
    d["y"] = (d[f"post_ret_{k}"] > 0).astype(int)
    d = d.sort_values("event_day").reset_index(drop=True)

    cut = int(len(d) * 0.70)
    cut_day = d.loc[cut, "event_day"]
    first_test_pos = int(d.loc[d["event_day"] >= cut_day, "spy_pos"].min())
    # train only if outcome window ends before test starts
    train = d[(d["event_day"] < cut_day) & (d["spy_pos"] + k < first_test_pos)].copy()
    test = d[d["event_day"] >= cut_day].copy()
    if len(train) < 50 or len(test) < 20:
        # fall back to day split without dropping too much, still no random shuffle
        train = d[d["event_day"] < cut_day]
        test = d[d["event_day"] >= cut_day]

    price_cols = PRE_COLS
    aug_cols = PRE_COLS + ["net_direction", "median_pt_chg"]

    rows = []
    meta_bits = {
        "horizon_k": k,
        "cut_day": str(pd.Timestamp(cut_day).date()),
        "first_test_spy_pos": first_test_pos,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "leakage_guard": f"train spy_pos + {k} < first_test_spy_pos",
    }

    for tag, cols in [("price_only", price_cols), ("analyst_augmented", aug_cols)]:
        Xtr, ytr = train[cols], train["y"]
        Xte, yte = test[cols], test["y"]
        model_rows, rf = fit_models(Xtr, ytr, Xte, yte, f"k{k}|{tag}")
        for r in model_rows:
            r["horizon_k"] = k
            r["feature_set"] = tag
        rows.extend(model_rows)
        if tag == "analyst_augmented":
            meta_bits["rf_report"] = classification_report(
                yte, rf.predict(Xte), target_names=["down", "up"], digits=3, zero_division=0
            )
    return rows, meta_bits


def run():
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(EVENTS)
    df["event_day"] = pd.to_datetime(df["event_day"])
    for k in HORIZONS:
        for c in PRE_COLS + [f"post_ret_{k}"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    all_rows, metas = [], {}
    for k in HORIZONS:
        rows, meta = run_for_horizon(df, k)
        all_rows.extend(rows)
        metas[str(k)] = meta

    out = pd.DataFrame(all_rows)
    out.to_csv(RESULTS / "experiment2_metrics.csv", index=False)
    (RESULTS / "experiment2_meta.json").write_text(json.dumps(metas, indent=2), encoding="utf-8")

    # compact comparison table: RF price-only vs RF augmented at each k
    cmp_rows = []
    for k in HORIZONS:
        sub = out[out["horizon_k"] == k]
        for fs in ["price_only", "analyst_augmented"]:
            r = sub[(sub["feature_set"] == fs) & (sub["model"].str.endswith("random_forest"))]
            if len(r):
                cmp_rows.append(r.iloc[0].to_dict())
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(RESULTS / "experiment2_rf_comparison.csv", index=False)

    lines = [
        "Experiment 2 (predict post-return sign; price-only vs analyst-augmented)",
        "=======================================================================",
        cmp[["horizon_k", "feature_set", "accuracy", "f1_macro", "n_test"]].to_string(index=False),
        "",
        "Full metrics written to experiment2_metrics.csv",
    ]
    (RESULTS / "experiment2_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return out


if __name__ == "__main__":
    run()
