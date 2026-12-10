"""
Experiment 1: Do analysts follow prices?

Predict analyst-action direction (+1/-1) from 10/30/60-day pre-report returns.
Baselines: majority-class. Models: logistic regression, random forest.
Chronological train/test split. Offline only.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .paths import EVENTS, HORIZONS, RESULTS


FEATURE_COLS = [f"pre_ret_{k}" for k in HORIZONS]


def load_xy():
    df = pd.read_csv(EVENTS)
    df["event_day"] = pd.to_datetime(df["event_day"])
    # need complete pre windows for all feature horizons
    mask = df["net_direction"] != 0
    for k in HORIZONS:
        mask &= df[f"pre_complete_{k}"]
    df = df.loc[mask].copy()
    df = df.dropna(subset=FEATURE_COLS + ["net_direction"])
    df = df.sort_values("event_day").reset_index(drop=True)
    y = (df["net_direction"] > 0).astype(int)  # 1=positive, 0=negative
    X = df[FEATURE_COLS]
    return df, X, y


def chrono_split(df, frac_train=0.70):
    cut = int(len(df) * frac_train)
    cut_day = df.loc[cut, "event_day"]
    train_idx = df.index[df["event_day"] < cut_day]
    test_idx = df.index[df["event_day"] >= cut_day]
    if len(train_idx) == 0 or len(test_idx) == 0:
        train_idx = df.index[:cut]
        test_idx = df.index[cut:]
    return train_idx, test_idx, cut_day


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def confusion_metrics(y_true, y_pred) -> dict:
    """TP/FP/FN/TN counts and TPR/FPR/FNR/TNR (positive = upgrade)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "TPR": _safe_div(tp, tp + fn),
        "FPR": _safe_div(fp, fp + tn),
        "FNR": _safe_div(fn, fn + tp),
        "TNR": _safe_div(tn, tn + fp),
    }


def evaluate(y_true, y_pred, name):
    row = {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_pos": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_neg": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "n_test": int(len(y_true)),
    }
    row.update(confusion_metrics(y_true, y_pred))
    return row


def run():
    RESULTS.mkdir(parents=True, exist_ok=True)
    df, X, y = load_xy()
    train_idx, test_idx, cut_day = chrono_split(df)
    Xtr, Xte = X.loc[train_idx], X.loc[test_idx]
    ytr, yte = y.loc[train_idx], y.loc[test_idx]

    majority = int(ytr.mode().iloc[0])
    rows = [evaluate(yte, np.full(len(yte), majority), "majority_baseline")]

    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
    ])
    lr.fit(Xtr, ytr)
    rows.append(evaluate(yte, lr.predict(Xte), "logistic_regression"))

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=20,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1,
    )
    rf.fit(Xtr, ytr)
    rf_pred = rf.predict(Xte)
    rows.append(evaluate(yte, rf_pred, "random_forest"))

    out = pd.DataFrame(rows)
    metric_cols = ["model", "accuracy", "f1_pos", "f1_neg", "f1_macro", "n_test"]
    confusion_cols = ["model", "TP", "FP", "FN", "TN", "TPR", "FPR", "FNR", "TNR", "n_test"]
    out[metric_cols].to_csv(RESULTS / "experiment1_metrics.csv", index=False)
    out[confusion_cols].to_csv(RESULTS / "experiment1_confusion.csv", index=False)

    # group-wise RF for comparative depth
    group_rows = []
    for grp, g in df.loc[test_idx].groupby("group"):
        pred = rf.predict(X.loc[g.index])
        m = evaluate(y.loc[g.index], pred, f"random_forest|{grp}")
        m["group"] = grp
        group_rows.append(m)
    pd.DataFrame(group_rows).to_csv(RESULTS / "experiment1_by_group.csv", index=False)

    report = classification_report(
        yte, rf_pred, target_names=["neg", "pos"], digits=3, zero_division=0
    )
    rf_cm = out.loc[out["model"] == "random_forest"].iloc[0]
    meta = {
        "experiment": 1,
        "target": "analyst action direction (+1 pos / 0 neg from net_direction)",
        "features": FEATURE_COLS,
        "train_end_before": str(pd.Timestamp(cut_day).date()),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "majority_label": majority,
        "classification_report_rf": report,
        "rate_definitions": {
            "TPR": "TP / (TP + FN)",
            "TNR": "TN / (TN + FP)",
            "FPR": "FP / (FP + TN)",
            "FNR": "FN / (FN + TP)",
            "positive_class": "upgrade (y=1)",
            "negative_class": "downgrade (y=0)",
        },
    }
    (RESULTS / "experiment1_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    cm_block = (
        "\nConfusion matrix rates (positive = upgrade):\n"
        "  TPR = TP/(TP+FN), TNR = TN/(TN+FP), FPR = FP/(FP+TN), FNR = FN/(FN+TP)\n\n"
        + out[confusion_cols].to_string(index=False)
        + "\n\nRF confusion matrix (counts):\n"
        f"  TP={int(rf_cm['TP'])}  FP={int(rf_cm['FP'])}\n"
        f"  FN={int(rf_cm['FN'])}  TN={int(rf_cm['TN'])}\n"
        f"  TPR={rf_cm['TPR']:.4f}  FPR={rf_cm['FPR']:.4f}  "
        f"FNR={rf_cm['FNR']:.4f}  TNR={rf_cm['TNR']:.4f}\n"
    )
    (RESULTS / "experiment1_summary.txt").write_text(
        "Experiment 1 (predict analyst direction from pre returns)\n"
        f"Chronological split; train events before {cut_day.date()}; "
        f"n_train={len(train_idx)}, n_test={len(test_idx)}\n\n"
        + out[metric_cols].to_string(index=False)
        + "\n"
        + cm_block
        + "\nRF classification report:\n"
        + report,
        encoding="utf-8",
    )
    print(out[metric_cols].to_string(index=False))
    print(cm_block)
    return out


if __name__ == "__main__":
    run()
