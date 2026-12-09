"""Shared paths for the offline graded analysis pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

EVENTS = DATASETS / "events_with_returns.csv"
ACTIONS = DATASETS / "actions_week2_final.csv"
CUTOFFS = DATASETS / "price_cutoffs.csv"
HORIZONS = (10, 30, 60)
PRIMARY_HORIZON = 30
