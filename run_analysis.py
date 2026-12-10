"""
Offline graded entrypoint (NO live Yahoo / NO API keys).

Usage (from repo root):
  pip install -r requirements.txt
  python run_analysis.py

Or from Jupyter / IPython:
  import run_analysis
  run_analysis.main()

Reads frozen CSVs in datasets/ and writes tables/figures to results/.
Optional Yahoo refresh scripts are NOT required to grade.
"""

from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from analysis import event_study, experiment1, experiment2

try:
    ROOT = Path(__file__).resolve().parent
except NameError:
    ROOT = Path.cwd()

DATASETS = ROOT / "datasets"
RESULTS = ROOT / "results"


def check_datasets():
    required = [
        "events_with_returns.csv",
        "event_days.csv",
        "price_cutoffs.csv",
        "return_missingness_by_horizon.csv",
    ]
    missing = [f for f in required if not (DATASETS / f).exists()]
    return missing


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("CS439 offline analysis (frozen datasets/ only)")
    print("=" * 64)

    missing = check_datasets()
    if missing:
        print("FAIL: missing required datasets:")
        for f in missing:
            print(f"  - datasets/{f}")
        print("Restore missing files under datasets/ (graded inputs) and rerun.")
        return 1

    status = {"started_utc": datetime.now(timezone.utc).isoformat(), "steps": {}}

    for name, fn in [
        ("event_study", event_study.run),
        ("experiment1", experiment1.run),
        ("experiment2", experiment2.run),
    ]:
        print(f"\n--- Running {name} ---")
        try:
            fn()
            status["steps"][name] = "PASS"
            print(f"{name}: PASS")
        except Exception as e:  # noqa: BLE001
            status["steps"][name] = f"FAIL: {e!r}"
            print(f"{name}: FAIL\n{traceback.format_exc()}")

    status["finished_utc"] = datetime.now(timezone.utc).isoformat()
    all_pass = all(v == "PASS" for v in status["steps"].values())
    status["overall"] = "PASS" if all_pass else "FAIL"
    (RESULTS / "reproducibility_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    print("\n" + "=" * 64)
    print(f"OVERALL: {status['overall']}")
    for k, v in status["steps"].items():
        print(f"  {k}: {v}")
    print(f"Outputs written under: {RESULTS}")
    print("=" * 64)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
