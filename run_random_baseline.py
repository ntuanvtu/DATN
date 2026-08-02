"""
Random (50/50) baseline for energy fault detection.

Each timestep in the test split is independently assigned anomaly=True or
anomaly=False with equal probability (p=0.5).  The anomaly score for each
timestep is a Uniform(0, 1) random draw.  This baseline represents the
expected performance of a classifier with no information about the data.

Output files per dataset (saved to results_random/<WindFarm>_dataset<id>/):
  predicted_anomalies.csv   – bool anomaly flag per timestep  (same format as AE/IF)
  anomaly_scores.csv        – scalar anomaly score per timestep (Uniform[0,1])
  events.csv                – aggregated anomaly events (start / end / duration)

The results_random/ directory can then be evaluated with the CARE score:
  python run_care_evaluation.py --results_dir results_random

Usage:
  python run_random_baseline.py                          # all C2C datasets
  python run_random_baseline.py --csv_path <path>        # single dataset
  python run_random_baseline.py --results_dir <path>     # custom output dir
  python run_random_baseline.py --seed 42                # fix random seed
"""

import re
import sys
import argparse
import logging
from pathlib import Path

BASE_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd

from energy_fault_detector2.quick_fault_detection import load_train_test_data
from energy_fault_detector2.utils import create_events
from energy_fault_detector2.core._logs import setup_logging

setup_logging(BASE_DIR / "energy_fault_detector2" / "logging.yaml")
logger = logging.getLogger("energy_fault_detector")

# ---------------------------------------------------------------------------
# C2C dataset settings  (mirrors c2c_options.yaml / run_isolation_forest.py)
# ---------------------------------------------------------------------------
_C2C_TRAIN_TEST_COL = "train_test"
_C2C_TRAIN_TEST_MAP = {"train": True, "prediction": False}
_C2C_TIME_COL = "time_stamp"
_C2C_STATUS_COL = "status_type_id"
_C2C_STATUS_MAP = {0: True, 1: False, 2: True, 3: False, 4: False, 5: False}

# ---------------------------------------------------------------------------
# Event aggregation  (same threshold as the AE/IF pipeline)
# ---------------------------------------------------------------------------
MIN_ANOMALY_LENGTH = 18  # consecutive timesteps → ~3 h at 10-min resolution


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _subfolder_name(csv_path: Path) -> str:
    """Return a folder name like 'WindFarmA_dataset0' from the CSV path."""
    dataset_id = csv_path.stem  # e.g. "0"
    wind_farm_name = None
    for part in csv_path.parts:
        if "wind farm" in part.lower() or "windfarm" in part.lower():
            wind_farm_name = part.replace(" ", "")  # "Wind Farm A" → "WindFarmA"
            break
    if wind_farm_name:
        return f"{wind_farm_name}_dataset{dataset_id}"
    return f"dataset_{dataset_id}"


# ---------------------------------------------------------------------------
# Core routine
# ---------------------------------------------------------------------------

def run_on_dataset(csv_path: Path, results_dir: Path, rng: np.random.Generator) -> None:
    """Run the random baseline on one C2C dataset."""
    subfolder = _subfolder_name(csv_path)
    out_dir = results_dir / subfolder
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Dataset  : {csv_path}")
    print(f"Output   : {out_dir}")

    # ------------------------------------------------------------------
    # 1. Load data  (only the test split is used for predictions)
    # ------------------------------------------------------------------
    _, _, test_data = load_train_test_data(
        csv_data_path=str(csv_path),
        train_test_column_name=_C2C_TRAIN_TEST_COL,
        train_test_mapping=_C2C_TRAIN_TEST_MAP,
        time_column_name=_C2C_TIME_COL,
        status_data_column_name=_C2C_STATUS_COL,
        status_mapping=_C2C_STATUS_MAP,
    )
    print(f"Test     : {len(test_data)} rows")

    # ------------------------------------------------------------------
    # 2. Random predictions  (p=0.5 / 0.5, independent per timestep)
    # ------------------------------------------------------------------
    predicted_anomalies = pd.Series(
        rng.choice([True, False], size=len(test_data), p=[0.5, 0.5]).astype(bool),
        index=test_data.index,
        name=0,
    )
    anomaly_scores = pd.Series(
        rng.uniform(0.0, 1.0, size=len(test_data)),
        index=test_data.index,
        name=0,
    )

    # ------------------------------------------------------------------
    # 3. Event aggregation
    # ------------------------------------------------------------------
    event_meta_data, _ = create_events(
        sensor_data=test_data,
        boolean_information=predicted_anomalies,
        min_event_length=MIN_ANOMALY_LENGTH,
    )

    # ------------------------------------------------------------------
    # 4. Save outputs  (same filenames / format as the AE and IF)
    # ------------------------------------------------------------------
    predicted_anomalies.to_csv(out_dir / "predicted_anomalies.csv")
    anomaly_scores.to_csv(out_dir / "anomaly_scores.csv")
    event_meta_data.to_csv(out_dir / "events.csv", index=False)

    n_anom = int(predicted_anomalies.sum())
    print(f"Anomalies: {n_anom} / {len(test_data)} "
          f"({100 * n_anom / len(test_data):.1f} %)  |  "
          f"Events (>={MIN_ANOMALY_LENGTH} timesteps): {len(event_meta_data)}")
    print(f"Saved to : {out_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--csv_path",
        type=Path,
        default=None,
        help="Path to a single C2C dataset CSV. "
             "If omitted, all datasets under --data_dir are processed.",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=BASE_DIR / "data" / "CARE_To_Compare",
        help="Root CARE_To_Compare directory (used when --csv_path is not set).\n"
             "Default: data/CARE_To_Compare",
    )
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=BASE_DIR / "results_random",
        help="Output directory for results.\nDefault: results_random",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.\nDefault: 42",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(seed=args.seed)

    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.csv_path is not None:
        csv_files = [Path(args.csv_path).resolve()]
    else:
        data_dir = Path(args.data_dir).resolve()
        csv_files = sorted(data_dir.glob("*/datasets/*.csv"))
        if not csv_files:
            print(f"No CSV files found matching {data_dir}/*/datasets/*.csv")
            sys.exit(1)
        print(f"Found {len(csv_files)} datasets under {data_dir}")

    errors = []
    for csv_path in csv_files:
        try:
            run_on_dataset(csv_path=csv_path, results_dir=results_dir, rng=rng)
        except Exception as exc:
            msg = f"[ERROR] {csv_path}: {exc}"
            print(msg)
            logger.exception(msg)
            errors.append((csv_path, exc))

    print(f"\n{'='*60}")
    print(f"Finished. {len(csv_files) - len(errors)} / {len(csv_files)} datasets processed successfully.")
    print(f"Results saved in: {results_dir}")
    if errors:
        print(f"{len(errors)} dataset(s) failed:")
        for p, e in errors:
            print(f"  {p.name}: {e}")


if __name__ == "__main__":
    main()
