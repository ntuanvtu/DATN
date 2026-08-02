"""
All-Anomaly baseline for energy fault detection.

Assigns all timesteps in the test split as anomaly (anomaly=True), with anomaly score 1.0.
Output files per dataset (saved to result_all_true/<WindFarm>_dataset<id>/):
  predicted_anomalies.csv   – bool anomaly flag per timestep (all True)
  anomaly_scores.csv        – scalar anomaly score per timestep (all 1.0)
  events.csv                – aggregated anomaly events (should be one long event)

Usage:
  python run_all_anomaly_baseline.py                          # all C2C datasets
  python run_all_anomaly_baseline.py --csv_path <path>        # single dataset
  python run_all_anomaly_baseline.py --results_dir <path>     # custom output dir
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from energy_fault_detector2.quick_fault_detection import load_train_test_data
from energy_fault_detector2.utils import create_events

BASE_DIR = Path(__file__).parent.resolve()

_C2C_TRAIN_TEST_COL = "train_test"
_C2C_TRAIN_TEST_MAP = {"train": True, "prediction": False}
_C2C_TIME_COL = "time_stamp"
_C2C_STATUS_COL = "status_type_id"
_C2C_STATUS_MAP = {0: True, 1: False, 2: True, 3: False, 4: False, 5: False}
MIN_ANOMALY_LENGTH = 18

def _subfolder_name(csv_path: Path) -> str:
    dataset_id = csv_path.stem
    wind_farm_name = None
    for part in csv_path.parts:
        if "wind farm" in part.lower() or "windfarm" in part.lower():
            wind_farm_name = part.replace(" ", "")
            break
    if wind_farm_name:
        return f"{wind_farm_name}_dataset{dataset_id}"
    return f"dataset_{dataset_id}"

def run_on_dataset(csv_path: Path, results_dir: Path) -> None:
    subfolder = _subfolder_name(csv_path)
    out_dir = results_dir / subfolder
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"Dataset  : {csv_path}")
    print(f"Output   : {out_dir}")
    _, _, test_data = load_train_test_data(
        csv_data_path=str(csv_path),
        train_test_column_name=_C2C_TRAIN_TEST_COL,
        train_test_mapping=_C2C_TRAIN_TEST_MAP,
        time_column_name=_C2C_TIME_COL,
        status_data_column_name=_C2C_STATUS_COL,
        status_mapping=_C2C_STATUS_MAP,
    )
    print(f"Test     : {len(test_data)} rows")
    predicted_anomalies = pd.Series(
        np.full(len(test_data), True, dtype=bool),
        index=test_data.index,
        name=0,
    )
    anomaly_scores = pd.Series(
        np.ones(len(test_data)),
        index=test_data.index,
        name=0,
    )
    event_meta_data, _ = create_events(
        sensor_data=test_data,
        boolean_information=predicted_anomalies,
        min_event_length=MIN_ANOMALY_LENGTH,
    )
    predicted_anomalies.to_csv(out_dir / "predicted_anomalies.csv")
    anomaly_scores.to_csv(out_dir / "anomaly_scores.csv")
    event_meta_data.to_csv(out_dir / "events.csv", index=False)
    print(f"Anomalies: {int(predicted_anomalies.sum())} / {len(test_data)} (100.0 %)  |  Events: {len(event_meta_data)}")
    print(f"Saved to : {out_dir}")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", type=Path, default=None)
    parser.add_argument("--data_dir", type=Path, default=BASE_DIR / "data" / "CARE_To_Compare")
    parser.add_argument("--results_dir", type=Path, default=BASE_DIR / "result_all_true")
    args = parser.parse_args()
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
    for csv_path in csv_files:
        try:
            run_on_dataset(csv_path=csv_path, results_dir=results_dir)
        except Exception as exc:
            print(f"[ERROR] {csv_path}: {exc}")
    print(f"\n{'='*60}")
    print(f"Finished. {len(csv_files)} datasets processed.")
    print(f"Results saved in: {results_dir}")

if __name__ == "__main__":
    main()
