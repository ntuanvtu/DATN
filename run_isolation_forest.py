"""
Isolation Forest baseline for energy fault detection.

This is an intentionally simple, unsupervised baseline matching the description
in the CARE-to-Compare paper:
    - Minimal preprocessing: numeric selection → median imputation
    - RobustScaler before PCA to reduce domination of high-magnitude features
        and improve comparability across sensors while staying robust to outliers
        (important because training remains fully unsupervised)
    - PCA retaining 99 % of variance, fitted on ALL training data
  - IsolationForest (n_estimators=100, contamination=0.09) trained on ALL
    training data (no normal/anomaly label filtering – fully unsupervised)

Without scaling, PCA is steered by the highest-variance operational signals.
Adding RobustScaler makes the PCA subspace less sensitive to magnitude gaps and
heavy-tailed distributions, which generally improves evaluation stability and
reduces avoidable false positives on normal events.

Output files per dataset (saved to results_if/<WindFarm>_dataset<id>/):
  predicted_anomalies.csv   – bool anomaly flag per timestep  (same format as AE)
  anomaly_scores.csv        – scalar anomaly score per timestep (higher = more anomalous)
  events.csv                – aggregated anomaly events (start / end / duration)

The results_if/ directory can then be evaluated with the CARE score:
  python run_care_evaluation.py --results_dir results_if

Usage:
  python run_isolation_forest.py                          # all C2C datasets
  python run_isolation_forest.py --csv_path <path>        # single dataset
  python run_isolation_forest.py --results_dir <path>     # custom output dir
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
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

from energy_fault_detector2.quick_fault_detection import load_train_test_data
from energy_fault_detector2.utils import create_events
from energy_fault_detector2.core._logs import setup_logging

setup_logging(BASE_DIR / "energy_fault_detector2" / "logging.yaml")
logger = logging.getLogger("energy_fault_detector")

# ---------------------------------------------------------------------------
# C2C dataset settings  (mirrors c2c_options.yaml)
# ---------------------------------------------------------------------------
_C2C_TRAIN_TEST_COL = "train_test"
_C2C_TRAIN_TEST_MAP = {"train": True, "prediction": False}
_C2C_TIME_COL = "time_stamp"
_C2C_STATUS_COL = "status_type_id"
_C2C_STATUS_MAP = {0: True, 1: False, 2: True, 3: False, 4: False, 5: False}

# ---------------------------------------------------------------------------
# Isolation Forest hyperparameters
# ---------------------------------------------------------------------------
IF_N_ESTIMATORS = 100
IF_CONTAMINATION = 0.09
IF_RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Feature scaling before PCA
# ---------------------------------------------------------------------------
SCALER = RobustScaler()

# ---------------------------------------------------------------------------
# Event aggregation  (same threshold as the AE pipeline)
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

def run_on_dataset(csv_path: Path, results_dir: Path) -> None:
    """Run the Isolation Forest pipeline on one C2C dataset."""
    subfolder = _subfolder_name(csv_path)
    out_dir = results_dir / subfolder
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Dataset  : {csv_path}")
    print(f"Output   : {out_dir}")

    # ------------------------------------------------------------------
    # 1. Load data  (same split / status logic as the AE)
    # ------------------------------------------------------------------

    train_data, train_normal_index, test_data = load_train_test_data(
        csv_data_path=str(csv_path),
        train_test_column_name=_C2C_TRAIN_TEST_COL,
        train_test_mapping=_C2C_TRAIN_TEST_MAP,
        time_column_name=_C2C_TIME_COL,
        status_data_column_name=_C2C_STATUS_COL,
        status_mapping=_C2C_STATUS_MAP,
    )
    n_total = len(train_data)
    n_normal = int(train_normal_index.sum()) if train_normal_index is not None else n_total
    n_non_normal = n_total - n_normal
    print(f"Train    : {n_total} rows  ("f"{n_normal} normal, {n_non_normal} non-normal)")
    print(f"Test     : {len(test_data)} rows")

    # ------------------------------------------------------------------
    # 2. Preprocessing — filter only normal samples for training (like AE)
    #    Steps: numeric column selection → median imputation → robust scaling.
    #    Scaling before PCA prevents high-magnitude sensors (e.g. power)
    #    from dominating principal components.
    # ------------------------------------------------------------------
    # Select only normal samples for training
    if train_normal_index is not None:
        x_train = train_data[train_normal_index]
    else:
        x_train = train_data

    # Select numeric columns only and align train/test to same columns
    x_train_num = x_train.select_dtypes(include='number')
    x_test_num  = test_data.select_dtypes(include='number')
    shared_cols = x_train_num.columns.intersection(x_test_num.columns)
    x_train_num = x_train_num[shared_cols]
    x_test_num  = x_test_num[shared_cols]

    # Drop columns with all NaN, then impute remaining NaN with column median
    x_train_num = x_train_num.dropna(axis=1, how='all')
    x_test_num  = x_test_num[x_train_num.columns]

    imputer = SimpleImputer(strategy='median')
    x_train_imp = imputer.fit_transform(x_train_num.values)
    x_test_imp  = imputer.transform(x_test_num.values)

    scaler = SCALER
    x_train_scaled = scaler.fit_transform(x_train_imp)
    x_test_scaled = scaler.transform(x_test_imp)

    print(f"Features after preprocessing: {x_train_scaled.shape[1]}")

    # ------------------------------------------------------------------
    # 3. PCA – retain 99 % of variance, fitted on ALL training data
    #    Applied after robust scaling for better feature balance.
    # ------------------------------------------------------------------
    pca = PCA(n_components=0.99)
    x_train_pca = pca.fit_transform(x_train_scaled)
    x_test_pca  = pca.transform(x_test_scaled)
    print(f"PCA components (99 % variance, robust-scaled): {pca.n_components_}")

    # ------------------------------------------------------------------
    # 4. Isolation Forest – trained on ALL training data (unsupervised)
    #    No normal-only filtering; contamination sets the score threshold
    #    on the training distribution, not a hard cap on test predictions.
    # ------------------------------------------------------------------
    iso = IsolationForest(
        n_estimators=IF_N_ESTIMATORS,
        contamination=IF_CONTAMINATION,
        random_state=IF_RANDOM_STATE,
    )
    iso.fit(x_train_pca)

    # ------------------------------------------------------------------
    # 5. Predict on test data
    #    iso.predict()          →  -1 (anomaly) / +1 (normal)
    #    iso.decision_function() →  lower (more negative) = more anomalous
    #    We negate it so that *higher* score = *more anomalous*, consistent
    #    with the AE's RMSE-based anomaly score convention.
    # ------------------------------------------------------------------
    raw_labels = iso.predict(x_test_pca)          # -1 or +1
    raw_scores = iso.decision_function(x_test_pca)  # higher = more normal

    predicted_anomalies = pd.Series(
        raw_labels == -1,
        index=test_data.index,
        name=0,
    )
    anomaly_scores = pd.Series(
        -raw_scores,  # invert: higher value = more anomalous
        index=test_data.index,
        name=0,
    )

    # ------------------------------------------------------------------
    # 6. Event aggregation
    # ------------------------------------------------------------------
    event_meta_data, _ = create_events(
        sensor_data=test_data,
        boolean_information=predicted_anomalies,
        min_event_length=MIN_ANOMALY_LENGTH,
    )

    # ------------------------------------------------------------------
    # 7. Save outputs  (same filenames / format as the AE)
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
        default=BASE_DIR / "results_if",
        help="Output directory for results.\nDefault: results_if",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.csv_path is not None:
        # Single-dataset mode
        csv_files = [Path(args.csv_path).resolve()]
    else:
        # Batch mode – discover all Wind Farm CSVs
        data_dir = Path(args.data_dir).resolve()
        csv_files = sorted(data_dir.glob("*/datasets/*.csv"))
        if not csv_files:
            print(f"No CSV files found matching {data_dir}/*/datasets/*.csv")
            sys.exit(1)
        print(f"Found {len(csv_files)} datasets under {data_dir}")

    errors = []
    for csv_path in csv_files:
        try:
            run_on_dataset(csv_path=csv_path, results_dir=results_dir)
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
    print(f"\nTo evaluate with CARE score:")
    print(f"  python run_care_evaluation.py --results_dir \"{results_dir}\"")


if __name__ == "__main__":
    main()
