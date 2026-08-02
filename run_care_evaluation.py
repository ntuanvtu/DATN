"""
CARE Score Evaluation for energy_fault_detector2 (simplified repo)

Auto-discovers every subfolder in results2/ and evaluates it against the
CARE to Compare ground truth. Folder names must follow the pattern:
  WindFarm{A|B|C}_dataset{event_id}

Saves results to:
  - results2/<folder>/care_evaluated_events.csv  (per-event detail)
  - results2/care_score_summary.csv              (final aggregated scores)
  - results2/care_all_events_fraction.csv        (full event table, fraction method)

Usage:
    python run_care_evaluation.py
    python run_care_evaluation.py --results_dir <path>
"""

import re
import sys
import argparse
from pathlib import Path

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

import pandas as pd
from energy_fault_detector2.evaluation import CAREScore, Care2CompareDataset

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument('--results_dir', type=Path, default=BASE_DIR / 'results_if',
                    help='Root results directory. Default: results2')
args = parser.parse_args()

CARE_DATA_PATH = BASE_DIR / "data" / "CARE_To_Compare"
RESULTS_DIR    = Path(args.results_dir).resolve()

# ---------------------------------------------------------------------------
# Load C2C metadata
# ---------------------------------------------------------------------------
print("Loading CARE to Compare dataset metadata...")
c2c = Care2CompareDataset(path=CARE_DATA_PATH)
valid_event_ids = set(c2c.event_info_all['event_id'].tolist())

# ---------------------------------------------------------------------------
# Auto-discover result subfolders
# ---------------------------------------------------------------------------
FOLDER_RE = re.compile(r'^WindFarm([A-Za-z]+)_dataset(\d+)$')

datasets = []
for folder in sorted(RESULTS_DIR.iterdir()):
    if not folder.is_dir():
        continue
    m = FOLDER_RE.match(folder.name)
    if not m:
        continue
    event_id = int(m.group(2))
    if event_id not in valid_event_ids:
        print(f"[skip] {folder.name}: event_id {event_id} not found in C2C event_info")
        continue
    pred_file = folder / "predicted_anomalies.csv"
    if not pred_file.exists():
        print(f"[skip] {folder.name}: no predicted_anomalies.csv")
        continue
    datasets.append({"event_id": event_id, "folder": folder, "pred_file": pred_file})

print(f"\nFound {len(datasets)} result folders to evaluate.\n")

# ---------------------------------------------------------------------------
# Two CAREScore accumulators
# ---------------------------------------------------------------------------
care_crit     = CAREScore(anomaly_detection_method='criticality', criticality_threshold=72)
care_fraction = CAREScore(anomaly_detection_method='fraction',    min_fraction_anomalous=0.10)

evaluated_event_ids = []
skipped = []

for ds in datasets:
    event_id   = ds["event_id"]
    folder     = ds["folder"]
    pred_file  = ds["pred_file"]

    # -- ground truth ----------------------------------------------------------
    event_info  = c2c.get_event_info(event_id)
    event_label = event_info["event_label"]
    event_start = pd.Timestamp(event_info["event_start"])
    event_end   = pd.Timestamp(event_info["event_end"])

    print(f"\n{'-'*60}")
    print(f"Folder      : {folder.name}")
    print(f"Event ID    : {event_id}  |  Asset: {event_info['asset_id']}  |  Label: {event_label}")
    print(f"Description : {event_info.get('event_description', 'N/A')}")
    print(f"Start->End  : {event_start} -> {event_end}")

    # -- predictions -----------------------------------------------------------
    pred_df             = pd.read_csv(pred_file, index_col="time_stamp", parse_dates=True)
    predicted_anomalies = pred_df.iloc[:, 0].astype(bool)
    print(f"Predictions : {len(predicted_anomalies)} timesteps  "
          f"({int(predicted_anomalies.sum())} flagged as anomaly)")

    # -- test-data normal_index ------------------------------------------------
    try:
        x_test = c2c.load_event_dataset(event_id=event_id, test_only=True,
                                        index_column="time_stamp",
                                        use_readable_columns=False)
        _, normal_index = c2c.format_event_dataset(x_test)
        print(f"Test set    : {len(x_test)} rows  "
              f"({int(normal_index.sum())} normal, {int((~normal_index).sum())} non-normal)")
    except Exception as e:
        print(f"  [warn] Could not load test data: {e}  -> evaluating without normal_index")
        normal_index = None

    # -- check prediction window covers event ---------------------------------
    pred_min = predicted_anomalies.index.min()
    pred_max = predicted_anomalies.index.max()
    if event_start > pred_max or event_end < pred_min:
        print(f"  [skip] Event window ({event_start} -> {event_end}) "
              f"outside prediction range ({pred_min} -> {pred_max})")
        skipped.append(event_id)
        continue

    # -- evaluate --------------------------------------------------------------
    try:
        result_crit = care_crit.evaluate_event(
            event_start=event_start, event_end=event_end,
            event_label=event_label, predicted_anomalies=predicted_anomalies,
            normal_index=normal_index, event_id=event_id,
        )
        care_fraction.evaluate_event(
            event_start=event_start, event_end=event_end,
            event_label=event_label, predicted_anomalies=predicted_anomalies,
            normal_index=normal_index, event_id=event_id,
        )
    except ValueError as e:
        print(f"  [skip] evaluate_event failed: {e}")
        skipped.append(event_id)
        continue

    evaluated_event_ids.append(event_id)

    print("  Result  : " +
          "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in result_crit.items()))

    # -- save per-dataset detail -----------------------------------------------
    save_path = folder / "care_evaluated_events.csv"
    care_single = CAREScore(anomaly_detection_method='fraction', min_fraction_anomalous=0.10)
    care_single.evaluate_event(
        event_start=event_start, event_end=event_end,
        event_label=event_label, predicted_anomalies=predicted_anomalies,
        normal_index=normal_index, event_id=event_id,
    )
    care_single.save_evaluated_events(save_path)
    print(f"  Saved   : {save_path.relative_to(BASE_DIR)}")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print(f"\n{'='*60}")
print(f"Evaluated : {len(evaluated_event_ids)} events  |  Skipped: {len(skipped)}")
if skipped:
    print(f"Skipped event IDs: {skipped}")

n_anomaly = int((care_crit.evaluated_events['event_label'] == 'anomaly').sum()) if not care_crit.evaluated_events.empty else 0
n_normal  = int((care_crit.evaluated_events['event_label'] == 'normal').sum())  if not care_crit.evaluated_events.empty else 0
print(f"Event types in accumulator: {n_anomaly} anomaly, {n_normal} normal")

print(f"\n{'='*60}")
print("Evaluated events table (criticality method):")
print(care_crit.evaluated_events.to_string(index=False))

summary_rows = []
for label, care in [("criticality_threshold72", care_crit),
                    ("fraction_min10pct",        care_fraction)]:
    print(f"\n{'='*60}")
    print(f"Method: {label}")

    cov  = care.calculate_avg_coverage()
    earl = care.calculate_avg_earliness()
    acc  = care.calculate_avg_accuracy()
    rel  = care.calculate_reliability()

    print(f"  Avg Coverage  (F-score anomaly events) : {cov:.4f}")
    print(f"  Avg Earliness (weighted score)         : {earl:.4f}")
    print(f"  Avg Accuracy  (accuracy normal events) : {acc:.4f}")
    print(f"  Reliability   (event-wise F-score)     : {rel:.4f}")

    try:
        score = care.get_final_score()
        print(f"  *** CARE Score : {score:.4f} ***")
    except ValueError as e:
        score = float('nan')
        print(f"  *** CARE Score : N/A ({e}) ***")

    summary_rows.append({
        "method":        label,
        "avg_coverage":  cov,
        "avg_earliness": earl,
        "avg_accuracy":  acc,
        "reliability":   rel,
        "care_score":    score,
        "n_events":      len(evaluated_event_ids),
        "n_anomaly":     n_anomaly,
        "n_normal":      n_normal,
        "event_ids":     str(evaluated_event_ids),
    })

# -- save summary CSV ----------------------------------------------------------
summary_df  = pd.DataFrame(summary_rows)
summary_path = RESULTS_DIR / "care_score_summary.csv"
summary_df.to_csv(summary_path, index=False)
print(f"\nSummary saved to: {summary_path}")
print(summary_df[['method','avg_coverage','avg_earliness','avg_accuracy',
                  'reliability','care_score','n_events']].to_string(index=False))

# -- save full event table (fraction) -----------------------------------------
all_events_path = RESULTS_DIR / "care_all_events_fraction.csv"
care_fraction.save_evaluated_events(all_events_path)
print(f"\nAll evaluated events (fraction) saved to: {all_events_path}")
