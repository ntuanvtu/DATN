from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from energy_fault_detector2.fault_detector import FaultDetector
from energy_fault_detector2.quick_fault_detection import get_sensor_data


STATUS_LABELS: dict[int, str] = {
    0: "Normal Operation (Generating)",
    1: "Derated Operation (Load Limited)",
    2: "Idling (Waiting Wind)",
    3: "Service / Maintenance",
    4: "Downtime",
    5: "Other",
}

PAUSE_AI_STATUSES = {3, 4}

_STAT_ALIAS = {
    "average": "avg",
    "avg": "avg",
    "minimum": "min",
    "min": "min",
    "maximum": "max",
    "max": "max",
    "std": "std",
    "std_dev": "std",
    "stddev": "std",
    "standard_deviation": "std",
}


@dataclass
class EventContext:
    farm_name: str
    event_id: int
    asset_id: int | None
    event_label: str | None
    event_description: str | None
    event_start: pd.Timestamp | None
    event_end: pd.Timestamp | None
    dataset_path: Path
    event_info_path: Path
    feature_description_path: Path


@dataclass
class InferencePoint:
    timestamp: pd.Timestamp
    status_type: int | None
    status_text: str
    ai_paused: bool
    score: float | None
    threshold: float | None
    is_anomaly: bool | None
    recon_error: dict[str, float]
    context_metrics: dict[str, float | None]


def _read_csv_auto(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep=None, engine="python")
    except Exception:
        return pd.read_csv(path)


def parse_run_name(run_name: str) -> tuple[str, int] | None:
    if not run_name.startswith("WindFarm") or "_dataset" not in run_name:
        return None

    left, right = run_name.split("_dataset", 1)
    farm_letter = left.replace("WindFarm", "").strip()
    if not farm_letter:
        return None

    try:
        event_id = int(right)
    except ValueError:
        return None

    return f"Wind Farm {farm_letter}", event_id


def resolve_event_context(run_name: str, base_dir: Path) -> EventContext | None:
    parsed = parse_run_name(run_name)
    if parsed is None:
        return None

    farm_name, event_id = parsed
    farm_dir = base_dir / "data" / "CARE_To_Compare" / farm_name
    dataset_path = farm_dir / "datasets" / f"{event_id}.csv"
    event_info_path = farm_dir / "event_info.csv"
    feature_description_path = farm_dir / "feature_description.csv"

    if not dataset_path.exists() or not event_info_path.exists() or not feature_description_path.exists():
        return None

    info = _read_csv_auto(event_info_path)
    asset_id = None
    event_label = None
    event_description = None
    event_start = None
    event_end = None

    if "event_id" in info.columns:
        row = info.loc[pd.to_numeric(info["event_id"], errors="coerce") == event_id]
        if not row.empty:
            for asset_col in ["asset_id", "asset"]:
                if asset_col in row.columns:
                    asset_raw = pd.to_numeric(row.iloc[0][asset_col], errors="coerce")
                    if pd.notna(asset_raw):
                        asset_id = int(asset_raw)
                        break
            if "event_label" in row.columns:
                event_label = str(row.iloc[0]["event_label"])
            if "event_description" in row.columns:
                desc = row.iloc[0]["event_description"]
                if pd.notna(desc):
                    event_description = str(desc)
            if "event_start" in row.columns:
                start_raw = pd.to_datetime(row.iloc[0]["event_start"], errors="coerce")
                if pd.notna(start_raw):
                    event_start = pd.to_datetime(start_raw)
            if "event_end" in row.columns:
                end_raw = pd.to_datetime(row.iloc[0]["event_end"], errors="coerce")
                if pd.notna(end_raw):
                    event_end = pd.to_datetime(end_raw)

    return EventContext(
        farm_name=farm_name,
        event_id=event_id,
        asset_id=asset_id,
        event_label=event_label,
        event_description=event_description,
        event_start=event_start,
        event_end=event_end,
        dataset_path=dataset_path,
        event_info_path=event_info_path,
        feature_description_path=feature_description_path,
    )


def load_feature_name_map(feature_description_path: Path) -> dict[str, str]:
    if not feature_description_path.exists():
        return {}

    df = _read_csv_auto(feature_description_path)
    if df.empty or "sensor_name" not in df.columns:
        return {}

    stat_col = "statistics_type" if "statistics_type" in df.columns else "statistic_type"
    has_stat = stat_col in df.columns

    mapping: dict[str, str] = {}
    for _, row in df.iterrows():
        base = str(row.get("sensor_name", "")).strip()
        desc = str(row.get("description", "")).strip()
        unit = str(row.get("unit", "")).strip()
        if not base or not desc:
            continue

        label = desc if unit in {"", "nan", "None"} else f"{desc} ({unit})"

        mapping[base] = label

        if has_stat:
            raw_stats = str(row.get(stat_col, ""))
            stats = [s.strip().lower() for s in raw_stats.split(",") if s.strip()]
            for stat in stats:
                short = _STAT_ALIAS.get(stat, stat)
                mapping[f"{base}_{short}"] = label

    return mapping


def iter_test_rows(dataset_path: Path) -> Iterator[tuple[pd.Timestamp, pd.Series]]:
    df = _read_csv_auto(dataset_path)
    if df.empty:
        return

    if "time_stamp" in df.columns:
        df["time_stamp"] = pd.to_datetime(df["time_stamp"], errors="coerce")
        df = df.dropna(subset=["time_stamp"]).set_index("time_stamp")
    else:
        df.index = pd.to_datetime(df.index, errors="coerce")
        df = df[~df.index.isna()]

    if "train_test" in df.columns:
        token = df["train_test"].astype(str).str.strip().str.lower()
        is_test = token.isin({"test", "prediction", "pred", "false", "0"})
        if is_test.any():
            df = df.loc[is_test]

    df = df.sort_index()
    for ts, row in df.iterrows():
        yield pd.to_datetime(ts), row


def _pick_metric(row: pd.Series, candidates: list[str]) -> float | None:
    cols = {str(c).lower(): c for c in row.index}
    for cand in candidates:
        if cand in cols:
            val = pd.to_numeric(pd.Series([row[cols[cand]]]), errors="coerce").iloc[0]
            if pd.notna(val):
                return float(val)

    for c in row.index:
        c_low = str(c).lower()
        if any(pat in c_low for pat in candidates):
            val = pd.to_numeric(pd.Series([row[c]]), errors="coerce").iloc[0]
            if pd.notna(val):
                return float(val)
    return None


def extract_context_metrics(row: pd.Series) -> dict[str, float | None]:
    return {
        "wind_speed": _pick_metric(row, ["wind_speed_3_avg", "wind_speed_4", "wind_speed"]),
        "power": _pick_metric(row, ["power_30_avg", "power_29_avg", "power"]),
        "pitch": _pick_metric(row, ["sensor_5_avg", "pitch_angle"]),
        "reactive_power": _pick_metric(row, ["reactive_power_27_avg", "reactive_power_28_avg", "reactive_power"]),
    }


def status_from_row(row: pd.Series) -> tuple[int | None, str]:
    status_val = None
    for col in ["status_type_id", "status_type"]:
        if col in row.index:
            raw = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
            if pd.notna(raw):
                status_val = int(raw)
                break

    if status_val is None:
        return None, "Unknown"

    return status_val, STATUS_LABELS.get(status_val, f"Unknown ({status_val})")


class PointwiseInferenceEngine:
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.detector = FaultDetector()
        self.detector.load_models(str(model_path))

    def process_row(self, timestamp: pd.Timestamp, row: pd.Series) -> InferencePoint:
        status_code, status_text = status_from_row(row)
        ai_paused = status_code in PAUSE_AI_STATUSES if status_code is not None else False
        context = extract_context_metrics(row)

        row_df = pd.DataFrame([row])
        row_df.index = pd.DatetimeIndex([timestamp])
        sensor_df = get_sensor_data(row_df.copy())

        pred = self.detector.predict(sensor_data=sensor_df, root_cause_analysis=False)
        score = float(pred.anomaly_score.iloc[0]) if len(pred.anomaly_score) else None
        is_anomaly = bool(pred.predicted_anomalies.iloc[0]) if len(pred.predicted_anomalies) else None
        threshold = getattr(self.detector.threshold_selector, "threshold", None)

        recon_err = pred.recon_error.iloc[0] if not pred.recon_error.empty else pd.Series(dtype=float)
        recon_err_dict = {
            str(k): float(v)
            for k, v in pd.to_numeric(recon_err, errors="coerce").dropna().to_dict().items()
        }

        return InferencePoint(
            timestamp=timestamp,
            status_type=status_code,
            status_text=status_text,
            ai_paused=ai_paused,
            score=score,
            threshold=float(threshold) if threshold is not None else None,
            is_anomaly=is_anomaly,
            recon_error=recon_err_dict,
            context_metrics=context,
        )
