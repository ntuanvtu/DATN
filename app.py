from __future__ import annotations

import json
import re
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from influxdb_client import InfluxDBClient

from energy_fault_detector2.quick_fault_detection import get_sensor_data
from energy_fault_detector2.root_cause_analysis import calculate_mean_arcana_importances
from energy_fault_detector2.scada_runtime import (
    STATUS_LABELS,
    PointwiseInferenceEngine,
    load_feature_name_map,
)

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:  # pragma: no cover - fallback for environments without package
    st_autorefresh = None


_native_fragment = getattr(st, 'fragment', None)
_HAS_NATIVE_FRAGMENT = _native_fragment is not None
if _native_fragment is None:
    def _native_fragment(*args, **kwargs):
        def decorator(func):
            return func

        return decorator


st.set_page_config(page_title='SCADA Operator Console', layout='wide')

WORKSPACE_DIR = Path(__file__).resolve().parent
MODELS_DIR = WORKSPACE_DIR / 'model_by_asset'  # New structure: WindFarmC/asset_XX/YYYYMMDD_HHMMSS
DATA_DIR = WORKSPACE_DIR / 'data' / 'CARE_To_Compare'

INFLUX_URL = 'http://localhost:8086'
INFLUX_ORG = 'scada_org'
INFLUX_BUCKET = 'scada_bucket'
INFLUX_TOKEN = 'scada-token-2026'
AI_INFERENCE_MEASUREMENT = 'ai_inference'
AI_EVENTS_MEASUREMENT = 'ai_events'
AI_RCA_MEASUREMENT = 'ai_rca'


def _apply_styles() -> None:
    st.markdown(
        """
        <style>
            .stApp {
                background: linear-gradient(180deg, #f1f5f9 0%, #e2e8f0 100%);
                color: #0f172a;
            }
            .stApp, .stMarkdown, .stText, p, label, span {
                color: #0f172a;
            }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #0b1220 0%, #111827 100%);
                color: #e5e7eb;
                border-right: 1px solid #1f2937;
            }
            [data-testid="stSidebar"] * {
                color: #e5e7eb !important;
            }
            [data-testid="metric-container"] {
                background: #f8fafc;
                border: 1px solid #cbd5e1;
                border-radius: 12px;
                padding: 10px 12px;
            }
            [data-testid="metric-container"] [data-testid="stMetricLabel"] {
                color: #0f172a !important;
                font-weight: 700 !important;
            }
            [data-testid="metric-container"] [data-testid="stMetricValue"] {
                color: #111827 !important;
                font-weight: 700 !important;
            }
            [data-testid="metric-container"] [data-testid="stMetricDelta"] {
                color: #334155 !important;
            }
            [data-testid="stSidebar"] [data-testid="stSelectbox"] label,
            [data-testid="stSidebar"] [data-testid="stSelectbox"] * {
                color: #e2e8f0 !important;
            }
            [data-testid="stSidebar"] [data-testid="stSelectbox"] input,
            [data-testid="stSidebar"] [data-testid="stSelectbox"] div[role="combobox"],
            [data-testid="stSidebar"] [data-testid="stSelectbox"] span {
                color: #f8fafc !important;
            }
            [data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
                color: #f8fafc !important;
                background-color: #1f2937 !important;
            }
            [data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] [role="combobox"] {
                color: #f8fafc !important;
            }
            [data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] svg {
                fill: #e5e7eb !important;
            }
            [data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] {
                background: #1f2937;
                border-radius: 8px;
            }
            [data-testid="stSidebar"] [data-testid="stSelectbox"] svg {
                fill: #e5e7eb !important;
            }
            [data-testid="stSidebar"] [data-testid="stNumberInput"] label,
            [data-testid="stSidebar"] [data-testid="stNumberInput"] * {
                color: #e2e8f0 !important;
            }
            [data-testid="stSidebar"] [data-testid="stNumberInput"] input {
                color: #f8fafc !important;
                background-color: #1f2937 !important;
                border: 1px solid #4b5563 !important;
            }
            .panel-note {
                border-left: 4px solid #0369a1;
                background: #e0f2fe;
                color: #0c4a6e;
                padding: 8px 10px;
                border-radius: 8px;
                margin-bottom: 8px;
            }
            .status-pill {
                display: inline-block;
                padding: 6px 10px;
                border-radius: 999px;
                font-weight: 600;
                margin-right: 8px;
                border: 1px solid transparent;
            }
            .status-green {
                background: #dcfce7;
                color: #166534;
                border-color: #86efac;
            }
            .status-red {
                background: #fee2e2;
                color: #991b1b;
                border-color: #fca5a5;
            }
            .status-gray {
                background: #e5e7eb;
                color: #374151;
                border-color: #cbd5e1;
            }
            .status-blue {
                background: #dbeafe;
                color: #1d4ed8;
                border-color: #93c5fd;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _list_model_dirs(models_dir: str) -> list[str]:
    base = Path(models_dir)
    if not base.exists():
        return []

    out: list[Path] = []
    for child in base.rglob('config.yaml'):
        model_dir = child.parent
        if (model_dir / 'autoencoder').exists() and (model_dir / 'data_preprocessor').exists():
            out.append(model_dir)

    return [str(p) for p in sorted(out, key=lambda x: x.stat().st_mtime, reverse=True)]


def _extract_farm_asset_from_model_path(model_path: str) -> tuple[str, str] | None:
    # New structure: model_by_asset/WindFarmC/asset_XX/YYYYMMDD_HHMMSS
    # Extract asset_id from parent directory name
    parts = Path(model_path).parts
    if len(parts) >= 2:
        asset_parent = parts[-2]  # e.g., 'asset_12'
        if asset_parent.startswith('asset_'):
            asset_id = asset_parent.replace('asset_', '')
            farm_name = 'WindFarmC'  # Fixed farm
            return farm_name, asset_id
    return None


def _build_model_index(model_paths: list[str]) -> dict[str, list[str]]:
    # Index by asset_id only (since only one farm WindFarmC)
    out: dict[str, list[str]] = {}
    for path in model_paths:
        parsed = _extract_farm_asset_from_model_path(path)
        if parsed is None:
            continue
        farm_name, asset_id = parsed
        out.setdefault(asset_id, []).append(path)

    for key in out:
        out[key] = sorted(out[key])
    return out


def resolve_model_dir(selected_asset: str, model_index: dict[str, list[str]]) -> str | None:
    # Resolve most recent model for given asset
    candidates = model_index.get(selected_asset, [])
    if not candidates:
        return None
    return candidates[0]


def _farm_code_to_display_name(farm_code: str) -> str:
    if farm_code.startswith('WindFarm'):
        suffix = farm_code.replace('WindFarm', '', 1)
        return f'Wind Farm {suffix}'
    return farm_code


@st.cache_resource(show_spinner=True)
def _load_engine(model_path: str) -> PointwiseInferenceEngine:
    return PointwiseInferenceEngine(Path(model_path))


@st.cache_data(show_spinner=False)
def _load_feature_map_by_farm(farm_code: str) -> dict[str, str]:
    feature_path = DATA_DIR / _farm_code_to_display_name(farm_code) / 'feature_description.csv'
    if not feature_path.exists():
        return {}
    return load_feature_name_map(feature_path)


@st.cache_resource(show_spinner=False)
def _get_influx_client() -> InfluxDBClient:
    return InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)


@st.cache_resource(show_spinner=False)
def _get_rca_executor() -> ThreadPoolExecutor:
    # Single worker keeps compute bounded and avoids overloading TensorFlow session resources.
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix='rca-bg')


def _query_current_window(selected_farm: str, selected_turbine: str, window_seconds: int = 60) -> pd.DataFrame:
    query_api = _get_influx_client().query_api()
    # Phase 1: Retrieve the most recent N points instead of wall-clock relative trailing window
    point_limit = max(100, int(window_seconds))
    flux_query = f'''
from(bucket: "{INFLUX_BUCKET}")
  |> range(start: 0)
  |> filter(fn: (r) => r._measurement == "telemetry")
  |> filter(fn: (r) => r.farm == "{selected_farm}" and r.turbine == "{selected_turbine}")
  |> tail(n: {point_limit})
  |> pivot(rowKey:["_time"], columnKey:["_field"], valueColumn: "_value")
  |> sort(columns: ["_time"])
'''
    try:
        result = query_api.query_data_frame(flux_query)
    except Exception:
        # Fallback if no records found or error
        return pd.DataFrame()

    if isinstance(result, list):
        frames = [x for x in result if isinstance(x, pd.DataFrame) and not x.empty]
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True)
    else:
        df = result

    if df is None or df.empty:
        return pd.DataFrame()

    meta_cols = {
        'result',
        'table',
        '_start',
        '_stop',
        '_measurement',
        'farm',
        'turbine',
    }

    if '_time' not in df.columns:
        return pd.DataFrame()

    df['_time'] = pd.to_datetime(df['_time'], errors='coerce')
    df = df.dropna(subset=['_time']).sort_values('_time').set_index('_time')

    keep_cols = [col for col in df.columns if col not in meta_cols]
    df = df[keep_cols]

    # Keep only payloads produced by the strict-schema realtime workers.
    if 'schema_version' in df.columns:
        schema_series = pd.to_numeric(df['schema_version'], errors='coerce')
        df = df.loc[schema_series == 1.0].copy()
        df = df.drop(columns=['schema_version'], errors='ignore')

    # Deduplicate by timestamp in case multiple query tables overlap.
    df = df[~df.index.duplicated(keep='last')]
    return df


def _query_ai_window(selected_farm: str, selected_turbine: str, window_seconds: int = 120) -> pd.DataFrame:
    query_api = _get_influx_client().query_api()
    point_limit = max(100, int(window_seconds))
    flux_query = f'''
from(bucket: "{INFLUX_BUCKET}")
  |> range(start: 0)
  |> filter(fn: (r) => r._measurement == "{AI_INFERENCE_MEASUREMENT}")
  |> filter(fn: (r) => r.farm == "{selected_farm}" and r.turbine == "{selected_turbine}")
  |> tail(n: {point_limit})
  |> pivot(rowKey:["_time"], columnKey:["_field"], valueColumn: "_value")
  |> sort(columns: ["_time"])
'''
    try:
        result = query_api.query_data_frame(flux_query)
    except Exception:
        return pd.DataFrame()

    if isinstance(result, list):
        frames = [x for x in result if isinstance(x, pd.DataFrame) and not x.empty]
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True)
    else:
        df = result

    if df is None or df.empty:
        return pd.DataFrame()

    meta_cols = {
        'result',
        'table',
        '_start',
        '_stop',
        '_measurement',
        'farm',
        'turbine',
        'model',
    }

    if '_time' not in df.columns:
        return pd.DataFrame()

    df['_time'] = pd.to_datetime(df['_time'], errors='coerce')
    df = df.dropna(subset=['_time']).sort_values('_time').set_index('_time')

    keep_cols = [col for col in df.columns if col not in meta_cols]
    df = df[keep_cols]
    df = df[~df.index.duplicated(keep='last')]
    return df


def _query_ai_processed_count(selected_farm: str, selected_turbine: str, hours_back: int = 24) -> int:
    query_api = _get_influx_client().query_api()
    flux_query = f'''
from(bucket: "{INFLUX_BUCKET}")
  |> range(start: 0)
  |> filter(fn: (r) => r._measurement == "{AI_INFERENCE_MEASUREMENT}")
  |> filter(fn: (r) => r.farm == "{selected_farm}" and r.turbine == "{selected_turbine}")
  |> filter(fn: (r) => r._field == "message_id")
  |> count()
'''
    try:
        result = query_api.query_data_frame(flux_query)
    except Exception:
        return 0

    if isinstance(result, list):
        frames = [x for x in result if isinstance(x, pd.DataFrame) and not x.empty]
        if not frames:
            return 0
        df = pd.concat(frames, ignore_index=True)
    else:
        df = result

    if df is None or df.empty or '_value' not in df.columns:
        return 0

    counts = pd.to_numeric(df['_value'], errors='coerce').dropna()
    if counts.empty:
        return 0
    return int(counts.sum())


def _query_ai_events(selected_farm: str, selected_turbine: str, hours_back: int = 24) -> pd.DataFrame:
    query_api = _get_influx_client().query_api()
    flux_query = f'''
from(bucket: "{INFLUX_BUCKET}")
  |> range(start: 0)
  |> filter(fn: (r) => r._measurement == "{AI_EVENTS_MEASUREMENT}")
  |> filter(fn: (r) => r.farm == "{selected_farm}" and r.turbine == "{selected_turbine}")
  |> pivot(rowKey:["_time"], columnKey:["_field"], valueColumn: "_value")
  |> sort(columns: ["_time"])
'''
    try:
        result = query_api.query_data_frame(flux_query)
    except Exception:
        return pd.DataFrame()
    if isinstance(result, list):
        frames = [x for x in result if isinstance(x, pd.DataFrame) and not x.empty]
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True)
    else:
        df = result

    if df is None or df.empty or '_time' not in df.columns:
        return pd.DataFrame()

    df['_time'] = pd.to_datetime(df['_time'], errors='coerce')
    return df.sort_values('_time').reset_index(drop=True)


def _query_ai_rca(selected_farm: str, selected_turbine: str, hours_back: int = 24) -> pd.DataFrame:
    query_api = _get_influx_client().query_api()
    flux_query = f'''
from(bucket: "{INFLUX_BUCKET}")
  |> range(start: 0)
  |> filter(fn: (r) => r._measurement == "{AI_RCA_MEASUREMENT}")
  |> filter(fn: (r) => r.farm == "{selected_farm}" and r.turbine == "{selected_turbine}")
  |> pivot(rowKey:["_time"], columnKey:["_field"], valueColumn: "_value")
  |> sort(columns: ["_time"])
'''
    try:
        result = query_api.query_data_frame(flux_query)
    except Exception:
        return pd.DataFrame()
    if isinstance(result, list):
        frames = [x for x in result if isinstance(x, pd.DataFrame) and not x.empty]
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True)
    else:
        df = result

    if df is None or df.empty or '_time' not in df.columns:
        return pd.DataFrame()

    df['_time'] = pd.to_datetime(df['_time'], errors='coerce')
    return df.sort_values('_time').reset_index(drop=True)


def _query_time_range(
    selected_farm: str,
    selected_turbine: str,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
    measurement: str,
) -> pd.DataFrame:
    """Query historical data for a specific time range from InfluxDB."""
    query_api = _get_influx_client().query_api()
    start_iso = start_time.isoformat() + 'Z'
    end_iso = end_time.isoformat() + 'Z'
    
    flux_query = f'''
from(bucket: "{INFLUX_BUCKET}")
  |> range(start: {start_iso}, stop: {end_iso})
  |> filter(fn: (r) => r._measurement == "{measurement}")
  |> filter(fn: (r) => r.farm == "{selected_farm}" and r.turbine == "{selected_turbine}")
  |> pivot(rowKey:["_time"], columnKey:["_field"], valueColumn: "_value")
  |> sort(columns: ["_time"])
'''
    result = query_api.query_data_frame(flux_query)
    if isinstance(result, list):
        frames = [x for x in result if isinstance(x, pd.DataFrame) and not x.empty]
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True)
    else:
        df = result

    if df is None or df.empty or '_time' not in df.columns:
        return pd.DataFrame()

    meta_cols = {'result', 'table', '_start', '_stop', '_measurement', 'farm', 'turbine', 'model'}
    df['_time'] = pd.to_datetime(df['_time'], errors='coerce')
    df = df.dropna(subset=['_time']).sort_values('_time').set_index('_time')
    keep_cols = [col for col in df.columns if col not in meta_cols]
    df = df[keep_cols]
    df = df[~df.index.duplicated(keep='last')]
    return df


def _safe_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    token = str(value).strip().lower()
    if token in {'true', '1', 'yes'}:
        return True
    if token in {'false', '0', 'no'}:
        return False
    return None


def _load_json_map(value: Any) -> dict[str, float]:
    if value is None:
        return {}
    text = str(value).strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except Exception:
        return {}

    if not isinstance(parsed, dict):
        return {}

    out: dict[str, float] = {}
    for k, v in parsed.items():
        num = pd.to_numeric(pd.Series([v]), errors='coerce').iloc[0]
        if pd.notna(num):
            out[str(k)] = float(num)
    return out


def _normalize_timestamp(value: Any) -> pd.Timestamp:
    ts = pd.to_datetime(value, errors='coerce')
    if pd.isna(ts):
        return pd.NaT
    if getattr(ts, 'tzinfo', None) is not None:
        return ts.tz_convert(None)
    return ts


def _process_influx_inference_points(
    state: dict[str, Any],
    current_window_df: pd.DataFrame,
    ai_window_df: pd.DataFrame,
) -> None:
    if ai_window_df.empty:
        return

    working_df = ai_window_df.sort_index()

    source_lookup: dict[str, dict[str, Any]] = {}
    message_lookup: dict[str, dict[str, Any]] = {}
    ingest_lookup: dict[int, dict[str, Any]] = {}

    cache_source_lookup = state.setdefault('telemetry_source_cache', {})
    cache_message_lookup = state.setdefault('telemetry_message_cache', {})
    cache_ingest_lookup = state.setdefault('telemetry_ingest_cache', {})
    if not isinstance(cache_source_lookup, dict):
        cache_source_lookup = {}
        state['telemetry_source_cache'] = cache_source_lookup
    if not isinstance(cache_message_lookup, dict):
        cache_message_lookup = {}
        state['telemetry_message_cache'] = cache_message_lookup
    if not isinstance(cache_ingest_lookup, dict):
        cache_ingest_lookup = {}
        state['telemetry_ingest_cache'] = cache_ingest_lookup

    source_lookup.update(cache_source_lookup)
    message_lookup.update(cache_message_lookup)
    ingest_lookup.update(cache_ingest_lookup)

    if not current_window_df.empty:
        for idx, row in current_window_df.iterrows():
            row_dict = row.to_dict()

            source_raw = row_dict.get('source_time_stamp')
            if source_raw is not None:
                source_key = str(_normalize_timestamp(source_raw))
                if source_key != 'NaT':
                    source_lookup[source_key] = row_dict
                    cache_source_lookup[source_key] = row_dict

            message_raw = row_dict.get('message_id')
            if message_raw is not None and str(message_raw).strip() != '':
                message_token = str(message_raw)
                message_lookup[message_token] = row_dict
                cache_message_lookup[message_token] = row_dict

            ingest_key = int(pd.Timestamp(idx).value)
            ingest_lookup[ingest_key] = row_dict
            cache_ingest_lookup[ingest_key] = row_dict

    processed_ids = state.setdefault('processed_message_ids', set())
    if not isinstance(processed_ids, set):
        processed_ids = set()
        state['processed_message_ids'] = processed_ids

    points_added = 0
    for ts, row in working_df.iterrows():
        message_id_raw = row.get('message_id') if isinstance(row, pd.Series) else None
        message_id = str(message_id_raw).strip() if pd.notna(message_id_raw) else ''
        unique_id = message_id if message_id else str(ts)

        if unique_id in processed_ids:
            continue

        infer_ts = _normalize_timestamp(row.get('source_time_stamp')) if row.get('source_time_stamp') is not None else pd.NaT
        if pd.isna(infer_ts):
            infer_ts = _normalize_timestamp(ts)

        score = pd.to_numeric(pd.Series([row.get('score')]), errors='coerce').iloc[0]
        threshold = pd.to_numeric(pd.Series([row.get('threshold')]), errors='coerce').iloc[0]
        status_code_raw = pd.to_numeric(pd.Series([row.get('status_type')]), errors='coerce').iloc[0]

        status_code = int(status_code_raw) if pd.notna(status_code_raw) else None
        status_text = str(row.get('status_text')) if row.get('status_text') is not None else 'Unknown'
        is_anomaly = _safe_bool(row.get('is_anomaly'))
        ai_paused = bool(_safe_bool(row.get('ai_paused')))

        state['hist_time'].append(infer_ts)
        state['hist_score'].append(float(score) if pd.notna(score) else None)
        state['hist_threshold'].append(float(threshold) if pd.notna(threshold) else None)
        state['hist_status_text'].append(status_text)
        state['hist_status_code'].append(status_code)
        state['hist_ai_flag'].append(is_anomaly)
        state['hist_ai_paused'].append(ai_paused)

        wind_speed = pd.to_numeric(pd.Series([row.get('wind_speed')]), errors='coerce').iloc[0]
        power = pd.to_numeric(pd.Series([row.get('power')]), errors='coerce').iloc[0]
        pitch = pd.to_numeric(pd.Series([row.get('pitch')]), errors='coerce').iloc[0]
        reactive_power = pd.to_numeric(pd.Series([row.get('reactive_power')]), errors='coerce').iloc[0]

        state['hist_wind_speed'].append(float(wind_speed) if pd.notna(wind_speed) else None)
        state['hist_power'].append(float(power) if pd.notna(power) else None)
        state['hist_pitch'].append(float(pitch) if pd.notna(pitch) else None)
        state['hist_reactive_power'].append(float(reactive_power) if pd.notna(reactive_power) else None)

        feature_row = message_lookup.get(message_id) if message_id else None
        source_key = str(infer_ts)
        if feature_row is None:
            feature_row = source_lookup.get(source_key)
        if feature_row is None:
            feature_row = ingest_lookup.get(int(pd.Timestamp(ts).value))
        if feature_row is None:
            feature_row = {
                'wind_speed': float(wind_speed) if pd.notna(wind_speed) else None,
                'power': float(power) if pd.notna(power) else None,
                'pitch': float(pitch) if pd.notna(pitch) else None,
                'reactive_power': float(reactive_power) if pd.notna(reactive_power) else None,
            }
        state['hist_feature_rows'].append(feature_row)

        recon_error = _load_json_map(row.get('recon_error_json'))
        if is_anomaly and recon_error:
            point_score = float(score) if pd.notna(score) else None
            state['anomaly_snapshots'].append(
                {
                    'timestamp': infer_ts,
                    'recon_error': recon_error,
                    'score': point_score,
                }
            )
            if state.get('selected_snapshot_ts') is None:
                state['selected_snapshot_ts'] = str(infer_ts)

        state['hist_diag_level'].append('yellow' if is_anomaly else 'normal')
        state['last_processed_ns'] = max(int(state.get('last_processed_ns', -1)), int(pd.Timestamp(ts).value))
        processed_ids.add(unique_id)
        points_added += 1

    if points_added > 0:
        keys = [
            'hist_time', 'hist_score', 'hist_threshold', 'hist_status_text', 'hist_status_code',
            'hist_ai_flag', 'hist_ai_paused', 'hist_wind_speed', 'hist_power', 'hist_pitch',
            'hist_reactive_power', 'hist_feature_rows', 'hist_diag_level'
        ]
        try:
            zipped = list(zip(*(state[k] for k in keys)))
            zipped.sort(key=lambda x: x[0])
            for index, k in enumerate(keys):
                state[k] = [row[index] for row in zipped]
        except Exception:
            pass

    if len(processed_ids) > 8000:
        state['processed_message_ids'] = set(list(processed_ids)[-4000:])

    if len(cache_message_lookup) > 12000:
        keep_keys = list(cache_message_lookup.keys())[-6000:]
        state['telemetry_message_cache'] = {k: cache_message_lookup[k] for k in keep_keys}
    if len(cache_source_lookup) > 12000:
        keep_keys = list(cache_source_lookup.keys())[-6000:]
        state['telemetry_source_cache'] = {k: cache_source_lookup[k] for k in keep_keys}
    if len(cache_ingest_lookup) > 12000:
        keep_keys = list(cache_ingest_lookup.keys())[-6000:]
        state['telemetry_ingest_cache'] = {k: cache_ingest_lookup[k] for k in keep_keys}

    _trim_state_lists(state)


def _sync_events_from_influx(state: dict[str, Any], events_df: pd.DataFrame, rca_df: pd.DataFrame) -> None:
    event_spans: list[dict[str, Any]] = []
    if not events_df.empty:
        for _, row in events_df.iterrows():
            ev_start = pd.to_datetime(row.get('event_start'), errors='coerce')
            ev_end = pd.to_datetime(row.get('event_end'), errors='coerce')
            length_raw = pd.to_numeric(pd.Series([row.get('length')]), errors='coerce').iloc[0]
            if pd.isna(ev_start) or pd.isna(ev_end):
                continue
            event_spans.append(
                {
                    'event_start': ev_start,
                    'event_end': ev_end,
                    'length': int(length_raw) if pd.notna(length_raw) else 0,
                }
            )
    state['confirmed_event_spans'] = event_spans[-200:]

    rca_events: list[dict[str, Any]] = []
    if not rca_df.empty:
        for _, row in rca_df.iterrows():
            ev_start = pd.to_datetime(row.get('event_start'), errors='coerce')
            ev_end = pd.to_datetime(row.get('event_end'), errors='coerce')
            length_raw = pd.to_numeric(pd.Series([row.get('length')]), errors='coerce').iloc[0]
            importances = _load_json_map(row.get('importance_json'))
            if pd.isna(ev_start) or pd.isna(ev_end) or not importances:
                continue
            rca_events.append(
                {
                    'event_start': ev_start,
                    'event_end': ev_end,
                    'length': int(length_raw) if pd.notna(length_raw) else 0,
                    'importances': importances,
                }
            )
    state['rca_event_snapshots'] = rca_events[-200:]


def _required_columns_for_model(engine: PointwiseInferenceEngine) -> list[str]:
    preprocessor = getattr(engine.detector, 'data_preprocessor', None)
    if preprocessor is None:
        return []

    named_steps = getattr(preprocessor, 'named_steps', None)
    if not named_steps:
        return []

    column_selector = named_steps.get('column_selector')
    if column_selector is None:
        return []

    feature_names_out = getattr(column_selector, 'feature_names_out_', None)
    if not feature_names_out:
        return []

    return [str(col) for col in feature_names_out]


def _validate_required_columns(
    df: pd.DataFrame,
    engine: PointwiseInferenceEngine,
) -> list[str]:
    if df.empty:
        return []

    required_cols = _required_columns_for_model(engine)
    if not required_cols:
        return []

    missing_cols = [col for col in required_cols if col not in df.columns]
    return missing_cols


def _initial_window_seconds(state: dict[str, Any], default_seconds: int = 60) -> int:
    if state.get('hist_time'):
        return default_seconds
    return min(30, default_seconds)


def _get_stream_state(stream_key: str) -> dict[str, Any]:
    all_states = st.session_state.setdefault('stream_states', {})
    if stream_key not in all_states:
        all_states[stream_key] = {
            'last_processed_ns': -1,
            'hist_time': [],
            'hist_score': [],
            'hist_threshold': [],
            'hist_status_text': [],
            'hist_status_code': [],
            'hist_ai_flag': [],
            'hist_ai_paused': [],
            'hist_wind_speed': [],
            'hist_power': [],
            'hist_pitch': [],
            'hist_reactive_power': [],
            'hist_feature_rows': [],
            'hist_diag_level': [],
            'anomaly_snapshots': [],
            'confirmed_event_spans': [],
            'rca_event_snapshots': [],
            'pending_rca_jobs': [],
            'overview_features': [],
            'selected_snapshot_ts': None,
            'current_event_count': 0,
            'rca_computed_for_current_event': False,
            'event_rows': [],
            'telemetry_source_cache': {},
            'telemetry_message_cache': {},
            'telemetry_ingest_cache': {},
        }
    return all_states[stream_key]


def _get_query_params() -> dict[str, str]:
    query_params = getattr(st, 'query_params', None)
    if query_params is not None:
        try:
            return {str(key): str(query_params.get(key)) for key in query_params}
        except Exception:
            return {}

    try:
        raw_params = st.experimental_get_query_params()
    except Exception:
        return {}

    out: dict[str, str] = {}
    for key, value in raw_params.items():
        if isinstance(value, list):
            out[str(key)] = str(value[-1]) if value else ''
        else:
            out[str(key)] = str(value)
    return out


def _set_query_params(params: dict[str, Any]) -> None:
    clean_params = {str(key): str(value) for key, value in params.items() if value is not None and str(value) != ''}
    query_params = getattr(st, 'query_params', None)
    if query_params is not None:
        try:
            query_params.clear()
            query_params.update(clean_params)
            return
        except Exception:
            pass

    try:
        st.experimental_set_query_params(**clean_params)
    except Exception:
        pass


def _session_setdefault(name: str, default: Any) -> Any:
    if name not in st.session_state:
        st.session_state[name] = default
    return st.session_state[name]


def _trim_state_lists(state: dict[str, Any], max_points: int = 900) -> None:
    keys = [
        'hist_time',
        'hist_score',
        'hist_threshold',
        'hist_status_text',
        'hist_status_code',
        'hist_ai_flag',
        'hist_ai_paused',
        'hist_wind_speed',
        'hist_power',
        'hist_pitch',
        'hist_reactive_power',
        'hist_feature_rows',
        'hist_diag_level',
    ]
    for key in keys:
        vals = state.get(key, [])
        if len(vals) > max_points:
            state[key] = vals[-max_points:]

    snaps = state.get('anomaly_snapshots', [])
    if len(snaps) > max_points:
        state['anomaly_snapshots'] = snaps[-max_points:]

    rca_snaps = state.get('rca_event_snapshots', [])
    if len(rca_snaps) > 200:
        state['rca_event_snapshots'] = rca_snaps[-200:]

    spans = state.get('confirmed_event_spans', [])
    if len(spans) > 200:
        state['confirmed_event_spans'] = spans[-200:]


def _compute_rca_importances(engine: PointwiseInferenceEngine, event_df: pd.DataFrame) -> dict[str, float] | None:
    sensor_window = get_sensor_data(event_df)
    if sensor_window.empty:
        return None

    bias, _, _ = engine.detector.run_root_cause_analysis(
        sensor_data=sensor_window,
        track_losses=False,
        track_bias=False,
    )
    importances = calculate_mean_arcana_importances(bias_data=bias)
    if importances is None or len(importances) == 0:
        return None
    return {str(k): float(v) for k, v in importances.dropna().to_dict().items()}


def _submit_rca_job(engine: PointwiseInferenceEngine, event_df: pd.DataFrame) -> Future:
    return _get_rca_executor().submit(_compute_rca_importances, engine, event_df)


def _harvest_completed_rca_jobs(state: dict[str, Any]) -> None:
    pending = state.get('pending_rca_jobs', [])
    if not pending:
        return

    remaining: list[dict[str, Any]] = []
    for job in pending:
        fut = job.get('future')
        if not isinstance(fut, Future):
            continue
        if not fut.done():
            remaining.append(job)
            continue

        event_start = pd.to_datetime(job.get('event_start'))
        event_end = pd.to_datetime(job.get('event_end'))
        event_length = int(job.get('length', 0))

        try:
            importances = fut.result()
        except Exception:
            importances = None

        if importances:
            state['rca_event_snapshots'].append(
                {
                    'event_start': event_start,
                    'event_end': event_end,
                    'length': event_length,
                    'importances': importances,
                }
            )

    state['pending_rca_jobs'] = remaining


def _process_new_points(
    engine: PointwiseInferenceEngine,
    state: dict[str, Any],
    current_window_df: pd.DataFrame,
    min_event_length: int,
) -> None:
    if current_window_df.empty:
        return

    working_df = current_window_df.sort_index()
    index_ns = pd.Index(working_df.index).view('i8')
    last_processed_ns = int(state.get('last_processed_ns', -1))

    new_rows = working_df.loc[index_ns > last_processed_ns]
    if new_rows.empty:
        return

    for ts, row in new_rows.iterrows():
        source_ts = row.get('source_time_stamp') if isinstance(row, pd.Series) else None
        infer_ts = pd.to_datetime(source_ts, errors='coerce') if source_ts is not None else pd.NaT
        if pd.isna(infer_ts):
            infer_ts = pd.to_datetime(ts)

        point = engine.process_row(timestamp=infer_ts, row=row)

        state['hist_time'].append(point.timestamp)
        state['hist_score'].append(point.score)
        state['hist_threshold'].append(point.threshold)
        state['hist_status_text'].append(point.status_text)
        state['hist_status_code'].append(point.status_type)
        state['hist_ai_flag'].append(point.is_anomaly)
        state['hist_ai_paused'].append(point.ai_paused)
        state['hist_wind_speed'].append(point.context_metrics.get('wind_speed'))
        state['hist_power'].append(point.context_metrics.get('power'))
        state['hist_pitch'].append(point.context_metrics.get('pitch'))
        state['hist_reactive_power'].append(point.context_metrics.get('reactive_power'))
        state['hist_feature_rows'].append(row.to_dict())

        is_anomaly = bool(point.is_anomaly) if point.is_anomaly is not None else False
        if is_anomaly and point.recon_error:
            state['anomaly_snapshots'].append(
                {
                    'timestamp': point.timestamp,
                    'recon_error': point.recon_error,
                    'score': point.score,
                }
            )
            if state.get('selected_snapshot_ts') is None:
                state['selected_snapshot_ts'] = str(pd.to_datetime(point.timestamp))

        if is_anomaly:
            state['current_event_count'] = int(state.get('current_event_count', 0)) + 1
            # Keep event timeline aligned with plotted inference timestamps.
            state['event_rows'].append((pd.to_datetime(point.timestamp), row.to_dict()))
            state['hist_diag_level'].append('yellow')
        else:
            state['hist_diag_level'].append('normal')

            streak = int(state.get('current_event_count', 0))
            if streak >= min_event_length and len(state.get('event_rows', [])) >= min_event_length:
                event_rows = state['event_rows'][-streak:]
                event_df = pd.DataFrame([x[1] for x in event_rows], index=[x[0] for x in event_rows]).sort_index()
                event_start = pd.to_datetime(event_df.index[0])
                event_end = pd.to_datetime(event_df.index[-1])
                event_length = len(event_df)

                state['confirmed_event_spans'].append(
                    {
                        'event_start': event_start,
                        'event_end': event_end,
                        'length': event_length,
                    }
                )

                future = _submit_rca_job(engine=engine, event_df=event_df)
                state['pending_rca_jobs'].append(
                    {
                        'future': future,
                        'event_start': event_start,
                        'event_end': event_end,
                        'length': event_length,
                    }
                )

            state['current_event_count'] = 0
            state['event_rows'] = []
            state['rca_computed_for_current_event'] = False

        state['last_processed_ns'] = max(int(state.get('last_processed_ns', -1)), int(pd.Timestamp(ts).value))

    _trim_state_lists(state)


def _latest(state: dict[str, Any], key: str):
    vals = state.get(key, [])
    return vals[-1] if vals else None


def _candidate_numeric_features(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return []

    excluded = {
        'source_time_stamp',
        'schema_version',
        'train_test',
        'time_stamp',
    }

    candidates: list[str] = []
    for col in df.columns:
        name = str(col)
        name_l = name.lower()
        if name_l in excluded:
            continue
        if name_l == 'id' or name_l.endswith('_id'):
            continue
        
        # Apply pipeline filter (keep avg, drop min/max/std/cnt/time) reducing UI load by 70%
        if name_l.endswith(('_min', '_max', '_std', '_dev', '_cnt', '_min_time', '_max_time')):
            continue

        series = pd.to_numeric(df[name], errors='coerce')
        if series.notna().any():
            candidates.append(name)

    return sorted(candidates)


def _default_overview_features(available_features: list[str]) -> list[str]:
    preferred = ['wind_speed', 'power', 'pitch', 'reactive_power']
    selected = [f for f in preferred if f in available_features]
    if len(selected) < 4:
        for feat in available_features:
            if feat not in selected:
                selected.append(feat)
            if len(selected) >= 4:
                break
    return selected[:4]


def _latest_numeric_feature_value(state: dict[str, Any], feature: str):
    rows = state.get('hist_feature_rows', [])
    for row in reversed(rows):
        if not isinstance(row, dict):
            continue
        if feature not in row:
            continue
        parsed = pd.to_numeric(pd.Series([row.get(feature)]), errors='coerce').iloc[0]
        if pd.notna(parsed):
            return float(parsed)
    return None


def _render_status_and_context(
    state: dict[str, Any],
    selected_farm: str,
    selected_turbine: str,
    current_window_df: pd.DataFrame,
) -> None:
    st.subheader('2) Tong quan boi canh van hanh')

    status_text = _latest(state, 'hist_status_text') or 'Unknown'
    status_code = _latest(state, 'hist_status_code')
    ai_paused = bool(_latest(state, 'hist_ai_paused'))
    is_anomaly = _latest(state, 'hist_ai_flag')
    total_points = len(state.get('hist_time', []))

    if ai_paused:
        lamp = '<span class="status-pill status-gray">AI: TAM NGAT (MAINTENANCE/DOWNTIME)</span>'
    elif is_anomaly is True:
        lamp = '<span class="status-pill status-red">AI: RED ANOMALY</span>'
    elif is_anomaly is False:
        lamp = '<span class="status-pill status-green">AI: NORMAL</span>'
    else:
        lamp = '<span class="status-pill status-blue">AI: CHUA CO DIEM INFERENCE</span>'

    st.markdown(
        f"<span class='status-pill status-blue'>{selected_farm} - Tuabin {selected_turbine} - {status_text}</span>{lamp}",
        unsafe_allow_html=True,
    )
    
    st.markdown(
        f'<div style="background: #e0f2fe; border: 1px solid #0369a1; border-radius: 6px; '
        f'padding: 8px 12px; margin: 8px 0; font-weight: 600; color: #0c4a6e;">'
        f'📊 Monitoring: <b>{selected_farm} - Turbine {selected_turbine}</b> | '
        f'Processed: <b>{total_points}</b> inference points'
        f'</div>',
        unsafe_allow_html=True,
    )

    available_features = _candidate_numeric_features(current_window_df)
    current_selection = [x for x in state.get('overview_features', []) if x in available_features]
    if len(current_selection) < 4:
        current_selection = _default_overview_features(available_features)

    selected_features = st.multiselect(
        'Chon toi da 4 feature tong quan (tu dong loc metadata nhu id/status_type_id/...):',
        options=available_features,
        default=current_selection,
        max_selections=4,
        key=f'overview_features_{selected_farm}_{selected_turbine}',
    )
    if not selected_features:
        selected_features = current_selection
    state['overview_features'] = list(selected_features[:4])

    cols = st.columns(4)
    for i in range(4):
        if i < len(state['overview_features']):
            feature_name = state['overview_features'][i]
            latest_value = _latest_numeric_feature_value(state, feature_name)
            cols[i].metric(feature_name, '-' if latest_value is None else f'{latest_value:.3f}')
        else:
            cols[i].metric('-', '-')

    if state.get('hist_time') and state.get('overview_features'):
        fig = go.Figure()
        times = [pd.to_datetime(t) for t in state.get('hist_time', [])]
        rows = state.get('hist_feature_rows', [])

        for feature_name in state['overview_features']:
            valid_pts = []
            for t, row in zip(times, rows):
                if isinstance(row, dict) and feature_name in row:
                    parsed = pd.to_numeric(pd.Series([row.get(feature_name)]), errors='coerce').iloc[0]
                    if pd.notna(parsed):
                        valid_pts.append((t, float(parsed)))

            if valid_pts:
                pts_t, ys = zip(*valid_pts)
                fig.add_trace(
                    go.Scatter(
                        x=list(pts_t),
                        y=list(ys),
                        mode='lines',
                        name=feature_name,
                        line={'width': 2},
                        connectgaps=True,
                    )
                )

        fig.update_layout(
            template='plotly_white',
            height=280,
            margin={'l': 10, 'r': 10, 't': 72, 'b': 10},
            xaxis_title='Timestamp',
            yaxis_title='Feature value',
            legend={'orientation': 'h', 'x': 0.0, 'y': 1.14, 'xanchor': 'left', 'yanchor': 'bottom'},
            paper_bgcolor='#ffffff',
            plot_bgcolor='#ffffff',
        )
        if times:
            view_start = times[-144] if len(times) > 144 else times[0]
            fig.update_xaxes(range=[view_start, times[-1]])
        fig.update_xaxes(showgrid=True, gridcolor='#e2e8f0', zeroline=False)
        fig.update_yaxes(showgrid=True, gridcolor='#e2e8f0', zeroline=False)
        st.plotly_chart(fig, use_container_width=True, theme=None)

    if status_code in STATUS_LABELS:
        st.caption(f'status_type={status_code}: {STATUS_LABELS[status_code]}')


def _render_main_trend(state: dict[str, Any]) -> None:
    st.subheader('3) Real-time Trending')

    times = state.get('hist_time', [])
    scores = state.get('hist_score', [])
    levels = state.get('hist_diag_level', [])
    paused_flags = state.get('hist_ai_paused', [])
    thresholds = [v for v in state.get('hist_threshold', []) if v is not None]
    ai_paused = bool(_latest(state, 'hist_ai_paused'))

    fig = go.Figure()

    score_points = [(t, s) for t, s in zip(times, scores) if s is not None]
    if score_points:
        xs, ys = zip(*score_points)
        fig.add_trace(
            go.Scatter(
                x=list(xs),
                y=list(ys),
                mode='lines',
                name='Anomaly score',
                line={'color': '#1d4ed8', 'width': 2},
                customdata=[str(pd.to_datetime(x)) for x in xs],
                connectgaps=True,
            )
        )

        level_points = []
        for t, s, lv in zip(times, scores, levels):
            if s is None:
                continue
            level_points.append((pd.to_datetime(t), float(s), lv))

        for lv, color, label in [
            ('yellow', '#facc15', 'Pre-alert (noise possible)'),
        ]:
            pts = [(t, s) for t, s, l in level_points if l == lv]
            if not pts:
                continue
            px_t, px_s = zip(*pts)
            fig.add_trace(
                go.Scatter(
                    x=list(px_t),
                    y=list(px_s),
                    mode='markers',
                    name=label,
                    marker={'size': 7, 'color': color, 'line': {'width': 1, 'color': '#1f2937'}},
                    customdata=[str(pd.to_datetime(x)) for x in px_t],
                )
            )

    hist_min = _normalize_timestamp(times[0]) if times else None
    hist_max = _normalize_timestamp(times[-1]) if times else None

    for ev in state.get('confirmed_event_spans', []):
        ev_start = _normalize_timestamp(ev.get('event_start'))
        ev_end = _normalize_timestamp(ev.get('event_end'))
        if pd.isna(ev_start) or pd.isna(ev_end):
            continue
        # Skip stale spans from older buggy sessions that use different timestamp domains.
        if hist_min is not None and hist_max is not None and (ev_end < hist_min or ev_start > hist_max):
            continue
        fig.add_vrect(
            x0=ev_start,
            x1=ev_end,
            fillcolor='#ef4444',
            opacity=0.14,
            line_width=0,
            annotation_text='Confirmed event',
            annotation_position='top left',
        )

    if thresholds:
        th = float(thresholds[-1])
        fig.add_hline(y=th, line_dash='dash', line_color='#dc2626', annotation_text=f'Threshold = {th:.4f}')

    if times and paused_flags:
        pause_start = None
        prev_t = None
        for t_raw, paused in zip(times, paused_flags):
            t = _normalize_timestamp(t_raw)
            if paused and pause_start is None:
                pause_start = t
            if not paused and pause_start is not None:
                fig.add_vrect(
                    x0=pause_start,
                    x1=prev_t if prev_t is not None else t,
                    fillcolor='#94a3b8',
                    opacity=0.18,
                    line_width=0,
                    annotation_text='Maintenance/Downtime (AI paused)',
                    annotation_position='top left',
                )
                pause_start = None
            prev_t = t

        if pause_start is not None:
            fig.add_vrect(
                x0=pause_start,
                x1=_normalize_timestamp(times[-1]),
                fillcolor='#94a3b8',
                opacity=0.18,
                line_width=0,
                annotation_text='Maintenance/Downtime (AI paused)',
                annotation_position='top left',
            )

    if ai_paused and times:
        fig.add_annotation(
            x=times[-1],
            y=0.95,
            yref='paper',
            text='AI paused due to maintenance/downtime status',
            showarrow=False,
            bgcolor='#e5e7eb',
            bordercolor='#94a3b8',
        )

    fig.update_layout(
        template='plotly_white',
        height=380,
        margin={'l': 10, 'r': 10, 't': 82, 'b': 10},
        xaxis_title='Timestamp',
        yaxis_title='RMSE anomaly score',
        legend={'orientation': 'h', 'x': 0.0, 'y': 1.14, 'xanchor': 'left', 'yanchor': 'bottom'},
        paper_bgcolor='#ffffff',
        plot_bgcolor='#ffffff',
    )
    if hist_min is not None and hist_max is not None:
        view_start = pd.to_datetime(times[-144]) if len(times) > 144 else hist_min
        fig.update_xaxes(range=[view_start, hist_max])
    fig.update_xaxes(showgrid=True, gridcolor='#e2e8f0', zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor='#e2e8f0', zeroline=False)

    sel = st.plotly_chart(
        fig,
        use_container_width=True,
        key='trend_chart',
        on_select='rerun',
        theme=None,
        selection_mode=('points',),
    )

    if isinstance(sel, dict):
        points = sel.get('selection', {}).get('points', [])
        if points:
            point = points[-1]
            clicked = point.get('customdata')
            if clicked:
                state['selected_snapshot_ts'] = str(clicked)
                st.caption(f'Snapshot locked at: {clicked}')


def _render_diagnostics(state: dict[str, Any], feature_map: dict[str, str]) -> None:
    st.subheader('4) Fault Diagnostics (Two-layer)')

    st.markdown(
        '''
    <div class="panel-note">
    Layer 1: Point-wise residual diagnostics (nhanh, theo diem).<br>
    Layer 2: RCA event diagnostics (duoc tinh boi inference worker va luu vao Influx).<br>
    Dashboard chi doc ket qua da duoc historian ghi lai.
    </div>
    ''',
        unsafe_allow_html=True,
    )

    pending_jobs = state.get('pending_rca_jobs', [])
    if pending_jobs:
        st.caption(f'RCA background jobs running: {len(pending_jobs)}')

    snaps = state.get('anomaly_snapshots', [])
    if not snaps:
        st.info('No anomaly snapshot available yet. Diagnostics will appear after first red alert.')
        return

    st.markdown('#### Layer 1 - Point-wise residual')

    labels = [f"{i + 1}. {pd.to_datetime(s['timestamp'])} | score={float(s['score']):.4f}" for i, s in enumerate(snaps)]
    selected_ts = state.get('selected_snapshot_ts')
    default_idx = 0
    if selected_ts is not None:
        for i, s in enumerate(snaps):
            if str(pd.to_datetime(s['timestamp'])) == str(selected_ts):
                default_idx = i
                break
    else:
        state['selected_snapshot_ts'] = str(pd.to_datetime(snaps[0]['timestamp']))

    picked = st.selectbox(
        'Snapshot for diagnostics (locked until user selects another point on chart):',
        options=labels,
        index=max(default_idx, 0),
    )
    pick_idx = labels.index(picked)
    state['selected_snapshot_ts'] = str(pd.to_datetime(snaps[pick_idx]['timestamp']))
    recon = snaps[pick_idx]['recon_error']

    if not recon:
        st.warning('No reconstruction error data available for selected snapshot.')
        return

    ser = pd.Series(recon).sort_values(ascending=False).head(6)
    df = pd.DataFrame({'feature': ser.index, 'recon_error': ser.values})
    df['feature_label'] = df['feature'].map(lambda x: feature_map.get(x, x))

    fig = go.Figure(
        go.Bar(
            x=df['recon_error'],
            y=df['feature_label'],
            orientation='h',
            marker={'color': '#b45309'},
        )
    )
    fig.update_layout(
        template='plotly_white',
        height=360,
        margin={'l': 10, 'r': 10, 't': 20, 'b': 10},
        xaxis_title='Reconstruction error',
        yaxis_title='Target variable (mapped from feature_description)',
        yaxis={'categoryorder': 'total ascending'},
        paper_bgcolor='#ffffff',
        plot_bgcolor='#ffffff',
    )
    fig.update_xaxes(showgrid=True, gridcolor='#e2e8f0', zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor='#e2e8f0', zeroline=False)
    st.plotly_chart(fig, use_container_width=True, theme=None)

    st.markdown('#### Layer 2 - RCA event diagnostics')
    rca_events = state.get('rca_event_snapshots', [])
    if not rca_events:
        st.info('No confirmed event yet. RCA will run only when anomaly streak reaches min_event_length.')
        return

    arc_labels = [
        f"{i + 1}. {pd.to_datetime(ev['event_start'])} -> {pd.to_datetime(ev['event_end'])} | len={ev['length']}"
        for i, ev in enumerate(rca_events)
    ]
    arc_pick = st.selectbox('Confirmed event for RCA review:', options=arc_labels, index=len(arc_labels) - 1)
    arc_idx = arc_labels.index(arc_pick)
    arc_imp = rca_events[arc_idx].get('importances', {})

    if not arc_imp:
        st.warning('RCA importance data is empty for selected event.')
        return

    arc_ser = pd.Series(arc_imp).sort_values(ascending=False).head(6)
    arc_df = pd.DataFrame({'feature': arc_ser.index, 'importance': arc_ser.values})
    arc_df['feature_label'] = arc_df['feature'].map(lambda x: feature_map.get(x, x))

    arc_fig = go.Figure(
        go.Bar(
            x=arc_df['importance'],
            y=arc_df['feature_label'],
            orientation='h',
            marker={'color': '#7c3aed'},
        )
    )
    arc_fig.update_layout(
        template='plotly_white',
        height=360,
        margin={'l': 10, 'r': 10, 't': 20, 'b': 10},
        xaxis_title='RCA importance',
        yaxis_title='Feature',
        yaxis={'categoryorder': 'total ascending'},
        paper_bgcolor='#ffffff',
        plot_bgcolor='#ffffff',
    )
    arc_fig.update_xaxes(showgrid=True, gridcolor='#e2e8f0', zeroline=False)
    arc_fig.update_yaxes(showgrid=True, gridcolor='#e2e8f0', zeroline=False)
    st.plotly_chart(arc_fig, use_container_width=True, theme=None)


def _render_realtime_summary(
    state: dict[str, Any],
    current_window_df: pd.DataFrame,
    window_seconds: int,
    selected_farm: str,
    selected_turbine: str,
) -> None:
    st.subheader('5) Realtime Evaluation')

    total_ingested = len(state.get('hist_time', []))
    anomaly_points = sum(1 for x in state.get('hist_ai_flag', []) if x is True)
    paused_points = sum(1 for x in state.get('hist_ai_paused', []) if bool(x))
    try:
        db_processed_24h = _query_ai_processed_count(
            selected_farm=selected_farm,
            selected_turbine=selected_turbine,
            hours_back=24,
        )
    except Exception:
        db_processed_24h = 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Processed points (session)', total_ingested)
    c2.metric('Processed points (DB 24h)', db_processed_24h)
    c3.metric('Anomaly points (session)', anomaly_points)
    c4.metric('AI-paused points (session)', paused_points)

    st.divider()
    st.markdown(
        f'<div style="background: #f0f4f8; border-left: 4px solid #0369a1; padding: 10px; '
        f'border-radius: 4px; margin: 12px 0;">'
        f'<b>💾 Data Summary:</b> {len(current_window_df)} raw telemetry points '
        f'(last {window_seconds}s) | {total_ingested} processed inference points (session) | '
        f'{db_processed_24h} processed points in DB (24h)'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_historical_panel(
    selected_farm: str,
    selected_turbine: str,
) -> None:
    """Render historical data analysis mode (post-mortem/retrospective)."""
    st.header('📊 Historical Data Review (Post-Mortem)')
    st.markdown(
        '<div class="panel-note">'
        'Select a time range to view historical telemetry and inference results from InfluxDB. '
        'No workers need to be running.'
        '</div>',
        unsafe_allow_html=True,
    )

    query_params = _get_query_params()

    def _parse_date_param(value: str | None, fallback: pd.Timestamp) -> pd.Timestamp.date:
        parsed = pd.to_datetime(value, errors='coerce') if value else pd.NaT
        if pd.isna(parsed):
            return fallback.date()
        return pd.Timestamp(parsed).date()

    def _parse_time_param(value: str | None, fallback: pd.Timestamp) -> pd.Timestamp.time:
        parsed = pd.to_datetime(value, errors='coerce') if value else pd.NaT
        if pd.isna(parsed):
            return fallback.time()
        return pd.Timestamp(parsed).time()

    # Initialize session state for date/time pickers
    default_start = pd.Timestamp.now() - pd.Timedelta(days=1)
    default_end = pd.Timestamp.now()
    if 'hist_start_date' not in st.session_state:
        st.session_state.hist_start_date = _parse_date_param(query_params.get('hist_start_date'), default_start)
    if 'hist_start_time' not in st.session_state:
        st.session_state.hist_start_time = _parse_time_param(query_params.get('hist_start_time'), default_start)
    if 'hist_end_date' not in st.session_state:
        st.session_state.hist_end_date = _parse_date_param(query_params.get('hist_end_date'), default_end)
    if 'hist_end_time' not in st.session_state:
        st.session_state.hist_end_time = _parse_time_param(query_params.get('hist_end_time'), default_end)

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input('Start date', key='hist_start_date')
        start_time = st.time_input('Start time', key='hist_start_time')
    with col2:
        end_date = st.date_input('End date', key='hist_end_date')
        end_time = st.time_input('End time', key='hist_end_time')

    start_ts = pd.Timestamp(year=start_date.year, month=start_date.month, day=start_date.day,
                             hour=start_time.hour, minute=start_time.minute, second=start_time.second)
    end_ts = pd.Timestamp(year=end_date.year, month=end_date.month, day=end_date.day,
                           hour=end_time.hour, minute=end_time.minute, second=end_time.second)

    if start_ts >= end_ts:
        st.error('Start time must be before end time.')
        return

    history_key = f'{selected_farm}::{selected_turbine}'
    stored_history = st.session_state.get('historical_review_state')
    if isinstance(stored_history, dict) and stored_history.get('stream_key') != history_key:
        stored_history = None

    def _build_history_state(
        telemetry_df: pd.DataFrame,
        ai_df: pd.DataFrame,
        events_df: pd.DataFrame,
        rca_df: pd.DataFrame,
        start_value: pd.Timestamp,
        end_value: pd.Timestamp,
    ) -> dict[str, Any]:
        hist_state: dict[str, Any] = {
            'hist_time': list(pd.to_datetime(ai_df.index)) if not ai_df.empty else [],
            'hist_score': list(ai_df.get('score', pd.Series()).replace({pd.NA: None, float('nan'): None})) if not ai_df.empty else [],
            'hist_threshold': list(ai_df.get('threshold', pd.Series()).replace({pd.NA: None, float('nan'): None})) if not ai_df.empty else [],
            'hist_status_text': list(ai_df.get('status_text', pd.Series()).fillna('Unknown')) if not ai_df.empty else [],
            'hist_status_code': list(pd.to_numeric(ai_df.get('status_type', pd.Series()), errors='coerce').replace({pd.NA: None, float('nan'): None})) if not ai_df.empty else [],
            'hist_ai_flag': [_safe_bool(x) for x in ai_df.get('is_anomaly', pd.Series()).replace({pd.NA: None, float('nan'): None})] if not ai_df.empty else [],
            'hist_ai_paused': list(ai_df.get('ai_paused', pd.Series()).fillna(False).astype(bool)) if not ai_df.empty else [],
            'hist_wind_speed': list(ai_df.get('wind_speed', pd.Series()).replace({pd.NA: None, float('nan'): None})) if not ai_df.empty else [],
            'hist_power': list(ai_df.get('power', pd.Series()).replace({pd.NA: None, float('nan'): None})) if not ai_df.empty else [],
            'hist_pitch': list(ai_df.get('pitch', pd.Series()).replace({pd.NA: None, float('nan'): None})) if not ai_df.empty else [],
            'hist_reactive_power': list(ai_df.get('reactive_power', pd.Series()).replace({pd.NA: None, float('nan'): None})) if not ai_df.empty else [],
            'hist_feature_rows': [row.to_dict() for _, row in telemetry_df.iterrows()] if not telemetry_df.empty else [],
            'hist_diag_level': ['yellow' if _safe_bool(x) is True else 'normal' for x in ai_df.get('is_anomaly', pd.Series()).replace({pd.NA: None, float('nan'): None})] if not ai_df.empty else [],
            'anomaly_snapshots': [],
            'confirmed_event_spans': [],
            'rca_event_snapshots': [],
            'overview_features': [],
            'stream_key': history_key,
            'history_range': {'start_ts': start_value, 'end_ts': end_value},
        }

        if not ai_df.empty:
            anomaly_snaps = []
            for idx, row in ai_df.iterrows():
                if _safe_bool(row.get('is_anomaly')):
                    recon_error = _load_json_map(row.get('recon_error_json'))
                    if recon_error:
                        score = row.get('score')
                        anomaly_snaps.append({
                            'timestamp': str(pd.to_datetime(idx)),
                            'recon_error': recon_error,
                            'score': float(score) if pd.notna(score) else None,
                        })
            hist_state['anomaly_snapshots'] = anomaly_snaps

        event_spans = []
        if not events_df.empty:
            for _, row in events_df.iterrows():
                event_spans.append({
                    'event_start': pd.to_datetime(row.get('event_start'), errors='coerce'),
                    'event_end': pd.to_datetime(row.get('event_end'), errors='coerce'),
                    'length': int(pd.to_numeric(row.get('length'), errors='coerce')) if pd.notna(pd.to_numeric(row.get('length'), errors='coerce')) else 0,
                })
        hist_state['confirmed_event_spans'] = event_spans

        rca_events = []
        if not rca_df.empty:
            for _, row in rca_df.iterrows():
                rca_events.append({
                    'event_start': pd.to_datetime(row.get('event_start'), errors='coerce'),
                    'event_end': pd.to_datetime(row.get('event_end'), errors='coerce'),
                    'length': int(pd.to_numeric(row.get('length'), errors='coerce')) if pd.notna(pd.to_numeric(row.get('length'), errors='coerce')) else 0,
                    'importances': _load_json_map(row.get('importance_json')),
                })
        hist_state['rca_event_snapshots'] = rca_events
        return hist_state

    if stored_history is None and query_params.get('history_loaded') == '1':
        try:
            with st.spinner('Restoring historical session...'):
                telemetry_df = _query_time_range(selected_farm, selected_turbine, start_ts, end_ts, 'telemetry')
                ai_df = _query_time_range(selected_farm, selected_turbine, start_ts, end_ts, AI_INFERENCE_MEASUREMENT)
                events_df = _query_ai_events(selected_farm, selected_turbine, hours_back=99999)
                rca_df = _query_ai_rca(selected_farm, selected_turbine, hours_back=99999)

            if not telemetry_df.empty or not ai_df.empty:
                stored_history = _build_history_state(telemetry_df, ai_df, events_df, rca_df, start_ts, end_ts)
                st.session_state['historical_review_state'] = stored_history
                st.session_state['historical_review_loaded'] = True
        except Exception as e:
            st.warning(f'Could not restore previous historical session: {e}')

    if st.button('🔍 Load Historical Data', key='load_history'):
        try:
            with st.spinner('Querying InfluxDB...'):
                # Graph data only in time range
                telemetry_df = _query_time_range(selected_farm, selected_turbine, start_ts, end_ts, 'telemetry')
                ai_df = _query_time_range(selected_farm, selected_turbine, start_ts, end_ts, AI_INFERENCE_MEASUREMENT)
                
                # Phase 2: Load ALL events and RCA for this turbine, ignoring the user selected time range 
                # to prevent missing anomalies outside the graph window.
                events_df = _query_ai_events(selected_farm, selected_turbine, hours_back=99999)
                rca_df = _query_ai_rca(selected_farm, selected_turbine, hours_back=99999)

            if telemetry_df.empty and ai_df.empty:
                st.warning('No data found in the selected time range.')
                return

            st.success(f'Loaded {len(telemetry_df)} telemetry points and {len(ai_df)} AI inference points.')

            # Build state dict from historical data (similar to realtime but from DB query result)
            hist_state: dict[str, Any] = {
                'hist_time': list(pd.to_datetime(ai_df.index)) if not ai_df.empty else [],
                'hist_score': list(ai_df.get('score', pd.Series()).replace({pd.NA: None, float('nan'): None})) if not ai_df.empty else [],
                'hist_threshold': list(ai_df.get('threshold', pd.Series()).replace({pd.NA: None, float('nan'): None})) if not ai_df.empty else [],
                'hist_status_text': list(ai_df.get('status_text', pd.Series()).fillna('Unknown')) if not ai_df.empty else [],
                'hist_status_code': list(pd.to_numeric(ai_df.get('status_type', pd.Series()), errors='coerce').replace({pd.NA: None, float('nan'): None})) if not ai_df.empty else [],
                'hist_ai_flag': [_safe_bool(x) for x in ai_df.get('is_anomaly', pd.Series()).replace({pd.NA: None, float('nan'): None})] if not ai_df.empty else [],
                'hist_ai_paused': list(ai_df.get('ai_paused', pd.Series()).fillna(False).astype(bool)) if not ai_df.empty else [],
                'hist_wind_speed': list(ai_df.get('wind_speed', pd.Series()).replace({pd.NA: None, float('nan'): None})) if not ai_df.empty else [],
                'hist_power': list(ai_df.get('power', pd.Series()).replace({pd.NA: None, float('nan'): None})) if not ai_df.empty else [],
                'hist_pitch': list(ai_df.get('pitch', pd.Series()).replace({pd.NA: None, float('nan'): None})) if not ai_df.empty else [],
                'hist_reactive_power': list(ai_df.get('reactive_power', pd.Series()).replace({pd.NA: None, float('nan'): None})) if not ai_df.empty else [],
                'hist_feature_rows': [row.to_dict() for _, row in telemetry_df.iterrows()] if not telemetry_df.empty else [],
                'hist_diag_level': ['yellow' if _safe_bool(x) is True else 'normal' for x in ai_df.get('is_anomaly', pd.Series()).replace({pd.NA: None, float('nan'): None})] if not ai_df.empty else [],
                'overview_features': [],
            }

            anomaly_snaps = []
            if not ai_df.empty:
                for idx, row in ai_df.iterrows():
                    if _safe_bool(row.get('is_anomaly')):
                        recon_error = _load_json_map(row.get('recon_error_json'))
                        if recon_error:
                            score = row.get('score')
                            anomaly_snaps.append({
                                'timestamp': str(pd.to_datetime(idx)),
                                'recon_error': recon_error,
                                'score': float(score) if pd.notna(score) else None
                            })
            hist_state['anomaly_snapshots'] = anomaly_snaps

            # Build event spans and RCA from queried data
            event_spans = []
            if not events_df.empty:
                for _, row in events_df.iterrows():
                    event_spans.append({
                        'event_start': pd.to_datetime(row.get('event_start'), errors='coerce'),
                        'event_end': pd.to_datetime(row.get('event_end'), errors='coerce'),
                        'length': int(pd.to_numeric(row.get('length'), errors='coerce')) if pd.notna(pd.to_numeric(row.get('length'), errors='coerce')) else 0,
                    })
            hist_state['confirmed_event_spans'] = event_spans

            rca_events = []
            if not rca_df.empty:
                for _, row in rca_df.iterrows():
                    rca_events.append({
                        'event_start': pd.to_datetime(row.get('event_start'), errors='coerce'),
                        'event_end': pd.to_datetime(row.get('event_end'), errors='coerce'),
                        'length': int(pd.to_numeric(row.get('length'), errors='coerce')) if pd.notna(pd.to_numeric(row.get('length'), errors='coerce')) else 0,
                        'importances': _load_json_map(row.get('importance_json')),
                    })
            hist_state['rca_event_snapshots'] = rca_events
            hist_state['stream_key'] = history_key
            hist_state['history_range'] = {'start_ts': start_ts, 'end_ts': end_ts}
            st.session_state['historical_review_state'] = hist_state
            st.session_state['historical_review_loaded'] = True
            _set_query_params(
                {
                    'mode': 'historical',
                    'asset': selected_turbine,
                    'hist_start_date': start_date.isoformat(),
                    'hist_start_time': start_time.strftime('%H:%M:%S'),
                    'hist_end_date': end_date.isoformat(),
                    'hist_end_time': end_time.strftime('%H:%M:%S'),
                    'history_loaded': '1',
                }
            )

            # Render using same visualizations as realtime (but with historical data)
            feature_map = _load_feature_map_by_farm(selected_farm)
            _render_status_and_context(hist_state, selected_farm, selected_turbine, telemetry_df)
            _render_main_trend(hist_state)
            _render_diagnostics(hist_state, feature_map)
            _render_realtime_summary(
                hist_state,
                telemetry_df,
                int((end_ts - start_ts).total_seconds()),
                selected_farm,
                selected_turbine,
            )
            return

        except Exception as e:
            st.error(f'Error querying historical data: {e}')

    if isinstance(stored_history, dict):
        hist_state = stored_history
        telemetry_df = pd.DataFrame(hist_state.get('hist_feature_rows', []))
        if not telemetry_df.empty and 'time_stamp' in telemetry_df.columns:
            telemetry_df = telemetry_df.copy()
            telemetry_df.index = pd.to_datetime(telemetry_df['time_stamp'], errors='coerce')
            telemetry_df = telemetry_df[~telemetry_df.index.isna()]

        history_range = hist_state.get('history_range', {})
        history_start = history_range.get('start_ts', start_ts)
        history_end = history_range.get('end_ts', end_ts)
        history_window_seconds = int((history_end - history_start).total_seconds()) if isinstance(history_start, pd.Timestamp) and isinstance(history_end, pd.Timestamp) else int((end_ts - start_ts).total_seconds())

        feature_map = _load_feature_map_by_farm(selected_farm)
        _render_status_and_context(hist_state, selected_farm, selected_turbine, telemetry_df)
        _render_main_trend(hist_state)
        _render_diagnostics(hist_state, feature_map)
        _render_realtime_summary(
            hist_state,
            telemetry_df,
            history_window_seconds,
            selected_farm,
            selected_turbine,
        )
        return


@_native_fragment(run_every='1.5s')
def _render_realtime_panel(
    selected_farm: str,
    selected_turbine: str,
    model_path: str,
) -> None:
    st.session_state['realtime_heartbeat'] = int(st.session_state.get('realtime_heartbeat', 0)) + 1

    stream_key = f'{selected_farm}::{selected_turbine}::{Path(model_path).name}'
    state = _get_stream_state(stream_key)
    window_seconds = _initial_window_seconds(state, default_seconds=60)

    try:
        current_window_df = _query_current_window(
            selected_farm=selected_farm,
            selected_turbine=selected_turbine,
            window_seconds=window_seconds,
        )
        ai_window_df = _query_ai_window(
            selected_farm=selected_farm,
            selected_turbine=selected_turbine,
            window_seconds=max(window_seconds, 120),
        )
        ai_events_df = _query_ai_events(
            selected_farm=selected_farm,
            selected_turbine=selected_turbine,
            hours_back=24,
        )
        ai_rca_df = _query_ai_rca(
            selected_farm=selected_farm,
            selected_turbine=selected_turbine,
            hours_back=24,
        )
    except Exception as exc:
        st.error(f'Failed to query InfluxDB: {exc}')
        return

    if ai_window_df.empty:
        if state.get('hist_time'):
            st.warning(f'Khong co diem AI moi trong cua so {window_seconds}s. Dang hien thi lich su gan nhat da xu ly.')
            _sync_events_from_influx(state, ai_events_df, ai_rca_df)
            feature_map = _load_feature_map_by_farm(selected_farm)
            _render_status_and_context(state, selected_farm, selected_turbine, current_window_df)
            _render_main_trend(state)
            _render_diagnostics(state, feature_map)
            _render_realtime_summary(
                state,
                current_window_df,
                window_seconds,
                selected_farm,
                selected_turbine,
            )
            return

        st.info('Dang cho du lieu AI inference tu InfluxDB...')
        st.stop()

    feature_map = _load_feature_map_by_farm(selected_farm)
    _process_influx_inference_points(
        state=state,
        current_window_df=current_window_df,
        ai_window_df=ai_window_df,
    )
    _sync_events_from_influx(state, ai_events_df, ai_rca_df)

    _render_status_and_context(state, selected_farm, selected_turbine, current_window_df)
    _render_main_trend(state)
    _render_diagnostics(state, feature_map)
    _render_realtime_summary(
        state,
        current_window_df,
        window_seconds,
        selected_farm,
        selected_turbine,
    )


def main() -> None:
    _apply_styles()

    if _HAS_NATIVE_FRAGMENT:
        st.sidebar.caption('Realtime mode: native fragment (1.5s cadence)')
    elif st_autorefresh is not None:
        refresh_tick = st_autorefresh(interval=1500, key='realtime_refresh')
        st.sidebar.caption(f'Realtime mode: autorefresh tick={refresh_tick}')
    else:
        st.warning('Package streamlit-autorefresh is missing. Install it for 1-second auto refresh.')

    st.title('🎛️ SCADA Operator Console - Influx Realtime POC')
    st.caption('Node 3 UI: dashboard-only mode (read telemetry + AI outputs from Influx historian).')
    st.markdown(
        '<div style="background: #f8fafc; border-left: 4px solid #0369a1; padding: 10px 12px; '
        'border-radius: 4px; margin: 12px 0; font-size: 14px;">'
        '✅ <b>Asset Selection:</b> Select the asset to monitor from the sidebar. '
        'Data is served from Influx historian (farm=WindFarmC). '
        '📊 Check section 5 for processed data point statistics.'
        '</div>',
        unsafe_allow_html=True,
    )

    model_paths = _list_model_dirs(str(MODELS_DIR))
    if not model_paths:
        st.error(f'No trained model artifacts found in {MODELS_DIR}.')
        return

    model_index = _build_model_index(model_paths)
    if not model_index:
        st.error('No models found in new asset-based structure (model_by_asset/WindFarmC/asset_XX/).')
        return

    # Fixed farm for this reduced-scale deployment
    selected_farm = 'WindFarmC'
    
    # Asset selection from available models
    asset_options = sorted(model_index.keys(), key=lambda x: int(x) if x.isdigit() else 999)

    query_params = _get_query_params()
    if 'selected_turbine' not in st.session_state:
        st.session_state['selected_turbine'] = query_params.get('asset', asset_options[0])
    if st.session_state['selected_turbine'] not in asset_options:
        st.session_state['selected_turbine'] = asset_options[0]

    st.sidebar.markdown('## 1) Dieu khien he thong')
    selected_turbine = st.sidebar.selectbox('Chon asset', options=asset_options, key='selected_turbine')

    model_path = resolve_model_dir(selected_turbine, model_index)
    if not model_path:
        st.error(f'Model AI ko co san cho {selected_farm} - Asset {selected_turbine}.')
        st.stop()

    st.sidebar.success(f'Model mapped: {Path(model_path).name}')

    try:
        ai_preview = _query_ai_window(selected_farm, selected_turbine, window_seconds=240)
    except Exception:
        ai_preview = pd.DataFrame()

    if not ai_preview.empty and 'threshold' in ai_preview.columns:
        threshold_raw = pd.to_numeric(ai_preview['threshold'], errors='coerce').dropna()
        if len(threshold_raw) > 0:
            st.sidebar.caption(f'Latest threshold from Influx: {float(threshold_raw.iloc[-1]):.6f}')
        else:
            st.sidebar.caption('Latest threshold from Influx: N/A')
    else:
        st.sidebar.caption('Latest threshold from Influx: N/A')

    st.markdown(
        '<div class="panel-note"><b>Realtime source</b>: '
        f'Influx bucket <b>{INFLUX_BUCKET}</b> - farm={selected_farm} - turbine={selected_turbine}</div>',
        unsafe_allow_html=True,
    )

    # Mode selection: Realtime vs Historical
    st.sidebar.markdown('## 2) Chon chế độ')
    if 'display_mode' not in st.session_state:
        st.session_state['display_mode'] = 'Historical Review' if query_params.get('mode') == 'historical' else 'Realtime Monitoring'
    mode = st.sidebar.radio(
        'Display mode:',
        options=['Realtime Monitoring', 'Historical Review'],
        key='display_mode',
        help='Realtime: live 1.5s refresh | Historical: load & analyze past events'
    )

    _set_query_params(
        {
            'mode': 'historical' if mode == 'Historical Review' else 'realtime',
            'asset': selected_turbine,
            'hist_start_date': st.session_state.get('hist_start_date').isoformat() if st.session_state.get('hist_start_date') else None,
            'hist_start_time': st.session_state.get('hist_start_time').strftime('%H:%M:%S') if st.session_state.get('hist_start_time') else None,
            'hist_end_date': st.session_state.get('hist_end_date').isoformat() if st.session_state.get('hist_end_date') else None,
            'hist_end_time': st.session_state.get('hist_end_time').strftime('%H:%M:%S') if st.session_state.get('hist_end_time') else None,
            'history_loaded': '1' if st.session_state.get('historical_review_state') else None,
        }
    )

    if mode == 'Realtime Monitoring':
        _render_realtime_panel(
            selected_farm=selected_farm,
            selected_turbine=selected_turbine,
            model_path=model_path,
        )
    else:
        _render_historical_panel(
            selected_farm=selected_farm,
            selected_turbine=selected_turbine,
        )


if __name__ == '__main__':
    main()
