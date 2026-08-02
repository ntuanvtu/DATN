from __future__ import annotations

import argparse
import json
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS
import redis

from energy_fault_detector2.quick_fault_detection import get_sensor_data
from energy_fault_detector2.root_cause_analysis import calculate_mean_arcana_importances
from energy_fault_detector2.scada_runtime import PointwiseInferenceEngine

INFLUX_URL = 'http://localhost:8086'
INFLUX_ORG = 'scada_org'
INFLUX_BUCKET = 'scada_bucket'
INFLUX_TOKEN = 'scada-token-2026'

TELEMETRY_MEASUREMENT = 'telemetry'
AI_INFERENCE_MEASUREMENT = 'ai_inference'
AI_EVENTS_MEASUREMENT = 'ai_events'
AI_RCA_MEASUREMENT = 'ai_rca'
REDIS_STREAM_NAME = 'telemetry_stream'
REDIS_CONSUMER_GROUP = 'inference_group'


def _list_model_dirs(models_dir: Path) -> list[Path]:
    if not models_dir.exists():
        return []

    out: list[Path] = []
    for child in models_dir.rglob('config.yaml'):
        model_dir = child.parent
        if (model_dir / 'autoencoder').exists() and (model_dir / 'data_preprocessor').exists():
            out.append(model_dir)

    return sorted(out, key=lambda x: x.stat().st_mtime, reverse=True)


def _extract_farm_asset_from_model_path(model_path: Path) -> tuple[str, str] | None:
    parts = model_path.parts
    if len(parts) >= 2:
        asset_parent = parts[-2]
        if asset_parent.startswith('asset_'):
            asset_id = asset_parent.replace('asset_', '')
            return 'WindFarmC', asset_id

    legacy_match = re.match(r'^(WindFarm[^_]+)_(\d+)_\d+$', model_path.name)
    if legacy_match is None:
        return None
    return legacy_match.group(1), legacy_match.group(2)


def _build_model_index(model_paths: list[Path]) -> dict[tuple[str, str], Path]:
    out: dict[tuple[str, str], Path] = {}
    for path in model_paths:
        parsed = _extract_farm_asset_from_model_path(path)
        if parsed is None:
            continue
        # model_paths is already sorted by mtime desc, so keep the first hit per farm+asset.
        if parsed not in out:
            out[parsed] = path
    return out


def _query_measurement_window(
    client: InfluxDBClient,
    measurement: str,
    farm: str,
    turbine: str,
    window_seconds: int,
    bucket: str,
    org: str,
) -> pd.DataFrame:
    flux_query = f'''
from(bucket: "{bucket}")
  |> range(start: -{int(window_seconds)}s)
  |> filter(fn: (r) => r._measurement == "{measurement}")
  |> filter(fn: (r) => r.farm == "{farm}" and r.turbine == "{turbine}")
  |> pivot(rowKey:["_time"], columnKey:["_field"], valueColumn: "_value")
  |> sort(columns: ["_time"])
'''
    result = client.query_api().query_data_frame(flux_query, org=org)

    if isinstance(result, list):
        frames = [x for x in result if isinstance(x, pd.DataFrame) and not x.empty]
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True)
    else:
        df = result

    if df is None or df.empty or '_time' not in df.columns:
        return pd.DataFrame()

    meta_cols = {'result', 'table', '_start', '_stop', '_measurement', 'farm', 'turbine'}
    df['_time'] = pd.to_datetime(df['_time'], errors='coerce')
    df = df.dropna(subset=['_time']).sort_values('_time').set_index('_time')
    keep_cols = [c for c in df.columns if c not in meta_cols]
    df = df[keep_cols]
    df = df[~df.index.duplicated(keep='last')]
    return df


def _query_active_stream_keys(
    client: InfluxDBClient,
    bucket: str,
    org: str,
    lookback_seconds: int,
) -> list[tuple[str, str]]:
    # Influx distinct on two columns is awkward. Query raw and deduplicate client-side for reliability.
    raw_query = f'''
from(bucket: "{bucket}")
  |> range(start: -{int(lookback_seconds)}s)
  |> filter(fn: (r) => r._measurement == "{TELEMETRY_MEASUREMENT}")
  |> keep(columns: ["farm", "turbine", "_time"])
  |> sort(columns: ["_time"])
'''
    result = client.query_api().query_data_frame(raw_query, org=org)

    if isinstance(result, list):
        frames = [x for x in result if isinstance(x, pd.DataFrame) and not x.empty]
        if not frames:
            return []
        df = pd.concat(frames, ignore_index=True)
    else:
        df = result

    if df is None or df.empty:
        return []

    keys: set[tuple[str, str]] = set()
    if 'farm' not in df.columns or 'turbine' not in df.columns:
        return []

    for _, row in df.iterrows():
        farm = row.get('farm')
        turbine = row.get('turbine')
        if farm is None or turbine is None:
            continue
        keys.add((str(farm), str(turbine)))

    return sorted(keys)


def _safe_float(value: Any) -> float | None:
    parsed = pd.to_numeric(pd.Series([value]), errors='coerce').iloc[0]
    if pd.isna(parsed):
        return None
    return float(parsed)


def _safe_int(value: Any) -> int | None:
    val = _safe_float(value)
    return None if val is None else int(val)


def _json_dumps_small(payload: dict[str, float], max_items: int = 20) -> str:
    if not payload:
        return '{}'
    limited = dict(sorted(payload.items(), key=lambda x: x[1], reverse=True)[:max_items])
    return json.dumps(limited, ensure_ascii=True)


def _write_inference_point(
    write_api,
    bucket: str,
    org: str,
    farm: str,
    turbine: str,
    model_name: str,
    ingest_ts: pd.Timestamp,
    source_ts: pd.Timestamp,
    message_id: str,
    row: pd.Series,
    point: Any,
) -> None:
    p = Point(AI_INFERENCE_MEASUREMENT).tag('farm', farm).tag('turbine', turbine).tag('model', model_name)

    if point.score is not None:
        p = p.field('score', float(point.score))
    if point.threshold is not None:
        p = p.field('threshold', float(point.threshold))
    if point.is_anomaly is not None:
        p = p.field('is_anomaly', bool(point.is_anomaly))

    p = p.field('ai_paused', bool(point.ai_paused))
    if point.status_type is not None:
        p = p.field('status_type', int(point.status_type))
    p = p.field('status_text', str(point.status_text))

    for metric_name in ['wind_speed', 'power', 'pitch', 'reactive_power']:
        metric_value = point.context_metrics.get(metric_name)
        if metric_value is None:
            continue
        p = p.field(metric_name, float(metric_value))

    p = p.field('source_time_stamp', str(pd.to_datetime(source_ts)))
    p = p.field('message_id', message_id)

    recon_payload = {str(k): float(v) for k, v in point.recon_error.items()}
    p = p.field('recon_error_json', _json_dumps_small(recon_payload))

    # Keep telemetry context for light dashboard-only rendering.
    for c in ['wind_speed', 'power', 'pitch', 'reactive_power']:
        if c in row.index:
            fv = _safe_float(row[c])
            if fv is not None:
                p = p.field(c, fv)

    p = p.time(pd.to_datetime(ingest_ts).to_pydatetime(), WritePrecision.NS)
    write_api.write(bucket=bucket, org=org, record=p)


def _write_event_point(
    write_api,
    bucket: str,
    org: str,
    farm: str,
    turbine: str,
    model_name: str,
    event_start: pd.Timestamp,
    event_end: pd.Timestamp,
    event_length: int,
) -> None:
    p = Point(AI_EVENTS_MEASUREMENT).tag('farm', farm).tag('turbine', turbine).tag('model', model_name)
    p = p.field('event_start', str(pd.to_datetime(event_start)))
    p = p.field('event_end', str(pd.to_datetime(event_end)))
    p = p.field('length', int(event_length))
    p = p.time(event_end.to_pydatetime(), WritePrecision.NS)
    write_api.write(bucket=bucket, org=org, record=p)


def _write_rca_point(
    write_api,
    bucket: str,
    org: str,
    farm: str,
    turbine: str,
    model_name: str,
    event_start: pd.Timestamp,
    event_end: pd.Timestamp,
    event_length: int,
    importances: dict[str, float],
) -> None:
    p = Point(AI_RCA_MEASUREMENT).tag('farm', farm).tag('turbine', turbine).tag('model', model_name)
    p = p.field('event_start', str(pd.to_datetime(event_start)))
    p = p.field('event_end', str(pd.to_datetime(event_end)))
    p = p.field('length', int(event_length))
    p = p.field('importance_json', _json_dumps_small(importances, max_items=12))
    p = p.time(event_end.to_pydatetime(), WritePrecision.NS)
    write_api.write(bucket=bucket, org=org, record=p)


def _compute_rca_importances(engine: PointwiseInferenceEngine, event_df: pd.DataFrame) -> dict[str, float] | None:
    sensor_window = get_sensor_data(event_df)
    if sensor_window.empty:
        return None

    try:
        bias, _, _ = engine.detector.run_root_cause_analysis(
            sensor_data=sensor_window,
            track_losses=False,
            track_bias=False,
        )
    except Exception:
        return None

    importances = calculate_mean_arcana_importances(bias_data=bias)
    if importances is None or len(importances) == 0:
        return None

    return {str(k): float(v) for k, v in importances.dropna().to_dict().items()}


def _decode_redis_fields(fields: dict[Any, Any]) -> dict[str, str]:
    decoded: dict[str, str] = {}
    for key, value in fields.items():
        if isinstance(key, bytes):
            key_s = key.decode('utf-8', errors='replace')
        else:
            key_s = str(key)

        if isinstance(value, bytes):
            value_s = value.decode('utf-8', errors='replace')
        else:
            value_s = str(value)

        decoded[key_s] = value_s
    return decoded


def _process_stream_message(
    fields: dict[str, str],
    args,
    engines: dict[tuple[str, str], PointwiseInferenceEngine],
    state: dict[tuple[str, str], dict[str, Any]],
    write_api,
) -> bool:
    farm = fields.get('farm', '').strip()
    turbine = fields.get('turbine', '').strip()
    if not farm or not turbine:
        return False

    if args.farm_name and farm != args.farm_name:
        return False
    if args.asset_id is not None and turbine != str(args.asset_id):
        return False

    engine = engines.get((farm, turbine))
    if engine is None:
        return False

    try:
        row_payload = json.loads(fields.get('row_json', '{}'))
        if not isinstance(row_payload, dict):
            row_payload = {}
    except Exception:
        row_payload = {}

    row = pd.Series(row_payload)
    source_ts_raw = fields.get('source_time_stamp') or row.get('source_time_stamp')
    source_ts = pd.to_datetime(source_ts_raw, errors='coerce') if source_ts_raw is not None else pd.NaT
    if pd.isna(source_ts):
        source_ts = pd.Timestamp.utcnow()

    ingest_ns_raw = fields.get('ingest_time_ns', '')
    ingest_ts: pd.Timestamp
    try:
        # Phase 1: Set ingest_ts to source_ts to align timestamps
        ingest_ts = source_ts
    except Exception:
        ingest_ts = source_ts

    message_id = fields.get('message_id', '').strip()
    if not message_id:
        message_id = f'{farm}::{turbine}::{int(ingest_ts.value)}::{str(source_ts)}'

    key = (farm, turbine)
    stream_state = state.setdefault(
        key,
        {
            'event_rows': [],
            'event_count': 0,
        },
    )

    infer_point = engine.process_row(timestamp=source_ts, row=row)
    _write_inference_point(
        write_api=write_api,
        bucket=args.bucket,
        org=args.org,
        farm=farm,
        turbine=turbine,
        model_name=engine.model_path.name,
        ingest_ts=ingest_ts,
        source_ts=source_ts,
        message_id=message_id,
        row=row,
        point=infer_point,
    )

    is_anomaly = bool(infer_point.is_anomaly) if infer_point.is_anomaly is not None else False
    if is_anomaly:
        stream_state['event_count'] = int(stream_state.get('event_count', 0)) + 1
        stream_state.setdefault('event_rows', []).append((source_ts, row.to_dict()))
    else:
        streak = int(stream_state.get('event_count', 0))
        event_rows = stream_state.get('event_rows', [])
        if streak >= int(args.min_event_length) and len(event_rows) >= int(args.min_event_length):
            event_slice = event_rows[-streak:]
            event_df = pd.DataFrame([x[1] for x in event_slice], index=[x[0] for x in event_slice]).sort_index()
            event_start = pd.to_datetime(event_df.index[0])
            event_end = pd.to_datetime(event_df.index[-1])
            event_length = len(event_df)

            _write_event_point(
                write_api=write_api,
                bucket=args.bucket,
                org=args.org,
                farm=farm,
                turbine=turbine,
                model_name=engine.model_path.name,
                event_start=event_start,
                event_end=event_end,
                event_length=event_length,
            )

            importances = _compute_rca_importances(engine=engine, event_df=event_df)
            if importances:
                _write_rca_point(
                    write_api=write_api,
                    bucket=args.bucket,
                    org=args.org,
                    farm=farm,
                    turbine=turbine,
                    model_name=engine.model_path.name,
                    event_start=event_start,
                    event_end=event_end,
                    event_length=event_length,
                    importances=importances,
                )

        stream_state['event_count'] = 0
        stream_state['event_rows'] = []

    return True


def _run_redis_stream_loop(
    redis_client: redis.Redis,
    write_api,
    args,
    engines: dict[tuple[str, str], PointwiseInferenceEngine],
    state: dict[tuple[str, str], dict[str, Any]],
) -> None:
    stream_name = args.redis_stream
    group_name = args.redis_group
    consumer_name = args.redis_consumer

    try:
        redis_client.xgroup_create(name=stream_name, groupname=group_name, id='0', mkstream=True)
    except redis.exceptions.ResponseError as exc:
        if 'BUSYGROUP' not in str(exc):
            raise

    parallel_workers = max(int(args.parallel_workers), 1)
    key_locks: dict[tuple[str, str], threading.Lock] = {}
    key_locks_guard = threading.Lock()

    def _process_with_key_lock(fields: dict[str, str]) -> bool:
        farm = fields.get('farm', '').strip()
        turbine = fields.get('turbine', '').strip()
        lock_key = (farm, turbine)

        with key_locks_guard:
            lock = key_locks.get(lock_key)
            if lock is None:
                lock = threading.Lock()
                key_locks[lock_key] = lock

        with lock:
            return _process_stream_message(
                fields=fields,
                args=args,
                engines=engines,
                state=state,
                write_api=write_api,
            )

    with ThreadPoolExecutor(max_workers=parallel_workers, thread_name_prefix='inference') as executor:
        while True:
            batches = redis_client.xreadgroup(
                groupname=group_name,
                consumername=consumer_name,
                streams={stream_name: '>'},
                count=max(int(args.redis_batch_size), 1),
                block=max(int(args.redis_block_ms), 100),
            )
            if not batches:
                continue

            futures: list[tuple[Any, Any]] = []
            for _, messages in batches:
                for message_id, raw_fields in messages:
                    fields = _decode_redis_fields(raw_fields)
                    future = executor.submit(_process_with_key_lock, fields)
                    futures.append((message_id, future))

            processed_rows = 0
            for message_id, future in futures:
                try:
                    processed = bool(future.result())
                    if processed:
                        processed_rows += 1
                finally:
                    redis_client.xack(stream_name, group_name, message_id)

            if processed_rows > 0:
                print(f'[inference_worker] processed={processed_rows}')


def _poll_once(
    client: InfluxDBClient,
    write_api,
    args,
    engines: dict[tuple[str, str], PointwiseInferenceEngine],
    state: dict[tuple[str, str], dict[str, Any]],
) -> int:
    processed_rows = 0

    active_keys = _query_active_stream_keys(
        client=client,
        bucket=args.bucket,
        org=args.org,
        lookback_seconds=max(int(args.lookback_seconds), 300),
    )
    if not active_keys:
        return 0

    for farm, turbine in active_keys:
        if args.farm_name and farm != args.farm_name:
            continue
        if args.asset_id is not None and turbine != str(args.asset_id):
            continue

        engine = engines.get((farm, turbine))
        if engine is None:
            # Stream exists but model mapping is unavailable.
            continue

        key = (farm, turbine)
        stream_state = state.setdefault(
            key,
            {
                'last_processed_ns': -1,
                'event_rows': [],
                'event_count': 0,
                'seen_message_ids': set(),
            },
        )

        telemetry_df = _query_measurement_window(
            client=client,
            measurement=TELEMETRY_MEASUREMENT,
            farm=farm,
            turbine=turbine,
            window_seconds=args.lookback_seconds,
            bucket=args.bucket,
            org=args.org,
        )
        if telemetry_df.empty:
            continue

        if 'schema_version' in telemetry_df.columns:
            schema_series = pd.to_numeric(telemetry_df['schema_version'], errors='coerce')
            telemetry_df = telemetry_df.loc[schema_series == 1.0].copy()
            telemetry_df = telemetry_df.drop(columns=['schema_version'], errors='ignore')

        if telemetry_df.empty:
            continue

        working_df = telemetry_df.sort_index()
        if working_df.empty:
            continue

        last_processed_ns = int(stream_state.get('last_processed_ns', -1))
        seen_message_ids = stream_state.get('seen_message_ids', set())
        if not isinstance(seen_message_ids, set):
            seen_message_ids = set()

        for ingest_ts, row in working_df.iterrows():
            current_ns = int(pd.Timestamp(ingest_ts).value)
            if current_ns < last_processed_ns:
                continue

            raw_message_id = row.get('message_id') if isinstance(row, pd.Series) else None
            if raw_message_id is None or str(raw_message_id).strip() == '':
                fallback_source = row.get('source_time_stamp') if isinstance(row, pd.Series) else ''
                message_id = f'{farm}::{turbine}::{pd.to_datetime(ingest_ts)}::{fallback_source}'
            else:
                message_id = str(raw_message_id)

            if current_ns == last_processed_ns and message_id in seen_message_ids:
                continue

            source_ts_raw = row.get('source_time_stamp') if isinstance(row, pd.Series) else None
            source_ts = pd.to_datetime(source_ts_raw, errors='coerce') if source_ts_raw is not None else pd.NaT
            if pd.isna(source_ts):
                source_ts = pd.to_datetime(ingest_ts)

            infer_point = engine.process_row(timestamp=source_ts, row=row)
            _write_inference_point(
                write_api=write_api,
                bucket=args.bucket,
                org=args.org,
                farm=farm,
                turbine=turbine,
                model_name=engine.model_path.name,
                ingest_ts=pd.to_datetime(ingest_ts),
                source_ts=source_ts,
                message_id=message_id,
                row=row,
                point=infer_point,
            )

            is_anomaly = bool(infer_point.is_anomaly) if infer_point.is_anomaly is not None else False
            if is_anomaly:
                stream_state['event_count'] = int(stream_state.get('event_count', 0)) + 1
                stream_state.setdefault('event_rows', []).append((source_ts, row.to_dict()))
            else:
                streak = int(stream_state.get('event_count', 0))
                event_rows = stream_state.get('event_rows', [])
                if streak >= int(args.min_event_length) and len(event_rows) >= int(args.min_event_length):
                    event_slice = event_rows[-streak:]
                    event_df = pd.DataFrame([x[1] for x in event_slice], index=[x[0] for x in event_slice]).sort_index()
                    event_start = pd.to_datetime(event_df.index[0])
                    event_end = pd.to_datetime(event_df.index[-1])
                    event_length = len(event_df)

                    _write_event_point(
                        write_api=write_api,
                        bucket=args.bucket,
                        org=args.org,
                        farm=farm,
                        turbine=turbine,
                        model_name=engine.model_path.name,
                        event_start=event_start,
                        event_end=event_end,
                        event_length=event_length,
                    )

                    importances = _compute_rca_importances(engine=engine, event_df=event_df)
                    if importances:
                        _write_rca_point(
                            write_api=write_api,
                            bucket=args.bucket,
                            org=args.org,
                            farm=farm,
                            turbine=turbine,
                            model_name=engine.model_path.name,
                            event_start=event_start,
                            event_end=event_end,
                            event_length=event_length,
                            importances=importances,
                        )

                stream_state['event_count'] = 0
                stream_state['event_rows'] = []

            if current_ns > last_processed_ns:
                last_processed_ns = current_ns
                seen_message_ids = set()
            seen_message_ids.add(message_id)

            if len(seen_message_ids) > 5000:
                # Keep memory bounded for long-running workers.
                seen_message_ids = set(list(seen_message_ids)[-2000:])

            stream_state['last_processed_ns'] = last_processed_ns
            stream_state['seen_message_ids'] = seen_message_ids
            processed_rows += 1

    return processed_rows


def main() -> None:
    parser = argparse.ArgumentParser(description='Read telemetry from InfluxDB, run pointwise inference, write AI outputs back to InfluxDB.')
    parser.add_argument('--models-dir', default='model_by_asset')
    parser.add_argument('--farm-name', default=None, help='Optional farm filter, e.g. WindFarmA')
    parser.add_argument('--asset-id', type=int, default=None, help='Optional turbine filter, e.g. 10')
    parser.add_argument('--lookback-seconds', type=int, default=120)
    parser.add_argument('--poll-seconds', type=float, default=1.0)
    parser.add_argument('--min-event-length', type=int, default=18)
    parser.add_argument('--url', default=INFLUX_URL)
    parser.add_argument('--token', default=INFLUX_TOKEN)
    parser.add_argument('--org', default=INFLUX_ORG)
    parser.add_argument('--bucket', default=INFLUX_BUCKET)
    parser.add_argument('--input-source', choices=['redis', 'polling'], default='redis')
    parser.add_argument('--redis-url', default='redis://localhost:6379/0')
    parser.add_argument('--redis-stream', default=REDIS_STREAM_NAME)
    parser.add_argument('--redis-group', default=REDIS_CONSUMER_GROUP)
    parser.add_argument('--redis-consumer', default='inference_worker_1')
    parser.add_argument('--redis-batch-size', type=int, default=128)
    parser.add_argument('--redis-block-ms', type=int, default=2000)
    parser.add_argument('--parallel-workers', type=int, default=2)
    args = parser.parse_args()

    model_paths = _list_model_dirs(Path(args.models_dir))
    model_index = _build_model_index(model_paths)
    if not model_index:
        raise RuntimeError('No valid model folders found. Expected asset-based folders like WindFarmC/asset_12/<timestamp>/ or legacy names like WindFarmA_10_3.')

    engines: dict[tuple[str, str], PointwiseInferenceEngine] = {}
    for key, model_path in model_index.items():
        engines[key] = PointwiseInferenceEngine(model_path)

    state: dict[tuple[str, str], dict[str, Any]] = {}

    print(f'[inference_worker] loaded models: {len(engines)}')
    for (farm, turbine), engine in sorted(engines.items()):
        print(f'[inference_worker] map farm={farm} turbine={turbine} -> model={engine.model_path.name}')
    client = InfluxDBClient(url=args.url, token=args.token, org=args.org)
    write_api = client.write_api(write_options=SYNCHRONOUS)
    redis_client = None
    if args.input_source == 'redis':
        redis_client = redis.from_url(args.redis_url, decode_responses=False)
        redis_client.ping()

    try:
        if args.input_source == 'redis':
            print(
                f'[inference_worker] input=redis stream={args.redis_stream} '
                f'group={args.redis_group} consumer={args.redis_consumer} '
                f'parallel_workers={max(int(args.parallel_workers), 1)}'
            )
            _run_redis_stream_loop(
                redis_client=redis_client,
                write_api=write_api,
                args=args,
                engines=engines,
                state=state,
            )
        else:
            while True:
                count = _poll_once(client=client, write_api=write_api, args=args, engines=engines, state=state)
                if count > 0:
                    print(f'[inference_worker] processed={count}')
                time.sleep(max(0.1, float(args.poll_seconds)))
    finally:
        if redis_client is not None:
            redis_client.close()
        client.close()


if __name__ == '__main__':
    main()
