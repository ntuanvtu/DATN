from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Literal

import pandas as pd
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS
import redis

FieldKind = Literal['bool', 'int', 'float', 'str']
EXCLUDED_FIELDS: set[str] = set()


def _is_excluded_field(field_name: str) -> bool:
    return field_name in EXCLUDED_FIELDS


def _load_stream_df(dataset_path: Path) -> pd.DataFrame:
    try:
        # Fast load, assuming comma. If it fails due to columns, try semi-colon.
        df = pd.read_csv(dataset_path)
        if len(df.columns) == 1 and ';' in df.columns[0]:
            df = pd.read_csv(dataset_path, sep=';')
    except Exception:
        df = pd.read_csv(dataset_path, sep=None, engine='python')

    if 'time_stamp' in df.columns:
        df['time_stamp'] = pd.to_datetime(df['time_stamp'], errors='coerce', format='mixed')
        df = df.dropna(subset=['time_stamp']).set_index('time_stamp')
    else:
        df.index = pd.to_datetime(df.index, errors='coerce', format='mixed')
        df = df[~df.index.isna()]

    if 'train_test' in df.columns:
        token = df['train_test'].astype(str).str.strip().str.lower()
        test_mask = token.isin({'test', 'prediction', 'pred', 'false', '0'})
        if test_mask.any():
            df = df.loc[test_mask]

    return df.sort_index()


def _infer_asset_id_from_path(dataset_path: Path) -> int | None:
    match = re.search(r'_(\d+)_(\d+)(?:_test)?$', dataset_path.stem)
    if not match:
        return None
    return int(match.group(1))


def _infer_field_kinds(df: pd.DataFrame) -> dict[str, FieldKind]:
    kinds: dict[str, FieldKind] = {}
    for column in df.columns:
        if _is_excluded_field(str(column)):
            continue

        col_name = str(column)
        if col_name == 'id' or col_name.endswith('_id'):
            kinds[column] = 'int'
            continue

        series = df[column]
        non_null = series.dropna()
        if non_null.empty:
            kinds[column] = 'float'
            continue

        if pd.api.types.is_bool_dtype(non_null):
            kinds[column] = 'bool'
            continue

        numeric = pd.to_numeric(non_null, errors='coerce')
        if numeric.notna().all():
            kinds[column] = 'float'
            continue

        kinds[column] = 'str'
    return kinds


def _safe_field_dict(row: pd.Series, field_kinds: dict[str, FieldKind]) -> dict[str, float | int | str | bool]:
    fields: dict[str, float | int | str | bool] = {}
    for key, value in row.items():
        if _is_excluded_field(str(key)):
            continue
        if pd.isna(value):
            continue

        kind = field_kinds.get(str(key), 'float')
        if kind == 'bool':
            fields[str(key)] = bool(value)
        elif kind == 'int':
            fields[str(key)] = int(float(value))
        elif kind == 'float':
            fields[str(key)] = float(value)
        else:
            fields[str(key)] = str(value)
    return fields


def _infer_farm_and_asset(dataset_path: Path) -> tuple[str, str] | None:
    # Expected demo filename pattern: WindFarmA_10_3_test.csv -> farm=WindFarmA, turbine=10
    match = re.match(r'^(WindFarm[^_]+)_(\d+)_\d+(?:_test)?$', dataset_path.stem)
    if not match:
        return None
    return match.group(1), match.group(2)


def _build_stream_jobs(args) -> list[dict[str, object]]:
    jobs: list[dict[str, object]] = []

    if args.dataset_path:
        dataset_path = Path(args.dataset_path)
        if not dataset_path.exists():
            raise FileNotFoundError(f'Dataset not found: {dataset_path}')

        df = _load_stream_df(dataset_path)
        if df.empty:
            raise ValueError(f'No valid rows to stream after preprocessing/filtering: {dataset_path.name}')

        field_kinds = _infer_field_kinds(df)
        inferred_asset_id = _infer_asset_id_from_path(dataset_path)
        if args.asset_id is None:
            if inferred_asset_id is None:
                raise ValueError('Could not infer asset id from dataset name. Pass --asset-id explicitly.')
            asset_id = inferred_asset_id
        else:
            asset_id = int(args.asset_id)

        farm_tag = args.farm_name.replace(' ', '') if args.farm_name else None
        if not farm_tag:
            parsed = _infer_farm_and_asset(dataset_path)
            if parsed is None:
                raise ValueError('Could not infer farm name from filename. Pass --farm-name in single-file mode.')
            farm_tag = parsed[0]

        jobs.append(
            {
                'dataset_path': dataset_path,
                'farm': str(farm_tag),
                'turbine': str(asset_id),
                'df': df,
                'field_kinds': field_kinds,
                'cursor': 0,
                'cycle': 0,
            }
        )
        return jobs

    demo_dir = Path(args.demo_dir)
    if not demo_dir.exists():
        raise FileNotFoundError(f'demo_dir not found: {demo_dir}')

    csv_paths = sorted([p for p in demo_dir.glob('*.csv') if p.name.lower().endswith('_test.csv')])
    if not csv_paths:
        raise ValueError(f'No *_test.csv files found in {demo_dir}')

    for dataset_path in csv_paths:
        parsed = _infer_farm_and_asset(dataset_path)
        if parsed is None:
            continue
        farm_tag, turbine_tag = parsed
        df = _load_stream_df(dataset_path)
        if df.empty:
            continue

        jobs.append(
            {
                'dataset_path': dataset_path,
                'farm': str(farm_tag),
                'turbine': str(turbine_tag),
                'df': df,
                'field_kinds': _infer_field_kinds(df),
                'cursor': 0,
                'cycle': 0,
            }
        )

    if not jobs:
        raise ValueError('No valid stream jobs created from demo_dir. Check filenames and data contents.')
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description='Master stream worker: stream one file or all *_test.csv files into InfluxDB telemetry.')
    parser.add_argument('--dataset-path', default=None, help='Single-file mode. If omitted, worker scans --demo-dir for *_test.csv files.')
    parser.add_argument('--demo-dir', default='demo_streams')
    parser.add_argument('--farm-name', default=None)
    parser.add_argument('--asset-id', type=int, default=None)
    parser.add_argument('--interval', type=float, default=1.0)
    parser.add_argument('--url', default='http://localhost:8086')
    parser.add_argument('--token', default='scada-token-2026')
    parser.add_argument('--org', default='scada_org')
    parser.add_argument('--bucket', default='scada_bucket')
    parser.add_argument('--loop', action='store_true', help='Loop forever to keep emitting realtime data.')
    parser.add_argument('--redis-url', default='redis://localhost:6379/0')
    parser.add_argument('--redis-stream', default='telemetry_stream')
    parser.add_argument('--redis-maxlen', type=int, default=200000)
    args = parser.parse_args()

    jobs = _build_stream_jobs(args)

    client = InfluxDBClient(url=args.url, token=args.token, org=args.org)
    write_api = client.write_api(write_options=SYNCHRONOUS)
    redis_client = redis.from_url(args.redis_url, decode_responses=True)

    # Validate Redis connectivity early to fail fast.
    redis_client.ping()

    print(f'[worker] start jobs={len(jobs)} interval={args.interval}s loop={args.loop}')
    for job in jobs:
        print(
            f"[worker] source={Path(str(job['dataset_path'])).name} rows={len(job['df'])} "
            f"farm={job['farm']} turbine={job['turbine']}"
        )

    try:
        keep_running = True
        while keep_running:
            for job in jobs:
                df = job['df']
                assert isinstance(df, pd.DataFrame)
                if df.empty:
                    continue

                cursor = int(job['cursor'])
                if cursor >= len(df):
                    if args.loop:
                        job['cycle'] = int(job.get('cycle', 0)) + 1
                        cursor = 0
                    else:
                        continue

                ts = pd.to_datetime(df.index[cursor])
                row = df.iloc[cursor]
                field_kinds = job['field_kinds']
                assert isinstance(field_kinds, dict)

                row_fields = _safe_field_dict(row, field_kinds)
                point = Point('telemetry').tag('farm', str(job['farm'])).tag('turbine', str(job['turbine']))
                for key, value in row_fields.items():
                    point = point.field(key, value)

                # Keep original dataset timestamp as a field for traceability.
                point = point.field('source_time_stamp', str(pd.to_datetime(ts)))
                message_id = (
                    f"{job['farm']}::{job['turbine']}::{Path(str(job['dataset_path'])).stem}::"
                    f"cycle{int(job.get('cycle', 0))}::idx{cursor}"
                )
                point = point.field('message_id', message_id)
                point = point.field('schema_version', 1.0)

                # Phase 1: Write with original source time stamp instead of wall-clock time
                ingest_ts = pd.Timestamp(ts)
                point = point.time(ingest_ts.to_pydatetime(), WritePrecision.NS)
                write_api.write(bucket=args.bucket, org=args.org, record=point)

                event_payload = {
                    'farm': str(job['farm']),
                    'turbine': str(job['turbine']),
                    'message_id': message_id,
                    'source_time_stamp': str(pd.to_datetime(ts)),
                    'ingest_time_ns': str(int(ingest_ts.value)),
                    'row_json': json.dumps(row_fields, ensure_ascii=True),
                }
                redis_client.xadd(
                    name=args.redis_stream,
                    fields=event_payload,
                    maxlen=max(int(args.redis_maxlen), 1000),
                    approximate=True,
                )
                job['cursor'] = cursor + 1

            # Emit one step per job per tick to keep all farms advancing in lockstep.
            time.sleep(max(0.0, args.interval))

            if not args.loop:
                if all(int(job['cursor']) >= len(job['df']) for job in jobs):
                    keep_running = False
    finally:
        client.close()

    print('[worker] finished streaming')


if __name__ == '__main__':
    main()
