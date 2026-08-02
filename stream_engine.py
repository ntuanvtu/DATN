from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Literal

import pandas as pd
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS

FieldKind = Literal['bool', 'int', 'float', 'str']
EXCLUDED_FIELDS: set[str] = set()


def _is_excluded_field(field_name: str) -> bool:
    return field_name in EXCLUDED_FIELDS


def _load_stream_df(dataset_path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(dataset_path, sep=None, engine='python')
    except Exception:
        df = pd.read_csv(dataset_path)

    if 'time_stamp' in df.columns:
        df['time_stamp'] = pd.to_datetime(df['time_stamp'], errors='coerce')
        df = df.dropna(subset=['time_stamp']).set_index('time_stamp')
    else:
        df.index = pd.to_datetime(df.index, errors='coerce')
        df = df[~df.index.isna()]

    if 'train_test' in df.columns:
        token = df['train_test'].astype(str).str.strip().str.lower()
        test_mask = token.isin({'test', 'prediction', 'pred', 'false', '0'})
        if test_mask.any():
            df = df.loc[test_mask]

    return df.sort_index()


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


def _build_point(
    farm: str,
    turbine: str,
    ts: pd.Timestamp,
    row: pd.Series,
    field_kinds: dict[str, FieldKind],
) -> Point:
    point = Point('telemetry').tag('farm', farm).tag('turbine', turbine)
    for field_name, field_value in _safe_field_dict(row, field_kinds).items():
        point = point.field(field_name, field_value)

    # Keep source timestamp as trace metadata while writing with wall-clock time.
    point = point.field('source_time_stamp', str(pd.to_datetime(ts)))
    point = point.field('schema_version', 1.0)
    point = point.time(pd.Timestamp.utcnow().to_pydatetime(), WritePrecision.NS)
    return point


def main() -> None:
    parser = argparse.ArgumentParser(description='Stream two demo CSV files into InfluxDB at fixed interval.')
    parser.add_argument('--dataset-t0', default='demo_streams/WindFarmA_0_0_test.csv')
    parser.add_argument('--dataset-t10', default='demo_streams/WindFarmA_10_3_test.csv')
    parser.add_argument('--farm', default='WindFarmA')
    parser.add_argument('--turbine-a', default='0')
    parser.add_argument('--turbine-b', default='10')
    parser.add_argument('--interval', type=float, default=1.0)
    parser.add_argument('--loop', action='store_true', help='Loop forever to keep emitting realtime data.')
    parser.add_argument('--url', default='http://localhost:8086')
    parser.add_argument('--token', default='scada-token-2026')
    parser.add_argument('--org', default='scada_org')
    parser.add_argument('--bucket', default='scada_bucket')
    args = parser.parse_args()

    df_t0 = _load_stream_df(Path(args.dataset_t0))
    df_t10 = _load_stream_df(Path(args.dataset_t10))
    if df_t0.empty and df_t10.empty:
        raise ValueError('Both demo streams are empty after preprocessing.')

    max_len = max(len(df_t0), len(df_t10))
    kinds_t0 = _infer_field_kinds(df_t0) if not df_t0.empty else {}
    kinds_t10 = _infer_field_kinds(df_t10) if not df_t10.empty else {}

    client = InfluxDBClient(url=args.url, token=args.token, org=args.org)
    write_api = client.write_api(write_options=SYNCHRONOUS)

    print(
        f'[stream_engine] start farm={args.farm} turbineA={args.turbine_a} rowsA={len(df_t0)} '
        f'turbineB={args.turbine_b} rowsB={len(df_t10)} interval={args.interval}s loop={args.loop}'
    )

    try:
        keep_running = True
        while keep_running:
            for i in range(max_len):
                points: list[Point] = []

                if i < len(df_t0):
                    ts0 = pd.to_datetime(df_t0.index[i])
                    row0 = df_t0.iloc[i]
                    points.append(_build_point(args.farm, str(args.turbine_a), ts0, row0, kinds_t0))

                if i < len(df_t10):
                    ts1 = pd.to_datetime(df_t10.index[i])
                    row1 = df_t10.iloc[i]
                    points.append(_build_point(args.farm, str(args.turbine_b), ts1, row1, kinds_t10))

                if points:
                    write_api.write(bucket=args.bucket, org=args.org, record=points)

                time.sleep(max(0.0, float(args.interval)))

            keep_running = bool(args.loop)
    finally:
        client.close()

    print('[stream_engine] done')


if __name__ == '__main__':
    main()
