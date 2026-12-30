"""M0：把 RCAEval 的 RE2-OB 案例解析进 SQLite（四张表）。

用法（在任意目录）：
    python -m ops_rca.ingest
默认读取 work/data/raw/RCAEval，写出 work/data/ops.db；
默认取 dataset=RE2-OB、repetition=1 的 30 个案例（6 故障 × 5 服务 × 第 1 次重复）。
所有路径、数据集名、重复号、数量都可用命令行参数覆盖。
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import time
from pathlib import Path

import pandas as pd

from ops_rca.config import (
    DEFAULT_DATASET,
    DEFAULT_DB_PATH,
    DEFAULT_LIMIT,
    DEFAULT_RAW_DIR,
    DEFAULT_REPETITION,
    DEFAULT_SUMMARY_PATH,
)

LOGGER = logging.getLogger(__name__)

REQUIRED_TELEMETRY_FILES = ("metrics.parquet", "logs.parquet", "traces.parquet")

TRACE_RENAME = {
    "traceID": "trace_id",
    "spanID": "span_id",
    "parentSpanID": "parent_span_id",
    "serviceName": "service_name",
    "methodName": "method_name",
    "operationName": "operation_name",
    "startTime": "start_time_us",
    "duration": "duration_us",
    "statusCode": "status_code",
}
TRACE_COLUMNS = [
    "case_id", "trace_id", "span_id", "parent_span_id", "service_name",
    "method_name", "operation_name", "start_time_us", "duration_us", "status_code",
]
METRIC_COLUMNS = ["case_id", "time", "service", "metric", "value"]
LOG_COLUMNS = ["case_id", "timestamp", "container_name", "message"]
CASE_COLUMNS = [
    "case_id", "dataset", "suite", "system", "system_name", "root_cause_service",
    "fault", "fault_description", "repetition", "inject_time", "n_metrics",
    "n_timesteps", "time_start", "time_end", "duration_minutes",
    "normal_timesteps", "faulty_timesteps", "n_logs", "n_traces",
]

SCHEMA_SQL = """
DROP TABLE IF EXISTS metrics;
DROP TABLE IF EXISTS logs;
DROP TABLE IF EXISTS traces;
DROP TABLE IF EXISTS cases;

CREATE TABLE cases (
    case_id TEXT PRIMARY KEY,
    dataset TEXT NOT NULL,
    suite TEXT NOT NULL,
    system TEXT NOT NULL,
    system_name TEXT NOT NULL,
    root_cause_service TEXT NOT NULL,
    fault TEXT NOT NULL,
    fault_description TEXT NOT NULL,
    repetition INTEGER NOT NULL,
    inject_time INTEGER NOT NULL,
    time_start INTEGER NOT NULL,
    time_end INTEGER NOT NULL,
    duration_minutes REAL NOT NULL,
    n_metrics INTEGER NOT NULL,
    n_timesteps INTEGER NOT NULL,
    normal_timesteps INTEGER NOT NULL,
    faulty_timesteps INTEGER NOT NULL,
    n_logs INTEGER NOT NULL,
    n_traces INTEGER NOT NULL
);

CREATE TABLE metrics (
    case_id TEXT NOT NULL,
    time INTEGER NOT NULL,
    service TEXT NOT NULL,
    metric TEXT NOT NULL,
    value REAL
);

CREATE TABLE logs (
    case_id TEXT NOT NULL,
    timestamp INTEGER NOT NULL,
    container_name TEXT NOT NULL,
    message TEXT NOT NULL
);

CREATE TABLE traces (
    case_id TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    span_id TEXT NOT NULL,
    parent_span_id TEXT,
    service_name TEXT NOT NULL,
    method_name TEXT,
    operation_name TEXT,
    start_time_us INTEGER NOT NULL,
    duration_us INTEGER NOT NULL,
    status_code INTEGER
);
"""

INDEX_SQL = """
CREATE INDEX idx_metrics_case_service_metric_time
    ON metrics(case_id, service, metric, time);
CREATE INDEX idx_logs_case_time ON logs(case_id, timestamp);
CREATE INDEX idx_logs_case_container_time ON logs(case_id, container_name, timestamp);
CREATE INDEX idx_traces_case_trace ON traces(case_id, trace_id);
CREATE INDEX idx_traces_case_time ON traces(case_id, start_time_us);
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import RCAEval cases into SQLite (M0).")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--repetition", type=int, default=DEFAULT_REPETITION)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    return parser.parse_args(argv)


def select_cases(
    raw_dir: Path, dataset: str, repetition: int, limit: int
) -> pd.DataFrame:
    """按数据集 + 重复号选出前 limit 个案例，按 case 名排序，可复现。"""
    cases = pd.read_parquet(raw_dir / "cases.parquet")
    selected = cases[(cases["dataset"] == dataset) & (cases["repetition"] == repetition)]
    selected = selected.sort_values("case").head(limit).copy()
    if len(selected) < limit:
        raise ValueError(
            f"{dataset} repetition={repetition} 只有 {len(selected)} 个案例，不足 {limit} 个"
        )
    return selected.rename(columns={"case": "case_id"})


def load_metrics(case_dir: Path, case_id: str) -> pd.DataFrame:
    """宽表指标（time × 各指标列）转成长表：case_id, time, service, metric, value。"""
    wide = pd.read_parquet(case_dir / "metrics.parquet")
    if "time" not in wide.columns:
        raise ValueError(f"{case_dir} metrics.parquet 缺少 time 列")
    long = wide.melt(id_vars="time", var_name="metric_full_name", value_name="value")
    parts = long["metric_full_name"].str.split("_", n=1, expand=True)
    if parts[1].isna().any():
        bad = long.loc[parts[1].isna(), "metric_full_name"].unique()[:3]
        raise ValueError(f"{case_dir} 有指标名不含下划线: {list(bad)}")
    long["service"] = parts[0]
    long["metric"] = parts[1]
    long["case_id"] = case_id
    return long[METRIC_COLUMNS]


def load_logs(case_dir: Path, case_id: str) -> pd.DataFrame:
    logs = pd.read_parquet(case_dir / "logs.parquet")
    logs = logs.copy()
    logs.insert(0, "case_id", case_id)
    return logs[LOG_COLUMNS]


def load_traces(case_dir: Path, case_id: str) -> pd.DataFrame:
    """只保留查询需要的列；time/startTimeMillis 由 startTime 可导出，不入库。"""
    raw = pd.read_parquet(case_dir / "traces.parquet", columns=list(TRACE_RENAME))
    traces = raw.rename(columns=TRACE_RENAME)
    traces.insert(0, "case_id", case_id)
    return traces[TRACE_COLUMNS]


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_SQL)


def insert_frame(conn: sqlite3.Connection, table: str, frame: pd.DataFrame) -> None:
    frame.to_sql(table, conn, if_exists="append", index=False, chunksize=50_000)


def ingest_case(
    conn: sqlite3.Connection, case_row: pd.Series, raw_dir: Path
) -> dict[str, int]:
    case_id = case_row["case_id"]
    case_dir = raw_dir / case_id
    missing = [name for name in REQUIRED_TELEMETRY_FILES if not (case_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"{case_dir} 缺少 {missing}")
    frames = {
        "metrics": load_metrics(case_dir, case_id),
        "logs": load_logs(case_dir, case_id),
        "traces": load_traces(case_dir, case_id),
    }
    counts = {}
    for table, frame in frames.items():
        insert_frame(conn, table, frame)
        counts[table] = len(frame)
    return counts


def write_summary(path: Path, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    started = time.perf_counter()
    selected = select_cases(args.raw_dir, args.dataset, args.repetition, args.limit)
    args.db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(args.db_path)
    try:
        create_schema(conn)
        insert_frame(conn, "cases", selected[CASE_COLUMNS])
        totals = {"cases": len(selected), "metrics": 0, "logs": 0, "traces": 0}
        for _, case_row in selected.iterrows():
            counts = ingest_case(conn, case_row, args.raw_dir)
            for table, count in counts.items():
                totals[table] += count
            LOGGER.info("ingested %s: %s", case_row["case_id"], counts)
        conn.executescript(INDEX_SQL)
        conn.commit()
    finally:
        conn.close()

    summary = {
        "dataset": args.dataset,
        "repetition": args.repetition,
        "limit": args.limit,
        "case_ids": selected["case_id"].tolist(),
        "table_rows": totals,
        "db_path": str(args.db_path),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    write_summary(args.summary_path, summary)
    LOGGER.info("done: %s", totals)


if __name__ == "__main__":
    main()
