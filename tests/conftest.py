"""测试共用的小数据构造器：全部写临时目录，离线可跑。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from ops_rca.gateway import ToolGateway
from ops_rca.replay import Replay

TRACE_RAW_COLUMNS = [
    "traceID", "spanID", "parentSpanID", "serviceName",
    "methodName", "operationName", "startTime", "duration", "statusCode",
]


def _default_metrics(inject_time: int) -> pd.DataFrame:
    return pd.DataFrame({
        "time": [inject_time - 300, inject_time - 200, inject_time - 100,
                 inject_time, inject_time + 30, inject_time + 59],
        "checkoutservice_cpu": [0.1, 0.2, 0.3, 1.0, 1.1, 1.2],
        "frontend_latency-90": [0.5, 0.5, 0.5, 0.7, 0.7, 0.7],
    })


def _empty_logs() -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.Series(dtype="int64"),
        "container_name": pd.Series(dtype="object"),
        "message": pd.Series(dtype="object"),
    })


def _empty_traces() -> pd.DataFrame:
    return pd.DataFrame({column: pd.Series(dtype="object") for column in TRACE_RAW_COLUMNS})


def _write_case(raw_dir: Path, spec: dict[str, Any]) -> dict[str, Any]:
    case_id = spec["case_id"]
    inject_time = int(spec.get("inject_time", 1000))
    case_dir = raw_dir / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    metrics = spec.get("metrics")
    if metrics is None:
        metrics = _default_metrics(inject_time)
    logs = spec.get("logs")
    if logs is None:
        logs = _empty_logs()
    traces = spec.get("traces")
    if traces is None:
        traces = _empty_traces()
    metrics.to_parquet(case_dir / "metrics.parquet", index=False)
    logs.to_parquet(case_dir / "logs.parquet", index=False)
    traces.to_parquet(case_dir / "traces.parquet", index=False)
    return {
        "case": case_id,
        "dataset": spec.get("dataset", "RE2-OB"),
        "repetition": spec.get("repetition", 1),
        "inject_time": inject_time,
        "root_cause_service": spec.get("root_cause_service", "checkoutservice"),
        "fault": spec.get("fault", "cpu"),
        "fault_description": spec.get("fault_description", "CPU stress"),
    }


@pytest.fixture
def gateway_env(tmp_path, write_raw_dataset):
    """返回工厂：gateway_env(metrics=None, rank_variant="a0") -> (ToolGateway, incident_id)。"""
    counter = {"n": 0}

    def _build(metrics: pd.DataFrame | None = None, rank_variant: str = "a0"):
        counter["n"] += 1
        raw_dir = tmp_path / f"raw_gateway_{counter['n']}"
        if metrics is None:
            metrics = pd.DataFrame({
                "time": [700, 800, 900, 1000, 1010, 1020],
                "checkoutservice_cpu": [1.0, 2.0, 3.0, 7.0, 8.0, 9.0],
                "frontend_latency-90": [0.5, 0.5, 0.5, 0.7, 0.7, 0.7],
            })
        write_raw_dataset(raw_dir, [{
            "case_id": f"case_gateway_{counter['n']}",
            "root_cause_service": "checkoutservice",
            "fault": "cpu",
            "metrics": metrics,
            "logs": pd.DataFrame({
                "timestamp": [1000, 1005],
                "container_name": ["checkoutservice", "checkoutservice"],
                "message": ["request started", "payment failed"],
            }),
        }])
        replay = Replay(raw_dir, limit=1)
        incident_id = replay.incident_ids()[0]
        return ToolGateway(replay, rank_variant=rank_variant), incident_id

    return _build


@pytest.fixture
def write_raw_dataset():
    """返回一个函数：write_raw_dataset(raw_dir, [dict, ...]) -> raw_dir。"""

    def _write(raw_dir: Path, specs: list[dict[str, Any]]) -> Path:
        raw_dir = Path(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        rows = [_write_case(raw_dir, spec) for spec in specs]
        pd.DataFrame(rows).to_parquet(raw_dir / "cases.parquet", index=False)
        return raw_dir

    return _write
