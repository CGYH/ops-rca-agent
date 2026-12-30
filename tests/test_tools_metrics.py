from pathlib import Path

import pandas as pd
import pytest

from ops_rca.replay import Replay
from ops_rca.tools.common import MAX_RESULT_TOKENS, IncidentContext
from ops_rca.tools.metrics import compare_metrics, list_services, rank_anomalies


def _trace_frame(services: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "traceID": [f"t{index}" for index in range(len(services))],
        "spanID": [f"s{index}" for index in range(len(services))],
        "parentSpanID": [None] * len(services),
        "serviceName": services,
        "methodName": ["m"] * len(services),
        "operationName": ["op"] * len(services),
        "startTime": [1000_000_000] * len(services),
        "duration": [1000] * len(services),
        "statusCode": [0] * len(services),
    })


def _build_context(tmp_path: Path, write_raw_dataset, limit: int = 1) -> IncidentContext:
    raw_dir = tmp_path / "raw"
    write_raw_dataset(raw_dir, [
        {
            "case_id": "re2ob_checkoutservice_cpu_1",
            "root_cause_service": "checkoutservice",
            "fault": "cpu",
            "metrics": pd.DataFrame({
                "time": [700, 800, 900, 1000, 1010, 1020],
                "checkoutservice_cpu": [1.0, 2.0, 3.0, 7.0, 8.0, 9.0],
                "checkoutservice_mem": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "frontend_cpu": [1.0, 2.0, 3.0, 2.0, 3.0, 4.0],
                "frontend_latency-90": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
                "frontend-external_workload": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            }),
            "logs": pd.DataFrame({
                "timestamp": [1000],
                "container_name": ["frontend"],
                "message": ["request started"],
            }),
            "traces": _trace_frame(["frontendservice", "checkoutservice", "ghostservice"]),
        },
    ])
    replay = Replay(raw_dir, limit=limit)
    return IncidentContext(replay=replay, incident_id=replay.incident_ids()[0])


def test_list_services_reports_sources_and_alias(tmp_path, write_raw_dataset) -> None:
    ctx = _build_context(tmp_path, write_raw_dataset)
    result = list_services(ctx)
    assert result.status == "ok"
    services = {row["service"]: row["sources"] for row in result.data["services"]}
    assert services["frontend"] == ["metrics", "logs", "traces"]
    assert services["checkoutservice"] == ["metrics", "traces"]
    assert services["frontend-external"] == ["metrics"]
    assert services["ghostservice"] == ["traces"]
    assert result.data["aliases"] == {"frontendservice": "frontend"}
    assert result.data["unmapped_trace_services"] == ["ghostservice"]
    assert set(result.to_dict()) == {"status", "data", "evidence_ids", "warnings", "meta"}


def test_list_services_ignores_out_of_window_telemetry(tmp_path, write_raw_dataset) -> None:
    raw_dir = tmp_path / "raw"
    write_raw_dataset(raw_dir, [{
        "case_id": "re2ob_checkoutservice_cpu_1",
        "metrics": pd.DataFrame({
            "time": [700, 800, 900, 1000, 1010],
            "checkoutservice_cpu": [1.0, 2.0, 3.0, 7.0, 8.0],
        }),
        "logs": pd.DataFrame({
            "timestamp": [699, 1000, 1061],
            "container_name": ["before_logs", "checkoutservice", "future_logs"],
            "message": ["a", "b", "c"],
        }),
        "traces": pd.DataFrame({
            "traceID": ["t1", "t2", "t3"],
            "spanID": ["s1", "s2", "s3"],
            "parentSpanID": [None, None, None],
            "serviceName": ["inside_trace", "future_trace", "long_trace"],
            "methodName": ["m", "m", "m"],
            "operationName": ["op", "op", "op"],
            "startTime": [1000_000_000, 1061_000_000, 1050_000_000],
            "duration": [1_000, 1_000, 20_000_000],
            "statusCode": [0, 0, 0],
        }),
    }])
    replay = Replay(raw_dir, limit=1)
    ctx = IncidentContext(replay=replay, incident_id=replay.incident_ids()[0])
    result = list_services(ctx)
    assert result.status == "ok"
    names = {row["service"] for row in result.data["services"]}
    assert names == {"checkoutservice", "inside_trace"}


def test_rank_anomalies_rank_variant_switch(tmp_path, write_raw_dataset) -> None:
    raw_dir = tmp_path / "raw_variant"
    write_raw_dataset(raw_dir, [{
        "case_id": "case_variant",
        "metrics": pd.DataFrame({
            "time": [700, 800, 900, 1000, 1010, 1020],
            "noise_mem": [0.1, 0.1, 0.1, 0.2, 0.2, 0.2],
            "checkoutservice_cpu": [1.0, 2.0, 3.0, 7.0, 8.0, 9.0],
        }),
    }])
    replay = Replay(raw_dir, limit=1)
    ctx = IncidentContext(replay=replay, incident_id=replay.incident_ids()[0])
    a0 = rank_anomalies(ctx, rank_variant="a0")
    a1 = rank_anomalies(ctx, rank_variant="a1")
    assert a0.data["candidates"][0]["service"] == "noise"
    assert a1.data["candidates"][0]["service"] == "checkoutservice"
    assert a0.data["rank_variant"] == "a0"
    assert a1.data["rank_variant"] == "a1"
    assert rank_anomalies(ctx, rank_variant="a2").status == "invalid_args"


def test_compare_metrics_rejects_long_inputs_within_budget(tmp_path, write_raw_dataset) -> None:
    ctx = _build_context(tmp_path, write_raw_dataset)
    cases = [
        ("s" * 9000, ["cpu"], "observation"),
        ("checkoutservice", ["m" * 9000], "observation"),
        ("checkoutservice", ["cpu"], "w" * 9000),
    ]
    for service, metrics, window in cases:
        result = compare_metrics(ctx, service, metrics, window)
        assert result.status == "invalid_args"
        assert result.to_dict()["meta"]["token_estimate"] <= MAX_RESULT_TOKENS


def test_rank_anomalies_returns_sorted_candidates(tmp_path, write_raw_dataset) -> None:
    ctx = _build_context(tmp_path, write_raw_dataset)
    result = rank_anomalies(ctx, top_k=2)
    assert result.status == "ok"
    candidates = result.data["candidates"]
    assert len(candidates) == 2
    assert candidates[0]["service"] == "checkoutservice"
    assert candidates[0]["driver"]["metric"] == "cpu"
    assert candidates[0]["score"] == pytest.approx(6.0)
    assert result.data["returned"] == 2
    assert "normal" in result.data["window"] and "observation" in result.data["window"]


def test_rank_anomalies_clamps_and_validates(tmp_path, write_raw_dataset) -> None:
    ctx = _build_context(tmp_path, write_raw_dataset)
    clamped = rank_anomalies(ctx, top_k=99)
    assert clamped.truncated is True
    assert any("上限" in warning for warning in clamped.warnings)
    assert clamped.data["returned"] <= 10
    for bad in (0, -1, "3"):
        invalid = rank_anomalies(ctx, top_k=bad)
        assert invalid.status == "invalid_args"


def test_compare_metrics_stats_and_change(tmp_path, write_raw_dataset) -> None:
    ctx = _build_context(tmp_path, write_raw_dataset)
    result = compare_metrics(ctx, "checkoutservice", ["cpu", "mem"], "observation")
    assert result.status == "ok"
    cpu, mem = result.data["metrics"]
    assert cpu["normal"]["mean"] == pytest.approx(2.0)
    assert cpu["normal"]["std"] == pytest.approx(1.0)
    assert cpu["normal"]["p50"] == pytest.approx(2.0)
    assert cpu["normal"]["p90"] == pytest.approx(2.8)
    assert cpu["target"]["mean"] == pytest.approx(8.0)
    assert cpu["change"]["delta_mean"] == pytest.approx(6.0)
    assert cpu["change"]["ratio_mean"] == pytest.approx(4.0)
    assert mem["target"]["n"] == 3
    assert mem["change"]["delta_mean"] == pytest.approx(3.0)

    single = compare_metrics(ctx, "checkoutservice", "cpu", "observation:0:30")
    assert single.status == "ok"
    assert single.data["metrics"][0]["target"]["mean"] == pytest.approx(8.0)
    assert single.data["window"]["name"] == "observation:0:30"


def test_compare_metrics_rejects_bad_inputs(tmp_path, write_raw_dataset) -> None:
    ctx = _build_context(tmp_path, write_raw_dataset)
    assert compare_metrics(ctx, "checkoutservice", ["cpu"], "normal").status == "invalid_args"
    assert compare_metrics(ctx, "checkoutservice", ["cpu"], "observation:30:60").status == "invalid_args"
    assert compare_metrics(ctx, "checkoutservice", ["no_such"], "observation").status == "invalid_args"
    assert compare_metrics(ctx, "", ["cpu"], "observation").status == "invalid_args"
    assert compare_metrics(ctx, "checkoutservice", [], "observation").status == "invalid_args"
    too_many = [f"m{index}" for index in range(13)]
    assert compare_metrics(ctx, "checkoutservice", too_many, "observation").status == "invalid_args"

    unknown = IncidentContext(replay=ctx.replay, incident_id="inc-missing")
    assert compare_metrics(unknown, "checkoutservice", ["cpu"], "observation").status == "invalid_args"
