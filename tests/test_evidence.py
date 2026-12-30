"""M2.1 证据登记核验：有效证据通过，跨 run/字段/数值/服务/窗口错误被拒绝。"""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError

from ops_rca.contracts import EvidenceDraft, Finding, WorkerResult
from ops_rca.evidence import EvidenceError
from ops_rca.gateway import ToolGateway
from ops_rca.replay import Replay


def _call(gateway, incident_id: str, run_id: str = "r1"):
    return gateway.call(
        run_id=run_id,
        incident_id=incident_id,
        tool="compare_metrics",
        arguments={"service": "checkoutservice", "metrics": ["cpu"], "window": "observation"},
    )


def _draft(tool_call_id: str, **overrides) -> EvidenceDraft:
    data = {
        "run_id": "r1",
        "task_id": "t1",
        "tool_call_id": tool_call_id,
        "field": "metrics.0.change.delta_mean",
        "service": "checkoutservice",
        "window": (1000, 1060),
        "value": 6.0,
    }
    data.update(overrides)
    return EvidenceDraft.model_validate(data)


def test_valid_evidence_registers_and_binds_tool(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    outcome = _call(gateway, incident_id)
    assert outcome.result.data["metrics"][0]["change"]["delta_mean"] == 6.0
    draft = EvidenceDraft.model_validate({
        "run_id": "r1",
        "task_id": "t1",
        "tool_call_id": outcome.tool_call_id,
        "field": "metrics.0.change.delta_mean",
        "value": 6.0,
    })
    evidence = gateway.register_evidence(draft)
    assert evidence.evidence_id == "e1"
    assert evidence.tool == "compare_metrics"
    assert evidence.run_id == "r1"
    assert evidence.task_id == "t1"
    assert evidence.service == "checkoutservice"
    assert evidence.window == (1000, 1060)
    assert evidence.value == 6.0
    assert evidence.baseline_window == (700, 1000)
    assert evidence.incident_id == incident_id
    assert gateway.evidence.get(evidence.evidence_id) == evidence


def test_evidence_marks_truncated_result_partial(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    outcome = gateway.call(
        run_id="r1",
        incident_id=incident_id,
        tool="search_logs",
        arguments={"service": "checkoutservice", "window": "observation", "limit": 1},
    )
    assert outcome.result.truncated is True
    draft = EvidenceDraft.model_validate({
        "run_id": "r1",
        "tool_call_id": outcome.tool_call_id,
        "field": "total_matches",
        "value": 2,
    })
    evidence = gateway.register_evidence(draft)
    assert evidence.quality == "partial"


def test_evidence_rejects_wrong_run_call_field_value_service_window(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    outcome = _call(gateway, incident_id)
    call_id = outcome.tool_call_id
    bad_drafts = [
        _draft(call_id, run_id="r2"),
        _draft("c999"),
        _draft(call_id, field="metrics.0.no_such_field"),
        _draft(call_id, value=999.0),
        _draft(call_id, service="frontend"),
        _draft(call_id, window=(1000, 1030)),
    ]
    for draft in bad_drafts:
        with pytest.raises(EvidenceError):
            gateway.register_evidence(draft)


def test_evidence_rejects_invalid_tool_call_status(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    bad = gateway.call(
        run_id="r1", incident_id=incident_id, tool="rank_anomalies", arguments={"top_k": 0}
    )
    assert bad.result.status == "invalid_args"
    draft = EvidenceDraft.model_validate({
        "run_id": "r1",
        "tool_call_id": bad.tool_call_id,
        "field": "error",
        "value": "x",
    })
    with pytest.raises(EvidenceError, match="ok / empty"):
        gateway.register_evidence(draft)


def test_evidence_accepts_empty_call_counts(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    outcome = gateway.call(
        run_id="r1",
        incident_id=incident_id,
        tool="search_logs",
        arguments={"service": "frontend", "window": "observation"},
    )
    assert outcome.result.status == "empty"
    draft = EvidenceDraft.model_validate({
        "run_id": "r1",
        "tool_call_id": outcome.tool_call_id,
        "field": "total_logs_in_window",
        "service": "frontend",
        "window": (1000, 1060),
        "value": 0,
    })
    evidence = gateway.register_evidence(draft)
    assert evidence.value == 0
    assert evidence.service == "frontend"


def test_worker_result_evidence_references_are_checked_per_run(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    outcome_r1 = _call(gateway, incident_id, "r1")
    evidence_r1 = gateway.register_evidence(_draft(outcome_r1.tool_call_id))
    valid = WorkerResult(
        task_id="t1",
        status="completed",
        findings=[Finding(claim="delta_mean 为 6", evidence_ids=[evidence_r1.evidence_id])],
    )
    assert gateway.validate_worker_result("r1", valid) == [evidence_r1]

    outcome_r2 = _call(gateway, incident_id, "r2")
    evidence_r2 = gateway.register_evidence(
        _draft(outcome_r2.tool_call_id, run_id="r2")
    )
    cross = WorkerResult(
        task_id="t1",
        status="completed",
        findings=[Finding(claim="delta_mean 为 6", evidence_ids=[evidence_r2.evidence_id])],
    )
    with pytest.raises(EvidenceError, match="不属于同一 run"):
        gateway.validate_worker_result("r1", cross)
    missing = WorkerResult(
        task_id="t1",
        status="completed",
        findings=[Finding(claim="x", evidence_ids=["e999"])],
    )
    with pytest.raises(EvidenceError, match="未知 evidence_id"):
        gateway.validate_worker_result("r1", missing)


def test_evidence_rank_field_binds_candidate_service_and_both_windows(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    outcome = gateway.call(
        run_id="r1", incident_id=incident_id, tool="rank_anomalies", arguments={"top_k": 3}
    )
    top = outcome.result.data["candidates"][0]
    score = {
        "run_id": "r1",
        "tool_call_id": outcome.tool_call_id,
        "field": "candidates.0.score",
        "value": top["score"],
    }
    evidence = gateway.register_evidence(EvidenceDraft.model_validate(score))
    assert evidence.service == top["service"]
    assert evidence.window == (1000, 1060)
    assert evidence.baseline_window == (700, 1000)

    wrong_service = score.copy()
    wrong_service["service"] = "frontend" if top["service"] != "frontend" else "checkoutservice"
    with pytest.raises(EvidenceError, match="服务"):
        gateway.register_evidence(EvidenceDraft.model_validate(wrong_service))


def test_evidence_compare_fields_bind_their_own_windows(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    outcome = _call(gateway, incident_id)
    row = outcome.result.data["metrics"][0]

    normal_mean = {
        "run_id": "r1",
        "tool_call_id": outcome.tool_call_id,
        "field": "metrics.0.normal.mean",
        "value": row["normal"]["mean"],
    }
    normal = gateway.register_evidence(EvidenceDraft.model_validate(normal_mean))
    assert normal.window == (700, 1000)
    assert normal.baseline_window is None

    target = gateway.register_evidence(EvidenceDraft.model_validate({
        "run_id": "r1",
        "tool_call_id": outcome.tool_call_id,
        "field": "metrics.0.target.mean",
        "value": row["target"]["mean"],
    }))
    assert target.window == (1000, 1060)

    wrong_window = normal_mean.copy()
    wrong_window["window"] = (1000, 1060)
    with pytest.raises(EvidenceError, match="时间窗"):
        gateway.register_evidence(EvidenceDraft.model_validate(wrong_window))


@pytest.fixture
def trace_gateway(tmp_path, write_raw_dataset):
    """每条用例独立回放同一个只有一段调用的 trace。"""
    traces = pd.DataFrame([{
        "traceID": "t1", "spanID": "s1", "parentSpanID": None,
        "serviceName": "checkoutservice", "methodName": "m", "operationName": "op",
        "startTime": 1000_000_000, "duration": 2_000_000, "statusCode": 0,
    }])
    raw_dir = tmp_path / "raw_trace"
    write_raw_dataset(raw_dir, [{"case_id": "case_trace", "traces": traces}])
    replay = Replay(raw_dir, limit=1)
    return ToolGateway(replay), replay.incident_ids()[0]


def test_evidence_trace_fields_bind_group_service_and_ms_unit(trace_gateway) -> None:
    gateway, incident_id = trace_gateway
    outcome = gateway.call(
        run_id="r1", incident_id=incident_id, tool="find_slow_traces",
        arguments={"service": "checkoutservice", "window": "observation"},
    )
    p90 = outcome.result.data["groups"][0]["duration"]["p90_ms"]
    duration = {
        "run_id": "r1",
        "tool_call_id": outcome.tool_call_id,
        "field": "groups.0.duration.p90_ms",
        "value": p90,
        "unit": "ms",
    }
    evidence = gateway.register_evidence(EvidenceDraft.model_validate(duration))
    assert evidence.service == "checkoutservice"
    assert evidence.window == (1000, 1060)
    assert evidence.unit == "ms"
    assert evidence.sample_count == 1
    assert evidence.supports_diagnosis is True

    wrong_unit = duration.copy()
    wrong_unit["unit"] = "s"
    with pytest.raises(EvidenceError, match="单位"):
        gateway.register_evidence(EvidenceDraft.model_validate(wrong_unit))


def test_evidence_rejects_unsupported_fields_and_unknown_unit(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    outcome = _call(gateway, incident_id)
    for field in ("baseline_window.start_s", "requested_metrics", "metrics.0.target"):
        with pytest.raises(EvidenceError, match="字段约定"):
            gateway.register_observation(
                run_id="r1", tool_call_id=outcome.tool_call_id, field=field
            )
    base = {
        "run_id": "r1",
        "tool_call_id": outcome.tool_call_id,
        "field": "metrics.0.target.mean",
        "value": outcome.result.data["metrics"][0]["target"]["mean"],
    }
    with pytest.raises(EvidenceError, match="单位"):
        gateway.register_evidence(EvidenceDraft.model_validate({**base, "unit": "s"}))
    with pytest.raises(EvidenceError, match="样本数"):
        gateway.register_evidence(EvidenceDraft.model_validate({**base, "sample_count": 99}))


def test_register_observation_derives_fields_and_dedups(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    outcome = _call(gateway, incident_id)
    first = gateway.evidence.register_observation(
        run_id="r1", tool_call_id=outcome.tool_call_id, field="metrics.0.target.mean"
    )
    second = gateway.evidence.register_observation(
        run_id="r1", tool_call_id=outcome.tool_call_id, field="metrics.0.target.mean"
    )
    assert first == second
    assert first.evidence_id == "e1"
    other = gateway.evidence.register_observation(
        run_id="r1", tool_call_id=outcome.tool_call_id, field="metrics.0.target.n"
    )
    assert other.evidence_id == "e2"
    with pytest.raises(EvidenceError, match="同一 run"):
        gateway.evidence.register_observation(
            run_id="r2", tool_call_id=outcome.tool_call_id, field="metrics.0.target.mean"
        )


def test_snapshots_are_independent_from_returned_objects(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    arguments = {"service": "checkoutservice", "metrics": ["cpu"], "window": "observation"}
    outcome = gateway.call(
        run_id="r1", incident_id=incident_id, tool="compare_metrics", arguments=arguments
    )
    evidence = gateway.evidence.register_observation(
        run_id="r1", tool_call_id=outcome.tool_call_id, field="metrics.0.target.mean"
    )
    original_value = evidence.value
    original_mean = outcome.result.data["metrics"][0]["target"]["mean"]

    outcome.result.data["metrics"][0]["target"]["mean"] = 999.0
    arguments["metrics"].append("changed_after_call")

    call = gateway.evidence.get_call(outcome.tool_call_id)
    assert call.result["data"]["metrics"][0]["target"]["mean"] == original_mean
    assert call.arguments["metrics"] == ["cpu"]
    assert gateway.evidence.get(evidence.evidence_id).value == original_value

    forged = EvidenceDraft.model_validate({
        "run_id": "r1",
        "tool_call_id": outcome.tool_call_id,
        "field": "metrics.0.target.mean",
        "value": 999.0,
    })
    with pytest.raises(EvidenceError, match="不一致"):
        gateway.register_evidence(forged)
    with pytest.raises(ValidationError):
        evidence.value = 999.0  # type: ignore[misc]


def test_evidence_support_classification_for_context_and_observations(gateway_env) -> None:
    gateway, incident_id = gateway_env()

    def supports(call_id: str, field: str) -> bool:
        evidence = gateway.register_observation(
            run_id="r1", tool_call_id=call_id, field=field
        )
        return evidence.supports_diagnosis

    rank = gateway.call(
        run_id="r1", incident_id=incident_id, tool="rank_anomalies", arguments={"top_k": 3}
    )
    assert supports(rank.tool_call_id, "candidates.0.score") is True
    assert supports(rank.tool_call_id, "candidates.0.service") is False
    assert supports(rank.tool_call_id, "candidates.0.driver.normal_mean") is False
    assert supports(rank.tool_call_id, "candidates.0.driver.normal_n") is False
    assert supports(rank.tool_call_id, "candidates.0.driver.observation_mean") is True
    assert supports(rank.tool_call_id, "candidates.0.driver.observation_n") is False
    assert supports(rank.tool_call_id, "candidates.0.driver.metric") is False

    compared = _call(gateway, incident_id)
    assert supports(compared.tool_call_id, "metrics.0.normal.mean") is False
    assert supports(compared.tool_call_id, "metrics.0.target.mean") is True
    assert supports(compared.tool_call_id, "metrics.0.change.delta_mean") is True
    assert supports(compared.tool_call_id, "metrics.0.target.n") is False

    logs = gateway.call(
        run_id="r1", incident_id=incident_id, tool="search_logs",
        arguments={"service": "checkoutservice", "window": "observation"},
    )
    assert supports(logs.tool_call_id, "total_logs_in_window") is False
    assert supports(logs.tool_call_id, "total_matches") is True
    assert supports(logs.tool_call_id, "limit") is False
    assert supports(logs.tool_call_id, "rows.0.message") is True

    empty_logs = gateway.call(
        run_id="r1", incident_id=incident_id, tool="search_logs",
        arguments={"service": "checkoutservice", "window": "observation", "keywords": ["nohit"]},
    )
    assert empty_logs.result.status == "empty"
    assert supports(empty_logs.tool_call_id, "total_matches") is False

    listed = gateway.call(
        run_id="r1", incident_id=incident_id, tool="list_services", arguments={}
    )
    assert supports(listed.tool_call_id, "service_count") is False
    assert supports(listed.tool_call_id, "services.0.service") is False


def test_evidence_rejects_non_canonical_index(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    outcome = gateway.call(
        run_id="r1", incident_id=incident_id, tool="rank_anomalies", arguments={"top_k": 3}
    )
    with pytest.raises(EvidenceError, match="字段路径不存在"):
        gateway.register_observation(
            run_id="r1", tool_call_id=outcome.tool_call_id, field="candidates.00.score"
        )


def test_trace_detail_full_chain_and_absent_focus_bindings(trace_gateway) -> None:
    gateway, incident_id = trace_gateway
    outcome = gateway.call(
        run_id="r1", incident_id=incident_id, tool="get_trace_detail",
        arguments={"trace_id": "t1", "service": "absent"},
    )
    assert outcome.result.status == "ok"
    assert outcome.result.data["focus_service"]["span_count"] == 0

    def register(field: str):
        return gateway.register_observation(
            run_id="r1", tool_call_id=outcome.tool_call_id, field=field
        )

    whole = register("span_count")
    assert whole.service is None
    assert whole.supports_diagnosis is False
    focus_count = register("focus_service.span_count")
    assert focus_count.service is None
    assert focus_count.supports_diagnosis is False
    focus_name = register("focus_service.service")
    assert focus_name.service is None
    row_duration = register("services.0.duration.p90_ms")
    assert row_duration.service == "checkoutservice"
    assert row_duration.supports_diagnosis is True
    span_duration = register("spans.0.duration_us")
    assert span_duration.service == "checkoutservice"
    assert span_duration.supports_diagnosis is True
