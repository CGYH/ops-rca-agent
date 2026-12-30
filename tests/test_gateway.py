"""M2.1 ToolGateway 测试：统一入口、参数长度、A 口径配置与预算。"""

from __future__ import annotations

import pandas as pd
import pytest

from ops_rca.tools.common import MAX_RESULT_TOKENS


def test_gateway_dispatches_tools_and_returns_tool_call_id(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    calls = [
        ("list_services", {}),
        ("rank_anomalies", {"top_k": 2}),
        ("compare_metrics", {"service": "checkoutservice", "metrics": ["cpu"], "window": "observation"}),
        ("search_logs", {"service": "checkoutservice", "window": "observation"}),
    ]
    call_ids = []
    for tool, arguments in calls:
        outcome = gateway.call(
            run_id="r1", incident_id=incident_id, tool=tool, arguments=arguments
        )
        assert outcome.result.status == "ok", (tool, outcome.result.to_dict())
        assert outcome.result.to_dict()["meta"]["token_estimate"] <= MAX_RESULT_TOKENS
        call_ids.append(outcome.tool_call_id)
    assert call_ids == ["c1", "c2", "c3", "c4"]

    empty_outcome = gateway.call(
        run_id="r1",
        incident_id=incident_id,
        tool="search_logs",
        arguments={"service": "frontend", "window": "observation"},
    )
    assert empty_outcome.result.status == "empty"
    assert empty_outcome.result.to_dict()["meta"]["token_estimate"] <= MAX_RESULT_TOKENS


def test_gateway_rejects_unknown_tool_and_bad_arguments(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    unknown = gateway.call(
        run_id="r1", incident_id=incident_id, tool="drop_database", arguments={}
    )
    assert unknown.result.status == "invalid_args"
    assert unknown.result.data["error"] == "未知工具"

    bad_type = gateway.call(
        run_id="r1", incident_id=incident_id, tool="rank_anomalies", arguments={"top_k": "3"}
    )
    assert bad_type.result.status == "invalid_args"
    extra = gateway.call(
        run_id="r1", incident_id=incident_id, tool="list_services", arguments={"verbose": True}
    )
    assert extra.result.status == "invalid_args"
    not_object = gateway.call(
        run_id="r1", incident_id=incident_id, tool="list_services",
        arguments=["bad"],  # type: ignore[arg-type]
    )
    assert not_object.result.status == "invalid_args"
    assert not_object.result.data["error"] == "arguments 必须是对象"
    missing_incident = gateway.call(
        run_id="r1", incident_id="inc-missing", tool="list_services"
    )
    assert missing_incident.result.status == "invalid_args"
    assert missing_incident.result.data["error"] == "未知 incident_id"
    bad_run_id = gateway.call(
        run_id="", incident_id=incident_id, tool="list_services"
    )
    assert bad_run_id.result.status == "invalid_args"
    assert bad_run_id.result.data["error"].startswith("run_id")
    bad_incident_id = gateway.call(
        run_id="r1", incident_id="i" * 65, tool="list_services"
    )
    assert bad_incident_id.result.status == "invalid_args"
    assert bad_incident_id.result.data["error"].startswith("incident_id")


@pytest.mark.parametrize(("tool", "arguments"), [
    ("compare_metrics", {"service": "s" * 9000, "metrics": ["cpu"]}),
    ("compare_metrics", {"service": "checkoutservice", "metrics": ["m" * 9000]}),
    ("compare_metrics", {"service": "checkoutservice", "metrics": ["cpu"], "window": "w" * 9000}),
    ("find_slow_traces", {"service": "s" * 9000}),
    ("find_slow_traces", {"operation": "o" * 9000}),
    ("find_slow_traces", {"window": "w" * 9000}),
    ("get_trace_detail", {"trace_id": "t" * 9000}),
    ("get_trace_detail", {"trace_id": "t1", "window": "w" * 9000}),
    ("search_logs", {"service": "s" * 9000}),
    ("search_logs", {"keywords": "k" * 9000}),
    ("search_logs", {"window": "w" * 9000}),
])
def test_gateway_oversized_args_are_invalid_and_bounded(gateway_env, tool, arguments) -> None:
    gateway, incident_id = gateway_env()
    outcome = gateway.call(
        run_id="r1", incident_id=incident_id, tool=tool, arguments=arguments
    )
    result = outcome.result
    assert result.status == "invalid_args"
    payload = result.to_dict()
    assert payload["meta"]["token_estimate"] <= MAX_RESULT_TOKENS
    assert len(str(result.data.get("error", ""))) < 600


def test_gateway_rank_variant_is_server_side_config(gateway_env) -> None:
    metrics = pd.DataFrame({
        "time": [700, 800, 900, 1000, 1010, 1020],
        "noise_mem": [0.1, 0.1, 0.1, 0.2, 0.2, 0.2],
        "checkoutservice_cpu": [1.0, 2.0, 3.0, 7.0, 8.0, 9.0],
    })
    gateway_a0, incident_a0 = gateway_env(metrics=metrics, rank_variant="a0")
    gateway_a1, incident_a1 = gateway_env(metrics=metrics, rank_variant="a1")
    a0 = gateway_a0.call(
        run_id="r1", incident_id=incident_a0, tool="rank_anomalies", arguments={"top_k": 1}
    )
    a1 = gateway_a1.call(
        run_id="r1", incident_id=incident_a1, tool="rank_anomalies", arguments={"top_k": 1}
    )
    assert a0.result.data["candidates"][0]["service"] == "noise"
    assert a1.result.data["candidates"][0]["service"] == "checkoutservice"
    assert a0.result.data["rank_variant"] == "a0"
    assert a1.result.data["rank_variant"] == "a1"

    rejected = gateway_a0.call(
        run_id="r1", incident_id=incident_a0, tool="rank_anomalies",
        arguments={"rank_variant": "a1"},
    )
    assert rejected.result.status == "invalid_args"
    with pytest.raises(ValueError):
        gateway_env(rank_variant="a2")
