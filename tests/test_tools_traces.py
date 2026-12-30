from pathlib import Path

import pandas as pd

from ops_rca.replay import Replay
from ops_rca.tools.common import MAX_RESULT_TOKENS, IncidentContext
from ops_rca.tools.traces import (
    estimate_self_time_us,
    find_slow_traces,
    get_trace_detail,
)


def _span(
    trace_id: str, span_id: str, service: str, start_s: float, duration_s: float,
    *, parent: str | None = None, operation: str = "op", method: str = "m",
    status: int = 0,
) -> dict:
    return {
        "traceID": trace_id,
        "spanID": span_id,
        "parentSpanID": parent,
        "serviceName": service,
        "methodName": method,
        "operationName": operation,
        "startTime": int(round(start_s * 1_000_000)),
        "duration": int(round(duration_s * 1_000_000)),
        "statusCode": status,
    }


def _trace_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _context(tmp_path: Path, write_raw_dataset) -> IncidentContext:
    rows = [
        # normal window [700, 1000)
        _span("t_normal", "n_root", "frontendservice", 900, 2, operation="frontend"),
        _span("t_normal", "n_checkout", "checkoutservice", 900.5, 0.5, parent="n_root",
              operation="hipstershop.CheckoutService/PlaceOrder"),
        # observation window [1000, 1060)
        _span("t1", "s_root", "frontendservice", 1000, 5, operation="frontend"),
        _span("t1", "s_checkout", "checkoutservice", 1001, 3, parent="s_root",
              operation="hipstershop.CheckoutService/PlaceOrder"),
        _span("t1", "s_getcart", "checkoutservice", 1001.3, 0.5, parent="s_checkout",
              operation="hipstershop.CartService/GetCart"),
        # starts inside but ends after window end -> invisible
        _span("t2", "s_outside", "frontendservice", 1058, 5, operation="frontend"),
        # starts before observation -> invisible in observation
        _span("t3", "s_early", "frontendservice", 999, 2, operation="frontend"),
        # observation, but orphan child -> incomplete
        _span("t4", "s_root4", "frontendservice", 1020, 2, operation="frontend"),
        _span("t4", "s_orphan", "checkoutservice", 1020.5, 1, parent="missing-span",
              operation="op_orphan"),
        # at/after visible horizon
        _span("t5", "s_after", "frontendservice", 1060, 1, operation="frontend"),
    ]
    raw_dir = tmp_path / "raw"
    write_raw_dataset(raw_dir, [{
        "case_id": "re2ob_checkoutservice_cpu_1",
        "root_cause_service": "checkoutservice",
        "fault": "cpu",
        "traces": _trace_frame(rows),
    }])
    replay = Replay(raw_dir, limit=1)
    return IncidentContext(replay=replay, incident_id=replay.incident_ids()[0])


def test_estimate_self_time_uses_union_of_direct_children() -> None:
    assert estimate_self_time_us(0, 100, [(10, 60), (40, 80)]) == 30
    assert estimate_self_time_us(0, 100, []) == 100
    assert estimate_self_time_us(100, 50, [(0, 200)]) == 0
    assert estimate_self_time_us(0, 100, [(200, 300)]) == 100


def test_find_slow_traces_filters_fully_contained_spans(tmp_path, write_raw_dataset) -> None:
    ctx = _context(tmp_path, write_raw_dataset)
    result = find_slow_traces(ctx, service="frontend", window="observation", limit=2)
    assert result.status == "ok"
    group = result.data["groups"][0]
    assert group["service"] == "frontend"
    assert group["operation"] == "frontend"
    assert group["duration"]["count"] == 2
    assert group["duration"]["max_ms"] == 5000.0
    assert [item["trace_id"] for item in group["slow_traces"]] == ["t1", "t4"]
    assert group["normal"]["count"] == 1
    assert group["normal"]["p50_ms"] == 2000.0


def test_find_slow_traces_alias_and_operation_filter(tmp_path, write_raw_dataset) -> None:
    ctx = _context(tmp_path, write_raw_dataset)
    aliased = find_slow_traces(ctx, service="frontend", operation="frontend", window="observation")
    assert aliased.status == "ok"
    assert {group["operation"] for group in aliased.data["groups"]} == {"frontend"}

    checkout = find_slow_traces(
        ctx, service="checkoutservice", operation="PlaceOrder", window="observation"
    )
    assert checkout.status == "ok"
    assert len(checkout.data["groups"]) == 1
    group = checkout.data["groups"][0]
    assert group["operation"] == "hipstershop.CheckoutService/PlaceOrder"
    assert group["slow_traces"][0]["trace_id"] == "t1"


def test_find_slow_traces_groups_operation_within_each_service(tmp_path, write_raw_dataset) -> None:
    rows = [
        _span("t_a", "s_a", "service_a", 800, 0.010, operation="GetProduct"),
        _span("t_b", "s_b", "service_b", 800, 0.020, operation="GetProduct"),
        _span("t_a", "s_a_obs", "service_a", 1000, 0.010, operation="GetProduct"),
        _span("t_b", "s_b_obs", "service_b", 1000, 0.100, operation="GetProduct"),
    ]
    raw_dir = tmp_path / "raw_shared"
    write_raw_dataset(raw_dir, [{
        "case_id": "case_shared",
        "traces": _trace_frame(rows),
    }])
    replay = Replay(raw_dir, limit=1)
    ctx = IncidentContext(replay=replay, incident_id=replay.incident_ids()[0])
    result = find_slow_traces(ctx, window="observation")
    assert result.status == "ok"
    groups = {(group["service"], group["operation"]): group for group in result.data["groups"]}
    assert set(groups) == {("service_a", "GetProduct"), ("service_b", "GetProduct")}
    assert groups[("service_a", "GetProduct")]["duration"]["max_ms"] == 10.0
    assert groups[("service_b", "GetProduct")]["duration"]["max_ms"] == 100.0
    assert groups[("service_a", "GetProduct")]["normal"]["max_ms"] == 10.0
    assert groups[("service_b", "GetProduct")]["normal"]["max_ms"] == 20.0


def test_get_trace_detail_missing_and_future_share_visibility_message(
    tmp_path, write_raw_dataset
) -> None:
    ctx = _context(tmp_path, write_raw_dataset)
    missing = get_trace_detail(ctx, "no-such-trace")
    future = get_trace_detail(ctx, "t5")
    assert missing.status == "empty"
    assert future.status == "empty"
    assert missing.warnings == future.warnings
    assert missing.warnings == ["trace_id 在当前可见窗口内不可见（不存在或尚未发生）"]


def test_zero_duration_span_at_window_end_is_excluded(tmp_path, write_raw_dataset) -> None:
    rows = [
        _span("t_inside", "s_inside", "checkoutservice", 1059, 0),
        _span("t_border", "s_border", "checkoutservice", 1060, 0),
    ]
    raw_dir = tmp_path / "raw_border"
    write_raw_dataset(raw_dir, [{
        "case_id": "case_border",
        "traces": _trace_frame(rows),
    }])
    replay = Replay(raw_dir, limit=1)
    ctx = IncidentContext(replay=replay, incident_id=replay.incident_ids()[0])
    assert get_trace_detail(ctx, "t_inside", window="observation").status == "ok"
    assert get_trace_detail(ctx, "t_border", window="observation").status == "empty"
    listed = find_slow_traces(ctx, service="checkoutservice", window="observation")
    trace_ids = [
        item["trace_id"]
        for group in listed.data["groups"]
        for item in group["slow_traces"]
    ]
    assert trace_ids == ["t_inside"]


def test_find_slow_traces_clamps_and_validates(tmp_path, write_raw_dataset) -> None:
    ctx = _context(tmp_path, write_raw_dataset)
    clamped = find_slow_traces(ctx, service="frontend", window="observation", limit=99)
    assert clamped.data["sampling"]["limit_per_group"] == 20
    assert clamped.truncated is True
    assert find_slow_traces(ctx, window="bad").status == "invalid_args"
    assert find_slow_traces(ctx, limit=0).status == "invalid_args"
    assert find_slow_traces(ctx, service="").status == "invalid_args"


def test_traces_tools_reject_long_inputs_within_budget(tmp_path, write_raw_dataset) -> None:
    ctx = _context(tmp_path, write_raw_dataset)
    calls = [
        lambda: find_slow_traces(ctx, service="s" * 9000),
        lambda: find_slow_traces(ctx, operation="o" * 9000),
        lambda: find_slow_traces(ctx, window="w" * 9000),
        lambda: get_trace_detail(ctx, "t" * 9000),
        lambda: get_trace_detail(ctx, "t1", service="s" * 9000),
        lambda: get_trace_detail(ctx, "t1", window="w" * 9000),
    ]
    for call in calls:
        result = call()
        assert result.status == "invalid_args"
        assert result.to_dict()["meta"]["token_estimate"] <= MAX_RESULT_TOKENS


def test_get_trace_detail_tree_and_self_time(tmp_path, write_raw_dataset) -> None:
    ctx = _context(tmp_path, write_raw_dataset)
    result = get_trace_detail(ctx, "t1", service="checkoutservice")
    assert result.status == "ok"
    assert result.data["incomplete"] is False
    assert result.data["root_count"] == 1
    assert result.data["span_count"] == 3
    spans = {span["span_id"]: span for span in result.data["spans"]}
    assert spans["s_root"]["self_time_us"] == 2_000_000
    assert spans["s_checkout"]["self_time_us"] == 2_500_000
    assert spans["s_getcart"]["self_time_us"] == 500_000
    assert spans["s_checkout"]["service_name"] == "checkoutservice"
    assert result.data["focus_service"]["span_count"] == 2
    assert result.data["focus_service"]["self_time_total_us"] == 3_000_000


def test_get_trace_detail_marks_missing_parent(tmp_path, write_raw_dataset) -> None:
    ctx = _context(tmp_path, write_raw_dataset)
    result = get_trace_detail(ctx, "t4", window="observation")
    assert result.status == "ok"
    assert result.data["incomplete"] is True
    orphan = next(span for span in result.data["spans"] if span["span_id"] == "s_orphan")
    assert orphan["missing_parent"] is True
    assert any("不完整" in warning for warning in result.warnings)


def test_get_trace_detail_window_visibility_and_empty(tmp_path, write_raw_dataset) -> None:
    ctx = _context(tmp_path, write_raw_dataset)
    assert get_trace_detail(ctx, "t2", window="observation").status == "empty"
    assert get_trace_detail(ctx, "t3", window="observation").status == "empty"
    assert get_trace_detail(ctx, "t5").status == "empty"
    assert get_trace_detail(ctx, "no-such-trace").status == "empty"
    assert get_trace_detail(ctx, "").status == "invalid_args"
    assert get_trace_detail(ctx, "t1", window="bad").status == "invalid_args"


def test_same_trace_id_in_two_cases_does_not_mix(tmp_path, write_raw_dataset) -> None:
    raw_dir = tmp_path / "raw_dup"
    write_raw_dataset(raw_dir, [
        {
            "case_id": "case_a",
            "root_cause_service": "checkoutservice",
            "fault": "cpu",
            "traces": _trace_frame([_span("dup", "span_a", "checkoutservice", 1001, 1)]),
        },
        {
            "case_id": "case_b",
            "root_cause_service": "checkoutservice",
            "fault": "cpu",
            "traces": _trace_frame([_span("dup", "span_b", "checkoutservice", 1001, 2)]),
        },
    ])
    replay = Replay(raw_dir, limit=2)
    contexts = {}
    for incident_id in replay.incident_ids():
        labels = replay.labels(incident_id)
        contexts[labels.case_id] = IncidentContext(replay=replay, incident_id=incident_id)
    detail_a = get_trace_detail(contexts["case_a"], "dup")
    detail_b = get_trace_detail(contexts["case_b"], "dup")
    assert [span["span_id"] for span in detail_a.data["spans"]] == ["span_a"]
    assert [span["span_id"] for span in detail_b.data["spans"]] == ["span_b"]
