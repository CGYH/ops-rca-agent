"""M1.3 调用链只读工具：find_slow_traces / get_trace_detail。"""

from __future__ import annotations

from typing import Any, Iterable

import pandas as pd

from ops_rca.limits import MAX_OPERATION_CHARS, MAX_SERVICE_CHARS, MAX_TRACE_ID_CHARS
from ops_rca.replay import TRACE_SERVICE_ALIASES, TimeWindow, parse_window, visible_spans
from ops_rca.tools.common import (
    MAX_RESULT_TOKENS,
    IncidentContext,
    ToolResult,
    empty,
    invalid_args,
    number_or_none,
    ok,
    window_payload,
)

DEFAULT_TRACE_LIMIT = 5
MAX_TRACE_LIMIT = 20
MAX_GROUPS = 5
MAX_DETAIL_SPANS = 60
SAMPLING_STRATEGY = (
    "按服务/操作联合分组，取窗口内完整 span；每组按 duration_us 降序、"
    "每个 trace_id 只取一次，最多 limit 条"
)


def _canonical_service(service: str) -> str:
    return TRACE_SERVICE_ALIASES.get(service, service)


def _status_code(value: Any) -> int | None:
    if pd.isna(value):
        return None
    return int(value)


def _duration_stats(durations_us: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(durations_us, errors="coerce").dropna()
    if len(numeric) == 0:
        return {"count": 0, "p50_ms": None, "p90_ms": None, "max_ms": None}
    duration_ms = numeric / 1000.0
    return {
        "count": int(len(duration_ms)),
        "p50_ms": number_or_none(duration_ms.quantile(0.5)),
        "p90_ms": number_or_none(duration_ms.quantile(0.9)),
        "max_ms": number_or_none(duration_ms.max()),
    }


def _filter_operation(frame: pd.DataFrame, operation: str | None) -> pd.DataFrame:
    if not operation:
        return frame
    op = frame["operation_name"].astype(str)
    method = frame["method_name"].astype(str)
    mask = op.str.contains(operation, case=False, regex=False, na=False) | (
        method.str.lower() == operation.lower()
    )
    return frame.loc[mask]


def _selected_spans(
    traces: pd.DataFrame,
    window: TimeWindow,
    service: str | None,
    operation: str | None,
) -> pd.DataFrame:
    selected = visible_spans(traces, window)
    if service:
        target_service = _canonical_service(service)
        selected = selected[
            selected["service_name"].astype(str).map(_canonical_service) == target_service
        ]
    return _filter_operation(selected, operation)


def _slow_trace_items(group: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    ordered = group.sort_values(
        ["duration_us", "trace_id"], ascending=[False, True], kind="mergesort"
    )
    seen: set[str] = set()
    items: list[dict[str, Any]] = []
    for row in ordered.itertuples(index=False):
        trace_id = str(row.trace_id)
        if trace_id in seen:
            continue
        seen.add(trace_id)
        items.append({
            "trace_id": trace_id,
            "span_id": str(row.span_id),
            "duration_ms": float(row.duration_us) / 1000.0,
            "start_time_us": int(row.start_time_us),
            "status_code": _status_code(row.status_code),
        })
        if len(items) >= limit:
            break
    return items


def find_slow_traces(
    ctx: IncidentContext,
    service: str | None = None,
    operation: str | None = None,
    window: str = "observation",
    limit: int = DEFAULT_TRACE_LIMIT,
) -> ToolResult:
    """按服务/操作分组看 span 耗时分布，并列出每组最慢的完整请求 trace_id。"""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        return invalid_args("limit 必须是 >=1 的整数")
    for name, value, max_chars in (
        ("service", service, MAX_SERVICE_CHARS),
        ("operation", operation, MAX_OPERATION_CHARS),
    ):
        if value is not None and (
            not isinstance(value, str) or not value or len(value) > max_chars
        ):
            return invalid_args(f"{name} 必须是不超过 {max_chars} 字符的非空字符串或 null")
    warnings: list[str] = []
    effective_limit = limit
    truncated = False
    if limit > MAX_TRACE_LIMIT:
        effective_limit = MAX_TRACE_LIMIT
        truncated = True
        warnings.append(f"limit 超过上限 {MAX_TRACE_LIMIT}，已截断为 {MAX_TRACE_LIMIT}")
    try:
        windows = ctx.windows()
        traces = ctx.replay.traces(ctx.incident_id)
    except KeyError as exc:
        return invalid_args(str(exc))
    try:
        target_window = parse_window(windows, window)
    except ValueError as exc:
        return invalid_args(str(exc))

    selected = _selected_spans(traces, target_window, service, operation)
    normal_selected = _selected_spans(traces, windows["normal"], service, operation)
    base_data: dict[str, Any] = {
        "window": window_payload(target_window),
        "baseline_window": window_payload(windows["normal"]),
        "service": service,
        "operation": operation,
        "groups": [],
        "groups_total": 0,
        "groups_returned": 0,
        "sampling": {
            "strategy": SAMPLING_STRATEGY,
            "limit_per_group": effective_limit,
            "max_groups": MAX_GROUPS,
        },
    }
    if len(selected) == 0:
        return empty(base_data, warnings=warnings + ["窗口内没有符合条件的完整 span"])

    selected = selected.assign(
        canonical_service=selected["service_name"].astype(str).map(_canonical_service),
        operation_key=selected["operation_name"].fillna(selected["method_name"]).fillna("unknown").astype(str),
    )
    normal_selected = normal_selected.assign(
        canonical_service=normal_selected["service_name"].astype(str).map(_canonical_service),
        operation_key=normal_selected["operation_name"].fillna(normal_selected["method_name"]).fillna("unknown").astype(str),
    )
    grouped = sorted(
        selected.groupby(["canonical_service", "operation_key"], sort=True),
        key=lambda item: (-len(item[1]), item[0]),
    )
    groups = []
    for (service_name, operation_key), group in grouped[:MAX_GROUPS]:
        normal_group = normal_selected[
            (normal_selected["canonical_service"] == service_name)
            & (normal_selected["operation_key"] == operation_key)
        ]
        groups.append({
            "service": service_name,
            "operation": operation_key,
            "duration": _duration_stats(group["duration_us"]),
            "normal": _duration_stats(normal_group["duration_us"]),
            "slow_traces": _slow_trace_items(group, effective_limit),
        })
    base_data["groups"] = groups
    base_data["groups_total"] = len(grouped)
    base_data["groups_returned"] = len(groups)
    groups_cut = len(grouped) > MAX_GROUPS
    span_list_cut = any(
        group["duration"]["count"] > len(group["slow_traces"]) for group in groups
    )
    result = ok(base_data, warnings=warnings, truncated=truncated or groups_cut or span_list_cut)
    return _trim_find_to_budget(result)


def _trim_find_to_budget(result: ToolResult) -> ToolResult:
    data = dict(result.data)
    groups = [dict(group, slow_traces=list(group["slow_traces"])) for group in data.get("groups", [])]
    data["groups"] = groups
    if result.to_dict()["meta"]["token_estimate"] <= MAX_RESULT_TOKENS:
        return result
    warnings = result.warnings + ["结果超过 token 预算，slow_traces 已进一步截断"]
    while any(group["slow_traces"] for group in groups):
        if result.to_dict()["meta"]["token_estimate"] <= MAX_RESULT_TOKENS:
            break
        for group in groups:
            if group["slow_traces"]:
                group["slow_traces"] = group["slow_traces"][:-1]
        result = ok(data, warnings=warnings, truncated=True)
    return result


def estimate_self_time_us(
    parent_start_us: int,
    duration_us: int,
    child_intervals_us: Iterable[tuple[int, int]],
) -> int:
    """父 span 自身耗时 = 父时长 − 直接子 span 在父范围内的区间并集长度。"""
    parent_end_us = parent_start_us + duration_us
    clipped: list[tuple[int, int]] = []
    for child_start_us, child_end_us in child_intervals_us:
        start_us = max(parent_start_us, child_start_us)
        end_us = min(parent_end_us, child_end_us)
        if end_us > start_us:
            clipped.append((start_us, end_us))
    if not clipped:
        return duration_us
    clipped.sort()
    union_us = 0
    current_start, current_end = clipped[0]
    for start_us, end_us in clipped[1:]:
        if start_us > current_end:
            union_us += current_end - current_start
            current_start, current_end = start_us, end_us
        else:
            current_end = max(current_end, end_us)
    union_us += current_end - current_start
    return max(duration_us - union_us, 0)


def _empty_detail_data(trace_id: str, window: TimeWindow) -> dict[str, Any]:
    return {
        "trace_id": trace_id,
        "window": window_payload(window),
        "incomplete": True,
        "root_count": 0,
        "span_count": 0,
        "span_count_returned": 0,
        "services": [],
        "focus_service": None,
        "spans": [],
        "limits": {"max_spans": MAX_DETAIL_SPANS},
    }


def _build_span_rows(visible: pd.DataFrame) -> list[dict[str, Any]]:
    span_ids = set(visible["span_id"].astype(str))
    spans: list[dict[str, Any]] = []
    child_intervals: dict[str, list[tuple[int, int]]] = {}
    for row in visible.itertuples(index=False):
        span_id = str(row.span_id)
        parent = None if pd.isna(row.parent_span_id) else str(row.parent_span_id)
        start_us = int(row.start_time_us)
        duration_us = int(row.duration_us)
        spans.append({
            "span_id": span_id,
            "parent_span_id": parent,
            "service_name": _canonical_service(str(row.service_name)),
            "method_name": None if pd.isna(row.method_name) else str(row.method_name),
            "operation_name": None if pd.isna(row.operation_name) else str(row.operation_name),
            "start_time_us": start_us,
            "duration_us": duration_us,
            "status_code": _status_code(row.status_code),
            "missing_parent": parent is not None and parent not in span_ids,
        })
        if parent is not None:
            child_intervals.setdefault(parent, []).append((start_us, start_us + duration_us))
    return [{**span, **{"self_time_us": estimate_self_time_us(
        span["start_time_us"], span["duration_us"],
        child_intervals.get(span["span_id"], []),
    )}} for span in spans]


def _service_summaries(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for span in spans:
        grouped.setdefault(span["service_name"], []).append(span)
    summaries = []
    for name, service_spans in sorted(grouped.items()):
        durations = pd.Series([span["duration_us"] for span in service_spans], dtype="float64")
        summaries.append({
            "service": name,
            "span_count": len(service_spans),
            "self_time_total_us": sum(int(span["self_time_us"]) for span in service_spans),
            "duration": _duration_stats(durations),
        })
    return summaries


def _trim_detail_to_budget(result: ToolResult) -> ToolResult:
    data = dict(result.data)
    spans = list(data.get("spans", []))
    if result.to_dict()["meta"]["token_estimate"] <= MAX_RESULT_TOKENS:
        return result
    warnings = result.warnings + ["结果超过 token 预算，spans 已进一步截断"]
    while spans and result.to_dict()["meta"]["token_estimate"] > MAX_RESULT_TOKENS:
        spans = spans[: len(spans) // 2]
        data["spans"] = spans
        data["span_count_returned"] = len(spans)
        result = ok(data, warnings=warnings, truncated=True)
    return result


def get_trace_detail(
    ctx: IncidentContext,
    trace_id: str,
    service: str | None = None,
    window: str | None = None,
) -> ToolResult:
    """取一条 trace 的可见 span 树、自身耗时估计和关注服务汇总。"""
    if not isinstance(trace_id, str) or not trace_id or len(trace_id) > MAX_TRACE_ID_CHARS:
        return invalid_args(f"trace_id 必须是不超过 {MAX_TRACE_ID_CHARS} 字符的非空字符串")
    if service is not None and (
        not isinstance(service, str) or not service or len(service) > MAX_SERVICE_CHARS
    ):
        return invalid_args(f"service 必须是不超过 {MAX_SERVICE_CHARS} 字符的非空字符串或 null")
    if window is not None and (not isinstance(window, str) or not window):
        return invalid_args("window 必须是非空字符串或 null")
    try:
        windows = ctx.windows()
        traces = ctx.replay.traces(ctx.incident_id)
    except KeyError as exc:
        return invalid_args(str(exc))
    try:
        if window is None:
            target_window = TimeWindow(
                "visible", windows["normal"].start_s, windows["observation"].end_s
            )
        else:
            target_window = parse_window(windows, window)
    except ValueError as exc:
        return invalid_args(str(exc))

    visible_all = visible_spans(traces, target_window)
    visible = visible_all[visible_all["trace_id"].astype(str) == trace_id]
    if len(visible) == 0:
        return empty(
            _empty_detail_data(trace_id, target_window),
            warnings=["trace_id 在当前可见窗口内不可见（不存在或尚未发生）"],
        )

    spans = _build_span_rows(visible)
    spans.sort(key=lambda span: (span["start_time_us"], span["span_id"]))
    roots = [span for span in spans if span["parent_span_id"] is None]
    missing = [span["span_id"] for span in spans if span["missing_parent"]]
    incomplete = len(roots) != 1 or bool(missing)
    returned = spans[:MAX_DETAIL_SPANS]
    data: dict[str, Any] = {
        "trace_id": trace_id,
        "window": window_payload(target_window),
        "incomplete": incomplete,
        "root_count": len(roots),
        "span_count": len(spans),
        "span_count_returned": len(returned),
        "services": _service_summaries(spans),
        "focus_service": None,
        "spans": returned,
        "limits": {"max_spans": MAX_DETAIL_SPANS},
    }
    warnings: list[str] = []
    if incomplete:
        warnings.append("调用树不完整：缺少父 span 或根 span 不唯一")
    if service is not None:
        target_service = _canonical_service(service)
        focus_spans = [span for span in spans if span["service_name"] == target_service]
        if not focus_spans:
            warnings.append(f"关注服务 {service} 在该 trace 的可见 span 中没有出现")
        data["focus_service"] = {
            "service": target_service,
            "span_count": len(focus_spans),
            "self_time_total_us": sum(int(span["self_time_us"]) for span in focus_spans),
            "duration": _duration_stats(pd.Series(
                [span["duration_us"] for span in focus_spans], dtype="float64"
            )),
        }
    result = ok(data, warnings=warnings, truncated=len(spans) > len(returned))
    return _trim_detail_to_budget(result)
