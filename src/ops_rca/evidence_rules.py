"""证据字段约定：把 (工具, 字段路径) 映射到可核验的服务、窗口、样本数与单位。

入口是 `bind_field(tool, data, field_path, value)`（返回 `FieldBinding` 或 None）和
`resolve_field(data, field_path)`（按点分路径取值）。每个绑定同时给出 `supports_diagnosis`：
配置参数、纯标识、样本量、normal 对照字段、零命中与空值只能作为上下文引用。
目前仍按字段判断，部分日志和调用链字段即使来自正常时段也会被标为支持诊断。
只接受下面显式列出的字段路径；单个工具的字段细则按工具名在文件后半查阅。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

MISSING = object()


@dataclass(frozen=True)
class FieldBinding:
    """一个字段路径对应的真实观测及后端可确定的事实。"""

    value: Any
    service: str | None
    window: tuple[int, int] | None
    baseline_window: tuple[int, int] | None = None
    sample_count: int | None = None
    unit: str | None = None
    supports_diagnosis: bool = False


def _is_index(token: str) -> bool:
    """只接受规范的非负整数索引（拒绝 00、01 这类别名）。"""
    return token.isascii() and token.isdigit() and (token == "0" or not token.startswith("0"))


def resolve_field(data: Any, field_path: str) -> Any:
    """按点分路径取值；列表段只接受规范的非负整数索引。不存在返回 MISSING。"""
    current = data
    for part in field_path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and _is_index(part):
            index = int(part)
            if index >= len(current):
                return MISSING
            current = current[index]
        else:
            return MISSING
    return current


def bind_field(
    tool: str,
    data: dict[str, Any],
    field_path: str,
    value: Any,
) -> FieldBinding | None:
    """返回字段的后端绑定；字段不在约定内或取值不是标量时返回 None。"""
    binder = _BINDERS.get(tool)
    if binder is None:
        return None
    if isinstance(value, (dict, list, tuple)):
        return None
    binding = binder(data, field_path.split("."), value)
    if binding is None:
        return None
    if binding.value is None:
        return replace(binding, supports_diagnosis=False)
    return binding


def _row(rows: Any, token: str) -> dict[str, Any] | None:
    if not isinstance(rows, list) or not _is_index(token):
        return None
    index = int(token)
    if index >= len(rows) or not isinstance(rows[index], dict):
        return None
    return rows[index]


def _window_tuple(payload: Any) -> tuple[int, int] | None:
    if not isinstance(payload, dict):
        return None
    start = payload.get("start_s")
    end = payload.get("end_s")
    if isinstance(start, int) and isinstance(end, int):
        return (start, end)
    return None


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _nonzero_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value != 0


def _nonempty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


# ---- 各工具的字段细则；按工具名查阅 ----


def _bind_rank_anomalies(data: dict[str, Any], parts: list[str], value: Any) -> FieldBinding | None:
    if len(parts) < 3 or parts[0] != "candidates":
        return None
    row = _row(data.get("candidates"), parts[1])
    if row is None:
        return None
    service = row.get("service")
    windows = data.get("window")
    normal = _window_tuple(windows.get("normal")) if isinstance(windows, dict) else None
    observation = _window_tuple(windows.get("observation")) if isinstance(windows, dict) else None
    rest = parts[2:]
    if rest == ["service"] or rest == ["driver", "metric"]:
        return FieldBinding(value, service, None)
    if rest == ["score"]:
        return FieldBinding(value, service, observation, normal, supports_diagnosis=True)
    if len(rest) == 2 and rest[0] == "driver":
        key = rest[1]
        driver = row.get("driver", {})
        if key == "score":
            return FieldBinding(value, service, observation, normal, supports_diagnosis=True)
        if key in ("normal_mean", "normal_std"):
            return FieldBinding(value, service, normal, None, driver.get("normal_n"))
        if key == "normal_n":
            return FieldBinding(value, service, normal)
        if key == "normal_distinct":
            return FieldBinding(value, service, normal, None, driver.get("normal_n"))
        if key == "observation_mean":
            return FieldBinding(
                value, service, observation, None, driver.get("observation_n"),
                supports_diagnosis=True,
            )
        if key == "observation_n":
            return FieldBinding(value, service, observation)
    return None


def _bind_find_slow_traces(data: dict[str, Any], parts: list[str], value: Any) -> FieldBinding | None:
    target = _window_tuple(data.get("window"))
    normal = _window_tuple(data.get("baseline_window"))
    if parts in (["groups_total"], ["groups_returned"]):
        return FieldBinding(value, None, target)
    if len(parts) < 4 or parts[0] != "groups":
        return None
    row = _row(data.get("groups"), parts[1])
    if row is None:
        return None
    service = row.get("service")
    rest = parts[2:]
    if rest in (["service"], ["operation"]):
        return FieldBinding(value, service, target)
    if len(rest) == 2 and rest[0] in ("duration", "normal"):
        stats = row.get(rest[0], {})
        key = rest[1]
        window = target if rest[0] == "duration" else normal
        if key in ("p50_ms", "p90_ms", "max_ms"):
            sample = stats.get("count")
            supports = rest[0] == "duration" and _positive(value)
            return FieldBinding(value, service, window, None, sample, "ms", supports)
        if key == "count":
            return FieldBinding(value, service, window)
        return None
    if len(rest) == 3 and rest[0] == "slow_traces":
        row_item = _row(row.get("slow_traces"), rest[1])
        if row_item is None:
            return None
        key = rest[2]
        if key == "duration_ms":
            return FieldBinding(value, service, target, None, None, "ms", _positive(value))
        if key == "start_time_us":
            return FieldBinding(value, service, target, None, None, "us")
        if key == "status_code":
            return FieldBinding(
                value, service, target, None, None, None, _nonzero_int(value)
            )
        return None
    return None


def _bind_compare_metrics(data: dict[str, Any], parts: list[str], value: Any) -> FieldBinding | None:
    if len(parts) < 4 or parts[0] != "metrics":
        return None
    row = _row(data.get("metrics"), parts[1])
    if row is None:
        return None
    service = data.get("service")
    group = parts[2]
    key = parts[3]
    target = _window_tuple(data.get("window"))
    normal = _window_tuple(data.get("baseline_window"))
    if group in ("metric", "column"):
        return FieldBinding(value, service, None)
    if group == "normal":
        if key not in ("mean", "std", "p50", "p90", "n"):
            return None
        sample = row.get("normal", {}).get("n") if key != "n" else None
        return FieldBinding(value, service, normal, None, sample)
    if group == "target":
        if key not in ("mean", "std", "p50", "p90", "n"):
            return None
        sample = row.get("target", {}).get("n") if key != "n" else None
        supports = key != "n"
        return FieldBinding(value, service, target, None, sample, None, supports)
    if group == "change" and key in ("delta_mean", "ratio_mean"):
        return FieldBinding(value, service, target, normal, supports_diagnosis=True)
    return None


def _bind_search_logs(data: dict[str, Any], parts: list[str], value: Any) -> FieldBinding | None:
    target = _window_tuple(data.get("window"))
    service = data.get("service")
    if parts == ["total_logs_in_window"] or parts in (["returned_rows"], ["limit"]):
        return FieldBinding(value, service, target)
    if parts == ["total_matches"]:
        return FieldBinding(
            value, service, target, supports_diagnosis=_positive(value)
        )
    if len(parts) == 3 and parts[0] == "rows":
        row = _row(data.get("rows"), parts[1])
        if row is None or parts[2] not in ("timestamp", "container_name", "message"):
            return None
        row_service = row.get("container_name") if isinstance(row.get("container_name"), str) else service
        supports = parts[2] == "message" and _nonempty_text(value)
        return FieldBinding(value, row_service, target, supports_diagnosis=supports)
    if len(parts) == 3 and parts[0] == "patterns":
        if parts[2] == "pattern":
            return FieldBinding(value, service, target, supports_diagnosis=_nonempty_text(value))
        if parts[2] == "count":
            return FieldBinding(value, service, target, supports_diagnosis=_positive(value))
        return None
    if len(parts) == 3 and parts[0] == "time_distribution":
        if parts[2] == "count":
            return FieldBinding(value, service, target, supports_diagnosis=_positive(value))
        if parts[2] == "bucket_start_s":
            return FieldBinding(value, service, target)
        return None
    return None


def _bind_get_trace_detail(data: dict[str, Any], parts: list[str], value: Any) -> FieldBinding | None:
    target = _window_tuple(data.get("window"))
    focus = data.get("focus_service")
    focus_name = focus.get("service") if isinstance(focus, dict) else None
    focus_spans = focus.get("span_count") if isinstance(focus, dict) else 0
    focus_exists = (
        isinstance(focus_spans, int) and not isinstance(focus_spans, bool) and focus_spans > 0
    )
    if parts[0] in ("span_count", "span_count_returned", "root_count", "incomplete", "trace_id"):
        # 全链字段只属于整条 trace，不能继承 focus_service。
        return FieldBinding(value, None, target)
    if len(parts) >= 2 and parts[0] == "focus_service":
        if not isinstance(focus, dict):
            return None
        service = focus_name if focus_exists else None
        rest = parts[1:]
        if rest == ["service"] or rest == ["span_count"]:
            return FieldBinding(value, service, target)
        if rest == ["self_time_total_us"]:
            return FieldBinding(value, service, target, supports_diagnosis=focus_exists and _positive(value))
        if len(rest) == 2 and rest[0] == "duration":
            if rest[1] == "count":
                return FieldBinding(value, service, target)
            if rest[1] in ("p50_ms", "p90_ms", "max_ms"):
                return FieldBinding(
                    value, service, target, supports_diagnosis=focus_exists and _positive(value)
                )
        return None
    if len(parts) >= 3 and parts[0] == "services":
        row = _row(data.get("services"), parts[1])
        if row is None:
            return None
        service = row.get("service")
        if parts[2] == "service" or parts[2] == "span_count":
            return FieldBinding(value, service, target)
        if parts[2] == "self_time_total_us":
            return FieldBinding(value, service, target, supports_diagnosis=_positive(value))
        if parts[2] == "duration" and len(parts) == 4:
            key = parts[3]
            if key == "count":
                return FieldBinding(value, service, target)
            if key in ("p50_ms", "p90_ms", "max_ms"):
                return FieldBinding(
                    value, service, target, supports_diagnosis=_positive(value)
                )
        return None
    if len(parts) == 3 and parts[0] == "spans":
        row = _row(data.get("spans"), parts[1])
        if row is None:
            return None
        key = parts[2]
        allowed = (
            "span_id", "parent_span_id", "service_name", "method_name", "operation_name",
            "start_time_us", "duration_us", "status_code", "missing_parent", "self_time_us",
        )
        if key not in allowed:
            return None
        unit = "us" if key in ("start_time_us", "duration_us", "self_time_us") else None
        if key in ("duration_us", "self_time_us"):
            supports = _positive(value)
        elif key == "status_code":
            supports = _nonzero_int(value)
        else:
            supports = False
        return FieldBinding(
            value, row.get("service_name"), target, None, None, unit, supports
        )
    return None


def _bind_list_services(data: dict[str, Any], parts: list[str], value: Any) -> FieldBinding | None:
    if parts == ["service_count"]:
        return FieldBinding(value, None, None)
    if len(parts) == 3 and parts[0] == "services" and parts[2] == "service":
        row = _row(data.get("services"), parts[1])
        if row is None:
            return None
        return FieldBinding(value, row.get("service"), None)
    return None


_BINDERS = {
    "list_services": _bind_list_services,
    "rank_anomalies": _bind_rank_anomalies,
    "compare_metrics": _bind_compare_metrics,
    "search_logs": _bind_search_logs,
    "find_slow_traces": _bind_find_slow_traces,
    "get_trace_detail": _bind_get_trace_detail,
}
