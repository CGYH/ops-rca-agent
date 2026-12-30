"""M1.2 指标类三个只读工具：list_services / rank_anomalies / compare_metrics。"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ops_rca.baseline import ServiceCandidate, rank_services
from ops_rca.config import DEFAULT_RANK_VARIANT
from ops_rca.limits import MAX_METRIC_NAME_CHARS, MAX_SERVICE_CHARS
from ops_rca.replay import TRACE_SERVICE_ALIASES, parse_window
from ops_rca.tools.common import (
    IncidentContext,
    ToolResult,
    empty,
    invalid_args,
    number_or_none,
    ok,
    window_payload,
)

DEFAULT_TOP_K = 5
MAX_TOP_K = 10
DEFAULT_COMPARE_WINDOW = "observation"
MAX_COMPARE_METRICS = 12
# 服务端配置：公共请求不暴露口径开关，a0 为原默认，a1 额外跳过窗口内常量化指标。
RANK_VARIANT_MIN_NORMAL_DISTINCT = {"a0": 0, "a1": 1}


def _candidate_payload(candidate: ServiceCandidate) -> dict[str, Any]:
    driver = candidate.driver
    return {
        "service": candidate.service,
        "score": candidate.score,
        "driver": {
            "metric": driver.metric,
            "score": driver.score,
            "normal_mean": driver.normal_mean,
            "normal_std": driver.normal_std,
            "normal_n": driver.normal_n,
            "normal_distinct": driver.normal_distinct,
            "observation_mean": driver.observation_mean,
            "observation_n": driver.observation_n,
        },
    }


def list_services(ctx: IncidentContext) -> ToolResult:
    """列出当前案例可见服务及各自在 metrics / logs / traces 三源的覆盖。"""
    try:
        replay = ctx.replay
        metrics_services = set(replay.metric_services(ctx.incident_id))
        logs = replay.visible_logs(ctx.incident_id)
        traces = replay.visible_traces(ctx.incident_id)
    except KeyError as exc:
        return invalid_args(str(exc))
    logs_services = set(logs["container_name"].dropna().astype(str).unique())
    raw_trace_services = set(traces["service_name"].dropna().astype(str).unique())
    trace_services = {TRACE_SERVICE_ALIASES.get(name, name) for name in raw_trace_services}
    canonical = sorted(metrics_services | logs_services | trace_services)
    rows = []
    for name in canonical:
        sources = []
        if name in metrics_services:
            sources.append("metrics")
        if name in logs_services:
            sources.append("logs")
        if name in trace_services:
            sources.append("traces")
        rows.append({"service": name, "sources": sources})
    unmapped = sorted(
        raw for raw in raw_trace_services
        if raw not in TRACE_SERVICE_ALIASES
        and raw not in metrics_services
        and raw not in logs_services
    )
    data = {
        "services": rows,
        "service_count": len(rows),
        "aliases": dict(TRACE_SERVICE_ALIASES),
        "unmapped_trace_services": unmapped,
    }
    return ok(data)


def rank_anomalies(
    ctx: IncidentContext,
    top_k: int = DEFAULT_TOP_K,
    rank_variant: str = DEFAULT_RANK_VARIANT,
) -> ToolResult:
    """用指标 z-score 规则给服务排序；返回前 top_k 个候选及各自驱动指标。

    rank_variant 是服务端配置：a0=原口径，a1=额外跳过正常窗不同值 ≤1 的指标。
    """
    if rank_variant not in RANK_VARIANT_MIN_NORMAL_DISTINCT:
        return invalid_args("rank_variant 必须是 a0 或 a1")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        return invalid_args("top_k 必须是 >=1 的整数")
    warnings: list[str] = []
    truncated = False
    limit = top_k
    if top_k > MAX_TOP_K:
        limit = MAX_TOP_K
        truncated = True
        warnings.append(f"top_k 超过上限 {MAX_TOP_K}，已截断为 {MAX_TOP_K}")
    min_normal_distinct = RANK_VARIANT_MIN_NORMAL_DISTINCT[rank_variant]
    try:
        incident = ctx.replay.incident(ctx.incident_id)
        metrics = ctx.replay.metrics(ctx.incident_id)
    except KeyError as exc:
        return invalid_args(str(exc))
    windows = incident.windows
    result = rank_services(
        metrics,
        windows["normal"],
        windows["observation"],
        min_normal_distinct=min_normal_distinct,
    )
    candidates = result.candidates[:limit]
    data = {
        "window": {name: window_payload(window) for name, window in windows.items()},
        "candidates": [_candidate_payload(candidate) for candidate in candidates],
        "returned": len(candidates),
        "total_candidates": len(result.candidates),
        "skipped_metrics": result.skipped_metrics,
        "ranking_method": "metric_zscore_max",
        "rank_variant": rank_variant,
        "min_normal_distinct_values": min_normal_distinct,
    }
    if not candidates:
        return empty(data, warnings=warnings + ["没有可用的有效指标分数"])
    return ok(data, warnings=warnings, truncated=truncated)


def _window_stats(values: pd.Series) -> dict[str, Any]:
    numbers = pd.to_numeric(values, errors="coerce").dropna()
    count = int(len(numbers))
    if count == 0:
        return {"mean": None, "std": None, "p50": None, "p90": None, "n": 0}
    std = float(numbers.std(ddof=1)) if count >= 2 else None
    return {
        "mean": number_or_none(numbers.mean()),
        "std": number_or_none(std),
        "p50": number_or_none(numbers.quantile(0.5)),
        "p90": number_or_none(numbers.quantile(0.9)),
        "n": count,
    }


def _metric_names(metrics: Any) -> list[str] | None:
    if isinstance(metrics, str):
        names = [metrics]
    elif isinstance(metrics, (list, tuple)):
        names = list(metrics)
    else:
        return None
    if not names or any(
        not isinstance(name, str) or not name or len(name) > MAX_METRIC_NAME_CHARS
        for name in names
    ):
        return None
    if len(dict.fromkeys(names)) > MAX_COMPARE_METRICS:
        return None
    return list(dict.fromkeys(names))


def compare_metrics(
    ctx: IncidentContext,
    service: str,
    metrics: list[str] | str,
    window: str = DEFAULT_COMPARE_WINDOW,
) -> ToolResult:
    """比较某服务的若干指标：normal 窗 vs observation 窗（或它内部的子窗）。"""
    if not isinstance(service, str) or not service or len(service) > MAX_SERVICE_CHARS:
        return invalid_args(f"service 必须是不超过 {MAX_SERVICE_CHARS} 字符的非空字符串")
    names = _metric_names(metrics)
    if names is None:
        return invalid_args(
            f"metrics 必须是 1–{MAX_COMPARE_METRICS} 个非空指标名（每个不超过 {MAX_METRIC_NAME_CHARS} 字符）"
        )
    try:
        incident = ctx.replay.incident(ctx.incident_id)
        frame = ctx.replay.metrics(ctx.incident_id)
    except KeyError as exc:
        return invalid_args(str(exc))
    windows = incident.windows
    try:
        target = parse_window(windows, window)
    except ValueError as exc:
        return invalid_args(str(exc))
    observation = windows["observation"]
    if target.start_s < observation.start_s or target.end_s > observation.end_s:
        return invalid_args("compare_metrics 的 window 必须是 observation 或其子窗")
    columns = [f"{service}_{name}" for name in names]
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        return invalid_args(f"metrics 中不存在这些指标: {missing}")

    times = pd.to_numeric(frame["time"], errors="coerce")
    normal_mask = (times >= windows["normal"].start_s) & (times < windows["normal"].end_s)
    target_mask = (times >= target.start_s) & (times < target.end_s)
    rows = []
    any_target = False
    for name, column in zip(names, columns):
        normal_stats = _window_stats(frame.loc[normal_mask, column])
        target_stats = _window_stats(frame.loc[target_mask, column])
        any_target = any_target or target_stats["n"] > 0
        delta = None
        ratio = None
        if normal_stats["mean"] is not None and target_stats["mean"] is not None:
            delta = number_or_none(target_stats["mean"] - normal_stats["mean"])
            if normal_stats["mean"] != 0:
                ratio = number_or_none(target_stats["mean"] / normal_stats["mean"])
        rows.append({
            "metric": name,
            "column": column,
            "normal": normal_stats,
            "target": target_stats,
            "change": {"delta_mean": delta, "ratio_mean": ratio},
        })
    data = {
        "service": service,
        "window": window_payload(target),
        "baseline_window": window_payload(windows["normal"]),
        "metrics": rows,
        "requested_metrics": len(names),
        "returned_metrics": len(rows),
    }
    if not any_target:
        return empty(data, warnings=["目标窗口内没有该服务的指标数据"])
    return ok(data)
