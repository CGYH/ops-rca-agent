"""M1.3 日志只读工具：search_logs。"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from ops_rca.limits import MAX_KEYWORD_CHARS, MAX_KEYWORDS, MAX_SERVICE_CHARS
from ops_rca.replay import parse_window
from ops_rca.tools.common import (
    MAX_RESULT_TOKENS,
    IncidentContext,
    ToolResult,
    empty,
    invalid_args,
    ok,
    window_payload,
)

DEFAULT_LOG_LIMIT = 5
MAX_LOG_LIMIT = 20
MAX_MESSAGE_CHARS = 300
MAX_PATTERN_CHARS = 300
PATTERN_LIMIT = 5
TIME_BUCKET_S = 10
LIST_FIELDS = ("rows", "patterns", "time_distribution")

_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def _normalize_keywords(keywords: Any) -> list[str] | None:
    if keywords is None:
        return []
    if isinstance(keywords, str):
        raw = [keywords]
    elif isinstance(keywords, (list, tuple)):
        raw = list(keywords)
    else:
        return None
    if any(not isinstance(item, str) for item in raw):
        return None
    cleaned = [item.strip() for item in raw if item.strip()]
    if len(cleaned) > MAX_KEYWORDS or any(len(item) > MAX_KEYWORD_CHARS for item in cleaned):
        return None
    return cleaned


def _normalize_message(message: str) -> str:
    """把 UUID、数字折叠成占位符，用于聚类常见日志模式。"""
    text = _UUID_RE.sub("<uuid>", message)
    text = _NUMBER_RE.sub("<n>", text)
    return " ".join(text.split())


def _filter_keywords(window_logs: pd.DataFrame, keywords: list[str]) -> pd.DataFrame:
    if not keywords:
        return window_logs
    messages = window_logs["message"].astype(str)
    alternation = "|".join(re.escape(keyword) for keyword in keywords)
    hit = messages.str.contains(alternation, case=False, regex=True, na=False)
    return window_logs.loc[hit]


def _pattern_rows(matched: pd.DataFrame) -> tuple[list[dict[str, Any]], bool]:
    normalized = matched["message"].astype(str).map(_normalize_message)
    counts = normalized.value_counts().head(PATTERN_LIMIT)
    rows: list[dict[str, Any]] = []
    text_cut = False
    for pattern, count in counts.items():
        text = str(pattern)
        if len(text) > MAX_PATTERN_CHARS:
            text = text[:MAX_PATTERN_CHARS]
            text_cut = True
        rows.append({"pattern": text, "count": int(count)})
    return rows, text_cut


def _time_distribution(matched: pd.DataFrame) -> list[dict[str, int]]:
    timestamps = pd.to_numeric(matched["timestamp"], errors="coerce").dropna()
    buckets = ((timestamps // TIME_BUCKET_S) * TIME_BUCKET_S).astype("int64")
    counts = buckets.value_counts().sort_index()
    return [{"bucket_start_s": int(bucket), "count": int(count)} for bucket, count in counts.items()]


def _representative_rows(
    matched: pd.DataFrame, limit: int
) -> tuple[list[dict[str, Any]], bool]:
    chosen = matched.sort_values("timestamp", kind="mergesort").head(limit)
    rows: list[dict[str, Any]] = []
    text_cut = False
    for row in chosen.itertuples(index=False):
        message = str(row.message)
        if len(message) > MAX_MESSAGE_CHARS:
            message = message[:MAX_MESSAGE_CHARS]
            text_cut = True
        rows.append({
            "timestamp": int(row.timestamp),
            "container_name": str(row.container_name),
            "message": message,
        })
    return rows, text_cut


def _shrink_list_to_budget(
    result: ToolResult, data: dict[str, Any], key: str, warnings: list[str]
) -> ToolResult:
    values = list(data.get(key, []))
    while values and result.to_dict()["meta"]["token_estimate"] > MAX_RESULT_TOKENS:
        values = values[: len(values) // 2]
        data[key] = values
        if key == "rows":
            data["returned_rows"] = len(values)
        result = ok(data, warnings=warnings, truncated=True)
    return result


def _trim_to_budget(result: ToolResult) -> ToolResult:
    if result.to_dict()["meta"]["token_estimate"] <= MAX_RESULT_TOKENS:
        return result
    data = dict(result.data)
    warnings = result.warnings + ["结果超过 token 预算，已逐级截断 rows / patterns / time_distribution"]
    result = ok(data, warnings=warnings, truncated=True)
    for key in LIST_FIELDS:
        result = _shrink_list_to_budget(result, data, key, warnings)
        if result.to_dict()["meta"]["token_estimate"] <= MAX_RESULT_TOKENS:
            break
    if result.to_dict()["meta"]["token_estimate"] > MAX_RESULT_TOKENS:
        data.update({"rows": [], "returned_rows": 0, "patterns": [], "time_distribution": []})
        warnings = warnings + ["逐级截断后仍超预算，仅返回计数摘要"]
        result = ok(data, warnings=warnings, truncated=True)
    return result


def search_logs(
    ctx: IncidentContext,
    service: str | None = None,
    window: str = "observation",
    keywords: str | list[str] | None = None,
    limit: int = DEFAULT_LOG_LIMIT,
) -> ToolResult:
    """按服务、时间窗、关键字检索日志；返回总数、模式、时间分布和少量代表行。"""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        return invalid_args("limit 必须是 >=1 的整数")
    if service is not None and (
        not isinstance(service, str) or not service or len(service) > MAX_SERVICE_CHARS
    ):
        return invalid_args(f"service 必须是不超过 {MAX_SERVICE_CHARS} 字符的非空字符串或 null")
    normalized_keywords = _normalize_keywords(keywords)
    if normalized_keywords is None:
        return invalid_args(
            f"keywords 必须是字符串或以字符串为元素的列表（最多 {MAX_KEYWORDS} 个，每个不超过 {MAX_KEYWORD_CHARS} 字符）"
        )
    warnings: list[str] = []
    effective_limit = limit
    truncated = False
    if limit > MAX_LOG_LIMIT:
        effective_limit = MAX_LOG_LIMIT
        truncated = True
        warnings.append(f"limit 超过上限 {MAX_LOG_LIMIT}，已截断为 {MAX_LOG_LIMIT}")
    try:
        windows = ctx.windows()
        logs = ctx.replay.logs(ctx.incident_id)
    except KeyError as exc:
        return invalid_args(str(exc))
    try:
        target_window = parse_window(windows, window)
    except ValueError as exc:
        return invalid_args(str(exc))

    times = pd.to_numeric(logs["timestamp"], errors="coerce")
    mask = (times >= target_window.start_s) & (times < target_window.end_s)
    window_logs = logs.loc[mask]
    if service is not None:
        window_logs = window_logs[window_logs["container_name"].astype(str) == service]
    total_logs = int(len(window_logs))
    data: dict[str, Any] = {
        "service": service,
        "window": window_payload(target_window),
        "keywords": normalized_keywords,
        "total_logs_in_window": total_logs,
        "total_matches": 0,
        "returned_rows": 0,
        "limit": effective_limit,
        "row_selection": "earliest_matches",
        "patterns": [],
        "time_distribution": [],
        "rows": [],
    }
    if total_logs == 0:
        message = f"服务 {service} 在窗口内没有日志" if service else "窗口内没有日志"
        return empty(data, warnings=warnings + [message])

    matched = _filter_keywords(window_logs, normalized_keywords)
    total_matches = int(len(matched))
    data["total_matches"] = total_matches
    if total_matches == 0:
        return empty(data, warnings=warnings + [f"关键词在 {total_logs} 条日志中没有命中"])

    rows, rows_text_cut = _representative_rows(matched, effective_limit)
    patterns, patterns_text_cut = _pattern_rows(matched)
    data["patterns"] = patterns
    data["time_distribution"] = _time_distribution(matched)
    data["rows"] = rows
    data["returned_rows"] = len(rows)
    text_cut = rows_text_cut or patterns_text_cut
    if text_cut:
        warnings.append("部分日志文本或模式超过长度上限，已截断")
    result = ok(
        data,
        warnings=warnings,
        truncated=truncated or total_matches > len(rows) or text_cut,
    )
    return _trim_to_budget(result)
