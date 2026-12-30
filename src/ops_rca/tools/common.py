"""工具返回的统一封装，以及 M1 工具共用的小助手。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

from ops_rca.replay import Replay, TimeWindow

STATUS_OK = "ok"
STATUS_EMPTY = "empty"
STATUS_INVALID_ARGS = "invalid_args"
STATUS_UNAVAILABLE = "unavailable"
STATUS_TIMEOUT = "timeout"
STATUS_ERROR = "error"

MAX_RESULT_TOKENS = 2000
CHARS_PER_TOKEN_ESTIMATE = 3
MAX_BUDGET_TEXT_CHARS = 300
MAX_FINAL_EVIDENCE_IDS = 20
MAX_FINAL_WARNINGS = 3
MAX_FINAL_ID_CHARS = 64


@dataclass
class IncidentContext:
    """一次调查的上下文：匿名 incident_id + 私有回放器。"""

    replay: Replay
    incident_id: str

    def windows(self) -> dict[str, TimeWindow]:
        return self.replay.incident(self.incident_id).windows


@dataclass
class ToolResult:
    """所有工具返回同一个形状：status / data / evidence_ids / warnings / meta。"""

    status: str
    data: dict[str, Any]
    evidence_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        core = {
            "status": self.status,
            "data": self.data,
            "evidence_ids": list(self.evidence_ids),
            "warnings": list(self.warnings),
        }
        text = json.dumps(core, ensure_ascii=False, default=str)
        tokens = math.ceil(len(text) / CHARS_PER_TOKEN_ESTIMATE) if text else 0
        payload = dict(core)
        payload["meta"] = {
            "token_estimate": tokens,
            "token_estimate_method": f"chars_div_{CHARS_PER_TOKEN_ESTIMATE}_json",
            "estimated": True,
            "truncated": self.truncated,
        }
        return payload


def ok(data: dict[str, Any], *, warnings: list[str] | None = None, truncated: bool = False) -> ToolResult:
    return ToolResult(STATUS_OK, data, warnings=list(warnings or []), truncated=truncated)


def empty(data: dict[str, Any], *, warnings: list[str] | None = None) -> ToolResult:
    return ToolResult(STATUS_EMPTY, data, warnings=list(warnings or []))


def invalid_args(message: str) -> ToolResult:
    return ToolResult(STATUS_INVALID_ARGS, {"error": message}, warnings=[message])


def number_or_none(value: Any) -> float | None:
    """把 numpy/pandas 的标量转成 JSON 友好的 float；NaN / inf 记 None。"""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def window_payload(window: TimeWindow) -> dict[str, Any]:
    return {"name": window.name, "start_s": window.start_s, "end_s": window.end_s}


def _shorten_strings(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return value[:limit]
    if isinstance(value, dict):
        return {str(key)[:limit]: _shorten_strings(item, limit) for key, item in value.items()}
    if isinstance(value, list):
        return [_shorten_strings(item, limit) for item in value]
    if isinstance(value, tuple):
        return tuple(_shorten_strings(item, limit) for item in value)
    return value


def fit_to_budget(result: ToolResult, max_tokens: int = MAX_RESULT_TOKENS) -> ToolResult:
    """统一预算兜底：任何 status 分支都保证不超预算，且返回仍是完整 JSON 结构。"""
    if result.to_dict()["meta"]["token_estimate"] <= max_tokens:
        return result
    data = _shorten_strings(result.data, MAX_BUDGET_TEXT_CHARS)
    warnings = [warning[:MAX_BUDGET_TEXT_CHARS] for warning in result.warnings[:MAX_FINAL_WARNINGS]]
    evidence_ids = list(result.evidence_ids[:MAX_FINAL_EVIDENCE_IDS])
    fitted = ToolResult(result.status, data, evidence_ids, warnings, True)
    if fitted.to_dict()["meta"]["token_estimate"] <= max_tokens:
        return fitted

    minimal: dict[str, Any] = {"budget_exceeded": True}
    if result.status == STATUS_INVALID_ARGS and isinstance(data.get("error"), str):
        minimal["error"] = data["error"]
    window = data.get("window") if isinstance(data, dict) else None
    if window is not None and len(json.dumps(window, ensure_ascii=False, default=str)) <= MAX_BUDGET_TEXT_CHARS:
        minimal["window"] = window
    final_ids = [str(item)[:MAX_FINAL_ID_CHARS] for item in evidence_ids]
    final_warnings = warnings[:MAX_FINAL_WARNINGS - 1] + ["结果超过 token 预算，仅保留必要摘要"]
    final = ToolResult(result.status, minimal, final_ids, final_warnings, True)
    if final.to_dict()["meta"]["token_estimate"] > max_tokens:
        final = ToolResult(result.status, {"budget_exceeded": True}, [], ["结果超过 token 预算"], True)
    return final
