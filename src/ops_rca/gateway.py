"""M2.1 统一工具调用入口：`ToolGateway.call()` 校验参数 → 执行工具 → 裁剪结果 → 保存调用快照。

调用方传入 run_id / incident_id / tool / arguments，拿回 `ToolCallOutcome`
（tool_call_id 与统一 `ToolResult`）。首读只需看 `ToolGateway.call()` 与紧随的
`_validate_and_execute()`；六个工具各自的参数模型与长度约束在文件末尾，按工具名查阅。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator

from ops_rca.config import DEFAULT_RANK_VARIANT
from ops_rca.contracts import Evidence, EvidenceDraft, MAX_ID_CHARS, WorkerResult
from ops_rca.evidence import EvidenceRegistry, ToolCallRecord
from ops_rca.evidence_rules import FieldBinding
from ops_rca.limits import (
    MAX_KEYWORD_CHARS,
    MAX_KEYWORDS,
    MAX_METRIC_NAME_CHARS,
    MAX_OPERATION_CHARS,
    MAX_SERVICE_CHARS,
    MAX_TRACE_ID_CHARS,
    MAX_WINDOW_CHARS,
)
from ops_rca.replay import Replay
from ops_rca.tools.common import (
    STATUS_ERROR,
    IncidentContext,
    ToolResult,
    fit_to_budget,
    invalid_args,
)
from ops_rca.tools.logs import search_logs
from ops_rca.tools.metrics import (
    MAX_COMPARE_METRICS,
    RANK_VARIANT_MIN_NORMAL_DISTINCT,
    compare_metrics,
    list_services,
    rank_anomalies,
)
from ops_rca.tools.traces import find_slow_traces, get_trace_detail


@dataclass(frozen=True)
class ToolCallOutcome:
    """一次网关调用的结果：工具结果 + 后续登记证据要用的 tool_call_id。"""

    tool_call_id: str
    result: ToolResult


class ToolGateway:
    """统一工具入口；rank_variant 是服务端配置，不是模型参数。"""

    def __init__(
        self,
        replay: Replay,
        *,
        rank_variant: str = DEFAULT_RANK_VARIANT,
        evidence: EvidenceRegistry | None = None,
    ) -> None:
        if rank_variant not in RANK_VARIANT_MIN_NORMAL_DISTINCT:
            raise ValueError("rank_variant 必须是 a0 或 a1")
        self.replay = replay
        self.rank_variant = rank_variant
        self.evidence = evidence if evidence is not None else EvidenceRegistry()

    def call(
        self,
        *,
        run_id: str,
        incident_id: str,
        tool: str,
        arguments: dict[str, Any] | None = None,
    ) -> ToolCallOutcome:
        """校验并执行一次工具调用；未知工具、坏参数、内部异常都返回统一 ToolResult。"""
        tool_call_id = self.evidence.next_call_id()
        raw_arguments = copy.deepcopy(arguments) if isinstance(arguments, dict) else {}
        result = self._validate_and_execute(run_id, incident_id, tool, arguments)
        result = fit_to_budget(result)
        self.evidence.record_call(ToolCallRecord(
            tool_call_id=tool_call_id,
            run_id=run_id if isinstance(run_id, str) else str(run_id),
            incident_id=incident_id if isinstance(incident_id, str) else str(incident_id),
            tool=tool if isinstance(tool, str) else str(tool),
            arguments=raw_arguments,
            result=result.to_dict(),
        ))
        return ToolCallOutcome(tool_call_id=tool_call_id, result=result)

    def register_evidence(self, draft: EvidenceDraft) -> Evidence:
        return self.evidence.register(draft)

    def register_observation(
        self,
        *,
        run_id: str,
        tool_call_id: str,
        field: str,
        task_id: str | None = None,
    ) -> Evidence:
        """模型只给调用号与字段路径，后端核验并生成 evidence_id。"""
        return self.evidence.register_observation(
            run_id=run_id, tool_call_id=tool_call_id, field=field, task_id=task_id
        )

    def preview_observation(
        self,
        *,
        run_id: str,
        tool_call_id: str,
        field: str,
    ) -> FieldBinding:
        """只核验引用并返回后端绑定，不登记证据（用于被拒绝的最终结果不留证据）。"""
        return self.evidence.preview_observation(
            run_id=run_id, tool_call_id=tool_call_id, field=field
        )

    def validate_worker_result(self, run_id: str, worker_result: WorkerResult) -> list[Evidence]:
        return self.evidence.validate_worker_result(run_id, worker_result)

    def _validate_and_execute(
        self,
        run_id: Any,
        incident_id: Any,
        tool: Any,
        arguments: Any,
    ) -> ToolResult:
        if not isinstance(run_id, str) or not run_id or len(run_id) > MAX_ID_CHARS:
            return invalid_args(f"run_id 必须是 1–{MAX_ID_CHARS} 个字符的字符串")
        if not isinstance(incident_id, str) or not incident_id or len(incident_id) > MAX_ID_CHARS:
            return invalid_args(f"incident_id 必须是 1–{MAX_ID_CHARS} 个字符的字符串")
        if not isinstance(tool, str) or not tool:
            return invalid_args("未知工具")
        if arguments is not None and not isinstance(arguments, dict):
            return invalid_args("arguments 必须是对象")
        spec = _TOOL_SPECS.get(tool)
        if spec is None:
            return invalid_args("未知工具")
        raw_arguments = dict(arguments) if arguments is not None else {}
        try:
            args = spec.args_model.model_validate(raw_arguments)
        except ValidationError as exc:
            return invalid_args(_validation_message(exc))
        try:
            self.replay.incident(incident_id)
        except KeyError:
            return invalid_args("未知 incident_id")
        ctx = IncidentContext(replay=self.replay, incident_id=incident_id)
        kwargs = args.model_dump(exclude_unset=True)
        if spec.uses_rank_variant:
            kwargs["rank_variant"] = self.rank_variant
        try:
            return spec.handler(ctx, **kwargs)
        except Exception as exc:  # 网关是边界层：内部异常不向模型泄露细节
            return ToolResult(
                STATUS_ERROR,
                {"error": f"工具执行失败: {type(exc).__name__}"},
                warnings=["工具执行失败"],
            )


# ---- 六个工具各自的参数约束与分发表；按工具名查阅 ----


class _ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ListServicesArgs(_ToolArgs):
    pass


class RankAnomaliesArgs(_ToolArgs):
    top_k: StrictInt | None = Field(default=None, ge=1)


class CompareMetricsArgs(_ToolArgs):
    service: str = Field(min_length=1, max_length=MAX_SERVICE_CHARS)
    metrics: str | list[str]
    window: str | None = Field(default=None, min_length=1, max_length=MAX_WINDOW_CHARS)

    @field_validator("metrics")
    @classmethod
    def _check_metrics(cls, value: str | list[str]) -> str | list[str]:
        names = [value] if isinstance(value, str) else value
        if (
            not names
            or len(names) > MAX_COMPARE_METRICS
            or any(not name or len(name) > MAX_METRIC_NAME_CHARS for name in names)
        ):
            raise ValueError(
                f"metrics 需要 1–{MAX_COMPARE_METRICS} 个不超过 {MAX_METRIC_NAME_CHARS} 字符的非空指标名"
            )
        return value


class SearchLogsArgs(_ToolArgs):
    service: str | None = Field(default=None, min_length=1, max_length=MAX_SERVICE_CHARS)
    window: str | None = Field(default=None, min_length=1, max_length=MAX_WINDOW_CHARS)
    keywords: str | list[str] | None = None
    limit: StrictInt | None = Field(default=None, ge=1)

    @field_validator("keywords")
    @classmethod
    def _check_keywords(cls, value: str | list[str] | None) -> str | list[str] | None:
        if value is None:
            return None
        items = [value] if isinstance(value, str) else value
        if len(items) > MAX_KEYWORDS or any(len(item) > MAX_KEYWORD_CHARS for item in items):
            raise ValueError(
                f"keywords 最多 {MAX_KEYWORDS} 个，每个不超过 {MAX_KEYWORD_CHARS} 字符"
            )
        return value


class FindSlowTracesArgs(_ToolArgs):
    service: str | None = Field(default=None, min_length=1, max_length=MAX_SERVICE_CHARS)
    operation: str | None = Field(default=None, min_length=1, max_length=MAX_OPERATION_CHARS)
    window: str | None = Field(default=None, min_length=1, max_length=MAX_WINDOW_CHARS)
    limit: StrictInt | None = Field(default=None, ge=1)


class GetTraceDetailArgs(_ToolArgs):
    trace_id: str = Field(min_length=1, max_length=MAX_TRACE_ID_CHARS)
    service: str | None = Field(default=None, min_length=1, max_length=MAX_SERVICE_CHARS)
    window: str | None = Field(default=None, min_length=1, max_length=MAX_WINDOW_CHARS)


@dataclass(frozen=True)
class _ToolSpec:
    args_model: type[BaseModel]
    handler: Callable[..., ToolResult]
    uses_rank_variant: bool = False


_TOOL_SPECS: dict[str, _ToolSpec] = {
    "list_services": _ToolSpec(ListServicesArgs, list_services),
    "rank_anomalies": _ToolSpec(RankAnomaliesArgs, rank_anomalies, uses_rank_variant=True),
    "compare_metrics": _ToolSpec(CompareMetricsArgs, compare_metrics),
    "search_logs": _ToolSpec(SearchLogsArgs, search_logs),
    "find_slow_traces": _ToolSpec(FindSlowTracesArgs, find_slow_traces),
    "get_trace_detail": _ToolSpec(GetTraceDetailArgs, get_trace_detail),
}


def _validation_message(error: ValidationError) -> str:
    parts: list[str] = []
    for item in error.errors():
        loc = ".".join(str(part)[:32] for part in item.get("loc", ())) or "arguments"
        message = str(item.get("msg", ""))[:120]
        if message.startswith("Value error, "):
            message = message[len("Value error, "):]
        parts.append(f"{loc}: {message}" if message else loc)
    unique = list(dict.fromkeys(parts))[:3]
    return "参数校验失败: " + "; ".join(unique)
