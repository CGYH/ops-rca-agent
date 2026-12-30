"""M2.1a 数据契约：模型/工具边界的 Pydantic 类型，负责运行时校验。

先看与一次调查直接相关的输入输出：`ModelReply`、`ToolAction`、`FinalAction`、
`EvidenceRef` / `FinalClaim`、`EvidenceDraft` / `Evidence`、`Diagnosis`；
Worker / Supervisor 的消息契约在文件后半。内部的 ToolResult / EvidenceRegistry
等仍用 dataclass；字段校验器按需查阅。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from ops_rca.limits import MAX_SERVICE_CHARS

Role = Literal["metrics", "logs", "traces"]
Fault = Literal["cpu", "mem", "disk", "delay", "loss", "socket", "unknown"]
TaskStatus = Literal["completed", "partial", "timeout", "failed", "cancelled"]
DecisionKind = Literal["investigate", "diagnose", "abstain"]
DiagnosisStatus = Literal["diagnosed", "abstained", "degraded"]
EvidenceQuality = Literal["complete", "partial"]

MAX_ID_CHARS = 64
MAX_TEXT_CHARS = 1000
MAX_CLAIM_CHARS = 2000
MAX_FIELD_PATH_CHARS = 200


class StrictModel(BaseModel):
    """所有消息契约的基类：拒绝未知字段，避免拼写错误被静默吞掉。"""

    model_config = ConfigDict(extra="forbid")


# ---- 模型一轮的回复与动作 ----


class TokenUsage(StrictModel):
    """一次模型调用的 token 用量；缺用量时由外层用 None 表示，不填 0。"""

    input_tokens: StrictInt = Field(ge=0)
    output_tokens: StrictInt = Field(ge=0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class ModelReply(StrictModel):
    """模型适配层返回给 Runner 的统一形状（M2.3 真实适配器也返回它）。"""

    text: str
    usage: TokenUsage | None = None
    latency_ms: float | None = Field(default=None, ge=0)
    attempts: StrictInt = Field(default=1, ge=1)


class EvidenceRef(StrictModel):
    """模型对一条工具观测的引用：调用号 + 字段路径；evidence_id 由后端生成。"""

    tool_call_id: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    field: str = Field(min_length=1, max_length=MAX_FIELD_PATH_CHARS)


class FinalClaim(StrictModel):
    claim: str = Field(min_length=1, max_length=MAX_CLAIM_CHARS)
    refs: list[EvidenceRef] = Field(default_factory=list)

    @field_validator("refs")
    @classmethod
    def _check_refs(cls, values: list[EvidenceRef]) -> list[EvidenceRef]:
        if len(values) > 10:
            raise ValueError("refs 最多 10 个")
        return values


class ToolAction(StrictModel):
    """模型动作之一：请求一次只读工具。"""

    kind: Literal["tool"]
    tool: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    arguments: dict[str, Any] = Field(default_factory=dict)


class FinalAction(StrictModel):
    """模型动作之一：提交最终结果；service 由 Runner 按 candidates[0] 生成。"""

    kind: Literal["final"]
    status: Literal["diagnosed", "abstained"]
    candidates: list[str] = Field(default_factory=list)
    fault: Fault = "unknown"
    claims: list[FinalClaim] = Field(default_factory=list)
    counter_evidence: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    next_step: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)

    @field_validator("candidates")
    @classmethod
    def _check_candidates(cls, values: list[str]) -> list[str]:
        _check_text_list(values, name="candidates", max_items=3, max_chars=MAX_SERVICE_CHARS)
        if len(set(values)) != len(values):
            raise ValueError("candidates 不允许重复服务")
        return values

    @field_validator("claims")
    @classmethod
    def _check_claims(cls, values: list[FinalClaim]) -> list[FinalClaim]:
        if len(values) > 20:
            raise ValueError("claims 最多 20 条")
        return values

    @field_validator("counter_evidence", "limitations")
    @classmethod
    def _check_text_lists(cls, values: list[str]) -> list[str]:
        return _check_text_list(
            values, name="text list", max_items=20, max_chars=MAX_TEXT_CHARS
        )

    @model_validator(mode="after")
    def _check_diagnosed_candidates(self) -> "FinalAction":
        if self.status == "diagnosed" and not self.candidates:
            raise ValueError("diagnosed 至少需要一个候选服务")
        return self


# ---- 证据引用与证据 ----


class EvidenceDraft(StrictModel):
    """对一条工具观测的引用；注册时由证据库对照真实工具结果核验。

    value 是调用方声称的字段值，证据库会与工具返回同名字段比较；
    数值事实不从自由文本里提取。
    """

    run_id: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    task_id: str | None = Field(default=None, max_length=MAX_ID_CHARS)
    tool_call_id: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    field: str = Field(min_length=1, max_length=MAX_FIELD_PATH_CHARS)
    service: str | None = Field(default=None, min_length=1, max_length=MAX_SERVICE_CHARS)
    window: tuple[int, int] | None = None
    baseline_window: tuple[int, int] | None = None
    unit: str | None = Field(default=None, max_length=32)
    value: str | int | float | bool | None
    sample_count: StrictInt | None = Field(default=None, ge=0)
    quality: EvidenceQuality = "complete"

    @field_validator("window", "baseline_window")
    @classmethod
    def _check_window(cls, value: tuple[int, int] | None) -> tuple[int, int] | None:
        if value is not None and value[0] >= value[1]:
            raise ValueError("window 必须满足 start < end")
        return value


class Evidence(EvidenceDraft):
    """已登记的证据：evidence_id、tool、incident_id 由证据库生成，创建后只读。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    incident_id: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    evidence_id: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    tool: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    supports_diagnosis: bool = False


# ---- 诊断、Worker 与 Supervisor 契约 ----


class Finding(StrictModel):
    claim: str = Field(min_length=1, max_length=MAX_CLAIM_CHARS)
    evidence_ids: list[str] = Field(default_factory=list)

    @field_validator("evidence_ids")
    @classmethod
    def _check_evidence_ids(cls, values: list[str]) -> list[str]:
        return _check_id_list(values, name="evidence_ids", max_items=20)


class Diagnosis(StrictModel):
    """最终诊断；candidates 按优先级去重，首选服务与 candidates[0] 一致。"""

    status: DiagnosisStatus
    candidates: list[str] = Field(default_factory=list)
    service: str | None = Field(default=None, min_length=1, max_length=MAX_SERVICE_CHARS)
    fault: Fault = "unknown"
    claims: list[Finding] = Field(default_factory=list)
    counter_evidence: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    next_step: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)

    @field_validator("candidates")
    @classmethod
    def _check_candidates(cls, values: list[str]) -> list[str]:
        _check_text_list(values, name="candidates", max_items=3, max_chars=MAX_SERVICE_CHARS)
        if len(set(values)) != len(values):
            raise ValueError("candidates 不允许重复服务")
        return values

    @field_validator("counter_evidence", "limitations")
    @classmethod
    def _check_text_lists(cls, values: list[str]) -> list[str]:
        return _check_text_list(
            values, name="text list", max_items=20, max_chars=MAX_TEXT_CHARS
        )

    @model_validator(mode="after")
    def _check_service_consistency(self) -> "Diagnosis":
        if self.service is not None:
            if not self.candidates or self.candidates[0] != self.service:
                raise ValueError("service 必须与 candidates[0] 一致")
        if self.status == "diagnosed" and self.service is None:
            raise ValueError("diagnosed 必须给出 service")
        if self.status == "abstained" and self.service is not None:
            raise ValueError("abstained 时 service 必须为空")
        return self


class ToolRequest(StrictModel):
    """模型输出的一条工具调用；参数内容交给 ToolGateway 再按工具校验。"""

    tool: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    arguments: dict[str, Any] = Field(default_factory=dict)


class RequestedCheck(StrictModel):
    role: Role
    question: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class TaskAssignment(StrictModel):
    """派给一个 Worker 的任务单（PLAN §6.1）。"""

    task_id: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    run_id: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    round: StrictInt = Field(ge=1)
    role: Role
    objective: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    services: list[str] = Field(default_factory=list)
    input_evidence_ids: list[str] = Field(default_factory=list)
    max_tool_calls: StrictInt = Field(default=4, ge=1, le=16)
    timeout_s: float = Field(default=90.0, gt=0, le=600)

    @field_validator("services")
    @classmethod
    def _check_services(cls, values: list[str]) -> list[str]:
        return _check_text_list(
            values, name="services", max_items=20, max_chars=MAX_SERVICE_CHARS
        )

    @field_validator("input_evidence_ids")
    @classmethod
    def _check_input_evidence_ids(cls, values: list[str]) -> list[str]:
        return _check_id_list(values, name="input_evidence_ids", max_items=50)


class WorkerResult(StrictModel):
    """一个 Worker 的终态结果（PLAN §6.1）；usage 缺失用 None，不伪造 0。"""

    task_id: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    status: TaskStatus
    findings: list[Finding] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    requested_checks: list[RequestedCheck] = Field(default_factory=list)
    tool_calls: StrictInt = Field(default=0, ge=0)
    elapsed_ms: float = Field(default=0.0, ge=0)
    usage: TokenUsage | None = None
    failure_reason: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)

    @field_validator("uncertainties")
    @classmethod
    def _check_uncertainties(cls, values: list[str]) -> list[str]:
        return _check_text_list(
            values, name="uncertainties", max_items=20, max_chars=MAX_TEXT_CHARS
        )

    @model_validator(mode="after")
    def _check_terminal_status(self) -> "WorkerResult":
        if self.status in {"failed", "timeout", "cancelled"} and not self.failure_reason:
            raise ValueError(f"status={self.status} 必须填写 failure_reason")
        return self


class Decision(StrictModel):
    """Supervisor 的下一步决定；补查需要 role、问题、已有依据与预期区分的假设。"""

    kind: DecisionKind
    role: Role | None = None
    question: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)
    basis_evidence_ids: list[str] = Field(default_factory=list)
    expected_hypothesis: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)
    diagnosis: Diagnosis | None = None

    @field_validator("basis_evidence_ids")
    @classmethod
    def _check_basis_evidence_ids(cls, values: list[str]) -> list[str]:
        return _check_id_list(values, name="basis_evidence_ids", max_items=50)

    @model_validator(mode="after")
    def _check_decision_shape(self) -> "Decision":
        if self.kind == "investigate":
            if (
                self.role is None
                or not self.question
                or not self.basis_evidence_ids
                or not self.expected_hypothesis
            ):
                raise ValueError("investigate 需要 role、question、basis_evidence_ids 和 expected_hypothesis")
            if self.diagnosis is not None:
                raise ValueError("investigate 不应同时带 diagnosis")
            return self
        if (
            self.role is not None
            or self.question
            or self.basis_evidence_ids
            or self.expected_hypothesis
        ):
            raise ValueError("diagnose / abstain 不应携带 investigate 专属字段")
        expected_status = "diagnosed" if self.kind == "diagnose" else "abstained"
        if self.diagnosis is None:
            raise ValueError(f"{self.kind} 需要 diagnosis")
        if self.diagnosis.status != expected_status:
            raise ValueError(f"{self.kind} 需要 diagnosis.status={expected_status}")
        return self


# ---- 通用校验器；定义在末尾，按需查阅 ----


def _check_text(value: str, *, name: str, max_chars: int) -> str:
    if not value or len(value) > max_chars:
        raise ValueError(f"{name} 必须是 1–{max_chars} 个字符")
    return value


def _check_text_list(
    values: list[str], *, name: str, max_items: int | None, max_chars: int
) -> list[str]:
    if max_items is not None and len(values) > max_items:
        raise ValueError(f"{name} 最多 {max_items} 个")
    for value in values:
        _check_text(value, name=name, max_chars=max_chars)
    return values


def _check_id_list(values: list[str], *, name: str, max_items: int) -> list[str]:
    return _check_text_list(values, name=name, max_items=max_items, max_chars=MAX_ID_CHARS)
