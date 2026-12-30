"""M2.2 单 Agent Runner：一次调查从告警到诊断 / 拒答 / 降级的唯一入口。

从 `Runner.run(incident_id)` 进入：每次调用创建独立的网关、证据库与用量，
固定规则初筛后进入模型循环，返回 `RunResult`（终态、诊断、证据、用量、事件）。
预算重试、消息裁剪、超时与格式纠错的细节在本类后半与文件末尾，首次阅读可只看 run()。
"""

from __future__ import annotations

import json
import math
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import ValidationError

from ops_rca.config import DEFAULT_RANK_VARIANT
from ops_rca.contracts import (
    Diagnosis,
    Evidence,
    FinalAction,
    Finding,
    ModelReply,
    ToolAction,
)
from ops_rca.evidence import EvidenceError, EvidenceRegistry
from ops_rca.gateway import ToolCallOutcome, ToolGateway
from ops_rca.prompt import PROMPT_VERSION, load_system_prompt
from ops_rca.replay import PublicIncident, Replay
from ops_rca.tools.common import CHARS_PER_TOKEN_ESTIMATE, window_payload
from ops_rca.tools.metrics import RANK_VARIANT_MIN_NORMAL_DISTINCT

DEFAULT_MAX_TOOL_CALLS = 16
DEFAULT_MAX_MODEL_REQUESTS = 24
DEFAULT_MAX_TOTAL_TOKENS = 48_000
DEFAULT_MAX_WALL_SECONDS = 240.0
DEFAULT_MODEL_TIMEOUT_S = 60.0
DEFAULT_RESERVE_FINAL_TOKENS = 2_000
DEFAULT_MAX_FORMAT_ERRORS = 1
DEFAULT_MAX_CONSECUTIVE_REPEATS = 2
DEFAULT_SCREENING_TOP_K = 3
MAX_FEEDBACK_CHARS = 400
MAX_ERROR_CHARS = 200
MAX_EVENT_TEXT_CHARS = 2000
MAX_ASSISTANT_ECHO_CHARS = 1200
MAX_ASSISTANT_PREVIEW_CHARS = 200
MAX_EVENT_ARGUMENT_CHARS = 1000
VALID_CACHE_STATUSES = {"ok", "empty"}


class Runner:
    """单 Agent Runner；每次 run() 创建独立的网关与证据库。"""

    def __init__(
        self,
        replay: Replay,
        model: ModelLike,
        *,
        budget: RunBudget | None = None,
        rank_variant: str = DEFAULT_RANK_VARIANT,
        prompt_version: str = PROMPT_VERSION,
        system_prompt: str | None = None,
    ) -> None:
        if rank_variant not in RANK_VARIANT_MIN_NORMAL_DISTINCT:
            raise ValueError("rank_variant 必须是 a0 或 a1")
        self.replay = replay
        self.model = model
        self.budget = budget if budget is not None else RunBudget()
        self.rank_variant = rank_variant
        self.prompt_version = prompt_version
        self.system_prompt = (
            system_prompt if system_prompt is not None else load_system_prompt(prompt_version)
        )

    def run(self, incident_id: str, *, run_id: str | None = None) -> RunResult:
        """运行一次匿名事件调查；输入 incident_id，返回终态、诊断、证据与用量。"""
        run_id = run_id if run_id is not None else f"r-{uuid.uuid4().hex[:12]}"
        started = time.monotonic()
        public = self.replay.incident(incident_id)

        # 1. 本次调查独占的状态：网关、证据库、用量、事件都只属于这一次 run。
        evidence = EvidenceRegistry()
        gateway = ToolGateway(self.replay, rank_variant=self.rank_variant, evidence=evidence)
        usage = RunUsage()
        events: list[RunEvent] = []
        _event(events, "run_started", {
            "run_id": run_id,
            "incident_id": incident_id,
            "prompt_version": self.prompt_version,
            "rank_variant": self.rank_variant,
        })

        # 2. 固定规则初筛：只产生规则候选，不当作模型结论。
        screening = gateway.call(
            run_id=run_id,
            incident_id=incident_id,
            tool="rank_anomalies",
            arguments={"top_k": self.budget.screening_top_k},
        )
        usage.screening_tool_calls += 1
        self._record_screening_event(events, screening)

        messages = self._initial_messages(public, screening)
        seen_calls: dict[tuple[str, str], ToolCallOutcome] = {}
        consecutive_repeats = 0
        format_errors = 0
        diagnosis: Diagnosis | None = None

        # 3. 每轮处理一个动作。继续调查或纠错用 continue，结束时记录原因再 break。
        while True:
            reason = self._budget_stop_reason(usage, messages, started)
            if reason is not None:
                stop_reason = reason
                break
            reply, request_stop = self._request_model(messages, usage, events, started)
            if reply is None:
                stop_reason = request_stop
                break

            try:
                action = parse_action(reply.text)
            except ActionParseError as exc:
                self._append_assistant_message(messages, reply.text)
                format_errors += 1
                stop_reason = self._handle_format_error(
                    str(exc), format_errors, messages, usage, events
                )
                if stop_reason is not None:
                    break
                continue

            if isinstance(action, ToolAction):
                # tool：模型决定查哪个工具，网关负责校验和执行。
                if usage.budget_exceeded:
                    self._append_assistant_message(messages, reply.text)
                    stop_reason = "token_budget_exceeded"
                    break
                if usage.tool_calls >= self.budget.max_tool_calls:
                    stop_reason = "tool_budget"
                    break
                usage.tool_calls += 1
                self._append_assistant_message(messages, reply.text)
                call_key = (action.tool, _normalize_arguments(action.arguments))
                cached = seen_calls.get(call_key)
                if cached is not None:
                    consecutive_repeats += 1
                    if consecutive_repeats >= self.budget.max_consecutive_repeats:
                        stop_reason = "repeated_query"
                        break
                    _event(events, "tool_reused", {
                        "tool_call_id": cached.tool_call_id,
                        "tool": action.tool,
                        "arguments": _bounded_arguments(action.arguments),
                    })
                    self._append_tool_message(
                        messages, action, cached, reused=True, usage=usage
                    )
                    continue

                outcome = gateway.call(
                    run_id=run_id,
                    incident_id=incident_id,
                    tool=action.tool,
                    arguments=action.arguments,
                )
                usage.executed_tool_calls += 1
                consecutive_repeats = 0
                # 只缓存 ok / empty 的有效结果；非法调用必须按同样规则计入纠错次数。
                if outcome.result.status in VALID_CACHE_STATUSES:
                    seen_calls[call_key] = outcome
                self._record_tool_event(events, action, outcome)
                self._append_tool_message(
                    messages, action, outcome, reused=False, usage=usage
                )
                if outcome.result.status == "invalid_args":
                    format_errors += 1
                    if format_errors > self.budget.max_format_errors:
                        _event(events, "format_feedback", {
                            "message": "工具参数校验失败且已达到格式修正上限",
                            "final": True,
                        })
                        stop_reason = "invalid_output"
                        break
                continue

            # final 可以是诊断（diagnosed）或主动拒答（abstained），两者都要核验引用。
            self._append_assistant_message(messages, reply.text)
            try:
                diagnosis = self._build_diagnosis(action, run_id, gateway, public, events)
            except (EvidenceError, ValidationError) as exc:
                format_errors += 1
                message = _validation_summary(exc) if isinstance(exc, ValidationError) else str(exc)
                stop_reason = self._handle_format_error(
                    message, format_errors, messages, usage, events
                )
                if stop_reason is not None:
                    break
                continue
            stop_reason = "token_budget_exceeded" if usage.budget_exceeded else "final"
            break

        # 4. 只有没拿到合法 final 时才降级，保留初筛候选，首选服务留空。
        if diagnosis is None:
            diagnosis = self._degraded_diagnosis(screening, public, stop_reason)
        elapsed_ms = (time.monotonic() - started) * 1000.0
        self._record_finished_event(events, diagnosis, stop_reason, usage)
        return RunResult(
            run_id=run_id,
            incident_id=incident_id,
            status=diagnosis.status,
            stop_reason=stop_reason,
            diagnosis=diagnosis,
            degraded=diagnosis.status == "degraded",
            usage=usage,
            elapsed_ms=elapsed_ms,
            evidence=evidence.all_evidence(),
            events=tuple(events),
            budget_exceeded=usage.budget_exceeded,
        )

    # ---- 消息、预算与诊断细节。记录事件的方法集中在类的末尾。----

    def _initial_messages(
        self, public: PublicIncident, screening: ToolCallOutcome
    ) -> list[dict[str, str]]:
        windows = {
            name: window_payload(window) for name, window in public.windows.items()
        }
        screening_result = screening.result.to_dict()
        payload = {
            "event": {"incident_id": public.incident_id, "alert_text": public.alert_text},
            "windows": windows,
            "visible_services": list(public.visible_services),
            "budget": {
                "max_tool_calls": self.budget.max_tool_calls,
                "max_model_requests": self.budget.max_model_requests,
                "max_total_tokens": self.budget.max_total_tokens,
                "max_wall_seconds": self.budget.max_wall_seconds,
            },
            "screening": {
                "tool_call_id": screening.tool_call_id,
                "status": screening_result["status"],
                "result": screening_result,
            },
        }
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]

    def _budget_stop_reason(
        self, usage: RunUsage, messages: list[dict[str, Any]], started: float
    ) -> str | None:
        if usage.budget_exceeded:
            return "token_budget_exceeded"
        if usage.model_attempts >= self.budget.max_model_requests:
            return "model_budget"
        if time.monotonic() - started >= self.budget.max_wall_seconds:
            return "time_budget"
        request_tokens = _estimate_messages_tokens(messages)
        if (
            usage.total_tokens() + request_tokens + self.budget.reserve_final_tokens
            > self.budget.max_total_tokens
        ):
            return "token_budget"
        return None

    def _request_model(
        self,
        messages: list[dict[str, Any]],
        usage: RunUsage,
        events: list[RunEvent],
        started: float,
    ) -> tuple[ModelReply | None, str]:
        """发送一轮模型请求；适配器每次只发一次，这里最多重试一次瞬时故障。"""
        attempts_this_round = 0
        while True:
            if usage.model_attempts >= self.budget.max_model_requests:
                if attempts_this_round == 0:
                    return None, "model_budget"
                usage.model_requests += 1
                _event(events, "model_retry_stopped", {
                    "reason": "model_budget", "attempts": attempts_this_round,
                })
                return None, "model_budget"
            remaining_s = self.budget.max_wall_seconds - (time.monotonic() - started)
            if remaining_s <= 0:
                if attempts_this_round == 0:
                    return None, "time_budget"
                usage.model_requests += 1
                _event(events, "model_retry_stopped", {
                    "reason": "time_budget", "attempts": attempts_this_round,
                })
                return None, "time_budget"
            request_tokens = _estimate_messages_tokens(messages)
            output_limit = (
                self.budget.max_total_tokens - usage.total_tokens()
                - request_tokens - self.budget.reserve_final_tokens
            )
            if output_limit <= 0:
                if attempts_this_round == 0:
                    return None, "token_budget"
                usage.model_requests += 1
                _event(events, "model_retry_stopped", {
                    "reason": "token_budget", "attempts": attempts_this_round,
                })
                return None, "token_budget"

            timeout_s = min(self.budget.model_timeout_s, remaining_s)
            usage.model_attempts += 1
            attempts_this_round += 1
            call_started = time.monotonic()
            try:
                reply = _complete_with_timeout(self.model, messages, timeout_s, output_limit)
            except ModelWaitTimeout:
                # 请求未确认终止：不重试，停止并单列该次尝试。
                usage.model_requests += 1
                usage.uncertain_attempts += 1
                usage.estimated_input_tokens += request_tokens
                usage.usage_missing_requests += 1
                _event(events, "model_called", {
                    "request_number": usage.model_requests,
                    "attempt": attempts_this_round,
                    "max_tokens": output_limit,
                    "error": "wait_timeout",
                    "uncertain": True,
                    "estimated_input_tokens": request_tokens,
                })
                return None, "model_timeout"
            except TimeoutError as exc:
                can_retry = self._record_failed_attempt(
                    events, usage, request_tokens, output_limit,
                    "timeout", type(exc).__name__, attempts_this_round, exc,
                )
                if can_retry:
                    continue
                usage.model_requests += 1
                return None, "model_timeout"
            except Exception as exc:  # 模型适配层的失败只记录类名，不把细节暴露给模型
                can_retry = self._record_failed_attempt(
                    events, usage, request_tokens, output_limit,
                    "error", type(exc).__name__, attempts_this_round, exc,
                )
                if can_retry:
                    continue
                usage.model_requests += 1
                return None, "model_error"

            usage.model_requests += 1
            measured_latency_ms = (time.monotonic() - call_started) * 1000.0
            usage_record: dict[str, Any]
            if reply.usage is not None:
                usage.input_tokens += reply.usage.input_tokens
                usage.output_tokens += reply.usage.output_tokens
                usage_record = {
                    "input_tokens": reply.usage.input_tokens,
                    "output_tokens": reply.usage.output_tokens,
                    "estimated": False,
                }
            else:
                estimated_output = _estimate_tokens(reply.text)
                usage.estimated_input_tokens += request_tokens
                usage.estimated_output_tokens += estimated_output
                usage.usage_missing_requests += 1
                usage_record = {
                    "input_tokens": request_tokens,
                    "output_tokens": estimated_output,
                    "estimated": True,
                }
            # 返回后立即核账：真实用量已经超支就保留结果并标超预算。
            if usage.total_tokens() > self.budget.max_total_tokens:
                usage.budget_exceeded = True
            _event(events, "model_called", {
                "request_number": usage.model_requests,
                "attempt": attempts_this_round,
                "max_tokens": output_limit,
                "latency_ms": reply.latency_ms if reply.latency_ms is not None else measured_latency_ms,
                "usage": usage_record,
                "budget_exceeded": usage.budget_exceeded,
            })
            return reply, ""

    def _record_failed_attempt(
        self,
        events: list[RunEvent],
        usage: RunUsage,
        request_tokens: int,
        output_limit: int,
        error: str,
        error_type: str,
        attempt: int,
        exc: Exception,
    ) -> bool:
        """记录失败发送；返回是否允许这一轮再发一次瞬时重试。"""
        retryable = bool(getattr(exc, "retryable", False))
        # 失败尝试的实际用量未知：按保守输入估算计入，并单独标记缺失。
        usage.estimated_input_tokens += request_tokens
        usage.usage_missing_requests += 1
        _event(events, "model_called", {
            "request_number": usage.model_requests + 1,
            "attempt": attempt,
            "max_tokens": output_limit,
            "error": error,
            "error_type": error_type,
            "retryable": retryable,
            "estimated_input_tokens": request_tokens,
        })
        return retryable and attempt == 1

    def _handle_format_error(
        self,
        message: str,
        format_errors: int,
        messages: list[dict[str, Any]],
        usage: RunUsage,
        events: list[RunEvent],
    ) -> str | None:
        """格式/引用错误：最多让模型修正一次；超过上限返回停止原因。"""
        clipped = _clip(message, MAX_ERROR_CHARS)
        if format_errors > self.budget.max_format_errors:
            _event(events, "format_feedback", {"message": clipped, "final": True})
            return "invalid_output"
        text = f"输出不符合协议：{clipped}。请修正后只输出一个合法 JSON 动作。"
        feedback = json.dumps({
            "kind": "feedback",
            "message": _clip(text, MAX_FEEDBACK_CHARS),
            "remaining": _remaining_payload(usage, self.budget),
        }, ensure_ascii=False)
        _event(events, "format_feedback", {"message": clipped, "final": False})
        messages.append({"role": "user", "content": feedback})
        return None

    def _append_assistant_message(
        self, messages: list[dict[str, Any]], text: str
    ) -> None:
        """历史里不回显超长原始回复；超长时只保留字符数与短预览。"""
        if len(text) <= MAX_ASSISTANT_ECHO_CHARS:
            content = text
        else:
            content = json.dumps({
                "kind": "assistant_summary",
                "truncated": True,
                "original_chars": len(text),
                "preview": text[:MAX_ASSISTANT_PREVIEW_CHARS],
            }, ensure_ascii=False)
        messages.append({"role": "assistant", "content": content})

    def _append_tool_message(
        self,
        messages: list[dict[str, Any]],
        action: ToolAction,
        outcome: ToolCallOutcome,
        *,
        reused: bool,
        usage: RunUsage,
    ) -> None:
        if outcome.result.status == "invalid_args":
            error = outcome.result.data.get("error", "参数校验失败")
            payload: dict[str, Any] = {
                "kind": "tool_result",
                "tool_call_id": outcome.tool_call_id,
                "tool": action.tool,
                "status": "invalid_args",
                "argument_names": sorted(action.arguments.keys()),
                "error": _clip(str(error), MAX_FEEDBACK_CHARS),
                "hint": "请检查参数名、类型、长度和取值后重试",
                "remaining": _remaining_payload(usage, self.budget),
            }
        else:
            payload = {
                "kind": "tool_result",
                "tool_call_id": outcome.tool_call_id,
                "tool": action.tool,
                "arguments": _bounded_arguments(action.arguments),
                "reused": reused,
                "result": outcome.result.to_dict(),
                "remaining": _remaining_payload(usage, self.budget),
            }
        if reused:
            payload["reminder"] = "相同参数已执行过，本次复用已有结果；请换一个问题或基于已有结果给出结论。"
        messages.append({"role": "user", "content": json.dumps(payload, ensure_ascii=False)})

    def _build_diagnosis(
        self,
        action: FinalAction,
        run_id: str,
        gateway: ToolGateway,
        public: PublicIncident,
        events: list[RunEvent],
    ) -> Diagnosis:
        visible = set(public.visible_services)
        for service in action.candidates:
            if service not in visible:
                raise EvidenceError(f"候选服务不在当前可见范围: {service}")

        # 拒答也可以列出备选服务，但没有首选服务。
        preferred = None
        if action.status == "diagnosed":
            preferred = action.candidates[0]

        # 第一遍只核验。找到支持首选服务的证据后，仍要检查后面每条引用。
        has_supporting_evidence = False
        for claim in action.claims:
            for ref in claim.refs:
                binding = gateway.preview_observation(
                    run_id=run_id, tool_call_id=ref.tool_call_id, field=ref.field
                )
                if (
                    preferred is not None
                    and binding.service == preferred
                    and binding.supports_diagnosis
                    and binding.value is not None
                ):
                    has_supporting_evidence = True

        if preferred is not None and not has_supporting_evidence:
            raise EvidenceError("diagnosed 需要至少一条支持首选服务的有效观测证据")

        # 第二遍才登记。这样即使最后一条引用有误，前面的引用也不会被写入。
        findings: list[Finding] = []
        for claim in action.claims:
            evidence_ids: list[str] = []
            for ref in claim.refs:
                evidence = gateway.register_observation(
                    run_id=run_id, tool_call_id=ref.tool_call_id, field=ref.field
                )
                evidence_ids.append(evidence.evidence_id)
                self._record_evidence_event(events, evidence)
            findings.append(Finding(claim=claim.claim, evidence_ids=evidence_ids))

        return Diagnosis(
            status=action.status,
            candidates=action.candidates,
            service=preferred,
            fault=action.fault,
            claims=findings,
            counter_evidence=action.counter_evidence,
            limitations=action.limitations,
            next_step=action.next_step,
        )

    def _degraded_diagnosis(
        self, screening: ToolCallOutcome, public: PublicIncident, stop_reason: str
    ) -> Diagnosis:
        visible = set(public.visible_services)
        candidates: list[str] = []
        for item in screening.result.data.get("candidates", []):
            if not isinstance(item, dict):
                continue
            service = item.get("service")
            if isinstance(service, str) and service in visible and service not in candidates:
                candidates.append(service)
            if len(candidates) >= 3:
                break
        return Diagnosis(
            status="degraded",
            candidates=candidates,
            service=None,
            fault="unknown",
            claims=[],
            counter_evidence=[],
            limitations=[f"运行降级：{stop_reason}；候选来自规则初筛，未经模型确认"],
            next_step=None,
        )

    # 以下方法只记录事件，首读可跳过。
    def _record_screening_event(
        self, events: list[RunEvent], screening: ToolCallOutcome
    ) -> None:
        screening_result = screening.result.to_dict()
        _event(events, "screening_finished", {
            "tool_call_id": screening.tool_call_id,
            "status": screening_result["status"],
            "top_k": self.budget.screening_top_k,
            "rank_variant": self.rank_variant,
            "candidates": [
                item.get("service")
                for item in screening.result.data.get("candidates", [])
                if isinstance(item, dict)
            ],
            "result": screening_result,
        })

    def _record_tool_event(
        self, events: list[RunEvent], action: ToolAction, outcome: ToolCallOutcome
    ) -> None:
        result = outcome.result.to_dict()
        if result["status"] == "invalid_args":
            payload: dict[str, Any] = {
                "tool_call_id": outcome.tool_call_id,
                "tool": action.tool,
                "arguments": _bounded_arguments(action.arguments),
                "argument_names": sorted(action.arguments.keys()),
                "reused": False,
                "status": "invalid_args",
                "error": _event_text(str(result["data"].get("error", "")), MAX_ERROR_CHARS),
                "warnings": [_event_text(w) for w in result["warnings"]],
                "truncated": result["meta"]["truncated"],
                "token_estimate": result["meta"]["token_estimate"],
            }
        else:
            payload = {
                "tool_call_id": outcome.tool_call_id,
                "tool": action.tool,
                "arguments": _bounded_arguments(action.arguments),
                "reused": False,
                "status": result["status"],
                "warnings": [_event_text(w) for w in result["warnings"]],
                "truncated": result["meta"]["truncated"],
                "token_estimate": result["meta"]["token_estimate"],
                "result": result,
            }
        _event(events, "tool_called", payload)

    def _record_evidence_event(self, events: list[RunEvent], evidence: Evidence) -> None:
        _event(events, "evidence_registered", {
            "evidence_id": evidence.evidence_id,
            "tool_call_id": evidence.tool_call_id,
            "tool": evidence.tool,
            "field": evidence.field,
            "service": evidence.service,
            "window": evidence.window,
            "baseline_window": evidence.baseline_window,
            "unit": evidence.unit,
            "value": evidence.value,
            "sample_count": evidence.sample_count,
            "quality": evidence.quality,
            "supports_diagnosis": evidence.supports_diagnosis,
        })

    def _record_finished_event(
        self, events: list[RunEvent], diagnosis: Diagnosis, stop_reason: str, usage: RunUsage
    ) -> None:
        _event(events, "run_finished", {
            "status": diagnosis.status,
            "stop_reason": stop_reason,
            "degraded": diagnosis.status == "degraded",
            "model_requests": usage.model_requests,
            "model_attempts": usage.model_attempts,
            "uncertain_attempts": usage.uncertain_attempts,
            "tool_calls": usage.tool_calls,
            "executed_tool_calls": usage.executed_tool_calls,
            "total_tokens": usage.total_tokens(),
            "budget_exceeded": usage.budget_exceeded,
        })


class ModelWaitTimeout(TimeoutError):
    """Runner 等待模型返回的墙钟超时；此时请求未确认终止，不重试。"""


class ModelLike(Protocol):
    """FakeModel 与 DeepSeek 适配器共用的模型接口。"""

    def complete(
        self, messages: list[dict[str, Any]], *, max_tokens: int | None = None
    ) -> ModelReply:
        ...


@dataclass(frozen=True)
class RunBudget:
    """B 组单 Agent 的全局预算；每一项都计入失败、重试与纠错。"""

    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS
    max_model_requests: int = DEFAULT_MAX_MODEL_REQUESTS
    max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS
    max_wall_seconds: float = DEFAULT_MAX_WALL_SECONDS
    model_timeout_s: float = DEFAULT_MODEL_TIMEOUT_S
    reserve_final_tokens: int = DEFAULT_RESERVE_FINAL_TOKENS
    max_format_errors: int = DEFAULT_MAX_FORMAT_ERRORS
    max_consecutive_repeats: int = DEFAULT_MAX_CONSECUTIVE_REPEATS
    screening_top_k: int = DEFAULT_SCREENING_TOP_K

    def __post_init__(self) -> None:
        if self.max_tool_calls < 1 or self.max_model_requests < 1:
            raise ValueError("工具调用与模型请求预算必须 >= 1")
        if self.max_total_tokens < 1 or self.max_wall_seconds <= 0 or self.model_timeout_s <= 0:
            raise ValueError("token、墙钟与单次超时预算必须为正数")
        if self.max_format_errors < 0 or self.max_consecutive_repeats < 1:
            raise ValueError("格式修正与重复上限不合法")


@dataclass
class RunUsage:
    """一次运行的用量；model_requests 记轮数，model_attempts 记实际发送次数。

    缺失 usage 的请求单独记估计值，不伪装成零成本；实际响应超预算时保留真实用量并标
    budget_exceeded，不把超支结果当成预算内结果。
    """

    model_requests: int = 0
    model_attempts: int = 0
    uncertain_attempts: int = 0
    tool_calls: int = 0
    executed_tool_calls: int = 0
    screening_tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    usage_missing_requests: int = 0
    budget_exceeded: bool = False

    def total_tokens(self) -> int:
        return (
            self.input_tokens + self.output_tokens
            + self.estimated_input_tokens + self.estimated_output_tokens
        )


@dataclass(frozen=True)
class RunEvent:
    """一次运行内按顺序编号的事件：工具、证据、模型调用与终态。"""

    seq: int
    kind: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class RunResult:
    """Runner 的最终结果；degraded=True 表示候选来自规则初筛，不是模型命中。"""

    run_id: str
    incident_id: str
    status: str
    stop_reason: str
    diagnosis: Diagnosis
    degraded: bool
    usage: RunUsage
    elapsed_ms: float
    evidence: tuple[Evidence, ...]
    events: tuple[RunEvent, ...]
    budget_exceeded: bool = False


class ActionParseError(ValueError):
    """模型输出不符合动作协议。"""


def _complete_with_timeout(
    model: ModelLike,
    messages: list[dict[str, Any]],
    timeout_s: float,
    max_tokens: int,
) -> ModelReply:
    """限制单次模型请求的等待时间。

    区分“等待超时”（future 尚未结束）与“调用已结束并抛出 TimeoutError”，
    后者保留模型异常上的属性（如 retryable），由调用方决定是否重试。
    """
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(model.complete, messages, max_tokens=max_tokens)
    try:
        reply = future.result(timeout=timeout_s)
    except TimeoutError as exc:
        finished = future.done()
        executor.shutdown(wait=False, cancel_futures=True)
        if not finished:
            raise ModelWaitTimeout("等待模型返回超时") from exc
        raise
    except Exception:
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    executor.shutdown(wait=True)
    return reply


def parse_action(text: str) -> ToolAction | FinalAction:
    """解析模型的一轮输出：只接受 tool 或 final 两种动作，未知字段直接拒绝。"""
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ActionParseError("不是合法 JSON") from exc
    if not isinstance(payload, dict):
        raise ActionParseError("必须是一个 JSON 对象")
    kind = payload.get("kind")
    try:
        if kind == "tool":
            return ToolAction.model_validate(payload)
        if kind == "final":
            return FinalAction.model_validate(payload)
    except ValidationError as exc:
        raise ActionParseError(_validation_summary(exc)) from exc
    raise ActionParseError("kind 必须是 tool 或 final")


def _validation_summary(error: ValidationError) -> str:
    parts: list[str] = []
    for item in error.errors():
        loc = ".".join(str(part)[:32] for part in item.get("loc", ())) or "action"
        message = str(item.get("msg", ""))[:120]
        if message.startswith("Value error, "):
            message = message[len("Value error, "):]
        parts.append(f"{loc}: {message}" if message else loc)
    return "输出不符合协议: " + "; ".join(list(dict.fromkeys(parts))[:3])


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return math.ceil(len(text) / CHARS_PER_TOKEN_ESTIMATE)


def _estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    text = json.dumps(messages, ensure_ascii=False, default=str)
    return _estimate_tokens(text)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _normalize_arguments(arguments: dict[str, Any]) -> str:
    return json.dumps(arguments, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _bounded_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """事件与模型消息里的参数摘要：有效短参数保留原值，超长参数只留名字与长度。"""
    text = _normalize_arguments(arguments)
    if len(text) <= MAX_EVENT_ARGUMENT_CHARS:
        return json.loads(text)
    return {
        "_truncated": True,
        "original_chars": len(text),
        "argument_names": sorted(arguments.keys()),
    }


def _event(events: list[RunEvent], kind: str, payload: dict[str, Any]) -> None:
    events.append(RunEvent(seq=len(events) + 1, kind=kind, payload=payload))


def _event_text(value: str, limit: int = MAX_EVENT_TEXT_CHARS) -> str:
    return _clip(value, limit)


def _remaining_payload(usage: RunUsage, budget: RunBudget) -> dict[str, int]:
    return {
        "tool_calls": max(budget.max_tool_calls - usage.tool_calls, 0),
        "model_requests": max(budget.max_model_requests - usage.model_attempts, 0),
        "tokens": max(budget.max_total_tokens - usage.total_tokens(), 0),
    }
