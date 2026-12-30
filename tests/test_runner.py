"""M2.2 Runner 测试：正常闭环、自主换路、格式修正、重复、预算、超时与引用核验。"""

from __future__ import annotations

import json
import time
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from ops_rca.contracts import ModelReply, TokenUsage
from ops_rca.deepseek import ModelTimeout, ModelUnavailable
from ops_rca.fake_model import FakeModel, FakeReply
from ops_rca.replay import Replay
from ops_rca.runner import ActionParseError, RunBudget, Runner, parse_action

SECRET_CASE = "SECRET_CASE_MARKER_9f3"
SECRET_SERVICE = "SECRET_SERVICE_MARKER_7a2"
SECRET_FAULT = "SECRET_FAULT_MARKER_5c1"


def _tool(tool: str, arguments: dict[str, Any] | None = None) -> str:
    return json.dumps(
        {"kind": "tool", "tool": tool, "arguments": arguments or {}}, ensure_ascii=False
    )


def _final(
    status: str,
    candidates: list[str] | None = None,
    fault: str = "unknown",
    claims: list[dict[str, Any]] | None = None,
    **extra: Any,
) -> str:
    payload = {
        "kind": "final",
        "status": status,
        "candidates": candidates or [],
        "fault": fault,
        "claims": claims or [],
        **extra,
    }
    return json.dumps(payload, ensure_ascii=False)


def _metrics() -> pd.DataFrame:
    return pd.DataFrame({
        "time": [700, 800, 900, 1000, 1030, 1059],
        "checkoutservice_cpu": [1.0, 2.0, 3.0, 7.0, 8.0, 9.0],
        "frontend_latency-90": [0.5, 0.5, 0.5, 0.7, 0.7, 0.7],
    })


def _logs(payment_matches: bool = True) -> pd.DataFrame:
    messages = ["payment failed", "payment retry"] if payment_matches else ["request started", "request ok"]
    return pd.DataFrame({
        "timestamp": [1000, 1005],
        "container_name": ["checkoutservice", "checkoutservice"],
        "message": messages,
    })


def _build(tmp_path, write_raw_dataset, name: str, *, payment_matches: bool = True):
    raw_dir = tmp_path / name
    write_raw_dataset(raw_dir, [{
        "case_id": SECRET_CASE,
        "root_cause_service": SECRET_SERVICE,
        "fault": "cpu",
        "fault_description": SECRET_FAULT,
        "metrics": _metrics(),
        "logs": _logs(payment_matches),
    }])
    replay = Replay(raw_dir, limit=1)
    return replay, replay.incident_ids()[0], raw_dir


def _usage(inp: int, out: int) -> TokenUsage:
    return TokenUsage(input_tokens=inp, output_tokens=out)


def _assert_requests_clean(model: Any, raw_dir) -> None:
    markers = [SECRET_CASE, SECRET_SERVICE, SECRET_FAULT, str(raw_dir)]
    forbidden_keys = ("root_cause_service", "fault_description", "case_id")
    for messages in model.calls:
        text = json.dumps(messages, ensure_ascii=False, default=str)
        for marker in markers:
            assert marker not in text
        for key in forbidden_keys:
            assert key not in text


def _last_tool_result(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        try:
            payload = json.loads(message.get("content", ""))
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(payload, dict) and payload.get("kind") == "tool_result":
            return payload
    return None


def test_runner_full_flow_registers_evidence_and_diagnoses(tmp_path, write_raw_dataset) -> None:
    replay, incident_id, raw_dir = _build(tmp_path, write_raw_dataset, "raw_full")
    replies = [
        FakeReply(
            _tool("compare_metrics", {
                "service": "checkoutservice", "metrics": ["cpu"], "window": "observation",
            }),
            usage=_usage(100, 20),
        ),
        FakeReply(
            _tool("search_logs", {
                "service": "checkoutservice", "window": "observation", "keywords": ["payment"],
            }),
            usage=_usage(120, 25),
        ),
        FakeReply(
            _final("diagnosed", ["checkoutservice"], "cpu", [
                {
                    "claim": "CPU 在观察窗升高",
                    "refs": [{"tool_call_id": "c2", "field": "metrics.0.change.delta_mean"}],
                },
                {
                    "claim": "日志里有 payment 命中",
                    "refs": [{"tool_call_id": "c3", "field": "total_matches"}],
                },
            ]),
            usage=_usage(130, 30),
        ),
    ]
    model = FakeModel(replies)
    result = Runner(replay, model).run(incident_id, run_id="r-full-1")

    assert result.status == "diagnosed"
    assert result.stop_reason == "final"
    assert result.degraded is False
    assert result.diagnosis.service == "checkoutservice"
    assert result.diagnosis.fault == "cpu"
    assert [claim.evidence_ids for claim in result.diagnosis.claims] == [["e1"], ["e2"]]
    assert len(result.evidence) == 2
    first, second = result.evidence
    assert first.field == "metrics.0.change.delta_mean"
    assert first.service == "checkoutservice"
    assert first.window == (1000, 1060)
    assert first.baseline_window == (700, 1000)
    assert first.value == 6.0
    assert second.field == "total_matches"
    assert second.service == "checkoutservice"
    assert second.value == 2

    assert result.usage.model_requests == 3
    assert result.usage.model_attempts == 3
    assert result.usage.tool_calls == 2
    assert result.usage.executed_tool_calls == 2
    assert result.usage.screening_tool_calls == 1
    assert result.usage.input_tokens == 350
    assert result.usage.output_tokens == 75
    assert result.usage.usage_missing_requests == 0

    assert len(model.calls) == 3
    assert "c2" in model.calls[1][-1]["content"]
    assert "c3" in model.calls[2][-1]["content"]
    assert json.loads(model.calls[0][1]["content"])["screening"]["tool_call_id"] == "c1"
    kinds = [event.kind for event in result.events]
    assert "screening_finished" in kinds
    screening_event = next(event for event in result.events if event.kind == "screening_finished")
    assert screening_event.payload["top_k"] == 3
    assert screening_event.payload["rank_variant"] == "a0"
    assert screening_event.payload["result"]["data"]["candidates"]
    assert kinds.count("tool_called") == 2
    assert kinds.count("evidence_registered") == 2
    assert kinds[-1] == "run_finished"
    _assert_requests_clean(model, raw_dir)


class _LogsDecisionModel:
    """根据日志观测决定继续诊断还是提前拒答，证明动作会随结果变化。"""

    def __init__(self) -> None:
        self.calls: list[Any] = []

    def complete(
        self, messages: list[dict[str, Any]], *, max_tokens: int | None = None
    ) -> ModelReply:
        self.calls.append(json.loads(json.dumps(messages, ensure_ascii=False)))
        last = _last_tool_result(messages)
        if last is None:
            return ModelReply(text=_tool("search_logs", {
                "service": "checkoutservice", "window": "observation", "keywords": ["payment"],
            }))
        call_id = last["tool_call_id"]
        total_matches = last["result"]["data"]["total_matches"]
        if total_matches > 0:
            return ModelReply(text=_final("diagnosed", ["checkoutservice"], "unknown", [
                {"claim": "日志命中 payment", "refs": [{"tool_call_id": call_id, "field": "total_matches"}]},
            ]))
        return ModelReply(text=_final("abstained", ["checkoutservice"], "unknown", [
            {"claim": "日志没有命中 payment", "refs": [{"tool_call_id": call_id, "field": "total_matches"}]},
        ]))


def test_runner_actions_follow_observations(tmp_path, write_raw_dataset) -> None:
    matching = _build(tmp_path, write_raw_dataset, "raw_match")
    model_a = _LogsDecisionModel()
    result_a = Runner(matching[0], model_a).run(matching[1])
    assert result_a.status == "diagnosed"
    assert result_a.diagnosis.service == "checkoutservice"
    assert result_a.evidence[0].field == "total_matches"
    assert result_a.evidence[0].value == 2

    no_match = _build(tmp_path, write_raw_dataset, "raw_nomatch", payment_matches=False)
    model_b = _LogsDecisionModel()
    result_b = Runner(no_match[0], model_b).run(no_match[1])
    assert result_b.status == "abstained"
    assert result_b.degraded is False
    assert result_b.diagnosis.service is None
    assert result_b.evidence[0].value == 0
    assert result_b.evidence[0].window == (1000, 1060)
    assert len(model_b.calls) == 2
    _assert_requests_clean(model_a, matching[2])
    _assert_requests_clean(model_b, no_match[2])


def test_runner_invalid_output_gets_one_correction(tmp_path, write_raw_dataset) -> None:
    replay, incident_id, raw_dir = _build(tmp_path, write_raw_dataset, "raw_fix")
    model = FakeModel([
        FakeReply("这不是 JSON"),
        FakeReply(_final("abstained", [], "unknown", [])),
    ])
    result = Runner(replay, model).run(incident_id)
    assert result.status == "abstained"
    assert result.stop_reason == "final"
    assert result.usage.model_requests == 2
    feedback = json.loads(model.calls[1][-1]["content"])
    assert feedback["kind"] == "feedback"
    assert "输出不符合协议" in feedback["message"]
    formats = [event for event in result.events if event.kind == "format_feedback"]
    assert len(formats) == 1 and formats[0].payload["final"] is False
    _assert_requests_clean(model, raw_dir)


def test_runner_second_invalid_output_degrades(tmp_path, write_raw_dataset) -> None:
    replay, incident_id, _ = _build(tmp_path, write_raw_dataset, "raw_bad2")
    model = FakeModel([FakeReply("不是 JSON"), FakeReply("还是不是 JSON")])
    result = Runner(replay, model).run(incident_id)
    assert result.status == "degraded"
    assert result.stop_reason == "invalid_output"
    assert result.degraded is True
    assert result.diagnosis.service is None
    assert result.diagnosis.candidates == ["checkoutservice"]
    assert result.usage.model_requests == 2


def test_runner_consecutive_duplicate_queries_stop(tmp_path, write_raw_dataset) -> None:
    replay, incident_id, _ = _build(tmp_path, write_raw_dataset, "raw_repeat")
    model = FakeModel([
        FakeReply(_tool("list_services")),
        FakeReply(_tool("list_services")),
        FakeReply(_tool("list_services")),
    ])
    result = Runner(replay, model).run(incident_id)
    assert result.stop_reason == "repeated_query"
    assert result.status == "degraded"
    assert result.usage.tool_calls == 3
    assert result.usage.executed_tool_calls == 1
    assert result.usage.model_requests == 3
    assert result.usage.model_attempts == 3
    kinds = [event.kind for event in result.events]
    assert kinds.count("tool_called") == 1
    assert kinds.count("tool_reused") == 1


def test_runner_tool_and_model_budgets_stop(tmp_path, write_raw_dataset) -> None:
    replay, incident_id, _ = _build(tmp_path, write_raw_dataset, "raw_budget")
    tool_budget = RunBudget(max_tool_calls=1)
    model = FakeModel([
        FakeReply(_tool("list_services")),
        FakeReply(_tool("search_logs", {"service": "checkoutservice"})),
    ])
    result = Runner(replay, model, budget=tool_budget).run(incident_id)
    assert result.stop_reason == "tool_budget"
    assert result.status == "degraded"
    assert result.usage.executed_tool_calls == 1

    model_budget = RunBudget(max_model_requests=1)
    model = FakeModel([FakeReply(_tool("list_services"))])
    result = Runner(replay, model, budget=model_budget).run(incident_id)
    assert result.stop_reason == "model_budget"
    assert result.usage.model_requests == 1

    token_budget = RunBudget(max_total_tokens=100)
    model = FakeModel([])
    result = Runner(replay, model, budget=token_budget).run(incident_id)
    assert result.stop_reason == "token_budget"
    assert result.usage.model_requests == 0
    assert model.calls == []

    # 初筛正好耗尽整次调查的时间。只替换 Runner 的时钟，测试无需等待。
    model = FakeModel([])
    with patch("ops_rca.runner.time") as clock:
        clock.monotonic.side_effect = [0.0, 1.0, 1.0]  # 开始、检查预算、收尾
        result = Runner(replay, model, budget=RunBudget(max_wall_seconds=1)).run(incident_id)
    assert result.stop_reason == "time_budget"
    assert result.status == "degraded"
    assert result.usage.model_attempts == 0
    assert model.calls == []


def test_runner_timeout_and_missing_usage_are_recorded(tmp_path, write_raw_dataset) -> None:
    replay, incident_id, _ = _build(tmp_path, write_raw_dataset, "raw_timeout")
    timeout_model = FakeModel([FakeReply(text="", timeout=True)])
    result = Runner(replay, timeout_model, budget=RunBudget(model_timeout_s=1)).run(incident_id)
    assert result.stop_reason == "model_timeout"
    assert result.status == "degraded"
    assert result.usage.usage_missing_requests == 1

    no_usage = FakeModel([
        FakeReply(_tool("list_services"), usage=None),
        FakeReply(_final("abstained", [], "unknown", []), usage=None),
    ])
    result = Runner(replay, no_usage).run(incident_id)
    assert result.status == "abstained"
    assert result.usage.input_tokens == 0
    assert result.usage.output_tokens == 0
    assert result.usage.estimated_input_tokens > 0
    assert result.usage.estimated_output_tokens > 0
    assert result.usage.usage_missing_requests == 2
    assert result.usage.total_tokens() > 0


class _SlowModel:
    def __init__(self, delay_s: float) -> None:
        self.delay_s = delay_s
        self.calls: list[Any] = []

    def complete(
        self, messages: list[dict[str, Any]], *, max_tokens: int | None = None
    ) -> ModelReply:
        time.sleep(self.delay_s)
        return ModelReply(text=_final("abstained", [], "unknown", []))


def test_runner_enforces_per_request_timeout(tmp_path, write_raw_dataset) -> None:
    replay, incident_id, _ = _build(tmp_path, write_raw_dataset, "raw_slow")
    model = _SlowModel(delay_s=0.3)
    budget = RunBudget(model_timeout_s=0.05, max_wall_seconds=5)
    result = Runner(replay, model, budget=budget).run(incident_id)
    assert result.stop_reason == "model_timeout"
    assert result.status == "degraded"
    assert result.usage.model_requests == 1
    assert result.usage.model_attempts == 1
    assert result.usage.uncertain_attempts == 1
    assert result.usage.usage_missing_requests == 1


def test_runner_forged_reference_is_corrected(tmp_path, write_raw_dataset) -> None:
    replay, incident_id, _ = _build(tmp_path, write_raw_dataset, "raw_ref")
    model = FakeModel([
        FakeReply(_final("diagnosed", ["checkoutservice"], "cpu", [
            {"claim": "伪造引用", "refs": [{"tool_call_id": "c999", "field": "total_matches"}]},
        ])),
        FakeReply(_final("diagnosed", ["checkoutservice"], "cpu", [
            {"claim": "使用初筛分数", "refs": [{"tool_call_id": "c1", "field": "candidates.0.score"}]},
        ])),
    ])
    result = Runner(replay, model).run(incident_id)
    assert result.status == "diagnosed"
    assert result.stop_reason == "final"
    assert result.evidence[0].field == "candidates.0.score"
    assert result.evidence[0].window == (1000, 1060)
    assert result.evidence[0].baseline_window == (700, 1000)
    assert result.usage.model_requests == 2


def test_runner_diagnosed_without_supporting_evidence_is_rejected(tmp_path, write_raw_dataset) -> None:
    replay, incident_id, _ = _build(tmp_path, write_raw_dataset, "raw_nosupport")
    model = FakeModel([
        FakeReply(_final("diagnosed", ["checkoutservice"], "cpu", [])),
        FakeReply(_final("diagnosed", ["not_a_service"], "cpu", [])),
    ])
    result = Runner(replay, model).run(incident_id)
    assert result.status == "degraded"
    assert result.stop_reason == "invalid_output"
    assert result.usage.model_requests == 2
    first_feedback = json.loads(model.calls[1][-1]["content"])
    assert "需要至少一条支持首选服务的有效观测证据" in first_feedback["message"]


def test_runner_invalid_tool_args_counts_as_format_correction(tmp_path, write_raw_dataset) -> None:
    replay, incident_id, _ = _build(tmp_path, write_raw_dataset, "raw_badargs")
    model = FakeModel([
        FakeReply(_tool("compare_metrics", {"service": "checkoutservice", "metrics": ["no_such_metric"]})),
        FakeReply(_tool("list_services")),
        FakeReply(_final("abstained", [], "unknown", [])),
    ])
    result = Runner(replay, model).run(incident_id)
    assert result.status == "abstained"
    assert result.stop_reason == "final"
    assert result.usage.tool_calls == 2
    tool_event = next(event for event in result.events if event.kind == "tool_called")
    assert tool_event.payload["status"] == "invalid_args"

    model = FakeModel([
        FakeReply(_tool("compare_metrics", {"service": "checkoutservice", "metrics": ["no_such_metric"]})),
        FakeReply(_tool("compare_metrics", {"service": "checkoutservice", "metrics": ["bad_again"]})),
    ])
    result = Runner(replay, model).run(incident_id)
    assert result.stop_reason == "invalid_output"
    assert result.status == "degraded"
    assert result.usage.tool_calls == 2


def test_runner_weak_evidence_is_rejected_then_valid_evidence_accepted(
    tmp_path, write_raw_dataset
) -> None:
    replay, incident_id, _ = _build(tmp_path, write_raw_dataset, "raw_weak")
    weak = _final("diagnosed", ["checkoutservice"], "cpu", [
        {"claim": "只有服务名", "refs": [{"tool_call_id": "c1", "field": "candidates.0.service"}]},
    ])
    valid = _final("diagnosed", ["checkoutservice"], "cpu", [
        {"claim": "规则初筛异常分数", "refs": [{"tool_call_id": "c1", "field": "candidates.0.score"}]},
    ])
    model = FakeModel([FakeReply(weak), FakeReply(valid)])
    result = Runner(replay, model).run(incident_id)
    assert result.status == "diagnosed"
    assert result.stop_reason == "final"
    assert [evidence.field for evidence in result.evidence] == ["candidates.0.score"]
    assert result.evidence[0].supports_diagnosis is True
    formats = [event for event in result.events if event.kind == "format_feedback"]
    assert len(formats) == 1 and formats[0].payload["final"] is False
    assert "有效观测证据" in formats[0].payload["message"]
    assert result.usage.model_requests == 2
    assert result.usage.model_attempts == 2


def test_runner_two_weak_attempts_degrade_without_evidence(tmp_path, write_raw_dataset) -> None:
    replay, incident_id, _ = _build(tmp_path, write_raw_dataset, "raw_weak2")
    weak = _final("diagnosed", ["checkoutservice"], "cpu", [
        {"claim": "正常窗样本量", "refs": [{"tool_call_id": "c1", "field": "candidates.0.driver.normal_n"}]},
    ])
    model = FakeModel([FakeReply(weak), FakeReply(weak)])
    result = Runner(replay, model).run(incident_id)
    assert result.status == "degraded"
    assert result.stop_reason == "invalid_output"
    assert result.evidence == ()
    assert result.usage.model_requests == 2


def test_runner_rejected_final_does_not_leave_evidence(tmp_path, write_raw_dataset) -> None:
    replay, incident_id, _ = _build(tmp_path, write_raw_dataset, "raw_partial")
    first = _final("diagnosed", ["checkoutservice"], "cpu", [
        {"claim": "一好一坏引用", "refs": [
            {"tool_call_id": "c1", "field": "candidates.0.score"},
            {"tool_call_id": "c999", "field": "any"},
        ]},
    ])
    model = FakeModel([FakeReply(first), FakeReply(_final("abstained", [], "unknown", []))])
    result = Runner(replay, model).run(incident_id)
    assert result.status == "abstained"
    assert result.evidence == ()
    assert any(event.kind == "format_feedback" for event in result.events)


def test_runner_bounds_overlong_invalid_call_messages_and_events(
    tmp_path, write_raw_dataset
) -> None:
    replay, incident_id, _ = _build(tmp_path, write_raw_dataset, "raw_long")
    model = FakeModel([
        FakeReply(_tool("find_slow_traces", {"operation": "X" * 9000})),
        FakeReply(_final("abstained", [], "unknown", [])),
    ])
    result = Runner(replay, model).run(incident_id)
    assert result.status == "abstained"
    assert result.stop_reason == "final"
    sent = json.dumps(model.calls, ensure_ascii=False)
    assert "X" * 1000 not in sent
    second_request = model.calls[1]
    assert len(second_request[-2]["content"]) < 1000
    assert len(second_request[-1]["content"]) < 1000
    events_text = json.dumps(
        [{"kind": event.kind, "payload": event.payload} for event in result.events],
        ensure_ascii=False,
    )
    assert "X" * 1000 not in events_text
    tool_event = next(event for event in result.events if event.kind == "tool_called")
    assert tool_event.payload["status"] == "invalid_args"
    assert tool_event.payload["argument_names"] == ["operation"]


def test_runner_repeated_invalid_tool_stops_after_second_attempt(
    tmp_path, write_raw_dataset
) -> None:
    replay, incident_id, _ = _build(tmp_path, write_raw_dataset, "raw_invalid_same")
    model = FakeModel([
        FakeReply(_tool("no_tool")),
        FakeReply(_tool("no_tool")),
        FakeReply(_tool("list_services")),
        FakeReply(_final("abstained", [], "unknown", [])),
    ])
    result = Runner(replay, model).run(incident_id)
    assert result.status == "degraded"
    assert result.stop_reason == "invalid_output"
    assert result.usage.model_requests == 2
    assert result.evidence == ()


def test_runner_retries_transient_failure_once_and_counts_sends(
    tmp_path, write_raw_dataset
) -> None:
    replay, incident_id, _ = _build(tmp_path, write_raw_dataset, "raw_retry")
    model = FakeModel([
        ModelTimeout("timeout", attempts=1, retryable=True),
        FakeReply(_final("abstained", [], "unknown", [])),
    ])
    result = Runner(replay, model).run(incident_id)
    assert result.status == "abstained"
    assert result.stop_reason == "final"
    assert result.usage.model_requests == 1
    assert result.usage.model_attempts == 2
    assert len(model.calls) == 2

    non_retryable = FakeModel([
        ModelUnavailable("bad request", attempts=1, retryable=False),
        FakeReply(_final("abstained", [], "unknown", [])),
    ])
    result = Runner(replay, non_retryable).run(incident_id)
    assert result.stop_reason == "model_error"
    assert result.usage.model_attempts == 1
    assert len(non_retryable.calls) == 1

    budget = RunBudget(max_model_requests=1)
    limited = FakeModel([
        ModelUnavailable("http_503", attempts=1, retryable=True),
        FakeReply(_final("abstained", [], "unknown", [])),
    ])
    result = Runner(replay, limited, budget=budget).run(incident_id)
    assert result.stop_reason == "model_budget"
    assert result.usage.model_requests == 1
    assert result.usage.model_attempts == 1
    assert len(limited.calls) == 1


class _CaptureModel:
    def __init__(self, reply: ModelReply) -> None:
        self.reply = reply
        self.max_tokens: list[int | None] = []

    def complete(self, messages, *, max_tokens: int | None = None) -> ModelReply:
        self.max_tokens.append(max_tokens)
        return self.reply


def test_runner_limits_request_output_and_flags_actual_token_overrun(
    tmp_path, write_raw_dataset
) -> None:
    replay, incident_id, _ = _build(tmp_path, write_raw_dataset, "raw_token")
    reply = ModelReply(
        text=_final("abstained", [], "unknown", []),
        usage=_usage(2000, 4000),
    )
    model = _CaptureModel(reply)
    result = Runner(replay, model, budget=RunBudget(max_total_tokens=5000)).run(incident_id)
    assert result.status == "abstained"
    assert result.budget_exceeded is True
    assert result.stop_reason == "token_budget_exceeded"
    assert result.usage.input_tokens == 2000
    assert result.usage.output_tokens == 4000
    assert result.usage.total_tokens() == 6000
    assert result.usage.budget_exceeded is True
    assert len(model.max_tokens) == 1
    assert model.max_tokens[0] is not None
    assert 1 <= model.max_tokens[0] < 5000


def test_parse_action_rejects_unknown_fields() -> None:
    with pytest.raises(ActionParseError):
        parse_action(json.dumps({"kind": "tool", "tool": "list_services", "extra": True}))
    with pytest.raises(ActionParseError):
        parse_action(json.dumps({"kind": "finish", "status": "abstained"}))
    action = parse_action(json.dumps({"kind": "tool", "tool": "list_services"}))
    assert action.kind == "tool"
