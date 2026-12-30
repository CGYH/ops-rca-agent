"""M2.1a 数据契约测试：有效消息通过，跨字段/取值错误被拒绝。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ops_rca.contracts import (
    Decision,
    Diagnosis,
    Evidence,
    EvidenceDraft,
    Finding,
    ModelReply,
    TaskAssignment,
    TokenUsage,
    ToolRequest,
    WorkerResult,
)


def _diagnosis(**overrides):
    data = {
        "status": "diagnosed",
        "candidates": ["checkoutservice", "emailservice"],
        "service": "checkoutservice",
        "fault": "cpu",
        "claims": [{"claim": "CPU 升高", "evidence_ids": ["e1"]}],
    }
    data.update(overrides)
    return data


def _decision(**overrides):
    data = {
        "kind": "investigate",
        "role": "traces",
        "question": "比较 A 调用 B 的耗时",
        "basis_evidence_ids": ["e1"],
        "expected_hypothesis": "若 A 自身耗时低，则支持等待 B",
    }
    data.update(overrides)
    return data


def test_tool_request_roundtrip_and_forbids_extra_fields() -> None:
    request = ToolRequest.model_validate_json('{"tool": "list_services", "arguments": {}}')
    assert request.tool == "list_services"
    assert request.arguments == {}
    with pytest.raises(ValidationError):
        ToolRequest.model_validate({"tool": "list_services", "arguments": {}, "extra": 1})
    with pytest.raises(ValidationError):
        ToolRequest.model_validate({"tool": "", "arguments": {}})


def test_task_assignment_checks_bounds_and_role() -> None:
    task = TaskAssignment.model_validate({
        "task_id": "r1-metrics-1",
        "run_id": "r1",
        "round": 1,
        "role": "metrics",
        "objective": "找异常服务",
    })
    assert task.max_tool_calls == 4
    assert task.timeout_s == 90.0
    with pytest.raises(ValidationError):
        TaskAssignment.model_validate({
            "task_id": "t1", "run_id": "r1", "round": 1, "role": "supervisor", "objective": "x",
        })
    with pytest.raises(ValidationError):
        TaskAssignment.model_validate({
            "task_id": "t1", "run_id": "r1", "round": 0, "role": "logs", "objective": "x",
        })
    with pytest.raises(ValidationError):
        TaskAssignment.model_validate({
            "task_id": "t1", "run_id": "r1", "round": 1, "role": "logs",
            "objective": "x", "services": ["s" * 121],
        })


def test_worker_result_records_usage_failures_and_findings() -> None:
    result = WorkerResult.model_validate({
        "task_id": "t1",
        "status": "completed",
        "findings": [{"claim": "A 的 CPU 升高", "evidence_ids": ["e1"]}],
        "tool_calls": 2,
        "elapsed_ms": 12.5,
        "usage": {"input_tokens": 100, "output_tokens": 20},
    })
    assert result.usage is not None
    assert result.usage.total_tokens == 120
    no_usage = WorkerResult.model_validate({"task_id": "t1", "status": "completed"})
    assert no_usage.usage is None
    with pytest.raises(ValidationError):
        WorkerResult.model_validate({"task_id": "t1", "status": "failed"})
    assert WorkerResult.model_validate({
        "task_id": "t1", "status": "failed", "failure_reason": "工具连续超时",
    }).failure_reason == "工具连续超时"
    with pytest.raises(ValidationError):
        WorkerResult.model_validate({"task_id": "t1", "status": "unknown"})
    with pytest.raises(ValidationError):
        WorkerResult.model_validate({
            "task_id": "t1", "status": "completed",
            "usage": {"input_tokens": -1, "output_tokens": 1},
        })


def test_token_usage_rejects_bool_and_negative() -> None:
    with pytest.raises(ValidationError):
        TokenUsage(input_tokens=True, output_tokens=1)
    with pytest.raises(ValidationError):
        TokenUsage(input_tokens=0, output_tokens=-1)


def test_model_reply_allows_missing_usage() -> None:
    reply = ModelReply.model_validate({"text": "not json"})
    assert reply.usage is None
    assert reply.latency_ms is None
    with pytest.raises(ValidationError):
        ModelReply.model_validate({"text": "x", "latency_ms": -1})


def test_evidence_draft_and_evidence_validate_fields() -> None:
    draft = EvidenceDraft.model_validate({
        "run_id": "r1",
        "task_id": "t1",
        "tool_call_id": "c1",
        "field": "metrics.0.target.mean",
        "service": "checkoutservice",
        "window": [1000, 1060],
        "unit": "ms",
        "value": 8.0,
        "sample_count": 3,
    })
    assert draft.window == (1000, 1060)
    evidence = Evidence.model_validate({
        **draft.model_dump(),
        "incident_id": "inc-1",
        "evidence_id": "e1",
        "tool": "compare_metrics",
    })
    assert evidence.evidence_id == "e1"
    with pytest.raises(ValidationError):
        EvidenceDraft.model_validate({
            "run_id": "r1", "tool_call_id": "c1", "field": "x",
            "window": [1060, 1000], "value": 1,
        })
    with pytest.raises(ValidationError):
        Evidence.model_validate({
            "run_id": "r1", "tool_call_id": "c1", "field": "x", "value": 1,
            "evidence_id": "e1",
        })


def test_diagnosis_requires_service_to_match_first_candidate() -> None:
    diagnosed = Diagnosis.model_validate(_diagnosis())
    assert diagnosed.service == diagnosed.candidates[0]
    abstained = Diagnosis.model_validate({
        "status": "abstained", "candidates": ["checkoutservice"], "service": None,
    })
    assert abstained.service is None
    with pytest.raises(ValidationError):
        Diagnosis.model_validate(_diagnosis(service="emailservice"))
    with pytest.raises(ValidationError):
        Diagnosis.model_validate(_diagnosis(candidates=["checkoutservice", "checkoutservice"]))
    with pytest.raises(ValidationError):
        Diagnosis.model_validate(_diagnosis(candidates=["a", "b", "c", "d"]))
    with pytest.raises(ValidationError):
        Diagnosis.model_validate(_diagnosis(status="diagnosed", service=None))
    with pytest.raises(ValidationError):
        Diagnosis.model_validate(_diagnosis(status="abstained", service="checkoutservice"))
    with pytest.raises(ValidationError):
        Diagnosis.model_validate(_diagnosis(fault="network"))


def test_decision_requires_fields_for_investigate_and_matching_diagnosis() -> None:
    investigate = Decision.model_validate(_decision())
    assert investigate.kind == "investigate"
    with pytest.raises(ValidationError):
        Decision.model_validate(_decision(expected_hypothesis=None))
    with pytest.raises(ValidationError):
        Decision.model_validate(_decision(basis_evidence_ids=[]))
    diagnose = Decision.model_validate({
        "kind": "diagnose", "diagnosis": _diagnosis(),
    })
    assert diagnose.diagnosis is not None
    abstain = Decision.model_validate({
        "kind": "abstain",
        "diagnosis": {"status": "abstained", "candidates": ["checkoutservice"], "service": None},
    })
    assert abstain.diagnosis is not None
    with pytest.raises(ValidationError):
        Decision.model_validate({"kind": "diagnose", "diagnosis": {"status": "abstained"}})
    with pytest.raises(ValidationError):
        Decision.model_validate(_decision(kind="diagnose", diagnosis=_diagnosis()))
    with pytest.raises(ValidationError):
        Decision.model_validate(_decision(diagnosis=_diagnosis()))
