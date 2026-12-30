"""M2.1 假模型测试：正常、无效 JSON、错误工具、重复请求、超时与缺用量。"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from ops_rca.contracts import TokenUsage, ToolRequest
from ops_rca.fake_model import FakeModel, FakeModelTimeout, FakeReply


def _tool_request(tool: str, arguments: dict) -> str:
    return json.dumps({"tool": tool, "arguments": arguments}, ensure_ascii=False)


def test_fake_model_returns_usage_and_records_messages() -> None:
    reply = FakeReply(
        text=_tool_request("list_services", {}),
        usage=TokenUsage(input_tokens=10, output_tokens=4),
        latency_ms=12.5,
    )
    model = FakeModel([reply])
    messages = [{"role": "user", "content": "调查这个事件"}]
    result = model.complete(messages)
    assert result.text == reply.text
    assert result.usage is not None
    assert result.usage.total_tokens == 14
    assert result.latency_ms == 12.5
    assert model.calls == [messages]
    request = ToolRequest.model_validate_json(result.text)
    assert request.tool == "list_services"
    assert request.arguments == {}


def test_fake_model_can_emit_invalid_json() -> None:
    model = FakeModel([FakeReply(text="这不是 JSON")])
    result = model.complete([])
    with pytest.raises(ValidationError):
        ToolRequest.model_validate_json(result.text)


def test_fake_model_can_emit_wrong_tool(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    model = FakeModel([FakeReply(text=_tool_request("drop_database", {}))])
    reply = model.complete([])
    request = ToolRequest.model_validate_json(reply.text)
    outcome = gateway.call(
        run_id="r1", incident_id=incident_id,
        tool=request.tool, arguments=request.arguments,
    )
    assert outcome.result.status == "invalid_args"
    assert outcome.result.data["error"] == "未知工具"


def test_fake_model_can_emit_duplicate_requests(gateway_env) -> None:
    gateway, incident_id = gateway_env()
    text = _tool_request("list_services", {})
    model = FakeModel([FakeReply(text=text), FakeReply(text=text)])
    first = ToolRequest.model_validate_json(model.complete([]).text)
    second = ToolRequest.model_validate_json(model.complete([]).text)
    assert first == second
    outcome_a = gateway.call(
        run_id="r1", incident_id=incident_id, tool=first.tool, arguments=first.arguments
    )
    outcome_b = gateway.call(
        run_id="r1", incident_id=incident_id, tool=second.tool, arguments=second.arguments
    )
    assert outcome_a.result.status == "ok"
    assert outcome_b.result.status == "ok"
    assert outcome_a.tool_call_id != outcome_b.tool_call_id


def test_fake_model_records_deep_copied_messages() -> None:
    model = FakeModel([FakeReply(text="{}")])
    messages = [{"role": "user", "content": [{"text": "原值"}]}]
    model.complete(messages)
    messages[0]["content"][0]["text"] = "被改"
    assert model.calls[0][0]["content"][0]["text"] == "原值"


def test_fake_model_can_timeout_and_omit_usage() -> None:
    timeout_model = FakeModel([FakeReply(text="", timeout=True)])
    with pytest.raises(FakeModelTimeout):
        timeout_model.complete([])

    no_usage_model = FakeModel([FakeReply(text="{}", usage=None)])
    result = no_usage_model.complete([])
    assert result.usage is None
    with pytest.raises(RuntimeError):
        no_usage_model.complete([])
