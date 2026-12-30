"""M2.1 ToolResult 预算兜底：覆盖 ok / empty / invalid_args 等全部状态分支。"""

from __future__ import annotations

import json

import pytest

from ops_rca.tools.common import MAX_RESULT_TOKENS, ToolResult, fit_to_budget


@pytest.mark.parametrize("status", ["ok", "empty", "invalid_args", "unavailable", "timeout", "error"])
def test_fit_to_budget_handles_every_status(status: str) -> None:
    huge = "x" * 9000
    result = ToolResult(status, {"echo": huge, "nested": {"text": huge}}, warnings=[huge])
    fitted = fit_to_budget(result)
    payload = fitted.to_dict()
    assert fitted.status == status
    assert fitted.truncated is True
    assert payload["meta"]["token_estimate"] <= MAX_RESULT_TOKENS
    assert "x" * 1000 not in json.dumps(payload, ensure_ascii=False)


def test_fit_to_budget_falls_back_to_summary_when_still_too_large() -> None:
    result = ToolResult("ok", {"items": ["y" * 300 for _ in range(200)]}, warnings=["big"])
    fitted = fit_to_budget(result)
    assert fitted.status == "ok"
    assert fitted.truncated is True
    assert fitted.data.get("budget_exceeded") is True
    assert fitted.to_dict()["meta"]["token_estimate"] <= MAX_RESULT_TOKENS


def test_fit_to_budget_keeps_small_results_unchanged() -> None:
    result = ToolResult("ok", {"a": 1})
    assert fit_to_budget(result) is result
