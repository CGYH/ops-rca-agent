"""M2.3 DeepSeek 适配器测试：全部用模拟 transport，不联网；适配器每次只发一次。"""

from __future__ import annotations

import json
import socket
import urllib.error

import pytest

from ops_rca.deepseek import (
    DeepSeekConfig,
    DeepSeekModel,
    ModelTimeout,
    ModelUnavailable,
)


def _config() -> DeepSeekConfig:
    return DeepSeekConfig(
        model="deepseek-flash", base_url="https://api.deepseek.com",
        api_key="test-key-not-real", timeout_s=0.5,
    )


def _body(content: str = "{}", *, with_usage: bool = True) -> str:
    payload: dict = {"choices": [{"message": {"content": content}}]}
    if with_usage:
        payload["usage"] = {"prompt_tokens": 11, "completion_tokens": 7}
    return json.dumps(payload, ensure_ascii=False)


def test_complete_sends_openai_compatible_request_and_reads_usage() -> None:
    captured: list[dict] = []

    def transport(url, headers, payload, timeout_s):
        captured.append({"url": url, "headers": headers, "payload": payload, "timeout_s": timeout_s})
        return 200, _body('{"kind":"final","status":"abstained"}')

    messages = [{"role": "user", "content": "hi"}]
    reply = DeepSeekModel(_config(), transport=transport).complete(messages, max_tokens=777)
    assert reply.text == '{"kind":"final","status":"abstained"}'
    assert reply.usage is not None
    assert reply.usage.input_tokens == 11
    assert reply.usage.output_tokens == 7
    assert reply.attempts == 1
    assert captured[0]["url"] == "https://api.deepseek.com/chat/completions"
    assert captured[0]["headers"]["Authorization"] == "Bearer test-key-not-real"
    assert captured[0]["payload"]["model"] == "deepseek-flash"
    assert captured[0]["payload"]["messages"] == messages
    assert captured[0]["payload"]["stream"] is False
    assert captured[0]["payload"]["max_tokens"] == 777
    assert captured[0]["payload"]["thinking"] == {"type": "disabled"}
    assert captured[0]["timeout_s"] == 0.5


def test_complete_without_usage_returns_none() -> None:
    def transport(url, headers, payload, timeout_s):
        return 200, _body("{}", with_usage=False)

    reply = DeepSeekModel(_config(), transport=transport).complete([])
    assert reply.usage is None


def test_timeout_is_not_retried_inside_adapter() -> None:
    calls = {"n": 0}

    def transport(url, headers, payload, timeout_s):
        calls["n"] += 1
        raise socket.timeout("timed out")

    with pytest.raises(ModelTimeout) as info:
        DeepSeekModel(_config(), transport=transport).complete([])
    assert calls["n"] == 1
    assert info.value.attempts == 1
    assert info.value.retryable is True


def test_server_error_and_network_error_are_marked_retryable_but_not_retried() -> None:
    calls = {"n": 0}

    def unavailable(url, headers, payload, timeout_s):
        calls["n"] += 1
        return 503, "unavailable"

    with pytest.raises(ModelUnavailable) as info:
        DeepSeekModel(_config(), transport=unavailable).complete([])
    assert calls["n"] == 1
    assert info.value.attempts == 1
    assert info.value.retryable is True

    def unauthorized(url, headers, payload, timeout_s):
        calls["n"] += 1
        return 401, "unauthorized"

    calls["n"] = 0
    with pytest.raises(ModelUnavailable) as info:
        DeepSeekModel(_config(), transport=unauthorized).complete([])
    assert calls["n"] == 1
    assert info.value.retryable is False

    def network_error(url, headers, payload, timeout_s):
        raise urllib.error.URLError("connection reset")

    with pytest.raises(ModelUnavailable) as info:
        DeepSeekModel(_config(), transport=network_error).complete([])
    assert info.value.retryable is True


def test_bad_response_body_is_not_retryable() -> None:
    def bad_body(url, headers, payload, timeout_s):
        return 200, "not json"

    with pytest.raises(ModelUnavailable) as info:
        DeepSeekModel(_config(), transport=bad_body).complete([])
    assert info.value.retryable is False


def test_config_from_env_requires_key_and_hides_it(monkeypatch) -> None:
    for name in (
        "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "DEEPSEEK_BASE_URL",
        "DEEPSEEK_TIMEOUT_S", "DEEPSEEK_THINKING_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ModelUnavailable):
        DeepSeekConfig.from_env()

    monkeypatch.setenv("DEEPSEEK_API_KEY", "secret-value")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/")
    monkeypatch.setenv("DEEPSEEK_TIMEOUT_S", "12.5")
    monkeypatch.setenv("DEEPSEEK_THINKING_MODE", "disabled")
    config = DeepSeekConfig.from_env()
    assert config.base_url == "https://api.deepseek.com"
    assert config.model == "deepseek-flash"
    assert config.timeout_s == 12.5
    assert config.thinking_mode == "disabled"
    assert "secret-value" not in repr(config)
