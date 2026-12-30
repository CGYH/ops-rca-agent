"""M2.3 DeepSeek 适配器：OpenAI 兼容 /chat/completions，默认离线；仅显式选择时联网。

每次 complete() 只发送一次请求；重试由 Runner 统一管理。模型名、地址、密钥都从
环境变量读取；密钥只放在请求头里，不写入日志或异常消息。
"""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

from ops_rca.contracts import ModelReply, TokenUsage

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
CHAT_COMPLETIONS_PATH = "/chat/completions"
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_THINKING_MODE = "disabled"
RETRYABLE_HTTP_STATUS = {408, 429, 500, 502, 503, 504}
MAX_RESPONSE_BYTES = 2_000_000

Transport = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, str]]


class ModelCallError(RuntimeError):
    """模型调用失败；attempts 为本题尝试次数（适配器固定 1），retryable 表示可否重试。"""

    def __init__(self, message: str, *, attempts: int = 1, retryable: bool = False) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.retryable = retryable


class ModelTimeout(TimeoutError):
    """模型调用超时；由 Runner 决定是否重试。"""

    def __init__(self, message: str, *, attempts: int = 1, retryable: bool = True) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.retryable = retryable


class ModelUnavailable(ModelCallError):
    """模型不可用、配置缺失、HTTP 错误或响应协议错误。"""


@dataclass(frozen=True)
class DeepSeekConfig:
    """真实模型配置；api_key 不参与 repr，避免误打进日志。"""

    model: str
    base_url: str
    api_key: str = field(repr=False)
    timeout_s: float = DEFAULT_TIMEOUT_S
    temperature: float = 0.0
    thinking_mode: str = DEFAULT_THINKING_MODE

    @classmethod
    def from_env(cls) -> "DeepSeekConfig":
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise ModelUnavailable(
                "缺少 DEEPSEEK_API_KEY；真实调用需显式配置环境变量", attempts=0, retryable=False
            )
        model = os.environ.get("DEEPSEEK_MODEL", "").strip() or DEFAULT_MODEL
        base_url = (os.environ.get("DEEPSEEK_BASE_URL", "").strip() or DEFAULT_BASE_URL).rstrip("/")
        timeout_text = os.environ.get("DEEPSEEK_TIMEOUT_S", "").strip()
        try:
            timeout_s = float(timeout_text) if timeout_text else DEFAULT_TIMEOUT_S
        except ValueError as exc:
            raise ModelUnavailable(
                "DEEPSEEK_TIMEOUT_S 必须是正数", attempts=0, retryable=False
            ) from exc
        if timeout_s <= 0:
            raise ModelUnavailable("DEEPSEEK_TIMEOUT_S 必须是正数", attempts=0, retryable=False)
        thinking_mode = (
            os.environ.get("DEEPSEEK_THINKING_MODE", "").strip() or DEFAULT_THINKING_MODE
        )
        if thinking_mode not in ("enabled", "disabled"):
            raise ModelUnavailable(
                "DEEPSEEK_THINKING_MODE 只能是 enabled 或 disabled",
                attempts=0, retryable=False,
            )
        return cls(
            model=model, base_url=base_url, api_key=api_key,
            timeout_s=timeout_s, thinking_mode=thinking_mode,
        )


def _urllib_post(
    url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
) -> tuple[int, str]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            text = response.read(MAX_RESPONSE_BYTES).decode("utf-8", errors="replace")
            return response.status, text
    except urllib.error.HTTPError as exc:
        text = exc.read(MAX_RESPONSE_BYTES).decode("utf-8", errors="replace")
        return exc.code, text


class DeepSeekModel:
    """DeepSeek 模型适配器；每次 complete() 只发一次，重试归 Runner。"""

    def __init__(
        self,
        config: DeepSeekConfig,
        *,
        transport: Transport | None = None,
    ) -> None:
        self.config = config
        self.transport = transport if transport is not None else _urllib_post

    def complete(
        self, messages: list[dict[str, Any]], *, max_tokens: int | None = None
    ) -> ModelReply:
        if max_tokens is not None and (isinstance(max_tokens, bool) or max_tokens < 1):
            raise ModelUnavailable("max_tokens 必须是正整数", attempts=0, retryable=False)
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "stream": False,
            "thinking": {"type": self.config.thinking_mode},
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        url = f"{self.config.base_url}{CHAT_COMPLETIONS_PATH}"
        started = time.monotonic()
        try:
            status, body = self.transport(url, headers, payload, self.config.timeout_s)
        except (socket.timeout, TimeoutError) as exc:
            raise ModelTimeout("模型请求超时（本次发送 1 次）", attempts=1, retryable=True) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise ModelTimeout("模型请求超时（本次发送 1 次）", attempts=1, retryable=True) from exc
            raise ModelUnavailable("模型调用失败：network", attempts=1, retryable=True) from exc
        except OSError as exc:
            raise ModelUnavailable("模型调用失败：network", attempts=1, retryable=True) from exc

        if status == 200:
            return self._parse_reply(body, started, attempts=1)
        raise ModelUnavailable(
            f"模型调用失败：http_{status}（本次发送 1 次）",
            attempts=1,
            retryable=status in RETRYABLE_HTTP_STATUS,
        )

    def _parse_reply(self, body: str, started: float, attempts: int) -> ModelReply:
        try:
            payload = json.loads(body)
            content = payload["choices"][0]["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise ModelUnavailable(
                "模型响应缺少 choices[0].message.content", attempts=attempts, retryable=False
            ) from exc
        if not isinstance(content, str):
            raise ModelUnavailable("模型响应 content 不是字符串", attempts=attempts, retryable=False)
        usage = None
        raw_usage = payload.get("usage")
        if isinstance(raw_usage, dict):
            input_tokens = raw_usage.get("prompt_tokens")
            output_tokens = raw_usage.get("completion_tokens")
            if (
                isinstance(input_tokens, int) and input_tokens >= 0
                and isinstance(output_tokens, int) and output_tokens >= 0
            ):
                usage = TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens)
        latency_ms = (time.monotonic() - started) * 1000.0
        return ModelReply(text=content, usage=usage, latency_ms=latency_ms, attempts=attempts)
