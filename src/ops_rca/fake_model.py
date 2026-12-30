"""M2.1 假模型：按脚本返回 ModelReply，不联网，也不消耗额度。"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any

from ops_rca.contracts import ModelReply, TokenUsage


class FakeModelTimeout(TimeoutError):
    """脚本要求模拟一次模型超时。"""


@dataclass(frozen=True)
class FakeReply:
    """一条预设响应；timeout=True 时 complete() 抛 FakeModelTimeout。"""

    text: str
    usage: TokenUsage | None = None
    latency_ms: float | None = None
    timeout: bool = False
    attempts: int = 1


@dataclass
class FakeModel:
    """按顺序消费 replies；calls 记录每次收到的 messages（只读副本）。"""

    replies: list[FakeReply | Exception]
    calls: list[list[dict[str, Any]]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.replies = list(self.replies)

    def complete(
        self, messages: list[dict[str, Any]], *, max_tokens: int | None = None
    ) -> ModelReply:
        # 保存请求快照时断开引用：之后修改 messages 不会改到历史记录。
        self.calls.append(copy.deepcopy(messages))
        if not self.replies:
            raise RuntimeError("假模型脚本已用尽")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if reply.timeout:
            raise FakeModelTimeout("fake model timeout")
        return ModelReply(
            text=reply.text,
            usage=reply.usage,
            latency_ms=reply.latency_ms,
            attempts=reply.attempts,
        )


class SmokeModel:
    """离线五例冒烟用的确定性假模型：查一次 list_services，再引用初筛分数收尾。"""

    def complete(
        self, messages: list[dict[str, Any]], *, max_tokens: int | None = None
    ) -> ModelReply:
        if not any(message.get("role") == "assistant" for message in messages):
            action = {"kind": "tool", "tool": "list_services", "arguments": {}}
            return ModelReply(text=json.dumps(action, ensure_ascii=False))

        screening = None
        for message in messages:
            if message.get("role") != "user":
                continue
            try:
                payload = json.loads(message.get("content", ""))
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(payload, dict) and "screening" in payload:
                screening = payload["screening"]
                break
        candidates: list[dict[str, Any]] = []
        if isinstance(screening, dict):
            result = screening.get("result", {})
            data = result.get("data", {}) if isinstance(result, dict) else {}
            raw = data.get("candidates", []) if isinstance(data, dict) else []
            candidates = [item for item in raw if isinstance(item, dict)]
        if not candidates or not isinstance(candidates[0].get("service"), str):
            action = {"kind": "final", "status": "abstained", "candidates": [], "fault": "unknown", "claims": []}
        else:
            action = {
                "kind": "final",
                "status": "diagnosed",
                "candidates": [candidates[0]["service"]],
                "fault": "unknown",
                "claims": [{
                    "claim": "规则初筛给该服务最高分",
                    "refs": [{
                        "tool_call_id": screening["tool_call_id"],
                        "field": "candidates.0.score",
                    }],
                }],
            }
        return ModelReply(text=json.dumps(action, ensure_ascii=False))
