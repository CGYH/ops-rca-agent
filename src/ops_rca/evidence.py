"""M2.1 证据登记与核验：字段、服务、窗口、单位都按后端约定推导，不信模型自报。

从 `EvidenceRegistry.preview_observation()`（只核验）和 `register_observation()`（核验并登记）
进入；引用会先定位到 `_call_for_run()` / `_binding()`，重复登记在 `_store()` 去重。
快照深拷贝、数值比较与错误文案细节在文件后半，首读可先跳过。
"""

from __future__ import annotations

import copy
import math
import numbers
from dataclasses import dataclass
from typing import Any

from ops_rca.contracts import Evidence, EvidenceDraft, WorkerResult
from ops_rca.evidence_rules import MISSING, FieldBinding, bind_field, resolve_field

_ALLOWED_STATUSES = {"ok", "empty"}


class EvidenceError(ValueError):
    """证据登记或引用核验失败（消息不包含调用方原样长文本）。"""


@dataclass(frozen=True)
class ToolCallRecord:
    """一次工具调用的可重放快照；arguments / result 在写入时深拷贝。"""

    tool_call_id: str
    run_id: str
    incident_id: str
    tool: str
    arguments: dict[str, Any]
    result: dict[str, Any]


class EvidenceRegistry:
    """保存工具调用快照与已登记证据；只允许引用同一 run 的证据。"""

    def __init__(self) -> None:
        self._calls: dict[str, ToolCallRecord] = {}
        self._evidence: dict[str, Evidence] = {}
        self._by_observation: dict[tuple[str, str], str] = {}
        self._next_number = 1
        self._next_call_number = 1

    def next_call_id(self) -> str:
        """由证据库统一分配调用号，多个网关共享同一证据库时也不会撞号。"""
        call_id = f"c{self._next_call_number}"
        self._next_call_number += 1
        return call_id

    def record_call(self, record: ToolCallRecord) -> None:
        if record.tool_call_id in self._calls:
            raise EvidenceError("tool_call_id 重复")
        # 断开与调用方返回对象的共享引用：之后改返回值不会改到已保存快照。
        snapshot = ToolCallRecord(
            tool_call_id=record.tool_call_id,
            run_id=record.run_id,
            incident_id=record.incident_id,
            tool=record.tool,
            arguments=copy.deepcopy(record.arguments),
            result=copy.deepcopy(record.result),
        )
        self._calls[record.tool_call_id] = snapshot

    def preview_observation(
        self,
        *,
        run_id: str,
        tool_call_id: str,
        field: str,
    ) -> FieldBinding:
        """只做与登记相同的核验并返回绑定，不写入证据库。"""
        call = self._call_for_run(tool_call_id, run_id)
        return self._binding(call, field)

    def register_observation(
        self,
        *,
        run_id: str,
        tool_call_id: str,
        field: str,
        task_id: str | None = None,
    ) -> Evidence:
        """模型只给“调用号 + 字段路径”，其余可信字段全部由后端生成。"""
        call = self._call_for_run(tool_call_id, run_id)
        binding = self._binding(call, field)
        draft = EvidenceDraft(
            run_id=run_id,
            task_id=task_id,
            tool_call_id=tool_call_id,
            field=field,
            value=binding.value,
        )
        return self._store(call, field, draft, binding)

    def register(self, draft: EvidenceDraft) -> Evidence:
        """按调用方声明核验后登记；服务、窗口、单位、样本数仍由后端推出。"""
        call = self._call_for_run(draft.tool_call_id, draft.run_id)
        binding = self._binding(call, draft.field)
        if not _values_match(binding.value, draft.value):
            raise EvidenceError("证据值与工具结果不一致")
        _check_claim(draft.service, binding.service, "服务")
        _check_claim(draft.window, binding.window, "时间窗")
        _check_claim(draft.baseline_window, binding.baseline_window, "基线时间窗")
        _check_claim(draft.unit, binding.unit, "单位")
        _check_claim(draft.sample_count, binding.sample_count, "样本数")
        return self._store(call, draft.field, draft, binding)

    def all_evidence(self) -> tuple[Evidence, ...]:
        """按登记顺序返回全部已登记证据（只读对象）。"""
        return tuple(self._evidence.values())

    def get_call(self, tool_call_id: str) -> ToolCallRecord:
        """返回调用快照的副本，供测试或事件落盘读取。"""
        call = self._calls.get(tool_call_id)
        if call is None:
            raise EvidenceError("未知 tool_call_id")
        return copy.deepcopy(call)

    def get(self, evidence_id: str) -> Evidence:
        evidence = self._evidence.get(evidence_id)
        if evidence is None:
            raise EvidenceError("未知 evidence_id")
        return evidence

    def validate_worker_result(self, run_id: str, worker_result: WorkerResult) -> list[Evidence]:
        """核验 findings 引用的证据存在且属于同一 run，返回解析出的证据列表。"""
        resolved: list[Evidence] = []
        for finding in worker_result.findings:
            for evidence_id in finding.evidence_ids:
                evidence = self._evidence.get(evidence_id)
                if evidence is None:
                    raise EvidenceError("未知 evidence_id")
                if evidence.run_id != run_id:
                    raise EvidenceError("被引用的证据不属于同一 run")
                resolved.append(evidence)
        return resolved

    # ---- 引用定位、字段绑定与去重登记；上述公开方法都落到这三个私有步骤 ----

    def _call_for_run(self, tool_call_id: str, run_id: str) -> ToolCallRecord:
        call = self._calls.get(tool_call_id)
        if call is None:
            raise EvidenceError("未知 tool_call_id")
        if call.run_id != run_id:
            raise EvidenceError("证据与工具调用不在同一 run")
        if call.result.get("status") not in _ALLOWED_STATUSES:
            raise EvidenceError("只有 ok / empty 的工具调用可以登记证据")
        return call

    def _binding(self, call: ToolCallRecord, field: str) -> FieldBinding:
        data = call.result.get("data", {})
        if not isinstance(data, dict):
            raise EvidenceError("工具结果 data 不是对象")
        actual = resolve_field(data, field)
        if actual is MISSING:
            raise EvidenceError("字段路径不存在")
        binding = bind_field(call.tool, data, field, actual)
        if binding is None:
            raise EvidenceError("该字段不在证据字段约定内")
        return binding

    def _store(
        self,
        call: ToolCallRecord,
        field: str,
        draft: EvidenceDraft,
        binding: FieldBinding,
    ) -> Evidence:
        key = (call.tool_call_id, field)
        existing_id = self._by_observation.get(key)
        if existing_id is not None:
            return self._evidence[existing_id]
        quality = draft.quality
        if call.result.get("meta", {}).get("truncated") and quality == "complete":
            quality = "partial"
        evidence = Evidence(
            run_id=call.run_id,
            task_id=draft.task_id,
            tool_call_id=call.tool_call_id,
            field=field,
            service=binding.service,
            window=binding.window,
            baseline_window=binding.baseline_window,
            unit=binding.unit,
            value=binding.value,
            sample_count=binding.sample_count,
            quality=quality,
            incident_id=call.incident_id,
            evidence_id=f"e{self._next_number}",
            tool=call.tool,
            supports_diagnosis=binding.supports_diagnosis,
        )
        self._next_number += 1
        self._evidence[evidence.evidence_id] = evidence
        self._by_observation[key] = evidence.evidence_id
        return evidence


def _values_match(actual: Any, claimed: Any) -> bool:
    if isinstance(actual, bool) or isinstance(claimed, bool):
        return isinstance(actual, bool) and isinstance(claimed, bool) and actual == claimed
    if isinstance(actual, numbers.Real) and isinstance(claimed, numbers.Real):
        return math.isclose(float(actual), float(claimed), rel_tol=1e-9, abs_tol=1e-12)
    return type(actual) is type(claimed) and actual == claimed


def _check_claim(claimed: Any, actual: Any, label: str) -> None:
    """调用方声明了某个事实时，必须与后端从字段推导出的事实一致。"""
    if claimed is not None and claimed != actual:
        raise EvidenceError(f"证据{label}与所引字段不一致")
