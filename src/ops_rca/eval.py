"""M2.4 B 组冒烟入口：固定五例 rep1 组合，默认假模型，显式 deepseek 才联网。

启动看 `main()`（解析参数、选样、调 `run_batch()`）；批量看 `run_batch()`（逐例调
`Runner.run()` 并把预测/事件逐行落盘）。CSV、Markdown 摘要与配置序列化在文件后半，
首次阅读可以先跳过。

本地选样与评分可以使用组合名和标签；传给模型和写进 predictions 的只有匿名编号。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from ops_rca.config import DEFAULT_RAW_DIR, PROJECT_DIR, PUBLIC_DIR
from ops_rca.deepseek import DeepSeekConfig, DeepSeekModel, ModelCallError
from ops_rca.fake_model import SmokeModel
from ops_rca.prompt import PROMPT_VERSION, prompt_path
from ops_rca.replay import Replay
from ops_rca.runner import ModelLike, RunBudget, RunResult, Runner, RunUsage

DATASET = "RE2-OB"
REPETITION = 1
SEED = "dev"
DEFAULT_LIMIT = 5
MAX_SMOKE_CASES = 5
DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "work" / "eval"
SELECTION_NAME = "B-smoke-5"
# 刻意挑选的调试组合，仅用于本地选样与评分；不是整体准确率样本。
SMOKE_COMBOS: tuple[tuple[str, str], ...] = (
    ("checkoutservice", "cpu"),
    ("checkoutservice", "delay"),
    ("currencyservice", "mem"),
    ("currencyservice", "socket"),
    ("recommendationservice", "mem"),
)
PREDICTION_KEYS = (
    "run_id", "incident_id", "status", "stop_reason", "degraded", "candidates",
    "service", "fault", "claims", "counter_evidence", "limitations", "next_step",
    "evidence", "tool_calls", "executed_tool_calls", "model_requests",
    "screening_tool_calls", "usage", "elapsed_ms", "error", "budget_exceeded",
)
REUSE_CONFIG_KEYS = (
    "split", "dataset", "repetition", "seed", "mode", "model", "model_options",
    "prompt_version", "prompt_sha256", "rank_variant", "budget",
)


def select_smoke_incidents(replay: Replay, limit: int) -> list[dict[str, Any]]:
    """本地按组合名选样；返回的映射只写 manifest，不传给模型。"""
    wanted = set(SMOKE_COMBOS)
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for incident_id in replay.incident_ids():
        labels = replay.labels(incident_id)
        combo = (labels.root_cause_service, labels.fault)
        if combo not in wanted or combo in found:
            continue
        found[combo] = {
            "incident_id": incident_id,
            "case_id": labels.case_id,
            "root_cause_service": labels.root_cause_service,
            "fault": labels.fault,
        }

    selected: list[dict[str, Any]] = []
    for combo in SMOKE_COMBOS:
        item = found.get(combo)
        if item is None:
            raise LookupError(f"rep1 缺少组合 {combo[0]}/{combo[1]}，无法选样")
        selected.append(item)
    return selected[:limit]


def load_reuse(output_root: Path, experiment_id: str) -> dict[str, Any]:
    """读取已有实验的配置、预测与事件，供配置一致的后续批次复用（避免重复付费）。"""
    base = Path(output_root) / experiment_id
    if not base.exists():
        raise FileNotFoundError(f"复用来源不存在: {base}")
    config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    predictions: dict[str, dict[str, Any]] = {}
    for line in (base / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        if line:
            item = json.loads(line)
            predictions[item["incident_id"]] = item
    events_by_run: dict[str, list[dict[str, Any]]] = {}
    for line in (base / "events.jsonl").read_text(encoding="utf-8").splitlines():
        if line:
            event = json.loads(line)
            events_by_run.setdefault(event["run_id"], []).append(event)
    return {
        "name": experiment_id,
        "config": config,
        "manifest": manifest,
        "predictions": predictions,
        "events_by_run": events_by_run,
    }


def run_batch(
    *,
    replay: Replay,
    selected: list[dict[str, Any]],
    model: Any,
    mode: str,
    model_name: str,
    budget: RunBudget,
    rank_variant: str,
    prompt_version: str,
    experiment_id: str,
    output_root: Path,
    reuse: dict[str, Any] | None = None,
    model_options: dict[str, Any] | None = None,
) -> Path:
    """跑完本批选中的案例：复用已有预测或调用 Runner，并把预测/事件写到实验目录。"""
    run_dir = Path(output_root) / experiment_id
    if run_dir.exists():
        raise FileExistsError(f"实验目录已存在，不会覆盖: {run_dir}")
    config = _build_config(
        experiment_id=experiment_id, mode=mode, model_name=model_name, budget=budget,
        rank_variant=rank_variant, prompt_version=prompt_version,
        selected_count=len(selected),
        reused_from=reuse["name"] if reuse is not None else None,
        model_options=model_options,
    )
    if reuse is not None:
        mismatched = [
            key for key in REUSE_CONFIG_KEYS if reuse["config"].get(key) != config.get(key)
        ]
        if mismatched:
            raise ValueError("复用来源配置不一致: " + ", ".join(mismatched))
    run_dir.mkdir(parents=True)
    manifest = _build_manifest(experiment_id, selected)
    _write_json(run_dir / "config.json", config)
    _write_json(run_dir / "manifest.json", manifest)

    predictions: list[dict[str, Any]] = []
    reused_cases = 0
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as pred_file, \
            (run_dir / "events.jsonl").open("w", encoding="utf-8") as event_file:
        for index, item in enumerate(selected, start=1):
            incident_id = item["incident_id"]
            run_id = f"r-{index:02d}-{uuid.uuid4().hex[:8]}"
            reused_prediction = (
                reuse["predictions"].get(incident_id) if reuse is not None else None
            )
            if reused_prediction is not None:
                prediction = dict(reused_prediction)
                run_id = prediction["run_id"]
                for event in reuse["events_by_run"].get(run_id, []):
                    event_file.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
                event_file.flush()
                reused_cases += 1
            else:
                try:
                    runner = Runner(
                        replay, model, budget=budget,
                        rank_variant=rank_variant, prompt_version=prompt_version,
                    )
                    result = runner.run(incident_id, run_id=run_id)
                except Exception as exc:  # 每例都要有记录，异常不吞掉
                    prediction = _failed_prediction(incident_id, run_id, exc)
                    event_file.write(json.dumps({
                        "run_id": run_id,
                        "incident_id": incident_id,
                        "seq": 1,
                        "kind": "run_failed",
                        "payload": {
                            "error": type(exc).__name__,
                            "message": _clip(str(exc)),
                        },
                    }, ensure_ascii=False) + "\n")
                    event_file.flush()
                else:
                    prediction = _prediction_payload(result)
                    _write_events(event_file, result)
            pred_file.write(json.dumps(prediction, ensure_ascii=False, default=str) + "\n")
            pred_file.flush()
            predictions.append(prediction)

    scores: list[dict[str, Any]] = []
    if mode == "deepseek":
        scores = score_predictions(predictions, manifest)
        _write_scores(run_dir / "scores.csv", scores)
    summary = render_summary(
        config, manifest, predictions, scores, reused_cases=reused_cases
    )
    (run_dir / "summary.md").write_text(summary, encoding="utf-8")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if any(group != "B" for group in args.groups):
        print("仅支持 B 组；C/D 尚未实现，不能自动替换。")
        return 2
    if not 1 <= args.limit <= MAX_SMOKE_CASES:
        print(f"--limit 必须在 1–{MAX_SMOKE_CASES} 之间。")
        return 2
    if args.experiment_id is not None and Path(args.experiment_id).name != args.experiment_id:
        print("--experiment-id 不能包含路径分隔符。")
        return 2
    if args.reuse_from is not None and Path(args.reuse_from).name != args.reuse_from:
        print("--reuse-from 不能包含路径分隔符。")
        return 2
    if not prompt_path(args.prompt_version).exists():
        print(f"提示词不存在：prompts/{args.prompt_version}/system.md")
        return 2

    if args.model == "deepseek":
        try:
            dsk_config = DeepSeekConfig.from_env()
        except ModelCallError as exc:
            print(f"无法启动真实调用：{exc}")
            return 2
        model: ModelLike = DeepSeekModel(dsk_config)
        model_name = dsk_config.model
        model_options = {
            "thinking_mode": dsk_config.thinking_mode,
            "max_tokens": "remaining_budget_per_request",
        }
    else:
        model = SmokeModel()
        model_name = "fake"
        model_options = default_model_options("fake")

    try:
        budget = RunBudget(
            max_tool_calls=args.max_tool_calls,
            max_model_requests=args.max_model_requests,
            max_total_tokens=args.max_total_tokens,
            max_wall_seconds=args.max_wall_seconds,
            model_timeout_s=args.model_timeout_s,
        )
    except ValueError as exc:
        print(f"预算参数不合法：{exc}")
        return 2

    replay = Replay(args.raw_dir, dataset=DATASET, repetition=REPETITION, limit=30, seed=SEED)
    try:
        selected = select_smoke_incidents(replay, args.limit)
    except LookupError as exc:
        print(str(exc))
        return 2

    experiment_id = args.experiment_id or (
        f"b-smoke-{args.model}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    reuse = None
    if args.reuse_from is not None:
        try:
            reuse = load_reuse(Path(args.output_root), args.reuse_from)
        except (FileNotFoundError, json.JSONDecodeError, KeyError, OSError) as exc:
            print(f"无法复用已有实验：{type(exc).__name__}: {exc}")
            return 2
    try:
        run_dir = run_batch(
            replay=replay, selected=selected, model=model, mode=args.model,
            model_name=model_name, budget=budget, rank_variant=args.rank_variant,
            prompt_version=args.prompt_version, experiment_id=experiment_id,
            output_root=Path(args.output_root), reuse=reuse,
            model_options=model_options,
        )
    except FileExistsError as exc:
        print(str(exc))
        return 2
    except ValueError as exc:
        print(f"运行参数不兼容：{exc}")
        return 2
    except Exception as exc:  # 入口层只展示可读错误，不吞掉
        print(f"运行失败：{type(exc).__name__}: {exc}")
        return 1
    print(f"实验完成：{run_dir}")
    print((run_dir / "summary.md").read_text(encoding="utf-8"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ops-rca-agent B 组冒烟评测")
    parser.add_argument("--split", choices=["dev"], default="dev", help="仅支持 dev（RE2-OB rep1）")
    parser.add_argument("--groups", nargs="+", default=["B"], help="当前仅实现 B 组")
    parser.add_argument("--model", choices=["fake", "deepseek"], default="fake", help="默认 fake 离线")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="1–5 例")
    parser.add_argument("--experiment-id", default=None, help="新实验编号；已存在则拒绝覆盖")
    parser.add_argument("--reuse-from", default=None, help="复用同配置已有实验的单例预测")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="RCAEval 原始数据目录")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--rank-variant", choices=["a0", "a1"], default="a0")
    parser.add_argument("--prompt-version", default=PROMPT_VERSION)
    parser.add_argument("--max-tool-calls", type=int, default=16)
    parser.add_argument("--max-model-requests", type=int, default=24)
    parser.add_argument("--max-total-tokens", type=int, default=48_000)
    parser.add_argument("--max-wall-seconds", type=float, default=240.0)
    parser.add_argument("--model-timeout-s", type=float, default=60.0)
    return parser


# ---- 以下为结果序列化、评分与摘要渲染；需要核对产物时再看 ----


def default_model_options(mode: str) -> dict[str, Any]:
    """影响结果的模型设置；写进 config 并参与复用校验。"""
    if mode == "deepseek":
        return {"thinking_mode": None, "max_tokens": "remaining_budget_per_request"}
    return {"thinking_mode": None, "max_tokens": "ignored_by_fake"}


def _build_config(
    *, experiment_id: str, mode: str, model_name: str, budget: RunBudget,
    rank_variant: str, prompt_version: str, selected_count: int,
    reused_from: str | None = None,
    model_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resolved_model_options = (
        model_options if model_options is not None else default_model_options(mode)
    )
    return {
        "experiment_id": experiment_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "split": "dev",
        "dataset": DATASET,
        "repetition": REPETITION,
        "seed": SEED,
        "mode": mode,
        "model": model_name,
        "model_options": resolved_model_options,
        "prompt_version": prompt_version,
        "prompt_sha256": _prompt_sha256(prompt_version),
        "rank_variant": rank_variant,
        "screening_top_k": budget.screening_top_k,
        "selection": SELECTION_NAME,
        "cases": selected_count,
        "budget": asdict(budget),
        "reused_from": reused_from,
        "code_version": _code_version(),
        "cost": {
            "currency": None,
            "amount": None,
            "note": "未配置计费表，未计算费用；不得把未知费用写成 0 元",
        },
    }


def _build_manifest(experiment_id: str, selected: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "split": "dev",
        "dataset": DATASET,
        "repetition": REPETITION,
        "seed": SEED,
        "selection": SELECTION_NAME,
        "cases": [
            {"order": index, **item} for index, item in enumerate(selected, start=1)
        ],
    }


def score_predictions(
    predictions: list[dict[str, Any]], manifest: dict[str, Any]
) -> list[dict[str, Any]]:
    """独立关联标签评分；只用于真实模型结果，假模型不报告准确率。"""
    by_id = {item["incident_id"]: item for item in manifest["cases"]}
    rows: list[dict[str, Any]] = []
    for prediction in predictions:
        truth = by_id.get(prediction["incident_id"])
        if truth is None:
            continue
        diagnosed = prediction["status"] == "diagnosed"
        candidates = prediction.get("candidates", [])
        top1 = diagnosed and prediction.get("service") == truth["root_cause_service"]
        top3 = diagnosed and truth["root_cause_service"] in candidates[:3]
        fault_hit = diagnosed and prediction.get("fault") == truth["fault"]
        rows.append({
            "incident_id": prediction["incident_id"],
            "case_id": truth["case_id"],
            "root_cause_service": truth["root_cause_service"],
            "fault": truth["fault"],
            "status": prediction["status"],
            "predicted_service": prediction.get("service") or "",
            "predicted_fault": prediction.get("fault") or "",
            "top1_hit": int(top1),
            "top3_hit": int(top3),
            "fault_hit": int(fault_hit),
            "joint_hit": int(top1 and fault_hit),
        })
    return rows


def _write_scores(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _counts(predictions: list[dict[str, Any]], selected_count: int) -> dict[str, int]:
    counts = {"diagnosed": 0, "abstained": 0, "degraded": 0, "failed": 0}
    for prediction in predictions:
        status = prediction.get("status")
        if status in counts:
            counts[status] += 1
    counts["not_run"] = MAX_SMOKE_CASES - selected_count
    counts["total_recorded"] = len(predictions)
    return counts


def render_summary(
    config: dict[str, Any], manifest: dict[str, Any],
    predictions: list[dict[str, Any]], scores: list[dict[str, Any]],
    *, reused_cases: int = 0,
) -> str:
    counts = _counts(predictions, len(manifest["cases"]))
    over_budget = sum(1 for prediction in predictions if prediction.get("budget_exceeded"))
    mode = config["mode"]
    lines = [
        f"# 实验 {config['experiment_id']}",
        "",
        f"- 模式：{mode}；模型：{config['model']}；提示词：{config['prompt_version']}",
        f"- 划分：{config['split']} / {config['dataset']} rep{config['repetition']}；初筛口径：{config['rank_variant']}",
        f"- 选样：{config['selection']}（{len(manifest['cases'])} 例已执行，{counts['not_run']} 例未运行）",
        f"- 终态统计：diagnosed={counts['diagnosed']}，abstained={counts['abstained']}，"
        f"degraded={counts['degraded']}，failed={counts['failed']}；超预算记录={over_budget}",
        "",
    ]
    if reused_cases:
        lines.append(f"- 复用已有预测：{reused_cases} 例（来源 {config.get('reused_from')}，未重复调用模型）")
        lines.append("")
    if mode == "deepseek":
        lines.append("## 真实模型结果")
        lines.append("")
        total = len(scores)
        if total:
            top1 = sum(row["top1_hit"] for row in scores)
            top3 = sum(row["top3_hit"] for row in scores)
            fault_hits = sum(row["fault_hit"] for row in scores)
            joint = sum(row["joint_hit"] for row in scores)
            lines.extend([
                f"- Top-1：{top1}/{total}；Top-3：{top3}/{total}；故障类型：{fault_hits}/{total}；联合：{joint}/{total}",
                "- 拒答、降级和失败不算主 Agent 命中。",
            ])
        else:
            lines.append("- 没有可评分的预测。")
        lines.append("")
    else:
        lines.append("## 假模型流程统计")
        lines.append("")
        lines.append("- 假模型只统计流程与断言，不报告模型准确率或真实用量。")
        lines.append("")

    lines.append("## 逐例记录")
    lines.append("")
    lines.append("| # | incident_id | 终态 | 停止原因 | service | fault | 证据数 | 工具调用 | 模型轮数/发送 | tokens | 耗时ms | error |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for index, prediction in enumerate(predictions, start=1):
        usage = prediction.get("usage", {})
        stop_reason = prediction["stop_reason"]
        service = prediction.get("service") or "-"
        fault = prediction.get("fault") or "-"
        evidence_count = len(prediction.get("evidence", []))
        tool_calls = prediction.get("tool_calls", 0)
        model_rounds = prediction.get("model_requests", 0)
        model_sends = usage.get("model_attempts", 0)
        total_tokens = usage.get("total_tokens", 0)
        elapsed_ms = prediction.get("elapsed_ms", 0)
        error = prediction.get("error") or "-"
        lines.append(
            f"| {index} | {prediction['incident_id']} | {prediction['status']} | "
            f"{stop_reason} | {service} | {fault} | {evidence_count} | "
            f"{tool_calls} | {model_rounds}/{model_sends} | {total_tokens} | "
            f"{elapsed_ms:.1f} | {error} |"
        )
    lines.extend([
        "",
        "## 局限",
        "",
        "- 五例冒烟为刻意挑选的调试集，不用于估计整体准确率；不替代 M6 正式评测。",
        "- 费用未计算（未配置计费表）；用量缺失的请求单独记为 estimated，不能当作零成本。",
        "- 预测先写入 predictions.jsonl，评分阶段再读 manifest 关联标签。",
        "",
    ])
    return "\n".join(lines)


def _evidence_payload(evidence) -> dict[str, Any]:
    window = list(evidence.window) if evidence.window is not None else None
    baseline_window = (
        list(evidence.baseline_window) if evidence.baseline_window is not None else None
    )
    return {
        "evidence_id": evidence.evidence_id,
        "run_id": evidence.run_id,
        "tool_call_id": evidence.tool_call_id,
        "tool": evidence.tool,
        "field": evidence.field,
        "service": evidence.service,
        "window": window,
        "baseline_window": baseline_window,
        "unit": evidence.unit,
        "value": evidence.value,
        "sample_count": evidence.sample_count,
        "quality": evidence.quality,
        "supports_diagnosis": evidence.supports_diagnosis,
    }


def _usage_payload(usage: RunUsage) -> dict[str, Any]:
    payload = asdict(usage)
    payload["total_tokens"] = usage.total_tokens()
    return payload


def _prediction_payload(result: RunResult) -> dict[str, Any]:
    diagnosis = result.diagnosis
    usage = result.usage
    return {
        "run_id": result.run_id,
        "incident_id": result.incident_id,
        "status": result.status,
        "stop_reason": result.stop_reason,
        "degraded": result.degraded,
        "candidates": list(diagnosis.candidates),
        "service": diagnosis.service,
        "fault": diagnosis.fault,
        "claims": [
            {"claim": claim.claim, "evidence_ids": list(claim.evidence_ids)}
            for claim in diagnosis.claims
        ],
        "counter_evidence": list(diagnosis.counter_evidence),
        "limitations": list(diagnosis.limitations),
        "next_step": diagnosis.next_step,
        "evidence": [_evidence_payload(evidence) for evidence in result.evidence],
        "tool_calls": usage.tool_calls,
        "executed_tool_calls": usage.executed_tool_calls,
        "model_requests": usage.model_requests,
        "screening_tool_calls": usage.screening_tool_calls,
        "usage": _usage_payload(usage),
        "elapsed_ms": result.elapsed_ms,
        "error": None,
        "budget_exceeded": result.budget_exceeded,
    }


def _failed_prediction(incident_id: str, run_id: str, exc: Exception) -> dict[str, Any]:
    usage = RunUsage()
    return {
        "run_id": run_id,
        "incident_id": incident_id,
        "status": "failed",
        "stop_reason": "exception",
        "degraded": False,
        "candidates": [],
        "service": None,
        "fault": "unknown",
        "claims": [],
        "counter_evidence": [],
        "limitations": [],
        "next_step": None,
        "evidence": [],
        "tool_calls": 0,
        "executed_tool_calls": 0,
        "model_requests": 0,
        "screening_tool_calls": 0,
        "usage": _usage_payload(usage),
        "elapsed_ms": 0.0,
        "error": f"{type(exc).__name__}: {_clip(str(exc))}",
        "budget_exceeded": False,
    }


def _write_events(handle, result: RunResult) -> None:
    for event in result.events:
        record = {
            "run_id": result.run_id,
            "incident_id": result.incident_id,
            "seq": event.seq,
            "kind": event.kind,
            "payload": event.payload,
        }
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    handle.flush()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _code_version() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PUBLIC_DIR, capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if completed.returncode != 0 or not completed.stdout.strip():
        return "unknown"
    return completed.stdout.strip()


def _prompt_sha256(version: str) -> str:
    return hashlib.sha256(prompt_path(version).read_bytes()).hexdigest()


def _clip(text: str, limit: int = 200) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


if __name__ == "__main__":
    raise SystemExit(main())
