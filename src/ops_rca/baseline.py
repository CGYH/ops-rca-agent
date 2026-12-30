"""M1.1 统计基线：按指标 z-score 给服务排序。

score = (观察窗均值 - 正常窗均值) / 正常窗样本标准差(ddof=1)
服务得分 = 该服务所有有效指标得分的最大值

排序函数只收指标和时间窗，不读标签、案例名或文件路径。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ops_rca.config import DEFAULT_RAW_DIR
from ops_rca.replay import Replay, TimeWindow

BASELINE_NAME = "rule_metric_zscore"
DEFAULT_LIMIT = 30
TOP_N = 3
TOP3_JOINER = "|"


@dataclass(frozen=True)
class MetricScore:
    metric: str
    score: float
    normal_mean: float
    normal_std: float
    normal_n: int
    normal_distinct: int
    observation_mean: float
    observation_n: int


@dataclass(frozen=True)
class ServiceCandidate:
    service: str
    score: float
    driver: MetricScore


@dataclass(frozen=True)
class RankingResult:
    candidates: tuple[ServiceCandidate, ...]
    skipped_metrics: int


def _metric_score(
    metric: str,
    normal_series: pd.Series,
    observation_series: pd.Series,
    min_normal_distinct: int,
) -> MetricScore | None:
    """算单个指标的分数；样本不足、常量、零标准差或非有限值返回 None。"""
    normal = pd.to_numeric(normal_series, errors="coerce").dropna()
    observation = pd.to_numeric(observation_series, errors="coerce").dropna()
    if len(normal) < 2 or len(observation) < 1:
        return None
    normal_distinct = int(normal.nunique())
    if normal_distinct <= min_normal_distinct:
        return None
    normal_mean = float(normal.mean())
    normal_std = float(normal.std(ddof=1))
    observation_mean = float(observation.mean())
    if not all(math.isfinite(value) for value in (normal_mean, normal_std, observation_mean)):
        return None
    if normal_std == 0.0:
        return None
    score = (observation_mean - normal_mean) / normal_std
    if not math.isfinite(score):
        return None
    return MetricScore(
        metric=metric,
        score=score,
        normal_mean=normal_mean,
        normal_std=normal_std,
        normal_n=int(len(normal)),
        normal_distinct=normal_distinct,
        observation_mean=observation_mean,
        observation_n=int(len(observation)),
    )


def rank_services(
    metrics: pd.DataFrame,
    normal_window: TimeWindow,
    observation_window: TimeWindow,
    min_normal_distinct: int = 0,
) -> RankingResult:
    """按服务最大指标分排序；同分按服务名升序。没有有效指标时返回空。"""
    if "time" not in metrics.columns:
        raise ValueError("metrics 缺少 time 列")
    if min_normal_distinct < 0:
        raise ValueError("min_normal_distinct 不能为负")
    times = pd.to_numeric(metrics["time"], errors="coerce")
    normal_mask = (times >= normal_window.start_s) & (times < normal_window.end_s)
    observation_mask = (times >= observation_window.start_s) & (times < observation_window.end_s)
    normal_part = metrics.loc[normal_mask].drop(columns=["time"])
    observation_part = metrics.loc[observation_mask].drop(columns=["time"])

    best_by_service: dict[str, ServiceCandidate] = {}
    skipped = 0
    for column in normal_part.columns:
        service, separator, metric = str(column).partition("_")
        if not separator or not metric:
            skipped += 1
            continue
        driver = _metric_score(
            metric,
            normal_part[column],
            observation_part.get(column, pd.Series(dtype=float)),
            min_normal_distinct,
        )
        if driver is None:
            skipped += 1
            continue
        candidate = ServiceCandidate(service=service, score=driver.score, driver=driver)
        previous = best_by_service.get(service)
        if previous is None or candidate.score > previous.score:
            best_by_service[service] = candidate

    candidates = tuple(sorted(best_by_service.values(), key=lambda item: (-item.score, item.service)))
    return RankingResult(candidates=candidates, skipped_metrics=skipped)


@dataclass(frozen=True)
class CaseOutcome:
    incident_id: str
    case_id: str
    root_cause_service: str
    fault: str
    result: RankingResult

    @property
    def top3(self) -> list[str]:
        return [candidate.service for candidate in self.result.candidates[:TOP_N]]

    @property
    def predicted_service(self) -> str | None:
        return self.result.candidates[0].service if self.result.candidates else None

    @property
    def top1_hit(self) -> bool:
        return self.predicted_service == self.root_cause_service

    @property
    def top3_hit(self) -> bool:
        return self.root_cause_service in self.top3


def _candidate_to_dict(candidate: ServiceCandidate) -> dict[str, Any]:
    driver = candidate.driver
    return {
        "service": candidate.service,
        "score": candidate.score,
        "driver": {
            "metric": driver.metric,
            "score": driver.score,
            "normal_mean": driver.normal_mean,
            "normal_std": driver.normal_std,
            "normal_n": driver.normal_n,
            "normal_distinct": driver.normal_distinct,
            "observation_mean": driver.observation_mean,
            "observation_n": driver.observation_n,
        },
    }


def _collect_outcomes(
    replay: Replay, *, variant: str, min_normal_distinct: int
) -> list[CaseOutcome]:
    outcomes: list[CaseOutcome] = []
    for incident in replay.incidents():
        windows = incident.windows
        result = rank_services(
            replay.metrics(incident.incident_id),
            windows["normal"],
            windows["observation"],
            min_normal_distinct=min_normal_distinct,
        )
        labels = replay.labels(incident.incident_id)
        outcomes.append(
            CaseOutcome(
                incident_id=incident.incident_id,
                case_id=labels.case_id,
                root_cause_service=labels.root_cause_service,
                fault=labels.fault,
                result=result,
            )
        )
    return outcomes


def _write_predictions(path: Path, outcomes: list[CaseOutcome], variant: str) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for outcome in outcomes:
            record = {
                "incident_id": outcome.incident_id,
                "method": BASELINE_NAME,
                "variant": variant,
                "candidates": [_candidate_to_dict(c) for c in outcome.result.candidates],
                "top1": outcome.predicted_service,
                "top3": outcome.top3,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _score_row(outcome: CaseOutcome) -> dict[str, Any]:
    top_candidate = outcome.result.candidates[0] if outcome.result.candidates else None
    driver = top_candidate.driver if top_candidate else None
    return {
        "incident_id": outcome.incident_id,
        "case_id": outcome.case_id,
        "root_cause_service": outcome.root_cause_service,
        "fault": outcome.fault,
        "predicted_service": outcome.predicted_service or "",
        "top1_hit": outcome.top1_hit,
        "top3_hit": outcome.top3_hit,
        "top3": TOP3_JOINER.join(outcome.top3),
        "driver_metric": driver.metric if driver else "",
        "driver_score": driver.score if driver else "",
        "normal_mean": driver.normal_mean if driver else "",
        "normal_std": driver.normal_std if driver else "",
        "normal_n": driver.normal_n if driver else "",
        "normal_distinct": driver.normal_distinct if driver else "",
        "observation_mean": driver.observation_mean if driver else "",
        "observation_n": driver.observation_n if driver else "",
    }


SCORE_COLUMNS = [
    "incident_id", "case_id", "root_cause_service", "fault", "predicted_service",
    "top1_hit", "top3_hit", "top3", "driver_metric", "driver_score",
    "normal_mean", "normal_std", "normal_n", "normal_distinct",
    "observation_mean", "observation_n",
]


def _write_scores(path: Path, outcomes: list[CaseOutcome]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORE_COLUMNS)
        writer.writeheader()
        for outcome in outcomes:
            writer.writerow(_score_row(outcome))


def _summary_markdown(
    outcomes: list[CaseOutcome],
    *,
    variant: str,
    args: argparse.Namespace,
    config: dict[str, Any],
) -> str:
    total = len(outcomes)
    top1 = sum(1 for outcome in outcomes if outcome.top1_hit)
    top3 = sum(1 for outcome in outcomes if outcome.top3_hit)
    lines = [
        f"# 规则基线结果（{variant}）",
        "",
        "## 参数",
        f"- dataset={args.dataset}, repetition={args.repetition}, limit={args.limit}",
        "- 时间窗：normal [t-300, t)，observation [t, t+60)，告警时刻 t+60；左闭右开",
        f"- 常量过滤：min_normal_distinct={config['parameters']['min_normal_distinct_values']}"
        "（0 为 A0 原口径）",
        "- score = (observation_mean - normal_mean) / normal_std(ddof=1)；服务分 = 该服务最大指标分",
        f"- 环境：python {platform.python_version()}，pandas {pd.__version__}，numpy {np.__version__}",
        "",
        "## 总结果",
        f"- Top-1：{top1}/{total}（{top1 / total:.2%}）" if total else "- Top-1：0/0",
        f"- Top-3：{top3}/{total}（{top3 / total:.2%}）" if total else "- Top-3：0/0",
        "",
        "## 按故障类型",
        "| fault | n | Top-1 | Top-3 |",
        "|---|---:|---:|---:|",
    ]
    faults = sorted({outcome.fault for outcome in outcomes})
    for fault in faults:
        group = [outcome for outcome in outcomes if outcome.fault == fault]
        hit1 = sum(1 for outcome in group if outcome.top1_hit)
        hit3 = sum(1 for outcome in group if outcome.top3_hit)
        lines.append(f"| {fault} | {len(group)} | {hit1}/{len(group)} | {hit3}/{len(group)} |")

    lines.extend(["", "## 错例（首选错误）", "", "| case | 正确服务 | 故障 | 首选 | 首选驱动指标 | 正确服务排名 | 前三名 |", "|---|---|---|---|---|---:|---|"])
    for outcome in outcomes:
        if outcome.top1_hit:
            continue
        top = outcome.result.candidates[0] if outcome.result.candidates else None
        ranked = [candidate.service for candidate in outcome.result.candidates]
        rank = ranked.index(outcome.root_cause_service) + 1 if outcome.root_cause_service in ranked else 0
        lines.append(
            f"| {outcome.case_id} | {outcome.root_cause_service} | {outcome.fault} | "
            f"{outcome.predicted_service or '-'} | {top.driver.metric if top else '-'} | "
            f"{rank or '-'} | {', '.join(outcome.top3)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _config_payload(args: argparse.Namespace, variant: str) -> dict[str, Any]:
    inject = {"normal_s": 300, "observation_s": 60, "alert_offset_s": 60}
    return {
        "experiment": f"dev-baseline-{variant}",
        "dataset": args.dataset,
        "repetition": args.repetition,
        "limit": args.limit,
        "seed": args.seed,
        "window": inject,
        "parameters": {
            "min_normal_distinct_values": 1 if args.exclude_constant else 0,
            "ddof": 1,
            "score_formula": "(observation_mean - normal_mean) / normal_std",
            "service_score": "max(metric_score)",
            "top_n": TOP_N,
        },
        "preprocessing": "read raw metrics.parquet wide table; no resampling; end-exclusive windows",
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _write_experiment(
    output_dir: Path,
    replay: Replay,
    outcomes: list[CaseOutcome],
    *,
    variant: str,
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = _config_payload(args, variant)
    (output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "dataset": args.dataset,
        "repetition": args.repetition,
        "limit": args.limit,
        "seed": args.seed,
        "case_order": [outcome.incident_id for outcome in outcomes],
        "incident_case_map": replay.mapping(),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_predictions(output_dir / "predictions.jsonl", outcomes, variant)
    _write_scores(output_dir / "scores.csv", outcomes)
    (output_dir / "summary.md").write_text(
        _summary_markdown(outcomes, variant=variant, args=args, config=config), encoding="utf-8"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M1.1 规则指标基线")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--dataset", default="RE2-OB")
    parser.add_argument("--repetition", type=int, default=1)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude-constant", action="store_true")
    parser.add_argument("--seed", default="dev")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    replay = Replay(
        raw_dir=args.raw_dir,
        dataset=args.dataset,
        repetition=args.repetition,
        limit=args.limit,
        seed=args.seed,
    )
    variant = "exclude_constant" if args.exclude_constant else "a0"
    min_distinct = 1 if args.exclude_constant else 0
    outcomes = _collect_outcomes(replay, variant=variant, min_normal_distinct=min_distinct)
    _write_experiment(args.output, replay, outcomes, variant=variant, args=args)
    top1 = sum(1 for outcome in outcomes if outcome.top1_hit)
    top3 = sum(1 for outcome in outcomes if outcome.top3_hit)
    elapsed = time.perf_counter() - started
    print(f"variant={variant} cases={len(outcomes)} top1={top1}/{len(outcomes)} top3={top3}/{len(outcomes)} elapsed={elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
