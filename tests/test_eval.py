"""M2.4 eval 入口测试：固定五例选样、离线落盘、先预测后评分与参数拒绝。"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from ops_rca.eval import (
    PREDICTION_KEYS,
    SMOKE_COMBOS,
    load_reuse,
    main,
    run_batch,
    score_predictions,
    select_smoke_incidents,
)
from ops_rca.fake_model import SmokeModel
from ops_rca.replay import Replay
from ops_rca.runner import RunBudget

SERVICES = (
    "checkoutservice", "currencyservice", "emailservice",
    "productcatalogservice", "recommendationservice",
)
FAULTS = ("cpu", "mem", "disk", "delay", "loss", "socket")


def _case_spec(service: str, fault: str, index: int) -> dict:
    metrics = pd.DataFrame({
        "time": [700, 800, 900, 1000, 1030, 1059],
        f"{service}_cpu": [1.0, 2.0, 3.0, 7.0, 8.0, 9.0],
        "frontend_latency-90": [0.5, 0.5, 0.5, 0.7, 0.7, 0.7],
    })
    logs = pd.DataFrame({
        "timestamp": [1000],
        "container_name": [service],
        "message": ["request ok"],
    })
    return {
        "case_id": f"secret_case_{index}",
        "root_cause_service": service,
        "fault": fault,
        "metrics": metrics,
        "logs": logs,
    }


def _thirty_cases(tmp_path, write_raw_dataset):
    specs = []
    index = 0
    for service in SERVICES:
        for fault in FAULTS:
            index += 1
            specs.append(_case_spec(service, fault, index))
    raw_dir = tmp_path / "raw_eval"
    write_raw_dataset(raw_dir, specs)
    replay = Replay(raw_dir, limit=30)
    return replay, raw_dir


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_select_smoke_incidents_uses_fixed_combos_in_order(tmp_path, write_raw_dataset) -> None:
    replay, _ = _thirty_cases(tmp_path, write_raw_dataset)
    selected = select_smoke_incidents(replay, 5)
    assert [(item["root_cause_service"], item["fault"]) for item in selected] == list(SMOKE_COMBOS)
    for item in selected:
        assert item["incident_id"] != item["case_id"]
        assert item["incident_id"].startswith("inc-")
    assert len(select_smoke_incidents(replay, 2)) == 2


def test_fake_batch_writes_outputs_without_labels(tmp_path, write_raw_dataset) -> None:
    replay, _ = _thirty_cases(tmp_path, write_raw_dataset)
    selected = select_smoke_incidents(replay, 5)[:3]
    run_dir = run_batch(
        replay=replay, selected=selected, model=SmokeModel(), mode="fake",
        model_name="fake", budget=RunBudget(), rank_variant="a0",
        prompt_version="v1", experiment_id="exp-fake", output_root=tmp_path / "eval",
    )
    for name in ("config.json", "manifest.json", "predictions.jsonl", "events.jsonl", "summary.md"):
        assert (run_dir / name).exists()
    assert not (run_dir / "scores.csv").exists()

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["mode"] == "fake"
    assert config["model"] == "fake"
    assert config["prompt_version"] == "v1"
    assert config["rank_variant"] == "a0"
    assert config["budget"]["max_tool_calls"] == 16
    assert config["cost"]["amount"] is None
    assert len(config["prompt_sha256"]) == 64

    predictions = _read_jsonl(run_dir / "predictions.jsonl")
    assert len(predictions) == 3
    prediction_text = json.dumps(predictions, ensure_ascii=False)
    assert "secret_case" not in prediction_text
    assert "case_id" not in prediction_text
    for prediction, item in zip(predictions, selected):
        assert set(prediction.keys()) == set(PREDICTION_KEYS)
        assert prediction["incident_id"] == item["incident_id"]
        assert prediction["status"] == "diagnosed"
        assert prediction["stop_reason"] == "final"
        assert prediction["service"] == item["root_cause_service"]
        assert prediction["evidence"][0]["field"] == "candidates.0.score"
        assert prediction["evidence"][0]["service"] == item["root_cause_service"]
        assert prediction["evidence"][0]["baseline_window"] == [700, 1000]
        assert prediction["model_requests"] == 2
        assert prediction["tool_calls"] == 1
        assert prediction["error"] is None

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert [item["incident_id"] for item in manifest["cases"]] == [item["incident_id"] for item in selected]
    assert manifest["cases"][0]["case_id"].startswith("secret_case")

    events = _read_jsonl(run_dir / "events.jsonl")
    kinds = {event["kind"] for event in events}
    assert {"run_started", "screening_finished", "tool_called", "evidence_registered", "run_finished"} <= kinds
    tool_event = next(event for event in events if event["kind"] == "tool_called")
    assert "result" in tool_event["payload"]

    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "假模型流程统计" in summary
    assert "不报告模型准确率" in summary
    assert "五例冒烟为刻意挑选的调试集" in summary
    assert "diagnosed=3" in summary


def test_deepseek_mode_scores_predictions_after_writing(tmp_path, write_raw_dataset) -> None:
    replay, _ = _thirty_cases(tmp_path, write_raw_dataset)
    selected = select_smoke_incidents(replay, 5)[:2]
    run_dir = run_batch(
        replay=replay, selected=selected, model=SmokeModel(), mode="deepseek",
        model_name="deepseek-stub", budget=RunBudget(), rank_variant="a0",
        prompt_version="v1", experiment_id="exp-score", output_root=tmp_path / "eval",
    )
    predictions = _read_jsonl(run_dir / "predictions.jsonl")
    assert len(predictions) == 2
    assert (run_dir / "scores.csv").exists()
    scores = (run_dir / "scores.csv").read_text(encoding="utf-8").splitlines()
    assert len(scores) == 3
    assert "top1_hit" in scores[0]
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "真实模型结果" in summary
    assert "Top-1：2/2" in summary
    assert "故障类型：0/2" in summary


def test_score_predictions_counts_abstained_and_degraded_as_miss() -> None:
    manifest = {"cases": [
        {"order": 1, "incident_id": "inc-1", "case_id": "c1",
         "root_cause_service": "svc-a", "fault": "cpu"},
        {"order": 2, "incident_id": "inc-2", "case_id": "c2",
         "root_cause_service": "svc-b", "fault": "mem"},
    ]}
    predictions = [
        {"incident_id": "inc-1", "status": "abstained", "candidates": ["svc-a"],
         "service": None, "fault": "cpu"},
        {"incident_id": "inc-2", "status": "degraded", "candidates": ["svc-b"],
         "service": None, "fault": "unknown"},
    ]
    rows = score_predictions(predictions, manifest)
    assert [row["top1_hit"] for row in rows] == [0, 0]
    assert [row["top3_hit"] for row in rows] == [0, 0]
    assert [row["fault_hit"] for row in rows] == [0, 0]


class _CountingSmokeModel:
    def __init__(self) -> None:
        self.inner = SmokeModel()
        self.calls = 0

    def complete(self, messages, *, max_tokens: int | None = None):
        self.calls += 1
        return self.inner.complete(messages, max_tokens=max_tokens)


def test_batch_reuses_same_config_prediction_without_rerun(tmp_path, write_raw_dataset) -> None:
    replay, _ = _thirty_cases(tmp_path, write_raw_dataset)
    selected = select_smoke_incidents(replay, 5)[:2]
    output_root = tmp_path / "eval"

    first_model = _CountingSmokeModel()
    run_batch(
        replay=replay, selected=selected[:1], model=first_model, mode="fake",
        model_name="fake", budget=RunBudget(), rank_variant="a0",
        prompt_version="v1", experiment_id="exp-single", output_root=output_root,
    )
    assert first_model.calls == 2

    reuse = load_reuse(output_root, "exp-single")
    second_model = _CountingSmokeModel()
    run_dir = run_batch(
        replay=replay, selected=selected, model=second_model, mode="fake",
        model_name="fake", budget=RunBudget(), rank_variant="a0",
        prompt_version="v1", experiment_id="exp-five", output_root=output_root,
        reuse=reuse,
    )
    assert second_model.calls == 2
    predictions = _read_jsonl(run_dir / "predictions.jsonl")
    assert len(predictions) == 2
    assert predictions[0] == reuse["predictions"][selected[0]["incident_id"]]
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "复用已有预测：1 例" in summary

    with pytest.raises(ValueError, match="配置不一致"):
        run_batch(
            replay=replay, selected=selected[:1], model=SmokeModel(), mode="fake",
            model_name="fake", budget=RunBudget(), rank_variant="a1",
            prompt_version="v1", experiment_id="exp-mismatch",
            output_root=tmp_path / "eval2", reuse=reuse,
        )


def test_cli_runs_offline_and_rejects_unimplemented_or_duplicate(
    tmp_path, write_raw_dataset, monkeypatch, capsys
) -> None:
    _, raw_dir = _thirty_cases(tmp_path, write_raw_dataset)
    monkeypatch.setattr("ops_rca.eval.DEFAULT_RAW_DIR", raw_dir)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    output_root = tmp_path / "out"

    assert main([
        "--model", "fake", "--limit", "1", "--output-root", str(output_root),
        "--experiment-id", "cli-exp", "--max-tool-calls", "4", "--max-model-requests", "4",
    ]) == 0
    run_dir = output_root / "cli-exp"
    assert len(_read_jsonl(run_dir / "predictions.jsonl")) == 1
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["cases"] == 1
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "4 例未运行" in summary

    assert main([
        "--model", "fake", "--limit", "1", "--output-root", str(output_root),
        "--experiment-id", "cli-exp",
    ]) == 2
    assert len(_read_jsonl(run_dir / "predictions.jsonl")) == 1

    assert main(["--groups", "C"]) == 2
    assert "仅支持 B 组" in capsys.readouterr().out
    assert main(["--model", "deepseek", "--limit", "1"]) == 2
    assert "DEEPSEEK_API_KEY" in capsys.readouterr().out
    assert main(["--limit", "6"]) == 2
    with pytest.raises(SystemExit) as split_error:
        main(["--split", "test"])
    assert split_error.value.code == 2
