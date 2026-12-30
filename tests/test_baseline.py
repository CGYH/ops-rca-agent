import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from ops_rca.baseline import main, rank_services
from ops_rca.replay import TimeWindow

NORMAL = TimeWindow("normal", 700, 1000)
OBSERVATION = TimeWindow("observation", 1000, 1060)


def _frame(times: list[int], **columns: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"time": times, **columns})


def test_rank_services_orders_by_max_metric_score() -> None:
    metrics = _frame(
        [700, 800, 900, 1000, 1010, 1020],
        a_cpu=[1.0, 2.0, 3.0, 5.0, 6.0, 7.0],
        b_latency=[10.0, 11.0, 12.0, 12.0, 13.0, 14.0],
    )
    result = rank_services(metrics, NORMAL, OBSERVATION)
    assert [candidate.service for candidate in result.candidates] == ["a", "b"]
    assert result.candidates[0].driver.metric == "cpu"
    assert result.candidates[0].score == pytest.approx(4.0)
    assert result.candidates[1].score == pytest.approx(2.0)
    assert result.skipped_metrics == 0


def test_tie_is_sorted_by_service_name() -> None:
    metrics = _frame(
        [700, 800, 900, 1000, 1010, 1020],
        zz_cpu=[1.0, 2.0, 3.0, 6.0, 7.0, 8.0],
        aa_cpu=[1.0, 2.0, 3.0, 6.0, 7.0, 8.0],
    )
    result = rank_services(metrics, NORMAL, OBSERVATION)
    assert [candidate.service for candidate in result.candidates] == ["aa", "zz"]


def test_windows_are_left_closed_right_open() -> None:
    metrics = _frame(
        [699, 700, 999, 1000, 1059, 1060],
        s_cpu=[100.0, 1.0, 2.0, 10.0, 20.0, 200.0],
    )
    result = rank_services(metrics, NORMAL, OBSERVATION)
    driver = result.candidates[0].driver
    assert driver.normal_n == 2
    assert driver.observation_n == 2
    assert driver.normal_mean == pytest.approx(1.5)
    assert driver.observation_mean == pytest.approx(15.0)
    assert driver.normal_std == pytest.approx(0.70710678, rel=1e-6)


def test_constant_column_is_kept_by_a0_and_removed_by_variant() -> None:
    metrics = _frame(
        [700, 800, 900, 1000, 1010],
        const_cpu=[0.1, 0.1, 0.1, 5.0, 6.0],
        zero_cpu=[0.0, 0.0, 0.0, 1.0, 2.0],
    )
    a0 = rank_services(metrics, NORMAL, OBSERVATION)
    assert [candidate.service for candidate in a0.candidates] == ["const"]
    assert a0.candidates[0].driver.normal_distinct == 1
    assert a0.candidates[0].score > 1e10

    variant = rank_services(metrics, NORMAL, OBSERVATION, min_normal_distinct=1)
    assert variant.candidates == ()
    assert variant.skipped_metrics == 2


def test_negative_change_still_returns_candidate() -> None:
    metrics = _frame(
        [700, 800, 900, 1000, 1010, 1020],
        fall_cpu=[5.0, 6.0, 7.0, 1.0, 2.0, 3.0],
    )
    result = rank_services(metrics, NORMAL, OBSERVATION)
    assert len(result.candidates) == 1
    assert result.candidates[0].score == pytest.approx(-4.0)


def test_missing_and_empty_metrics_return_empty() -> None:
    missing = _frame(
        [700, 800, 900, 1000, 1010],
        broken_cpu=[None, None, 1.0, 2.0, 3.0],
    )
    result = rank_services(missing, NORMAL, OBSERVATION)
    assert result.candidates == ()
    assert result.skipped_metrics == 1

    no_columns = pd.DataFrame({"time": [700, 1000]})
    empty = rank_services(no_columns, NORMAL, OBSERVATION)
    assert empty.candidates == ()
    assert empty.skipped_metrics == 0


def test_service_name_uses_first_underscore_and_max_metric() -> None:
    metrics = _frame(
        [700, 800, 900, 1000, 1010, 1020],
        **{
            "frontend-external_workload": [1.0, 2.0, 3.0, 10.0, 11.0, 12.0],
            "frontend_cpu": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "frontend_mem": [1.0, 2.0, 3.0, 20.0, 21.0, 22.0],
            "checkoutservice_cpu": [3.0, 2.0, 1.0, 0.0, -1.0, -2.0],
        },
    )
    result = rank_services(metrics, NORMAL, OBSERVATION)
    assert [candidate.service for candidate in result.candidates] == [
        "frontend", "frontend-external", "checkoutservice",
    ]
    assert result.candidates[0].driver.metric == "mem"
    assert result.candidates[2].score == pytest.approx(-3.0)


def _write_two_case_dataset(write_raw_dataset, raw_dir: Path) -> None:
    write_raw_dataset(raw_dir, [
        {
            "case_id": "re2ob_checkoutservice_cpu_1",
            "root_cause_service": "checkoutservice",
            "fault": "cpu",
            "metrics": _frame(
                [700, 800, 900, 1000, 1010, 1020],
                checkoutservice_cpu=[0.1, 0.2, 0.3, 5.0, 6.0, 7.0],
                frontend_latency_90=[0.5, 0.5, 0.5, 0.6, 0.6, 0.6],
            ),
        },
        {
            "case_id": "re2ob_frontend_mem_1",
            "root_cause_service": "frontend",
            "fault": "mem",
            "metrics": _frame(
                [700, 800, 900, 1000, 1010, 1020],
                frontend_mem=[1.0, 2.0, 3.0, 10.0, 11.0, 12.0],
                checkoutservice_cpu=[1.0, 2.0, 3.0, 3.0, 3.0, 3.0],
            ),
        },
    ])


def test_cli_writes_anonymous_predictions_and_private_scores(tmp_path, write_raw_dataset) -> None:
    raw_dir = tmp_path / "raw"
    _write_two_case_dataset(write_raw_dataset, raw_dir)
    output = tmp_path / "out"
    assert main(["--raw-dir", str(raw_dir), "--output", str(output), "--limit", "2"]) == 0
    for name in ("config.json", "manifest.json", "predictions.jsonl", "scores.csv", "summary.md"):
        assert (output / name).exists()

    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert config["dataset"] == "RE2-OB"
    assert config["parameters"]["min_normal_distinct_values"] == 0
    assert "versions" in config

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["incident_case_map"].values()) == {
        "re2ob_checkoutservice_cpu_1", "re2ob_frontend_mem_1",
    }
    predictions_text = (output / "predictions.jsonl").read_text(encoding="utf-8")
    assert "re2ob_" not in predictions_text
    assert "root_cause" not in predictions_text
    lines = [json.loads(line) for line in predictions_text.splitlines()]
    assert len(lines) == 2
    assert all(line["incident_id"].startswith("inc-") for line in lines)

    with (output / "scores.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert {row["top1_hit"] for row in rows} == {"True"}
    summary = (output / "summary.md").read_text(encoding="utf-8")
    assert "Top-1：2/2" in summary

    variant_output = tmp_path / "variant"
    main(["--raw-dir", str(raw_dir), "--output", str(variant_output), "--limit", "2", "--exclude-constant"])
    variant_config = json.loads((variant_output / "config.json").read_text(encoding="utf-8"))
    assert variant_config["parameters"]["min_normal_distinct_values"] == 1
