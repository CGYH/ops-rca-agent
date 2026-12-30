from pathlib import Path

import pandas as pd

from ops_rca.replay import Replay
from ops_rca.tools.common import MAX_RESULT_TOKENS, IncidentContext
from ops_rca.tools.logs import (
    MAX_KEYWORD_CHARS,
    MAX_PATTERN_CHARS,
    MAX_SERVICE_CHARS,
    search_logs,
)


def _context(tmp_path: Path, write_raw_dataset, logs: pd.DataFrame) -> IncidentContext:
    raw_dir = tmp_path / "raw"
    write_raw_dataset(raw_dir, [{
        "case_id": "re2ob_checkoutservice_cpu_1",
        "root_cause_service": "checkoutservice",
        "fault": "cpu",
        "logs": logs,
    }])
    replay = Replay(raw_dir, limit=1)
    return IncidentContext(replay=replay, incident_id=replay.incident_ids()[0])


def _logs(tmp_path: Path, write_raw_dataset) -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": [999, 1000, 1005, 1005, 1010, 1060],
        "container_name": [
            "checkoutservice", "checkoutservice", "checkoutservice",
            "frontend", "checkoutservice", "checkoutservice",
        ],
        "message": [
            "outside window", "request started", "payment failed for 12345",
            "payment failed for 67890", "payment failed for 99999", "payment failed for 00000",
        ],
    })


def test_search_logs_filters_window_service_and_keywords(tmp_path, write_raw_dataset) -> None:
    ctx = _context(tmp_path, write_raw_dataset, _logs(tmp_path, write_raw_dataset))
    result = search_logs(ctx, service="checkoutservice", window="observation", keywords="payment")
    assert result.status == "ok"
    assert result.data["total_logs_in_window"] == 3
    assert result.data["total_matches"] == 2
    assert result.data["returned_rows"] == 2
    assert [row["timestamp"] for row in result.data["rows"]] == [1005, 1010]
    assert result.data["patterns"] == [{"pattern": "payment failed for <n>", "count": 2}]
    assert result.data["time_distribution"] == [
        {"bucket_start_s": 1000, "count": 1},
        {"bucket_start_s": 1010, "count": 1},
    ]
    assert result.truncated is False


def test_search_logs_keyword_is_case_insensitive(tmp_path, write_raw_dataset) -> None:
    ctx = _context(tmp_path, write_raw_dataset, _logs(tmp_path, write_raw_dataset))
    result = search_logs(ctx, service="checkoutservice", window="observation", keywords="PAYMENT")
    assert result.status == "ok"
    assert result.data["total_matches"] == 2


def test_search_logs_truncates_rows_and_clamps_limit(tmp_path, write_raw_dataset) -> None:
    ctx = _context(tmp_path, write_raw_dataset, _logs(tmp_path, write_raw_dataset))
    result = search_logs(ctx, service="checkoutservice", window="observation", limit=1)
    assert result.status == "ok"
    assert result.data["returned_rows"] == 1
    assert result.data["total_matches"] == 3
    assert result.truncated is True

    clamped = search_logs(ctx, service="checkoutservice", window="observation", limit=99)
    assert clamped.data["limit"] == 20
    assert clamped.truncated is True
    assert any("上限" in warning for warning in clamped.warnings)

    assert search_logs(ctx, limit=0).status == "invalid_args"
    assert search_logs(ctx, limit="5").status == "invalid_args"


def test_search_logs_distinguishes_no_logs_from_no_match(tmp_path, write_raw_dataset) -> None:
    ctx = _context(tmp_path, write_raw_dataset, _logs(tmp_path, write_raw_dataset))
    no_logs = search_logs(ctx, service="emailservice", window="observation")
    assert no_logs.status == "empty"
    assert no_logs.data["total_logs_in_window"] == 0
    assert any("没有日志" in warning for warning in no_logs.warnings)

    no_match = search_logs(ctx, window="observation", keywords="zzz-not-there")
    assert no_match.status == "empty"
    assert no_match.data["total_logs_in_window"] == 4
    assert no_match.data["total_matches"] == 0
    assert any("没有命中" in warning for warning in no_match.warnings)


def test_search_logs_rejects_bad_inputs(tmp_path, write_raw_dataset) -> None:
    ctx = _context(tmp_path, write_raw_dataset, _logs(tmp_path, write_raw_dataset))
    assert search_logs(ctx, window="bad").status == "invalid_args"
    assert search_logs(ctx, keywords=123).status == "invalid_args"
    assert search_logs(ctx, service="").status == "invalid_args"
    assert search_logs(ctx, service="s" * (MAX_SERVICE_CHARS + 1)).status == "invalid_args"
    assert search_logs(ctx, keywords="k" * (MAX_KEYWORD_CHARS + 1)).status == "invalid_args"
    unknown = IncidentContext(replay=ctx.replay, incident_id="inc-missing")
    assert search_logs(unknown).status == "invalid_args"
    long_window = search_logs(ctx, window="w" * 9000)
    assert long_window.status == "invalid_args"
    assert long_window.data["error"] == "window 过长"
    assert long_window.to_dict()["meta"]["token_estimate"] <= MAX_RESULT_TOKENS


def test_search_logs_rejects_non_string_window(tmp_path, write_raw_dataset) -> None:
    ctx = _context(tmp_path, write_raw_dataset, _logs(tmp_path, write_raw_dataset))
    for bad_window in (None, [], 123):
        result = search_logs(ctx, window=bad_window)
        assert result.status == "invalid_args"
        assert result.data["error"] == "window 必须是非空字符串"


def test_search_logs_stays_within_token_budget(tmp_path, write_raw_dataset) -> None:
    logs = pd.DataFrame({
        "timestamp": list(range(1000, 1030)),
        "container_name": ["checkoutservice"] * 30,
        "message": [f"very long message number {index} " + "x" * 400 for index in range(30)],
    })
    ctx = _context(tmp_path, write_raw_dataset, logs)
    result = search_logs(ctx, service="checkoutservice", window="observation", limit=20)
    payload = result.to_dict()
    assert payload["meta"]["token_estimate"] <= MAX_RESULT_TOKENS
    assert result.truncated is True
    assert result.data["returned_rows"] < 20


def test_search_logs_limits_long_patterns_and_keeps_budget(tmp_path, write_raw_dataset) -> None:
    logs = pd.DataFrame({
        "timestamp": [1000, 1005, 1010],
        "container_name": ["checkoutservice"] * 3,
        "message": ["x" * 9000, "y" * 9000, "z" * 9000],
    })
    ctx = _context(tmp_path, write_raw_dataset, logs)
    result = search_logs(ctx, service="checkoutservice", window="observation")
    payload = result.to_dict()
    assert payload["meta"]["token_estimate"] <= MAX_RESULT_TOKENS
    assert result.truncated is True
    assert all(len(row["pattern"]) <= MAX_PATTERN_CHARS for row in result.data["patterns"])
