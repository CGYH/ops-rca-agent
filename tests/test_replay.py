from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ops_rca.replay import PublicIncident, Replay, TimeWindow, parse_window


def _case_metrics() -> pd.DataFrame:
    return pd.DataFrame({
        "time": [700, 800, 900, 1000, 1010, 1020],
        "checkoutservice_cpu": [0.1, 0.2, 0.3, 1.0, 1.1, 1.2],
        "frontend_mem": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    })


def _write_case(write_raw_dataset, raw_dir: Path) -> None:
    write_raw_dataset(raw_dir, [{
        "case_id": "re2ob_checkoutservice_cpu_1",
        "root_cause_service": "checkoutservice",
        "fault": "cpu",
        "metrics": _case_metrics(),
    }])


def test_public_incident_hides_case_id_and_labels(tmp_path, write_raw_dataset) -> None:
    raw_dir = tmp_path / "raw"
    _write_case(write_raw_dataset, raw_dir)
    replay = Replay(raw_dir, limit=1)
    incident = replay.incidents()[0]
    assert set(item.name for item in fields(PublicIncident)) == {
        "incident_id", "alert_text", "visible_services", "windows",
    }
    assert incident.incident_id.startswith("inc-")
    assert incident.incident_id != "re2ob_checkoutservice_cpu_1"
    assert "re2ob_checkoutservice_cpu_1" not in incident.incident_id
    assert incident.alert_text == "请调查观察窗内的服务异常"
    assert incident.visible_services == ("checkoutservice", "frontend")
    assert incident.windows["normal"] == TimeWindow("normal", 700, 1000)
    assert incident.windows["observation"] == TimeWindow("observation", 1000, 1060)
    assert replay.labels(incident.incident_id).case_id == "re2ob_checkoutservice_cpu_1"
    assert replay.labels(incident.incident_id).root_cause_service == "checkoutservice"
    assert replay.mapping() == {incident.incident_id: "re2ob_checkoutservice_cpu_1"}


def test_incident_visible_services_are_deduplicated(tmp_path, write_raw_dataset) -> None:
    raw_dir = tmp_path / "raw"
    write_raw_dataset(raw_dir, [{
        "case_id": "re2ob_checkoutservice_cpu_1",
        "metrics": pd.DataFrame({
            "time": [700, 800, 900, 1000, 1010],
            "checkoutservice_cpu": [0.1, 0.2, 0.3, 1.0, 1.1],
            "checkoutservice_mem": [1.0, 1.0, 1.0, 1.0, 1.0],
            "checkoutservice_disk": [0.5, 0.5, 0.5, 0.5, 0.5],
            "frontend_latency-90": [0.5, 0.5, 0.5, 0.7, 0.7],
        }),
    }])
    replay = Replay(raw_dir, limit=1)
    incident = replay.incidents()[0]
    assert incident.visible_services == ("checkoutservice", "frontend")
    assert replay.metric_services(incident.incident_id) == ("checkoutservice", "frontend")


def test_incident_id_is_stable_for_seed(tmp_path, write_raw_dataset) -> None:
    raw_dir = tmp_path / "raw"
    _write_case(write_raw_dataset, raw_dir)
    first = Replay(raw_dir, limit=1, seed="dev").incident_ids()[0]
    second = Replay(raw_dir, limit=1, seed="dev").incident_ids()[0]
    other = Replay(raw_dir, limit=1, seed="other").incident_ids()[0]
    assert first == second
    assert first != other


def test_parse_window_named_and_subwindow() -> None:
    windows = {
        "normal": TimeWindow("normal", 700, 1000),
        "observation": TimeWindow("observation", 1000, 1060),
    }
    assert parse_window(windows, "normal") == windows["normal"]
    sub = parse_window(windows, "observation:0:30")
    assert (sub.start_s, sub.end_s) == (1000, 1030)
    sub = parse_window(windows, "normal:10:20")
    assert (sub.start_s, sub.end_s) == (710, 730)


@pytest.mark.parametrize("spec", [
    "unknown", "observation:30:60", "observation:-1:10",
    "observation:0:0", "observation:a:b", "obs",
])
def test_parse_window_rejects_invalid_specs(spec: str) -> None:
    windows = {
        "normal": TimeWindow("normal", 700, 1000),
        "observation": TimeWindow("observation", 1000, 1060),
    }
    with pytest.raises(ValueError):
        parse_window(windows, spec)


def test_metric_services_require_finite_values_in_window(tmp_path, write_raw_dataset) -> None:
    raw_dir = tmp_path / "raw"
    metrics = pd.DataFrame({
        "time": [600, 700, 900, 1000, 1060],
        "istio-init_mem": [1.0, np.nan, np.nan, np.nan, np.nan],
        "before_mem": [5.0, np.nan, np.nan, np.nan, np.nan],
        "after_mem": [np.nan, np.nan, np.nan, np.nan, 5.0],
        "badvalues_cpu": [1.0, np.inf, np.nan, np.inf, np.nan],
        "checkoutservice_cpu": [0.0, 1.0, 2.0, 3.0, 5.0],
    })
    write_raw_dataset(raw_dir, [{
        "case_id": "re2ob_checkoutservice_socket_1",
        "metrics": metrics,
    }])
    replay = Replay(raw_dir, limit=1)
    incident_id = replay.incident_ids()[0]
    assert set(replay.metric_column_services(incident_id)) == {
        "after", "badvalues", "before", "checkoutservice", "istio-init",
    }
    assert replay.metric_services(incident_id) == ("checkoutservice",)
    assert replay.incident(incident_id).visible_services == ("checkoutservice",)


@pytest.mark.parametrize("spec", [None, [], 123])
def test_parse_window_rejects_non_string_types(spec) -> None:
    windows = {
        "normal": TimeWindow("normal", 700, 1000),
        "observation": TimeWindow("observation", 1000, 1060),
    }
    with pytest.raises(ValueError, match="window 必须是非空字符串"):
        parse_window(windows, spec)


def test_parse_window_rejects_too_long_spec() -> None:
    windows = {
        "normal": TimeWindow("normal", 700, 1000),
        "observation": TimeWindow("observation", 1000, 1060),
    }
    with pytest.raises(ValueError, match="window 过长"):
        parse_window(windows, "o" * 65)


def test_visible_logs_and_traces_stop_at_observation_end(tmp_path, write_raw_dataset) -> None:
    raw_dir = tmp_path / "raw"
    write_raw_dataset(raw_dir, [{
        "case_id": "re2ob_checkoutservice_cpu_1",
        "logs": pd.DataFrame({
            "timestamp": [699, 1000, 1060],
            "container_name": ["before", "inside", "future"],
            "message": ["before", "inside", "future"],
        }),
        "traces": pd.DataFrame({
            "traceID": ["before", "inside", "at_end"],
            "spanID": ["before", "inside", "at_end"],
            "parentSpanID": [None, None, None],
            "serviceName": ["before", "inside", "at_end"],
            "methodName": ["m", "m", "m"],
            "operationName": ["op", "op", "op"],
            "startTime": [699_000_000, 1000_000_000, 1060_000_000],
            "duration": [1_000, 1_000, 0],
            "statusCode": [0, 0, 0],
        }),
    }])
    replay = Replay(raw_dir, limit=1)
    incident_id = replay.incident_ids()[0]
    assert list(replay.visible_logs(incident_id)["container_name"]) == ["inside"]
    visible = replay.visible_traces(incident_id)
    assert list(visible["service_name"]) == ["inside"]


def test_unknown_incident_raises_key_error(tmp_path, write_raw_dataset) -> None:
    raw_dir = tmp_path / "raw"
    _write_case(write_raw_dataset, raw_dir)
    replay = Replay(raw_dir, limit=1)
    with pytest.raises(KeyError):
        replay.incident("inc-missing")
    with pytest.raises(KeyError):
        replay.labels("inc-missing")
    with pytest.raises(KeyError):
        replay.metrics("inc-missing")
