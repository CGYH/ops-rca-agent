import sqlite3
from pathlib import Path

import pandas as pd

from ops_rca.ingest import main


def _write_case_fixture(raw_dir: Path) -> None:
    case_id = "re2ob_checkoutservice_cpu_1"
    case_dir = raw_dir / case_id
    case_dir.mkdir(parents=True)

    cases = pd.DataFrame([{
        "case": case_id,
        "dataset": "RE2-OB",
        "suite": "RE2",
        "system": "ob",
        "system_name": "Online Boutique",
        "root_cause_service": "checkoutservice",
        "fault": "cpu",
        "fault_description": "CPU stress",
        "repetition": 1,
        "inject_time": 1705354566,
        "n_metrics": 2,
        "n_timesteps": 2,
        "time_start": 1705353846,
        "time_end": 1705355286,
        "duration_minutes": 24.0,
        "normal_timesteps": 720,
        "faulty_timesteps": 721,
        "has_logs": True,
        "n_logs": 1,
        "has_traces": True,
        "n_traces": 1,
        "has_root_cause_file": False,
    }])
    cases.to_parquet(raw_dir / "cases.parquet", index=False)

    pd.DataFrame({
        "time": [1705353846, 1705353847],
        "checkoutservice_cpu": [0.1, 0.2],
        "frontend_latency-90": [1.0, 1.1],
    }).to_parquet(case_dir / "metrics.parquet", index=False)

    pd.DataFrame({
        "timestamp": [1705353846],
        "container_name": ["frontend"],
        "message": ["ok"],
    }).to_parquet(case_dir / "logs.parquet", index=False)

    pd.DataFrame([{
        "time": "21:24",
        "traceID": "t1",
        "spanID": "s1",
        "serviceName": "frontend",
        "methodName": "GET",
        "operationName": "op",
        "parentSpanID": None,
        "startTimeMillis": 1705353846065,
        "startTime": 1705353846065431,
        "duration": 1000,
        "statusCode": 0,
    }]).to_parquet(case_dir / "traces.parquet", index=False)


def _run(tmp_path: Path) -> Path:
    raw_dir = tmp_path / "raw"
    _write_case_fixture(raw_dir)
    db_path = tmp_path / "ops.db"
    main([
        "--raw-dir", str(raw_dir),
        "--db-path", str(db_path),
        "--summary-path", str(tmp_path / "summary.json"),
        "--limit", "1",
    ])
    return db_path


def test_ingest_creates_four_tables(tmp_path: Path) -> None:
    db_path = _run(tmp_path)
    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 4
        assert conn.execute("SELECT COUNT(*) FROM logs").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0] == 1
        row = conn.execute(
            "SELECT root_cause_service, fault FROM cases WHERE case_id = ?",
            ("re2ob_checkoutservice_cpu_1",),
        ).fetchone()
        assert row == ("checkoutservice", "cpu")
        metric_counts = dict(conn.execute(
            "SELECT service || '_' || metric, COUNT(*) FROM metrics GROUP BY 1"
        ).fetchall())
        assert metric_counts == {"checkoutservice_cpu": 2, "frontend_latency-90": 2}
    finally:
        conn.close()


def test_ingest_is_idempotent(tmp_path: Path) -> None:
    db_path = _run(tmp_path)
    raw_dir = tmp_path / "raw"
    main([
        "--raw-dir", str(raw_dir),
        "--db-path", str(db_path),
        "--summary-path", str(tmp_path / "summary2.json"),
        "--limit", "1",
    ])
    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0] == 1
    finally:
        conn.close()


def test_insufficient_cases_raises(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    _write_case_fixture(raw_dir)
    try:
        main([
            "--raw-dir", str(raw_dir),
            "--db-path", str(tmp_path / "x.db"),
            "--limit", "2",
        ])
    except ValueError as exc:
        assert "不足" in str(exc)
    else:
        raise AssertionError("案例数不足时应抛 ValueError")
