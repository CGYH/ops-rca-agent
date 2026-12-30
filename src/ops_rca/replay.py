"""回放器：读原始 Parquet，对外只暴露匿名事件和固定时间窗。

内部保留 case_id 与标签供评分器使用；工具代码只拿 incident_id 调查询。
默认只读 rep1 的 Parquet，不碰 SQLite。
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ops_rca.limits import MAX_WINDOW_CHARS

NORMAL_WINDOW_SECONDS = 300
OBSERVATION_WINDOW_SECONDS = 60
ALERT_OFFSET_SECONDS = 60
ALERT_TEXT = "请调查观察窗内的服务异常"
TRACE_SERVICE_ALIASES = {"frontendservice": "frontend"}
_FRAME_CACHE_SIZE = 2
_TRACE_RENAMES = {
    "traceID": "trace_id",
    "spanID": "span_id",
    "parentSpanID": "parent_span_id",
    "serviceName": "service_name",
    "methodName": "method_name",
    "operationName": "operation_name",
    "startTime": "start_time_us",
    "duration": "duration_us",
    "statusCode": "status_code",
}


@dataclass(frozen=True)
class TimeWindow:
    """左闭右开的时间窗，单位秒。"""

    name: str
    start_s: int
    end_s: int

    @property
    def start_us(self) -> int:
        return self.start_s * 1_000_000

    @property
    def end_us(self) -> int:
        return self.end_s * 1_000_000

    def duration_s(self) -> int:
        return self.end_s - self.start_s


@dataclass(frozen=True)
class CaseLabels:
    """评分器专用，工具代码不得读取。"""

    case_id: str
    root_cause_service: str
    fault: str


@dataclass(frozen=True)
class PublicIncident:
    """模型可见的事件视图：没有 case_id、标签和文件路径。

    visible_services 是调查窗口内至少有一个有限指标值的服务（去重）；
    全部遥测来源的服务覆盖以 list_services 工具为准。
    """

    incident_id: str
    alert_text: str
    visible_services: tuple[str, ...]
    windows: dict[str, TimeWindow]


def visible_spans(traces: pd.DataFrame, window: TimeWindow) -> pd.DataFrame:
    """只留完全落在窗口内的 span：起点 >= 窗口起点、起点 < 窗口终点、终点 <= 窗口终点。"""
    starts = pd.to_numeric(traces["start_time_us"], errors="coerce")
    durations = pd.to_numeric(traces["duration_us"], errors="coerce")
    ends = starts + durations
    mask = (
        starts.notna()
        & durations.notna()
        & (durations >= 0)
        & (starts >= window.start_us)
        & (starts < window.end_us)
        & (ends <= window.end_us)
    )
    return traces.loc[mask].copy()


@dataclass(frozen=True)
class _CaseRecord:
    case_id: str
    incident_id: str
    inject_time: int
    windows: dict[str, TimeWindow]
    root_cause_service: str
    fault: str


class Replay:
    """按数据集 + 重复号加载案例，并把案例换成匿名 incident_id。"""

    def __init__(
        self,
        raw_dir: Path,
        dataset: str = "RE2-OB",
        repetition: int = 1,
        limit: int = 30,
        seed: str = "dev",
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.dataset = dataset
        self.repetition = repetition
        self.limit = limit
        self.seed = seed
        self._records: dict[str, _CaseRecord] = {}
        self._order: list[str] = []
        self._metrics_services: dict[str, tuple[str, ...]] = {}
        self._metric_column_services: dict[str, tuple[str, ...]] = {}
        self._frames: OrderedDict[tuple[str, str], pd.DataFrame] = OrderedDict()
        self._load_index()

    def __len__(self) -> int:
        return len(self._order)

    def incident_ids(self) -> list[str]:
        return list(self._order)

    def incidents(self) -> list[PublicIncident]:
        return [self.incident(incident_id) for incident_id in self._order]

    def incident(self, incident_id: str) -> PublicIncident:
        record = self._record(incident_id)
        return PublicIncident(
            incident_id=record.incident_id,
            alert_text=ALERT_TEXT,
            visible_services=self.metric_services(incident_id),
            windows=dict(record.windows),
        )

    def labels(self, incident_id: str) -> CaseLabels:
        """只给评分器调用；模型侧和工具代码不得调用。"""
        record = self._record(incident_id)
        return CaseLabels(
            case_id=record.case_id,
            root_cause_service=record.root_cause_service,
            fault=record.fault,
        )

    def metrics(self, incident_id: str) -> pd.DataFrame:
        record = self._record(incident_id)
        return self._frame(record.case_id, "metrics")

    def logs(self, incident_id: str) -> pd.DataFrame:
        record = self._record(incident_id)
        return self._frame(record.case_id, "logs")

    def traces(self, incident_id: str) -> pd.DataFrame:
        record = self._record(incident_id)
        return self._frame(record.case_id, "traces")

    def visible_logs(self, incident_id: str) -> pd.DataFrame:
        """返回调查窗口 [normal.start, observation.end) 内的日志，截止之后不可见。"""
        record = self._record(incident_id)
        frame = self.logs(incident_id)
        span = TimeWindow(
            "visible",
            record.windows["normal"].start_s,
            record.windows["observation"].end_s,
        )
        times = pd.to_numeric(frame["timestamp"], errors="coerce")
        mask = times.notna() & (times >= span.start_s) & (times < span.end_s)
        return frame.loc[mask]

    def visible_traces(self, incident_id: str) -> pd.DataFrame:
        """返回完全落在调查窗口 [normal.start, observation.end) 内的 span。"""
        record = self._record(incident_id)
        span = TimeWindow(
            "visible",
            record.windows["normal"].start_s,
            record.windows["observation"].end_s,
        )
        return visible_spans(self.traces(incident_id), span)

    def metric_column_services(self, incident_id: str) -> tuple[str, ...]:
        """metrics 列前缀去重后的服务名；只表示 schema 有列，不代表窗口内有数据。"""
        record = self._record(incident_id)
        if incident_id not in self._metric_column_services:
            path = self._case_dir(record.case_id) / "metrics.parquet"
            columns = pq.read_schema(path).names
            services = sorted({
                column.split("_", 1)[0]
                for column in columns
                if column != "time" and "_" in column
            })
            self._metric_column_services[incident_id] = tuple(services)
        return self._metric_column_services[incident_id]

    def metric_services(self, incident_id: str) -> tuple[str, ...]:
        """调查窗口 [normal.start, observation.end) 内至少有一个有限指标值的服务。"""
        record = self._record(incident_id)
        if incident_id not in self._metrics_services:
            frame = self.metrics(incident_id)
            times = pd.to_numeric(frame["time"], errors="coerce")
            in_window = (
                times.notna()
                & (times >= record.windows["normal"].start_s)
                & (times < record.windows["observation"].end_s)
            )
            window_frame = frame.loc[in_window]
            services: set[str] = set()
            for column in frame.columns:
                if column == "time" or "_" not in column:
                    continue
                values = pd.to_numeric(window_frame[column], errors="coerce").to_numpy(
                    dtype="float64"
                )
                if np.isfinite(values).any():
                    services.add(column.split("_", 1)[0])
            self._metrics_services[incident_id] = tuple(sorted(services))
        return self._metrics_services[incident_id]

    def mapping(self) -> dict[str, str]:
        """匿名 incident_id → 原始 case_id，只写进本地 manifest。"""
        return {
            incident_id: self._records[incident_id].case_id
            for incident_id in self._order
        }

    def _load_index(self) -> None:
        cases_path = self.raw_dir / "cases.parquet"
        if not cases_path.exists():
            raise FileNotFoundError(f"cases.parquet 不存在: {cases_path}")
        cases = pd.read_parquet(cases_path)
        selected = cases[
            (cases["dataset"] == self.dataset) & (cases["repetition"] == self.repetition)
        ].sort_values("case").head(self.limit)
        if len(selected) < self.limit:
            raise ValueError(
                f"{self.dataset} repetition={self.repetition} 只有 {len(selected)} 个案例，不足 {self.limit} 个"
            )
        for row in selected.itertuples(index=False):
            case_id = str(row.case)
            inject_s = int(row.inject_time)
            windows = {
                "normal": TimeWindow(
                    name="normal",
                    start_s=inject_s - NORMAL_WINDOW_SECONDS,
                    end_s=inject_s,
                ),
                "observation": TimeWindow(
                    name="observation",
                    start_s=inject_s,
                    end_s=inject_s + OBSERVATION_WINDOW_SECONDS,
                ),
            }
            record = _CaseRecord(
                case_id=case_id,
                incident_id=self._make_incident_id(case_id),
                inject_time=inject_s,
                windows=windows,
                root_cause_service=str(row.root_cause_service),
                fault=str(row.fault),
            )
            self._records[record.incident_id] = record
            self._order.append(record.incident_id)

    def _make_incident_id(self, case_id: str) -> str:
        digest = hashlib.sha256(f"{self.seed}:{case_id}".encode("utf-8")).hexdigest()
        return f"inc-{digest[:12]}"

    def _record(self, incident_id: str) -> _CaseRecord:
        record = self._records.get(incident_id)
        if record is None:
            raise KeyError(f"未知 incident_id: {incident_id}")
        return record

    def _case_dir(self, case_id: str) -> Path:
        return self.raw_dir / case_id

    def _frame(self, case_id: str, artifact: str) -> pd.DataFrame:
        key = (case_id, artifact)
        cached = self._frames.get(key)
        if cached is not None:
            self._frames.move_to_end(key)
            return cached
        path = self._case_dir(case_id) / f"{artifact}.parquet"
        if artifact == "traces":
            raw = pd.read_parquet(path, columns=list(_TRACE_RENAMES))
            frame = raw.rename(columns=_TRACE_RENAMES)
        else:
            frame = pd.read_parquet(path)
        self._frames[key] = frame
        while len(self._frames) > _FRAME_CACHE_SIZE:
            self._frames.popitem(last=False)
        return frame


def parse_window(windows: dict[str, TimeWindow], spec: str) -> TimeWindow:
    """解析窗名（normal / observation）或子窗 '<窗名>:<偏移秒>:<时长秒>'。"""
    if not isinstance(spec, str) or not spec:
        raise ValueError("window 必须是非空字符串")
    if len(spec) > MAX_WINDOW_CHARS:
        raise ValueError("window 过长")
    if spec in windows:
        return windows[spec]
    pieces = spec.split(":")
    if len(pieces) != 3:
        raise ValueError(f"未知窗口: {spec}")
    name, offset_text, duration_text = pieces
    base = windows.get(name)
    if base is None:
        raise ValueError(f"未知窗口: {spec}")
    try:
        offset_s = int(offset_text)
        duration_s = int(duration_text)
    except ValueError as exc:
        raise ValueError(f"子窗参数不是整数: {spec}") from exc
    if offset_s < 0 or duration_s <= 0:
        raise ValueError(f"子窗参数越界: {spec}")
    start_s = base.start_s + offset_s
    end_s = start_s + duration_s
    if end_s > base.end_s:
        raise ValueError(f"子窗越界: {spec}")
    return TimeWindow(name=spec, start_s=start_s, end_s=end_s)
