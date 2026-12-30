"""M1 只读查询工具（六个）。"""

from ops_rca.tools.logs import search_logs
from ops_rca.tools.metrics import compare_metrics, list_services, rank_anomalies
from ops_rca.tools.traces import find_slow_traces, get_trace_detail

TOOL_NAMES = (
    "list_services",
    "rank_anomalies",
    "compare_metrics",
    "search_logs",
    "find_slow_traces",
    "get_trace_detail",
)

__all__ = [
    "TOOL_NAMES",
    "compare_metrics",
    "find_slow_traces",
    "get_trace_detail",
    "list_services",
    "rank_anomalies",
    "search_logs",
]
