"""项目默认路径与 M0 参数；全部可用命令行覆盖。"""

from pathlib import Path

PUBLIC_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = PUBLIC_DIR.parent
WORK_DATA_DIR = PROJECT_DIR / "work" / "data"

DEFAULT_RAW_DIR = WORK_DATA_DIR / "raw" / "RCAEval"
DEFAULT_DB_PATH = WORK_DATA_DIR / "ops.db"
DEFAULT_SUMMARY_PATH = WORK_DATA_DIR / "m0_ingest_summary.json"

DEFAULT_DATASET = "RE2-OB"
DEFAULT_REPETITION = 1
DEFAULT_LIMIT = 30
# 共用初筛口径：a0 保留原结果，a1 额外跳过正常窗不同值 ≤1 的指标。
DEFAULT_RANK_VARIANT = "a0"
