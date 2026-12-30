"""版本化提示词加载：文件在 public/prompts/<version>/system.md。"""

from __future__ import annotations

from ops_rca.config import PUBLIC_DIR

PROMPT_VERSION = "v1"


def prompt_path(version: str = PROMPT_VERSION):
    return PUBLIC_DIR / "prompts" / version / "system.md"


def load_system_prompt(version: str = PROMPT_VERSION) -> str:
    """读取并返回指定版本的 system 提示词。"""
    path = prompt_path(version)
    return path.read_text(encoding="utf-8")
