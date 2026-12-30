"""子智能体 trace 路径、会话安全名与 ID 规则。

所有主/子 trace 均落在 output/subagent/<safe_parent_session_id>/：
    main.jsonl
    sub-<safe_parent_session_id>-t<turn>-d<seq>-<suffix>.jsonl
不为子智能体建子目录。
"""
from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACE_BASE = PROJECT_ROOT / "output" / "subagent"

_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]")
_SAFE_MAX = 64


def safe_name(raw: str) -> str:
    """把原始会话 ID 变成合法的文件名片段。

    非法字符替换为 `_`；清洗变化、超长或为空时追加原始值的 8 位 sha256，
    避免不同 case 清洗后碰撞（例如 `a/b` 与 `a:b` 都变 `a_b`）。
    """
    original = str(raw or "")
    cleaned = _SAFE_RE.sub("_", original)
    changed = cleaned != original or not cleaned or len(cleaned) > _SAFE_MAX
    if not changed:
        return cleaned
    digest = hashlib.sha256(original.encode("utf-8")).hexdigest()[:8]
    base = cleaned[: _SAFE_MAX - 9] if cleaned else "session"
    return f"{base}-{digest}"


def session_dir(parent_session_id: str, *, create: bool = False) -> Path:
    path = TRACE_BASE / safe_name(parent_session_id)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def main_trace_path(parent_session_id: str, *, create_parent: bool = False) -> Path:
    path = session_dir(parent_session_id, create=create_parent) / "main.jsonl"
    return path


def sub_trace_path(parent_session_id: str, subagent_session_id: str) -> Path:
    return session_dir(parent_session_id) / f"{subagent_session_id}.jsonl"


def new_suffix() -> str:
    return uuid.uuid4().hex[:8]


def build_ids(
    parent_session_id: str,
    parent_turn_index: int,
    dispatch_seq: int,
    suffix: str | None = None,
) -> tuple[str, str, str]:
    """返回 (task_id, subagent_session_id, suffix)。"""
    safe = safe_name(parent_session_id)
    suf = suffix or new_suffix()
    task_id = f"task-{safe}-t{int(parent_turn_index)}-d{int(dispatch_seq)}-{suf}"
    sub_id = f"sub-{safe}-t{int(parent_turn_index)}-d{int(dispatch_seq)}-{suf}"
    return task_id, sub_id, suf


def trace_metadata(
    *,
    parent_agent_id: str,
    parent_session_id: str,
    parent_turn_index: int,
    dispatch_seq: int,
    task_id: str,
    subagent_session_id: str,
) -> dict[str, Any]:
    return {
        "trace_kind": "subagent",
        "agent_id": "fund_subagent",
        "agent_role": "subagent",
        "depth": 1,
        "parent_agent_id": parent_agent_id,
        "parent_session_id": parent_session_id,
        "parent_turn_index": int(parent_turn_index),
        "dispatch_seq": int(dispatch_seq),
        "task_id": task_id,
        "subagent_session_id": subagent_session_id,
        "parent_trace_file": "main.jsonl",
    }
