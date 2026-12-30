"""子智能体核心数据结构：任务事实、通知与配额配置。"""
from __future__ import annotations

import copy
import threading
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SubagentConfig:
    max_active_per_session: int = 5
    max_active_per_user: int = 8
    max_global_threads: int = 32
    max_pending_notifications: int = 20
    task_timeout_s: float = 180.0
    task_ttl_s: float = 3600.0
    max_tasks_per_session: int = 50
    max_auto_retry: int = 1
    max_headless_rounds: int = 2


@dataclass
class SubagentTask:
    task_id: str
    subagent_session_id: str
    parent_user_id: str
    parent_session_id: str
    parent_agent_id: str
    parent_turn_index: int
    dispatch_seq: int
    task_text: str
    trace_file: str = ""
    status: str = "running"  # running / cancelling / succeeded / failed / timeout / cancelled
    error_type: str | None = None
    result_envelope: str | None = None
    consumed: bool = False
    handled_turn_index: int | None = None
    terminalized: bool = False
    quota_released: bool = False
    created_at: str = ""
    started_at: str | None = None
    finished_at: str | None = None
    elapsed_s: float = 0.0
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    runtime_cfg: dict[str, Any] = field(default_factory=dict, repr=False)

    def public_dict(self) -> dict[str, Any]:
        runtime = self.runtime_cfg or {}
        return {
            "task_id": self.task_id,
            "subagent_session_id": self.subagent_session_id,
            "parent_user_id": self.parent_user_id,
            "parent_session_id": self.parent_session_id,
            "parent_agent_id": self.parent_agent_id,
            "parent_turn_index": self.parent_turn_index,
            "dispatch_seq": self.dispatch_seq,
            "task_text": self.task_text,
            "trace_file": self.trace_file,
            "status": self.status,
            "error_type": self.error_type,
            "result_envelope": self.result_envelope,
            "consumed": self.consumed,
            "handled_turn_index": self.handled_turn_index,
            "terminalized": self.terminalized,
            "quota_released": self.quota_released,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_s": self.elapsed_s,
            "model_mode": runtime.get("model_mode"),
        }


@dataclass
class Notification:
    task_id: str
    subagent_session_id: str
    parent_user_id: str
    parent_session_id: str
    parent_turn_index: int
    dispatch_seq: int
    handled_turn_index: int | None
    task_text: str
    status: str
    error_type: str | None
    envelope: dict[str, Any]
    trace_file: str
    elapsed_s: float
    finished_at: str
    consumed: bool = False
    attempts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(asdict(self))


class DispatchError(Exception):
    """派发被拒绝；由工具入口转成标准失败信封。"""

    def __init__(
        self,
        reason: str,
        suggestion: str = "",
        error_type: str = "exec_error",
    ) -> None:
        super().__init__(reason)
        self.reason = (reason or "子智能体派发失败").strip()
        self.suggestion = (suggestion or "").strip()
        self.error_type = error_type
