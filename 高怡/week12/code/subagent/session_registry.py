"""仅 UI demo 使用的内存子会话投影。

SubagentTask 是事实来源；本地注册表只用于左侧会话树和点击查看，可清理、可丢失、
不落库、不写文件。CLI/评测不创建本注册表。
"""
from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass
class SubagentSession:
    session_id: str  # UI 字段，值严格等于核心 subagent_session_id
    task_id: str
    parent_user_id: str
    parent_session_id: str
    parent_turn_index: int
    dispatch_seq: int
    status: str = "running"
    consumed: bool = False
    task_text: str = ""
    turns: list[dict[str, Any]] = field(default_factory=list)
    messages_snapshot: list[dict[str, Any]] = field(default_factory=list)
    context_snapshot: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    result_envelope: str | None = None
    error_type: str | None = None
    trace_file: str = ""
    created_at: float = 0.0
    finished_at: float | None = None
    error: str | None = None
    live_agent: Any = field(default=None, repr=False)

    def copy(self, *, keep_live: bool = True) -> "SubagentSession":
        live = self.live_agent if keep_live else None
        return SubagentSession(
            session_id=self.session_id,
            task_id=self.task_id,
            parent_user_id=self.parent_user_id,
            parent_session_id=self.parent_session_id,
            parent_turn_index=self.parent_turn_index,
            dispatch_seq=self.dispatch_seq,
            status=self.status,
            consumed=self.consumed,
            task_text=self.task_text,
            turns=copy.deepcopy(self.turns),
            messages_snapshot=copy.deepcopy(self.messages_snapshot),
            context_snapshot=copy.deepcopy(self.context_snapshot),
            events=copy.deepcopy(self.events),
            result_envelope=self.result_envelope,
            error_type=self.error_type,
            trace_file=self.trace_file,
            created_at=self.created_at,
            finished_at=self.finished_at,
            error=self.error,
            live_agent=live,
        )


class SubagentSessionRegistry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, SubagentSession] = {}

    # ---- 写入 ----
    def add_started(self, task: Any) -> SubagentSession:
        proxy = SubagentSession(
            session_id=task.subagent_session_id,
            task_id=task.task_id,
            parent_user_id=task.parent_user_id,
            parent_session_id=task.parent_session_id,
            parent_turn_index=int(task.parent_turn_index),
            dispatch_seq=int(task.dispatch_seq),
            status="running",
            consumed=False,
            task_text=task.task_text,
            turns=[{"role": "user", "content": task.task_text}],
            trace_file=task.trace_file,
            created_at=time.time(),
        )
        with self._lock:
            self._sessions[proxy.session_id] = proxy
        return proxy.copy()

    def ensure_session(self, task: Any) -> None:
        """投影被清空时，对仍在收尾的任务重建一条投影（已存在则不覆盖）。"""
        with self._lock:
            if self._find_task_locked(task.task_id) is not None:
                return
            self._sessions[task.subagent_session_id] = SubagentSession(
                session_id=task.subagent_session_id,
                task_id=task.task_id,
                parent_user_id=task.parent_user_id,
                parent_session_id=task.parent_session_id,
                parent_turn_index=int(task.parent_turn_index),
                dispatch_seq=int(task.dispatch_seq),
                status="running",
                consumed=False,
                task_text=task.task_text,
                turns=[{"role": "user", "content": task.task_text}],
                trace_file=task.trace_file,
                created_at=time.time(),
            )

    def attach_live_agent(self, task_id: str, agent: Any) -> None:
        with self._lock:
            session = self._find_task_locked(task_id)
            if session is not None:
                session.live_agent = agent

    def update_terminal(
        self,
        task_id: str,
        *,
        status: str,
        result_envelope: str | None,
        error_type: str | None,
        turns: list[dict[str, Any]] | None = None,
        messages_snapshot: list[dict[str, Any]] | None = None,
        context_snapshot: dict[str, Any] | None = None,
        events: list[dict[str, Any]] | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            session = self._find_task_locked(task_id)
            if session is None:
                return
            session.status = status
            session.result_envelope = result_envelope
            session.error_type = error_type
            session.error = error
            if turns is not None:
                session.turns = copy.deepcopy(turns)
            if messages_snapshot is not None:
                session.messages_snapshot = copy.deepcopy(messages_snapshot)
            if context_snapshot is not None:
                session.context_snapshot = copy.deepcopy(context_snapshot)
            if events is not None:
                session.events = copy.deepcopy(events)
            session.finished_at = time.time()
            session.live_agent = None

    def mark_consumed(self, task_ids: Iterable[str]) -> None:
        wanted = set(str(x) for x in task_ids)
        with self._lock:
            for session in self._sessions.values():
                if session.task_id in wanted:
                    session.consumed = True

    def mark_unconsumed(self, task_ids: Iterable[str]) -> None:
        wanted = set(str(x) for x in task_ids)
        with self._lock:
            for session in self._sessions.values():
                if session.task_id in wanted:
                    session.consumed = False

    # ---- 读取 ----
    def _find_task_locked(self, task_id: str) -> SubagentSession | None:
        for session in self._sessions.values():
            if session.task_id == task_id:
                return session
        return None

    def get(self, session_id: str) -> SubagentSession | None:
        with self._lock:
            session = self._sessions.get(str(session_id))
            return session.copy() if session is not None else None

    def list_for_parent(self, parent_session_id: str) -> list[SubagentSession]:
        with self._lock:
            items = [
                s.copy()
                for s in self._sessions.values()
                if s.parent_session_id == parent_session_id
            ]
        items.sort(key=lambda s: (s.parent_turn_index, s.dispatch_seq, s.created_at))
        return items

    def list_all(self) -> list[SubagentSession]:
        with self._lock:
            items = [s.copy() for s in self._sessions.values()]
        items.sort(key=lambda s: (s.created_at, s.session_id))
        return items

    # ---- 清理 ----
    def remove_tasks(self, task_ids: Iterable[str]) -> int:
        wanted = set(str(x) for x in task_ids)
        with self._lock:
            keys = [k for k, v in self._sessions.items() if v.task_id in wanted]
            for key in keys:
                self._sessions.pop(key, None)
            return len(keys)

    def cleanup(self, *, ttl_s: float = 3600.0, max_per_parent: int = 50) -> int:
        """只删除「终态 + 投影 consumed=True + 超 TTL/超数量」的投影。"""
        now = time.time()
        removed = 0
        with self._lock:
            by_parent: dict[str, list[SubagentSession]] = {}
            for s in self._sessions.values():
                by_parent.setdefault(s.parent_session_id, []).append(s)
            for sessions in by_parent.values():
                sessions.sort(key=lambda s: (s.created_at, s.session_id))
                keep: list[SubagentSession] = []
                for s in sessions:
                    terminal = s.status not in ("running", "cancelling")
                    expired = terminal and s.consumed and s.finished_at is not None and (
                        now - s.finished_at > ttl_s
                    )
                    if expired:
                        self._sessions.pop(s.session_id, None)
                        removed += 1
                    else:
                        keep.append(s)
                overflow = len(keep) - max_per_parent
                if overflow > 0:
                    for s in keep:
                        if overflow <= 0:
                            break
                        if s.status not in ("running", "cancelling") and s.consumed:
                            self._sessions.pop(s.session_id, None)
                            removed += 1
                            overflow -= 1
        return removed

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()
