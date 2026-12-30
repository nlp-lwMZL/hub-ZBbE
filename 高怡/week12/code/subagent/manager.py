"""子智能体核心管理器：任务事实、通知、配额、统一聚合门控。"""
from __future__ import annotations

import copy
import json
import logging
import threading
import time
from datetime import datetime
from typing import Any, Callable

from tools.tool_result import failure as failure_envelope

from .models import DispatchError, Notification, SubagentConfig, SubagentTask
from .trace_meta import build_ids

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _parse_iso_ts(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return 0.0


class SubagentManager:
    def __init__(
        self,
        config: SubagentConfig | None = None,
        on_finished: Callable[[str, str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config or SubagentConfig()
        self._lock = threading.RLock()
        self._notify_cond = threading.Condition(self._lock)
        self._on_finished = on_finished

        self._tasks: dict[str, SubagentTask] = {}
        self._notifications: dict[tuple[str, str], list[Notification]] = {}
        self._dispatch_seq: dict[tuple[str, str], int] = {}
        self._quota_session: dict[tuple[str, str], int] = {}
        self._quota_user: dict[str, int] = {}
        self._quota_global: int = 0

    # ---------- 回调 ----------
    def set_on_finished(
        self, callback: Callable[[str, str, dict[str, Any]], None] | None
    ) -> None:
        with self._lock:
            self._on_finished = callback

    # ---------- 内部计数 ----------
    def _active_count_locked(self, user_id: str, parent_session_id: str) -> int:
        return sum(
            1
            for t in self._tasks.values()
            if t.parent_user_id == user_id
            and t.parent_session_id == parent_session_id
            and not t.terminalized
        )

    def _pending_count_locked(self, user_id: str, parent_session_id: str) -> int:
        items = self._notifications.get((user_id, parent_session_id), [])
        return sum(1 for n in items if not n.consumed)

    def _release_quota_locked(self, task: SubagentTask) -> None:
        if task.quota_released:
            return
        task.quota_released = True
        skey = (task.parent_user_id, task.parent_session_id)
        if self._quota_session.get(skey, 0) > 0:
            self._quota_session[skey] -= 1
            if self._quota_session[skey] <= 0:
                self._quota_session.pop(skey, None)
        if self._quota_user.get(task.parent_user_id, 0) > 0:
            self._quota_user[task.parent_user_id] -= 1
            if self._quota_user[task.parent_user_id] <= 0:
                self._quota_user.pop(task.parent_user_id, None)
        if self._quota_global > 0:
            self._quota_global -= 1

    def _purge_locked(self) -> None:
        """清理已消费且超过 TTL/每会话数量上限的终态任务；未消费任务永不清理。"""
        now = time.time()
        removable: set[str] = set()
        for task in self._tasks.values():
            if not (task.terminalized and task.consumed):
                continue
            finished_ts = _parse_iso_ts(task.finished_at)
            if finished_ts and now - finished_ts > self.config.task_ttl_s:
                removable.add(task.task_id)

        by_session: dict[tuple[str, str], list[SubagentTask]] = {}
        for task in self._tasks.values():
            by_session.setdefault(
                (task.parent_user_id, task.parent_session_id), []
            ).append(task)
        for items in by_session.values():
            if len(items) <= self.config.max_tasks_per_session:
                continue
            candidates = [
                t for t in items if t.terminalized and t.consumed and t.task_id not in removable
            ]
            candidates.sort(key=lambda t: _parse_iso_ts(t.finished_at))
            overflow = len(items) - self.config.max_tasks_per_session
            for task in candidates[: max(0, overflow)]:
                removable.add(task.task_id)

        if not removable:
            return
        for task_id in removable:
            self._tasks.pop(task_id, None)
        for key, items in list(self._notifications.items()):
            kept = [n for n in items if n.task_id not in removable]
            if kept:
                self._notifications[key] = kept
            else:
                self._notifications.pop(key, None)

    # ---------- 派发 ----------
    def dispatch(
        self,
        *,
        user_id: str,
        parent_session_id: str,
        parent_agent_id: str,
        parent_turn_index: int,
        task_text: str,
        runtime_cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = self.config
        skey = (user_id, parent_session_id)
        with self._lock:
            self._purge_locked()
            session_quota = self._quota_session.get(skey, 0)
            if session_quota >= cfg.max_active_per_session:
                raise DispatchError(
                    f"当前会话已有 {session_quota} 个活跃子智能体，达到单会话上限 "
                    f"{cfg.max_active_per_session}",
                    suggestion="等待已有子智能体完成并汇总后再派发，或减少并行任务数量。",
                )
            user_quota = self._quota_user.get(user_id, 0)
            if user_quota >= cfg.max_active_per_user:
                raise DispatchError(
                    f"当前用户名下已有 {user_quota} 个活跃子智能体，达到单用户上限 "
                    f"{cfg.max_active_per_user}",
                    suggestion="等待其他会话/本会话的子智能体完成后再派发，避免同时运行过多任务。",
                )
            if self._quota_global >= cfg.max_global_threads:
                raise DispatchError(
                    f"子任务后台线程已达全局上限 {cfg.max_global_threads}",
                    suggestion="稍后重试；当前有其他子任务占用全局并发额度。",
                )
            pending = self._pending_count_locked(user_id, parent_session_id)
            if pending >= cfg.max_pending_notifications:
                raise DispatchError(
                    f"当前会话待消费子任务通知已达上限 {cfg.max_pending_notifications}",
                    suggestion="等待主智能体完成一次子任务结果统一汇总后再派发新任务。",
                )

            seq = self._dispatch_seq.get(skey, 0) + 1
            self._dispatch_seq[skey] = seq
            task_id, sub_id, _suffix = build_ids(
                parent_session_id, int(parent_turn_index), seq
            )
            trace_file = f"{sub_id}.jsonl"
            task = SubagentTask(
                task_id=task_id,
                subagent_session_id=sub_id,
                parent_user_id=user_id,
                parent_session_id=parent_session_id,
                parent_agent_id=parent_agent_id,
                parent_turn_index=int(parent_turn_index),
                dispatch_seq=seq,
                task_text=task_text,
                trace_file=trace_file,
                status="running",
                created_at=_now_iso(),
                runtime_cfg=dict(runtime_cfg or {}),
            )
            self._tasks[task_id] = task
            self._quota_session[skey] = session_quota + 1
            self._quota_user[user_id] = user_quota + 1
            self._quota_global += 1

        # 锁外：UI 投影（仅 UI 适配器提供）
        registry = task.runtime_cfg.get("ui_registry")
        if registry is not None:
            try:
                registry.add_started(task)
            except Exception:  # noqa: BLE001
                logger.exception("子会话 UI 投影创建失败（不影响任务执行）")

        from .runner import run_task

        try:
            thread = threading.Thread(
                target=run_task,
                args=(task_id, self),
                name=f"subagent-{task_id[-8:]}",
                daemon=True,
            )
            thread.start()
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._tasks.pop(task_id, None)
                self._release_quota_locked(task)
                self._notify_cond.notify_all()
            if registry is not None:
                try:
                    registry.remove_tasks([task_id])
                except Exception:  # noqa: BLE001
                    logger.exception("回滚子会话 UI 投影失败")
            raise DispatchError(
                f"启动子智能体线程失败：{exc}",
                suggestion="稍后重试派发；若持续失败请检查服务进程线程资源。",
                error_type="exec_error",
            ) from exc

        with self._lock:
            session_quota_now = self._quota_session.get(skey, 0)
            user_quota_now = self._quota_user.get(user_id, 0)
            global_now = self._quota_global
        return {
            "task_id": task_id,
            "subagent_session_id": sub_id,
            "parent_turn_index": int(parent_turn_index),
            "dispatch_seq": seq,
            "state": "accepted",
            "tool": "subagent",
            "active": {
                "session": session_quota_now,
                "session_limit": cfg.max_active_per_session,
                "user": user_quota_now,
                "user_limit": cfg.max_active_per_user,
                "global": global_now,
                "global_limit": cfg.max_global_threads,
            },
        }

    # ---------- 终结 / 配额 ----------
    def finalize_task(
        self,
        task_id: str,
        *,
        status: str,
        result_envelope: str,
        error_type: str | None = None,
        elapsed_s: float | None = None,
    ) -> dict[str, Any] | None:
        callback = None
        payload: dict[str, Any] | None = None
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            if task.terminalized:
                # 已被 expire_session_tasks 强制终结：只做幂等配额释放
                self._release_quota_locked(task)
                self._purge_locked()
                return None
            task.status = status
            task.error_type = error_type
            task.result_envelope = result_envelope
            task.finished_at = _now_iso()
            task.elapsed_s = float(elapsed_s or 0.0)
            task.terminalized = True
            self._release_quota_locked(task)
            try:
                envelope_obj = json.loads(result_envelope)
                if not isinstance(envelope_obj, dict):
                    raise ValueError("信封不是 JSON 对象")
            except Exception:  # noqa: BLE001
                envelope_obj = {
                    "status": "Failed" if status != "succeeded" else "Success",
                    "content": result_envelope,
                    "error_type": error_type,
                    "tool": "subagent",
                }
            notification = Notification(
                task_id=task.task_id,
                subagent_session_id=task.subagent_session_id,
                parent_user_id=task.parent_user_id,
                parent_session_id=task.parent_session_id,
                parent_turn_index=task.parent_turn_index,
                dispatch_seq=task.dispatch_seq,
                handled_turn_index=None,
                task_text=task.task_text,
                status=task.status,
                error_type=task.error_type,
                envelope=envelope_obj,
                trace_file=task.trace_file,
                elapsed_s=task.elapsed_s,
                finished_at=task.finished_at or _now_iso(),
            )
            self._notifications.setdefault(
                (task.parent_user_id, task.parent_session_id), []
            ).append(notification)
            self._notify_cond.notify_all()
            payload = notification.to_dict()
            callback = self._on_finished
            user_id = task.parent_user_id
            parent_session_id = task.parent_session_id
            self._purge_locked()

        if callback is not None and payload is not None:
            try:
                callback(user_id, parent_session_id, payload)
            except Exception:  # noqa: BLE001
                logger.exception("on_finished 回调异常（任务结果与通知已保存）")
        return payload

    def release_quota(self, task_id: str) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None:
                self._release_quota_locked(task)
                self._notify_cond.notify_all()

    def expire_session_tasks(
        self,
        user_id: str,
        parent_session_id: str,
        *,
        reason: str = "timeout",
    ) -> list[dict[str, Any]]:
        """headless 总 deadline 强制终结本会话非终态任务；不释放线程配额。"""
        if reason == "cancelled":
            status = "cancelled"
            reason_text = "子任务被取消（主会话关闭或 headless 异常清理）"
            suggestion = "如仍需该数据，请在新的运行中重新派发该查询任务。"
        else:
            status = "timeout"
            reason_text = "子任务超过 headless 总 deadline，被强制终结"
            suggestion = "重新派发该任务，或拆分成更小的查询范围后再试。"
        envelopes: list[dict[str, Any]] = []
        with self._lock:
            now = _now_iso()
            for task in self._tasks.values():
                if (
                    task.parent_user_id != user_id
                    or task.parent_session_id != parent_session_id
                    or task.terminalized
                ):
                    continue
                env_str = failure_envelope(
                    reason_text,
                    error_type="exec_error",
                    tool_name="subagent",
                    suggestion=suggestion,
                )
                task.cancel_event.set()
                task.status = status
                task.error_type = "exec_error"
                task.result_envelope = env_str
                task.finished_at = now
                task.elapsed_s = 0.0
                task.terminalized = True
                try:
                    envelope_obj = json.loads(env_str)
                except Exception:  # noqa: BLE001
                    envelope_obj = {
                        "status": "Failed",
                        "content": env_str,
                        "error_type": "exec_error",
                        "tool": "subagent",
                    }
                notification = Notification(
                    task_id=task.task_id,
                    subagent_session_id=task.subagent_session_id,
                    parent_user_id=task.parent_user_id,
                    parent_session_id=task.parent_session_id,
                    parent_turn_index=task.parent_turn_index,
                    dispatch_seq=task.dispatch_seq,
                    handled_turn_index=None,
                    task_text=task.task_text,
                    status=status,
                    error_type="exec_error",
                    envelope=envelope_obj,
                    trace_file=task.trace_file,
                    elapsed_s=0.0,
                    finished_at=now,
                )
                self._notifications.setdefault(
                    (task.parent_user_id, task.parent_session_id), []
                ).append(notification)
                envelopes.append(notification.to_dict())
            if envelopes:
                self._notify_cond.notify_all()
        return envelopes

    def cancel_session(self, user_id: str, parent_session_id: str) -> int:
        marked = 0
        with self._lock:
            for task in self._tasks.values():
                if (
                    task.parent_user_id == user_id
                    and task.parent_session_id == parent_session_id
                    and not task.terminalized
                ):
                    task.cancel_event.set()
                    if task.status == "running":
                        task.status = "cancelling"
                    marked += 1
            if marked:
                self._notify_cond.notify_all()
        return marked

    # ---------- 统一聚合门控 ----------
    def active_count(self, user_id: str, parent_session_id: str) -> int:
        with self._lock:
            return self._active_count_locked(user_id, parent_session_id)

    def pending_notifications(self, user_id: str, parent_session_id: str) -> int:
        with self._lock:
            return self._pending_count_locked(user_id, parent_session_id)

    def quota_usage(self, user_id: str, parent_session_id: str) -> dict[str, int]:
        with self._lock:
            return {
                "session": self._quota_session.get((user_id, parent_session_id), 0),
                "user": self._quota_user.get(user_id, 0),
                "global": self._quota_global,
            }

    def is_aggregate_ready(self, user_id: str, parent_session_id: str) -> bool:
        with self._lock:
            return (
                self._active_count_locked(user_id, parent_session_id) == 0
                and self._pending_count_locked(user_id, parent_session_id) > 0
            )

    def wait_for_aggregate_ready(
        self,
        user_id: str,
        parent_session_id: str,
        *,
        timeout: float | None = None,
    ) -> bool:
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        with self._notify_cond:
            while True:
                if (
                    self._active_count_locked(user_id, parent_session_id) == 0
                    and self._pending_count_locked(user_id, parent_session_id) > 0
                ):
                    return True
                if deadline is None:
                    self._notify_cond.wait(timeout=0.5)
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._notify_cond.wait(timeout=remaining)

    def try_claim_aggregate_batch(
        self,
        user_id: str,
        parent_session_id: str,
        *,
        handled_turn_index: int,
    ) -> list[dict[str, Any]] | None:
        with self._lock:
            if self._active_count_locked(user_id, parent_session_id) != 0:
                return None
            items = self._notifications.get((user_id, parent_session_id), [])
            pending = [n for n in items if not n.consumed]
            if not pending:
                return None
            pending.sort(key=lambda n: (n.parent_turn_index, n.dispatch_seq))
            claimed: list[Notification] = []
            for n in pending:
                n.consumed = True
                n.handled_turn_index = int(handled_turn_index)
                n.attempts = 1
                task = self._tasks.get(n.task_id)
                if task is not None:
                    task.consumed = True
                    task.handled_turn_index = int(handled_turn_index)
                claimed.append(n)
            return [n.to_dict() for n in claimed]

    def rebind_handled_turn(
        self, task_ids: list[str], new_turn: int
    ) -> list[dict[str, Any]]:
        wanted = set(str(x) for x in task_ids)
        result: list[dict[str, Any]] = []
        with self._lock:
            for items in self._notifications.values():
                for n in items:
                    if n.task_id in wanted and n.consumed:
                        n.handled_turn_index = int(new_turn)
                        n.attempts += 1
                        task = self._tasks.get(n.task_id)
                        if task is not None:
                            task.handled_turn_index = int(new_turn)
                        result.append(n.to_dict())
            return result

    def rollback_claim(self, task_ids: list[str]) -> None:
        """汇总线程启动失败时回滚整批预占（仅 UI 调度交接使用）。"""
        wanted = set(str(x) for x in task_ids)
        with self._lock:
            for items in self._notifications.values():
                for n in items:
                    if n.task_id in wanted:
                        n.consumed = False
                        n.handled_turn_index = None
                        n.attempts = 0
                        task = self._tasks.get(n.task_id)
                        if task is not None:
                            task.consumed = False
                            task.handled_turn_index = None
            self._notify_cond.notify_all()

    # ---------- 读取（诊断/测试） ----------
    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(task_id)
            return task.public_dict() if task is not None else None

    def get_task_record(self, task_id: str) -> SubagentTask | None:
        """runner 内部使用：返回任务浅拷贝（保留 cancel_event 引用）。"""
        with self._lock:
            task = self._tasks.get(task_id)
            return copy.copy(task) if task is not None else None

    def snapshot_session(self, user_id: str, parent_session_id: str) -> dict[str, Any]:
        with self._lock:
            tasks = [
                t.public_dict()
                for t in self._tasks.values()
                if t.parent_user_id == user_id
                and t.parent_session_id == parent_session_id
            ]
            notifs = [
                n.to_dict()
                for n in self._notifications.get((user_id, parent_session_id), [])
            ]
        return {
            "active_count": self.active_count(user_id, parent_session_id),
            "pending_notifications": self.pending_notifications(user_id, parent_session_id),
            "tasks": tasks,
            "notifications": notifs,
        }

    def reset(self) -> None:
        with self._lock:
            self._tasks.clear()
            self._notifications.clear()
            self._dispatch_seq.clear()
            self._quota_session.clear()
            self._quota_user.clear()
            self._quota_global = 0
            self._notify_cond.notify_all()


_GLOBAL_LOCK = threading.Lock()
_GLOBAL_MANAGER: SubagentManager | None = None


def get_manager(config: SubagentConfig | None = None) -> SubagentManager:
    global _GLOBAL_MANAGER
    with _GLOBAL_LOCK:
        if _GLOBAL_MANAGER is None:
            _GLOBAL_MANAGER = SubagentManager(config=config)
        return _GLOBAL_MANAGER


def reset_global_manager(config: SubagentConfig | None = None) -> SubagentManager:
    global _GLOBAL_MANAGER
    with _GLOBAL_LOCK:
        old = _GLOBAL_MANAGER
        if old is not None:
            old.reset()
        # 透传旧 manager 的 on_finished 回调：reset 后若不重新 set_on_finished，
        # 自动汇总唤醒回调会丢失。单槽语义保持不变（只透传、不改列表）。
        _GLOBAL_MANAGER = SubagentManager(
            config=config,
            on_finished=(old._on_finished if old is not None else None),
        )
        return _GLOBAL_MANAGER
