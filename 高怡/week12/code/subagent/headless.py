"""CLI/评测无头驱动：等待子任务收敛后统一汇总，不依赖 UI/service/注册表。"""
from __future__ import annotations

import time
import uuid
from typing import Any

from harness.agent import EMPTY_ANSWER_NOTICE, BaseAgent
from session.store import STATUS_OK

from .manager import SubagentManager, get_manager


def _summary_ok(agent: BaseAgent, answer: str) -> bool:
    text = (answer or "").strip()
    return bool(
        text
        and text != EMPTY_ANSWER_NOTICE.strip()
        and getattr(agent, "last_turn_status", "") == STATUS_OK
    )


def _record_summary_trace(
    agent: BaseAgent,
    batch: list[dict[str, Any]],
    *,
    handled_turn_index: int,
    attempt: int,
    ok: bool,
    answer: str,
) -> None:
    trace = getattr(agent, "trace", None)
    if trace is None:
        return
    status = "ok" if ok else (getattr(agent, "last_turn_status", "") or "error")
    trace.record(0, "subagent_result", {
        "task_ids": [n.get("task_id") for n in batch],
        "handled_turn_index": int(handled_turn_index),
        "attempt": int(attempt),
        "status": status,
        "answer": answer,
    })
    for n in batch:
        envelope = n.get("envelope") or {}
        trace.record(0, "subagent_notification", {
            "task_id": n.get("task_id"),
            "subagent_session_id": n.get("subagent_session_id"),
            "parent_session_id": n.get("parent_session_id"),
            "parent_turn_index": n.get("parent_turn_index"),
            "dispatch_seq": n.get("dispatch_seq"),
            "handled_turn_index": int(handled_turn_index),
            "attempt": int(attempt),
            "status": n.get("status"),
            "error_type": n.get("error_type"),
            "elapsed_s": n.get("elapsed_s"),
            "child_trace_file": n.get("trace_file"),
            "envelope_status": envelope.get("status"),
            "envelope_error_type": envelope.get("error_type"),
        })


def _run_summary_with_retry(
    agent: BaseAgent,
    batch: list[dict[str, Any]],
    *,
    first_turn: int,
    manager: SubagentManager,
) -> tuple[str, int]:
    max_attempts = 1 + max(0, int(manager.config.max_auto_retry))
    current_turn = int(first_turn)
    answer = ""
    for attempt in range(1, max_attempts + 1):
        agent.parent_turn_index = current_turn
        answer = agent.run_internal(batch, parent_turn_index=current_turn)
        ok = _summary_ok(agent, answer)
        _record_summary_trace(
            agent, batch,
            handled_turn_index=current_turn,
            attempt=attempt,
            ok=ok,
            answer=answer,
        )
        if ok or attempt >= max_attempts:
            return answer, current_turn
        # 失败重试：整批已消费，分配新的主会话轮次并重绑 handled_turn_index
        current_turn += 1
        task_ids = [str(n.get("task_id") or "") for n in batch if n.get("task_id")]
        updated = manager.rebind_handled_turn(task_ids, current_turn)
        by_id = {str(u.get("task_id")): u for u in updated}
        for n in batch:
            u = by_id.get(str(n.get("task_id")))
            if u:
                n["handled_turn_index"] = u.get("handled_turn_index")
                n["attempts"] = u.get("attempts")
            else:
                n["handled_turn_index"] = current_turn
                n["attempts"] = attempt + 1
    return answer, current_turn


def run_with_subagents(
    agent: BaseAgent,
    query: str,
    *,
    total_timeout_s: float = 600.0,
    cleanup_grace_s: float = 1.0,
    manager: SubagentManager | None = None,
    start_parent_turn_index: int = 1,
) -> str:
    """执行一次主会话查询并等待/汇总其子任务；返回最终统一回答。

    一个调用对应一个独立 session；同 session 多轮需由上层沿用 agent/session 与
    轮次计数器（当前 eval 每条 case 预先生成唯一 session_id）。
    `start_parent_turn_index` 供多轮调用方传入本轮用户轮应使用的 parent_turn_index
    （通常取 DB 已落库最大 turn_index + 1），保证子任务元数据与 DB 轮次对齐。
    """
    if not (getattr(agent, "user_id", "") or "").strip():
        raise ValueError("run_with_subagents 需要非空 user_id（主会话必须入库）")
    if not (getattr(agent, "session_id", "") or "").strip():
        agent.session_id = uuid.uuid4().hex[:12]
    if not getattr(agent, "session_enabled", True):
        raise ValueError("run_with_subagents 要求主智能体 session_enabled=True")

    manager = manager or get_manager()
    user_id = agent.user_id
    session_id = agent.session_id

    parent_turn_index = max(1, int(start_parent_turn_index))
    agent.parent_turn_index = parent_turn_index
    cleanup_needed = True
    try:
        answer = agent.run(query)
        deadline = time.monotonic() + max(0.0, float(total_timeout_s))

        while True:
            if manager.is_aggregate_ready(user_id, session_id):
                next_turn = parent_turn_index + 1
                batch = manager.try_claim_aggregate_batch(
                    user_id, session_id, handled_turn_index=next_turn
                )
                if batch is None:
                    continue
                parent_turn_index = next_turn
                answer, parent_turn_index = _run_summary_with_retry(
                    agent, batch, first_turn=next_turn, manager=manager
                )
                continue

            active = manager.active_count(user_id, session_id)
            pending = manager.pending_notifications(user_id, session_id)
            if active == 0 and pending == 0:
                cleanup_needed = False
                return answer

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                manager.cancel_session(user_id, session_id)
                manager.expire_session_tasks(user_id, session_id, reason="timeout")
                continue

            manager.wait_for_aggregate_ready(
                user_id, session_id, timeout=min(remaining, 1.0)
            )
    finally:
        if cleanup_needed:
            manager.cancel_session(user_id, session_id)
            manager.expire_session_tasks(user_id, session_id, reason="cancelled")
            # 异常清理：把强制终结产生的通知标记消费，避免残留未消费污染当前会话；
            # 不生成汇总轮次（原始异常仍向上抛出）。
            if manager.is_aggregate_ready(user_id, session_id):
                manager.try_claim_aggregate_batch(
                    user_id, session_id,
                    handled_turn_index=parent_turn_index + 1,
                )
            grace_deadline = time.monotonic() + max(0.0, float(cleanup_grace_s))
            while time.monotonic() < grace_deadline:
                if manager.quota_usage(user_id, session_id).get("session", 0) <= 0:
                    break
                time.sleep(0.02)
