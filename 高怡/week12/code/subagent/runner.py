"""子智能体任务执行器：在 daemon 线程里运行 FundSubagent 并输出标准结果信封。"""
from __future__ import annotations

import copy
import json
import logging
import time
from datetime import datetime
from typing import Any

from harness.agent import EMPTY_ANSWER_NOTICE, BaseAgent
from session.store import STATUS_OK
from tools.tool_result import failure as failure_envelope

from . import trace_meta
from .agent import FundSubagent
from .manager import SubagentManager

logger = logging.getLogger(__name__)

_WEB_HINTS = (
    "网页", "联网", "上网", "互联网", "百度", "谷歌", "google", "web",
    "官网新闻", "最新新闻", "实时新闻",
)


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _snapshot_messages(agent: BaseAgent) -> list[dict[str, Any]]:
    """只保留消息预览（单条 180 字），供 UI 右侧内存快照展示。"""
    result: list[dict[str, Any]] = []
    for msg in getattr(agent, "messages", []) or []:
        role = type(msg).__name__
        content = getattr(msg, "content", "")
        if not isinstance(content, str):
            content = str(content)
        item: dict[str, Any] = {
            "role": role,
            "chars": len(content),
            "preview": content[:180].replace("\n", " "),
        }
        if content.startswith("[已压缩："):
            item["placeholder"] = True
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            item["tool_calls"] = [
                {
                    "name": (c.get("name") if isinstance(c, dict) else getattr(c, "name", "")) or "",
                    "args": (c.get("args") if isinstance(c, dict) else getattr(c, "args", {})) or {},
                }
                for c in tool_calls
            ]
        name = getattr(msg, "name", None)
        if name:
            item["name"] = name
        tool_call_id = getattr(msg, "tool_call_id", None)
        if tool_call_id:
            item["tool_call_id"] = tool_call_id
        result.append(item)
    return result


def _snapshot_events(agent: BaseAgent) -> list[dict[str, Any]]:
    trace = getattr(agent, "trace", None)
    entries = getattr(trace, "entries", None) if trace is not None else None
    if entries is None:
        return []
    try:
        return copy.deepcopy(list(entries)[-100:])
    except Exception:  # noqa: BLE001
        return []


def _snapshot_context(agent: BaseAgent) -> dict[str, Any]:
    context = getattr(agent, "context", None) or getattr(agent, "_context", None)
    ctx: dict[str, Any] = {}
    if context is not None:
        for key in (
            "agent_id", "user_id", "session_id", "model_mode", "tool_mode",
            "memory_enabled", "session_enabled", "session_recall_enabled",
            "system_prompt", "tools",
        ):
            if hasattr(context, key):
                value = getattr(context, key)
                if key in ("system_prompt",):
                    continue
                try:
                    copy.deepcopy(value)
                except Exception:  # noqa: BLE001
                    continue
                ctx[key] = value
        system_prompt = getattr(context, "system_prompt", None)
        if isinstance(system_prompt, str):
            ctx["system_prompt_preview"] = system_prompt[:2000]
    ctx.setdefault("agent_id", getattr(agent, "agent_id", "fund_subagent"))
    ctx.setdefault("user_id", getattr(agent, "user_id", ""))
    ctx.setdefault("session_id", getattr(agent, "session_id", ""))
    ctx["messages"] = _snapshot_messages(agent)
    return ctx


def _result_turns(task_text: str, answer: str) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": task_text},
        {"role": "assistant", "content": answer},
    ]


def _success_envelope(
    task: Any,
    *,
    answer: str,
    elapsed_s: float,
    agent: BaseAgent,
) -> str:
    trace_obj = getattr(agent, "trace", None)
    entries = getattr(trace_obj, "entries", None) or []
    tool_calls = sum(
        1
        for e in entries
        if isinstance(e, dict) and e.get("type") in ("tool_call", "tool_result")
    )
    n_tool_calls = getattr(agent, "n_tool_calls", None)
    if n_tool_calls is None:
        n_tool_calls = tool_calls
    content = {
        "task_id": task.task_id,
        "subagent_session_id": task.subagent_session_id,
        "parent_turn_index": task.parent_turn_index,
        "dispatch_seq": task.dispatch_seq,
        "task": task.task_text,
        "answer": answer,
        "n_steps": int(getattr(agent, "steps_used", 0) or 0),
        "n_tool_calls": int(n_tool_calls or 0),
        "elapsed_s": round(float(elapsed_s), 3),
        "finished_at": _now_iso(),
    }
    envelope = {
        "status": "Success",
        "content": json.dumps(content, ensure_ascii=False),
        "error_type": None,
        "tool": "subagent",
    }
    return json.dumps(envelope, ensure_ascii=False)


def _failure_envelope(
    reason: str,
    *,
    error_type: str,
    suggestion: str,
) -> str:
    return failure_envelope(
        reason,
        error_type=error_type,
        tool_name="subagent",
        suggestion=suggestion,
    )


def _build_agent_kwargs(runtime_cfg: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model_mode": runtime_cfg.get("model_mode"),
        "llm_kwargs": copy.deepcopy(runtime_cfg.get("llm_kwargs") or {}),
        "llm_config": runtime_cfg.get("llm_config"),
        "fallback_models": copy.deepcopy(runtime_cfg.get("fallback_models")),
        "grounding_guard": runtime_cfg.get("grounding_guard", "off"),
        "context_window": runtime_cfg.get("context_window"),
        "num_ctx": runtime_cfg.get("num_ctx"),
        "compact": runtime_cfg.get("compact", True),
        "compact_trigger": runtime_cfg.get("compact_trigger", 0.8),
        "keep_recent_turns": runtime_cfg.get("keep_recent_turns", 3),
    }
    # 注入式 LLM 仅测试/特殊适配器用；生产走 model_mode 重建独立 LLM，避免共享 bind_tools 竞争
    if runtime_cfg.get("llm") is not None:
        kwargs["llm"] = runtime_cfg["llm"]
    return kwargs


def run_task(task_id: str, manager: SubagentManager) -> None:
    task = manager.get_task_record(task_id)
    if task is None:
        return
    started_mono = time.monotonic()
    deadline = started_mono + float(manager.config.task_timeout_s)
    # 浅拷贝配置 dict；其中 llm/ui_registry 是对象引用，不能 deepcopy
    runtime_cfg = dict(task.runtime_cfg or {})

    registry = runtime_cfg.get("ui_registry")
    agent: BaseAgent | None = None
    status = "failed"
    error_type: str | None = "exec_error"
    envelope = ""
    answer = ""
    trace_open_phase = True

    def stop_check() -> str | None:
        # 先判 deadline：强制超时会同时 set cancel_event 以便线程尽快协作退出，
        # 但此时应归类为 timeout 而不是 cancelled。
        if time.monotonic() >= deadline:
            return "timeout"
        if task.cancel_event.is_set():
            return "cancelled"
        return None

    try:
        trace_meta.session_dir(task.parent_session_id, create=True)
        trace_path = trace_meta.sub_trace_path(
            task.parent_session_id, task.subagent_session_id
        )
        metadata = trace_meta.trace_metadata(
            parent_agent_id=task.parent_agent_id,
            parent_session_id=task.parent_session_id,
            parent_turn_index=task.parent_turn_index,
            dispatch_seq=task.dispatch_seq,
            task_id=task.task_id,
            subagent_session_id=task.subagent_session_id,
        )
        agent = FundSubagent(
            subagent_session_id=task.subagent_session_id,
            parent_turn_index=task.parent_turn_index,
            task_id=task.task_id,
            user_id=task.parent_user_id,
            trace_output=str(trace_path),
            trace_metadata=metadata,
            run_deadline=deadline,
            stop_check=stop_check,
            **_build_agent_kwargs(runtime_cfg),
        )
        trace_open_phase = False
        if registry is not None:
            try:
                registry.attach_live_agent(task_id, agent)
            except Exception:  # noqa: BLE001
                logger.exception("attach_live_agent 失败")

        answer = agent.run(task.task_text) or ""
        stop_reason = getattr(agent, "stop_reason", None)
        # 慢 LLM/工具调用跨过 deadline 才返回时，Agent 循环可能来不及再判一次；
        # 在收尾前复核，避免强制超时后把迟到的成功结果覆盖到 UI 投影。
        if stop_reason is None:
            late = stop_check()
            if late:
                stop_reason = late
        elapsed = time.monotonic() - started_mono

        if stop_reason == "cancelled":
            status = "cancelled"
            error_type = "exec_error"
            envelope = _failure_envelope(
                "子智能体任务已被取消（主会话关闭/显式取消）",
                error_type=error_type,
                suggestion="如仍需该结果，请在主会话重新派发该查询任务。",
            )
        elif stop_reason == "timeout":
            status = "timeout"
            error_type = "exec_error"
            envelope = _failure_envelope(
                f"子智能体执行超过单任务超时上限 {manager.config.task_timeout_s:.0f} 秒",
                error_type=error_type,
                suggestion="缩小查询范围（减少报告期/基金数量）或拆分为多个子任务后重新派发。",
            )
        elif getattr(agent, "last_turn_status", STATUS_OK) != STATUS_OK:
            status = "failed"
            detail = getattr(agent, "last_failure_detail", "") or ""
            reason = detail or f"子智能体运行失败（状态：{getattr(agent, 'last_turn_status', 'error')}）"
            if getattr(agent, "last_turn_status", "") == "exhausted":
                error_type = "exec_error"
                suggestion = "该任务可能需要更多查询步骤；拆分为更具体的子任务或减少报告期/指标后重试。"
            else:
                error_type = "exec_error"
                suggestion = "稍后重新派发该任务；若持续失败请检查模型/数据源服务是否可用。"
            envelope = _failure_envelope(reason, error_type=error_type, suggestion=suggestion)
        elif not answer.strip() or answer.strip() == EMPTY_ANSWER_NOTICE.strip():
            status = "failed"
            lowered = task.task_text.lower()
            web_hint = any(k in lowered for k in _WEB_HINTS)
            error_type = "empty_type"
            if web_hint:
                reason = "该任务需要联网检索信息，但子智能体当前未配置联网检索工具"
                suggestion = "改用可用的本地基金/财报数据工具查询，或由具备联网能力的外部流程处理。"
            else:
                reason = "子智能体未返回有效回答或数据结果"
                suggestion = "检查任务文本是否明确基金代码/名称与报告期后重新派发；若工具返回空数据，尝试更换关键词。"
            envelope = _failure_envelope(reason, error_type=error_type, suggestion=suggestion)
        else:
            status = "succeeded"
            error_type = None
            envelope = _success_envelope(
                task, answer=answer, elapsed_s=elapsed, agent=agent
            )
    except Exception as exc:  # noqa: BLE001
        status = "failed"
        error_type = "exec_error"
        if trace_open_phase:
            reason = f"子智能体运行准备/trace 文件打开失败：{exc}"
            suggestion = "检查 output/subagent 目录写权限与磁盘空间后重新派发。"
        else:
            reason = f"子智能体执行异常：{exc}"
            suggestion = "稍后重新派发；若持续异常请检查服务日志与数据源/模型状态。"
        envelope = _failure_envelope(reason, error_type=error_type, suggestion=suggestion)
        logger.exception("子任务运行异常 task_id=%s", task_id)
    finally:
        elapsed = time.monotonic() - started_mono
        if agent is not None:
            try:
                agent.close()
            except Exception:  # noqa: BLE001
                logger.exception("子智能体 close 失败 task_id=%s", task_id)
        if registry is not None:
            try:
                snap_answer = answer.strip() if answer else ""
                if not snap_answer and envelope:
                    try:
                        content = json.loads(envelope).get("content", "")
                    except Exception:  # noqa: BLE001
                        content = envelope
                    snap_answer = str(content)
                # 注册表可能被外部误清空：对仍在收尾的任务重建投影后再落终态
                registry.ensure_session(task)
                registry.update_terminal(
                    task_id,
                    status=status,
                    result_envelope=envelope,
                    error_type=error_type,
                    turns=_result_turns(task.task_text, snap_answer),
                    messages_snapshot=_snapshot_messages(agent) if agent else [],
                    context_snapshot=_snapshot_context(agent) if agent else {},
                    events=_snapshot_events(agent) if agent else [],
                    error=None if status == "succeeded" else _status_error_text(status, envelope),
                )
            except Exception:  # noqa: BLE001
                logger.exception("更新子会话 UI 投影失败 task_id=%s", task_id)
        try:
            manager.finalize_task(
                task_id,
                status=status,
                result_envelope=envelope
                or _failure_envelope(
                    "子智能体未生成结果",
                    error_type="exec_error",
                    suggestion="重新派发该任务。",
                ),
                error_type=error_type,
                elapsed_s=elapsed,
            )
        finally:
            manager.release_quota(task_id)


def _status_error_text(status: str, envelope: str) -> str:
    if status == "succeeded":
        return ""
    try:
        content = str(json.loads(envelope).get("content", ""))
    except Exception:  # noqa: BLE001
        content = envelope
    return content[:1000]
