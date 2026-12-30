"""subagent 工具：薄入口，校验作用域后交给 SubagentManager 派发。"""
from __future__ import annotations

from typing import Any

from harness.tool_context import (
    get_current_agent_depth,
    get_current_agent_id,
    get_current_agent_role,
    get_current_parent_turn_index,
    get_current_session_id,
    get_current_user_id,
    get_subagent_runtime_config,
)
from subagent.manager import get_manager
from subagent.models import DispatchError
from tools.tool_result import ToolRejection


def _reject(reason: str, suggestion: str = "", error_type: str = "parameter_error"):
    raise ToolRejection(reason, suggestion=suggestion, error_type=error_type)


def run(task: str = "") -> Any:  # noqa: D401 - 由 registry 按 schema 注入参数
    text = (task or "").strip()
    if not text:
        _reject(
            "task 不能为空",
            suggestion="在 task 中写清楚要查询的基金代码/名称、报告期与指标，例如「查询 005196 近一年业绩和最新持仓」。",
        )
    if len(text) > 4000:
        _reject(
            f"task 超过 4000 字符（当前 {len(text)} 字符）",
            suggestion="把任务拆分为更小的子任务，只保留必要的查询目标与范围。",
        )

    role = get_current_agent_role()
    depth = int(get_current_agent_depth() or 0)
    current_agent = get_current_agent_id() or ""
    if role != "main" or depth > 0 or current_agent == "fund_subagent":
        _reject(
            "子智能体不能再派发子智能体，只有主智能体可以派发",
            suggestion="直接使用当前可用的基金/财报数据工具完成本任务，不要调用 subagent。",
        )

    user_id = (get_current_user_id() or "").strip()
    parent_session_id = (get_current_session_id() or "").strip()
    parent_turn_index = get_current_parent_turn_index()
    if not user_id or not parent_session_id or parent_turn_index is None:
        _reject(
            "缺少用户/主会话/轮次运行上下文，无法派发子智能体",
            suggestion="请通过主智能体正常运行入口（UI ChatRuntime 或 subagent/headless.py）派发，不要脱离运行上下文调用。",
        )

    runtime_cfg = get_subagent_runtime_config()
    if not isinstance(runtime_cfg, dict):
        _reject(
            "缺少子智能体运行配置",
            suggestion="请通过 BaseAgent 正常运行入口派发，确保模型与 trace 配置已注入运行上下文。",
        )

    manager = get_manager()
    try:
        accepted = manager.dispatch(
            user_id=user_id,
            parent_session_id=parent_session_id,
            parent_agent_id=current_agent or "fund",
            parent_turn_index=int(parent_turn_index),
            task_text=text,
            runtime_cfg=runtime_cfg,
        )
    except DispatchError as exc:
        raise ToolRejection(
            exc.reason,
            suggestion=exc.suggestion,
            error_type=exc.error_type,
        ) from exc
    return accepted
