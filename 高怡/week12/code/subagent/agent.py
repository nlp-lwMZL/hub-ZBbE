"""FundSubagent：继承 BaseAgent 的子智能体实现。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from context.manager import ContextManager
from harness.agent import BaseAgent


PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
SUBAGENT_AGENT_ID = "fund_subagent"


class FundSubagent(BaseAgent):
    agent_id = SUBAGENT_AGENT_ID
    default_tool_mode = "function_call"
    default_max_steps = 8

    def __init__(
        self,
        *,
        subagent_session_id: str,
        parent_turn_index: int,
        task_id: str,
        user_id: str,
        trace_output: str,
        trace_metadata: dict[str, Any] | None = None,
        run_deadline: float | None = None,
        stop_check: Any = None,
        **kwargs: Any,
    ) -> None:
        # 子智能体固定边界：不落库、不召回记忆/历史会话
        kwargs["session"] = False
        kwargs["session_recall"] = False
        kwargs["memory_recall"] = False
        kwargs["agent_id"] = SUBAGENT_AGENT_ID
        kwargs["user_id"] = user_id
        kwargs["session_id"] = subagent_session_id
        kwargs["trace_output"] = trace_output
        kwargs["trace_metadata"] = trace_metadata or {}
        kwargs["parent_turn_index"] = parent_turn_index
        kwargs["agent_role"] = "subagent"
        kwargs["agent_depth"] = 1
        kwargs["subagent_task_id"] = task_id
        kwargs["run_deadline"] = run_deadline
        kwargs["stop_check"] = stop_check
        kwargs.setdefault("tool_mode", "function_call")
        kwargs.setdefault(
            "context_manager",
            ContextManager(
                prompts_dir=PROMPTS_DIR,
                memory_recall=False,
                session_recall=False,
            ),
        )
        super().__init__(**kwargs)
        self.session_enabled = False
