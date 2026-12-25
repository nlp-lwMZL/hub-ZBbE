"""基金服务 Agent：8 个基金/财报工具 + 3 个技能类工具（fetch_skill_list / read_skill / run_skill_script）
+ 2 个长期记忆工具（memory_write / memory_search），共 13 个。

它看到哪些工具完全由 tools/schemas.json 里 `"agents": {"fund": [...]}` 决定，
系统提示词在 context/prompts/fund.md，本文件只声明身份和默认值。
"""
from __future__ import annotations

from typing import Any

from harness.agent import BaseAgent


class FundAgent(BaseAgent):
    agent_id = "fund"

    default_tool_mode = "function_call"
    default_model_mode = "ollama"
    default_max_steps = 10

    def _extra_trace_payload(self, tool_name: str, call_id: str) -> dict[str, Any] | None:
        """检索类工具额外记一条结构化明细。

        模型上下文里只有截断后的展示文本，评测要的是未截断原文 + 页码，
        所以让工具自己把明细压进 registry，这里取出来单独入轨。
        """
        try:
            from tools.registry import get_registry
            pop = get_registry().get(tool_name).get("pop_trace_payload")
            payload = pop() if callable(pop) else None
        except Exception:  # noqa: BLE001
            return None
        if not payload:
            return None
        return {**payload, "call_id": call_id, "tool": tool_name}
