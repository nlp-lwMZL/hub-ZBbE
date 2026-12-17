"""LLM 抽象基类。所有后端（ollama / deepseek）都继承这个接口。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage


class BaseLLM(ABC):
    """统一的 LLM 调用接口。"""

    @abstractmethod
    def invoke(self, messages: Sequence[BaseMessage], **kwargs: Any) -> AIMessage:
        """同步调用。返回 AIMessage（可能带 tool_calls）。"""

    @abstractmethod
    def bind_tools(self, tools: Sequence[dict]) -> "BaseLLM":
        """把 tool schema 绑定到模型，使模型能产生 tool_calls。返回 self 或新实例。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """模型标识，用于轨迹记录。"""


def extract_tool_call_args(ai_msg: AIMessage) -> list[dict]:
    """从 AIMessage 中提取 tool_calls 列表，每个元素含 name / args / call_id。"""
    result = []
    for tc in (ai_msg.tool_calls or []):
        result.append({
            "name": tc.get("name", ""),
            "args": tc.get("args", {}),
            "call_id": tc.get("id") or tc.get("call_id", ""),
        })
    return result


def make_tool_message(call_id: str, content: Any, tool_name: str = "") -> ToolMessage:
    """把工具返回值包装成 LangChain ToolMessage。"""
    if not isinstance(content, str):
        import json
        try:
            content = json.dumps(content, ensure_ascii=False, default=str)
        except TypeError:
            content = str(content)
    return ToolMessage(content=content, tool_call_id=call_id, name=tool_name)
