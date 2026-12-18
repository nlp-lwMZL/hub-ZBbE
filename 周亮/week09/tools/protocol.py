"""工具接入协议：主循环与所有 Provider 共用的最小接口。"""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ToolProvider(Protocol):
    """一种工具来源；主循环只依赖这三个成员，不关心工具如何执行。"""

    name: str

    def openai_tools(self) -> list[dict[str, Any]]:
        """返回 OpenAI tools 格式的 schema 列表。"""

    async def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """执行工具并返回 {ok, content, error_type, latency_ms}。"""
