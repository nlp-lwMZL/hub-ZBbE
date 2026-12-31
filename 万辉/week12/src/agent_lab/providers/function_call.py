"""本地 Function Call 模式 Provider：工具在进程内直接执行。

与 MCP 模式的门面字段完全一致（openai_tools / call），底层换成
tools/local.py 的进程内函数，直接通过 REST 调用 test-agent。
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from ..tools import catalog, local


class FunctionCallProvider:
    name = "function_call"

    def __init__(self, client: local.PlatformClient | None = None):
        self._client = client

    @classmethod
    @asynccontextmanager
    async def open(cls) -> AsyncIterator["FunctionCallProvider"]:
        """复用一个 HTTP 连接池；退出时关闭。"""
        async with local.PlatformClient() as client:
            yield cls(client)

    def openai_tools(self) -> list[dict[str, Any]]:
        # 与 MCP / CLI 共用同一份工具目录描述，保证路由信号一致
        return catalog.openai_tools()

    async def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        return await local.dispatch(tool_name, args, client=self._client)
