"""MCP Provider：用官方 SDK 自动发现 filesystem server 的工具。"""

import os
from contextlib import asynccontextmanager
import re
from pathlib import Path
from time import perf_counter
from typing import Any, AsyncIterator, Iterable, Sequence

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

DEFAULT_COMMAND = "npx"
DEFAULT_SERVER_ARGS: tuple[str, ...] = ("-y", "@modelcontextprotocol/server-filesystem")
_DEFAULT_PARAMETERS: dict[str, Any] = {"type": "object", "properties": {}}
_ERROR_MARKER_RE = re.compile(
    r"\[\s*(?:exec_error|empty|timeout)\s*\]|error_type\s*=\s*(?:exec_error|empty|timeout)",
    re.IGNORECASE,
)


def _failure(content: str, started: float) -> dict[str, Any]:
    return {
        "ok": False,
        "content": content,
        "error_type": "exec_error",
        "latency_ms": round((perf_counter() - started) * 1000, 3),
    }


def _result_text(result: Any) -> str:
    blocks = getattr(result, "content", []) or []
    if isinstance(blocks, str):
        return blocks
    return "\n".join(getattr(block, "text", str(block)) for block in blocks)


def build_server_parameters(
    root_dir: str | Path | None = None,
    *,
    command: str = DEFAULT_COMMAND,
    args: Sequence[str] | None = None,
) -> StdioServerParameters:
    """构造 filesystem server 参数；env 必须显式传全量环境，不能让 SDK 过滤。"""
    root = Path(root_dir) if root_dir is not None else Path.cwd()
    server_args = list(DEFAULT_SERVER_ARGS if args is None else args)
    server_args.append(str(root))
    return StdioServerParameters(
        command=command,
        args=server_args,
        env=dict(os.environ),
    )


def mcp_tools_to_openai(tools: Iterable[Any]) -> list[dict[str, Any]]:
    """把 MCP 工具（其 inputSchema 已是 JSON Schema）转成 OpenAI tools 格式。"""
    converted: list[dict[str, Any]] = []
    for tool in tools:
        schema = getattr(tool, "inputSchema", None)
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": getattr(tool, "description", "") or "",
                    "parameters": (
                        dict(_DEFAULT_PARAMETERS) if schema is None else schema
                    ),
                },
            }
        )
    return converted


class McpProvider:
    name = "mcp"

    def __init__(self, session: ClientSession, tools: Iterable[Any]) -> None:
        self.session = session
        self._openai_tools = mcp_tools_to_openai(tools)

    def openai_tools(self) -> list[dict[str, Any]]:
        return self._openai_tools

    async def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        started = perf_counter()
        try:
            result = await self.session.call_tool(tool_name, args)
        except Exception as exc:
            return _failure(f"工具 {tool_name} 调用失败：{exc}", started)
        content = _result_text(result)
        if getattr(result, "isError", False) or _ERROR_MARKER_RE.search(content):
            return _failure(content or f"工具 {tool_name} 返回错误", started)
        return {
            "ok": True,
            "content": content,
            "error_type": None,
            "latency_ms": round((perf_counter() - started) * 1000, 3),
        }


@asynccontextmanager
async def mcp_provider(
    root_dir: str | Path | None = None,
    *,
    command: str = DEFAULT_COMMAND,
    args: Sequence[str] | None = None,
) -> AsyncIterator["McpProvider"]:
    """单次问答期间拉起 MCP server；退出时按栈序关闭 session 与 stdio。"""
    params = build_server_parameters(root_dir, command=command, args=args)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            yield McpProvider(session, listed.tools)
