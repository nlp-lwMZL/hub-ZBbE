"""MCP 工具 Provider：通过 streamable-http 连接 test-mcp :8600/mcp。

只负责「把一次工具调用送到 MCP server，并把返回整理成统一结构」：
    {ok, content, error_type, latency_ms}

工具目录过滤、参数校验、超时、截断与审计由 tools/gateway.py 负责，
harness 只通过 openai_tools()/call() 与 Provider 交互。
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

load_dotenv()


def _to_openai_tool(tool: Any) -> dict[str, Any]:
    schema = getattr(tool, "inputSchema", None) or {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": schema,
        },
    }


def _text_from_result(result: Any) -> str:
    parts: list[str] = []
    for block in getattr(result, "content", None) or []:
        if getattr(block, "type", "") == "text":
            text = getattr(block, "text", "") or ""
            if text:
                parts.append(text)
    if parts:
        return "\n".join(parts)
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False, default=str)
    return ""


def _classify_text(text: str) -> str:
    lower = text.lower()
    if any(k in text for k in ("权限", "鉴权")) or any(
        k in lower for k in ("permission", "unauthorized", "forbidden", "scope", "401", "403")
    ):
        return "auth"
    if "超时" in text or "timeout" in lower:
        return "timeout"
    if any(k in text for k in ("参数", "必须", "不合法")) or "validation" in lower:
        return "validation"
    return "upstream"


def _fail(content: str, error_type: str, latency_ms: int) -> dict[str, Any]:
    return {
        "ok": False,
        "content": content,
        "error_type": error_type,
        "latency_ms": latency_ms,
    }


def _payload_error(payload: Any) -> str:
    """识别工具业务失败：{"error": ...} 或整页都是 error 的列表。"""
    if isinstance(payload, dict) and payload.get("error"):
        return str(payload["error"])
    if (
        isinstance(payload, list)
        and payload
        and all(isinstance(item, dict) and item.get("error") for item in payload)
    ):
        return "；".join(str(item["error"]) for item in payload)
    return ""


class McpProvider:
    """连接到一个 MCP 会话的 Provider；由 connect() 创建并在 with 块内使用。"""

    name = "mcp"

    def __init__(self, session: ClientSession, mcp_tools: list[Any]):
        self._session = session
        self._raw_tools = list(mcp_tools)
        self.tool_names = [getattr(t, "name", "") for t in self._raw_tools]

    @classmethod
    @asynccontextmanager
    async def connect(
        cls,
        *,
        url: str | None = None,
        api_key: str | None = None,
    ) -> AsyncIterator["McpProvider"]:
        """建立 MCP 会话、初始化并发现工具；退出 with 块时自动关闭连接。"""
        endpoint = url or os.getenv("MCP_URL", "http://127.0.0.1:8600/mcp")
        key = api_key if api_key is not None else os.getenv("MCP_API_KEY", "")
        if not key:
            raise RuntimeError("缺少 MCP_API_KEY，请在 .env 中配置后重试")

        connect_timeout = float(os.getenv("MCP_CONNECT_TIMEOUT_S", "10"))
        http_timeout = float(os.getenv("MCP_HTTP_TIMEOUT_S", "60"))
        headers = {"Authorization": f"Bearer {key}"}
        http_client = httpx.AsyncClient(
            headers=headers,
            timeout=httpx.Timeout(connect=connect_timeout, read=http_timeout, write=10.0, pool=10.0),
        )

        async with http_client:
            async with streamable_http_client(endpoint, http_client=http_client) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await asyncio.wait_for(session.initialize(), timeout=connect_timeout)
                    tools: list[Any] = []
                    cursor: str | None = None
                    while True:
                        listed = await asyncio.wait_for(
                            session.list_tools(cursor=cursor), timeout=connect_timeout
                        )
                        tools.extend(listed.tools)
                        cursor = getattr(listed, "nextCursor", None) or getattr(listed, "next_cursor", None)
                        if not cursor:
                            break
                    yield cls(session, tools)

    def openai_tools(self) -> list[dict[str, Any]]:
        return [_to_openai_tool(tool) for tool in self._raw_tools]

    async def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()

        def elapsed() -> int:
            return int((time.perf_counter() - started) * 1000)

        try:
            res = await self._session.call_tool(tool_name, arguments=args)
        except Exception as exc:
            return _fail(
                f"MCP 调用异常：{type(exc).__name__}: {exc}。下一步：检查数据源状态或稍后重试。",
                _classify_text(str(exc)),
                elapsed(),
            )

        text = _text_from_result(res)
        payload: Any = None
        if text:
            try:
                payload = json.loads(text)
                text = json.dumps(payload, ensure_ascii=False)
            except json.JSONDecodeError:
                payload = None

        if getattr(res, "isError", False):
            detail = text.strip() or "MCP 工具返回错误但未提供详情"
            return _fail(
                f"工具返回错误：{detail}。下一步：根据错误信息修正参数或换工具，不要原样重复调用。",
                _classify_text(detail),
                elapsed(),
            )

        detail = _payload_error(payload)
        if detail:
            return _fail(
                f"工具返回错误：{detail}。下一步：根据错误信息修正参数或换工具，不要原样重复调用。"
                "注意：这是调用问题，不代表数据不存在，不要据此编造结果。",
                _classify_text(detail),
                elapsed(),
            )

        return {
            "ok": True,
            "content": text,
            "error_type": None,
            "latency_ms": elapsed(),
        }
