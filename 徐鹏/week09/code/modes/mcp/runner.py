"""
MCP 模式的 Agent：连上 server → list_tools 自动发现 → 与另两种模式共用同一个 ReAct 循环。

三种模式里只有这一步是异步的（MCP 的 stdio 客户端本身是 async 的），
所以入口是对外暴露 `run`（同步）与 `run_async`（异步）两个版本，
前端和命令行都用同步那个即可。
"""

import asyncio
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SERVER = PROJECT_ROOT / "modes" / "mcp" / "server.py"

sys.path.insert(0, str(PROJECT_ROOT))

from harness.react import Emit, run_agent  # noqa: E402

# MCP 返回的文本里若带失败标记，用它还原 error_type
_ETYPE_RE = re.compile(r"\[(exec_error|empty|timeout)\]")


def _mcp_tools_to_openai(mcp_tools) -> list[dict]:
    """
    把 MCP 的 Tool 描述转成 OpenAI 的 tools 格式。

    这一段正是「协议标准化」的价值所在：两边字段几乎一一对应，
    因为 MCP 的 inputSchema 本来就是 JSON Schema，和 function calling 同源。
    """
    out = []
    for t in mcp_tools:
        # mcp 1.x 字段名是 inputSchema，2.x 改成了 input_schema，两个都兼容。
        schema = getattr(t, "inputSchema", None) or getattr(t, "input_schema", None)
        out.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": schema or {"type": "object", "properties": {}},
            },
        })
    return out


class McpProvider:
    name = "mcp"

    def __init__(self, session, tools: list[dict]):
        self._session = session
        self._tools = tools

    def openai_tools(self) -> list[dict]:
        return self._tools

    async def call(self, tool_name: str, args: dict) -> dict:
        # 这里必须自己掐表：MCP 的响应体里没有耗时字段，而不测耗时就没法做
        # 「三种接法延迟对比」（进程内 < 子进程 < 跨进程协议）这个教学点。
        import time as _time
        t0 = _time.perf_counter()

        def _elapsed() -> int:
            return int((_time.perf_counter() - t0) * 1000)

        try:
            res = await self._session.call_tool(tool_name, args)
        except Exception as e:  # 协议层异常：server 崩了、进程被杀了
            return {"ok": False, "content": f"MCP 调用异常：{type(e).__name__}: {e}",
                    "error_type": "exec_error", "latency_ms": _elapsed()}

        text = ""
        for block in getattr(res, "content", []) or []:
            if getattr(block, "type", "") == "text":
                text += block.text

        # 优先按 server 约定的 JSON 解析回来，拿回 ok / error_type
        try:
            payload = json.loads(text)
            if isinstance(payload, dict) and "content" in payload:
                return {
                    "ok": bool(payload.get("ok")),
                    "content": payload.get("content", ""),
                    "error_type": payload.get("error_type"),
                    "latency_ms": _elapsed(),
                }
        except (json.JSONDecodeError, TypeError):
            pass

        # 退回纯文本：能看出失败标记就还原，看不出就按成功处理。
        # mcp 1.x 字段是 isError，2.x 模型属性是 is_error，两者都兼容。
        match = _ETYPE_RE.search(text)
        is_error = bool(getattr(res, "isError", False) or getattr(res, "is_error", False))
        if is_error or match:
            return {"ok": False, "content": text,
                    "error_type": match.group(1) if match else "exec_error",
                    "latency_ms": _elapsed()}

        return {"ok": True, "content": text, "error_type": None, "latency_ms": _elapsed()}


async def run_async(question: str, emit: Emit | None = None, max_steps: int = 8):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    # 显式把父进程环境整体传下去。
    # stdio_client 在 env=None 时用的是 `get_default_environment()`——一个过滤后的
    # 安全子集。当前工具不需要额外环境变量，但保留完整环境可以避免以后接入
    # 依赖环境变量的工具时踩坑。
    import os as _os
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
        env=dict(_os.environ),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            tools = _mcp_tools_to_openai(listed.tools)
            provider = McpProvider(session, tools)
            return await run_agent(question, provider, max_steps=max_steps, emit=emit)


def run(question: str, emit: Emit | None = None, max_steps: int = 8):
    """同步入口：给命令行与 FastAPI 用。"""
    return asyncio.run(run_async(question, emit=emit, max_steps=max_steps))
