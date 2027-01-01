import json
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import timedelta
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .tools.registry import Registry


def _adapter(session: ClientSession, name: str):
    """为每个远程工具单独绑定会话和原始名称，避免循环结束后所有调用都指向最后一个工具。"""

    async def invoke(**args):
        """将关键字参数发给绑定的 MCP 工具，并把响应序列化为 JSON 字符串。"""
        response = await session.call_tool(name, arguments=args)
        return response.model_dump_json(exclude_none=True)

    return invoke


@asynccontextmanager
async def connect_servers(registry: Registry, path: Path):
    """按配置启动 stdio 服务并分页注册工具，退出上下文时释放连接。配置文件不存在时跳过接入。"""
    # stdio 进程与会话必须存活至 Agent 完成，退出时按相反顺序关闭。
    async with AsyncExitStack() as stack:
        if path.exists():
            servers = json.loads(path.read_text(encoding="utf-8"))["mcpServers"]
            for alias, config in servers.items():
                params = StdioServerParameters(**config)
                reader, writer = await stack.enter_async_context(stdio_client(params))
                session = await stack.enter_async_context(
                    ClientSession(
                        reader, writer, read_timeout_seconds=timedelta(seconds=30)
                    )
                )
                await session.initialize()
                cursor = None
                while True:
                    page = await session.list_tools(cursor=cursor)
                    for tool in page.tools:
                        registry.add(
                            f"mcp_{alias}_{tool.name}",
                            tool.description or tool.name,
                            tool.inputSchema,
                            _adapter(session, tool.name),
                        )
                    cursor = page.nextCursor
                    if not cursor:
                        break
        yield
