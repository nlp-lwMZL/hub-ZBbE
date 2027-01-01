import argparse
import asyncio
from pathlib import Path

from .cli import display, interact
from .config import Settings
from .loop import run_agent
from .mcp_client import connect_servers
from .memory import Memory
from .model import ChatModel
from .runtime import build_registry


async def main():
    """读取启动参数，在模型客户端和 MCP 会话存活期间执行单次提问或交互对话。"""
    parser = argparse.ArgumentParser(description="带工具调用的 Python Agent")
    parser.add_argument(
        "question", nargs="?", help="指定问题时单次运行，省略时进入多轮对话"
    )
    args = parser.parse_args()
    settings = Settings.load()
    registry = build_registry(
        settings.enable_bash, deepseek_api_key=settings.deepseek_api_key
    )
    model = ChatModel(settings)
    async with model.client, connect_servers(registry, Path("mcp.json")):
        if args.question is None:
            await interact(model, registry, settings.max_rounds)
        else:
            display(f"模型 {model.model} · 问题 {args.question}")
            await run_agent(
                args.question,
                model,
                registry,
                settings.max_rounds,
                memory=Memory(),
                trace=display,
            )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as exc:  # noqa: BLE001 - 命令行统一显示错误
        while isinstance(exc, BaseExceptionGroup):
            exc = exc.exceptions[0]
        raise SystemExit(f"{type(exc).__name__} {exc}")
