"""
Function Call 模式（联网版）：把 schema 交给模型，把 tool_call 转成一次 HTTP 调用。

与 `code/modes/function_call/runner.py` 结构相同，只是 Provider 换成注册表里的联网工具。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness.react import Emit, NoToolProvider, run_agent  # noqa: E402
from tools import registry  # noqa: E402


class WebRagProvider:
    name = "web_rag"

    def openai_tools(self) -> list[dict]:
        return registry.get_python_schema()

    async def call(self, tool_name: str, args: dict) -> dict:
        return registry.dispatch(tool_name, args)


class BaselineProvider(NoToolProvider):
    """不接任何工具的对照：同一个模型、同一个问题，看它凭记忆会编出什么。"""
    name = "no_search"


async def run(question: str, emit: Emit | None = None, max_steps: int = 6,
              provider=None):
    return await run_agent(question, provider or WebRagProvider(),
                           max_steps=max_steps, emit=emit)
