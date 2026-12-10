"""
Function Call 模式：把工具 schema 直接交给模型，由模型返回结构化的 tool_calls。

这是三种方式里最短路径：模型 → 进程内函数，没有子进程、没有协议层。
优点是快且参数结构化；缺点是「工具清单」必须写进每次请求，工具一多就吃上下文。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from harness.react import Emit, run_agent  # noqa: E402
from tools import registry  # noqa: E402


class FunctionCallProvider:
    name = "function_call"

    def openai_tools(self) -> list[dict]:
        # 全部工具都暴露。课上可以做对照：只用 3 个工具时它会不会更容易选错。
        return registry.get_specs()

    async def call(self, tool_name: str, args: dict) -> dict:
        return registry.dispatch(tool_name, args)


async def run(question: str, emit: Emit | None = None, max_steps: int = 8):
    return await run_agent(question, FunctionCallProvider(), max_steps=max_steps, emit=emit)
