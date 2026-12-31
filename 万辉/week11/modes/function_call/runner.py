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
        # 必须返回完整的 OpenAI function-calling schema（{type, function:{...}}），
        # 不能返回前端用的精简视图 get_specs()——那缺 function 外层，服务端会报
        # "body.tools.0.function: Field required"。
        # 清单里的工具全部暴露；每个描述都写明了「什么时候别用它」，帮模型选对。
        return registry.get_python_schema()

    async def call(self, tool_name: str, args: dict) -> dict:
        return registry.dispatch(tool_name, args)


async def run(question: str, emit: Emit | None = None, max_steps: int = 8,
              history=None, context=None, memory_block: str = "", skills_index: str = ""):
    """history / context / memory_block / skills_index 都是可选的新参数：
    不传时不压缩、也不带记忆与技能。"""
    return await run_agent(question, FunctionCallProvider(), max_steps=max_steps, emit=emit,
                           history=history, context=context,
                           memory_block=memory_block, skills_index=skills_index)
