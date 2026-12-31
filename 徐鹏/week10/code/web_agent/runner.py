"""
联网搜索 Agent 的 Provider 与运行入口。

基于本项目的 ReAct 主循环（harness/react.py）：
  - 模型 → tool_calls → 执行工具 → 回填观察 → 再问模型
本模块只提供工具 schema 与联网助手的系统提示词（日期、工具路由、引用与失败原则）。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.react import Emit, run_agent  # noqa: E402
from web_agent import registry  # noqa: E402

WEB_SYSTEM_PROMPT = """你是一名具备联网能力的智能助手，可以调用外部工具获取真实、最新的信息。

今天是 {today}（{weekday}）。用户说「今天」「最近」「今年」「最新」这类相对时间时，
必须先按上面的日期换算成具体日期/时间范围，再搜索或查询。

工作原则：
1. 凡是会随时间变化或你不确定的信息（新闻、发布、价格、政策、赛事、人物近况等），
   必须调用 web_search 获取，绝不凭训练数据或记忆回答。
2. web_search 只返回标题和摘要。摘要不足以回答细节、或需要核对原文/具体数字时，
   再对结果里的 URL 调用 fetch_webpage 读取正文。
3. 用户问某个城市的实时天气或预报时，直接用 get_weather，不要用 web_search。
4. 任何算术、百分比、增长率、单位换算，一律调用 calculate，不要心算。
5. 复杂问题先拆成子问题：先搜什么、再查什么；简单问题一步解决，不要为调用而调用。
6. 需要多个信息才能回答时，分步调用工具，每一步只做一件事；能并行一次查到的可同时发起多个调用。
7. 工具返回失败或查不到时，如实告诉用户「查不到」以及原因，不要编造；
   同一个调用失败一次后，换更短的关键词、换工具或换参数，不要原样重试。
8. 回答时给出信息来源（网页标题/URL、数据时间点），把「工具查到的事实」和「你的推断」分开表述。
9. 当前最多允许 {max_steps} 步工具调用，优先用最少步骤解决问题。"""


class WebToolProvider:
    """把 web_agent 的工具集接入通用 ReAct 循环。"""

    name = "web_agent"

    def openai_tools(self) -> list[dict]:
        return registry.get_python_schema()

    async def call(self, tool_name: str, args: dict) -> dict:
        return registry.dispatch(tool_name, args)

    def system_prompt(self) -> str:
        return WEB_SYSTEM_PROMPT


async def run(question: str, emit: Emit | None = None, max_steps: int = 8):
    provider = WebToolProvider()
    return await run_agent(question, provider, max_steps=max_steps, emit=emit,
                           system_prompt=provider.system_prompt())
