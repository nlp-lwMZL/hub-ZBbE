"""
ReAct 主循环（移植课程 harness/react.py，主循环逻辑不动）。

用户的要求是「复用老师代码，提示词换成自己的」——所以这里：
  - run_agent 循环、ToolProvider 协议、_forced_summary 收尾：照搬课程
  - SYSTEM_PROMPT：换成 prompt.py 里自己写的漏洞知识助手版
  - Step 增加 source_type：记录这次观察来自本地库还是 web（知识源路由的审计证据）

结构性结论（课程那句）：Agent 的循环逻辑与工具的接入方式无关。
换 Provider，同一段循环就能驱动进程内函数 / 子进程命令 / 跨进程协议。
"""
from __future__ import annotations

import time
from typing import Callable, Protocol

from . import llm_client
from .prompt import REFUSAL_HINT, SYSTEM_PROMPT
from .trajectory import Step, Trajectory


class ToolProvider(Protocol):
    """工具接入方的契约。循环只认这两个方法。"""

    name: str

    def openai_tools(self) -> list[dict]:
        """返回给模型的工具 schema（OpenAI tools 格式）。"""
        ...

    async def call(self, tool_name: str, args: dict) -> dict:
        """执行一次工具调用，返回 {ok, content, error_type, latency_ms, source_type}。"""
        ...


Emit = Callable[[dict], None]


def _noop(_event: dict) -> None:
    pass


class NoToolProvider:
    """对照组：不给任何工具的基线。

    没有这个数，「接上工具后涨了多少」就无从谈起。
    """

    name = "no_tools"

    def openai_tools(self) -> list[dict]:
        return []

    async def call(self, tool_name: str, args: dict) -> dict:
        return {"ok": False, "content": "当前没有可用工具",
                "error_type": "exec_error", "latency_ms": 0, "source_type": ""}


async def run_agent(
    question: str,
    provider: ToolProvider,
    *,
    max_steps: int = 8,
    emit: Emit | None = None,
) -> Trajectory:
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()

    from datetime import datetime
    now = datetime.now()
    weekdays = "一二三四五六日"

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(
            max_steps=max_steps,
            today=now.strftime("%Y-%m-%d"),
            weekday="星期" + weekdays[now.weekday()],
        )},
        {"role": "user", "content": question},
    ]
    tools = provider.openai_tools()

    emit({"type": "start", "mode": provider.name, "question": question,
          "tools": [t.get("function", {}).get("name", t.get("name")) for t in tools]})

    step_no = 0
    while step_no < max_steps:
        msg, usage = llm_client.chat(messages, tools=tools)
        tool_calls = getattr(msg, "tool_calls", None)

        if not tool_calls:
            traj.final_answer = (msg.content or "").strip()
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = usage
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        # 一条 assistant 消息可能带多个工具调用：先整体回填一次，
        # 再逐条追加 tool 结果；否则消息序列不合法，下一次请求会 400。
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ],
        })

        for tc in tool_calls:
            step_no += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"

            import json
            try:
                args = json.loads(raw_args)
                parse_err = ""
            except json.JSONDecodeError as e:
                args = {}
                parse_err = f"参数不是合法 JSON：{e}"

            emit({"type": "tool_start", "step": step_no, "tool": name,
                  "args": args, "raw_args": raw_args})

            if parse_err:
                res = {"ok": False, "content": parse_err, "error_type": "bad_args",
                       "latency_ms": 0, "source_type": ""}
            else:
                res = await provider.call(name, args)

            step = Step(
                step=step_no,
                thought=(msg.content or "").strip(),
                tool=name,
                args=args,
                observation=res.get("content", ""),
                ok=bool(res.get("ok")),
                error_type=res.get("error_type"),
                latency_ms=int(res.get("latency_ms") or 0),
                tokens=usage,
                source_type=res.get("source_type", ""),
            )
            traj.add(step)
            emit({"type": "step", "step": step.to_dict()})

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": res.get("content", ""),
            })

        if step_no >= max_steps:
            break

    # 步数用尽：不给收尾机会就白跑了。
    traj.final_answer = _forced_summary(messages, provider, step_no, max_steps)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _forced_summary(messages: list[dict], provider, step_no: int, max_steps: int) -> str:
    closing = messages + [{
        "role": "user",
        "content": REFUSAL_HINT + f"（已用 {step_no}/{max_steps} 步）",
    }]
    try:
        msg, _usage = llm_client.chat(closing, tools=None)
        text = (msg.content or "").strip()
        if text:
            return text
    except Exception as e:
        return f"（达到最大步数 {max_steps}，收尾失败：{type(e).__name__}）"
    return f"（达到最大步数 {max_steps}，未能生成回答。）"
