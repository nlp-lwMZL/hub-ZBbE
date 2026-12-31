"""
ReAct 主循环。

循环负责「问模型 → 解析动作 → 执行 → 回填观察 → 再问」；
Provider 负责「工具怎么暴露给模型」和「一次调用怎么执行」。
更换 Provider 即可接入不同的工具集，循环逻辑本身不变。
"""

from __future__ import annotations

import json
import time
from typing import Callable, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory

SYSTEM_PROMPT = """你是一名智能助手，可以使用工具获取真实信息。

今天是 {today}（{weekday}）。用户提到「最近」「上个月」「今年」这类相对时间时，
先按当前日期换算成具体日期，再调用工具。

工作原则：
1. 需要外部信息或实时数据时调用工具，不凭记忆或推测回答。
2. 工具返回失败时，如实告诉用户「查不到」以及原因，不要编造结果。
3. 需要多个信息才能回答时，分步调用工具，每一步只做一件事。
4. 同一个调用连续失败两次就停下来，换参数或换工具，不要原样重试。
5. 回答时说明信息来源与时间点。

当前最多允许 {max_steps} 步工具调用。"""


class ToolProvider(Protocol):
    """工具接入方的契约，循环只认这两个方法。"""

    name: str

    def openai_tools(self) -> list[dict]:
        """返回给模型的工具 schema（OpenAI tools 格式）。"""
        ...

    async def call(self, tool_name: str, args: dict) -> dict:
        """执行一次工具调用，返回 {ok, content, error_type, latency_ms}。"""
        ...


Emit = Callable[[dict], None]


def _noop(_event: dict) -> None:
    pass


class NoToolProvider:
    """不提供任何工具的基线实现。"""

    name = "no_tools"

    def openai_tools(self) -> list[dict]:
        return []

    async def call(self, tool_name: str, args: dict) -> dict:
        return {"ok": False, "content": "当前没有可用工具", "error_type": "exec_error", "latency_ms": 0}


async def run_agent(
    question: str,
    provider: ToolProvider,
    *,
    max_steps: int = 8,
    emit: Emit | None = None,
    system_prompt: str | None = None,
) -> Trajectory:
    """跑一次完整的 Agent 问答。

    emit 是事件回调：每完成一步推一次事件（start / tool_start / step / final）。
    system_prompt 不传时使用默认提示词。
    """
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()

    from datetime import datetime
    now = datetime.now()
    weekdays = "一二三四五六日"
    system_content = (system_prompt or SYSTEM_PROMPT).format(
        max_steps=max_steps,
        today=now.strftime("%Y-%m-%d"),
        weekday="星期" + weekdays[now.weekday()],
    )

    messages: list[dict] = [
        {"role": "system", "content": system_content},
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
            # 没有工具调用 = 模型认为可以收尾了
            traj.final_answer = (msg.content or "").strip()
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = usage
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        # 一条 assistant 消息里可能带多个工具调用，必须先整体回填，
        # 再逐条追加 tool 结果，否则消息序列不合法。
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

            try:
                args = json.loads(raw_args)
                parse_err = ""
            except json.JSONDecodeError as e:
                args = {}
                parse_err = f"参数不是合法 JSON：{e}"

            emit({"type": "tool_start", "step": step_no, "tool": name,
                  "args": args, "raw_args": raw_args})

            if parse_err:
                res = {"ok": False, "content": parse_err, "error_type": "exec_error", "latency_ms": 0}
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

    # 步数耗尽后再给模型一次不带工具的收尾机会，整理已查到的信息
    traj.final_answer = _forced_summary(messages, step_no, max_steps)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _forced_summary(messages: list[dict], step_no: int, max_steps: int) -> str:
    """步数耗尽后的收尾调用：不带工具，只总结已有观察。"""
    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
            "请仅根据上面已经拿到的信息回答用户；"
            "拿不到的部分明确说拿不到，不要编造。不要再请求调用工具。"
        ),
    }]
    try:
        msg, _usage = llm_client.chat(closing, tools=None)
        text = (msg.content or "").strip()
        if text:
            return text
    except Exception as e:
        return f"（已达到最大工具调用步数 {max_steps}，且收尾回答失败：{type(e).__name__}）"
    return f"（已达到最大工具调用步数 {max_steps}，且未能生成回答。）"
