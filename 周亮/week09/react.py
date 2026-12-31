"""ReAct 主循环（唯一有 while 的地方）"""

import json
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

import llm
from message import Step, Trajectory
from parser import ParsedMessage, parse_message
from tools.protocol import ToolProvider

SYSTEM_PROMPT = """你是一名本地代码库与开发助手，可以使用工具处理真实信息。

今天是 {today}（{weekday}）。用户说「今天」「最近」这类相对时间时，先按本日期理解。

工作原则：
1. 涉及具体数字、时间、环境状态、文件与 git 历史时必须调用工具，不凭记忆回答。
2. 工具失败或查不到时如实说明原因，不编造结果。
3. 不预测、不猜测用户没有提供也无法查到的信息。

当前最多允许 {max_steps} 步工具调用，请优先用最少步骤解决问题。"""

Emit = Callable[[dict], None]


def _noop(_event: dict) -> None:
    pass


def _tool_names(tools: list[dict[str, Any]]) -> list[str]:
    return [tool.get("function", {}).get("name", "") for tool in tools]


def _system_prompt(max_steps: int) -> str:
    now = datetime.now()
    weekdays = "一二三四五六日"
    return SYSTEM_PROMPT.format(
        today=now.strftime("%Y-%m-%d"),
        weekday="星期" + weekdays[now.weekday()],
        max_steps=max_steps,
    )


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _assistant_message(msg: Any, parsed: ParsedMessage) -> dict[str, Any]:
    raw_calls = _field(msg, "tool_calls") or []
    tool_calls = []
    for index, action in enumerate(parsed.actions):
        raw_call = raw_calls[index] if index < len(raw_calls) else None
        raw_args = _field(_field(raw_call, "function"), "arguments", None)
        if not isinstance(raw_args, str):
            raw_args = json.dumps(action.arguments, ensure_ascii=False)
        tool_calls.append({
            "id": action.id,
            "type": "function",
            "function": {"name": action.name, "arguments": raw_args},
        })
    return {"role": "assistant", "content": parsed.thought, "tool_calls": tool_calls}


def _observation(result: dict[str, Any]) -> str:
    return str(result.get("content", "") or "")


def _forced_summary(
    messages: list[dict[str, Any]], step_no: int, max_steps: int
) -> tuple[str, dict[str, int]]:
    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
            "请仅根据上面已经拿到的信息回答用户；"
            "拿不到的部分明确说拿不到，不要编造。不要再请求调用工具。"
        ),
    }]
    try:
        msg, usage = llm.chat(closing, tools=None)
        answer = parse_message(msg).thought.strip()
        if answer:
            return answer, usage
        return f"（已达到最大工具调用步数 {max_steps}，且未能生成回答。）", usage
    except Exception as exc:
        return (
            f"（已达到最大工具调用步数 {max_steps}，"
            f"且收尾回答失败：{type(exc).__name__}）",
            {},
        )


def _find_provider(tool_name: str, providers: list[ToolProvider]) -> ToolProvider | None:
    for provider in providers:
        if any(
            tool.get("function", {}).get("name") == tool_name
            for tool in provider.openai_tools()
        ):
            return provider
    return None


async def run_agent(
    question: str,
    providers: list[ToolProvider],
    *,
    max_steps: int = 8,
    emit: Emit | None = None,
) -> Trajectory:
    """跑一次完整问答：问模型、执行工具、回填观察，直到收尾或步数用尽。"""
    emit = emit or _noop
    traj = Trajectory(question=question, mode="+".join(p.name for p in providers))
    started = time.perf_counter()

    tools: list[dict[str, Any]] = []
    for provider in providers:
        tools.extend(provider.openai_tools())

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _system_prompt(max_steps)},
        {"role": "user", "content": question},
    ]
    emit({
        "type": "start",
        "mode": traj.mode,
        "question": question,
        "tools": _tool_names(tools),
    })

    step_no = 0
    while step_no < max_steps:
        msg, usage = llm.chat(messages, tools=tools)
        parsed = parse_message(msg)
        if not parsed.actions:
            traj.final_answer = parsed.thought.strip()
            traj.total_tokens = usage
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        messages.append(_assistant_message(msg, parsed))
        for action in parsed.actions:
            step_no += 1
            emit({"type": "tool_start", "step": step_no, "tool": action.name,
                  "args": action.arguments})
            if not action.ok:
                result = {
                    "ok": False,
                    "content": action.error or "参数不是合法 JSON",
                    "error_type": action.error_type or "exec_error",
                    "latency_ms": 0,
                }
            else:
                provider = _find_provider(action.name, providers)
                if provider is None:
                    result = {
                        "ok": False,
                        "content": f"未找到工具：{action.name}",
                        "error_type": "exec_error",
                        "latency_ms": 0,
                    }
                else:
                    try:
                        result = await provider.call(action.name, action.arguments)
                    except Exception as exc:
                        result = {
                            "ok": False,
                            "content": f"工具 {action.name} 执行失败：{exc}",
                            "error_type": "exec_error",
                            "latency_ms": 0,
                        }
            step = Step(
                step=step_no,
                thought=parsed.thought.strip(),
                tool=action.name,
                args=action.arguments,
                observation=_observation(result),
                ok=bool(result.get("ok")),
                error_type=result.get("error_type"),
                latency_ms=int(result.get("latency_ms") or 0),
                tokens=usage,
            )
            traj.add(step)
            emit({"type": "step", "step": step.to_dict()})
            messages.append({
                "role": "tool",
                "tool_call_id": action.id,
                "content": _observation(result),
            })

    traj.final_answer, traj.total_tokens = _forced_summary(messages, step_no, max_steps)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj
