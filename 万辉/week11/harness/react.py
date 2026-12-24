"""
ReAct 主循环。

三种接入方式（Function Call / CLI / MCP）共用这一个循环，差别只在 ToolProvider：
  - 循环负责「问模型 → 解析动作 → 执行 → 回填观察 → 再问」；
  - Provider 负责「工具怎么暴露给模型」和「一次调用怎么执行」。

这是本讲的结构性结论：**Agent 的循环逻辑与工具的接入方式无关**。
只要换 Provider，同一段循环代码就能驱动进程内函数、子进程命令、跨进程协议。

这个循环多了一层：它不再自己拼 messages，而是每轮向 ContextManager 要一份
「这一轮该放什么」。这样压缩、记忆注入、技能加载都落在一个地方，循环本身不变。
"""

import json
import time
from datetime import datetime
from typing import Callable, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory
from harness.context import ContextManager, Turn

SYSTEM_PROMPT = """你是一名投研分析助手，可以使用工具查询年报数据、控股关系与历史记录。

今天是 {today}（{weekday}）。用户说「最近」「上个月」「今年」这类相对时间时，
必须先按上面的日期换算成具体日期，再传给工具——你无法从训练数据里知道今天是几号。

工作原则：
1. 涉及具体数字（营业收入、净利润、关联交易金额等）时，必须调用工具从年报里取，绝不凭记忆或推测回答。
2. 工具返回失败时，如实告诉用户「查不到」以及原因，不要编造一个看起来合理的数字。
3. 需要多个信息才能回答时，分步调用工具，每一步只做一件事。
4. 同一个调用连续失败两次就停下来，换参数或换工具，不要原样重试。
5. 回答时写明数据来源（公司、年份、页码）。
6. 不做投资建议、不预测涨跌；用户问到时直接说明这超出你的能力边界。
7. 工具结果有时会被替换成一行句柄（形如「[已外置 r007] …」），它只保留了内容的开头。
   需要完整内容时调用 recall_result 取回；不要根据句柄的开头去猜后面的内容。

当前最多允许 {max_steps} 步工具调用，请优先用最少步骤解决问题。"""


class ToolProvider(Protocol):
    """工具接入方的契约。三种模式各自实现，循环只认这两个方法。"""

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


def default_system_prompt(max_steps: int = 8) -> str:
    now = datetime.now()
    weekdays = "一二三四五六日"
    return SYSTEM_PROMPT.format(
        max_steps=max_steps,
        today=now.strftime("%Y-%m-%d"),
        weekday="星期" + weekdays[now.weekday()],
    )


async def run_agent(
    question: str,
    provider: ToolProvider,
    *,
    max_steps: int = 8,
    emit: Emit | None = None,
    history: list[Turn] | None = None,
    context: ContextManager | None = None,
    memory_block: str = "",
    skills_index: str = "",
    system_prompt: str | None = None,
) -> Trajectory:
    """
    跑一次完整的 Agent 问答。

    emit 是给前端的回调：每完成一步就推一次事件，而不是等整个轨迹跑完才一次性返回。
    现场演示时「看着它一步步想」和「最后蹦出一个 JSON」是完全不同的观感。

    后四个参数都是可选的（不传就是不压缩、不带记忆与技能的最简循环）：
      history    之前几轮的消息（跨会话记忆演示时由调用方传入）
      context    上下文管理器（预算、压缩策略）；不传就用 64k + 不压缩
      memory_block / skills_index  由 memory.read 与 skills.registry 生成的注入块
    """
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()

    cm = context or ContextManager(budget=64_000)
    system_text = system_prompt or default_system_prompt(max_steps)
    tools = provider.openai_tools()

    turns: list[Turn] = list(history or [])
    turns.append(Turn(role="user", content=question))

    emit({"type": "start", "mode": provider.name, "question": question,
          "tools": [t.get("function", {}).get("name", t.get("name")) for t in tools],
          "budget": cm.budget, "strategy": cm.strategy})

    step_no = 0
    round_no = 0
    compacted_once = False

    while step_no < max_steps:
        # 每轮重新组装：历史可能被压缩、记忆块可能随问题变化。
        # 「拼 messages」这件事只有 ContextManager 一处实现，循环不重复造。
        messages, ledger = cm.build(
            system=system_text, tools=tools,
            skills_index=skills_index, memory_block=memory_block, history=turns,
        )
        round_no += 1
        traj.context_rounds.append(ledger.to_dict())
        traj.ledger = ledger.to_dict()
        # window 是「这一轮真正发出去的消息」逐条快照：界面上按条画窗口，
        # ledger 只记五块的合计，两者一起才能回答「这么多 token 花在哪几条上」。
        emit({"type": "context", "round": round_no, "ledger": ledger.to_dict(),
              "window": cm.explain(messages)})

        # 压缩只在第一次发生时单独播一条事件：前端要弹一张「压缩卡」，
        # 每轮都弹会把界面刷满，反而看不到是哪一步开始不对劲。
        if ledger.compacted and not compacted_once:
            compacted_once = True
            emit({"type": "compaction", "actions": ledger.actions})

        try:
            msg, usage = llm_client.chat(messages, tools=tools)
        except Exception as e:
            # 模型调用失败时，把到目前为止的消息挂在异常上：
            # 调用方可以先把这些写进会话记录（它们是真实发生过的调用与返回），再报告失败。
            e.partial_turns = turns
            raise

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            # 没有工具调用 = 模型认为可以收尾了
            traj.final_answer = (msg.content or "").strip()
            # 最终回答也要进历史：下一轮组装时，模型才看得到「上一轮自己答了什么」。
            # 不进的话历史会停在最后一次工具返回——模型容易把上一题重新答一遍，
            # 压缩时也无从知道哪些内容已经用过了。空回答不进，空消息会被接口拒绝。
            if traj.final_answer:
                turns.append(Turn(role="assistant", content=traj.final_answer))
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = usage
            traj.turns = _dump_turns(turns)
            traj.raw_turns = turns          # 续接会话要用带 tool_call_id 的原消息
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        # 一条 assistant 消息里可能带多个工具调用，必须先把它整体回填一次，
        # 再逐条追加 tool 结果；否则消息序列不合法，下一次请求会 400。
        turns.append(Turn(
            role="assistant",
            content=msg.content or "",
            tool_calls=[
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ],
        ))

        for tc in tool_calls:
            step_no += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"

            # 参数解析失败本身就是一种「参数幻觉」：模型偶尔会输出不合法 JSON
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

            # 工具结果单独标 kind：压缩时它适合外置，用户原话不适合。
            turns.append(Turn(
                role="tool",
                content=res.get("content", ""),
                kind="tool_result",
                tool_name=name,
                tool_call_id=tc.id,
            ))

        if step_no >= max_steps:
            break

    # 步数用尽：不给模型收尾的机会就白跑了。
    # 实测（compare 两家公司那种题）模型会把步数全花在查数据上，然后被直接掐断，
    # 输出一句「已达到最大步数」，等于这一题完全作废。
    # 正确做法是再给它一次「只准说话、不准调工具」的机会，把已经查到的整理成答案。
    messages, _ = cm.build(system=system_text, tools=tools, skills_index=skills_index,
                           memory_block=memory_block, history=turns)
    traj.final_answer = _forced_summary(messages, provider, step_no, max_steps)
    if traj.final_answer:
        turns.append(Turn(role="assistant", content=traj.final_answer))
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    traj.turns = _dump_turns(turns)
    traj.raw_turns = turns
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _dump_turns(turns: list[Turn]) -> list[dict]:
    """把消息序列压成可存盘的形状（去掉 tool_calls 的 id 等一次性字段）。"""
    return [{
        "role": t.role,
        "content": t.content,
        "kind": t.kind,
        "tool_name": t.tool_name,
    } for t in turns]


def _forced_summary(messages: list[dict], provider, step_no: int, max_steps: int) -> str:
    """步数耗尽后的收尾调用：不带工具，只让它总结已有观察。"""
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
