"""按接入模式装配 Provider，并统一套上工具网关。

三种模式共用同一个 ReAct 循环：
  function_call  进程内函数，直接 REST 调用 test-agent，额外提供记忆/会话/recall_result 工具
  cli            模型拼命令字符串，子进程执行白名单子命令
  mcp            通过 streamable-http 连 test-mcp，自动发现工具

网关负责目录过滤、参数校验、超时、截断与审计；harness 只认 ToolProvider。
run_with_mode 额外负责记忆系统：打开 MemoryStore、召回长期记忆注入 system、
绑定写入来源与待外置句柄 Store、把本轮消息落盘到 messages 表。
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator, Iterable

from ..harness.context import STRATEGIES, ContextManager, ResultStore, TokenCounter
from ..harness.react import Emit, Trajectory, run_agent
from ..memory.read import recall
from ..memory.store import MemoryStore
from ..skills import registry as skill_registry
from ..tools import catalog, memory_tools, recall_tools
from ..tools.gateway import ToolGateway
from .cli import RUN_CLI_SPEC, CliProvider
from .function_call import FunctionCallProvider
from .mcp import McpProvider
from .subagent import SubagentProvider

MODES = ("function_call", "cli", "mcp")


@asynccontextmanager
async def open_provider(
    mode: str = "mcp",
    *,
    allowed_tools: Iterable[str] | None = None,
) -> AsyncIterator[ToolGateway]:
    """打开指定模式的网关化 Provider；退出上下文时自动释放连接/进程资源。"""
    if mode == "function_call":
        async with FunctionCallProvider.open() as raw:
            names = list(allowed_tools) if allowed_tools is not None else [
                spec.name for spec in catalog.all_specs() if spec.name != "run_subagent"
            ]
            yield ToolGateway(raw, allowed_tools=names)
        return

    if mode == "cli":
        names = list(allowed_tools) if allowed_tools is not None else ["run_cli"]
        if names != ["run_cli"]:
            raise ValueError("cli 模式只暴露 run_cli，不能指定其他工具子集")
        cli_timeout = float(os.getenv("CLI_TIMEOUT_S", "25"))
        gateway_timeout = max(float(os.getenv("TOOL_TIMEOUT_S", "30")), cli_timeout + 5)
        yield ToolGateway(
            CliProvider(timeout_s=cli_timeout),
            allowed_tools=["run_cli"],
            extra_specs=[RUN_CLI_SPEC],
            timeout_s=gateway_timeout,
        )
        return

    if mode == "mcp":
        async with McpProvider.connect() as raw:
            available = {
                (t.get("function") or {}).get("name")
                for t in raw.openai_tools()
            }
            if allowed_tools is None:
                names = [spec.name for spec in catalog.all_specs() if spec.name in available]
            else:
                names = [
                    name for name in allowed_tools
                    if name in available and name in catalog.CATALOG
                ]
            yield ToolGateway(raw, allowed_tools=names)
        return

    raise ValueError(f"未知接入模式：{mode}；可选：{', '.join(MODES)}")


def _resolve_strategy(mode: str, allowed_tools: list[str] | None, strategy: str | None) -> str:
    chosen = (strategy or os.getenv("AGENT_LAB_CONTEXT_STRATEGY", "none")).strip() or "none"
    if chosen not in STRATEGIES:
        raise ValueError(f"未知上下文策略 {chosen}，可选 {STRATEGIES}")
    if chosen == "externalize":
        # 句柄存在进程内存里，只有 function_call 模式且开放了 recall_result 才取得回
        can_recall = mode == "function_call" and (
            allowed_tools is None or "recall_result" in allowed_tools
        )
        if not can_recall:
            chosen = "truncate"
    return chosen


def _persist_messages(store: MemoryStore, session_id: int, msgs: list[dict],
                      counter: TokenCounter) -> None:
    """把本轮真实发生的消息写入 messages 表（跳过 system），供 session_search 检索。"""
    tool_names: dict[str, str] = {}
    for m in msgs:
        role = m.get("role") or ""
        if role == "system":
            continue
        content = m.get("content") or ""
        tokens = counter.count(content)
        if role == "assistant":
            tcs = m.get("tool_calls") or []
            for tc in tcs:
                tid = tc.get("id") or ""
                if tid:
                    tool_names[tid] = (tc.get("function") or {}).get("name") or ""
            store.add_message(
                session_id, "assistant", content, tokens=tokens,
                tool_calls=json.dumps(tcs, ensure_ascii=False) if tcs else "",
            )
        elif role == "tool":
            tname = tool_names.get(m.get("tool_call_id") or "", "")
            store.add_message(session_id, "tool", content, tokens=tokens, tool_name=tname)
        else:
            store.add_message(session_id, role, content, tokens=tokens)


def _env_switch(name: str, default: str = "1") -> bool:
    return (os.getenv(name, default) or default).strip().lower() not in ("0", "false", "off", "no")


def _skills_block(question: str) -> str:
    """渐进式披露：索引常驻；命中触发词的技能再把正文拼在后面。

    AGENT_LAB_SKILLS=0 关闭索引注入；AGENT_LAB_SKILLS_BODY=0 只留索引、不自动展开正文。
    """
    if not _env_switch("AGENT_LAB_SKILLS"):
        return ""
    index = skill_registry.index_block()
    if not index or not _env_switch("AGENT_LAB_SKILLS_BODY"):
        return index
    hits = skill_registry.match(question)
    if not hits:
        return index
    bodies = [f"【技能正文：{n}】\n{skill_registry.load(n)}" for n in hits]
    return index + "\n\n" + "\n\n".join(bodies)


def _subagent_enabled(mode: str, allowed: list[str] | None) -> bool:
    """cli 模式只有 run_cli，不提供子代理；显式工具子集未含 run_subagent 时也不加。"""
    if mode == "cli" or not _env_switch("AGENT_LAB_SUBAGENT"):
        return False
    if allowed is not None and "run_subagent" not in allowed:
        return False
    return True


async def run_with_mode(
    question: str,
    mode: str = "mcp",
    *,
    emit: Emit | None = None,
    max_steps: int | None = None,
    allowed_tools: Iterable[str] | None = None,
    history: list[dict] | None = None,
    model: str | None = None,
    session_id: int | None = None,
    strategy: str | None = None,
) -> Trajectory:
    """跑一次完整问答（供命令行与 worker 复用），并接上长期记忆与上下文管理。"""
    allowed = list(allowed_tools) if allowed_tools is not None else None
    chosen = _resolve_strategy(mode, allowed, strategy)
    budget = int(os.getenv("AGENT_LAB_CONTEXT_BUDGET", "64000"))
    memory_budget = int(os.getenv("AGENT_LAB_MEMORY_BUDGET", "800"))

    store = MemoryStore()
    sid = session_id if session_id is not None else store.new_session(title=question[:30])
    msg_index = len(store.get_messages(sid)) + 1

    results = ResultStore()
    cm = ContextManager(budget=budget, strategy=chosen, results=results)
    _, memory_block = recall(store, question, budget=memory_budget, counter=cm.counter)
    skills_index = _skills_block(question)

    tokens = memory_tools.bind_memory(store, session_id=sid, msg_index=msg_index)
    result_token = recall_tools.bind_results(results)
    # 追踪主循环当前步号：子代理事件要挂在触发它的父步骤下
    step_ref = {"n": 0}
    tracked_emit: Emit | None = None
    if emit is not None:
        def tracked_emit(event: dict) -> None:
            if event.get("type") == "tool_start":
                step_ref["n"] = int(event.get("step") or 0)
            emit(event)

    traj: Trajectory | None = None
    try:
        async with open_provider(mode, allowed_tools=allowed) as provider:
            if _subagent_enabled(mode, allowed):
                provider = SubagentProvider(
                    provider,
                    emit=tracked_emit,
                    parent_step=lambda: step_ref["n"],
                )
            traj = await run_agent(
                question,
                provider,
                max_steps=max_steps,
                emit=tracked_emit,
                history=history,
                model=model,
                context=cm,
                memory_block=memory_block,
                skills_index=skills_index,
            )
        traj.memory_session_id = sid
        _persist_messages(store, sid, traj.turn_messages, cm.counter)
        return traj
    except BaseException as exc:
        # 模型失败前真实发生过的调用与返回也要落盘，下一轮 session_search 才查得到
        partial = getattr(exc, "partial_trajectory", None)
        if partial is not None:
            partial.memory_session_id = sid
            if partial.turn_messages:
                _persist_messages(store, sid, partial.turn_messages, cm.counter)
        raise
    finally:
        recall_tools.unbind_results(result_token)
        memory_tools.unbind_memory(tokens)
