"""工具式子代理：把 run_subagent 做成主循环可调用的普通工具。

主代理在 ReAct 循环里调用 run_subagent(task, tools?) 时，这里复用底层 provider
起一轮隔离的子 ReAct：新的 ContextManager 与空历史、不注入主对话的技能/记忆，
只开放受控工具子集（永远不含 run_subagent，禁止递归），跑完只把最终结论作为
工具结果回填给主代理。

子代理的过程事件统一加 subagent_ 前缀并携带 agent_id / parent_step 进入主事件流：
服务端只把 step/summary 等主事件计入 run 统计，前端据此在父步骤下嵌套展示。
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any, Callable

from pydantic import ValidationError

from ..harness.context import ContextManager
from ..harness.react import Emit, run_agent, subagent_system_prompt
from ..tools import catalog
from ..tools.gateway import ToolGateway
from ..tools.messages import fail_block, ok_block, param_block

log = logging.getLogger(__name__)

# 子代理默认不开放：递归、写长期记忆、取回主对话的外置句柄（子代理没有句柄上下文）
_EXCLUDED_FROM_SUBAGENT = frozenset({"run_subagent", "memory_write", "recall_result"})

_STEP_FIELDS = (
    "step", "thought", "tool", "args", "observation", "ok", "error_type",
    "latency_ms", "tokens_in", "tokens_out", "artifact_id",
)


def _tool_name(schema: dict[str, Any]) -> str:
    return (schema.get("function") or {}).get("name") or schema.get("name") or ""


class SubagentProvider:
    """ToolProvider 装饰器：向主代理暴露 run_subagent，执行时起一轮隔离子 ReAct。"""

    def __init__(
        self,
        inner: Any,
        *,
        emit: Emit | None = None,
        parent_step: Callable[[], int] | None = None,
        budget: int | None = None,
        max_steps: int | None = None,
        timeout_s: float | None = None,
    ):
        self.inner = inner
        self.name = getattr(inner, "name", "tools")
        self._emit = emit or (lambda _event: None)
        self._parent_step = parent_step or (lambda: 0)
        self.budget = budget if budget is not None else int(
            os.getenv("AGENT_LAB_SUBAGENT_BUDGET", "32000")
        )
        self.max_steps = max_steps if max_steps is not None else int(
            os.getenv("AGENT_LAB_SUBAGENT_MAX_STEPS", "5")
        )
        self.timeout_s = timeout_s if timeout_s is not None else float(
            os.getenv("AGENT_LAB_SUBAGENT_TIMEOUT_S", "180")
        )
        self._seq = 0

    def openai_tools(self) -> list[dict[str, Any]]:
        spec = catalog.get_spec("run_subagent")
        tools = [t for t in self.inner.openai_tools() if _tool_name(t) != "run_subagent"]
        if spec is not None:
            tools.append(spec.openai_schema())
        return tools

    def _tool_pool(self) -> list[str]:
        names: list[str] = []
        for schema in self.inner.openai_tools():
            name = _tool_name(schema)
            if name and name not in _EXCLUDED_FROM_SUBAGENT and name not in names:
                names.append(name)
        return names

    def _resolve_subset(self, requested: list[str] | None, pool: list[str]) -> tuple[list[str], str]:
        """返回 (子代理可用工具, 参数错误消息)；参数错误消息非空表示拒绝本次调用。"""
        if requested is None:
            return list(pool), ""
        names: list[str] = []
        for raw in requested:
            name = (raw or "").strip()
            if name and name not in names:
                names.append(name)
        if not names:
            return [], param_block(
                "run_subagent", "tools", "非空工具名数组，或直接省略该参数", requested,
                example='["web_search"]',
            )
        bad = [n for n in names if n not in pool]
        if bad:
            expected = "可用工具名之一：" + ("、".join(pool) or "（无）")
            if "run_subagent" in bad:
                expected += "；子代理不能再调用 run_subagent（禁止递归）"
            if any(b in ("memory_write", "recall_result") for b in bad):
                expected += "；memory_write / recall_result 不对子代理开放"
            return [], param_block(
                "run_subagent", "tools", expected, bad,
                example='["resolve_task_batch", "get_batch_performance"]',
            )
        return names, ""

    async def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name != "run_subagent":
            return await self.inner.call(tool_name, args)

        started = time.perf_counter()

        def elapsed() -> int:
            return int((time.perf_counter() - started) * 1000)

        spec = catalog.get_spec("run_subagent")
        if spec is None:
            return {"ok": False, "content": "run_subagent 未在工具目录中注册。",
                    "error_type": "not_found", "latency_ms": 0}
        try:
            clean = spec.validate_args(args)
        except (ValidationError, ValueError) as exc:
            if isinstance(exc, ValidationError):
                detail = "；".join(
                    f"{'.'.join(str(x) for x in err['loc']) or 'args'}: {err['msg']}"
                    for err in exc.errors()
                )
            else:
                detail = str(exc)
            return {
                "ok": False,
                "content": (
                    f"工具 run_subagent 参数校验失败：{detail}。\n"
                    "下一步：按工具参数说明修正后重新调用，不要原样重发。\n"
                    "注意：这是参数问题，不代表数据不存在；不要据此编造结果。"
                ),
                "error_type": "validation",
                "latency_ms": elapsed(),
            }

        task = clean["task"]
        names, rejection = self._resolve_subset(clean.get("tools"), self._tool_pool())
        if rejection:
            return {"ok": False, "content": rejection, "error_type": "validation",
                    "latency_ms": elapsed()}
        if not names:
            return {
                "ok": False,
                "content": fail_block("子代理", "当前没有可开放给子代理的工具",
                                      ["检查工具清单后重试，或由主代理自己调用工具完成"]),
                "error_type": "empty",
                "latency_ms": elapsed(),
            }

        self._seq += 1
        base = {"agent_id": f"sub{self._seq}", "parent_step": int(self._parent_step() or 0)}
        raw = getattr(self.inner, "provider", self.inner)
        nested = ToolGateway(raw, allowed_tools=names)
        cm = ContextManager(budget=self.budget, strategy="truncate")
        prompt = subagent_system_prompt(self.max_steps, names)

        log.info("subagent start id=%s parent_step=%s tools=%s", base["agent_id"],
                 base["parent_step"], ",".join(names))
        self._emit({
            "type": "subagent_start",
            **base,
            "task": task,
            "tools": names,
            "max_steps": self.max_steps,
            "budget": self.budget,
        })

        def inner_emit(event: dict[str, Any]) -> None:
            kind = event.get("type")
            if kind == "context":
                self._emit({
                    "type": "subagent_context", **base,
                    "round": event.get("round"),
                    "ledger": event.get("ledger"),
                    "window": event.get("window"),
                })
            elif kind == "step":
                payload = {key: event.get(key) for key in _STEP_FIELDS}
                self._emit({"type": "subagent_step", **base, **payload})
            elif kind == "final":
                self._emit({"type": "subagent_final", **base,
                            "content": str(event.get("content") or "")})

        traj = None
        error_type: str | None = None
        error_text = ""
        try:
            traj = await asyncio.wait_for(
                run_agent(
                    task,
                    nested,
                    max_steps=self.max_steps,
                    emit=inner_emit,
                    system_prompt=prompt,
                    context=cm,
                    skills_index="",
                    memory_block="",
                ),
                timeout=self.timeout_s,
            )
        except (asyncio.TimeoutError, TimeoutError):
            error_type = "timeout"
            error_text = f"子代理执行超时（超过 {self.timeout_s:g}s）"
        except Exception as exc:
            error_type = getattr(exc, "code", "") or "upstream"
            error_text = f"{type(exc).__name__}: {exc}"

        if traj is None:
            log.warning("subagent failed id=%s error_type=%s: %s",
                        base["agent_id"], error_type, error_text)
            self._emit({
                "type": "subagent_end", **base,
                "ok": False, "error_type": error_type, "error": error_text,
                "steps": 0, "tokens_in": 0, "tokens_out": 0,
                "latency_ms": elapsed(),
            })
            return {
                "ok": False,
                "content": fail_block(
                    "子代理",
                    f"子代理执行失败：{error_text}",
                    ["缩小任务范围或把 task 写得更具体后重试一次；仍失败则由主代理自己调用工具完成"],
                ),
                "error_type": error_type or "upstream",
                "latency_ms": elapsed(),
            }

        self._emit({
            "type": "subagent_end", **base,
            "ok": True, "error_type": None, "error": None,
            "steps": len(traj.steps),
            "tokens_in": traj.tokens_in,
            "tokens_out": traj.tokens_out,
            "latency_ms": traj.latency_ms,
        })
        body = (traj.final_answer or "").strip() or "（子代理未返回结论）"
        content = ok_block(
            "子代理·完成",
            f"子代理已完成子任务（{len(traj.steps)} 步工具调用，"
            f"{traj.tokens_in}+{traj.tokens_out} tokens，{traj.latency_ms}ms）",
            lines=[body],
            source="run_subagent（隔离上下文子代理）",
            note="子代理看不到本对话和用户；把它当作工具证据使用并核对后汇总，"
                 "不要编造它没给出的数字或链接。",
        )
        return {"ok": True, "content": content, "error_type": None, "latency_ms": elapsed()}
