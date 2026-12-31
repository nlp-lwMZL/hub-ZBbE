"""把子代理（subagent）包装成一个工具，供主代理派发任务。

主代理通过 ``subagent(task=...)`` 把一段**自包含**的任务交给一个新 Agent：

* 每次派发都会创建一个全新的 Agent：独立的状态机、独立的对话历史、独立的多步循环；
* 子代理默认只能使用基础工具（calculator + web_search），不能再派发 subagent，
  因此不会无限递归；
* 子代理的最终答案、步数和状态轨迹会作为工具结果返回给主代理。

这个模块只提供工厂 :func:`build_subagent_tool`，模型和策略由调用方注入，
所以单元测试可以用假策略完全离线地验证派发流程。
"""

from __future__ import annotations

from typing import Any, Callable

from .agent import Agent, AgentState, Policy
from .tools import Tool, ToolError, ToolRegistry, build_default_registry

__all__ = ["build_subagent_tool"]

DEFAULT_TOOL_NAME = "subagent"
DEFAULT_MAX_TASK_CHARS = 4000


def build_subagent_tool(
    policy_factory: Callable[[ToolRegistry], Policy],
    *,
    name: str = DEFAULT_TOOL_NAME,
    registry_factory: Callable[[], ToolRegistry] = build_default_registry,
    max_steps: int = 5,
    max_task_chars: int = DEFAULT_MAX_TASK_CHARS,
) -> Tool:
    """创建 ``subagent`` 工具。

    :param policy_factory: 给定子代理的注册表，返回一个全新的决策策略。
        例如 ``lambda registry: OpenAIPolicy(config, registry)``。
    :param name: 工具名，默认 ``subagent``。
    :param registry_factory: 创建子代理注册表的函数，默认是基础注册表
        （calculator + web_search）。只有显式传入包含 subagent 的注册表才可能递归。
    :param max_steps: 子代理单轮最多允许调用几次工具。
    :param max_task_chars: 任务描述长度上限，防止把整段对话原样塞进去。
    """

    def dispatch(task: str) -> dict[str, Any]:
        if not isinstance(task, str) or not task.strip():
            raise ToolError("子任务描述不能为空")
        task = task.strip()
        if len(task) > max_task_chars:
            raise ToolError(f"子任务描述过长（上限 {max_task_chars} 字符）")

        registry = registry_factory()
        policy = policy_factory(registry)
        if not callable(getattr(policy, "decide", None)):
            raise ToolError("policy_factory 没有返回可用的策略（缺少 decide 方法）")

        agent = Agent(registry, policy, max_steps=max_steps)
        result = agent.run(task)

        if result.state is not AgentState.DONE:
            raise ToolError(f"子代理执行失败：{result.error or result.answer}")

        return {
            "answer": result.answer,
            "steps": result.steps,
            "state": result.state.value,
            "transition_path": result.transition_path(),
        }

    return Tool(
        name=name,
        description=(
            "派发一个子代理（subagent）独立完成子任务。"
            "适合需要多次搜索/计算、或可以完整描述上下文的子任务。"
            "task 必须写清楚目标、已知信息和期望输出；"
            "子代理看不到当前对话，也只能使用计算器和联网搜索，不能再派发子代理。"
        ),
        handler=dispatch,
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "交给子代理的完整、自包含的任务描述",
                }
            },
            "required": ["task"],
        },
    )
