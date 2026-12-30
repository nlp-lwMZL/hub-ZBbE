"""工具的运行期配置通道（按实例作用域，不是进程级）。

背景：工具的模型可见签名是固定的（`run(query, count=...)`），参数里不该混进
「用哪个检索模型」「是否开思考」这类部署配置。之前用 os.environ 传，问题是主
agent 同进程持有多个配置不同的子 agent 时会互相覆盖，也会污染别的 agent。

这里用 contextvar：agent 在 `run()` 期间把 `{工具名: {配置}}` 压进上下文，
工具执行时读自己那一份，退出即恢复。同进程多 agent、多线程/异步都互不干扰。

用法：
    with tool_options({"web_search": {"model": "deepseek-flash"}}):
        registry.run_with_envelope("web_search", {...}, ...)

    # 工具内部
    opts = get_tool_options("web_search")          # -> {}
    model = opts.get("model") or os.environ.get(...)

同一套 contextvar 还承载「当前 agent 身份」（push_agent_scope / get_current_agent_id）
与「当前用户身份」（push_user_scope / get_current_user_id），
供 fetch_skill_list、read_skill、memory_* 这类需要按 agent / 用户过滤的工具使用。
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_TOOL_OPTIONS: ContextVar[dict[str, dict[str, Any]]] = ContextVar(
    "tool_options", default={}
)

# 当前正在执行的 agent（技能类工具要靠它判断「这个 agent 能看哪些技能」）。
# 与 tool_options 一样走 contextvar：同进程多 agent 并发时互不覆盖。
_AGENT_ID: ContextVar[str | None] = ContextVar("agent_id", default=None)

# 当前用户（记忆工具要靠它定位 output/memory/<agent>/m_<user>.jsonl）。
# 与 agent 一样走 contextvar：同进程多用户并发时互不覆盖。
_USER_ID: ContextVar[str | None] = ContextVar("user_id", default=None)

# 子智能体运行作用域：会话/轮次/角色/深度/任务 id/运行配置。
# 这些只从框架运行上下文读取，不接受 LLM 在工具参数里伪造。
_SESSION_ID: ContextVar[str | None] = ContextVar("session_id", default=None)
_PARENT_TURN_INDEX: ContextVar[int | None] = ContextVar("parent_turn_index", default=None)
_AGENT_ROLE: ContextVar[str] = ContextVar("agent_role", default="main")
_AGENT_DEPTH: ContextVar[int] = ContextVar("agent_depth", default=0)
_SUBAGENT_TASK_ID: ContextVar[str | None] = ContextVar("subagent_task_id", default=None)
_SUBAGENT_RUNTIME_CONFIG: ContextVar[dict[str, Any] | None] = ContextVar(
    "subagent_runtime_config", default=None
)


@contextmanager
def tool_options(options: dict[str, dict[str, Any]] | None):
    """在本作用域内为本 agent 用到的工具注入配置（yield None，退出即恢复）。"""
    token = _TOOL_OPTIONS.set(options or {})
    try:
        yield
    finally:
        _TOOL_OPTIONS.reset(token)


def get_tool_options(tool_name: str) -> dict[str, Any]:
    """取当前作用域里该工具的配置；没有则返回空 dict。"""
    return dict(_TOOL_OPTIONS.get().get(tool_name) or {})


def push_tool_options(options: dict[str, dict[str, Any]] | None) -> Any:
    """压入配置并返回 token（供 push/pop 成对使用，避免整段代码重缩进）。"""
    return _TOOL_OPTIONS.set(options or {})


def pop_tool_options(token: Any) -> None:
    _TOOL_OPTIONS.reset(token)


# ---------- agent 作用域（技能类工具读它）----------

def push_agent_scope(agent_id: str | None) -> Any:
    """压入当前 agent 身份并返回 token（与 pop_agent_scope 成对使用）。"""
    return _AGENT_ID.set(agent_id)


def pop_agent_scope(token: Any) -> None:
    _AGENT_ID.reset(token)


def get_current_agent_id() -> str | None:
    """取当前作用域的 agent_id；进程内直接调 registry 时为 None。"""
    return _AGENT_ID.get()


# ---------- 用户作用域（记忆类工具读它）----------

def push_user_scope(user_id: str | None) -> Any:
    """压入当前用户身份并返回 token（与 pop_user_scope 成对使用）。"""
    return _USER_ID.set(user_id)


def pop_user_scope(token: Any) -> None:
    _USER_ID.reset(token)


def get_current_user_id() -> str | None:
    """取当前作用域的 user_id；没有传身份时应为 None（记忆工具会直接报错）。"""
    return _USER_ID.get()


# ---------- 会话 / 子智能体作用域 ----------

def push_session_scope(session_id: str | None) -> Any:
    return _SESSION_ID.set(session_id)


def pop_session_scope(token: Any) -> None:
    _SESSION_ID.reset(token)


def get_current_session_id() -> str | None:
    return _SESSION_ID.get()


def push_parent_turn_scope(parent_turn_index: int | None) -> Any:
    return _PARENT_TURN_INDEX.set(parent_turn_index)


def pop_parent_turn_scope(token: Any) -> None:
    _PARENT_TURN_INDEX.reset(token)


def get_current_parent_turn_index() -> int | None:
    return _PARENT_TURN_INDEX.get()


def push_role_scope(role: str) -> Any:
    return _AGENT_ROLE.set(role or "main")


def pop_role_scope(token: Any) -> None:
    _AGENT_ROLE.reset(token)


def get_current_agent_role() -> str:
    return _AGENT_ROLE.get()


def push_depth_scope(depth: int) -> Any:
    return _AGENT_DEPTH.set(int(depth or 0))


def pop_depth_scope(token: Any) -> None:
    _AGENT_DEPTH.reset(token)


def get_current_agent_depth() -> int:
    return _AGENT_DEPTH.get()


def push_subagent_task_scope(task_id: str | None) -> Any:
    return _SUBAGENT_TASK_ID.set(task_id)


def pop_subagent_task_scope(token: Any) -> None:
    _SUBAGENT_TASK_ID.reset(token)


def get_current_subagent_task_id() -> str | None:
    return _SUBAGENT_TASK_ID.get()


def push_subagent_runtime_config(cfg: dict[str, Any] | None) -> Any:
    return _SUBAGENT_RUNTIME_CONFIG.set(cfg)


def pop_subagent_runtime_config(token: Any) -> None:
    _SUBAGENT_RUNTIME_CONFIG.reset(token)


def get_subagent_runtime_config() -> dict[str, Any] | None:
    return _SUBAGENT_RUNTIME_CONFIG.get()
