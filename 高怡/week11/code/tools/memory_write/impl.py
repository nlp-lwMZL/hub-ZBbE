"""memory_write：跨会话长期记忆的写入 / 修改 / 删除。

三种操作，一个工具（模型只需要记住「记忆有个 id」，不需要记三个工具名）：
    op="append"  追加一条，返回新 id（8 位短 uuid，形如 "9f3c1a7b"）
    op="update"  按 id 改 text/kind，created_at 不变、updated_at 刷新
    op="delete"  按 id 物理删除

agent_id / user_id 都不从参数里来：由 harness/tool_context 的作用域提供。
记忆按「agent + 用户」隔离（output/memory/<agent_id>/m_<user_id>.jsonl），
模型既不能指定别的 agent，也不能读写别人的记忆。
"""
from __future__ import annotations

from typing import Any

from harness.tool_context import (
    get_current_agent_id,
    get_current_user_id,
    get_tool_options,
)
from memory.store import (
    MemoryStoreError,
    append_entry,
    delete_entry,
    load_entries,
    update_entry,
)

OPS = ("append", "update", "delete")


def _identity(agent_id: str | None, user_id: str | None) -> tuple[str, str]:
    agent = agent_id or get_current_agent_id()
    user = user_id or get_current_user_id()
    if not agent or not user:
        # 只会在「直接调 registry 跑工具」时出现，属于调用方式错误而不是模型参数错误
        raise RuntimeError(
            "memory_write 拿不到当前身份（agent_id/user_id）：请经 BaseAgent.run() 调用，"
            "或在 push_agent_scope() / push_user_scope() 作用域内调用"
        )
    return agent, user


def run(
    op: str = "append",
    text: str = "",
    kind: str = "",
    id: str | None = None,
    agent_id: str | None = None,
    user_id: str | None = None,
) -> dict[str, Any]:
    agent, user = _identity(agent_id, user_id)
    root = get_tool_options("memory_write").get("memory_root")

    action = (op or "append").strip().lower()
    if action not in OPS:
        raise MemoryStoreError(f"op 只能是 {list(OPS)} 之一，收到 {op!r}")

    if action == "append":
        entry = append_entry(agent, user, text=text, kind=kind or "note", root=root)
    elif action == "update":
        if id is None:
            raise MemoryStoreError(
                "update 必须带 id（先用 memory_search 或系统提示词里的 [id] 找到要改的那条）"
            )
        entry = update_entry(agent, user, id, text=text, kind=kind or None, root=root)
    else:
        if id is None:
            raise MemoryStoreError(
                "delete 必须带 id（先用 memory_search 或系统提示词里的 [id] 找到要删的那条）"
            )
        entry = delete_entry(agent, user, id, root=root)

    total = len(load_entries(agent, user, root))
    return {
        "op": action,
        "id": entry.id,
        "kind": entry.kind,
        "text": entry.text,
        "created_at": entry.created_at,
        "updated_at": entry.updated_at,
        "memory_total": total,
    }
