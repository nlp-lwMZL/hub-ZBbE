"""memory_search：在当前 (agent, 用户) 的长期记忆里检索。

检索对象是每条记忆的 text（中文 bigram + BM25，见 memory/retrieve.py）；
不是 trace、不是会话记录。

两种用法：
    query 有值 → 按相关度召回 top_k 条
    query 为空 → 按 updated_at 倒序返回最近 top_k 条（"我记过哪些东西"）

注意：kind=preference 的偏好每轮都由框架全量注入系统提示词，本工具主要用于
note 类记忆的深挖，以及取 id 给 memory_write 做 update/delete。
"""
from __future__ import annotations

from typing import Any

from harness.tool_context import (
    get_current_agent_id,
    get_current_user_id,
    get_tool_options,
)
from memory.retrieve import TOOL_TOP_K, search
from memory.store import MemoryStoreError, load_entries

MAX_TOP_K = 20


def run(
    query: str = "",
    top_k: int = TOOL_TOP_K,
    agent_id: str | None = None,
    user_id: str | None = None,
) -> dict[str, Any]:
    current = agent_id or get_current_agent_id()
    user = user_id or get_current_user_id()
    if not current or not user:
        raise RuntimeError(
            "memory_search 拿不到当前身份（agent_id/user_id）：请经 BaseAgent.run() 调用，"
            "或在 push_agent_scope() / push_user_scope() 作用域内调用"
        )
    root = get_tool_options("memory_search").get("memory_root")

    try:
        limit = int(top_k)
    except (TypeError, ValueError):
        raise MemoryStoreError(f"top_k 必须是整数，收到 {top_k!r}") from None
    if not 1 <= limit <= MAX_TOP_K:
        raise MemoryStoreError(f"top_k 取值范围 1~{MAX_TOP_K}，收到 {limit}")

    stats: dict[str, int] = {}
    entries = load_entries(current, user, root, stats=stats)
    total = len(entries)
    text = (query or "").strip()

    if total == 0:
        # 不能返回空结构：空 dict/空 list 会被信封判成 empty_type，
        # 那条提示是「换个关键词重试」，对一个还没有记忆的 agent 是误导。
        return {
            "total": 0,
            "returned": 0,
            "query": text,
            "results": [],
            "notice": f"agent '{current}' 的用户 '{user}' 还没有任何长期记忆"
                      f"（{stats.get('bad', 0)} 行坏数据已跳过）",
        }

    if text:
        hits = search(entries, text, top_k=limit)
        notice = (
            ""
            if hits
            else "没有词面匹配的记忆；偏好类记忆不依赖检索（已随系统提示词提供），"
                 "可换关键词再试，或如实说明这条没查到"
        )
    else:
        recent = sorted(entries, key=lambda e: (e.updated_at, e.id), reverse=True)[:limit]
        hits = [(entry, None) for entry in recent]
        notice = "未提供 query，按最近更新时间返回"

    return {
        "total": total,
        "returned": len(hits),
        "query": text,
        "results": [
            {
                "id": entry.id,
                "kind": entry.kind,
                "created_at": entry.created_at,
                "updated_at": entry.updated_at,
                "text": entry.text,
                **({"score": round(score, 3)} if score is not None else {}),
            }
            for entry, score in hits
        ],
        "notice": notice,
    }
