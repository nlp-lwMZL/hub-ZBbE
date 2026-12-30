"""session_search：在当前 (agent, 用户) 的历史会话里检索。

检索对象是每一轮的「用户提问 + 最终回答」（中文 bigram + BM25，见 session/retrieve.py）。
查的是会话内容，不是 trace，也不是长期记忆。

两种用法：
    query 有值 → 按相关度召回 top_k 轮
    query 为空 → 返回最近 top_k 轮（"最近聊过什么"）

只召回 status=ok 的轮次：失败轮（LLM 报错、步数耗尽）记在库里备查，
但把「上次调用失败」当成历史结论喂回模型只会顺着错误往下走。
"""
from __future__ import annotations

import json
from typing import Any

from harness.tool_context import (
    get_current_agent_id,
    get_current_user_id,
    get_tool_options,
)
from session.retrieve import RECALL_WINDOW, TOOL_TOP_K, search
from session.store import (
    RECALLABLE_STATUSES,
    SessionStoreError,
    Turn,
    count_turns,
    load_turns,
)

MAX_TOP_K = 20
# 单条回答在工具返回里的上限：完整回答常有上千字，5 条就能把上下文顶满。
# 库里存的是全文，这里只截展示。
ANSWER_LIMIT = 600
# 工具调用档案里的参数展示上限：库里有完整参数，这里只为省 token
TOOL_ARGS_LIMIT = 300


def _clip(text: str, limit: int) -> str:
    body = " ".join((text or "").split())
    if len(body) <= limit:
        return body
    return body[:limit] + "…（已截断，全文见会话库）"


def _render(turn: Turn, score: float | None, include_tools: bool = False) -> dict[str, Any]:
    turn_kind = getattr(turn, "turn_kind", "user")
    item: dict[str, Any] = {
        "session_id": turn.session_id,
        "turn_index": turn.turn_index,
        "created_at": turn.created_at,
        "turn_kind": turn_kind,
        "query": turn.query,
        "answer": _clip(turn.answer, ANSWER_LIMIT),
    }
    if turn_kind == "subagent_result":
        item["source_task_ids"] = list(getattr(turn, "source_task_ids", []) or [])
    if include_tools and turn.tool_calls:
        item["tool_calls"] = [
            {
                "name": c.get("name", ""),
                "args": _clip(json.dumps(c.get("args") or {}, ensure_ascii=False), TOOL_ARGS_LIMIT),
                "status": c.get("status", "Unknown"),
            }
            for c in turn.tool_calls
        ]
    if score is not None:
        item["score"] = round(score, 3)
    return item


def run(
    query: str = "",
    top_k: int = TOOL_TOP_K,
    session_id: str = "",
    include_tools: bool = False,
    agent_id: str | None = None,
    user_id: str | None = None,
) -> dict[str, Any]:
    current = agent_id or get_current_agent_id()
    user = user_id or get_current_user_id()
    if not current or not user:
        raise RuntimeError(
            "session_search 拿不到当前身份（agent_id/user_id）：请经 BaseAgent.run() 调用，"
            "或在 push_agent_scope() / push_user_scope() 作用域内调用"
        )
    db = get_tool_options("session_search").get("session_db")

    try:
        limit = int(top_k)
    except (TypeError, ValueError):
        raise SessionStoreError(f"top_k 必须是整数，收到 {top_k!r}") from None
    if not 1 <= limit <= MAX_TOP_K:
        raise SessionStoreError(f"top_k 取值范围 1~{MAX_TOP_K}，收到 {limit}")

    text = (query or "").strip()
    sid = (session_id or "").strip() or None

    # total 与检索范围保持一致：传了 session_id 就只数该会话
    total = count_turns(current, user, statuses=RECALLABLE_STATUSES, session_id=sid, db=db)
    if total == 0:
        # 不返回空结构：空 dict/空 list 会被信封判成 empty_type，
        # 「换个关键词重试」对一个还没有历史的用户是误导。
        return {
            "total": 0,
            "returned": 0,
            "query": text,
            "session_id": sid,
            "results": [],
            "notice": f"agent '{current}' 的用户 '{user}' 没有可用的历史消息"
                      "（只召回已成功完成的轮次）",
        }

    if text:
        turns = load_turns(current, user, session_id=sid, statuses=RECALLABLE_STATUSES,
                           limit=RECALL_WINDOW, db=db)
        hits = search(turns, text, top_k=limit)
        notice = (
            ""
            if hits
            else "没有词面匹配的历史会话；可换关键词再试，或如实说明没查到"
        )
    else:
        turns = load_turns(current, user, session_id=sid, statuses=RECALLABLE_STATUSES,
                           limit=limit, db=db)
        hits = [(turn, None) for turn in turns]
        notice = "未提供 query，按最近顺序返回"

    return {
        "total": total,
        "returned": len(hits),
        "query": text,
        "session_id": sid,
        "include_tools": bool(include_tools),
        "results": [_render(turn, score, include_tools) for turn, score in hits],
        "notice": notice,
    }
