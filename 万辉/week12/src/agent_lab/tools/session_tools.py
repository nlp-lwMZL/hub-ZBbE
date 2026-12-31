"""会话检索：跨会话翻「以前聊过什么」。

记忆注入只带几百 token，容量有限；这类问题该靠原始历史——量大、不进上下文、按需取。
不做向量、不做 FTS5：中文两字词 trigram 直接 0 命中，条目量级用 LIKE + Python 打分就够。
每条结果带会话、时间、角色：历史消息是可被质疑的证据，要能说清什么时候谁说的。
"""

from __future__ import annotations

from ..memory.store import _search_terms

SNIPPET_CHARS = 400


def _store():
    from . import memory_tools
    return memory_tools.current_store()


def _snippet(content: str, terms: list[str], width: int = SNIPPET_CHARS) -> str:
    """截一段以命中词为中心的原文（从命中词前 60 字开始，而不是永远取开头）。"""
    if len(content) <= width:
        return content
    pos = min((content.find(t) for t in terms if t and t in content), default=-1)
    start = max(0, pos - 60) if pos > 0 else 0
    chunk = content[start:start + width]
    prefix = "…" if start > 0 else ""
    suffix = "…" if start + width < len(content) else ""
    return prefix + chunk + suffix


def session_search(query: str, limit: int = 5) -> dict:
    """跨会话检索历史消息。返回命中的片段（带会话、时间、角色）。"""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "content": "session_search 需要 query。",
                "error_type": "bad_args", "latency_ms": 0, "data": None}

    n = max(1, min(int(limit or 5), 12))
    store = _store()
    stats = store.session_stats()
    if not stats["messages"]:
        return {"ok": True,
                "content": "【会话检索】库里还没有任何历史消息——不是因为没聊过，"
                           "而是这次运行还没落盘。不要据此断言「没讨论过」。",
                "error_type": None, "latency_ms": 0, "data": {"n": 0}}

    terms = _search_terms(q)
    hits = store.search_messages(q, limit=n)
    if not hits:
        return {"ok": True,
                "content": f"【会话检索】{stats['sessions']} 个会话 / {stats['messages']} 条消息里没有命中"
                           f"「{q}」。没命中只说明词没对上，不等于没讨论过——可以换个说法再查。",
                "error_type": None, "latency_ms": 0,
                "data": {"n": 0, "sessions": stats["sessions"], "messages": stats["messages"]}}

    lines = []
    for h in hits:
        who = {"user": "用户", "assistant": "助手", "tool": f"工具({h['tool_name'] or '?'})",
               "system": "system"}.get(h["role"], h["role"])
        title = (h["session_title"] or "").strip() or "（无标题会话）"
        lines.append(
            f"— 会话#{h['session_id']}「{title}」 · {h['created_at'][:16].replace('T', ' ')} · {who}\n"
            f"  {_snippet(h['content'] or '', terms)}"
        )
    body = "\n\n".join(lines)
    head = (f"【会话检索】命中 {len(hits)} 条（库内共 {stats['sessions']} 个会话 / "
            f"{stats['messages']} 条消息；这是历史记录，不是当前对话）")
    tail = "（以上是历史原文片段。与本次工具查到的结果冲突时，以新查到的为准。）"
    return {
        "ok": True,
        "content": f"{head}\n\n{body}\n\n{tail}",
        "error_type": None,
        "latency_ms": 0,
        "data": {
            "n": len(hits),
            "sessions": stats["sessions"],
            "messages": stats["messages"],
            "hits": [{"session_id": h["session_id"], "role": h["role"],
                      "tool": h["tool_name"], "created_at": h["created_at"]} for h in hits],
        },
    }
