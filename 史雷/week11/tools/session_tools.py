"""
会话检索：跨会话翻「以前聊过什么」。

为什么需要它：
  记忆注入只带几百 token，装不下「上周那轮到底怎么算的」；而这类问题不该靠记忆，
  该靠**原始历史**——它量大、不必进上下文、用的时候按需取。这就是 OpenClaw 的
  episodic 层、Hermes 的 session_search，只是我们不做向量、也不做 FTS5：

    · FTS5 的 trigram 要求查询 ≥3 字（「万元」「太极」直接 0 命中），unicode61 又不切中文；
    · 向量检索要多一个 embedding 依赖和一整套索引维护，条目量级根本用不上。

  所以这里就是 SQL LIKE + Python 打分（见 MemoryStore.search_messages）。
  这正是「先看规模，再选技术」的落点。

为什么返回里要带日期与角色：
  历史消息是**可被质疑**的证据。只给一段文字，模型没法说清「这是什么时候、谁说的」；
  带上 `2026-12-14 · 第 3 轮 · user` 这类定位，它才能回答得让人能核。
"""

from __future__ import annotations

from memory.store import MemoryStore

# 结果里每条原文最多给多少字：够看清上下文，又不至于一次灌进几千 token。
SNIPPET_CHARS = 400


def _store() -> MemoryStore:
    """复用记忆工具绑定过的 store（同一个线程、同一个库）。

    单独再开一个 MemoryStore 也能跑，但那样 CLI / 服务里会各自持有不同的连接与路径，
    一旦有人改了库位置就会「工具查的和界面查的不是一个库」。共用一处绑定最省事。
    """
    from tools import memory_tools
    return memory_tools.current_store()


def _snippet(content: str, terms: list[str], width: int = SNIPPET_CHARS) -> str:
    """截一段「以命中的词为中心」的原文。

    从命中词前 60 字开始截，而不是永远取开头：会话消息动辄几千字，
    取开头的话看到的全是「【年报章节】太极股份 2024 年年度报告…」这种重复页眉，
    真正相关的那句话反而在几百字之后。
    """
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

    from memory.store import _search_terms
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

