"""记忆工具：模型按需查（memory_search）与显式写（memory_write）。

一条硬约束：source 不让模型填。它由运行环境注入（哪一轮的哪条消息），
模型自己填的最常见写法是「tool:年报」——那是数据来源，不是「哪一次调用」。
绑定用 contextvar：每轮请求在独立的 asyncio 上下文里跑，互不干扰；
CLI 场景不 bind 也能用，只是 source 退回 `tool:memory_write`。
"""

from __future__ import annotations

import contextvars

from ..harness.context import TokenCounter
from ..memory.schemas import KINDS, Candidate
from ..memory.store import MemoryStore
from ..memory.write import MemoryWriter

_STORE: contextvars.ContextVar = contextvars.ContextVar("agent_lab_memory_store", default=None)
_SESSION_ID: contextvars.ContextVar = contextvars.ContextVar("agent_lab_memory_session_id", default=0)
_MSG_INDEX: contextvars.ContextVar = contextvars.ContextVar("agent_lab_memory_msg_index", default=None)


def bind_memory(store: MemoryStore, *, session_id: int = 0, msg_index: int | None = None):
    return (_STORE.set(store), _SESSION_ID.set(session_id), _MSG_INDEX.set(msg_index))


def unbind_memory(tokens) -> None:
    store_token, sid_token, idx_token = tokens
    _MSG_INDEX.reset(idx_token)
    _SESSION_ID.reset(sid_token)
    _STORE.reset(store_token)


def current_store() -> MemoryStore:
    """当前上下文绑定的记忆库；没绑就现开一个默认库。会话检索共用同一个。"""
    return _STORE.get() or MemoryStore()


def _source() -> str:
    idx = _MSG_INDEX.get()
    return f"msg:{idx}" if idx is not None else "tool:memory_write"


def memory_search(query: str, scope: str = "", limit: int = 6) -> dict:
    """按需查记忆：只返回关键词命中的条目。

    不复用 read.recall()：那会无条件带上全部偏好——那是每轮自动注入该做的事。
    """
    q = (query or "").strip()
    if not q:
        return {"ok": False, "content": "memory_search 需要 query。",
                "error_type": "bad_args", "latency_ms": 0, "data": None}

    store = current_store()
    n = max(1, min(int(limit or 6), 12))
    hits = store.search(q, scope=scope or None, limit=n)
    if not hits:
        return {"ok": True,
                "content": "【记忆·检索】没有命中条目。没命中只说明关键词没对上，"
                           "不等于用户没说过——不要据此断言。",
                "error_type": None, "latency_ms": 0, "data": {"n": 0}}

    counter = TokenCounter()
    lines = [f"{e.brief()}" for e, _ in hits]
    body = "\n".join(lines)
    block = (f"【记忆·检索】（命中 {len(hits)} 条，约 {counter.count(body)} tokens；"
             f"每轮已自动注入的偏好不在此列）\n{body}\n"
             f"（来源写了就是可核的：拿不准时先与工具结果对一下。）")
    return {
        "ok": True,
        "content": block,
        "error_type": None,
        "latency_ms": 0,
        "data": {
            "n": len(hits),
            "tokens": counter.count(block),
            "ids": [e.id for e, _ in hits],
            "kinds": sorted({e.kind for e, _ in hits}),
        },
    }


def memory_write(kind: str, key: str, text: str, scope: str = "global",
                 confidence: float = 0.9) -> dict:
    """显式写一条记忆，走四道闸。返回判定结果（写进去 / 取代 / 被拦 + 原因）。"""
    k = (kind or "").strip()
    if k not in KINDS:
        return {"ok": False,
                "content": f"kind 必须是 {'/'.join(KINDS)} 之一，收到 {k!r}。",
                "error_type": "bad_args", "latency_ms": 0, "data": None}

    text = (text or "").strip()
    if not text:
        return {"ok": False, "content": "text 不能为空。",
                "error_type": "bad_args", "latency_ms": 0, "data": None}

    cand = Candidate(
        kind=k,
        key=(key or "").strip() or f"{k}.auto",
        text=text,
        scope=(scope or "global").strip(),
        source=_source(),
        confidence=float(confidence if confidence is not None else 0.9),
    )
    result = MemoryWriter(current_store()).write([cand])[0]

    if result.verdict == "rejected":
        # 被拦不算错误：告诉模型「没记住、原因是这个」，它才能换个说法或明确告诉用户
        return {"ok": True,
                "content": f"【记忆·未写入】{result.verdict}：{result.reason}。"
                           f"这条不会进入以后的上下文。",
                "error_type": None, "latency_ms": 0,
                "data": {"verdict": result.verdict, "gate": result.gate,
                         "reason": result.reason}}

    action = "已记入" if result.verdict == "accepted" else f"已取代旧条目 {cand.key}"
    return {
        "ok": True,
        "content": f"【记忆·{action}】{k} / {cand.key}：{text}"
                   f"（来源 {cand.source}，置信 {cand.confidence:.2f}）。下一轮开始它就会出现在上下文里。",
        "error_type": None,
        "latency_ms": 0,
        "data": {"verdict": result.verdict, "gate": result.gate, "key": cand.key,
                 "id": result.entry.id if result.entry else ""},
    }
