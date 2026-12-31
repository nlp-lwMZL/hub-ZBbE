"""
记忆工具：把「按需查」和「显式写」交给模型自己调。

为什么记忆不能只有「自动注入」一条路：
  自动注入是**每轮都付**的固定成本，所以只能塞几百 token——命中不了的长尾条目就永远进不了窗口。
  `memory_search` 是「想起来还有这件事，去翻一下」：要花一次工具往返，但只在真需要时付。
  两者是同一个取舍的两端：常驻 vs 按需。

为什么写入要做成工具而不是只靠会话结束的 flush：
  用户说「记住，以后金额都用万元」时，最该记的那句话就在当下。
  等会话结束再提炼，模型可能早就跑偏了；而且 flush 的成本是一次 LLM 调用，
  显式写入只花一次工具调用。

一条硬约束：**source 不让模型填**。它由运行环境注入（哪一轮的哪条消息），
模型自己填的话，最常见的写法是「tool:年报」——那是数据来源，不是「哪一次调用」，
四道闸的第一道就会把它拦下（这条在真实的 flush 里出现过）。
"""

from __future__ import annotations

import threading

from harness.context import TokenCounter
from memory.schemas import KINDS, Candidate
from memory.store import MemoryStore
from memory.write import MemoryWriter

# 会话上下文：由 service/app.py 在跑一轮之前 bind，跑完 unbind。
# 用 thread-local 而不是全局变量：每轮跑在独立的工作线程里，互不干扰；
# CLI 场景不 bind 也能用，只是 source 退回 `tool:memory_write`。
_CTX = threading.local()


def bind_session(store: MemoryStore, *, session_id: str = "",
                 turn_no: int = 0, msg_index: int = 0) -> None:
    _CTX.store = store
    _CTX.session_id = session_id
    _CTX.turn_no = turn_no
    _CTX.msg_index = msg_index


def unbind_session() -> None:
    for k in ("store", "session_id", "turn_no", "msg_index"):
        if hasattr(_CTX, k):
            delattr(_CTX, k)


def _store() -> MemoryStore:
    return getattr(_CTX, "store", None) or MemoryStore()


def current_store() -> MemoryStore:
    """当前线程绑定到的记忆库（没绑就现开一个默认库）。

    会话检索（`session_search`）用它取同一个库：会话、消息、记忆条目都在同一个
    `memory.db` 里，两个工具各开一个连接就会「界面看到的和工具查到的不是一份数据」。
    """
    return _store()


def _source() -> str:
    """写入条目的来源。绑了会话就指向这一轮的用户消息，没绑就指向这次工具调用。"""
    idx = getattr(_CTX, "msg_index", None)
    return f"msg:{idx}" if idx is not None else "tool:memory_write"


def memory_search(query: str, scope: str = "", limit: int = 6) -> dict:
    """按需查记忆：只返回关键词命中的条目。

    **不复用 read.recall()**：那里面会无条件带上全部偏好——那是「每轮自动注入」该做的事，
    在这里做等于把已经进上下文的东西再塞一遍，还要占一次工具往返。
    自动注入负责「每轮都要遵守的」，这个工具负责「想起还有那件事，去翻一下」。
    """
    q = (query or "").strip()
    if not q:
        return {"ok": False, "content": "memory_search 需要 query。",
                "error_type": "bad_args", "latency_ms": 0, "data": None}

    store = _store()
    n = max(1, min(int(limit or 6), 12))
    hits = [(e, score) for e, score in store.search(q, scope=scope or None, limit=n)]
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
    result = MemoryWriter(_store()).write([cand])[0]

    if result.verdict == "rejected":
        # 被拦不算错误：告诉模型「没记住、原因是这个」，它才能换个说法或明确告诉用户。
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
