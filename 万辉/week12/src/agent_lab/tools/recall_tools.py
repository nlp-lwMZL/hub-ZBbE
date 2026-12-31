"""外置句柄的取回工具：recall_result。

外置策略把工具原文换成一行句柄，省下的是窗口；「需要时再取回」得有人兑现。
ResultStore 是进程内存，由 run_with_mode 在跑一轮之前绑定、跑完解绑（contextvar），
所以只有进程内的 function_call 模式提供本工具；cli / mcp 的工具跑在别的进程里拿不到。
"""

from __future__ import annotations

import contextvars

_RESULTS: contextvars.ContextVar = contextvars.ContextVar("agent_lab_result_store", default=None)


def bind_results(store):
    return _RESULTS.set(store)


def unbind_results(token) -> None:
    _RESULTS.reset(token)


def recall_result(handle: str) -> dict:
    """按句柄取回被外置的工具原文。一次取一条：取回的内容会重新占窗口。"""
    hid = (handle or "").strip().strip('"「」')
    if not hid:
        return {"ok": False, "content": "recall_result 需要 handle（形如 r007）。",
                "error_type": "bad_args", "latency_ms": 0, "data": None}

    store = _RESULTS.get()
    if store is None:
        return {"ok": False,
                "content": "当前运行环境没有外置结果可取：句柄只在开启「外置」策略的会话里有效。",
                "error_type": "empty", "latency_ms": 0, "data": None}

    hit = store.get(hid)
    if hit is None:
        return {"ok": False,
                "content": f"句柄 {hid} 不存在，或者不在本次会话里。"
                           f"可用的句柄写在上下文中「[已外置 …]」的那几行。",
                "error_type": "empty", "latency_ms": 0, "data": None}

    content = hit.get("content", "")
    return {
        "ok": True,
        "content": f"【已取回 {hid} · {hit.get('tool', '') or '工具'}】\n{content}",
        "error_type": None,
        "latency_ms": 0,
        "data": {"handle": hid, "tool": hit.get("tool", ""), "chars": len(content)},
    }
