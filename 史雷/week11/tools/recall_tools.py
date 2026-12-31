"""
外置句柄的取回工具：recall_result。

为什么取回必须做成一个工具：
  外置策略把工具原文换成一行句柄，省下的是窗口；但「需要时再取回」这句话得有人兑现。
  模型看到句柄后，只有两条路能把原文拿回窗口——调一个工具，或者请用户点页面上的句柄。
  少了这个工具，外置就只剩「省」、没有「回」：模型读过的内容一去不返，
  只能凭句柄开头的几十个字作答，或者干脆说「取不回来」。

为什么用「绑定」而不是全局变量：
  外置结果跟着会话走（换会话就取不回），所以由 service/app.py 在跑一轮之前
  把这一轮的 ResultStore 绑进来，跑完解绑。
  CLI 与 MCP 两种接入方式的工具跑在别的进程里，拿不到这份内存里的结果，所以不提供本工具。
"""

from __future__ import annotations

import threading

# 当前线程绑定的外置结果。用 thread-local：每轮跑在独立的工作线程里，互不干扰。
_CTX = threading.local()


def bind_results(store) -> None:
    """跑一轮之前调用：告诉 recall_result 这一轮的外置结果放在哪。"""
    _CTX.store = store


def unbind_results() -> None:
    """跑完必须解绑：线程会被复用，不解绑就可能取到别的会话的结果。"""
    if hasattr(_CTX, "store"):
        delattr(_CTX, "store")


def recall_result(handle: str) -> dict:
    """按句柄取回被外置的工具原文。一次取一条：取回的内容会重新占窗口。"""
    hid = (handle or "").strip().strip('"「」')
    if not hid:
        return {"ok": False, "content": "recall_result 需要 handle（形如 r007）。",
                "error_type": "bad_args", "latency_ms": 0, "data": None}

    store = getattr(_CTX, "store", None)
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
