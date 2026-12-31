"""工具返回结构的两个小助手。所有工具都返回同一形状，节点才不用写 if。"""

from __future__ import annotations

import time


def ok(content: str, t0: float, **extra) -> dict:
    return {"ok": True, "content": content, "error_type": None,
            "latency_ms": int((time.perf_counter() - t0) * 1000), **extra}


def err(content: str, error_type: str, t0: float, **extra) -> dict:
    return {"ok": False, "content": content, "error_type": error_type,
            "latency_ms": int((time.perf_counter() - t0) * 1000), **extra}
