"""工具返回信封的解析。

工具统一返回 `{status, content, error_type, ...}` 的 JSON 字符串（见 tools/tool_result.py）。
主循环写 trace 时提前拆开，评测代码就不用再 parse 一遍。
"""
from __future__ import annotations

import json
from typing import Any


def parse_tool_envelope(raw: str) -> dict[str, Any]:
    """把 backend.execute 返回的信封字符串拆成 {status, error_type, content}。"""
    if not isinstance(raw, str):
        return {"status": "Unknown", "error_type": None, "content": str(raw)}

    try:
        env = json.loads(raw)
        if isinstance(env, dict) and "status" in env:
            return {
                "status": env["status"],
                "error_type": env.get("error_type"),
                "content": env.get("content", ""),
            }
    except (json.JSONDecodeError, ValueError):
        pass

    if raw.startswith("[工具执行异常]"):
        return {"status": "Failed", "error_type": "exec_error", "content": raw}
    return {"status": "Unknown", "error_type": None, "content": raw}
