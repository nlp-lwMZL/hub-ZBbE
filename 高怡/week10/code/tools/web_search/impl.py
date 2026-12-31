"""web_search：内置服务端检索（deepseek_web_search），只返回摘要与来源。

一个工具一个实现——这里只有 builtin 这一种，不提供运行期后端切换。

配置来源（优先级从高到低）：
    1. agent 注入：harness.tool_context.tool_options({"web_search": {...}})
       —— 实例作用域，多 agent 同进程互不干扰
    2. 环境变量（CLI / 评测脚本的便捷通道）
    3. 内置默认：model=deepseek-flash、thinking=disabled
"""
from __future__ import annotations

import os
from typing import Any

from harness.tool_context import get_tool_options
from tools.web_common import BuiltinSearch, render_search

MODEL_ENV = "WEB_SEARCH_MODEL"
THINKING_ENV = "WEB_SEARCH_THINKING"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_THINKING = "disabled"

_cache: dict[tuple[str, str], BuiltinSearch] = {}

# 本次调用的原始结果（结构化明细），由 agent 的 _extra_trace_payload 取走入轨。
# 取完即清（pop 语义）：模型上下文只拿渲染文本，评测拿未截断结构。
_last: dict[str, Any] | None = None


def _resolve() -> tuple[str, str]:
    opts = get_tool_options("web_search")
    model = opts.get("model") or os.environ.get(MODEL_ENV) or DEFAULT_MODEL
    thinking = opts.get("thinking") or os.environ.get(THINKING_ENV) or DEFAULT_THINKING
    return str(model), str(thinking)


def _get_search() -> BuiltinSearch:
    model, thinking = _resolve()
    key = (model, thinking)
    if key not in _cache:
        _cache[key] = BuiltinSearch(model=model, thinking=thinking)
    return _cache[key]


def run(query: str, count: int = 12) -> dict[str, Any]:
    global _last
    query = (query or "").strip()
    if not query:
        raise ValueError("query 不能为空")
    raw = _get_search().search(query, int(count or 12))
    _last = raw
    return raw


def format_for_agent(raw: dict[str, Any]) -> str:
    return render_search(raw)


def pop_trace_payload() -> dict[str, Any] | None:
    """取走本次检索的结构化明细（供 trace 的 retrieval 条目）。

    渲染文本会把 snippet 截到 400 字、把来源压成一行行字符串，
    评测要的是原始 queries / sources 字段，所以单独走这里。
    """
    global _last
    raw, _last = _last, None
    if not raw:
        return None

    sources = raw.get("sources") or []
    return {
        "backend": raw.get("backend"),
        "query": raw.get("query"),
        # 服务端实际发出的查询（一次调用会扩写成 2~3 条）
        "queries": [q for q in (raw.get("queries") or []) if q],
        "n_sources": len(sources),
        "sources": [
            {
                "title": (s.get("title") or "").strip(),
                "url": s.get("url") or "",
                "site_name": s.get("site_name") or "",
                "published_at": s.get("published_at") or "",
                "snippet": s.get("snippet") or "",
            }
            for s in sources
        ],
        "server_tool_use": raw.get("server_tool_use") or {},
        # 嵌套检索请求的原文（模型看到的是渲染版，这里是原始答案）
        "search_answer": raw.get("answer") or "",
    }
