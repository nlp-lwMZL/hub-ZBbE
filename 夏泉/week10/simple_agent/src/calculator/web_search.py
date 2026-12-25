"""联网搜索工具：使用 Bing 的 RSS 搜索结果，不依赖额外 SDK 或 API Key。

Bing 支持在搜索地址上加 ``format=rss`` 直接返回 XML，比解析 HTML 页面稳定。
这里只用标准库 ``urllib`` + ``xml.etree.ElementTree``，把结果整理成
标题 / 链接 / 摘要，交给模型阅读。

注意：这是真实联网操作，需要运行环境能访问互联网。
"""

from __future__ import annotations

import html
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

from .tools import Tool, ToolError

__all__ = [
    "DEFAULT_SEARCH_ENDPOINT",
    "DEFAULT_TIMEOUT",
    "MAX_RESULTS",
    "USER_AGENT",
    "WEB_SEARCH",
    "web_search",
]

#: Bing 搜索地址；请求时会附带 ``format=rss&q=...``
DEFAULT_SEARCH_ENDPOINT = "https://www.bing.com/search"
DEFAULT_TIMEOUT = 15.0
#: 单次最多返回的结果条数
MAX_RESULTS = 10
MAX_QUERY_LEN = 300
MAX_SNIPPET_LEN = 300

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
)

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_ERRORS = (urllib.error.URLError, TimeoutError, OSError)


def _clean(text: str | None) -> str:
    """去掉摘要里的 HTML 标签、还原实体，并压缩空白。"""
    if not text:
        return ""
    text = html.unescape(_TAG.sub(" ", text))
    return _WS.sub(" ", text).strip()


def _build_url(query: str, endpoint: str) -> str:
    params = urllib.parse.urlencode({"format": "rss", "q": query})
    separator = "&" if "?" in endpoint else "?"
    return f"{endpoint}{separator}{params}"


def _fetch(url: str, timeout: float) -> bytes:
    """发请求取回原始响应；网络错误统一翻译成 :class:`ToolError`。"""
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except _ERRORS as exc:
        reason = getattr(exc, "reason", None) or exc
        raise ToolError(f"联网搜索失败（无法访问搜索服务）：{reason}") from None


def web_search(
    query: str,
    max_results: int = 5,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    endpoint: str = DEFAULT_SEARCH_ENDPOINT,
) -> dict[str, Any]:
    """联网搜索关键词，返回结构化结果。

    示例::

        >>> web_search("Python 教程", max_results=3)
        {'query': 'Python 教程', 'count': 3, 'results': [{'title': ..., ...}]}
    """
    if not isinstance(query, str) or not query.strip():
        raise ToolError("搜索关键词不能为空")
    query = query.strip()
    if len(query) > MAX_QUERY_LEN:
        raise ToolError(f"搜索关键词过长（上限 {MAX_QUERY_LEN} 字符）")
    if not isinstance(max_results, int) or isinstance(max_results, bool):
        raise ToolError("max_results 必须是整数")
    limit = max(1, min(max_results, MAX_RESULTS))

    raw = _fetch(_build_url(query, endpoint), timeout)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        raise ToolError("搜索服务返回的内容无法解析（可能被限流或接口改版）") from None

    results: list[dict[str, str]] = []
    for item in root.findall("./channel/item"):
        title = _clean(item.findtext("title"))
        link = _clean(item.findtext("link"))
        snippet = _clean(item.findtext("description"))
        if not title and not link:
            continue
        if len(snippet) > MAX_SNIPPET_LEN:
            snippet = snippet[:MAX_SNIPPET_LEN].rstrip() + "…"
        results.append({"title": title, "url": link, "snippet": snippet})
        if len(results) >= limit:
            break

    return {"query": query, "count": len(results), "results": results}


WEB_SEARCH = Tool(
    name="web_search",
    description=(
        "联网搜索互联网，返回若干条结果的标题、链接和摘要。"
        "需要查询最新资讯、实时信息或无法确认的事实时使用。"
    ),
    handler=web_search,
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词或要查询的问题",
            },
            "max_results": {
                "type": "integer",
                "description": "返回的结果数量，1-10，默认 5",
                "minimum": 1,
                "maximum": MAX_RESULTS,
                "default": 5,
            },
        },
        "required": ["query"],
    },
)
