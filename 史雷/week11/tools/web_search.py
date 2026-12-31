"""
联网搜索：web_search。

为什么直接调 Tavily 的 REST 接口而不是装 tavily-python：
  requests 本来就在 requirements 里，少一个依赖，也方便把超时、错误类型控制在自己手里。

为什么不返回 Tavily 的合成答案（include_answer）：
  行业调研要「每个数字都有可打开的来源」，还要拿两个独立来源做交叉验证。
  合成答案把来源抹掉了，模型只能信一段话；这里只返回原始结果（标题 + URL + 摘要），
  让模型自己比对、自己标注来源。

返回结构与其他工具一致：{ok, content, error_type, latency_ms, data}，永远不抛异常。
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import requests

TAVILY_URL = "https://api.tavily.com/search"
_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
_SNIPPET_CHARS = 400          # 单条摘要上限：多轮搜索叠加，别让一次调用吃掉太多窗口
_MAX_RESULTS = 10


def _load_env() -> None:
    """把 week11/.env 里的变量读进环境（已存在的不覆盖）。不引 python-dotenv，格式只认 KEY=VALUE。"""
    if not _ENV_FILE.exists():
        return
    for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"\''))


def _fail(content: str, error_type: str, t0: float) -> dict:
    return {"ok": False, "content": content, "error_type": error_type,
            "latency_ms": int((time.perf_counter() - t0) * 1000), "data": None}


def web_search(query: str, max_results: int = 5, include_domains: list[str] | None = None,
               time_range: str | None = None, search_depth: str = "basic") -> dict:
    """联网搜索，返回带 URL 的原始结果列表。"""
    t0 = time.perf_counter()
    query = (query or "").strip()
    if not query:
        return _fail("web_search 需要 query（要搜的问句或关键词）。", "bad_args", t0)

    _load_env()
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return _fail("未配置 TAVILY_API_KEY（放在 week11/.env 或环境变量里），无法联网搜索。",
                     "config_error", t0)

    try:
        max_results = max(1, min(int(max_results), _MAX_RESULTS))
    except (TypeError, ValueError):
        max_results = 5

    payload: dict = {
        "query": query,
        "max_results": max_results,
        "search_depth": search_depth if search_depth in ("basic", "advanced") else "basic",
        "include_answer": False,
    }
    if include_domains:
        payload["include_domains"] = [d for d in include_domains if d]
    if time_range in ("day", "week", "month", "year"):
        payload["time_range"] = time_range

    try:
        r = requests.post(TAVILY_URL, json=payload, timeout=30,
                          headers={"Authorization": f"Bearer {api_key}"})
        if r.status_code in (401, 403):
            return _fail("Tavily 拒绝了请求：API Key 无效或没有权限。", "auth_error", t0)
        if r.status_code == 429:
            return _fail("Tavily 限流或额度用尽，稍后再试。", "rate_limited", t0)
        r.raise_for_status()
        results = r.json().get("results", [])
    except requests.Timeout:
        return _fail("联网搜索超时。", "timeout", t0)
    except Exception as e:
        return _fail(f"联网搜索失败：{type(e).__name__}: {e}", "exec_error", t0)

    if not results:
        return _fail(f"没有搜到与「{query}」相关的结果。可换关键词、放宽 include_domains 或时间范围。",
                     "empty", t0)

    items = []
    lines = []
    for i, x in enumerate(results, 1):
        snippet = (x.get("content") or "").strip().replace("\n", " ")[:_SNIPPET_CHARS]
        item = {"title": x.get("title", ""), "url": x.get("url", ""),
                "snippet": snippet, "score": x.get("score"),
                "published_date": x.get("published_date")}
        items.append(item)
        date = f"（{item['published_date']}）" if item["published_date"] else ""
        lines.append(f"[{i}] {item['title']}{date}\n    {item['url']}\n    {snippet}")

    return {"ok": True, "content": "\n".join(lines), "error_type": None,
            "latency_ms": int((time.perf_counter() - t0) * 1000), "data": items}


if __name__ == "__main__":
    import sys
    res = web_search(" ".join(sys.argv[1:]) or "2025年中国广告行业市场规模")
    print(res["content"] if res["ok"] else f"失败[{res['error_type']}]: {res['content']}")
