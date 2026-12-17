"""
工具冒烟测试：不调用 LLM，直接验证 4 个工具能否联网工作。

用法（在项目根目录下执行）：
  python web_agent/smoke_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web_agent import registry  # noqa: E402


def show(name: str, args: dict) -> dict:
    res = registry.dispatch(name, args)
    status = "OK" if res.get("ok") else f"FAIL({res.get('error_type')})"
    body = (res.get("content") or "").replace("\n", " | ")
    print(f"[{status}] {name}{args}  {res.get('latency_ms', 0)}ms")
    print("   " + body[:240])
    print()
    return res


def main() -> int:
    results = []
    r = show("calculate", {"expression": "(1469.65-1400)/1400*100"})
    results.append(r["ok"])
    r = show("calculate", {"expression": "1/0"})
    results.append(not r["ok"])  # 预期失败
    r = show("get_weather", {"city": "北京", "days": 2})
    results.append(r["ok"])
    r = show("web_search", {"query": "海康威视 2024年 营业收入", "limit": 3})
    results.append(r["ok"])
    # 抓取用稳定的测试页；搜索结果的第一个页面可能依赖 JS 渲染或因反爬拿不到正文
    r = show("fetch_webpage", {"url": "https://example.com", "max_chars": 500})
    results.append(r["ok"])
    if r["ok"]:
        # 从搜索结果里挑一个页面抓取（失败不影响冒烟通过）
        search_res = registry.dispatch("web_search", {"query": "DeepSeek API 更新日志", "limit": 3})
        if search_res.get("ok") and search_res.get("data"):
            show("fetch_webpage", {"url": search_res["data"][0]["url"], "max_chars": 300})
    passed = sum(1 for x in results if x)
    print(f"冒烟测试：{passed}/{len(results)} 项通过")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
