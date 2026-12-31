"""
离线自检：不打 API、不花 token，验证整条联网 RAG 链路接得通。

  python selfcheck.py

它用假响应替换掉两处真实外部调用（HTTP 与模型），检查的是**接线**而不是接口：
  - 工具层：正常命中 / 无结果 / 401 / 超长检索词 四种返回形态；
  - 循环层：模型发起 tool_call → registry.dispatch → 观察回填 → 二次调用拿到答案；
  - 注入层：观察文本里必须有编号 [1]、URL、日期——这三样缺一个，回答就没法溯源。
真实联网测试请跑 `python main.py "..." --search-only`（只花一次检索费）。
"""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Windows 控制台默认 GBK，打印中文摘要会直接 UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from common import llm_client  # noqa: E402
from harness import react  # noqa: E402
from tools import http_utils, web_search  # noqa: E402
from runner import WebRagProvider  # noqa: E402

FAKE_RESULTS = {
    "results": [
        {
            "rerank_score": 2.4, "title": "冰岛人口突破 40 万",
            "url": "https://example.com/a", "snippet": "2024 年冰岛人口 40.46 万。",
            "summary": "华经产业研究院数据显示：2024 年冰岛人口总数为 40.46 万人，比上年增加 1.13 万。" * 3,
            "content": "", "site_name": "华经情报网", "site_icon": None,
            "date": "2025-10-15T16:00:00+00:00", "authority": 3,
        },
        {
            "rerank_score": 1.1, "title": "Statistics Iceland",
            "url": "https://example.com/b", "snippet": "官方统计。", "summary": "官方口径 39.4 万。",
            "content": "", "site_name": None, "site_icon": None, "date": None, "authority": -1,
        },
    ]
}

passed, failed = [], []


def check(name: str, cond: bool, detail: str = "") -> None:
    (passed if cond else failed).append(name)
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail and not cond else ""))


def fake_http(payload: dict, ok: bool = True, error: str = "", latency: int = 120):
    def _post(url, payload_req, timeout):
        return http_utils.HttpResult(ok=ok, data=json.dumps(payload, ensure_ascii=False),
                                     error_type=None if ok else "exec_error",
                                     error=error, latency_ms=latency)
    return _post


def test_tool_ok():
    print("\n[1] 工具层：正常命中")
    original, web_search._post = web_search._post, fake_http(FAKE_RESULTS)
    try:
        res = web_search.web_search("冰岛 人口 2026", count=5)
    finally:
        web_search._post = original
    check("ok=True", res["ok"], str(res["error_type"]))
    check("带编号 [1]", "[1]" in res["content"])
    check("带 URL", "https://example.com/a" in res["content"])
    check("带日期", "2025-10-15" in res["content"])
    check("带相关性阈值提示", "优质" in res["content"])
    check("摘要被截断", len(res["content"]) < 6000, f"长度 {len(res['content'])}")
    check("data 保留原始条数", len(res["data"]) == 2)


def test_tool_empty():
    print("\n[2] 工具层：搜到了但没有结果（empty，不是故障）")
    original, web_search._post = web_search._post, fake_http({"results": []})
    try:
        res = web_search.web_search("一个不存在的词 abcdefg")
    finally:
        web_search._post = original
    check("error_type=empty", res["error_type"] == "empty", str(res["error_type"]))
    check("给了下一步", "下一步" in res["content"])


def test_tool_401():
    print("\n[3] 工具层：401 要说清是配置问题，不是「没有这个数据」")
    original, web_search._post = web_search._post, fake_http({}, ok=False, error="HTTP 401")
    try:
        res = web_search.web_search("冰岛 人口")
    finally:
        web_search._post = original
    check("error_type=exec_error", res["error_type"] == "exec_error", str(res["error_type"]))
    check("提到 Key", "Key" in res["content"] or "余额" in res["content"])


def test_tool_long_query():
    print("\n[4] 工具层：超过 128 字的检索词要截断，不能直接 400")
    seen = {}

    def _post(url, payload_req, timeout):
        body = payload_req.decode("utf-8") if isinstance(payload_req, bytes) else json.dumps(payload_req)
        seen["query"] = json.loads(body)["query"]
        return http_utils.HttpResult(ok=True, data=json.dumps({"results": []}),
                                     error_type=None, error="", latency_ms=100)

    original, web_search._post = web_search._post, _post
    try:
        web_search.web_search("请" * 200)
    finally:
        web_search._post = original
    check("传给接口的 query ≤128 字", len(seen["query"]) <= 128, str(len(seen["query"])))


def test_agent_loop():
    print("\n[5] 循环层：一次 tool_call 往返")
    calls = {"n": 0}

    def fake_chat(messages, tools=None, temperature=0.0):
        calls["n"] += 1
        usage = {"prompt": 100, "completion": 20}
        if calls["n"] == 1:
            tc = SimpleNamespace(id="c1", function=SimpleNamespace(
                name="web_search", arguments=json.dumps({"query": "冰岛 人口"}, ensure_ascii=False)))
            return SimpleNamespace(content="先搜一下。", tool_calls=[tc]), usage
        has_tool_msg = any(m.get("role") == "tool" for m in messages)
        if not has_tool_msg:
            return SimpleNamespace(content="（没有回填观察）", tool_calls=None), usage
        obs = [m for m in messages if m.get("role") == "tool"][0]["content"]
        return SimpleNamespace(content=f"约 40 万 [1]\n\n引用：{obs[:40]}", tool_calls=None), usage

    original_http, original_chat = web_search._post, llm_client.chat
    web_search._post, llm_client.chat = fake_http(FAKE_RESULTS), fake_chat
    try:
        traj = asyncio.run(react.run_agent("冰岛现在有多少人", WebRagProvider(), max_steps=4))
    finally:
        web_search._post, llm_client.chat = original_http, original_chat

    check("调了两次模型", calls["n"] == 2, str(calls["n"]))
    check("轨迹有 1 步", traj.step_count == 1, str(traj.step_count))
    check("该步成功", traj.steps and traj.steps[0].ok)
    check("观察进了消息序列", traj.steps and "https://example.com/a" in traj.steps[0].observation)
    check("有最终答案", traj.final_answer.startswith("约 40 万"), traj.final_answer)


def test_registry():
    print("\n[6] 注册表：schema 形状与未知工具兜底")
    from tools import registry
    schema = registry.get_python_schema()
    check("只暴露 1 个工具", len(schema) == 1)
    check("OpenAI 外层齐全", schema[0]["type"] == "function" and "function" in schema[0])
    check("有 required", registry.get_specs()[0]["required"] == ["query"])
    check("描述写了什么时候别用", "不要用于" in schema[0]["function"]["description"])
    bad = registry.dispatch("nope", {})
    check("未知工具不抛异常", bad["ok"] is False and bad["error_type"] == "exec_error")
    bad2 = registry.dispatch("web_search", {"not_a_param": 1})
    check("参数不匹配也不抛", bad2["ok"] is False, str(bad2)[:60])


if __name__ == "__main__":
    print("=" * 60)
    print("联网 RAG 离线自检（不打 API）")
    print("=" * 60)
    for fn in (test_tool_ok, test_tool_empty, test_tool_401,
               test_tool_long_query, test_agent_loop, test_registry):
        fn()
    print("\n" + "=" * 60)
    print(f"通过 {len(passed)} / 失败 {len(failed)}")
    if failed:
        for n in failed:
            print("  - " + n)
    sys.exit(1 if failed else 0)
