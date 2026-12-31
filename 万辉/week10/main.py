"""
联网 RAG 命令行入口。

用法：
  python main.py "冰岛现在有多少人" --search-only      # 只验工具，不调模型、不花 token
  python main.py "冰岛现在有多少人"
  python main.py "2026 年诺贝尔物理学奖得主是谁" --baseline   # 不接搜索的对照（看模型编什么）
  python main.py "DeepSeek V4 发布了什么" --json
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Windows 控制台默认 GBK，打印中文检索结果会 UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def make_printer() -> callable:
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[模式] {event['mode']}    [工具] {', '.join(event['tools']) or '（无）'}\n")
        elif etype == "tool_start":
            print(f"  → 第 {event['step']} 步  {event['tool']}  {event.get('args') or {}}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:180]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def search_only(query: str, count: int, read_top: int) -> int:
    """绕开模型直接调工具：验 key、验网络、验返回结构，一次只要几毛钱以内的检索费。"""
    from tools import web_search

    res = web_search.web_search(query, count=count, read_top=read_top)
    print(f"[ok={res['ok']}] {res['latency_ms']}ms  error_type={res['error_type']}")
    print(res["content"])
    rows = res.get("data") or []
    if rows:
        print(f"\n[字段核对] 首条：rerank_score={rows[0]['rerank_score']} "
              f"authority={rows[0]['authority']} date={rows[0]['date']!r} "
              f"正文长度={len(rows[0]['content'])} summary长度={len(rows[0]['summary'])}")
    return 0 if res["ok"] else 3


def main() -> int:
    parser = argparse.ArgumentParser(description="联网 RAG（DeepSeek Search/Fetch + ReAct）")
    parser.add_argument("question", help="要问的问题（--search-only 时当检索词用）")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--count", type=int, default=5, help="检索条数（--search-only 用）")
    parser.add_argument("--read-top", type=int, default=0, help="抓几条正文（--search-only 用，≤3）")
    parser.add_argument("--baseline", action="store_true", help="不接搜索工具，看模型凭记忆怎么答")
    parser.add_argument("--search-only", action="store_true", help="只调一次联网工具，不调模型")
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    args = parser.parse_args()

    if not (os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")):
        print("[配置错误] 未设置 LLM_API_KEY / DEEPSEEK_API_KEY。")
        print('  当前 PowerShell:  $env:LLM_API_KEY = "sk-xxxx"      # 只填这一个即可，两处共用')
        print('  永久生效(重开窗口后):  setx LLM_API_KEY "sk-xxxx"')
        print("  注意：联网接口只认 DeepSeek 官方 key；模型若走别的网关，另设 DEEPSEEK_API_KEY。")
        return 2

    if args.search_only:
        return search_only(args.question, args.count, args.read_top)

    from common import llm_client

    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        return 2

    from runner import BaselineProvider, WebRagProvider, run

    provider = BaselineProvider() if args.baseline else WebRagProvider()
    emit = (lambda _e: None) if args.json else make_printer()

    try:
        traj = asyncio.run(run(args.question, emit=emit, max_steps=args.max_steps,
                               provider=provider))
    except Exception as e:
        name = type(e).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {e}")
            print("  检查：① LLM_BASE_URL 是否可达；② 网关需要额外头时用 LLM_EXTRA_HEADERS 传；")
            print("        ③ 先用 --search-only 单独验联网接口通不通。")
            return 3
        raise

    if args.json:
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
