# -*- coding: utf-8 -*-
"""
命令行入口：在终端里跑一次 Agent 问答，并打印完整轨迹。

这是从课上 main.py 精简出来的最小版：
  · 只保留 Function Call 一种接法——CLI 要子进程、MCP 要独立 server，
    它们属于「接入方式的对比」，不是本次作业的最小运行集；
  · 去掉 --mock：本项目的两个工具都是本地执行（模型推理 / 算术），
    没有需要回放的 HTTP 样例。

用法：
    python main.py "先判断这句外文是哪种语言：'El Banco Central elevó las tasas de interés.'，再算 1480*300*(1+0.005)"
    python main.py "..." --json
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def make_printer() -> callable:
    """命令行下的轨迹打印：每步一行，失败步骤标出 error_type。"""
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[模式] {event['mode']}    [工具] {', '.join(event['tools'])}\n")
        elif etype == "tool_start":
            print(f"  → 第 {event['step']} 步  {event['tool']}  {event.get('args') or {}}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:160]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def main() -> int:
    parser = argparse.ArgumentParser(description="最小 Agent：语种识别 + 计算器")
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    args = parser.parse_args()

    # 先确认模型配置有没有配好。客户端是懒加载的：不预检的话，
    # 「没配 Key」会在十几层调用栈之后才炸，学生看到的是 traceback。
    from common import llm_client

    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        print('  Windows PowerShell:  $env:LLM_API_KEY = "sk-xxxx"')
        print("  macOS / Linux:       export LLM_API_KEY=sk-xxxx")
        return 2

    emit = (lambda _e: None) if args.json else make_printer()

    try:
        from modes.function_call.runner import run
        traj = asyncio.run(run(args.question, emit=emit, max_steps=args.max_steps))
    except Exception as e:
        # 网络类错误单独给提示：看起来像代码问题，其实是网络/网关限制。
        name = type(e).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {e}")
            print("  检查 LLM_BASE_URL 是否能访问；需要额外请求头的网关用 LLM_EXTRA_HEADERS 传。")
            print("  只想验证工具与循环，可以先跑 python offline_selfcheck.py（不联网）。")
            return 3
        raise

    if args.json:
        import json
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
