"""入口：启动网页工作台，或在终端里跑一次 Agent 问答并打印轨迹。

用法：
  python main.py --serve
  python main.py "场景 whtest1 最近一批结果怎么样"
  python main.py "场景 whtest1 最近一批结果怎么样" --mode cli
  python main.py "场景 whtest1 最近一批结果怎么样" --mode mcp --json

三种模式共用同一套工具目录、同一个 ReAct 循环和同一份轨迹，只是接入方式不同：
  function_call  工具 schema 随请求发给模型，调用在进程内执行（默认）
  cli            只给模型一个 run_cli 命令工具，子进程执行白名单子命令
  mcp            工具由 test-mcp 服务进程声明，跨进程调用
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from agent_lab.common import llm  # noqa: E402
from agent_lab.providers.factory import MODES, run_with_mode  # noqa: E402


def make_printer():
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[模式] {event['mode']}    [工具] {', '.join(event['tools'])}\n")
        elif etype == "meta":
            print(f"[模型] {event.get('model')}    [Prompt] {event.get('prompt_version')}")
        elif etype == "tool_start":
            print(f"  → 第 {event['step']} 步  {event['tool']}  {event.get('args') or {}}")
        elif etype == "step":
            flag = "OK " if event.get("ok") else f"ERR({event.get('error_type')})"
            body = (event.get("observation") or "").replace("\n", " | ")
            print(f"    [{flag}] {int(event.get('latency_ms') or 0):>5}ms  {body[:200]}")
        elif etype == "final":
            print(f"\n[答案]\n{event.get('content') or ''}")
        elif etype == "summary":
            print(
                f"\n[统计] {event.get('steps')} 步 / "
                f"tokens {event.get('tokens_in')}+{event.get('tokens_out')} / "
                f"{event.get('latency_ms')}ms"
            )
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def serve(host: str, port: int) -> int:
    import uvicorn

    print(f"agent_lab 工作台：http://{host}:{port}")
    uvicorn.run("agent_lab.service.app:app", host=host, port=port, log_level="info")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="性能测试投研工作台")
    parser.add_argument("question", nargs="?", help="要问的问题（--serve 时不需要）")
    parser.add_argument("--serve", action="store_true", help="启动网页工作台（默认端口 8620）")
    parser.add_argument("--host", default="127.0.0.1", help="网页服务监听地址")
    parser.add_argument("--port", type=int, default=None, help="网页服务端口（默认读 AGENT_LAB_PORT）")
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="function_call",
        help="工具接入方式：function_call（默认）/ cli / mcp",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="最大工具调用步数（默认读 MAX_STEPS）")
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    args = parser.parse_args()

    if args.serve:
        port = args.port or int(os.getenv("AGENT_LAB_PORT", "8620"))
        return serve(args.host, port)
    if not args.question:
        parser.error("需要提供 question，或使用 --serve 启动网页工作台")

    # 懒加载客户端不预检的话，没配 Key 会在调用栈深处才炸
    try:
        llm.get_client()
    except llm.LLMError as exc:
        print(f"[配置错误] {exc.message}")
        print('  Windows PowerShell:  $env:LLM_API_KEY = "sk-xxxx"')
        print("  macOS / Linux:       export LLM_API_KEY=sk-xxxx")
        return 2

    emit = (lambda _event: None) if args.json else make_printer()
    try:
        traj = asyncio.run(run_with_mode(
            args.question,
            args.mode,
            emit=emit,
            max_steps=args.max_steps,
        ))
    except llm.LLMError as exc:
        if exc.code in {"timeout", "transport"}:
            print(f"\n[网络错误] {exc.code}: {exc.message}")
            print("  检查：LLM_BASE_URL 当前网络能否访问、LLM_EXTRA_HEADERS 是否需要配置")
            return 3
        if exc.code == "config":
            print(f"[配置错误] {exc.message}")
            return 2
        print(f"[LLM 错误] {exc.code}: {exc.message}")
        return 3
    except Exception as exc:
        print(f"\n[错误] {type(exc).__name__}: {exc}")
        if args.mode == "mcp":
            print("  检查：test-mcp 是否已在 8600 启动，MCP_API_KEY / MCP_URL 是否正确")
        elif args.mode in {"function_call", "cli"}:
            print("  检查：test-agent 是否已在 8586 启动，TEST_AGENT_BASE_URL / SERVICE_TOKEN 是否正确")
        return 1

    if args.json:
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
