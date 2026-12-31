"""
统一入口：在终端里跑一次 Agent 问答，并打印轨迹。

用法：
  python main.py "萤石网络2024年的营业收入是多少"
  python main.py "对比五家 2024 年营业收入" --mode cli
  python main.py "五家的研发投入占比" --mode mcp

三种模式共用同一套工具、同一个循环、同一份轨迹，只是接入方式不同：
  function_call  工具 schema 随请求发给模型，调用在进程内执行（默认）
  cli            只给模型一段「怎么敲命令」的说明，工具在子进程里执行
  mcp            工具由独立的 MCP 服务进程声明，跨进程调用

说明：
  - 命令行只跑「不压缩、不注入记忆」的最简循环；要看上下文管理，请用网页服务。
  - 工具都是本地计算，不联网；模型调用需要先配好环境变量。
  - recall_result 只在进程内的接法（function_call）下可用：外置结果存在当前进程的内存里，
    另外两种接法的工具跑在别的进程中，拿不到它。
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODES = ("function_call", "cli", "mcp")


def make_printer() -> callable:
    """命令行下的轨迹打印：每步一行，失败步骤标出 error_type。"""
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[模式] {event['mode']}    [工具] {', '.join(event['tools'])}\n")
        elif etype == "tool_start":
            args = event.get("args") or {}
            print(f"  → 第 {event['step']} 步  {event['tool']}  {args}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:160]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            # total_tokens 是最后一次模型调用的用量，不是整轮累计：
            # 每一步的用量在 t['steps'][i]['tokens'] 里。
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / 末次调用 token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def main() -> int:
    parser = argparse.ArgumentParser(description="投研 Agent 命令行")
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--mode", choices=MODES, default="function_call",
                        help="工具的接入方式：function_call（默认）/ cli / mcp")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    args = parser.parse_args()

    # 先确认模型配置有没有配好。
    # 客户端是懒加载的：不预检的话，「没配 Key」会在十几层调用栈之后才炸，
    # 学生看到的是 traceback —— 其实只需要一句「去设环境变量」。
    from common import llm_client

    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        print("  Windows PowerShell:  $env:LLM_API_KEY = \"sk-xxxx\"")
        print("  macOS / Linux:       export LLM_API_KEY=sk-xxxx")
        return 2

    emit = (lambda _e: None) if args.json else make_printer()

    try:
        if args.mode == "function_call":
            from modes.function_call.runner import run as run_fc
            traj = asyncio.run(run_fc(args.question, emit=emit, max_steps=args.max_steps))
        elif args.mode == "cli":
            from modes.cli.runner import run as run_cli
            traj = asyncio.run(run_cli(args.question, emit=emit, max_steps=args.max_steps))
        else:
            from modes.mcp.runner import run as run_mcp
            traj = run_mcp(args.question, emit=emit, max_steps=args.max_steps)
    except Exception as e:
        # 网络类错误单独给提示：有的网络会对模型接口做拦截，
        # 报错是 SSLEOFError / 证书不对，看起来像代码问题，其实是网络限制。
        name = type(e).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {e}")
            print("  检查：① LLM_BASE_URL 指向的地址在当前网络下能不能访问；")
            print("        ② 需要额外鉴权头的网关，用 LLM_EXTRA_HEADERS 传；")
            print("        ③ 只想验证工具本身，可以直接敲命令，例如")
            print("           python modes/cli/toolcli.py read-section --company 萤石网络 --year 2024 --section 管理层讨论")
            return 3
        raise

    if args.json:
        import json
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
