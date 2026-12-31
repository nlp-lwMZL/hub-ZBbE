"""
联网搜索 Agent 命令行入口。

用法（在项目根目录下执行）：
  python web_agent/main.py "杭州今天天气怎么样？"
  python web_agent/main.py "搜索 DeepSeek 最新发布的模型，并概括特点"
  python web_agent/main.py --list-tools
  python web_agent/main.py "..." --json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web_agent import registry  # noqa: E402


def load_dotenv() -> None:
    """从当前目录 / 项目根目录 / web_agent 目录的 .env 补充环境变量（不覆盖已有值）。"""
    candidates = [
        Path.cwd() / ".env",
        ROOT / ".env",
        Path(__file__).resolve().parent / ".env",
    ]
    seen: set[Path] = set()
    for p in candidates:
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp in seen or not rp.is_file():
            continue
        seen.add(rp)
        try:
            for line in rp.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and value and key not in os.environ:
                    os.environ[key] = value
        except OSError:
            continue


def make_printer() -> callable:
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
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:200]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def list_tools() -> None:
    print("可用工具：\n")
    for spec in registry.get_specs():
        req = ", ".join(spec["required"]) or "-"
        print(f"- {spec['name']}（必填: {req}）")
        first_line = spec["description"].splitlines()[0]
        print(f"  {first_line}")
        print()


def main() -> int:
    parser = argparse.ArgumentParser(description="联网搜索 Agent（基于 ReAct 框架）")
    parser.add_argument("question", nargs="?", help="要问的问题")
    parser.add_argument("--max-steps", type=int, default=8, help="最大工具调用步数")
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    parser.add_argument("--list-tools", action="store_true", help="列出当前可用工具后退出")
    args = parser.parse_args()

    if args.list_tools:
        list_tools()
        return 0
    if not args.question:
        parser.print_help()
        return 1

    load_dotenv()

    from common import llm_client

    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        print(f"  方式一：在 {ROOT / '.env'} 写入 LLM_API_KEY=sk-xxxx（以及 LLM_BASE_URL / LLM_MODEL）")
        print("  方式二：Windows PowerShell  $env:LLM_API_KEY = \"sk-xxxx\"")
        print("  方式三：Git Bash              export LLM_API_KEY=sk-xxxx")
        return 2

    emit = (lambda _e: None) if args.json else make_printer()

    try:
        from web_agent.runner import run
        traj = asyncio.run(run(args.question, emit=emit, max_steps=args.max_steps))
    except Exception as e:
        name = type(e).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {e}")
            print("  检查 LLM_BASE_URL 是否可访问；需要额外鉴权头时用 LLM_EXTRA_HEADERS 传入。")
            return 3
        raise

    if args.json:
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
