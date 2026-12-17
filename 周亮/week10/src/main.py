"""
week10 RAG + Agent 的命令行入口。

用法：
  # 无 key 验证链路（推荐第一次跑这个）
  LLM_FAKE=1 python src/main.py ask "CVE-2021-44228 的 CVSS 评分是多少"
  LLM_FAKE=1 python src/main.py ask "SQL 注入怎么防御" --show-trace

  # 真机（需要 DEEPSEEK_API_KEY）
  export DEEPSEEK_API_KEY=sk-xxxx
  python src/main.py ask "Log4j 最近有什么新进展"
  python src/main.py ask "CVE-2021-44228 的 CVSS 评分是多少" --show-trace

  # 评测
  python src/main.py eval                    # 检索指标 + 3 组消融
  LLM_FAKE=1 python src/main.py ragas        # RAGAS 5 题

  # 无工具基线对照
  LLM_FAKE=1 python src/main.py ask "SQL 注入怎么防御" --no-tools
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
for p in (SRC, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agent import harness  # noqa: E402
from agent.tools import FunctionCallProvider  # noqa: E402


def cmd_ask(question: str, *, show_trace: bool, no_tools: bool, max_steps: int) -> None:
    provider = harness.NoToolProvider() if no_tools else FunctionCallProvider()
    label = "no_tools" if no_tools else "function_call"

    events: list[dict] = []

    def emit(e: dict) -> None:
        events.append(e)
        if e["type"] == "tool_start":
            print(f"  → 调用 {e['tool']}({json.dumps(e['args'], ensure_ascii=False)[:100]})", flush=True)
        elif e["type"] == "step":
            s = e["step"]
            print(f"    ← {s['observation'][:120].replace(chr(10), ' ')}... "
                  f"[{s['source_type'] or 'no-source'}]", flush=True)

    print(f"\n问题：{question}")
    print(f"模式：{label}" + ("（LLM_FAKE=1，未调用真实模型）" if __import__("os").getenv("LLM_FAKE") else ""))
    print("-" * 60)

    traj = asyncio.run(harness.run_agent(question, provider, max_steps=max_steps, emit=emit))

    print("-" * 60)
    print(f"\n回答：\n{traj.final_answer}")
    print(f"\n[统计] 步数={traj.step_count} 错误={traj.error_count} "
          f"耗时={traj.total_ms}ms 工具={traj.tools_used}")

    # 轨迹落盘：可回放审计
    outdir = ROOT / "outputs" / "traces"
    outdir.mkdir(parents=True, exist_ok=True)
    fn = datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
    (outdir / fn).write_text(
        json.dumps(traj.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[轨迹] {outdir / fn}")

    if show_trace:
        print("\n=== 完整轨迹 ===")
        for s in traj.steps:
            print(f"  step {s.step}: {s.tool} | ok={s.ok} | source={s.source_type} | {s.latency_ms}ms")
            print(f"    args: {json.dumps(s.args, ensure_ascii=False)[:150]}")
            print(f"    obs : {s.observation[:200].replace(chr(10), ' ')}")


def cmd_eval() -> None:
    import importlib.util
    spec = importlib.util.spec_from_file_location("eval_mod", ROOT / "evaluation" / "evaluate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    # 子脚本自己解析 sys.argv；不改的话会把主程序的 "eval" 当未知参数
    old_argv = sys.argv
    sys.argv = ["evaluate.py"]
    try:
        m.main()
    finally:
        sys.argv = old_argv


def cmd_ragas(count: int) -> None:
    import importlib.util
    spec = importlib.util.spec_from_file_location("ragas_mod", ROOT / "evaluation" / "evaluate_ragas.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    old_argv = sys.argv
    sys.argv = ["evaluate_ragas.py", "--count", str(count)]
    try:
        m.main()
    finally:
        sys.argv = old_argv


def main() -> None:
    ap = argparse.ArgumentParser(description="week10 RAG + Agent CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ask = sub.add_parser("ask", help="Agent 问答")
    p_ask.add_argument("question")
    p_ask.add_argument("--show-trace", action="store_true", help="打印完整轨迹")
    p_ask.add_argument("--no-tools", action="store_true", help="无工具基线对照")
    p_ask.add_argument("--max-steps", type=int, default=8)

    sub.add_parser("eval", help="检索评测 + 3 组消融")

    p_rg = sub.add_parser("ragas", help="RAGAS 5 题验证")
    p_rg.add_argument("--count", type=int, default=5)

    args = ap.parse_args()

    if args.cmd == "ask":
        cmd_ask(args.question, show_trace=args.show_trace,
                no_tools=args.no_tools, max_steps=args.max_steps)
    elif args.cmd == "eval":
        cmd_eval()
    elif args.cmd == "ragas":
        cmd_ragas(args.count)


if __name__ == "__main__":
    main()
