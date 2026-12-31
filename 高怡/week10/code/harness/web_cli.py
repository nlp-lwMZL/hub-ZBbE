"""联网 Agent 命令行入口（harness/agents/web_cli.py）。

用法：
  python -m harness.agents.web_cli "美的集团和格力电器2025年三季报营业收入对比"
  python -m harness.agents.web_cli --interactive
  python -m harness.agents.web_cli --max-steps 4 --search-thinking enabled "宁德时代2025年研发投入"
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

from harness.agent import BaseAgent
from harness.agents.web_agent import DEFAULT_MODEL, WebAgent
from harness.cli import BaseCLI, run_cli

# 保证项目根在 sys.path（无论从哪 cd 过来执行都能 import 到各 package）
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class WebCLI(BaseCLI):
    agent_cls = WebAgent
    prog = "web_cli"
    description = "联网 Agent——function calling + 多轮检索循环"
    default_max_steps = 8
    question_help = "需要联网核实的问题"

    def add_args(self, parser) -> None:
        parser.add_argument("--model", default=DEFAULT_MODEL, help=f"模型名，默认 {DEFAULT_MODEL}")
        parser.add_argument("--tools", default="web_search",
                            help="启用的工具，逗号分隔（当前只有 web_search）")
        parser.add_argument("--temperature", type=float, default=0.1)
        parser.add_argument("--search-thinking", default="disabled", choices=["disabled", "enabled"],
                            help="内置检索是否开思考（默认 disabled=只做一轮摘要检索）")
        parser.add_argument("--out", default=None,
                            help="输出目录（默认 output/webagent/<时间戳>/）")

    def build_agent(self, args) -> BaseAgent:
        tools = [t.strip() for t in args.tools.split(",")] if args.tools else None
        # 输出目录由 CLI（上层）决定；默认按时戳分目录，避免覆盖历史结果
        out_dir = args.out or str(
            Path("output") / "webagent" / datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        return WebAgent(
            model=args.model,
            search_thinking=args.search_thinking,
            temperature=args.temperature,
            max_steps=args.max_steps,
            out_dir=out_dir,
            trace_echo=args.echo_trace,
            tool_names=tools,
        )

    def ask(self, agent: BaseAgent, text: str) -> str:
        return agent.render(agent.run_detail(text))

    def before_run(self, agent: BaseAgent, args) -> None:
        print(f"[agent start] model={args.model}  tools={args.tools}  "
              f"max_steps={args.max_steps}  search_thinking={args.search_thinking}  "
              f"out={agent.out_dir}")


if __name__ == "__main__":
    sys.exit(run_cli(WebCLI()))
