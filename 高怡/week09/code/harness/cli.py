"""Agent 框架 CLI 入口。

用法示例：
  # 离线 ollama + function_call，最多 8 步
  python -m harness.cli --query "推荐一只低风险债券基金" --tool function_call --model ollama --max-steps 8

  # 在线 deepseek + mcp，轨迹输出到指定文件
  python -m harness.cli --query "新能源主题基金" --tool mcp --model deepseek --trace-output runs/test.jsonl --echo

  # cli 模式（subprocess 跑工具）
  python -m harness.cli --query "消费行业基金" --tool cli --model ollama
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# 保证项目根在 sys.path（无论从哪 cd 过来执行都能 import 到各 package）
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fund_agent",
        description="基金服务 Agent 框架——支持 function_call / cli / mcp 三种工具调用模式，ollama / deepseek 两种 LLM",
    )

    # ----- 核心 -----
    p.add_argument("--query", "-q", required=True, help="用户的基金需求描述")
    p.add_argument("--tool", "-t", choices=["function_call", "cli", "mcp"],
                   default="function_call", help="工具调用方式（默认 function_call）")
    p.add_argument("--model", "-m", choices=["ollama", "deepseek"],
                   default="ollama", help="大模型后端（默认 ollama）")
    p.add_argument("--max-steps", "-s", type=int, default=10,
                   help="Agent 最大循环步数，防止死循环（默认 10）")
    p.add_argument("--grounding-guard", choices=["off", "repair", "strip"], default="off",
                   help="返回前的数字溯源闸门：off=关闭（默认）；"
                        "repair=让模型重写去掉无出处数字（失败则删除）；"
                        "strip=直接删除无出处数字")

    # ----- LLM 细节 -----
    p.add_argument("--ollama-model", default="qwen3:4b", help="ollama 模型名（默认 qwen3:4b）")
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="ollama base_url")
    p.add_argument("--deepseek-model", default="deepseek-flash", help="deepseek 模型名（默认 deepseek-flash）")
    p.add_argument("--deepseek-url", default="https://api.deepseek.com/v1", help="deepseek base_url")
    p.add_argument("--deepseek-api-key", default=None,
                   help="deepseek API key，也可设环境变量 DEEPSEEK_API_KEY")
    p.add_argument("--temperature", type=float, default=0.1, help="LLM temperature（默认 0.1）")

    # ----- 轨迹 -----
    p.add_argument("--trace-output", default=None,
                   help="轨迹 JSONL 输出路径（默认自动生成到 runs/）")
    p.add_argument("--echo", action="store_true", help="运行时同时 print 轨迹到 stdout")
    p.add_argument("--no-trace", action="store_true",
                   help="不写轨迹文件（仅调试）")

    # ----- 安全 & 执行控制 -----
    p.add_argument("--tool-names", nargs="*", default=None,
                   help="允许调用的工具白名单（不传则用 registry 全部，显式传则严格白名单）")
    p.add_argument("--tool-timeout", type=float, default=60.0,
                   help="CLI 模式下单次工具调用超时秒数（默认 60）")
    p.add_argument("--no-tools", action="store_true",
                   help="完全禁用工具：LLM 看不到任何工具，只能用已有知识回答。"
                        "等效于 --tool-names ''，用于测试无工具场景下 LLM 的行为")

    # ----- 其他 -----
    p.add_argument("--system-prompt", default=None,
                   help="自定义 system prompt，不传则用默认")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # 1. 组装 llm_kwargs
    llm_kwargs: dict = {"temperature": args.temperature}
    if args.model == "ollama":
        llm_kwargs["model"] = args.ollama_model
        llm_kwargs["base_url"] = args.ollama_url
    elif args.model == "deepseek":
        llm_kwargs["model"] = args.deepseek_model
        llm_kwargs["base_url"] = args.deepseek_url
        if args.deepseek_api_key:
            llm_kwargs["api_key"] = args.deepseek_api_key
        elif not os.environ.get("DEEPSEEK_API_KEY"):
            print("[warn] 未设置 DEEPSEEK_API_KEY 也未传 --deepseek-api-key，"
                  "将尝试从环境变量读取。如果失败会报错。", file=sys.stderr)

    # 2. 轨迹路径
    trace_output = None if args.no_trace else args.trace_output

    # 3. 构造 Agent
    from harness.agent import Agent, DEFAULT_SYSTEM_PROMPT

    # 白名单提示：用户显式传了 --tool-names 时说明是严格白名单模式
    from tools.registry import get_registry
    reg = get_registry()

    # --no-tools 优先：显式覆盖 tool_names 为空白名单
    tool_names_arg = [] if args.no_tools else args.tool_names
    if tool_names_arg is not None:
        unknown = set(tool_names_arg) - set(reg.list_tools())
        if unknown:
            print(f"[warn] 以下工具不在 registry 注册列表中，会被 Agent 安全拦截：{sorted(unknown)}",
                  file=sys.stderr)

    agent = Agent(
        tool_mode=args.tool,
        model_mode=args.model,
        max_steps=args.max_steps,
        system_prompt=args.system_prompt or DEFAULT_SYSTEM_PROMPT,
        llm_kwargs=llm_kwargs,
        trace_output=trace_output,
        trace_echo=args.echo,
        tool_names=tool_names_arg,
        cli_timeout=args.tool_timeout,
        grounding_guard=args.grounding_guard,
    )

    # 4. 运行
    if args.no_tools:
        allowed_text = "无可用工具（--no-tools）"
    elif tool_names_arg:
        allowed_text = f"工具白名单={tool_names_arg}"
    else:
        allowed_text = f"全部已注册工具={reg.list_tools()}"
    print(f"[agent start] tool={args.tool}  model={args.model}/{llm_kwargs.get('model','')}  "
          f"max_steps={args.max_steps}  cli_timeout={args.tool_timeout}s  {allowed_text}  "
          f"query={args.query}")
    answer = agent.run(args.query)

    print("\n" + "=" * 60)
    print("Agent 最终回答：")
    print("=" * 60)
    print(answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
