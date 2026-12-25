"""命令行入口：DeepSeek 驱动的计算器 Agent（走 openai SDK）。

用法::

    set DEEPSEEK_API_KEY=sk-...    # Windows（bash 用 export）
    python main.py                 # 有 Key 就用 DeepSeek，没有就回退到规则策略
    python main.py --policy rules  # 强制离线规则策略
    python main.py --demo          # 内置演示
    python main.py --diagram       # 打印状态机的 Mermaid 图
    python main.py --quiet         # 只看答案，不看迁移轨迹

要换成别的 OpenAI 兼容服务（OpenAI、通义、vLLM……）::

    set DEEPSEEK_BASE_URL=https://api.openai.com/v1
    set DEEPSEEK_MODEL=gpt-4o-mini
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# src 布局：让 `python main.py` 直接找到 src/ 下的 calculator 包（等价于 PYTHONPATH=src）
_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from calculator import (  # noqa: E402  （必须在 sys.path 调整之后导入）
    Agent,
    LLMError,
    OpenAIConfig,
    OpenAIPolicy,
    RuleBasedPolicy,
    ToolRegistry,
    build_default_registry,
)

DEMO_QUESTIONS = (
    "帮我算一下 (12+8)*3/4 等于多少",
    "2的10次方是多少",
    "sqrt(2) * sqrt(2) 等于几？",
    "100 / 0 等于多少",
    "你好，你会做什么？",
)

EXIT_WORDS = {"exit", "quit", "q", "退出", "再见"}


def _fix_console_streams() -> None:
    """控制台编码不支持某些字符时，替换掉而不是崩溃。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):  # pragma: no cover - 非终端环境
            pass


def build_policy(args: argparse.Namespace, registry: ToolRegistry):
    """按 --policy 选策略；auto 模式下没有 Key 就自动回退到规则策略。"""
    if args.policy == "rules":
        return RuleBasedPolicy(), "规则策略（不调用模型）"

    try:
        config = OpenAIConfig.from_env(
            api_key=args.api_key,
            model=args.model,
            base_url=args.base_url,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            extra_body={"thinking": {"type": "enabled"}} if args.thinking else None,
        )
    except LLMError as exc:
        if args.policy == "llm":
            print(f"[x] {exc}", file=sys.stderr)
            raise SystemExit(2) from None
        print(f"[!] {exc}")
        print("[!] 已自动回退到规则策略（离线也能算）；想强制用模型请加 --policy llm。")
        return RuleBasedPolicy(), "规则策略（未配置 API Key）"

    return OpenAIPolicy(config, registry), f"DeepSeek {config.model}"


def ask(agent: Agent, question: str) -> None:
    print(f"问 > {question}")
    result = agent.run(question)  # 迁移轨迹会在执行过程中打印
    print(f"答 > {result.answer}")
    print(f"   状态轨迹：{' -> '.join(result.transition_path())}")
    print()


def run_demo(agent: Agent) -> None:
    print("=" * 64)
    print("内置演示")
    print("=" * 64)
    for question in DEMO_QUESTIONS:
        ask(agent, question)


def repl(agent: Agent) -> None:
    print("=" * 64)
    print("简易计算器 Agent（有限状态机驱动）")
    print("试试：(12+8)*3/4、2的10次方、sqrt(2)*sqrt(2)；输入 exit 退出")
    print("=" * 64)
    while True:
        try:
            line = input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.lower() in EXIT_WORDS:
            break
        result = agent.run(line)
        print(f"答 > {result.answer}")
        print(f"   状态轨迹：{' -> '.join(result.transition_path())}")
        print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="状态机驱动的计算器 Agent（DeepSeek 决策）")
    parser.add_argument(
        "--policy",
        choices=("auto", "llm", "rules"),
        default="auto",
        help="auto=有 Key 用 DeepSeek，否则用规则策略（默认）；llm=强制模型；rules=纯规则",
    )
    parser.add_argument("--api-key", default=None, help="DeepSeek API Key，建议改用环境变量 DEEPSEEK_API_KEY")
    parser.add_argument("--model", default=None, help="模型名，默认 deepseek-flash（也可用 DEEPSEEK_MODEL）")
    parser.add_argument(
        "--base-url",
        default=None,
        help="接口地址，默认 https://api.deepseek.com（也可用 DEEPSEEK_BASE_URL）",
    )
    parser.add_argument("--max-tokens", type=int, default=None, help="限制单次回复的 token 数")
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="给兼容服务传 thinking 开启思考（仅 DeepSeek 等支持该字段的服务）",
    )
    parser.add_argument("--timeout", type=float, default=60.0, help="单次请求超时秒数")
    parser.add_argument("--demo", action="store_true", help="运行内置演示后退出")
    parser.add_argument("--quiet", action="store_true", help="不打印状态迁移轨迹")
    parser.add_argument("--diagram", action="store_true", help="打印 Mermaid 状态图后退出")
    parser.add_argument("--max-steps", type=int, default=5, help="单轮最多工具调用次数")
    args = parser.parse_args(argv)

    _fix_console_streams()

    registry = build_default_registry()

    if args.diagram:
        print(Agent(registry).fsm.to_mermaid())
        return 0

    policy, label = build_policy(args, registry)
    agent = Agent(registry, policy, max_steps=args.max_steps, verbose=not args.quiet)

    print(f"已注册工具：{', '.join(registry.names())}")
    print(f"决策策略：{label}")
    if isinstance(policy, OpenAIPolicy):
        print(f"接口地址：{policy.config.endpoint}")
    print()

    if args.demo:
        run_demo(agent)
        return 0

    repl(agent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
