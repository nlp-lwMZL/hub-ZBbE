"""命令行入口：DeepSeek 驱动的 Agent（计算器 + 联网搜索 + 子代理，走 openai SDK）。

用法::

    set DEEPSEEK_API_KEY=sk-...    # Windows（bash 用 export）
    python main.py                 # 必须配置 Key，没有 Key 会报错退出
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
    TRANSITIONS,
    Agent,
    AgentState,
    LLMError,
    OpenAIConfig,
    OpenAIPolicy,
    StateMachine,
    ToolRegistry,
    build_default_registry,
)

DEMO_QUESTIONS = (
    "帮我算一下 (12+8)*3/4 等于多少",
    "2的10次方是多少",
    "100 / 0 等于多少",
    "帮我搜索一下 DeepSeek 最近有什么新动态",
    "请派发一个子代理，独立计算 (12+8)*3/4 和 2**10，然后汇总结果",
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


def load_config(args: argparse.Namespace) -> OpenAIConfig:
    """从命令行/环境变量读取模型配置；没有 API Key 时直接报错退出（无规则兜底）。"""
    try:
        return OpenAIConfig.from_env(
            api_key=args.api_key,
            model=args.model,
            base_url=args.base_url,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            extra_body={"thinking": {"type": "enabled"}} if args.thinking else None,
        )
    except LLMError as exc:
        print(f"[x] {exc}", file=sys.stderr)
        raise SystemExit(2) from None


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
    print("简易 Agent（有限状态机驱动）")
    print("可以算数、联网搜索，也可以把复杂任务派发给子代理；输入 exit 退出")
    print("试试：(12+8)*3/4、2的10次方、帮我搜索一下今天的新闻")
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
    parser = argparse.ArgumentParser(description="状态机驱动的 Agent（计算器 + 联网搜索）")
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

    if args.diagram:
        print(StateMachine(AgentState.IDLE, TRANSITIONS).to_mermaid())
        return 0

    config = load_config(args)

    def policy_factory(child_registry: ToolRegistry) -> OpenAIPolicy:
        return OpenAIPolicy(config, child_registry)

    registry = build_default_registry(subagent_policy_factory=policy_factory)
    policy = OpenAIPolicy(config, registry)
    agent = Agent(registry, policy, max_steps=args.max_steps, verbose=not args.quiet)

    print(f"已注册工具：{', '.join(registry.names())}")
    print(f"决策策略：DeepSeek {config.model}")
    print(f"接口地址：{config.endpoint}")
    print()

    if args.demo:
        run_demo(agent)
        return 0

    repl(agent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
