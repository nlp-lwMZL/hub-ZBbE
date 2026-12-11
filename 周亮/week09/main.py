"""本地代码库与开发助手：命令行 REPL 入口。"""

import asyncio
from pathlib import Path

import llm
import trace
from message import Trajectory
from react import run_agent
from tools.cli import CliProvider
from tools.fc import FunctionCallingProvider
from tools.mcp import mcp_provider

BANNER = """\
本地代码库与开发助手（ReAct Agent）
工具来源：
  [Function Calling] get_current_time() - 返回当前本地日期和时间
                     get_env_var(name) - 读取指定的环境变量
                     save_report_to_markdown(filename, content) - 写入 Markdown 报告
                     calculation(formula) - 计算数学表达式（如 (12 + 8) * 3）
  [CLI] run_cli(command) - 在 sandbox_repo 内执行白名单只读命令（git/ls/cat 等）
  [MCP] filesystem 工具由 list_tools 自动发现（read_file/list_directory 等以实际返回为准）
示例问题：
  - 现在几点？
  - 环境变量 LLM_MODEL 是什么？
  - 算一下 (12 + 8) * 3 是多少？
  - 用 git log --oneline -5 总结 sandbox_repo 最近的提交。
  - 跨三种来源：查 sandbox_repo 最近一次提交，把结果写入 Markdown 报告，再让 MCP filesystem 读回报告核对。
输入 exit 或 quit 退出；Ctrl-C / Ctrl-D 也会优雅退出。
"""


CONFIG_GUIDE = """\
[config] 缺少大模型配置，无法开始问答。
请检查环境变量：
  - LLM_API_KEY 或 DEEPSEEK_API_KEY：API Key（二选一，必填）
  - LLM_BASE_URL：兼容 OpenAI 的接口地址（可选，默认 https://api.deepseek.com）
  - LLM_MODEL：模型名（可选，默认 deepseek-v4-flash）
配置好后重新启动本程序即可；本次问答已跳过。
"""


def print_banner() -> None:
    print(BANNER)


def print_config_guide(exc: llm.LLMConfigError) -> None:
    print(f"[config] {exc}")
    print(CONFIG_GUIDE, end="")


async def _answer_once_async(question: str) -> Trajectory:
    """单次问答的 async 部分：三个 Provider 全注册，MCP 生命周期限于本次问答。"""
    emit = trace.make_emit()
    providers = [FunctionCallingProvider(), CliProvider()]
    async with mcp_provider(Path(__file__).resolve().parent) as mcp:
        providers.append(mcp)
        return await run_agent(question, providers, emit=emit)


def answer_once(question: str) -> Trajectory | None:
    """回答一次提问；先用 get_client 预检配置，避免无 Key 时误启动 MCP。"""
    try:
        llm.get_client()
    except llm.LLMConfigError as exc:
        print_config_guide(exc)
        return None
    return asyncio.run(_answer_once_async(question))


def main() -> None:
    print_banner()
    while True:
        try:
            raw = input("> ")
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return

        question = raw.strip()
        if question.lower() in {"exit", "quit"}:
            print("已退出。")
            return
        if not question:
            continue

        try:
            answer_once(question)
        except llm.LLMConfigError as exc:
            print_config_guide(exc)
        except KeyboardInterrupt:
            print("\n已退出。")
            return


if __name__ == "__main__":
    main()
