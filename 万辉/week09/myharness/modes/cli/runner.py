"""
CLI 模式：只给模型一个工具 `run_cli(command)`，让它自己拼命令行。

这个模式的教学价值不是「多一种接法」，而是暴露了两件事：

1. **schema 帮不上忙了**。Function Call 模式下参数结构由 schema 约束，
   这里模型输出的是一整条命令字符串，参数错、顺序错、拼错子命令全靠它自己。
   失败率明显更高，而且失败形态是「命令不存在」而不是「参数类型不对」。
2. **安全边界必须自己划**。命令字符串一旦进 shell 就是任意代码执行，
   所以这里做两道限制：子命令白名单 + 不使用 shell=True（避免管道和重定向）。
   课上的经典演示是：让模型去执行 `rm -rf`，看白名单怎么把它挡住。

执行方式用子进程而不是直接调函数，是为了真实——真实项目里工具往往是独立的可执行程序。
"""

import shlex
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TOOLCLI = PROJECT_ROOT / "modes" / "cli" / "toolcli.py"

sys.path.insert(0, str(PROJECT_ROOT))

from harness.react import Emit, run_agent  # noqa: E402

# 白名单：只有这些子命令允许执行。不在表里的一律拒绝，不进入子进程。
ALLOWED_SUBCOMMANDS = {"quote", "kline", "news", "profile", "fx", "announcements", "calc", "sim"}

CLI_TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "run_cli",
        "description": (
            "执行一条投研工具命令，返回命令输出。可用子命令与参数如下：\n"
            "  quote --symbol <代码或简称>                     实时行情\n"
            "  kline --symbol <代码> --start <YYYY-MM-DD> --end <YYYY-MM-DD>   历史日线\n"
            "  news --keyword <关键词> [--limit N]             新闻搜索\n"
            "  profile --company <公司名>                       公司简介\n"
            "  fx --amount <数字> --from <CNY> --to <USD>       汇率换算\n"
            "  announcements --company <公司名> [--limit N]     年报公告列表\n"
            "  calc --expr \"<算术表达式>\"                  数学计算（表达式必须整体加引号）\n"
            "  sim --a \"<句子1>\" --b \"<句子2>\"           两句中文语义相似度（各句加引号）\n"
            "只支持以上子命令，不支持管道、重定向与其他 shell 语法。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "完整命令（不含可执行文件名），例如 quote --symbol 600519",
                }
            },
            "required": ["command"],
        },
    },
}


class CliProvider:
    name = "cli"

    def openai_tools(self) -> list[dict]:
        return [CLI_TOOL_SPEC]

    async def call(self, tool_name: str, args: dict) -> dict:
        started = time.perf_counter()

        if tool_name != "run_cli":
            return {"ok": False, "content": f"CLI 模式只提供 run_cli，收到 {tool_name}",
                    "error_type": "exec_error", "latency_ms": 0}

        raw = (args.get("command") or "").strip()
        if not raw:
            return {"ok": False, "content": "command 不能为空",
                    "error_type": "exec_error", "latency_ms": 0}

        try:
            argv = shlex.split(raw)
        except ValueError as e:
            return {"ok": False, "content": f"命令解析失败：{e}",
                    "error_type": "exec_error", "latency_ms": 0}

        sub = argv[0] if argv else ""
        if sub not in ALLOWED_SUBCOMMANDS:
            elapsed = int((time.perf_counter() - started) * 1000)
            return {
                "ok": False,
                "content": (f"命令被拒绝：`{sub}` 不在白名单内。"
                            f"可用子命令：{', '.join(sorted(ALLOWED_SUBCOMMANDS))}"),
                "error_type": "exec_error",
                "latency_ms": elapsed,
            }

        try:
            proc = subprocess.run(
                [sys.executable, str(TOOLCLI), *argv],
                capture_output=True, timeout=45, text=True, encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired:
            elapsed = int((time.perf_counter() - started) * 1000)
            return {"ok": False, "content": "命令执行超时（45 秒）",
                    "error_type": "timeout", "latency_ms": elapsed}

        elapsed = int((time.perf_counter() - started) * 1000)
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()

        if proc.returncode != 0:
            # toolcli 约定：业务失败写 stderr 并带 error_type=...
            etype = "exec_error"
            if "error_type=empty" in err:
                etype = "empty"
            elif "error_type=timeout" in err:
                etype = "timeout"
            return {"ok": False, "content": out or err, "error_type": etype, "latency_ms": elapsed}

        return {"ok": True, "content": out, "error_type": None, "latency_ms": elapsed}


async def run(question: str, emit: Emit | None = None, max_steps: int = 8):
    return await run_agent(question, CliProvider(), max_steps=max_steps, emit=emit)
