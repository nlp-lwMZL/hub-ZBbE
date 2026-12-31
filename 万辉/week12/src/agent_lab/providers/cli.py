"""CLI 模式 Provider：只给模型一个 run_cli(command) 工具，由它自己拼命令行。

与 week11 相同的教学/工程对照点：
  - schema 退化成一条命令字符串，参数合法性靠模型自己遵守；
  - 命令一旦进 shell 就是任意代码执行，所以这里做两道限制：
    子命令白名单 + 异步子进程 argv 列表（不使用 shell=True）；
  - 命令真正的实现是 tools/toolcli.py，可以脱离 Agent 单独在终端使用。
"""

from __future__ import annotations

import asyncio
import os
import re
import shlex
import sys
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..tools import catalog
from ..tools.toolcli import SUBCOMMAND_TO_TOOL

SRC_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = SRC_ROOT.parent

_SHELL_META_RE = re.compile(r"[|&;<>`]|\$\(")
_ERROR_TYPE_RE = re.compile(r"error_type=([a-zA-Z_]+)")

CLI_DESCRIPTION = (
    "执行一条性能测试平台只读工具命令，返回命令输出。可用子命令与参数：\n"
    "  resolve-task-batch [--task-id <任务ID>] [--task-number <编号>] "
    "[--task-name <批次名>] [--scenario <场景名>] [--ordinal latest|previous|正数] "
    "[--reference-task-id <参照任务ID>]\n"
    "    定位唯一运行批次。开始批次对比前先执行它取 taskId；返回 step=choose 时让用户选择，不要猜。\n"
    "  get-batch-performance --task-id <taskId>\n"
    "    查询非归档运行批次的脚本级性能指标；taskId 必须来自 resolve-task-batch 或用户提供。\n"
    "  get-batch-script-transactions --task-id <taskId> --script-entry-id <scriptEntryId> "
    "[--include-subrequests]\n"
    "    查询单脚本事务明细；scriptEntryId 必须来自 get-batch-performance 的 scripts[]，"
    "默认不展开子请求。\n"
    "  list-latest-scenario-tasks [--days <N>]\n"
    "    查询各场景最新一次批次结果概览，默认最近 30 天。\n"
    "  list-scenario-bugs [--scenario <场景名> ...] [--all-scenarios]\n"
    "    查询场景 Bug 清单；不传 --scenario 会返回可选场景列表，请让用户选择；"
    "用户明确选择全部时才传 --all-scenarios。\n"
    "规则：命令中不要带可执行文件名；参数值含空格时用双引号；"
    "只支持以上子命令，不支持管道、重定向、命令拼接或其他 shell 语法；一次只执行一条命令。"
)


def _failure(what: str, next_steps: list[str]) -> str:
    lines = [what.rstrip("。") + "。", "下一步：" + "；".join(next_steps) + "。"]
    lines.append("注意：这是命令或调用问题，不代表数据不存在；不要据此编造结果。")
    return "\n".join(lines)


class RunCliArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    command: str = Field(
        min_length=1,
        description=(
            "完整命令（不含可执行文件名），例如 "
            "resolve-task-batch --scenario 订单提交 --ordinal latest"
        ),
    )


RUN_CLI_SPEC = catalog.ToolSpec(
    name="run_cli",
    summary="执行一条性能测试平台只读工具命令",
    description=CLI_DESCRIPTION,
    args_model=RunCliArgs,
    readonly=True,
    subset="",
)


class CliProvider:
    name = "cli"

    def __init__(self, *, timeout_s: float | None = None):
        self.timeout_s = float(
            timeout_s if timeout_s is not None else os.getenv("CLI_TIMEOUT_S", "25")
        )
        self.allowed_subcommands = set(SUBCOMMAND_TO_TOOL)

    def openai_tools(self) -> list[dict[str, Any]]:
        return [RUN_CLI_SPEC.openai_schema()]

    def _child_env(self) -> dict[str, str]:
        env = os.environ.copy()
        src = str(SRC_ROOT)
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = src if not existing else src + os.pathsep + existing
        # 固定子进程使用 UTF-8，避免 Windows 管道按本地编码输出导致中文乱码
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    async def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()

        def elapsed() -> int:
            return int((time.perf_counter() - started) * 1000)

        if tool_name != "run_cli":
            return {
                "ok": False,
                "content": _failure(
                    f"CLI 模式只提供 run_cli，收到 {tool_name}",
                    ["改用 run_cli 并把子命令与参数写进 command"],
                ),
                "error_type": "not_found",
                "latency_ms": 0,
            }

        raw = str(args.get("command") or "").strip()
        if not raw:
            return {
                "ok": False,
                "content": _failure(
                    "command 不能为空",
                    ["按 run_cli 工具说明写一条完整子命令"],
                ),
                "error_type": "validation",
                "latency_ms": 0,
            }

        if _SHELL_META_RE.search(raw) or "\n" in raw or "\r" in raw:
            return {
                "ok": False,
                "content": _failure(
                    "命令被拒绝：不支持管道、重定向、命令拼接或多条命令",
                    ["只写一条白名单子命令及其参数，不要使用 shell 语法"],
                ),
                "error_type": "exec_error",
                "latency_ms": elapsed(),
            }

        try:
            argv = shlex.split(raw)
        except ValueError as exc:
            return {
                "ok": False,
                "content": _failure(
                    f"命令解析失败：{exc}",
                    ["检查引号是否成对，按 run_cli 说明重新拼写命令"],
                ),
                "error_type": "exec_error",
                "latency_ms": elapsed(),
            }

        sub = argv[0] if argv else ""
        if sub not in self.allowed_subcommands:
            return {
                "ok": False,
                "content": _failure(
                    f"命令被拒绝：`{sub}` 不在白名单内；可用子命令："
                    + ", ".join(sorted(self.allowed_subcommands)),
                    ["改用白名单内的子命令，不要原样重试"],
                ),
                "error_type": "exec_error",
                "latency_ms": elapsed(),
            }

        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "agent_lab.tools.toolcli",
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(PROJECT_ROOT),
            env=self._child_env(),
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=self.timeout_s)
        except (asyncio.TimeoutError, TimeoutError):
            proc.kill()
            await proc.communicate()
            return {
                "ok": False,
                "content": _failure(
                    f"命令执行超时（超过 {self.timeout_s:g}s）",
                    ["不要原样重试，缩小查询范围或稍后再试"],
                ),
                "error_type": "timeout",
                "latency_ms": elapsed(),
            }

        out = (stdout or b"").decode("utf-8", errors="replace").strip()
        err = (stderr or b"").decode("utf-8", errors="replace").strip()
        elapsed_ms = elapsed()

        if proc.returncode != 0:
            match = _ERROR_TYPE_RE.search(err)
            error_type = match.group(1) if match else "exec_error"
            clean_err = re.sub(r"\s*\[失败\]\s*error_type=\w+\s*$", "", err).strip()
            content = out or clean_err or "命令执行失败，未返回详情"
            if "下一步" not in content:
                content = content + "\n下一步：按 run_cli 工具说明修正子命令、参数或连接状态后重试；不要编造结果。"
            return {
                "ok": False,
                "content": content,
                "error_type": error_type,
                "latency_ms": elapsed_ms,
            }

        return {
            "ok": True,
            "content": out,
            "error_type": None,
            "latency_ms": elapsed_ms,
        }
