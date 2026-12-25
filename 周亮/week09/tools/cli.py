"""CLI Provider：单一 run_cli 工具，白名单约束下子进程执行系统命令。"""

import shlex
import subprocess
from pathlib import Path
from time import perf_counter
from typing import Any

ALLOWED_COMMANDS = (
    "git",
    "ls",
    "cat",
    "grep",
    "wc",
    "find",
    "df",
    "ps",
    "du",
    "diff",
    "head",
    "tail",
)

_AVAILABLE = f"可用命令：{', '.join(ALLOWED_COMMANDS)}"


def _failure(
    content: str, started: float, error_type: str = "exec_error"
) -> dict[str, Any]:
    return {
        "ok": False,
        "content": content,
        "error_type": error_type,
        "latency_ms": round((perf_counter() - started) * 1000, 3),
    }


class CliProvider:
    name = "cli"

    def __init__(self, sandbox_repo: str | Path | None = None) -> None:
        self.sandbox_repo = (
            Path(sandbox_repo)
            if sandbox_repo is not None
            else Path(__file__).resolve().parents[1] / "sandbox_repo"
        )

    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "run_cli",
                    "description": "在固定的 git 沙盒仓库中执行一条白名单内的只读命令。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "要执行的命令字符串，例如 git log --oneline -5。",
                            }
                        },
                        "required": ["command"],
                    },
                },
            }
        ]

    async def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        started = perf_counter()
        if tool_name != "run_cli":
            return _failure(f"未知工具：{tool_name}", started)
        command = args.get("command")
        if not isinstance(command, str):
            return _failure(f"run_cli 需要字符串参数 command；{_AVAILABLE}", started)
        try:
            argv = shlex.split(command)
        except ValueError as exc:
            return _failure(f"命令解析失败：{exc}；{_AVAILABLE}", started)
        if not argv:
            return _failure(f"命令不能为空；{_AVAILABLE}", started)
        if argv[0] not in ALLOWED_COMMANDS:
            return _failure(f"命令 {argv[0]!r} 不在白名单；{_AVAILABLE}", started)
        try:
            completed = subprocess.run(
                argv,
                cwd=self.sandbox_repo,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=45,
                shell=False,
            )
        except subprocess.TimeoutExpired as exc:
            return _failure(
                f"命令执行超时（{exc.timeout} 秒）", started, error_type="timeout"
            )
        except (subprocess.SubprocessError, OSError) as exc:
            return _failure(f"命令执行失败：{exc}", started)
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            return _failure(
                f"命令退出码 {completed.returncode}：{detail}；{_AVAILABLE}", started
            )
        content = completed.stdout.strip()
        if not content:
            return _failure("命令执行成功但无输出", started, error_type="empty")
        return {
            "ok": True,
            "content": content,
            "error_type": None,
            "latency_ms": round((perf_counter() - started) * 1000, 3),
        }
