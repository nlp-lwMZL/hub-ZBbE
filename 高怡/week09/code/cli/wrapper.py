"""CLI（subprocess）封装层。

所有工具共用 cli/main.py 这一个入口，通过 `call <tool_name>` 选择工具。
Agent 侧通过本模块调用，得到**统一信封 JSON 字符串**（不是 dict）。

安全设计（三层防护）：
  1. Agent 层（harness/agent.py）：tool_names 白名单 + 运行时校验
  2. cli/wrapper.py：shell=False + allowlist + 错误不回显内部细节 + timeout
  3. cli/main.py：registry 隐式白名单 + 显式 --allowlist + 错误不回显 allowlist

所有返回走 harness/tool_result.py 统一信封：
    {"status": "Success", "content": "...", "error_type": null}
    {"status": "Failed",  "content": "执行失败：...\\n\\n建议：...", "error_type": "..."}
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from tools.tool_result import classify_error, failure, wrap_result

# 项目根目录（cli 目录的父目录）
ROOT = Path(__file__).resolve().parent.parent
CLI_ENTRY = Path(__file__).resolve().parent / "main.py"


def run_tool_via_cli(
    tool_name: str,
    args: dict[str, Any],
    python_exe: str | None = None,
    timeout: float = 60.0,
    cwd: Path | None = None,
    allowlist: Iterable[str] | None = None,
) -> str:
    """通过统一 CLI 入口执行工具，**返回统一信封 JSON 字符串**（Agent 直接塞进 ToolMessage）。

    Args:
        tool_name: 工具名，例如 fund_recommend
        args: 工具参数 dict
        python_exe: Python 解释器，默认当前 sys.executable
        timeout: 子进程超时秒数（默认 60s）
        cwd: 工作目录，默认项目根
        allowlist: 允许调用的工具名集合；None 不额外校验；空集表示不允许任何工具

    Returns:
        信封 JSON 字符串：
            成功 → {"status":"Success","content":"...","error_type":null,"tool":...}
            失败 → {"status":"Failed", "content":"执行失败：...\\n\\n建议：...","error_type":"...","tool":...}
    """
    # --- 白名单拦截 → parameter_error 信封 ---
    if allowlist is not None and tool_name not in allowlist:
        return failure(
            f"工具 '{tool_name}' 不在白名单内，已被安全策略拦截。",
            error_type="parameter_error",
            tool_name=tool_name,
        )

    py = python_exe or sys.executable
    args_json = json.dumps(args, ensure_ascii=False)

    # 显式 argv 列表 → shell=False，杜绝 shell 注入
    cmd = [
        py, str(CLI_ENTRY), "call", tool_name,
        "--args-json", args_json,
        "--format", "json",
    ]

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    # 把当前进程的 mock 状态透传给子进程（eval 跑 L3 case 时用，
    # 保证 cli 模式下也能复现失败场景；无 mock 时这两个变量不设置）
    from tools import mock_injector
    mock_scenario, mock_tool = mock_injector.snapshot()
    if mock_scenario:
        env["FUND_AGENT_MOCK_SCENARIO"] = mock_scenario
        if mock_tool:
            env["FUND_AGENT_MOCK_TOOL"] = mock_tool

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(cwd) if cwd else str(ROOT),
            encoding="utf-8",
            errors="replace",
            env=env,
            shell=False,  # 安全红线
        )
    except subprocess.TimeoutExpired:
        return failure(
            f"CLI 子进程执行超时 ({timeout}s)",
            error_type="exec_error",
            tool_name=tool_name,
        )

    stdout_text = (proc.stdout or "").strip()
    stderr_text = (proc.stderr or "").strip()

    # cli/main.py 成功时会输出 {"ok":true,"result":...}，失败时输出 {"ok":false,"error":...}
    # 尝试解析
    parsed: Any = None
    if stdout_text:
        try:
            parsed = json.loads(stdout_text)
        except json.JSONDecodeError:
            parsed = stdout_text

    if proc.returncode == 0 and isinstance(parsed, dict) and parsed.get("ok") is True:
        # 成功路径：拿 result 走 wrap_result（自动空检测）
        raw_result = parsed.get("result")
        return wrap_result(raw_result, tool_name=tool_name, last_args=args)

    # 失败路径：分类 error_type
    reason_text = stderr_text or f"exit_code={proc.returncode}"
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            error_type = err.get("type", "")
            reason_text = err.get("message", reason_text)
            # cli/main.py 会把 SecurityError 用于白名单拦截 → parameter_error
            if error_type == "SecurityError":
                return failure(reason_text, error_type="parameter_error", tool_name=tool_name)
        elif isinstance(err, str) and err:
            reason_text = err

    etype, reason = classify_error(
        RuntimeError(reason_text), tool_name=tool_name, context=f"CLI(exit={proc.returncode})"
    )
    return failure(reason, error_type=etype, tool_name=tool_name)
