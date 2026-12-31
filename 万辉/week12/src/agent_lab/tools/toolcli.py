"""性能测试平台只读工具的命令行入口。

可以脱离 Agent 单独使用：先在终端敲一遍命令确认工具能返回数据，
再看 CLI 模式下 Agent 如何拼命令调用它。

Agent 的 CLI 模式（providers/cli.py）只会执行这里白名单内的子命令，
并且通过 argv 列表启动子进程，不经过 shell。

用法示例：
  python -m agent_lab.tools.toolcli resolve-task-batch --scenario 订单提交 --ordinal latest
  python -m agent_lab.tools.toolcli get-batch-performance --task-id 393334763370450944
  python -m agent_lab.tools.toolcli list-latest-scenario-tasks --days 30
  python -m agent_lab.tools.toolcli list-scenario-bugs --scenario 订单提交
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent_lab.tools import local  # noqa: E402

SUBCOMMAND_TO_TOOL: dict[str, str] = {
    "resolve-task-batch": "resolve_task_batch",
    "get-batch-performance": "get_batch_performance",
    "get-batch-script-transactions": "get_batch_script_transactions",
    "list-latest-scenario-tasks": "list_latest_scenario_tasks",
    "list-scenario-bugs": "list_scenario_bugs",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toolcli",
        description="性能测试平台只读工具命令行。Agent 走 CLI 模式时，它拼的就是这里的命令。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("resolve-task-batch", help="按任务 ID、编号、名称或场景定位唯一批次")
    p.add_argument("--task-id", dest="task_id", default=None, help="运行任务 ID（雪花 ID 字符串）")
    p.add_argument("--task-number", dest="task_number", default=None, help="完整任务编号")
    p.add_argument("--task-name", dest="task_name", default=None, help="完整或部分批次名称")
    p.add_argument("--scenario", default=None, help="完整或部分场景名称")
    p.add_argument("--ordinal", default=None, help="latest / previous / 大于 0 的序号")
    p.add_argument("--reference-task-id", dest="reference_task_id", default=None,
                   help="“这个任务上一次”的参照任务 ID")

    p = sub.add_parser("get-batch-performance", help="查询运行批次的脚本级性能指标")
    p.add_argument("--task-id", dest="task_id", required=True, help="运行批次任务 ID")

    p = sub.add_parser("get-batch-script-transactions", help="查询单脚本事务明细")
    p.add_argument("--task-id", dest="task_id", required=True, help="运行批次任务 ID")
    p.add_argument("--script-entry-id", dest="script_entry_id", required=True,
                   help="get-batch-performance 返回的 scriptEntryId")
    p.add_argument("--include-subrequests", dest="include_subrequests", action="store_true",
                   help="展开子请求（仅在用户明确要求时使用）")

    p = sub.add_parser("list-latest-scenario-tasks", help="查询各场景最新一次批次结果")
    p.add_argument("--days", type=int, default=30, help="最近 N 天，默认 30")

    p = sub.add_parser("list-scenario-bugs", help="查询场景 Bug 清单（最近 30 天）")
    p.add_argument("--scenario", dest="scenarios", action="append", default=None,
                   help="场景名，可重复传入多个；不传则返回可选场景列表")
    p.add_argument("--all-scenarios", dest="all_scenarios", action="store_true",
                   help="查询全部场景（仅在用户明确选择全部时使用）")

    return parser


def _params_from_args(args: argparse.Namespace) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for key, value in vars(args).items():
        if key == "command" or value is None:
            continue
        if key == "include_subrequests" and value is False:
            continue
        if key == "all_scenarios" and value is False:
            continue
        params[key] = value
    return params


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    tool_name = SUBCOMMAND_TO_TOOL[args.command]
    return await local.dispatch(tool_name, _params_from_args(args))


def main() -> int:
    args = build_parser().parse_args()
    result = asyncio.run(_run(args))
    print(result.get("content", ""))
    if not result.get("ok"):
        print(f"\n[失败] error_type={result.get('error_type') or 'upstream'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
