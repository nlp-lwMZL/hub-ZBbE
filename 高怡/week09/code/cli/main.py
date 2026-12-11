"""统一工具 CLI 入口。

所有工具共用这一个命令，通过子命令/工具名选择具体工具，参数由 tools/<name>/schema.json 自动生成。

用法（在项目根目录）：
    # 查看已注册工具
    python cli/main.py list

    # 查看某个工具的 JSON Schema
    python cli/main.py schema fund_recommend

    # 调用工具：工具名作为 call 的位置参数，工具参数直接写成 --key value
    python cli/main.py call fund_recommend --query "推荐低风险债券基金"

    # 也支持 --tool 选择工具，以及完整 JSON 参数（适合 Agent subprocess 调用）
    python cli/main.py call --tool fund_recommend --args-json '{"query": "新能源主题基金"}'
    python cli/main.py --tool fund_recommend --query "消费主题基金"

输出约定：
    --format json（默认）：stdout 输出 {"ok": true, "tool": ..., "result": ...}
    --format text       ：stdout 输出工具的可读格式化结果
    执行失败时退出码非 0，并输出 {"ok": false, "tool": ..., "error": ...}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.registry import ToolRegistry, get_registry  # noqa: E402


# 这些参数由统一 CLI 保留，不占用工具自身的参数名。
RESERVED_ARGS = {"tool", "args_json", "format"}


def _json_type(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"不是合法 JSON：{e}") from e


def _boolean_type(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in {"true", "1", "yes", "y", "on"}:
        return True
    if lowered in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("布尔参数请传 true/false")


def _schema_type(prop: dict[str, Any]) -> str:
    typ = prop.get("type", "string")
    if isinstance(typ, list):
        non_null = [t for t in typ if t != "null"]
        typ = non_null[0] if non_null else "string"
    return typ


def _add_tool_arguments(parser: argparse.ArgumentParser, schema: dict[str, Any]) -> None:
    """根据工具 JSON Schema 动态添加 --key 参数。"""
    parameters = schema.get("parameters") or {}
    properties = parameters.get("properties") or {}
    required = set(parameters.get("required") or [])

    for name, prop in properties.items():
        if name in RESERVED_ARGS:
            raise ValueError(
                f"工具 '{schema['name']}' 的参数名 '{name}' 与 CLI 保留参数冲突；"
                f"请修改 schema.json 中的参数名。"
            )

        typ = _schema_type(prop)
        if typ == "integer":
            arg_type: Any = int
        elif typ == "number":
            arg_type = float
        elif typ == "boolean":
            arg_type = _boolean_type
        elif typ in {"object", "array"}:
            arg_type = _json_type
        else:
            arg_type = str

        help_text = prop.get("description", "")
        if name in required:
            help_text = f"[必填] {help_text}"
        if "default" in prop:
            help_text = f"{help_text}（默认: {prop['default']}）"

        # 用 SUPPRESS，确保只有命令行显式传入的参数才进入 vars(namespace)，
        # 这样 --args-json 中的值不会被 schema 默认值意外覆盖。
        parser.add_argument(
            f"--{name}",
            dest=name,
            type=arg_type,
            default=argparse.SUPPRESS,
            help=help_text,
        )


def _general_help(registry: ToolRegistry) -> str:
    names = ", ".join(registry.list_tools()) or "(无)"
    return f"""统一工具 CLI

可用命令：
  list                          列出所有已注册工具
  schema <tool>                 查看工具 JSON Schema
  call <tool> [工具参数]         调用工具
  call --tool <tool> [工具参数]  同上，用 --tool 指定工具

已注册工具：{names}

示例：
  python cli/main.py list
  python cli/main.py schema fund_recommend
  python cli/main.py call fund_recommend --query "低风险债券基金"
  python cli/main.py call --tool fund_recommend --args-json '{{"query":"新能源"}}'
"""


def _extract_call_argv(argv: list[str], registry: ToolRegistry) -> tuple[str, list[str]]:
    """从 call 形式的 argv 中提取工具名，返回 (tool_name, remaining_argv)。

    支持：
      fund_recommend --query ...
      --tool fund_recommend --query ...
      --tool=fund_recommend --query ...
    """
    remaining = list(argv)
    tool_name: str | None = None

    # --tool=xxx
    for i, token in enumerate(remaining):
        if token.startswith("--tool="):
            tool_name = token.split("=", 1)[1]
            del remaining[i]
            break

    # --tool xxx
    if tool_name is None and "--tool" in remaining:
        i = remaining.index("--tool")
        if i + 1 >= len(remaining):
            raise ValueError("--tool 后面需要跟工具名")
        tool_name = remaining[i + 1]
        del remaining[i:i + 2]

    # 第一个非选项位置参数作为工具名（工具名放在最前面）
    if tool_name is None and remaining and not remaining[0].startswith("-"):
        tool_name = remaining.pop(0)

    if not tool_name:
        raise ValueError("请指定工具名，例如：call fund_recommend --query \"...\"")

    # registry 隐式白名单：工具必须在注册表里（由 tools/<name>/schema.json 定义）
    if tool_name not in registry.list_tools():
        raise ValueError(
            f"工具 '{tool_name}' 未注册；请确认工具名拼写或检查 tools/ 目录是否存在对应 schema.json。"
            # 安全注意：错误信息**不回显已注册工具列表**，防止枚举攻击。
        )

    return tool_name, remaining


def _run_list(registry: ToolRegistry) -> int:
    for name in registry.list_tools():
        schema = registry.get_schema(name)
        print(f"{name}\t{schema.get('description', '').splitlines()[0]}")
    return 0


def _run_schema(registry: ToolRegistry, argv: list[str]) -> int:
    if len(argv) != 1:
        print("用法：python cli/main.py schema <tool>", file=sys.stderr)
        return 2
    try:
        schema = registry.get_schema(argv[0])
    except KeyError as e:
        print(str(e), file=sys.stderr)
        return 2
    print(json.dumps(schema, ensure_ascii=False, indent=2))
    return 0


def _parse_top_level_allowlist(argv: list[str]) -> set[str] | None:
    """从顶层 argv 中提取 --allowlist 参数；同时支持环境变量 FUND_AGENT_ALLOWLIST。

    优先级：命令行 --allowlist > 环境变量 > None（不额外限制）。
    环境变量格式：逗号分隔 "fund_recommend,get_prices"。
    """
    import os

    # 先命令行
    for i, token in enumerate(argv):
        if token.startswith("--allowlist="):
            raw = token.split("=", 1)[1]
            return {t.strip() for t in raw.split(",") if t.strip()}
        if token == "--allowlist" and i + 1 < len(argv):
            raw = argv[i + 1]
            return {t.strip() for t in raw.split(",") if t.strip()}

    # 环境变量兜底
    env_raw = os.environ.get("FUND_AGENT_ALLOWLIST", "").strip()
    if env_raw:
        return {t.strip() for t in env_raw.split(",") if t.strip()}

    return None


def _run_call(registry: ToolRegistry, argv: list[str], allowlist: set[str] | None = None) -> int:
    try:
        tool_name, tool_argv = _extract_call_argv(argv, registry)
    except ValueError as e:
        print(f"[参数错误] {e}", file=sys.stderr)
        print(_general_help(registry), file=sys.stderr)
        return 2

    # 显式 allowlist 联合校验：工具既要在 registry 注册（已由 _extract_call_argv 保证），
    # 也要在 allowlist 里（如果 allowlist 非空）。
    if allowlist is not None and tool_name not in allowlist:
        error_payload = {
            "ok": False,
            "tool": tool_name,
            "error": {
                "type": "SecurityError",
                "message": "工具调用被安全策略拦截：不在允许列表中。",
            },
        }
        print(json.dumps(error_payload, ensure_ascii=False))
        # 安全注意：错误信息不回显 allowlist 完整内容，防止枚举。
        print("[拦截] 工具不在 allowlist 中，已拒绝执行。", file=sys.stderr)
        return 1

    schema = registry.get_schema(tool_name)
    parser = argparse.ArgumentParser(
        prog=f"python cli/main.py call {tool_name}",
        description=schema.get("description", ""),
    )
    parser.add_argument(
        "--args-json",
        default=None,
        help="完整 JSON 对象形式的工具参数；与单独的 --key 参数同时使用时，后者覆盖前者",
    )
    parser.add_argument(
        "--format",
        choices=["json", "text"],
        default="json",
        help="json=输出完整返回数据（默认）；text=输出可读文本",
    )
    _add_tool_arguments(parser, schema)

    try:
        ns = parser.parse_args(tool_argv)
    except SystemExit as e:
        # argparse 对 --help 返回 0，对参数错误返回 2；交给进程退出码。
        return int(e.code or 0)

    options = vars(ns)
    args_json = options.pop("args_json")
    output_format = options.pop("format")

    params: dict[str, Any] = {}
    if args_json:
        try:
            loaded = json.loads(args_json)
        except json.JSONDecodeError as e:
            print(f"[参数错误] --args-json 不是合法 JSON：{e}", file=sys.stderr)
            return 2
        if not isinstance(loaded, dict):
            print("[参数错误] --args-json 必须是 JSON 对象", file=sys.stderr)
            return 2
        params.update(loaded)

    # 单独的 --key value 覆盖 --args-json 中的同名参数
    for key, value in options.items():
        params[key] = value

    required = set((schema.get("parameters") or {}).get("required") or [])
    missing = sorted(required - params.keys())
    if missing:
        print(f"[参数错误] 工具 '{tool_name}' 缺少必填参数：{', '.join(missing)}", file=sys.stderr)
        parser.print_help(sys.stderr)
        return 2

    # mock 注入检查（eval 跑 L3 case 时由 runner 通过环境变量透传，保证可复现）
    from tools import mock_injector
    scenario = mock_injector.current_scenario(tool_name)
    if scenario and scenario != "success":
        if scenario == "empty_result":
            # 模拟"工具正常执行但无数据"→ wrapper 侧 wrap_result 会包成 empty_type 信封
            print(json.dumps({"ok": True, "tool": tool_name, "result": []}, ensure_ascii=False))
            return 0
        _etype, message = mock_injector.build_failure_content(scenario, tool_name, params)
        error_payload = {
            "ok": False,
            "tool": tool_name,
            "error": {
                # ip_banned 映射为 SecurityError，让 wrapper 归类成 parameter_error
                "type": "SecurityError" if scenario == "ip_banned" else "RuntimeError",
                "message": message,
            },
        }
        print(json.dumps(error_payload, ensure_ascii=False, default=str))
        return 1

    try:
        raw_result = registry.run_tool(tool_name, params)
    except Exception as e:  # noqa: BLE001
        error_payload = {
            "ok": False,
            "tool": tool_name,
            "error": {
                "type": type(e).__name__,
                "message": str(e),
            },
        }
        print(json.dumps(error_payload, ensure_ascii=False, default=str))
        print(f"[工具执行失败] {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    if output_format == "text":
        formatter = registry.get(tool_name).get("format_for_agent")
        if formatter:
            try:
                print(formatter(raw_result))
                return 0
            except Exception:  # noqa: BLE001
                pass
        if isinstance(raw_result, str):
            print(raw_result)
        else:
            print(json.dumps(raw_result, ensure_ascii=False, indent=2, default=str))
        return 0

    payload = {"ok": True, "tool": tool_name, "result": raw_result}
    print(json.dumps(payload, ensure_ascii=False, default=str))
    return 0


def _pop_top_level_flags(argv: list[str]) -> tuple[list[str], set[str] | None]:
    """扫描 argv，pop 掉顶层 flag（当前只有 --allowlist），返回 (clean_argv, allowlist)。

    这样 main 后面的 command 分发逻辑不会被顶层 flag 搞乱。
    """
    allowlist = _parse_top_level_allowlist(argv)
    clean: list[str] = []
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == "--allowlist":
            # 跳过 "--allowlist <value>" 两个 token
            i += 2
            continue
        if token.startswith("--allowlist="):
            i += 1
            continue
        clean.append(token)
        i += 1
    return clean, allowlist


def main(argv: list[str] | None = None) -> int:
    registry = get_registry()

    # 从环境变量恢复 mock 状态（cli 子进程由 eval runner 通过 env 透传）
    import os
    from tools import mock_injector
    env_scenario = os.environ.get("FUND_AGENT_MOCK_SCENARIO")
    if env_scenario:
        mock_injector.set_for_case(env_scenario, os.environ.get("FUND_AGENT_MOCK_TOOL"))

    raw_args = list(sys.argv[1:] if argv is None else argv)

    # 0. pop 掉顶层 flag（--allowlist），拿到干净 argv 和 allowlist
    args, allowlist = _pop_top_level_flags(raw_args)
    if allowlist is not None:
        # 与 registry 注册集取交集，避免允许不存在的工具
        effective = allowlist & set(registry.list_tools())
        if not effective and allowlist:
            # allowlist 全是未注册工具，直接拒绝
            print("[安全] allowlist 中没有任何已注册的工具，所有调用都会被拦截。", file=sys.stderr)
        allowlist = effective  # 收敛到交集

    if not args or args[0] in {"-h", "--help", "help"}:
        print(_general_help(registry))
        return 0

    command = args[0]

    # 标准命令形式：list / schema / call
    if command == "list":
        return _run_list(registry)
    if command == "schema":
        return _run_schema(registry, args[1:])
    if command == "call":
        return _run_call(registry, args[1:], allowlist=allowlist)

    # 简写形式：python cli/main.py --tool <name> ... 或 python cli/main.py <name> ...
    if command == "--tool" or command.startswith("--tool=") or command in registry.list_tools():
        return _run_call(registry, args, allowlist=allowlist)

    print(f"未知命令：{command}\n", file=sys.stderr)
    print(_general_help(registry), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
