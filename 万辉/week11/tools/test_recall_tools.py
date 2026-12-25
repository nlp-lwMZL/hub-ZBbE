"""
取回工具与工具清单的离线自测：不调模型、不联网。

验的是四件事：
  1. recall_result 没绑定外置结果时给明确提示，而不是报错或返回空；
  2. 绑定之后能按句柄取回原文；解绑之后又回到「没有可取的结果」；
  3. 工具清单（模型看到的）与工具实现（真正执行的）一一对得上，没有「清单里有、执行时找不到」；
  4. CLI 与 MCP 两种接入方式暴露的子命令 / 工具，都在注册表里真实存在
     （早先这两种接法还停留在已经下线的行情、新闻工具上，一调用就报「没有名为 … 的工具」）。

用法：
  python -m tools.test_recall_tools
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.context import ResultStore                         # noqa: E402
from tools import recall_tools, registry                        # noqa: E402

ok = 0
fail = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global ok, fail
    if cond:
        ok += 1
        print(f"  ✓ {name}")
    else:
        fail += 1
        print(f"  ✗ {name}  {detail}")


def main() -> int:
    print("[1] 没有绑定外置结果")
    recall_tools.unbind_results()
    r = recall_tools.recall_result("r001")
    check("返回结构化结果而不是抛异常", isinstance(r, dict) and r.get("ok") is False, str(r))
    check("提示里说明了原因", "外置" in r.get("content", ""), r.get("content", ""))
    r = recall_tools.recall_result("")
    check("空句柄被判为参数错误", r.get("error_type") == "bad_args", str(r))

    print("[2] 绑定之后按句柄取回")
    store = ResultStore()
    hid = store.put("read_report_section", "【年报章节】太极股份 2024 …全文…")
    recall_tools.bind_results(store)
    r = recall_tools.recall_result(f'"{hid}"')          # 模型常把句柄连引号一起抄过来
    check("取回成功", r.get("ok") is True, str(r))
    check("内容是原来的全文", "…全文…" in r.get("content", ""), r.get("content", "")[:40])
    check("结果里标了句柄与工具名", r["data"]["handle"] == hid and r["data"]["tool"] == "read_report_section")
    r = recall_tools.recall_result("r999")
    check("不存在的句柄：明确说取不到", r.get("ok") is False and "r999" in r.get("content", ""), str(r))

    print("[3] 通过注册表调用（模型走的就是这条路）")
    r = registry.dispatch("recall_result", {"handle": hid})
    check("dispatch 能调到 recall_result", r.get("ok") is True, str(r)[:80])
    r = registry.dispatch("no_such_tool", {})
    check("不存在的工具：返回结构化失败", r.get("ok") is False and "没有名为" in r.get("content", ""))

    print("[4] 清单与实现一一对得上")
    names = [s["function"]["name"] for s in registry.get_python_schema()]
    check("清单里有 7 个工具", len(names) == 7, str(names))
    check("recall_result 在清单里", "recall_result" in names)
    check("清单里的每个工具都有实现", all(n in registry.TOOL_IMPLS for n in names),
          str([n for n in names if n not in registry.TOOL_IMPLS]))
    check("每个实现都在清单里（没有模型看不见的工具）",
          all(n in names for n in registry.TOOL_IMPLS), str(set(registry.TOOL_IMPLS) - set(names)))
    check("清单里没有已经下线的行情、新闻工具",
          not any(n in names for n in ("get_stock_quote", "search_news", "list_announcements")))

    print("[5] 另外两种接入方式暴露的工具都真实存在")
    from modes.cli.toolcli import TOOL_OF
    check("CLI 子命令都映射到注册表里的工具", all(t in registry.TOOL_IMPLS for t in TOOL_OF.values()),
          str(TOOL_OF))
    from modes.mcp.server import mcp
    mcp_names = [t.name for t in asyncio.run(mcp.list_tools())]
    check("MCP 服务声明了 6 个工具", len(mcp_names) == 6, str(mcp_names))
    check("MCP 声明的工具都在注册表里", all(n in registry.TOOL_IMPLS for n in mcp_names), str(mcp_names))
    check("MCP 的工具描述与注册表一字不差",
          all(t.description == next(s["function"]["description"]
                                   for s in registry.get_python_schema() if s["function"]["name"] == t.name)
              for t in asyncio.run(mcp.list_tools())))

    print("[6] 解绑")
    recall_tools.unbind_results()
    r = recall_tools.recall_result(hid)
    check("解绑后回到「没有可取的结果」", r.get("ok") is False, str(r)[:60])

    print(f"\n结果：{ok} 通过 / {fail} 失败")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
