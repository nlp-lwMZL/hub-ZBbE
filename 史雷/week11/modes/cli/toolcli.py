"""
命令行工具本体：把 registry 里的工具做成子命令。

这个文件可以**脱离 Agent 单独使用**，这一点很重要：
学生可以先用终端亲自敲一遍，确认工具真的能返回数据，再去看 Agent 怎么调它。
否则「工具」永远是个黑盒。

为什么这里没有 recall-result：
  被外置的工具原文存在 Agent 所在进程的内存里（harness/context.py 的 ResultStore）。
  命令行工具每次都是一个新的进程，拿不到那份内存，所以这个子命令无从实现。

用法示例（在项目根目录）：
  python modes/cli/toolcli.py query-graph --op chain --company 萤石网络
  python modes/cli/toolcli.py read-section --company 太极股份 --year 2024 --section 管理层讨论
  python modes/cli/toolcli.py search-report --query 研发投入占营业收入比例 --company 海康威视 --year 2024
"""

import argparse
import sys
from pathlib import Path

# 允许直接 `python toolcli.py` 运行（此时没有包上下文，需要手动加路径）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tools import registry  # noqa: E402

# 子命令名 → 统一工具名。命令行用短横线风格（search-report）便于手敲，
# 但内部仍映射到统一工具名，保证和另外两种接入方式叫的一致。
TOOL_OF = {
    "search-report": "search_report",
    "query-graph": "query_graph",
    "read-section": "read_report_section",
    "memory-search": "memory_search",
    "memory-write": "memory_write",
    "session-search": "session_search",
    "web-search": "web_search",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toolcli",
        description="投研工具命令行。Agent 走 CLI 模式时，它拼的就是这里的命令。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("search-report", help="在年报语料里检索最相关的段落")
    p.add_argument("--query", required=True, help="检索问句，只写「问什么」")
    p.add_argument("--company", default="", help="限定公司简称，可省略")
    p.add_argument("--year", default="", help="限定年份，可省略")
    p.add_argument("--top-k", dest="top_k", type=int, default=5, help="返回条数，默认 5")
    p.add_argument("--mode", default="hybrid", choices=["hybrid", "vector", "bm25"])

    p = sub.add_parser("query-graph", help="在控股关系与关联交易图上查询")
    p.add_argument("--op", required=True, choices=["chain", "listed", "related", "exists"])
    p.add_argument("--company", default="")
    p.add_argument("--party", default="")
    p.add_argument("--group", default="中国电子科技集团有限公司")
    p.add_argument("--years", nargs="*", default=None, help="限定年份，如 2023 2024")

    p = sub.add_parser("read-section", help="读某家公司某一年年报的一整节原文")
    p.add_argument("--company", required=True, help="公司简称或股票代码")
    p.add_argument("--year", required=True)
    p.add_argument("--section", required=True, help="章节名或别名，如 管理层讨论 / 重要事项")
    p.add_argument("--page-from", dest="page_from", type=int, default=None)
    p.add_argument("--page-to", dest="page_to", type=int, default=None)

    p = sub.add_parser("memory-search", help="按关键词查长期记忆")
    p.add_argument("--query", required=True)
    p.add_argument("--scope", default="")
    p.add_argument("--limit", type=int, default=6)

    p = sub.add_parser("memory-write", help="显式写一条长期记忆（会过四道闸）")
    p.add_argument("--kind", required=True, choices=["fact", "preference", "decision", "task"])
    p.add_argument("--key", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--scope", default="global")
    p.add_argument("--confidence", type=float, default=0.9)

    p = sub.add_parser("session-search", help="在过去所有会话的消息里查找")
    p.add_argument("--query", required=True)
    p.add_argument("--limit", type=int, default=5)

    p = sub.add_parser("web-search", help="联网搜索，返回带 URL 的原始结果")
    p.add_argument("--query", required=True)
    p.add_argument("--max-results", dest="max_results", type=int, default=5)
    p.add_argument("--include-domains", dest="include_domains", nargs="*", default=None,
                   help="只在这些域名里搜，如 stats.gov.cn samr.gov.cn")
    p.add_argument("--time-range", dest="time_range", default=None,
                   choices=["day", "week", "month", "year"])
    p.add_argument("--search-depth", dest="search_depth", default="basic",
                   choices=["basic", "advanced"])

    return parser


def main() -> int:
    args = build_parser().parse_args()
    params = {k: v for k, v in vars(args).items() if k != "command"}

    result = registry.dispatch(TOOL_OF[args.command], params)
    print(result.get("content", ""))
    if not result.get("ok"):
        print(f"\n[失败] error_type={result.get('error_type')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
