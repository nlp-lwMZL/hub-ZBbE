"""
命令行工具本体：把 registry 里的工具逐个做成子命令。

这个文件可以**脱离 Agent 单独使用**，这一点很重要：
学生可以先用终端亲自敲一遍，确认工具真的能返回数据，再去看 Agent 怎么调它。
否则「工具」永远是个黑盒。
"""

import argparse
import json
import sys
from pathlib import Path

# 允许直接 `python toolcli.py` 运行（此时没有包上下文，需要手动加路径）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tools import registry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="toolcli",
        description="投研工具命令行。Agent 走 CLI 模式时，它拼的就是这里的命令。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("quote", help="实时行情")
    p.add_argument("--symbol", required=True)

    p = sub.add_parser("kline", help="历史日线")
    p.add_argument("--symbol", required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)

    p = sub.add_parser("news", help="新闻搜索")
    p.add_argument("--keyword", required=True)
    p.add_argument("--limit", type=int, default=5)

    p = sub.add_parser("profile", help="公司简介")
    p.add_argument("--company", required=True)

    p = sub.add_parser("fx", help="汇率换算")
    p.add_argument("--amount", type=float, required=True)
    # 命令行用 --from/--to 更好敲，但 dest 必须写成工具的真参数名
    # （from_currency / to_currency）：CLI 这一层没有 schema 帮我们做参数名映射，
    # 名字对不上就会在 dispatch 时报「参数不匹配」，而且模型会一直原样重试。
    p.add_argument("--from", dest="from_currency", required=True)
    p.add_argument("--to", dest="to_currency", required=True)

    p = sub.add_parser("announcements", help="公告列表")
    p.add_argument("--company", required=True)
    p.add_argument("--limit", type=int, default=5)

    p = sub.add_parser("calc", help="数学计算")
    # 表达式里带空格、括号、* / 等符号，模型/用户拼命令时必须整体加引号，
    # 例如 calc --expr "(1456.5*3 - 200)/7"。shlex 会把引号内当成一个 token。
    p.add_argument("--expr", dest="expression", required=True,
                   help="算术表达式，整体用引号包住")

    p = sub.add_parser("sim", help="文本相似度")
    # 两句都用引号包住（可能含空格/标点）；dest 对齐工具真参数名 text_a/text_b。
    p.add_argument("--a", dest="text_a", required=True)
    p.add_argument("--b", dest="text_b", required=True)

    args = parser.parse_args()
    params = {k: v for k, v in vars(args).items() if k != "command"}

    # 子命令名 → 工具名。命令行用短名（quote）便于手敲，
    # 但内部仍映射到统一工具名，保证和另外两种接入方式叫的一致。
    impl_name = {
        "quote": "get_stock_quote",
        "kline": "get_stock_kline",
        "news": "search_news",
        "profile": "get_company_profile",
        "fx": "convert_currency",
        "announcements": "list_announcements",
        "calc": "calculate",
        "sim": "text_similarity",
    }[args.command]

    result = registry.dispatch(impl_name, params)
    print(result.get("content", ""))
    if not result.get("ok"):
        print(f"\n[失败] error_type={result.get('error_type')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
