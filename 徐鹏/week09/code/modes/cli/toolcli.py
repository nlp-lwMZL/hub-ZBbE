"""
命令行工具本体：把 registry 里的 calculate 做成 calc 子命令。

这个文件可以**脱离 Agent 单独使用**：
先用终端亲自敲一遍，确认工具真的能算出结果，再去看 Agent 怎么调它。
否则「工具」永远是个黑盒。
"""

import argparse
import sys
from pathlib import Path

# 允许直接 `python toolcli.py` 运行（此时没有包上下文，需要手动加路径）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tools import registry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="toolcli",
        description="计算命令行。Agent 走 CLI 模式时，它拼的就是这里的命令。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("calc", help="精确计算")
    p.add_argument("--expression", required=True, help="算术表达式，如 (1469.65-1400)/1400*100")

    args = parser.parse_args()
    params = {k: v for k, v in vars(args).items() if k != "command"}

    # 子命令名 → 工具名。命令行用短名（calc）便于手敲，
    # 但内部仍映射到统一工具名，保证和另外两种接入方式叫的一致。
    impl_name = {"calc": "calculate"}[args.command]

    result = registry.dispatch(impl_name, params)
    print(result.get("content", ""))
    if not result.get("ok"):
        print(f"\n[失败] error_type={result.get('error_type')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
