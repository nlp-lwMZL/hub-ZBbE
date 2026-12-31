"""
临时反查工具：在已解析的年报块里按关键词找页码，用来标 gold 页。

为什么需要它：gold 页必须从解析产物里反查，凭印象标会标错——
本项目第一次标 gold 就错了一页，导致正确召回被判成失败。
这里只做「关键词 → 页码 + 片段」的粗查，最终仍要人工看一眼数字对不对。

用法：
  python tools/probe_pages.py 002368_2023_太极股份 营业收入
  python tools/probe_pages.py 002415_2024_海康威视 经营活动产生的现金流量净额 --top 8
"""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARSED = ROOT / "data" / "cetc" / "parsed"


def blocks_of(doc: str) -> list[dict]:
    path = PARSED / f"{doc}.json"
    if not path.exists():
        raise SystemExit(f"找不到 {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["blocks"] if isinstance(data, dict) and "blocks" in data else data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("doc")
    ap.add_argument("keyword")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--width", type=int, default=260)
    args = ap.parse_args()

    pat = re.compile(re.escape(args.keyword))
    hit = 0
    for b in blocks_of(args.doc):
        text = b.get("content") or b.get("text") or ""
        if not pat.search(text):
            continue
        hit += 1
        if hit > args.top:
            break
        page = b.get("page_num") or b.get("page")
        btype = b.get("type") or b.get("block_type") or "?"
        snippet = pat.sub(f"【{args.keyword}】", text).replace("\n", " ")
        print(f"[{hit}] page={page}  type={btype}")
        print(f"    {snippet[:args.width]}")
        print()

    if hit == 0:
        print(f"未命中：{args.doc} / {args.keyword}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
