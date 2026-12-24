"""
从索引产物反查 gold 页：把「答案数值出现过的所有页码」写进题集。

为什么要机械生成，而不是人工标：
  同一个数字在年报里通常出现 4~8 次——主要会计数据表、分季度表、管理层讨论、
  财务报表附注。人工只标「主表那一页」会漏掉其余几页，后果是**检索命中了附注页
  反而被判成失败**（本项目第一次就踩了这个坑）。规则一改，同一批检索结果复评，
  Hit@5 立刻从 64% 回到 86%——错的不是检索，是尺子。

只处理数值型题目（answer_must_contain 里有带千分位或不带千分位的数字）；
定性题（如「雷达业务应用领域」）的页码仍需人工判断，脚本不动。

用法：
  python tools/gen_gold_pages.py            # 打印建议，不改文件
  python tools/gen_gold_pages.py --write    # 写回 eval/questions_rag.json
"""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "cetc" / "index_qwen3" / "chunks.json"
QS = ROOT / "eval" / "questions_rag.json"

_NUM = re.compile(r"^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$|^-?\d+\.\d+$")


def numeric_keys(q: dict) -> list[str]:
    """取出可用于反查的数值字面量：只认带千分位或带小数点的，避免「7.63」这类短串误伤。"""
    keys = []
    for k in q.get("answer_must_contain") or []:
        if _NUM.match(k) and len(k.replace(",", "")) >= 6:
            keys.append(k)
            keys.append(k.lstrip("-"))
    return keys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    payload = json.loads(QS.read_text(encoding="utf-8"))
    chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))

    for q in payload["questions"]:
        if q.get("refuse"):
            continue
        keys = numeric_keys(q)
        if not keys:
            print(f"{q['id']:<4} 定性题，保持人工页码 {q['gold_pages']}")
            continue

        doc = None
        for c in chunks:
            if c.get("company_name") == q.get("company") and str(c.get("year")) == str(q.get("year")):
                doc = c["doc_id"]
                break
        if not doc:
            print(f"{q['id']:<4} 找不到对应文档，跳过")
            continue

        pages = set()
        for c in chunks:
            if c["doc_id"] != doc:
                continue
            if any(k in c["content"] for k in keys):
                pages.add(int(c["page_num"]))
                if c.get("page_end"):
                    pages.add(int(c["page_end"]))

        old = q["gold_pages"]
        q["gold_pages"] = sorted(pages)
        mark = "" if old == q["gold_pages"] else "  ← 已修正"
        print(f"{q['id']:<4} {old} → {q['gold_pages']}{mark}")

    if args.write:
        QS.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写回 {QS}")
    else:
        print("\n（未写入，加 --write 生效）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
