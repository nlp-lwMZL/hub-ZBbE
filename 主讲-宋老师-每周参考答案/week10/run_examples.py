"""
批量跑示例题，统计「每题用了几次搜索」。

这个脚本本身也是作业的一部分：只看单个 case 的答案，看不出 Agent 的好坏；
跑一批题、记下每题的搜索次数，才能回答三个问题：

  1. 该多跳的题，真的多跳了吗？（对比 min_searches）
  2. 该一次收手的题，有没有乱搜？（单跳对照题的搜索次数）
  3. 一共花了多少钱、多少时间？

用法：

    python run_examples.py --list                    # 看有哪些题（不联网）
    python run_examples.py --ids q_doc_billing --offline   # 离线跑一题，验证链路
    python run_examples.py --all                     # 跑全部（会花钱，先看下面的预估）
    python run_examples.py --ids q_gold,q_nvda       # 跑指定的几题

花费：一次搜索 0.005 元，一题 3 跳 ≈ 0.015 元；模型 token 另计。
跑全部 10 题（约 25 次搜索）检索费 ≈ 0.12 元。先跑两题看看，再放开跑。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from agent import OUTPUT_DIR, WebSearchAgent, load_examples, save_trajectory
from llm import LLMConfigError, get_model
from web_search import WebSearchError


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="批量跑示例题")
    ap.add_argument("--ids", default="", help="逗号分隔的题号，如 q_gold,q_nvda")
    ap.add_argument("--all", action="store_true", help="跑全部示例题")
    ap.add_argument("--list", action="store_true", help="只列出题目，不运行")
    ap.add_argument("--offline", action="store_true", help="用离线样例数据（只跑 offline_ok 的题）")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--max-searches", type=int, default=8)
    ap.add_argument("--min-searches-check", action="store_true",
                    help="只统计，不做任何判断（默认就只统计）")
    ap.add_argument("--quiet", action="store_true", help="不打每题的过程，只看汇总")
    return ap.parse_args()


def select_examples(args: argparse.Namespace) -> list[dict]:
    examples = load_examples()
    if args.ids:
        wanted = [x.strip() for x in args.ids.split(",") if x.strip()]
        by_id = {e["id"]: e for e in examples}
        missing = [w for w in wanted if w not in by_id]
        if missing:
            raise SystemExit(f"没有这些题号：{missing}\n可用：{', '.join(by_id)}")
        return [by_id[w] for w in wanted]
    if args.offline:
        picked = [e for e in examples if e.get("offline_ok")]
        if not picked:
            raise SystemExit("没有标记 offline_ok 的题")
        return picked
    if args.all:
        return examples
    raise SystemExit("请指定 --ids / --all / --list（先看 --list）")


def main() -> int:
    args = parse_args()
    examples = load_examples()

    if args.list:
        for e in examples:
            mark = "（可离线）" if e.get("offline_ok") else ""
            print(f"{e['id']:<22} 至少 {e.get('min_searches', 1)} 次搜索{mark}")
            print(f"  {e['query']}")
        print(f"\n合计 {len(examples)} 题；跑全部约 25 次搜索，检索费约 0.12 元。")
        return 0

    picked = select_examples(args)
    print(f"模型：{get_model()}    模式：{'离线样例' if args.offline else '真实检索'}")
    print(f"本次跑 {len(picked)} 题：{', '.join(e['id'] for e in picked)}\n")

    rows: list[dict] = []
    t_all = time.perf_counter()

    for e in picked:
        print("=" * 78)
        print(f"[{e['id']}] {e['query']}")
        print(f"目标：至少 {e.get('min_searches', 1)} 次搜索。{e.get('why_multi_hop', '')}")
        agent = WebSearchAgent(
            offline=args.offline,
            max_steps=args.max_steps,
            max_searches=args.max_searches,
            verbose=not args.quiet,
        )
        try:
            result = agent.run(e["query"])
        except (LLMConfigError, WebSearchError) as ex:
            print(f"  [失败] {ex}")
            rows.append({"id": e["id"], "ok": False, "error": str(ex)[:200]})
            continue

        met = result["searches"] >= e.get("min_searches", 1)
        rows.append({
            "id": e["id"],
            "ok": True,
            "searches": result["searches"],
            "fetches": result["fetches"],
            "rounds": result["n_rounds"],
            "calls": result["n_calls"],
            "elapsed_s": round(result["elapsed_ms"] / 1000, 1),
            "cost_yuan": result["cost_yuan"],
            "min_searches": e.get("min_searches", 1),
            "met": met,
            "answer_chars": len(result["answer"]),
        })
        if not args.quiet:
            print(f"\n  答案（{len(result['answer'])} 字）：{result['answer'][:120]}...")
            print(f"  搜索 {result['searches']} 次 / 抓取 {result['fetches']} 次 / "
                  f"{met and '达到' or '未达到'}至少 {e.get('min_searches', 1)} 次的要求")
        if not args.offline:
            save_trajectory(result, slug=e["id"])

    # ── 汇总 ────────────────────────────────────────────────────────────────
    ok_rows = [r for r in rows if r.get("ok")]
    total_searches = sum(r["searches"] for r in ok_rows)
    total_cost = sum(r["cost_yuan"] for r in ok_rows)

    print("\n" + "=" * 78)
    print("汇总")
    print(f"{'题号':<22}{'搜索':>4}{'抓取':>4}{'步数':>4}{'用时s':>7}{'达到':>6}")
    for r in rows:
        if not r.get("ok"):
            print(f"{r['id']:<22}  失败：{r.get('error', '')[:40]}")
            continue
        print(f"{r['id']:<22}{r['searches']:>4}{r['fetches']:>4}{r['rounds']:>4}"
              f"{r['elapsed_s']:>7}{('是' if r['met'] else '否'):>6}")

    print(f"\n合计：{len(ok_rows)}/{len(rows)} 题成功，搜索 {total_searches} 次，"
          f"检索费约 {total_cost:.4f} 元，总用时 {time.perf_counter() - t_all:.1f}s")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_DIR / f"examples_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    log_path.write_text(json.dumps({
        "offline": args.offline,
        "model": get_model(),
        "rows": rows,
        "total_searches": total_searches,
        "total_cost_yuan": round(total_cost, 4),
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"汇总已保存：{log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
