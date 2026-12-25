"""
mark_published.py — 把「本期真正写进日报的条目」写进已推记忆库（供明天跨天去重）。

设计上有三道防呆（都是「每日跟进」场景真实踩过的坑）：
  1. **没过审计绝不写库**：脚本内部会先调用 `audit_digest.run_audit` 复查硬红线
     （链接是否在候选里、有没有超窗、有没有重复）。如果先写已推库、发现格式错了去改稿重跑，
     刚才写进去的新闻会被 `curate_candidates.py` 当成「今天已推」过滤掉，导致重跑丢新闻！
     所以顺序必须是：先审计通过 → 再写已推库（人工确需强制覆盖时才加 `--force`）。
  2. **只记「写进日报的」，不记「搜到过的」**：候选池有 40 条，日报只选了其中 12 条。
     如果只推了 12 条却把 40 条全标成「已推」，剩下 28 条里明天发酵成重大新闻的好内容就永远消失了。
  3. **用 canonical_key 存，而不是裸 URL**：同一篇论文今天在 HN 上推过一次，明天换了个
     `utm_source` 链接又搜出来——按 URL 字符串存认不出来，按 `arxiv:<id>` / 归一化 URL 存就认得。

使用方式：
  python mark_published.py --digest outputs/digest_2026-12-24.md --candidates outputs/candidates_xxx.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

from audit_digest import run_audit, _load_items_from_file
from digest_utils import (
    DEFAULT_STATE_DIR,
    atomic_write_json,
    extract_urls_from_markdown,
    find_item_for_url,
    index_items,
    iso_z,
    load_seen,
    parse_iso,
)

# 已推库只保留最近 30 天的记录：去重窗口默认只用 7 天，多留一些便于复盘，同时防止文件无限膨胀
KEEP_DAYS_IN_STORE = 30


def run_mark(*, digest_path: str, candidates_paths: list[str], extra_sources: list[str] | None = None,
             state_dir: str | Path | None = None, date_str: str | None = None,
             force: bool = False, allow_outside_window: bool = False,
             hours: float | None = None) -> tuple[dict, int]:
    sdir = Path(state_dir) if state_dir else DEFAULT_STATE_DIR
    state_path = sdir / "seen_items.json"

    # 1. 内置审计闸：先确认日报硬红线过关
    audit_rep, _ = run_audit(
        digest_path, candidates_paths, extra_sources=extra_sources,
        min_items=1, hours=hours, allow_outside_window=allow_outside_window,
    )
    if not audit_rep.get("passed") and not force:
        failed_names = [c["name"] for c in audit_rep["checks"] if c["status"] == "FAIL"]
        return {
            "ok": False,
            "marked": 0,
            "refused": True,
            "reason": f"日报未通过硬红线审计（未过项：{failed_names}），已拒绝写入已推库！请先修改日报并通过 audit_digest.py，确认要人工强制写入再加 --force。",
            "failed_checks": failed_names,
        }, 1

    # 2. 读取候选全集与日报正文，挑出真正出现在日报里的候选条目
    all_items: list[dict] = []
    cand_meta: dict = {}
    for cp in candidates_paths:
        its, m = _load_items_from_file(cp)
        all_items.extend(its)
        if not cand_meta and m:
            cand_meta = m
    for es in extra_sources or []:
        try:
            its, _ = _load_items_from_file(es)
            all_items.extend(its)
        except Exception:
            continue

    by_key, by_url = index_items(all_items)
    text = Path(digest_path).read_text(encoding="utf-8", errors="replace")
    urls = extract_urls_from_markdown(text)

    # 3. 确定「今天是哪一天」：显式 --date > 候选池 meta.today（与 curate 的时间基准一致！）
    #    为什么不能直接用系统当天：离线样例模式有自己的时间基准（如样例里的 2026-12-24），
    #    若用真实系统日期写库，curate 按样例日期做跨天比较时会对不上。统一用候选池的 today 最稳。
    eff_date = date_str or cand_meta.get("today") or datetime.now().astimezone().strftime("%Y-%m-%d")
    try:
        base_d = date.fromisoformat(str(eff_date)[:10])
    except ValueError:
        return {"ok": False, "marked": 0, "reason": f"日期格式不对：{eff_date}（应为 YYYY-MM-DD）"}, 1

    # 4. 读旧库 → 只更新本次命中的条目 → 清理 30 天前老记录 → 原子写回
    store = load_seen(sdir)
    old_items_map = store.get("items") or {}
    newly_marked = 0
    updated_marked = 0
    marked_keys: list[str] = []

    seen_matched: set[str] = set()
    for u in urls:
        it = find_item_for_url(u, by_key, by_url)
        if it is None:
            continue
        ck = it["canonical_key"]
        if ck in seen_matched:
            continue
        seen_matched.add(ck)
        entry = {
            "last_pushed_date": base_d.isoformat(),
            "title": (it.get("title") or "")[:160],
            "url": it.get("url") or u,
            "marked_at": iso_z(parse_iso(cand_meta.get("now")) or datetime.now().astimezone()),
        }
        if ck in old_items_map and old_items_map[ck].get("last_pushed_date") == base_d.isoformat():
            updated_marked += 1
        else:
            newly_marked += 1
        old_items_map[ck] = entry
        marked_keys.append(ck)

    # 清理过期记录（日期解析不了的脏记录也顺手清掉，保持记忆库干净）
    cutoff = base_d - timedelta(days=KEEP_DAYS_IN_STORE)
    pruned = 0
    for k in list(old_items_map.keys()):
        try:
            d = date.fromisoformat(str(old_items_map[k].get("last_pushed_date") or "")[:10])
            if d < cutoff:
                del old_items_map[k]
                pruned += 1
        except ValueError:
            del old_items_map[k]
            pruned += 1

    store["items"] = old_items_map
    store["updated_at"] = iso_z(datetime.now().astimezone())
    store["last_digest"] = str(Path(digest_path).resolve())
    atomic_write_json(state_path, store)

    return {
        "ok": True,
        "marked": len(marked_keys),
        "newly_marked": newly_marked,
        "updated_marked": updated_marked,
        "pruned_old": pruned,
        "total_items_in_store": len(old_items_map),
        "date_recorded": base_d.isoformat(),
        "state_file": str(state_path.resolve()),
        "forced_without_audit": bool(force and not audit_rep.get("passed")),
    }, 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="把本期已发日报的条目写进已推记忆库（自动先过审计闸）")
    ap.add_argument("--digest", required=True, help="本期已写好的日报 Markdown 路径")
    ap.add_argument("--candidates", required=True, nargs="+", help="候选池 JSON 路径（可多个）")
    ap.add_argument("--extra-sources", nargs="*", default=None, help="额外搜索来源 JSON 路径（如 web_extra_sources.json）")
    ap.add_argument("--state-dir", default=None, help="已推库目录，默认技能目录下 data/")
    ap.add_argument("--date", default=None, help="记为哪一天已推（YYYY-MM-DD），默认取候选池 meta.today")
    ap.add_argument("--hours", type=float, default=None, help="审计时的时间窗小时数（默认取候选池 meta.hours）")
    ap.add_argument("--allow-outside-window", action="store_true", help="补遗模式下允许超窗条目写库")
    ap.add_argument("--force", action="store_true", help="人工强制写入（跳过内置审计闸，不建议 Agent 自行使用）")
    ap.add_argument("--json", action="store_true", help="只输出 JSON 结果")
    args = ap.parse_args()

    res, code = run_mark(
        digest_path=args.digest, candidates_paths=args.candidates,
        extra_sources=args.extra_sources, state_dir=args.state_dir, date_str=args.date,
        force=args.force, allow_outside_window=args.allow_outside_window, hours=args.hours,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
        return code

    if not res.get("ok"):
        print(f"[已推回写被拒绝] {res.get('reason')}")
        return code

    print(f"已推记忆回写成功：本期记入 {res['marked']} 条（新条目 {res['newly_marked']}，更新当天记录 {res['updated_marked']}），清理过期记录 {res['pruned_old']} 条。")
    print(f"记录日期：{res['date_recorded']}｜库内现有 {res['total_items_in_store']} 条已推记录")
    print(f"state_file: {res['state_file']}")
    if res.get("forced_without_audit"):
        print("警告：本次使用了 --force 跳过未通过的审计项。")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
