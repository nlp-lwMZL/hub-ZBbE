"""
audit_digest.py — 机器审计器：用纯规则检查日报里「眼睛容易漏、模型又最容易犯」的三类硬伤。

灵感来自课上演示的 `audit_deck.py`（能自动查的不要靠眼睛看）：
  模型写完一篇日报，肉眼看着很顺，但它可能悄悄编了一个看起来很真的 arXiv 链接、
  把上周的旧闻当今天新闻、或者同一篇论文在「今日重点」和「分方向速览」里讲了两遍。
  这三件事**用规则 100% 能查出来**，不必靠模型自己再读一遍（模型自查容易护短）。

检查的硬项（FAIL 会导致退出码 = 1，Agent 必须修改后重跑）：
  1. `url_grounding`      —— 日报里每个 URL 都必须在候选池（或 --extra-sources 搜索结果）里真实存在；
  2. `out_of_window_items` —— 引用的条目发布时间不能超过时间窗口（--allow-outside-window 可放行补遗场景）；
  3. `duplicate_items`    —— 同一篇论文/同一条新闻不能在两个不同条目块里重复出现；
  4. `min_items`          —— 去重后的真实条目数必须达到 --min-items（防偷懒少写）。

软提醒（WARN，不卡退出码，但会在输出里列出供模型自查）：
  - 缺少「总览/一句话」小节；
  - 额外搜索补充的来源缺少可靠发布日期（需要模型自己核实新旧）；
  - 离线样例数据但正文没标「离线样例」字样。

使用方式：
  python audit_digest.py --digest digest.md --candidates candidates.json --min-items 5
  python audit_digest.py --digest digest.md --candidates c1.json --extra-sources web_extra.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from digest_utils import (
    canonical_key_from_url,
    extract_urls_from_markdown,
    find_item_for_url,
    index_items,
    parse_iso,
    atomic_write_json,
)


def _load_items_from_file(path: str | Path) -> tuple[list[dict], dict]:
    """从候选池 JSON 或搜索结果 JSON 读取条目列表，兼容几种常见文件结构。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"找不到候选/来源文件：{p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    meta: dict = {}
    if isinstance(data, dict):
        meta = data.get("meta") or {}
        raw_items = data.get("items")
        if raw_items is None:
            raw_items = data.get("results")     # 兼容 DeepSeek 搜索接口原始返回 {"results": [...]}
    elif isinstance(data, list):
        raw_items = data
    else:
        raise ValueError(f"{p} 顶层既不是对象也不是数组，无法识别条目列表")

    items: list[dict] = []
    for r in raw_items or []:
        if not isinstance(r, dict) or not r.get("url"):
            continue
        url = str(r["url"]).strip()
        items.append({
            "title": r.get("title") or "",
            "url": url,
            "summary": r.get("summary") or r.get("snippet") or "",
            # 统一日期字段：curate 产出是 published_at，DeepSeek Search 返回是 date
            "published_at": r.get("published_at") or r.get("date") or "",
            "canonical_key": r.get("canonical_key") or canonical_key_from_url(url),
            "all_urls": r.get("all_urls") or [],
        })
    return items, meta


def _extract_item_blocks(text: str) -> list[tuple[str, set[str]]]:
    """把日报切成「一个个独立条目块」，用于查「同一篇论文被写进两条」。

    优先按模板格式切块：
      - `### ...` 开头的三级标题块（今日重点）；
      - 以 `- [` 开头的列表行块（分方向速览）。
    如果模型完全没按模板写（两种块都切不出来），退回按整篇统计，避免切块误报导致永远过不了审计。
    """
    lines = text.splitlines()
    blocks: list[tuple[str, list[str]]] = []
    cur_head: str | None = None
    cur_urls: list[str] = []

    def flush():
        nonlocal cur_head, cur_urls
        if cur_head is not None:
            blocks.append((cur_head, cur_urls))
        cur_head, cur_urls = None, []

    for ln in lines:
        stripped = ln.strip()
        if stripped.startswith("### "):
            flush()
            cur_head = stripped
            cur_urls.extend(extract_urls_from_markdown(stripped))
        elif stripped.startswith("- [") or stripped.startswith("* ["):
            flush()
            cur_head = stripped[:80]
            cur_urls.extend(extract_urls_from_markdown(stripped))
        else:
            if cur_head is not None:
                cur_urls.extend(extract_urls_from_markdown(stripped))
    flush()

    # 按块收集 canonical_key 集合（同一个块里同时写主链接和 HN 讨论链接不算重复）
    block_keys: list[tuple[str, set[str]]] = []
    for head, urls in blocks:
        keys = {canonical_key_from_url(u) for u in urls}
        if keys:
            block_keys.append((head, keys))
    return block_keys


def run_audit(digest_path: str | Path, candidates_paths: list[str | Path],
              *, extra_sources: list[str | Path] | None = None, min_items: int = 5,
              hours: float | None = None, allow_outside_window: bool = False,
              report_path: str | Path | None = None) -> tuple[dict, int]:
    """执行审计，返回 (报告 dict, 退出码)。退出码 0 = 无 FAIL；1 = 有 FAIL。"""
    checks: list[dict] = []

    def add(name: str, level: str, message: str, details=None):
        checks.append({"name": name, "status": level, "message": message, "details": details or []})

    # 0. 先读日报文件本身
    dp = Path(digest_path)
    if not dp.exists():
        add("digest_readable", "FAIL", f"日报文件不存在：{dp}。请先调用写文件工具保存日报。")
        report = {"ok": False, "passed": False, "digest": str(dp), "checks": checks}
        return report, 1
    text = dp.read_text(encoding="utf-8", errors="replace")
    if len(text.strip()) < 50:
        add("digest_readable", "FAIL", f"日报内容过短（{len(text.strip())} 字符），不像一份完整日报：{dp}")
        report = {"ok": False, "passed": False, "digest": str(dp), "checks": checks}
        return report, 1
    add("digest_readable", "PASS", f"日报文件存在且非空（{len(text)} 字符）")

    # 1. 汇总候选池与额外搜索来源
    all_items: list[dict] = []
    cand_meta: dict = {}
    try:
        for cp in candidates_paths:
            its, m = _load_items_from_file(cp)
            if not cand_meta and m:
                cand_meta = m
            all_items.extend(its)
    except Exception as e:
        add("candidates_readable", "FAIL", f"读取候选池文件失败：{type(e).__name__}: {e}")
        report = {"ok": False, "passed": False, "digest": str(dp), "checks": checks}
        return report, 1

    n_candidates_only = len(all_items)
    for es in extra_sources or []:
        try:
            its, _ = _load_items_from_file(es)
            all_items.extend(its)
        except Exception as e:
            add("extra_sources_readable", "WARN", f"额外来源文件 {es} 读取失败（{e}），已忽略。")

    by_key, by_url = index_items(all_items)

    # 2. 链接来源核查（核心防幻觉项）
    all_urls = extract_urls_from_markdown(text)
    unknown_urls: list[str] = []
    matched_items_by_url: dict[str, dict] = {}
    for u in all_urls:
        it = find_item_for_url(u, by_key, by_url)
        if it is None:
            unknown_urls.append(u)
        else:
            matched_items_by_url[u] = it

    if unknown_urls:
        add(
            "url_grounding", "FAIL",
            f"发现 {len(unknown_urls)} 个 URL 不在本次候选池/来源里（疑似凭记忆编造或拼写错误）：",
            unknown_urls,
        )
    else:
        add("url_grounding", "PASS", f"全部 {len(all_urls)} 个 URL 都能在候选池（{n_candidates_only} 条）及附加来源中找到对应原文。")

    # 3. 时间窗核查（防拿旧闻冒充今日）
    eff_hours = float(hours if hours is not None else (cand_meta.get("hours") or 36))
    now = parse_iso(cand_meta.get("now")) or datetime.now().astimezone()
    if not allow_outside_window:
        old_items: list[dict] = []
        unknown_date_titles: list[str] = []
        seen_keys_checked: set[str] = set()
        for u, it in matched_items_by_url.items():
            ck = it["canonical_key"]
            if ck in seen_keys_checked:
                continue
            seen_keys_checked.add(ck)
            dt = parse_iso(it.get("published_at"))
            if dt is None:
                # 候选池里的条目都有可靠 published_at；只有联网搜索补充的条目可能缺日期
                unknown_date_titles.append(it.get("title") or u)
            elif dt < (now - timedelta(hours=eff_hours)) or dt > (now + timedelta(hours=2)):
                old_items.append({
                    "title": (it.get("title") or "")[:80],
                    "url": u,
                    "published_at": it.get("published_at"),
                    "window_hours": eff_hours,
                })
        if old_items:
            add(
                "out_of_window_items", "FAIL",
                f"以下 {len(old_items)} 条发布时间超出近 {eff_hours:g} 小时窗口（若用户明确要补往期，请加 --allow-outside-window 并在日报注明「补遗」）：",
                old_items,
            )
        else:
            add("out_of_window_items", "PASS", f"已核对有日期的引用条目均在近 {eff_hours:g} 小时窗口内。")
        if unknown_date_titles:
            add(
                "unknown_date_sources", "WARN",
                f"有 {len(unknown_date_titles)} 条来源缺少可解析的发布日期（多为搜索补充源），请人工核对它们不是旧闻：",
                unknown_date_titles[:10],
            )
    else:
        add("out_of_window_items", "PASS", "已启用 --allow-outside-window（补遗/回顾模式），跳过时间窗硬限制。请确认日报标题旁已注明补遗。")

    # 4. 重复条目核查（同一篇论文不能在重点和速览里出现两遍）
    blocks = _extract_item_blocks(text)
    key_to_heads: dict[str, list[str]] = defaultdict(list)
    for head, keys in blocks:
        for k in keys:
            if head not in key_to_heads[k]:
                key_to_heads[k].append(head)
    dups = {k: hs for k, hs in key_to_heads.items() if len(hs) > 1}
    if dups:
        detail_list = []
        for k, hs in list(dups.items())[:10]:
            it = by_key.get(k) or {}
            detail_list.append({"title": it.get("title") or k, "appears_in": hs})
        add("duplicate_items", "FAIL", f"有 {len(dups)} 篇内容在不同条目块里重复出现（请只保留一次，同一篇跨源已合并）：", detail_list)
    else:
        add("duplicate_items", "PASS", "未发现同一内容在多个条目块里重复出现。")

    # 5. 条目数量核查（防偷懒）
    # 优先数「条目块里涉及的去重 canonical_key 数」，避免模型在文末堆一堆「参考链接」凑数
    block_key_union: set[str] = set()
    for _, keys in blocks:
        block_key_union |= keys
    unique_count = len(block_key_union) if blocks else len({it["canonical_key"] for it in matched_items_by_url.values()})
    if unique_count < int(min_items):
        add(
            "min_items", "FAIL",
            f"日报去重后条目数为 {unique_count}，少于要求的 --min-items {min_items}。"
            "若候选确实不足，可换更多候选写足，或在确认信源稀少后下调 --min-items 并在日报说明原因。",
        )
    else:
        add("min_items", "PASS", f"去重后条目数 {unique_count} ≥ 要求下限 {min_items}。")

    # 6. 软提醒：总览小节、离线样例标注
    if not re.search(r"(?m)^##\s+.*(总览|概览|速读|一句话)", text):
        add("has_overview", "WARN", "未检测到 `## 一句话总览`（或类似）小节，建议补一个 2~3 句的总览方便快速阅读。")
    else:
        add("has_overview", "PASS", "包含总览小节。")

    is_mock = bool(cand_meta.get("mock"))
    if is_mock and "离线样例" not in text:
        add("mock_label", "WARN", "候选来自离线样例（mock=true），但日报正文未写「离线样例」字样，容易让人误以为是真实今日新闻。")

    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    n_warn = sum(1 for c in checks if c["status"] == "WARN")
    passed = n_fail == 0
    report = {
        "ok": True,
        "passed": passed,
        "digest": str(dp.resolve()),
        "summary": {"fail": n_fail, "warn": n_warn, "pass": sum(1 for c in checks if c["status"] == "PASS")},
        "matched_item_count": len({it["canonical_key"] for it in matched_items_by_url.values()}),
        "item_count": unique_count,
        "checks": checks,
    }
    if report_path:
        try:
            atomic_write_json(report_path, report)
            report["report_file"] = str(Path(report_path).resolve())
        except Exception as e:
            add("report_save", "WARN", f"审计报告写入失败：{e}")
    return report, (0 if passed else 1)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="AI 日报机器审计：链接防编造 / 时间窗 / 去重 / 条数")
    ap.add_argument("--digest", required=True, help="待审计的日报 Markdown 文件路径")
    ap.add_argument("--candidates", required=True, nargs="+", help="候选池 JSON 文件路径（curate_candidates.py 产出，可多个）")
    ap.add_argument("--extra-sources", nargs="*", default=None, help="额外搜索补充来源 JSON（支持搜索结果 {" + '"results": [...]}' + " 或列表）")
    ap.add_argument("--min-items", type=int, default=5, help="去重后最少条目数，默认 5")
    ap.add_argument("--hours", type=float, default=None, help="时间窗小时数（默认取候选池 meta.hours，缺省 36）")
    ap.add_argument("--allow-outside-window", action="store_true", help="用户明确要求补往期/回顾时加，放行超时间窗条目")
    ap.add_argument("--report", default=None, help="可选：把审计报告 JSON 写到指定路径")
    ap.add_argument("--json", action="store_true", help="只输出 JSON 审计报告")
    args = ap.parse_args()

    report, code = run_audit(
        args.digest, args.candidates, extra_sources=args.extra_sources,
        min_items=args.min_items, hours=args.hours,
        allow_outside_window=args.allow_outside_window, report_path=args.report,
    )

    if args.json:
        print(json.dumps(report, ensure_ascii=False))
        return code

    print("=" * 72)
    print(f"日报审计结果：{'全部通过 PASS' if report['passed'] else '未通过 FAIL'}  "
          f"(PASS {report['summary']['pass']} / WARN {report['summary']['warn']} / FAIL {report['summary']['fail']})")
    print("=" * 72)
    for c in report["checks"]:
        print(f"[{c['status']}] {c['name']}: {c['message']}")
        for d in c.get("details") or []:
            if isinstance(d, dict):
                print("    - " + json.dumps(d, ensure_ascii=False)[:220])
            else:
                print(f"    - {d}")
    print()
    if report["passed"]:
        print("下一步：硬项已全部通过。如果用户需要长期去重，现在可以运行 mark_published.py 把本期条目写入已推记忆。")
    else:
        print("下一步：请按上面 FAIL 项修改日报文件（不要改审计规则、不要编造候选），保存后重新运行本审计脚本。")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
