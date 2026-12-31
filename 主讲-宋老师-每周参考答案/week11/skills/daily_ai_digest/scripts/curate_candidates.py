"""
curate_candidates.py — 粗筛器：时间窗过滤、跨源合并去重、跨天已推排除、口味打分。

为什么要有这一层（脚本粗筛），不把所有原始抓取直接丢给大模型：
  三个信源一天抓下来可能有 200~400 条，摘要加起来十几万字符。直接塞给模型：
    1. 上下文窗口装不下（或挤掉系统提示与技能正文，这正是「窗口膨胀」的典型来源）；
    2. 同一篇论文在 arXiv、HF Daily、HN 各出现一次，模型很容易重复写进日报；
    3. 昨天推过的新闻今天又出现，用户每天看日报却天天看到重复内容。
  所以先用**确定性、零 token 成本的 Python 规则**把 300 条收敛成 Top 40 的精简候选池落盘，
  再把「哪 5 条最值得看、怎么写成人话」交给模型判断。规则负责体力活，模型负责品味活。

使用方式：
  python curate_candidates.py --input <raw_xxx.json> --hours 36 --top 40
  python curate_candidates.py --input <raw_xxx.json> --include-today          # 同一天重跑日报
  python curate_candidates.py --input <raw_xxx.json> --include embodied,具身  # 本次临时加重口味（不改档案）
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

from digest_utils import (
    DEFAULT_STATE_DIR,
    atomic_write_json,
    canonical_key_from_url,
    extract_arxiv_id,
    iso_z,
    load_seen,
    load_taste,
    normalize_url,
    parse_iso,
    unique_path,
)

# 各信源在合并时的优先级：有 arXiv 原文摘要与标题时优先采用，HF 热度高适合展示，HN 偏讨论
_SOURCE_PRIORITY = {"arxiv": 0, "hf": 1, "hn": 2}


def _in_window(ts: str | None, now: datetime, hours: float) -> bool:
    dt = parse_iso(ts)
    if dt is None:
        return False
    return (now - timedelta(hours=hours)) <= dt <= (now + timedelta(hours=2))


def _local_today(now: datetime) -> date:
    """按本机时区取「今天是几号」——日报按用户本地日历天算，跨天判断也用本地日期。"""
    return now.astimezone().date()


def _resolve_input_files(inputs: list[str] | None, out_dir: Path) -> list[Path]:
    if inputs:
        files = [Path(p) for p in inputs]
        missing = [str(p) for p in files if not p.exists()]
        if missing:
            raise FileNotFoundError(f"找不到输入原始数据文件：{missing}。请先运行 fetch_feeds.py，并把返回的 raw_file 路径传给 --input。")
        return [p.resolve() for p in files]
    # 没传 --input 时自动找输出目录里最新的一份 raw_*.json，防止新手卡在这个必填参数上
    search_dirs = [out_dir, Path.cwd() / "outputs"]
    found: list[Path] = []
    for d in search_dirs:
        if d.is_dir():
            found.extend(d.glob("raw_*.json"))
    if not found:
        raise FileNotFoundError(
            f"未指定 --input，且在 {[str(d) for d in search_dirs]} 下没找到 raw_*.json。"
            "请先运行 fetch_feeds.py。"
        )
    return [max(found, key=lambda p: p.stat().st_mtime).resolve()]


def _merge_raw_items(raw_items: list[dict], now: datetime, hours: float) -> tuple[dict[str, dict], int]:
    """先按时间窗过滤单条原始数据，再按 canonical_key 合并跨源重复条目。

    合并键的选择：
      - 只要能拿到 arXiv 编号（不管是 arXiv 源、HF 论文，还是 HN 链接指向 arxiv.org/abs/...），
        就用 `arxiv:<编号>` 作为同一个键——这样「同一篇论文的三个讨论入口」能合成一条。
      - 没有 arXiv 编号的普通新闻，用归一化 URL 作为键（去掉 utm 追踪参数后相同即合并）。
    """
    merged: dict[str, dict] = {}
    in_window_count = 0

    for it in raw_items:
        pub = it.get("published_at") or ""
        if not _in_window(pub, now, hours):
            continue
        in_window_count += 1

        extra = it.get("extra") or {}
        url = (it.get("url") or "").strip()
        ax_id = extra.get("arxiv_id") or extract_arxiv_id(url)
        key = f"arxiv:{ax_id}" if ax_id else canonical_key_from_url(url)

        src = it.get("source") or "unknown"
        urls_to_add = [u for u in [url, extra.get("hn_url"), extra.get("hf_page")] if u]
        if ax_id:
            urls_to_add.append(f"https://arxiv.org/abs/{ax_id}")

        if key not in merged:
            merged[key] = {
                "canonical_key": key,
                "arxiv_id": ax_id or "",
                "title": (it.get("title") or "").strip(),
                "url": f"https://arxiv.org/abs/{ax_id}" if ax_id else url,
                "all_urls": [],
                "summary": (it.get("summary") or "").strip(),
                "published_at": pub,
                "latest_at": pub,
                "sources": [src],
                "upvotes": int(extra.get("upvotes") or 0),
                "points": int(extra.get("points") or 0),
                "num_comments": int(extra.get("num_comments") or 0),
                "github_repo": extra.get("github_repo") or "",
                "hn_url": extra.get("hn_url") or "",
            }
            if not merged[key]["url"] and extra.get("hf_page"):
                merged[key]["url"] = extra["hf_page"]

        rec = merged[key]
        for u in urls_to_add:
            nu = normalize_url(u)
            if nu and nu not in {normalize_url(x) for x in rec["all_urls"]}:
                rec["all_urls"].append(u)
        if src not in rec["sources"]:
            rec["sources"].append(src)
        # 标题与摘要择优：优先 arXiv 的准确标题与完整摘要；长度作为次选依据
        if src == "arxiv" and it.get("title"):
            rec["title"] = it["title"].strip()
        elif len(it.get("title") or "") > len(rec["title"]):
            rec["title"] = (it.get("title") or rec["title"]).strip()
        if len(it.get("summary") or "") > len(rec["summary"]):
            rec["summary"] = (it.get("summary") or "").strip()[:1200]
        # 时间：published_at 保留主时间（arXiv 首次提交优先，其余取最新），latest_at 记录各源最新一次出现时间
        if src == "arxiv":
            rec["published_at"] = pub
        rec["latest_at"] = max([rec.get("latest_at") or pub, pub])

        # 热度与代码仓库字段合并：取最大值而非累加（同一篇论文被多次转发不应靠叠加刷高热度假象）
        rec["upvotes"] = max(rec["upvotes"], int(extra.get("upvotes") or 0))
        rec["points"] = max(rec["points"], int(extra.get("points") or 0))
        rec["num_comments"] = max(rec["num_comments"], int(extra.get("num_comments") or 0))
        if extra.get("github_repo") and not rec["github_repo"]:
            rec["github_repo"] = extra["github_repo"]
        if extra.get("hn_url") and not rec["hn_url"]:
            rec["hn_url"] = extra["hn_url"]
        # 确保 HF 页面链接也在 all_urls 里（即使没有单独传 url）
        if extra.get("hf_page") and extra["hf_page"] not in rec["all_urls"]:
            rec["all_urls"].append(extra["hf_page"])

    for rec in merged.values():
        rec["sources"].sort(key=lambda s: _SOURCE_PRIORITY.get(s, 9))
        if not rec["all_urls"]:
            rec["all_urls"] = [rec["url"]]
    return merged, in_window_count


def _is_blocked(text_lower: str, block_kws: list[str]) -> str | None:
    for kw in block_kws:
        k = str(kw).strip().lower()
        if k and k in text_lower:
            return k
    return None


def _score_and_classify(rec: dict, taste: dict, extra_include: list[str]) -> tuple[float, list[str], str]:
    """给候选打分、给打分理由、粗分方向小节。

    打分设计哲学：
      - **完全透明**：每个加减分项都写进 `score_reasons` 返回，模型与用户都能看到「为什么排前面」；
      - **分档加热度，不用原值线性相加**：HN 偶尔有 2000 分的爆款，HF 偶尔有 500 赞，若直接按点数
        线性加分，一条爆款就能把方向全占满；分档（如 HF ≥80 赞加 10 分）能保留「热度是质量信号」
        又不至于垄断排序；
      - **脚本分只是粗排**：最终挑哪 5 条进「今日重点」由模型读摘要决定（SKILL.md 已写明）。
    """
    title_l = (rec["title"] or "").lower()
    sum_l = (rec["summary"] or "").lower()
    both_l = title_l + "\n" + sum_l

    score = 10.0
    reasons: list[str] = []

    # 1. 本次临时关注关键词（--include）：优先级最高
    if extra_include:
        hits = [k for k in extra_include if k.lower() in both_l]
        inc_bonus = 0.0
        for k in hits:
            inc_bonus += 4 if k.lower() in title_l else 2
        inc_bonus = min(inc_bonus, 24.0)   # 防刷分上限：避免堆关键词的帖子靠一个词霸榜
        if inc_bonus:
            score += inc_bonus
            reasons.append(f"本次指定关键词命中 {len(hits)} 个 +{inc_bonus:g}")

    # 2. 口味档案加分关键词：标题命中权重 ×2，摘要命中 ×1（标题比正文摘要更能说明主题）
    boost = taste.get("boost_keywords") or {}
    if isinstance(boost, list):   # 允许用户把 boost_keywords 写成简单数组（不加权重）也能跑
        boost = {k: 2 for k in boost}
    boost_sum = 0.0
    boost_names: list[str] = []
    for kw, w in boost.items():
        k = str(kw).strip().lower()
        if not k:
            continue
        w_f = float(w)
        if k in title_l:
            add = w_f * 2
            boost_sum += add
            boost_names.append(k)
        elif k in sum_l:
            add = w_f
            boost_sum += add
            boost_names.append(k)
    boost_sum = min(boost_sum, 40.0)
    if boost_sum:
        score += boost_sum
        reasons.append(f"方向关键词 {len(boost_names)} 个（{', '.join(boost_names[:4])}） +{boost_sum:g}")

    # 3. 降权关键词（不做硬上限，用户明确要求少看的就该排后面）
    penalty = taste.get("penalty_keywords") or {}
    if isinstance(penalty, list):
        penalty = {k: 5 for k in penalty}
    pen_sum = 0.0
    for kw, p in penalty.items():
        k = str(kw).strip().lower()
        if k and k in both_l:
            pen_sum += float(p)
    if pen_sum:
        score -= pen_sum
        reasons.append(f"降权词命中 -{pen_sum:g}")

    # 4. 社区热度信号分档加成（多源合并后，两个源的热度都能加上，鼓励交叉验证过的好内容）
    uv = int(rec.get("upvotes") or 0)
    if uv >= 200:
        score += 14; reasons.append("HF 高赞(≥200) +14")
    elif uv >= 80:
        score += 10; reasons.append("HF 高赞(≥80) +10")
    elif uv >= 30:
        score += 6; reasons.append("HF 赞数(≥30) +6")
    elif uv > 0:
        score += 2

    pts = int(rec.get("points") or 0)
    if pts >= 300:
        score += 12; reasons.append("HN 高分(≥300) +12")
    elif pts >= 100:
        score += 8; reasons.append("HN 热度(≥100) +8")
    elif pts >= 30:
        score += 4; reasons.append("HN 热度(≥30) +4")
    elif pts >= 10:
        score += 1

    # 5. 多源共振：同一篇东西同时被 arXiv + HF Daily / HN 多个独立渠道选中，质量信号更强
    n_src = len(rec.get("sources") or [])
    if n_src >= 2:
        multi_bonus = min(8 * (n_src - 1), 12)
        score += multi_bonus
        reasons.append(f"跨 {n_src} 源同时出现 +{multi_bonus}")

    # 6. 方向归类提示（给模型一个分栏建议，模型读完标题与摘要仍可自行调整）
    dir_kws = taste.get("direction_keywords") or {}
    best_dir, best_dscore = "其他前沿", 0
    for dname, kws in dir_kws.items():
        dscore = 0
        for k in kws:
            kl = str(k).strip().lower()
            if not kl:
                continue
            if kl in title_l:
                dscore += 2
            elif kl in sum_l:
                dscore += 1
        if dscore > best_dscore:
            best_dscore, best_dir = dscore, dname
    if best_dir == "其他前沿":
        reasons.append("未命中方向词表，归为「其他前沿」")

    return round(score, 2), reasons[:4], best_dir


def run_curate(*, inputs: list[str] | None = None, hours: float = 36, top: int = 40,
               days: int = 7, state_dir: str | Path | None = None, out_dir: str | Path | None = None,
               out: str | Path | None = None, include_today: bool = False, taste_file: str | None = None,
               include_kws: list[str] | None = None, exclude_kws: list[str] | None = None,
               now_str: str | None = None) -> tuple[dict, int]:
    """执行粗筛，返回 (摘要 dict, 退出码)。"""
    out_dir_p = Path(out_dir) if out_dir else (Path.cwd() / "outputs")
    sdir = Path(state_dir) if state_dir else DEFAULT_STATE_DIR

    try:
        files = _resolve_input_files(inputs, out_dir_p)
        raw_payloads = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}, 1

    metas = [p.get("meta") or {} for p in raw_payloads]
    all_raw: list[dict] = []
    for p in raw_payloads:
        all_raw.extend(p.get("items") or [])

    mock = any(bool(m.get("mock")) for m in metas)
    # 时间基准优先级：显式 --now > 原始采集文件 meta.now（快照一致）> 当前真实时间
    now = parse_iso(now_str) if now_str else None
    if now is None:
        now = parse_iso(metas[0].get("now")) or datetime.now().astimezone()
    today_d = _local_today(now)

    taste, taste_warnings = load_taste(taste_file)
    merged, in_window_count = _merge_raw_items(all_raw, now, hours)

    seen = load_seen(sdir)
    seen_items = seen.get("items") or {}

    block_list = list(taste.get("block_keywords") or []) + list(exclude_kws or [])
    excluded_block: list[dict] = []
    excluded_seen_recent: list[dict] = []
    excluded_seen_today: list[dict] = []
    candidates: list[dict] = []

    for key, rec in merged.items():
        # 1) 跨天已推过滤（只查最近 days 天；库太老的历史不拦）
        entry = seen_items.get(key)
        if entry and isinstance(entry, dict):
            try:
                pushed_d = date.fromisoformat(str(entry.get("last_pushed_date") or "")[:10])
            except ValueError:
                pushed_d = None
            if pushed_d is not None:
                age = (today_d - pushed_d).days
                if age == 0 and not include_today:
                    excluded_seen_today.append({"title": rec["title"], "url": rec["url"], "last_pushed_date": str(pushed_d)})
                    continue
                if 0 < age <= days:
                    excluded_seen_recent.append({"title": rec["title"], "url": rec["url"], "last_pushed_date": str(pushed_d)})
                    continue

        # 2) 硬性屏蔽词过滤
        hit_block = _is_blocked((rec["title"] + "\n" + rec["summary"]).lower(), block_list)
        if hit_block is not None:
            excluded_block.append({"title": rec["title"], "url": rec["url"], "keyword": hit_block})
            continue

        # 3) 打分与方向提示
        extra_inc = [k.strip() for k in (include_kws or []) if k.strip()]
        sc, reasons, dir_hint = _score_and_classify(rec, taste, extra_inc)
        rec["score"] = sc
        rec["score_reasons"] = reasons
        rec["direction_hint"] = dir_hint
        candidates.append(rec)

    # 排序：分数优先，同分取最近在各源出现时间新的
    candidates.sort(key=lambda r: (r["score"], r["latest_at"]), reverse=True)
    pool_size = max(1, int(top))
    selected = candidates[:pool_size]
    overflow = candidates[pool_size:]

    all_errors = []
    for m in metas:
        all_errors.extend(m.get("errors") or [])

    created_at = datetime.now().astimezone()
    out_path = Path(out).resolve() if out else unique_path(
        (files[0].parent if inputs else out_dir_p) / f"candidates_{today_d.isoformat()}_{created_at.strftime('%H%M%S')}.json"
    ).resolve()

    section_order = taste.get("section_order") or list((taste.get("focus_directions") or {}).keys())
    payload = {
        "meta": {
            "created_at": created_at.isoformat(timespec="seconds"),
            "now": iso_z(now),
            "today": today_d.isoformat(),
            "hours": hours,
            "top": pool_size,
            "mock": mock,
            "input_files": [str(p) for p in files],
            "state_file": str((sdir / "seen_items.json").resolve()),
            "days_excluded": days,
            "include_today": bool(include_today),
            "include_keywords": [k.strip() for k in (include_kws or []) if k.strip()],
            "profile_warnings": taste_warnings,
            "failed_sources": sorted({er.get("source", "") for er in all_errors if isinstance(er, dict) and er.get("source")}),
            "stats": {
                "input_raw_total": len(all_raw),
                "in_window": in_window_count,
                "after_merge_unique": len(merged),
                "excluded_seen_recent": len(excluded_seen_recent),
                "excluded_seen_today": len(excluded_seen_today),
                "excluded_block": len(excluded_block),
                "after_filter": len(candidates),
                "in_pool": len(selected),
                "overflow_below_top": len(overflow),
            },
            "taste_guide": {
                "top_picks": int(taste.get("top_picks") or 5),
                "section_order": section_order,
                "quick_briefs_per_section": int(taste.get("quick_briefs_per_section") or 3),
                "paper_to_news_ratio": taste.get("paper_to_news_ratio", ""),
            },
        },
        "items": selected,
        # 被排除与落选清单也留在落盘 JSON 里（不打印到 stdout），方便复盘「昨天推过的哪条今天被拦了」
        "filtered_out_sample": {
            "seen_recent": excluded_seen_recent[:20],
            "seen_today": excluded_seen_today[:20],
            "blocked": excluded_block[:20],
            "overflow": [{"title": r["title"], "score": r["score"], "url": r["url"]} for r in overflow[:20]],
        },
    }
    atomic_write_json(out_path, payload)

    summary = {
        "ok": True,
        "mock": mock,
        "candidates_file": str(out_path),
        "now_used": iso_z(now),
        "today": today_d.isoformat(),
        "hours": hours,
        "items": selected,       # 供宿主代码直接取用（stdout 里只打印前 print_top 条）
        "stats": payload["meta"]["stats"],
        "failed_sources": payload["meta"]["failed_sources"],
        "profile_warnings": taste_warnings,
        "taste_guide": payload["meta"]["taste_guide"],
    }
    return summary, 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="AI 情报粗筛：去重合并 + 跨天已推排除 + 口味打分")
    ap.add_argument("--input", nargs="*", default=None, help="fetch_feeds.py 产出的 raw JSON（可多个；不传则自动找最新）")
    ap.add_argument("--hours", type=float, default=36, help="精确时间窗口（小时），默认 36")
    ap.add_argument("--top", type=int, default=40, help="候选池最多保留多少条供模型挑选，默认 40")
    ap.add_argument("--days", type=int, default=7, help="排除最近多少天已推过的条目，默认 7 天")
    ap.add_argument("--state-dir", default=None, help="已推库所在目录，默认技能目录下的 data/")
    ap.add_argument("--out-dir", default=None, help="候选池 JSON 输出目录（默认与输入 raw 文件同目录）")
    ap.add_argument("--out", default=None, help="显式指定候选池 JSON 输出路径")
    ap.add_argument("--include-today", action="store_true", help="同一天内重跑/更新日报时加：不排除「今天已推」的条目（仍排除前几天推过的）")
    ap.add_argument("--taste-file", default=None, help="自定义 taste_profile.md 路径（默认用技能目录内的）")
    ap.add_argument("--include", default="", help="本次临时加重的关键词，逗号分隔（如 embodied,具身），不改长期口味档案")
    ap.add_argument("--exclude", default="", help="本次临时屏蔽的关键词，逗号分隔（如 crypto,nft）")
    ap.add_argument("--now", default=None, help="指定时间基准（ISO），测试复现用")
    ap.add_argument("--print-top", type=int, default=25, help="控制台本页打印多少条候选预览，默认 25（紧凑格式一页完整放下，避免输出被截断）")
    ap.add_argument("--offset", type=int, default=0, help="候选预览起始偏移量（从第几条开始看），默认 0；想看下一页传 --offset 25")
    ap.add_argument("--json", action="store_true", help="输出 JSON 摘要（不含候选全文，只给统计与路径）")
    args = ap.parse_args()

    summary, code = run_curate(
        inputs=args.input, hours=args.hours, top=args.top, days=args.days,
        state_dir=args.state_dir, out_dir=args.out_dir, out=args.out,
        include_today=args.include_today, taste_file=args.taste_file,
        include_kws=[k.strip() for k in args.include.split(",") if k.strip()],
        exclude_kws=[k.strip() for k in args.exclude.split(",") if k.strip()],
        now_str=args.now,
    )

    if args.json:
        printable = {k: v for k, v in summary.items() if k != "items"}
        print(json.dumps(printable, ensure_ascii=False))
        return code

    if not summary.get("ok"):
        print(f"[粗筛失败] {summary.get('error')}")
        return code

    st = summary["stats"]
    if summary.get("mock"):
        print("【离线样例】候选来自本地模拟数据，不是真实今日新闻。")
    print(f"粗筛漏斗：原始 {st['input_raw_total']} 条 → 时间窗内 {st['in_window']} 条 → 跨源合并后 {st['after_merge_unique']} 条")
    print(f"  排除近 {args.days} 天已推：{st['excluded_seen_recent']} 条｜排除今天已推（可用 --include-today 放行）：{st['excluded_seen_today']} 条｜屏蔽词过滤：{st['excluded_block']} 条")
    print(f"  候选池收录：{st['in_pool']} 条（另有 {st['overflow_below_top']} 条分数较低未进候选池，完整列表见 candidates_file 的 filtered_out_sample）")
    if summary.get("failed_sources"):
        print(f"注意：以下来源本次抓取失败，写日报覆盖说明时要注明：{summary['failed_sources']}")
    for w in summary.get("profile_warnings") or []:
        print(f"[口味配置警告] {w}")
    tg = summary.get("taste_guide") or {}
    print(f"口味建议（来自 taste_profile.md）：今日重点 {tg.get('top_picks')} 条，速览小节顺序 {tg.get('section_order')}")
    print(f"candidates_file: {summary['candidates_file']}")

    items = summary.get("items") or []
    offset = max(0, int(args.offset))
    n_preview = max(1, min(int(args.print_top), max(1, len(items) - offset)))
    page_items = items[offset:offset + n_preview]
    if items:
        if page_items:
            print(f"\n候选预览（第 {offset + 1}~{offset + len(page_items)} 条 / 候选池共 {len(items)} 条）：")
            for idx, it in enumerate(page_items, start=offset + 1):
                heat_parts = []
                if it.get("upvotes"):
                    heat_parts.append(f"HF {it['upvotes']}赞")
                if it.get("points"):
                    heat_parts.append(f"HN {it['points']}分")
                heat = "/".join(heat_parts) if heat_parts else "无热度值"
                print(f"[{idx}] 分{it['score']}｜{','.join(it['sources'])}｜{heat}｜{it['latest_at'][:10]}｜{it['direction_hint']}")
                print(f"    {it['title'][:95]}")
                print(f"    {it['url']}  ｜ {it.get('summary', '')[:135]}")
            end_i = offset + len(page_items)
            if end_i < len(items):
                print(f"\n（还有第 {end_i + 1}~{len(items)} 条未显示。一般直接从本页挑重点与速览即可；确实要看下一页时，用相同命令加 --offset {end_i} 再运行一次。）")
            else:
                print("\n（已显示到候选池末尾。接下来直接从上面候选里挑重点与速览、写日报即可。）")
        else:
            print(f"\n--offset {offset} 超出了候选池总数 {len(items)}，请减小 --offset。")
    else:
        print("\n候选池为空！请按 SKILL.md 第 3 步处理：放宽 --hours（如 72/96）或检查是否全部被已推库排除（同日重跑加 --include-today）。")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
