"""
fetch_feeds.py — 多信源采集 AI 前沿原始条目（默认三个免费、无需 API Key 的信源）。

教学重点：
  1. 默认源为什么选 arXiv + Hugging Face Daily Papers + Hacker News：分别对应「一手论文」
     「社区精选论文」「工程与产品动态」，而且全部免费、不要 Key、返回结构化数据（Atom XML / JSON），
     不需要解析脆弱的网页 HTML。
  2. 单源失败降级：三个源是并列关系，任何一个超时/被墙/返回非 200，只把它的报错写进 `errors`，
     其余源照常落盘。只要还有一个源成功，进程退出码就是 0（但会标注 partial=true）。
  3. 原始结果落盘、stdout 只给「句柄 + 统计」：几百条摘要全打印到 stdout 会把模型上下文撑爆，
     所以完整数据写进 JSON 文件，stdout 只打印路径与统计数字，让下一步脚本读文件。

使用方式：
  python fetch_feeds.py --hours 36
  python fetch_feeds.py --hours 72 --sources arxiv,hf
  python fetch_feeds.py --mock                      # 离线演示/自检：读本地样例 JSON，不联网
  python fetch_feeds.py --fail-source arxiv         # 故障演练：人为让 arXiv 失败，看降级是否生效

依赖：requests（XML 用标准库 xml.etree.ElementTree，不需要装 feedparser）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from digest_utils import (
    PROJECT_ROOT,
    extract_arxiv_id,
    iso_z,
    parse_iso,
    atomic_write_json,
    unique_path,
)

ARXIV_API = "https://export.arxiv.org/api/query"
HF_DAILY_API = "https://huggingface.co/api/daily_papers"
HN_SEARCH_API = "https://hn.algolia.com/api/v1/search_by_date"

# 请求头礼貌标明用途：部分公共 API（arXiv）会对无标识的高频爬虫限流
USER_AGENT = "badou-ai-digest-skill/1.0 (educational homework demo)"

_ATOM_NS = {
    "a": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _in_window(ts: str | None, now: datetime, hours: float) -> bool:
    """判断时间戳是否落在 [now - hours, now + 2h] 内。

    上界多放 2 小时是为了容忍极小的时钟偏差/公告时间取整（arXiv 批次时间戳偶尔会比当前时间略靠后），
    但不能无限制放行「未来时间」的脏数据。
    """
    dt = parse_iso(ts)
    if dt is None:
        return False
    return (now - timedelta(hours=hours)) <= dt <= (now + timedelta(hours=2))


def _describe_request_error(source: str, e: Exception) -> str:
    """把底层网络异常翻成人话，特别是内网 HTTPS 证书拦截。"""
    if isinstance(e, requests.exceptions.SSLError):
        return (
            f"{source} TLS 证书校验失败（很可能是公司/学校网络 HTTPS 代理拦截）。"
            "请换直连外网网络，或设置 REQUESTS_CA_BUNDLE 指向可信根证书；不要用 verify=False 绕过。"
        )
    if isinstance(e, requests.exceptions.Timeout):
        return f"{source} 请求超时（可稍后重试，或先只用其余源）。"
    if isinstance(e, requests.exceptions.ConnectionError):
        return f"{source} 连接失败（检查网络连接或该域名是否被网络策略屏蔽）。"
    return f"{source} 请求异常：{type(e).__name__}: {str(e)[:200]}"


# ──────────────────────────────────────────────────────────────────────────────
# 三个真实信源
# ──────────────────────────────────────────────────────────────────────────────

def fetch_arxiv(hours: float, now: datetime, *, cats: str, max_results: int,
                arxiv_query: str = "", timeout: float = 30.0) -> tuple[list[dict], dict]:
    """抓 arXiv 最新投稿。

    两个关键细节（都是踩坑换来的）：
      1. 用 `submittedDate:[起 TO 止]` 在**服务端**过滤时间窗，而不是只拉 `sortBy=submittedDate`
         的前 100 条本地再筛：实测四大分类最新 100 篇只覆盖约 3 小时投稿跨度（论文按批次集中放出），
         本地再筛 36 小时会漏掉绝大部分。
      2. 传给 `requests` 的查询串里写普通**空格**（如 `cat:cs.AI OR cat:cs.CL`），不要手写 `+OR+`——
         `requests` 会把字面 `+` 编码成 `%2B`，arXiv 收到后当成加号运算符，**静默返回 0 条**（不报 HTTP 错误）。
    """
    cat_list = [c.strip() for c in cats.split(",") if c.strip()]
    cat_expr = " OR ".join(f"cat:{c}" for c in cat_list)
    start_s = (now - timedelta(hours=hours)).strftime("%Y%m%d%H%M")
    end_s = (now + timedelta(hours=1)).strftime("%Y%m%d%H%M")
    query = f"({cat_expr}) AND submittedDate:[{start_s} TO {end_s}]"
    if arxiv_query.strip():
        query += f" AND ({arxiv_query.strip()})"

    params = {
        "search_query": query,          # 普通空格，切勿写 '+OR+'
        "start": 0,
        "max_results": max(1, min(int(max_results), 300)),
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    try:
        resp = requests.get(ARXIV_API, params=params, timeout=timeout,
                            headers={"User-Agent": USER_AGENT})
    except Exception as e:
        raise RuntimeError(_describe_request_error("arXiv", e)) from e
    if resp.status_code != 200:
        raise RuntimeError(f"arXiv 返回 HTTP {resp.status_code}（{resp.text[:150]}）")

    try:
        root = ET.fromstring(resp.content)
    except ET.ParseError as e:
        raise RuntimeError(f"arXiv 返回内容不是合法 XML：{e}") from e

    total_el = root.find("opensearch:totalResults", _ATOM_NS)
    total_in_window = int(total_el.text) if (total_el is not None and (total_el.text or "").isdigit()) else None

    items: list[dict] = []
    for entry in root.findall("a:entry", _ATOM_NS):
        raw_id = entry.findtext("a:id", "", _ATOM_NS)
        ax_id = extract_arxiv_id(raw_id)
        if not ax_id:
            continue
        published = entry.findtext("a:published", "", _ATOM_NS)
        updated = entry.findtext("a:updated", "", _ATOM_NS)
        cats_of_item = [c.attrib.get("term", "") for c in entry.findall("a:category", _ATOM_NS)]
        authors = [a.findtext("a:name", "", _ATOM_NS) for a in entry.findall("a:author", _ATOM_NS)]
        authors = [a for a in authors if a][:6]
        summary = _clean(entry.findtext("a:summary", "", _ATOM_NS))[:1200]
        # 统一链接：https + 去版本号，方便和 HF/HN 里指向同一篇论文的链接合并
        abs_url = f"https://arxiv.org/abs/{ax_id}"
        items.append({
            "source": "arxiv",
            "title": _clean(entry.findtext("a:title", "", _ATOM_NS)),
            "url": abs_url,
            "summary": summary,
            "published_at": iso_z(parse_iso(published)) if parse_iso(published) else "",
            "extra": {
                "arxiv_id": ax_id,
                "updated_at": iso_z(parse_iso(updated)) if parse_iso(updated) else "",
                "categories": cats_of_item,
                "authors": authors,
            },
        })

    note = f"分类 {cats}，服务端时间窗内总投稿 {total_in_window if total_in_window is not None else '?'} 篇，本次取最新 {len(items)} 篇"
    if total_in_window and total_in_window > len(items):
        note += "（受 --arxiv-max 限制未取全，其余由 HF 精选与关键词口味分补充；想全取可加大 --arxiv-max）"
    return items, {"raw_count": len(items), "total_in_window": total_in_window, "note": note}


def fetch_hf(hours: float, now: datetime, *, timeout: float = 25.0) -> tuple[list[dict], dict]:
    """抓 Hugging Face Daily Papers（社区每日精选论文，自带点赞数与 GitHub 仓库）。

    时间字段必须用 `paper.submittedOnDailyAt`（入选当天 Daily Papers 的时间）：
    接口顶层的 `publishedAt` 实测会比 `submittedOnDailyAt` 早 1~2 天，用它过滤会把今天新上榜的
    精选论文误判成旧闻。同时把论文自己的首发时间 `paper.publishedAt` 存到 `paper_published_at`
    供参考——「入选 Daily 时间」和「论文首发时间」是两回事。
    """
    try:
        resp = requests.get(HF_DAILY_API, timeout=timeout, headers={"User-Agent": USER_AGENT})
    except Exception as e:
        raise RuntimeError(_describe_request_error("HuggingFace", e)) from e
    if resp.status_code != 200:
        raise RuntimeError(f"Hugging Face Daily Papers 返回 HTTP {resp.status_code}")

    raw_list = resp.json()
    if not isinstance(raw_list, list):
        raise RuntimeError("Hugging Face Daily Papers 返回结构不是列表")

    items: list[dict] = []
    for row in raw_list:
        if not isinstance(row, dict):
            continue
        paper = row.get("paper") or {}
        daily_ts = paper.get("submittedOnDailyAt") or row.get("publishedAt")
        # HF 按天更新（日期 00:00 UTC），窗口下限同样按小时卡；若用户传 --hours 24 跨零点，
        # 用 max(hours, 28) 的容忍带保证「昨天那批 Daily」不会在凌晨被全滤掉，精筛交给 curate。
        if not _in_window(daily_ts, now, max(hours, 28)):
            continue
        ax_id = extract_arxiv_id(paper.get("id"), allow_bare=True)
        title = _clean(row.get("title") or paper.get("title"))
        summary = _clean(paper.get("summary") or row.get("summary"))[:1200]
        # HF 论文主页链接也存进 extra，后续合并时放进 all_urls 作为合法引用
        hf_page = f"https://huggingface.co/papers/{ax_id}" if ax_id else ""
        gh = paper.get("githubRepo") or ""
        items.append({
            "source": "hf",
            "title": title,
            "url": f"https://arxiv.org/abs/{ax_id}" if ax_id else (hf_page or ""),
            "summary": summary,
            "published_at": iso_z(parse_iso(daily_ts)) if parse_iso(daily_ts) else "",
            "extra": {
                "arxiv_id": ax_id or "",
                "hf_page": hf_page,
                "paper_published_at": paper.get("publishedAt") or "",
                "upvotes": int(paper.get("upvotes") or 0),
                "github_repo": gh,
                "github_stars": int(paper.get("githubStars") or 0),
            },
        })

    return items, {"raw_count": len(items), "note": f"近期 HF Daily Papers 批次内 {len(items)} 篇（窗口下限按 max(hours,28) 天粒度保留）"}


def fetch_hn(hours: float, now: datetime, *, queries: list[str], per_query: int = 20,
             timeout: float = 20.0) -> tuple[list[dict], dict]:
    """抓 Hacker News 最新讨论帖（按关键词拆成多次小查询，按 objectID 去重合并）。

    为什么要分多个关键词查：HN 的 `query` 是全文检索，如果只搜 `AI`，会捞出海量标题里
    带两个字母 ai（比如 said、email 的词干匹配或泛讨论）的水帖。用 LLM / agent / 几家主要实验室
    名字做 4~6 次小查询再按帖子 ID 合并，信噪比高得多，每次请求也很小。
    """
    since_ts = int((now - timedelta(hours=hours)).timestamp())
    by_oid: dict[str, dict] = {}
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})

    for q in queries:
        params = {
            "query": q,                     # 普通字符串，不要带 `+`
            "tags": "story",
            "hitsPerPage": max(1, min(per_query, 50)),
            "numericFilters": f"created_at_i>{since_ts}",
        }
        try:
            resp = sess.get(HN_SEARCH_API, params=params, timeout=timeout)
        except Exception as e:
            raise RuntimeError(_describe_request_error("HackerNews", e)) from e
        if resp.status_code != 200:
            raise RuntimeError(f"Hacker News (Algolia) 查询 '{q}' 返回 HTTP {resp.status_code}")
        data = resp.json()
        for h in data.get("hits") or []:
            oid = str(h.get("objectID") or "")
            if not oid or oid in by_oid:
                continue
            hn_page = f"https://news.ycombinator.com/item?id={oid}"
            # HN 自发帖（Ask HN 等）没有外部 url 字段！直接 h['url'] 会 KeyError（实测踩中）。
            ext_url = (h.get("url") or "").strip() or hn_page
            story_text = _clean(h.get("story_text"))[:900]
            by_oid[oid] = {
                "source": "hn",
                "title": _clean(h.get("title")),
                "url": ext_url,
                "summary": story_text or f"HN 讨论帖：{h.get('points') or 0} 积分，{h.get('num_comments') or 0} 条评论",
                "published_at": iso_z(parse_iso(h.get("created_at"))) if parse_iso(h.get("created_at")) else "",
                "extra": {
                    "points": int(h.get("points") or 0),
                    "num_comments": int(h.get("num_comments") or 0),
                    "hn_url": hn_page,
                    "hn_queries": [q],
                },
            }

    items = sorted(by_oid.values(), key=lambda x: x["published_at"], reverse=True)
    return items, {"raw_count": len(items), "note": f"关键词 {queries} 合并去重后 {len(items)} 帖"}


# ──────────────────────────────────────────────────────────────────────────────
# 离线样例模式
# ──────────────────────────────────────────────────────────────────────────────

def resolve_mock_path(mock_file: str | None) -> Path:
    candidates = []
    if mock_file:
        candidates.append(Path(mock_file))
    candidates += [
        PROJECT_ROOT / "examples" / "mock_feeds.json",
        Path.cwd() / "examples" / "mock_feeds.json",
        Path(__file__).resolve().parents[3] / "examples" / "mock_feeds.json",
    ]
    for p in candidates:
        if p.exists():
            return p.resolve()
    raise FileNotFoundError(
        f"找不到离线样例文件 examples/mock_feeds.json（尝试过：{[str(c) for c in candidates]}）。"
        "请确认它在作业包根目录的 examples/ 下，或用 --mock-file 显式指定。"
    )


# ──────────────────────────────────────────────────────────────────────────────
# 主入口
# ──────────────────────────────────────────────────────────────────────────────

def run_fetch(*, hours: float = 36, sources: list[str] | None = None, out_dir: str | Path | None = None,
              out: str | Path | None = None, mock: bool = False, mock_file: str | None = None,
              now_str: str | None = None, fail_sources: list[str] | None = None,
              arxiv_cats: str = "cs.AI,cs.CL,cs.LG,cs.CV", arxiv_max: int = 120, arxiv_query: str = "",
              hn_queries: list[str] | None = None, timeout: float = 30.0) -> tuple[dict, int]:
    """执行采集，返回 (结果摘要 dict, 退出码)。供 CLI 与宿主程序共同调用。"""
    sources = [s.strip().lower() for s in (sources or ["arxiv", "hf", "hn"]) if s.strip()]
    valid_sources = {"arxiv", "hf", "hn"}
    bad_src = [s for s in sources if s not in valid_sources]
    if bad_src:
        return {"ok": False, "error": f"不支持的信源：{bad_src}，可选只有 {sorted(valid_sources)}"}, 1

    fail_set = {s.strip().lower() for s in (fail_sources or []) if s.strip()}
    out_dir_p = Path(out_dir) if out_dir else (Path.cwd() / "outputs")

    # 时间基准：显式 --now > 离线样例文件里的 now > 真实当前 UTC
    real_now = parse_iso(now_str) if now_str else datetime.now(timezone.utc)
    meta_now = real_now
    mock_note = ""

    mock_data: dict = {}
    if mock:
        mpath = resolve_mock_path(mock_file)
        mock_data = json.loads(mpath.read_text(encoding="utf-8"))
        if not now_str:
            meta_now = parse_iso(mock_data.get("now")) or real_now
        mock_note = mock_data.get("_note", "本地离线样例数据（非真实检索结果）")

    all_items: list[dict] = []
    counts: dict[str, int] = {s: 0 for s in sources}
    notes: dict[str, str] = {}
    errors: list[dict] = []

    for src in sources:
        t0 = time.perf_counter()
        try:
            if src in fail_set:
                raise RuntimeError(f"[人为注入故障 --fail-source {src}] 用于验证单源失败降级")
            if mock:
                src_items = [it for it in mock_data.get("items", []) if it.get("source") == src]
                # 与真实源一样按时间窗过滤（HF 在 load 时按日期粒度保留）
                kept = [it for it in src_items if _in_window(
                    it.get("published_at"), meta_now,
                    max(hours, 28) if src == "hf" else hours,
                )]
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                all_items.extend(kept)
                counts[src] = len(kept)
                notes[src] = f"[离线样例] {src} 保留 {len(kept)} 条"
                continue

            if src == "arxiv":
                items, info = fetch_arxiv(hours, meta_now, cats=arxiv_cats, max_results=arxiv_max, arxiv_query=arxiv_query, timeout=timeout)
            elif src == "hf":
                items, info = fetch_hf(hours, meta_now, timeout=timeout)
            else:
                qs = hn_queries or ["LLM", "AI agent", "OpenAI", "Claude", "DeepSeek", "Gemini"]
                items, info = fetch_hn(hours, meta_now, queries=qs, timeout=timeout)

            all_items.extend(items)
            counts[src] = len(items)
            notes[src] = info.get("note", "")
        except Exception as e:
            # 单个源失败不抛出去：记录错误，继续抓后面的源
            counts[src] = 0
            errors.append({"source": src, "error": str(e)[:500]})

    mock_before_filter = len(mock_data.get("items", [])) if mock else None
    ok_sources = [s for s in sources if counts[s] > 0 or (s not in fail_set and not any(er["source"] == s for er in errors))]
    failed_sources = [er["source"] for er in errors]
    all_failed = len(sources) > 0 and len(failed_sources) == len(sources)

    fetched_at = datetime.now(timezone.utc)
    stamp = fetched_at.strftime("%Y%m%d_%H%M%S") + ("_mock" if mock else "")
    out_path = Path(out).resolve() if out else unique_path(out_dir_p / f"raw_{stamp}.json").resolve()

    payload = {
        "meta": {
            "fetched_at": iso_z(fetched_at),
            "now": iso_z(meta_now),
            "hours": hours,
            "sources": sources,
            "mock": bool(mock),
            "mock_note": mock_note,
            "counts": counts,
            "errors": errors,
            "source_notes": notes,
        },
        "items": all_items,
    }
    atomic_write_json(out_path, payload)

    summary = {
        "ok": not all_failed,
        "partial": bool(failed_sources) and not all_failed,
        "mock": bool(mock),
        "raw_file": str(out_path),
        "hours": hours,
        "now_used": iso_z(meta_now),
        "total_raw_items": len(all_items),
        "mock_total_in_file": mock_before_filter,
        "mock_dropped_out_of_window": (mock_before_filter - len(all_items)) if mock_before_filter is not None else 0,
        "counts": counts,
        "failed_sources": failed_sources,
        "errors": errors,
        "source_notes": notes,
        "next_step_hint": (
            f"下一步请运行 curate_candidates.py --input \"{out_path}\" --hours {int(hours)}"
            + ("（部分信源失败，写日报时须在覆盖说明中注明 failed_sources）" if failed_sources else "")
            if not all_failed else
            "所有指定信源均抓取失败！不要编造新闻，请检查网络连接或改用 --sources 指定可达的源重试；确认是演示环境才用 --mock。"
        ),
    }
    return summary, (0 if not all_failed else 2)


def main() -> int:
    # Windows 终端默认 GBK 时打印 emoji/特殊符号可能崩，统一按 UTF-8 输出
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="多信源采集 AI 前沿原始条目（默认免费免 Key）")
    ap.add_argument("--hours", type=float, default=36, help="时间窗口小时数，默认 36；周一/节后建议 72~96")
    ap.add_argument("--sources", default="arxiv,hf,hn", help="逗号分隔信源：arxiv,hf,hn（可只选子集）")
    ap.add_argument("--out-dir", default=None, help="输出目录，默认当前工作目录下的 outputs/")
    ap.add_argument("--out", default=None, help="显式指定原始数据 JSON 输出文件路径")
    ap.add_argument("--arxiv-cats", default="cs.AI,cs.CL,cs.LG,cs.CV", help="arXiv 分类，逗号分隔")
    ap.add_argument("--arxiv-max", type=int, default=120, help="arXiv 窗口内最多取多少篇（按最新排序），默认 120")
    ap.add_argument("--arxiv-query", default="", help="可选 arXiv 额外检索条件，如 'all:agent OR all:reasoning'")
    ap.add_argument("--hn-queries", default="LLM,AI agent,OpenAI,Claude,DeepSeek,Gemini", help="HN 检索关键词，逗号分隔")
    ap.add_argument("--timeout", type=float, default=30.0, help="单次 HTTP 超时秒数")
    ap.add_argument("--mock", action="store_true", help="离线样例模式：读本地 examples/mock_feeds.json，不联网")
    ap.add_argument("--mock-file", default=None, help="自定义离线样例 JSON 路径（配合 --mock）")
    ap.add_argument("--now", default=None, help="指定时间基准（ISO，如 2026-12-24T12:00:00Z），测试复现用")
    ap.add_argument("--fail-source", default="", help="故障演练：强制让这些源失败（逗号分隔，如 arxiv）")
    ap.add_argument("--json", action="store_true", help="只输出一行 JSON 摘要")
    args = ap.parse_args()

    summary, code = run_fetch(
        hours=args.hours,
        sources=[s.strip() for s in args.sources.split(",") if s.strip()],
        out_dir=args.out_dir,
        out=args.out,
        mock=args.mock,
        mock_file=args.mock_file,
        now_str=args.now,
        fail_sources=[s.strip() for s in args.fail_source.split(",") if s.strip()],
        arxiv_cats=args.arxiv_cats,
        arxiv_max=args.arxiv_max,
        arxiv_query=args.arxiv_query,
        hn_queries=[q.strip() for q in args.hn_queries.split(",") if q.strip()],
        timeout=args.timeout,
    )

    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        mode = "离线样例（未联网）" if args.mock else "真实抓取"
        print(f"采集模式：{mode}｜时间基准：{summary.get('now_used')}｜窗口：{summary.get('hours')}h")
        print(f"各源保留条数：{summary.get('counts')}  合计：{summary.get('total_raw_items')} 条")
        if summary.get("mock_dropped_out_of_window"):
            print(f"时间窗过滤：样例文件共 {summary['mock_total_in_file']} 条，其中 {summary['mock_dropped_out_of_window']} 条超出 {summary['hours']}h 窗口已在采集阶段滤掉")
        if summary.get("failed_sources"):
            print(f"失败信源（不影响其余源继续用）：{summary['failed_sources']}")
            for er in summary.get("errors", []):
                print(f"  - {er['source']}: {er['error']}")
        for s, n in (summary.get("source_notes") or {}).items():
            if n:
                print(f"  · {s} 说明：{n}")
        print(f"raw_file: {summary.get('raw_file')}")
        print(f"下一步：{summary.get('next_step_hint')}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
