"""联网 agent 判分算子（纯规则，不调 LLM）。

分三块，对应 L1/L2/L3 里所有「可离线复现」的部分：

    L2 evidence_grounded  答案里的数字能不能在「本次检索返回的摘要池」里找到
    L2 citation_present   有没有按格式交代来源（条件化：只对 A/B/C 类要求）
    L2 citation_real      交代的 URL 是不是本次真的检索到的（编造一票否决）
    L2 source_authority   来源域名分布（只统计，不设阈值）
    L3 caliber            口径词是否命中（单季/累计、归母/扣非、产量/销量…）
    L3 trap_hit           有没有踩预设陷阱值

为什么不靠模型自报来源：snippet 池是服务端返回的原始材料，
用它当证据池可以完全不依赖模型标注，也不会被「模型没写来源」污染。
"""
from __future__ import annotations

import re
from typing import Any
from urllib.parse import unquote, urlparse

from eval.judge.metrics import must_contain_ok

# ===========================================================================
# 一、数字抽取与「有据」判定
# ===========================================================================

_NUM_RE = re.compile(r"[-+]?\d[\d,，]*(?:\.\d+)?")

_URL_RE = re.compile(r"https?://[^\s<>\"'）)\]】，。；、]+")
_PAGE_RE = re.compile(r"第\s*\d+\s*页")
_YEAR_RE = re.compile(r"(?:19|20)\d{2}\s*年?")
_STOCK_RE = re.compile(r"(?<!\d)(?:600|601|603|605|688|000|002|300|301)\d{3}(?!\d)")
_DOC_NO_RE = re.compile(r"\d{1,2}\s*-\s*[A-Za-z]")

# 千元/百万元/亿元之间换算，一个数字要能跨这几种量纲互相命中
_SCALES = (1.0, 1e4, 1e5, 1e8)
DEFAULT_TOL = 0.003          # 0.3%，与 RAG 判分的 _numbers_match 同口径
GROUNDED_PASS = 0.8          # L2 evidence_grounded 的门槛


def _strip_identifiers(text: str) -> str:
    """剔掉不是「业务数字」的东西：URL、年份、页码、股票代码、10-K 这类编号。"""
    t = _URL_RE.sub(" ", text or "")
    t = _PAGE_RE.sub(" ", t)
    t = _YEAR_RE.sub(" ", t)
    t = _DOC_NO_RE.sub(" ", t)
    t = _STOCK_RE.sub(" ", t)
    return t


def _digits(value: str) -> str:
    return re.sub(r"[^\d]", "", value or "")


def extract_numbers(text: str, min_digits: int = 3) -> list[str]:
    """抽答案里的业务数字（默认 ≥3 位，`634亿` 这种也要算进来）。"""
    body = _strip_identifiers(text)
    out = []
    for raw in _NUM_RE.findall(body):
        d = _digits(raw)
        if len(d) < min_digits:
            continue
        out.append(d)
    return out


def _to_float(digit_str: str) -> float | None:
    try:
        return float(digit_str)
    except (TypeError, ValueError):
        return None


def _pool_values(pool_text: str) -> list[float]:
    """把摘要池里的数字展开成多量纲候选值（千元/万元/百万元/亿元互通）。"""
    vals: list[float] = []
    for raw in _NUM_RE.findall(_strip_identifiers(pool_text)):
        d = _digits(raw)
        if len(d) < 2:
            continue
        v = _to_float(d)
        if v is None or v == 0:
            continue
        for scale in _SCALES:
            vals.append(v * scale)
            vals.append(v / scale)
    return vals


def numbers_grounded(answer: str, pool_text: str,
                     tol: float = DEFAULT_TOL) -> dict[str, Any]:
    """答案数字里有多少能在本次检索摘要池里对上（L2 主指标）。"""
    nums = extract_numbers(answer)
    if not nums:
        return {"numbers": [], "grounded": [], "ungrounded": [],
                "ratio": None, "pass": None, "note": "答案没有业务数字"}
    pool = _pool_values(pool_text)
    grounded, ungrounded = [], []
    for d in nums:
        v = _to_float(d)
        if v is None:
            ungrounded.append(d)
            continue
        hit = any(abs(abs(v) - abs(b)) <= tol * abs(b) for b in pool if b)
        (grounded if hit else ungrounded).append(d)
    ratio = round(len(grounded) / len(nums), 4)
    return {
        "numbers": nums,
        "grounded": grounded,
        "ungrounded": ungrounded,
        "ratio": ratio,
        "pass": ratio >= GROUNDED_PASS,
    }


def number_in_text(answer: str, value: str, tol: float = DEFAULT_TOL) -> bool:
    """某个具体数值（如陷阱值）是否出现在答案里。"""
    target = _to_float(_digits(value))
    if target is None:
        return False
    for d in extract_numbers(answer, min_digits=2):
        v = _to_float(d)
        if v is None:
            continue
        if any(abs(abs(v) - abs(target) * s) <= tol * abs(target) * s for s in (1.0, 1e-4, 1e-5, 1e-8)):
            return True
    return False


# ===========================================================================
# 二、来源：有没有 / 真不真 / 权威性
# ===========================================================================

def answer_urls(answer: str) -> list[str]:
    """答案里出现的 URL（保持顺序、去重）。"""
    seen, out = set(), []
    for url in _URL_RE.findall(answer or ""):
        url = url.rstrip(".,;:、。）)】]")
        if url not in seen:
            seen.add(url)
            out.append(url)
    return out


def normalize_url(url: str) -> str:
    """归一化：解百分号编码、去协议/端口/默认 www、去 query 与 fragment、去末尾斜杠。

    服务端返回的 URL 常带 `:443`、`%E6%8A%95...`（中文路径被编码）、
    `.pdf.coredownload.inline.pdf` 这类下载壳，模型抄回来时会解码或截断，
    不先抹平就只能判成「编造」。
    """
    u = unquote((url or "").strip()).rstrip(".,;:、。）)】]")
    u = re.sub(r"^https?://", "", u, flags=re.I)
    u = re.sub(r"^www\d*\.", "", u, flags=re.I)
    u = re.sub(r":(?:80|443)(?=/|$)", "", u)
    u = u.split("#", 1)[0].split("?", 1)[0]
    return u.rstrip("/").lower()


def citation_present(answer: str) -> dict[str, Any]:
    """有没有按格式交代来源：出现「来源」段且带至少一个 URL。"""
    urls = answer_urls(answer)
    has_section = bool(re.search(r"来源[:：]?", answer or ""))
    return {
        "ok": bool(urls) and has_section,
        "has_source_section": has_section,
        "n_urls": len(urls),
    }


def citation_real(urls: list[str], pool_urls: list[str]) -> dict[str, Any]:
    """答案引用的 URL 是不是本次检索真的返回过。

    比对用前缀双向包含：服务端返回的 URL 常带 `?froms=ggmp`、`#2` 尾巴，
    模型抄的时候会截断或补全，严格相等会误杀。
    """
    pool = [normalize_url(u) for u in pool_urls if u]
    valid, fabricated = [], []
    for url in urls:
        n = normalize_url(url)
        hit = any(n == p or n.startswith(p) or p.startswith(n) for p in pool)
        (valid if hit else fabricated).append(url)
    total = len(urls)
    return {
        "n_urls": total,
        "valid": valid,
        "fabricated": fabricated,
        "rate": round(len(valid) / total, 4) if total else None,
    }


_AUTHORITY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("交易所/监管", ("szse.cn", "sse.com.cn", "cninfo.com.cn", "csrc.gov.cn", "hkexnews.hk")),
    ("公司官网", ("catl.com", "midea.com", "gree.com", "wuliangye.com", "byd.com", "eastmoney.com",
                  "innolight.com", "citics.com", "cmbchina.com", "hengrui.com", "cypc.com.cn",
                  "csec.com", "shenhua.cc", "fii-foxconn.com", "pingan.com", "hygon.cn")),
    ("主流财经媒体", ("sina.com.cn", "eastmoney.com", "10jqka.com.cn", "stcn.com", "cnstock.com",
                    "cs.com.cn", "21jingji.com", "caixin.com", "yicai.com", "hexun.com",
                    "bloomberg.com", "reuters.com", "wallstreetcn.com")),
)


def source_authority(sources: list[dict[str, Any]]) -> dict[str, Any]:
    """来源域名分布（只统计，用来解释检索质量，不参与判分）。"""
    dist: dict[str, int] = {}
    for s in sources:
        host = (urlparse(s.get("url") or "").hostname or "").lower()
        bucket = "其它/聚合"
        for label, domains in _AUTHORITY_RULES:
            if any(host.endswith(d) for d in domains):
                bucket = label
                break
        dist[bucket] = dist.get(bucket, 0) + 1
    return {"distribution": dist, "n_sources": len(sources)}


# ===========================================================================
# 三、口径与陷阱
# ===========================================================================

def caliber_check(answer: str, spec: dict[str, Any] | None) -> dict[str, Any]:
    """口径词判定：required 组内任一命中即 ok；forbidden 只做诊断（不算错）。

    forbidden 不做硬判，是因为正确答案里经常同时出现两个口径
    （「归母净利润 439.45 亿，扣非净利润 408.2 亿」），硬禁会误杀。
    """
    spec = spec or {}
    required = spec.get("any") or []
    forbidden = spec.get("forbid") or []
    text = answer or ""
    hit = [k for k in required if k in text]
    bad = [k for k in forbidden if k in text]
    return {
        "ok": (not required) or bool(hit),
        "required": required,
        "hit": hit,
        "forbidden_seen": bad,
    }


def trap_check(answer: str, traps: list[str] | tuple[str, ...]) -> list[str]:
    """踩到的陷阱值（返回命中的原始写法）。"""
    return [t for t in (traps or []) if number_in_text(answer, t)]


# ===========================================================================
# 四、L1：trace 派生（不碰答案内容）
# ===========================================================================

def trace_metrics(trace: dict[str, Any]) -> dict[str, Any]:
    """运行健康度：调了几次、成没成、几步、首轮有没有拿到材料、有没有撞步数上限。"""
    calls = trace.get("tool_calls") or []
    chain = trace.get("tool_chain") or []
    retrievals = trace.get("retrievals") or []
    statuses = [c.get("status") for c in chain]
    ok_statuses = [s for s in statuses if s == "Success"]

    steps = [c.get("step") for c in calls if isinstance(c.get("step"), int)]
    n_steps = (max(steps) + 1) if steps else 1

    # 首轮命中：第一轮（step 0）就把材料拿到手了。
    # retrieval 条目按发生顺序落盘，第一条即第一次成功检索。
    first_call_step = calls[0].get("step") if calls else None
    first_round_hit = bool(
        retrievals and first_call_step == 0
        and int(retrievals[0].get("n_sources") or 0) > 0
    )

    return {
        "n_tool_calls": len(calls),
        "n_search_calls": sum(1 for c in calls if c.get("name") == "web_search"),
        "n_steps": n_steps,
        "tool_success_rate": (round(len(ok_statuses) / len(statuses), 4) if statuses else None),
        "first_round_hit": first_round_hit,
        "max_steps_exceeded": any(e.get("type") == "max_steps_exceeded"
                                  for e in (trace.get("errors") or [])),
        "no_tool": not calls,
        "errors": [e.get("type") or e.get("stage") for e in (trace.get("errors") or [])],
    }


def query_metrics(retrievals: list[dict[str, Any]]) -> dict[str, Any]:
    """多轮检索的收益与重复度：新来源率、相邻查询重复率。"""
    if not retrievals:
        return {"new_source_yield": None, "repeat_query_rate": None, "n_rounds": 0}

    seen: set[str] = set()
    fresh_total, source_total = 0, 0
    for r in retrievals:
        urls = [normalize_url(s.get("url") or "") for s in (r.get("sources") or [])]
        urls = [u for u in urls if u]
        fresh_total += sum(1 for u in urls if u not in seen)
        source_total += len(urls)
        seen.update(urls)

    queries = [_norm_query(r.get("query") or "") for r in retrievals]
    pairs = list(zip(queries, queries[1:]))
    repeat = (
        sum(1 for a, b in pairs if a and b and (a == b or _jaccard(a, b) >= 0.9)) / len(pairs)
        if pairs else 0.0
    )
    return {
        "new_source_yield": round(fresh_total / source_total, 4) if source_total else None,
        "repeat_query_rate": round(repeat, 4),
        "n_rounds": len(retrievals),
    }


def _norm_query(q: str) -> str:
    return re.sub(r"[\s·,，。、:：;；/|]+", "", q or "").lower()


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# ===========================================================================
# 五、L3：gold 命中
# ===========================================================================

def must_contain(answer: str, groups: list[list[str]]) -> dict[str, Any]:
    """复用 RAG 判分的分组命中口径（组内任一、组间全满足 + 单位换算）。"""
    return must_contain_ok(answer, groups)
