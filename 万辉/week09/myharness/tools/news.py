"""
资讯类工具：新闻搜索、公司简介、汇率换算、公告列表。

这几个工具的价值不在「多一个数据源」，而在它们**和行情工具的形态不一样**：
  - 新闻返回的是长文本，塞进上下文会挤爆窗口 → 要讲「工具返回值的裁剪」；
  - 公司简介要走维基，别名问题严重 → 要讲「实体消歧」；
  - 汇率接口特别慢（实测 2.3s）→ 天然的超时样本；
  - 公告只有标题、读不到正文 → 这是通向下一讲的接缝。
"""

import json
import urllib.parse

from .http_utils import request
from . import messages

EM_SEARCH_URL = "https://search-api-web.eastmoney.com/search/jsonp"
EM_REFERER = {"Referer": "https://so.eastmoney.com/"}
WIKI_SUMMARY = "https://zh.wikipedia.org/api/rest_v1/page/summary/"
FX_URL = "https://api.frankfurter.app/latest"
CNINFO_QUERY = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_HEADERS = {
    "Referer": "https://www.cninfo.com.cn/",
    "Content-Type": "application/x-www-form-urlencoded",
}

STOCK_MAP = {
    "贵州茅台": ("600519", "sh", "sse"), "茅台": ("600519", "sh", "sse"),
    "五粮液": ("000858", "sz", "szse"),
    "宁德时代": ("300750", "sz", "szse"), "宁德": ("300750", "sz", "szse"),
    "海康威视": ("002415", "sz", "szse"), "海康": ("002415", "sz", "szse"),
    "中国平安": ("601318", "sh", "sse"), "平安": ("601318", "sh", "sse"),
}


def search_news(keyword: str, limit: int = 5) -> dict:
    """
    东方财富新闻搜索。返回标题 + 日期 + 摘要片段。

    只截断到 `limit` 条、每条摘要只保留前 120 字：
    工具返回是进上下文的，不裁剪就会把上下文窗口一次吃光——这是本讲要讲的
    「工具返回值设计」的第一课，比讲抽象原则有用。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    limit = max(1, min(int(limit or 5), 20))

    param = {
        "uid": "", "keyword": keyword, "type": ["cmsArticleWebOld"],
        "client": "web", "clientType": "web", "clientVersion": "curr",
        "param": {"cmsArticleWebOld": {
            "searchScope": "default", "sort": "default",
            "pageIndex": 1, "pageSize": limit,
        }},
    }
    r = request("GET", EM_SEARCH_URL,
                params={"cb": "x", "param": json.dumps(param, ensure_ascii=False)},
                headers=EM_REFERER)
    if not r.ok:
        result.update(error_type=r.error_type, latency_ms=r.latency_ms,
                      content=messages.fail_block(
                          "新闻", f"东方财富新闻搜索接口失败（{r.error_type}）。",
                          next_steps=[
                              "换一个更短、更通用的关键词（如「茅台」而不是整句话）重试",
                              "改用 get_company_profile 拿公司背景",
                              "仍失败就说明暂时查不到新闻，不要编造报道内容",
                          ],
                      ))
        return result

    text = r.data.strip()
    # 返回是 JSONP：x({...})  —— 把外层包住的函数名剥掉
    if text.startswith("x(") and text.endswith(")"):
        text = text[2:-1]

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        result.update(error_type="exec_error", latency_ms=r.latency_ms,
                      content="新闻接口返回的不是合法 JSON")
        return result

    items = ((payload.get("result") or {}).get("cmsArticleWebOld") or [])
    if not items:
        result.update(error_type="empty", latency_ms=r.latency_ms,
                      content=messages.empty_block(
                          "新闻", f"与「{keyword}」相关的报道",
                          reasons=["关键词太窄或太长（整句搜索命中率很低）", "该话题近期没有公开报道"],
                          next_steps=[
                              "换成公司简称或事件核心词（如「茅台」「减持」）重试",
                              "换用 get_company_profile 获取公司背景",
                              "如实告诉用户没有找到相关新闻",
                          ],
                      ))
        return result

    rows = []
    for it in items[:limit]:
        rows.append({
            "date": it.get("date", ""),
            "title": (it.get("title") or "").replace("<em>", "").replace("</em>", ""),
            "snippet": (it.get("content") or "").replace("<em>", "").replace("</em>", "")[:120],
            "source": it.get("mediaName", ""),
        })

    lines = [f"- {x['date'][:10]} [{x['source']}] {x['title']}" for x in rows]
    result.update(
        ok=True, data=rows, latency_ms=r.latency_ms,
        content=messages.ok_block(
            "新闻",
            f"「{keyword}」相关报道 {len(rows)} 条",
            lines=lines,
            source="东方财富新闻搜索",
            as_of=messages.now_str(),
            note="只返回标题与摘要，没有正文；不要根据标题推断文章未写出的细节。",
        ),
    )
    return result


def get_company_profile(company: str) -> dict:
    """
    公司简介（维基百科摘要）。

    别名问题在这里最明显：模型常传「茅台」「宁德」，而维基的条目名是「贵州茅台」
    「宁德时代」。所以先做一次别名归一，归一不了就直接查——查不到就如实说查不到，
    不要猜。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    name = (company or "").strip()
    if not name:
        result.update(error_type="exec_error",
                      content=messages.param_block(
                          "get_company_profile", "company", "公司名称", company,
                          example="company=贵州茅台"))
        return result

    alias = {"茅台": "贵州茅台", "宁德": "宁德时代", "海康": "海康威视", "平安": "中国平安"}
    query_name = alias.get(name, name)

    url = WIKI_SUMMARY + urllib.parse.quote(query_name)
    r = request("GET", url)
    if not r.ok:
        # 三种失败要分开说，否则模型和学生会把「限频」当成「没这家公司」：
        #   404  -> 条目不存在（empty，属于「查不到」）
        #   429  -> 被限频（exec_error，属于「接口坏了」，下一步是换工具或稍后重试）
        #   其他 -> 网络/服务问题
        if "404" in (r.error or ""):
            result.update(
                error_type="empty", latency_ms=r.latency_ms,
                content=messages.empty_block(
                    "简介", f"「{query_name}」的公司简介",
                    reasons=["维基百科没有这个条目", "公司名与条目名不一致（简称/全称/曾用名）"],
                    next_steps=[
                        "改用完整公司名称重试（如「贵州茅台」而不是「茅台」）",
                        "改用 get_stock_quote 确认标的是否存在",
                        "如实告诉用户没有该公司的公开简介",
                    ],
                ))
        elif "429" in (r.error or ""):
            result.update(
                error_type="exec_error", latency_ms=r.latency_ms,
                content=messages.fail_block(
                    "简介",
                    "维基百科接口限频（HTTP 429），当前请求被拒绝——这不代表公司不存在。",
                    next_steps=[
                        "改用 search_news 获取公司背景信息",
                        "稍后重试一次；不要连续重复调用同一接口",
                        "不要凭记忆编造公司简介",
                    ],
                ))
        else:
            result.update(
                error_type="exec_error", latency_ms=r.latency_ms,
                content=messages.fail_block(
                    "简介", f"维基百科接口暂不可用（{r.error}）。",
                    next_steps=[
                        "改用 search_news 获取公司背景",
                        "稍后重试一次",
                    ],
                ))
        return result

    try:
        payload = json.loads(r.data)
    except json.JSONDecodeError:
        result.update(error_type="exec_error", latency_ms=r.latency_ms,
                      content="简介接口返回的不是合法 JSON")
        return result

    extract = (payload.get("extract") or "").strip()
    if not extract:
        result.update(error_type="empty", latency_ms=r.latency_ms,
                      content=messages.empty_block(
                          "简介", f"「{query_name}」的正文摘要",
                          reasons=["该条目只有标题没有正文", "条目名匹配到了同名的其他页面"],
                          next_steps=["换用完整公司名称重试", "改用 search_news 获取背景"],
                      ))
        return result

    result.update(
        ok=True, latency_ms=r.latency_ms,
        data={"title": payload.get("title"), "extract": extract,
              "url": (payload.get("content_urls") or {}).get("desktop", {}).get("page")},
        content=messages.ok_block(
            "简介",
            f"{payload.get('title')}",
            items=[extract[:400] + ("…" if len(extract) > 400 else "")],
            source="维基百科（公开百科）",
            as_of="条目内容随时间可能被编辑",
            note="这是百科摘要，不是公司官方表述；引用时请注明来源，不要当作财报数据。",
        ),
    )
    return result


def convert_currency(amount: float, from_currency: str, to_currency: str) -> dict:
    """
    汇率换算（Frankfurter，欧洲央行数据，无需 Key）。

    实测 2.3 秒，是整组工具里最慢的。这不是缺陷而是素材：
    课上把超时压到 1.5s，就能稳定演示「超时」这一种失败态。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    try:
        amt = float(amount)
    except (TypeError, ValueError):
        result.update(error_type="exec_error",
                      content=messages.param_block(
                          "convert_currency", "amount", "大于 0 的数字", amount,
                          example="amount=1456"))
        return result
    if amt <= 0:
        result.update(error_type="exec_error",
                      content=messages.param_block(
                          "convert_currency", "amount", "大于 0 的数字", amount,
                          example="amount=1456"))
        return result

    src = (from_currency or "").upper().strip()
    dst = (to_currency or "").upper().strip()
    if len(src) != 3 or len(dst) != 3:
        result.update(error_type="exec_error",
                      content=messages.param_block(
                          "convert_currency", "from_currency / to_currency",
                          "3 位大写货币代码", f"{src!r} / {dst!r}",
                          example="from_currency=CNY, to_currency=USD"))
        return result
    if src == dst:
        result.update(ok=True, latency_ms=0, data={"amount": amt, "rate": 1.0, "result": amt},
                      content=messages.ok_block(
                          "汇率", f"{messages.num(amt)} {src} = {messages.num(amt)} {dst}（同币种，无需换算）",
                          source="未调用接口", as_of=messages.now_str()))
        return result

    # 关键：这里**不传 amount**。Frankfurter 在带 amount 时会直接把 rates 换成
    # 「已换算后的金额」而不是汇率（实测传 amount=100 时 rates.USD=15.0145，
    # 那是 100 CNY 的结果而不是汇率 0.150145），若再乘一次 amount 就会错 100 倍。
    # 统一按「取 1 单位的汇率、自己乘」来处理，语义最清楚。
    r = request("GET", FX_URL, params={"from": src, "to": dst}, timeout=4.0)
    if not r.ok:
        result.update(error_type=r.error_type, latency_ms=r.latency_ms,
                      content=messages.fail_block(
                          "汇率", f"汇率接口调用失败（{r.error_type}，该接口本身较慢）。",
                          next_steps=[
                              "只重试一次；仍失败就别再试了",
                              "如实告诉用户无法完成换算，并给出人民币原值",
                              "不要用一个记忆里的汇率自行换算",
                          ],
                      ))
        return result

    try:
        payload = json.loads(r.data)
    except json.JSONDecodeError:
        result.update(error_type="exec_error", latency_ms=r.latency_ms,
                      content="汇率接口返回的不是合法 JSON")
        return result

    rate = (payload.get("rates") or {}).get(dst)
    if rate is None:
        result.update(error_type="empty", latency_ms=r.latency_ms,
                      content=messages.empty_block(
                          "汇率", f"{src} → {dst} 的汇率",
                          reasons=["该货币对不在欧洲央行参考汇率列表中", "货币代码拼写错误"],
                          next_steps=[
                              "确认两个货币代码都是 3 位字母（如 CNY、USD、EUR、JPY）",
                              "换个目标货币重试",
                              "如实说明无法换算",
                          ],
                      ))
        return result

    converted = round(amt * rate, 4)
    result.update(
        ok=True, latency_ms=r.latency_ms,
        data={"amount": amt, "from": src, "to": dst, "rate": rate,
              "result": converted, "date": payload.get("date")},
        content=messages.ok_block(
            "汇率", f"{messages.num(amt)} {src} ≈ {messages.num(converted)} {dst}",
            items=[f"汇率 1 {src} = {rate} {dst}"],
            source="Frankfurter（欧洲央行参考汇率）",
            as_of=str(payload.get("date") or "未知"),
            note="这是参考汇率，实际结汇以银行牌价为准；回答里要说明这一点。",
        ),
    )
    return result


def list_announcements(company: str, limit: int = 5) -> dict:
    """
    巨潮资讯网公告列表（只给标题 + 日期 + 链接）。

    这个工具是本讲的最后一个钩子：它能告诉你「贵州茅台 2025 年年度报告存在」，
    但读不到正文——正文是 PDF。下一讲就从这一步接上去讲文档解析。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    name = (company or "").strip()
    if not name:
        result.update(error_type="exec_error",
                      content=messages.param_block(
                          "list_announcements", "company", "公司名称", company,
                          example="company=贵州茅台"))
        return result

    hit = STOCK_MAP.get(name)
    code, plate, column = hit if hit else ("", "sh", "sse")
    limit = max(1, min(int(limit or 5), 20))

    data = {
        "pageNum": 1, "pageSize": limit, "column": column, "tabName": "fulltext",
        "plate": plate, "stock": "", "searchkey": f"{name}年度报告",
        "category": "category_ndbg_szsh",
        "seDate": "2021-01-01~2026-12-31",
        "isHLtitle": "true",
    }
    r = request("POST", CNINFO_QUERY, data=data, headers=CNINFO_HEADERS)
    if not r.ok:
        result.update(error_type=r.error_type, latency_ms=r.latency_ms,
                      content=messages.fail_block(
                          "公告", f"巨潮资讯网公告接口失败（{r.error_type}）。",
                          next_steps=[
                              "公司名改用完整名称重试（如「贵州茅台」而不是「茅台」）",
                              "改用 get_stock_quote 确认标的存在",
                              "仍失败就说明暂时取不到公告列表",
                          ],
                      ))
        return result

    try:
        payload = json.loads(r.data)
    except json.JSONDecodeError:
        result.update(error_type="exec_error", latency_ms=r.latency_ms,
                      content="公告接口返回的不是合法 JSON")
        return result

    items = payload.get("announcements") or []
    if not items:
        result.update(error_type="empty", latency_ms=r.latency_ms,
                      content=messages.empty_block(
                          "公告", f"「{name}」的年报公告",
                          reasons=["公司名与巨潮登记的简称不一致", "该时间段内没有年报类公告"],
                          next_steps=[
                              "改用完整公司名称或股票代码重试",
                              "如实告诉用户没有查到公告记录",
                          ],
                      ))
        return result

    # 过滤掉摘要与英文版：这三类标题混在一起时，模型很容易把「摘要」当成全文去引用
    def is_full_report(title: str) -> bool:
        return ("年度报告" in title) and ("摘要" not in title) and ("英文" not in title)

    full = [x for x in items if is_full_report((x.get("announcementTitle") or ""))]
    picked = full or items  # 一份全报都没有时才退回原始列表，避免直接空手而归

    rows = []
    for it in picked[:limit]:
        title = (it.get("announcementTitle") or "").replace("<em>", "").replace("</em>", "")
        ts = it.get("announcementTime")
        # 巨潮给的是毫秒时间戳，直接展示会变成一串看不懂的数字
        date_str = ""
        if isinstance(ts, (int, float)):
            from datetime import datetime, timezone, timedelta
            date_str = datetime.fromtimestamp(ts / 1000, tz=timezone(timedelta(hours=8))).strftime("%Y-%m-%d")
        elif ts:
            date_str = str(ts)
        rows.append({
            "title": title,
            "date": date_str,
            "adjunct_url": it.get("adjunctUrl"),
        })

    lines = [f"- {x['title']}（{x['date']}）" for x in rows]
    result.update(
        ok=True, data=rows, latency_ms=r.latency_ms,
        content=messages.ok_block(
            "公告",
            f"「{name}」相关年报公告 {len(rows)} 条",
            lines=lines,
            source="巨潮资讯网（证监会指定披露平台）",
            as_of=messages.now_str(),
            note=("只有标题与披露日期，读不到公告正文。正文是 PDF，"
                  "需要文档解析能力才能读；不要把标题当正文内容来回答。"),
        ),
    )
    return result
