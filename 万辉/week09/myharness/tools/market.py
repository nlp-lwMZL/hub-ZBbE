"""
行情类工具：实时快照、历史 K 线。

数据源选择：
  新浪行情最快（实测 54–304ms）且支持批量，用作主源；
  腾讯行情作为备份（实测 277ms，字段结构不同，需要单独解析）；
  东方财富用作 K 线（它有现成的日线接口，新浪没有）。

为什么要做多源：这些是网页内部接口，单源被限频就直接不可用。真实项目的做法是
主源失败切备份源——这也正是课上要讲的「工具不是每次都成功」。
"""

from .http_utils import HttpResult, request
from . import messages

import json
import time

# 公司简称 → 交易所前缀 + 代码。只放本课常用标的，其余要求传股票代码。
NAME_TO_SYMBOL = {
    "贵州茅台": "sh600519", "茅台": "sh600519",
    "五粮液": "sz000858",
    "宁德时代": "sz300750", "宁德": "sz300750",
    "海康威视": "sz002415", "海康": "sz002415",
    "中国平安": "sh601318", "平安": "sh601318",
}

SINA_HEADERS = {"Referer": "https://finance.sina.com.cn"}


def normalize_symbol(symbol: str) -> str:
    """
    把用户可能给的三种写法统一成 `sh600519` 这种带市场前缀的形式：
      `600519` / `SH600519` / `贵州茅台` → 全部归一

    这一步是「参数幻觉」的第一个坑：模型很爱直接传公司简称或纯数字代码。
    与其让它失败，不如在这里兜住——但要在返回里说清「我把你给的 X 认成了 Y」，
    否则学生会以为工具凭空知道答案。
    """
    raw = (symbol or "").strip()
    if not raw:
        raise ValueError("symbol 不能为空")

    if raw in NAME_TO_SYMBOL:
        return NAME_TO_SYMBOL[raw]

    low = raw.lower()
    if low[:2] in ("sh", "sz", "bj") and low[2:].isdigit():
        return low

    if raw.isdigit():
        if len(raw) != 6:
            raise ValueError(f"股票代码应为 6 位数字，收到 {raw}")
        # 6 开头在上交所，0/3 开头在深交所，4/8 开头在北交所
        if raw[0] == "6":
            return "sh" + raw
        if raw[0] in ("0", "3"):
            return "sz" + raw
        if raw[0] in ("4", "8"):
            return "bj" + raw
        raise ValueError(f"无法判断 {raw} 属于哪个交易所，请显式写成 sh/sz/bj 前缀")

    raise ValueError(f"无法识别的代码或简称: {symbol}")


def _parse_sina_quote(text: str, symbol: str) -> dict | None:
    """
    解析新浪返回：
      var hq_str_sh600519="贵州茅台,1469.990,1469.000,1469.650,...,603769,885552789.000,...";
    字段依次为：名称,今开,昨收,现价,最高,最低,买一,卖一,成交量(股),成交额(元)...

    注意无效代码会返回 `var hq_str_sh999999="";`——**空字符串但 HTTP 200**。
    这是最容易被忽略的失败态：不抛异常，静默返回空。
    """
    if '="' not in text:
        return None
    body = text.split('="', 1)[1].rsplit('"', 1)[0]
    if not body.strip():
        return None

    parts = body.split(",")
    if len(parts) < 10:
        return None

    def f(i: int) -> float | None:
        try:
            return float(parts[i])
        except (ValueError, IndexError):
            return None

    return {
        "symbol": symbol,
        "name": parts[0],
        "open": f(1),
        "prev_close": f(2),
        "price": f(3),
        "high": f(4),
        "low": f(5),
        "volume_shares": f(8),
        "amount_yuan": f(9),
        "source": "sina",
    }


def _parse_tencent_quote(text: str, symbol: str) -> dict | None:
    """腾讯格式：v_sh600519="1~贵州茅台~600519~1469.65~1469.00~..."; 字段以 ~ 分隔。"""
    if '="' not in text:
        return None
    body = text.split('="', 1)[1].rsplit('"', 1)[0]
    parts = body.split("~")
    if len(parts) < 6:
        return None

    def f(i: int) -> float | None:
        try:
            return float(parts[i])
        except (ValueError, IndexError):
            return None

    return {
        "symbol": symbol,
        "name": parts[1],
        "price": f(3),
        "prev_close": f(4),
        "open": f(5),
        "source": "tencent",
    }


def get_stock_quote(symbol: str) -> dict:
    """
    实时行情快照。成功返回结构化 data，失败按 error_type 分类。

    返回的消息（content）是给模型读的提示词，不是日志：带单位、时间点、来源，
    失败时明确区分「查不到」与「接口坏了」并给出下一步。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    try:
        sym = normalize_symbol(symbol)
    except ValueError:
        result["error_type"] = "exec_error"
        result["content"] = messages.param_block(
            "get_stock_quote", "symbol",
            "6 位股票代码、sh/sz/bj 前缀代码，或公司简称（贵州茅台/五粮液/宁德时代/海康威视/中国平安）",
            symbol, example="symbol=600519",
        )
        return result

    # 主源：新浪
    r: HttpResult = request("GET", f"https://hq.sinajs.cn/list={sym}",
                            headers=SINA_HEADERS, encoding="gbk")
    if r.ok:
        data = _parse_sina_quote(r.data, sym)
        if data:
            result.update(ok=True, data=data, latency_ms=r.latency_ms,
                          content=_fmt_quote(data))
            return result
        # 空结果：不重试，直接换备份源（可能是新浪不覆盖该标的）
        empty_latency = r.latency_ms
    else:
        empty_latency = r.latency_ms

    # 备份源：腾讯
    r2 = request("GET", f"https://qt.gtimg.cn/q={sym}", encoding="gbk")
    if r2.ok:
        data2 = _parse_tencent_quote(r2.data, sym)
        if data2:
            result.update(ok=True, data=data2, latency_ms=r2.latency_ms,
                          content=_fmt_quote(data2))
            return result

    result["error_type"] = "empty"
    result["latency_ms"] = empty_latency
    result["content"] = messages.empty_block(
        "行情", f"{sym} 的实时行情",
        reasons=["代码不存在", "已退市", "当天停牌或无成交", "两个数据源均无此标的"],
        next_steps=[
            "先用 6 位数字代码重试（如 600519），不要用公司简称",
            "若不确定代码，可用 get_company_profile 核对公司名",
            "仍查不到就如实告知用户该标的没有行情数据",
        ],
    )
    return result


def _fmt_quote(d: dict) -> str:
    """
    行情消息的渲染。

    这里的每个字段都是为了让模型「不必猜」：
    单位写「元/股」、涨跌给百分比、来源与时间明确写出来。
    少了任何一项，模型都会在回答里自己补一个——而它补的往往是错的。
    """
    price = d.get("price")
    pct = ""
    if d.get("prev_close") and price:
        try:
            # 百分比直接在浮点上格式化：num() 返回的是字符串，
            # 再套 "+" 这类符号修饰会抛 ValueError。
            pct = f"（{(price / d['prev_close'] - 1) * 100:+.2f}%）"
        except ZeroDivisionError:
            pct = ""

    src_label = {"sina": "新浪财经", "tencent": "腾讯财经"}.get(d.get("source"), d.get("source") or "未知来源")

    return messages.ok_block(
        "行情",
        f"{d.get('name')}({d.get('symbol')}) 现价 {messages.num(price)} 元/股{pct}",
        items=[
            f"今开 {messages.num(d.get('open'))}",
            f"昨收 {messages.num(d.get('prev_close'))}",
            f"最高 {messages.num(d.get('high'))}",
            f"最低 {messages.num(d.get('low'))}",
        ],
        source=src_label,
        as_of=f"{messages.now_str()}（盘中实时，随时会变）",
    )


def get_stock_kline(symbol: str, start: str, end: str) -> dict:
    """
    历史日线。start/end 格式 YYYY-MM-DD（也接受 YYYYMMDD）。

    这里刻意要求显式传日期区间而不是「取最近 N 天」：日期是模型最容易传错的参数
    之一（格式、区间倒置、超出上市日期），正好用来演示参数校验。
    """
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}
    try:
        sym = normalize_symbol(symbol)
    except ValueError as e:
        result["error_type"] = "exec_error"
        result["content"] = f"参数错误：{e}"
        return result

    def to_compact(s: str) -> str:
        return (s or "").replace("-", "").strip()

    beg, endc = to_compact(start), to_compact(end)
    for label, v in (("start", beg), ("end", endc)):
        if len(v) != 8 or not v.isdigit():
            result["error_type"] = "exec_error"
            result["content"] = messages.param_block(
                "get_stock_kline", label, "YYYY-MM-DD 格式的日期", start if label == "start" else end,
                example="start=2026-01-05, end=2026-03-31",
            )
            return result
    if beg > endc:
        result["error_type"] = "exec_error"
        result["content"] = messages.param_block(
            "get_stock_kline", "start/end", "start 不晚于 end", f"start={start}, end={end}",
            example="start=2026-01-05, end=2026-03-31",
        )
        return result

    # 两个数据源：新浪为主、东财为备。
    # 实测东财这个接口会限频——连续调用时第 1 次成功、后面直接断连（RemoteDisconnected），
    # 而新浪的 K 线接口稳得多。真实项目的写法就是「主源 + 备源 + 都失败才报错」。
    t0 = time.perf_counter()
    rows, name, src, err_a = _kline_sina(sym, beg, endc)
    if not rows:
        rows, name, src, err_b = _kline_eastmoney(sym, beg, endc)
        if not rows:
            # 两个源都说没有 => 真的没有；否则把更"硬"的错误透出去
            if {err_a, err_b} <= {"empty", None}:
                result.update(
                    error_type="empty",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    content=messages.empty_block(
                        "K线", f"{sym} 在 {start} ~ {end} 区间的日线数据",
                        reasons=[
                            "该区间内没有交易日（如整段落在停牌期）",
                            "区间超出上市日期或早于可查询范围",
                            "日期写错了（两个数据源都按这个区间返回空）",
                        ],
                        next_steps=[
                            "先确认日期格式是 YYYY-MM-DD，且 start 早于 end",
                            "把区间放宽到一个完整年份再试",
                            "只想知道当前价格的话，改用 get_stock_quote 更快",
                        ],
                    ),
                )
            else:
                result.update(
                    error_type=err_b or err_a or "exec_error",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    content=messages.fail_block(
                        "K线",
                        f"两个数据源都调用失败（新浪：{err_a}；东财：{err_b}）。",
                        next_steps=[
                            "换一个日期区间重试一次",
                            "改用 get_stock_quote 获取当前价格",
                            "仍失败就如实说明取不到历史数据",
                        ],
                    ),
                )
            return result

    closes = [x["close"] for x in rows]
    if not name:
        # 新浪的 K 线不返回股票名称，只回代码。名称对可读性影响很大
        # （"贵州茅台在…" vs "sh600519在…"），用简称表反查一次。
        for cn_name, cn_sym in NAME_TO_SYMBOL.items():
            if cn_sym == sym:
                name = cn_name
                break
    result.update(
        ok=True, data={"symbol": sym, "name": name, "rows": rows},
        latency_ms=int((time.perf_counter() - t0) * 1000),
        content=messages.ok_block(
            "K线",
            f"{name or sym} 在 {start} ~ {end} 共 {len(rows)} 个交易日",
            items=[
                f"首日收盘 {messages.num(rows[0]['close'])}（{rows[0]['date']}）",
                f"末日收盘 {messages.num(rows[-1]['close'])}（{rows[-1]['date']}）",
                f"区间最低 {messages.num(min(closes))}",
                f"区间最高 {messages.num(max(closes))}",
            ],
            source=src,
            as_of=f"前复权日线 · 截至 {rows[-1]['date']}",
            note="如需逐日明细请缩小日期区间再查；上面只给了区间摘要。",
        ),
    )
    return result


def _kline_sina(sym: str, beg: str, endc: str) -> tuple[list[dict], str | None, str, str | None]:
    """
    新浪 K 线。返回 (rows, name, source, error_type)。

    注意它只能「取最近 N 条」，不能指定日期区间——所以先按起始日估算需要多少条，
    再在本地按 [beg, end] 过滤。这是接入老接口时常见的适配工作。
    """
    from datetime import datetime

    try:
        start_date = datetime.strptime(beg, "%Y%m%d").date()
    except ValueError:
        return [], None, "", "exec_error"

    span_days = max((datetime.now().date() - start_date).days, 0)
    # 交易日约占自然日的七成，多给 30 天缓冲；1023 是接口能返回的最大条数
    datalen = min(1023, max(40, int(span_days * 0.72) + 30))

    r = request(
        "GET",
        "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData",
        params={"symbol": sym, "scale": "240", "ma": "no", "datalen": str(datalen)},
        headers=SINA_HEADERS,
        timeout=8.0,
    )
    if not r.ok:
        return [], None, "", r.error_type

    try:
        payload = json.loads(r.data)
    except json.JSONDecodeError:
        return [], None, "", "exec_error"
    if not isinstance(payload, list):
        return [], None, "", "exec_error"

    out = []
    for x in payload:
        day = (x.get("day") or "").replace("-", "")
        if not day or not (beg <= day <= endc):
            continue
        try:
            out.append({
                "date": x["day"],
                "open": float(x["open"]),
                "close": float(x["close"]),
                "high": float(x["high"]),
                "low": float(x["low"]),
                "volume": float(x["volume"]),
            })
        except (KeyError, ValueError):
            continue

    return out, None, "新浪财经（日线）", ("empty" if not out else None)


def _kline_eastmoney(sym: str, beg: str, endc: str) -> tuple[list[dict], str | None, str, str | None]:
    """东财 K 线备份源。能精确指定区间，但会限频。"""
    market = "1" if sym.startswith("sh") else "0"
    r = request("GET", "https://push2his.eastmoney.com/api/qt/stock/kline/get", params={
        "secid": f"{market}.{sym[2:]}",
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57",
        "klt": "101",   # 101 = 日线
        "fqt": "1",     # 1 = 前复权，除权后价格才连贯
        "beg": beg,
        "end": endc,
        "lmt": "1000",
    }, timeout=8.0)
    if not r.ok:
        return [], None, "", r.error_type

    try:
        payload = json.loads(r.data)
    except json.JSONDecodeError:
        return [], None, "", "exec_error"

    data = payload.get("data") or {}
    out = []
    for line in data.get("klines") or []:
        p = line.split(",")
        if len(p) < 6:
            continue
        try:
            out.append({
                "date": p[0], "open": float(p[1]), "close": float(p[2]),
                "high": float(p[3]), "low": float(p[4]), "volume": float(p[5]),
            })
        except ValueError:
            continue

    return out, data.get("name"), "东方财富（前复权日线）", ("empty" if not out else None)
