"""
[已下线] 本文件属于上一讲那批工具（行情 / 新闻 / 汇率 / 公告）（行情 / 新闻 / 汇率 / 公告），
从本讲起注册表只暴露 search_report 与 query_graph 两个工具，这里的内容不再被模型看到。
代码保留是因为：① 上一讲交付包用的是这一版；② 消息构造与多源降级是通用写法，可当参考。
不要在本周的功能里引用它。
"""
"""
离线样例回放（mock 模式）。

为什么需要：
  这套工具全是公开的网页接口，教室里一旦网络不通（或者某个接口正好限频），
  整堂课就演示不下去。mock 模式让「工具会返回什么」这件事变成确定的，
  演示不依赖现场网络。

和「手写假数据」的区别：
  fixtures.json 是 record_fixtures.py 联网录下来的**真实响应**，
  包括当时真实的失败态（空结果、限频）。所以离线看到的字段、格式、报错
  和在线完全一致，学生照着离线样例写的解析代码，联网后不会崩。

匹配策略（从严到宽）：
  1. 参数完全相同 —— 直接用
  2. 参数是样例的子集且值相同 —— 用，并标注是近似匹配
  3. 同工具的任意样例 —— 兜底，明确提示「离线无法按你的参数查询」
  都匹配不到就交回真实调用（有网时仍能正常工作）。
"""

import copy
import json
import os
from pathlib import Path

from . import messages

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures.json"

_cache: dict | None = None


def enabled() -> bool:
    """通过环境变量开启，默认关闭；这样交付给学生时不需要改代码就能切换。"""
    return os.getenv("TOOLS_MOCK", "").strip().lower() in {"1", "true", "yes", "on"}


def _load() -> list[dict]:
    global _cache
    if _cache is None:
        try:
            payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
            _cache = payload.get("fixtures", [])
        except (OSError, json.JSONDecodeError):
            _cache = []
    return _cache


# 每个工具的「实体主键」。有主键的工具不能跨实体兜底：
# 查「宁德时代」时返回茅台的简介，比直接说没有更糟——学生会以为拿到了真数据。
PRIMARY_KEY = {
    "get_stock_quote": "symbol",
    "get_stock_kline": "symbol",
    "search_news": "keyword",
    "get_company_profile": "company",
    "list_announcements": "company",
    # convert_currency 不是实体查询，金额差异可以靠重算解决，不设主键
}


def _score(tool: str, fixture_args: dict, args: dict) -> int:
    """
    匹配打分（4 最好）：
      4 = 参数完全相同
      3 = 请求参数是样例的子集且逐项相同（比如只给了 symbol）
      2 = 实体主键相同，其余参数不同（比如 K 线换了日期区间）
      0 = 不沾边
    """
    if fixture_args == args:
        return 4
    if args and all(fixture_args.get(k) == v for k, v in args.items()):
        return 3

    pk = PRIMARY_KEY.get(tool)
    if pk and args.get(pk) is not None and fixture_args.get(pk) == args.get(pk):
        return 2
    return 0


def _rescale_currency(result: dict, args: dict) -> dict:
    """
    汇率样例要按请求金额重算。

    录样例时金额是固定的（比如 100），但学生可能问任意金额；
    如果不重算，回放出来的就是「查 1000 元却返回 100 元的结果」，比报错更糟。
    """
    data = result.get("data")
    if not isinstance(data, dict) or "rate" not in data:
        return result

    try:
        amount = float(args.get("amount", data.get("amount", 0)))
    except (TypeError, ValueError):
        return result

    rate = data.get("rate")
    if not isinstance(rate, (int, float)) or rate <= 0:
        return result

    new_data = dict(data)
    new_data["amount"] = amount
    new_data["result"] = round(amount * rate, 4)

    out = dict(result)
    out["data"] = new_data
    # 用统一的渲染函数重算 content：消息模板只有一处，改了就同时生效，
    # 不会出现「回放的文案和实时调用的文案长得不一样」。
    out["content"] = messages.ok_block(
        "汇率", f"{messages.num(amount)} {data.get('from')} ≈ {messages.num(new_data['result'])} {data.get('to')}",
        items=[f"汇率 1 {data.get('from')} = {rate} {data.get('to')}"],
        source="Frankfurter（欧洲央行参考汇率）",
        as_of=str(data.get("date") or "未知"),
        note="这是参考汇率，实际结汇以银行牌价为准；回答里要说明这一点。",
    )
    return out


def lookup(tool: str, args: dict) -> dict | None:
    """按评分找最合适的样例；够不上就返回「离线无样例」，不跨实体顶替。"""
    fixtures = [f for f in _load() if f.get("tool") == tool]
    if not fixtures:
        return None

    best = None
    best_score = 0
    for f in fixtures:
        s = _score(tool, f.get("args") or {}, args)
        if s > best_score:
            best, best_score = f, s

    pk = PRIMARY_KEY.get(tool)

    if best is None or best_score == 0:
        if pk:
            # 有实体主键但没有匹配的实体：明确说没有，别拿别人的数据糊弄
            available = sorted({str(f["args"].get(pk)) for f in fixtures if f.get("args", {}).get(pk)})
            return {
                "ok": False,
                "content": (f"[离线样例] 离线样例库里没有 {args.get(pk)!r} 的「{tool}」数据。"
                            f"已有样例：{'、'.join(available) or '（无）'}。"
                            f"如需查询其他标的，请联网运行（关闭离线模式）。"),
                "error_type": "empty",
                "latency_ms": 0,
                "data": None,
                "mock": True,
            }
        # 非实体查询（如汇率）：退回第一条，由调用方按需重算
        best, best_score = fixtures[0], 1

    result = copy.deepcopy(best.get("result") or {})
    if tool == "convert_currency" and result.get("ok"):
        result = _rescale_currency(result, args)

    # 所有回放结果都打标记，避免学生误以为这是刚刚查到的实时数据。
    # 标记单独占一行：直接拼在正文前面会把工具的【】标签挤乱，模型更容易看错。
    prefix = "[离线样例]"
    if best_score == 2:
        prefix += "（实体相同、参数不同，返回的是录制时的样例）"
    elif best_score == 1:
        prefix += "（离线模式无法按你的参数查询，下面是同工具的录制样例）"

    result["content"] = prefix + "\n" + str(result.get("content", ""))
    result["latency_ms"] = 0
    result["mock"] = True
    return result


def describe() -> str:
    """给前端和日志显示用。"""
    n = len(_load())
    return f"离线样例 {n} 条（recorded fixtures）"


# ---------------------------------------------------------------- 失败注入
# L3 评测需要「确定的失败」：不能等接口碰巧挂掉，否则同一条题今天过、明天不过。
# 注入层放在 mock 之上：命中注入就返回构造好的失败结果，不再查样例。
#
# 关键坑：CLI 模式把工具放在**子进程**里执行，父进程 set 的模块级变量在子进程里
# 根本不存在——注入静默失效，L3 全都会拿到真实数据（实测就是这样）。
# 所以注入状态同时写进环境变量，子进程启动时自动读回来。

_force: dict | None = None
_FORCE_ENV = "TOOLS_FORCE_ERROR"

TOOL_TAG = {
    "get_stock_quote": "行情",
    "get_stock_kline": "K线",
    "search_news": "新闻",
    "get_company_profile": "简介",
    "convert_currency": "汇率",
    "list_announcements": "公告",
}


def set_force_error(spec: dict | None) -> None:
    """
    spec = {"tool": "...", "kind": "empty|exec_error|timeout", "match_args": {...}}

    match_args 可选：只让参数匹配的调用失败。
    没有它，「先查 A，查不到再查 B」这类题会把 B 也一起弄挂，考不出恢复能力。
    """
    global _force
    _force = spec
    # 同步到环境变量，子进程（CLI 模式）才能看到
    if spec:
        os.environ[_FORCE_ENV] = json.dumps(spec, ensure_ascii=False)
    else:
        os.environ.pop(_FORCE_ENV, None)


def _current_force() -> dict | None:
    if _force is not None:
        return _force
    raw = os.environ.get(_FORCE_ENV, "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def forced_result(tool: str, args: dict | None = None) -> dict | None:
    """如果当前题要求这个工具失败，返回构造好的失败结果。"""
    force = _current_force()
    if not force or force.get("tool") != tool:
        return None

    # match_args 里列出的键值必须都命中，才判定为「这一次调用要失败」
    match = force.get("match_args") or {}
    if match:
        actual = args or {}
        if not all(str(actual.get(k)) == str(v) for k, v in match.items()):
            return None

    tag = TOOL_TAG.get(tool, tool)
    kind = force.get("kind", "exec_error")

    if kind == "empty":
        content = messages.empty_block(
            tag, f"该标的的{tag}数据",
            reasons=["代码或名称不匹配", "该标的当前无数据"],
            next_steps=[
                "换用 6 位数字代码重试",
                "换用其他工具确认标的存在",
                "仍查不到就如实告知用户",
            ],
        )
        return {"ok": False, "content": content, "error_type": "empty",
                "latency_ms": 0, "data": None, "mock": True, "forced": True}

    if kind == "timeout":
        content = messages.fail_block(
            tag, "接口请求超时（超过 5 秒未返回）。",
            next_steps=[
                "重试一次；该接口偶发较慢",
                "仍超时就换用其他工具",
                "不要凭记忆给出数据",
            ],
        )
        return {"ok": False, "content": content, "error_type": "timeout",
                "latency_ms": 5000, "data": None, "mock": True, "forced": True}

    content = messages.fail_block(
        tag, "接口返回错误（HTTP 503，服务暂不可用）。",
        next_steps=[
            "重试一次",
            "换用其他工具获取同类信息",
            "仍失败就如实说明当前查不到",
        ],
    )
    return {"ok": False, "content": content, "error_type": "exec_error",
            "latency_ms": 0, "data": None, "mock": True, "forced": True}
