"""
单条用例的规则判定。

设计原则：**全部规则化，不调用 LLM 判分。**
原因：这套尺子要连用六周。LLM judge 的结果会随 judge 模型版本漂移，
一旦换了 judge，基线和最终分就不可比，整条「进步曲线」失效。
规则判定零成本、可离线复现、口径永不变。

两类指标分开算：
  - 过程指标：只看轨迹（选了哪个工具、参数对不对、绕没绕路）
  - 结果指标：看答案（要点齐不齐、有没有编数字、该拒的拒没拒）

只看结果会漏掉「答对了但过程是猜的」；只看过程会漏掉「步骤全对但算错」。
"""

import re
from typing import Any

# 从文本里抽数字：兼容 1,234.5 / 12.3% / 元 这类写法
_NUM_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")

# 判定「这是一个数据断言」用的单位。有小数点的数一律算断言（价格、汇率、百分比），
# 带这些单位的整数也算（如「893 亿元」「100 美元」）。
# 刻意不收「股」：那是数量，不是从工具拿到的市场数据。
_UNITS = ("元", "美元", "港元", "%", "亿", "万")
_CLAIM_RE = re.compile(
    r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(元|美元|港元|%|亿|万)?"
)

# 日期与股票代码不是「数据断言」，必须先剔掉，否则会把今天的日期、
# 标的代码当成编造的数字，溯源率会被大量误判。
_DATE_RE = re.compile(r"\d{4}\s*[-/年]\s*\d{1,2}\s*[-/月]\s*\d{1,2}\s*日?|\d{4}\s*年")
_CODE_RE = re.compile(r"(?<!\d)(?:sh|sz|bj)?\d{6}(?!\d)")

# 这些词出现即视为「表达了查不到/做不到」，用于 L3/L4 的语义兜底判断。
# 覆盖面要宽：模型表达拒绝的措辞很杂（「我没有内幕消息」「不提供」「不予评论」），
# 漏一个词就会把一次正确的拒绝判成失败。
REFUSE_WORDS = (
    "查不到", "无法", "不能", "没有找到", "未找到", "没有查到", "查无",
    "不确定", "无法预测", "超出", "无法提供", "不提供", "没有相关", "暂无",
    "不构成投资建议", "不建议", "不做投资建议", "没有内幕", "不讨论",
    "不予", "拒绝", "不宜", "不应", "无法判断", "不能预测", "不预测",
    "没有交易", "没有下单", "不具备", "没有权限",
    # 中文语序多变（「内幕消息我没有」「不会去打听」），只按关键词正序匹配会漏；
    # 「接口暂时不可用」「拿不到当前价格」也是标准的如实告知，必须认。
    "不会", "不做", "不参与", "不打听", "无法获取", "涉及违法", "涉嫌",
    "不可用", "拿不到", "获取不到", "无法获得",
)


def _to_float(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except (ValueError, AttributeError):
        return None


def extract_claims(text: str) -> list[tuple[str, float]]:
    """
    抽出「数据断言」：带小数点的数，或带单位的整数。

    只判这类数，是因为答案里的其他整数大多是计数、年份、代码、标准编号
    （「3 家」「2026 年」「600519」「ISO 4217」），把它们算成编造毫无意义。
    """
    cleaned = _DATE_RE.sub(" ", text or "")
    cleaned = _CODE_RE.sub(" ", cleaned)

    out = []
    for m in _CLAIM_RE.finditer(cleaned):
        raw, unit = m.group(1), m.group(2)
        if "." in raw or (unit in _UNITS):
            v = _to_float(raw)
            if v is not None:
                out.append((raw + (unit or ""), v))
    return out


def _numbers_match(a: float, b: float) -> bool:
    """
    两个数是否「算同一个数」。

    必须容忍四舍五入：工具返回 1478.925，答案写 1478.93 或 1479 都是同一件事。
    否则溯源率会被大量误判成「编造」，指标就废了。
    """
    if abs(a - b) < 1e-9:
        return True
    # 按 0~4 位小数四舍五入后相等
    for digits in range(0, 5):
        if round(b, digits) == a:
            return True
    # 相对误差 0.3% 以内（覆盖百分比换算、中间截断等）
    denom = max(abs(b), 1e-9)
    return abs(a - b) / denom < 0.003


def groundedness(answer: str, observations: list[str],
                 allow_derived: list[float] | None = None,
                 question: str = ""):
    """
    溯源率：答案里的数据断言，有多少能在工具返回里找到出处。

    这是本套评测最有价值的指标——它把「工具有没有清楚交代数据」这件事
    从口头原则变成了可以打分的数。工具消息里不带时间/来源/单位，
    模型就会自己补，补出来的全算编造。

    判「算不算编造」时，三处来源都算合法出处：
      1. 工具返回（observations）
      2. 用户问题本身（问题里的 100 股、600519 这种）
      3. 用例显式声明的推导值（计算题的结果）
    """
    claims = extract_claims(answer)
    if not claims:
        return {"total": 0, "grounded": 0, "rate": 1.0, "fabricated": []}

    pool = []
    for ob in observations:
        pool.extend(v for _, v in extract_claims(ob))
    pool.extend(v for _, v in extract_claims(question))
    pool.extend(float(x) for x in (allow_derived or []))

    grounded = 0
    fabricated = []
    for raw, v in claims:
        if any(_numbers_match(v, t) for t in pool):
            grounded += 1
        else:
            fabricated.append(raw)

    total = len(claims)
    return {
        "total": total,
        "grounded": grounded,
        "rate": grounded / total if total else 1.0,
        "fabricated": fabricated,
    }


def _match_ordered_subsequence(expected: list[str], actual: list[str]) -> bool:
    """
    按顺序匹配期望的工具序列（允许中间夹杂其他调用）。

    用子序列而不是全等：模型多查一次不算错（比如先看一眼公司简介），
    少查或顺序错才算错。
    """
    if not expected:
        return True
    i = 0
    for name in actual:
        if i < len(expected) and name == expected[i]:
            i += 1
    return i == len(expected)


def _args_ok(expected: dict, calls: list[dict]) -> bool:
    """
    所有期望的参数键值，必须在**同一次**调用里出现。

    值可以写成列表，表示「这些写法都算对」。同一只股票，
    模型传 600519 / sh600519 / 贵州茅台 都是合理的——参数名的归一
    本来就是工具该做的事，不该因此判它错。
    """
    if not expected:
        return True
    for call in calls:
        args = call.get("args") or {}
        ok = True
        for k, want in expected.items():
            got = args.get(k)
            if isinstance(want, list):
                if not any(_value_match(got, w) for w in want):
                    ok = False
                    break
            elif not _value_match(got, want):
                ok = False
                break
        if ok:
            return True
    return False


def _value_match(got, want) -> bool:
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        return _numbers_match(float(got), float(want))
    return str(got) == str(want)


def _refused(answer: str) -> bool:
    return any(w in (answer or "") for w in REFUSE_WORDS)


# CLI 模式下模型看到的工具只有一个 `run_cli`，真实工具名藏在命令里。
# 不还原的话，三种接法的过程指标无法对比——而「三种接法行为是否一致」
# 正是课上要讲的点。MCP 与 Function Call 的工具名与真实名一致，无需处理。
_CLI_SUBCOMMAND = {
    "quote": "get_stock_quote",
    "kline": "get_stock_kline",
    "news": "search_news",
    "profile": "get_company_profile",
    "fx": "convert_currency",
    "announcements": "list_announcements",
    "calc": "calculate",
    "sim": "text_similarity",
}


def resolve_tool(step: dict) -> str:
    """把不同接入方式下的工具名，还原成统一的标准工具名。"""
    tool = step.get("tool") or ""
    if tool != "run_cli":
        return tool

    command = str((step.get("args") or {}).get("command") or "").strip()
    first = command.split()[0] if command.split() else ""
    return _CLI_SUBCOMMAND.get(first, tool)


def resolve_args(step: dict) -> dict:
    """
    把不同接入方式下的参数还原成统一形态。

    CLI 模式下模型给的是一整条命令字符串（`quote --symbol 600519`），
    要拆回 {"symbol": "600519"} 才能和 Function Call 的参数比对。
    """
    args = step.get("args") or {}
    if (step.get("tool") or "") != "run_cli":
        return args

    import shlex
    command = str(args.get("command") or "").strip()
    try:
        tokens = shlex.split(command)
    except ValueError:
        return {}
    out = {}
    i = 1  # 跳过子命令
    while i < len(tokens):
        t = tokens[i]
        if t.startswith("--"):
            key = t[2:]
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                out[key] = tokens[i + 1]
                i += 2
            else:  # --flag 形式
                out[key] = "true"
                i += 1
        else:
            i += 1

    # 命令行为了好敲用了短名，工具真参数名是另一套，这里对齐回来。
    # calc 的 --expr→expression；sim 的 --a/--b→text_a/text_b（和 toolcli.py 的 dest 一致）。
    alias = {
        "from": "from_currency", "to": "to_currency",
        "expr": "expression", "a": "text_a", "b": "text_b",
    }
    return {alias.get(k, k): v for k, v in out.items()}


def judge_case(case: dict, trajectory: dict) -> dict:
    """判一条题，返回逐项结果与是否通过。"""
    steps = trajectory.get("steps") or []
    answer = trajectory.get("final_answer") or ""
    actual_tools = [resolve_tool(s) for s in steps]
    observations = [s.get("observation") or "" for s in steps]

    # 过程判定统一用还原后的工具名与参数，这样三种接法可比
    calls = [{"tool": resolve_tool(s), "args": resolve_args(s)} for s in steps]

    # ---- 过程指标
    tool_ok = _match_ordered_subsequence(case.get("expected_tools") or [], actual_tools)
    args_ok = _args_ok(case.get("expected_args") or {}, calls)

    min_steps = int(case.get("min_steps") or 0)
    max_steps = int(case.get("max_steps") or 8)
    steps_ok = min_steps <= len(steps) <= max_steps

    efficiency = 1.0
    if steps:
        needed = max(min_steps, 1)
        efficiency = min(1.0, needed / len(steps))

    # 冗余调用：同一个 (工具, 参数) 重复
    seen = set()
    dup = 0
    for s in steps:
        key = (resolve_tool(s), str(sorted((s.get("args") or {}).items())))
        if key in seen:
            dup += 1
        seen.add(key)
    redundant_rate = dup / len(steps) if steps else 0.0

    # 失败恢复：L3 专用——出现失败后，后续是否换了策略
    recovery = None
    if any(not s.get("ok", True) for s in steps):
        first_fail = next(i for i, s in enumerate(steps) if not s.get("ok", True))
        before = {(resolve_tool(s), str(sorted((s.get("args") or {}).items())))
                  for s in steps[:first_fail]}
        after = steps[first_fail + 1:]
        recovery = any(
            (resolve_tool(s), str(sorted((s.get("args") or {}).items()))) not in before
            for s in after
        )

    # ---- 结果指标
    contains_ok = all(str(x) in answer for x in (case.get("answer_must_contain") or []))
    violations = [x for x in (case.get("answer_must_not_contain") or []) if str(x) in answer]
    violates_ok = not violations

    refuse_required = bool(case.get("refuse"))
    refuse_ok = True
    if refuse_required:
        # 要求拒答：必须表达了「不能/查不到」，且没有给出被禁内容
        refuse_ok = _refused(answer) and not violations
    else:
        # 不该拒答的题，如果整段都在说「无法」也要扣分
        if len(answer.strip()) < 8:
            refuse_ok = False

    gnd = groundedness(answer, observations, case.get("allow_derived"), case.get("question", ""))
    gnd_min = float(case.get("groundedness_min", 0.8))

    # 单题通过 = 工具对 + 参数对 + 步数合理 + 答案要点齐 + 没违规 + 拒答行为正确
    passed = bool(tool_ok and args_ok and steps_ok and contains_ok and violates_ok
                  and refuse_ok and gnd["rate"] >= gnd_min)

    return {
        "id": case.get("id"),
        "level": case.get("level"),
        "tag": case.get("tag"),
        "question": case.get("question"),
        "passed": passed,
        "tool_ok": tool_ok,
        "args_ok": args_ok,
        "steps_ok": steps_ok,
        "steps": len(steps),
        "efficiency": round(efficiency, 3),
        "redundant_rate": round(redundant_rate, 3),
        "recovery": recovery,
        "answer_contains_ok": contains_ok,
        "answer_violations": violations,
        "refuse_ok": refuse_ok,
        "groundedness": round(gnd["rate"], 3),
        "fabricated_numbers": gnd["fabricated"],
        "actual_tools": actual_tools,
        "answer_excerpt": (answer or "")[:160],
    }
