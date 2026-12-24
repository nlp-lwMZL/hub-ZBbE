"""
工具返回消息的统一构造器（从 `code/tools/messages.py` 复制，逻辑未改）。

核心认知：**工具的返回值不是给人看的日志，是给模型看的提示词。**
它会被原样塞进上下文，直接决定模型下一步调什么工具、传什么参数。
所以每条消息都要按「提示词」的标准写，而不是按「异常堆栈」的标准写。

四条硬规则：

1. **错误消息必须三要素齐全**：发生了什么 / 为什么 / 下一步怎么办。
   只写 "failed" 等于把模型扔在原地——它最可能的反应是原样重试，然后死循环。
2. **「查不到」与「接口坏了」必须分开**。前者让模型换实体或换问法，
   后者让模型换工具或重试。混成一句 "没有查到"，模型就会去编一个答案。
3. **成功消息必须带元信息**：单位、时间点、数据来源。
   缺单位模型会把万元当亿元；缺时间它会把三年前的数当今天的；缺来源它会自己编一个。
4. **长度受控**。返回内容占用上下文预算，长列表必须截断并说明「还有多少条」。

另外统一加「不要编造」的显式约束：模型对负面指令的遵守度，远高于你的预期。
"""

import os
from datetime import datetime


def _join(items: list[str] | None) -> str:
    return " | ".join(x for x in (items or []) if x)


def style() -> str:
    """
    错误消息的档位，由环境变量 MESSAGE_STYLE 控制：terse / plain / full（默认）。

    为什么要做成开关：这一段最值得讲的一条是「工具的返回内容是提示词」。
    最有说服力的演示是——业务逻辑一行不动，只换错误消息的措辞，模型行为就变了。
    现场靠手改代码演示不成立（不可复跑、没法量化），做成开关后可以逐档对照。
    """
    return (os.getenv("MESSAGE_STYLE", "full") or "full").strip().lower()


def _shrink(tag: str, headline: str) -> str | None:
    """terse / plain 两档的退路：返回 None 表示「按 full 档正常输出」。"""
    mode = style()
    if mode == "terse":
        # 最差写法：没有原因、没有下一步。模型只能猜，最常见的反应是原样重发。
        return f"【{tag}】查询失败"
    if mode == "plain":
        # 中等写法：说清了结论，但没给下一步，也没提醒不要编造。
        return f"【{tag}】{headline}"
    return None


def ok_block(
    tag: str,
    headline: str,
    items: list[str] | None = None,
    lines: list[str] | None = None,
    source: str | None = None,
    as_of: str | None = None,
    note: str | None = None,
) -> str:
    """
    成功返回。tag 用【】标出工具类别，模型很容易学出这个规律。

    items 用「 | 」拼成一行（适合字段摘要，如行情四项）；
    lines 逐条换行（适合列表数据，如新闻、公告）。
    这两种排版分开，是为了让模型一眼分辨「这是字段」还是「这是一条条记录」。
    """
    out = [f"【{tag}】{headline}"]
    detail = _join(items)
    if detail:
        out.append(detail)
    if lines:
        out.extend(lines)
    meta = []
    if source:
        meta.append(f"来源：{source}")
    if as_of:
        meta.append(f"时间：{as_of}")
    if meta:
        out.append(" · ".join(meta))
    if note:
        out.append(note)
    return "\n".join(out)


def empty_block(tag: str, what: str, reasons: list[str], next_steps: list[str]) -> str:
    """
    「查不到」类结果。关键的措辞是「这不是故障」——
    否则模型会反复重试同一个调用，或者干脆自己编一个数。
    """
    short = _shrink(tag, f"没有查到 {what}")
    if short is not None:
        return short
    lines = [f"【{tag}·暂无数据】没有查到 {what}。"]
    if reasons:
        lines.append("可能原因：" + "；".join(reasons) + "。")
    lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：查不到就是查不到，不要用记忆或推测补一个数字。")
    return "\n".join(lines)


def fail_block(tag: str, reason: str, next_steps: list[str]) -> str:
    """「接口/参数出问题」类结果。要和 empty_block 明确区分开。"""
    short = _shrink(tag, reason)
    if short is not None:
        return short
    lines = [f"【{tag}·调用失败】{reason}"]
    lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：这是调用本身出了问题，不代表数据不存在；不要据此编造结果。")
    return "\n".join(lines)


def param_block(tool: str, field: str, expected: str, got: object, example: str | None = None) -> str:
    """
    参数错误。必须给出「期望格式 + 正确示例」，
    否则模型只知道错了、不知道怎么改，很容易原样重发一遍。
    """
    lines = [f"【参数错误】{tool} 的 {field} 不合法：期望 {expected}，收到 {got!r}。"]
    if example:
        lines.append(f"正确写法示例：{example}")
    lines.append("下一步：按上面的格式重新调用一次。")
    return "\n".join(lines)


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def num(v: object, nd: int = 2) -> str:
    """
    数值格式化。

    刻意不用千分位逗号：模型抄写带逗号的数字时容易漏掉或多写，
    而「1455.00」比「1,455.00」更难抄错。价格统一两位小数。
    """
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def truncate_list(rows: list, limit: int) -> tuple[list, str]:
    """
    截断长列表并明确告知还剩多少条。

    不说的后果：模型会以为这就是全部，然后得出「一共只有 3 条」的结论。
    """
    if len(rows) <= limit:
        return rows, ""
    return rows[:limit], f"（仅显示前 {limit} 条，共 {len(rows)} 条）"
