"""工具返回消息的统一构造器（源自 week11 tools/messages.py，逻辑照搬）。

工具的返回值不是给人看的日志，是给模型看的提示词：它会原样进入上下文，
决定模型下一步调什么工具、传什么参数。所以每条消息都按「提示词」的标准写：

1. 错误消息三要素齐全：发生了什么 / 为什么 / 下一步怎么办；
2. 「查不到」（empty）与「接口坏了」（fail）分开，前者让模型换问法，后者让模型换工具；
3. 成功消息带元信息：数据来源、时间点；
4. 长度受控，并且显式写「不要编造」。
"""

from __future__ import annotations

import os
from datetime import datetime


def _join(items: list[str] | None) -> str:
    return " | ".join(x for x in (items or []) if x)


def style() -> str:
    """错误消息档位，由环境变量 MESSAGE_STYLE 控制：terse / plain / full（默认）。"""
    return (os.getenv("MESSAGE_STYLE", "full") or "full").strip().lower()


def _shrink(tag: str, headline: str) -> str | None:
    mode = style()
    if mode == "terse":
        return f"【{tag}】查询失败"
    if mode == "plain":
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
    short = _shrink(tag, reason)
    if short is not None:
        return short
    lines = [f"【{tag}·调用失败】{reason}"]
    lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：这是调用本身出了问题，不代表数据不存在；不要据此编造结果。")
    return "\n".join(lines)


def param_block(tool: str, field: str, expected: str, got: object, example: str | None = None) -> str:
    lines = [f"【参数错误】{tool} 的 {field} 不合法：期望 {expected}，收到 {got!r}。"]
    if example:
        lines.append(f"正确写法示例：{example}")
    lines.append("下一步：按上面的格式重新调用一次。")
    return "\n".join(lines)


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")
