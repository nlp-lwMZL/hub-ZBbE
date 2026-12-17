"""fund_nav_estimate — 基金净值估算（指数型基金）。

单接口：akshare.fund_info_index_em(symbol="全部", indicator="全部") → 按 symbol 过滤。
非指数型基金可能查不到。
"""
from __future__ import annotations
from typing import Any


def run(symbol: str) -> dict[str, Any]:
    import akshare as ak

    if not symbol.isdigit() or len(symbol) != 6:
        raise ValueError(f"symbol 必须是 6 位基金代码，收到: {symbol!r}")

    df = ak.fund_info_index_em(symbol="全部", indicator="全部")
    row = df[df["基金代码"] == symbol]

    if row.empty:
        return {
            "symbol": symbol,
            "found": False,
            "message": "该基金不在指数型基金列表中（fund_info_index_em 只覆盖指数型）。",
        }

    r = row.iloc[0]
    return {
        "symbol": symbol,
        "found": True,
        "基金名称": r.get("基金名称"),
        "单位净值": r.get("单位净值"),
        "日期": r.get("日期"),
        "日增长率(%)": r.get("日增长率"),
        "近1周(%)": r.get("近1周"),
        "近1月(%)": r.get("近1月"),
        "近3月(%)": r.get("近3月"),
        "近6月(%)": r.get("近6月"),
        "近1年(%)": r.get("近1年"),
        "近2年(%)": r.get("近2年"),
        "近3年(%)": r.get("近3年"),
        "今年来(%)": r.get("今年来"),
        "成立来(%)": r.get("成立来"),
        "手续费(%)": r.get("手续费"),
        "起购金额": r.get("起购金额"),
        "跟踪标的": r.get("跟踪标的"),
        "跟踪方式": r.get("跟踪方式"),
    }


def format_for_agent(result: dict[str, Any]) -> str:
    lines = [f"【基金净值估算】{result.get('symbol')}  {result.get('基金名称', '')}"]
    if not result.get("found"):
        lines.append(f"  (未找到：{result.get('message')})")
        return "\n".join(lines)

    lines.append(f"  单位净值: {result.get('单位净值')}  日期: {result.get('日期')}  日增长率: {result.get('日增长率(%)')}%")
    cycles = ["近1周", "近1月", "近3月", "近6月", "近1年", "近2年", "近3年", "今年来", "成立来"]
    parts = [f"{c}={result.get(f'{c}(%)')}%" for c in cycles if result.get(f"{c}(%)") is not None]
    if parts:
        lines.append(f"  周期收益率: {'  '.join(parts)}")
    return "\n".join(lines)
