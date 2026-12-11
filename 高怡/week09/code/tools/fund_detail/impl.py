"""fund_detail — 基金详细信息。

组合 akshare.fund_individual_basic_info_xq（基础信息 kv 14 项）
  + akshare.fund_info_index_em（净值/日期/各周期收益率，按 symbol 过滤单只）。

返回：
  {
    "kv": {基金代码, 基金名称, 成立时间, 规模, 基金公司, 基金经理, ...},
    "nav": {单位净值, 日期, 日增长率, 近1周, 近1月, ..., 成立来},
    "nav_found": bool  # info_index_em 里是否找到了这只基金
  }
"""
from __future__ import annotations

from typing import Any

import pandas as pd


def run(symbol: str) -> dict[str, Any]:
    """组合查询基金详细信息。"""
    import akshare as ak

    if not symbol.isdigit() or len(symbol) != 6:
        raise ValueError(f"symbol 必须是 6 位基金代码，收到: {symbol!r}")

    # --- Part 1: 基础信息 kv ---
    df_base = ak.fund_individual_basic_info_xq(symbol=symbol)
    kv: dict[str, Any] = {}
    for _, row in df_base.iterrows():
        k = str(row.get("item", "")).strip()
        v = row.get("value")
        if k:
            kv[k] = v

    # --- Part 2: 净值和收益率（指数型基金接口，按代码过滤）---
    nav_found = False
    nav: dict[str, Any] = {}
    try:
        df_index = ak.fund_info_index_em(symbol="全部", indicator="全部")
        row = df_index[df_index["基金代码"] == symbol]
        if not row.empty:
            nav_found = True
            row0 = row.iloc[0]
            nav = {
                "单位净值": row0.get("单位净值"),
                "日期": row0.get("日期"),
                "日增长率(%)": row0.get("日增长率"),
                "近1周(%)": row0.get("近1周"),
                "近1月(%)": row0.get("近1月"),
                "近3月(%)": row0.get("近3月"),
                "近6月(%)": row0.get("近6月"),
                "近1年(%)": row0.get("近1年"),
                "近2年(%)": row0.get("近2年"),
                "近3年(%)": row0.get("近3年"),
                "今年来(%)": row0.get("今年来"),
                "成立来(%)": row0.get("成立来"),
                "跟踪标的": row0.get("跟踪标的"),
                "跟踪方式": row0.get("跟踪方式"),
            }
    except Exception:
        nav_found = False
        nav = {}

    return {
        "symbol": symbol,
        "kv": kv,
        "nav": nav,
        "nav_found": nav_found,
    }


def format_for_agent(result: dict[str, Any]) -> str:
    """转成可读文本。"""
    lines = []
    kv = result.get("kv", {})
    nav = result.get("nav", {})
    nav_found = result.get("nav_found", False)

    name = kv.get("基金名称", kv.get("基金全称", f"[{result.get('symbol')}]"))
    lines.append(f"【基金详细信息】{name}")
    if kv.get("基金类型"):
        lines.append(f"  类型: {kv['基金类型']}")
    if kv.get("成立时间"):
        lines.append(f"  成立时间: {kv['成立时间']}")
    if kv.get("最新规模"):
        lines.append(f"  最新规模: {kv['最新规模']}")
    if kv.get("基金公司"):
        lines.append(f"  基金公司: {kv['基金公司']}")
    if kv.get("基金经理"):
        lines.append(f"  基金经理: {kv['基金经理']}")
    if kv.get("托管银行"):
        lines.append(f"  托管银行: {kv['托管银行']}")
    if kv.get("投资策略"):
        lines.append(f"  投资策略: {kv['投资策略'][:200]}...")
    if kv.get("业绩比较基准"):
        lines.append(f"  业绩基准: {kv['业绩比较基准']}")

    if nav_found and nav:
        lines.append(f"\n— 净值与收益率 —")
        lines.append(f"  单位净值: {nav.get('单位净值')}  日期: {nav.get('日期')}")
        lines.append(f"  日增长率: {nav.get('日增长率(%)')}%")
        cycles = ["近1周", "近1月", "近3月", "近6月", "近1年", "近2年", "近3年", "今年来", "成立来"]
        parts = [f"{c}={nav.get(f'{c}(%)')}%" for c in cycles if nav.get(f"{c}(%)") is not None]
        if parts:
            lines.append(f"  周期收益率: {'  '.join(parts)}")
    else:
        lines.append(f"\n  (净值数据未覆盖此基金类型，已跳过)")

    return "\n".join(lines)
