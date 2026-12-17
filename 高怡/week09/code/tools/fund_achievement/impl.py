"""fund_achievement — 基金历史业绩。

单接口：akshare.fund_individual_achievement_xq(symbol) → 32 行（年度/季度/月度 + 周期 + 收益 + 最大回撤 + 同类排名）。
"""
from __future__ import annotations
from typing import Any


def run(symbol: str) -> dict[str, Any]:
    import akshare as ak

    if not symbol.isdigit() or len(symbol) != 6:
        raise ValueError(f"symbol 必须是 6 位基金代码，收到: {symbol!r}")

    df = ak.fund_individual_achievement_xq(symbol=symbol)
    if df is None or df.empty:
        return {"symbol": symbol, "records": []}

    records = df.to_dict(orient="records")
    return {"symbol": symbol, "records": records}


def format_for_agent(result: dict[str, Any]) -> str:
    lines = [f"【基金业绩】{result.get('symbol')}"]
    records = result.get("records", [])
    if not records:
        lines.append("  (无数据)")
        return "\n".join(lines)

    # 按业绩类型分组展示
    grouped: dict[str, list[dict]] = {}
    for r in records:
        t = str(r.get("业绩类型", ""))
        grouped.setdefault(t, []).append(r)

    for group, rows in grouped.items():
        lines.append(f"\n  — {group} —")
        for r in rows:
            cyc = r.get("周期", "")
            ret = r.get("本产品区间收益")
            dd = r.get("本产品最大回撒")
            rank = r.get("周期收益同类排名")
            lines.append(f"    {cyc}: 收益={ret}%  最大回撤={dd}%  排名={rank}")
    return "\n".join(lines)
