"""fund_analysis — 基金数据分析（风险收益指标）。

单接口：akshare.fund_individual_analysis_xq(symbol) → 3 行（周期/风险收益比/抗风险/波动率/夏普/最大回撤）。
"""
from __future__ import annotations
from typing import Any


def run(symbol: str) -> dict[str, Any]:
    import akshare as ak

    if not symbol.isdigit() or len(symbol) != 6:
        raise ValueError(f"symbol 必须是 6 位基金代码，收到: {symbol!r}")

    df = ak.fund_individual_analysis_xq(symbol=symbol)
    if df is None or df.empty:
        return {"symbol": symbol, "records": []}

    records = df.to_dict(orient="records")
    return {"symbol": symbol, "records": records}


def format_for_agent(result: dict[str, Any]) -> str:
    lines = [f"【基金数据分析】{result.get('symbol')}"]
    records = result.get("records", [])
    if not records:
        lines.append("  (无数据)")
        return "\n".join(lines)

    headers = ["周期", "较同类风险收益比", "较同类抗风险波动", "年化波动率(%)", "年化夏普比率", "最大回撤(%)"]
    for r in records:
        cyc = r.get("周期", "")
        vr = r.get("较同类风险收益比", "")
        anti = r.get("较同类抗风险波动", "")
        vol = r.get("年化波动率", "")
        sharpe = r.get("年化夏普比率", "")
        dd = r.get("最大回撤", "")
        lines.append(
            f"  {cyc}: 风险收益比={vr} 抗风险波动={anti}  "
            f"波动率={vol}% 夏普={sharpe} 最大回撤={dd}%"
        )
    return "\n".join(lines)
