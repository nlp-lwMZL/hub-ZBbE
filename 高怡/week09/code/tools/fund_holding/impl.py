"""fund_holding — 基金持仓。

单接口：akshare.fund_portfolio_hold_em(symbol, date=年份) → 220 行（股票代码/名称/占净值比例/市值/季度）。
"""
from __future__ import annotations
from typing import Any


def run(symbol: str, date: str = "2024") -> dict[str, Any]:
    import akshare as ak

    if not symbol.isdigit() or len(symbol) != 6:
        raise ValueError(f"symbol 必须是 6 位基金代码，收到: {symbol!r}")

    df = ak.fund_portfolio_hold_em(symbol=symbol, date=date)
    if df is None or df.empty:
        return {"symbol": symbol, "date": date, "records": [], "quarters": []}

    records = df.to_dict(orient="records")
    quarters = sorted({r.get("季度", "") for r in records if r.get("季度")})
    return {"symbol": symbol, "date": date, "records": records, "quarters": quarters}


def format_for_agent(result: dict[str, Any]) -> str:
    lines = [f"【基金持仓】{result.get('symbol')}  年度: {result.get('date')}"]
    records = result.get("records", [])
    quarters = result.get("quarters", [])
    if quarters:
        lines.append(f"  覆盖季度: {', '.join(quarters)}")
    if not records:
        lines.append("  (无数据)")
        return "\n".join(lines)

    # 展示前 20 条（按占净值比例降序通常需要先在 DataFrame 里排好）
    show = records[:20]
    for i, r in enumerate(show, 1):
        lines.append(
            f"  {i}. [{r.get('股票代码','')}] {r.get('股票名称','')}  "
            f"占净值={r.get('占净值比例','')}%  市值={r.get('持仓市值','')}  "
            f"季度={r.get('季度','')}"
        )
    if len(records) > 20:
        lines.append(f"  ... 共 {len(records)} 条，省略 {len(records) - 20} 条")
    return "\n".join(lines)
