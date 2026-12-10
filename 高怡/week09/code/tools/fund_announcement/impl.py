"""fund_announcement — 基金公告（合并三类）。

组合三个接口：
  akshare.fund_announcement_dividend_em(symbol)    → 分红历史
  akshare.fund_announcement_report_em(symbol)      → 定期报告
  akshare.fund_announcement_personnel_em(symbol)   → 人事变更

合并后统一 records 列表，加 category 列区分三类。
"""
from __future__ import annotations
from typing import Any


def run(symbol: str) -> dict[str, Any]:
    import akshare as ak

    if not symbol.isdigit() or len(symbol) != 6:
        raise ValueError(f"symbol 必须是 6 位基金代码，收到: {symbol!r}")

    all_records: list[dict[str, Any]] = []
    categories = {
        "dividend": ("分红公告", ak.fund_announcement_dividend_em),
        "report":   ("定期报告公告", ak.fund_announcement_report_em),
        "personnel": ("人事变更公告", ak.fund_announcement_personnel_em),
    }

    for cat_key, (cat_label, fn) in categories.items():
        try:
            df = fn(symbol=symbol)
            if df is not None and not df.empty:
                for r in df.to_dict(orient="records"):
                    r["category"] = cat_label
                    r["category_key"] = cat_key
                    all_records.append(r)
        except Exception:
            pass  # 单个接口失败不影响其他

    # 按公告日期降序
    all_records.sort(key=lambda r: str(r.get("公告日期", "")), reverse=True)

    return {
        "symbol": symbol,
        "records": all_records,
        "total": len(all_records),
        "breakdown": {
            "分红公告": sum(1 for r in all_records if r.get("category_key") == "dividend"),
            "定期报告公告": sum(1 for r in all_records if r.get("category_key") == "report"),
            "人事变更公告": sum(1 for r in all_records if r.get("category_key") == "personnel"),
        },
    }


def format_for_agent(result: dict[str, Any]) -> str:
    lines = [f"【基金公告】{result.get('symbol')}  共 {result.get('total', 0)} 条"]
    bd = result.get("breakdown", {})
    lines.append(f"  分红={bd.get('分红公告', 0)}  报告={bd.get('定期报告公告', 0)}  人事={bd.get('人事变更公告', 0)}")

    records = result.get("records", [])
    if not records:
        lines.append("  (无数据)")
        return "\n".join(lines)

    show = records[:20]
    for i, r in enumerate(show, 1):
        cat = r.get("category", "")
        title = str(r.get("公告标题", ""))[:60]
        date = r.get("公告日期", "")
        lines.append(f"  {i}. [{cat}] {date}  {title}")
    if len(records) > 20:
        lines.append(f"  ... 共 {len(records)} 条，省略 {len(records) - 20} 条")
    return "\n".join(lines)
