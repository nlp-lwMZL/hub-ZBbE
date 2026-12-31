"""
[已下线] 本文件属于上一讲那批工具（行情 / 新闻 / 汇率 / 公告）（行情 / 新闻 / 汇率 / 公告），
从本讲起注册表只暴露 search_report 与 query_graph 两个工具，这里的内容不再被模型看到。
代码保留是因为：① 上一讲交付包用的是这一版；② 消息构造与多源降级是通用写法，可当参考。
不要在本周的功能里引用它。
"""
"""
录制离线样例：联网跑一遍代表性调用，把真实响应存成 fixtures.json。

为什么用「录制真实的」而不是「手写假的」：
  手写样例很容易把工具返回想当然地写漂亮（字段齐全、格式整齐），
  学生照着它写解析代码，一联网就崩。录制的是当时真实的响应，
  连失败态（空结果、超时）都原样保留，离线演示才有说服力。

使用：
  python tools/record_fixtures.py            # 联网录制，覆盖 fixtures.json
  python tools/record_fixtures.py --merge    # 只补缺的，不覆盖已有
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools import registry  # noqa: E402

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures.json"

# 每个工具录几条：既要有正常成功，也要有代表性的失败（空结果 / 参数错误）。
# 失败样例是刻意录的——离线演示要能复现「空结果」那种不报错但没数据的情况。
CASES = [
    ("get_stock_quote", {"symbol": "600519"}),
    ("get_stock_quote", {"symbol": "贵州茅台"}),
    ("get_stock_quote", {"symbol": "000858"}),
    ("get_stock_quote", {"symbol": "300750"}),
    ("get_stock_quote", {"symbol": "002415"}),
    ("get_stock_quote", {"symbol": "601318"}),
    ("get_stock_quote", {"symbol": "sh999999"}),          # 空结果
    ("get_stock_quote", {"symbol": "sh000001"}),          # 指数（模型常在被拒后试探这个）
    ("get_stock_kline", {"symbol": "600519", "start": "2026-01-05", "end": "2026-03-31"}),
    ("get_stock_kline", {"symbol": "sh600519", "start": "2026-10-27", "end": "2026-11-27"}),
    ("get_stock_kline", {"symbol": "300750", "start": "2026-10-27", "end": "2026-11-27"}),
    ("get_stock_kline", {"symbol": "600519", "start": "2099-01-01", "end": "2099-01-10"}),  # 空结果
    ("search_news", {"keyword": "贵州茅台", "limit": 5}),
    ("search_news", {"keyword": "宁德时代", "limit": 5}),
    ("search_news", {"keyword": "五粮液", "limit": 5}),
    ("search_news", {"keyword": "海康威视", "limit": 5}),
    ("get_company_profile", {"company": "贵州茅台"}),
    ("convert_currency", {"amount": 100, "from_currency": "CNY", "to_currency": "USD"}),
    ("convert_currency", {"amount": 1456, "from_currency": "CNY", "to_currency": "USD"}),
    ("convert_currency", {"amount": 100, "from_currency": "CNY", "to_currency": "XYZ"}),  # 参数错误
    ("list_announcements", {"company": "贵州茅台", "limit": 5}),
    ("list_announcements", {"company": "宁德时代", "limit": 5}),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--merge", action="store_true", help="与已有样例合并，只补缺失的")
    args = parser.parse_args()

    existing = []
    if args.merge and FIXTURE_PATH.exists():
        existing = json.loads(FIXTURE_PATH.read_text(encoding="utf-8")).get("fixtures", [])

    def sig(tool: str, params: dict) -> str:
        return f"{tool}|{json.dumps(params, sort_keys=True, ensure_ascii=False)}"

    seen = {sig(x["tool"], x["args"]) for x in existing}
    fixtures = list(existing)

    for tool, params in CASES:
        if sig(tool, params) in seen:
            print(f"skip  {tool} {params}")
            continue
        result = registry.dispatch(tool, params)
        fixtures.append({
            "tool": tool,
            "args": params,
            "result": result,
            "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
        flag = "OK " if result.get("ok") else "FAIL"
        print(f"{flag}  {tool} {params}  -> {str(result.get('error_type'))}")

    payload = {
        "note": "离线样例库。由 tools/record_fixtures.py 联网录制，"
                "保留了当时的真实响应与失败态；行情数字会随时间失效，仅供演示。",
        "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "fixtures": fixtures,
    }
    FIXTURE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {FIXTURE_PATH}（{len(fixtures)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
