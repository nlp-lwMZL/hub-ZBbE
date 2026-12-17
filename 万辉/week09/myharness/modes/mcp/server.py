"""
MCP Server：把同一套工具以 MCP 协议暴露出去（stdio JSON-RPC）。

MCP 的价值就在这个文件里：工具不再是「写进 prompt 的一大段 schema」，
而是一个独立进程声明出来的能力清单。客户端连上来 `list_tools`，
就能自动发现这些工具——加工具只需要改这个 server，Agent 侧一行不动。

一个必须讲清楚的限制：**MCP 的返回默认只有文本**。
Function Call 能带结构化的 ok / error_type，MCP 通道里只能塞进字符串。
所以这里把结果序列化成 JSON 字符串传出去，客户端再解析回来。
如果偷懒直接返回 content 文本，失败态信息就丢了——Agent 会把
「查不到」当成「查到了但没内容」，这正是要课上演示的坑。
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from tools import registry  # noqa: E402

# 默认 INFO 会把每次请求都打到 stderr，跑评测时刷屏、淹没真正要看的结果。
# 演示和评测都不需要这个粒度。
import logging  # noqa: E402
logging.getLogger("mcp").setLevel(logging.WARNING)

mcp = FastMCP("touyan-tools")


def _wrap(name: str, args: dict) -> str:
    """统一包装：把 ok / error_type / content 一起序列化，避免失败态在协议层丢失。"""
    r = registry.dispatch(name, args)
    return json.dumps(
        {"ok": r.get("ok"), "error_type": r.get("error_type"), "content": r.get("content", "")},
        ensure_ascii=False,
    )


@mcp.tool()
def get_stock_quote(symbol: str) -> str:
    """查询 A 股实时行情快照（现价、今开、昨收、最高、最低、成交额）。"""
    return _wrap("get_stock_quote", {"symbol": symbol})


@mcp.tool()
def get_stock_kline(symbol: str, start: str, end: str) -> str:
    """查询 A 股历史日线。start/end 格式 YYYY-MM-DD。"""
    return _wrap("get_stock_kline", {"symbol": symbol, "start": start, "end": end})


@mcp.tool()
def search_news(keyword: str, limit: int = 5) -> str:
    """搜索财经新闻，返回标题、日期与摘要。"""
    return _wrap("search_news", {"keyword": keyword, "limit": limit})


@mcp.tool()
def get_company_profile(company: str) -> str:
    """获取公司基本介绍（主营业务、行业背景）。"""
    return _wrap("get_company_profile", {"company": company})


@mcp.tool()
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """按最新汇率换算货币金额，币种用 3 位代码（CNY / USD）。"""
    return _wrap("convert_currency", {
        "amount": amount, "from_currency": from_currency, "to_currency": to_currency,
    })


@mcp.tool()
def list_announcements(company: str, limit: int = 5) -> str:
    """列出公司年报公告的标题与披露日期（拿不到正文）。"""
    return _wrap("list_announcements", {"company": company, "limit": limit})


@mcp.tool()
def calculate(expression: str) -> str:
    """计算数学表达式（+ - * / ** 括号、sqrt/log/exp 等），返回精确结果。数字运算别心算，用它。"""
    return _wrap("calculate", {"expression": expression})


@mcp.tool()
def text_similarity(text_a: str, text_b: str) -> str:
    """用微调语义模型算两句中文的余弦相似度（∈[-1,1]）并判定是否相似。判断两句是否同义用它。"""
    return _wrap("text_similarity", {"text_a": text_a, "text_b": text_b})


def _preload_similarity() -> None:
    """
    相似度模型必须在 mcp.run() 之前加载，否则 --mode mcp 调用它会永久卡死。

    实测原因：事件循环启动之后再 import torch，子进程会停在
    importlib._bootstrap_external.create_module → _imp.create_dynamic
    （即 Windows 的 LoadLibraryEx 加载 numpy/_multiarray_umath.pyd）上出不来——
    25s / 50s 两次线程快照栈完全相同，是硬死锁不是慢。
    用 anyio.to_thread 挪到工作线程同样卡；只有「循环创建之前」这一种情况是好的。
    所以这里宁可付约 7 秒启动，也要把它放在 mcp.run() 前面。
    """
    import time
    t0 = time.perf_counter()
    try:
        from tools import similarity
        similarity._load()
        print(f"[mcp server] 相似度模型就绪 {time.perf_counter() - t0:.1f}s", file=sys.stderr)
    except Exception as e:
        # 缺 torch / 缺权重文件时不能让 server 起不来，其余工具还得能用。
        # 加载失败原因已记在 similarity._load_error 里，调用时会走 exec_error。
        print(f"[mcp server] 相似度模型预加载失败（其余工具不受影响）：{e}", file=sys.stderr)


if __name__ == "__main__":
    _preload_similarity()
    # 默认走 stdio：由客户端拉起进程、通过标准输入输出通信，不需要端口
    mcp.run()
