"""
MCP Server：把同一套工具以 MCP 协议暴露出去（stdio JSON-RPC）。

MCP 的价值就在这个文件里：工具不再是「写进 prompt 的一大段 schema」，
而是一个独立进程声明出来的能力清单。客户端连上来 `list_tools`，
就能自动发现这些工具——加工具只需要改这个 server，Agent 侧一行不动。

一个必须讲清楚的限制：**MCP 的返回默认只有文本**。
Function Call 能带结构化的 ok / error_type，MCP 通道里只能塞进字符串。
所以这里把结果序列化成 JSON 字符串传出去，客户端再解析回来。
如果偷懒直接返回 content 文本，失败态信息就丢了——Agent 会把
「查不到」当成「查到了但没内容」。

为什么这里没有 recall_result：
  被外置的工具原文存在 Agent 所在进程的内存里。MCP 服务是另一个进程，拿不到那份内存，
  所以这个工具只在进程内的接法（Function Call）下提供。

工具的描述（description）直接取自 tools/registry.py，不在这里另写一份：
三种接入方式对同一个工具的说法必须一字不差，否则模型在不同接法下会做出不同的选择。
"""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from tools import registry  # noqa: E402

# 默认 INFO 会把每次请求都打到 stderr，跑评测时刷屏、淹没真正要看的结果。
# 演示和评测都不需要这个粒度。
logging.getLogger("mcp").setLevel(logging.WARNING)

mcp = FastMCP("touyan-tools")

# 工具名 → 描述。和 Function Call 用同一份文案，保证两种接法给模型的路由信号一致。
_DESC = {s["function"]["name"]: s["function"]["description"]
         for s in registry.get_python_schema()}


def _wrap(name: str, args: dict) -> str:
    """统一包装：把 ok / error_type / content 一起序列化，避免失败态在协议层丢失。

    空字符串与 None 表示「这个可选参数没传」，去掉再交给工具——
    否则「没传」和「传了空值」在工具里就成了两种含义。
    """
    clean = {k: v for k, v in args.items() if v not in ("", None)}
    r = registry.dispatch(name, clean)
    return json.dumps(
        {"ok": r.get("ok"), "error_type": r.get("error_type"), "content": r.get("content", "")},
        ensure_ascii=False,
    )


@mcp.tool(description=_DESC["search_report"])
def search_report(query: str, company: str = "", year: str = "", top_k: int = 5,
                  mode: str = "hybrid") -> str:
    """在年报语料里检索最相关的段落。"""
    return _wrap("search_report", {"query": query, "company": company, "year": year,
                                   "top_k": top_k, "mode": mode})


@mcp.tool(description=_DESC["query_graph"])
def query_graph(op: str, company: str = "", party: str = "",
                group: str = "中国电子科技集团有限公司", years: list[str] | None = None) -> str:
    """在控股关系与关联交易图上查询。"""
    return _wrap("query_graph", {"op": op, "company": company, "party": party,
                                 "group": group, "years": years})


@mcp.tool(description=_DESC["read_report_section"])
def read_report_section(company: str, year: str, section: str,
                        page_from: int | None = None, page_to: int | None = None) -> str:
    """读某家公司某一年年报的一整节原文。"""
    return _wrap("read_report_section", {"company": company, "year": year, "section": section,
                                         "page_from": page_from, "page_to": page_to})


@mcp.tool(description=_DESC["memory_search"])
def memory_search(query: str, scope: str = "", limit: int = 6) -> str:
    """按关键词查长期记忆。"""
    return _wrap("memory_search", {"query": query, "scope": scope, "limit": limit})


@mcp.tool(description=_DESC["memory_write"])
def memory_write(kind: str, key: str, text: str, scope: str = "global",
                 confidence: float = 0.9) -> str:
    """显式写一条长期记忆（会过四道闸）。"""
    return _wrap("memory_write", {"kind": kind, "key": key, "text": text,
                                  "scope": scope, "confidence": confidence})


@mcp.tool(description=_DESC["session_search"])
def session_search(query: str, limit: int = 5) -> str:
    """在过去所有会话的消息里查找。"""
    return _wrap("session_search", {"query": query, "limit": limit})


@mcp.tool(description=_DESC["web_search"])
def web_search(query: str, max_results: int = 5, include_domains: list[str] | None = None,
               time_range: str = "", search_depth: str = "basic") -> str:
    """联网搜索，返回带 URL 的原始结果。"""
    return _wrap("web_search", {"query": query, "max_results": max_results,
                                "include_domains": include_domains or None,
                                "time_range": time_range, "search_depth": search_depth})


if __name__ == "__main__":
    # 默认走 stdio：由客户端拉起进程、通过标准输入输出通信，不需要端口
    mcp.run()
