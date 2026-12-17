"""
工具注册表（联网版）：只暴露一个工具 `web_search`。

沿用 `code/tools/registry.py` 的三段结构——`TOOL_IMPLS` 管怎么执行、
`TOOL_SPECS` 管模型看到什么、`dispatch` 管把失败收敛成结构化结果——
这样换成 CLI / MCP 包装时循环代码不用动。
与教学版的差别只有两处：去掉 mock 回放（联网结果没法离线样例化，除非另录 fixtures），
以及去掉 search_report / query_graph（本周这条线只验联网）。
"""

from . import web_search

TOOL_IMPLS = {
    "web_search": web_search.web_search,
}

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "联网搜索公开网页，返回标题、URL、站点、发布日期、相关性分数与摘要。"
                "用于**必须靠外部实时信息**才能回答的问题：最新数据与新闻、"
                "课程语料之外的公司/产品/政策、需要给出来源链接的事实。"
                "\n不要用于："
                "① 通用常识、纯推理或计算——那不需要检索；"
                "② 已经拿到 URL 想读整页——用 read_top=1 或直接把链接再查一次；"
                "③ 凭记忆能答的历史事实。"
                "\n检索词写「实体 + 属性」的关键词（如「冰岛 人口 2026」），"
                "不要传整句话；整句检索命中率很低。"
                "\n返回的编号 [1][2]… 就是引用编号：回答里按编号标注，末尾列出所用 URL。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索关键词，1～128 字符。支持 site: / -site: / \"精确短语\" / "
                                       "lang:zh / after:2025-01-01 等搜索语法。",
                    },
                    "count": {
                        "type": "integer",
                        "description": "返回条数，默认 5，最多 50。条数越多上下文越长、越贵，够用即可。",
                    },
                    "read_top": {
                        "type": "integer",
                        "description": "额外抓取前 N 条结果的网页正文（N≤3，默认 0）。"
                                       "只在摘要不足以支撑结论时用。",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def get_specs() -> list[dict]:
    out = []
    for s in TOOL_SPECS:
        fn = s["function"]
        out.append({
            "name": fn["name"],
            "description": fn["description"],
            "params": fn["parameters"]["properties"],
            "required": fn["parameters"].get("required", []),
        })
    return out


def get_python_schema() -> list[dict]:
    return TOOL_SPECS


def dispatch(name: str, args: dict) -> dict:
    """执行工具，任何异常都转成结构化结果，保证 Agent 循环不断。"""
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"ok": False, "content": f"没有名为 {name} 的工具",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    try:
        return impl(**args)
    except TypeError as e:
        return {"ok": False, "content": f"参数不匹配：{e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    except Exception as e:
        return {"ok": False, "content": f"工具执行异常：{type(e).__name__}: {e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
