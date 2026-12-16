"""
工具注册表：一处定义 schema，三处（Function Call / CLI / MCP）共用。

为什么集中在一处：
  三种接入方式如果各写一份工具定义，就会出现「FC 里叫 search_report、
  CLI 里叫 retrieve、MCP 里叫 rag」这种漂移，学生对比时完全对不上。
  工具名、参数名、返回结构在这里定一次，之后三种包装只是「怎么把它们暴露出去」。

三个工具，按数据来源分工（本分支在原项目两工具基础上新增 web_search）：
  search_report → 年报检索（单点事实：答案在 2023-2025 中电科系年报某一页上）
  query_graph   → 图谱查询（多跳/聚合/时序/否证：要「走」图才能答）
  web_search    → 联网搜索（时效性/外部事实：DeepSeek 服务端联网，带来源引用）

分工的关键是数据来源与时效：年报覆盖不到的、需要最新信息的、发生在公司之外的事，
交给 web_search；不要把联网能查到的东西硬塞给年报检索，反之亦然。
上一版的行情/新闻/汇率等工具已下线，文件保留备查（见 tools/market.py、news.py）。

工具描述（description）不是写给老师看的，是写给模型看的：
模型完全靠它决定调哪个工具。所以每个描述都写清三件事——
什么时候用它、什么时候**别**用它（点名另一个工具）、返回什么形状。
"""

from . import rag, kg, web_search
from . import mock_store

# ---------------------------------------------------------------- 工具实现

# 实现与 schema 分开放：`TOOL_IMPLS` 管「怎么执行」，`TOOL_SPECS` 管「模型看到什么」。
# 两者用同一个 name 对应，改实现不影响模型看到的路由信息，反之亦然。
TOOL_IMPLS = {
    "search_report": rag.search_report,
    "query_graph": kg.query_graph,
    "web_search": web_search.web_search,
}

# ---------------------------------------------------------------- Schema 定义

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "search_report",
            "description": (
                "在本课的年报语料里按问题检索最相关的段落，返回带「公司 年份 页码」的片段。"
                "用于回答**单点事实**：某个数字是多少、某个指标、某句表述——答案通常落在某一页上。"
                "\n不要用于："
                "① 需要多跳、聚合、按年比对、或判断「有没有」的问题 → 用 query_graph；"
                "② 行情（股价、市盈率）与预测，年报里没有这些。"
                "\n如果检索不到，如实说查不到，不要用记忆补充。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索问句。建议只写「问什么」，不要在句子里带公司名与年份——"
                                       "那两个用下面两个参数传，工具会自动做过滤与查询改写。",
                    },
                    "company": {
                        "type": "string",
                        "description": "限定公司简称，如 萤石网络 / 海康威视 / 太极股份。可省略。",
                    },
                    "year": {
                        "type": "string",
                        "description": "限定年份，如 2023 / 2024 / 2025。可省略。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回条数，默认 5，最多 10。条数越多上下文越长，够用即可。",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["hybrid", "vector", "bm25"],
                        "description": "检索方式。默认 hybrid；讲消融时可以显式指定单路做对照。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_graph",
            "description": (
                "在控股关系与关联交易图上查询。用于回答**检索答不了**的四类问题："
                "多跳穿透（间接控股股东是谁、最终实控人是谁）、"
                "聚合全集（一共几家、都有谁）、"
                "时序变化（三年名单有没有增减）、"
                "否证（两家之间到底有没有那条关系）。"
                "\n不要用于：找单个数字或某段原文 → 用 search_report。"
                "\n返回每条边都带年份与页码，引用时要写出来。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": ["chain", "listed", "related", "exists"],
                        "description": (
                            "chain=往上追控股链；listed=某集团控制的上市公司名单；"
                            "related=公司与关联方的交易（可按年）；"
                            "exists=两家公司之间有没有直接关系（否证题用这个）。"
                        ),
                    },
                    "company": {
                        "type": "string",
                        "description": "主体公司简称。chain / related / exists 需要；exists 时是其中一方。",
                    },
                    "party": {
                        "type": "string",
                        "description": "关联方或另一家公司。related / exists 需要。",
                    },
                    "group": {
                        "type": "string",
                        "description": "listed 用：集团名称，默认中国电子科技集团有限公司。",
                    },
                    "years": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "related 用：限定年份，如 [\"2023\",\"2024\"]。省略则返回全部年份。",
                    },
                },
                "required": ["op"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "联网搜索实时信息（走 DeepSeek 原生 Search API），返回带来源链接与引用的回答。"
                "用于：年报覆盖不到的事实——最新新闻与公告、模型/产品更新、"
                "宏观与市场动态、今天是几号、发生在公司外部需要联网确认的事。"
                "\n不要用于："
                "① 2023-2025 年中电科系年报里的具体数字或原文 → 用 search_report；"
                "② 控股链、关联关系、多跳/聚合/时序/否证 → 用 query_graph。"
                "这两个工具的语料是固定的 15 份年报，超出这个范围的问题才用本工具。"
                "\n返回答案正文 + 联网来源清单（每条带 URL），回答时引用 [数字] 来源，不要编造网址。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "要联网查的问题，用自然语言写清楚，包含必要的时间限定（如「2026年」「最新版本」）。",
                    },
                    "count": {
                        "type": "integer",
                        "description": "搜索结果条数，1~50，默认 8。条数越多上下文越长。",
                    },
                    "max_tokens": {
                        "type": "integer",
                        "description": "生成答案的输出上限，默认 2048，一般不用改。",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def get_specs() -> list[dict]:
    """给 Python 侧用的精简视图（CLI / MCP 包装与前端展示都用它）。"""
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
    """原样返回 OpenAI function-calling 的 schema。"""
    return TOOL_SPECS


def dispatch(name: str, args: dict) -> dict:
    """
    执行一个工具。永远不抛异常——失败也要变成结构化结果，
    否则一次接口报错就把整条 Agent 循环打断，学生看不到「失败后怎么恢复」。

    mock 模式（环境变量 TOOLS_MOCK=1）下先查离线样例：
    命中就直接回放，不联网。检索与图查询都是本地计算，一般不需要 mock；
    保留这个开关是为了让「离线演示」这条约定对全部工具一致。
    """
    # 找不到工具、参数不对、执行抛异常——全部转成结构化结果返回，不往外抛。
    # 原因：一次工具失败不该打断整条 Agent 循环。学生要看到的是
    # 「失败了 → 模型怎么反应 → 还能不能给出答案」，而不是一个栈回溯。
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"ok": False, "content": f"没有名为 {name} 的工具",
                "error_type": "exec_error", "latency_ms": 0, "data": None}

    if mock_store.enabled():
        forced = mock_store.forced_result(name, args)
        if forced is not None:
            return forced
        hit = mock_store.lookup(name, args)
        if hit is not None:
            return hit

    try:
        return impl(**args)
    except TypeError as e:
        return {"ok": False, "content": f"参数不匹配：{e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    except Exception as e:  # 兜底，保证循环不断
        return {"ok": False, "content": f"工具执行异常：{type(e).__name__}: {e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
