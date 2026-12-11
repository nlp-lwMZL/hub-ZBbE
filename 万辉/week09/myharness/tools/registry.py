"""
工具注册表：一处定义 schema，三处（Function Call / CLI / MCP）共用。

为什么集中在一处：
  三种接入方式如果各写一份工具定义，就会出现「FC 里叫 get_stock_quote、
  CLI 里叫 quote、MCP 里叫 stock-price」这种漂移，学生对比时完全对不上。
  工具名、参数名、返回结构在这里定一次，之后三种包装只是「怎么把它们暴露出去」。

工具描述（description）不是写给老师看的，是写给模型看的：
模型完全靠它决定调哪个工具。描述写得含糊，选错工具就是必然结果——
这一点在课上要用「删掉某句描述后工具选择变差」的对照实验演示。
"""

from . import market, news
from . import calc
from . import similarity
from . import mock_store

# ---------------------------------------------------------------- 工具实现

TOOL_IMPLS = {
    "get_stock_quote": market.get_stock_quote,
    "get_stock_kline": market.get_stock_kline,
    "search_news": news.search_news,
    "get_company_profile": news.get_company_profile,
    "convert_currency": news.convert_currency,
    "list_announcements": news.list_announcements,
    "calculate": calc.calculate,
    "text_similarity": similarity.text_similarity,
}

# ---------------------------------------------------------------- Schema 定义

_NUM = {"type": "number"}
_STR = {"type": "string"}

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_quote",
            "description": "查询 A 股的实时行情快照（现价、今开、昨收、最高、最低、成交额）。"
                           "只要问题涉及「现在多少钱」「涨了多少」就用这个，不要用历史 K 线。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "股票代码或公司简称。推荐 6 位代码，如 600519；"
                                       "也接受 sh600519、贵州茅台这类写法，工具会自动归一。",
                    }
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_kline",
            "description": "查询 A 股的历史日线收盘价。用于「过去一段时间涨跌」「某段时间的最高/最低价」"
                           "这类需要区间的问题。必须显式给出起止日期。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "股票代码或公司简称"},
                    "start": {"type": "string", "description": "起始日期，格式 YYYY-MM-DD"},
                    "end": {"type": "string", "description": "结束日期，格式 YYYY-MM-DD"},
                },
                "required": ["symbol", "start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_news",
            "description": "搜索财经新闻。用于了解某家公司或某个话题最近的公开报道、"
                           "事件、市场情绪。返回标题与摘要，不含完整正文。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string", "description": "搜索关键词，如公司名或事件名"},
                    "limit": {"type": "integer", "description": "返回条数，默认 5，最多 20"},
                },
                "required": ["keyword"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_company_profile",
            "description": "获取公司基本介绍（主营业务、行业背景）。用于回答「这家公司是做什么的」"
                           "这类定性问题。",
            "parameters": {
                "type": "object",
                "properties": {"company": {"type": "string", "description": "公司名称"}},
                "required": ["company"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "按最新汇率换算货币金额。用于把人民币金额折算成美元等外币。"
                           "注意该接口较慢，非必要不要重复调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": _NUM,
                    "from_currency": {"type": "string", "description": "源货币，3 位代码，如 CNY"},
                    "to_currency": {"type": "string", "description": "目标货币，3 位代码，如 USD"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_announcements",
            "description": "列出某家公司的年报公告标题与披露日期。只能拿到标题和日期，"
                           "拿不到公告正文。适合回答「这家公司披露过哪些年报」。",
            "parameters": {
                "type": "object",
                "properties": {
                    "company": {"type": "string", "description": "公司名称"},
                    "limit": {"type": "integer", "description": "返回条数，默认 5"},
                },
                "required": ["company"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算一个数学表达式并返回精确结果。凡是要把多个数字算到一起"
                           "（涨跌幅、区间收益、求和、加权、开方、对数、复合运算），"
                           "就用它，不要自己心算——你在多位数和小数上会算错。"
                           "只做纯数值计算，不认识币种/单位/变量。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "一个算术表达式，例如 (1456.5*3 - 200)/7 或 "
                                       "sqrt(2)*pi。支持 + - * / // % ** 与括号，"
                                       "以及 sqrt/log/log10/exp/sin/cos/abs/round/min/max 等函数。"
                                       "只放数字、运算符、函数名，不要带币种、单位或中文。",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "text_similarity",
            "description": "用微调过的语义模型算两句中文的相似度（余弦，∈[-1,1]），并给出"
                           "「相似/不相似」判定。用于判断两个说法是不是同一个意思、"
                           "问题去重、找最相近的一条。它比关键词重叠更懂同义改写；"
                           "但只判语义相近，不代表事实一致，也不给数字结论。",
            "parameters": {
                "type": "object",
                "properties": {
                    "text_a": {"type": "string", "description": "第一句文本"},
                    "text_b": {"type": "string", "description": "第二句文本"},
                },
                "required": ["text_a", "text_b"],
            },
        },
    },
]

TOOL_NAMES = [s["function"]["name"] for s in TOOL_SPECS]


def get_specs(names: list[str] | None = None) -> list[dict]:
    """取工具的 schema。传 names 可以只暴露一部分（用来演示「去掉一个工具它会怎么坏」）。"""
    if not names:
        return TOOL_SPECS
    wanted = set(names)
    return [s for s in TOOL_SPECS if s["function"]["name"] in wanted]


def get_python_schema() -> list[dict]:
    """
    CLI 模式用：只要参数名和是否必填，不需要 OpenAI 那一层 type/function 包装。
    这个「同一份定义、两种视图」正是三种接入方式能共存的根基。
    """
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


def dispatch(name: str, args: dict) -> dict:
    """
    执行一个工具。永远不抛异常——失败也要变成结构化结果，
    否则一次接口报错就把整条 Agent 循环打断，学生看不到「失败后怎么恢复」。

    mock 模式（环境变量 TOOLS_MOCK=1）下先查离线样例：
    命中就直接回放，不联网；没命中才走真实请求。这样断网时仍能完整演示，
    有网时又能覆盖样例之外的调用。
    """
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"ok": False, "content": f"没有名为 {name} 的工具",
                "error_type": "exec_error", "latency_ms": 0, "data": None}

    if mock_store.enabled():
        # 失败注入优先于样例回放：L3 评测要求「失败是确定的」，
        # 不能靠接口碰巧挂掉，否则同一条题今天过、明天不过。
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
