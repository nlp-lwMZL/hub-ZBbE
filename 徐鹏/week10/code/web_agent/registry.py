"""
联网搜索 Agent 的工具注册表：schema 与实现分离，dispatch 永不抛异常。

工具描述是写给模型看的路由信号，每个描述都说明适用与不适用的场景。
"""

from __future__ import annotations

from . import tools as webtools

# ---------------------------------------------------------------- 工具实现

TOOL_IMPLS = {
    "web_search": webtools.web_search,
    "fetch_webpage": webtools.fetch_webpage,
    "calculate": webtools.calculate,
    "get_weather": webtools.get_weather,
}

# ---------------------------------------------------------------- Schema 定义

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "联网搜索网页，返回若干条「标题 + URL + 摘要」。"
                "凡是训练数据里没有、会随时间变化的实时信息，都必须先调用它："
                "最新新闻、产品发布、政策、价格、赛事、人物近况、你不确定的事实。"
                "\n不要用于："
                "① 需要读网页细节或引用原文 → 先 web_search 拿 URL，再用 fetch_webpage；"
                "② 查城市天气与预报 → 用 get_weather；"
                "③ 纯数学计算 → 用 calculate。"
                "\n摘要只是线索，不要凭标题编造细节；搜不到就如实说搜不到。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词，尽量具体但别写成长句，如「海康威视 2024 营业收入」「DeepSeek 最新模型」。",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "返回结果条数，默认 5，范围 1~10。",
                    },
                    "site": {
                        "type": "string",
                        "description": "可选：限定只在某个站点内搜索，如 gov.cn / sina.com.cn / deepseek.com。可省略。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_webpage",
            "description": (
                "抓取指定网页并提取可见正文（标题 + 正文摘录）。"
                "当 web_search 的摘要不足以回答细节、或需要核对原文/数字时使用；"
                "URL 应来自 web_search 结果或用户直接提供。"
                "\n不要用于："
                "① 还不知道该看哪个网页 → 先 web_search；"
                "② PDF、图片、视频等二进制文件 → 不支持；"
                "③ 需要登录才能看的页面 → 抓不到正文。"
                "\n返回内容可能含导航等噪音，引用时注明 URL。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "要读取的完整网页 URL（http:// 或 https:// 开头）。",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "正文最多返回多少字，默认 3000，范围 200~8000。",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "精确计算数学表达式。任何涉及算术、百分比、增长率、单位换算的计算都交给它，"
                "不要心算。支持 + - * / // % **、括号、常数 pi/e，以及函数 "
                "sqrt/abs/round/min/max/log/ln/log10/exp/sin/cos/tan/pow/floor/ceil。"
                "\n不要用于：需要联网查数据（先用 web_search 拿到数值，再调用 calculate 计算）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，例如 \"(1469.65-1400)/1400*100\"。百分数写成小数。",
                    },
                    "precision": {
                        "type": "integer",
                        "description": "结果保留的有效数字位数，默认 10，范围 1~15。",
                    },
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "查询某个城市的实时天气与未来 1~7 天预报（气温、体感、湿度、风速、降水概率）。"
                "用户问「今天/明天/最近天气怎么样、冷不冷、要不要带伞」时直接用它，不要用 web_search。"
                "\n不要用于：历史天气、气候统计、空气质量或非天气类查询。"
                "\n返回带时间和来源，天气会变化，回答时说明时间点。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，如「北京」「杭州」「上海」。支持中文或英文。",
                    },
                    "days": {
                        "type": "integer",
                        "description": "预报天数，默认 3，范围 1~7（含今天）。",
                    },
                },
                "required": ["city"],
            },
        },
    },
]


def get_specs() -> list[dict]:
    """Python 侧的精简视图（CLI 展示、测试用）。"""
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
    return list(TOOL_SPECS)


def dispatch(name: str, args: dict) -> dict:
    """执行一个工具；任何失败都转成结构化结果，不打断 Agent 循环。"""
    args = args or {}
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"ok": False,
                "content": f"没有名为 {name} 的工具。可用工具：{', '.join(TOOL_IMPLS)}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    try:
        return impl(**args)
    except TypeError as e:
        return {"ok": False, "content": f"【参数错误】{name} 参数不匹配：{e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    except Exception as e:  # 兜底，保证循环不断
        return {"ok": False,
                "content": f"【工具异常】{name} 执行异常：{type(e).__name__}: {e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
