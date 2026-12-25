"""
工具注册表：一处定义 schema，三处（Function Call / CLI / MCP）共用。

为什么集中在一处：
  三种接入方式如果各写一份工具定义，就会出现「FC 里叫 search_report、
  CLI 里叫 retrieve、MCP 里叫 rag」这种漂移，学生对比时完全对不上。
  工具名、参数名、返回结构在这里定一次，之后三种包装只是「怎么把它们暴露出去」。

当前 7 个工具，按「查什么、记什么」分组：
  知识层  search_report       向量/BM25 检索（单点事实：答案在某一页上）
          query_graph         图谱查询（多跳/聚合/时序/否证：要「走」图才能答）
          read_report_section 整节原文（最重的一条消息，上下文管理靠它做样本）
  记忆层  memory_search       按需查长期记忆；memory_write 显式写一条（过四道闸）
  会话层  session_search      翻过去所有会话的原始消息
  上下文  recall_result       取回被外置的工具原文（结果存在进程内存里，
                              所以只有 Function Call 这种进程内接法提供它）

工具描述（description）不是写给老师看的，是写给模型看的：
模型完全靠它决定调哪个工具。所以每个描述都写清三件事——
什么时候用它、什么时候**别**用它（点名另一个工具）、返回什么形状。
"""

from . import rag, kg, report_reader
from . import memory_tools
from . import recall_tools
from . import session_tools
from . import web_search

# ---------------------------------------------------------------- 工具实现

# 实现与 schema 分开放：`TOOL_IMPLS` 管「怎么执行」，`TOOL_SPECS` 管「模型看到什么」。
# 两者用同一个 name 对应，改实现不影响模型看到的路由信息，反之亦然。
TOOL_IMPLS = {
    "search_report": rag.search_report,
    "query_graph": kg.query_graph,
    # 读整节原文：唯一「一调就吃掉几千 token」的工具，上下文管理这一讲靠它做样本
    "read_report_section": report_reader.read_report_section,
    # 记忆：一个按需查、一个显式写。自动注入负责「每轮都要遵守的」，这两个负责长尾与当下
    "memory_search": memory_tools.memory_search,
    "memory_write": memory_tools.memory_write,
    # 会话：翻跨会话的原始历史（不走向量、不建 FTS，LIKE + 打分）
    "session_search": session_tools.session_search,
    # 上下文：外置策略的另一半——句柄能取回，外置才成立
    "recall_result": recall_tools.recall_result,
    # 联网：DeepSeek Search 接口，取实时信息（新闻/最新数据/语料之外的事实）。
    # 与本地检索最大不同：查一次就计费，默认条数要小。key 走 DEEPSEEK_API_KEY。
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
            "name": "read_report_section",
            "description": (
                "把某家公司某一年年报的**某一节原文整段**调出来（不是检索片段）。"
                "用于「通读一章」：提炼经营主线、扫担保诉讼关联交易、看治理与财务附注。"
                "\n它很重：一次就是 6,000~9,000 tokens，读五家就把窗口占满。"
                "能用 search_report 定位到某一段的，不要用它。"
                "\n不要用于：单点数字（检索更快，答案通常就在一页上）、"
                "控股关系与名单（用 query_graph）、行情与预测（年报里没有）。"
                "\n一次只读一家的一节；要多家时逐家读，不要试图一次要完。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "company": {
                        "type": "string",
                        "description": "公司简称或股票代码，如 太极股份 / 002368。",
                    },
                    "year": {
                        "type": "string",
                        "description": "年份，如 2024。",
                    },
                    "section": {
                        "type": "string",
                        "description": "章节名。可用别名：管理层讨论 / 重要事项 / 公司治理 / "
                                       "财务报告 / 股东情况。",
                    },
                    "page_from": {
                        "type": "integer",
                        "description": "起始页，可省略。读长章节时配合 page_to 分段读。",
                    },
                    "page_to": {
                        "type": "integer",
                        "description": "结束页，可省略。",
                    },
                },
                "required": ["company", "year", "section"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_search",
            "description": (
                "在长期记忆里按关键词查条目。每轮已经自动注入了「必须遵守的偏好」和少量命中条目，"
                "所以只在「你怀疑以前记过某件事、但它不在当前上下文里」时才调它。"
                "\n返回命中的条目（类型、key、来源、日期）。"
                "\n不要用于：查年报内容（用 search_report / read_report_section）；"
                "不要用「没命中」去断言用户没说过——没命中只说明关键词没对上。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "关键词，用用户会说的词，如「万元」「毛利率口径」「萤石」。",
                    },
                    "scope": {
                        "type": "string",
                        "description": "限定范围：global / 公司代码 / 公司代码:年份。可省略。",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "最多返回几条，默认 6，最多 12。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_write",
            "description": (
                "显式记住一条跨会话的信息。只在两种情况下用："
                "① 用户明确要求记住（「记住」「以后都这样」）；"
                "② 用户说出一条长期有效的口径、单位、格式、边界、决定或没做完的事。"
                "\n不要用于：你自己推断出来的东西；能随时用工具重查的数字（写进记忆只会过期）；"
                "一次性的任务上下文。写得越多，召回噪声越大。"
                "\n来源由系统填写，不要传。写入会过四道闸，被拦时返回原因。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["fact", "preference", "decision", "task"],
                        "description": "fact=查证过的事实；preference=口径/单位/格式/边界；"
                                       "decision=做过的取舍；task=没做完的事。",
                    },
                    "key": {
                        "type": "string",
                        "description": "稳定可读的点号 key，如 pref.unit、fact.002368.2024.营收。"
                                       "同 key 再写会取代旧条目（不删旧行）。",
                    },
                    "text": {
                        "type": "string",
                        "description": "一句话写清这条记忆本身，不要带「用户说」这类前缀。",
                    },
                    "scope": {
                        "type": "string",
                        "description": "global / 公司代码 / 公司代码:年份，默认 global。",
                    },
                    "confidence": {
                        "type": "number",
                        "description": "0~1，默认 0.9；低于 0.6 会被置信闸拦下。",
                    },
                },
                "required": ["kind", "key", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "session_search",
            "description": (
                "在**过去所有会话的历史消息**里按词查找（含用户原话、助手回答、工具返回原文）。"
                "用于「上次那轮我们是怎么算的」「之前查过的那个数字」这类需要翻旧账的问题。"
                "\n和 memory_search 的分工：memory 是**策展过的结论**（几条、很小、每轮都注入一部分）；"
                "session 是**原始历史**（全量、不进上下文、按需翻）。想找「当时到底怎么说的」用它。"
                "\n不要用于：查年报内容（用 search_report / read_report_section）；"
                "没命中不等于没讨论过——换个说法再试，不要据此断言。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "要找的词或短语，用你记得的字眼，如「毛利率」「国睿 关联交易」。",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "最多返回几条片段，默认 5，最多 12。",
                    },
                },
                "required": ["query"],
            },
        },
    },
]

# 外置句柄的取回工具单独加在清单末尾：它的实现在别的进程里不可用（见 recall_tools.py），
# 但 schema 必须和其他工具放在一起——模型看到句柄时，清单里得有它可用。
TOOL_SPECS.append({
    "type": "function",
    "function": {
        "name": "recall_result",
        "description": (
            "按句柄取回被外置的工具原文。上下文里形如「[已外置 r007] …」的行只保留了内容开头，"
            "需要完整内容时用它取回。"
            "\n一次取一条；取回的内容会重新占用上下文，用不到的不要取。"
            "\n不要用于：还没有被外置的工具结果——它们本来就完整地在上下文里。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "handle": {
                    "type": "string",
                    "description": "句柄 id，照抄方括号里的那一段，如 r007。",
                },
            },
            "required": ["handle"],
        },
    },
})

# 联网检索工具：取实时信息（新闻、最新数据、课程语料之外的事实）。
# 它是这张表里唯一联网、唯一按次计费的工具，描述里必须写清「什么时候才值得花这笔钱」。
TOOL_SPECS.append({
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "联网搜索公开网页，返回标题、URL、站点、发布日期、相关性分数与摘要。"
            "用于**必须靠外部实时信息**才能回答的问题：最新新闻与动态、"
            "课程语料之外的公司/产品/政策、需要给出来源链接的事实。"
            "\n不要用于："
            "① 年报内的单点事实、控股关系、章节通读 → 用 search_report / query_graph / read_report_section；"
            "② 通用常识或纯推理计算（不需要检索）；"
            "③ 凭记忆能答的历史事实。"
            "\n检索词写「实体 + 属性」的关键词（如「OpenAI 最新模型」），不要传整句；"
            "要限定时间用搜索语法 after:YYYY-MM-DD（如取近 24 小时新闻就加昨天的日期）。"
            "\n返回的编号 [1][2]… 即引用编号：按编号标注，末尾列出所用 URL 与日期。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "检索关键词，1～128 字符。支持 site: / -site: / \"精确短语\" / "
                                   "lang:zh / after:2026-01-01 等搜索语法。",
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
})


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

    这些工具都是本地计算：检索与图谱读本地索引，读章节读本地解析产物，
    记忆与会话读写本地 SQLite，所以不需要「离线样例回放」；
    整条链路不联网的验证走 eval/compare_strategies.py 的轨迹重放。
    """
    # 找不到工具、参数不对、执行抛异常——全部转成结构化结果返回，不往外抛。
    # 原因：一次工具失败不该打断整条 Agent 循环。学生要看到的是
    # 「失败了 → 模型怎么反应 → 还能不能给出答案」，而不是一个栈回溯。
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"ok": False, "content": f"没有名为 {name} 的工具",
                "error_type": "exec_error", "latency_ms": 0, "data": None}

    try:
        return impl(**args)
    except TypeError as e:
        return {"ok": False, "content": f"参数不匹配：{e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    except Exception as e:  # 兜底，保证循环不断
        return {"ok": False, "content": f"工具执行异常：{type(e).__name__}: {e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
