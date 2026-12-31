"""性能测试平台只读工具目录。

这里集中定义「暴露给模型的工具 schema、参数校验模型、只读/子集元信息」：
  - 循环（harness/react.py）只认 ToolProvider 协议；
  - 网关（tools/gateway.py）按本目录校验参数、过滤可用工具；
  - 数据源页（后续 /api/sources）用 source_meta() 展示工具清单。

首批 5 个只读平台工具，覆盖两条选题：
  batch_compare：resolve_task_batch + get_batch_performance + get_batch_script_transactions
  daily_report ：list_latest_scenario_tasks + list_scenario_bugs

记忆系统再加 4 个进程内工具（不访问平台）：
  memory_search / memory_write（长期记忆，过四道闸）/ session_search（历史消息）
  recall_result（上下文外置策略的取回句柄；cli / mcp 模式不提供）

联网再加 1 个进程内工具（不访问平台）：
  web_search（DeepSeek Search/Fetch 接口，Key 与 LLM 共用 LLM_API_KEY）

编排再加 1 个工具（由 providers/subagent.py 的 SubagentProvider 执行）：
  run_subagent（把独立子任务交给隔离上下文的子代理，只回传最终结论）

工具描述按「什么时候用 / 什么时候别用 / 返回什么」写，模型主要靠它选工具。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Args(BaseModel):
    """工具参数基类：拒绝未声明字段，尽早拦住模型编出来的参数名。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


_POSITIVE_ID = r"^[1-9]\d*$"


class ResolveTaskBatchArgs(_Args):
    task_id: str | None = Field(
        default=None,
        pattern=_POSITIVE_ID,
        description="运行任务 ID（雪花 ID 字符串）。已知唯一 taskId 时优先传它，不要再传 ordinal。",
    )
    task_number: str | None = Field(default=None, description="完整任务编号，如 TASK-20261115-00002。")
    task_name: str | None = Field(default=None, description="完整或部分批次名称。")
    scenario: str | None = Field(default=None, description="完整或部分场景名称。")
    ordinal: str | None = Field(
        default=None,
        description="场景内相对顺序：latest / previous / 大于 0 的序号；仅场景或相对描述需要。",
    )
    reference_task_id: str | None = Field(
        default=None,
        pattern=_POSITIVE_ID,
        description="“这个任务上一次”的当前参照任务 ID。",
    )

    @model_validator(mode="after")
    def _require_locator(self) -> "ResolveTaskBatchArgs":
        locators = (
            self.task_id, self.task_number, self.task_name,
            self.scenario, self.reference_task_id,
        )
        if not any(locators):
            raise ValueError(
                "至少提供 task_id、task_number、task_name、scenario 或 reference_task_id 之一"
            )
        return self


class GetBatchPerformanceArgs(_Args):
    task_id: str = Field(
        pattern=_POSITIVE_ID,
        description="运行批次任务 ID，必须使用 resolve_task_batch 返回的真实 taskId（字符串）。",
    )


class GetBatchScriptTransactionsArgs(_Args):
    task_id: str = Field(pattern=_POSITIVE_ID, description="运行批次任务 ID（字符串）。")
    script_entry_id: str = Field(
        pattern=_POSITIVE_ID,
        description="get_batch_performance 返回的 scripts[].scriptEntryId，不能用脚本名称代替。",
    )
    include_subrequests: bool = Field(
        default=False,
        description="只有用户明确要求查看子请求时才设为 true；默认 false。",
    )


class ListLatestScenarioTasksArgs(_Args):
    days: int = Field(
        default=30,
        ge=1,
        description="拉取最近 N 天的任务用于判定各场景最新批次，默认 30 天。",
    )


class ListScenarioBugsArgs(_Args):
    scenarios: list[str] | None = Field(
        default=None,
        description="用户明确给出的场景名称列表；未指定场景时不要传，先获取场景列表让用户选择。",
    )
    all_scenarios: bool = Field(
        default=False,
        description="用户明确选择“全部场景”时才设为 true。",
    )


class MemorySearchArgs(_Args):
    query: str = Field(
        min_length=1,
        description="关键词，用用户会说的词，如「万元」「财务批次」「口径」。",
    )
    scope: str = Field(
        default="",
        description="限定范围：global / 场景名 / 场景名:批次。可省略。",
    )
    limit: int = Field(default=6, description="最多返回几条，默认 6，最多 12。")


class MemoryWriteArgs(_Args):
    kind: Literal["fact", "preference", "decision", "task"] = Field(
        description="fact=查证过的事实；preference=口径/单位/格式/边界；"
                    "decision=做过的取舍；task=没做完的事。",
    )
    key: str = Field(
        min_length=1,
        description="稳定可读的点号 key，如 pref.unit、fact.scenario.财务批次。"
                    "同 key 再写会取代旧条目（不删旧行）。",
    )
    text: str = Field(
        min_length=1,
        description="一句话写清这条记忆本身，不要带「用户说」这类前缀。",
    )
    scope: str = Field(
        default="global",
        description="global / 场景名 / 场景名:批次，默认 global。",
    )
    confidence: float = Field(
        default=0.9,
        description="0~1，默认 0.9；低于 0.6 会被置信闸拦下。",
    )


class SessionSearchArgs(_Args):
    query: str = Field(
        min_length=1,
        description="要找的词或短语，用你记得的字眼，如「财务批次」「上次的性能对比」。",
    )
    limit: int = Field(default=5, description="最多返回几条片段，默认 5，最多 12。")


class RecallResultArgs(_Args):
    handle: str = Field(
        min_length=1,
        description="句柄 id，照抄方括号里的那一段，如 r007。",
    )


class WebSearchArgs(_Args):
    query: str = Field(
        min_length=1,
        description="检索关键词，1～128 字符。支持 site: / -site: / \"精确短语\" / "
                    "lang:zh / after:2026-01-01 等搜索语法。",
    )
    count: int = Field(
        default=5,
        description="返回条数，默认 5，最多 50。条数越多上下文越长、越贵，够用即可。",
    )
    read_top: int = Field(
        default=0,
        description="额外抓取前 N 条结果的网页正文（N≤3，默认 0）。只在摘要不足以支撑结论时用。",
    )


class RunSubagentArgs(_Args):
    task: str = Field(
        min_length=1,
        max_length=4000,
        description="交给子代理的独立子任务：写清目标、对象（批次/场景名或 ID 或检索主题）"
                    "和期望输出格式。子代理看不到当前对话和用户，所有必要背景都要写在这里。",
    )
    tools: list[str] | None = Field(
        default=None,
        description="可选：只给子代理开放的工具名列表（如 [\"web_search\"]）。"
                    "省略则开放除 run_subagent / memory_write / recall_result 外的全部工具。",
    )


@dataclass(frozen=True)
class ToolSpec:
    """单个工具的目录项：模型 schema 与运行时校验共用同一份参数定义。"""

    name: str
    summary: str
    description: str
    args_model: type[BaseModel]
    readonly: bool = True
    subset: str = ""

    def parameters_schema(self) -> dict[str, Any]:
        return self.args_model.model_json_schema()

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema(),
            },
        }

    def validate_args(self, args: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(args, dict):
            raise ValueError("工具参数必须是 JSON 对象")
        parsed = self.args_model.model_validate(args)
        # 省略 None：可选参数没传时不要把 null 发给 MCP server
        return parsed.model_dump(exclude_none=True)

    def source_meta(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.summary,
            "readonly": self.readonly,
            "subset": self.subset,
        }


_TOOL_SPECS = [
    ToolSpec(
        name="resolve_task_batch",
        summary="按任务 ID、编号、批次名称或场景相对顺序定位唯一运行批次",
        description=(
            "把任务 ID、编号、批次名称或场景相对顺序解析为唯一性能测试批次。"
            "用于开始批次对比前定位目标批次；优先级 task_id > task_number > "
            "reference_task_id > task_name/scenario，latest/previous 在同一场景内按创建时间选择。"
            "\n不要用于：查询性能指标（定位到 taskId 后改用 get_batch_performance）。"
            "\n返回 step=resolved（含 taskId/taskNumber/taskName/scenarioName/status/archived，"
            "归档时含 archiveBatchId/milestoneId）、step=choose（candidates[]，请让用户选择，不要猜）"
            "或 step=notFound。传入 task_id/task_number 时直接定位，不要用 ordinal 改选其他批次。"
        ),
        args_model=ResolveTaskBatchArgs,
        readonly=True,
        subset="batch_compare",
    ),
    ToolSpec(
        name="get_batch_performance",
        summary="查询运行批次任务信息与脚本级性能指标",
        description=(
            "查询非归档运行批次的任务信息与脚本级性能指标（成功率、样本数、错误率、平均/P90/P95/P99、TPS）。"
            "用于批次对比和定位脚本级性能差异；task_id 必须来自 resolve_task_batch 或用户提供的真实 ID。"
            "\n不要用于：事务明细（从本工具 scripts[] 取 scriptEntryId 后改用 get_batch_script_transactions）；"
            "归档批次（archived=true 时不要直接调用，当前未接入归档性能工具，应如实说明）。"
            "\n返回 taskId/taskNumber/taskName/status/beginTime/endTime/summary/scripts[]，"
            "每个脚本含 scriptEntryId/scriptName/scriptDescription/status/performance/representative/baseline。"
        ),
        args_model=GetBatchPerformanceArgs,
        readonly=True,
        subset="batch_compare",
    ),
    ToolSpec(
        name="get_batch_script_transactions",
        summary="查询单脚本事务明细，默认不展开子请求",
        description=(
            "查询运行批次中单个脚本分录的事务明细（avg/min/max/P90/P95/P99/TPS/错误率/状态等）。"
            "用于在脚本级指标基础上定位到具体慢事务或失败事务。"
            "调用前必须先通过 get_batch_performance 的 scripts[] 唯一匹配脚本并取得 scriptEntryId，"
            "多候选时让用户选择，不能用脚本名称猜测。"
            "\n不要用于：查询整批脚本汇总（用 get_batch_performance）。"
            "\ninclude_subrequests 只有用户明确要求子请求时才设为 true。"
            "返回 taskId/scriptEntryId/includeSubrequests/transactions[]。"
        ),
        args_model=GetBatchScriptTransactionsArgs,
        readonly=True,
        subset="batch_compare",
    ),
    ToolSpec(
        name="list_latest_scenario_tasks",
        summary="查询每个场景最新一次批次结果概览",
        description=(
            "查询每个测试场景最新一次批次任务的结果概览（场景名、任务名、脚本成功率、事务通过率、状态、日期）。"
            "用于回答“各场景最近跑得怎么样”“最新结果日报”等总览问题。"
            "\n不要用于：单批次性能指标或脚本级对比（定位 taskId 后用 get_batch_performance）。"
            "\n返回的是摘要，不含脚本性能；需要下钻时使用真实 taskId，"
            "archived=true 时先调用 resolve_task_batch(task_id=taskId) 再判断是否可继续。"
        ),
        args_model=ListLatestScenarioTasksArgs,
        readonly=True,
        subset="daily_report",
    ),
    ToolSpec(
        name="list_scenario_bugs",
        summary="查询场景 Bug 清单（最近 30 天不达标脚本及其历史 Bug）",
        description=(
            "查询场景的 Bug 清单，取数规则与平台「任务总览-Bug清单」一致（最近 30 天）。"
            "用户没指定场景时不要传参数，工具返回 step=scenarios 与可选场景列表，"
            "请展示给用户选择；用户选择全部时再传 all_scenarios=true。"
            "\n不要用于：性能指标查询（用 get_batch_performance）；不要编造不存在的下钻工具。"
            "\n返回 step=scenarios 或 step=bugs；bugs 模式下 results[] 含每个场景的 taskName、"
            "不达标 scripts[] 及其 bugs[]，失败场景放在 notFound[] 和 ambiguous[]。"
        ),
        args_model=ListScenarioBugsArgs,
        readonly=True,
        subset="daily_report",
    ),
    ToolSpec(
        name="memory_search",
        summary="按关键词查长期记忆里的条目（按需查，不含每轮自动注入的偏好）",
        description=(
            "在长期记忆里按关键词查条目。每轮已经自动注入了「必须遵守的偏好」和少量命中条目，"
            "所以只在「你怀疑以前记过某件事、但它不在当前上下文里」时才调它。"
            "\n返回命中的条目（类型、来源、日期）。"
            "\n不要用于：查询平台批次或性能数据（用批次相关工具）；"
            "不要用「没命中」去断言用户没说过——没命中只说明关键词没对上。"
        ),
        args_model=MemorySearchArgs,
        readonly=True,
        subset="memory",
    ),
    ToolSpec(
        name="memory_write",
        summary="显式记住一条跨会话的信息（过四道闸）",
        description=(
            "显式记住一条跨会话的信息。只在两种情况下用："
            "① 用户明确要求记住（「记住」「以后都这样」）；"
            "② 用户说出一条长期有效的口径、单位、格式、边界、决定或没做完的事。"
            "\n不要用于：你自己推断出来的东西；能随时用工具重查的数字（写进记忆只会过期）；"
            "一次性的任务上下文。写得越多，召回噪声越大。"
            "\n来源由系统填写，不要传。写入会过四道闸，被拦时返回原因。"
        ),
        args_model=MemoryWriteArgs,
        readonly=False,
        subset="memory",
    ),
    ToolSpec(
        name="session_search",
        summary="跨会话检索历史消息原文片段",
        description=(
            "在过去所有会话的历史消息里按词查找（含用户原话、助手回答、工具返回原文）。"
            "用于「上次那轮我们是怎么算的」「之前查过的那个批次」这类需要翻旧账的问题。"
            "\n和 memory_search 的分工：memory 是策展过的结论（几条、很小、每轮注入一部分）；"
            "session 是原始历史（全量、不进上下文、按需翻）。想找「当时到底怎么说的」用它。"
            "\n不要用于：查询平台当前数据（用批次相关工具）；"
            "没命中不等于没讨论过——换个说法再试，不要据此断言。"
        ),
        args_model=SessionSearchArgs,
        readonly=True,
        subset="memory",
    ),
    ToolSpec(
        name="recall_result",
        summary="按句柄取回被外置的工具原文",
        description=(
            "按句柄取回被外置的工具原文。上下文里形如「[已外置 r007] …」的行只保留了内容开头，"
            "需要完整内容时用它取回。"
            "\n一次取一条；取回的内容会重新占用上下文，用不到的不要取。"
            "\n不要用于：还没有被外置的工具结果——它们本来就完整地在上下文里。"
        ),
        args_model=RecallResultArgs,
        readonly=True,
        subset="context",
    ),
    ToolSpec(
        name="web_search",
        summary="联网搜索公开网页（DeepSeek Search），返回标题/URL/摘要（按次计费）",
        description=(
            "联网搜索公开网页，返回标题、URL、站点、发布日期、相关性分数与摘要。"
            "用于必须靠外部实时信息才能回答的问题：最新新闻与动态、"
            "平台语料之外的公开资料、需要给出来源链接的事实。"
            "\n不要用于："
            "① 性能测试平台内的批次、脚本指标、事务明细、Bug → 用批次相关工具；"
            "② 通用常识或纯推理计算（不需要检索）；"
            "③ 凭记忆能答的历史事实。"
            "\n检索词写「实体 + 属性」的关键词（如「OpenAI 最新模型」），不要传整句；"
            "要限定时间用搜索语法 after:YYYY-MM-DD（如取近 24 小时新闻就加昨天的日期）。"
            "\n返回的编号 [1][2]… 即引用编号：按编号标注，末尾列出所用 URL 与日期。"
        ),
        args_model=WebSearchArgs,
        readonly=True,
        subset="web",
    ),
    ToolSpec(
        name="run_subagent",
        summary="把独立子任务交给隔离上下文的子代理，只回传最终结论",
        description=(
            "把一条独立的子任务交给子代理：子代理在隔离的上下文里自己跑一轮「思考→调工具→汇总」，"
            "只把最终结论返回给你，它的中间过程不会占用你的上下文。"
            "\n用于："
            "① 多对象横向对比（多个批次/场景/脚本分别查数据再对比）；"
            "② 需要多轮 web_search 才能完成的调研；"
            "③ 一个提问包含 2 个以上独立子问题；"
            "④ 单个子任务会返回大量原始数据、把主上下文撑得很大。"
            "\n不要用于："
            "① 单批次/单场景的简单查询、一次工具调用就能答的问题（自己调工具更快）；"
            "② 闲聊或不需要工具的问题；"
            "③ 需要向用户反问、让用户做选择的步骤——子代理看不到用户，无法与用户交互。"
            "\n用法：task 写清目标、对象（批次/场景名或 ID、检索主题）和期望输出，只写一个对象/子问题；"
            "多个对象对比时每个对象单独调用一次 run_subagent，不要把多个对象塞进同一个 task。"
            "tools 可选，只给子代理开放需要的工具（如 [\"web_search\"]），省略则开放全部只读工具。"
            "子代理不能再次调用 run_subagent。"
            "\n返回【子代理·完成】+ 子代理的最终结论；把它当作工具证据使用并核对后汇总，"
            "不要编造子代理没有给出的数字或链接。"
        ),
        args_model=RunSubagentArgs,
        readonly=True,
        subset="subagent",
    ),
]

CATALOG: dict[str, ToolSpec] = {spec.name: spec for spec in _TOOL_SPECS}

SUBSETS: dict[str, tuple[str, ...]] = {
    "batch_compare": (
        "resolve_task_batch",
        "get_batch_performance",
        "get_batch_script_transactions",
    ),
    "daily_report": (
        "list_latest_scenario_tasks",
        "list_scenario_bugs",
    ),
    "memory": (
        "memory_search",
        "memory_write",
        "session_search",
    ),
    "context": ("recall_result",),
    "web": ("web_search",),
    "subagent": ("run_subagent",),
}


def get_spec(tool_name: str) -> ToolSpec | None:
    return CATALOG.get(tool_name)


def all_specs() -> list[ToolSpec]:
    return list(_TOOL_SPECS)


def select_specs(names: Iterable[str] | None = None) -> list[ToolSpec]:
    """按给定工具名筛选，保持目录顺序；未给 names 时返回全部工具。"""
    if names is None:
        return all_specs()
    wanted = set(names)
    return [spec for spec in _TOOL_SPECS if spec.name in wanted]


def openai_tools(names: Iterable[str] | None = None) -> list[dict[str, Any]]:
    return [spec.openai_schema() for spec in select_specs(names)]


def source_tools() -> list[dict[str, Any]]:
    """给 /api/sources 用的精简工具清单。"""
    return [spec.source_meta() for spec in _TOOL_SPECS]
