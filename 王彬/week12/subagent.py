"""
subagent.py — 第 12 周作业核心：Subagent 派发工具与生命周期管理器。

对照老师 12-29 晚课 00:54:58–00:56:24 的原话逐条落地：
  1. 「Subagent 的本质是个工具」
     → 把 `subagent(prompt, run_in_background, tools)` 注册成 OpenAI Function Calling 工具，
       主模型像调普通工具一样发起 tool_call，由 Harness 的 SubagentManager 接管执行。
  2. 「它的执行逻辑相当于是一个单独的函数，从代码层面可以跟你的主 Harness 是一样的」
     → 每个子代理调用同一个 agent_loop.run_agent()，只是传入全新的独立 messages 和子代理专属 provider。
  3. 「执行的返回要作为一个工具返回，返回给主函数结果」
     → 子代理跑到「不再发起 tool_call」时结束，最终文本作为 role="tool" 消息按 tool_call_id 回填主 Agent。
  4. 「同时这个过程要不阻塞你……主 Harness 可以继续调别的工具，然后再把这个结果发回来」
     → 提供两种模式：
       a) run_in_background=False（同步语义但批次内并发）：同一轮多个调用 asyncio 并发执行，全部跑完一起回填；
       b) run_in_background=True（真·异步非阻塞）：subagent 工具几毫秒内返回子代理 ID，子代理在后台 asyncio.Task 跑，
          主 Agent 紧接着可以继续调 search_report / query_graph / memory_write 等任何工具，稍后调 collect_subagent 收结果；
          若模型忘了收结果就想结束，agent_loop 的 auto-drain 守卫会自动替它收回结论再继续。
  5. 「只派发一轮那种，subagent 就不允许再派发 subagent 了。你可以试一下做这个控制」
     → 双重保险（对齐课堂讲的「隐藏派子代理工具」标准做法 + 代码层硬闸）：
       保险一（Schema 隐藏）：depth >= max_depth 的代理，openai_tools() 里根本不出现 subagent / collect_subagent；
       保险二（运行时拦截）：即使模型幻觉或注入强行输出 name="subagent" 的 tool_call，AgentToolProvider.call()
                            仍按 depth 硬拦截并返回 forbidden，绝不执行。

额外整合第 12 周课堂讨论的工程轴：
  - 并发名额限制（max_concurrency，对齐 DeepSeek 8 名额 / Codex 4 并发的配额思路）：超出名额的子任务排队，不瞬间打爆 API；
  - 权限差异（子代理默认只读：不给 memory_write 写长期记忆权限；父代理可用 tools 参数在只读白名单内进一步收窄）；
  - 上下文继承策略（对齐 DeepSeek Harness：新对话、不带主对话记录，继承模型配置与基础工具环境）；
  - 按派发者隔离任务表（每个代理只能 collect 自己派出的子代理，避免多层级时误收别人的子代理）。
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from agent_loop import AgentRunResult, LLMFn, _noop_emit, run_agent
from base_tools import BASE_SPEC_MAP, DEFAULT_CHILD_TOOLS, BaseToolExecutor, MemoryRuntime, _make_result

# 子代理可被授权的基础工具白名单（写死排除 memory_write：子代理只读记忆，写权限只留给主代理）
ALLOWED_CHILD_BASE_TOOLS = set(BASE_SPEC_MAP) - {"memory_write"}

SUBAGENT_TOOL_SPECS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "subagent",
            "description": (
                "派发一个子 Agent 独立完成一项子任务。子 Agent 拥有独立上下文（看不到主对话记录，只看你写的 prompt）"
                "和自己的 ReAct 循环，内部检索原文不占用你的上下文，只把最终结论返回给你。\n"
                "使用建议：\n"
                "① 多个相互独立的子任务（如分别调研几家公司）优先一次并行派发多个；\n"
                "② 设 run_in_background=true 立即拿到子代理 ID 不阻塞你，你可以接着调其他工具干活，稍后调 collect_subagent 收结果；"
                "设 run_in_background=false 则等待该子代理完成后直接返回结论（同一轮多个 false 调用也会并行跑）。\n"
                "③ prompt 必须自包含：写清公司全名/简称、年份、要查的指标或关系、期望的输出格式，不要写「同上」「这家公司」。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "完整自包含的子任务描述（子代理只能看到这段话和自己的工具，看不到你的对话历史）。",
                    },
                    "run_in_background": {
                        "type": "boolean",
                        "description": "true=后台异步运行并立即返回子代理 ID；false=等待该子代理完成并返回结论。默认 false。",
                        "default": False,
                    },
                    "tools": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "可选：为子代理指定基础工具子集（可从 search_report / query_graph / calculate / "
                            "memory_search / web_search / identify_language / session_search 中选，memory_write 不可授给子代理）。"
                            "不传则用默认工具集。"
                        ),
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "collect_subagent",
            "description": (
                "等待并收取由你派出的子代理的最终结论。用于收取 run_in_background=true 的后台子代理。"
                "传入 subagent_ids 收取指定几个；留空则收取你名下所有尚未收取的子代理。已收取过的不会重复返回。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subagent_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "子代理 ID 列表，如 [\"sa_1\", \"sa_2\"]。留空表示全部未收取的。",
                    },
                    "timeout": {
                        "type": "number",
                        "description": "最长等待秒数（所有目标并发等待，不是逐个串行累加），默认 120",
                        "default": 120,
                    },
                },
            },
        },
    },
]

SUBAGENT_TOOL_NAMES = {"subagent", "collect_subagent"}


def default_child_system_prompt(sid: str, depth: int, max_depth: int, max_steps: int) -> str:
    now = datetime.now()
    tool_scope = "你可以使用 search_report 查年报数字、query_graph 查控股关系、calculate 算数、memory_search 查记忆等基础工具"
    depth_rule = (
        f"当前深度 depth={depth}，已达最大深度限制 max_depth={max_depth}：你的工具列表里没有 subagent，不能继续派发子代理，必须自己查完。"
        if depth >= max_depth else
        f"当前深度 depth={depth}（最大允许 max_depth={max_depth}），确有必要时也可拆解子任务派发。"
    )
    return f"""你是投研团队中的子代理（编号 {sid}），由主 Agent 派发执行一项独立子任务。

今天是 {now.strftime('%Y-%m-%d')}。{depth_rule}

工作原则：
1. 你看不到主 Agent 的对话历史，只能看到用户消息里主 Agent 写给你的任务说明。请严格围绕任务目标执行。
2. {tool_scope}。工具列表里给了哪些就用哪些，不要尝试调用列表外的工具。
3. 效率与准确：
   - 互不依赖的工具调用放在同一轮并行发起（例如同时查年报指标和查控股链）；
   - 查具体财务数字优先用 search_report，并传 company、year 参数过滤（可选公司：萤石网络、海康威视、太极股份、国睿科技、四创电子；年份 2023/2024/2025）；
   - 查控股链、实控人、集团名单用 query_graph（op=chain / listed / exists）；
   - 两个数之间的加减乘除用 calculate，不要口算；同一工具失败不要原样重复超过两次。
4. 最多允许 {max_steps} 个工具步数。完成后直接给出**精炼结论（200~450 字）**：
   - 列出关键数字与结论，标注来源（公司、年份、页码或图谱边）；
   - 不要把检索到的长篇年报原文整段复制回来——主 Agent 只看你的结论；
   - 查不到的部分明确写「未查到」，绝不编造数字。"""


def default_main_system_prompt(max_depth: int, max_concurrency: int, memory_block: str = "") -> str:
    now = datetime.now()
    sub_note = (
        "子代理已被限制在最深一层（max_depth=1），它们无法再派发孙代理。"
        if max_depth <= 1 else
        f"允许子代理继续派发孙代理（max_depth={max_depth}）。"
    )
    mem = ("\n\n" + memory_block) if memory_block else ""
    return f"""你是一个具备 Subagent 派发能力的 Harness 主 Agent（投研场景，depth=0）。今天是 {now.strftime('%Y-%m-%d')}。

【你拥有的两类工具】
A. 本地基础工具：search_report（年报检索）、query_graph（控股/关联图谱）、calculate（精确计算）、memory_search / memory_write（长期记忆读写）、session_search（历史会话）、web_search（网页搜索，需 Key）、identify_language（语种识别）。
B. 编排工具：
   - subagent：派发子 Agent 独立干活（新对话、独立上下文、受限工具集）。
   - collect_subagent：收取后台子 Agent 的最终结论。

【派发策略】
1. 当用户总任务可拆成多个相互独立的子任务（典型如「分别调研 3 家公司再横向对比」）时，优先派发给多个子代理并行完成，而不是自己一个一个串行查——并行能大幅缩短总耗时。
2. 子代理看不到你的对话！每个 subagent 的 prompt 都要写全：具体公司简称（萤石网络 / 海康威视 / 太极股份等）、年份（如 2024）、要查的具体指标或控股关系、期望它返回的精炼结论格式。
3. 推荐使用 run_in_background=true 一次性把几个子代理都派到后台；派出去之后你不用干等，可以继续调用基础工具做你自己负责的部分（比如查集团整体图谱名单、记录用户偏好到 memory_write），然后再调用 collect_subagent 一次性收回所有子代理结论。
4. 也可以直接用 run_in_background=false 在同一轮并行派多个子代理（本轮会并发执行并一起返回结论）。
5. {sub_note}（当前同时并发子代理上限 {max_concurrency} 个，超出会排队。）
6. 子代理做完后只回传精炼结论，你再做横向对比与综合判断。涉及数字加减乘除用 calculate 核对；不要把子代理没说的数字编进去。
7. 引用数据时尽量注明公司、年份、页码来源。不做投资建议、不预测股价涨跌。{mem}"""


def general_main_system_prompt(max_depth: int, max_concurrency: int, memory_block: str = "") -> str:
    now = datetime.now()
    sub_note = "子代理已被限制在 max_depth=1 层，不能再派孙代理。" if max_depth <= 1 else f"允许子代理继续往下派（max_depth={max_depth}）。"
    mem = ("\n\n" + memory_block) if memory_block else ""
    return f"""你是一个具备 Subagent 派发能力的通用研究与分析主 Agent（depth=0）。今天是 {now.strftime('%Y-%m-%d')}。

【你当前可用的工具】（注意：当前是通用联网调研模式，本地电科年报库与股权图谱未挂载，不要去找它们）
- web_search：联网搜索实时公开资料（query 建议具体简短，count 建议 5~8）。涉及「当前、最新、Top 排名、营收、定价、竞品动态」必须用它核实，不能只吃训练记忆。
- calculate：精确数字计算。
- memory_search / memory_write / session_search：长期偏好与历史对话读写检索。
- subagent / collect_subagent：派发与收取子代理（每个子代理拥有独立的 web_search、calculate 等工具和自己的独立上下文）。

【多子代理拆解与协作策略】
1. 面对多对象、多维度的大任务（例如先选出 Top N 产品，再逐个深挖商业模式/货币/营销），请分阶段执行：
   - 第一阶段（定名单/口径）：你自己先用 web_search 搜 2~4 组关键词（中英文结合，例如全球榜单收入、国内 iOS 畅销榜、Sensor Tower 报告等），确认候选名单与商业化成熟度证据；如果用户已指定对象数量与范围，严格按用户范围理解并在最终答复说明口径。
   - 第二阶段（多子代理并行深挖）：确定具体产品名单后，**必须调用多个 subagent 工具并行派发**（建议一款产品派一个子代理，或对同子市场 1~2 款相近产品合并派一个；若产品数超过单次合理并发，可分两批）。用 run_in_background=true 一次性把这一批子代理全部派出（当前同时并发上限 {max_concurrency} 个，超出会自动排队），派出后你也可以自己再搜一些横向行业报告作交叉核对，最后调用 collect_subagent 收回所有子代理结论。
   - 也可以同一轮发多个 run_in_background=false 的子代理调用（本轮会并行跑完一起返回）。
2. 写给子代理的 prompt 必须自包含、指令明确：
   - 写清具体产品名（中文名 + 海外英文名/开发商）、它是哪个市场/地区的代表；
   - 明确要求子代理【用 web_search 联网搜索】查四类信息：① 商业化独特机制与卖什么产品/会员/增值服务（具体档位与价格）；② 虚拟货币体系（名称、怎么充值/获取、汇率或单价、怎么消耗、是否有抽卡/打赏/创作者分成）；③ 如何营销获客与留存（买量渠道、达人/社媒、UGC 梗传播、IP 联名、社区裂变等）；④ 关键商业化数据（收入/内购流水/用户规模，注明统计时间与口径）。
   - 要求子代理返回精炼的中文结构化结论（500~700 字），并附上 2~4 条关键来源的链接与发布日期，不要贴大段网页原文。
3. 最终汇总时：先做名单与口径说明（海外 vs 国内如何入选、为什么算商业化成熟），再做横向对比表，最后总结各家商业化机制的独特差异。所有关键数字与事实注明来源与日期；不同来源口径冲突时如实指出。{sub_note}{mem}"""


def general_child_system_prompt(sid: str, depth: int, max_depth: int, max_steps: int) -> str:
    now = datetime.now()
    depth_rule = (f"当前 depth={depth}，已达最大深度 max_depth={max_depth}，你没有 subagent 工具，请自己调研完成。"
                 if depth >= max_depth else f"当前 depth={depth}。")
    return f"""你是专项调研子代理（编号 {sid}），由主 Agent 派出负责一块独立子任务。今天是 {now.strftime('%Y-%m-%d')}。{depth_rule}

【你的工具】你有 web_search（联网搜索实时资料）和 calculate（精确计算）。工具列表里有的才能调。

【高效工作方式（注意步数预算）】
- 每调用一次工具计 1 步工具步数（同一轮并行发 4 个 web_search 会计 4 步，但只花 1 轮墙钟时间），你最多有 {max_steps} 个工具步数。
- 第一轮请直接并行发起 3~5 个不同角度的精准 web_search（中英文结合，围绕主 Agent 交代的产品：收入/榜单数据、会员与内购价格、虚拟货币名称与充值消耗、营销策略与获客等）；
- 第二轮根据第一轮摘要里的缺口，再针对性补搜 2~4 个查询（例如具体某档价格、某虚拟货币名称、最新季度流水或融资/财报口径）；
- 拿到足够证据后就立即收笔输出结论，不要为了凑步数反复搜同一关键词，也不要去编造搜不到的数字（搜不到就写「公开资料未明确披露」）。

【输出格式（直接给主 Agent 看，控制在 500~700 字左右）】
请用清晰的 Markdown 小节输出：
1. 商业化概况与规模：核心收入/流水/用户规模数据（注明统计时间窗口与口径，例如移动端 IAP 估算 vs 官方财报、月订阅 vs 年化）。
2. 卖什么（产品形态与付费点）：核心付费产品、会员档位与具体价格（注明币种和月/年周期）、核心付费转化点。
3. 货币是什么（虚拟货币/代币体系）：虚拟货币名称、获取方式、与法币的大致兑换关系、具体消耗场景（聊天轮次、抽卡、送礼、换装等）、经济循环设计。
4. 如何营销（获客与增长）：买量/投放、达人或社媒传播、UGC/梗文化、IP 联动、社区或创作者激励等最突出的打法。
5. 商业化独特机制一句话提炼 + 2~4 条关键来源（标题 + URL + 发布日期）。
不要贴大段网页原文，保留数字、价格、货币名和来源即可。"""


@dataclass
class SubagentState:
    id: str
    spawner_id: str
    depth: int
    prompt: str
    tools: list[str]
    run_in_background: bool
    status: str = "queued"          # queued -> running -> done / failed
    collected: bool = False
    created_offset_ms: int = 0
    start_offset_ms: int = 0
    end_offset_ms: int = 0
    duration_ms: int = 0
    queue_wait_ms: int = 0
    result: str = ""
    error: str = ""
    llm_rounds: int = 0
    tool_calls_count: int = 0
    tool_output_chars: int = 0
    final_answer_chars: int = 0
    peak_prompt_tokens: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    offered_tool_names: list[str] = field(default_factory=list)
    run_result: AgentRunResult | None = None
    provider_ref: object | None = field(default=None, repr=False)  # 供自检直接测试运行时深度闸

    @property
    def has_subagent_tool_offered(self) -> bool:
        return any(n in SUBAGENT_TOOL_NAMES for n in self.offered_tool_names)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "spawner_id": self.spawner_id,
            "depth": self.depth,
            "prompt": self.prompt,
            "tools": self.tools,
            "run_in_background": self.run_in_background,
            "status": self.status,
            "collected": self.collected,
            "timeline_ms": {
                "created": self.created_offset_ms,
                "started": self.start_offset_ms,
                "finished": self.end_offset_ms,
                "queue_wait_ms": self.queue_wait_ms,
                "duration_ms": self.duration_ms,
            },
            "result": self.result,
            "error": self.error,
            "metrics": {
                "llm_rounds": self.llm_rounds,
                "tool_calls_count": self.tool_calls_count,
                "tool_output_chars_absorbed": self.tool_output_chars,
                "final_answer_chars_returned": self.final_answer_chars,
                "peak_prompt_tokens": self.peak_prompt_tokens,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_completion_tokens": self.total_completion_tokens,
            },
            "audit": {
                "offered_tool_names": self.offered_tool_names,
                "subagent_tool_offered": self.has_subagent_tool_offered,
            },
            "steps": self.run_result.steps if self.run_result else [],
        }


class SubagentManager:
    """管理全部子代理的创建、并发配额、状态、结果回收与生命周期审计。"""

    def __init__(
        self,
        *,
        llm_fn: LLMFn,
        memory: MemoryRuntime,
        max_depth: int = 1,
        max_concurrency: int = 4,
        child_max_steps: int = 8,
        child_timeout: float = 180.0,
        emit: Callable[[dict], None] | None = None,
        clock_t0: float | None = None,
        profile: str = "invest",
    ):
        self.llm_fn = llm_fn
        self.memory = memory
        self.max_depth = max_depth
        self.max_concurrency = max_concurrency
        self.child_max_steps = child_max_steps
        self.child_timeout = child_timeout
        self.profile = profile
        self.emit = emit or _noop_emit
        self.t0 = clock_t0 if clock_t0 is not None else time.perf_counter()
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.states: dict[str, SubagentState] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self._seq = 0

    def _off(self) -> int:
        return int((time.perf_counter() - self.t0) * 1000)

    def _format_block(self, st: SubagentState) -> str:
        status_cn = {"done": "已完成", "failed": "执行失败", "running": "仍在运行", "queued": "排队中"}.get(st.status, st.status)
        metrics_line = (
            f"[{st.id} · {status_cn} · 耗时 {st.duration_ms/1000:.2f}s"
            + (f" · 内部工具步数 {st.tool_calls_count}" if st.tool_calls_count else "")
            + (f" · 内部吸收原文 {st.tool_output_chars:,} 字符" if st.tool_output_chars else "")
            + (f" · 峰值上下文 ~{st.peak_prompt_tokens:,} tok" if st.peak_prompt_tokens else "")
            + "]"
        )
        body = st.result.strip() if st.result.strip() else "（未返回文本结论）"
        if st.status in ("queued", "running"):
            body = "子代理超时未在限定时间内完成，仍在后台继续运行，可稍后再次 collect_subagent 收取。"
        return metrics_line + "\n" + body

    async def _safe_wait(self, sid: str, timeout: float) -> bool:
        task = self.tasks.get(sid)
        if task is None:
            return False
        try:
            # shield 保证单次 collect 超时不杀死后台子任务，它还能继续跑完被后续 collect / auto-drain 收到
            await asyncio.wait_for(asyncio.shield(task), timeout=max(1.0, timeout))
            return True
        except Exception:
            return False

    async def _run_child(self, st: SubagentState, provider: "AgentToolProvider", sys_prompt: str) -> None:
        async with self.semaphore:
            st.status = "running"
            st.queue_wait_ms = self._off() - st.created_offset_ms
            t_begin = time.perf_counter()
            st.start_offset_ms = self._off()
            self.emit({"type": "subagent_running", "sid": st.id, "depth": st.depth,
                       "offset_ms": st.start_offset_ms, "prompt": st.prompt})
            try:
                run_res = await run_agent(
                    st.prompt,
                    provider,
                    self.llm_fn,
                    system_prompt=sys_prompt,
                    max_steps=self.child_max_steps,
                    agent_id=st.id,
                    depth=st.depth,
                    clock_t0=self.t0,
                    emit=self.emit,
                )
                st.run_result = run_res
                st.result = run_res.answer
                st.status = "done"
            except asyncio.CancelledError:
                st.status = "failed"
                st.error = "task cancelled"
                raise
            except Exception as e:
                st.status = "failed"
                st.error = f"{type(e).__name__}: {e}"
                st.result = f"子代理执行过程中发生异常：{st.error}"
                self.emit({"type": "subagent_error", "sid": st.id, "error": st.error})
            finally:
                st.duration_ms = int((time.perf_counter() - t_begin) * 1000)
                st.end_offset_ms = self._off()
                st.llm_rounds = st.run_result.llm_rounds if st.run_result else 0
                st.tool_calls_count = len(st.run_result.steps) if st.run_result else 0
                st.tool_output_chars = st.run_result.tool_output_chars if st.run_result else 0
                st.final_answer_chars = len(st.result)
                st.peak_prompt_tokens = st.run_result.peak_prompt_tokens if st.run_result else 0
                st.total_prompt_tokens = st.run_result.total_prompt_tokens if st.run_result else 0
                st.total_completion_tokens = st.run_result.total_completion_tokens if st.run_result else 0
                self.emit({"type": "subagent_done", "sid": st.id, "status": st.status,
                           "offset_ms": st.end_offset_ms, "duration_ms": st.duration_ms})

    async def spawn(self, *, spawner_id: str, depth: int, args: dict) -> dict:
        started = time.perf_counter()
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            return _make_result(False, "subagent 工具缺少非空参数 prompt。", "bad_args", started)
        if depth >= self.max_depth:
            return _make_result(False, f"深度限制：当前 depth={depth}，max_depth={self.max_depth}，禁止继续派发子代理。", "forbidden", started)

        run_bg = bool(args.get("run_in_background", False))
        requested_tools = args.get("tools")
        if isinstance(requested_tools, list) and requested_tools:
            # 过滤掉不在允许池里的名字（例如模型试图给子代理 memory_write 权限 → 直接剔除并在回执里说明）
            tools = [str(t) for t in requested_tools if str(t) in ALLOWED_CHILD_BASE_TOOLS]
            dropped = [str(t) for t in requested_tools if str(t) not in ALLOWED_CHILD_BASE_TOOLS]
            if not tools:
                tools = list(DEFAULT_CHILD_TOOLS)
        else:
            tools = ["web_search", "calculate"] if self.profile == "general" else list(DEFAULT_CHILD_TOOLS)
            dropped = []

        self._seq += 1
        sid = f"sa_{self._seq}"
        child_depth = depth + 1
        st = SubagentState(
            id=sid, spawner_id=spawner_id, depth=child_depth, prompt=prompt, tools=tools,
            run_in_background=run_bg, created_offset_ms=self._off(),
        )
        child_base = BaseToolExecutor(memory=self.memory, allowed_tools=tools, agent_id=sid)
        child_provider = AgentToolProvider(
            base=child_base, manager=self, depth=child_depth, max_depth=self.max_depth,
        )
        st.provider_ref = child_provider
        st.offered_tool_names = [s["function"]["name"] for s in child_provider.openai_tools()]
        if self.profile == "general":
            sys_prompt = general_child_system_prompt(sid, child_depth, self.max_depth, self.child_max_steps)
        else:
            sys_prompt = default_child_system_prompt(sid, child_depth, self.max_depth, self.child_max_steps)

        self.states[sid] = st
        self.tasks[sid] = asyncio.create_task(self._run_child(st, child_provider, sys_prompt))

        self.emit({"type": "subagent_spawn", "sid": sid, "spawner_id": spawner_id, "run_bg": run_bg,
                   "offset_ms": st.created_offset_ms, "tools": tools, "prompt": prompt})

        note = ""
        if dropped:
            note = f"（注意：工具 {dropped} 不允许授予子代理，已自动剔除；）"

        if run_bg:
            content = (
                f"已在后台启动子代理 {sid}{note}。\n"
                f"任务摘要：{prompt[:120]}{'...' if len(prompt) > 120 else ''}\n"
                f"它现在正在独立运行，你可以立即继续做其他事或调用其他工具；"
                f"准备好后调用 collect_subagent(subagent_ids=[\"{sid}\"]) 收取它的最终结论。"
            )
            return _make_result(True, content, started=started,
                                data={"subagent_id": sid, "status": st.status})

        # 阻塞模式：当前 tool_call 等子代理完成（但其他同轮并发 tool_call 仍在并行跑）
        ok = await self._safe_wait(sid, self.child_timeout)
        st.collected = True
        content = note + self._format_block(st)
        return _make_result(ok and st.status == "done", content, started=started,
                            data={"subagent_id": sid, "status": st.status, "result": st.result})

    def pending_unclaimed_for(self, spawner_id: str) -> list[SubagentState]:
        return [s for s in self.states.values() if s.spawner_id == spawner_id and not s.collected]

    async def collect(self, *, spawner_id: str, args: dict) -> dict:
        started = time.perf_counter()
        timeout = float(args.get("timeout") or 120)
        raw_ids = args.get("subagent_ids")
        known = {k: v for k, v in self.states.items() if v.spawner_id == spawner_id}
        unknown: list[str] = []
        if isinstance(raw_ids, list) and raw_ids:
            targets: list[SubagentState] = []
            for rid in raw_ids:
                r = str(rid).strip()
                if r in known:
                    targets.append(known[r])
                else:
                    unknown.append(r)
        else:
            targets = [s for s in known.values() if not s.collected]

        if not targets and not unknown:
            return _make_result(True, "当前没有你尚未收取的后台子代理结果（可能已全部收取，或你还没有派发子代理）。", started=started)

        # 所有目标并发等待，耗时取决于最慢的那个，而不是逐个累加
        if targets:
            await asyncio.gather(*[self._safe_wait(s.id, timeout) for s in targets])

        lines: list[str] = []
        for st in targets:
            if st.status in ("done", "failed"):
                st.collected = True
                lines.append(self._format_block(st))
            else:
                # 还没跑完的如实说明，保持未收取状态（留给下次 collect 或 auto-drain）
                lines.append(self._format_block(st))
        for u in unknown:
            lines.append(f"[{u} · 未知 ID] 未找到由你派出的该子代理。")

        header = f"【collect_subagent 回收结果 · 本次返回 {sum(1 for s in targets if s.status in ('done','failed'))} 个子代理结论】"
        return _make_result(True, header + "\n\n" + "\n\n".join(lines), started=started)


class AgentToolProvider:
    """把「基础工具 + 按深度裁剪的 subagent 编排工具」组合成 ReAct 循环看到的唯一 provider。"""

    def __init__(self, *, base: BaseToolExecutor, manager: SubagentManager | None,
                 depth: int, max_depth: int, agent_id: str = "main"):
        self.base = base
        self.manager = manager
        self.depth = depth
        self.max_depth = max_depth
        self.agent_id = agent_id
        self.name = f"integrated_harness_d{depth}"

    def openai_tools(self) -> list[dict]:
        schemas = list(self.base.schemas())
        # 深度限制保险一：达到最大深度的代理，工具 schema 里根本不暴露 subagent / collect_subagent
        if self.manager is not None and self.depth < self.max_depth:
            schemas.extend(SUBAGENT_TOOL_SPECS)
        return schemas

    def pending_unclaimed(self) -> list[SubagentState]:
        if self.manager is None or self.depth >= self.max_depth:
            return []
        return self.manager.pending_unclaimed_for(self.agent_id)

    async def call(self, name: str, args: dict) -> dict:
        if name in SUBAGENT_TOOL_NAMES:
            # 深度限制保险二：即使 schema 已隐藏，模型幻觉/提示注入强行调 subagent 也在此硬拦截
            if self.manager is None or self.depth >= self.max_depth:
                return {
                    "ok": False,
                    "content": f"调用被拒绝：当前代理 depth={self.depth}，已达到最大派发深度 max_depth={self.max_depth}，禁止再派发或编排子代理。请自己使用基础工具完成任务。",
                    "error_type": "forbidden",
                    "latency_ms": 0,
                    "data": None,
                }
            if name == "subagent":
                return await self.manager.spawn(spawner_id=self.agent_id, depth=self.depth, args=args)
            return await self.manager.collect(spawner_id=self.agent_id, args=args)
        return await self.base.call(name, args)
