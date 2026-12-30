"""Agent 核心：只做编排，不含任何业务知识。

职责只有四件事：
    1. 组装依赖（工具后端 + 大模型），把工具 schema 绑给模型
    2. 取统一上下文（ContextManager 组装的 system prompt）塞进 messages
    3. 跑循环：模型 → 工具 → 模型，直到无 tool_calls 或达到 max_steps
    4. 记轨迹

业务内容（prompt 正文、工具清单、领域规则）一律不在本文件：
    - 系统提示词正文在 context/prompts/<agent_id>.md
    - 技能清单与可用性判断在 context/manager.py
    - 长期记忆的读写与召回在 memory/（每轮由 ContextManager 强制装配，不靠模型自觉）
    - 工具可见性由 tools/schemas.json 的 agents 矩阵决定
通用能力（时间槽位、信封解析、溯源闸门、步数耗尽回答）在 harness/common/ 下。

ToolBackend（工具后端抽象）封装三种传输：
    FunctionCallBackend  — LangChain bind_tools，LLM 产生 tool_calls
    CLIBackend           — subprocess 调 cli/main.py call <tool>
    MCPBackend           — 同进程工具路由

BaseLLM（大模型抽象）封装两种实现：
    OllamaLLM            — qwen3:4b
    DeepSeekLLM          — deepseek-flash
"""
from __future__ import annotations

import json
import sys
import time
import traceback
import uuid
from datetime import datetime
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from compact import Compactor
from compact.tokens import NUM_CTX_CAP, extract_usage, resolve_context_window
from context.manager import AgentContext, ContextManager
from mode.base import BaseLLM, extract_tool_call_args, make_tool_message
from mode.factory import build_llm
from mode.resilient import LLMCallError
from session.store import STATUS_ERROR, STATUS_EXHAUSTED, STATUS_OK, append_turn
from tools.tool_backend import create_tool_backend, ToolBackend
from harness.common.envelope import parse_tool_envelope
from harness.common.exhausted import build_exhausted_answer
from tools.tool_result import classify_error, failure
from harness.common.grounding import GroundingGuard
from harness.tool_context import (
    pop_agent_scope,
    pop_depth_scope,
    pop_parent_turn_scope,
    pop_role_scope,
    pop_session_scope,
    pop_subagent_runtime_config,
    pop_subagent_task_scope,
    pop_tool_options,
    pop_user_scope,
    push_agent_scope,
    push_depth_scope,
    push_parent_turn_scope,
    push_role_scope,
    push_session_scope,
    push_subagent_runtime_config,
    push_subagent_task_scope,
    push_tool_options,
    push_user_scope,
)
from harness.trace import TraceRecorder, TimingContext

ToolMode = Literal["function_call", "cli", "mcp"]
ModelMode = Literal["ollama", "deepseek"]

# 模型重试一次仍无内容时的对外话术：宁可说「没答出来」，也不要静默返回空串
EMPTY_ANSWER_NOTICE = (
    "【模型没有返回内容】这次调用模型没有产出回答（也没有调用工具）。"
    "可以重试一次，或换一个模型/把问题问得更具体一些。"
)

# 本轮因为异常没完成时的唯一对外话术。对用户不分原因：连接失败、超时、5xx、
# 认证/模型名错误、框架异常，用户侧看到的是同一句「服务暂不可用」，他能做的
# 动作（等一会儿再问）也是同一个。真实原因不丢：写进 trace、stderr、落库的
# answer、以及 messages 里那条收尾 AIMessage，供排查和模型自己判断。
SERVICE_UNAVAILABLE_NOTICE = (
    "【服务暂时不可用】这次没能拿到回答，请稍后再试。"
    "如果一直失败，请联系管理员。"
)


class BaseAgent:
    """Agent 基类：所有 agent 共用的编排逻辑。

    子类（harness/agents/*.py）必须声明：
        agent_id       —— 身份，决定 registry 解析出哪些工具（tools/schemas.json 的 agents 矩阵），
                          也决定加载哪份系统提示词（context/prompts/<agent_id>.md）

    提示词正文不在子类里写：由 ContextManager 按 agent_id 从文件加载；
    构造参数 system_prompt 只在临时覆盖（如 CLI 的 --system-prompt）时使用。
    工具清单同样不在代码里声明：直接拿 agent_id 去 registry 过滤。
    """

    # ---- 子类必须覆盖 ----
    agent_id: str = ""

    # ---- 子类可按需覆盖的默认值 ----
    default_tool_mode: str = "function_call"
    default_model_mode: str = "ollama"
    default_max_steps: int = 10

    def __init__(
        self,
        tool_mode: ToolMode | None = None,
        model_mode: ModelMode | None = None,
        max_steps: int | None = None,
        system_prompt: str | None = None,
        llm_kwargs: dict[str, Any] | None = None,
        llm: BaseLLM | None = None,
        llm_config: str | None = None,
        fallback_models: list[str] | None = None,
        trace_output: str | None = None,
        trace_echo: bool = False,
        tool_names: list[str] | None = None,
        cli_timeout: float = 60.0,
        grounding_guard: str = "off",
        backend: ToolBackend | None = None,
        agent_id: str | None = None,
        user_id: str | None = None,
        context_manager: ContextManager | None = None,
        prompt_vars: dict[str, str] | None = None,
        session_id: str | None = None,
        session_db: str | None = None,
        session: bool = True,
        session_recall: bool = True,
        memory_recall: bool = True,
        memory_pref_budget: int = 0,
        context_window: int | None = None,
        num_ctx: int | None = None,
        compact: bool = True,
        compact_trigger: float = 0.8,
        keep_recent_turns: int = 3,
        trace_metadata: dict[str, Any] | None = None,
        parent_turn_index: int | None = None,
        agent_role: str = "main",
        agent_depth: int = 0,
        subagent_task_id: str | None = None,
        run_deadline: float | None = None,
        stop_check: Any = None,
        subagent_ui_registry: Any = None,
    ) -> None:
        # ---- 0. 身份与默认值（类上声明，构造时可临时覆盖） ----
        self.agent_id: str = agent_id or self.agent_id or ""
        if not self.agent_id:
            raise ValueError(
                f"{type(self).__name__} 未声明 agent_id：请在子类上设置 agent_id，"
                "或构造时显式传入。工具可见性与提示词加载都依赖它。"
            )
        # 用户身份：长期记忆按用户隔离（output/memory/<agent_id>/m_<user_id>.jsonl）。
        # 这里不强制非空——没有记忆工具的 agent 不需要它；但只要 agent 能看到
        # memory_* 工具，ContextManager.build 就会因缺 user_id 直接报错。
        self.user_id: str = (user_id or "").strip()
        # 会话：同一段连续对话共用一个 session_id；不传就在这里生成（uuid 前 12 位，
        # 够用且用户在 CLI 里能一眼认出来）。session=False 时既不存也不召回。
        self.session_enabled: bool = bool(session)
        self.session_id: str = (session_id or "").strip()
        self.session_db: str = (session_db or "").strip()
        self.session_recall: bool = bool(session_recall)
        self.memory_recall: bool = bool(memory_recall)
        # 偏好注入的总字符预算（0 = 不限），只为防 system prompt 被偏好撑爆
        self.memory_pref_budget: int = max(0, int(memory_pref_budget or 0))
        tool_mode = tool_mode or self.default_tool_mode
        model_mode = model_mode or self.default_model_mode
        max_steps = max_steps or self.default_max_steps
        # 子智能体 / 内部汇总运行需要的运行上下文与可复现配置（不写进 system prompt）
        self.trace_metadata: dict[str, Any] = dict(trace_metadata or {})
        self.parent_turn_index: int | None = parent_turn_index
        self.agent_role: str = agent_role or "main"
        self.agent_depth: int = int(agent_depth or 0)
        self.subagent_task_id: str | None = subagent_task_id
        self.run_deadline: float | None = run_deadline
        self.stop_check: Any = stop_check
        self.subagent_ui_registry: Any = subagent_ui_registry
        self.stop_reason: str | None = None
        self.last_failure_detail: str = ""
        self.last_turn_kind: str = "user"
        self._llm_injected: bool = llm is not None
        self._llm_kwargs_snapshot: dict[str, Any] = dict(llm_kwargs or {})
        self._llm_config_snapshot: str | None = llm_config
        self._fallback_models_snapshot: list[str] | None = (
            list(fallback_models) if fallback_models is not None else None
        )
        self._grounding_guard_mode: str = grounding_guard
        self._context_window_arg: int | None = context_window
        self._num_ctx_arg: int | None = num_ctx
        self._compact_enabled: bool = bool(compact)
        self._compact_trigger: float = compact_trigger
        self._keep_recent_turns: int = keep_recent_turns

        # ---- 1. 组装依赖（默认走工厂；传 backend 则直接注入自定义工具集） ----
        # agent_id 决定工具可见性：按 tools/schemas.json 的 agents 矩阵过滤，
        # 同一个工具可被多个 agent 共用，且每个 agent 支持的 transport 可以不同。
        self.backend: ToolBackend = (
            create_tool_backend(tool_mode, tool_names=tool_names, cli_timeout=cli_timeout,
                                agent_id=self.agent_id)
            if backend is None else backend
        )
        # ---- 1.5 模型链 + 上下文窗口 + 压缩器（框架控制，模型不可见、不可干预）----
        # 主模型、降级链、重试策略全部在 mode/ 内部组装，agent 只拿一个 BaseLLM：
        # 以后换模型/加降级只改 config/llm.json，harness 不动。
        llm_kwargs = dict(llm_kwargs or {})
        if llm is not None:
            # 注入自定义模型（测试、上层复用）：窗口按传入值或模型自报值，韧性由注入方负责
            self.llm = llm
            self.context_window, self.window_source = self._resolve_window(
                model_mode, llm_kwargs,
                context_window or getattr(llm, "context_window", None), num_ctx,
            )
        else:
            self.llm, self.context_window, self.window_source = build_llm(
                model_mode=model_mode,
                llm_kwargs=llm_kwargs,
                config_path=llm_config,
                fallbacks=fallback_models,
                window_override=context_window,
                num_ctx=num_ctx,
            )
        self.compactor: Compactor | None = (
            Compactor(self.context_window, trigger=compact_trigger,
                      keep_recent_turns=keep_recent_turns,
                      session_db=self.session_db or None)
            if compact else None
        )
        self._compactions: list[dict[str, Any]] = []
        # 只记本轮结果状态（ok/error/exhausted），不记原因、不驱动终止：
        # 原因在 trace、库里的 answer、stderr 里；会话是否继续由承载层按自己的策略定。
        self.last_turn_status: str = ""
        self._turn_persisted: bool = False
        # messages 里每个历史轮对应的库内 turn_index（未落库为 None），与 messages
        # 同步增长。L2 重建靠它精确取行：失败轮与成功轮可以交替，按下标配对会串轮。
        self.round_turns: list[int | None] = []

        # ---- 2. 统一上下文：提示词正文 + 技能清单 + 工具可见性 ----
        # 工具 schema 由 backend 过滤（唯一过滤入口），ContextManager 只负责拼装，
        # 不重复实现一遍 agent/transport 过滤逻辑。
        self.context_manager: ContextManager = context_manager or ContextManager(
            session_db=self.session_db or None,
            # session=False 时连召回一起关：不存的历史没理由还去查
            memory_recall=self.memory_recall,
            session_recall=self.session_recall and self.session_enabled,
            memory_pref_budget=self.memory_pref_budget,
        )
        self.context: AgentContext = self.context_manager.build(
            agent_id=self.agent_id,
            tool_schemas=self.backend.get_tool_schemas(),
            transport=getattr(self.backend, "transport", ""),
            prompt_override=system_prompt,
            prompt_vars=prompt_vars,
            user_id=self.user_id,
        )
        self.tool_schemas = self.context.tool_schemas
        self._base_tool_schemas: list[dict[str, Any]] = list(self.tool_schemas)
        self.system_prompt: str = self.context_manager.render(self.context)

        # ---- 3. 注入工具 schema 到 LLM ----
        if self.tool_schemas:
            self.llm.bind_tools(self.tool_schemas)
        else:
            # 空白名单：LLM 不绑定任何工具，只靠已有知识回答
            import warnings
            warnings.warn(
                f"Backend {type(self.backend).__name__}.get_tool_schemas() 返回空列表，"
                "LLM 将看不到任何工具，只能用已有知识回答。",
                RuntimeWarning,
                stacklevel=2,
            )

        # ---- 4. 轨迹 + 消息历史 ----
        self.trace = TraceRecorder(
            output_path=trace_output or self._default_trace_path(tool_mode, model_mode),
            echo=trace_echo,
        )
        self.messages: list[BaseMessage] = [SystemMessage(content=self.system_prompt)]

        # ---- 5. 运行参数 ----
        self.tool_mode = tool_mode
        self.model_mode = model_mode
        self.max_steps = max_steps
        self.guard = GroundingGuard(grounding_guard, self.llm, self.trace)
        self._observations: list[str] = []  # 本次运行中成功工具返回的 content
        self.tool_call_log: list[dict[str, Any]] = []  # 本次运行的调用明细（step/name/args）
        self.steps_used: int = 0            # 本次运行实际循环轮数
        self.n_tool_calls: int = 0          # 本次运行实际工具调用次数

    # ---------- 构建（仅 LLM，后端交给 create_tool_backend）----------

    def _check_model_identity(self, step: int, ai_msg: Any) -> None:
        """比对「配置声明的模型名」与「服务端回传的模型名」，不一致时记一条轨迹事件。

        只观测不改行为：provider 网关静默把请求的模型换成另一个（返回体
        model 字段不同）时，配置、trace 的 llm 字段都还是声明值，只有这一步能发现。
        取不到服务端 model_name（如 ollama/fake 某些路径）就不判，避免误报。
        """
        if self._model_mismatch_reported:
            return
        declared_full = str(getattr(self.llm, "name", "") or "").strip()
        declared = declared_full.split("/", 1)[1] if "/" in declared_full else declared_full
        meta = getattr(ai_msg, "response_metadata", None) or {}
        actual = str((meta.get("model_name") if isinstance(meta, dict) else "") or "").strip()
        if not declared or not actual or actual == declared:
            return
        self._model_mismatch_reported = True
        self.trace.record(step, "model_mismatch", {
            "declared": declared,
            "actual": actual,
            "llm_name": declared_full,
        })

    @staticmethod
    def _build_llm(model_mode: str, kwargs: dict[str, Any]) -> BaseLLM:
        """（保留给兼容调用）单模型直建；正常路径走 mode.factory.build_llm。"""
        if model_mode == "ollama":
            from mode.ollama_llm import OllamaLLM
            return OllamaLLM(**kwargs)
        if model_mode == "deepseek":
            from mode.deepseek_llm import DeepSeekLLM
            return DeepSeekLLM(**kwargs)
        raise ValueError(f"未知 model_mode: {model_mode}")

    @staticmethod
    def _resolve_window(
        model_mode: str,
        llm_kwargs: dict[str, Any],
        override: int | None,
        num_ctx: int | None,
    ) -> tuple[int, str]:
        """确定「窗口」到底是多少 token，并让模型侧用同一个数。

        ollama 不传 num_ctx 时服务端按自己的默认值（常见 4096）截断——那样
        「窗口 80%」就成了一个和实际不符的数。所以这里：查出模型自带窗口 →
        按 num_ctx 上限封顶（KV cache 预分配，显存有限）→ 把结果同时用作
        ChatOllama 的 num_ctx 与压缩判定的窗口，两者始终同源。
        """
        explicit = int(override or 0)
        model_name = str(llm_kwargs.get("model") or "")
        base_url = str(llm_kwargs.get("base_url") or "") or None

        if explicit > 0:
            # 显式指定 = 调用方已确认显存与窗口，不再按 num_ctx 上限打折
            window, source = explicit, "explicit"
            if model_mode == "ollama":
                llm_kwargs.setdefault("num_ctx", int(num_ctx or explicit))
            return window, source

        window, source = resolve_context_window(model_mode, model_name, base_url)
        if model_mode == "ollama":
            cap = int(num_ctx or NUM_CTX_CAP)
            if window > cap:
                window = cap
                source = f"{source}+cap{cap}"
            llm_kwargs.setdefault("num_ctx", window)
        return window, source

    def _default_trace_path(self, tool_mode: str, model_mode: str) -> str:
        # 带 agent_id + 微秒 + 随机后缀：同进程/同秒内多个 agent 不会撞同一文件
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        suffix = uuid.uuid4().hex[:6]
        return f"runs/trace_{ts}_{self.agent_id}_tm={tool_mode}_mm={model_mode}_{suffix}.jsonl"

    # ---------- 子类可覆盖的钩子 ----------

    def _extra_trace_payload(self, tool_name: str, call_id: str) -> dict[str, Any] | None:
        """工具返回后额外写一条 trace 的机会（如检索类工具的结构化明细）。

        默认不写；子类按需覆盖。
        """
        return None

    def tool_options(self) -> dict[str, dict[str, Any]]:
        """本 agent 给工具的运行期配置（实例作用域，见 harness/tool_context.py）。

        形如 {"web_search": {"model": ..., "thinking": ...}}。
        默认空；子类按需覆盖。多个 agent 同进程共存时互不覆盖。
        """
        return {}

    def _scoped_tool_options(self) -> dict[str, dict[str, Any]]:
        """在子类配置之上补框架级配置：技能目录必须与构建上下文时用的一致，
        否则 prompt 里列出了技能、read_skill 却读不到（自定义 skill_root 时会踩到）。
        记忆目录同理：注入时读哪份、工具写哪份，必须是同一个目录。
        """
        options = {name: dict(cfg) for name, cfg in self.tool_options().items()}
        skill_root = getattr(self.context_manager, "skill_root", None)
        if skill_root:
            for name in ("fetch_skill_list", "read_skill", "run_skill_script"):
                options.setdefault(name, {})["skill_root"] = str(skill_root)
        memory_root = getattr(self.context_manager, "memory_root", None)
        if memory_root:
            for name in ("memory_write", "memory_search"):
                options.setdefault(name, {})["memory_root"] = str(memory_root)
        # 会话库同理：注入时读哪个库、session_search 查哪个库，必须是同一个
        session_db = getattr(self.context_manager, "session_db", None) or self.session_db
        if session_db:
            options.setdefault("session_search", {})["session_db"] = str(session_db)
        return options

    def subagent_runtime_config(self) -> dict[str, Any]:
        """给子智能体线程的独立重建配置（不复用主实例的 LLM 绑定状态）。"""
        cfg: dict[str, Any] = {
            "model_mode": self.model_mode,
            "llm_kwargs": dict(self._llm_kwargs_snapshot),
            "llm_config": self._llm_config_snapshot,
            "fallback_models": list(self._fallback_models_snapshot)
            if self._fallback_models_snapshot is not None else None,
            "grounding_guard": self._grounding_guard_mode,
            "context_window": self._context_window_arg,
            "num_ctx": self._num_ctx_arg,
            "compact": self._compact_enabled,
            "compact_trigger": self._compact_trigger,
            "keep_recent_turns": self._keep_recent_turns,
            "parent_agent_id": self.agent_id,
            "ui_registry": self.subagent_ui_registry,
        }
        if self._llm_injected:
            cfg["llm"] = self.llm
        return cfg

    def _set_run_tools(self, excluded: set[str] | None = None) -> list[dict[str, Any]]:
        excluded_set = set(excluded or ())
        schemas = [
            s for s in self._base_tool_schemas
            if str((s.get("function") or {}).get("name") or "") not in excluded_set
        ]
        self._run_excluded_tools = excluded_set
        self._active_tool_schemas = schemas
        if schemas:
            self.llm.bind_tools(schemas)
        return schemas

    def run_internal(
        self,
        notifications: list[dict[str, Any]],
        *,
        parent_turn_index: int,
    ) -> str:
        """子任务结果统一汇总运行：一次消费整批通知，生成唯一统一答复。"""
        items = sorted(
            notifications,
            key=lambda n: (
                int(n.get("parent_turn_index") or 0),
                int(n.get("dispatch_seq") or 0),
            ),
        )
        task_ids = [str(n.get("task_id") or "") for n in items if n.get("task_id")]
        marker = "[内部事件｜子智能体结果统一汇总] task_ids=" + ",".join(task_ids)
        payload_items = []
        seed_obs: list[str] = []
        for n in items:
            envelope = n.get("envelope") or {}
            content = str(envelope.get("content") or "")
            payload_items.append({
                "task_id": n.get("task_id"),
                "subagent_session_id": n.get("subagent_session_id"),
                "parent_turn_index": n.get("parent_turn_index"),
                "dispatch_seq": n.get("dispatch_seq"),
                "handled_turn_index": n.get("handled_turn_index"),
                "task": n.get("task_text"),
                "status": n.get("status"),
                "error_type": n.get("error_type"),
                "envelope": envelope,
            })
            if str(envelope.get("status") or "") == "Success" and content:
                seed_obs.append(content)
        payload = (
            "以下是已完成的子智能体任务结果，请按顺序统一汇总给用户；"
            "成功结果引用具体数据时不得编造数字，失败结果要说明原因与下一步建议：\n"
            + json.dumps(payload_items, ensure_ascii=False, indent=2)
        )
        self.parent_turn_index = int(parent_turn_index)
        self._run_turn_kind = "subagent_result"
        self._run_source_task_ids = task_ids
        self._run_internal_payload = payload
        self._run_memory_recall_override = False
        self._run_session_recall_override = False
        self._run_exclude_tools = {
            "subagent", "memory_write", "memory_search", "session_search",
        }
        self._run_seed_observations = seed_obs
        try:
            return self.run(marker)
        finally:
            self._run_turn_kind = "user"
            self._run_source_task_ids = []
            self._run_internal_payload = None
            self._run_memory_recall_override = None
            self._run_session_recall_override = None
            self._run_exclude_tools = set()
            self._run_seed_observations = []

    # ---------- 主循环 ----------

    def run(self, user_input: str) -> str:
        """运行 Agent，返回最终回答。"""
        turn_kind = str(getattr(self, "_run_turn_kind", "user") or "user")
        source_task_ids = list(getattr(self, "_run_source_task_ids", []) or [])
        internal_payload = getattr(self, "_run_internal_payload", None)
        memory_recall_override = getattr(self, "_run_memory_recall_override", None)
        session_recall_override = getattr(self, "_run_session_recall_override", None)
        exclude_tools = set(getattr(self, "_run_exclude_tools", set()) or set())
        seed_observations = list(getattr(self, "_run_seed_observations", []) or [])
        # 一次性运行配置用后即清，避免影响后续普通 run
        self._run_turn_kind = "user"
        self._run_source_task_ids = []
        self._run_internal_payload = None
        self._run_memory_recall_override = None
        self._run_session_recall_override = None
        self._run_exclude_tools = set()
        self._run_seed_observations = []
        self.last_turn_kind = turn_kind
        self.stop_reason = None
        self.last_failure_detail = ""
        step = 0
        self.steps_used = 0
        self.n_tool_calls = 0
        self.tool_call_log = []
        self._turn_persisted = False
        # 本轮 token 用量累计（按步累加 model_out.usage），进 final 事件供预算评测取用
        self._turn_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        # 模型身份不一致每轮只报一次（见 _check_model_identity）
        self._model_mismatch_reported = False
        self._run_t0 = time.perf_counter()

        # 会话 id：一段连续对话共用一个；新会话在第一次 run 时生成（uuid 前 12 位）。
        # 生成后整个进程内不再变，后续 run 追加到同一 session 的下一轮。
        if self.session_enabled and not self.session_id:
            self.session_id = uuid.uuid4().hex[:12]
        turn_status = STATUS_OK
        # 压缩基线按 run 重置：system prompt 本轮被重算过，旧 usage 不再对应
        self._compactions = []
        if self.compactor:
            self.compactor.reset()
            # L2 要靠会话库重建历史轮：session_id 在这里才确定，所以在这里绑定
            if self.session_enabled:
                self.compactor.bind_session(self.agent_id, self.context.user_id,
                                            self.session_id, self.session_db or None)

        # 时间槽位按本次运行重算：交互模式一轮可能跨小时，
        # 用启动时快照会让「今天/昨天」推到错误的日期。
        # 长期记忆的 note 召回也在这里做：需要本轮 user_input，且一轮只算一次。
        active_tool_schemas = self._set_run_tools(exclude_tools)
        self.system_prompt = self.context_manager.refresh(
            self.context,
            user_input,
            memory_recall=memory_recall_override,
            session_recall=session_recall_override,
        )
        if self.messages and isinstance(self.messages[0], SystemMessage):
            self.messages[0] = SystemMessage(content=self.system_prompt)
        else:
            self.messages.insert(0, SystemMessage(content=self.system_prompt))

        system_payload = {
            "prompt": self.system_prompt,
            "prompt_source": self.context.prompt_source,
            "context_builder": type(self.context_manager).__name__,
            "skills": [m.name for m in self.context.skills],
            "memory": self.context.memory_summary(),
            "session": self.context.session_summary(),
            "session_id": self.session_id,
            "parent_turn_index": self.parent_turn_index,
            "turn_kind": turn_kind,
            "source_task_ids": source_task_ids,
            "agent_role": self.agent_role,
            "agent_depth": self.agent_depth,
            "context_window": self.context_window,
            "window_source": self.window_source,
            "llm": self.llm.name,
            "agent_id": self.agent_id,
            "user_id": self.context.user_id,
            "transport": getattr(self.backend, "transport", ""),
            "tools": [s.get("function", {}).get("name") for s in active_tool_schemas],
            "tool_backend": type(self.backend).__name__,
        }
        system_payload.update(self.trace_metadata)
        self.trace.record(step, "system", system_payload)
        self.trace.record(step, "user", {"input": user_input})
        self.messages.append(HumanMessage(content=user_input))
        if internal_payload:
            # 汇总轮的完整通知载荷只作为当前运行的临时内部上下文注入，
            # 不写入 DB query，也不改变本轮唯一 HumanMessage（compactor 按它匹配）
            self.messages.append(SystemMessage(content=internal_payload))
        # 新的一轮先占位 None：落库成功后再回填该轮的 turn_index
        self.round_turns.append(None)
        self._observations = list(seed_observations)

        final_answer = ""
        # 落库用的回答：成功/步数用尽时等于 final_answer；本轮异常失败时是真实原因
        # （用户看到的仍是统一话术，两者不一致是有意的——库里这份是给排查看的）。
        recorded_answer = ""
        empty_retried = False  # 空回答只重试一次，避免死循环

        # 本次运行期间给工具的实例级配置（不进 os.environ，多 agent 共存安全）；
        # agent 作用域供 fetch_skill_list / read_skill 判断可见技能。
        _scope = push_tool_options(self._scoped_tool_options())
        _agent_scope = push_agent_scope(self.agent_id)
        _user_scope = push_user_scope(self.context.user_id or None)
        _session_scope = push_session_scope(self.session_id or None)
        _turn_scope = push_parent_turn_scope(self.parent_turn_index)
        _role_scope = push_role_scope(self.agent_role)
        _depth_scope = push_depth_scope(self.agent_depth)
        _task_scope = push_subagent_task_scope(self.subagent_task_id)
        _runtime_scope = push_subagent_runtime_config(self.subagent_runtime_config())
        had_stop = False
        try:
            while step < self.max_steps:
                # --- 子任务超时/取消检查（子智能体线程；主运行无 stop_check） ---
                if self.stop_check:
                    stop_reason = self.stop_check()
                    if stop_reason:
                        self.stop_reason = str(stop_reason)
                        self.last_failure_detail = (
                            f"子任务执行超时（{self.run_deadline}）"
                            if self.stop_reason == "timeout"
                            else "子任务已被取消"
                        )
                        final_answer = (
                            "【子任务未完成】已超过执行时限。"
                            if self.stop_reason == "timeout"
                            else "【子任务未完成】任务已被取消。"
                        )
                        recorded_answer = self.last_failure_detail
                        self._close_failed_turn(step, recorded_answer)
                        turn_status = STATUS_ERROR
                        self.trace.record(step, "stopped", {"reason": self.stop_reason})
                        break
                # --- 上下文压缩（框架控制）：每步调用前判一次，压过就不会连环触发 ---
                if self.compactor:
                    report = self.compactor.maybe_compact(
                        self.messages, step, round_turns=self.round_turns,
                    )
                    if report:
                        payload = report.to_dict()
                        self._compactions.append(payload)
                        self.trace.record(step, "compact", payload)

                # --- LLM 调用 ---
                with TimingContext() as tc_llm:
                    self.trace.record(step, "model_in", {
                        "llm": self.llm.name,
                        "tool_backend": type(self.backend).__name__,
                        "messages_count": len(self.messages),
                        "message_types": [type(m).__name__ for m in self.messages],
                    })
                    sent_len = len(self.messages)
                    try:
                        ai_msg = self.llm.invoke(self.messages)
                    except LLMCallError as e:
                        # 重试与降级已经在 client 端（mode/resilient.py）走完了，
                        # 走到这里说明整条链都失败。对用户只给一句「服务暂不可用」，
                        # 真实原因落到 trace / stderr / 库 / 消息历史里。
                        self.trace.record(step, "llm_call_failed", {
                            "models": e.models,
                            "retryable": e.retryable,
                            "attempts": e.attempts,
                        }, tc_llm.elapsed_ms)
                        final_answer = SERVICE_UNAVAILABLE_NOTICE
                        recorded_answer = (
                            f"模型调用失败（retryable={e.retryable} "
                            f"attempts={e.attempts} models={','.join(e.models or [])}）：{e}"
                        )
                        self._close_failed_turn(step, recorded_answer)
                        turn_status = STATUS_ERROR
                        print(f"[warn] 模型调用失败：{e}", file=sys.stderr)
                        break
                    except Exception as e:
                        self.trace.record(step, "error", {
                            "stage": "llm_invoke",
                            "exception_type": type(e).__name__,
                            "message": str(e),
                        }, tc_llm.elapsed_ms)
                        final_answer = SERVICE_UNAVAILABLE_NOTICE
                        recorded_answer = f"模型调用异常：{type(e).__name__}: {e}"
                        self._close_failed_turn(step, recorded_answer)
                        turn_status = STATUS_ERROR
                        break

                # 记录本次真实 usage：下一步判断窗口占用就靠它，误差只落在增量上
                if self.compactor:
                    self.compactor.observe(ai_msg, sent_len)

                tool_calls = extract_tool_call_args(ai_msg)
                content_text = (ai_msg.content
                                if isinstance(ai_msg.content, str)
                                else str(ai_msg.content or ""))
                usage = extract_usage(ai_msg)
                for key, value in usage.items():
                    self._turn_usage[key] += int(value or 0)
                self.trace.record(step, "model_out", {
                    "content": content_text,
                    "tool_calls": tool_calls,
                    # usage 是本步模型返回的真实 token 用量（0 = provider 没给）：
                    # 没有它就只剩压缩器的 before/after，答不了「这轮上下文花了多少」
                    "usage": usage,
                    "response_metadata": {
                        "model_name": ai_msg.response_metadata.get("model_name", ""),
                        "finish_reason": ai_msg.response_metadata.get("finish_reason", ""),
                    },
                }, tc_llm.elapsed_ms)

                # 模型身份校验（只观测，不改行为）：配置声明的模型名与服务端回传的
                # model_name 不一致时记一条 model_mismatch。网关静默改写模型名（如把
                # deepseek-chat 映射成 deepseek-flash）会让评测报告的 model 标签失真，
                # 没有这条事件就只能靠人逐条比对 trace。每次 run 只记一次，避免刷屏。
                self._check_model_identity(step, ai_msg)

                # 空回答防御：本地小模型偶发「既没有 tool_calls、content 也是空」，
                # 直接当成最终答案会静默返回空串（用户侧看起来就是「没反应」）。
                # 首次遇到重试一次（不把空 AIMessage 写进历史），仍为空则给明确话术。
                if not tool_calls and not content_text.strip() and not empty_retried:
                    empty_retried = True
                    self.trace.record(step, "error", {
                        "stage": "llm_empty_answer",
                        "action": "retry_once",
                        "message": "模型既没有产生 content 也没有 tool_calls",
                    })
                    continue

                self.messages.append(ai_msg)

                # --- 无 tool_calls → 任务完成 ---
                if not tool_calls:
                    if content_text.strip():
                        final_answer = content_text.strip()
                    else:
                        final_answer = EMPTY_ANSWER_NOTICE
                        turn_status = STATUS_ERROR
                        recorded_answer = "运行失败：模型未返回有效回答"
                    final_answer = self.guard.apply(step, final_answer, user_input,
                                                    self._observations)
                    break

                # --- 逐个执行工具（全部交给 backend）---
                stopped_reason: str | None = None
                for idx, tc in enumerate(tool_calls):
                    # 子任务超时/取消：未执行的工具调用也补失败 ToolMessage，保持协议合法
                    if self.stop_check:
                        stop_reason = self.stop_check()
                        if stop_reason:
                            stopped_reason = str(stop_reason)
                            self.stop_reason = stopped_reason
                            for tc_skip in tool_calls[idx:]:
                                skip_result = failure(
                                    "子任务已超时/取消，该工具调用未执行",
                                    error_type="exec_error",
                                    tool_name=tc_skip["name"],
                                    suggestion="任务已终止；若仍需结果，请在主会话重新派发该查询。",
                                )
                                for entry in reversed(self.tool_call_log):
                                    if (
                                        entry.get("call_id") == tc_skip["call_id"]
                                        and "status" not in entry
                                    ):
                                        entry["status"] = "Failed"
                                        break
                                self.messages.append(
                                    make_tool_message(
                                        tc_skip["call_id"], skip_result, tc_skip["name"]
                                    )
                                )
                            break
                    tc_name, tc_args, tc_id = tc["name"], tc["args"], tc["call_id"]
                    self.n_tool_calls += 1
                    self.tool_call_log.append({
                        "step_id": step, "name": tc_name, "args": tc_args, "call_id": tc_id,
                    })

                    with TimingContext() as tc_tool:
                        self.trace.record(step, "tool_call", {
                            "step_id": step,
                            "name": tc_name,
                            "args": tc_args,
                            "call_id": tc_id,
                            "backend": type(self.backend).__name__,
                        })
                        if tc_name in getattr(self, "_run_excluded_tools", set()):
                            tool_result = failure(
                                f"工具 '{tc_name}' 在当前运行轮次不可用",
                                error_type="parameter_error",
                                tool_name=tc_name,
                                suggestion="当前为子任务汇总运行，不能调用该工具；直接基于通知中的结果汇总回答。",
                            )
                            self.trace.record(step, "error", {
                                "stage": f"tool_excluded:{tc_name}",
                                "message": "工具被当前运行轮次排除",
                            }, tc_tool.elapsed_ms)
                        else:
                            try:
                                tool_result = self.backend.execute(tc_name, tc_args)
                            except Exception as e:
                                # 抛出来的异常也要变成「标准失败信封」：模型看到的是
                                # status=Failed + error_type + 建议，和业务失败完全同形，
                                # 才知道下一步该改参数、换工具还是重试。
                                error_type, reason = classify_error(
                                    e, tc_name, context="工具执行抛异常",
                                )
                                tool_result = failure(
                                    reason, error_type=error_type, tool_name=tc_name,
                                )
                                self.trace.record(step, "error", {
                                    "stage": f"tool:{tc_name}",
                                    "exception_type": type(e).__name__,
                                    "message": str(e),
                                }, tc_tool.elapsed_ms)

                    # 提前解析信封，把 status / error_type 拉到 payload 顶层
                    # 这样评测代码不用每次 parse JSON 字符串，轨迹直接可查
                    envelope = parse_tool_envelope(tool_result)

                    # 账本回填：执行前 append 的那条只有「打算调用」，这里补上结果
                    # （Success / Failed / Unknown）。异常路径也走同一点，同样能补到。
                    for entry in reversed(self.tool_call_log):
                        if entry.get("call_id") == tc_id and "status" not in entry:
                            entry["status"] = envelope["status"]
                            break

                    self.trace.record(step, "tool_return", {
                        "step_id": step,
                        "name": tc_name,
                        "call_id": tc_id,
                        "status": envelope["status"],
                        "error_type": envelope["error_type"],
                        "content": envelope["content"],
                        "raw_envelope": tool_result,
                        "backend": type(self.backend).__name__,
                    }, tc_tool.elapsed_ms)

                    # 子类可选：追加一条结构化 trace（如检索明细）
                    extra = self._extra_trace_payload(tc_name, tc_id)
                    if extra:
                        self.trace.record(step, "retrieval", extra, tc_tool.elapsed_ms)

                    # 记录成功工具返回，供溯源闸门核对数字出处
                    if envelope["status"] == "Success" and envelope["content"]:
                        self._observations.append(str(envelope["content"]))
                    # 子智能体派发成功事件：主 trace 留档 task_id / 轮次 / 序号
                    if tc_name == "subagent" and envelope["status"] == "Success":
                        try:
                            accepted = json.loads(str(envelope["content"]))
                            if isinstance(accepted, dict):
                                self.trace.record(step, "subagent_dispatch", {
                                    "task_id": accepted.get("task_id"),
                                    "subagent_session_id": accepted.get("subagent_session_id"),
                                    "parent_turn_index": accepted.get("parent_turn_index"),
                                    "dispatch_seq": accepted.get("dispatch_seq"),
                                })
                        except Exception:  # noqa: BLE001
                            pass
                    # 子智能体派发被拒（配额/上下文/嵌套）：结构化留档，
                    # 供 R6 配额门禁判分，不必从 tool_return 信封字符串反推
                    if tc_name == "subagent" and envelope["status"] == "Failed":
                        self.trace.record(step, "subagent_rejected", {
                            "error_type": envelope.get("error_type"),
                            "content": envelope.get("content"),
                        })

                    # 信封里 status=Failed 时 content 自带"建议"，LLM 读到会自动按建议重试
                    self.messages.append(make_tool_message(tc_id, tool_result, tc_name))

                if stopped_reason:
                    self.last_failure_detail = (
                        "子任务执行超时" if stopped_reason == "timeout" else "子任务已被取消"
                    )
                    final_answer = (
                        "【子任务未完成】已超过执行时限。"
                        if stopped_reason == "timeout"
                        else "【子任务未完成】任务已被取消。"
                    )
                    recorded_answer = self.last_failure_detail
                    self._close_failed_turn(step, recorded_answer)
                    turn_status = STATUS_ERROR
                    self.trace.record(step, "stopped", {"reason": stopped_reason})
                    break

                step += 1
                self.steps_used = step

            else:
                # max_steps 用尽——基于已有信封给诚实回答，不编造。
                # 它有具体原因（步数不够），不套「服务不可用」话术，也不用终止会话：
                # 只是这一轮没做完，用户接着问是正常的，历史里半成品也在（不进召回）。
                final_answer = build_exhausted_answer(self.messages, self.max_steps, user_input)
                turn_status = STATUS_EXHAUSTED
                # 给用户看的那句也是这一轮的「回答」，要进消息历史：否则 messages 停在
                # ToolMessage 上，用户接着问就会拼出「工具结果后紧跟 user」，
                # 和异常失败路径的收尾占位是同一个理由。
                self.messages.append(AIMessage(content=final_answer))
                self.trace.record(step, "error", {
                    "type": "max_steps_exceeded",
                    "answer": final_answer,
                })

            # 一轮收尾：落库（只追加）。放在 try 内、finally 前，
            # 这样失败路径拿到的真实原因也会以 status=error 记下来，
            # 但召回时只取 status=ok 的轮次。
            self.trace.record(step, "final", {
                "status": turn_status,
                "answer": final_answer,
                "recorded_answer": recorded_answer,
                "usage_total": dict(self._turn_usage),
                # 判分用：标记本轮是用户轮还是汇总轮，便于按 final 切段汇总轮段（P7/R5）
                "turn_kind": turn_kind,
                "source_task_ids": list(source_task_ids or []),
            }, self._run_elapsed_ms())
            self._persist_turn(
                user_input,
                recorded_answer or final_answer,
                turn_status,
                turn_kind=turn_kind,
                source_task_ids=source_task_ids,
            )

        except Exception as exc:  # noqa: BLE001
            # 框架级意外异常（压缩器 bug、trace 写失败、组装回答出错…）：
            # 工具异常和模型异常已在上面各自捕获，走到这里说明是 harness 自己的问题。
            # 与模型失败同待遇：用户侧同一句话术，真实原因进 trace / stderr / 库 / 消息历史。
            self.trace.record(step, "error", {
                "stage": "harness_exception",
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            })
            final_answer = SERVICE_UNAVAILABLE_NOTICE
            recorded_answer = f"框架异常：{type(exc).__name__}: {exc}"
            self._close_failed_turn(step, recorded_answer)
            turn_status = STATUS_ERROR
            print(f"[warn] 框架异常：{type(exc).__name__}: {exc}", file=sys.stderr)
            self.trace.record(step, "final", {
                "status": turn_status,
                "answer": final_answer,
                "recorded_answer": recorded_answer,
                "usage_total": dict(self._turn_usage),
                # 判分用：与上方 final 对齐（异常收尾路径）
                "turn_kind": turn_kind,
                "source_task_ids": list(source_task_ids or []),
            }, self._run_elapsed_ms())
            if not self._turn_persisted:
                self._persist_turn(
                    user_input,
                    recorded_answer,
                    turn_status,
                    turn_kind=turn_kind,
                    source_task_ids=source_task_ids,
                )

        finally:
            pop_user_scope(_user_scope)
            pop_agent_scope(_agent_scope)
            pop_tool_options(_scope)
            pop_subagent_runtime_config(_runtime_scope)
            pop_subagent_task_scope(_task_scope)
            pop_depth_scope(_depth_scope)
            pop_role_scope(_role_scope)
            pop_parent_turn_scope(_turn_scope)
            pop_session_scope(_session_scope)
            # 轨迹文件不在这里关：agent 可能被连续 run 多轮（交互模式），
            # 生命周期由调用方用 close() 结束。
            summary = self.trace.summary()
            print(f"[agent done] {summary['total_entries']} 条轨迹  "
                  f"wall_time={summary['wall_time_ms']}ms  "
                  f"trace={summary['output_path']}")

        self.last_turn_status = turn_status
        if turn_status != STATUS_OK:
            self.last_failure_detail = recorded_answer or final_answer
        return final_answer

    # ---------- 会话落库 ----------

    def _run_elapsed_ms(self) -> float:
        """本轮从 run() 开始到现在的墙钟耗时（毫秒）。"""
        t0 = getattr(self, "_run_t0", None)
        return round((time.perf_counter() - t0) * 1000, 3) if t0 else 0.0

    def _close_failed_turn(self, step: int, detail: str) -> None:
        """本轮异常失败时，在消息历史里补一条收尾 AIMessage。

        不补的话 messages 会停在 HumanMessage（首次调用就失败）或 ToolMessage
        （工具跑完再失败），下一轮继续问就会拼出「user 紧跟 user」或「工具结果后
        直接接 user」：前者部分 provider 直接 400，后者模型会以为自己话没说完被
        打断，答非所问。占位里写真实原因（一行），堆栈只进 trace。
        """
        placeholder = f"（本轮未完成，未产出结果。真实原因：{detail}）"
        self.messages.append(AIMessage(content=placeholder))
        # message 字段是真正注入上下文的那句，评测要判「占位长什么样」不能靠拼字符串
        self.trace.record(step, "turn_failed", {"reason": detail, "message": placeholder})

    def _persist_turn(
        self,
        user_input: str,
        answer: str,
        status: str,
        *,
        turn_kind: str = "user",
        source_task_ids: list[str] | None = None,
    ) -> None:
        """把本轮（query + 最终回答）追加到 sqlite。

        会话是旁路记录：写失败只告警，绝不能把主流程拖挂（回答已经产出了）。
        没有 user_id 时静默跳过——会话不该让匿名/no-tools 调用崩掉。
        主智能体所有运行（用户轮、汇总轮、失败/空回答）都必须尝试落库；
        子智能体通过 session=False 永不落库。
        """
        if not self.session_enabled or not self.session_id:
            return
        if not (self.context.user_id or "").strip():
            return
        if not (answer or "").strip():
            answer = "运行失败：未产生有效回答"

        self._turn_persisted = True   # 无论下面成功与否，本轮不再重试落库
        try:
            turn = append_turn(
                self.agent_id,
                self.context.user_id,
                self.session_id,
                user_input,
                answer,
                status=status,
                tool_calls=list(self.tool_call_log),
                db=self.session_db or None,
                turn_kind=turn_kind,
                source_task_ids=source_task_ids,
            )
        except Exception as exc:  # noqa: BLE001
            self.trace.record(0, "error", {
                "stage": "session_append",
                "exception_type": type(exc).__name__,
                "message": str(exc),
            })
            print(f"[warn] 本轮会话未落库：{type(exc).__name__}: {exc}", file=sys.stderr)
            return

        self.trace.record(0, "session", {
            "session_id": turn.session_id,
            "turn_index": turn.turn_index,
            "status": turn.status,
            "turn_kind": turn.turn_kind,
            "source_task_ids": list(turn.source_task_ids),
            "answer_chars": len(turn.answer),
            "tool_calls": len(turn.tool_calls),
        })
        # 回填本轮句柄：L2 重建时按 turn_index 精确取回这一轮，不靠位置对齐
        if self.round_turns:
            self.round_turns[-1] = turn.turn_index

    # ---------- 生命周期 ----------

    def close(self) -> None:
        """结束这个 agent：关闭轨迹文件。可重复调用。

        轨迹跟 agent 走而不是跟 run 走——同一个 agent 连续跑多轮（交互模式）
        时所有轮次的轨迹都落在同一个文件里，由调用方在结束时收尾。
        """
        self.trace.close()

    # ---------- 统一对外契约 ----------

    def run_detail(self, user_input: str) -> dict[str, Any]:
        """跑一次并返回结构化结果。子 agent 被上层调用时用这个形状。

        `run()` 给纯文本（单轮对话/CLI），`run_detail()` 给「答案 + 运行元信息」，
        上层不必按 agent 类型分支。子类可补充自己的字段。
        """
        started = datetime.now()
        answer = self.run(user_input)
        elapsed = (datetime.now() - started).total_seconds()
        return {
            "question": user_input,
            "answer": answer,
            "agent_id": self.agent_id,
            "user_id": self.context.user_id,
            "llm": self.llm.name,
            "n_steps": self.steps_used,
            "n_tool_calls": self.n_tool_calls,
            "tool_calls": list(self.tool_call_log),
            "elapsed_s": round(elapsed, 3),
            "trace_file": self.trace.path,
            "prompt_source": self.context.prompt_source,
            "skills": [m.name for m in self.context.skills],
            "memory": self.context.memory_summary(),
            "session": self.context.session_summary(),
            "session_id": self.session_id,
            "context_window": self.context_window,
            "window_source": self.window_source,
            "compactions": list(self._compactions),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
