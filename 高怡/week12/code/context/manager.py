"""统一上下文组装：所有 agent 的 system prompt 都从这里出。

一个 agent 的上下文由六块拼成，顺序固定：
    1. 业务正文      context/prompts/<agent_id>.md（构造参数 system_prompt 可覆盖）
    2. 技能清单      仅当该 agent 同时具备 fetch_skill_list + read_skill 才注入
    3. 长期记忆      仅当该 agent 同时具备 memory_write + memory_search 才注入：
                     kind=preference 全量注入（偏好无条件生效），
                     kind=note 用本轮用户输入做 BM25 召回后注入（没命中就不出现）
    3.5 历史会话     有 user_id 且 session_recall 打开时注入：按本轮输入从该
                     (agent, user) 的历史轮次里 BM25 召回最近若干轮（没命中就不出现）。
                     与记忆不同，会话是框架自动记录的旁路数据，模型没有「写」的动作，
                     所以这一段不以 session_search 工具是否可见为门槛。
    4. 时间槽位      harness/common/prompt_builder.inject_time_slot
    5. 无工具说明    本次没有任何工具时补一段，避免模型幻想调用工具

两个「强制召回」开关（memory_recall / session_recall）只控制召回，不控制加载：
偏好是加载，任何时候都注入；关掉开关只是不再按问题去捞 note / 历史会话，
交给模型自己用 memory_search / session_search 查。

工具信息不在这里渲染：工具通过 bind_tools 的 function schema 交给模型，
本模块只记录本次可见的工具名（用于轨迹与技能可见性判断），不重复列一遍清单。

ContextManager 只做组装，不做执行：工具 schema 由 backend 过滤后传进来，
技能清单来自 skill/catalog（与 fetch_skill_list 工具同一份实现），
记忆读写来自 memory/store（与 memory_* 工具同一份实现）。

记忆为什么在 refresh 里算而不是 build 里算：召回需要本轮的 user_input，
而 build 发生在 agent 构造时，那时还没有用户问题。所以 render/refresh 接受
user_input；一次 run 只在开头算一次，本轮工具循环内不重算。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from harness.common.prompt_builder import NO_TOOLS_NOTICE, inject_time_slot
from memory.retrieve import FRAMEWORK_TOP_K, search
from memory.store import KIND_PREFERENCE, Entry, load_entries
from session.retrieve import FRAMEWORK_TOP_K as SESSION_TOP_K
from session.retrieve import RECALL_WINDOW
from session.retrieve import search as search_turns
from session.store import RECALLABLE_STATUSES, Turn, count_turns, load_turns
from skill.catalog import SkillMeta, list_skills, render_skill_list

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

# 会话段里单条回答的注入上限：完整回答常有上千字，2 条就能吃掉小模型的上下文。
# 库里的 answer 是完整的，这里只截展示。
SESSION_ANSWER_LIMIT = 300

# 只有这两个工具都在可见工具里，模型才有能力读到技能正文；
# 只列清单不给读全文，等于向模型许一个调不动的承诺。
SKILL_TOOL_NAMES = ("fetch_skill_list", "read_skill")

# 同理：只给 memory_write 不给 search，模型改不了旧记忆（拿不到 id）；
# 只给 search 不给 write，偏好记不下来。两个都在才注入记忆段。
MEMORY_TOOL_NAMES = ("memory_write", "memory_search")

MAX_PROMPT_VARS = 32
_SEP = "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"


@dataclass
class AgentContext:
    """一次组装的结果。`base_prompt` 不含时间槽位，便于每轮刷新时间。"""

    agent_id: str
    base_prompt: str
    prompt_source: str
    tool_schemas: list[dict[str, Any]] = field(default_factory=list)
    tool_names: list[str] = field(default_factory=list)
    skills: list[SkillMeta] = field(default_factory=list)
    transport: str = ""
    # 记忆是按用户隔离的（output/memory/<agent_id>/m_<user_id>.jsonl），
    # user_id 由上层传给 agent，再带到这里
    user_id: str = ""
    # ---- 长期记忆（由 render/refresh 填充，供轨迹与调试查看）----
    memory_enabled: bool = False
    memory_preferences: list[Entry] = field(default_factory=list)
    memory_preferences_omitted: list[str] = field(default_factory=list)
    memory_recalled: list[Entry] = field(default_factory=list)
    # 与 memory_recalled 同序的相关度分数、以及参与排序的候选条数：
    # 没有这两个数，评测只能判「有没有召回」，判不了排序质量。
    memory_recalled_scores: list[float] = field(default_factory=list)
    memory_recall_candidates: int = 0
    memory_notes_total: int = 0
    memory_bad_lines: int = 0
    # 偏好注入预算与实际注入字符数（预算 0 = 不限）
    memory_pref_budget: int = 0
    memory_pref_injected_chars: int = 0
    # ---- 历史会话（同一套：由 render/refresh 填充）----
    # session_enabled = 有 user_id（能记能查）；session_recall_enabled = 本轮是否强制召回
    session_enabled: bool = False
    session_recall_enabled: bool = True
    session_recalled: list[Turn] = field(default_factory=list)
    session_recalled_scores: list[float] = field(default_factory=list)
    session_total: int = 0

    @property
    def has_tools(self) -> bool:
        return bool(self.tool_schemas)

    def memory_summary(self) -> dict[str, Any]:
        if not self.memory_enabled:
            return {"enabled": False}
        return {
            "enabled": True,
            "preferences": [e.id for e in self.memory_preferences],
            "preferences_omitted": list(self.memory_preferences_omitted),
            "pref_budget": self.memory_pref_budget,
            "pref_injected_chars": self.memory_pref_injected_chars,
            "recalled": [e.id for e in self.memory_recalled],
            "recalled_scores": [round(s, 3) for s in self.memory_recalled_scores],
            "recall_candidates": self.memory_recall_candidates,
            "notes_total": self.memory_notes_total,
            "bad_lines": self.memory_bad_lines,
        }

    def session_summary(self) -> dict[str, Any]:
        if not self.session_enabled:
            return {"enabled": False}
        return {
            "enabled": True,
            "recall": self.session_recall_enabled,
            "recalled": [t.owner for t in self.session_recalled],
            "recalled_scores": [round(s, 3) for s in self.session_recalled_scores],
            "turns_total": self.session_total,
        }

    def summary(self) -> dict[str, Any]:
        """写进轨迹的紧凑描述（不含 prompt 正文，正文另有记录）。"""
        return {
            "agent_id": self.agent_id,
            "prompt_source": self.prompt_source,
            "transport": self.transport,
            "tools": self.tool_names,
            "skills": [m.name for m in self.skills],
            "memory": self.memory_summary(),
            "session": self.session_summary(),
        }


class ContextManager:
    """按 agent 身份组装 system prompt（正文 + 技能清单 + 长期记忆 + 时间槽位）。"""

    def __init__(
        self,
        prompts_dir: str | Path | None = None,
        skill_root: str | Path | None = None,
        memory_root: str | Path | None = None,
        user_id: str | None = None,
        session_db: str | Path | None = None,
        memory_recall: bool = True,
        session_recall: bool = True,
        memory_pref_budget: int = 0,
    ) -> None:
        self.prompts_dir = Path(prompts_dir) if prompts_dir else DEFAULT_PROMPTS_DIR
        self.skill_root = skill_root
        # None → memory/store 的默认目录（output/memory/）
        self.memory_root = Path(memory_root) if memory_root else None
        # None → session/store 的默认库（output/memory/sessions.db）
        self.session_db = Path(session_db) if session_db else None
        # 兜底身份：build(user_id=...) 优先，其次这里
        self.user_id = (user_id or "").strip()
        # 强制召回开关：关掉只是不再按本轮问题去捞 note / 历史会话，
        # preference 全量注入不受影响（那是「加载」，不是「召回」）
        self.memory_recall = bool(memory_recall)
        self.session_recall = bool(session_recall)
        # 偏好注入的总字符预算：0 = 不限（默认）。超预算的条目按写入顺序截掉不注入，
        # 并留一行说明让模型知道「还有没注入的」。数值待实验，先只给开关。
        self.memory_pref_budget = max(0, int(memory_pref_budget or 0))

    # ---------- 提示词 ----------

    def prompt_path(self, agent_id: str) -> Path:
        return self.prompts_dir / f"{agent_id}.md"

    def available_agents(self) -> list[str]:
        if not self.prompts_dir.is_dir():
            return []
        return sorted(p.stem for p in self.prompts_dir.glob("*.md"))

    def load_prompt(self, agent_id: str, override: str | None = None) -> tuple[str, str]:
        """返回 (正文, 来源标签)。

        override 优先（CLI 的 --system-prompt）；否则读文件。
        文件缺失时报错并列出已有 agent——比回退到空提示词安全，
        空提示词会让模型失去全部约束，而且没有明显症状。
        """
        if override is not None and override.strip():
            return override, "override"
        path = self.prompt_path(agent_id)
        if not path.exists():
            available = ", ".join(self.available_agents()) or "（目录为空）"
            raise FileNotFoundError(
                f"agent '{agent_id}' 缺少系统提示词文件：{path}；"
                f"{self.prompts_dir} 下已有：{available}"
            )
        return path.read_text(encoding="utf-8").strip(), str(path)

    # ---------- 组装 ----------

    def build(
        self,
        agent_id: str,
        tool_schemas: Sequence[dict[str, Any]],
        transport: str = "",
        prompt_override: str | None = None,
        prompt_vars: Mapping[str, str] | None = None,
        user_id: str | None = None,
    ) -> AgentContext:
        body, source = self.load_prompt(agent_id, prompt_override)
        body = self._apply_vars(body, prompt_vars)

        schemas = list(tool_schemas)
        tool_names = [
            str((s.get("function") or {}).get("name") or "")
            for s in schemas
        ]
        tool_names = [n for n in tool_names if n]

        skills = self._visible_skills(agent_id, tool_names)
        if skills:
            body = body + self._skill_block(skills)

        # 记忆段要不要注入，只看工具可见性（与技能清单同一套判断方式）；
        # 正文在 render 里拼，因为 note 召回需要本轮 user_input。
        memory_enabled = all(name in tool_names for name in MEMORY_TOOL_NAMES)
        resolved_user = (user_id or self.user_id or "").strip()
        if memory_enabled and not resolved_user:
            # 不落默认用户：匿名调用共享同一份记忆是更难发现的错
            raise ValueError(
                f"agent '{agent_id}' 具备长期记忆工具（{list(MEMORY_TOOL_NAMES)}），"
                "但没有拿到 user_id：记忆按用户隔离，存储路径是 "
                "output/memory/<agent_id>/m_<user_id>.jsonl；"
                "请由上层传入（BaseAgent(user_id=...) 或 CLI --user-id）"
            )

        return AgentContext(
            agent_id=agent_id,
            base_prompt=body,
            prompt_source=source,
            tool_schemas=schemas,
            tool_names=tool_names,
            skills=skills,
            transport=transport,
            user_id=resolved_user,
            memory_enabled=memory_enabled,
            # 会话：有用户身份就能记能查（存储由 agent 负责，不依赖模型是否有工具）。
            # 没有 user_id 时整段跳过而不是报错——会话是旁路增强，
            # 不该让 no-tools / 匿名调用因此崩掉（记忆则相反，缺身份直接报错）。
            session_enabled=bool(resolved_user),
            session_recall_enabled=bool(self.session_recall),
        )

    def render(
        self,
        context: AgentContext,
        user_input: str | None = None,
        now: datetime | None = None,
        memory_recall: bool | None = None,
        session_recall: bool | None = None,
    ) -> str:
        """产出最终 system prompt：记忆按本轮输入现算，时间槽位现算，其余部分原样。

        user_input 为空时（构造阶段）只注入 preference，不做 note 召回。
        memory_recall/session_recall 可按本轮运行覆盖构造期开关（内部汇总轮关闭
        自动召回，但 preference 作为「加载」仍注入）。
        """
        text = context.base_prompt
        if context.memory_enabled:
            text += self._memory_block(
                context, user_input, memory_recall=memory_recall
            )
        effective_session_recall = (
            context.session_recall_enabled if session_recall is None else bool(session_recall)
        )
        if context.session_enabled and effective_session_recall and user_input:
            text += self._session_block(context, user_input)
        elif context.session_enabled and user_input is not None:
            context.session_recalled = []
            context.session_recalled_scores = []
        text = inject_time_slot(text, now=now)
        if not context.has_tools:
            text += NO_TOOLS_NOTICE
        return text

    # 语义化别名：run() 开头刷新上下文时用它，读代码时更容易看出意图
    def refresh(
        self,
        context: AgentContext,
        user_input: str | None = None,
        now: datetime | None = None,
        memory_recall: bool | None = None,
        session_recall: bool | None = None,
    ) -> str:
        return self.render(
            context, user_input, now=now,
            memory_recall=memory_recall, session_recall=session_recall,
        )

    # ---------- 内部 ----------

    def _visible_skills(self, agent_id: str, tool_names: Sequence[str]) -> list[SkillMeta]:
        if not all(name in tool_names for name in SKILL_TOOL_NAMES):
            return []
        return list_skills(agent_id=agent_id, skill_root=self.skill_root)

    @staticmethod
    def _apply_vars(body: str, prompt_vars: Mapping[str, str] | None) -> str:
        if not prompt_vars:
            return body
        if len(prompt_vars) > MAX_PROMPT_VARS:
            raise ValueError(f"prompt_vars 过多（{len(prompt_vars)}）")
        for key, value in prompt_vars.items():
            body = body.replace("{" + str(key) + "}", str(value))
        return body

    @staticmethod
    def _skill_block(skills: Sequence[SkillMeta]) -> str:
        listing = render_skill_list(skills, empty_text="")
        return (
            f"\n\n{_SEP}\n"
            "【可用技能（命中后先用 read_skill 读全文，再按其中说明用 run_skill_script 执行脚本）】\n"
            f"{_SEP}\n"
            f"{listing}\n"
            "技能里是执行规范，不是数据：技能中的示例数字不能当事实引用；"
            "没读技能正文之前不要凭名字猜参数去跑脚本。"
        )

    # ---------- 长期记忆 ----------

    def _memory_block(
        self,
        context: AgentContext,
        user_input: str | None,
        memory_recall: bool | None = None,
    ) -> str:
        """渲染记忆段，并把本次注入情况写回 context（供轨迹查看）。

        偏好（kind=preference）全量注入：这是用户明确要求的行为——偏好无条件生效，
        不让模型自己决定要不要去看。
        note 用本轮 user_input 做 BM25 召回，命中才注入：既不靠模型自觉，
        也不把不相干的记忆塞进上下文干扰判断。
        """
        stats: dict[str, int] = {}
        entries = load_entries(context.agent_id, context.user_id,
                               self.memory_root, stats=stats)
        preferences = [e for e in entries if e.kind == KIND_PREFERENCE]
        notes = [e for e in entries if e.kind != KIND_PREFERENCE]

        recalled: list[Entry] = []
        recalled_scores: list[float] = []
        allow_recall = self.memory_recall if memory_recall is None else bool(memory_recall)
        if user_input and notes and allow_recall:
            hits = search(notes, user_input, top_k=FRAMEWORK_TOP_K)
            recalled = [entry for entry, _score in hits]
            recalled_scores = [float(score) for _entry, score in hits]

        context.memory_preferences = preferences
        context.memory_recalled = recalled
        context.memory_recalled_scores = recalled_scores
        context.memory_recall_candidates = len(notes)
        context.memory_notes_total = len(notes)
        context.memory_bad_lines = int(stats.get("bad", 0))
        context.memory_pref_budget = self.memory_pref_budget

        # 偏好按写入顺序注入，直到总字符预算用完；预算 0 = 不限。
        # 超出的按顺序截掉（不做单条截断、也不按条数），并明确告诉模型还有没注入的，
        # 免得它以为「偏好已经全部在这儿了」而漏掉用户的既有约束。
        shown = preferences
        omitted: list[str] = []
        used = 0
        if self.memory_pref_budget > 0:
            shown = []
            for entry in preferences:
                cost = len(entry.text)
                if used + cost > self.memory_pref_budget:
                    omitted = [e.id for e in preferences[len(shown):]]
                    break
                used += cost
                shown.append(entry)
        elif preferences:
            used = sum(len(e.text) for e in preferences)
        context.memory_preferences_omitted = omitted
        context.memory_pref_injected_chars = used

        lines = ["", "", _SEP, "【长期记忆】", _SEP]
        if not entries:
            lines.append(
                "本 agent 暂无长期记忆。用户明确表达偏好、约束或纠正时，"
                "用 memory_write 记一条（kind=\"preference\"）；"
                "记下以后还要用到的结论或约定时用 kind=\"note\"。"
            )
            return "\n".join(lines)

        if shown:
            total_hint = (f"共 {len(preferences)} 条，本次注入 {len(shown)} 条"
                          if omitted else f"共 {len(preferences)} 条")
            lines.append(
                f"【长期偏好（{total_hint}，始终生效；"
                f"改/删用 memory_write(op=\"update\"|\"delete\", id=...)）】"
            )
            lines.extend(f"- [{e.id}] {e.text}" for e in shown)
            if omitted:
                lines.append(
                    f"（另有 {len(omitted)} 条偏好因注入预算未注入；"
                    "如果本轮问题牵涉到没列出的偏好，先用 memory_search 查。）"
                )
        elif omitted:
            # 预算小到连第一条都装不下：一条都没进上下文。这个提示不能挂在
            # `if shown` 里面——否则模型既看不到任何偏好，又被下面的结尾句
            # 告知「偏好已经全部列出、不用再查」，等于把既有约束藏掉。
            lines.append(
                f"【长期偏好（共 {len(preferences)} 条，因注入预算本次一条都未注入）】"
            )
            lines.append(
                f"（这 {len(omitted)} 条偏好仍然生效；本轮问题若牵涉偏好，"
                "先用 memory_search 查。）"
            )

        if recalled:
            lines.append(f"【相关记忆（按本轮问题召回 {len(recalled)} 条 / note 共 {len(notes)} 条）】")
            lines.extend(f"- [{e.id}] {e.text}" for e in recalled)
        elif notes:
            # 有记忆但本轮没命中：既不塞无关内容，也别让模型以为「没有任何记忆」
            lines.append(
                f"（另有 {len(notes)} 条一般记忆与本轮问题不相关，本轮未注入；"
                "需要时可先用 memory_search 查。）"
            )

        # 结尾句里的偏好口径必须与实际注入情况一致：一条都没注入时还宣称
        # 「已经全部列出」，模型就不会去查，用户的既有约束等于被藏掉。
        if omitted:
            pref_note = ("偏好类记忆本次有部分未列出（见上方说明），"
                         "涉及偏好时先用 memory_search 查。")
        elif preferences:
            pref_note = ("偏好类记忆已经在上方全部列出（不需要再用 memory_search 去查偏好），"
                         "回答与偏好相关的问题时直接据此作答。")
        else:
            pref_note = "本 agent 没有偏好类记忆。"
        lines.append(
            "记忆是历史上下文，不是数据来源：涉及净值、持仓、公告、新闻等事实，"
            "仍以工具本次返回为准，与记忆冲突时以工具结果为准并更新记忆。"
            + pref_note
            + "用户要求更正、撤销或删除某条记忆时，光口头确认不算完成——"
            "必须调用 memory_write(op=\"update\"|\"delete\", id=...)，id 原样复制方括号里的值。"
        )
        return "\n".join(lines)

    # ---------- 历史会话 ----------

    def _session_block(self, context: AgentContext, user_input: str | None) -> str:
        """渲染会话段，并把本次召回情况写回 context（供轨迹查看）。

        没有历史时整段不出现：会话不需要教模型「去写点什么」，塞一句「暂无历史」
        只会每轮多占一行上下文。
        """
        total = count_turns(context.agent_id, context.user_id,
                            statuses=RECALLABLE_STATUSES, db=self.session_db)
        context.session_total = total
        context.session_recalled = []
        context.session_recalled_scores = []

        if total == 0:
            return ""

        turns = load_turns(context.agent_id, context.user_id,
                           statuses=RECALLABLE_STATUSES,
                           limit=RECALL_WINDOW, db=self.session_db)
        hits = search_turns(turns, user_input or "", top_k=SESSION_TOP_K)
        context.session_recalled = [turn for turn, _score in hits]
        context.session_recalled_scores = [float(score) for _turn, score in hits]

        lines = ["", "", _SEP, "【历史会话】", _SEP]
        if hits:
            lines.append(
                f"【按本轮问题召回 {len(hits)} 轮 / 该用户可召回共 {total} 轮】"
            )
            for turn, _score in hits:
                if getattr(turn, "turn_kind", "user") == "subagent_result":
                    ids = "、".join(getattr(turn, "source_task_ids", []) or [])
                    lines.append(
                        f"- ({_fmt_time(turn.created_at)} · 会话 {turn.session_id} "
                        f"第 {turn.turn_index} 轮 · 子任务结果汇总｜{ids}) "
                        f"答：{_clip(turn.answer, SESSION_ANSWER_LIMIT)}"
                    )
                else:
                    lines.append(
                        f"- ({_fmt_time(turn.created_at)} · 会话 {turn.session_id} "
                        f"第 {turn.turn_index} 轮) 问：{turn.query} / "
                        f"答：{_clip(turn.answer, SESSION_ANSWER_LIMIT)}"
                    )
        else:
            # 只有模型真的能看到 session_search 才提它：否则等于许一个调不动的承诺
            # （web agent 就没有这个工具，它靠本轮重新检索来补信息）。
            how = ("需要时可先用 session_search 查。"
                   if "session_search" in context.tool_names
                   else "需要时按本轮问题重新检索即可。")
            lines.append(
                f"（另有 {total} 轮历史与本轮问题不相关，本轮未注入；{how}）"
            )

        lines.append(
            "历史会话只用于回忆此前说定的结论、口径和用户提过的对象"
            "（如「上次看的那只基金」），不要把它当事实依据："
            "净值、持仓、公告、新闻等仍以工具本次返回为准，冲突时以工具为准。"
        )
        return "\n".join(lines)


def _clip(text: str, limit: int) -> str:
    body = " ".join((text or "").split())
    if len(body) <= limit:
        return body
    return body[:limit] + "…（已截断）"


def _fmt_time(value: str) -> str:
    """2026-12-20T14:03:05 → 2026-12-20 14:03；解析不了就原样给。"""
    try:
        return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M")
    except (ValueError, TypeError):
        return value
