"""上下文压缩：两级，全部由框架执行，模型无从干预。

触发：每步调用模型前判一次用量，达到窗口 trigger（默认 80%）才动手。

L1（当轮内，改内容不改结构）
    把「保留边界之前」的旧 ToolMessage 正文换成一行占位：工具名 + 参数摘要 +
    返回字符数。消息条数、顺序、tool_call_id 全不变，工具调用协议仍合法。
    边界 = 最近 keep_recent_steps 步（默认 1，即当前这步的材料完整保留）。

L2（跨轮，以会话库为准重建）
    L1 之后还超阈值，就把历史段（system 提示词之后、最近 keep_recent_turns-1 轮
    之前）按「轮」逐个替换成 session_turns 里的 query + answer + 工具调用档案。
    逐轮判：这一轮重建后比原文小就换，变大就保留原文——能换几轮换几轮，
    上限是历史段全部轮次；某一轮 answer 太长不会拖累其它轮。
    库里只取 status='ok' 的轮，取不到对应行的轮保留原文（trace 记 dropped）。
    系统提示词（messages[0]）与最近 keep_recent_turns-1 轮任何一级都不动。

为什么 L2 用库而不是「带句柄」：工具返回正文从来没入库，句柄指向不存在的东西。
库里能查到的是「上一轮问了什么、答了什么、调了哪些工具、参数是什么」——
对回答下一轮够用，也就够了（查不到就算了，不额外归档）。

与 KV cache 的关系：任何历史消息改动都会让改动点之后的 KV 前缀失效，这次请求
要重算。所以：每 run 每级最多压一次；改动点尽量靠后（L1 只动较早的工具结果，
L2 只动 earliest 的几轮）；system prompt 与消息前缀保持稳定。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .tokens import count_messages, estimate_tokens, extract_prompt_tokens

PLACEHOLDER_PREFIX = "[已压缩："
DEFAULT_TRIGGER = 0.8
DEFAULT_KEEP_RECENT_STEPS = 1
DEFAULT_KEEP_RECENT_TURNS = 3      # 含当轮：当轮 + 前 2 轮保留原文
DEFAULT_MIN_CHARS = 200
ARGS_SUMMARY_CHARS = 120
# L2 往上下文里注入参数时的截断上限（库里存的是完整参数，这里只为省 token）
ARGS_INJECT_CHARS = 200
# 逐轮明细里留一句上下文原话：turn_index 锚错时，光看「不合」判不出错在哪一轮
QUERY_PREVIEW_CHARS = 100


@dataclass
class CompactionReport:
    """一次压缩的结果，写进轨迹（调试「模型为什么忘了前面的数据」靠它）。"""

    step: int
    before_tokens: int
    after_tokens: int
    window: int
    trigger: float
    level: str = "l1"                       # l1 / l2 / l1+l2 / skip
    compacted: list[dict[str, Any]] = field(default_factory=list)
    kept_tool_messages: int = 0
    kept_turns_original: int = 0
    rounds_replaced: int = 0
    rounds_rebuilt: int = 0
    rounds_kept_original: int = 0            # 判过但没换（重建不更小/库里缺行）的历史轮
    dropped_unpersisted: int = 0
    dropped_queries: list[str] = field(default_factory=list)
    # 逐轮决策明细：[{turn_index, action, status, before_chars, after_chars, preview}]
    # action ∈ rebuilt / kept_not_smaller / kept_no_row / kept_query_mismatch
    # 没有这份明细，评测只能数「换了几轮」，判不了「换进去的内容对不对」。
    rounds: list[dict[str, Any]] = field(default_factory=list)
    saved_tokens: int = 0
    source: str = "measured"                # measured=基于上次真实 usage / estimated=整段估算
    reason: str = ""                        # level=skip 时的原因

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Compactor:
    def __init__(
        self,
        context_window: int,
        trigger: float = DEFAULT_TRIGGER,
        keep_recent_turns: int = DEFAULT_KEEP_RECENT_TURNS,
        keep_recent_steps: int = DEFAULT_KEEP_RECENT_STEPS,
        min_chars: int = DEFAULT_MIN_CHARS,
        session_db: str | Path | None = None,
    ) -> None:
        window = int(context_window or 0)
        if window <= 0:
            raise ValueError(f"context_window 必须为正整数，收到 {context_window!r}")
        self.window = window
        self.trigger = float(trigger)
        self.keep_recent_turns = max(1, int(keep_recent_turns))
        self.keep_recent_steps = max(0, int(keep_recent_steps))
        self.min_chars = max(0, int(min_chars))
        self.session_db = session_db

        # 会话身份：agent 在 run() 开头绑定（session_id 那时才生成）
        self.agent_id = ""
        self.user_id = ""
        self.session_id = ""

        # 上一次调用真实的输入 token 数，以及当时发出的消息条数
        self._measured_prompt_tokens: int | None = None
        self._measured_len: int = 0
        # 「到阈值但没东西可压」每 run 只记一次，否则每步都会刷一条同样的 skip 事件
        self._skip_reported = False

    # ---------- 绑定 / 用量 ----------

    def bind_session(self, agent_id: str, user_id: str,
                     session_id: str, db: str | Path | None = None) -> None:
        """L2 靠这四个东西去库里取历史轮；缺任何一个就只做 L1。"""
        self.agent_id = (agent_id or "").strip()
        self.user_id = (user_id or "").strip()
        self.session_id = (session_id or "").strip()
        if db is not None:
            self.session_db = db

    def reset(self) -> None:
        """每次 run() 开头调用：system prompt 重算过，旧基线不再可信。"""
        self._measured_prompt_tokens = None
        self._measured_len = 0
        self._skip_reported = False

    def observe(self, ai_msg: Any, sent_len: int) -> None:
        """记录这一次调用的真实 usage（sent_len = 调用前 messages 的长度）。"""
        used = extract_prompt_tokens(ai_msg)
        if used:
            self._measured_prompt_tokens = int(used)
            self._measured_len = int(sent_len)

    def used_tokens(self, messages: Sequence[Any]) -> tuple[int, str]:
        """返回 (当前估计用量, 依据)。有真实基线时只估增量。"""
        if self._measured_prompt_tokens is None:
            return count_messages(messages), "estimated"
        delta = count_messages(messages, start=self._measured_len)
        return self._measured_prompt_tokens + delta, "measured"

    @property
    def threshold(self) -> int:
        return int(self.window * self.trigger)

    # ---------- 压缩 ----------

    def maybe_compact(self, messages: Sequence[Any], step: int,
                      round_turns: Sequence[int | None] | None = None) -> CompactionReport | None:
        """到阈值就压：先 L1，仍超再 L2；都压不动返回 None。

        round_turns：messages 里每个历史轮对应的会话库 turn_index（未落库为 None）。
        L2 靠它精确取回该轮的原始记录——库里的 ok 行不再连续，按位置对齐会串轮。
        """
        before, source = self.used_tokens(messages)
        if before < self.threshold:
            return None

        levels: list[str] = []
        total_saved = 0

        compacted, kept_tools, l1_saved = self._placeholder_old_tools(messages, step)
        if compacted:
            levels.append("l1")
            total_saved += l1_saved
            # 内容变了，之前的真实 usage 不再对应这份 messages
            self._measured_prompt_tokens = None
            self._measured_len = 0

        after = max(0, before - total_saved)

        rounds_replaced = rounds_rebuilt = rounds_kept_original = dropped = 0
        dropped_queries: list[str] = []
        rounds_detail: list[dict[str, Any]] = []
        kept_turns = 0
        reason = ""

        if after >= self.threshold:
            rebuilt, kept_turns, r_saved, info = self._replace_rounds(messages, round_turns)
            rounds_replaced = info["rounds_replaced"]
            rounds_rebuilt = info["rounds_rebuilt"]
            rounds_kept_original = info.get("rounds_kept_original", 0)
            dropped = info["dropped"]
            dropped_queries = info["dropped_queries"]
            rounds_detail = info.get("rounds", [])
            if rebuilt:
                levels.append("l2")
                total_saved += r_saved
                after = max(0, after - r_saved)
                self._measured_prompt_tokens = None
                self._measured_len = 0
            elif info.get("reason"):
                reason = info["reason"]

        if not levels:
            # 到了阈值但没有可压内容：同一 run 只记一次，避免每步刷同一条事件
            if self._skip_reported:
                return None
            self._skip_reported = True
            return CompactionReport(
                step=step, before_tokens=before, after_tokens=before,
                window=self.window, trigger=self.trigger, level="skip",
                kept_tool_messages=kept_tools, source=source,
                reason=reason or "nothing_to_compact",
            )

        self._skip_reported = False
        return CompactionReport(
            step=step,
            before_tokens=before,
            after_tokens=after,
            window=self.window,
            trigger=self.trigger,
            level="+".join(levels),
            compacted=compacted,
            kept_tool_messages=kept_tools,
            kept_turns_original=kept_turns,
            rounds_replaced=rounds_replaced,
            rounds_rebuilt=rounds_rebuilt,
            rounds_kept_original=rounds_kept_original,
            dropped_unpersisted=dropped,
            dropped_queries=dropped_queries,
            rounds=rounds_detail,
            saved_tokens=total_saved,
            source=source,
            reason=reason,
        )

    # ---------- L1 ----------

    def _placeholder_old_tools(
        self, messages: Sequence[Any], step: int
    ) -> tuple[list[dict[str, Any]], int, int]:
        """把边界之前的长 ToolMessage 正文换成占位符，原地修改并返回明细与节省量。"""
        boundary = self._keep_boundary(messages)
        calls = self._call_meta(messages)

        compacted: list[dict[str, Any]] = []
        kept = 0
        saved = 0
        for index, msg in enumerate(messages):
            if not _is_tool_message(msg):
                continue
            if index >= boundary:
                kept += 1
                continue

            content = getattr(msg, "content", "") or ""
            if not isinstance(content, str):
                content = str(content)
            if content.startswith(PLACEHOLDER_PREFIX):
                continue
            if len(content) < self.min_chars:
                kept += 1
                continue

            call_id = str(getattr(msg, "tool_call_id", "") or "")
            name, args_summary = calls.get(call_id, (getattr(msg, "name", "") or "tool", ""))
            placeholder = (
                f"{PLACEHOLDER_PREFIX}工具 {name}({args_summary}) 返回 {len(content)} 字符；"
                "返回正文已从上下文移除。参数见上方同一次工具调用，需要数据请重新调用该工具]"
            )
            msg.content = placeholder
            saved += max(0, estimate_tokens(content) - estimate_tokens(placeholder))
            compacted.append({
                "tool": name,
                "tool_call_id": call_id,
                "args": args_summary,
                "chars": len(content),
            })

        return compacted, kept, saved

    def _keep_boundary(self, messages: Sequence[Any]) -> int:
        """保留最近 keep_recent_steps 步：返回「最后一条带 tool_calls 的 AI 消息」下标。

        它之前的工具结果都属于更早的步骤，可以压；从它开始（含）不动，
        保证当前这步推理手里的材料完整。
        keep_recent_steps=0 时返回 len(messages)：什么都不保留（当前步也压）。
        """
        if self.keep_recent_steps <= 0:
            return len(messages)
        marks = [
            i for i, m in enumerate(messages)
            if getattr(m, "tool_calls", None)
        ]
        if not marks:
            return len(messages)
        keep_from = marks[-min(self.keep_recent_steps, len(marks))]
        return keep_from

    @staticmethod
    def _call_meta(messages: Sequence[Any]) -> dict[str, tuple[str, str]]:
        """tool_call_id → (工具名, 参数摘要)，用于占位符里说明「压掉的是什么」。"""
        meta: dict[str, tuple[str, str]] = {}
        for msg in messages:
            for call in getattr(msg, "tool_calls", None) or []:
                call_id = str(call.get("id") or "")
                if not call_id:
                    continue
                name = str(call.get("name") or "tool")
                summary = _args_text(call.get("args") or {}, ARGS_SUMMARY_CHARS)
                meta[call_id] = (name, summary)
        return meta

    # ---------- L2 ----------

    def _replace_rounds(
        self, messages: Sequence[Any], round_turns: Sequence[int | None] | None = None
    ) -> tuple[bool, int, int, dict[str, Any]]:
        """用会话库里的轮次逐轮替换历史段，返回 (是否改过, 保留原文轮数, 节省, 明细)。

        逐轮判、不搞一刀切：每一轮拿「库里重建版」和「上下文里那一轮的原文」比，
        这一轮重建后更小就换掉，更大就保留原文。所以：
            - 能换几轮换几轮，上限是「保留边界之前的全部轮」；
            - 某一轮 answer 特别长（重建反而变大）只影响那一轮，不会让整段放弃压缩。
        系统提示词（messages[0]）与最近 keep_recent_turns-1 轮原文任何情况下都不动。

        取行按 turn_index 精确锚定（round_turns[i]），不按位置对齐：会话里允许
        失败轮与成功轮交替出现，库里的 ok 行不再连续，按下标对齐会把别的轮的答案
        装进这一轮。没句柄（未落库）或库里的 query 与上下文里那句对不上，就保留原文。
        """
        info: dict[str, Any] = {
            "rounds_replaced": 0, "rounds_rebuilt": 0, "rounds_kept_original": 0,
            "dropped": 0, "dropped_queries": [], "reason": "", "rounds": [],
        }
        if not (self.agent_id and self.user_id and self.session_id):
            info["reason"] = "no_session_binding"
            return False, 0, 0, info

        keep_original = max(0, self.keep_recent_turns)
        history_starts = _human_indices(messages)
        # 最后一个 HumanMessage 是本轮（正在跑、还没有回答），它既不该被重建、
        # 也不该算进「保留最近 N 轮」里：否则每步都会给一个没有答案的轮做候选，
        # 明细里还会多出一条 kept_no_row。
        if not history_starts:
            info["reason"] = "history_too_short"
            return False, 0, 0, info
        current_start = history_starts[-1]
        completed = history_starts[:-1]
        if not completed:
            info["reason"] = "history_too_short"
            return False, 0, 0, info

        if keep_original > 0:
            if len(completed) < keep_original:
                # 连「最近 N 轮」都凑不满，没有比它更早的历史可压
                info["reason"] = "history_too_short"
                return False, len(completed), 0, info
            boundary = completed[-keep_original]
        else:
            boundary = current_start

        if boundary <= 1:
            info["reason"] = "history_too_short"
            return False, len(completed), 0, info

        chunks = _round_chunks(messages, boundary)
        if not chunks:
            info["reason"] = "history_too_short"
            return False, len(completed), 0, info

        rows = self._load_rows_map()

        body: list[Any] = []
        rebuilt_rounds = 0
        kept_original_rounds = 0
        missing_rows = 0
        not_smaller = 0
        saved = 0
        for i, (start, end) in enumerate(chunks):
            chunk = list(messages[start:end])
            before = count_messages(chunk)
            turn_index = None if not round_turns or i >= len(round_turns) else round_turns[i]
            row = rows.get(turn_index) if turn_index is not None else None
            detail: dict[str, Any] = {
                "round_no": i + 1, "turn_index": turn_index,
                "status": str(getattr(row, "status", "")) if row is not None else "",
                "query": _human_text(messages[start])[:QUERY_PREVIEW_CHARS],
                "before_chars": before, "after_chars": before,
                "action": "kept_no_row", "preview": "",
            }
            # 兜底校验：库里那轮的 query 必须就是上下文里这一轮问的，否则宁可不换
            same_query = row is not None and str(row.query) == _human_text(messages[start])
            if row is not None and same_query:
                candidate = [_human(str(row.query)), _answer_message(row)]
                after = count_messages(candidate)
                detail["after_chars"] = after
                if after < before:
                    body.extend(candidate)
                    rebuilt_rounds += 1
                    saved += before - after
                    detail["action"] = "rebuilt"
                    detail["preview"] = str(candidate[1].content)[:80]
                    info["rounds"].append(detail)
                    continue
                not_smaller += 1
                detail["action"] = "kept_not_smaller"
            elif row is not None:
                detail["action"] = "kept_query_mismatch"
            else:
                missing_rows += 1
            info["rounds"].append(detail)
            body.extend(chunk)
            kept_original_rounds += 1

        if rebuilt_rounds == 0:
            info["reason"] = ("rebuilt_not_smaller" if not_smaller else "no_session_rows")
            return False, len(completed), 0, info

        tail = list(messages[boundary:])   # 最近 N-1 轮原文，原样保留
        messages[:] = [*messages[:1], *body, *tail]

        info["rounds_replaced"] = rebuilt_rounds
        info["rounds_rebuilt"] = rebuilt_rounds
        info["rounds_kept_original"] = kept_original_rounds
        info["dropped"] = missing_rows
        if missing_rows:
            # 缺的那几轮库里没有（或对不上），无从还原，只能记「丢了 N 轮」用于观测
            info["dropped_queries"] = [f"（未落库的第 {i + 1} 轮）" for i in range(missing_rows)]
        return (True, kept_original_rounds + (len(completed) - len(chunks)),
                saved, info)

    def _load_rows_map(self) -> dict[int, Any]:
        """取该 session 全部轮次，按 turn_index 建表。

        不筛 status：失败轮也要重建（重建文案由 _answer_message 按 status 生成），
        这些轮往往挂着超长工具结果，正是最该压的地方。
        """
        from session.store import STATUSES, load_turns

        try:
            rows = load_turns(
                self.agent_id, self.user_id, session_id=self.session_id,
                statuses=STATUSES, db=self.session_db,
            )
        except Exception:  # noqa: BLE001 —— 压缩不许把主流程拖挂
            return {}
        return {row.turn_index: row for row in rows}


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _is_tool_message(msg: Any) -> bool:
    """按类名判断，避免 compact 层依赖 langchain 的导入（自检里也能用假对象）。"""
    return type(msg).__name__ == "ToolMessage"


def _human_indices(messages: Sequence[Any]) -> list[int]:
    """历史段里每个「轮」的起点（HumanMessage 下标），跳过 messages[0] 的 system。"""
    return [i for i, m in enumerate(messages)
            if i > 0 and type(m).__name__ == "HumanMessage"]


def _round_chunks(messages: Sequence[Any], boundary: int) -> list[tuple[int, int]]:
    """把 messages[1:boundary] 切成若干轮，返回每轮的 [start, end) 下标区间。

    一轮 = 一个 HumanMessage 到下一个 HumanMessage 之前（含中间的工具调用与返回）。
    """
    starts = [i for i, m in enumerate(messages)
              if 0 < i < boundary and type(m).__name__ == "HumanMessage"]
    chunks: list[tuple[int, int]] = []
    for idx, start in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else boundary
        chunks.append((start, end))
    return chunks


def _args_text(args: Any, limit: int) -> str:
    try:
        text = json.dumps(args, ensure_ascii=False)
    except (TypeError, ValueError):
        text = str(args)
    return text if len(text) <= limit else text[:limit] + "…"


def _human(text: str) -> Any:
    from langchain_core.messages import HumanMessage
    return HumanMessage(content=text)


def _human_text(msg: Any) -> str:
    content = getattr(msg, "content", "")
    return content if isinstance(content, str) else str(content or "")


def _answer_message(row: Any) -> Any:
    """把库里的一轮还原成 AIMessage：answer + 工具调用档案（不带返回正文）。

    失败轮（status≠ok）不还原库里的正文：error 行的 answer 是给排查看的真实原因
    （异常类名、连接错误），exhausted 行是半成品；两者都不该当历史结论喂回模型，
    只留一句状态说明。
    """
    from langchain_core.messages import AIMessage

    status = str(getattr(row, "status", "ok") or "ok")
    if status == "error":
        return AIMessage(content="（本轮未完成：服务不可用，未产出结论）")
    if status == "exhausted":
        return AIMessage(content="（本轮步数用尽，只有部分结果，未形成结论）")

    parts = [str(row.answer)]
    calls = getattr(row, "tool_calls", None) or []
    if calls:
        lines = ["", "【本轮工具调用】"]
        for c in calls:
            name = str(c.get("name") or "tool")
            args = _args_text(c.get("args") or {}, ARGS_INJECT_CHARS)
            status = str(c.get("status") or "Unknown")
            lines.append(f"- {name}({args}) → {status}")
        parts.append("\n".join(lines))
    return AIMessage(content="\n".join(parts))
