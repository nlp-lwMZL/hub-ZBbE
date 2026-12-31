"""上下文管理：预算、组装、五种压缩策略。

每种策略回答同一个问题：**这一轮到底把哪些内容放进窗口？**
  none        不压缩（对照组）
  window      滑动窗口：只留最近 keep_recent 轮调用，更早的丢
  truncate    硬截断：超预算就从最早开始丢，丢到装得下为止
  summary     摘要：早期内容压成一段摘要；没有 summarizer 时退化成 truncate
  externalize 外置：工具原文换成一行句柄，需要时用 recall_result 取回

四条底线（改压缩逻辑前先读）：
  1. 固定开销（system / tools / skills / memory）不参与压缩；
  2. 一次工具调用和它的全部结果同进同退，用户原话永不丢弃；
  3. 从最早的内容开始拿，够停就停；
  4. 历史末尾刚返回、模型还没读过的结果不提前拿——只在超过硬预算（budget - reserve）时才拿；
     外置策略同理：已读过的从最早的开始换，刚返回的最后才轮。
消息就是 OpenAI chat 格式的 dict（system/user/assistant/tool，带 tool_calls 与 tool_call_id）。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

STRATEGIES = ("none", "window", "truncate", "summary", "externalize")

CJK_PER_TOKEN = 1.39
ASCII_PER_TOKEN = 2.86


class TokenCounter:
    """token 计数：可注入真实 tokenizer，拿不到就按字数估算（exact 标明口径）。"""

    def __init__(self, tokenizer=None):
        self._tok = tokenizer

    @property
    def exact(self) -> bool:
        return self._tok is not None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._tok is not None:
            enc = self._tok.encode(text, add_special_tokens=False)
            return len(enc.ids) if hasattr(enc, "ids") else len(enc)
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        other = len(text) - cjk
        return max(1, int(cjk / CJK_PER_TOKEN + other / ASCII_PER_TOKEN))

    def count_json(self, obj) -> int:
        return self.count(json.dumps(obj, ensure_ascii=False))


@dataclass
class Block:
    name: str
    tokens: int
    detail: str = ""


@dataclass
class Ledger:
    blocks: list[Block] = field(default_factory=list)
    total: int = 0
    budget: int = 0
    strategy: str = "none"
    compacted: bool = False
    actions: list[dict] = field(default_factory=list)
    exact_counter: bool = False

    def add(self, name: str, tokens: int, detail: str = "") -> None:
        self.blocks.append(Block(name, tokens, detail))
        self.total += tokens

    def to_dict(self) -> dict:
        return {
            "blocks": [{"name": b.name, "tokens": b.tokens, "detail": b.detail} for b in self.blocks],
            "total": self.total,
            "budget": self.budget,
            "ratio": round(self.total / self.budget, 4) if self.budget else 0.0,
            "strategy": self.strategy,
            "compacted": self.compacted,
            "actions": self.actions,
            "exact_counter": self.exact_counter,
        }


class ResultStore:
    """外置工具原文的存放处（进程内存版）。同一份原文按 (工具, 内容) 去重，永远同一个句柄。"""

    def __init__(self):
        self._data: dict[str, dict] = {}
        self._index: dict[tuple, str] = {}
        self._seq = 0

    def put(self, tool_name: str, content: str) -> str:
        key = (tool_name, content)
        hid = self._index.get(key)
        if hid:
            return hid
        self._seq += 1
        hid = f"r{self._seq:03d}"
        self._data[hid] = {"tool": tool_name, "content": content}
        self._index[key] = hid
        return hid

    def get(self, hid: str) -> dict | None:
        return self._data.get(hid)

    def __len__(self) -> int:
        return len(self._data)


def _one_line(text: str, limit: int = 60) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    return flat[:limit] + ("…" if len(flat) > limit else "")


_HANDLE_RE = re.compile(r"\[已外置 (r\d+)\]")


def _handle_message(msg: dict, hid: str, tool_name: str) -> dict:
    """把一条 tool 消息换成一行的句柄；tool_call_id 必须原样保留，否则下一次请求 400。"""
    out = dict(msg)
    out["content"] = (
        f"[已外置 {hid}] {tool_name or '工具'}：{_one_line(msg.get('content') or '')}"
        f"（完整内容用 recall_result(\"{hid}\") 取回）"
    )
    return out


def _role(msg: dict) -> str:
    return msg.get("role") or ""


class ContextManager:
    """每一轮发给模型的 messages 都由这里组装，压不压缩、压谁都在这一处。"""

    def __init__(
        self,
        budget: int = 64_000,
        *,
        reserve: int = 4_000,
        threshold: float = 0.80,
        keep_recent: int = 3,
        counter: TokenCounter | None = None,
        summarizer: Callable[[str], str] | None = None,
        results: ResultStore | None = None,
        strategy: str = "none",
    ):
        if strategy not in STRATEGIES:
            raise ValueError(f"未知策略 {strategy}，可选 {STRATEGIES}")
        self.budget = budget
        self.reserve = reserve
        self.threshold = threshold
        self.keep_recent = keep_recent
        self.counter = counter or TokenCounter()
        self.summarizer = summarizer
        self.results = results if results is not None else ResultStore()
        self.strategy = strategy

    @property
    def input_budget(self) -> int:
        return self.budget - self.reserve

    @property
    def trigger(self) -> int:
        return int(self.input_budget * self.threshold)

    # ── 组装 ────────────────────────────────────────────────────────────────
    def build(
        self,
        *,
        system: str,
        tools: list[dict] | None = None,
        skills_index: str = "",
        memory_block: str = "",
        history: list[dict] | None = None,
    ) -> tuple[list[dict], Ledger]:
        history = [dict(m) for m in (history or [])]
        ledger = Ledger(budget=self.budget, strategy=self.strategy,
                        exact_counter=self.counter.exact)

        fixed = {
            "system": self.counter.count(system),
            "tools": self.counter.count_json(tools) if tools else 0,
            "skills": self.counter.count(skills_index),
            "memory": self.counter.count(memory_block),
        }
        for name, tk in fixed.items():
            ledger.add(name, tk)

        before = self._tokens(history)
        history, compaction = self._compact(history, fixed, before)
        after = self._tokens(history)
        ledger.add("history", after, f"{len(history)} 条（压前 {before} tokens）")

        if compaction and (
            compaction["dropped"] or compaction["externalized"] or compaction["summarized"]
        ):
            ledger.compacted = True
            ledger.actions.append({
                "strategy": self.strategy,
                "history_before": before,
                "history_after": after,
                "turns_dropped": compaction["dropped"],
                "externalized": compaction["externalized"],
                "summarized": compaction["summarized"],
                "saved": before - after,
            })

        head = system
        if skills_index:
            head += "\n\n" + skills_index
        if memory_block:
            head += "\n\n" + memory_block
        messages: list[dict] = [{"role": "system", "content": head}]
        messages.extend(history)
        return messages, ledger

    # ── 快照 ────────────────────────────────────────────────────────────────
    def explain(self, messages: list[dict], preview_chars: int = 200) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            content = m.get("content") or ""
            limit = 2400 if _role(m) == "system" else preview_chars
            item = {
                "role": _role(m),
                "tokens": self.counter.count(content),
                "chars": len(content),
                "preview": _one_line(content, limit),
                # 轨迹页要能展开看这一轮真正发出去的原文（system / 记忆 / 历史 / 工具结果）
                "content": content,
            }
            if m.get("tool_calls"):
                item["tool_calls"] = [
                    (tc.get("function") or {}).get("name", "") for tc in m["tool_calls"]
                ]
            if m.get("tool_call_id"):
                item["tool_call_id"] = m["tool_call_id"]
            hid = _HANDLE_RE.search(content)
            if hid:
                item["handle"] = hid.group(1)
            out.append(item)
        return out

    # ── 压缩 ────────────────────────────────────────────────────────────────
    @staticmethod
    def _units(history: list[dict]) -> list[list[int]]:
        """把历史切成单元：一条普通消息，或一次 assistant(tool_calls) + 它后面一串 tool 结果。"""
        units: list[list[int]] = []
        i, n = 0, len(history)
        while i < n:
            j = i + 1
            if _role(history[i]) in ("assistant", "tool"):
                while j < n and _role(history[j]) == "tool":
                    j += 1
            units.append(list(range(i, j)))
            i = j
        return units

    def _tokens(self, msgs: list[dict]) -> int:
        return sum(self.counter.count(m.get("content") or "") for m in msgs)

    def _drop_until_fits(self, history: list[dict], units: list[list[int]], fits,
                         over_hard, fresh_ids: set = frozenset()) -> tuple[list[dict], int]:
        removed: set[int] = set()

        def left() -> list[dict]:
            return [history[i] for i in range(len(history)) if i not in removed]

        def pinned(u) -> bool:
            return len(u) == 1 and _role(history[u[0]]) == "user"

        for u in units:
            if fits(left()):
                return left(), len(removed)
            if pinned(u) or any(id(history[i]) in fresh_ids for i in u):
                continue
            removed.update(u)
        for u in units:
            if fits(left()) or not over_hard(left()):
                break
            if pinned(u):
                continue
            removed.update(u)
        return left(), len(removed)

    @staticmethod
    def _fresh_ids(history: list[dict]) -> tuple[int, set]:
        """末尾刚返回的一串 tool 结果连同发起它的 assistant 都算「模型还没读过」。"""
        n = len(history)
        fresh_from = n
        while fresh_from > 0 and _role(history[fresh_from - 1]) == "tool":
            fresh_from -= 1
        fresh_ids = (
            {id(history[i]) for i in range(max(fresh_from - 1, 0), n)}
            if fresh_from > 0 else set()
        )
        return fresh_from, fresh_ids

    def _compact(self, history: list[dict], fixed: dict[str, int], before: int):
        if self.strategy == "none" or not history:
            return history, {}

        fixed_total = sum(fixed.values())

        def fits(msgs: list[dict]) -> bool:
            return fixed_total + self._tokens(msgs) <= self.trigger

        if fits(history):
            return history, {}

        units = self._units(history)
        fresh_from, fresh_ids = self._fresh_ids(history)

        def over_hard(msgs: list[dict]) -> bool:
            return fixed_total + self._tokens(msgs) > self.input_budget

        if self.strategy == "window":
            calls = [u for u in units if any(_role(history[i]) == "tool" for i in u)]
            first_keep = (
                calls[-self.keep_recent][0]
                if self.keep_recent and len(calls) > self.keep_recent else 0
            )
            keep = {i for i in range(len(history))
                    if i >= first_keep or _role(history[i]) == "user"}
            shrunk = [history[i] for i in range(len(history)) if i in keep]
            dropped = len(history) - len(shrunk)
            kept, dropped_more = self._drop_until_fits(
                shrunk, self._units(shrunk), fits, over_hard, fresh_ids)
            return kept, {"dropped": dropped + dropped_more, "externalized": 0,
                          "summarized": False}

        if self.strategy in ("truncate", "summary"):
            if self.strategy == "summary" and self.summarizer is not None:
                recent_ids = {id(u) for u in units[-self.keep_recent:]}
                old = [u for u in units
                       if id(u) not in recent_ids
                       and not (len(u) == 1 and _role(history[u[0]]) == "user")]
                if old:
                    text = "\n".join(
                        f"{_role(history[i])}: {history[i].get('content') or ''}"
                        for u in old for i in u
                    )
                    summary = (self.summarizer(text) or "").strip() or "（摘要为空）"
                    keep_idx = [
                        i for u in units for i in u
                        if id(u) in recent_ids
                        or (len(u) == 1 and _role(history[u[0]]) == "user")
                    ]
                    kept = [{"role": "system", "content": "【前情摘要】" + summary}]
                    kept += [history[i] for i in keep_idx]
                    dropped = sum(len(u) for u in old)
                    kept_units = self._units(kept)
                    kept, dropped_more = self._drop_until_fits(
                        kept, kept_units[1:] + kept_units[:1], fits, over_hard, fresh_ids)
                    return kept, {"dropped": dropped + dropped_more,
                                  "externalized": 0, "summarized": True}
            kept, dropped = self._drop_until_fits(history, units, fits, over_hard, fresh_ids)
            return kept, {"dropped": dropped, "externalized": 0, "summarized": False}

        if self.strategy == "externalize":
            return self._externalize(history, fits, over_hard)

        return history, {}

    def _externalize(self, history: list[dict], fits, over_hard) -> tuple[list[dict], dict]:
        # 浅拷贝列表：没被换掉的条目与 history 共享对象，fresh_ids 的身份判断才成立
        cur = list(history)
        n = len(history)
        fresh_from, fresh_ids = self._fresh_ids(history)
        tool_names = _tool_names_by_call_id(history)

        def is_target(i: int) -> bool:
            m = history[i]
            return _role(m) == "tool" and not _HANDLE_RE.search(m.get("content") or "")

        externalized = 0
        for i in range(fresh_from):
            if fits(cur):
                break
            if not is_target(i):
                continue
            m = history[i]
            tname = tool_names.get(m.get("tool_call_id", ""), "")
            cur[i] = _handle_message(m, self.results.put(tname, m.get("content") or ""), tname)
            externalized += 1
        for i in range(fresh_from, n):
            if not over_hard(cur) or not is_target(i):
                continue
            m = history[i]
            tname = tool_names.get(m.get("tool_call_id", ""), "")
            cur[i] = _handle_message(m, self.results.put(tname, m.get("content") or ""), tname)
            externalized += 1

        kept, dropped = self._drop_until_fits(
            cur, self._units(cur), fits, over_hard, fresh_ids)
        return kept, {"dropped": dropped, "externalized": externalized, "summarized": False}


def _tool_names_by_call_id(history: list[dict]) -> dict[str, str]:
    names: dict[str, str] = {}
    for m in history:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if tc.get("id"):
                names[tc["id"]] = fn.get("name") or ""
    return names
