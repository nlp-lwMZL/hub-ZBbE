"""
上下文管理：预算、组装、五种策略。

这一层是本讲的主角。它只回答一个问题：**这一轮到底把哪些内容放进窗口？**

五种策略 = 一个对照组 + 四种压缩（课上要并排比）：
  none        不压缩：全量放，撞墙就撞墙（对照组，必须有，否则「省了多少」无从谈起）
  window      滑动窗口：只留最近几个单元，更早的直接丢
  truncate    硬截断：超预算就从最早开始丢，丢到装得下为止
  summary     摘要：把较早的内容压成一段摘要，再留最近几个单元的原文
  externalize 外置：工具结果落盘，窗口里只留一行可读句柄 + id，需要时用 recall_result 取回

三条实现原则：
  1. **计量与策略分开**：先算账（每块多少 token），再决定压谁。混在一起会调不清楚。
  2. **压缩必须留痕**：每次压缩都往账本里写「压了什么、丢了几条、省了多少」，
     课上和界面上都要能指着说「这一步它丢了什么」。
  3. **压完的消息序列必须仍然可用**：一次工具调用和它的结果同进同退，用户原话不丢。
     具体规则写在 ContextManager._compact 的上方，改压缩逻辑前先读那一段。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

# 压缩策略白名单。加策略要同时改这里、账本字段与界面的策略选择器，否则会出现
# 「界面能选、后端不认」的静默降级——这种问题在课堂上最难解释。
STRATEGIES = ("none", "window", "truncate", "summary", "externalize")

# 换算系数：中文约 1.4 字/token，英文数字约 2.5~3 字符/token。
# 用途仅限「预算水位判断」，不能拿来对外报账——真正的用量以接口返回的 usage 为准。
CJK_PER_TOKEN = 1.39
ASCII_PER_TOKEN = 2.86


class TokenCounter:
    """token 计数。优先用真实 tokenizer，拿不到就退回估算。

    为什么要可注入：评测要可复现的数字，必须用真 tokenizer；
    而拿不到 tokenizer 的环境（比如没装 transformers）也不能因此跑不起来，
    这时退回按字数估算，并用 `exact` 标明口径——估算的数不能和实测的数混着讲。
    """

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
            # tokenizers 库的 encode 返回 Encoding（取 .ids）；AutoTokenizer 的返回直接就是 id 列表
            return len(enc.ids) if hasattr(enc, "ids") else len(enc)
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        other = len(text) - cjk
        return max(1, int(cjk / CJK_PER_TOKEN + other / ASCII_PER_TOKEN))

    def count_json(self, obj) -> int:
        return self.count(json.dumps(obj, ensure_ascii=False))


@dataclass
class Turn:
    """一条历史。`kind` 区分普通对话与工具结果，因为压缩时两者处理方式不同：
    工具结果适合外置（原文能存），对话适合摘要（存了也没用）。

    `tool_calls` / `tool_call_id` 是为了让这一层能承接原生 function calling：
    校验规则要求 assistant 带 tool_calls、tool 带 tool_call_id，
    少了这两个字段，压缩后拼出来的消息序列会直接 400。
    """

    role: str
    content: str
    kind: str = "chat"          # chat | tool_result | summary
    tool_name: str = ""
    handle: str = ""            # 外置后的句柄 id
    tool_calls: list[dict] | None = None
    tool_call_id: str = ""

    def to_message(self) -> dict:
        m = {"role": self.role, "content": self.content}
        if self.tool_calls:
            m["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            m["tool_call_id"] = self.tool_call_id
        return m


@dataclass
class Block:
    """账本里的一行。detail 给界面显示用（比如「7 个工具」「8 条记忆」）。"""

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
    """工具结果外置的存放处。

    内存版够课堂用；接真实系统时换成写文件/对象存储，接口不变。
    句柄必须是**能读懂的一行**——只给裸 id，模型不会主动来取。
    """

    def __init__(self):
        self._data: dict[str, dict] = {}
        # 同一份原文只发一个句柄。每一轮都是拿原始历史重新组装的，
        # 不去重的话同一节年报每轮都会得到一个新句柄，页面上各轮的句柄互相对不上。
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


# 外置句柄在正文里的固定形状：[已外置 r007] 工具名：一句话…（完整内容用 recall_result("r007") 取回）
_HANDLE_RE = re.compile(r"\[已外置 (r\d+)\]")


def _handle_turn(t: Turn, hid: str) -> Turn:
    """把一条工具结果换成一行的句柄。tool_call_id 必须原样带过去：
    换了正文不等于换了这条消息，丢了这个字段，下一次请求会因为「tool 消息没有对应调用」直接 400。"""
    return Turn(
        role="tool",
        content=(f"[已外置 {hid}] {t.tool_name or '工具'}：{_one_line(t.content)}"
                 f"（完整内容用 recall_result(\"{hid}\") 取回）"),
        kind="tool_result",
        tool_name=t.tool_name,
        handle=hid,
        tool_call_id=t.tool_call_id,
    )


class ContextManager:
    """一次问答的上下文组装器。

    用法：
        cm = ContextManager(budget=64_000, strategy="externalize")
        messages, ledger = cm.build(system=..., tools=..., skills_index=...,
                                    memory_block=..., history=turns)
    账本里的数字是**估算或精确计数**，与接口返回的 usage 可能不同；
    `ledger.exact_counter` 标明这次用的是哪种。
    """

    def __init__(
        self,
        budget: int = 64_000,
        *,
        reserve: int = 4_000,          # 留给模型输出，不参与输入预算
        threshold: float = 0.80,       # 到输入预算的 80% 才开始压，避免每轮都抖
        keep_recent: int = 3,          # 窗口 / 摘要保留的最近单元数（一次调用及其结果算一个单元）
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
        # 注意不能用 `results or ResultStore()`：ResultStore 定义了 __len__，
        # 空实例是 falsy，会被悄悄换成一个新实例，外置的结果就取不到了。
        self.results = results if results is not None else ResultStore()
        self.strategy = strategy

    # ── 预算 ────────────────────────────────────────────────────────────────
    @property
    def input_budget(self) -> int:
        return self.budget - self.reserve

    @property
    def trigger(self) -> int:
        """开始压缩的水位：输入预算 × 阈值。页面上的阈值线画的就是这个数。"""
        return int(self.input_budget * self.threshold)

    # ── 组装 ────────────────────────────────────────────────────────────────
    def build(
        self,
        *,
        system: str,
        tools: list[dict] | None = None,
        skills_index: str = "",
        memory_block: str = "",
        history: list[Turn] | None = None,
    ) -> tuple[list[dict], Ledger]:
        history = list(history or [])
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

        # 先把历史整体记一笔，压完再用最终结果覆盖，账本里就能看到「压前压后」。
        before = self._tokens(history)
        history, compaction = self._compact(history, fixed, before)
        after = self._tokens(history)
        ledger.add("history", after, f"{len(history)} 条（压前 {before} tokens）")

        # 什么都没拿、没换、没摘要，就不算发生过压缩（否则界面上会出现一张空的「已压缩」说明）
        if compaction and (compaction["dropped"] or compaction["externalized"] or compaction["summarized"]):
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

        messages: list[dict] = []
        head = system
        if skills_index:
            head += "\n\n" + skills_index
        if memory_block:
            head += "\n\n" + memory_block
        messages.append({"role": "system", "content": head})
        messages.extend(t.to_message() for t in history)
        return messages, ledger

    # ── 快照 ────────────────────────────────────────────────────────────────
    def explain(self, messages: list[dict], preview_chars: int = 200) -> list[dict]:
        """把这一轮**真正发出去的消息**逐条摊开：谁、多大、开头长什么样。

        为什么不复用 build() 的返回值：build() 返回的是给接口的 messages，
        里面只有 content；而界面上要显示「这条消息多少 token、是不是句柄、能不能回取」，
        这些只有按消息再算一遍才知道。**账本记块，这里记条**，两者一起才够画图。
        """
        out: list[dict] = []
        for m in messages:
            content = m.get("content") or ""
            # system 里塞着技能索引与记忆块，短预览会把它们截掉——那正好是本讲要看的东西，
            # 所以 system 给一个更大的预览上限，其余消息仍然只取开头。
            limit = 2400 if m.get("role") == "system" else preview_chars
            item = {
                "role": m.get("role", ""),
                "tokens": self.counter.count(content),
                "chars": len(content),
                "preview": _one_line(content, limit),
            }
            if m.get("tool_calls"):
                item["tool_calls"] = [
                    tc.get("function", {}).get("name", "") for tc in m["tool_calls"]
                ]
            if m.get("tool_call_id"):
                item["tool_call_id"] = m["tool_call_id"]
            # 外置过的工具结果：正文是一行句柄，带 id，界面上要能一键回取
            hid = _HANDLE_RE.search(content)
            if hid:
                item["handle"] = hid.group(1)
            out.append(item)
        return out

    # ── 压缩 ────────────────────────────────────────────────────────────────
    #
    # 四种压缩策略共用三条规则。它们不是优化，是「压完还能不能用」的底线：
    #   1. **一次调用和它的结果是一个整体。** 模型一次可能发起多个工具调用，
    #      紧跟着的是一串 tool 消息。校验规则要求：带 tool_calls 的 assistant 消息后面，
    #      每个调用都必须有对应的 tool 结果；tool 结果前面必须有发起它的那条 assistant。
    #      所以这一组消息要么整个留下，要么整个拿掉——只拿一半，下一次请求会被接口拒绝。
    #   2. **用户原话不丢。** 问题本身只有几十个 token，拿掉它几乎省不出空间，
    #      却会让模型不知道要做什么。压缩后「模型只答了一家公司」，多半就是问题被一起拿掉了。
    #   3. **从最早的内容开始拿，够停就停。** 最近的内容对当前任务最有用。
    #   4. **模型还没读过的结果不拿，除非已经超过硬预算。** 历史末尾那一串刚返回的结果，
    #      模型一次都没读过。拿掉它们等于让模型白调用一次工具，它只能再读一遍。
    #      所以只要总量没有超过「预算 − 预留」，这一轮就允许暂时高于压缩起点，下一轮再压。
    #
    # 下文把「一条普通消息」或「一次调用 + 它的全部结果」叫作一个**单元**，拿取都以单元为单位。

    @staticmethod
    def _units(history: list[Turn]) -> list[list[int]]:
        """把历史按下标切成单元。

        只看角色顺序、不看 tool_calls 字段：录下来的轨迹回放时 tool_calls 已经被裁掉，
        但「assistant 后面紧跟一串 tool」这个形状还在。规则必须对实时循环和回放一视同仁，
        否则重放算出来的账和真实运行对不上。
        """
        units: list[list[int]] = []
        i, n = 0, len(history)
        while i < n:
            j = i + 1
            if history[i].role == "assistant" or history[i].role == "tool":
                while j < n and history[j].role == "tool":
                    j += 1
            units.append(list(range(i, j)))
            i = j
        return units

    def _tokens(self, turns: list[Turn]) -> int:
        return sum(self.counter.count(t.content) for t in turns)

    def _drop_until_fits(self, history: list[Turn], units: list[list[int]], fits,
                         over_hard, fresh_ids: set = frozenset()) -> tuple[list[Turn], int]:
        """按单元从最早开始拿掉，直到装得下为止。

        两类内容不轻易拿：用户原话所在的单元永远不拿；模型还没读过的结果（fresh_ids）
        只有在拿掉其他一切仍然超过硬预算时才拿。返回 (剩下的历史, 拿掉的消息条数)。
        """
        removed: set[int] = set()

        def left() -> list[Turn]:
            return [history[i] for i in range(len(history)) if i not in removed]

        def pinned(u) -> bool:
            return len(u) == 1 and history[u[0]].role == "user"

        # 第一轮：只拿已经读过的内容
        for u in units:
            if fits(left()):
                return left(), len(removed)
            if pinned(u) or any(id(history[i]) in fresh_ids for i in u):
                continue
            removed.update(u)
        # 第二轮：连硬预算都超了，才轮到刚返回的结果（仍然不拿用户原话）
        for u in units:
            if fits(left()) or not over_hard(left()):
                break
            if pinned(u):
                continue
            removed.update(u)
        return left(), len(removed)

    def _compact(self, history: list[Turn], fixed: dict[str, int], before: int):
        """按策略压缩，返回 (新历史, 这次压缩的记录)。没发生压缩时记录是空字典。

        记录里有三项：dropped（整个拿掉的消息条数）、externalized（换成句柄的条数）、
        summarized（有没有生成摘要）。

        注意固定开销（system/tools/skills/memory）**不参与压缩**：
        它们本来就该常驻，压它们等于把能力关掉——课上要强调这条边界。
        """
        if self.strategy == "none" or not history:
            return history, {}

        fixed_total = sum(fixed.values())

        def fits(turns: list[Turn]) -> bool:
            return fixed_total + self._tokens(turns) <= self.trigger

        if fits(history):
            return history, {}

        units = self._units(history)
        # 历史末尾那一串刚返回的结果，连同发起它们的那条 assistant，模型都还没读过
        n = len(history)
        fresh_from = n
        while fresh_from > 0 and history[fresh_from - 1].kind == "tool_result":
            fresh_from -= 1
        fresh_ids = {id(history[i]) for i in range(max(fresh_from - 1, 0), n)} if fresh_from > 0 else set()

        def over_hard(turns: list[Turn]) -> bool:
            return fixed_total + self._tokens(turns) > self.input_budget
        if self.strategy == "window":
            # 「轮」指模型的一轮调用：一次调用 + 它返回的结果。
            # 只保留最近 keep_recent 轮调用，以及它们之后的内容；更早的调用与回答直接丢，
            # 不管还剩多少空间——这正是它和「装得下就留」的硬截断的区别。用户原话不在丢弃之列。
            calls = [u for u in units if any(history[i].role == "tool" for i in u)]
            first_keep = calls[-self.keep_recent][0] if self.keep_recent and len(calls) > self.keep_recent else 0
            keep = {i for i in range(len(history))
                    if i >= first_keep or history[i].role == "user"}
            shrunk = [history[i] for i in range(len(history)) if i in keep]
            dropped = len(history) - len(shrunk)
            kept, dropped_more = self._drop_until_fits(shrunk, self._units(shrunk), fits,
                                                       over_hard, fresh_ids)
            return kept, {"dropped": dropped + dropped_more, "externalized": 0, "summarized": False}

        if self.strategy == "truncate" or self.strategy == "summary":
            if self.strategy == "summary" and self.summarizer is not None:
                recent_ids = {id(u) for u in units[-self.keep_recent:]}
                old = [u for u in units
                       if id(u) not in recent_ids and not (len(u) == 1 and history[u[0]].role == "user")]
                if old:
                    # 有可以摘要的旧内容：旧的非用户消息压成一段，其余原样保留。
                    text = "\n".join(f"{history[i].role}: {history[i].content}" for u in old for i in u)
                    summary = (self.summarizer(text) or "").strip() or "（摘要为空）"
                    keep_idx = [i for u in units for i in u
                                if id(u) in recent_ids or (len(u) == 1 and history[u[0]].role == "user")]
                    kept = [Turn(role="system", content="【前情摘要】" + summary, kind="summary")]
                    kept += [history[i] for i in keep_idx]
                    dropped = sum(len(u) for u in old)
                    # 摘要之后还超，就继续从最近的内容里拿——摘要不是万能的，
                    # 它只是把「很多内容」换成「一小段」。摘要本身排在最后拿。
                    kept_units = self._units(kept)
                    kept, dropped_more = self._drop_until_fits(
                        kept, kept_units[1:] + kept_units[:1], fits, over_hard, fresh_ids)
                    return kept, {"dropped": dropped + dropped_more, "externalized": 0, "summarized": True}
                # 没有可摘要的旧内容（比如只有一次刚返回、模型还没看过的调用）：
                # 落到下面的截断路径，绝不因为「没东西可摘要」就原样放行。
            # 没给摘要器、或摘要策略无事可做时，都按硬截断处理：
            # 「选了摘要却没生效」不能变成一条查不出来的静默问题。
            kept, dropped = self._drop_until_fits(history, units, fits, over_hard, fresh_ids)
            return kept, {"dropped": dropped, "externalized": 0, "summarized": False}

        if self.strategy == "externalize":
            return self._externalize(history, fits, over_hard)

        return history, {}

    def _externalize(self, history: list[Turn], fits, over_hard) -> tuple[list[Turn], dict]:
        """把工具结果的原文换成句柄，原文进 ResultStore 等着被 recall_result 取回。

        只动 `kind == "tool_result"` 的条目：对话里的用户原话不能外置，
        那是需求本身——把需求外置掉，模型就不知道要干什么了。

        外置分两步：**模型已经读过的结果，从最早的开始换成句柄，装得下就停；
        还没看过的，只在超过硬预算时才换**。

        历史末尾那一串刚返回的结果，模型一次都没读过——如果先把它们换成句柄，
        模型请求了一次工具，拿回来的却只是一行「[已外置 …]」，等于白调用，
        还会让它根据句柄开头的几十个字去猜后面的内容。

        为什么是「装得下就停」，而不是把读过的结果全部换成句柄：
        模型的工作方式是「这一轮读到、下一轮引用」。全部换成句柄的话，它刚读过的内容
        到下一轮就只剩一行开头，只好再取回一遍；取回的内容再被换成句柄，循环往复，
        步数很快用完（真实模型下实测过：第三问就答不出来）。
        从最早的开始换、换到装得下为止，最近读过的内容留在窗口里，更早的随时可以用
        recall_result 取回——省下的 token 少一些，但对话能继续做下去。
        """
        cur = list(history)
        n = len(history)
        fresh_from = n
        while fresh_from > 0 and history[fresh_from - 1].kind == "tool_result":
            fresh_from -= 1

        def is_target(i: int) -> bool:
            t = history[i]
            return t.kind == "tool_result" and not t.handle

        externalized = 0
        for i in range(fresh_from):              # 已经读过的：从最早的开始换，装得下就停
            if fits(cur):
                break
            if not is_target(i):
                continue
            t = history[i]
            cur[i] = _handle_turn(t, self.results.put(t.tool_name, t.content))
            externalized += 1
        # 没被换成句柄的刚返回结果（以及发起它们的那条 assistant）仍是原来的对象
        fresh_ids = {id(history[i]) for i in range(max(fresh_from - 1, 0), n)} if fresh_from > 0 else set()
        for i in range(fresh_from, n):           # 刚返回的：连硬预算都超了，才轮到它们
            if not over_hard(cur) or not is_target(i):
                continue
            t = history[i]
            cur[i] = _handle_turn(t, self.results.put(t.tool_name, t.content))
            externalized += 1

        # 外置后仍超预算，再按单元从最早开始拿——外置只解决「原文占地方」，
        # 不解决「轮次太多」。
        kept, dropped = self._drop_until_fits(cur, self._units(cur), fits, over_hard, fresh_ids)
        return kept, {"dropped": dropped, "externalized": externalized, "summarized": False}
