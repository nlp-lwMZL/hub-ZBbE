"""
记忆写入：提取 → 四道闸 → 落库 → 审计。

为什么要「四道闸」而不是「提取完就存」：
  实测（探针）发现，**事实类记忆写错不怕**——工具结果会兜回来；
  **偏好类记忆写错会一路错到底**，因为没有任何工具会纠正「用户喜欢用万元」这句话。
  所以写入阶段就要拦，而不是等回答问题出错了再查。

四道闸的顺序是刻意的：
  1. 来源（能不能指回某一轮）——指不回去的，事后既不能核也不能删；
  2. 置信（提取器有多确定）——不确定的先别进；
  3. 敏感（身份/账户/口令）——这类东西本来就不该落盘；
  4. 冲突（同 key 已有条目）——不拒绝，改成 supersede，保留历史。
  前三道是「拒」，第四道是「替」。区分开，学生才不会以为治理就是删数据。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from memory.schemas import (
    Candidate,
    MemoryEntry,
    is_valid_kind,
)
from memory.store import MemoryStore

# 来源必须长这样：msg:12（第 12 条消息）或 tool:call_7（第 7 次工具调用）。
# 用固定前缀而不是自由文本，是为了让「指回去」这件事可校验、可脚本检查。
SOURCE_RE = re.compile(r"^(msg|tool):[A-Za-z0-9_\-]+$")

# 不该落盘的几类：证件号、长数字串（卡号/账号）、口令类关键词。
# 宁可漏拦一个，也不要把用户隐私写进 md 日志——md 是要给人看的、要进 git 的。
SENSITIVE = [
    re.compile(r"\d{17}[\dXx]"),                       # 身份证
    re.compile(r"\b\d{16,19}\b"),                      # 银行卡 / 账号
    re.compile(r"(密码|口令|验证码|CVV|私钥)"),
]

MIN_CONFIDENCE = 0.6

EXTRACT_PROMPT = """你是记忆提取器。从下面这段对话里，找出**以后还用得上**的信息。

只提取四类（kind 必须是其中之一）：
- fact        已查证的事实（数字、关系），必须来自工具结果，不能是你推的
- preference  用户明确说出的偏好（口径、单位、格式、边界）
- decision    用户做过的取舍或结论
- task        用户还没做完的事

硬规则：
1. 每条必须给 source，**只有两种合法写法**：
   - 用户说的：`msg:<对话里的序号>`，例如 `msg:3`
    - 工具查到的：`tool:<工具名>`，例如 `tool:search_report`
    **不要写数据来源**（如 `tool:年报`、`tool:巨潮资讯网`），来源是「哪一次调用」，不是「数据出自哪里」。
2. 推测、猜测、"用户可能想……"一律**不要提取**。
3. 不确定就给低 confidence（0~1）；低于 0.6 会被拒绝，这是正常的。
4. key 用点号分段、稳定可读，例如 `pref.unit`、`fact.002368.2024.营收`。
5. 只输出 JSON 数组，不要解释。没有可提取的就输出 []。

每条格式：
{"kind":"preference","key":"pref.unit","text":"金额一律用万元","scope":"global",
 "source":"msg:3","confidence":0.9}

对话：
{dialog}
"""


@dataclass
class GateResult:
    candidate: Candidate
    verdict: str          # accepted | rejected | superseded
    gate: str             # source | confidence | sensitive | conflict | ok
    reason: str = ""
    entry: MemoryEntry | None = None

    def to_audit(self) -> dict:
        return {
            "verdict": self.verdict,
            "gate": self.gate,
            "kind": self.candidate.kind,
            "key": self.candidate.key,
            "source": self.candidate.source,
            "confidence": round(self.candidate.confidence, 2),
            "reason": self.reason,
            "text": self.candidate.text[:80],
        }


class MemoryWriter:
    def __init__(self, store: MemoryStore, audit_path: Path | None = None,
                 min_confidence: float = MIN_CONFIDENCE):
        self.store = store
        self.audit_path = Path(audit_path) if audit_path else store.db_path.parent / "audit.jsonl"
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self.min_confidence = min_confidence

    # ── 四道闸 ──────────────────────────────────────────────────────────────
    def gate(self, c: Candidate) -> GateResult:
        if not is_valid_kind(c.kind):
            return GateResult(c, "rejected", "sensitive", f"未知类型 {c.kind}")
        if not SOURCE_RE.match(c.source or ""):
            return GateResult(c, "rejected", "source", "来源无法指回某一轮")
        if c.confidence < self.min_confidence:
            return GateResult(c, "rejected", "confidence",
                              f"置信 {c.confidence:.2f} < {self.min_confidence}")
        for pat in SENSITIVE:
            if pat.search(c.text):
                return GateResult(c, "rejected", "sensitive", "疑似身份/账户/口令信息")
        if not c.text.strip():
            return GateResult(c, "rejected", "sensitive", "正文为空")

        # 冲突检测要按 key 精确查，不能靠「像不像」：相似度判冲突会误杀，
        # 而且杀错了没有任何提示，是最难查的一类 bug。
        old_same_key = [e for e in self.store.active_entries() if e.key == c.key]
        entry = MemoryEntry(
            kind=c.kind, key=c.key, text=c.text.strip(), scope=c.scope or "global",
            source=c.source, confidence=c.confidence,
        )
        if old_same_key:
            entry.supersedes = old_same_key[-1].id
            return GateResult(c, "superseded", "conflict",
                              f"取代 {entry.supersedes}", entry)
        return GateResult(c, "accepted", "ok", "", entry)

    # ── 写入 ────────────────────────────────────────────────────────────────
    def write(self, cands: list[Candidate]) -> list[GateResult]:
        results: list[GateResult] = []
        for c in cands:
            r = self.gate(c)
            if r.entry is not None:
                self.store.add_entry(r.entry)
            results.append(r)
            self._audit(r)
        return results

    def _audit(self, r: GateResult) -> None:
        """被拒的也要留痕。

        没有这条，学生看不到「哪条被哪道闸拦了」，界面上就只剩「记忆里没有」，
        分不清是「没提取到」还是「被拒了」——这两种情况排查方向完全不同。
        """
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r.to_audit(), ensure_ascii=False) + "\n")

    # ── 提取 ────────────────────────────────────────────────────────────────
    def extract(self, messages: list[dict], llm_call: Callable[[str], str]) -> list[Candidate]:
        """让模型从对话里提候选条目。

        llm_call 是注入的「接收 prompt、返回文本」函数：测试时给假的，运行时给真模型。
        这样提取逻辑本身可以离线测，不用连着 API 调。
        """
        dialog = "\n".join(
            f"[{i}] {m['role']}: {m['content'][:500]}" for i, m in enumerate(messages)
        )
        try:
            raw = llm_call(EXTRACT_PROMPT.replace("{dialog}", dialog))
        except Exception as e:                        # 模型挂了不该把整轮对话带崩
            self._audit(GateResult(
                Candidate(kind="fact", key="", text="", source="", confidence=0.0),
                "rejected", "extract", f"提取调用失败：{type(e).__name__}"))
            return []

        items = _parse_json_array(raw)
        out: list[Candidate] = []
        for it in items:
            try:
                out.append(Candidate(
                    kind=str(it.get("kind", "")).strip(),
                    key=str(it.get("key", "")).strip(),
                    text=str(it.get("text", "")).strip(),
                    scope=str(it.get("scope", "global")).strip() or "global",
                    source=str(it.get("source", "")).strip(),
                    confidence=float(it.get("confidence", 0) or 0),
                ))
            except (TypeError, ValueError):
                continue                               # 单条坏掉就跳过，不影响其它
        return out


def _parse_json_array(raw: str) -> list[dict]:
    """从模型输出里抠出 JSON 数组。

    模型经常把 JSON 包在 ```json 围栏里，或者前后带一句解释。直接 json.loads 会失败，
    所以先去掉围栏再定位第一个 [ ... ]。这不是「优雅」，是必须——否则提取成功率会被
    格式问题吞掉，而它跟记忆质量毫无关系。
    """
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return []
    return [x for x in data if isinstance(x, dict)]
