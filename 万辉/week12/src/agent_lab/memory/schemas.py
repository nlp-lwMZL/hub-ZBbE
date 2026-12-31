"""记忆条目的数据结构。

四类条目（KINDS）、三种状态（active / superseded / expired）。
Candidate 是从对话里提取、还没过闸的候选；MemoryEntry 是入库后的条目。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

KINDS = ("fact", "preference", "decision", "task")

STATUS_ACTIVE = "active"
STATUS_SUPERSEDED = "superseded"
STATUS_EXPIRED = "expired"


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class Candidate:
    kind: str
    key: str
    text: str
    scope: str = "global"
    source: str = ""
    confidence: float = 0.0


@dataclass
class MemoryEntry:
    kind: str
    key: str
    text: str
    scope: str = "global"
    source: str = ""
    confidence: float = 0.0
    created_at: str = field(default_factory=now_iso)
    valid_from: str = field(default_factory=now_iso)
    supersedes: str = ""
    status: str = STATUS_ACTIVE
    id: str = ""

    def brief(self) -> str:
        """注入上下文时的一行摘要：带类型、带时间、带来源。"""
        return f"[{self.kind}] {self.text}（记于 {self.created_at[:10]}，来源 {self.source or '未知'}）"


def is_valid_kind(kind: str) -> bool:
    return kind in KINDS
