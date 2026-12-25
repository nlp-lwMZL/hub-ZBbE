"""
记忆条目的数据结构。

设计要点（为什么长这样）：
  1. **每条都必须能指回来源**（`source`）——课上要讲「四道闸」，这是第一道。
     指不到来源的条目，事后既不能核，也不能删，等于无法治理。
  2. **用 `key` 做冲突判定的锚**，不用文本相似度。文本相似度判冲突会抖，
     key 是人能看懂的约定（如 `pref.unit`、`fact.002368.2024.营收`），出问题能一眼找出来。
  3. **`status` 只有 active / superseded / expired 三种**，不做软删除标记位的大杂烩：
     状态越少，注入时越不容易漏判（漏判一条 superseded 的旧偏好，就会一直用错口径）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

# 四类条目：事实 / 偏好 / 决定 / 任务。
# 为什么要分类而不是一律当文本：注入时按类型给不同权重（偏好必须全带，任务只带未完成的），
# 分类是让「预算内先带谁」这件事有依据。
KINDS = ("fact", "preference", "decision", "task")

# 状态三态
STATUS_ACTIVE = "active"
STATUS_SUPERSEDED = "superseded"
STATUS_EXPIRED = "expired"


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class Candidate:
    """从对话里提取出来、还没过闸的候选条目。

    注意它**没有 id、没有 status**：这两样是入库时才有的。
    提取器只负责「我认为这句值得记」，能不能记由 write.py 的四道闸判。
    """

    kind: str
    key: str
    text: str
    scope: str = "global"          # global / 公司代码 / 公司代码:年份
    source: str = ""               # msg:42 / tool:call_7，空 = 不允许入库
    confidence: float = 0.0        # < 0.6 只进审计日志


@dataclass
class MemoryEntry:
    """入库后的条目。md 日志与 SQLite 里的行都用这个结构。"""

    kind: str
    key: str
    text: str
    scope: str = "global"
    source: str = ""
    confidence: float = 0.0
    created_at: str = field(default_factory=now_iso)
    valid_from: str = field(default_factory=now_iso)   # 这条从什么时候开始算数
    supersedes: str = ""                                # 被它取代的旧条目 id
    status: str = STATUS_ACTIVE
    id: str = ""

    def brief(self) -> str:
        """注入上下文时的一行摘要：带类型、带时间、带来源。

        为什么要带时间：一个月前的偏好可能已经变了。带时间的断言允许被质疑，
        不带时间的断言只能被相信。
        """
        return f"[{self.kind}] {self.text}（记于 {self.created_at[:10]}，来源 {self.source or '未知'}）"


def is_valid_kind(kind: str) -> bool:
    return kind in KINDS
