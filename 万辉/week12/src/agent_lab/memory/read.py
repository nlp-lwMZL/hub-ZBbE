"""记忆读取：偏好无条件带 + 关键词命中 → 按 token 裁 → 渲染成注入块。

- 只注入 active 条目：superseded 的旧值是陷阱，不是参考信息；
- 偏好不参与关键词召回：按相关度召回会漏掉「金额用万元」这种字面不相关的约束；
- 按 token 裁而不是按条数裁，至少保留一条；
- 每条带类型、日期、来源，末尾提示「以工具结果为准」。
"""

from __future__ import annotations

from ..harness.context import TokenCounter
from .schemas import MemoryEntry
from .store import MemoryStore

HEADER = "【长期记忆】"
TAIL = "（以上为历史记录；若与本次工具查到的结果冲突，以工具结果为准，并明确告诉用户「记忆已更正」。）"


def recall(
    store: MemoryStore,
    query: str,
    *,
    scope: str | None = None,
    budget: int = 800,
    max_items: int = 8,
    counter: TokenCounter | None = None,
) -> tuple[list[MemoryEntry], str]:
    """返回 (入选条目, 注入文本)；没有命中时返回空串。"""
    counter = counter or TokenCounter()

    prefs = [e for e in store.active_entries(scope="global") if e.kind == "preference"]
    hits = [e for e, _ in store.search(query, scope=scope, limit=max_items)]

    ordered: list[MemoryEntry] = []
    seen: set[str] = set()
    for e in prefs + hits:
        if e.id in seen:
            continue
        seen.add(e.id)
        ordered.append(e)
    if not ordered:
        return [], ""

    lines: list[str] = []
    used = 0
    chosen: list[MemoryEntry] = []
    for entry in ordered:
        line = "- " + entry.brief()
        cost = counter.count(line)
        if chosen and used + cost > budget:
            break
        lines.append(line)
        chosen.append(entry)
        used += cost

    head = f"{HEADER}（{len(chosen)} 条，约 {used} tokens）"
    block = "\n".join([head, *lines, TAIL])
    return chosen, block
