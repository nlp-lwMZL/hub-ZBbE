"""
记忆读取：召回 → 打分 → 预算裁剪 → 渲染成注入块。

三个决定都在这里定，课上要逐条讲：

1. **只注入 active 条目**。superseded 的旧值不是「参考信息」，是**陷阱**——
   模型看到两个相反的偏好，会挑一个照做，挑哪个不由你决定。
2. **按预算裁，不按条数裁**。条数固定会让「一条长决定」把其余全挤掉；
   按 token 裁才能守住窗口。
3. **注入要可被质疑**：每条带日期与来源，末尾给一句「以工具结果为准」。
   不带日期的断言只能被相信，带了日期的断言可以被查。

这里不做的事：不做向量召回。条目几十条，关键词命中 + 时效衰减就够；
上千条再谈向量——和「不上 ANN」「不上 FTS5」是同一个判断。
"""

from __future__ import annotations

from memory.schemas import MemoryEntry
from memory.store import MemoryStore
from harness.context import TokenCounter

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
    """返回 (入选条目, 注入文本)。没有命中就返回空串，不返回一个空标题。

    偏好是**无条件带**的，不参与关键词召回：用户说「金额用万元」，
    下一句问「茅台多少钱」时也得遵守——按关键词匹配就会漏，因为它俩字面不相关。
    这是实测发现的一个坑：按相关度召回，偏好遵循率会掉到 0。
    """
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
        # 至少放一条：一条都放不下说明预算给小了，这时候应该报错让人调，
        # 而不是悄悄返回空记忆——那会让「记忆没生效」变成一个查不出的现象。
        if chosen and used + cost > budget:
            break
        lines.append(line)
        chosen.append(entry)
        used += cost

    head = f"{HEADER}（{len(chosen)} 条，约 {used} tokens）"
    block = "\n".join([head, *lines, TAIL])
    return chosen, block
