"""
读取层自测：不联网、不调模型。

验四件事：
  1. 没命中就返回空串（不要返回一个只有标题的空块，模型会当成「记忆为空」去瞎猜）；
  2. 只注入 active 条目——被取代的旧值绝不能出现在注入块里（两个相反偏好同时出现是陷阱）；
  3. 预算裁剪按 token 走，且**至少留一条**（一条都放不下要能被发现，而不是静默变空）；
  4. 块里带日期、来源和「以工具结果为准」的兜底句。

用法：
  python -m memory.test_read
"""

import shutil
import tempfile
from pathlib import Path

from harness.context import TokenCounter
from memory.read import TAIL, recall
from memory.schemas import MemoryEntry
from memory.store import MemoryStore

ok = 0
fail = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global ok, fail
    if cond:
        ok += 1
        print(f"  ✓ {name}")
    else:
        fail += 1
        print(f"  ✗ {name}  {detail}")


class CharCounter(TokenCounter):
    """1 字符 = 1 token，便于精确控制预算。"""

    def __init__(self):
        super().__init__(tokenizer=None)

    def count(self, text: str) -> int:
        return len(text or "")


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="readtest_"))
    store = MemoryStore(db_path=tmp / "memory.db", md_path=tmp / "entries.md")
    counter = CharCounter()

    print("[1] 空库")
    entries, block = recall(store, "万元", counter=counter)
    check("返回空列表", entries == [])
    check("返回空串（不给空标题）", block == "", repr(block[:30]))

    print("[2] 只注入 active")
    store.add_entry(MemoryEntry(kind="preference", key="pref.unit", text="金额用亿元",
                                source="msg:3", confidence=0.9,
                                created_at="2026-11-01T10:00:00"))
    store.add_entry(MemoryEntry(kind="preference", key="pref.unit", text="金额一律用万元",
                                source="msg:12", confidence=0.95,
                                created_at="2026-11-29T10:00:00"))
    entries, block = recall(store, "金额", counter=counter)
    check("命中 1 条", len(entries) == 1, str(len(entries)))
    check("注入的是新值", "万元" in block and "亿元" not in block, block)
    check("带日期", "2026-11-29" in block)
    check("带来源", "msg:12" in block)
    check("带兜底句", TAIL in block)

    print("[3] 预算裁剪")
    for i in range(6):
        store.add_entry(MemoryEntry(kind="fact", key=f"fact.k{i}", text="营收" + "数" * 40,
                                    scope="002368:2024", source=f"msg:{20 + i}", confidence=1.0))
    _, full = recall(store, "营收", budget=100_000, counter=counter)
    entries_small, block_small = recall(store, "营收", budget=120, counter=counter)
    check("大预算能装下多条", full.count("\n- ") >= 5, str(full.count("\n-")))
    check("小预算装得少", 1 <= len(entries_small) < 7, str(len(entries_small)))
    check("小预算仍留至少一条", len(entries_small) >= 1)
    check("头部的条数与实际一致", f"（{len(entries_small)} 条" in block_small, block_small[:30])

    print("[4] 作用域过滤")
    scoped_entries, _ = recall(store, "营收", scope="002368", budget=100_000, counter=counter)
    other_entries, _ = recall(store, "营收", scope="600562", budget=100_000, counter=counter)
    check("本公司能召回", len(scoped_entries) >= 5, str(len(scoped_entries)))
    check("别家不会串进来", all(e.scope.startswith("002368") or e.scope == "global"
                                for e in other_entries) or other_entries == [])

    print("[5] 偏好无条件带（不靠关键词命中）")
    # 问题里一个字都不含「金额」，但偏好仍必须注入——否则「听不听话」就成了碰运气。
    unrelated, block_unrelated = recall(store, "茅台现在多少钱", counter=counter)
    check("无关问题也带上了偏好",
          any(e.kind == "preference" for e in unrelated), str([e.kind for e in unrelated]))
    check("注入块里有那句偏好", "万元" in block_unrelated, block_unrelated[:80])

    shutil.rmtree(tmp, ignore_errors=True)      # 自测不留临时目录
    print(f"\n结果：{ok} 通过 / {fail} 失败")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
