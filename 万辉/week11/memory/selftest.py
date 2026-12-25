"""
存储层自测：不调模型、不联网，几秒跑完。

验的四件事，正好对应课上要讲的四个机制：
  1. md 与库一致（写进去的两边都有）；
  2. 同 key 的新条目录入后，旧条目变 superseded，且 supersedes 指得回去；
  3. **推平重放能还原状态**（真相源在 md，不在库）；
  4. 检索能按关键词召回，遗忘后不再召回。

用法：
  python -m memory.selftest
"""

import shutil
import tempfile
from pathlib import Path

from memory import md_store                       # noqa: E402
from memory.schemas import MemoryEntry            # noqa: E402
from memory.store import MemoryStore              # noqa: E402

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


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="memtest_"))
    store = MemoryStore(db_path=tmp / "memory.db", md_path=tmp / "entries.md")

    print("[1] 写入三条（其中一条会取代前一条）")
    store.add_entry(MemoryEntry(
        kind="preference", key="pref.unit", text="金额用亿元",
        source="msg:3", confidence=0.9, created_at="2026-11-01T10:00:00",
    ))
    store.add_entry(MemoryEntry(
        kind="preference", key="pref.unit", text="金额一律用万元，保留两位小数",
        source="msg:12", confidence=0.95, created_at="2026-11-29T09:30:00",
    ))
    store.add_entry(MemoryEntry(
        kind="fact", key="fact.002368.2024.营收",
        text="太极股份 2024 年营业收入 78.36 亿元（合并口径，来源：年报 p.7）",
        scope="002368:2024", source="tool:call_7", confidence=1.0,
        created_at="2026-11-29T09:35:00",
    ))

    print("[2] md 与库一致")
    journal = md_store.load(tmp / "entries.md")
    check("md 有 3 条", len(journal) == 3, f"实际 {len(journal)}")
    check("库里 3 条", store.stats()["total"] == 3, str(store.stats()))

    print("[3] 同 key 覆盖：只有最新一条 active")
    active = store.active_entries()
    pref = [e for e in active if e.key == "pref.unit"]
    check("pref.unit 只剩 1 条 active", len(pref) == 1, f"实际 {len(pref)}")
    check("留下的是新值", pref and "万元" in pref[0].text)
    check("新条目记下了被取代者", pref and pref[0].supersedes == "m0001",
          f"supersedes={pref[0].supersedes if pref else None}")
    check("md 里新条目也带 supersedes", journal[1].supersedes == "m0001",
          f"md supersedes={journal[1].supersedes}")

    print("[4] 检索")
    hits = store.search("万元")
    check("搜「万元」能命中偏好", any("万元" in e.text for e, _ in hits), str([e.text[:12] for e, _ in hits]))
    hits = store.search("太极 营收")
    check("搜「太极 营收」能命中事实", any("太极股份" in e.text for e, _ in hits))
    scoped = store.active_entries(scope="002368")
    check("按公司过滤召回该公司的条目", any(e.key.startswith("fact.002368") for e in scoped))

    print("[5] 推平重放（真相源在 md）")
    n = store.rebuild()
    check("重放条目数一致", n == 3, f"实际 {n}")
    active = store.active_entries()
    check("重放后仍只有 1 条 pref.unit", len([e for e in active if e.key == "pref.unit"]) == 1)
    check("重放后事实仍在", any("太极股份" in e.text for e in active))

    print("[6] 遗忘")
    removed = store.forget("pref.unit")
    check("忘掉 1 条", removed == 1, f"实际 {removed}")
    check("忘掉后不再召回", not [e for e in store.active_entries() if e.key == "pref.unit"])
    check("行还在（可追历史）", store.stats()["total"] == 3)

    shutil.rmtree(tmp, ignore_errors=True)      # 自测不留临时目录
    print(f"\n结果：{ok} 通过 / {fail} 失败")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
