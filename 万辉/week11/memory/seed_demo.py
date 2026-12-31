"""
把一组「示例记忆」写进记忆库，供页面演示用。

为什么需要它：
  记忆库刚建好时是空的，页面上「记忆」那一段永远是 0——而这一讲要讲的恰恰是
  「这 300 个 token 是什么、为什么每轮都得带」。所以先播一批条目，让窗口里有东西可看。

为什么走 `store.add_entry` 而不是 `write.py` 的四道闸：
  这里是**预置数据**，不是从对话里提炼出来的，`source` 是我手写的（msg:2 这种）。
  四道闸要拦的是"模型猜出来的东西"，用在这里只会让人以为演示数据被拦了。
  （真实写入仍必须走 write.py，见 memory/test_write.py。）

条目内容与投研场景一致：三条偏好是**反默认**的（模型默认用亿元、写段落、带同比），
只有反默认的偏好才测得出"听不听话"。
"""

from __future__ import annotations

from memory.schemas import MemoryEntry
from memory.store import MemoryStore

# (kind, key, text, scope, source, confidence)
DEMO_ENTRIES = [
    ("preference", "pref.unit", "金额一律用万元，不要用亿元", "global", "msg:2", 0.95),
    ("preference", "pref.format", "对比类问题给两列表格（公司 | 指标），不要大段文字",
     "global", "msg:4", 0.95),
    ("preference", "pref.style", "不要写同比、不要给投资建议", "global", "msg:6", 0.9),
    ("fact", "fact.group", "在跟踪中电科系五家：太极股份 002368、海康威视 002415、"
                           "国睿科技 600562、四创电子 600990、萤石网络 688475",
     "global", "msg:1", 0.9),
    ("decision", "dec.688475", "萤石网络是消费级业务，暂不纳入主业对比", "688475", "msg:8", 0.85),
    ("task", "task.cashflow", "「四家毛利率对比」已完成，还差现金流表", "global", "msg:10", 0.8),
]


def ensure_demo_entries(store: MemoryStore) -> int:
    """库里有条目就什么都不做；没有就播种。返回播了几条。

    幂等很重要：服务每次重启都调它，重复播种会把 key 冲突一路 supersede 下去，
    最后留下几十条同义条目——看起来像"记忆爆炸"，其实是播种没做判断。
    """
    if store.active_entries():
        return 0
    for kind, key, text, scope, source, conf in DEMO_ENTRIES:
        store.add_entry(MemoryEntry(
            kind=kind, key=key, text=text, scope=scope,
            source=source, confidence=conf,
        ))
    return len(DEMO_ENTRIES)


if __name__ == "__main__":
    # 在项目根目录跑：python -m memory.seed_demo
    n = ensure_demo_entries(MemoryStore())
    print(f"播种 {n} 条" if n else "已有条目，未播种")
