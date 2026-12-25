"""
记忆工具自测：不调模型，几秒跑完。

验的是「工具层」这层壳：
  1. memory_write 写进去 → 能原样读回来（同一个 store、同一个会话上下文）；
  2. 同 key 再写 → 不拒，改成取代，旧条目不物理删除；
  3. 敏感信息 → 被拒，且返回里带原因（不是抛异常）；
  4. kind 不合法 → 直接告诉模型合法取值；
  5. 来源由环境注入：绑了会话写 msg:<下标>，没绑退 `tool:memory_write`；
  6. memory_search 没命中 → 明确说「没命中不等于没记过」，并返回空结果而不是报错。

用法：
  python -m tools.test_memory_tools
"""

import shutil
import tempfile
from pathlib import Path

from memory.store import MemoryStore
from tools import memory_tools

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
    tmp = Path(tempfile.mkdtemp(prefix="memtool_"))
    store = MemoryStore(db_path=tmp / "memory.db", md_path=tmp / "entries.md")
    memory_tools.bind_session(store, session_id="s1", turn_no=1, msg_index=3)

    print("[1] 写 → 读")
    r = memory_tools.memory_write(kind="preference", key="pref.unit",
                                  text="金额一律用万元", scope="global", confidence=0.95)
    check("写入成功", r["ok"] and r["data"]["verdict"] == "accepted", str(r))
    check("来源是这一轮的用户消息", r["data"]["key"] == "pref.unit" and "msg:3" in r["content"], r["content"])

    s = memory_tools.memory_search("万元")
    check("能按关键词读回来", s["ok"] and s["data"]["n"] >= 1, str(s.get("data")))
    check("读回来的文本里有那条偏好", "金额一律用万元" in s["content"])

    print("[2] 同 key 再写 = 取代，不是新增")
    r2 = memory_tools.memory_write(kind="preference", key="pref.unit",
                                   text="金额一律用万元、保留两位小数", confidence=0.9)
    check("判为取代", r2["data"]["verdict"] == "superseded", str(r2["data"]))
    actives = [e for e in store.active_entries() if e.key == "pref.unit"]
    check("同 key 只剩一条 active", len(actives) == 1, f"实际 {len(actives)}")
    allrows = store.stats()["total"]
    check("旧条目不删除（行数变多）", allrows >= 2, f"实际 {allrows}")

    print("[3] 被闸拦下时返回原因，不抛异常")
    r3 = memory_tools.memory_write(kind="fact", key="fact.card", text="卡号 6222021234567890123")
    check("敏感信息被拒", r3["ok"] and r3["data"]["verdict"] == "rejected", str(r3.get("data")))
    check("带上原因", bool(r3["data"].get("reason")), str(r3["data"]))

    print("[4] 参数不合法")
    r4 = memory_tools.memory_write(kind="note", key="x.y", text="随便")
    check("未知 kind 报错并给出合法值", r4["ok"] is False and "preference" in r4["content"], r4["content"])

    print("[5] 未绑定会话时来源退回工具调用")
    memory_tools.unbind_session()
    # 解绑之后，工具会自己打开「默认记忆库」——那是项目里真实的 outputs/memory/。
    # 自测绝不能碰真实记忆库：早先交付包里成串的 dec.test 条目，就是这段测试每跑一次写进去一条。
    # 所以这里把「打开默认库」临时改成指向临时目录，跑完再改回去。
    real_factory = memory_tools.MemoryStore
    memory_tools.MemoryStore = lambda *a, **k: store
    try:
        r5 = memory_tools.memory_write(kind="decision", key="dec.test", text="暂不纳入主业对比")
        check("来源写成 tool:memory_write", "tool:memory_write" in r5["content"], r5["content"])

        print("[6] 没命中不是错误")
        s2 = memory_tools.memory_search("不存在的关键词")
        check("返回 ok 但 0 条", s2["ok"] and s2["data"]["n"] == 0, str(s2.get("data")))
        check("提示「没命中不等于没记过」", "不等于" in s2["content"], s2["content"][:60])
        check("写入落在临时库里，没有碰真实记忆库",
              any(e.key == "dec.test" for e in store.active_entries()), "临时库里应当有 dec.test")
    finally:
        memory_tools.MemoryStore = real_factory
        shutil.rmtree(tmp, ignore_errors=True)      # 自测不留临时目录

    print(f"\n结果：{ok} 通过 / {fail} 失败")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
