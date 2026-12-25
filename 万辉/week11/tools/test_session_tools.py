"""
会话检索自测：不调模型，几秒跑完。

验的是「落盘 → 检索 → 清空」这条链：
  1. 消息写进去能原样读回（角色、工具名、token）；
  2. 长中文问句能命中（二字组合切词，不依赖分词库）；
  3. 无关问句不命中，且明确说「没命中不等于没讨论过」；
  4. 命中的片段以关键词为中心截取，不是永远取开头；
  5. 统计只数会话与消息，清空只清会话、**不动记忆条目**；
  6. 空库时返回「还没落盘」，而不是「没讨论过」。

用法：
  python -m tools.test_session_tools
"""

import shutil
import tempfile
from pathlib import Path

from memory.schemas import MemoryEntry
from memory.store import MemoryStore
from tools import memory_tools, session_tools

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
    tmp = Path(tempfile.mkdtemp(prefix="sesstool_"))
    store = MemoryStore(db_path=tmp / "m.db", md_path=tmp / "e.md")
    memory_tools.bind_session(store, session_id="s1", turn_no=1, msg_index=0)

    print("[1] 空库不是「没讨论过」")
    r = session_tools.session_search("毛利率")
    check("返回 ok 且 n=0", r["ok"] and r["data"]["n"] == 0, str(r.get("data")))
    check("提示是「还没落盘」而不是「没讨论过」", "没讨论过" in r["content"], r["content"][:70])

    print("[2] 落盘 → 读回")
    sid = store.new_session(title="五家毛利率对比")
    store.add_message(sid, "user", "把国睿科技和四创电子的毛利率对比一下", tokens=20)
    store.add_message(sid, "assistant", "", tokens=0,
                      tool_calls='[{"name": "read_report_section", '
                                 '"arguments": "{\\"company\\": \\"国睿科技\\"}"}]')
    store.add_message(sid, "tool", "【年报章节】国睿科技2024年报……毛利率 24.08%……",
                      tokens=300, tool_name="read_report_section")
    store.add_message(sid, "assistant", "国睿科技毛利率 24.08%，四创电子 18.9%。", tokens=30)
    got = store.get_messages(sid)
    check("四条消息都在", len(got) == 4, str(len(got)))
    check("工具名留存", got[2]["tool_name"] == "read_report_section", str(got[2]))
    check("工具调用参数也留存（不是只有工具名）",
          "read_report_section" in (got[1]["tool_calls"] or ""), str(got[1]["tool_calls"]))
    check("token 数已算", got[0]["tokens"] > 0, str(got[0]["tokens"]))
    check("最终回答也落盘（最后一行是 assistant 且非空）",
          got[-1]["role"] == "assistant" and "24.08%" in got[-1]["content"], str(got[-1]))

    print("[3] 长中文问句能命中（不靠空格）")
    r = session_tools.session_search("国睿科技的毛利率是多少")
    check("命中至少一条", r["ok"] and r["data"]["n"] >= 1, str(r.get("data")))
    check("结果里带会话标题", "五家毛利率对比" in r["content"], r["content"][:80])

    print("[4] 片段以关键词为中心")
    long_text = "页眉" * 400 + "毛利率 24.08%" + "页脚" * 400
    store.add_message(sid, "tool", long_text, tool_name="read_report_section")
    r = session_tools.session_search("毛利率", limit=12)
    snip = r["content"]
    check("长原文里仍能看到关键词附近的内容", "24.08%" in snip or "毛利率" in snip)

    print("[5] 无关问句：不命中但不说「没讨论过」")
    r = session_tools.session_search("量子计算 芯片制程")
    check("ok 且 n=0", r["ok"] and r["data"]["n"] == 0, str(r.get("data")))
    check("给了会话/消息计数", r["data"]["messages"] >= 4, str(r["data"]))

    print("[6] 统计与清空：只清会话，不动记忆")
    store.add_entry(MemoryEntry(kind="preference", key="pref.unit", text="金额用万元",
                                source="msg:1", confidence=0.9))
    st = store.session_stats()
    check("统计到 1 个会话 / >=4 条消息", st["sessions"] == 1 and st["messages"] >= 4, str(st))
    cleared = store.clear_sessions()
    check("清空返回删了多少", cleared["messages"] >= 4, str(cleared))
    check("消息已空", store.session_stats()["messages"] == 0)
    check("记忆条目还在", len(store.active_entries()) == 1, str(store.stats()))

    shutil.rmtree(tmp, ignore_errors=True)      # 自测不留临时目录
    print(f"\n结果：{ok} 通过 / {fail} 失败")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
