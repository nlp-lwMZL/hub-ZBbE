"""
写入层自测：不调模型（注入假 llm_call），几秒跑完。

验的是「四道闸 + 提取解析」这两件事：
  1. 来源指不回去 → 拒；
  2. 置信不够 → 拒；
  3. 身份/账户/口令 → 拒；
  4. 同 key 已有条目 → 不拒，改成 supersede 并保留旧行；
  5. 模型把 JSON 包在 ```json 围栏里 → 照样能解析（否则提取成功率被格式吞掉）；
  6. 模型乱输出 / 直接抛异常 → 返回空列表，但不把整轮对话带崩，且审计里有记录。

用法：
  python -m memory.test_write
"""

import shutil
import tempfile
from pathlib import Path

from memory.schemas import Candidate
from memory.store import MemoryStore
from memory.write import MemoryWriter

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
    tmp = Path(tempfile.mkdtemp(prefix="writetest_"))
    store = MemoryStore(db_path=tmp / "memory.db", md_path=tmp / "entries.md")
    writer = MemoryWriter(store, audit_path=tmp / "audit.jsonl")

    print("[1] 四道闸")
    cands = [
        Candidate(kind="preference", key="pref.unit", text="金额一律用万元",
                  source="msg:3", confidence=0.9),
        Candidate(kind="preference", key="pref.unit2", text="没有来源",
                  source="", confidence=0.9),
        Candidate(kind="fact", key="fact.x", text="置信太低", source="msg:5", confidence=0.4),
        Candidate(kind="fact", key="fact.id", text="身份证 110101199003071234",
                  source="msg:6", confidence=1.0),
        Candidate(kind="unknown", key="k", text="类型不对", source="msg:7", confidence=1.0),
    ]
    results = writer.write(cands)
    verdicts = [(r.verdict, r.gate) for r in results]
    check("正常的接受", verdicts[0] == ("accepted", "ok"), str(verdicts[0]))
    check("没来源的拒", verdicts[1] == ("rejected", "source"), str(verdicts[1]))
    check("置信低的拒", verdicts[2] == ("rejected", "confidence"), str(verdicts[2]))
    check("敏感信息拒", verdicts[3] == ("rejected", "sensitive"), str(verdicts[3]))
    check("未知类型拒", verdicts[4] == ("rejected", "sensitive"), str(verdicts[4]))

    print("[2] 冲突：同 key 再来一条，旧的变 superseded")
    r2 = writer.write([Candidate(kind="preference", key="pref.unit",
                                 text="金额一律用万元，保留两位小数",
                                 source="msg:12", confidence=0.95)])
    check("判为 superseded", r2[0].verdict == "superseded", r2[0].verdict)
    active = [e for e in store.active_entries() if e.key == "pref.unit"]
    check("只剩一条 active", len(active) == 1, str(len(active)))
    check("留下新值", "两位小数" in active[0].text)
    check("旧行还在（可追历史）", store.stats()["by_status"].get("superseded") == 1,
          str(store.stats()))

    print("[3] 审计日志")
    lines = (tmp / "audit.jsonl").read_text(encoding="utf-8").strip().splitlines()
    check("6 条候选都留痕", len(lines) == 6, str(len(lines)))
    check("留痕里有拒因", any("来源无法指回" in ln for ln in lines))

    print("[4] 提取：围栏 JSON 能解析")
    fenced = """好的，提取结果如下：
```json
[{"kind":"preference","key":"pref.unit","text":"金额用万元","source":"msg:2","confidence":0.9},
 {"kind":"fact","key":"fact.002368.2024.营收","text":"营收 78.36 亿","source":"tool:search_report","confidence":1.0}]
```"""
    got = writer.extract([{"role": "user", "content": "以后金额都用万元"}], lambda p: fenced)
    check("解析出 2 条", len(got) == 2, str(len(got)))
    check("字段完整", got[0].key == "pref.unit" and got[1].source.startswith("tool:"))

    print("[5] 提取：乱输出 / 调用失败都不崩")
    check("乱输出返回空", writer.extract([{"role": "user", "content": "x"}], lambda p: "我觉得没有") == [])

    def boom(prompt):
        raise RuntimeError("模型超时")

    check("调用失败返回空", writer.extract([{"role": "user", "content": "x"}], boom) == [])
    lines = (tmp / "audit.jsonl").read_text(encoding="utf-8").strip().splitlines()
    check("失败也留痕", any("extract" in ln for ln in lines), str(len(lines)))

    shutil.rmtree(tmp, ignore_errors=True)      # 自测不留临时目录
    print(f"\n结果：{ok} 通过 / {fail} 失败")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
