"""
技能注册表自测：不联网。

验的是「渐进式披露」到底省没省、以及「触发」准不准：
  1. 索引层短、正文层长（量出真实 token，别凭感觉说省了多少）；
  2. 该触发的触发、不该触发的不触发（相似但不需要技能的题最容易误触发）；
  3. 加载是「按名取正文」，取不到返回空串而不是抛异常；
  4. Agent 自己写技能：写前查重、写后能立刻被索引到、非法名字被拒。

用法：
  python -m skills.test_registry
"""

import shutil
import tempfile
from pathlib import Path

import skills.registry as R
from common.paths import load_tokenizer
from harness.context import TokenCounter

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
    # 能找到本地 tokenizer 就用真的（和页面、评测同一口径），找不到再用估算式计数
    counter = TokenCounter(load_tokenizer())
    print(f"计数口径：{'真 tokenizer' if counter.exact else '估算式'}")

    print("[1] 索引层 vs 正文层")
    items = R.list_skills()
    check("扫到 3 个技能", len(items) == 3, str([s["name"] for s in items]))
    idx = R.index_block()
    full = sum(counter.count(s["body"]) for s in items)
    idx_tokens = counter.count(idx)
    check("索引比正文短得多", idx_tokens * 3 < full, f"索引 {idx_tokens} / 正文 {full}")
    print(f"      索引 {idx_tokens} tokens，正文合计 {full} tokens")

    print("[2] 触发")
    cases = [
        ("帮我对比一下太极股份和海康威视的营收", ["company_compare"]),
        ("太极股份最近有没有什么风险", ["risk_scan"]),
        ("太极 2024 年报速览，六项指标都给我", ["annual_report_check"]),
        ("萤石网络 2024 年的营业收入是多少", []),
        ("把这一章读完，提炼三条主线", []),
    ]
    for q, expect in cases:
        got = R.match(q)
        check(f"「{q[:14]}…」→ {got or '不触发'}", got == expect, f"期望 {expect}")

    print("[3] 加载")
    body = R.load("company_compare")
    check("能取到正文", "步骤" in body and len(body) > 300, str(len(body)))
    check("取不到返回空串", R.load("no_such_skill") == "")

    print("[4] Agent 自己的写入")
    tmp = Path(tempfile.mkdtemp(prefix="skilltest_"))
    orig = R.SKILLS_DIR
    R.SKILLS_DIR = tmp
    try:
        (tmp / "demo_skill").mkdir()
        (tmp / "demo_skill" / "SKILL.md").write_text(
            "---\nname: demo_skill\ndescription: 演示用\nwhen_to_use: 演示 测试\n---\n\n正文\n",
            encoding="utf-8")
        r = R.propose("new_skill", "新技能", "用户说新需求", "## 步骤\n1. 做事")
        check("写入成功", r.get("ok") is True, str(r))
        check("写后立刻出现在索引里", "new_skill" in R.index_block())
        r2 = R.propose("new_skill", "又写一次", "重复", "x")
        check("同名被拒（防膨胀）", r2.get("ok") is False and "已存在" in r2.get("reason", ""), str(r2))
        r3 = R.propose("Bad-Name", "非法", "x", "y")
        check("非法名字被拒", r3.get("ok") is False, str(r3))
    finally:
        R.SKILLS_DIR = orig
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n结果：{ok} 通过 / {fail} 失败")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
