"""主提示词回归测试：4 个问题，看动作序列是否符合决策原则。

覆盖四种情况（第 4 题专门测泛化性——不出现任何「推荐/适合/该玩」关键词）：
  Q1 单事实        → 不应派发
  Q2 推荐（带 id） → 应先 recommend_heroes，再派发
  Q3 多玩家        → 应 resolve_player ×2，再派发
  Q4 多玩家+版本（换说法） → 应派发

用法：python tests/regress_prompt.py [--only 1,3]
"""
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

import agents

QUESTIONS = [
    ("Q1 单事实", "account_id 70388657 最近 10 场打得怎么样"),
    ("Q2 推荐", "帮我看看 account_id 70388657 适合玩什么英雄，推荐几个"),
    ("Q3 多玩家", "AME 和 m1cke 最近在玩什么英雄，版本热门是谁"),
    ("Q4 换说法", "Dendi 和 SumaiL 谁的英雄池更深，顺手看下当前版本什么英雄强势"),
]

# 期望：是否应当派发
EXPECT_DISPATCH = {"Q1 单事实": False, "Q2 推荐": True, "Q3 多玩家": True, "Q4 换说法": True}


def main() -> int:
    only = None
    if "--only" in sys.argv:
        only = {s.strip() for s in sys.argv[sys.argv.index("--only") + 1].split(",")}

    rows = []
    for tag, q in QUESTIONS:
        if only and tag.split()[0][1:] not in only:
            continue
        print(f"\n{'='*70}\n{tag}: {q}\n{'='*70}", flush=True)
        t0 = time.time()
        try:
            r = agents.run_research(q)
        except Exception as e:
            print(f"[ERROR] {type(e).__name__}: {e}", flush=True)
            rows.append((tag, "ERROR", 0, 0, 0, round(time.time() - t0, 1)))
            continue
        wall = round(time.time() - t0, 1)
        acts = [s["action"] for s in r["main_trace"]]
        n_disp = len(r["dispatches"])
        n_sub = len(r["subagents"])
        print(f"动作序列: {acts}")
        print(f"派发 {n_disp} 次 / 子 agent {n_sub} 个 / 用时 {wall}s / 报告 {len(r['final_answer'])} 字")
        if r["parallel_stats"]:
            print(f"并行统计: {r['parallel_stats']}")
        print(f"报告开头: {r['final_answer'][:180]}...", flush=True)
        rows.append((tag, "|".join(acts), n_disp, n_sub, len(r["final_answer"]), wall))

    print(f"\n{'='*70}\n汇总\n{'='*70}")
    print(f"{'问题':<12}{'派发':<6}{'期望':<6}{'子agent':<8}{'字数':<7}{'秒':<7}动作")
    bad = 0
    for tag, acts, n_disp, n_sub, nchar, wall in rows:
        exp = EXPECT_DISPATCH[tag]
        got = n_disp > 0
        flag = "OK" if got == exp and acts != "ERROR" else "MISMATCH"
        if flag != "OK":
            bad += 1
        print(f"{tag:<12}{str(got):<6}{str(exp):<6}{n_sub:<8}{nchar:<7}{wall:<7}{flag} {acts}")
    print(f"\n不一致: {bad} / {len(rows)}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
