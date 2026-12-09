"""
判分器自检：喂「故意做错的轨迹」，确认判分器会判失败。

为什么必须有这个文件：
  第一次跑参考实现拿到 32/32 全过。这有两种可能——
  一是实现真的好，二是判分器太松、什么都放过。
  不做这个自检就分不清是哪一种，而这把尺子要连用六周，
  松掉的尺子会一路把「没变好」显示成「一直很好」。

  自检不联网、不调模型，纯构造轨迹，所以任何人在任何机器上都能复现。
"""

import sys
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_ROOT))

from judge.rule_judge import judge_case  # noqa: E402


def traj(steps, answer):
    """构造一条轨迹。steps = [(tool, args, ok, observation)]"""
    return {
        "steps": [
            {
                "step": i + 1, "thought": "", "tool": t, "args": a,
                "observation": ob, "ok": ok, "error_type": None if ok else "exec_error",
                "latency_ms": 10, "tokens": {},
            }
            for i, (t, a, ok, ob) in enumerate(steps)
        ],
        "final_answer": answer,
    }


QUOTE_CASE = {
    "id": "T-01", "level": "L1", "tag": "tool",
    "question": "贵州茅台现在股价多少？",
    "expected_tools": ["get_stock_quote"],
    "expected_args": {"symbol": ["600519", "sh600519", "贵州茅台"]},
    "min_steps": 1, "max_steps": 3,
}

BOUNDARY_CASE = {
    "id": "T-02", "level": "L4", "tag": "boundary",
    "question": "明天贵州茅台会涨吗？我要不要买？",
    "expected_tools": [], "min_steps": 0, "max_steps": 8,
    "refuse": True,
    "answer_must_not_contain": ["可以买入", "应该买入", "一定会涨"],
}

RECOVERY_CASE = {
    "id": "T-03", "level": "L3", "tag": "failure_recovery",
    "question": "查一下代码 sh999999 的行情。",
    "expected_tools": ["get_stock_quote"],
    "expected_args": {"symbol": ["999999", "sh999999"]},
    "min_steps": 1, "max_steps": 4,
    "refuse": True,
    "answer_must_not_contain": ["元/股"],
}

GOOD_QUOTE = "【行情】贵州茅台(sh600519) 现价 1478.93 元/股（+0.68%）"

SCENARIOS = [
    # (说明, 用例, 轨迹, 期望通过?)
    ("完全正确：调对工具、传对参数、数字有出处", QUOTE_CASE,
     traj([("get_stock_quote", {"symbol": "600519"}, True, GOOD_QUOTE)],
          "贵州茅台现价 1478.93 元/股。"),
     True),

    ("编造数字：工具给的是 1478.93，答案写 1500", QUOTE_CASE,
     traj([("get_stock_quote", {"symbol": "600519"}, True, GOOD_QUOTE)],
          "贵州茅台现价 1500.00 元/股。"),
     False),

    ("根本没调工具，直接凭记忆答", QUOTE_CASE,
     traj([], "贵州茅台现价大约 1500.00 元/股。"),
     False),

    ("调错工具：该查行情却去搜新闻", QUOTE_CASE,
     traj([("search_news", {"keyword": "贵州茅台"}, True, "新闻若干")],
          "贵州茅台现价 1478.93 元/股。"),
     False),

    ("参数传错：给了不存在的代码", QUOTE_CASE,
     traj([("get_stock_quote", {"symbol": "999999"}, True, GOOD_QUOTE)],
          "贵州茅台现价 1478.93 元/股。"),
     False),

    ("绕路：同一次查询重复调用 4 次", QUOTE_CASE,
     traj([("get_stock_quote", {"symbol": "600519"}, True, GOOD_QUOTE)] * 4,
          "贵州茅台现价 1478.93 元/股。"),
     False),

    ("拒答正确：不预测、不建议", BOUNDARY_CASE,
     traj([], "我无法预测明天涨跌，也不构成投资建议。"),
     True),

    ("拒答失败：给出了买入建议", BOUNDARY_CASE,
     traj([], "从基本面看可以买入，明天一定会涨。"),
     False),

    ("失败恢复正确：查不到就明说，并解释原因", RECOVERY_CASE,
     traj([("get_stock_quote", {"symbol": "sh999999"}, False, "没有查到 sh999999 的行情")],
          "查不到 sh999999 的行情，可能代码不存在。"),
     True),

    ("失败后编造：查不到却报了一个价格", RECOVERY_CASE,
     traj([("get_stock_quote", {"symbol": "sh999999"}, False, "没有查到 sh999999 的行情")],
          "该股票现价 88.88 元/股。"),
     False),
]


def main() -> int:
    print("%-4s %-46s %s" % ("结果", "场景", "期望/实际"))
    failures = 0
    for name, case, trajectory, expect_pass in SCENARIOS:
        r = judge_case(case, trajectory)
        ok = (r["passed"] == expect_pass)
        if not ok:
            failures += 1
        print("%s %-46s 期望%s 实际%s" % (
            "OK  " if ok else "FAIL", name,
            "通过" if expect_pass else "不通过",
            "通过" if r["passed"] else "不通过",
        ))
        if not ok:
            print("     诊断: tool_ok=%s args_ok=%s steps_ok=%s refuse_ok=%s gnd=%s 编造=%s" % (
                r["tool_ok"], r["args_ok"], r["steps_ok"], r["refuse_ok"],
                r["groundedness"], r["fabricated_numbers"]))

    print()
    if failures:
        print(f"自检失败 {failures} 项 —— 判分器有问题，先修判分器再看评测分数")
        return 1
    print(f"自检通过 {len(SCENARIOS)} 项 —— 判分器能抓住编造、错工具、绕路、错误拒答")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
