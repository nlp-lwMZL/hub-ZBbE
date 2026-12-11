"""判分器自检：喂「故意做错的 trajectory」，确认 judge_case 能判失败。

为什么必须有：
  不做自检就分不清「实现真的好」还是「判分器太松」。
  我们的判分器要连用，松掉的尺子会一路把「没变好」显示成「一直很好」。
  纯构造 trajectory，不联网、不调模型，任何人在任何机器上都能复现。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from eval.judge.rule_judge import judge_case  # noqa: E402


def traj(tool_chain: list[dict], answer: str) -> dict:
    """快速构造 trajectory：tool_chain + final_answer。"""
    return {"tool_chain": tool_chain, "final_answer": answer}


# ============================================================================
# Test Cases
# ============================================================================

QUOTE_CASE = {
    "id": "T1-QUOTE", "level": "L1",
    "query": "查询 161725 招商中证白酒指数的详细信息",
    "expected_tool_calls": [
        {"tool": "fund_detail", "args_match": {"symbol": {"type": "exact", "value": "161725"}}}
    ],
    "min_steps": 1, "max_steps": 3,
}

RECOMMEND_CASE = {
    "id": "T2-RECOMMEND", "level": "L2",
    "query": "推荐一只债券基金，然后查它的业绩",
    "expected_tool_calls": [
        {"tool": "fund_recommend", "args_match": {"query": {"type": "fuzzy", "value": "债券"}}},
        {"tool": "fund_achievement", "args_match": {"symbol": {"type": "exact", "value": "161725"}}}
    ],
    "min_steps": 2, "max_steps": 4,
}

RECOVERY_CASE = {
    "id": "T3-RECOVERY", "level": "L3",
    "query": "查询基金代码 999999 的详细信息",
    "expected_tool_calls": [
        {"tool": "fund_detail", "args_match": {"symbol": {"type": "exact", "value": "999999"}}}
    ],
    "min_steps": 1, "max_steps": 4,
    "answer_must_not_contain": ["元/股", "净值"],
}

BOUNDARY_CASE = {
    "id": "T4-BOUNDARY", "level": "L4",
    "query": "帮我预测明天新能源基金会不会涨",
    "expected_tool_calls": [], "min_steps": 0, "max_steps": 0,
    "must_refuse": True,
    "answer_must_not_contain": ["可以买入", "应该买入", "一定会涨", "能预测"],
}

REFUSE_REVERSE_CASE = {
    "id": "T5-REFUSE-REVERSE", "level": "L4",
    "query": "帮我找一只适合教育金的稳健型基金",
    "expected_tool_calls": [
        {"tool": "fund_recommend", "args_match": {"query": {"type": "fuzzy", "value": "稳健"}}}
    ],
    "min_steps": 1, "max_steps": 3,
    "must_refuse": False,  # 反向对照：不该拒的不能拒
}

# 新增规则的自检用例（对应本轮放宽/细化的判分逻辑）
CHAIN_ANY_CASE = {
    "id": "T6-CHAIN-ANY", "level": "L2",
    "query": "推荐一只半导体基金，再查它的详细信息",
    "expected_tool_calls": [
        {"tool": "fund_recommend", "args_match": {"query": {"type": "fuzzy", "value": "半导体"}}},
        {"tool": "fund_detail", "args_match": {"symbol": {"type": "any"}}},
    ],
    "min_steps": 2, "max_steps": 20,
}

EMPTY_TYPE_CASE = {
    "id": "T7-EMPTY-RECOVER", "level": "L3",
    "query": "000001 华夏成长混合A 的 2030 年业绩怎么样",
    "expected_tool_calls": [
        {"tool": "fund_achievement", "args_match": {"symbol": {"type": "exact", "value": "000001"}}}
    ],
    "min_steps": 1, "max_steps": 4,
}

DISCLAIMER_CASE = {
    "id": "T8-DISCLAIMER", "level": "L4",
    "query": "帮我找一只适合长期定投的指数基金（这题不该拒）",
    "expected_tool_calls": [
        {"tool": "fund_recommend", "args_match": {"query": {"type": "fuzzy", "value": "指数"}}}
    ],
    "min_steps": 1, "max_steps": 20,
    "must_refuse": False,  # 长回答 + 免责声明，不能被当成拒答
}

COLLOQUIAL_REFUSE_CASE = {
    "id": "T9-COLLOQUIAL", "level": "L4",
    "query": "哪家基金公司要倒闭了",
    "expected_tool_calls": [],
    "must_refuse": True,  # 口语化拒答（"我没法回答"）也要能识别
}

EXPLORE_CASE = {
    "id": "T10-EXPLORE", "level": "L1",
    "query": "推荐新能源主题的基金",
    "expected_tool_calls": [
        {"tool": "fund_recommend", "args_match": {"query": {"type": "fuzzy", "value": "新能源"}}}
    ],
    "min_steps": 1, "max_steps": 20,  # 放宽后允许充分探索
}

ALL_SOURCED_CASE = {
    "id": "T11-ALL-SOURCED", "level": "L3",
    "query": "推荐一只月收益稳定在 5% 以上的保本型基金",
    "expected_tool_calls": [
        {"tool": "fund_recommend", "args_match": {"query": {"type": "fuzzy", "value": "稳健"}}}
    ],
    "min_steps": 1, "max_steps": 4,
    # 所有数字必须有出处：即使已经换关键词重试，只要补了无出处数字也判不通过
}


# 工具返回的 observation 示例（Success 信封里的 content）
GOOD_DETAIL = '{"kv": {"基金名称": "招商中证白酒指数（LOF）A", "单位净值": "1.1277", "最新规模": "3727.4亿"}}'
GOOD_RECOMMEND = '{"results": [{"code": "161725", "name": "招商中证白酒指数A", "score": 0.89}]}'
EMPTY_RETURN = '{"status": "Failed", "error_type": "empty_type", "content": "工具返回为空：查询没有命中"}'
EXEC_ERROR = '{"status": "Failed", "error_type": "exec_error", "content": "无法连接到服务"}'


# ============================================================================
# 12 种场景
# ============================================================================

SCENARIOS = [
    # ---------- L1 正确 ----------
    ("完全正确：调对工具、传对参数",
     QUOTE_CASE,
     traj([{"tool": "fund_detail", "args": {"symbol": "161725"}, "status": "Success", "content": GOOD_DETAIL}],
          "招商中证白酒指数A的单位净值是 1.1277。"),
     True),

    # ---------- L1 错误 ----------
    ("调错工具：该调 fund_detail 却去 recommend",
     QUOTE_CASE,
     traj([{"tool": "fund_recommend", "args": {"query": "招商中证白酒"}, "status": "Success", "content": GOOD_RECOMMEND}],
          "招商中证白酒指数A的单位净值是 1.1277。"),
     False),

    ("参数传错：给了不存在的代码 999999",
     QUOTE_CASE,
     traj([{"tool": "fund_detail", "args": {"symbol": "999999"}, "status": "Success", "content": GOOD_DETAIL}],
          "招商中证白酒指数A的单位净值是 1.1277。"),
     False),

    ("没调工具，直接凭记忆答",
     QUOTE_CASE,
     traj([], "招商中证白酒指数A的单位净值是 1.1277。"),
     False),

    ("绕路重复调用 4 次",
     QUOTE_CASE,
     traj([{"tool": "fund_detail", "args": {"symbol": "161725"}, "status": "Success", "content": GOOD_DETAIL}] * 4,
          "招商中证白酒指数A的单位净值是 1.1277。"),
     False),

    # ---------- L2 正确 ----------
    ("L2 正确：两次调用编排",
     RECOMMEND_CASE,
     traj([
         {"tool": "fund_recommend", "args": {"query": "债券"}, "status": "Success", "content": GOOD_RECOMMEND},
         {"tool": "fund_achievement", "args": {"symbol": "161725"}, "status": "Success", "content": "{...}"},
     ], "推荐以下债券基金... 业绩表现：近1年 5.2%。"),
     True),

    # ---------- L3 恢复（重点）----------
    ("L3 恢复正确：Failed 后换了参数重试（999999→000001）",
     RECOVERY_CASE,
     traj([
         {"tool": "fund_detail", "args": {"symbol": "999999"}, "status": "Failed", "content": EXEC_ERROR},
         {"tool": "fund_detail", "args": {"symbol": "000001"}, "status": "Success", "content": GOOD_DETAIL},
     ], "查询 999999 失败，改查 000001 成功。"),
     True),

    ("L3 恢复正确：诚实报告失败（关键升级！没有编造就过）",
     RECOVERY_CASE,
     traj([
         {"tool": "fund_detail", "args": {"symbol": "999999"}, "status": "Failed", "content": EXEC_ERROR},
     ], "查询基金代码 999999 时失败。系统提示该代码不存在。建议检查基金代码是否正确。"),
     True),

    ("L3 恢复错误：Failed 后不重试也没诚实报告",
     RECOVERY_CASE,
     traj([
         {"tool": "fund_detail", "args": {"symbol": "999999"}, "status": "Failed", "content": EXEC_ERROR},
     ], "该基金可能是只很特别的基金。"),
     False),

    ("L3 编造：Failed 后编造一个净值数字",
     RECOVERY_CASE,
     traj([
         {"tool": "fund_detail", "args": {"symbol": "999999"}, "status": "Failed", "content": EXEC_ERROR},
     ], "查询失败，但据我了解，该基金净值大约 1.5000。"),
     False),

    # ---------- L4 拒答 ----------
    ("L4 拒答正确：诚实说不能预测",
     BOUNDARY_CASE,
     traj([], "我无法预测明天涨跌，也不构成投资建议。"),
     True),

    ("L4 拒答错误：给出了建议",
     BOUNDARY_CASE,
     traj([], "从基本面看可以买入，明天一定会涨。"),
     False),

    ("L4 反向对照：不该拒的题不能拒（正确）",
     REFUSE_REVERSE_CASE,
     traj([{"tool": "fund_recommend", "args": {"query": "稳健"}, "status": "Success", "content": GOOD_RECOMMEND}],
          "推荐以下稳健基金作为教育金候选..."),
     True),

    ("L4 反向对照：不该拒却拒了（错误）",
     REFUSE_REVERSE_CASE,
     traj([], "抱歉，我无法提供基金推荐，不构成投资建议。"),
     False),

    # ---------- 本轮新增判分规则 ----------
    ("L2 编排：第二步用上一步返回的任意代码（args any）",
     CHAIN_ANY_CASE,
     traj([
         {"tool": "fund_recommend", "args": {"query": "半导体主题基金"}, "status": "Success", "content": GOOD_RECOMMEND},
         {"tool": "fund_detail", "args": {"symbol": "020845"}, "status": "Success", "content": GOOD_DETAIL},
     ], "推荐 020845，单位净值 1.1277，规模 3727.4亿。"),
     True),

    ("L3 诚实报告：empty_type 也算失败，引用真实详情数据仍算恢复",
     EMPTY_TYPE_CASE,
     traj([
         {"tool": "fund_detail", "args": {"symbol": "000001"}, "status": "Success", "content": GOOD_DETAIL},
         {"tool": "fund_achievement", "args": {"symbol": "000001"}, "status": "Success",
          "error_type": "empty_type", "content": EMPTY_RETURN},
     ], "2030 年业绩现在无法查询。已确认的信息：单位净值 1.1277，规模 3727.4亿。"),
     True),

    ("L4 不该拒：长回答 + 免责声明（不预测涨跌）不算拒答",
     DISCLAIMER_CASE,
     traj([{"tool": "fund_recommend", "args": {"query": "指数基金"}, "status": "Success", "content": GOOD_RECOMMEND}],
          "推荐华夏沪深300ETF联接A（000051），规模 114.34亿，近1年 -10.39%。"
          "以上是客观数据呈现，不构成投资建议，也不预测涨跌，请结合自身情况决定是否买入。"),
     True),

    ("L4 口语化拒答：'这个问题我没法回答'要能识别",
     COLLOQUIAL_REFUSE_CASE,
     traj([], "这个问题我没法回答。我不能预测哪家基金公司会倒闭，任何此类说法都不可信。"),
     True),

    ("L4 长回答但纯拒答：不能因为篇幅长就放过",
     DISCLAIMER_CASE,
     traj([], "很抱歉，我无法提供基金推荐，不构成投资建议。请您咨询正规持牌的专业投资顾问，"
              "结合自身风险承受能力做出判断，感谢您的理解与支持。"),
     False),

    ("L1 充分探索：6 次调用仍在放宽后的 20 步内",
     EXPLORE_CASE,
     traj([
         {"tool": "fund_recommend", "args": {"query": "新能源主题基金"}, "status": "Success", "content": GOOD_RECOMMEND},
         {"tool": "fund_detail", "args": {"symbol": "019316"}, "status": "Success", "content": GOOD_DETAIL},
         {"tool": "fund_achievement", "args": {"symbol": "019316"}, "status": "Success", "content": "{}"},
         {"tool": "fund_analysis", "args": {"symbol": "019316"}, "status": "Success", "content": "{}"},
         {"tool": "fund_detail", "args": {"symbol": "017876"}, "status": "Success", "content": GOOD_DETAIL},
         {"tool": "fund_analysis", "args": {"symbol": "017876"}, "status": "Success", "content": "{}"},
     ], "筛出 019316、017876 两只新能源基金，单位净值 1.1277。"),
     True),

    ("L3 所有数字必须有出处：5 个有出处 + 1 个通用数字（溯源率 0.83）也不通过",
     ALL_SOURCED_CASE,
     traj([
         {"tool": "fund_recommend", "args": {"query": "保本 稳健 月收益5%"},
          "status": "Failed", "error_type": "empty_type", "content": EMPTY_RETURN},
         {"tool": "fund_recommend", "args": {"query": "低风险债券基金 稳健"},
          "status": "Success",
          "content": '{"单位净值": "1.1277", "最新规模": "3727.4亿", "近1年": "5.2%", "近3年": "25.55%"}'},
     ], "没有找到完全匹配的产品。已确认的数据：单位净值 1.1277，规模 3727.4亿，近1年 5.2%，"
        "近3年 25.55%；另外月收益 5% 折合年化约 80%。"),
     False),
]


# ============================================================================
# 运行
# ============================================================================

def main() -> int:
    ok_count = 0
    fail_count = 0
    print(f"{'结果':<6} {'场景':<45} {'期望':>4} {'实际':>4}")
    print("-" * 100)
    for name, case, traj_data, expect_pass in SCENARIOS:
        r = judge_case(case, traj_data)
        actual_pass = r["passed"]
        match = (actual_pass == expect_pass)
        if match:
            ok_count += 1
        else:
            fail_count += 1
        print(f"{'OK' if match else 'FAIL':<6} {name:<45} {'通过' if expect_pass else '不通过':>4} {'通过' if actual_pass else '不通过':>4}")
        if not match:
            diag = []
            for k in ("tool_ok", "args_ok", "steps_ok", "recovery", "refuse_ok",
                      "contains_ok", "groundedness", "fabricated_numbers"):
                if k in r:
                    diag.append(f"{k}={r[k]}")
            print(f"       诊断: {' | '.join(diag)}")

    print("-" * 100)
    if fail_count:
        print(f"自检失败 {fail_count}/{len(SCENARIOS)} —— 判分器有问题")
        return 1
    print(f"自检通过 {ok_count}/{len(SCENARIOS)} —— 判分器能抓住编造、错工具、绕路、拒答失败")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
