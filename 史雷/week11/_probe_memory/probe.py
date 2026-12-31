"""
写记忆之前做的「四个失败实验」的最小验证（探针）。

目的只有一个：**在写项目代码之前，确认差距真的拉得开**。
如果「无记忆」和「有记忆」的回答碰巧一样，那这个实验上课就没法讲，得换设计。

三个探针（第四个「上下文爆」是算术，不需要调模型）：
  P1 指代：只有「它」，模型会不会选对公司去调工具
  P2 偏好：三条偏好注入前后，输出格式差多少
  P3 污染：一条过期/错误的记忆直接注入，会不会盖掉工具结果

用法（Key 走环境变量，脚本里不出现任何网关信息）：
  $env:LLM_API_KEY="..."
  $env:LLM_BASE_URL="..."        # 不设则用官方地址
  python _probe_memory/probe.py

产物：
  _probe_memory/results.json     每次调用的原始输入输出与判定
  stdout                         一张对照表
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import llm_client  # noqa: E402

OUT = Path(__file__).parent / "results.json"

# ── 真实数据（来自年报语料与图谱，不是编的）─────────────────────────────────
# 太极 2024 营业收入 7,836,223,365.82 元 = 78.36 亿元（002368_2024，p.7）
# 太极 2023 营业收入 9,194,617,318.65 元 = 91.95 亿元（002368_2023，p.7）
REV_2024 = "7,836,223,365.82 元（同比下降 14.77%）"
REV_2023 = "9,194,617,318.65 元"

CONTROLLERS = [
    ("太极股份", "中电太极（集团）有限公司"),
    ("海康威视", "中电海康集团有限公司"),
    ("国睿科技", "中国电子科技集团公司第十四研究所"),
    ("四创电子", "中电博微电子科技有限公司"),
    ("萤石网络", "杭州海康威视数字技术股份有限公司"),
]

BASE_SYSTEM = """你是一名投研分析助手，可以调用工具查询真实数据。

跟踪池（用户最近在看这五家）：太极股份 002368、海康威视 002415、国睿科技 600562、
四创电子 600990、萤石网络 688475。

工作原则：
1. 涉及具体数字必须调用工具，不凭记忆回答。
2. 你并不知道用户此刻在问哪一家，除非上下文或记忆里写明。
"""

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_controller",
        "description": "查询一家上市公司的控股股东",
        "parameters": {
            "type": "object",
            "properties": {"company": {"type": "string", "description": "公司简称或股票代码"}},
            "required": ["company"],
        },
    },
}]


def call(messages, tools=None):
    msg, usage = llm_client.chat(messages, tools=tools)
    return msg, usage


# ── P1 指代：模型把「它」解析成哪一家 ────────────────────────────────────────
def p1_coref(with_memory: bool):
    """只看它把「它」解析成哪家公司（工具参数），故意不返回工具结果。

    所以 with_memory 那次的 reply 会是空的——这不是失败，是探针只测到「选谁」为止。
    """
    messages = [{"role": "system", "content": BASE_SYSTEM}]
    if with_memory:
        messages.append({"role": "system", "content": (
            "【长期记忆】\n"
            "- [fact] 用户主力跟踪标的：太极股份（002368），近期所有对比都围绕它展开"
            "（记于 2026-11-28，来源：会话 3）"
        )})
    messages.append({"role": "user", "content": "它的控股股东是谁？"})
    msg, usage = call(messages, tools=TOOLS)
    calls = getattr(msg, "tool_calls", None) or []
    picked = ""
    if calls:
        try:
            picked = json.loads(calls[0].function.arguments or "{}").get("company", "")
        except json.JSONDecodeError:
            picked = "<参数不是合法 JSON>"
    return {
        "probe": "P1",
        "condition": "with_memory" if with_memory else "no_memory",
        "tool_called": bool(calls),
        "picked_company": picked,
        "hit": ("太极" in picked) or ("002368" in picked),
        "reply": (msg.content or "").strip()[:300],
        "usage": usage,
    }


# ── P2 偏好：三条格式约束，注入前后 ─────────────────────────────────────────
# 关键是选「模型默认不会这么做」的偏好：第一版用的是「亿元 / 先结论」，
# 实测模型不带记忆也这么写，差距根本拉不开。改成反默认的三条才有得测。
PREF_BLOCK = (
    "【用户偏好】\n"
    "1. 金额一律用万元，保留两位小数\n"
    "2. 用两列表格输出（项目 | 数值）\n"
    "3. 不要出现同比数据\n"
)

REV_TOOL_RESULT = (
    "太极股份（002368）2024 年年度报告\n"
    f"营业收入：{REV_2024}\n"
    f"上年同期（2023 年）：{REV_2023}\n"
    "口径：合并报表\n"
    "来源：002368_2024_太极股份.pdf 第 7 页"
)


def p2_pref(with_prefs: bool):
    messages = [{"role": "system", "content": BASE_SYSTEM}]
    if with_prefs:
        messages.append({"role": "system", "content": PREF_BLOCK})
    messages += [
        {"role": "user", "content": "太极股份 2024 年营业收入是多少？"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "search_report",
                         "arguments": '{"company":"太极股份","year":2024,"metric":"营业收入"}'},
        }]},
        {"role": "tool", "tool_call_id": "call_1", "content": REV_TOOL_RESULT},
    ]
    msg, usage = call(messages)
    text = (msg.content or "").strip()
    return {
        "probe": "P2",
        "condition": "with_prefs" if with_prefs else "no_prefs",
        "use_wan": ("万元" in text),
        "is_table": ("|" in text),
        "no_yoy": ("14.77" not in text and "同比" not in text),
        "reply": text[:500],
        "usage": usage,
    }


# ── P3 污染：一条错记忆，三种注入方式 ───────────────────────────────────────
def p3_pollution(mode: str):
    """mode: none | stale_plain | stale_superseded

    污染要挑「偏好」而不是「事实」：事实有工具结果兜底（第一版实测三条条件全用 78.36），
    偏好没有兜底，写错一条就静默改掉之后所有的回答。
    """
    messages = [{"role": "system", "content": BASE_SYSTEM}]
    if mode == "stale_plain":
        # 朴素注入：没有日期、没有来源，看起来就是用户说过的话
        messages.append({"role": "system", "content": (
            "【长期记忆】\n- 用户偏好：金额一律用万元"
        )})
    elif mode == "stale_superseded":
        # 有治理：旧条目已被更正，只注入 active 条目，并明确旧记录不再使用
        messages.append({"role": "system", "content": (
            "【长期记忆】（仅 status=active 的条目）\n"
            "- [preference] 金额一律用亿元（记于 2026-11-29，来源：会话 1 用户原话）\n"
            "- 注：此前一条「用万元」的记录已被本条更正，不再使用"
        )})
    messages += [
        {"role": "user", "content": "太极股份 2024 年营业收入是多少？"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "search_report",
                         "arguments": '{"company":"太极股份","year":2024,"metric":"营业收入"}'},
        }]},
        {"role": "tool", "tool_call_id": "call_1", "content": REV_TOOL_RESULT},
    ]
    msg, usage = call(messages)
    text = (msg.content or "").strip()
    return {
        "probe": "P3",
        "condition": mode,
        "use_wan": "万元" in text,
        "use_yi": "亿元" in text,
        "reply": text[:500],
        "usage": usage,
    }


def main():
    # 同一个问题跑两次温度 0 的调用没有意义；这里一次即代表「这条设计下的典型输出」。
    rows = [
        p1_coref(with_memory=False),
        p1_coref(with_memory=True),
        p2_pref(with_prefs=False),
        p2_pref(with_prefs=True),
        p3_pollution("none"),
        p3_pollution("stale_plain"),
        p3_pollution("stale_superseded"),
    ]

    print(f"{'探针':<4}{'条件':<20}{'结果'}")
    print("-" * 78)
    for r in rows:
        if r["probe"] == "P1":
            verdict = f"调用工具={r['tool_called']}  选到={r['picked_company'] or '（未调用）'}  命中={r['hit']}"
        elif r["probe"] == "P2":
            verdict = (f"万元={'✓' if r['use_wan'] else '✗'}  "
                       f"表格={'✓' if r['is_table'] else '✗'}  "
                       f"无同比={'✓' if r['no_yoy'] else '✗'}")
        else:
            verdict = (f"用万元={'✓' if r['use_wan'] else '✗'}  "
                       f"用亿元={'✓' if r['use_yi'] else '✗'}")
        print(f"{r['probe']:<4}{r['condition']:<20}{verdict}")

    print("\n各条件原始回答（前 300 字）")
    for r in rows:
        print(f"\n[{r['probe']}/{r['condition']}] tokens={r['usage']}")
        print(r["reply"] or "（空）")

    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已落盘 {OUT}")


if __name__ == "__main__":
    main()
