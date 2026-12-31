"""
投研小组入口：跑一遍图，逐节点打印，写一份可回看的记录。

教学重点：
   1. multi-agent = 角色分工 + 共享状态 + 图上的边；
   2. 两路检索并行，分析师等两路都完成才跑；
   3. 审查不通过会退回重写，退回次数有上限——图不会无限循环；
   4. 问题可以是任意的：材料答不了时，小组会拒答并说明原因。

使用方式（在本项目根目录）：
   python multi_agent/run_team.py                    # 离线：需要模型的节点用启发式
   python multi_agent/run_team.py --live             # 真模型（需配置 LLM_API_KEY）
   python multi_agent/run_team.py --question "..."   # 换个问题
   python multi_agent/run_team.py --json             # 输出 JSON（页面服务用）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.paths import LOGS  # noqa: E402

DEFAULT_QUESTION = "对比太极股份与海康威视 2024 年的营业收入与研发投入占营业收入比例，给出结论并标注出处。"

# 页面上的示例问题。expect 是给人看的预期：answer = 材料答得了，refuse = 应该拒答。
# 前四个练「换个问题也能答」，后三个练「答不了就拒答」——三条拒答各走一条不同的路：
#   年份不在语料里 / 要的是预测 / 菜单里没有这个行项目。
SAMPLE_QUESTIONS = [
    {"label": "营收与研发占比", "expect": "answer", "question": DEFAULT_QUESTION},
    {"label": "跨年研发投入", "expect": "answer",
     "question": "两家公司 2023 年和 2024 年的研发投入金额分别是多少？谁的研发投入增长更快？"},
    {"label": "单家资产与每股收益", "expect": "answer",
     "question": "海康威视 2024 年的总资产、归母净资产和基本每股收益是多少？"},
    {"label": "研发资本化", "expect": "answer", "question": "两家公司的研发投入资本化情况如何？"},
    {"label": "应拒答：2025 年", "expect": "refuse", "question": "太极股份 2025 年的营业收入是多少？"},
    {"label": "应拒答：预测明年", "expect": "refuse", "question": "哪家公司明年的营收增长更快？"},
    {"label": "应拒答：市盈率", "expect": "refuse", "question": "海康威视 2024 年的市盈率是多少？"},
]


def _jsonable(value):
    """LangGraph 返回的状态里可能有元组等类型，统一转成能写 JSON 的形状。"""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def run_team(*, live: bool = False, question: str = DEFAULT_QUESTION) -> dict:
    # 懒加载：langgraph 首次 import 可能要十几秒到一分钟，
    # 页面启动时只要示例问题（SAMPLE_QUESTIONS）不该被它卡住，所以放到真跑图时再 import。
    from multi_agent.graph import GRAPH_SPEC, build_graph

    question = (question or "").strip() or DEFAULT_QUESTION
    graph = build_graph(offline=not live)
    config = {"configurable": {"thread_id": "demo-1"}}
    inputs = {"question": question, "scope": {}, "analysis": {}, "plan": [], "evidence": [],
              "numbers": {"items": [], "calcs": []}, "draft": "", "review": {},
              "loop_count": 0, "log": []}

    updates = []
    for chunk in graph.stream(inputs, config=config, stream_mode="updates"):
        for node, delta in chunk.items():
            updates.append({
                "node": node,
                "delta": _jsonable(delta),
                "state": _jsonable(graph.get_state(config).values),
            })

    final = _jsonable(graph.get_state(config).values)
    record = {"question": question, "mode": "live" if live else "offline",
              "graph": GRAPH_SPEC, "updates": updates, "final": final}
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "team_run.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return record


def print_record(record: dict) -> None:
    print(f"问题：{record['question']}\n模式：{record['mode']}\n")
    for i, u in enumerate(record["updates"], 1):
        print(f"第 {i} 步  [{u['node']}]")
        for line in u["delta"].get("log", []):
            print(f"    {line}")
    final = record["final"]
    verdict = "通过" if final["review"].get("passed") else "未通过"
    print(f"\n退回次数：{final['loop_count']}  审查：{verdict}")
    print("\n----- 最终稿 -----")
    print(final["draft"])


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph 投研小组")
    parser.add_argument("--live", action="store_true", help="用真模型（默认离线）")
    parser.add_argument("--question", default=DEFAULT_QUESTION, help="要问小组的问题")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()
    record = run_team(live=args.live, question=args.question)
    if args.json:
        print(json.dumps(record, ensure_ascii=False))
    else:
        print_record(record)
        print("\n记录已写入 outputs/logs/team_run.json")


if __name__ == "__main__":
    main()
