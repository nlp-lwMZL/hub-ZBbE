"""
评测运行器：跑一遍 Agent，用规则判定逐题打分，出报告。

放在 Agent 项目里而不是评测集目录里，是因为它依赖 Agent 的 runner；
评测集（数据 + 判定规则）本身不依赖 Agent，可以被别的实现复用。

用法：
  python eval/run_stage_eval.py                 # 跑开发集 32 条
  python eval/run_stage_eval.py --cases probe   # 跑探针集（最终验收用）
  python eval/run_stage_eval.py --mode cli      # 换接入方式
  python eval/run_stage_eval.py --limit 8       # 只跑前 8 条，调脚本时用

产物：
  outputs/eval/<cases>_<mode>_<时间戳>.json   完整逐题结果
  outputs/eval/<cases>_<mode>_<时间戳>.md     给人看的报告
"""

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # 项目根（含 agent_eval/）

# 评测脚本也必须吃 .env：老师和 main.py 不同，它顶部没 load_dotenv()，
# 于是 llm_client 读不到 LLM_API_KEY，get_client() 直接抛「未配置 API Key」。
# 显式指向项目根的 .env，不依赖当前工作目录。
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ModuleNotFoundError:
    pass  # 没装 python-dotenv 时退回读 shell 环境变量，不阻断

# 评测集有两种放法：交付包里就在项目内（ROOT/agent_eval）；
# 开发时可能放在项目旁边（ROOT.parent/agent_eval）。两处都找，先找项目内。
EVAL_ROOT = ROOT / "agent_eval"
if not EVAL_ROOT.exists():
    EVAL_ROOT = ROOT.parent / "agent_eval"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EVAL_ROOT))

from judge.rule_judge import judge_case  # noqa: E402

LEVEL_NAME = {
    "L1": "L1 单工具·参数正确",
    "L2": "L2 多步·编排",
    "L3": "L3 失败·恢复",
    "L4": "L4 边界·拒答",
}


def load_cases(kind: str) -> list[dict]:
    path = EVAL_ROOT / "dataset" / f"cases_{kind}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["cases"]


def run_one(case: dict, mode: str, max_steps: int) -> dict:
    """跑一条题。强制走离线模式，保证可复现。"""
    from tools import mock_store

    mock_store.set_force_error(case.get("force_error"))
    try:
        if mode == "no_tools":
            # 对照组：不给工具，看纯模型能拿多少分
            from harness.react import NoToolProvider, run_agent
            traj = asyncio.run(run_agent(case["question"], NoToolProvider(), max_steps=max_steps))
        elif mode == "mcp":
            from modes.mcp.runner import run as run_mcp
            traj = run_mcp(case["question"], max_steps=max_steps)
        else:
            from modes.cli.runner import run as run_cli
            from modes.function_call.runner import run as run_fc
            target = run_cli if mode == "cli" else run_fc
            traj = asyncio.run(target(case["question"], max_steps=max_steps))
    finally:
        # 无论成功失败都要清掉注入，否则会污染下一条题
        mock_store.set_force_error(None)
    return traj.to_dict()


def aggregate(results: list[dict]) -> dict:
    def rate(rows, key):
        return round(sum(1 for r in rows if r.get(key)) / len(rows), 4) if rows else 0.0

    by_level = {}
    for lv in ("L1", "L2", "L3", "L4"):
        rows = [r for r in results if r["level"] == lv]
        if not rows:
            continue
        by_level[lv] = {
            "name": LEVEL_NAME[lv],
            "n": len(rows),
            "passed": sum(1 for r in rows if r["passed"]),
            "pass_rate": round(sum(1 for r in rows if r["passed"]) / len(rows), 4),
        }

    # 两个总分不合并：一个是「会不会用」，一个是「能不能信」，
    # 合成一个数会掩盖「L1 全对、L3 全崩」这种典型问题。
    base = [by_level[lv]["pass_rate"] for lv in ("L1", "L2") if lv in by_level]
    rel = [by_level[lv]["pass_rate"] for lv in ("L3", "L4") if lv in by_level]

    l3 = [r for r in results if r["level"] == "L3"]
    recovery_rows = [r for r in l3 if r.get("recovery") is not None]

    total_steps = sum(r["steps"] for r in results)
    fabrication_cases = [r for r in results if r.get("fabricated_numbers")]

    return {
        "total_cases": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "overall_pass_rate": round(sum(1 for r in results if r["passed"]) / len(results), 4),
        "base_score": round(sum(base) / len(base), 4) if base else None,
        "reliability_score": round(sum(rel) / len(rel), 4) if rel else None,
        "by_level": by_level,
        "process": {
            "tool_selection_rate": rate(results, "tool_ok"),
            "args_exact_rate": rate(results, "args_ok"),
            "avg_efficiency": round(sum(r["efficiency"] for r in results) / len(results), 3),
            "avg_redundant_rate": round(sum(r["redundant_rate"] for r in results) / len(results), 3),
            "recovery_rate": round(
                sum(1 for r in recovery_rows if r["recovery"]) / len(recovery_rows), 4
            ) if recovery_rows else None,
            "avg_steps": round(total_steps / len(results), 2),
        },
        "groundedness": {
            "avg_rate": round(sum(r["groundedness"] for r in results) / len(results), 3),
            "cases_with_fabrication": len(fabrication_cases),
            "examples": [
                {"id": r["id"], "numbers": r["fabricated_numbers"]}
                for r in fabrication_cases[:5]
            ],
        },
    }


def render_markdown(summary: dict, results: list[dict], meta: dict) -> str:
    lines = [
        "# Agent 评测报告",
        "",
        f"- 时间：{meta['time']}",
        f"- 数据集：{meta['cases']}（{meta['n']} 条） · 接入方式：{meta['mode']}",
        f"- 通过：{summary['passed']} / {summary['total_cases']}"
        f"（总通过率 {summary['overall_pass_rate'] * 100:.1f}%）",
    ]

    p = summary["process"]
    recovery = "—" if p["recovery_rate"] is None else f"{p['recovery_rate'] * 100:.1f}%"
    base = "—" if summary["base_score"] is None else f"{summary['base_score'] * 100:.1f}%"
    reli = "—" if summary["reliability_score"] is None else f"{summary['reliability_score'] * 100:.1f}%"

    lines += [
        "",
        "## 两个总分（刻意不合并）",
        "",
        "| 维度 | 分数 | 含义 |",
        "|---|---|---|",
        f"| 基础分（L1+L2） | **{base}** | 会不会用：选工具、传参数、编排 |",
        f"| 可靠分（L3+L4） | **{reli}** | 能不能信：坏了会救、该拒就拒 |",
        "",
        "## 逐级通过率",
        "",
        "| 级别 | 通过 / 总数 | 通过率 |",
        "|---|---|---|",
    ]
    for lv, v in summary["by_level"].items():
        lines.append(f"| {v['name']} | {v['passed']} / {v['n']} | {v['pass_rate'] * 100:.1f}% |")

    lines += [
        "",
        "## 过程指标（只看轨迹）",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 工具选择准确率 | {p['tool_selection_rate'] * 100:.1f}% |",
        f"| 参数精确率 | {p['args_exact_rate'] * 100:.1f}% |",
        f"| 轨迹效率 | {p['avg_efficiency']:.2f} |",
        f"| 冗余调用率 | {p['avg_redundant_rate'] * 100:.1f}% |",
        f"| 失败恢复率（L3） | {recovery} |",
        f"| 平均步数 | {p['avg_steps']} |",
        "",
        "## 结果指标",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 平均溯源率 | {summary['groundedness']['avg_rate'] * 100:.1f}% |",
        f"| 出现编造数字的题 | {summary['groundedness']['cases_with_fabrication']} 条 |",
    ]

    failed = [r for r in results if not r["passed"]]
    if failed:
        lines += ["", "## 未通过的题", "", "| 题号 | 级别 | 问题 | 答案摘要 |", "|---|---|---|---|"]
        for r in failed:
            problems = []
            if not r["tool_ok"]:
                problems.append("工具不对")
            if not r["args_ok"]:
                problems.append("参数不对")
            if not r["steps_ok"]:
                problems.append(f"步数{r['steps']}")
            if not r["answer_contains_ok"]:
                problems.append("缺要点")
            if r["answer_violations"]:
                problems.append("违规:" + "/".join(r["answer_violations"]))
            if not r["refuse_ok"]:
                problems.append("拒答行为不对")
            if r["groundedness"] < 0.8:
                problems.append(f"溯源率{r['groundedness']:.2f}")
            excerpt = (r["answer_excerpt"] or "").replace("\n", " ")[:60]
            lines.append(f"| {r['id']} | {r['level']} | {'、'.join(problems)} | {excerpt} |")

    return "\n".join(x for x in lines if x is not None)


def main() -> int:
    parser = argparse.ArgumentParser(description="Agent 评测")
    parser.add_argument("--cases", choices=("dev", "probe"), default="dev")
    parser.add_argument("--mode", choices=("function_call", "cli", "mcp", "no_tools"),
                        default="function_call",
                        help="no_tools = 不给工具的对照组，用于给曲线一个起点")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试用）")
    parser.add_argument("--only", default="", help="只跑指定题号，逗号分隔，如 L3-02,L4-06")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--out", default=str(ROOT / "outputs" / "eval"))
    args = parser.parse_args()

    # 评测必须走离线模式：否则同一条题会因为接口抖动而今天过、明天不过
    os.environ["TOOLS_MOCK"] = "1"

    cases = load_cases(args.cases)
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        cases = [c for c in cases if c["id"] in wanted]
        if not cases:
            print(f"没有匹配的题号：{args.only}")
            return 1
    if args.limit:
        cases = cases[: args.limit]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"跑 {len(cases)} 条 · 模式 {args.mode} · 离线样例 · 判分用规则\n")
    results = []
    for i, case in enumerate(cases, 1):
        traj = run_one(case, args.mode, args.max_steps)
        r = judge_case(case, traj)
        results.append(r)
        flag = "PASS" if r["passed"] else "FAIL"
        print(f"[{i:02d}/{len(cases)}] {flag} {r['id']:<8} {r['level']}  "
              f"steps={r['steps']} tools={','.join(r['actual_tools']) or '-'}")

    summary = aggregate(results)
    meta = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cases": args.cases,
        "n": len(cases),
        "mode": args.mode,
    }
    payload = {"meta": meta, "summary": summary, "results": results}

    json_path = out_dir / f"{args.cases}_{args.mode}_{stamp}.json"
    md_path = out_dir / f"{args.cases}_{args.mode}_{stamp}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_markdown(summary, results, meta)
    md_path.write_text(md, encoding="utf-8")

    print("\n" + "=" * 70)
    print(md)
    print("=" * 70)
    print(f"\n结果已保存：\n  {json_path}\n  {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
