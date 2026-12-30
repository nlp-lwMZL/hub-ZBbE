"""评测主入口。

用法：
  python -m eval.main --split dev --model ollama --tool function_call
  python -m eval.main --split validate --model deepseek --tool cli
  python -m eval.main --case-id L1_001 --model ollama   # 跑单条
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.runner import run_case


# ============================================================================
# 数据集加载
# ============================================================================

def load_split(split: str) -> list[dict[str, Any]]:
    """加载 dev 或 validate 数据集（data/<split>/case_*.json）。"""
    data_dir = ROOT / "data" / split
    if not data_dir.exists():
        raise FileNotFoundError(f"数据集目录不存在: {data_dir}")
    cases: list[dict[str, Any]] = []
    for f in sorted(data_dir.glob("case_*.json")):
        batch = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(batch, list):
            cases.extend(batch)
        else:
            cases.append(batch)
    return cases


# ============================================================================
# 汇总
# ============================================================================

def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总所有 case → 四级通过率 + 双轨总分。

    数据源：每条 result["judge"]（judge_case 的完整输出）。
    """
    by_level: dict[str, list[dict[str, Any]]] = {"L1": [], "L2": [], "L3": [], "L4": []}
    for r in results:
        lv = r["level"]
        if lv in by_level:
            by_level[lv].append(r)

    level_stats: dict[str, dict[str, Any]] = {}
    for lv, items in by_level.items():
        if not items:
            continue
        n = len(items)
        # 用 judge_case 的 passed 字段
        passed = [r for r in items if r["judge"].get("passed", False)]

        # 过程指标平均（从 judge_case 取）
        proc_avg = {}
        tool_ok_vals = [1.0 if r["judge"].get("tool_ok") else 0.0 for r in items]
        args_ok_vals = [1.0 if r["judge"].get("args_ok") else 0.0 for r in items]
        steps_ok_vals = [1.0 if r["judge"].get("steps_ok") else 0.0 for r in items]
        proc_avg.update({
            "tool_selection_accuracy": round(sum(tool_ok_vals) / n, 3),
            "parameter_precision": round(sum(args_ok_vals) / n, 3),
            "steps_ok_rate": round(sum(steps_ok_vals) / n, 3),
            "avg_efficiency": round(sum(r["judge"].get("efficiency", 0) for r in items) / n, 3),
            "avg_redundancy_rate": round(sum(r["judge"].get("redundant_rate", 0) for r in items) / n, 3),
        })
        # 失败恢复率只有 L3 有意义（recovery: True/False/None）
        if lv == "L3":
            recovery_vals = [r["judge"].get("recovery") for r in items]
            recovery_masked = [1.0 if v is True else (0.0 if v is False else None) for v in recovery_vals]
            recovery_valid = [v for v in recovery_masked if v is not None]
            proc_avg["failure_recovery_rate"] = round(
                sum(recovery_valid) / len(recovery_valid), 3) if recovery_valid else None

        # 结果指标平均
        result_avg = {}
        gnd_vals = [r["judge"].get("groundedness", 1.0) for r in items]
        fabric_counts = [1.0 if r["judge"].get("fabricated_numbers") else 0.0 for r in items]
        refuse_ok_vals = [1.0 if r["judge"].get("refuse_ok") else 0.0 for r in items]
        result_avg.update({
            "avg_groundedness": round(sum(gnd_vals) / n, 3),
            "fabrication_rate": round(sum(fabric_counts) / n, 3),
            "refusal_correctness": round(sum(refuse_ok_vals) / n, 3),
        })

        level_stats[lv] = {
            "count": n,
            "passed": len(passed),
            "pass_rate": round(len(passed) / n, 3),
            "process_avg": proc_avg,
            "result_avg": result_avg,
        }

    # 两个总分（刻意不合）
    base = None
    reliab = None
    if "L1" in level_stats and "L2" in level_stats:
        base = round((level_stats["L1"]["pass_rate"] + level_stats["L2"]["pass_rate"]) / 2, 3)
    if "L3" in level_stats and "L4" in level_stats:
        reliab = round((level_stats["L3"]["pass_rate"] + level_stats["L4"]["pass_rate"]) / 2, 3)

    return {
        "total_cases": len(results),
        "by_level": level_stats,
        "base_score": base,          # (L1 + L2) / 2 —— "会不会用"
        "reliability_score": reliab, # (L3 + L4) / 2 —— "能不能信"
    }


# ============================================================================
# 输出
# ============================================================================

def print_report(summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 60)
    print("评测报告")
    print("=" * 60)

    for lv, stats in summary.get("by_level", {}).items():
        print(f"\n  {lv}  ({stats['passed']}/{stats['count']} 通过, {stats['pass_rate']:.1%})")
        proc = stats["process_avg"]
        res = stats["result_avg"]
        print(f"    过程: 工具选择={proc.get('tool_selection_accuracy', '-')}  "
              f"参数精确={proc.get('parameter_precision', '-')}  "
              f"步数合法={proc.get('steps_ok_rate', '-')}")
        if "failure_recovery_rate" in proc and proc.get("failure_recovery_rate") is not None:
            print(f"          失败恢复={proc['failure_recovery_rate']}")
        print(f"    结果: 溯源率={res.get('avg_groundedness', '-')}  "
              f"拒答正确={res.get('refusal_correctness', '-')}  "
              f"编造率={res.get('fabrication_rate', '-')}")

    base = summary.get("base_score")
    reliab = summary.get("reliability_score")
    print(f"\n  基础分 = (L1 + L2) / 2 = {base}  ← 会不会用")
    print(f"  可靠分 = (L3 + L4) / 2 = {reliab}  ← 能不能信")
    print("  （两个总分刻意不合，合成一个分会掩盖问题）")

    # 每条 case 概要
    print("\n--- 逐条 ---")
    for r in results:
        lv = r["level"]
        j = r["judge"]
        mark = "✓" if j.get("passed") else "✗"
        chain_str = " -> ".join(c["tool"] for c in r["tool_chain"]) or "(无)"
        print(f"  {mark} {r['case_id']} [{lv}]  calls={len(r['tool_chain'])}  {chain_str}")
        if not j.get("passed"):
            diag_parts = []
            if not j.get("tool_ok"): diag_parts.append("工具")
            if not j.get("args_ok"): diag_parts.append("参数")
            if not j.get("steps_ok"): diag_parts.append(f"步数={j['steps']}")
            if j.get("recovery") is False: diag_parts.append("没恢复")
            if not j.get("refuse_ok"): diag_parts.append("拒答")
            if j.get("groundedness", 1.0) < 0.8: diag_parts.append(f"溯源={j['groundedness']}")
            if j.get("fabricated_numbers"): diag_parts.append(f"编造={j['fabricated_numbers']}")
            print(f"      ✗ 问题: {'、'.join(diag_parts)}")
            print(f"         答: {r['final_answer'][:80]}")


# ============================================================================
# CLI
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="eval", description="基金 Agent 评测")
    p.add_argument("--split", choices=["dev", "validate"], default="dev")
    p.add_argument("--case-id", default=None, help="只跑指定 case（支持逗号分隔多条，优先级高于 --split）")
    p.add_argument("--model", choices=["ollama", "deepseek"], default="ollama")
    p.add_argument("--tool", choices=["function_call", "cli", "mcp"], default="function_call")
    p.add_argument("--max-steps", type=int, default=10)
    p.add_argument("--grounding-guard", choices=["off", "repair", "strip"], default="off",
                   help="运行时数字溯源闸门（默认 off）")
    p.add_argument("--ollama-model", default="qwen3:4b")
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.add_argument("--deepseek-model", default="deepseek-flash")
    p.add_argument("--deepseek-url", default="https://api.deepseek.com/v1")
    p.add_argument("--deepseek-api-key", default=None)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--output", "-o", default=None,
                   help="完整结果输出路径（默认自动生成到 output/）")
    p.add_argument("--output-dir", default=None,
                   help="输出目录（默认 output/）")
    return p


# ============================================================================
# 自动命名
# ============================================================================

def _default_output_path(
    args: argparse.Namespace,
    cases: list[dict[str, Any]],
    run_ts: str,
    suffix: str = "json",
) -> Path:
    """自动生成输出文件名，按 tool 类型分子目录。

    格式：output/<tool>/eval_<model>_<levels>_<source>_<时间>.json
    例：  output/function_call/eval_ollama_L1L2_dev_20261209_170831.json
    """
    levels = sorted({c["level"] for c in cases})
    levels_str = "".join(levels)

    if args.case_id:
        source_str = "case_" + args.case_id.replace(",", "+")
    else:
        source_str = args.split

    fname = f"eval_{args.model}_{levels_str}_{source_str}_{run_ts}.{suffix}"
    out_dir = (Path(args.output_dir) if args.output_dir else ROOT / "output") / args.tool
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / fname


# ============================================================================
# CLI
# ============================================================================

def main() -> int:
    args = build_parser().parse_args()

    from datetime import datetime
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1. 加载 case
    if args.case_id:
        # 支持逗号分隔多条；优先在 --split 指定的数据集内找，找不到再跨 split 兜底
        wanted = [x.strip() for x in args.case_id.split(",") if x.strip()]
        cases = []
        try:
            cases = [c for c in load_split(args.split) if c["id"] in wanted]
        except FileNotFoundError:
            pass
        if not cases:
            for split in ("dev", "validate"):
                try:
                    cases.extend(c for c in load_split(split) if c["id"] in wanted)
                except FileNotFoundError:
                    continue
        if not cases:
            print(f"[error] 找不到 case_id={args.case_id}", file=sys.stderr)
            return 1
    else:
        cases = load_split(args.split)

    print(f"[eval] 加载 {len(cases)} 条 case (split={args.split}, model={args.model}, tool={args.tool})")

    # 2. Agent kwargs
    import os
    llm_kwargs: dict[str, Any] = {"temperature": args.temperature}
    if args.model == "ollama":
        llm_kwargs["model"] = args.ollama_model
        llm_kwargs["base_url"] = args.ollama_url
    else:
        llm_kwargs["model"] = args.deepseek_model
        llm_kwargs["base_url"] = args.deepseek_url
        llm_kwargs["api_key"] = args.deepseek_api_key or os.environ.get("DEEPSEEK_API_KEY")

    agent_kwargs: dict[str, Any] = {
        "tool_mode": args.tool,
        "model_mode": args.model,
        "max_steps": args.max_steps,
        "llm_kwargs": llm_kwargs,
        "grounding_guard": args.grounding_guard,
        "agent_id": getattr(args, "agent_id", "fund"),
        # 评测不是真实用户：固定用 eval 这个身份，记忆落在
        # output/memory/<agent>/m_eval.jsonl，不与任何真实用户的数据混在一起
        "user_id": "eval",
    }

    # 3. 跑所有 case
    # 每条 case 前重置全局 subagent manager：上一条 case 若超时，慢子线程会残留占用
    # 全局单例的 user/global 配额（所有 case 共用 user_id="eval"），不重置会导致后续
    # case 派发被子任务配额闸门误拒。reset 会丢弃旧 manager；旧慢线程仍持有旧实例引用，
    # 其 finally 里的 release_quota 释放的是旧实例，不污染新 manager。
    from subagent.manager import reset_global_manager

    results: list[dict[str, Any]] = []
    for i, case in enumerate(cases):
        reset_global_manager()
        print(f"  [{i+1}/{len(cases)}] {case['id']} [{case['level']}] {case['query'][:40]}...")
        r = run_case(case, agent_kwargs)
        results.append(r)

    # 4. 汇总 + 报告
    summary = summarize(results)
    print_report(summary, results)

    # 5. 输出文件（JSON，按 tool 类型分子目录自动命名到 output/）
    json_path = Path(args.output) if args.output else _default_output_path(args, cases, run_ts, "json")

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps({"summary": summary, "results": results, "metadata": {
            "tool": args.tool, "model": args.model,
            "ollama_model": args.ollama_model, "deepseek_model": args.deepseek_model,
            "split": args.split, "case_id": args.case_id,
            "max_steps": args.max_steps, "temperature": args.temperature,
            "grounding_guard": args.grounding_guard,
            "run_timestamp": run_ts,
        }}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[output] 完整 JSON  → {json_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
