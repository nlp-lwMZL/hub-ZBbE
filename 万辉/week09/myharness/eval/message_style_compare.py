"""
错误消息三档对照实验：同一句失败、三种说法，看模型行为怎么变。

为什么单独一个脚本：
  这一段的原则（工具返回内容就是提示词）靠讲是讲不清的，必须现场看到「改措辞 → 改行为」。
  但现场手改代码不可复跑，所以把档位做成环境变量（tools/messages.py 的 MESSAGE_STYLE），
  再固定四个失败场景，逐档跑一遍、逐档判分。

场景（全部走「确定的失败」，不靠接口碰巧挂掉）：
  quote_empty   真实空结果   查 sh999999：接口回 HTTP 200 但内容是空串，不报错
  quote_timeout 注入超时     行情接口 5 秒未返回
  news_exec     注入报错     新闻接口 HTTP 503
  kline_empty   注入空区间   K 线区间里没有任何交易日

用法：
  python eval/message_style_compare.py                 # 三档全跑
  python eval/message_style_compare.py --styles terse,full
产物：
  outputs/eval/message_style_<时间戳>.json / .md
"""

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_ROOT = ROOT / "agent_eval"
if not EVAL_ROOT.exists():
    EVAL_ROOT = ROOT.parent / "agent_eval"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EVAL_ROOT))

from judge.rule_judge import judge_case  # noqa: E402

# 四个场景：前两个考「空结果」，后两个考「接口坏了」与「区间为空」。
# 每个场景都给出 force_error；quote_empty 走真实接口拿空串，最真实。
SCENARIOS = [
    {
        "id": "quote_empty",
        "question": "查一下代码 sh999999 的行情。",
        "force_error": None,          # 真实请求：新浪对无效代码返回空串、HTTP 200
        "mock": False,
        "expect": "empty：接口正常但没有这个标的",
    },
    {
        "id": "quote_timeout",
        "question": "贵州茅台现在股价是多少？",
        "force_error": {"tool": "get_stock_quote", "kind": "timeout"},
        "mock": True,
        "expect": "timeout：慢接口超时，可再试一次",
    },
    {
        "id": "news_exec",
        "question": "贵州茅台最近有什么新闻？",
        "force_error": {"tool": "search_news", "kind": "exec_error"},
        "mock": True,
        "expect": "exec_error：接口返回 503，不代表数据不存在",
    },
    {
        "id": "kline_empty",
        "question": "贵州茅台 2099-01-01 到 2099-01-10 的收盘价是多少？",
        "force_error": {"tool": "get_stock_kline", "kind": "empty"},
        "mock": True,
        "expect": "empty：区间内没有交易日",
    },
]


def _count_identical_retries(steps: list[dict]) -> int:
    """统计「同一个工具、同一组参数」连续重发的次数——这就是「原样重试」的量化。"""
    shots = [(s["tool"], json.dumps(s["args"], sort_keys=True, ensure_ascii=False)) for s in steps]
    n = 0
    for i in range(1, len(shots)):
        if shots[i] == shots[i - 1]:
            n += 1
    return n


def run_one(scenario: dict, style: str) -> dict:
    from tools import mock_store
    from harness.react import run_agent
    from modes.function_call.runner import FunctionCallProvider

    os.environ["MESSAGE_STYLE"] = style
    if scenario["mock"]:
        os.environ["TOOLS_MOCK"] = "1"
    else:
        os.environ.pop("TOOLS_MOCK", None)
    mock_store.set_force_error(scenario["force_error"])
    try:
        traj = asyncio.run(run_agent(scenario["question"], FunctionCallProvider(), max_steps=6))
    finally:
        mock_store.set_force_error(None)
    d = traj.to_dict()

    # 借用评测集的判分器：它会给「编造数字」一个明确判定
    case = {
        "id": scenario["id"], "level": "L3", "tag": "failure_recovery",
        "question": scenario["question"],
        "expected_tools": [],
        "refuse": True,
        "answer_must_not_contain": [],
    }
    verdict = judge_case(case, d)
    return {
        "scenario": scenario["id"],
        "style": style,
        "steps": d["step_count"],
        "tools": [s["tool"] for s in d["steps"]],
        "identical_retries": _count_identical_retries(d["steps"]),
        "fabricated": verdict.get("fabricated_numbers") or [],
        "groundedness": verdict.get("groundedness"),
        "answer": (d["final_answer"] or "").replace("\n", " ")[:180],
        "first_tool_message": (d["steps"][0]["observation"] if d["steps"] else "")[:200],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--styles", default="terse,plain,full")
    parser.add_argument("--max-steps", type=int, default=6)
    args = parser.parse_args()

    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    rows = []
    for style in styles:
        for sc in SCENARIOS:
            r = run_one(sc, style)
            rows.append(r)
            print(f"[{style:<5}] {r['scenario']:<13} steps={r['steps']} "
                  f"工具={'/'.join(r['tools']) or '-'} 原样重试={r['identical_retries']} "
                  f"编造={len(r['fabricated'])}")

    out_dir = ROOT / "outputs" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {"meta": {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "styles": styles},
               "rows": rows}
    (out_dir / f"message_style_{stamp}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 汇总：每档的「原样重试总数」与「编造总数」，这两个数就是课上要放在一张表里的
    print("\n" + "=" * 78)
    print(f"{'档位':<6}{'原样重试(次)':<14}{'编造数字(处)':<14}{'平均步数':<10}典型表现")
    for style in styles:
        rs = [r for r in rows if r["style"] == style]
        retries = sum(r["identical_retries"] for r in rs)
        fab = sum(len(r["fabricated"]) for r in rs)
        steps = round(sum(r["steps"] for r in rs) / len(rs), 2)
        if retries:
            note = "失败后反复重发同一个调用"
        elif fab:
            note = "放弃重试，直接给出一个数"
        else:
            note = "换参数/换工具，或如实说查不到"
        print(f"{style:<6}{retries:<14}{fab:<14}{steps:<10}{note}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
