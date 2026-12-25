"""
在**同一条录制的轨迹**上比较五种策略（不压缩 + 四种压缩）。

为什么必须同一条轨迹：
  每种策略各跑一遍真实会话，工具返回的内容、模型的措辞都不一样，
  比出来的差值里混着「这次读到的原文恰好更长」这种噪声。先录一次，再重放。

重放方式与真实循环一致：每一轮都用「从头累积的消息序列」重新组装，
和 react.py 里 `turns` 只增不改、每轮调 build() 的做法相同；
固定开销也按真实请求算——工具 schema 用发给接口的那一份，技能索引按默认开启计入。
（记忆块随记忆库内容变化，重放时不计入。）

用法：
  python eval/compare_strategies.py --trace eval/traces/deep_read.json
  python eval/compare_strategies.py --trace ... --summarizer stub   # 不调模型

产物：
  eval/traces/strategy_compare_<name>.json
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.paths import load_tokenizer                              # noqa: E402
from harness.context import ContextManager, TokenCounter, Turn  # noqa: E402
from harness.react import default_system_prompt                  # noqa: E402
from skills import registry as skill_registry                     # noqa: E402
from tools import registry                                       # noqa: E402

STRATEGIES = ["none", "window", "truncate", "summary", "externalize"]


def load_counter(exact: bool) -> TokenCounter:
    """优先用真实 tokenizer（查找规则见 common/paths.py）；
    指定了 --no-exact、或者找不到 tokenizer 时退回估算，并在结果里标明。"""
    if not exact:
        return TokenCounter()
    return TokenCounter(load_tokenizer())


def flatten(trace: dict) -> list[Turn]:
    turns: list[Turn] = []
    for t in trace["turns"]:
        for m in t.get("new_turns") or []:
            turns.append(Turn(m["role"], m["content"], m.get("kind", "chat"),
                              m.get("tool_name", "")))
    return turns


def make_summarizer(mode: str):
    if mode == "stub":
        # 固定长度占位：只为了让「摘要」这条策略能跑完，不参与「摘要质量」的评价。
        return lambda text: ("用户已读过多份年报章节，结论见后。" * 20)[:600]

    def _real(text: str) -> str:
        from common import llm_client
        msg, _ = llm_client.chat([
            {"role": "system", "content": "把下面的对话压缩成 300 字以内的任务进度摘要，"
                                          "保留已查到的关键数字与结论，不要评论。"},
            {"role": "user", "content": text[:20000]},
        ])
        return (msg.content or "").strip()

    return _real


def run_one(turns: list[Turn], strategy: str, budget: int, counter: TokenCounter,
            summarizer) -> dict:
    # 参数一律用 ContextManager 的默认值：重放是给真实运行「算账」的，
    # 这里另给一套 keep_recent 之类，账就和服务里跑出来的对不上。
    cm = ContextManager(budget=budget, strategy=strategy,
                        counter=counter, summarizer=summarizer if strategy == "summary" else None)
    system = default_system_prompt(12)
    tools = registry.get_python_schema()          # 与 Function Call 模式发给接口的是同一份
    skills_index = skill_registry.index_block()
    prompts: list[int] = []
    compactions = 0
    last = None
    for i in range(1, len(turns) + 1):
        _, ledger = cm.build(system=system, tools=tools, skills_index=skills_index,
                             history=turns[:i])
        prompts.append(ledger.total)
        last = ledger
        if ledger.compacted:
            compactions += 1
    return {
        "strategy": strategy,
        "peak": max(prompts),
        "final": prompts[-1] if prompts else 0,
        "total": sum(prompts),
        "over_budget": sum(1 for p in prompts if p > budget),
        "compactions": compactions,
        "prompts": prompts,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--budget", type=int, default=64_000)
    ap.add_argument("--summarizer", default="stub", choices=["stub", "real"])
    ap.add_argument("--no-exact", action="store_true", help="不用真 tokenizer，走估算")
    args = ap.parse_args()

    trace = json.loads(Path(args.trace).read_text(encoding="utf-8"))
    turns = flatten(trace)
    counter = load_counter(not args.no_exact)
    print(f"轨迹：{len(trace['turns'])} 轮 / {len(turns)} 条消息 / "
          f"{sum(len(t.content) for t in turns)} 字符")
    print(f"计数：{'真 tokenizer' if counter.exact else '估算式'}   预算：{args.budget}\n")

    summarizer = make_summarizer(args.summarizer) if args.summarizer else None
    rows = [run_one(turns, s, args.budget, counter, summarizer) for s in STRATEGIES]

    print(f"{'策略':<12}{'峰值':>9}{'末轮':>9}{'累计':>10}{'超预算轮数':>12}{'压缩次数':>10}")
    print("-" * 64)
    for r in rows:
        print(f"{r['strategy']:<12}{r['peak']:>9,}{r['final']:>9,}{r['total']:>10,}"
              f"{r['over_budget']:>12}{r['compactions']:>10}")

    base = next(r for r in rows if r["strategy"] == "none")
    print(f"\n相对基线：")
    for r in rows[1:]:
        saved = 1 - r["total"] / base["total"] if base["total"] else 0
        print(f"  {r['strategy']:<12} 累计省 {saved:>6.1%}   峰值降到 {r['peak'] / base['peak']:>5.1%}")

    out = Path(args.trace).with_name(f"strategy_compare_{Path(args.trace).stem}.json")
    out.write_text(json.dumps({
        "trace": str(args.trace), "budget": args.budget,
        "exact_counter": counter.exact, "summarizer": args.summarizer,
        "messages": len(turns), "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n落盘 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
