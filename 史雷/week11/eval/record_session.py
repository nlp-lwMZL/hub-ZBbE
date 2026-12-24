"""
录制一次真实的跟踪会话，存成可回放的轨迹。

为什么先录再比：
  几种压缩策略要放在**同一条轨迹**上比才有意义。如果每种策略各跑一遍真实会话，
  工具返回的内容都不一样，比出来的差值里混着「今天接口返回多长」的噪声。
  所以：录一次（真调模型 + 真调工具）→ 所有策略都在同一条轨迹上重放。

用法：
  python eval/record_session.py --scenario deep_read_session             # 跑完整个场景
  python eval/record_session.py --scenario deep_read_session --turns 1   # 只跑第 1 轮，先看通不通

录制要真调模型，所以需要先配好模型的环境变量；工具都是本地计算，结果可以复现。
产物：
  eval/traces/<name>_<yyyymmdd_hhmm>.json
"""

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.context import ContextManager, Turn            # noqa: E402
from harness.react import run_agent                          # noqa: E402
from modes.function_call.runner import FunctionCallProvider  # noqa: E402


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="tracking_session")
    ap.add_argument("--turns", type=int, default=0, help="只跑前 N 轮，0 = 全部")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--budget", type=int, default=64_000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    scenario_path = ROOT / "eval" / "scenarios" / f"{args.scenario}.json"
    scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
    questions = scenario["turns"]
    if args.turns:
        questions = questions[:args.turns]

    provider = FunctionCallProvider()
    history: list[Turn] = []
    record = {
        "name": scenario["name"],
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
        "budget": args.budget,
        "turns": [],
    }

    for i, q in enumerate(questions, 1):
        print(f"\n=== 第 {i}/{len(questions)} 轮：{q}")
        try:
            traj = await run_agent(
                q, provider, max_steps=args.max_steps, history=history,
                # 录制时**不压缩**：要拿到的就是「不管理会长成什么样」的原始轨迹。
                context=ContextManager(budget=args.budget, strategy="none"),
            )
        except Exception as e:
            # 「撞墙」是这组实验要的结果，不是脚本 bug：把失败本身录下来，
            # 后面才有「同一轨迹换策略就能做完」的对照。
            record["turns"].append({
                "question": q,
                "answer": "",
                "usage": {},
                "step_count": 0,
                "new_turns": [],
                "error": f"{type(e).__name__}: {e}",
            })
            print(f"    ✗ 撞墙：{type(e).__name__}: {str(e)[:160]}")
            break
        # 续接下一轮必须用 raw_turns（带 tool_call_id 的原消息）：落盘用的精简版没有这些字段，
        # 拿它去拼下一轮的请求会被接口拒绝。所以运行时续接用 raw_turns，落盘时再存精简版。
        new_raw = traj.raw_turns[len(history):]
        record["turns"].append({
            "question": q,
            "answer": traj.final_answer,
            "usage": traj.total_tokens,
            "step_count": traj.step_count,
            "new_turns": [{"role": t.role, "content": t.content, "kind": t.kind, "tool_name": t.tool_name}
                          for t in new_raw],
        })
        # 历史 = 之前全部 + 本轮新增（含工具结果与最终回答）
        history = traj.raw_turns
        print(f"    步数 {traj.step_count}  本轮 prompt {traj.total_tokens.get('prompt', 0)}  "
              f"累计消息 {len(history)}  答案 {traj.final_answer[:40]}…")

    out = Path(args.out) if args.out else (
        ROOT / "eval" / "traces" /
        f"{scenario['name']}_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    total_chars = sum(len(t["content"]) for t in
                      sum((x["new_turns"] for x in record["turns"]), []))
    print(f"\n已录制 {len(record['turns'])} 轮 / {len(history)} 条消息 / {total_chars} 字符")
    print(f"落盘 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
